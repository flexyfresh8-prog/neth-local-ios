// End-to-end check and benchmark of the MLX engine surface: weights,
// tokenizer, chat template, storage offload and (when a Metal GPU is present)
// full streamed generations.
//
//   mlx-check <model-directory> [prompt]
//
// Checks (each fails the run):
// - The resident model generates text.
// - MLX_CHECK_STORAGE=1: the model is loaded again with its routed experts on
//   storage, in every configuration of MLX_CHECK_CONFIGS (default
//   "stacked,lru,prefetch"; "all" selects every offload configuration), and
//   must produce the same greedy reply as the resident model, token for
//   token. MLX_CHECK_CHUNK_BYTES bounds the experts stacked at once (0, the
//   default: the engine's own 256 MB, as the app runs).
// - MLX_CHECK_VERIFY=1: every expert on storage is read once and compared
//   with per-tensor checksums.
//
// Benchmark (MLX_CHECK_BENCH=1): every configuration of MLX_CHECK_CONFIGS
// (default "resident,stacked,lru,prefetch") loads the model and generates
// MLX_CHECK_TRIALS (default 3) greedy replies of MLX_CHECK_TOKENS (default
// 128) tokens. Recorded per trial: decode tok/s, time to first token, median
// and p95 token latency, SSD bytes per token, cache hit rate, prefetch
// accuracy, MLX peak memory, the process footprint and the thermal state.
// MLX_CHECK_REPORT names a JSON file for the results.
//
//   stack (original + offload): mmap reads, chunked stacked gather, plain cache
//   lru:     segmented cache, no prefetch
//   prefetch: lru + predictive prefetch (the Hyperdrive configuration)
//   prefetch-nocache: prefetch with F_NOCACHE reads
//   per-expert, per-expert-prefetch: the same with one matmul per expert in
//     every decode step instead of the stacked gather -- experimental, not
//     in "all": on the Metal runner its reply differed from the resident
//     one's (see MLX_CHECK_DIAGNOSE).
//
// Configuration overrides: MLX_CHECK_IO (pread, preadNoCache, mmap),
// MLX_CHECK_PER_EXPERT (the per-expert limit), MLX_CHECK_PREFETCH (0/1),
// MLX_CHECK_VERIFY (1 builds and verifies checksums), MLX_CHECK_CACHE_BYTES,
// MLX_CHECK_CHUNK_BYTES.
//
// MLX_CHECK_DIAGNOSE=1: for the offloaded model, computes one expert of
// every projection three ways (per-expert matmul, stacked gather matmul,
// dequantized reference) on a deterministic input and prints the
// differences; MLX_CHECK_DIAGNOSE_REPORT names a JSON file.
//
// The numbers come from the machine running the check. The CI runner is an
// Apple silicon Mac; they are not A16 measurements unless the check ran on
// an A16 iPad.

import Foundation
import HyperdriveCore
import Metal
import MLX
import NethMLX

let arguments = CommandLine.arguments
guard arguments.count >= 2 else {
    FileHandle.standardError.write("usage: mlx-check <model-directory> [prompt]\n".data(using: .utf8)!)
    exit(2)
}

let directory = URL(fileURLWithPath: arguments[1])
let prompt = arguments.count > 2 ? arguments[2] : "Name three colors and stop."
let environment = ProcessInfo.processInfo.environment
func variable(_ name: String) -> String? { environment[name] }
func flag(_ name: String) -> Bool { variable(name) == "1" }
func number(_ name: String, _ fallback: Int) -> Int { Int(variable(name) ?? "") ?? fallback }

let checkStorage = flag("MLX_CHECK_STORAGE")
let bench = flag("MLX_CHECK_BENCH")
let chunkBytes = number("MLX_CHECK_CHUNK_BYTES", 0)
let trials = max(1, number("MLX_CHECK_TRIALS", 3))
let tokens = max(8, number("MLX_CHECK_TOKENS", 128))
let hasGPU = MTLCreateSystemDefaultDevice() != nil

/// One storage configuration of the benchmark.
struct Configuration {
    let name: String
    let title: String
    let offload: Bool
    let prefetch: Bool
    let io: String
    /// Distinct experts at most this many are computed one matmul each; 0 always stacks.
    let perExpertLimit: Int
}

let offloadConfigurations: [Configuration] = [
    Configuration(name: "stack", title: "original + offload", offload: true, prefetch: false, io: "mmap", perExpertLimit: 0),
    Configuration(name: "lru", title: "hyperdrive lru", offload: true, prefetch: false, io: "pread", perExpertLimit: 0),
    Configuration(name: "prefetch", title: "lru + prefetch", offload: true, prefetch: true, io: "pread", perExpertLimit: 0),
    Configuration(name: "prefetch-nocache", title: "lru + prefetch, uncached reads", offload: true, prefetch: true, io: "preadNoCache", perExpertLimit: 0),
    Configuration(name: "per-expert", title: "hyperdrive lru, one matmul per expert (experimental)", offload: true, prefetch: false, io: "pread", perExpertLimit: 32),
    Configuration(name: "per-expert-prefetch", title: "lru + prefetch, one matmul per expert (experimental)", offload: true, prefetch: true, io: "pread", perExpertLimit: 32),
]
let residentConfiguration = Configuration(
    name: "resident", title: "original", offload: false, prefetch: false, io: "", perExpertLimit: 0)

/// The configurations a comma-separated list names. "all" selects every
/// offload configuration, with the resident one first for a benchmark.
func configurations(_ list: String) -> [Configuration] {
    var names = list.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
    if names.contains("all") {
        names = ["stack", "lru", "prefetch", "prefetch-nocache"]
        if bench { names.insert("resident", at: 0) }
    }
    var result: [Configuration] = []
    for name in names {
        if name == "resident" {
            if !result.contains(where: { $0.name == "resident" }) { result.append(residentConfiguration) }
        } else if let configuration = offloadConfigurations.first(where: { $0.name == name }) {
            result.append(configuration)
        } else {
            FileHandle.standardError.write("mlx-check failed: unknown configuration \(name)\n".data(using: .utf8)!)
            exit(2)
        }
    }
    return result
}

/// The hyperdrive options of a configuration, with the environment overrides.
func options(_ configuration: Configuration) -> MlxHyperdriveOptions {
    var options = MlxHyperdriveOptions()
    options.prefetch = configuration.prefetch
    options.ioMode = IOMode(rawValue: variable("MLX_CHECK_IO") ?? configuration.io) ?? .pread
    if let prefetch = variable("MLX_CHECK_PREFETCH") { options.prefetch = prefetch != "0" }
    options.perExpertLimit = number("MLX_CHECK_PER_EXPERT", configuration.perExpertLimit)
    options.verifyChecksums = flag("MLX_CHECK_VERIFY")
    return options
}

struct Reply {
    var text = ""
    var thought = ""
    var finished: (Int, Int, Double)?
    /// Seconds from the start of the request to each generated token.
    var tokenTimes: [TimeInterval] = []
}

func generate(_ engine: MlxEngine, greedy: Bool, limit: Int? = nil) async throws -> Reply {
    var reply = Reply()
    let options = MlxGenerationOptions(
        context: 4096, limit: limit ?? (greedy ? 160 : 96),
        temperature: greedy ? 0 : 0.6, topP: greedy ? 1 : 0.8, topK: greedy ? 0 : 20)
    let start = Date()
    let stream = engine.stream(
        history: [MlxMessage(role: .user, text: prompt)], instructions: nil, options: options)
    for try await event in stream {
        switch event {
        case .text(let chunk):
            reply.text += chunk
            reply.tokenTimes.append(Date().timeIntervalSince(start))
        case .reasoning(let piece):
            reply.thought += piece
            reply.tokenTimes.append(Date().timeIntervalSince(start))
        case .progress:
            break
        case .finished(let promptTokens, let outputTokens, let tokensPerSecond, _):
            reply.finished = (promptTokens, outputTokens, tokensPerSecond)
        }
    }
    return reply
}

func report(_ label: String, _ reply: Reply) {
    let (promptTokens, outputTokens, speed) = reply.finished ?? (0, 0, 0)
    let visible = reply.text.isEmpty ? reply.thought : reply.text
    print("\(label): \(promptTokens) prompt tokens, \(outputTokens) generated, "
        + "\(String(format: "%.2f", speed)) tok/s")
    print("\(label) reply: \(visible.trimmingCharacters(in: .whitespacesAndNewlines).prefix(160))")
}

func statistics(_ values: [Double]) -> (median: Double, p95: Double) {
    let sorted = values.sorted()
    guard !sorted.isEmpty else { return (0, 0) }
    func percentile(_ q: Double) -> Double {
        sorted[min(sorted.count - 1, Int(ceil(q * Double(sorted.count))) - 1)]
    }
    return (percentile(0.5), percentile(0.95))
}

func footprint() -> Int64 {
    #if canImport(Darwin)
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.stride)
    let result = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return result == KERN_SUCCESS ? Int64(info.phys_footprint) : -1
    #else
    return -1
    #endif
}

func thermal() -> String {
    #if canImport(Darwin)
    switch ProcessInfo.processInfo.thermalState {
    case .nominal: "nominal"
    case .fair: "fair"
    case .serious: "serious"
    case .critical: "critical"
    @unknown default: "unknown"
    }
    #else
    "unavailable"
    #endif
}

func chip() -> String {
    #if canImport(Darwin)
    var size = 0
    sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
    var buffer = [CChar](repeating: 0, count: size)
    sysctlbyname("machdep.cpu.brand_string", &buffer, &size, nil, 0)
    return buffer.withUnsafeBufferPointer { $0.baseAddress.map { String(cString: $0) } ?? "unknown" }
    #else
    "unknown"
    #endif
}

func load(_ configuration: Configuration) async throws -> (MlxEngine, MlxModelSummary) {
    let engine = MlxEngine()
    let cacheBytes = Int64(variable("MLX_CHECK_CACHE_BYTES") ?? "") ?? 0
    let summary = try await engine.load(
        directory: directory, storage: configuration.offload ? .on : .off,
        cacheBytes: cacheBytes, chunkBytes: Int64(chunkBytes), options: options(configuration))
    return (engine, summary)
}

struct Trial {
    let configuration: String
    let trial: Int
    let promptTokens: Int
    let outputTokens: Int
    /// Decode tokens per second: tokens after the first over their time span.
    let decodeTokensPerSecond: Double
    let tokensPerSecond: Double
    /// Seconds until the first token arrived (prefill included).
    let timeToFirstToken: Double
    let medianTokenMilliseconds: Double
    let p95TokenMilliseconds: Double
    /// Storage bytes read per generated token.
    let ssdBytesPerToken: Double
    let hitRate: Double
    let prefetchAccuracy: Double
    let prefetchIssued: Int
    let prefetchHits: Int
    let evictions: Int
    let peakCacheBytes: Int64
    /// MLX memory held by arrays at the end of the trial (resident weights,
    /// cache, KV cache); the process-wide peak is in the report header.
    let mlxActiveMemory: Int64
    let footprintBytes: Int64
    let thermal: String
    let reply: String
    let joinedReads: Int

    var dictionary: [String: Any] {
        [
            "configuration": configuration, "trial": trial, "prompt_tokens": promptTokens,
            "output_tokens": outputTokens,
            "decode_tokens_per_second": decodeTokensPerSecond,
            "tokens_per_second": tokensPerSecond, "time_to_first_token_ms": timeToFirstToken * 1000,
            "median_token_ms": medianTokenMilliseconds, "p95_token_ms": p95TokenMilliseconds,
            "ssd_bytes_per_token": ssdBytesPerToken, "hit_rate": hitRate,
            "prefetch_accuracy": prefetchAccuracy, "prefetch_issued": prefetchIssued,
            "prefetch_hits": prefetchHits, "joined_reads": joinedReads, "evictions": evictions,
            "peak_cache_bytes": peakCacheBytes, "mlx_active_memory": mlxActiveMemory,
            "footprint_bytes": footprintBytes, "thermal": thermal, "reply": reply,
        ]
    }
}

func benchmark(_ configuration: Configuration) async throws -> [Trial] {
    let (engine, summary) = try await load(configuration)
    defer { engine.unload() }
    if configuration.offload {
        guard summary.storage.active else {
            throw MlxError.unsupportedModel("storage offload did not engage")
        }
        print("storage offload (\(configuration.name)): \(summary.storage.projections) projections, "
            + "\(summary.storage.experts) experts, \(summary.storage.architecture), cold \(summary.storage.coldBytes >> 20) MB, "
            + "resident \(summary.storage.hotBytes >> 20) MB, bias \(summary.storage.biasBytes >> 10) KB, "
            + "cache \(summary.storage.cacheBytes >> 20) MB, \(summary.storage.ioMode), "
            + "prefetch \(summary.storage.prefetch)")
    }
    var result: [Trial] = []
    for trial in 0 ..< trials {
        // The first trial includes the cold cache; the ones after measure the
        // steady state (a warm cache keeps the experts of the previous pass).
        Memory.clearCache()
        let before = engine.hyperdriveStats()
        let reply = try await generate(engine, greedy: true, limit: tokens)
        guard let (promptTokens, outputTokens, speed) = reply.finished, outputTokens > 0 else {
            throw MlxError.unsupportedModel("the model generated no tokens")
        }
        let after = engine.hyperdriveStats()
        let delta = after.map { $0.delta(since: before!) }
        let times = reply.tokenTimes
        let (median, p95) = statistics(Array(times.dropFirst().map { $0 * 1000 }))
        let decodeRate = times.count > 1 ? Double(times.count - 1) / (times.last! - times.first!) : 0
        result.append(Trial(
            configuration: configuration.name, trial: trial, promptTokens: promptTokens, outputTokens: outputTokens,
            decodeTokensPerSecond: decodeRate, tokensPerSecond: speed,
            timeToFirstToken: times.first ?? 0, medianTokenMilliseconds: median, p95TokenMilliseconds: p95,
            ssdBytesPerToken: delta.map { Double($0.ssdBytesRead) / Double(max(1, outputTokens)) } ?? 0,
            hitRate: delta?.hitRate ?? 0, prefetchAccuracy: delta?.prefetchAccuracy ?? 0,
            prefetchIssued: delta?.prefetchIssued ?? 0, prefetchHits: delta?.prefetchHits ?? 0,
            evictions: delta?.evictions ?? 0, peakCacheBytes: delta?.peakCacheBytes ?? 0,
            mlxActiveMemory: Int64(Memory.activeMemory), footprintBytes: footprint(), thermal: thermal(),
            reply: (reply.text + reply.thought).trimmingCharacters(in: .whitespacesAndNewlines).prefix(80).description,
            joinedReads: delta?.joinedReads ?? 0))
        let t = result.last!
        print(String(
            format: "%@ trial %d: %.2f decode tok/s, ttft %.0f ms, median %.1f ms, p95 %.1f ms, "
                + "%.2f MB/token from SSD, hit rate %.1f%%, prefetch accuracy %.1f%% (%d issued), "
                + "peak cache %.0f MB, MLX active %.0f MB, footprint %.0f MB, thermal %@",
            configuration.name, trial + 1, t.decodeTokensPerSecond, t.timeToFirstToken * 1000,
            t.medianTokenMilliseconds, t.p95TokenMilliseconds, t.ssdBytesPerToken / 1_048_576,
            t.hitRate * 100, t.prefetchAccuracy * 100, t.prefetchIssued,
            Double(t.peakCacheBytes) / 1_048_576, Double(t.mlxActiveMemory) / 1_048_576,
            Double(t.footprintBytes) / 1_048_576, t.thermal))
    }
    return result
}

var reportDocument: [String: Any] = [
    "model": directory.lastPathComponent,
    "prompt": prompt,
    "trials": trials,
    "tokens": tokens,
    "chip": chip(),
]

do {
    guard let summary = MlxEngine.summarize(directory: directory) else {
        throw MlxError.unsupportedModel("not an MLX model directory")
    }
    print("model: \(summary.name) (\(summary.architecture), \(summary.parameterBytes) bytes, context \(summary.contextLength))")
    print("machine: \(chip()), thermal \(thermal())")

    if !hasGPU {
        // Without a Metal device generation cannot run. Verify everything
        // that does not need the GPU: the tokenizer bridge, the chat template
        // and the config-driven model summary.
        let tokenizer = try await NethTokenizerLoader().load(from: directory)
        let encoded = tokenizer.encode(text: prompt)
        guard encoded.count > 3, tokenizer.decode(tokenIds: encoded, skipSpecialTokens: true).count > 0 else {
            throw MlxError.tokenizer("the tokenizer did not round-trip the prompt")
        }
        _ = try tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": prompt]], tools: nil, additionalContext: nil)
        print("mlx check passed (prepare only): no Metal device is available for generation.")
        exit(0)
    }

    if bench {
        var trials_: [Trial] = []
        for configuration in configurations(variable("MLX_CHECK_CONFIGS") ?? "resident,stack,lru,prefetch") {
            trials_.append(contentsOf: try await benchmark(configuration))
        }
        if let path = variable("MLX_CHECK_REPORT") {
            reportDocument["mlx_peak_memory_bytes"] = Memory.peakMemory
            reportDocument["runs"] = trials_.map { $0.dictionary }
            let data = try JSONSerialization.data(withJSONObject: reportDocument, options: [.prettyPrinted, .sortedKeys])
            try data.write(to: URL(fileURLWithPath: path))
            print("benchmark report: \(path)")
        }
        print("mlx-check benchmark done (\(trials_.count) trials)")
        exit(0)
    }

    if flag("MLX_CHECK_DIAGNOSE") {
        let (engine, summary) = try await load(offloadConfigurations[1])
        guard summary.storage.active else { throw MlxError.unsupportedModel("storage offload did not engage") }
        var document: [[String: Any]] = []
        for rows in [1, 4] {
            for diagnosis in try engine.diagnoseProjections(expert: 0, rows: rows) {
                print("diagnosis: \(diagnosis)")
                document.append([
                    "path": diagnosis.path, "weight_shape": diagnosis.weightShape, "rows": diagnosis.rows,
                    "scale": Double(diagnosis.scale), "per_expert": Double(diagnosis.perExpert),
                    "stacked": Double(diagnosis.stacked), "between": Double(diagnosis.between),
                    "copied": Double(diagnosis.copied), "wide": Double(diagnosis.wide),
                ])
            }
        }
        let worst = document.reduce(0.0) { max($0, ($1["per_expert"] as! Double)) }
        print(String(format: "mlx-check diagnosis done: worst per-expert difference %.3g", worst))
        if let path = variable("MLX_CHECK_DIAGNOSE_REPORT") {
            var details = reportDocument
            details["projections"] = document
            let data = try JSONSerialization.data(withJSONObject: details, options: [.prettyPrinted, .sortedKeys])
            try data.write(to: URL(fileURLWithPath: path))
            print("diagnosis report: \(path)")
        }
        exit(0)
    }

    let engine = MlxEngine()
    let loaded = try await engine.load(directory: directory)
    print("loaded: \(loaded.architecture)")
    let resident = try await generate(engine, greedy: checkStorage)
    engine.unload()

    guard let (_, outputTokens, _) = resident.finished, outputTokens > 0 else {
        throw MlxError.unsupportedModel("the model generated no tokens")
    }
    // A thinking model can spend its whole budget reasoning before answering.
    let output = (resident.text + resident.thought).trimmingCharacters(in: .whitespacesAndNewlines)
    guard output.count >= 2 else {
        throw MlxError.unsupportedModel("the model generated no text")
    }
    report("mlx check passed", resident)

    if checkStorage {
        for configuration in configurations(variable("MLX_CHECK_CONFIGS") ?? "stack,lru,prefetch") {
            let (offloadedEngine, offloaded) = try await load(configuration)
            guard offloaded.storage.active else {
                offloadedEngine.unload()
                throw MlxError.unsupportedModel("storage offload did not engage")
            }
            print("storage offload (\(configuration.name), \(configuration.title)): \(offloaded.storage.projections) projections, "
                + "\(offloaded.storage.experts) experts, \(offloaded.storage.architecture), cold \(offloaded.storage.coldBytes >> 20) MB, "
                + "resident \(offloaded.storage.hotBytes >> 20) MB, bias \(offloaded.storage.biasBytes >> 10) KB, "
                + "cache \(offloaded.storage.cacheBytes >> 20) MB, \(offloaded.storage.ioMode), prefetch \(offloaded.storage.prefetch), "
                + "per-expert limit \(options(configuration).perExpertLimit)")
            let fromStorage = try await generate(offloadedEngine, greedy: true)
            if let stats = offloadedEngine.hyperdriveStats() {
                print("hyperdrive: \(stats.hits) hits (\(stats.prefetchHits) prefetched), \(stats.misses) misses, "
                    + "\(stats.joinedReads) joined, \(stats.evictions) evictions, \(stats.prefetchIssued) prefetch issued, "
                    + "hit rate \(String(format: "%.1f", stats.hitRate * 100))%, "
                    + "prefetch accuracy \(String(format: "%.1f", stats.prefetchAccuracy * 100))%, "
                    + "\(stats.ssdBytesRead >> 20) MB read, \(stats.decodeSteps) decode steps")
            }
            offloadedEngine.unload()

            guard let (_, storageTokens, _) = fromStorage.finished, storageTokens > 0 else {
                throw MlxError.unsupportedModel("the storage-backed model generated no tokens")
            }
            report("storage run (\(configuration.name))", fromStorage)
            guard fromStorage.text == resident.text, fromStorage.thought == resident.thought else {
                throw MlxError.unsupportedModel(
                    "the reply of configuration \(configuration.name) differs from the resident reply")
            }
            print("storage offload (\(configuration.name)) matched the resident model token for token")
        }
        if flag("MLX_CHECK_VERIFY") {
            let (engine, _) = try await load(offloadConfigurations[0])
            let verification = try await engine.verifyExperts { done, total in
                if done == total { print("verified \(done) experts") }
            }
            engine.unload()
            guard verification.mismatches.isEmpty, verification.unreadable.isEmpty else {
                throw MlxError.unsupportedModel(
                    "storage verification failed: \(verification.mismatches.count) tensors differ, "
                    + "\(verification.unreadable.count) unreadable")
            }
            print("storage verification passed: \(verification.tensors) tensors match their checksums")
        }
    }
    exit(0)
} catch {
    FileHandle.standardError.write("mlx check failed: \(error)\n".data(using: .utf8)!)
    exit(1)
}
