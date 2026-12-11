import Darwin
import Foundation
import SwiftUI

enum OffloadPreset: String, Codable, CaseIterable, Identifiable, Sendable {
    case stability = "Maximum Stability"
    case balanced = "Balanced"
    case speed = "Maximum Speed"
    case experimental = "Experimental"

    var id: Self { self }

    var settings: OffloadSettings {
        switch self {
        case .stability: OffloadSettings(preset: self, context: 512, batch: 1, expertCache: 256, budget: 3200)
        case .balanced: OffloadSettings(preset: self, context: 1024, batch: 2, expertCache: 384, budget: 3500, readDepth: 4, predict: true)
        case .speed: OffloadSettings(preset: self, context: 1024, batch: 4, expertCache: 640, budget: 3900, readDepth: 8, predict: true)
        case .experimental: OffloadSettings(preset: self, context: 2048, batch: 8, expertCache: 768, budget: 4300, readDepth: 8, predict: true)
        }
    }
}

enum OffloadBackend: String, CaseIterable, Codable, Identifiable, Sendable {
    case metal = "Maximum Metal"
    case hybrid = "CPU + Metal"
    case cpu = "CPU mmap"

    var id: Self { self }
    var usesMetal: Bool { self != .cpu }
}

struct OffloadSettings: Codable, Equatable, Sendable {
    var preset: OffloadPreset
    var context: Int
    var batch: Int
    var expertCache: Int
    var budget: Int
    var readDepth = 2
    var predict = false
    var threads = 4
    var backend = OffloadBackend.metal
    var uncachedReads = true
    var cache = CachePrecision.automatic

    private enum CodingKeys: String, CodingKey {
        case preset, context, batch, expertCache, budget, readDepth, predict, threads, backend, uncachedReads, cache
    }
}

@MainActor
final class OffloadPreferences: ObservableObject {
    @Published var enabled: Bool {
        didSet { UserDefaults.standard.set(enabled, forKey: "nthStreamEnabled") }
    }
    @Published var settings: OffloadSettings {
        didSet {
            if let data = try? JSONEncoder().encode(settings) {
                UserDefaults.standard.set(data, forKey: "nthStreamSettings")
            }
        }
    }
    @Published private(set) var reducedAfterPressure = false

    init() {
        enabled = UserDefaults.standard.bool(forKey: "nthStreamEnabled")
        settings = UserDefaults.standard.data(forKey: "nthStreamSettings")
            .flatMap { try? JSONDecoder().decode(OffloadSettings.self, from: $0) } ?? OffloadPreset.stability.settings
    }

    var effective: OffloadSettings? {
        guard enabled else { return nil }
        if !reducedAfterPressure { return settings }
        var safer = settings
        safer.context = min(safer.context, 512)
        safer.batch = 1
        safer.expertCache = min(safer.expertCache, 192)
        safer.readDepth = 1
        safer.predict = false
        return safer
    }

    func memoryWarning() {
        if enabled { reducedAfterPressure = true }
    }

    func select(_ preset: OffloadPreset) {
        reducedAfterPressure = false
        settings = preset.settings
    }
}

struct OffloadMetrics: Sendable {
    let value: NLStreamSnapshot
    let experts: [UInt16]
    let thermal: String

    init(_ snapshot: NLStreamSnapshot) {
        value = snapshot
        experts = withUnsafeBytes(of: snapshot.experts) {
            Array($0.bindMemory(to: UInt16.self).prefix(max(0, min(16, Int(snapshot.active_count)))))
        }
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: thermal = "Nominal"
        case .fair: thermal = "Fair"
        case .serious: thermal = "Serious"
        case .critical: thermal = "Critical"
        @unknown default: thermal = "Unknown"
        }
    }

    var rate: Double? {
        guard value.generated > 1, value.generated_seconds > 0 else { return nil }
        return Double(value.generated - 1) / value.generated_seconds
    }
}

struct OffloadDiagnostics: View {
    let metrics: OffloadMetrics?
    let fraction: Double?
    let backend: String?

    var body: some View {
        if let fraction {
            ProgressView(value: fraction) {
                Text("Loading model")
            } currentValueLabel: {
                Text(fraction, format: .percent.precision(.fractionLength(0)))
            }
        }
        if let backend { LabeledContent("Backend", value: backend) }
        if let metrics {
            let s = metrics.value
            if let rate = metrics.rate {
                LabeledContent("Generation", value: String(format: "%.2f tok/s", rate))
            }
            LabeledContent("Available memory", value: size(s.available))
            LabeledContent("App footprint", value: "\(size(s.footprint)) · peak \(size(s.peak))")
            LabeledContent("Context", value: "\(s.position) / \(s.context)")
            LabeledContent("Thermal state", value: metrics.thermal)
            if s.prefill_seconds > 0, s.prompt_tokens > 0 {
                let prefill = Double(s.prompt_tokens) / s.prefill_seconds
                LabeledContent("Prompt processing", value: String(format: "%.2f tok/s", prefill))
            }
            if s.first_token_seconds >= 0 {
                LabeledContent("First token after load", value: String(format: "%.2f s", s.first_token_seconds))
            }
            if s.cache_bytes > 0 {
                LabeledContent("Expert cache", value: "\(size(s.occupied_bytes)) / \(size(s.cache_bytes))")
                if s.requested_bytes > 0 {
                    let hybrid = (Double(s.hit_bytes) / Double(s.requested_bytes)).formatted(.percent.precision(.fractionLength(1)))
                    let lru = (Double(s.lru_hit_bytes) / Double(s.requested_bytes)).formatted(.percent.precision(.fractionLength(1)))
                    LabeledContent("Byte-weighted hits", value: "\(hybrid) hybrid · \(lru) LRU")
                    LabeledContent("Cache evictions", value: s.evictions.formatted())
                    if s.evicted_layer >= 0 {
                        LabeledContent("Last evicted", value: "Layer \(s.evicted_layer) · expert \(s.evicted_expert)")
                    }
                }
                if s.gpu_compute_us > 0 {
                    LabeledContent("Metal execution", value: String(format: "%.1f ms", Double(s.gpu_compute_us) / 1000))
                }
                if s.storage_wait_us > 0 {
                    LabeledContent("Demand storage wait", value: String(format: "%.1f ms", Double(s.storage_wait_us) / 1000))
                }
                if s.cpu_experts > 0 {
                    LabeledContent("CPU expert misses", value: s.cpu_experts.formatted())
                }
                if s.read_us > 0 {
                    let bandwidth = Double(s.read_bytes) / Double(s.read_us)
                    LabeledContent("Expert I/O and upload", value: String(format: "%.0f MB/s", bandwidth))
                }
                if s.generated > 1, s.read_bytes + s.prefetch_bytes > 0 {
                    LabeledContent("Expert reads per token", value: size((s.read_bytes + s.prefetch_bytes) / UInt64(s.generated - 1)))
                }
                if s.prefetch_bytes > 0 {
                    LabeledContent("Predictive reads", value: "\(size(s.prefetch_used_bytes)) used · \(size(s.prefetch_bytes)) read")
                }
                if s.profile_restored {
                    LabeledContent("Expert profile", value: "Restored")
                }
                if s.read_us > 0 && !s.direct {
                    Text("The backend switched to mapped expert reads.").font(.caption).foregroundStyle(.secondary)
                }
                if s.mapped_bytes > 0 {
                    LabeledContent("Mapped expert bytes copied", value: size(s.mapped_bytes))
                }
                if !metrics.experts.isEmpty {
                    VStack(alignment: .leading, spacing: 5) {
                        Text("Executing · layer \(s.layer)").font(.caption)
                        ScrollView(.horizontal) {
                            HStack(spacing: 4) {
                                ForEach(metrics.experts.indices, id: \.self) { index in
                                    let loaded = s.loaded_mask & (1 << index) != 0
                                    Text("\(metrics.experts[index])")
                                        .font(.caption.monospacedDigit())
                                        .padding(4)
                                        .background(loaded ? NethPalette.violet : NethPalette.border,
                                                    in: RoundedRectangle(cornerRadius: 4))
                                        .accessibilityLabel("Expert \(metrics.experts[index]), \(loaded ? "loaded" : "cached")")
                                }
                            }
                        }
                        Text("Purple · loaded  Gray · cache hit").font(.caption2).foregroundStyle(.secondary)
                    }
                }
            }
        } else if fraction == nil && backend == nil {
            LabeledContent("Available memory", value: size(UInt64(nl_available_memory())))
        }
    }

    private func size(_ bytes: UInt64) -> String {
        LocalModels.size(Int64(clamping: bytes))
    }
}

struct StorageSample: Identifiable, Sendable {
    let id: String
    let bytes: Int
    let seconds: TimeInterval

    var speed: String { String(format: "%.0f MB/s", Double(bytes) / max(seconds, 0.001) / 1_000_000) }
}

enum OffloadStorageTest {
    static func run(_ url: URL) throws -> [StorageSample] {
        let length = Int64(try url.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0)
        let chunk = 256 * 1024
        let samples = min(96, Int(length / Int64(chunk)))
        guard samples >= 8 else { throw LocalError(message: "Choose an installed GGUF to benchmark.") }
        let page = Int64(getpagesize())
        let pages = (length - Int64(chunk)) / page
        let fd = open(url.path, O_RDONLY | O_CLOEXEC)
        guard fd >= 0 else { throw POSIXError(.EIO) }
        defer { close(fd) }
        return try ["Sequential pread", "Random pread", "Random F_NOCACHE", "Random mmap"].enumerated().map { mode, name in
            try Task.checkCancellation()
            if mode == 2 && fcntl(fd, F_NOCACHE, 1) == -1 { throw POSIXError(.EIO) }
            defer { if mode == 2 { _ = fcntl(fd, F_NOCACHE, 0) } }
            let buffer = UnsafeMutableRawPointer.allocate(byteCount: chunk, alignment: Int(page))
            defer { buffer.deallocate() }
            var accumulator: UInt8 = 0
            let start = ProcessInfo.processInfo.systemUptime
            for index in 0..<samples {
                try Task.checkCancellation()
                let offset: Int64
                if mode == 0 {
                    offset = Int64(index * chunk)
                } else {
                    offset = ((Int64(index + 1) * 104_729 + Int64(mode) * 8123) % max(1, pages)) * page
                }
                if mode == 3 {
                    let mapping = mmap(nil, chunk, PROT_READ, MAP_PRIVATE, fd, off_t(offset))
                    guard let mapping, mapping != MAP_FAILED else { throw POSIXError(.EIO) }
                    memcpy(buffer, mapping, chunk)
                    munmap(mapping, chunk)
                } else {
                    var done = 0
                    while done < chunk {
                        let size = pread(fd, buffer.advanced(by: done), chunk - done, off_t(offset + Int64(done)))
                        if size < 0 && errno == EINTR { continue }
                        guard size > 0 else { throw POSIXError(.EIO) }
                        done += size
                    }
                }
                for i in stride(from: 0, to: chunk, by: Int(page)) {
                    accumulator ^= buffer.load(fromByteOffset: i, as: UInt8.self)
                }
            }
            withExtendedLifetime(accumulator) {}
            return StorageSample(id: name, bytes: samples * chunk,
                                 seconds: ProcessInfo.processInfo.systemUptime - start)
        }
    }
}
