// NethMLX -- the MLX inference surface for Neth Local.
//
// The app never imports MLX directly: it talks to MlxEngine, which wraps
// mlx-swift's prebuilt frameworks, the vendored mlx-swift-lm libraries
// (model loading, chat sessions, KV cache, generation) and the Hugging Face
// tokenizer.

import Foundation
import HyperdriveCore
import MLX
import MLXLLM
import MLXLMCommon
import os
import Tokenizers

public enum MlxEvent: Sendable {
    case text(String)
    case reasoning(String)
    case progress(tokens: Int, seconds: Double)
    case finished(promptTokens: Int, outputTokens: Int, tokensPerSecond: Double, hitLimit: Bool)
}

public struct MlxModelSummary: Sendable, Equatable {
    public let name: String
    public let architecture: String
    public let contextLength: Int
    public let parameterBytes: Int64
    public var storage: MlxStorageInfo = .inactive
}

/// The storage offload decision for a loaded model: when a mixture-of-experts
/// model does not fit in memory, its routed experts stay on storage and only
/// the experts each token uses are read back (Hyperdrive).
public struct MlxStorageInfo: Sendable, Equatable {
    public let active: Bool
    public let projections: Int
    public let experts: Int
    /// Expert tensors left on storage.
    public let coldBytes: Int64
    /// Tensors read into memory.
    public let hotBytes: Int64
    /// Expert biases kept resident in memory.
    public let biasBytes: Int64
    /// Budget of the in-memory cache for recently used experts.
    public let cacheBytes: Int64
    /// Architecture adapter the plan was validated against ("" when unknown).
    public let architecture: String
    /// Reads ahead the experts the next passes are likely to use.
    public let prefetch: Bool
    /// How the weight files are read.
    public let ioMode: String
    /// Reads are verified against per-tensor checksums.
    public let verifying: Bool

    public init(
        active: Bool = false, projections: Int = 0, experts: Int = 0, coldBytes: Int64 = 0,
        hotBytes: Int64 = 0, biasBytes: Int64 = 0, cacheBytes: Int64 = 0, architecture: String = "",
        prefetch: Bool = false, ioMode: String = "", verifying: Bool = false
    ) {
        self.active = active
        self.projections = projections
        self.experts = experts
        self.coldBytes = coldBytes
        self.hotBytes = hotBytes
        self.biasBytes = biasBytes
        self.cacheBytes = cacheBytes
        self.architecture = architecture
        self.prefetch = prefetch
        self.ioMode = ioMode
        self.verifying = verifying
    }

    /// No model is loaded, or the loaded one keeps every weight in memory.
    public static let inactive = MlxStorageInfo()

    init(_ status: ExpertStorageStatus) {
        self.init(
            active: status.active, projections: status.projections, experts: status.experts,
            coldBytes: status.coldBytes, hotBytes: status.hotBytes, biasBytes: status.biasBytes,
            cacheBytes: status.cacheBytes, architecture: status.architecture, prefetch: status.prefetch,
            ioMode: status.ioMode.rawValue, verifying: status.verifying)
    }
}

/// When the MLX engine keeps the routed experts of a model on storage.
public typealias MlxStorageMode = ExpertStorageMode

/// Tunables of the storage offload: prefetch, I/O mode, checksum verification,
/// the per-expert compute path and the cache policy. See ``HyperdriveOptions``.
public typealias MlxHyperdriveOptions = HyperdriveOptions

/// What the Hyperdrive engine did since the model loaded. Every counter is
/// since the load; ``delta(since:)`` gives the difference between two
/// snapshots, with the rates recomputed over the interval.
public struct MlxHyperdriveStats: Sendable, Equatable {
    /// Experts found in the cache when a token routed to them.
    public var hits: Int
    /// Of which were read ahead by the prefetch engine.
    public var prefetchHits: Int
    /// Experts a token needed that were not in the cache.
    public var misses: Int
    /// Demands that waited for a speculative read already in flight.
    public var joinedReads: Int
    public var evictions: Int
    public var evictionBytes: Int64
    /// Speculative reads evicted before any token used them.
    public var prefetchWasted: Int
    /// Reads from storage (every tier-3 read of an expert).
    public var ssdReads: Int
    public var ssdBytesRead: Int64
    /// Nanoseconds spent reading, over all reads.
    public var readNanoseconds: Int64
    /// Nanoseconds the demand path waited for reads.
    public var demandWaitNanoseconds: Int64
    public var prefetchIssued: Int
    public var prefetchBytes: Int64
    public var prefetchCancelled: Int
    public var prefetchRefused: Int
    /// Forward passes (a pass over every layer group).
    public var steps: Int
    public var decodeSteps: Int
    public var cacheBytes: Int64
    public var cacheUnits: Int
    public var peakCacheBytes: Int64
    public var budgetBytes: Int64
    public var hotUnits: Int
    public var warmUnits: Int
    public var probationUnits: Int
    public var prefetchUnits: Int
    /// hits / (hits + misses); 0 before the first demand.
    public var hitRate: Double
    /// Prefetch reads a token used / prefetch reads issued; 0 without prefetch.
    public var prefetchAccuracy: Double
    public var averageReadMilliseconds: Double
    /// Storage bytes per forward pass.
    public var ssdBytesPerStep: Double
    /// Nanoseconds the demand path waited, per forward pass.
    public var demandWaitFraction: Double

    public init(_ snapshot: TelemetrySnapshot) {
        let source = snapshot
        hits = source.hits
        prefetchHits = source.prefetchHits
        misses = source.misses
        joinedReads = source.joinedReads
        evictions = source.evictions
        evictionBytes = source.evictionBytes
        prefetchWasted = source.prefetchWasted
        ssdReads = source.ssdReads
        ssdBytesRead = source.ssdBytesRead
        readNanoseconds = source.readNanoseconds
        demandWaitNanoseconds = source.demandWaitNanoseconds
        prefetchIssued = source.prefetchIssued
        prefetchBytes = source.prefetchBytes
        prefetchCancelled = source.prefetchCancelled
        prefetchRefused = source.prefetchRefused
        steps = source.steps
        decodeSteps = source.decodeSteps
        cacheBytes = source.cacheBytes
        cacheUnits = source.cacheUnits
        peakCacheBytes = source.peakCacheBytes
        budgetBytes = source.budgetBytes
        hotUnits = source.hotUnits
        warmUnits = source.warmUnits
        probationUnits = source.probationUnits
        prefetchUnits = source.prefetchUnits
        hitRate = source.hitRate
        prefetchAccuracy = source.prefetchAccuracy
        averageReadMilliseconds = source.averageReadMilliseconds
        ssdBytesPerStep = source.ssdBytesPerStep
        demandWaitFraction = source.demandWaitFraction
    }

    /// What happened between `base` and this snapshot. Occupancy fields are
    /// this snapshot's (the cache has no interval); the peak is the higher of
    /// the two, so a caller that sampled right before the interval still sees
    /// the interval's peak only if it exceeded the earlier peak.
    public func delta(since base: MlxHyperdriveStats) -> MlxHyperdriveStats {
        MlxHyperdriveStats(TelemetrySnapshot(
            hits: hits - base.hits, prefetchHits: prefetchHits - base.prefetchHits,
            misses: misses - base.misses, joinedReads: joinedReads - base.joinedReads,
            evictions: evictions - base.evictions, evictionBytes: evictionBytes - base.evictionBytes,
            prefetchWasted: prefetchWasted - base.prefetchWasted, ssdReads: ssdReads - base.ssdReads,
            ssdBytesRead: ssdBytesRead - base.ssdBytesRead,
            readNanoseconds: readNanoseconds - base.readNanoseconds,
            demandWaitNanoseconds: demandWaitNanoseconds - base.demandWaitNanoseconds,
            prefetchIssued: prefetchIssued - base.prefetchIssued,
            prefetchBytes: prefetchBytes - base.prefetchBytes,
            prefetchCancelled: prefetchCancelled - base.prefetchCancelled,
            prefetchRefused: prefetchRefused - base.prefetchRefused,
            steps: steps - base.steps, decodeSteps: decodeSteps - base.decodeSteps,
            cacheBytes: cacheBytes, cacheUnits: cacheUnits, peakCacheBytes: peakCacheBytes,
            budgetBytes: budgetBytes, hotUnits: hotUnits, warmUnits: warmUnits,
            probationUnits: probationUnits, prefetchUnits: prefetchUnits))
    }
}

/// The outcome of a full verification pass over the experts on storage.
public struct MlxVerification: Sendable, Equatable {
    public let tensors: Int
    /// Tensors that differ from the checksum index, "group/expert/name".
    public let mismatches: [String]
    /// Tensors of the index the files no longer hold.
    public let unreadable: [String]

    init(_ verification: ExpertStorage.Verification) {
        tensors = verification.tensors
        mismatches = verification.mismatches
        unreadable = verification.unreadable
    }
}

/// How far apart the ways of computing one expert's projection are on the
/// loaded model's tensors: the per-expert matmul (the experimental decode
/// path), the gather matmul over the same expert stacked (the verified
/// path) and the dequantized matmul of reference.
public struct MlxProjectionDiagnosis: Sendable, Equatable, CustomStringConvertible {
    /// The projection, e.g. "model.layers.0.mlp.experts.gate_proj".
    public let path: String
    public let weightShape: [Int]
    /// Rows of the input each result was computed for.
    public let rows: Int
    /// Largest absolute value of the reference result.
    public let scale: Float
    /// Largest absolute difference between the per-expert matmul and the reference.
    public let perExpert: Float
    /// Largest absolute difference between the stacked gather matmul and the reference.
    public let stacked: Float
    /// Largest absolute difference between the two storage paths.
    public let between: Float
    /// The per-expert matmul once more, on freshly copied tensors.
    public let copied: Float
    /// The per-expert matmul with a float32 input (another kernel
    /// specialization), against the reference for that input.
    public let wide: Float

    public var description: String {
        "\(path) \(weightShape) x \(rows) rows: per-expert vs reference \(perExpert), "
            + "stacked vs reference \(stacked), per-expert vs stacked \(between), "
            + "on copied tensors \(copied), with a float32 input \(wide); scale \(scale)"
    }

    init(_ diagnosis: ProjectionDiagnosis) {
        path = diagnosis.path
        weightShape = diagnosis.weightShape
        rows = diagnosis.rows
        scale = diagnosis.scale
        perExpert = diagnosis.perExpert
        stacked = diagnosis.stacked
        between = diagnosis.between
        copied = diagnosis.copied
        wide = diagnosis.wide
    }
}

public enum MlxRole: String, Sendable {
    case user
    case assistant
    case system
}

public struct MlxMessage: Sendable {
    public let role: MlxRole
    public let text: String

    public init(role: MlxRole, text: String) {
        self.role = role
        self.text = text
    }
}

public struct MlxGenerationOptions: Sendable {
    public var context: Int
    public var limit: Int
    public var temperature: Double
    public var topP: Double
    public var topK: Int

    public init(context: Int, limit: Int, temperature: Double, topP: Double, topK: Int) {
        self.context = context
        self.limit = limit
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
    }
}

public enum MlxError: LocalizedError {
    case noModel
    case emptyHistory
    case unsupportedModel(String)
    case tokenizer(String)

    public var errorDescription: String? {
        switch self {
        case .noModel: "Load an MLX model before generating."
        case .emptyHistory: "The conversation has no user message."
        case .unsupportedModel(let detail): "This MLX model is not supported: \(detail)"
        case .tokenizer(let detail): "The model tokenizer failed to load: \(detail)"
        }
    }
}

// Wraps a Hugging Face tokenizer in the MLXLMCommon tokenizer protocol,
// mirroring the #adaptHuggingFaceTokenizer macro expansion.
struct HFTokenizerBridge: MLXLMCommon.Tokenizer {
    let upstream: Tokenizers.Tokenizer

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        upstream.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        upstream.decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    func convertTokenToId(_ token: String) -> Int? {
        upstream.convertTokenToId(token)
    }

    func convertIdToToken(_ id: Int) -> String? {
        upstream.convertIdToToken(id)
    }

    var bosToken: String? { upstream.bosToken }
    var eosToken: String? { upstream.eosToken }
    var unknownToken: String? { upstream.unknownToken }

    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        do {
            return try upstream.applyChatTemplate(
                messages: messages, tools: tools, additionalContext: additionalContext)
        } catch Tokenizers.TokenizerError.missingChatTemplate {
            throw MLXLMCommon.TokenizerError.missingChatTemplate
        }
    }
}

public struct NethTokenizerLoader: TokenizerLoader, Sendable {
    public init() {}

    public func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        do {
            return HFTokenizerBridge(upstream: try await Tokenizers.AutoTokenizer.from(modelFolder: directory))
        } catch Tokenizers.TokenizerError.missingChatTemplate {
            throw MlxError.tokenizer("the model has no chat template")
        } catch {
            throw MlxError.tokenizer(error.localizedDescription)
        }
    }
}

public final class MlxEngine: @unchecked Sendable {
    private struct State {
        var container: ModelContainer?
        var summary: MlxModelSummary?
    }

    private let state = OSAllocatedUnfairLock(initialState: State())

    public init() {}

    // A small, bounded Metal cache keeps inference memory predictable on iPadOS.
    private static let metalCacheLimit = 32 * 1024 * 1024
    private var cacheConfigured = false

    private func configureMetalCache() {
        guard !cacheConfigured else { return }
        cacheConfigured = true
        Memory.cacheLimit = Self.metalCacheLimit
    }

    // Reads config.json without loading any weights; returns nil for
    // directories that do not look like MLX models.
    public static func summarize(directory: URL) -> MlxModelSummary? {
        struct Configuration: Decodable {
            let architectures: [String]?
            let modelType: String?
            let maxPositionEmbeddings: Int?

            enum CodingKeys: String, CodingKey {
                case architectures
                case modelType = "model_type"
                case maxPositionEmbeddings = "max_position_embeddings"
            }
        }
        let configurationURL = directory.appending(path: "config.json")
        guard let data = try? Data(contentsOf: configurationURL),
            let configuration = try? JSONDecoder().decode(Configuration.self, from: data) else {
            return nil
        }
        let weights = (try? FileManager.default.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: [.fileSizeKey]))?
            .filter { $0.pathExtension == "safetensors" }
            .reduce(Int64(0)) { total, url in
                total + Int64((try? url.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0)
            } ?? 0
        guard weights > 0 else { return nil }
        let context = configuration.maxPositionEmbeddings ?? 4096
        let architecture = configuration.architectures?.first
            ?? (configuration.modelType?.replacingOccurrences(of: "_", with: " ") ?? "MLX model")
        return MlxModelSummary(
            name: directory.lastPathComponent, architecture: architecture,
            contextLength: context, parameterBytes: weights)
    }

    /// Frees caches under memory pressure and keeps the model loaded.
    public var isOffloading: Bool { ExpertStorage.shared.status.active }

    public func trimMemory() {
        Memory.clearCache()
    }

    public func loadedSummary() -> MlxModelSummary? {
        state.withLock { $0.summary }
    }

    /// What the Hyperdrive engine did since the model loaded; nil without offload.
    public func hyperdriveStats() -> MlxHyperdriveStats? {
        ExpertStorage.shared.snapshot.map(MlxHyperdriveStats.init)
    }

    /// Reads every expert on storage once and compares each tensor with the
    /// checksums recorded for it.
    public func verifyExperts(progress: (@Sendable (Int, Int) -> Void)? = nil) async throws -> MlxVerification {
        MlxVerification(try ExpertStorage.shared.verifyExperts(progress: progress))
    }

    /// Computes expert `expert` of every projection of the loaded model
    /// three ways (see ``MlxProjectionDiagnosis``); for the engine check.
    public func diagnoseProjections(expert: Int = 0, rows: Int = 1) throws -> [MlxProjectionDiagnosis] {
        try ExpertStorage.shared.diagnoseProjections(expert: expert, rows: rows).map(MlxProjectionDiagnosis.init)
    }

    /// Loads a model. A mixture-of-experts model whose routed experts do not
    /// fit in memory keeps them on storage (Hyperdrive): the experts each
    /// token routes to are read into a segmented cache, the likely next ones
    /// are read ahead, and the expert biases stay resident.
    ///
    /// - Parameters:
    ///   - storage: when to keep the experts on storage
    ///   - cacheBytes: budget of the in-memory expert cache (0: everything the
    ///     resident weights leave free, above the engine's reserve)
    ///   - chunkBytes: experts stacked at once while prefilling (0: default)
    ///   - options: prefetch, I/O mode, checksum verification and cache policy
    public func load(
        directory: URL, storage: MlxStorageMode = .automatic,
        cacheBytes: Int64 = 0, chunkBytes: Int64 = 0, options: MlxHyperdriveOptions = HyperdriveOptions()
    ) async throws -> MlxModelSummary {
        let resolved = Self.summarize(directory: directory)
        guard var resolved else {
            throw MlxError.unsupportedModel("choose a folder with config.json and safetensors weights")
        }
        unload()
        configureMetalCache()
        ExpertStorage.shared.configure(
            mode: storage, cacheBytes: cacheBytes, chunkBytes: chunkBytes, options: options)
        let loaded: ModelContainer
        do {
            loaded = try await LLMModelFactory.shared.loadContainer(
                from: directory, using: NethTokenizerLoader())
        } catch let error as ExpertStorageError {
            ExpertStorage.shared.release()
            throw MlxError.unsupportedModel(error.localizedDescription)
        } catch let error as ModelFactoryError {
            ExpertStorage.shared.release()
            throw MlxError.unsupportedModel(error.localizedDescription)
        } catch {
            ExpertStorage.shared.release()
            throw error
        }
        let offload = ExpertStorage.shared.status
        if offload.active { resolved.storage = MlxStorageInfo(offload) }
        let summary = resolved
        state.withLock {
            $0.container = loaded
            $0.summary = summary
        }
        return summary
    }

    public func stream(history: [MlxMessage], instructions: String?, options: MlxGenerationOptions)
        -> AsyncThrowingStream<MlxEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let container = self.state.withLock { $0.container }
                    guard let container else { throw MlxError.noModel }
                    guard let last = history.last, last.role == .user else {
                        throw MlxError.emptyHistory
                    }

                    let parameters = GenerateParameters(
                        maxTokens: max(1, options.limit),
                        maxKVSize: max(512, options.context),
                        temperature: Float(options.temperature),
                        topP: Float(options.topP),
                        topK: options.topK)

                    let prior = history.dropLast().map { message in
                        Chat.Message(role: Chat.Message.Role(message.role), content: message.text)
                    }
                    let session = ChatSession(
                        container, instructions: instructions, history: Array(prior),
                        generateParameters: parameters)

                    let start = Date()
                    var tokens = 0
                    for try await generation in session.streamDetails(
                        to: [Chat.Message.user(last.text)])
                    {
                        switch generation {
                        case .chunk(let text):
                            tokens += 1
                            // A storage projection that failed stops the reply
                            // here rather than passing its NaN output off as tokens.
                            if let failure = ExpertStorage.shared.consumeFailure() { throw failure }
                            continuation.yield(.text(text))
                            continuation.yield(.progress(tokens: tokens, seconds: -start.timeIntervalSinceNow))
                        case .reasoning(let text):
                            tokens += 1
                            continuation.yield(.reasoning(text))
                            continuation.yield(.progress(tokens: tokens, seconds: -start.timeIntervalSinceNow))
                        case .info(let info):
                            let speed = info.generateTime > 0
                                ? Double(info.generationTokenCount) / info.generateTime
                                : 0
                            continuation.yield(
                                .finished(
                                    promptTokens: info.totalPromptTokenCount,
                                    outputTokens: info.generationTokenCount,
                                    tokensPerSecond: speed,
                                    hitLimit: info.stopReason == .length))
                        case .toolCall, .rejectedToolCall, .steering:
                            break
                        }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in
                task.cancel()
            }
        }
    }

    public func unload() {
        ExpertStorage.shared.release()
        state.withLock {
            $0.container = nil
            $0.summary = nil
        }
    }
}

extension Chat.Message.Role {
    public init(_ role: MlxRole) {
        switch role {
        case .user: self = .user
        case .assistant: self = .assistant
        case .system: self = .system
        }
    }
}
