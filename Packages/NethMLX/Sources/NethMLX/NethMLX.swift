// NethMLX -- the MLX inference surface for Neth Local.
//
// The app never imports MLX directly: it talks to MlxEngine, which wraps
// mlx-swift's prebuilt frameworks, the vendored mlx-swift-lm libraries
// (model loading, chat sessions, KV cache, generation) and the Hugging Face
// tokenizer.

import Foundation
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
/// the experts each token uses are read back.
public struct MlxStorageInfo: Sendable, Equatable {
    public let active: Bool
    public let projections: Int
    public let experts: Int
    /// Expert tensors left on storage.
    public let coldBytes: Int64
    /// Tensors read into memory.
    public let hotBytes: Int64
    /// Budget of the in-memory cache for recently used experts.
    public let cacheBytes: Int64

    public static let inactive = MlxStorageInfo(
        active: false, projections: 0, experts: 0, coldBytes: 0, hotBytes: 0, cacheBytes: 0)
}

/// When the MLX engine keeps the routed experts of a model on storage.
public typealias MlxStorageMode = ExpertStorageMode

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
    public func trimMemory() {
        ExpertStorage.shared.trim()
        Memory.clearCache()
    }

    public func loadedSummary() -> MlxModelSummary? {
        state.withLock { $0.summary }
    }

    /// Loads a model. A mixture-of-experts model whose routed experts do not
    /// fit in memory keeps them on storage, reading back the experts each
    /// token routes to.
    ///
    /// - Parameters:
    ///   - storage: when to keep the experts on storage
    ///   - cacheBytes: budget of the in-memory expert cache (0: automatic)
    ///   - chunkBytes: experts read at once while prefilling (0: automatic)
    public func load(
        directory: URL, storage: MlxStorageMode = .automatic,
        cacheBytes: Int64 = 0, chunkBytes: Int64 = 0
    ) async throws -> MlxModelSummary {
        let resolved = Self.summarize(directory: directory)
        guard var resolved else {
            throw MlxError.unsupportedModel("choose a folder with config.json and safetensors weights")
        }
        unload()
        configureMetalCache()
        ExpertStorage.shared.configure(mode: storage, cacheBytes: cacheBytes, chunkBytes: chunkBytes)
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
        if offload.active {
            resolved.storage = MlxStorageInfo(
                active: true, projections: offload.projections, experts: offload.experts,
                coldBytes: offload.coldBytes, hotBytes: offload.hotBytes, cacheBytes: offload.cacheBytes)
        }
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
