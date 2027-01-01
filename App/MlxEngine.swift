import Foundation
import NethMLX

// When the MLX engine keeps the routed experts of a mixture-of-experts model
// on storage and reads back only the experts each token uses.
enum MlxStorageChoice: String, CaseIterable, Identifiable, Sendable {
    case automatic, on, off

    var id: Self { self }

    var title: String {
        switch self {
        case .automatic: "Automatic"
        case .on: "Always"
        case .off: "Off"
        }
    }

    var mode: MlxStorageMode {
        switch self {
        case .automatic: .automatic
        case .on: .on
        case .off: .off
        }
    }
}

// The MLX counterpart of LocalEngine: loads MLX-format models (a folder with
// config.json and safetensors weights) and streams replies through Metal.
// Checkpoints, shared Windows compute, vision and grammar tools stay with the
// llama.cpp engine; MLX serves plain and effort text chats.
final class MlxLocalEngine: @unchecked Sendable {
    private let runtime = MlxEngine()
    private var loadedURL: URL?

    static func summary(of directory: URL) -> MlxModelSummary? {
        MlxEngine.summarize(directory: directory)
    }

    var isOffloading: Bool { runtime.isOffloading }

    func trimMemory() {
        runtime.trimMemory()
    }

    func unload() {
        loadedURL = nil
        runtime.unload()
    }

    func stream(_ request: ModelRequest, settings: EngineSettings, stop: GenerationStop)
        -> AsyncThrowingStream<EngineEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    guard !stop.cancelled else {
                        continuation.yield(.finished(.stopped))
                        continuation.finish()
                        return
                    }
                    let model = settings.model
                    if self.loadedURL != model.url {
                        self.runtime.unload()
                        continuation.yield(.loading("MLX"))
                        var options = MlxHyperdriveOptions()
                        options.prefetch = settings.mlxPrefetch
                        options.verifyChecksums = settings.mlxVerify
                        let summary = try await self.runtime.load(
                            directory: model.url, storage: settings.mlxStorage.mode, options: options)
                        self.loadedURL = model.url
                        continuation.yield(.ready(self.profile(summary: summary, settings: settings)))
                    } else if let summary = self.runtime.loadedSummary() {
                        continuation.yield(.ready(self.profile(summary: summary, settings: settings)))
                    }

                    let reference = LocalEngine.referenceText(context: settings.context,
                                                              evidence: request.evidence,
                                                              recall: request.recall,
                                                              digest: request.digest,
                                                              instructions: request.instructions)
                    let history = request.history.map { message in
                        MlxMessage(role: Self.role(message.role),
                                   text: message.role == .assistant ? ReplyContinuation.visible(message.text) : message.text)
                    }
                    let thinking = settings.thinking && request.reasoning > 0 && request.prefix.isEmpty
                    let stream = self.runtime.stream(
                        history: history, instructions: reference.isEmpty ? nil : reference,
                        options: MlxGenerationOptions(
                            context: settings.context, limit: request.limit,
                            temperature: thinking ? 0.60 : 0.70,
                            topP: thinking ? 0.95 : 0.80, topK: 20))

                    var finish: ReplyFinish = .stopped
                    var openedThought = false
                    for try await event in stream {
                        if stop.cancelled { break }
                        switch event {
                        case .text(let piece):
                            if openedThought {
                                openedThought = false
                                continuation.yield(.text("\n</think>\n\n"))
                            }
                            continuation.yield(.text(piece))
                        case .reasoning(let piece):
                            if !openedThought {
                                openedThought = true
                                continuation.yield(.text("<think>\n"))
                            }
                            continuation.yield(.text(piece))
                        case .progress(let tokens, let seconds):
                            continuation.yield(.progress(tokens: tokens, seconds: seconds))
                        case .finished(let promptTokens, let outputTokens, _, let hitLimit):
                            if stop.cancelled {
                                finish = .stopped
                            } else if hitLimit {
                                finish = .outputLimit
                            } else {
                                finish = .complete
                            }
                            if promptTokens + outputTokens >= settings.context {
                                finish = .contextLimit
                            }
                        }
                    }
                    if stop.cancelled { finish = .stopped }
                    continuation.yield(.finished(finish))
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { termination in
                if case .cancelled = termination {
                    stop.request()
                    task.cancel()
                }
            }
        }
    }

    private func profile(summary: MlxModelSummary, settings: EngineSettings) -> RuntimeProfile {
        let storage = summary.storage
        let cache: String
        if storage.active {
            var detail = "Hyperdrive · \(storage.experts) experts"
            if storage.prefetch { detail += " · prefetch" }
            if let stats = self.runtime.hyperdriveStats(), stats.hits + stats.misses > 0 {
                detail += String(
                    format: " · %.0f%% cache", stats.hitRate * 100)
            }
            cache = detail
        } else {
            cache = "GPU"
        }
        return RuntimeProfile(
            backend: storage.active ? "MLX Hyperdrive" : "MLX",
            context: min(settings.context, summary.contextLength),
            cache: cache)
    }

    private static func role(_ role: ChatMessage.Role) -> MlxRole {
        MlxRole(rawValue: role.rawValue) ?? .user
    }
}
