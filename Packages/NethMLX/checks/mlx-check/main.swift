// End-to-end check of the MLX engine surface: weights, tokenizer, chat
// template and (when a Metal GPU is present) full streamed generations.
//
//   mlx-check <model-directory> [prompt]
//
// With MLX_CHECK_STORAGE=1 the model is loaded a second time with its
// experts kept on storage and must produce the same greedy reply as the
// resident model, token for token. MLX_CHECK_CHUNK_BYTES bounds the experts
// read at once during that run, which exercises the chunked prefill path.

import Foundation
import Metal
import NethMLX

let arguments = CommandLine.arguments
guard arguments.count >= 2 else {
    FileHandle.standardError.write("usage: mlx-check <model-directory> [prompt]\n".data(using: .utf8)!)
    exit(2)
}

let directory = URL(fileURLWithPath: arguments[1])
let prompt = arguments.count > 2 ? arguments[2] : "Name three colors and stop."
let environment = ProcessInfo.processInfo.environment
let checkStorage = environment["MLX_CHECK_STORAGE"] == "1"
let chunkBytes = Int64(environment["MLX_CHECK_CHUNK_BYTES"] ?? "") ?? 1_048_576
let hasGPU = MTLCreateSystemDefaultDevice() != nil

struct Reply {
    var text = ""
    var thought = ""
    var finished: (Int, Int, Double)?
}

func generate(_ engine: MlxEngine, greedy: Bool) async throws -> Reply {
    var reply = Reply()
    let options = MlxGenerationOptions(
        context: 4096, limit: greedy ? 160 : 96,
        temperature: greedy ? 0 : 0.6, topP: greedy ? 1 : 0.8, topK: greedy ? 0 : 20)
    let stream = engine.stream(
        history: [MlxMessage(role: .user, text: prompt)], instructions: nil, options: options)
    for try await event in stream {
        switch event {
        case .text(let chunk):
            reply.text += chunk
        case .reasoning(let piece):
            reply.thought += piece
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

do {
    guard let summary = MlxEngine.summarize(directory: directory) else {
        throw MlxError.unsupportedModel("not an MLX model directory")
    }
    print("model: \(summary.name) (\(summary.architecture), \(summary.parameterBytes) bytes, context \(summary.contextLength))")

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
        let offloadedEngine = MlxEngine()
        let offloaded = try await offloadedEngine.load(
            directory: directory, storage: .on, cacheBytes: 4 * chunkBytes, chunkBytes: chunkBytes)
        guard offloaded.storage.active else {
            throw MlxError.unsupportedModel("storage offload did not engage")
        }
        print("storage offload: \(offloaded.storage.projections) projections, "
            + "\(offloaded.storage.experts) experts, cold \(offloaded.storage.coldBytes >> 20) MB, "
            + "resident \(offloaded.storage.hotBytes >> 20) MB, chunks of \(chunkBytes >> 10) KB")
        let fromStorage = try await generate(offloadedEngine, greedy: true)
        offloadedEngine.unload()

        guard let (_, storageTokens, _) = fromStorage.finished, storageTokens > 0 else {
            throw MlxError.unsupportedModel("the storage-backed model generated no tokens")
        }
        report("storage run", fromStorage)
        guard fromStorage.text == resident.text, fromStorage.thought == resident.thought else {
            throw MlxError.unsupportedModel(
                "the storage-backed reply differs from the resident reply")
        }
        print("storage offload matched the resident model token for token")
    }
    exit(0)
} catch {
    FileHandle.standardError.write("mlx check failed: \(error)\n".data(using: .utf8)!)
    exit(1)
}
