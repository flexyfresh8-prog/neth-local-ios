// End-to-end check of the MLX engine surface: weights, tokenizer, chat
// template and (when a Metal GPU is present, which GitHub's macOS runners do
// not provide) a full streamed generation.
//
//   mlx-check <model-directory> [prompt]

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
let hasGPU = MTLCreateSystemDefaultDevice() != nil

do {
    guard let summary = MlxEngine.summarize(directory: directory) else {
        throw MlxError.unsupportedModel("not an MLX model directory")
    }
    print("model: \(summary.name) (\(summary.architecture), \(summary.parameterBytes) bytes, context \(summary.contextLength))")

    if !hasGPU {
        // GitHub's macOS runners have no Metal device, so generation cannot
        // run there. Verify everything that does not need the GPU: the
        // tokenizer bridge, chat template and the config-driven model summary.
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

    var text = ""
    var thought = ""
    var finished: (Int, Int, Double)?
    let stream = engine.stream(
        history: [MlxMessage(role: .user, text: prompt)], instructions: nil,
        options: MlxGenerationOptions(context: 2048, limit: 96, temperature: 0.6, topP: 0.8, topK: 20))
    for try await event in stream {
        switch event {
        case .text(let chunk):
            text += chunk
            FileHandle.standardError.write(chunk.data(using: .utf8)!)
        case .reasoning(let piece):
            thought += piece
            FileHandle.standardError.write(piece.data(using: .utf8)!)
        case .progress(let tokens, let seconds):
            print("progress: \(tokens) tokens in \(String(format: "%.2f", seconds))s")
        case .finished(let promptTokens, let outputTokens, let tokensPerSecond, _):
            finished = (promptTokens, outputTokens, tokensPerSecond)
        }
    }

    engine.unload()

    guard let (promptTokens, outputTokens, speed) = finished, outputTokens > 0 else {
        throw MlxError.unsupportedModel("the model generated no tokens")
    }
    // A thinking model can spend its whole budget reasoning before answering.
    let output = (text + thought).trimmingCharacters(in: .whitespacesAndNewlines)
    guard output.count >= 2 else {
        throw MlxError.unsupportedModel("the model generated no text")
    }
    let trimmed = text.isEmpty ? thought : text
    print()
    print("mlx check passed: \(promptTokens) prompt tokens, \(outputTokens) generated, \(String(format: "%.2f", speed)) tok/s")
    print("reply: \(trimmed.prefix(160))")
    exit(0)
} catch {
    FileHandle.standardError.write("mlx check failed: \(error)\n".data(using: .utf8)!)
    exit(1)
}
