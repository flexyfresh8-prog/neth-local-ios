// Test support: synthetic safetensors files of each supported architecture and
// a recording loader for the engine tests.

import Foundation
import XCTest
@testable import HyperdriveCore

/// Builds a safetensors file from named tensors, like a checkpoint would.
enum SafetensorsWriter {
    struct Tensor {
        let shape: [Int]
        let dtype: TensorDType
        let bytes: [UInt8]
    }

    /// Serializes tensors in the safetensors layout: 8-byte header length,
    /// JSON header, data.
    static func file(_ tensors: [(String, Tensor)]) -> Data {
        var entries: [String: Any] = [:]
        var data = Data()
        for (name, tensor) in tensors.sorted(by: { $0.0 < $1.0 }) {
            let start = data.count
            data.append(contentsOf: tensor.bytes)
            entries[name] = [
                "dtype": tensor.dtype.rawValue,
                "shape": tensor.shape,
                "data_offsets": [start, data.count],
            ]
        }
        let header = try! JSONSerialization.data(withJSONObject: entries, options: [.sortedKeys])
        var file = Data()
        var length = UInt64(header.count).littleEndian
        withUnsafeBytes(of: &length) { file.append(contentsOf: $0) }
        file.append(header)
        file.append(data)
        return file
    }

    static func file(_ tensors: [String: Tensor]) -> Data {
        file(tensors.map { (name: $0.key, tensor: $0.value) })
    }

    static func write(_ data: Data, to url: URL) throws {
        try data.write(to: url)
    }
}

/// A checkpoint in one safetensors file, with its header tensors.
struct Fixture {
    let url: URL
    let tensors: [String: SafetensorsWriter.Tensor]

    func store(mode: IOMode = .pread) throws -> WeightStore {
        try WeightStore(urls: [url], mode: mode)
    }
}

enum Fixtures {
    /// A one-block checkpoint with the given expert tensors.
    ///
    /// - Parameters:
    ///   - experts: routed experts of the block
    ///   - hidden: model width (gate/up input, down output)
    ///   - intermediate: expert width (gate/up output, down input)
    ///   - bits: nil for bf16 experts, else mxfp4-style packed uint32 with uint8 scales
    ///   - bias: expert projections with a layer bias
    ///   - block: module path of the expert block
    ///   - stacked: false stores one tensor per expert (Mixtral-style names)
    static func block(
        experts: Int = 8, hidden: Int = 128, intermediate: Int = 256, bits: Int? = 4,
        bias: [String] = [], block: String = "model.layers.0.mlp.switch_mlp", stacked: Bool = true,
        extra: [String: SafetensorsWriter.Tensor] = [:]
    ) -> Fixture {
        var tensors: [String: SafetensorsWriter.Tensor] = extra
        var seed: UInt32 = 7
        func make(_ projection: String, output: Int, input: Int) {
            seed &+= 13
            if stacked {
                if let bits {
                    let packed = input * bits / 32
                    tensors["\(block).\(projection).weight"] = .tensor([experts, output, packed], .uint32, seed: seed)
                    let groups = bits == 4 && input % 32 == 0 ? input / 32 : input / 64
                    tensors["\(block).\(projection).scales"] = .tensor(
                        [experts, output, groups], bits == 4 ? .uint8 : .float16, seed: seed &+ 1)
                    if bits == 2 {
                        tensors["\(block).\(projection).biases"] = .tensor([experts, output, groups], .float16, seed: seed &+ 2)
                    }
                } else {
                    tensors["\(block).\(projection).weight"] = .tensor([experts, output, input], .bfloat16, seed: seed)
                }
                if bias.contains(projection) {
                    tensors["\(block).\(projection).bias"] = .tensor([experts, output], .bfloat16, seed: seed &+ 3)
                }
            } else {
                // One tensor per expert lives under the parent of the
                // projections: "<parent>.experts.<i>.<projection>".
                let parent = block.split(separator: ".").dropLast().joined(separator: ".")
                for expert in 0 ..< experts {
                    let base = "\(parent).experts.\(expert).\(projection)"
                    if let bits {
                        tensors["\(base).weight"] = .tensor([output, input * bits / 32], .uint32, seed: seed &+ UInt32(expert))
                        tensors["\(base).scales"] = .tensor([output, input / 64], .float16, seed: seed &+ 100)
                    } else {
                        tensors["\(base).weight"] = .tensor([output, input], .bfloat16, seed: seed &+ UInt32(expert))
                    }
                    if bias.contains(projection) {
                        tensors["\(base).bias"] = .tensor([output], .bfloat16, seed: seed &+ 200)
                    }
                }
            }
        }
        make("gate_proj", output: intermediate, input: hidden)
        make("up_proj", output: intermediate, input: hidden)
        make("down_proj", output: hidden, input: intermediate)
        let file = SafetensorsWriter.file(tensors)
        let url = FileManager.default.temporaryDirectory.appending(path: "fixture-\(UUID().uuidString).safetensors")
        try! file.write(to: url)
        return Fixture(url: url, tensors: tensors)
    }

    /// The switch projections of a one-block model.
    static func descriptors(
        _ block: String = "model.layers.0.mlp.switch_mlp", experts: Int = 8, hidden: Int = 128,
        intermediate: Int = 256, bias: Bool = false
    ) -> [SwitchModuleDescriptor] {
        [
            SwitchModuleDescriptor(path: "\(block).gate_proj", inputDims: hidden, outputDims: intermediate, numExperts: experts, biasShape: bias ? [experts, intermediate] : nil),
            SwitchModuleDescriptor(path: "\(block).up_proj", inputDims: hidden, outputDims: intermediate, numExperts: experts, biasShape: bias ? [experts, intermediate] : nil),
            SwitchModuleDescriptor(path: "\(block).down_proj", inputDims: intermediate, outputDims: hidden, numExperts: experts, biasShape: bias ? [experts, hidden] : nil),
        ]
    }
}

/// Records loads, optionally with a delay so tests can observe in-flight reads.
final class RecordingLoader: ExpertLoader, @unchecked Sendable {
    struct Call: Equatable {
        let unit: ExpertUnit
        let speculative: Bool
    }

    private let lock = NSLock()
    private(set) var calls: [Call] = []
    var delay: TimeInterval = 0
    /// Units whose load throws.
    var failing: Set<ExpertUnit> = []
    /// Units whose speculative load throws (demand loads succeed).
    var failingSpeculative: Set<ExpertUnit> = []
    /// Body to run while "loading".
    var duringLoad: ((ExpertUnit) -> Void)?
    /// Barrier: when set, loads block until released.
    var gate: DispatchSemaphore?

    final class Payload {
        let unit: ExpertUnit
        init(_ unit: ExpertUnit) { self.unit = unit }
    }

    func load(_ unit: ExpertUnit, speculative: Bool) throws -> AnyObject {
        lock.lock()
        calls.append(Call(unit: unit, speculative: speculative))
        let fails = failing.contains(unit) || (speculative && failingSpeculative.contains(unit))
        lock.unlock()
        duringLoad?(unit)
        gate?.wait()
        if delay > 0 { Thread.sleep(forTimeInterval: delay) }
        if fails { throw StorageError.corrupt("unit \(unit)") }
        return Payload(unit)
    }

    var loadCount: Int {
        lock.withLock { calls.count }
    }

    func loads(of unit: ExpertUnit) -> [Call] {
        lock.withLock { calls.filter { $0.unit == unit } }
    }

    func reset() {
        lock.withLock { calls.removeAll() }
    }
}

extension SafetensorsWriter.Tensor {
    /// Deterministic bytes: expert and tensor specific, to detect misreads.
    static func pattern(count: Int, seed: UInt32) -> [UInt8] {
        var state = seed &* 2_654_435_761 &+ 1
        return (0 ..< count).map { _ in
            state = state &* 1_103_515_245 &+ 12_345
            return UInt8(truncatingIfNeeded: state >> 16)
        }
    }

    static func tensor(_ shape: [Int], _ dtype: TensorDType, seed: UInt32) -> SafetensorsWriter.Tensor {
        SafetensorsWriter.Tensor(
            shape: shape, dtype: dtype, bytes: pattern(count: shape.reduce(1, *) * dtype.byteSize, seed: seed))
    }
}
