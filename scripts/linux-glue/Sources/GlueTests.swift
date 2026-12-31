// End-to-end check of the storage glue against MLX on this machine's device:
// the C reader vtable, the lazy expert loads, the per-expert decode path, the
// chunked prefill path, the resident biases and checksum verification -- each
// compared with a resident module holding the same tensors, which is what the
// regular loader installs. Runs wherever MLX runs (Linux CPU here, Metal in
// the app); it needs no Metal.

import XCTest

import HyperdriveCore
@testable import HyperdriveGlue
import MLX
import MLXNN

// MARK: - Fixtures

/// Deterministic pseudo-random bytes: a misread shows up as a mismatch.
struct Random {
    private var state: UInt32
    init(_ seed: UInt32) { state = seed &* 2_654_435_761 &+ 1 }
    mutating func byte() -> UInt8 {
        state = state &* 1_103_515_245 &+ 12_345
        return UInt8(truncatingIfNeeded: state >> 16)
    }
    mutating func bytes(_ count: Int) -> [UInt8] {
        [UInt8](unsafeUninitializedCapacity: count) { buffer, size in
            for index in 0 ..< count { buffer[index] = byte() }
            size = count
        }
    }
    mutating func unit() -> Float { Float(byte()) / 255 }
}

func littleEndian(_ value: Float) -> [UInt8] {
    var value = value
    return withUnsafeBytes(of: &value) { Array($0) }
}

/// The bytes of a float16 value, truncated toward zero.
func float16Bytes(_ value: Float) -> [UInt8] {
    var value = value
    let bits: UInt32 = withUnsafeBytes(of: &value) { $0.load(as: UInt32.self) }
    let sign = (bits >> 16) & 0x8000
    let biased = Int32((bits >> 23) & 0xFF) - 127 - 15
    let exponent = min(30, max(1, biased))
    let mantissa = (bits >> 13) & 0x3FF
    let encoded = UInt16(sign | UInt32(exponent) << 10 | mantissa).littleEndian
    return withUnsafeBytes(of: encoded) { Array($0) }
}

/// A float32 as bfloat16 bytes: its top 16 bits.
func bf16(_ value: Float) -> [UInt8] {
    let bytes = littleEndian(value)
    return [bytes[2], bytes[3]]
}

struct Tensor {
    let shape: [Int]
    let dtype: String
    let bytes: [UInt8]
}

func safetensors(_ tensors: [String: Tensor]) throws -> Data {
    var entries: [String: Any] = [:]
    var data = Data()
    for (name, tensor) in tensors.sorted(by: { $0.key < $1.key }) {
        let start = data.count
        data.append(contentsOf: tensor.bytes)
        entries[name] = ["dtype": tensor.dtype, "shape": tensor.shape, "data_offsets": [start, data.count]]
    }
    let header = try JSONSerialization.data(withJSONObject: entries, options: [.sortedKeys])
    var file = Data()
    var length = UInt64(header.count).littleEndian
    withUnsafeBytes(of: &length) { file.append(contentsOf: $0) }
    file.append(header)
    file.append(data)
    return file
}

enum ExpertQuantization: Equatable {
    /// bf16 experts
    case dense
    /// affine bits (group 64) with float16 scales and biases
    case affine(bits: Int)
    /// mxfp4: uint8 scales, no quantization biases
    case mxfp4
}

struct Spec {
    let name: String
    let experts: Int
    let hidden: Int
    let intermediate: Int
    let quantization: ExpertQuantization
    /// One stacked tensor per projection, or one tensor per expert.
    let stacked: Bool
    /// Projections whose checkpoint carries a bias.
    let biases: [String]
    /// Whether the model's projections apply a bias.
    let biasInModel: Bool
}

let block = "model.layers.0.mlp.experts"

/// Per-expert tensors of one projection, in expert order.
func expertTensors(
    _ quantization: ExpertQuantization, output: Int, input: Int, random: inout Random
) -> [String: Tensor] {
    var result: [String: Tensor] = [:]
    switch quantization {
    case .dense:
        var bytes: [UInt8] = []
        for _ in 0 ..< output * input { bytes.append(contentsOf: bf16(-0.5 + random.unit())) }
        result["weight"] = Tensor(shape: [output, input], dtype: "BF16", bytes: bytes)
    case .affine(let bits):
        let packed = input * bits / 32
        result["weight"] = Tensor(shape: [output, packed], dtype: "U32", bytes: random.bytes(output * packed * 4))
        let groups = input / 64
        var scales: [UInt8] = []
        var biases: [UInt8] = []
        for _ in 0 ..< output * groups {
            scales.append(contentsOf: float16Bytes(0.004 + 0.004 * random.unit()))
            biases.append(contentsOf: float16Bytes(-0.5 + random.unit()))
        }
        result["scales"] = Tensor(shape: [output, groups], dtype: "F16", bytes: scales)
        result["biases"] = Tensor(shape: [output, groups], dtype: "F16", bytes: biases)
    case .mxfp4:
        let packed = input * 4 / 32
        result["weight"] = Tensor(shape: [output, packed], dtype: "U32", bytes: random.bytes(output * packed * 4))
        result["scales"] = Tensor(shape: [output, input / 32], dtype: "U8", bytes: random.bytes(output * input / 32))
    }
    return result
}

func stacked(_ tensors: [Tensor]) -> Tensor {
    Tensor(
        shape: [tensors.count] + tensors[0].shape, dtype: tensors[0].dtype,
        bytes: tensors.reduce(into: []) { $0.append(contentsOf: $1.bytes) })
}

func fixture(_ spec: Spec) throws -> URL {
    var tensors: [String: Tensor] = [:]
    var random = Random(7)
    let shapes: [(String, Int, Int)] = [
        ("gate_proj", spec.intermediate, spec.hidden),
        ("up_proj", spec.intermediate, spec.hidden),
        ("down_proj", spec.hidden, spec.intermediate),
    ]
    for (name, output, input) in shapes {
        var perExpert: [[String: Tensor]] = []
        for _ in 0 ..< spec.experts {
            perExpert.append(expertTensors(spec.quantization, output: output, input: input, random: &random))
        }
        if spec.stacked {
            for kind in ["weight", "scales", "biases"] where perExpert[0][kind] != nil {
                tensors["\(block).\(name).\(kind)"] = stacked(perExpert.map { $0[kind]! })
            }
        } else {
            for (expert, tensors_) in perExpert.enumerated() {
                for (kind, tensor) in tensors_ {
                    tensors["\(block).\(expert).\(name).\(kind)"] = tensor
                }
            }
        }
        if spec.biases.contains(name) {
            var bytes: [UInt8] = []
            for _ in 0 ..< spec.experts * output { bytes.append(contentsOf: bf16(-0.25 + 0.5 * random.unit())) }
            if spec.stacked {
                tensors["\(block).\(name).bias"] = Tensor(shape: [spec.experts, output], dtype: "BF16", bytes: bytes)
            } else {
                for expert in 0 ..< spec.experts {
                    tensors["\(block).\(expert).\(name).bias"] = Tensor(
                        shape: [output], dtype: "BF16", bytes: Array(bytes[expert * output * 2 ..< (expert + 1) * output * 2]))
                }
            }
        }
    }
    let directory = FileManager.default.temporaryDirectory.appending(path: "glue-\(UUID().uuidString)", directoryHint: .isDirectory)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    let url = directory.appending(path: "model.safetensors")
    try safetensors(tensors).write(to: url)
    // The architecture follows the model type: GPT-OSS applies expert biases,
    // Qwen3-MoE does not.
    let modelType = spec.biasInModel ? "gpt_oss" : "qwen3_moe"
    try JSONSerialization.data(withJSONObject: ["model_type": modelType]).write(
        to: directory.appending(path: "config.json"))
    return url
}

// MARK: - A model with switch projections

final class Experts: Module {
    @ModuleInfo(key: "gate_proj") var gate: SwitchLinear
    @ModuleInfo(key: "up_proj") var up: SwitchLinear
    @ModuleInfo(key: "down_proj") var down: SwitchLinear

    init(hidden: Int, intermediate: Int, experts: Int, bias: Bool) {
        _gate.wrappedValue = SwitchLinear(inputDims: hidden, outputDims: intermediate, numExperts: experts, bias: bias)
        _up.wrappedValue = SwitchLinear(inputDims: hidden, outputDims: intermediate, numExperts: experts, bias: bias)
        _down.wrappedValue = SwitchLinear(inputDims: intermediate, outputDims: hidden, numExperts: experts, bias: bias)
        super.init()
    }

    var projections: [(String, SwitchLinear)] { [("gate_proj", gate), ("up_proj", up), ("down_proj", down)] }
}

final class MLP: Module {
    @ModuleInfo(key: "experts") var experts: Experts
    init(_ experts: Experts) {
        _experts.wrappedValue = experts
        super.init()
    }
}

final class Layer: Module {
    @ModuleInfo(key: "mlp") var mlp: MLP
    init(_ mlp: MLP) {
        _mlp.wrappedValue = mlp
        super.init()
    }
}

final class Inner: Module {
    let layers: [Layer]
    init(_ layers: [Layer]) {
        self.layers = layers
        super.init()
    }
}

final class FakeModel: BaseLanguageModel {
    @ModuleInfo(key: "model") var model: Inner
    init(_ inner: Inner) {
        _model.wrappedValue = inner
        super.init()
    }
}

func makeModel(_ spec: Spec) -> FakeModel {
    FakeModel(Inner([Layer(MLP(Experts(
        hidden: spec.hidden, intermediate: spec.intermediate, experts: spec.experts,
        bias: spec.biasInModel)))]))
}

// MARK: - Reference: the resident modules the regular loader installs

func reference(_ spec: Spec, url: URL) throws -> [String: SwitchLinear] {
    let tensors = try MLX.loadArrays(url: url)
    var result: [String: SwitchLinear] = [:]
    for (name, output, inputDims) in [("gate_proj", spec.intermediate, spec.hidden), ("up_proj", spec.intermediate, spec.hidden), ("down_proj", spec.hidden, spec.intermediate)] {
        let weight: MLXArray
        let scales: MLXArray?
        let biases: MLXArray?
        if spec.stacked {
            weight = tensors["\(block).\(name).weight"]!
            scales = tensors["\(block).\(name).scales"]
            biases = tensors["\(block).\(name).biases"]
        } else {
            weight = MLX.stacked((0 ..< spec.experts).map { tensors["\(block).\($0).\(name).weight"]! })
            scales = tensors["\(block).0.\(name).scales"].map { _ in
                MLX.stacked((0 ..< spec.experts).map { tensors["\(block).\($0).\(name).scales"]! })
            }
            biases = tensors["\(block).0.\(name).biases"].map { _ in
                MLX.stacked((0 ..< spec.experts).map { tensors["\(block).\($0).\(name).biases"]! })
            }
        }
        // Without a checkpoint bias the regular loader leaves the module's
        // own zero bias (or none) in place.
        let perExpertBias = tensors["\(block).0.\(name).bias"].map { _ in
            MLX.stacked((0 ..< spec.experts).map { tensors["\(block).\($0).\(name).bias"]! })
        }
        let bias = tensors["\(block).\(name).bias"] ?? perExpertBias
            ?? (spec.biasInModel ? MLXArray.zeros([spec.experts, output]) : nil)
        switch spec.quantization {
        case .dense:
            result[name] = SwitchLinear(
                inputDims: inputDims, outputDims: output, numExperts: spec.experts, weight: weight, bias: bias)
        case .affine(let bits):
            result[name] = QuantizedSwitchLinear(
                inputDims: inputDims, outputDims: output, numExperts: spec.experts, groupSize: 64, bits: bits,
                mode: .affine, weight: weight, scales: scales!, biases: biases, bias: bias)
        case .mxfp4:
            result[name] = QuantizedSwitchLinear(
                inputDims: inputDims, outputDims: output, numExperts: spec.experts, groupSize: 32, bits: 4,
                mode: .mxfp4, weight: weight, scales: scales!, biases: biases, bias: bias)
        }
    }
    return result
}

func resident(_ spec: Spec, url: URL) throws -> FakeModel {
    let modules = try reference(spec, url: url)
    let model = makeModel(spec)
    model.update(modules: ModuleChildren.unflattened(modules.map { ("\(block).\($0.key)", $0.value) }))
    return model
}

/// The dense reference, without MLX's gather matmul (the CPU backend only
/// gathers float32): one matmul per route, over the checkpoint's tensor.
final class DenseExpectation {
    let tensors: [String: MLXArray]
    init(url: URL) throws { tensors = try MLX.loadArrays(url: url) }

    func output(_ name: String, spec: Spec, x: MLXArray, indices: MLXArray) -> MLXArray {
        let ids = indices.flattened().asType(.uint32).asArray(UInt32.self)
        let topK = indices.shape.last ?? 1
        var bias: MLXArray?
        let weight: MLXArray
        if spec.stacked {
            weight = tensors["\(block).\(name).weight"]!
            bias = tensors["\(block).\(name).bias"]
        } else {
            weight = MLX.stacked((0 ..< spec.experts).map { tensors["\(block).\($0).\(name).weight"]! })
            bias = tensors["\(block).0.\(name).bias"].map { _ in
                MLX.stacked((0 ..< spec.experts).map { tensors["\(block).\($0).\(name).bias"]! })
            }
        }
        let rows = x.reshaped([-1, x.dim(-1)])
        var outputs: [MLXArray] = []
        for (route, id) in ids.enumerated() {
            let expert = min(spec.experts - 1, Int(id))
            var y = MLX.take(rows, MLXArray([route / topK]), axis: 0).matmul(weight[expert].swappedAxes(-1, -2))
            if let bias { y = y + bias[expert] }
            outputs.append(y)
        }
        return MLX.concatenated(outputs, axis: 0).reshaped(indices.shape + [1, weight.dim(1)])
    }
}

// MARK: - Comparison

func maximumDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
    guard a.shape == b.shape else { return .infinity }
    let left = a.asType(.float32).flattened().asArray(Float.self)
    let right = b.asType(.float32).flattened().asArray(Float.self)
    return zip(left, right).reduce(0) { max($0, abs($1.0 - $1.1)) }
}

struct Routes {
    let tokens: Int
    let topK: Int
}

/// Routes every token to `topK` distinct experts, sorted per token (the order
/// a sorted prefill presents them in).
func indices(_ routes: Routes, experts: Int) -> MLXArray {
    var random = Random(UInt32(truncatingIfNeeded: routes.tokens * 31 + routes.topK))
    var ids: [UInt32] = []
    for _ in 0 ..< routes.tokens {
        var chosen = Set<UInt32>()
        while chosen.count < routes.topK {
            chosen.insert(UInt32(Int(random.unit() * Float(experts)) % experts))
        }
        ids.append(contentsOf: chosen.sorted())
    }
    return MLXArray(ids.map(Int.init)).asType(.uint32).reshaped([routes.tokens, routes.topK])
}

func input(_ tokens: Int, width: Int) -> MLXArray {
    var random = Random(UInt32(truncatingIfNeeded: tokens * width))
    var bytes: [UInt8] = []
    for _ in 0 ..< tokens * width { bytes.append(contentsOf: bf16(-1 + 2 * random.unit())) }
    return MLXArray(Data(bytes), [tokens, 1, 1, width], dtype: .bfloat16)
}

func compare(
    _ spec: Spec, model: FakeModel, reference: FakeModel?, dense: DenseExpectation?, routes: Routes, label: String,
    file: StaticString = #filePath, line: UInt = #line
) {
    let expected = reference?.model.layers[0].mlp.experts
    let idx = indices(routes, experts: spec.experts)
    let widths = ["gate_proj": spec.hidden, "up_proj": spec.hidden, "down_proj": spec.intermediate]
    for (name, storage_) in model.model.layers[0].mlp.experts.projections {
        let x = input(routes.tokens, width: widths[name]!)
        let got = storage_.callAsFunction(x, idx, sortedIndices: false)
        let wanted: MLXArray
        if let dense {
            wanted = dense.output(name, spec: spec, x: x, indices: idx)
        } else {
            wanted = expected!.projections.first { $0.0 == name }!.1.callAsFunction(x, idx, sortedIndices: false)
        }
        let difference = maximumDifference(got, wanted)
        XCTAssertEqual(got.shape, wanted.shape, "\(spec.name) \(name) \(label)", file: file, line: line)
        XCTAssertLessThan(difference, 0.05, "\(spec.name) \(name) \(label): outputs differ", file: file, line: line)
        XCTAssertTrue(difference.isFinite, "\(spec.name) \(name) \(label): NaN output", file: file, line: line)
        // The model gather-sorts any call with 64 routes or more (gatherSort:
        // x flattened to [routes, 1, inputs] and gathered in expert-sorted
        // order): x then has one row per route and the router output is flat.
        // The resident module receives the same call.
        if routes.tokens * routes.topK >= 64, let reference {
            let expertIds = idx.flattened().asType(.uint32).asArray(UInt32.self)
            let order = (0 ..< expertIds.count).sorted { (expertIds[$0], $0) < (expertIds[$1], $1) }
            let sortedX = MLX.take(
                x.reshaped([-1, widths[name]!]), MLXArray(order.map { UInt32($0 / routes.topK) }), axis: 0
            ).reshaped([expertIds.count, 1, widths[name]!])
            let sortedIdx = MLXArray(order.map { Int(expertIds[$0]) })
            let sortedGot = storage_.callAsFunction(sortedX, sortedIdx, sortedIndices: true)
            let sortedWanted = reference.model.layers[0].mlp.experts.projections.first { $0.0 == name }!.1
                .callAsFunction(sortedX, sortedIdx, sortedIndices: true)
            let sortedDifference = maximumDifference(sortedGot, sortedWanted)
            XCTAssertEqual(
                sortedGot.shape, sortedWanted.shape, "\(spec.name) \(name) \(label), sorted", file: file, line: line)
            XCTAssertLessThan(
                sortedDifference, 0.05, "\(spec.name) \(name) \(label), sorted: outputs differ", file: file,
                line: line)
            XCTAssertTrue(sortedDifference.isFinite, "\(spec.name) \(name) \(label), sorted: NaN output", file: file, line: line)
        }
    }
    XCTAssertNil(ExpertStorage.shared.consumeFailure(), "\(spec.name) \(label): a projection failed", file: file, line: line)
}

// MARK: - Tests

final class GlueTests: XCTestCase {
    private var fixtures: [URL] = []

    override func tearDown() {
        for url in fixtures { try? FileManager.default.removeItem(at: url.deletingLastPathComponent()) }
        fixtures.removeAll()
        ExpertStorage.shared.release()
        super.tearDown()
    }

    private func write(_ spec: Spec) throws -> URL {
        let url = try fixture(spec)
        fixtures.append(url)
        return url
    }

    private func offload(_ spec: Spec, url: URL, model: FakeModel, verify: Bool = true) throws {
        var options = HyperdriveOptions()
        options.verifyChecksums = verify
        // Decode and batch below go one matmul per expert, the long prompt
        // through the stacked gather; the engine's default is the same.
        options.perExpertLimit = 32
        ExpertStorage.shared.configure(mode: .on, chunkBytes: 3 * 1024, options: options)
        let namespaces = try ExpertStorage.shared.prepare(model: model, urls: [url], quantizing: false)
        XCTAssertFalse(namespaces.isEmpty)
        try ExpertStorage.shared.apply([:], quantization: nil, to: model)
        let status = ExpertStorage.shared.status
        XCTAssertTrue(status.active)
        XCTAssertEqual(status.architecture, spec.biasInModel ? "gpt-oss" : "qwen3-moe")
        XCTAssertEqual(status.projections, 3)
        XCTAssertEqual(status.biasBytes, spec.biases.reduce(0) { total, name in
            let outputs = name == "down_proj" ? spec.hidden : spec.intermediate
            return total + Int64(spec.experts * outputs * 2)
        })
    }

    private func run(_ spec: Spec) throws {
        let url = try write(spec)
        let model = makeModel(spec)
        try offload(spec, url: url, model: model)
        let dense = spec.quantization == .dense ? try DenseExpectation(url: url) : nil
        let reference = dense == nil ? try resident(spec, url: url) : nil
        // Decode: one token, four experts, the per-expert path.
        compare(spec, model: model, reference: reference, dense: dense, routes: Routes(tokens: 1, topK: 4), label: "decode")
        compare(spec, model: model, reference: reference, dense: dense, routes: Routes(tokens: 1, topK: 8), label: "decode every expert")
        // Several tokens: still few distinct experts, still one matmul each.
        compare(spec, model: model, reference: reference, dense: dense, routes: Routes(tokens: 5, topK: 4), label: "batch")
        // A long prompt: chunks of three experts (3 KB of chunk budget).
        compare(spec, model: model, reference: reference, dense: dense, routes: Routes(tokens: 300, topK: 8), label: "prefill")
        let snapshot = ExpertStorage.shared.snapshot
        XCTAssertGreaterThan(snapshot?.ssdReads ?? 0, 0, "the experts were read from storage")
        XCTAssertNil(ExpertStorage.shared.consumeFailure())
    }

    func testStackedAffine4BitWithBiases() throws {
        try run(Spec(
            name: "stacked affine 4-bit", experts: 8, hidden: 128, intermediate: 256, quantization: .affine(bits: 4),
            stacked: true, biases: ["gate_proj", "up_proj", "down_proj"], biasInModel: true))
    }

    func testStackedBFloat16WithBiases() throws {
        try run(Spec(
            name: "stacked bf16", experts: 8, hidden: 128, intermediate: 256, quantization: .dense,
            stacked: true, biases: ["gate_proj", "up_proj", "down_proj"], biasInModel: true))
    }

    func testPerExpertAffine4Bit() throws {
        try run(Spec(
            name: "per-expert affine 4-bit", experts: 8, hidden: 128, intermediate: 256, quantization: .affine(bits: 4),
            stacked: false, biases: ["gate_proj", "up_proj", "down_proj"], biasInModel: true))
    }

    func testPerExpertBFloat16WithoutBias() throws {
        try run(Spec(
            name: "per-expert bf16", experts: 8, hidden: 128, intermediate: 256, quantization: .dense,
            stacked: false, biases: [], biasInModel: false))
    }

    func testStackedMxFP4WithBiases() throws {
        try run(Spec(
            name: "stacked mxfp4", experts: 8, hidden: 128, intermediate: 256, quantization: .mxfp4,
            stacked: true, biases: ["gate_proj", "up_proj", "down_proj"], biasInModel: true))
    }

    func testZeroBiasWhenTheModelAppliesOneAndTheCheckpointHasNone() throws {
        try run(Spec(
            name: "stacked bf16 zero bias", experts: 8, hidden: 128, intermediate: 256, quantization: .dense,
            stacked: true, biases: [], biasInModel: true))
    }

    func testReaderRejectsAFileThatEndsInsideAnExpert() throws {
        let spec = Spec(
            name: "truncated", experts: 4, hidden: 64, intermediate: 64, quantization: .affine(bits: 4),
            stacked: true, biases: [], biasInModel: false)
        let url = try write(spec)
        let store = try WeightStore(urls: [url], mode: .pread)
        let plan = try ExpertPlanner.plan(PlanInput(
            tensors: store.tensors,
            descriptors: [
                SwitchModuleDescriptor(path: "\(block).gate_proj", inputDims: 64, outputDims: 64, numExperts: 4, biasShape: nil),
                SwitchModuleDescriptor(path: "\(block).up_proj", inputDims: 64, outputDims: 64, numExperts: 4, biasShape: nil),
                SwitchModuleDescriptor(path: "\(block).down_proj", inputDims: 64, outputDims: 64, numExperts: 4, biasShape: nil),
            ],
            quantizing: false, modelBytes: Int64(try Data(contentsOf: url).count), architectureHint: "mixtral"))
        let loader = MLXExpertLoader(store: store, plan: plan, checksums: nil)
        XCTAssertNoThrow(try loader.load(ExpertUnit(group: 0, expert: 3), speculative: false))
        // The file shrinks under the open descriptors: reads fall short.
        XCTAssertEqual(truncate(url.path, 100), 0)
        // Whichever tensor crosses the cut is the one the read falls short of.
        XCTAssertThrowsError(try loader.load(ExpertUnit(group: 0, expert: 3), speculative: false)) { error in
            guard case StorageError.shortRead(let detail) = error else { return XCTFail("\(error)") }
            XCTAssertTrue(detail.contains("while reading"), detail)
        }
        // MLX keeps a failed task's error on its stream until the next
        // evaluation checks it: the failed read must not leave its error
        // behind for an evaluation that has no handler.
        let one = MLXArray.ones([1], dtype: .uint8)
        XCTAssertNoThrow(try withError { MLX.eval([MLX.add(one, one, stream: StreamOrDevice.cpu)]) })
    }

    func testLoaderVerifiesChecksumsAndDetectsACorruptedExpert() throws {
        let spec = Spec(
            name: "verify", experts: 4, hidden: 64, intermediate: 64, quantization: .affine(bits: 4),
            stacked: true, biases: ["gate_proj", "up_proj", "down_proj"], biasInModel: true)
        let url = try write(spec)
        let store = try WeightStore(urls: [url], mode: .pread)
        let plan = try ExpertPlanner.plan(PlanInput(
            tensors: store.tensors,
            descriptors: [
                SwitchModuleDescriptor(path: "\(block).gate_proj", inputDims: 64, outputDims: 64, numExperts: 4, biasShape: [4, 64]),
                SwitchModuleDescriptor(path: "\(block).up_proj", inputDims: 64, outputDims: 64, numExperts: 4, biasShape: [4, 64]),
                SwitchModuleDescriptor(path: "\(block).down_proj", inputDims: 64, outputDims: 64, numExperts: 4, biasShape: [4, 64]),
            ],
            quantizing: false, modelBytes: Int64(try Data(contentsOf: url).count), architectureHint: "gpt_oss"))
        let index = try ExpertChecksums.build(store, plan)
        let verified = MLXExpertLoader(store: store, plan: plan, checksums: index)
        let unit = ExpertUnit(group: 0, expert: 2)
        XCTAssertNoThrow(try verified.load(unit, speculative: true))
        // One flipped weight byte of that expert: the read differs from the index.
        let tensors = plan.unitTensors(unit)
        var bytes = [UInt8](try Data(contentsOf: url))
        bytes[Int(tensors[0].info.range.offset + 9)] ^= 0x5A
        try Data(bytes).write(to: url)
        XCTAssertThrowsError(try verified.load(unit, speculative: false)) { error in
            guard case StorageError.corrupt(let detail) = error else { return XCTFail("\(error)") }
            XCTAssertTrue(detail.contains("differs from its recorded checksum"), detail)
        }
        // An expert whose bytes were not touched still verifies.
        XCTAssertNoThrow(try verified.load(ExpertUnit(group: 0, expert: 3), speculative: true))
    }

    func testProjectionFailureIsRecordedAndYieldsNaN() throws {
        let spec = Spec(
            name: "nan", experts: 2, hidden: 64, intermediate: 32, quantization: .dense,
            stacked: true, biases: [], biasInModel: false)
        let url = try write(spec)
        let model = makeModel(spec)
        try offload(spec, url: url, model: model, verify: false)
        // The file shrinks under the open descriptors: the next demand of an
        // uncached expert reads short.
        XCTAssertEqual(truncate(url.path, 100), 0)
        ExpertStorage.shared.evictCache()
        let layer = model.model.layers[0].mlp.experts.gate
        let x = MLXArray.zeros([1, 1, 1, 64], dtype: .bfloat16)
        let output = layer.callAsFunction(x, MLXArray([UInt32(1)]).reshaped([1, 1]))
        let values = output.asType(.float32).flattened().asArray(Float.self)
        XCTAssertTrue(values.allSatisfy { $0.isNaN })
        let failure = ExpertStorage.shared.consumeFailure()
        XCTAssertNotNil(failure)
        XCTAssertNil(ExpertStorage.shared.consumeFailure(), "the failure is cleared by the first read")
    }
}

