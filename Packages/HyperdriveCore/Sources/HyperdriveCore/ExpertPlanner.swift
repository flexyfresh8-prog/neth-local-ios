// The planner: from a model's switch projections and the checkpoint's tensor
// headers to the storage plan of every routed expert, including the layer
// biases GPT-OSS carries and the quantization the checkpoint stores.
//
// Planning reads safetensors headers only. It decides which tensors the
// regular loader must skip (the expert tensors), where every expert's bytes
// live, which projections carry a layer bias that stays resident, and
// whether the checkpoint's quantization matches the model.

import Foundation

/// A switch projection of the model: a gate, up or down linear layer whose
/// weights are indexed by expert.
public struct SwitchModuleDescriptor: Sendable, Equatable {
    /// Module path, e.g. "model.layers.0.mlp.experts.gate_proj".
    public let path: String
    public let inputDims: Int
    public let outputDims: Int
    public let numExperts: Int
    /// Shape of the bias the module was built with; nil without one.
    public let biasShape: [Int]?

    public init(path: String, inputDims: Int, outputDims: Int, numExperts: Int, biasShape: [Int]?) {
        self.path = path
        self.inputDims = inputDims
        self.outputDims = outputDims
        self.numExperts = numExperts
        self.biasShape = biasShape
    }
}

/// Everything the planner needs to know about a model and its checkpoint.
public struct PlanInput {
    /// Tensors of every weight file, by name (from the safetensors headers).
    public let tensors: [String: TensorInfo]
    /// Every switch projection of the model.
    public let descriptors: [SwitchModuleDescriptor]
    /// True when the loader would quantize floating-point experts on load
    /// (which would read them all).
    public let quantizing: Bool
    /// Total bytes of the weight files.
    public let modelBytes: Int64
    /// The model's declared type, when known (config.json `model_type` or the
    /// architecture name); selects the architecture adapter.
    public let architectureHint: String?

    public init(
        tensors: [String: TensorInfo], descriptors: [SwitchModuleDescriptor], quantizing: Bool,
        modelBytes: Int64, architectureHint: String?
    ) {
        self.tensors = tensors
        self.descriptors = descriptors
        self.quantizing = quantizing
        self.modelBytes = modelBytes
        self.architectureHint = architectureHint
    }
}

/// The storage plan of a model: its expert blocks and their resident biases.
public struct ExpertPlan: Sendable, Equatable {
    public let architecture: ExpertArchitecture
    public let groups: [ExpertGroup]
    /// Layer bias of each projection, by projection module path.
    public let biases: [String: ResidentBias]
    /// Bytes of expert tensors left on storage.
    public let coldBytes: Int64
    /// Bytes of resident expert biases.
    public let biasBytes: Int64
    /// Bytes the regular loader reads (model bytes without the experts).
    public let hotBytes: Int64

    /// Checkpoint namespaces the regular loader must not read.
    public var namespaces: [String] { groups.flatMap(\.namespaces) }
    public var expertCount: Int { groups.first?.experts ?? 0 }
    public var projectionCount: Int { groups.reduce(0) { $0 + $1.projections.count } }
    public var units: Int { groups.reduce(0) { $0 + $1.experts } }

    public func group(containing path: String) -> ExpertGroup? {
        groups.first { path.hasPrefix($0.path + ".") }
    }

    public func group(id: Int) -> ExpertGroup? {
        groups.first { $0.id == id }
    }

    /// The projection layout of one switch projection, by module path.
    public func projection(at path: String) -> (group: ExpertGroup, layout: ProjectionLayout)? {
        guard let group = group(containing: path) else { return nil }
        let name = path.split(separator: ".").last.map(String.init) ?? path
        guard let layout = group.projections.first(where: { $0.projection == name }) else { return nil }
        return (group, layout)
    }

    /// Bytes of one expert's tensors.
    public func bytes(of unit: ExpertUnit) -> Int64 {
        group(id: unit.group)?.bytesPerExpert ?? 0
    }

    /// The tensors of one expert, each with its name under the block, in the
    /// order the storage reader materializes them.
    public func tensors(of unit: ExpertUnit) -> [(name: String, range: ByteRange)] {
        unitTensors(unit).map { (name: $0.name, range: $0.info.range) }
    }

    /// The typed tensors of one expert: name, data type, shape and bytes.
    public func unitTensors(_ unit: ExpertUnit) -> [(name: String, info: TensorInfo)] {
        guard let group = group(id: unit.group), unit.expert < group.experts else { return [] }
        var result: [(String, TensorInfo)] = []
        for layout in group.projections {
            let tensors = layout.tensors(expert: unit.expert)
            result.append((
                "\(layout.projection).weight",
                TensorInfo(name: "\(layout.projection).weight", dtype: layout.weightDType, shape: layout.weightShape, range: tensors.weight)
            ))
            if let scales = tensors.scales {
                result.append((
                    "\(layout.projection).scales",
                    TensorInfo(name: "\(layout.projection).scales", dtype: layout.scalesDType ?? .float16, shape: layout.scalesShape ?? [], range: scales)
                ))
            }
            if let biases = tensors.quantBiases {
                result.append((
                    "\(layout.projection).biases",
                    TensorInfo(name: "\(layout.projection).biases", dtype: layout.quantBiasesDType ?? layout.scalesDType ?? .float16, shape: layout.quantBiasesShape ?? [], range: biases)
                ))
            }
        }
        return result
    }

    /// The bytes of one projection's resident bias, in expert order.
    public func biasRanges(at path: String) -> [ByteRange] {
        biases[path]?.rows ?? []
    }

    /// The resident bias of one projection as one typed tensor per row, or
    /// nil when the projection applies a zero bias.
    public func biasTensors(at path: String) -> (dtype: TensorDType, shape: [Int], rows: [TensorInfo])? {
        guard let bias = biases[path], !bias.isZero, let dtype = bias.dtype else { return nil }
        let width = bias.shape[bias.shape.count - 1]
        let rows = bias.rows.map { TensorInfo(name: "bias", dtype: dtype, shape: [width], range: $0) }
        return (dtype, bias.shape, rows)
    }
}

public enum ExpertPlanner {
    /// Plans the offload of every routed expert. Throws when the model cannot
    /// run with its experts on storage.
    public static func plan(_ input: PlanInput) throws -> ExpertPlan {
        guard !input.descriptors.isEmpty else {
            throw ExpertPlanError.unsupported("its experts are not routed through switch projections")
        }
        let architecture = Architectures.detect(
            modelType: input.architectureHint, paths: input.descriptors.map(\.path))
        let perExpert = self.perExpertProjections(input.tensors)

        // Every projection of one block shares the path of the block.
        let byParent = Dictionary(grouping: input.descriptors) { parentPath(of: $0.path) }
        let parents = byParent.keys.sorted(by: PathOrder.isBefore)
        var groups: [ExpertGroup] = []
        var biases: [String: ResidentBias] = [:]
        for (id, parent) in parents.enumerated() {
            guard let members = byParent[parent], let first = members.first else { continue }
            var layouts: [ProjectionLayout] = []
            var namespaces: [String] = []
            var moduleBiases: Set<String> = []
            var checkpointBiases: Set<String> = []
            // The block applies gate, up and down in that order; keep the
            // canonical order so the planner and the adapters agree on it.
            let ordered = members.sorted { a, b in
                projectionOrder(a.path) < projectionOrder(b.path)
            }
            for descriptor in ordered {
                guard descriptor.numExperts == first.numExperts else {
                    throw ExpertPlanError.unsupported(
                        "the projections of \(parent) address different expert counts")
                }
                let planned = try planProjection(
                    descriptor, tensors: input.tensors, perExpert: perExpert, quantizing: input.quantizing)
                layouts.append(planned.layout)
                namespaces.append(planned.namespace)
                if descriptor.biasShape != nil {
                    moduleBiases.insert(planned.layout.projection)
                    if let bias = planned.bias { biases[descriptor.path] = bias }
                }
                if let bias = planned.bias, !bias.isZero {
                    checkpointBiases.insert(planned.layout.projection)
                }
            }
            let group = ExpertGroup(
                id: id, path: parent, experts: first.numExperts, projections: layouts, namespaces: namespaces)
            if let problem = architecture.validate(
                group, moduleBiases: moduleBiases, checkpointBiases: checkpointBiases)
            {
                throw ExpertPlanError.unsupported(problem)
            }
            groups.append(group)
        }

        let coldBytes = groups.reduce(Int64(0)) { $0 + $1.bytesPerExpert * Int64($1.experts) }
        let biasBytes = biases.values.reduce(Int64(0)) { $0 + $1.bytes }
        let hotBytes = max(0, input.modelBytes - coldBytes)
        return ExpertPlan(
            architecture: architecture, groups: groups, biases: biases, coldBytes: coldBytes,
            biasBytes: biasBytes, hotBytes: hotBytes)
    }

    private struct Planned {
        let layout: ProjectionLayout
        let namespace: String
        /// The resident bias, present when the module was built with one.
        let bias: ResidentBias?
    }

    private static func planProjection(
        _ descriptor: SwitchModuleDescriptor, tensors: [String: TensorInfo],
        perExpert: [String: Set<String>], quantizing: Bool
    ) throws -> Planned {
        let experts = descriptor.numExperts
        let components = descriptor.path.split(separator: ".").map(String.init)
        let projection = components.last ?? descriptor.path
        let parent = components.dropLast(2).joined(separator: ".")
        let moduleBias = descriptor.biasShape != nil
        guard moduleBias || tensors["\(descriptor.path).bias"] == nil else {
            // The regular loader rejects a checkpoint tensor the model does not
            // apply; the storage plan must not ignore it either.
            throw ExpertPlanError.unsupported("\(descriptor.path) carries a bias the model does not apply")
        }

        if let weight = tensors["\(descriptor.path).weight"], weight.shape.first == experts {
            // Stacked layout: the projection's own tensors hold every expert
            // at a fixed stride of the leading (expert) axis.
            let scales = tensors["\(descriptor.path).scales"]
            let quantBiases = tensors["\(descriptor.path).biases"]
            let perExpertShapes = PerExpertShapes(
                weight: Array(weight.shape.dropFirst()), scales: scales.map { Array($0.shape.dropFirst()) },
                quantBiases: quantBiases.map { Array($0.shape.dropFirst()) })
            let quantization = try inferQuantization(
                path: descriptor.path, weightShape: perExpertShapes.weight, weightDType: weight.dtype,
                scalesShape: perExpertShapes.scales, scalesDType: scales?.dtype,
                quantBiasesShape: perExpertShapes.quantBiases, quantBiasesDType: quantBiases?.dtype,
                inputDims: descriptor.inputDims, outputDims: descriptor.outputDims)
            if quantization == nil, quantizing {
                // Quantizing floating-point experts on load would read them all.
                throw ExpertPlanError.unsupported("its experts would be quantized while loading")
            }
            let layout = try ProjectionLayout.stacked(
                projection: projection, experts: experts, weight: weight, scales: scales,
                quantBiases: quantBiases, quantization: quantization)
            let bias = moduleBias
                ? try residentBias(
                    of: tensors["\(descriptor.path).bias"], module: descriptor, experts: experts) : nil
            return Planned(layout: layout, namespace: descriptor.path, bias: bias)
        }

        // Per-expert layout: one tensor per expert under the parent module,
        // named after the checkpoint's own projection names. Candidates read
        // "<container>.<projection>", e.g. "experts.gate_proj".
        let candidates = perExpert[parent] ?? []
        func candidate(_ projection: String) -> String? {
            candidates.first { $0.split(separator: ".").last.map(String.init) == projection }
        }
        var match = candidate(projection)
        if match == nil && candidate("w1") != nil && candidate("w2") != nil && candidate("w3") != nil {
            // Mixtral-style checkpoints name the projections w1, w2 and w3.
            match = ["gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"][projection].flatMap(candidate)
        }
        guard let match else {
            throw ExpertPlanError.unsupported("its expert tensors use unknown names")
        }
        let parts = match.split(separator: ".").map(String.init)
        let container = parts.dropLast().joined(separator: ".")
        let name = parts.last ?? match
        func tensor(_ index: Int, _ suffix: String) -> TensorInfo? {
            tensors["\(parent).\(container).\(index).\(name).\(suffix)"]
        }
        guard let weight0 = tensor(0, "weight") else {
            throw ExpertPlanError.unsupported("expert 0 of \(descriptor.path) is missing")
        }
        let scales0 = tensor(0, "scales")
        let quantBiases0 = tensor(0, "biases")
        let bias0 = tensor(0, "bias")
        if bias0 != nil, !moduleBias {
            throw ExpertPlanError.unsupported("\(descriptor.path) carries a bias the model does not apply")
        }
        var weights: [ByteRange] = []
        var scales: [ByteRange]? = scales0 == nil ? nil : []
        var quantBiases: [ByteRange]? = quantBiases0 == nil ? nil : []
        var biasRows: [ByteRange]? = bias0 == nil ? nil : []
        for index in 0 ..< experts {
            guard let weight = tensor(index, "weight") else {
                throw ExpertPlanError.unsupported("expert \(index) of \(descriptor.path) is missing")
            }
            for (suffix, reference) in [("weight", weight0), ("scales", scales0), ("biases", quantBiases0), ("bias", bias0)] {
                guard let reference else { continue }
                guard let found = tensor(index, suffix) else {
                    throw ExpertPlanError.corrupt("expert \(index) of \(descriptor.path) lacks \(suffix)")
                }
                guard found.shape == reference.shape, found.dtype == reference.dtype else {
                    throw ExpertPlanError.unsupported(
                        "expert \(index) of \(descriptor.path) differs from the others")
                }
            }
            if let bias = bias0, bias.shape != [descriptor.outputDims] {
                throw ExpertPlanError.unsupported(
                    "the bias of expert \(index) of \(descriptor.path) is not [\(descriptor.outputDims)]")
            }
            weights.append(weight.range)
            scales?.append(tensor(index, "scales")!.range)
            quantBiases?.append(tensor(index, "biases")!.range)
            biasRows?.append(tensor(index, "bias")!.range)
        }
        let quantization = try inferQuantization(
            path: descriptor.path, weightShape: weight0.shape, weightDType: weight0.dtype,
            scalesShape: scales0?.shape, scalesDType: scales0?.dtype,
            quantBiasesShape: quantBiases0?.shape, quantBiasesDType: quantBiases0?.dtype,
            inputDims: descriptor.inputDims, outputDims: descriptor.outputDims)
        if quantization == nil, quantizing {
            throw ExpertPlanError.unsupported("its experts would be quantized while loading")
        }
        let bias: ResidentBias? =
            moduleBias && bias0 != nil
            ? ResidentBias(shape: [experts, descriptor.outputDims], dtype: bias0?.dtype, rows: biasRows ?? [])
            : nil
        let layout = ProjectionLayout.perExpert(
            projection: projection, experts: experts, weightShape: weight0.shape, weight: weights,
            weightDType: weight0.dtype, scales: scales, scalesShape: scales0?.shape, scalesDType: scales0?.dtype,
            quantBiases: quantBiases, quantBiasesShape: quantBiases0?.shape, quantBiasesDType: quantBiases0?.dtype,
            quantization: quantization)
        return Planned(layout: layout, namespace: "\(parent).\(container)", bias: bias)
    }

    private struct PerExpertShapes {
        let weight: [Int]
        let scales: [Int]?
        let quantBiases: [Int]?
    }

    /// The resident bias of a stacked checkpoint: the projection's own bias
    /// tensor, one row per expert. A module built with a bias whose
    /// checkpoint has none keeps the module's zero bias.
    private static func residentBias(
        of bias: TensorInfo?, module: SwitchModuleDescriptor, experts: Int
    ) throws -> ResidentBias {
        guard let bias else {
            return ResidentBias(shape: [experts, module.outputDims], dtype: nil, rows: [])
        }
        guard bias.dtype.isFloating, bias.shape == [experts, module.outputDims]
            || bias.shape == [experts * module.outputDims]
        else {
            throw ExpertPlanError.unsupported(
                "the bias of \(module.path) is \(bias.shape) \(bias.dtype.rawValue), "
                    + "not [\(experts), \(module.outputDims)]")
        }
        let stride = bias.range.length / Int64(experts)
        let rows = (0 ..< experts).map {
            ByteRange(file: bias.range.file, offset: bias.range.offset + stride * Int64($0), length: stride)
        }
        return ResidentBias(shape: [experts, module.outputDims], dtype: bias.dtype, rows: rows)
    }

    /// Derives the quantization from one expert's packed weight and scales
    /// shapes.
    private static func inferQuantization(
        path: String, weightShape: [Int], weightDType: TensorDType, scalesShape: [Int]?, scalesDType: TensorDType?,
        quantBiasesShape: [Int]?, quantBiasesDType: TensorDType?, inputDims: Int, outputDims: Int
    ) throws -> ExpertQuantization? {
        guard weightShape.count == 2, weightShape[0] == outputDims else {
            throw ExpertPlanError.unsupported("the expert tensors of \(path) do not match the model")
        }
        guard let scalesShape, let scalesDType else {
            guard weightShape == [outputDims, inputDims], weightDType.isFloating else {
                throw ExpertPlanError.unsupported("the expert tensors of \(path) do not match the model")
            }
            return nil
        }
        // Weights are packed into uint32 words: 32 / bits of them per word.
        let bits = weightShape[1] * 32 / inputDims
        guard [2, 3, 4, 6, 8].contains(bits), weightShape[1] * 32 >= inputDims * bits,
            scalesShape.count == 2, scalesShape[0] == outputDims, scalesShape[1] > 0,
            inputDims.isMultiple(of: scalesShape[1]), scalesDType.isFloating || scalesDType == .uint8
        else {
            throw ExpertPlanError.unsupported("the expert tensors of \(path) use an unknown quantization")
        }
        if let quantBiasesShape, let quantBiasesDType {
            guard quantBiasesShape == scalesShape, quantBiasesDType == scalesDType else {
                throw ExpertPlanError.unsupported("the quantization biases of \(path) do not match its scales")
            }
        }
        let groupSize = inputDims / scalesShape[1]
        let mode: QuantizationKind =
            quantBiasesShape == nil && groupSize == 32 && scalesDType == .uint8 ? .mxfp4 : .affine
        return ExpertQuantization(groupSize: groupSize, bits: bits, mode: mode)
    }

    /// Expert projections found under each parent module in a per-expert
    /// layout: `model.layers.0.mlp` -> {"experts.gate_proj", "experts.up_proj", ...}.
    static func perExpertProjections(_ tensors: [String: TensorInfo]) -> [String: Set<String>] {
        var result: [String: Set<String>] = [:]
        for key in tensors.keys {
            let parts = key.split(separator: ".").map(String.init)
            // parent.container.0.projection.weight
            guard parts.count >= 5, parts[parts.count - 3] == "0", parts[parts.count - 1] == "weight" else {
                continue
            }
            result[parts.dropLast(4).joined(separator: "."), default: []].insert(
                "\(parts[parts.count - 4]).\(parts[parts.count - 2])")
        }
        return result
    }

    private static func parentPath(of path: String) -> String {
        path.split(separator: ".").dropLast(2).joined(separator: ".")
    }

    /// gate, up, down: the order every block in the supported families applies.
    private static func projectionOrder(_ path: String) -> Int {
        let name = path.split(separator: ".").last.map(String.init) ?? path
        switch name {
        case "gate_proj", "w1": return 0
        case "up_proj", "w3": return 1
        case "down_proj", "w2": return 2
        default: return 3
        }
    }
}

/// Orders module paths so that "layers.10" follows "layers.9".
public enum PathOrder {
    public static func isBefore(_ a: String, _ b: String) -> Bool {
        let left = a.split(separator: ".").map(String.init)
        let right = b.split(separator: ".").map(String.init)
        for (x, y) in zip(left, right) where x != y {
            if let i = Int(x), let j = Int(y) { return i < j }
            return x < y
        }
        return left.count < right.count
    }
}
