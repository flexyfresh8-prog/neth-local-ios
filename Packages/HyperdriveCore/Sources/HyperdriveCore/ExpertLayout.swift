// The storage layout of routed experts: tensor locations parsed from
// safetensors headers and the addressing of one expert's tensors.

import Foundation

/// Errors of the planning, index and storage layers.
public enum ExpertPlanError: Error, LocalizedError, Equatable {
    case unsupported(String)
    case tooLarge(String)
    case corrupt(String)

    public var errorDescription: String? {
        switch self {
        case .unsupported(let reason):
            "Storage offload is not available for this model: \(reason)"
        case .tooLarge(let reason):
            "This model does not fit even with storage offload: \(reason)"
        case .corrupt(let reason):
            "The expert storage is corrupt: \(reason)"
        }
    }
}

/// Data types safetensors headers name.
public enum TensorDType: String, Codable, Sendable, Hashable, CaseIterable {
    case float16 = "F16"
    case bfloat16 = "BF16"
    case float32 = "F32"
    case float64 = "F64"
    case uint8 = "U8"
    case uint16 = "U16"
    case uint32 = "U32"
    case uint64 = "U64"
    case int8 = "I8"
    case int16 = "I16"
    case int32 = "I32"
    case int64 = "I64"
    case boolean = "BOOL"

    public var byteSize: Int {
        switch self {
        case .float16, .bfloat16, .int16, .uint16: 2
        case .float32, .int32, .uint32: 4
        case .float64, .int64, .uint64: 8
        case .uint8, .int8, .boolean: 1
        }
    }

    /// Floating point types hold expert weights, scales' inputs and biases.
    public var isFloating: Bool {
        self == .float16 || self == .bfloat16 || self == .float32 || self == .float64
    }
}

/// A byte range of one of the model's weight files.
public struct ByteRange: Hashable, Codable, Sendable {
    /// Index of the file in the plan's file list.
    public let file: Int
    public let offset: Int64
    public let length: Int64

    public init(file: Int, offset: Int64, length: Int64) {
        self.file = file
        self.offset = offset
        self.length = length
    }

    public var end: Int64 { offset + length }
}

/// A tensor in a safetensors file.
public struct TensorInfo: Hashable, Codable, Sendable {
    public let name: String
    public let dtype: TensorDType
    public let shape: [Int]
    public let range: ByteRange

    public init(name: String, dtype: TensorDType, shape: [Int], range: ByteRange) {
        self.name = name
        self.dtype = dtype
        self.shape = shape
        self.range = range
    }

    public var elementCount: Int { shape.reduce(1, *) }
}

/// Reads of safetensors headers without touching tensor data.
public enum Safetensors {
    public static let headerLimit = 512 * 1024 * 1024

    /// Parses the JSON header of one file. `dataStart` is the byte offset of
    /// the tensor data, right after the header.
    public static func parse(header: Data, file: Int, dataStart: Int64) throws -> [String: TensorInfo] {
        guard let entries = try? JSONSerialization.jsonObject(with: header) as? [String: [String: Any]] else {
            throw ExpertPlanError.corrupt("file \(file) has an unreadable safetensors header")
        }
        var tensors: [String: TensorInfo] = [:]
        for (name, entry) in entries where name != "__metadata__" {
            guard let dtypeName = entry["dtype"] as? String,
                let dtype = TensorDType(rawValue: dtypeName),
                let shape = (entry["shape"] as? [NSNumber])?.map(\.intValue),
                let offsets = (entry["data_offsets"] as? [NSNumber])?.map(\.int64Value),
                offsets.count == 2, offsets[1] >= offsets[0]
            else { continue }
            tensors[name] = TensorInfo(
                name: name, dtype: dtype, shape: shape,
                range: ByteRange(file: file, offset: dataStart + offsets[0], length: offsets[1] - offsets[0]))
        }
        return tensors
    }
}

/// The quantization of a projection's expert tensors.
public enum QuantizationKind: String, Codable, Sendable {
    case affine
    case mxfp4
}

public struct ExpertQuantization: Codable, Sendable, Equatable {
    public let groupSize: Int
    public let bits: Int
    public let mode: QuantizationKind

    public init(groupSize: Int, bits: Int, mode: QuantizationKind) {
        self.groupSize = groupSize
        self.bits = bits
        self.mode = mode
    }
}

/// The tensors of one projection (gate, up, down or a fused gate-up
/// projection) for every expert of its MoE block. A stacked checkpoint keeps
/// every expert at a fixed stride of one tensor; a per-expert checkpoint
/// keeps one tensor per expert. Both read the same way: one byte range per
/// expert.
public struct ProjectionLayout: Codable, Sendable, Equatable {
    /// Name under the block: "gate_proj", "up_proj", "down_proj", ...
    public let projection: String
    public let experts: Int
    /// Shape of one expert's packed weight.
    public let weightShape: [Int]
    public let weight: [ByteRange]
    public let scales: [ByteRange]?
    public let scalesShape: [Int]?
    /// Quantization offsets ("biases" of a quantized projection).
    public let quantBiases: [ByteRange]?
    public let quantBiasesShape: [Int]?
    public let weightDType: TensorDType
    public let scalesDType: TensorDType?
    public let quantBiasesDType: TensorDType?
    public let quantization: ExpertQuantization?
    /// True when the checkpoint stacks the experts of this projection.
    public let stacked: Bool

    public var bytesPerExpert: Int64 {
        var total = weight[0].length
        if let scales { total += scales[0].length }
        if let quantBiases { total += quantBiases[0].length }
        return total
    }

    /// Byte ranges of one expert's tensors.
    public func tensors(expert index: Int) -> (weight: ByteRange, scales: ByteRange?, quantBiases: ByteRange?) {
        (weight[index], scales?[index], quantBiases?[index])
    }

    /// Builds the layout of a stacked checkpoint from the projection's own
    /// tensors, sliced at a fixed stride along the leading (expert) axis.
    public static func stacked(
        projection: String, experts: Int, weight: TensorInfo, scales: TensorInfo?, quantBiases: TensorInfo?,
        quantization: ExpertQuantization?
    ) throws -> ProjectionLayout {
        func slices(_ tensor: TensorInfo?) throws -> [ByteRange]? {
            guard let tensor else { return nil }
            guard tensor.shape.first == experts else {
                throw ExpertPlanError.corrupt("\(tensor.name) is not stacked over \(experts) experts")
            }
            let stride = tensor.range.length / Int64(experts)
            return (0 ..< experts).map {
                ByteRange(file: tensor.range.file, offset: tensor.range.offset + stride * Int64($0), length: stride)
            }
        }
        return try ProjectionLayout(
            projection: projection, experts: experts, weightShape: Array(weight.shape.dropFirst()),
            weight: slices(weight)!, scales: slices(scales), scalesShape: scales.map { Array($0.shape.dropFirst()) },
            quantBiases: slices(quantBiases), quantBiasesShape: quantBiases.map { Array($0.shape.dropFirst()) },
            weightDType: weight.dtype, scalesDType: scales?.dtype, quantBiasesDType: quantBiases?.dtype,
            quantization: quantization, stacked: true)
    }

    public static func perExpert(
        projection: String, experts: Int, weightShape: [Int], weight: [ByteRange], weightDType: TensorDType,
        scales: [ByteRange]?, scalesShape: [Int]?, scalesDType: TensorDType?,
        quantBiases: [ByteRange]?, quantBiasesShape: [Int]?, quantBiasesDType: TensorDType?,
        quantization: ExpertQuantization?
    ) -> ProjectionLayout {
        ProjectionLayout(
            projection: projection, experts: experts, weightShape: weightShape, weight: weight, scales: scales,
            scalesShape: scalesShape, quantBiases: quantBiases, quantBiasesShape: quantBiasesShape,
            weightDType: weightDType, scalesDType: scalesDType, quantBiasesDType: quantBiasesDType,
            quantization: quantization, stacked: false)
    }

    public init(
        projection: String, experts: Int, weightShape: [Int], weight: [ByteRange], scales: [ByteRange]?,
        scalesShape: [Int]?, quantBiases: [ByteRange]?, quantBiasesShape: [Int]?,
        weightDType: TensorDType, scalesDType: TensorDType?, quantBiasesDType: TensorDType?,
        quantization: ExpertQuantization?, stacked: Bool
    ) {
        self.projection = projection
        self.experts = experts
        self.weightShape = weightShape
        self.weight = weight
        self.scales = scales
        self.scalesShape = scalesShape
        self.quantBiases = quantBiases
        self.quantBiasesShape = quantBiasesShape
        self.weightDType = weightDType
        self.scalesDType = scalesDType
        self.quantBiasesDType = quantBiasesDType
        self.quantization = quantization
        self.stacked = stacked
    }
}

/// A layer bias of a switch projection: one row per expert, kept resident
/// because every use of the projection adds it and it is small (about half a
/// percent of the expert bytes of GPT-OSS).
public struct ResidentBias: Codable, Sendable, Equatable {
    /// "[experts, outputDims]" once the rows are stacked.
    public let shape: [Int]
    public let dtype: TensorDType?
    /// One range per expert, each holding the expert's row of `outputDims`
    /// values. Empty when the module applies a bias the checkpoint does not
    /// carry; the resident model keeps its zero-initialized bias then, so the
    /// storage-backed one does too.
    public let rows: [ByteRange]

    public var bytes: Int64 { rows.reduce(0) { $0 + $1.length } }
    public var isZero: Bool { rows.isEmpty }
}

/// The routed experts of one mixture-of-experts block: a group of
/// projections that the router always addresses together.
public struct ExpertGroup: Codable, Sendable, Equatable {
    public let id: Int
    /// Module path of the block holding the experts, e.g.
    /// "model.layers.3.mlp.experts".
    public let path: String
    public let experts: Int
    /// The projections in the order the block applies them.
    public let projections: [ProjectionLayout]
    /// Checkpoint tensors the loader must not read; the engine reads them.
    public let namespaces: [String]

    public init(id: Int, path: String, experts: Int, projections: [ProjectionLayout], namespaces: [String]) {
        self.id = id
        self.path = path
        self.experts = experts
        self.projections = projections
        self.namespaces = namespaces
    }

    public var bytesPerExpert: Int64 {
        projections.reduce(0) { $0 + $1.bytesPerExpert }
    }
}

/// One expert of one block: the unit of caching, reading and prefetching.
public struct ExpertUnit: Hashable, Codable, Sendable, CustomStringConvertible {
    public let group: Int
    public let expert: Int

    public init(group: Int, expert: Int) {
        self.group = group
        self.expert = expert
    }

    public var description: String { "layer-group \(group) expert \(expert)" }
}

/// Maps the routed expert ids of one projection call onto the experts it
/// must read: the distinct experts in order of first use and, for every
/// route, its position among them.
public enum Routing {
    public static func slots(_ ids: [UInt32], experts: Int) -> (order: [Int], slots: [Int]) {
        var order: [Int] = []
        var position = [Int](repeating: -1, count: max(1, experts))
        var slots = [Int](repeating: 0, count: ids.count)
        for (route, id) in ids.enumerated() {
            let expert = min(max(0, experts - 1), Int(id))
            if expert < position.count, position[expert] < 0 {
                position[expert] = order.count
                order.append(expert)
            }
            slots[route] = expert < position.count ? position[expert] : order.count
        }
        return (order, slots)
    }

    /// Groups routes by local expert for the decode path, where every
    /// expert's output is computed on its own. `slots` index `order`.
    public static func rows(slots: [Int], experts: Int) -> (rows: [[Int]], routeRow: [Int]) {
        var rows: [[Int]] = []
        var routeRow = [Int](repeating: 0, count: slots.count)
        var offset = 0
        for local in 0 ..< experts {
            var localRows: [Int] = []
            for (route, slot) in slots.enumerated() where slot == local {
                localRows.append(route)
                routeRow[route] = offset + localRows.count - 1
            }
            rows.append(localRows)
            offset += localRows.count
        }
        return (rows, routeRow)
    }
}
