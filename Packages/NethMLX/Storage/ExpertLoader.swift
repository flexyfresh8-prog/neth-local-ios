// The loader the Hyperdrive engine calls for every expert it needs.
//
// It reads an expert through ``ExpertReader`` and validates what came back
// before the cache admits it: every tensor must exist, have the shape and
// data type the checkpoint header declared and, when a checksum index is
// available, hash to the value recorded for it.

import Foundation
import HyperdriveCore
import MLX

extension TensorDType {
    /// The MLX data type of a checkpoint tensor.
    var mlx: DType {
        switch self {
        case .float16: .float16
        case .bfloat16: .bfloat16
        case .float32: .float32
        case .float64: .float64
        case .uint8: .uint8
        case .uint16: .uint16
        case .uint32: .uint32
        case .uint64: .uint64
        case .int8: .int8
        case .int16: .int16
        case .int32: .int32
        case .int64: .int64
        case .boolean: .bool
        }
    }
}

/// One expert's tensors, materialized in MLX memory. The cache holds this
/// object; the graph holds the arrays it hands out, so an eviction only
/// drops the cache's reference and never frees an array a pending GPU
/// operation still reads.
public final class ExpertTensors: @unchecked Sendable, CustomStringConvertible {
    public let unit: ExpertUnit
    public let group: ExpertGroup
    /// The materialized arrays, keyed "gate_proj.weight", "down_proj.scales", ...
    public let arrays: [String: MLXArray]
    /// Bytes read from storage for this expert.
    public let bytes: Int64

    init(unit: ExpertUnit, group: ExpertGroup, arrays: [String: MLXArray], bytes: Int64) {
        self.unit = unit
        self.group = group
        self.arrays = arrays
        self.bytes = bytes
    }

    public var description: String { "\(unit): \(arrays.count) tensors, \(bytes >> 10) KB" }

    /// The quantized tensors of one projection.
    public func quantized(_ layout: ProjectionLayout) throws -> (weight: MLXArray, scales: MLXArray, biases: MLXArray?) {
        guard let weight = arrays["\(layout.projection).weight"], let scales = arrays["\(layout.projection).scales"] else {
            throw StorageError.corrupt("\(unit) lacks the tensors of \(layout.projection)")
        }
        return (weight, scales, arrays["\(layout.projection).biases"])
    }

    /// The floating-point weight of one projection.
    public func weight(_ layout: ProjectionLayout) throws -> MLXArray {
        guard let weight = arrays["\(layout.projection).weight"] else {
            throw StorageError.corrupt("\(unit) lacks the weight of \(layout.projection)")
        }
        return weight
    }
}

/// Reads experts into MLX arrays.
final class MLXExpertLoader: ExpertLoader, @unchecked Sendable {
    private let store: WeightStore
    private let plan: ExpertPlan
    /// Per-tensor digests every read is verified against; nil skips that check.
    private let checksums: ChecksumIndex?

    init(store: WeightStore, plan: ExpertPlan, checksums: ChecksumIndex?) {
        self.store = store
        self.plan = plan
        self.checksums = checksums
    }

    func load(_ unit: ExpertUnit, speculative: Bool) throws -> AnyObject {
        guard let group = plan.group(id: unit.group), unit.expert < group.experts else {
            throw StorageError.corrupt("\(unit) is not an expert of this model")
        }
        let tensors = plan.unitTensors(unit)
        guard !tensors.isEmpty else {
            throw StorageError.corrupt("\(unit) has no tensors")
        }
        let virtual = store.virtualFile(tensors, checksums: checksums != nil)
        let arrays = try ExpertReader.load(virtual, label: "\(unit)")

        var result: [String: MLXArray] = [:]
        for (index, tensor) in tensors.enumerated() {
            guard let array = arrays[tensor.name] else {
                throw StorageError.corrupt("\(unit): \(tensor.name) was not loaded")
            }
            guard array.shape == tensor.info.shape else {
                throw StorageError.corrupt(
                    "\(unit): \(tensor.name) has shape \(array.shape), the checkpoint declares \(tensor.info.shape)")
            }
            guard array.dtype == tensor.info.dtype.mlx else {
                throw StorageError.corrupt(
                    "\(unit): \(tensor.name) has data type \(array.dtype), the checkpoint declares \(tensor.info.dtype.rawValue)")
            }
            if let checksums {
                guard let digest = virtual.digest(of: index) else {
                    throw StorageError.corrupt("\(unit): \(tensor.name) could not be verified")
                }
                guard checksums.digest(unit, tensor.name) == digest else {
                    throw StorageError.corrupt("\(unit): \(tensor.name) differs from its recorded checksum")
                }
            }
            result[tensor.name] = array
        }
        return ExpertTensors(unit: unit, group: group, arrays: result, bytes: plan.bytes(of: unit))
    }
}
