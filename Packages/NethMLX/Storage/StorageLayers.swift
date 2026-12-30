// Storage-backed expert projections.
//
// The router output is evaluated to learn the experts of the current
// tokens; the Hyperdrive engine hands back their tensors (from its cache or
// from storage) and the projection runs over those experts alone:
//
// - a call routing to few experts (every decode step) computes one matmul
//   per expert straight from the cached arrays, then orders the rows like
//   the gather matmul would -- each expert weight is read once, and no
//   stacked copy of the experts is made;
// - a long prompt, which can touch every expert, stacks chunks of experts
//   for the gather matmul and never materializes more than one chunk.
//
// The projection's layer bias -- the reason a GPT-OSS checkpoint could not
// be offloaded before -- is a resident array of [experts, outputs], added
// once after the experts' outputs, exactly as the regular
// ``QuantizedSwitchLinear`` and ``SwitchLinear`` do.

import Foundation
import HyperdriveCore
import MLX
import MLXNN

/// An expert projection whose quantized weights stay on storage.
public final class StorageQuantizedSwitchLinear: QuantizedSwitchLinear, @unchecked Sendable {
    private let group: ExpertGroup
    private let layout: ProjectionLayout
    private unowned let storage: ExpertStorage

    /// - Parameters:
    ///   - group: the experts' block
    ///   - layout: this projection's tensors in the checkpoint
    ///   - bias: the resident [experts, outputs] layer bias, nil for none
    init(
        group: ExpertGroup, layout: ProjectionLayout, bias: MLXArray?, storage: ExpertStorage
    ) {
        self.group = group
        self.layout = layout
        self.storage = storage
        guard let quantization = layout.quantization else {
            fatalError("\(group.path).\(layout.projection) has no quantization")
        }
        super.init(
            inputDims: layout.inputDims, outputDims: layout.weightShape[0], numExperts: group.experts,
            groupSize: quantization.groupSize, bits: quantization.bits, mode: quantization.mode.mlx,
            weight: MLXArray.zeros([1, 1], dtype: .uint32),
            scales: MLXArray.zeros([1, 1], dtype: layout.scalesDType?.mlx ?? .float16),
            biases: nil, bias: bias)
    }

    override public func callAsFunction(
        _ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false
    ) -> MLXArray {
        let (result, ids) = storage.projection(x, indices, group: group, layout: layout)
        guard let bias else { return result }
        return result + MLX.expandedDimensions(bias[ids], axis: -2)
    }
}

/// The unquantized counterpart, for checkpoints that store experts in
/// bfloat16 or float16.
public final class StorageSwitchLinear: SwitchLinear, @unchecked Sendable {
    private let group: ExpertGroup
    private let layout: ProjectionLayout
    private unowned let storage: ExpertStorage

    init(
        group: ExpertGroup, layout: ProjectionLayout, bias: MLXArray?, storage: ExpertStorage
    ) {
        self.group = group
        self.layout = layout
        self.storage = storage
        super.init(
            inputDims: layout.inputDims, outputDims: layout.weightShape[0], numExperts: group.experts,
            weight: MLXArray.zeros([1, 1], dtype: layout.weightDType.mlx), bias: bias)
    }

    override public func callAsFunction(
        _ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false
    ) -> MLXArray {
        let (result, ids) = storage.projection(x, indices, group: group, layout: layout)
        guard let bias else { return result }
        return result + MLX.expandedDimensions(bias[ids], axis: -2)
    }
}
