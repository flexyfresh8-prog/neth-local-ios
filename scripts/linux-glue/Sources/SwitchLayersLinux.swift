// SwitchLinear / QuantizedSwitchLinear as mlx-swift-lm ships them, with the
// storage init prepare-mlx.py patches in; the Metal fast kernel path is left
// out for the Linux CPU check.
import Foundation
import MLX
import MLXNN

open class SwitchLinear: Module, Quantizable {
    @ModuleInfo(key: "weight") var weight: MLXArray
    @ModuleInfo(key: "bias") var bias: MLXArray?

    let inputDims: Int
    let outputDims: Int
    let numExperts: Int

    public init(inputDims: Int, outputDims: Int, numExperts: Int, bias: Bool = true) {
        self.inputDims = inputDims
        self.outputDims = outputDims
        self.numExperts = numExperts
        let scale = sqrt(1.0 / Float(inputDims))
        self._weight.wrappedValue = MLXRandom.uniform(low: -scale, high: -scale, [numExperts, outputDims, inputDims])
        if bias { self._bias.wrappedValue = MLXArray.zeros([numExperts, outputDims]) }
        super.init()
    }

    public init(inputDims: Int, outputDims: Int, numExperts: Int, weight: MLXArray, bias: MLXArray? = nil) {
        self.inputDims = inputDims
        self.outputDims = outputDims
        self.numExperts = numExperts
        self._weight.wrappedValue = weight
        self._bias.wrappedValue = bias
        super.init()
    }

    open func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false) -> MLXArray {
        let weightT = self.weight.swappedAxes(-1, -2)
        var result = MLX.gatherMM(x, weightT, rhsIndices: indices, sortedIndices: sortedIndices)
        if let bias = self.bias { result = result + MLX.expandedDimensions(bias[indices], axis: -2) }
        return result
    }

    public func toQuantized(groupSize: Int = 64, bits: Int = 4, mode: QuantizationMode) -> Module {
        QuantizedSwitchLinear(self, groupSize: groupSize, bits: bits, mode: mode)
    }
}

open class QuantizedSwitchLinear: SwitchLinear, Quantized {
    @ModuleInfo(key: "scales") var scales: MLXArray
    @ModuleInfo(key: "biases") var biases: MLXArray?

    public let groupSize: Int
    public let bits: Int
    public let mode: QuantizationMode

    public init(_ other: SwitchLinear, groupSize: Int = 64, bits: Int = 4, mode: QuantizationMode = .affine) {
        self.groupSize = groupSize
        self.bits = bits
        self.mode = mode
        let (quantizedWeight, scales, biases) = MLX.quantized(other.weight, groupSize: groupSize, bits: bits, mode: mode)
        self._scales.wrappedValue = scales
        self._biases.wrappedValue = biases
        super.init(inputDims: other.inputDims, outputDims: other.outputDims, numExperts: other.numExperts, weight: quantizedWeight, bias: other.bias)
        self.freeze()
    }

    public init(
        inputDims: Int, outputDims: Int, numExperts: Int,
        groupSize: Int, bits: Int, mode: QuantizationMode,
        weight: MLXArray, scales: MLXArray, biases: MLXArray?, bias: MLXArray?
    ) {
        self.groupSize = groupSize
        self.bits = bits
        self.mode = mode
        self._scales.wrappedValue = scales
        self._biases.wrappedValue = biases
        super.init(inputDims: inputDims, outputDims: outputDims, numExperts: numExperts, weight: weight, bias: bias)
    }

    override open func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false) -> MLXArray {
        var result = MLX.gatherQuantizedMM(
            x, self.weight, scales: self.scales, biases: self.biases, rhsIndices: indices, transpose: true,
            groupSize: self.groupSize, bits: self.bits, mode: mode, sortedIndices: sortedIndices)
        if let bias = self.bias { result = result + MLX.expandedDimensions(bias[indices], axis: -2) }
        return result
    }
}
