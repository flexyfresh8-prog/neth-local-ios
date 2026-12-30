// The two mlx-swift-lm types the storage code refers to, reduced to what it uses.
import MLX
import MLXNN

open class BaseLanguageModel: Module {
    public override init() { super.init() }
}

public enum BaseConfiguration {
    public struct PerLayerQuantization {
        public let defaultQuantization: Quantization?
        public let perLayer: [String: Quantization]
        public init(defaultQuantization: Quantization? = nil, perLayer: [String: Quantization] = [:]) {
            self.defaultQuantization = defaultQuantization
            self.perLayer = perLayer
        }
        public func quantization(layer path: String) -> Quantization? {
            perLayer[path] ?? defaultQuantization
        }
    }
    public struct Quantization {
        public let groupSize: Int
        public let bits: Int
        public let mode: QuantizationMode
        public var asTuple: (groupSize: Int, bits: Int, mode: QuantizationMode) { (groupSize, bits, mode) }
    }
}
