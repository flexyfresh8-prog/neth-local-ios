// Architecture adapters: what each mixture-of-experts family routes its
// tokens through, so the planner validates a checkpoint against the family
// it claims to be rather than against switch projections in general.
//
// Every family below addresses its experts through MLX switch projections
// (gate, up and down linear layers indexed by expert), which is what makes a
// storage plan possible. The families differ in the module path of the
// expert block, in whether the experts carry a layer bias and in how the
// router picks experts -- the last two are recorded here and checked.

import Foundation

/// A mixture-of-experts architecture the storage engine knows.
public struct ExpertArchitecture: Sendable, Equatable {
    public enum Bias: String, Sendable {
        /// The model applies a layer bias on every expert projection
        /// (GPT-OSS: the checkpoint ships gate, up and down biases).
        case required
        /// The model applies expert biases when its configuration asks for
        /// them (OLMoE's mlp_bias).
        case optional
        /// The model builds its expert projections without a bias.
        case none
    }

    public let name: String
    public let bias: Bias
    /// How the router chooses experts, for the record and the diagnostics.
    public let routing: String
    /// Names of the expert projections the block applies, in order.
    public let projections: [String]
    /// Substring of the expert block's module path that identifies the family.
    public let blockMarker: String
    /// The model types (config.json `model_type` and architecture names)
    /// the family answers to, lowercase.
    public let modelTypes: [String]

    public init(
        name: String, bias: Bias, routing: String, projections: [String], blockMarker: String,
        modelTypes: [String]
    ) {
        self.name = name
        self.bias = bias
        self.routing = routing
        self.projections = projections
        self.blockMarker = blockMarker
        self.modelTypes = modelTypes
    }

    /// The problem that makes `group` invalid for this architecture, or nil.
    ///
    /// - Parameters:
    ///   - group: one planned expert block
    ///   - moduleBiases: projections whose module was built with a bias
    ///   - checkpointBiases: projections whose checkpoint carries a bias
    public func validate(
        _ group: ExpertGroup, moduleBiases: Set<String>, checkpointBiases: Set<String>
    ) -> String? {
        let planned = Set(group.projections.map(\.projection))
        for expected in projections where !planned.contains(expected) {
            return "its expert block \(group.path) lacks the \(expected) projection"
        }
        for projection in planned where !projections.contains(projection) {
            return "\(group.path) has a \(projection) projection this architecture does not define"
        }
        switch bias {
        case .required:
            for projection in projections where !moduleBiases.contains(projection) {
                return "its \(projection) module applies no bias, unlike \(name)"
            }
        case .none:
            for projection in planned where !checkpointBiases.contains(projection) && moduleBiases.contains(projection) {
                return "its \(projection) module has a bias while \(name) builds none"
            }
        case .optional:
            break
        }
        return nil
    }
}

public enum Architectures {
    /// GPT-OSS: SwiGLU experts with a layer bias on every projection and a
    /// router that takes the top k of its logits, weighted by softmax.
    public static let gptOSS = ExpertArchitecture(
        name: "gpt-oss",
        bias: .required,
        routing: "top-k of router logits, softmax weights, SwiGLU experts",
        projections: ["gate_proj", "up_proj", "down_proj"],
        blockMarker: ".mlp.experts",
        modelTypes: ["gpt_oss", "gptoss"])

    /// Qwen3-MoE: softmax over the router, top-k, renormalized weights.
    public static let qwen3MoE = ExpertArchitecture(
        name: "qwen3-moe",
        bias: .none,
        routing: "softmax, top-k, renormalized weights",
        projections: ["gate_proj", "up_proj", "down_proj"],
        blockMarker: ".mlp.switch_mlp",
        modelTypes: ["qwen3_moe"])

    /// OLMoE: normalized top-k; the expert projections take a bias only when
    /// the configuration sets mlp_bias.
    public static let olmoE = ExpertArchitecture(
        name: "olmoe",
        bias: .optional,
        routing: "normalized top-k of router logits",
        projections: ["gate_proj", "up_proj", "down_proj"],
        blockMarker: ".mlp.switch_mlp",
        modelTypes: ["olmoe"])

    /// LFM2-MoE: top-k router with an expert bias vector.
    public static let lfm2MoE = ExpertArchitecture(
        name: "lfm2-moe",
        bias: .none,
        routing: "top-k with expert bias",
        projections: ["gate_proj", "up_proj", "down_proj"],
        blockMarker: ".mlp.switch_mlp",
        modelTypes: ["lfm2"])

    /// Mixtral: softmax and top-k; HF checkpoints store one tensor per
    /// expert, mlx-community conversions stack them.
    public static let mixtral = ExpertArchitecture(
        name: "mixtral",
        bias: .none,
        routing: "softmax and top-k",
        projections: ["gate_proj", "up_proj", "down_proj"],
        blockMarker: ".mlp.switch_mlp",
        modelTypes: ["mixtral"])

    /// Any other model whose experts are switch projections.
    public static let generic = ExpertArchitecture(
        name: "switch-experts",
        bias: .optional,
        routing: "switch projections",
        projections: ["gate_proj", "up_proj", "down_proj"],
        blockMarker: "",
        modelTypes: [])

    public static let all: [ExpertArchitecture] = [gptOSS, qwen3MoE, olmoE, lfm2MoE, mixtral]

    /// Identifies the family of a model from its declared type and the
    /// paths of its expert projections.
    public static func detect(modelType: String?, paths: [String]) -> ExpertArchitecture {
        let declared = (modelType ?? "").lowercased()
        if let known = all.first(where: { architecture in
            architecture.modelTypes.contains(where: { declared.contains($0) })
                || architecture.name == declared
        }) {
            return known
        }
        // Other families (AFMoE) also use ".mlp.experts", so the path only
        // identifies GPT-OSS when the checkpoint declares no type.
        if declared.isEmpty, paths.contains(where: { $0.contains(gptOSS.blockMarker) }) {
            return gptOSS
        }
        // qwen3-moe, olmoe, lfm2-moe and mixtral share one block path and differ
        // only in configuration; the generic adapter validates them all.
        return generic
    }
}
