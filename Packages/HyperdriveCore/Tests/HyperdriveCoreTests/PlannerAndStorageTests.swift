// Planning over synthetic checkpoints of every supported architecture.

import Foundation
import XCTest
@testable import HyperdriveCore

final class PlannerTests: XCTestCase {
    private var fixtures: [URL] = []

    override func tearDown() {
        for url in fixtures { try? FileManager.default.removeItem(at: url) }
        fixtures.removeAll()
        super.tearDown()
    }

    private func fixture(_ make: () -> Fixture) -> Fixture {
        let fixture = make()
        fixtures.append(fixture.url)
        return fixture
    }

    private func makePlan(
        _ fixture: Fixture, _ descriptors: [SwitchModuleDescriptor], quantizing: Bool = false,
        architecture: String? = nil
    ) throws -> ExpertPlan {
        let store = try fixture.store()
        return try ExpertPlanner.plan(PlanInput(
            tensors: store.tensors, descriptors: descriptors, quantizing: quantizing,
            modelBytes: store.bytes, architectureHint: architecture))
    }

    // MARK: GPT-OSS

    func testGPTOSSBF16ExpertsWithBiasesPlanWithResidentBiases() throws {
        let block = "model.layers.0.mlp.experts"
        let fixture = fixture {
            Fixtures.block(experts: 8, hidden: 128, intermediate: 256, bits: nil,
                          bias: ["gate_proj", "up_proj", "down_proj"], block: block)
        }
        let plan = try makePlan(fixture, Fixtures.descriptors(block, experts: 8, hidden: 128, intermediate: 256, bias: true),
                           architecture: "gpt_oss")
        XCTAssertEqual(plan.architecture.name, "gpt-oss")
        XCTAssertEqual(plan.architecture.bias, .required)
        XCTAssertEqual(plan.groups.count, 1)
        XCTAssertEqual(plan.projectionCount, 3)
        XCTAssertEqual(plan.units, 8)
        XCTAssertEqual(plan.namespaces, ["\(block).gate_proj", "\(block).up_proj", "\(block).down_proj"])
        // Every projection carries a resident bias of one row per expert.
        for projection in ["gate_proj", "up_proj", "down_proj"] {
            let bias = plan.biases["\(block).\(projection)"]
            XCTAssertNotNil(bias)
            XCTAssertEqual(bias?.rows.count, 8)
            XCTAssertEqual(bias?.shape.first, 8)
            XCTAssertFalse(bias?.isZero ?? true)
        }
        XCTAssertEqual(plan.biasBytes, 8 * (256 + 256 + 128) * 2)
        let store = try fixture.store()
        let cold = try XCTUnwrap(store.tensors["\(block).gate_proj.weight"]).range.length * 3
        XCTAssertEqual(plan.coldBytes, cold)
        XCTAssertEqual(plan.hotBytes, store.bytes - cold)
    }

    func testGPTOSSMXFP4ExpertsKeepBiasesAndQuantization() throws {
        let block = "model.layers.0.mlp.experts"
        let fixture = fixture {
            Fixtures.block(experts: 32, hidden: 128, intermediate: 256, bits: 4,
                           bias: ["gate_proj", "up_proj", "down_proj"], block: block)
        }
        let plan = try makePlan(fixture, Fixtures.descriptors(block, experts: 32, hidden: 128, intermediate: 256, bias: true))
        // Detected from the block path when no type was declared.
        XCTAssertEqual(plan.architecture.name, "gpt-oss")
        let gate = try XCTUnwrap(plan.projection(at: "\(block).gate_proj")?.layout)
        XCTAssertEqual(gate.quantization, ExpertQuantization(groupSize: 32, bits: 4, mode: .mxfp4))
        XCTAssertEqual(gate.weightShape, [256, 16])
        XCTAssertEqual(gate.weightDType, .uint32)
        XCTAssertEqual(gate.scalesDType, .uint8)
        XCTAssertNil(gate.quantBiases)
        let down = try XCTUnwrap(plan.projection(at: "\(block).down_proj")?.layout)
        XCTAssertEqual(down.quantization, ExpertQuantization(groupSize: 32, bits: 4, mode: .mxfp4))
        XCTAssertEqual(down.weightShape, [128, 32])
        // The down bias is [experts, hidden], the gate bias [experts, intermediate].
        XCTAssertEqual(plan.biases["\(block).down_proj"]?.shape, [32, 128])
        XCTAssertEqual(plan.biases["\(block).gate_proj"]?.shape, [32, 256])
    }

    func testGPTOSSModuleWithoutBiasIsRejectedByTheAdapter() throws {
        let block = "model.layers.0.mlp.experts"
        let biased = fixture {
            Fixtures.block(experts: 8, bits: nil, bias: ["gate_proj", "up_proj", "down_proj"], block: block)
        }
        // Modules without a bias: the checkpoint's biases would be dropped.
        XCTAssertThrowsError(try makePlan(biased, Fixtures.descriptors(block, experts: 8, hidden: 128, intermediate: 256)))
        // And a checkpoint with no bias at all still does not match gpt-oss,
        // whose modules apply biases by construction.
        let bare = fixture { Fixtures.block(experts: 8, bits: nil, bias: [], block: block) }
        XCTAssertThrowsError(try makePlan(bare, Fixtures.descriptors(block, experts: 8, hidden: 128, intermediate: 256)))
    }

    func testBiasTheModuleDoesNotApplyIsNeverIgnored() throws {
        let block = "model.layers.0.mlp.switch_mlp"
        let stacked = fixture { Fixtures.block(experts: 8, bits: 4, bias: ["gate_proj"], block: block) }
        XCTAssertThrowsError(try makePlan(stacked, Fixtures.descriptors(block, experts: 8, hidden: 128, intermediate: 256))) {
            XCTAssertEqual($0 as? ExpertPlanError, .unsupported("\(block).gate_proj carries a bias the model does not apply"))
        }
        let perExpert = fixture {
            Fixtures.block(experts: 8, bits: 4, bias: ["gate_proj"], block: block, stacked: false)
        }
        XCTAssertThrowsError(try makePlan(perExpert, Fixtures.descriptors(block, experts: 8, hidden: 128, intermediate: 256)))
    }

    func testMalformedBiasShapeIsRejected() throws {
        let block = "model.layers.0.mlp.experts"
        let shaped = fixture {
            Fixtures.block(experts: 8, bits: nil, bias: [], block: block, extra: [
                "\(block).gate_proj.bias": .tensor([8, 999], .bfloat16, seed: 3),
            ])
        }
        XCTAssertThrowsError(try makePlan(shaped, Fixtures.descriptors(block, experts: 8, hidden: 128, intermediate: 256, bias: true)))
        let quantizedBias = fixture {
            Fixtures.block(experts: 8, bits: nil, bias: [], block: block, extra: [
                "\(block).gate_proj.bias": .tensor([8, 256], .uint8, seed: 3),
            ])
        }
        XCTAssertThrowsError(try makePlan(quantizedBias, Fixtures.descriptors(block, experts: 8, hidden: 128, intermediate: 256, bias: true)))
    }

    // MARK: Other families

    func testQwen3MoEPlansWithoutBiases() throws {
        let fixture = fixture { Fixtures.block(experts: 8, bits: 4) }
        let plan = try makePlan(fixture, Fixtures.descriptors(), architecture: "qwen3_moe")
        XCTAssertEqual(plan.architecture.name, "qwen3-moe")
        XCTAssertTrue(plan.biases.isEmpty)
        XCTAssertEqual(plan.biasBytes, 0)
        XCTAssertEqual(plan.architecture.bias, .none)
        let layout = try XCTUnwrap(plan.projection(at: "model.layers.0.mlp.switch_mlp.gate_proj")?.layout)
        XCTAssertEqual(layout.quantization?.bits, 4)
        XCTAssertTrue(layout.stacked)
    }

    func testOLMoEBiasIsOptionalOnBothSides() throws {
        // Module with bias, checkpoint without: the zero bias stays, as the
        // resident model keeps its zero-initialized bias.
        let noBias = fixture { Fixtures.block(experts: 8, bits: 4, bias: []) }
        let zeroPlan = try makePlan(noBias, Fixtures.descriptors(bias: true), architecture: "olmoe")
        XCTAssertEqual(zeroPlan.architecture.name, "olmoe")
        XCTAssertEqual(zeroPlan.biases.count, 3)
        XCTAssertTrue(zeroPlan.biases.values.allSatisfy { $0.isZero && $0.rows.isEmpty })
        XCTAssertEqual(zeroPlan.biasBytes, 0)
        // Module with bias and checkpoint with bias: resident rows.
        let withBias = fixture { Fixtures.block(experts: 8, bits: 4, bias: ["gate_proj", "up_proj", "down_proj"]) }
        let biasPlan = try makePlan(withBias, Fixtures.descriptors(bias: true), architecture: "olmoe")
        XCTAssertEqual(biasPlan.biases["model.layers.0.mlp.switch_mlp.up_proj"]?.rows.count, 8)
        // Module without bias and checkpoint without: fine too.
        let plain = fixture { Fixtures.block(experts: 8, bits: 4, bias: []) }
        XCTAssertEqual(try makePlan(plain, Fixtures.descriptors(), architecture: "olmoe").biases.count, 0)
    }

    func testLFM2AndMixtralAdaptersByNameAndBlockPath() throws {
        XCTAssertEqual(Architectures.detect(modelType: "lfm2", paths: []).name, "lfm2-moe")
        XCTAssertEqual(Architectures.detect(modelType: "MixtralForCausalLM", paths: []).name, "mixtral")
        XCTAssertEqual(Architectures.detect(modelType: "GptOssForCausalLM", paths: []).name, "gpt-oss")
        // A switch_mlp block without a declared type gets the generic adapter.
        XCTAssertEqual(Architectures.detect(modelType: "unknown_moe", paths: ["model.layers.0.mlp.switch_mlp.gate_proj"]).name, "switch-experts")
    }

    func testPerExpertLayoutPlansWithFixedRangesPerExpert() throws {
        let block = "model.layers.0.mlp.switch_mlp"
        let fixture = fixture { Fixtures.block(experts: 8, bits: 4, stacked: false) }
        let plan = try makePlan(fixture, Fixtures.descriptors())
        let group = try XCTUnwrap(plan.groups.first)
        XCTAssertEqual(group.path, "model.layers.0.mlp")
        XCTAssertEqual(group.namespaces, ["model.layers.0.mlp.experts", "model.layers.0.mlp.experts", "model.layers.0.mlp.experts"])
        let gate = try XCTUnwrap(plan.projection(at: "\(block).gate_proj")?.layout)
        XCTAssertFalse(gate.stacked)
        XCTAssertEqual(gate.weight.count, 8)
        XCTAssertEqual(gate.weightShape, [256, 16])
        // Each expert's weight is the expert's own tensor.
        let store = try fixture.store()
        for expert in 0 ..< 8 {
            XCTAssertEqual(gate.weight[expert], store.tensors["model.layers.0.mlp.experts.\(expert).gate_proj.weight"]?.range)
        }
        let unit = plan.tensors(of: ExpertUnit(group: 0, expert: 3))
        XCTAssertEqual(unit.map(\.name), ["gate_proj.weight", "gate_proj.scales", "up_proj.weight", "up_proj.scales", "down_proj.weight", "down_proj.scales"])
    }

    func testMixtralProjectionNamesMapInOrder() throws {
        let block = "model.layers.0.mlp.switch_mlp"
        // Mixtral names its projections w1 (gate), w2 (down) and w3 (up).
        var tensors: [String: SafetensorsWriter.Tensor] = [:]
        for expert in 0 ..< 4 {
            for (name, shape) in [("w1", [256, 128]), ("w3", [256, 128]), ("w2", [128, 256])] as! [(String, [Int])] {
                tensors["model.layers.0.mlp.experts.\(expert).\(name).weight"] = .tensor(shape, .bfloat16, seed: UInt32(expert))
            }
        }
        let fixture = fixture {
            let url = FileManager.default.temporaryDirectory.appending(path: "mixtral-\(UUID()).safetensors")
            try! SafetensorsWriter.write(SafetensorsWriter.file(tensors), to: url)
            return Fixture(url: url, tensors: tensors)
        }
        let plan = try makePlan(fixture, Fixtures.descriptors(block, experts: 4, hidden: 128, intermediate: 256))
        let gate = try XCTUnwrap(plan.projection(at: "\(block).gate_proj")?.layout)
        XCTAssertEqual(gate.weight.count, 4)
        // gate is w1, down is w2, up is w3: the down projection reads [128, 256].
        let down = try XCTUnwrap(plan.projection(at: "\(block).down_proj")?.layout)
        XCTAssertEqual(down.weightShape, [128, 256])
        XCTAssertEqual(gate.weightShape, [256, 128])
    }

    // MARK: Rejections

    func testQuantizingFloatingExpertsIsRejected() throws {
        let fixture = fixture { Fixtures.block(experts: 8, bits: nil) }
        XCTAssertThrowsError(try makePlan(fixture, Fixtures.descriptors(), quantizing: true)) {
            XCTAssertEqual($0 as? ExpertPlanError, .unsupported("its experts would be quantized while loading"))
        }
    }

    func testUnknownQuantizationIsRejected() throws {
        let fixture = fixture { Fixtures.block(experts: 8, bits: 5) }
        XCTAssertThrowsError(try makePlan(fixture, Fixtures.descriptors())) {
            XCTAssertEqual($0 as? ExpertPlanError, .unsupported("the expert tensors of model.layers.0.mlp.switch_mlp.gate_proj use an unknown quantization"))
        }
    }

    func testMismatchingDimensionsAreRejected() throws {
        let fixture = fixture { Fixtures.block(experts: 8, hidden: 128, intermediate: 256, bits: 4) }
        XCTAssertThrowsError(try makePlan(fixture, Fixtures.descriptors(experts: 8, hidden: 64, intermediate: 256)))
        XCTAssertThrowsError(try makePlan(fixture, Fixtures.descriptors(experts: 8, hidden: 128, intermediate: 128)))
    }

    func testMissingExpertIsReported() throws {
        let block = "model.layers.0.mlp.switch_mlp"
        let base = fixture { Fixtures.block(experts: 8, bits: 4, stacked: false) }
        var tensors = base.tensors
        tensors.removeValue(forKey: "model.layers.0.mlp.experts.5.down_proj.weight")
        let broken = fixture {
            let url = FileManager.default.temporaryDirectory.appending(path: "hole-\(UUID()).safetensors")
            try! SafetensorsWriter.write(SafetensorsWriter.file(tensors), to: url)
            return Fixture(url: url, tensors: tensors)
        }
        XCTAssertThrowsError(try makePlan(broken, Fixtures.descriptors())) {
            XCTAssertEqual($0 as? ExpertPlanError, .unsupported("expert 5 of \(block).down_proj is missing"))
        }
    }

    func testNoSwitchProjectionsCannotOffload() {
        XCTAssertThrowsError(try ExpertPlanner.plan(PlanInput(
            tensors: [:], descriptors: [], quantizing: false, modelBytes: 0, architectureHint: nil)))
    }

    // MARK: Blocks

    func testBlocksAreNumberedInLayerOrderWithNumericPaths() throws {
        let descriptors = Fixtures.descriptors("model.layers.10.mlp.switch_mlp", experts: 4, hidden: 64, intermediate: 32)
            + Fixtures.descriptors("model.layers.2.mlp.switch_mlp", experts: 4, hidden: 64, intermediate: 32)
        let store = try Fixtures.block(experts: 4, hidden: 64, intermediate: 32, bits: 4).store()
        var tensors = store.tensors
        for (name, tensor) in store.tensors {
            tensors[name.replacingOccurrences(of: "layers.0", with: "layers.10")] = tensor
            tensors[name.replacingOccurrences(of: "layers.0", with: "layers.2")] = tensor
        }
        let plan = try ExpertPlanner.plan(PlanInput(
            tensors: tensors, descriptors: descriptors, quantizing: false, modelBytes: 0, architectureHint: nil))
        XCTAssertEqual(plan.groups.map(\.id), [0, 1])
        XCTAssertEqual(plan.groups.map(\.path), ["model.layers.2.mlp", "model.layers.10.mlp"])
        XCTAssertEqual(plan.group(containing: "model.layers.10.mlp.switch_mlp.up_proj")?.id, 1)
        XCTAssertTrue(PathOrder.isBefore("model.layers.9.mlp", "model.layers.10.mlp"))
        XCTAssertFalse(PathOrder.isBefore("model.layers.10.mlp", "model.layers.9.mlp"))
    }

    func testStackedSlicesAreFixedStrideOverTheLeadingAxis() throws {
        let block = "model.layers.0.mlp.switch_mlp"
        let fixture = fixture { Fixtures.block(experts: 8, hidden: 128, intermediate: 256, bits: 4) }
        let plan = try makePlan(fixture, Fixtures.descriptors(experts: 8, hidden: 128, intermediate: 256))
        let store = try fixture.store()
        let weight = try XCTUnwrap(store.tensors["\(block).gate_proj.weight"])
        let stride = weight.range.length / 8
        let layout = try XCTUnwrap(plan.projection(at: "\(block).gate_proj")?.layout)
        for expert in 0 ..< 8 {
            XCTAssertEqual(layout.weight[expert], ByteRange(file: 0, offset: weight.range.offset + stride * Int64(expert), length: stride))
        }
        XCTAssertEqual(layout.bytesPerExpert, weight.range.length / 8 + (store.tensors["\(block).gate_proj.scales"]?.range.length ?? 0) / 8)
        // The typed tensors of one expert carry the expert's shapes and dtypes.
        let typed = plan.unitTensors(ExpertUnit(group: 0, expert: 2))
        XCTAssertEqual(typed.map(\.info.dtype), [.uint32, .uint8, .uint32, .uint8, .uint32, .uint8])
        XCTAssertEqual(typed.first?.info.shape, [256, 16])
    }
}
