// Storage offload for mixture-of-experts checkpoints.
//
// MLX materializes every tensor of a model in unified memory, so a
// mixture-of-experts model whose routed experts exceed the memory budget
// cannot load -- although a token only consults a few experts per layer. In
// storage mode the loader never reads the expert tensors: each expert
// projection reads back the experts its tokens route to and keeps the most
// recently used ones in a small cache. Everything else (attention,
// embeddings, norms, the router) stays resident.
//
// The mechanism relies on two properties of the checkpoint and the model:
// - quantized MLX checkpoints store the experts of a projection as one
//   stacked tensor whose leading axis is the expert, so every expert is a
//   contiguous byte range in the file;
// - every expert projection is a ``SwitchLinear``, exposed as a leaf module,
//   which ``Module/update(modules:)`` can replace.

import Foundation
import MLX
import MLXNN
import os

/// How the engine treats the routed experts of a mixture-of-experts model.
public enum ExpertStorageMode: String, Sendable {
    /// Offload the experts when the model does not fit in memory.
    case automatic
    /// Always offload the experts.
    case on
    /// Never offload; a model that does not fit fails to load.
    case off
}

/// The outcome of the storage decision for the loaded model.
public struct ExpertStorageStatus: Sendable, Equatable {
    public let active: Bool
    public let projections: Int
    public let experts: Int
    /// Expert tensors left on storage.
    public let coldBytes: Int64
    /// Tensors read into memory.
    public let hotBytes: Int64
    /// Budget of the in-memory cache for recently used experts.
    public let cacheBytes: Int64

    public static let inactive = ExpertStorageStatus(
        active: false, projections: 0, experts: 0, coldBytes: 0, hotBytes: 0, cacheBytes: 0)
}

public enum ExpertStorageError: Error, LocalizedError {
    case unsupported(String)
    case tooLarge(String)

    public var errorDescription: String? {
        switch self {
        case .unsupported(let reason):
            "Storage offload is not available for this model: \(reason)."
        case .tooLarge(let reason):
            "This model does not fit even with storage offload: \(reason)."
        }
    }
}

/// A tensor in a safetensors file.
struct TensorLocation: Sendable {
    let file: Int
    /// Byte offset of the tensor data in the file.
    let offset: Int64
    let length: Int64
    let dtype: DType
    let shape: [Int]
}

/// One expert's tensors in the checkpoint.
struct ExpertTensors: Sendable {
    let weight: TensorLocation
    let scales: TensorLocation?
    let biases: TensorLocation?

    var bytes: Int64 { weight.length + (scales?.length ?? 0) + (biases?.length ?? 0) }
}

/// The storage layout of one expert projection (gate, up, down or a fused
/// gate-up projection): the tensors of every expert slot, in slot order.
struct ExpertProjectionPlan: Sendable {
    let path: String
    /// Namespace of the expert tensors in the checkpoint; the loader must
    /// not read anything under it.
    let namespace: String
    let experts: Int
    let tensors: [ExpertTensors]
    /// The quantization of the expert tensors: group size, bits per weight
    /// and mode. Nil for floating-point experts.
    let quantization: (groupSize: Int, bits: Int, mode: QuantizationMode)?

    /// Shape of one expert's packed weights.
    var expertShape: [Int] { tensors[0].weight.shape }
    var scalesShape: [Int]? { tensors[0].scales?.shape }
    var biasesShape: [Int]? { tensors[0].biases?.shape }
    var bytesPerExpert: Int64 { tensors[0].bytes }
}

extension TensorLocation {
    /// The slice of a stacked tensor for one expert: the expert axis comes
    /// first, so every expert is one contiguous byte range.
    func expert(_ index: Int, of experts: Int) -> TensorLocation {
        let stride = length / Int64(experts)
        return TensorLocation(
            file: file, offset: offset + stride * Int64(index), length: stride,
            dtype: dtype, shape: Array(shape.dropFirst()))
    }
}

/// One expert's tensors, ready for the quantized matmul.
struct ExpertSlice {
    let weight: MLXArray
    let scales: MLXArray?
    let biases: MLXArray?
    let bytes: Int64
}

/// A memory-mapped safetensors file. Random access avoids read-ahead for the
/// experts that are not routed to.
final class WeightFile: @unchecked Sendable {
    let url: URL
    let size: Int64
    private let descriptor: Int32
    private var mapping: UnsafeRawPointer?

    init(url: URL) throws {
        self.url = url
        descriptor = Darwin.open(url.path, O_RDONLY)
        guard descriptor >= 0 else {
            throw ExpertStorageError.unsupported("could not open \(url.lastPathComponent)")
        }
        var info = stat()
        fstat(descriptor, &info)
        size = Int64(info.st_size)
    }

    deinit {
        if let mapping {
            munmap(UnsafeMutableRawPointer(mutating: mapping), Int(size))
        }
        Darwin.close(descriptor)
    }

    func map() throws {
        guard mapping == nil else { return }
        guard let raw = mmap(nil, Int(size), PROT_READ, MAP_PRIVATE, descriptor, 0),
            raw != UnsafeMutableRawPointer(bitPattern: -1)
        else {
            throw ExpertStorageError.unsupported("could not map \(url.lastPathComponent)")
        }
        madvise(raw, Int(size), MADV_RANDOM)
        mapping = UnsafeRawPointer(raw)
    }

    func bytes(offset: Int64, length: Int64) -> Data {
        Data(bytes: mapping!.advanced(by: Int(offset)), count: Int(length))
    }

    /// Parses the safetensors header without reading any tensor data.
    func locations(file: Int) throws -> [String: TensorLocation] {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        guard let countData = try handle.read(upToCount: 8), countData.count == 8 else {
            throw ExpertStorageError.unsupported("\(url.lastPathComponent) has no safetensors header")
        }
        let count = Int(countData.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) })
        guard let headerData = try handle.read(upToCount: count), let header = try JSONSerialization.jsonObject(with: headerData) as? [String: [String: Any]] else {
            throw ExpertStorageError.unsupported("\(url.lastPathComponent) has an unreadable header")
        }
        var tensors: [String: TensorLocation] = [:]
        for (name, info) in header where name != "__metadata__" {
            guard let dtype = Self.dtype(info["dtype"] as? String),
                let shape = (info["shape"] as? [NSNumber])?.map(\.intValue),
                let offsets = (info["data_offsets"] as? [NSNumber])?.map(\.intValue),
                offsets.count == 2
            else { continue }
            tensors[name] = TensorLocation(
                file: file, offset: Int64(count) + 8 + Int64(offsets[0]),
                length: Int64(offsets[1] - offsets[0]), dtype: dtype, shape: shape)
        }
        return tensors
    }

    private static func dtype(_ name: String?) -> DType? {
        switch name {
        case "F16": .float16
        case "BF16": .bfloat16
        case "F32": .float32
        case "U8": .uint8
        case "U16": .uint16
        case "U32": .uint32
        case "I8": .int8
        case "I16": .int16
        case "I32": .int32
        default: nil
        }
    }
}

/// Least-recently-used cache of expert tensors, bounded by bytes.
final class ExpertCache: @unchecked Sendable {
    private struct Entry {
        let slice: ExpertSlice
        var tick: UInt64
    }

    private let lock = NSLock()
    private var entries: [String: Entry] = [:]
    private var budget: Int64
    private var used: Int64 = 0
    private var tick: UInt64 = 0

    init(budget: Int64) {
        self.budget = budget
    }

    func setBudget(_ bytes: Int64) {
        lock.withLock {
            budget = bytes
            evictLocked()
        }
    }

    func slice(forKey key: String) -> ExpertSlice? {
        lock.withLock {
            tick += 1
            guard var entry = entries[key] else { return nil }
            entry.tick = tick
            entries[key] = entry
            return entry.slice
        }
    }

    func insert(_ slice: ExpertSlice, forKey key: String) {
        lock.withLock {
            guard entries[key] == nil else { return }
            tick += 1
            entries[key] = Entry(slice: slice, tick: tick)
            used += slice.bytes
            evictLocked()
        }
    }

    /// Drops every cached expert and halves the budget.
    func shrink() {
        lock.withLock {
            budget /= 2
            entries.removeAll()
            used = 0
        }
    }

    func removeAll() {
        lock.withLock {
            entries.removeAll()
            used = 0
        }
    }

    private func evictLocked() {
        while used > budget, let oldest = entries.min(by: { $0.value.tick < $1.value.tick }) {
            used -= oldest.value.slice.bytes
            entries.removeValue(forKey: oldest.key)
        }
    }
}

/// The experts of one chunk, stacked along the expert axis.
struct LocalExperts {
    let weights: MLXArray
    let scales: MLXArray?
    let biases: MLXArray?
}

/// Collects expert tensors from several threads; each index is written once.
private final class SliceBox: @unchecked Sendable {
    var data: [Data?]

    init(count: Int) {
        data = [Data?](repeating: nil, count: count)
    }
}

/// The storage offload engine. Configure it before loading a model; the
/// weight loader asks it to plan the offload and installs the storage-backed
/// expert projections.
public final class ExpertStorage: @unchecked Sendable {
    public static let shared = ExpertStorage()

    /// Memory kept free for the key/value cache and working buffers.
    public static let reserveBytes: Int64 = 512 * 1024 * 1024

    private let lock = NSLock()
    private var mode: ExpertStorageMode = .automatic
    private var cacheBytes: Int64 = 0
    private var chunkBytes: Int64 = 256 * 1024 * 1024
    private var plans: [ExpertProjectionPlan] = []
    private var files: [WeightFile] = []
    private let cache: ExpertCache
    private var statusValue = ExpertStorageStatus.inactive

    private init() {
        cacheBytes = ExpertStorage.defaultCacheBytes()
        cache = ExpertCache(budget: cacheBytes)
    }

    public var status: ExpertStorageStatus {
        lock.withLock { statusValue }
    }

    var isActive: Bool {
        lock.withLock { statusValue.active }
    }

    /// A quarter of the available memory, between 128 MB and 1 GB.
    public static func defaultCacheBytes() -> Int64 {
        let available = availableMemory
        return min(1024 * 1024 * 1024, max(128 * 1024 * 1024, available / 4))
    }

    /// Memory the app may still allocate. The precise figure exists on iOS;
    /// macOS reports physical memory, which keeps automatic mode conservative
    /// on a dev machine while forced mode still exercises the offload.
    public static var availableMemory: Int64 {
        #if os(iOS)
        Int64(os_proc_available_memory())
        #else
        Int64(ProcessInfo.processInfo.physicalMemory)
        #endif
    }

    /// Sets the policy for the next model load.
    ///
    /// - Parameters:
    ///   - mode: when to offload
    ///   - cacheBytes: budget of the in-memory expert cache (0: default)
    ///   - chunkBytes: experts loaded at once while prefilling (0: default)
    public func configure(mode: ExpertStorageMode, cacheBytes: Int64 = 0, chunkBytes: Int64 = 0) {
        lock.withLock {
            self.mode = mode
            if cacheBytes > 0 { self.cacheBytes = cacheBytes }
            if chunkBytes > 0 { self.chunkBytes = chunkBytes }
        }
    }

    /// Gives memory back without unloading; experts are re-read when needed.
    public func trim() {
        cache.shrink()
    }

    /// Releases the files and cached experts of the previous model.
    public func release() {
        lock.withLock {
            plans = []
            files = []
            statusValue = .inactive
            cache.removeAll()
        }
    }

    /// Decides whether the model needs storage offload and plans it.
    ///
    /// Returns the namespaces of the expert tensors, which the loader must not
    /// read. Throws when offload is needed but impossible.
    func prepare(model: BaseLanguageModel, urls: [URL], quantizing: Bool) throws -> [String] {
        try lock.withLock {
            plans = []
            files = []
            statusValue = .inactive
            cache.removeAll()

            let modelBytes = urls.reduce(Int64(0)) { total, url in
                total + Int64((try? url.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0)
            }
            let available = ExpertStorage.availableMemory
            let wanted: Bool
            switch mode {
            case .off: wanted = false
            case .on: wanted = true
            case .automatic: wanted = modelBytes > available - ExpertStorage.reserveBytes
            }
            guard wanted else { return [] }

            files = try urls.map { try WeightFile(url: $0) }
            var tensors: [String: TensorLocation] = [:]
            for (index, file) in files.enumerated() {
                tensors.merge(try file.locations(file: index)) { _, new in new }
            }

            var planned: [ExpertProjectionPlan] = []
            let perExpert = ExpertStorage.perExpertProjections(tensors)
            for (path, module) in model.leafModules().flattened() {
                guard let linear = module as? SwitchLinear else { continue }
                planned.append(try plan(
                    path: path, linear: linear, tensors: tensors, perExpert: perExpert, quantizing: quantizing))
            }
            guard !planned.isEmpty else {
                throw ExpertStorageError.unsupported("its experts are not routed through switch projections")
            }
            let coldBytes = planned.reduce(Int64(0)) { $0 + $1.bytesPerExpert * Int64($1.experts) }
            let hotBytes = modelBytes - coldBytes
            guard hotBytes + ExpertStorage.reserveBytes / 2 < available else {
                throw ExpertStorageError.tooLarge(
                    "the resident weights need \(hotBytes >> 20) MB but only \(available >> 20) MB are available")
            }
            for file in files {
                try file.map()
            }
            plans = planned
            cache.setBudget(min(cacheBytes, max(64 * 1024 * 1024, available - hotBytes - ExpertStorage.reserveBytes)))
            statusValue = ExpertStorageStatus(
                active: true, projections: planned.count, experts: planned[0].experts,
                coldBytes: coldBytes, hotBytes: hotBytes, cacheBytes: cacheBytes)
            return planned.map(\.namespace)
        }
    }

    private func plan(
        path: String, linear: SwitchLinear, tensors: [String: TensorLocation],
        perExpert: [String: Set<String>], quantizing: Bool
    ) throws -> ExpertProjectionPlan {
        let experts = linear.numExperts
        let components = path.split(separator: ".").map(String.init)
        let projection = components.last ?? path
        let parent = components.dropLast(2).joined(separator: ".")
        guard linear.bias == nil, tensors["\(path).bias"] == nil else {
            throw ExpertStorageError.unsupported("its experts carry biases")
        }

        var namespace: String
        var slots: [ExpertTensors]
        if let weight = tensors["\(path).weight"], weight.shape.first == experts {
            // Stacked layout: the projection's own tensors hold every expert.
            let scales = tensors["\(path).scales"]
            let biases = tensors["\(path).biases"]
            namespace = path
            slots = (0 ..< experts).map { index in
                ExpertTensors(
                    weight: weight.expert(index, of: experts),
                    scales: scales?.expert(index, of: experts),
                    biases: biases?.expert(index, of: experts))
            }
        } else {
            // Per-expert layout: one tensor per expert under the parent module,
            // named after the checkpoint's own projection names. Candidates
            // read "<container>.<projection>", e.g. "experts.gate_proj".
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
                throw ExpertStorageError.unsupported("its expert tensors use unknown names")
            }
            let parts = match.split(separator: ".").map(String.init)
            let container = parts.dropLast().joined(separator: ".")
            let name = parts.last ?? match
            namespace = "\(parent).\(container)"
            slots = []
            for index in 0 ..< experts {
                let base = "\(parent).\(container).\(index).\(name)."
                guard let weight = tensors[base + "weight"] else {
                    throw ExpertStorageError.unsupported("expert \(index) of \(path) is missing")
                }
                slots.append(ExpertTensors(
                    weight: weight, scales: tensors[base + "scales"], biases: tensors[base + "biases"]))
            }
        }
        for (index, slot) in slots.enumerated() {
            guard slot.weight.shape == slots[0].weight.shape,
                slot.scales?.shape == slots[0].scales?.shape,
                slot.biases?.shape == slots[0].biases?.shape
            else {
                throw ExpertStorageError.unsupported("expert \(index) of \(path) differs from the others")
            }
        }

        // The model converts its expert modules to quantized layers while
        // loading, so the checkpoint tensors decide the quantization.
        let weight = slots[0].weight
        let outputs = linear.outputDims
        let inputs = linear.inputDims
        guard weight.shape.count == 2, weight.shape[0] == outputs else {
            throw ExpertStorageError.unsupported("the expert tensors of \(path) do not match the model")
        }
        var quantization: (groupSize: Int, bits: Int, mode: QuantizationMode)?
        if let scales = slots[0].scales {
            // Weights are packed into uint32 words: 32 / bits of them per word.
            let bits = weight.shape[1] * 32 / inputs
            guard [2, 3, 4, 6, 8].contains(bits), scales.shape.count == 2,
                scales.shape[0] == outputs, inputs.isMultiple(of: scales.shape[1]),
                inputs / scales.shape[1] > 0
            else {
                throw ExpertStorageError.unsupported("the expert tensors of \(path) use an unknown quantization")
            }
            let groupSize = inputs / scales.shape[1]
            let biases = slots[0].biases
            let mode: QuantizationMode =
                biases == nil && groupSize == 32 && scales.dtype == .uint8 ? .mxfp4 : .affine
            quantization = (groupSize, bits, mode)
        } else {
            guard weight.shape == [outputs, inputs] else {
                throw ExpertStorageError.unsupported("the expert tensors of \(path) do not match the model")
            }
            // Quantizing floating-point experts on load would read them all.
            guard !quantizing else {
                throw ExpertStorageError.unsupported("its experts would be quantized while loading")
            }
        }
        return ExpertProjectionPlan(
            path: path, namespace: namespace, experts: experts, tensors: slots,
            quantization: quantization)
    }

    /// Expert projections found under each parent module in a per-expert
    /// layout: `model.layers.0.mlp` -> {"experts.gate_proj", "experts.up_proj", ...}.
    private static func perExpertProjections(_ tensors: [String: TensorLocation]) -> [String: Set<String>] {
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

    /// Applies the non-expert weights and installs the storage-backed expert
    /// projections. The expert tensors were never read.
    func apply(
        _ weights: [String: MLXArray], quantization: BaseConfiguration.PerLayerQuantization?,
        to model: BaseLanguageModel
    ) throws {
        let plans = lock.withLock { self.plans }
        guard !plans.isEmpty else { return }
        // Convert the resident layers the checkpoint quantized, exactly as the
        // regular loader does. The expert projections have no scales in
        // `weights`, so they stay untouched until replaced below.
        if let quantization {
            MLXNN.quantize(model: model) { path, _ in
                guard weights["\(path).scales"] != nil else { return nil }
                return quantization.quantization(layer: path)?.asTuple
            }
        }
        try model.update(
            parameters: ModuleParameters.unflattened(weights), verify: [.noUnusedKeys, .shapeMismatch])
        let byPath = Dictionary(uniqueKeysWithValues: plans.map { ($0.path, $0) })
        let replacements: [(String, Module)] = model.leafModules().flattened().compactMap { path, module in
            guard let plan = byPath[path] else { return nil }
            guard let linear = module as? SwitchLinear else { return nil }
            if let quantization = plan.quantization {
                return (
                    path,
                    StorageQuantizedSwitchLinear(
                        inputDims: linear.inputDims, outputDims: linear.outputDims,
                        numExperts: linear.numExperts, groupSize: quantization.groupSize,
                        bits: quantization.bits, mode: quantization.mode, plan: plan, storage: self)
                )
            }
            return (path, StorageSwitchLinear(linear, plan: plan, storage: self))
        }
        model.update(modules: ModuleChildren.unflattened(replacements))
    }

    /// Maps every routed expert to its position in the order of first use.
    static func routeSlots(_ ids: [UInt32], experts: Int) -> (order: [Int], slots: [Int]) {
        var order: [Int] = []
        var position = [Int](repeating: -1, count: experts)
        var slots = [Int](repeating: 0, count: ids.count)
        for (route, id) in ids.enumerated() {
            let expert = min(experts - 1, Int(id))
            if position[expert] < 0 {
                position[expert] = order.count
                order.append(expert)
            }
            slots[route] = position[expert]
        }
        return (order, slots)
    }

    /// Reads the experts of one chunk, from the cache or from storage, and
    /// stacks them for the gather matmul. Appends zero experts so routes
    /// outside the chunk contribute nothing.
    func stacked(for experts: [Int], plan: ExpertProjectionPlan, padding: Int) -> LocalExperts {
        let files = lock.withLock { self.files }
        var cached: [ExpertSlice?] = experts.map { cache.slice(forKey: key(plan, $0)) }
        let box = SliceBox(count: experts.count * (plan.tensors[0].scales == nil ? 1 : 2) + (plan.tensors[0].biases == nil ? 0 : experts.count))
        let reads = experts.indices.filter { cached[$0] == nil }
        DispatchQueue.concurrentPerform(iterations: reads.count) { index in
            let tensors = plan.tensors[experts[reads[index]]]
            box.data[index] = files[tensors.weight.file].bytes(
                offset: tensors.weight.offset, length: tensors.weight.length)
            if let scales = tensors.scales {
                box.data[reads.count + index] = files[scales.file].bytes(
                    offset: scales.offset, length: scales.length)
            }
            if let biases = tensors.biases {
                box.data[2 * reads.count + index] = files[biases.file].bytes(
                    offset: biases.offset, length: biases.length)
            }
        }
        for (index, expert) in reads.enumerated() {
            let slice = ExpertSlice(
                weight: MLXArray(box.data[index] ?? Data(), plan.expertShape, dtype: plan.tensors[0].weight.dtype),
                scales: plan.tensors[0].scales.map {
                    MLXArray(box.data[reads.count + index] ?? Data(), plan.scalesShape!, dtype: $0.dtype)
                },
                biases: plan.tensors[0].biases.map {
                    MLXArray(box.data[2 * reads.count + index] ?? Data(), plan.biasesShape!, dtype: $0.dtype)
                },
                bytes: plan.bytesPerExpert)
            cache.insert(slice, forKey: key(plan, expert))
            cached[reads[index]] = slice
        }
        let found = cached.map { $0! }
        var weights = found.map(\.weight)
        var scales = found.compactMap(\.scales)
        var biases = found.compactMap(\.biases)
        if padding > 0 {
            weights.append(contentsOf: repeatElement(
                MLXArray.zeros(plan.expertShape, dtype: plan.tensors[0].weight.dtype), count: padding))
            if plan.tensors[0].scales != nil {
                scales.append(contentsOf: repeatElement(
                    MLXArray.zeros(plan.scalesShape!, dtype: plan.tensors[0].scales!.dtype), count: padding))
            }
            if plan.tensors[0].biases != nil {
                biases.append(contentsOf: repeatElement(
                    MLXArray.zeros(plan.biasesShape!, dtype: plan.tensors[0].biases!.dtype), count: padding))
            }
        }
        // The gather matmul indexes the expert axis, so the slices are
        // stacked along a new leading axis, never concatenated.
        return LocalExperts(
            weights: MLX.stacked(weights),
            scales: plan.tensors[0].scales == nil ? nil : MLX.stacked(scales),
            biases: plan.tensors[0].biases == nil ? nil : MLX.stacked(biases))
    }

    func chunkCapacity(for plan: ExpertProjectionPlan) -> Int {
        let budget = lock.withLock { chunkBytes }
        return max(1, Int(budget / max(1, plan.bytesPerExpert)))
    }

    private func key(_ plan: ExpertProjectionPlan, _ expert: Int) -> String {
        "\(plan.path).\(expert)"
    }
}

/// An expert projection whose weights stay on storage.
///
/// The router output is evaluated to learn the experts of the current tokens;
/// those experts are read and the quantized gather matmul runs over them
/// alone. Routes are processed in chunks so a long prompt, which can touch
/// every expert, never materializes more than one chunk at a time; routes
/// outside a chunk use a zero expert and contribute nothing.
public final class StorageQuantizedSwitchLinear: QuantizedSwitchLinear, @unchecked Sendable {
    private let plan: ExpertProjectionPlan
    private unowned let storage: ExpertStorage

    init(
        inputDims: Int, outputDims: Int, numExperts: Int,
        groupSize: Int, bits: Int, mode: QuantizationMode,
        plan: ExpertProjectionPlan, storage: ExpertStorage
    ) {
        self.plan = plan
        self.storage = storage
        super.init(
            inputDims: inputDims, outputDims: outputDims, numExperts: numExperts,
            groupSize: groupSize, bits: bits, mode: mode,
            weight: MLXArray.zeros([1, 1], dtype: .uint32),
            scales: MLXArray.zeros([1, 1], dtype: plan.tensors[0].scales?.dtype ?? .float16),
            biases: nil, bias: nil)
    }

    override public func callAsFunction(
        _ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false
    ) -> MLXArray {
        let ids = indices.flattened().asType(.uint32).asArray(UInt32.self)
        let (order, slots) = ExpertStorage.routeSlots(ids, experts: plan.experts)
        let capacity = storage.chunkCapacity(for: plan)

        var output: MLXArray?
        var start = 0
        while start < order.count {
            let chunk = Array(order[start ..< min(order.count, start + capacity)])
            let padding = start == 0 && chunk.count == order.count ? 0 : 1
            let local = storage.stacked(for: chunk, plan: plan, padding: padding)
            guard let scales = local.scales else {
                fatalError("a quantized projection has no expert scales")
            }
            let routes = slots.map { slot in
                UInt32(start <= slot && slot < start + chunk.count ? slot - start : chunk.count)
            }
            let result = MLX.gatherQuantizedMM(
                x,
                local.weights,
                scales: scales,
                biases: local.biases,
                rhsIndices: MLXArray(routes).reshaped(indices.shape),
                transpose: true,
                groupSize: groupSize,
                bits: bits,
                mode: mode,
                sortedIndices: false)
            let sum = output.map { $0 + result } ?? result
            if chunk.count < order.count { MLX.eval(sum) }
            output = sum
            start += chunk.count
        }
        return output ?? MLXArray()
    }
}

/// The unquantized counterpart, for checkpoints that store experts in
/// bfloat16 or float16.
public final class StorageSwitchLinear: SwitchLinear, @unchecked Sendable {
    private let plan: ExpertProjectionPlan
    private unowned let storage: ExpertStorage

    init(_ other: SwitchLinear, plan: ExpertProjectionPlan, storage: ExpertStorage) {
        self.plan = plan
        self.storage = storage
        super.init(
            inputDims: other.inputDims, outputDims: other.outputDims, numExperts: other.numExperts,
            weight: MLXArray.zeros([1, 1], dtype: other.weight.dtype), bias: nil)
    }

    override public func callAsFunction(
        _ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false
    ) -> MLXArray {
        let ids = indices.flattened().asType(.uint32).asArray(UInt32.self)
        let (order, slots) = ExpertStorage.routeSlots(ids, experts: plan.experts)
        let capacity = storage.chunkCapacity(for: plan)

        var output: MLXArray?
        var start = 0
        while start < order.count {
            let chunk = Array(order[start ..< min(order.count, start + capacity)])
            let padding = start == 0 && chunk.count == order.count ? 0 : 1
            let local = storage.stacked(for: chunk, plan: plan, padding: padding)
            let routes = slots.map { slot in
                UInt32(start <= slot && slot < start + chunk.count ? slot - start : chunk.count)
            }
            let result = MLX.gatherMM(
                x, local.weights.swappedAxes(-1, -2),
                rhsIndices: MLXArray(routes).reshaped(indices.shape),
                sortedIndices: false)
            let sum = output.map { $0 + result } ?? result
            if chunk.count < order.count { MLX.eval(sum) }
            output = sum
            start += chunk.count
        }
        return output ?? MLXArray()
    }
}
