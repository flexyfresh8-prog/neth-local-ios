// Storage offload for mixture-of-experts checkpoints: the Hyperdrive engine.
//
// MLX materializes every tensor of a model in unified memory, so a
// mixture-of-experts model whose routed experts exceed the memory budget
// cannot load -- although a token only consults a few experts per layer. In
// storage mode the loader never reads the expert tensors: each expert
// projection asks the Hyperdrive engine for the experts its tokens route to,
// keeps the recently used ones in a segmented cache and reads the rest from
// the weight files. Everything else (attention, embeddings, norms, the
// router and -- resident in memory -- the expert biases) stays loaded.
//
// The engine lives in HyperdriveCore (plan, storage, cache, prefetch, budget,
// telemetry); this file binds it to MLX: it plans a model, creates the
// engine, loads the resident biases and installs the storage-backed
// projections. ``ExpertReader`` performs the reads.
//
// The mechanism relies on two properties of the checkpoint and the model:
// - every expert projection is a ``SwitchLinear``, exposed as a leaf module,
//   which ``Module/update(modules:)`` can replace;
// - the experts of a projection are one stacked tensor whose leading axis
//   is the expert (one contiguous byte range per expert), or one tensor per
//   expert under the block. ``ExpertPlanner`` validates the exact layout.

import Foundation
import HyperdriveCore
import MLX
import MLXNN
#if canImport(Darwin)
import os
#endif

/// How the engine treats the routed experts of a mixture-of-experts model.
public enum ExpertStorageMode: String, Sendable {
    /// Offload the experts when the model does not fit in memory.
    case automatic
    /// Always offload the experts.
    case on
    /// Never offload; a model that does not fit fails to load.
    case off
}

/// Tunables of the storage offload, applied to the next model load.
public struct HyperdriveOptions: Sendable, Equatable {
    /// Read ahead the experts the next passes are likely to route to.
    public var prefetch = true
    /// How the weight files are read.
    public var ioMode: IOMode = .pread
    /// Verify every expert against per-tensor checksums. The first load of a
    /// model reads its experts once to build the index.
    public var verifyChecksums = false
    /// Calls routing to at most this many distinct experts -- every decode
    /// step -- compute one matmul per expert over the cached arrays, which
    /// reads each weight once instead of stacking a copy. Larger calls
    /// (prefill) stack chunks of experts for the gather matmul, as does
    /// every call with 0.
    public var perExpertLimit = 32
    /// Segments, thresholds and pins of the expert cache.
    public var cache = CachePolicy()

    public init() {}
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
    /// Expert biases kept resident and added after every projection.
    public let biasBytes: Int64
    /// Budget of the in-memory cache for recently used experts.
    public let cacheBytes: Int64
    /// Architecture adapter the plan was validated against.
    public let architecture: String
    public let prefetch: Bool
    public let ioMode: IOMode
    /// Reads are verified against a checksum index.
    public let verifying: Bool

    public static let inactive = ExpertStorageStatus(
        active: false, projections: 0, experts: 0, coldBytes: 0, hotBytes: 0, biasBytes: 0,
        cacheBytes: 0, architecture: "", prefetch: false, ioMode: .automatic, verifying: false)
}

public enum ExpertStorageError: Error, LocalizedError {
    case unsupported(String)
    case tooLarge(String)
    case corrupt(String)

    public var errorDescription: String? {
        switch self {
        case .unsupported(let reason):
            "Storage offload is not available for this model: \(reason)."
        case .tooLarge(let reason):
            "This model does not fit even with storage offload: \(reason)."
        case .corrupt(let reason):
            "The expert storage is corrupt: \(reason)."
        }
    }

    /// Converts the planning and storage errors.
    static func wrap<T>(_ body: () throws -> T) throws -> T {
        do {
            return try body()
        } catch let error as ExpertPlanError {
            switch error {
            case .unsupported(let reason): throw ExpertStorageError.unsupported(reason)
            case .tooLarge(let reason): throw ExpertStorageError.tooLarge(reason)
            case .corrupt(let reason): throw ExpertStorageError.corrupt(reason)
            }
        } catch let error as StorageError {
            switch error {
            case .corrupt(let reason): throw ExpertStorageError.corrupt(reason)
            case .shortRead(let reason): throw ExpertStorageError.corrupt("a weight file ended early: \(reason)")
            case .cannotOpen(let name): throw ExpertStorageError.corrupt("the weight file \(name) could not be opened")
            }
        }
    }
}

/// The experts of one chunk, stacked along the expert axis.
struct LocalExperts {
    let weights: MLXArray
    let scales: MLXArray?
    let biases: MLXArray?
}

extension QuantizationKind {
    var mlx: QuantizationMode {
        switch self {
        case .affine: .affine
        case .mxfp4: .mxfp4
        }
    }
}

/// The storage offload engine. Configure it before loading a model; the
/// weight loader asks it to plan the offload and installs the storage-backed
/// expert projections.
public final class ExpertStorage: @unchecked Sendable {
    public static let shared = ExpertStorage()

    private static let logger = MLXLogger(label: "hyperdrive")

    /// Memory kept free for the key/value cache and working buffers.
    public static let reserveBytes: Int64 = 512 * 1024 * 1024
    /// The smallest useful cache.
    static let minimumCacheBytes: Int64 = 64 * 1024 * 1024

    private let lock = NSLock()
    private var mode: ExpertStorageMode = .automatic
    private var options = HyperdriveOptions()
    private var cacheBytes: Int64 = 0
    private var chunkBytes: Int64 = 256 * 1024 * 1024
    private var store: WeightStore?
    private var plan: ExpertPlan?
    private var engine: HyperdriveEngine?
    private var telemetryValue: Telemetry?
    private var checksums: ChecksumIndex?
    #if canImport(Darwin)
    private var pressure: MemoryPressureMonitor?
    #endif
    private var statusValue = ExpertStorageStatus.inactive
    /// The first failure of a projection since the model loaded; the
    /// projections cannot throw, so they record it and yield an output
    /// of NaN, which the engine surfaces after the pass.
    private var failure: Error?

    private init() {}

    public var status: ExpertStorageStatus {
        lock.withLock { statusValue }
    }

    var isActive: Bool {
        lock.withLock { statusValue.active }
    }

    /// Everything the engine counted since the model loaded.
    public var snapshot: TelemetrySnapshot? {
        lock.withLock { telemetryValue?.snapshot() }
    }

    /// The experts in the cache, for diagnostics.
    public func cachedUnits() -> [ExpertUnit] {
        lock.withLock { engine?.cachedUnits() ?? [] }
    }

    /// Drops cached experts so that the next demand reads them again.
    public func evictCache() {
        lock.withLock { engine?.evict([]) }
    }

    /// The first failure a projection recorded, clearing it.
    public func consumeFailure() -> Error? {
        lock.withLock {
            let failure = self.failure
            self.failure = nil
            return failure
        }
    }

    private func recordFailure(_ error: Error) {
        lock.withLock {
            if failure == nil { failure = error }
        }
        Self.logger.error("expert projection failed: \(error.localizedDescription)")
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
    ///   - cacheBytes: budget of the in-memory expert cache (0: everything
    ///     the resident weights leave free)
    ///   - chunkBytes: experts stacked at once while prefilling (0: default)
    ///   - options: prefetch, I/O mode, checksums and cache policy
    public func configure(
        mode: ExpertStorageMode, cacheBytes: Int64 = 0, chunkBytes: Int64 = 0,
        options: HyperdriveOptions = HyperdriveOptions()
    ) {
        lock.withLock {
            self.mode = mode
            self.cacheBytes = cacheBytes
            if chunkBytes > 0 { self.chunkBytes = chunkBytes }
            self.options = options
        }
    }

    /// Releases the engine, the files and the cached experts of the model.
    public func release() {
        lock.withLock { stopLocked() }
    }

    /// Stops the engine's threads and forgets the model. Callers hold `lock`.
    private func stopLocked() {
        failure = nil
        #if canImport(Darwin)
        pressure = nil
        #endif
        if let engine { engine.release() }
        engine = nil
        telemetryValue = nil
        checksums = nil
        plan = nil
        store = nil
        statusValue = .inactive
    }

    /// Decides whether the model needs storage offload and plans it.
    ///
    /// Returns the namespaces of the expert tensors, which the loader must not
    /// read. Throws when offload is needed but impossible.
    func prepare(model: BaseLanguageModel, urls: [URL], quantizing: Bool) throws -> [String] {
        try lock.withLock {
            stopLocked()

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

            guard !urls.isEmpty else {
                throw ExpertStorageError.unsupported("the model has no weight files")
            }
            let descriptors = Self.descriptors(of: model)
            guard !descriptors.isEmpty else {
                throw ExpertStorageError.unsupported("its experts are not routed through switch projections")
            }
            let architecture = Architectures.detect(
                modelType: Self.modelType(beside: urls.first!), paths: descriptors.map(\.path))

            // Every failure below is a reason this model cannot be offloaded.
            let store = try ExpertStorageError.wrap { try WeightStore(urls: urls, mode: options.ioMode) }
            let plan = try ExpertPlanner.plan(PlanInput(
                tensors: store.tensors, descriptors: descriptors, quantizing: quantizing,
                modelBytes: modelBytes, architectureHint: architecture.name))
            let hotBytes = plan.hotBytes
            guard hotBytes + ExpertStorage.reserveBytes / 2 < available else {
                throw ExpertStorageError.tooLarge(
                    "the resident weights need \(hotBytes >> 20) MB but only \(available >> 20) MB are available")
            }
            let checksums: ChecksumIndex?
            if options.verifyChecksums {
                checksums = try self.checksumIndex(store, plan)
            } else {
                checksums = nil
            }

            let headroom = available - hotBytes - ExpertStorage.reserveBytes
            let budget = max(
                ExpertStorage.minimumCacheBytes,
                min(cacheBytes > 0 ? cacheBytes : headroom, headroom))
            let telemetry = Telemetry()
            var configuration = EngineConfiguration()
            configuration.cache = options.cache
            configuration.prefetchEnabled = options.prefetch
            var budgetPolicy = BudgetPolicy()
            budgetPolicy.reserveBytes = ExpertStorage.reserveBytes
            let engine = HyperdriveEngine(
                plan: plan,
                loader: MLXExpertLoader(store: store, plan: plan, checksums: checksums),
                configuration: configuration,
                budget: budget,
                budgetPolicy: budgetPolicy,
                telemetry: telemetry,
                availableMemory: { ExpertStorage.availableMemory })

            self.store = store
            self.plan = plan
            self.engine = engine
            self.telemetryValue = telemetry
            self.checksums = checksums
            #if canImport(Darwin)
            // The system's memory pressure shrinks and restores the cache.
            pressure = MemoryPressureMonitor { [weak engine] level in engine?.setPressure(level) }
            #endif
            statusValue = ExpertStorageStatus(
                active: true, projections: plan.projectionCount, experts: plan.expertCount,
                coldBytes: plan.coldBytes, hotBytes: hotBytes, biasBytes: plan.biasBytes,
                cacheBytes: budget, architecture: plan.architecture.name, prefetch: options.prefetch,
                ioMode: options.ioMode, verifying: checksums != nil)
            return plan.namespaces
        }
    }

    /// The switch projections of the model, as the planner needs them.
    private static func descriptors(of model: BaseLanguageModel) -> [SwitchModuleDescriptor] {
        var descriptors: [SwitchModuleDescriptor] = []
        for (path, module) in model.leafModules().flattened() {
            guard let linear = module as? SwitchLinear else { continue }
            descriptors.append(SwitchModuleDescriptor(
                path: path, inputDims: linear.inputDims, outputDims: linear.outputDims,
                numExperts: linear.numExperts, biasShape: linear.bias?.shape))
        }
        return descriptors.sorted { PathOrder.isBefore($0.path, $1.path) }
    }

    /// The `model_type` of the checkpoint beside `url`, when it declares one.
    private static func modelType(beside url: URL) -> String? {
        struct Configuration: Decodable {
            let modelType: String?
            enum CodingKeys: String, CodingKey {
                case modelType = "model_type"
            }
        }
        let configuration = url.deletingLastPathComponent().appending(path: "config.json")
        guard let data = try? Data(contentsOf: configuration),
            let configuration = try? JSONDecoder().decode(Configuration.self, from: data)
        else { return nil }
        return configuration.modelType
    }

    /// The checksum index of the model: loaded when it matches the files,
    /// built from one pass over the experts otherwise.
    private func checksumIndex(_ store: WeightStore, _ plan: ExpertPlan) throws -> ChecksumIndex? {
        let directory = Self.checksumDirectory()
        let name = ChecksumIndex.name(store)
        let url = directory.appending(path: name)
        if let index = ChecksumIndex.load(from: url), index.matches(store) {
            return index
        }
        let built = try ExpertStorageError.wrap {
            try ExpertChecksums.build(store, plan)
        }
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try? built.save(to: url)
        return built
    }

    /// Where checksum indexes live: beside other app state, never in the
    /// model directory, which may be read-only.
    static func checksumDirectory() -> URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        return base.appending(path: "HyperdriveChecksums", directoryHint: .isDirectory)
    }

    /// The outcome of a full verification pass.
    public struct Verification: Sendable, Equatable {
        /// Tensors read and hashed.
        public let tensors: Int
        /// Tensors that differ from the checksum index, "group/expert/name".
        public let mismatches: [String]
        /// Tensors that could not be verified because the file ended inside them.
        public let unreadable: [String]
    }

    /// Reads every expert once and compares each tensor with the checksum
    /// index the engine verifies reads against. Without an index (verification
    /// was off at load) the pass builds one and installs it, so every later
    /// read is verified.
    public func verifyExperts(progress: ((Int, Int) -> Void)? = nil) throws -> Verification {
        let (store, plan) = lock.withLock { (self.store, self.plan) }
        guard let store, let plan else { throw ExpertStorageError.unsupported("no model is offloaded") }
        let expected = lock.withLock { checksums }
        var unreadable: [String] = []
        let index = try ExpertStorageError.wrap {
            try ExpertChecksums.build(store, plan) { done, total in
                progress?(done, total)
            }
        }
        // A file that ends inside a tensor fails the scan; report it as such
        // rather than aborting the whole pass.
        if expected == nil {
            lock.withLock { checksums = index }
            try? FileManager.default.createDirectory(at: Self.checksumDirectory(), withIntermediateDirectories: true)
            try? index.save(to: Self.checksumDirectory().appending(path: ChecksumIndex.name(store)))
            return Verification(tensors: index.tensors.count, mismatches: [], unreadable: [])
        }
        var mismatches: [String] = []
        for (key, digest) in index.tensors where expected?.tensors[key] != digest {
            mismatches.append(key)
        }
        for key in (expected?.tensors.keys ?? [:].keys) where index.tensors[key] == nil {
            unreadable.append(key)
        }
        return Verification(tensors: index.tensors.count, mismatches: mismatches.sorted(), unreadable: unreadable.sorted())
    }

    /// Applies the non-expert weights and installs the storage-backed expert
    /// projections with their resident biases. The expert tensors were never
    /// read.
    func apply(
        _ weights: [String: MLXArray], quantization: BaseConfiguration.PerLayerQuantization?,
        to model: BaseLanguageModel
    ) throws {
        let (plan, _, store) = lock.withLock { (self.plan, self.engine, self.store) }
        guard let plan, let store else { return }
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

        // The loader skipped the expert namespaces, biases included: read the
        // bias of every projection here, as one resident [experts, outputs]
        // tensor, exactly the shape the regular loader would have applied.
        var biases: [String: MLXArray] = [:]
        for (path, bias) in plan.biases where !bias.isZero {
            guard let info = plan.biasTensors(at: path) else {
                throw ExpertStorageError.corrupt("\(path) has a bias of an unknown type")
            }
            biases[path] = try Self.residentBias(info, store: store)
        }
        try withError { MLX.eval(Array(biases.values)) }

        let replacements: [(String, Module)] = model.leafModules().flattened().compactMap { path, module in
            guard module is SwitchLinear, let (group, layout) = plan.projection(at: path) else { return nil }
            if layout.quantization != nil {
                return (
                    path,
                    StorageQuantizedSwitchLinear(
                        group: group, layout: layout, bias: biases[path], storage: self))
            }
            return (
                path,
                StorageSwitchLinear(
                    group: group, layout: layout, bias: biases[path], storage: self))
        }
        guard !replacements.isEmpty else {
            throw ExpertStorageError.unsupported("the model has no switch projection to replace")
        }
        // Layers without experts (LFM2's dense layers) leave holes in the layer
        // array, which MLX rejects. An empty dictionary leaves a layer as it is.
        var tree = ModuleChildren.unflattened(replacements)
        for key in Array(tree.keys) {
            tree[key] = tree[key].map(Self.fillingHoles)
        }
        try model.update(modules: tree, verify: .none)
    }

    private static func fillingHoles(_ item: NestedItem<String, Module>) -> NestedItem<String, Module> {
        switch item {
        case .array(let items):
            return .array(items.map {
                if case .none = $0 { return .dictionary([:]) }
                return fillingHoles($0)
            })
        case .dictionary(let values):
            return .dictionary(values.mapValues(fillingHoles))
        default:
            return item
        }
    }

    /// Reads a projection's bias rows into one array of the stacked shape.
    private static func residentBias(
        _ info: (dtype: TensorDType, shape: [Int], rows: [TensorInfo]), store: WeightStore
    ) throws -> MLXArray {
        let width = info.shape[info.shape.count - 1]
        let rowBytes = width * info.dtype.byteSize
        guard info.rows.count * rowBytes == info.shape.reduce(1, *) * info.dtype.byteSize,
            info.rows.allSatisfy({ $0.range.length == Int64(rowBytes) })
        else {
            throw ExpertStorageError.corrupt("the bias rows of \(info.rows.first?.name ?? "") are not \(width) wide")
        }
        var data = Data(count: info.rows.count * rowBytes)
        // Rows usually follow each other in the file; read each run in one go.
        var index = 0
        while index < info.rows.count {
            var end = index + 1
            while end < info.rows.count, info.rows[end - 1].range.end == info.rows[end].range.offset,
                info.rows[end - 1].range.file == info.rows[end].range.file
            {
                end += 1
            }
            let offset = Int64(index) * Int64(rowBytes)
            let range = ByteRange(
                file: info.rows[index].range.file, offset: info.rows[index].range.offset,
                length: Int64(end - index) * Int64(rowBytes))
            let bytes = try ExpertStorageError.wrap { try store.read(range) }
            data.replaceSubrange(Int(offset) ..< Int(offset) + bytes.count, with: bytes)
            index = end
        }
        return MLXArray(data, info.shape, dtype: info.dtype.mlx)
    }

    // MARK: - Inference

    /// The routed experts of a call, in order of first use, with each route's
    /// position among them, and the routes as valid expert ids (a router
    /// never emits one out of range; an index beyond the last expert would
    /// read past every tensor). Evaluates the router output.
    func routing(_ indices: MLXArray, experts: Int) throws -> (order: [Int], slots: [Int], topK: Int, tokens: Int, ids: MLXArray) {
        // Under a handler, and never because of an earlier read: MLX stores a
        // failed task's error on its stream until the next evaluation checks
        // it, and the router output is a plain graph -- if this evaluation
        // throws, it is that stale error; clear it and evaluate once more.
        var raw: [UInt32] = []
        do {
            try Self.evaluateRoutes(indices, into: &raw)
        } catch {
            ExpertReader.drain()
            do {
                try Self.evaluateRoutes(indices, into: &raw)
            } catch {
                throw ExpertStorageError.corrupt(
                    "the router output could not be evaluated: \(error.localizedDescription)")
            }
        }
        let topK = max(1, indices.shape.last ?? 1)
        let (order, slots) = Routing.slots(raw, experts: experts)
        let ids = MLXArray(raw.map { Int(min($0, UInt32(experts - 1))) }).asType(.uint32).reshaped(indices.shape)
        // A flat router output belongs to a gather-sorted call: one entry per
        // route (at least 64 of them), not one per token and slot.
        let tokens = indices.shape.count > 1 ? raw.count / topK : raw.count
        return (order, slots, topK, tokens, ids)
    }

    private static func evaluateRoutes(_ indices: MLXArray, into raw: inout [UInt32]) throws {
        try withError { _ in
            raw = indices.flattened().asType(.uint32).asArray(UInt32.self)
        }
    }

    /// Records the routes of a pass and schedules the reads they predict.
    func observe(group: Int, experts: [Int], decode: Bool) {
        lock.withLock { engine }?.observe(group: group, experts: experts, decode: decode)
    }

    /// The entry of the storage projections: routes, projects and adds the
    /// bias. A failure is recorded and the output is NaN, so it cannot pass
    /// for a result.
    func projection(
        _ x: MLXArray, _ indices: MLXArray, group: ExpertGroup, layout: ProjectionLayout
    ) -> (MLXArray, MLXArray) {
        do {
            let (order, slots, topK, tokens, ids) = try routing(indices, experts: group.experts)
            let result = try project(
                x, indices: indices, order: order, slots: slots, topK: topK, tokens: tokens,
                group: group, layout: layout)
            return (result, ids)
        } catch {
            recordFailure(error)
            return (
                MLX.full(
                    indices.shape + [1, layout.weightShape[0]], values: MLXArray(Float.nan), dtype: x.dtype),
                indices.asType(.uint32))
        }
    }

    /// The experts' tensors, from the cache or from storage.
    func acquire(_ units: [ExpertUnit]) throws -> [ExpertUnit: ExpertTensors] {
        guard let engine = lock.withLock({ self.engine }) else {
            throw ExpertStorageError.unsupported("no model is offloaded")
        }
        var result: [ExpertUnit: ExpertTensors] = [:]
        for (unit, payload) in try engine.acquire(units) {
            guard let tensors = payload as? ExpertTensors else {
                throw ExpertStorageError.corrupt("\(unit) was loaded as \(type(of: payload))")
            }
            result[unit] = tensors
        }
        return result
    }

    /// The cached tensors of one expert, or nil when a read failed.
    func tensors(of unit: ExpertUnit) -> ExpertTensors? {
        (try? acquire([unit]))?[unit]
    }

    /// Projects one call of one projection: records the routes (which
    /// schedules the predicted reads), then computes the output of the
    /// routed experts. Few experts (decode) are computed one matmul each,
    /// straight from the cached arrays; many (prefill) are stacked in chunks
    /// for the gather matmul, which bounds the memory a pass takes.
    ///
    /// The result has the gather matmul's shape, `indices.shape + [1, outputs]`,
    /// without the projection's bias.
    func project(
        _ x: MLXArray, indices: MLXArray, order: [Int], slots: [Int], topK: Int, tokens: Int,
        group: ExpertGroup, layout: ProjectionLayout
    ) throws -> MLXArray {
        observe(group: group.id, experts: order, decode: tokens <= 1)
        guard !order.isEmpty else {
            return MLXArray.zeros(indices.shape + [1, layout.weightShape[0]], dtype: x.dtype)
        }
        if order.count <= lock.withLock({ options.perExpertLimit }) {
            return try perExpert(x, indices: indices, order: order, slots: slots, topK: topK, group: group, layout: layout)
        }
        return try stackedChunks(x, indices: indices, order: order, slots: slots, group: group, layout: layout)
    }

    /// The chunked gather path of a large call. Routes outside the current
    /// chunk use a zero expert and contribute nothing.
    private func stackedChunks(
        _ x: MLXArray, indices: MLXArray, order: [Int], slots: [Int],
        group: ExpertGroup, layout: ProjectionLayout
    ) throws -> MLXArray {
        let capacity = chunkCapacity(for: layout)
        var output: MLXArray?
        var start = 0
        while start < order.count {
            let chunk = Array(order[start ..< min(order.count, start + capacity)])
            let padding = start == 0 && chunk.count == order.count ? 0 : 1
            let local = try stacked(for: chunk, group: group, layout: layout, padding: padding)
            let routes = slots.map { slot in
                UInt32(start <= slot && slot < start + chunk.count ? slot - start : chunk.count)
            }
            let rhsIndices = MLXArray(routes).reshaped(indices.shape)
            let result: MLXArray
            if let quantization = layout.quantization {
                guard let scales = local.scales else {
                    throw ExpertStorageError.corrupt("\(group.path).\(layout.projection) has no expert scales")
                }
                result = MLX.gatherQuantizedMM(
                    x, local.weights, scales: scales, biases: local.biases, rhsIndices: rhsIndices,
                    transpose: true, groupSize: quantization.groupSize, bits: quantization.bits,
                    mode: quantization.mode.mlx, sortedIndices: false)
            } else {
                result = MLX.gatherMM(
                    x, local.weights.swappedAxes(-1, -2), rhsIndices: rhsIndices, sortedIndices: false)
            }
            let sum = output.map { $0 + result } ?? result
            // Evaluate so this chunk's experts can be freed before the next.
            if chunk.count < order.count { try withError { MLX.eval(sum) } }
            output = sum
            start += chunk.count
        }
        return output ?? MLXArray.zeros(indices.shape + [1, layout.weightShape[0]], dtype: x.dtype)
    }

    /// One matmul per routed expert over its cached arrays, the rows then
    /// put back in route order: the gather matmul's result shape without
    /// stacking a copy of every expert.
    ///
    /// - Parameters:
    ///   - x: the projections' input: one row per token (`[tokens, ..., inputDims]`)
    ///     or, for a call the model gather-sorted, one row per route in
    ///     expert-sorted order
    ///   - order: distinct routed experts, in order of first use
    ///   - slots: for every route, its position in `order`
    func perExpert(
        _ x: MLXArray, indices: MLXArray, order: [Int], slots: [Int], topK: Int,
        group: ExpertGroup, layout: ProjectionLayout
    ) throws -> MLXArray {
        let units = order.map { ExpertUnit(group: group.id, expert: $0) }
        let payload = try acquire(units)
        let (rows, routeRow) = Routing.rows(slots: slots, experts: order.count)
        let inputs = x.reshaped([-1, x.dim(-1)])
        // Unsorted, route r belongs to token r / topK and reads that token's
        // row. A call with many routes arrives gather-sorted (`gatherSort` in
        // mlx-swift-lm): x then has one row per route, in expert-sorted
        // order, and route r reads row r.
        let perRoute = inputs.dim(0) == slots.count
        var outputs: [MLXArray] = []
        outputs.reserveCapacity(order.count)
        for (local, unit) in units.enumerated() {
            guard let tensors = payload[unit] else {
                throw ExpertStorageError.corrupt("\(unit) was not loaded")
            }
            let tokenRows = rows[local].map { perRoute ? UInt32($0) : UInt32($0 / topK) }
            let input = MLX.take(inputs, MLXArray(tokenRows), axis: 0)
            if let quantization = layout.quantization {
                let (weight, scales, biases) = try tensors.quantized(layout)
                outputs.append(MLX.quantizedMM(
                    input, weight, scales: scales, biases: biases, transpose: true,
                    groupSize: quantization.groupSize, bits: quantization.bits, mode: quantization.mode.mlx))
            } else {
                outputs.append(input.matmul(try tensors.weight(layout).swappedAxes(-1, -2)))
            }
        }
        let gathered = MLX.concatenated(outputs, axis: 0)
        let ordered = MLX.take(gathered, MLXArray(routeRow.map(UInt32.init)), axis: 0)
        return ordered.reshaped(gatherShape(x, indices: indices, layout: layout))
    }

    /// The shape the gather matmul returns for this call, which every
    /// storage path hands back: one row per token and slot, or one per route
    /// for a gather-sorted call. Computed from zero weights; never evaluated.
    private func gatherShape(_ x: MLXArray, indices: MLXArray, layout: ProjectionLayout) -> [Int] {
        let weights = MLX.stacked([MLXArray.zeros(layout.weightShape, dtype: layout.weightDType.mlx)])
        let routes = MLXArray.zeros(indices.shape, dtype: .uint32)
        guard let quantization = layout.quantization else {
            return MLX.gatherMM(x, weights.swappedAxes(-1, -2), rhsIndices: routes).shape
        }
        let scales = MLX.stacked([
            MLXArray.zeros(layout.scalesShape ?? [0], dtype: layout.scalesDType?.mlx ?? .float16),
        ])
        let biases = layout.quantBiasesShape.map { shape in
            MLX.stacked([MLXArray.zeros(shape, dtype: layout.quantBiasesDType?.mlx ?? .float16)])
        }
        return MLX.gatherQuantizedMM(
            x, weights, scales: scales, biases: biases, rhsIndices: routes, transpose: true,
            groupSize: quantization.groupSize, bits: quantization.bits, mode: quantization.mode.mlx).shape
    }

    /// Reads the experts of one chunk, from the cache or from storage, and
    /// stacks them for the gather matmul. Appends `padding` zero experts, so
    /// routes outside the chunk contribute nothing.
    func stacked(
        for experts: [Int], group: ExpertGroup, layout: ProjectionLayout, padding: Int = 0
    ) throws -> LocalExperts {
        let payload = try acquire(experts.map { ExpertUnit(group: group.id, expert: $0) })
        var weights: [MLXArray] = []
        var scales: [MLXArray] = []
        var biases: [MLXArray] = []
        for expert in experts {
            guard let tensors = payload[ExpertUnit(group: group.id, expert: expert)] else {
                throw ExpertStorageError.corrupt("expert \(expert) of \(group.path) was not loaded")
            }
            weights.append(try tensors.weight(layout))
            if layout.quantization != nil {
                let (_, tensorScales, tensorBiases) = try tensors.quantized(layout)
                scales.append(tensorScales)
                if let tensorBiases { biases.append(tensorBiases) }
            }
        }
        if padding > 0 {
            let zeros = [MLXArray](repeating: MLXArray.zeros(layout.weightShape, dtype: layout.weightDType.mlx), count: padding)
            weights.append(contentsOf: zeros)
            if let scalesShape = layout.scalesShape, let dtype = layout.scalesDType {
                scales.append(contentsOf: [MLXArray](repeating: MLXArray.zeros(scalesShape, dtype: dtype.mlx), count: padding))
            }
            if let biasesShape = layout.quantBiasesShape, let dtype = layout.quantBiasesDType {
                biases.append(contentsOf: [MLXArray](repeating: MLXArray.zeros(biasesShape, dtype: dtype.mlx), count: padding))
            }
        }
        // The gather matmul indexes the expert axis, so the slices are
        // stacked along a new leading axis, never concatenated.
        return LocalExperts(
            weights: MLX.stacked(weights),
            scales: layout.quantization == nil ? nil : MLX.stacked(scales),
            biases: layout.quantization == nil ? nil : (biases.isEmpty ? nil : MLX.stacked(biases)))
    }

    func chunkCapacity(for layout: ProjectionLayout) -> Int {
        let budget = lock.withLock { chunkBytes }
        return max(1, Int(budget / max(1, layout.bytesPerExpert)))
    }
}

extension ProjectionLayout {
    /// The projection's input width; packed words unpack to whole weights.
    var inputDims: Int {
        if let quantization = quantization { return weightShape[1] * 32 / quantization.bits }
        return weightShape[1]
    }
}

extension ChecksumIndex {
    /// The file name of a model's index: its files, sizes and headers.
    static func name(_ store: WeightStore) -> String {
        var hasher = XXHash64()
        for (index, name) in store.names.enumerated() {
            var bytes = Array(name.utf8)
            bytes.withUnsafeMutableBufferPointer { hasher.update($0.baseAddress!, count: $0.count) }
            var size = store.files[index].size
            withUnsafeBytes(of: &size) { hasher.update($0.baseAddress!, count: 8) }
            var header = store.headerDigests[index]
            withUnsafeBytes(of: &header) { hasher.update($0.baseAddress!, count: 8) }
        }
        let digest = String(format: "%016llx", hasher.finalize())
        return "experts-\(store.names.count)files-\(digest).json"
    }
}

/// One projection's result three ways, for the engine check.
public struct ProjectionDiagnosis: Sendable, Equatable {
    /// The projection, e.g. "model.layers.0.mlp.experts.gate_proj".
    public let path: String
    public let weightShape: [Int]
    public let rows: Int
    /// Largest absolute value of the reference result.
    public let scale: Float
    /// Largest absolute difference between the per-expert matmul (the
    /// experimental decode path) and the reference.
    public let perExpert: Float
    /// Largest absolute difference between the gather matmul over the same
    /// expert stacked (the verified path) and the reference.
    public let stacked: Float
    /// Largest absolute difference between the two storage paths.
    public let between: Float
    /// The per-expert matmul once more, on freshly copied tensors.
    public let copied: Float
    /// The per-expert matmul with a float32 input, against the reference
    /// computed with that input (another kernel specialization).
    public let wide: Float

    public init(
        path: String, weightShape: [Int], rows: Int, scale: Float, perExpert: Float,
        stacked: Float, between: Float, copied: Float, wide: Float
    ) {
        self.path = path
        self.weightShape = weightShape
        self.rows = rows
        self.scale = scale
        self.perExpert = perExpert
        self.stacked = stacked
        self.between = between
        self.copied = copied
        self.wide = wide
    }
}

extension ExpertStorage {
    /// Computes expert `expert` of every projection on a deterministic input
    /// three ways, on whatever device MLX evaluates on: with the per-expert
    /// matmul (the experimental decode path), with the gather matmul over
    /// that one stacked expert (the verified path) and with the matmul of
    /// its dequantized weights (the reference). The reported differences
    /// locate a numerical problem between the paths on real tensors.
    public func diagnoseProjections(
        expert: Int, rows: Int, dtype: DType = .bfloat16
    ) throws -> [ProjectionDiagnosis] {
        let plan = lock.withLock { self.plan }
        guard let plan else { throw ExpertStorageError.unsupported("no model is offloaded") }
        var result: [ProjectionDiagnosis] = []
        for group in plan.groups {
            let unit = ExpertUnit(group: group.id, expert: min(max(0, expert), group.experts - 1))
            guard let tensors = try acquire([unit])[unit] else {
                throw ExpertStorageError.corrupt("\(unit) was not loaded")
            }
            for layout in group.projections {
                let inputs = layout.inputDims
                let x = ((MLX.arange(0, rows * inputs, dtype: .float32) * 0.37).sin() * 3)
                    .reshaped([rows, inputs]).asType(dtype)
                let routes = MLXArray.zeros([rows], dtype: .uint32)
                let weight = try tensors.weight(layout)
                let perExpert: MLXArray
                let stackedResult: MLXArray
                let reference: MLXArray
                var copied: MLXArray?
                var wide: MLXArray?
                var wideReference: MLXArray?
                if let quantization = layout.quantization {
                    let (_, scales, biases) = try tensors.quantized(layout)
                    func perExpertMatmul(_ input: MLXArray, _ w: MLXArray, _ s: MLXArray, _ b: MLXArray?) -> MLXArray {
                        MLX.quantizedMM(
                            input, w, scales: s, biases: b, transpose: true,
                            groupSize: quantization.groupSize, bits: quantization.bits, mode: quantization.mode.mlx)
                    }
                    perExpert = perExpertMatmul(x, weight, scales, biases)
                    // The same call on copies of the tensors: tells a tensor
                    // (lazily filled, transferred) from the matmul apart.
                    func ones(_ a: MLXArray) -> MLXArray { MLXArray.ones(a.shape, dtype: a.dtype) }
                    copied = perExpertMatmul(
                        x, weight * ones(weight), scales * ones(scales), biases.map { $0 * ones($0) })
                    stackedResult = MLX.gatherQuantizedMM(
                        x, MLX.stacked([weight]), scales: MLX.stacked([scales]),
                        biases: biases.map { MLX.stacked([$0]) }, rhsIndices: routes, transpose: true,
                        groupSize: quantization.groupSize, bits: quantization.bits, mode: quantization.mode.mlx)
                    let dequantized = MLX.dequantized(
                        weight, scales: scales, biases: biases, groupSize: quantization.groupSize,
                        bits: quantization.bits, mode: quantization.mode.mlx)
                    let transposed = dequantized.swappedAxes(-1, -2)
                    reference = x.matmul(transposed)
                    // A float32 input selects another specialization of the kernel.
                    let input32 = x.asType(.float32)
                    wide = perExpertMatmul(input32, weight, scales, biases)
                    wideReference = input32.matmul(transposed)
                } else {
                    let transposed = weight.swappedAxes(-1, -2)
                    perExpert = x.matmul(transposed)
                    stackedResult = MLX.gatherMM(x, MLX.stacked([transposed]), rhsIndices: routes)
                    reference = perExpert
                }
                result.append(ProjectionDiagnosis(
                    path: "\(group.path).\(layout.projection)", weightShape: layout.weightShape, rows: rows,
                    scale: try Self.values(of: reference).reduce(0) { max($0, abs($1)) },
                    perExpert: try Self.difference(perExpert, reference),
                    stacked: try Self.difference(stackedResult, reference),
                    between: try Self.difference(perExpert, stackedResult),
                    copied: try copied.map { try Self.difference($0, reference) } ?? 0,
                    wide: try wide.map { try Self.difference($0, wideReference!) } ?? 0))
            }
        }
        return result
    }

    /// Largest absolute difference of two arrays, compared in float32,
    /// under an error handler.
    static func difference(_ a: MLXArray, _ b: MLXArray) throws -> Float {
        let left = try values(of: a)
        let right = try values(of: b)
        return zip(left, right).reduce(0) { max($0, abs($1.0 - $1.1)) }
    }

    /// The array's values in float32, evaluated under an error handler.
    static func values(of array: MLXArray) throws -> [Float] {
        try withError { array.asType(.float32).flattened().asArray(Float.self) }
    }
}
