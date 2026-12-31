// The engine: demand reads, concurrent deduplication, joins with speculative
// reads, prefetch cancellation, demand priority, failures, pressure and release.

import Foundation
import XCTest
@testable import HyperdriveCore

final class EngineTests: XCTestCase {
    private var fixtures: [URL] = []
    private let units: [ExpertUnit] = (0 ..< 8).map { ExpertUnit(group: 0, expert: $0) }

    override func tearDown() {
        for url in fixtures { try? FileManager.default.removeItem(at: url) }
        fixtures.removeAll()
        super.tearDown()
    }

    private func waitUntil(_ timeout: TimeInterval = 5, _ condition: () -> Bool) -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if condition() { return true }
            Thread.sleep(forTimeInterval: 0.002)
        }
        return condition()
    }

    /// A one-block plan over a tiny quantized checkpoint.
    private func plan(experts: Int = 8) throws -> (ExpertPlan, URL) {
        let fixture = Fixtures.block(experts: experts, hidden: 64, intermediate: 32, bits: 4)
        fixtures.append(fixture.url)
        let store = try fixture.store()
        let plan = try ExpertPlanner.plan(PlanInput(
            tensors: store.tensors, descriptors: Fixtures.descriptors(experts: experts, hidden: 64, intermediate: 32),
            quantizing: false, modelBytes: store.bytes, architectureHint: nil))
        return (plan, fixture.url)
    }

    /// A two-block plan: the cross-block predictor needs a next block.
    private func twoBlockPlan() throws -> ExpertPlan {
        var tensors: [String: SafetensorsWriter.Tensor] = [:]
        for layer in 0 ..< 2 {
            let fixture = Fixtures.block(experts: 8, hidden: 64, intermediate: 32, bits: 4, block: "model.layers.\(layer).mlp.switch_mlp")
            for (name, tensor) in fixture.tensors {
                tensors[name.replacingOccurrences(of: "model.layers.0", with: "model.layers.\(layer)")] = tensor
                try? FileManager.default.removeItem(at: fixture.url)
            }
        }
        let url = FileManager.default.temporaryDirectory.appending(path: "two-blocks-\(UUID()).safetensors")
        try SafetensorsWriter.write(SafetensorsWriter.file(tensors), to: url)
        fixtures.append(url)
        let store = try WeightStore(urls: [url], mode: .pread)
        return try ExpertPlanner.plan(PlanInput(
            tensors: store.tensors,
            descriptors: Fixtures.descriptors("model.layers.0.mlp.switch_mlp", experts: 8, hidden: 64, intermediate: 32)
                + Fixtures.descriptors("model.layers.1.mlp.switch_mlp", experts: 8, hidden: 64, intermediate: 32),
            quantizing: false, modelBytes: store.bytes, architectureHint: nil))
    }

    private func noPrefetch(_ configuration: inout EngineConfiguration) { configuration.prefetchEnabled = false }

    private func unitBytes(_ plan: ExpertPlan) -> Int64 { plan.bytes(of: units[0]) }

    // MARK: Demand

    func testDemandReadsEachExpertOnceAndServesItFromTheCacheAfterwards() throws {
        let (plan, _) = try plan()
        let loader = RecordingLoader()
        let telemetry = Telemetry()
        let engine = HyperdriveEngine(plan: plan, loader: loader, configuration: EngineConfiguration(), budget: 1 << 20, telemetry: telemetry)
        defer { engine.release() }
        let first = try engine.acquire([units[1], units[2], units[1], units[2]])
        XCTAssertEqual(first.count, 2)
        XCTAssertEqual(loader.loadCount, 2)
        XCTAssertTrue(loader.calls.allSatisfy { !$0.speculative })
        let second = try engine.acquire([units[1], units[3]])
        XCTAssertEqual(loader.loadCount, 3)
        XCTAssertTrue((first[units[1]] as? RecordingLoader.Payload)?.unit == units[1])
        XCTAssertTrue(first[units[1]] === second[units[1]], "a cached expert is the same object every time")
        let snapshot = telemetry.snapshot()
        XCTAssertEqual(snapshot.hits, 1)
        XCTAssertEqual(snapshot.misses, 3)
        XCTAssertEqual(snapshot.prefetchHits, 0)
        XCTAssertEqual(snapshot.hitRate, 0.25, accuracy: 1e-9)
        XCTAssertEqual(snapshot.ssdReads, 3)
        XCTAssertEqual(snapshot.ssdBytesRead, 3 * unitBytes(plan))
        XCTAssertEqual(snapshot.cacheUnits, 3)
        XCTAssertEqual(snapshot.cacheBytes, 3 * unitBytes(plan))
        XCTAssertEqual(Set(engine.cachedUnits()), [units[1], units[2], units[3]])
    }

    func testConcurrentDemandsShareOneRead() throws {
        let (plan, _) = try plan()
        var configuration = EngineConfiguration()
        noPrefetch(&configuration)
        let loader = RecordingLoader()
        let telemetry = Telemetry()
        let engine = HyperdriveEngine(plan: plan, loader: loader, configuration: configuration, budget: 1 << 20, telemetry: telemetry)
        defer { engine.release() }
        let gate = DispatchSemaphore(value: 0)
        loader.gate = gate
        let results = Results()
        let group = DispatchGroup()
        for _ in 0 ..< 6 {
            group.enter()
            Thread.detachNewThread {
                defer { group.leave() }
                results.add(try! engine.acquire([self.units[4]]))
            }
        }
        XCTAssertTrue(waitUntil { engine.reading() == [self.units[4]] }, "one read starts")
        Thread.sleep(forTimeInterval: 0.05)
        XCTAssertEqual(loader.loadCount, 1, "the other five join the read in flight")
        gate.signal()
        XCTAssertEqual(group.wait(timeout: .now() + 5), .success)
        XCTAssertEqual(loader.loadCount, 1)
        XCTAssertEqual(results.payloads.count, 6)
        XCTAssertTrue(results.payloads.allSatisfy { $0 === results.payloads.first })
        XCTAssertEqual(telemetry.snapshot().joinedReads, 5)
        XCTAssertEqual(telemetry.snapshot().ssdReads, 1)
    }

    private final class Results: @unchecked Sendable {
        private let lock = NSLock()
        var payloads: [AnyObject] = []
        func add(_ result: [ExpertUnit: AnyObject]) {
            lock.withLock { payloads.append(contentsOf: result.values) }
        }
    }

    // MARK: Prefetch

    /// Teaches the predictor that set A follows set B and vice versa.
    private func train(_ engine: HyperdriveEngine, a: [Int], b: [Int], rounds: Int) {
        for _ in 0 ..< rounds {
            engine.observe(group: 0, experts: a, decode: true)
            engine.observe(group: 0, experts: b, decode: true)
        }
    }

    func testPredictedExpertIsReadAheadAndDemandFindsIt() throws {
        let (plan, _) = try plan()
        let loader = RecordingLoader()
        let telemetry = Telemetry()
        let engine = HyperdriveEngine(plan: plan, loader: loader, configuration: EngineConfiguration(), budget: 1 << 20, telemetry: telemetry)
        defer { engine.release() }
        train(engine, a: [1], b: [2], rounds: 10)
        engine.waitUntilIdle()
        // The predictor has learned; forget the expert it read ahead so that
        // one more pass queues the read again.
        engine.evict([units[2]])
        let base = telemetry.snapshot()
        engine.observe(group: 0, experts: [1], decode: true)
        engine.waitUntilIdle()
        let reads = loader.loads(of: units[2])
        XCTAssertFalse(reads.isEmpty, "the next set was predicted and read")
        XCTAssertTrue(reads.allSatisfy(\.speculative), "the read was speculative")
        XCTAssertTrue(engine.cachedUnits().contains(units[2]))
        let before = telemetry.snapshot()
        _ = try engine.acquire([units[2]])
        XCTAssertEqual(loader.loadCount, before.ssdReads, "demand found the expert in memory")
        let after = telemetry.snapshot().delta(since: before)
        XCTAssertEqual(after.hits, 1)
        XCTAssertEqual(after.prefetchHits, 1, "the hit counts for the prefetch")
        XCTAssertEqual(after.ssdReads, 0)
        let issued = before.delta(since: base)
        XCTAssertEqual(issued.prefetchIssued, 1)
        XCTAssertEqual(issued.prefetchBytes, unitBytes(plan))
    }

    func testDemandJoinsASpeculativeReadInFlight() throws {
        let (plan, _) = try plan()
        let loader = RecordingLoader()
        let telemetry = Telemetry()
        let engine = HyperdriveEngine(plan: plan, loader: loader, configuration: EngineConfiguration(), budget: 1 << 20, telemetry: telemetry)
        defer { engine.release() }
        train(engine, a: [1], b: [2], rounds: 10)
        engine.waitUntilIdle()
        engine.evict([units[2]])
        loader.reset()
        let base = telemetry.snapshot()
        let gate = DispatchSemaphore(value: 0)
        loader.gate = gate
        engine.observe(group: 0, experts: [1], decode: true)
        XCTAssertTrue(waitUntil { engine.reading() == [self.units[2]] }, "the speculative read starts and blocks")
        let results = Results()
        Thread.detachNewThread { results.add(try! engine.acquire([self.units[2]])) }
        XCTAssertTrue(waitUntil { telemetry.snapshot().joinedReads > base.joinedReads }, "the demand joins")
        XCTAssertEqual(loader.loads(of: units[2]).count, 1, "the demand joins the speculative read: no second read")
        gate.signal()
        XCTAssertTrue(waitUntil { results.payloads.count == 1 })
        let snapshot = telemetry.snapshot().delta(since: base)
        XCTAssertEqual(snapshot.joinedReads, 1)
        XCTAssertEqual(snapshot.prefetchHits, 1)
        XCTAssertEqual(snapshot.misses, 0, "a joined read is not a miss")
        XCTAssertEqual(snapshot.prefetchIssued, 1)
        XCTAssertEqual(snapshot.ssdReads, 1)
    }

    func testStaleQueuedRequestsAreCancelledBeforeTheyStart() throws {
        let (plan, _) = try plan()
        var configuration = EngineConfiguration()
        configuration.prefetchProbability = 0.3
        let loader = RecordingLoader()
        let telemetry = Telemetry()
        let engine = HyperdriveEngine(plan: plan, loader: loader, configuration: configuration, budget: 1 << 20, telemetry: telemetry)
        defer { engine.release() }
        // Two experts follow set A, so one observation queues two reads.
        train(engine, a: [1, 3], b: [2, 4], rounds: 12)
        engine.waitUntilIdle()
        engine.evict([units[2], units[4]])
        loader.reset()
        let cancelledBefore = telemetry.snapshot().prefetchCancelled
        let gate = DispatchSemaphore(value: 0)
        loader.gate = gate
        engine.observe(group: 0, experts: [1, 3], decode: true)
        XCTAssertTrue(waitUntil { !engine.reading().isEmpty }, "the first speculative read starts and blocks")
        XCTAssertEqual(engine.queuedPrefetches().count, 1, "the second request waits")
        guard let waiting = engine.queuedPrefetches().first?.unit else { return XCTFail("no request queued") }
        // Two passes through sets the predictor has never seen (they predict
        // nothing): the waiting request's step has passed and it is dropped.
        engine.observe(group: 0, experts: [5, 6], decode: true)
        engine.observe(group: 0, experts: [5, 6], decode: true)
        XCTAssertEqual(engine.queuedPrefetches().count, 0, "the stale request was cancelled")
        XCTAssertEqual(telemetry.snapshot().prefetchCancelled - cancelledBefore, 1)
        gate.signal()
        engine.waitUntilIdle()
        XCTAssertEqual(loader.loads(of: waiting).count, 0, "the cancelled request was never read")
        XCTAssertEqual(loader.loadCount, 1, "only the read that had started happened")
    }

    func testSpeculativeReadsPauseWhileADemandReadIsInFlight() throws {
        let (plan, _) = try plan()
        let loader = RecordingLoader()
        let telemetry = Telemetry()
        let engine = HyperdriveEngine(plan: plan, loader: loader, configuration: EngineConfiguration(), budget: 1 << 20, telemetry: telemetry)
        defer { engine.release() }
        train(engine, a: [1], b: [2], rounds: 10)
        engine.waitUntilIdle()
        engine.evict([units[2]])
        loader.reset()
        let gate = DispatchSemaphore(value: 0)
        loader.gate = gate
        let results = Results()
        Thread.detachNewThread { results.add(try! engine.acquire([self.units[5]])) }
        XCTAssertTrue(waitUntil { engine.reading() == [self.units[5]] }, "the demand read starts and blocks")
        engine.observe(group: 0, experts: [1], decode: true)
        XCTAssertEqual(engine.queuedPrefetches().count, 1)
        Thread.sleep(forTimeInterval: 0.05)
        XCTAssertTrue(loader.calls.allSatisfy { !$0.speculative }, "no speculative read competes with a demand read")
        gate.signal()
        XCTAssertTrue(waitUntil { results.payloads.count == 1 })
        engine.waitUntilIdle()
        XCTAssertEqual(loader.loads(of: units[2]).count, 1)
        XCTAssertTrue(loader.loads(of: units[2]).allSatisfy(\.speculative))
    }

    func testNextBlockPredictionsPrefetchTheFollowingLayer() throws {
        let plan = try twoBlockPlan()
        let loader = RecordingLoader()
        let engine = HyperdriveEngine(plan: plan, loader: loader, configuration: EngineConfiguration(), budget: 1 << 20)
        defer { engine.release() }
        for _ in 0 ..< 10 {
            engine.observe(group: 0, experts: [1], decode: true)
            engine.observe(group: 1, experts: [5], decode: true)
        }
        let target = ExpertUnit(group: 1, expert: 5)
        let same = ExpertUnit(group: 0, expert: 1)
        engine.observe(group: 0, experts: [1], decode: true)
        let queued = engine.queuedPrefetches()
        XCTAssertEqual(queued.map(\.unit), [target, same], "the next block's expert comes first, then the next pass's")
        XCTAssertEqual(queued[0].deadlineStep, queued[1].deadlineStep - 1, "this pass is more urgent than the next")
        engine.waitUntilIdle()
        XCTAssertEqual(loader.loads(of: target).count, 1)
        XCTAssertTrue(engine.cachedUnits().contains(target))
        // Blocks run in order: block 0 again starts a new pass.
        XCTAssertEqual(engine.snapshot().steps, 11)
    }

    func testPrefetchRespectsItsByteBudget() throws {
        let (plan, _) = try plan()
        var configuration = EngineConfiguration()
        configuration.prefetchProbability = 0.3
        configuration.prefetchByteShare = 0.25
        let unit = unitBytes(plan)
        // The queue may hold a quarter of the budget: two units, not three.
        let loader = RecordingLoader()
        let telemetry = Telemetry()
        let engine = HyperdriveEngine(plan: plan, loader: loader, configuration: configuration, budget: 8 * unit, telemetry: telemetry)
        defer { engine.release() }
        train(engine, a: [1, 3, 5], b: [2, 4, 6], rounds: 12)
        engine.observe(group: 0, experts: [1, 3, 5], decode: true)
        XCTAssertLessThanOrEqual(engine.queuedPrefetches().count, 2)
        engine.waitUntilIdle()
        XCTAssertGreaterThanOrEqual(telemetry.snapshot().prefetchRefused, 1)
        XCTAssertEqual(telemetry.snapshot().ssdBytesRead, Int64(telemetry.snapshot().ssdReads) * unit)
    }

    // MARK: Failures

    func testAFailingDemandReadIsReportedAndTheEngineKeepsWorking() throws {
        let (plan, _) = try plan()
        var configuration = EngineConfiguration()
        noPrefetch(&configuration)
        let loader = RecordingLoader()
        let engine = HyperdriveEngine(plan: plan, loader: loader, configuration: configuration, budget: 1 << 20)
        defer { engine.release() }
        loader.failing = [units[7]]
        XCTAssertThrowsError(try engine.acquire([units[7]])) { error in
            XCTAssertEqual(error as? StorageError, .corrupt("unit \(units[7])"))
        }
        XCTAssertFalse(engine.reading().contains(units[7]), "the failed read is not left in flight")
        XCTAssertFalse(engine.cachedUnits().contains(units[7]), "a failed read caches nothing")
        loader.failing = []
        XCTAssertNotNil(try engine.acquire([units[7]]))
    }

    func testAFailingSpeculativeReadIsSilentlyRetriedOnDemand() throws {
        let (plan, _) = try plan()
        let loader = RecordingLoader()
        let engine = HyperdriveEngine(plan: plan, loader: loader, configuration: EngineConfiguration(), budget: 1 << 20)
        defer { engine.release() }
        train(engine, a: [1], b: [2], rounds: 10)
        // Let the training's own speculative reads finish and forget them:
        // only the read under test is counted.
        engine.waitUntilIdle()
        loader.reset()
        engine.evict([units[2]])
        loader.failingSpeculative = [units[2]]
        engine.observe(group: 0, experts: [1], decode: true)
        engine.waitUntilIdle()
        XCTAssertEqual(loader.loads(of: units[2]).count, 1, "the speculative read happened and failed")
        XCTAssertFalse(engine.cachedUnits().contains(units[2]), "nothing was cached")
        XCTAssertNotNil(try engine.acquire([units[2]]), "the demand read succeeds")
        XCTAssertEqual(loader.loads(of: units[2]).count, 2)
        XCTAssertFalse(loader.loads(of: units[2]).last!.speculative)
    }

    // MARK: Memory

    func testMemoryPressureShrinksTheBudgetAndEvicts() throws {
        let (plan, _) = try plan()
        var configuration = EngineConfiguration()
        noPrefetch(&configuration)
        var cache = CachePolicy()
        cache.pinSteps = -1
        configuration.cache = cache
        let unit = unitBytes(plan)
        let loader = RecordingLoader()
        let telemetry = Telemetry()
        let engine = HyperdriveEngine(
            plan: plan, loader: loader, configuration: configuration, budget: 5 * unit, telemetry: telemetry,
            availableMemory: { 8 << 30 })
        defer { engine.release() }
        _ = try engine.acquire(Array(units[0 ..< 5]))
        XCTAssertEqual(telemetry.snapshot().cacheBytes, 5 * unit)
        XCTAssertEqual(engine.budget, 5 * unit, "ample memory leaves the configured budget alone")
        engine.setPressure(2)
        XCTAssertEqual(engine.budget, 5 * unit / 2, "critical pressure halves the budget")
        XCTAssertLessThanOrEqual(telemetry.snapshot().cacheBytes, 5 * unit / 2)
        XCTAssertEqual(telemetry.snapshot().budgetBytes, 5 * unit / 2)
        XCTAssertGreaterThanOrEqual(telemetry.snapshot().evictions, 3)
        engine.setPressure(0)
        engine.adjustBudget()
        XCTAssertGreaterThanOrEqual(engine.budget, 5 * unit / 2)
        XCTAssertLessThanOrEqual(engine.budget, 5 * unit)
    }

    func testTheBudgetGrowsOnlyWhileTheCacheIsFullAndNeverPastItsCap() throws {
        let (plan, _) = try plan()
        var configuration = EngineConfiguration()
        noPrefetch(&configuration)
        let unit = unitBytes(plan)
        let engine = HyperdriveEngine(
            plan: plan, loader: RecordingLoader(), configuration: configuration, budget: 4 * unit,
            availableMemory: { 8 << 30 })
        defer { engine.release() }
        engine.adjustBudget()
        XCTAssertEqual(engine.budget, 4 * unit, "an empty cache never grows")
        _ = try engine.acquire(Array(units[0 ..< 4]))
        engine.adjustBudget()
        XCTAssertEqual(engine.budget, 4 * unit, "the configured budget is the cap")
    }

    // MARK: Lifecycle

    func testReleaseStopsTheWorkersAndForgetsEverything() throws {
        let (plan, _) = try plan()
        let loader = RecordingLoader()
        let engine = HyperdriveEngine(plan: plan, loader: loader, configuration: EngineConfiguration(), budget: 1 << 20)
        train(engine, a: [1], b: [2], rounds: 10)
        _ = try engine.acquire([units[7]])
        engine.release()
        XCTAssertTrue(engine.cachedUnits().isEmpty)
        XCTAssertTrue(engine.queuedPrefetches().isEmpty)
        XCTAssertTrue(engine.reading().isEmpty)
        let loads = loader.loadCount
        engine.observe(group: 0, experts: [1], decode: true)
        Thread.sleep(forTimeInterval: 0.02)
        XCTAssertEqual(loader.loadCount, loads, "no speculative read after release")
        XCTAssertNotNil(try engine.acquire([units[7]]), "demand still works after release")
    }

    func testTelemetryDeltaReportsTheDifference() {
        var later = TelemetrySnapshot()
        later.hits = 10
        later.misses = 2
        later.ssdBytesRead = 4096
        later.steps = 4
        later.cacheBytes = 100
        let delta = later.delta(since: TelemetrySnapshot())
        XCTAssertEqual(delta.hits, 10)
        XCTAssertEqual(delta.ssdBytesPerStep, 1024, accuracy: 1e-9)
        XCTAssertEqual(delta.hitRate, 10.0 / 12, accuracy: 1e-9)
        XCTAssertEqual(delta.prefetchAccuracy, 0)
        XCTAssertEqual(delta.peakCacheBytes, 100)
    }
}
