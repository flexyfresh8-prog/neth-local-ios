// The cache policy (segments, admission, eviction, pins, prefetch waste),
// the route predictor, the request queue and the memory budget controller.

import Foundation
import XCTest
@testable import HyperdriveCore

final class CacheEngineTests: XCTestCase {
    private static let size: Int64 = 10

    private func bytes(_: ExpertUnit) -> Int64 { CacheEngineTests.size }

    private func engine(budget: Int64, policy: CachePolicy = CachePolicy(), telemetry: Telemetry = Telemetry())
        -> (CacheEngine, Telemetry)
    {
        (CacheEngine(budget: budget, policy: policy, bytesOfUnit: bytes, telemetry: telemetry), telemetry)
    }

    private func unit(_ expert: Int) -> ExpertUnit { ExpertUnit(group: 0, expert: expert) }

    private class Payload {}

    @discardableResult
    private func demand(_ cache: CacheEngine, _ expert: Int) -> Admission {
        cache.insert(unit(expert), payload: Payload(), prefetched: false)
    }

    func testEntriesWithUnitBytesRespectTheBudgetByBytes() {
        let (cache, _) = engine(budget: 3 * CacheEngineTests.size)
        demand(cache, 1)
        demand(cache, 2)
        demand(cache, 3)
        XCTAssertEqual(cache.used, 30)
        demand(cache, 4)
        XCTAssertEqual(cache.used, 30)
        XCTAssertEqual(cache.count, 3)
        XCTAssertNil(cache.peek(unit(1)), "the oldest entry gives way")
        XCTAssertNotNil(cache.peek(unit(4)))
    }

    func testEvictsLeastRecentlyUsedWithinASegment() {
        var policy = CachePolicy()
        policy.pinSteps = -1
        let (cache, _) = engine(budget: 6 * CacheEngineTests.size, policy: policy)
        demand(cache, 1)
        demand(cache, 2)
        demand(cache, 3)
        for expert in [1, 1, 2, 2, 3, 3] { cache.lookup(unit(expert)) }  // three uses each: hot
        XCTAssertEqual(cache.units(in: .hot), 3)
        cache.lookup(unit(1))  // 1 used most recently: 2 is now the least recent
        cache.setBudget(2 * CacheEngineTests.size)
        XCTAssertNil(cache.peek(unit(2)), "the least recently used warm expert is evicted, not the oldest")
        XCTAssertNotNil(cache.peek(unit(1)))
        XCTAssertNotNil(cache.peek(unit(3)))
        XCTAssertEqual(cache.used, 20)
    }

    func testRepeatedDemandsAdmitAnExpertEvenWhenTheCacheIsFull() {
        var policy = CachePolicy()
        policy.pinSteps = -1
        let (cache, _) = engine(budget: 2 * CacheEngineTests.size, policy: policy)
        demand(cache, 1)
        cache.lookup(unit(1))
        cache.lookup(unit(1))  // hot
        demand(cache, 2)
        cache.lookup(unit(2))
        cache.lookup(unit(2))  // hot; budget full
        // A new expert is read and returned but evicted right away: two hot
        // experts outrank a first access. Its frequency is remembered.
        demand(cache, 3)
        XCTAssertNil(cache.peek(unit(3)))
        // The second demand makes it warm, which still ranks below hot: it is
        // evicted again, now with a remembered frequency of two.
        demand(cache, 3)
        XCTAssertNil(cache.peek(unit(3)))
        // The third demand makes it hot, and it replaces the least recently
        // used hot expert.
        demand(cache, 3)
        XCTAssertEqual(cache.peek(unit(3))?.segment, .hot)
        XCTAssertEqual(cache.used, 20)
        XCTAssertTrue([1, 2].filter { cache.peek(unit($0)) == nil }.count == 1)
        XCTAssertNil(cache.peek(unit(1)), "the least recently used hot expert gives way")
        // A one-time expert that never comes back leaves no trace beyond the history.
        demand(cache, 4)
        XCTAssertNil(cache.peek(unit(4)))
    }

    func testSecondUseAdmitsAndRepeatedUsePromotes() {
        var policy = CachePolicy()
        policy.pinSteps = 0
        let (cache, _) = engine(budget: 1_000, policy: policy)
        demand(cache, 1)
        XCTAssertEqual(cache.peek(unit(1))?.segment, CacheSegment.probation, "a first access is on probation")
        XCTAssertNotNil(cache.lookup(unit(1)))
        XCTAssertEqual(cache.peek(unit(1))?.segment, CacheSegment.warm, "the second use admits it")
        cache.lookup(unit(1))
        XCTAssertEqual(cache.peek(unit(1))?.segment, CacheSegment.hot, "repeated use makes it hot")
        XCTAssertEqual(cache.units(in: .hot), 1)
        XCTAssertEqual(cache.units(in: .probation), 0)
    }

    func testOneTimeAccessesNeverEnterWarmOrHotSegments() {
        var policy = CachePolicy()
        policy.pinSteps = 0
        let (cache, telemetry) = engine(budget: 10 * CacheEngineTests.size, policy: policy)
        for expert in 0 ..< 60 { demand(cache, expert) }
        XCTAssertEqual(cache.units(in: .warm), 0)
        XCTAssertEqual(cache.units(in: .hot), 0)
        XCTAssertEqual(cache.used, 100)
        XCTAssertLessThanOrEqual(cache.count, 10)
        XCTAssertGreaterThanOrEqual(telemetry.snapshot().evictions, 50)
    }

    func testHotExpertsSurviveEvictionWhileWarmOnesExist() {
        var policy = CachePolicy()
        policy.pinSteps = -1
        let (cache, _) = engine(budget: 3 * CacheEngineTests.size, policy: policy)
        demand(cache, 1)
        for _ in 0 ..< 4 { cache.lookup(unit(1)) }  // hot
        demand(cache, 2)
        cache.lookup(unit(2))  // warm
        demand(cache, 3)
        cache.lookup(unit(3))  // warm
        XCTAssertEqual(cache.peek(unit(1))?.segment, .hot)
        XCTAssertEqual(cache.peek(unit(2))?.segment, .warm)
        XCTAssertEqual(cache.used, 30)
        // One-time experts never displace admitted experts while the budget
        // is full: each is evicted as soon as it is inserted.
        demand(cache, 4)
        demand(cache, 5)
        XCTAssertNil(cache.peek(unit(4)))
        XCTAssertNil(cache.peek(unit(5)))
        XCTAssertEqual(cache.used, 30)
        XCTAssertNotNil(cache.peek(unit(2)))
        // Under pressure warm experts go, before hot.
        cache.setBudget(2 * CacheEngineTests.size)
        XCTAssertNil(cache.peek(unit(2)))
        XCTAssertEqual(cache.peek(unit(3))?.segment, .warm)
        cache.setBudget(CacheEngineTests.size)
        XCTAssertNil(cache.peek(unit(3)))
        XCTAssertEqual(cache.peek(unit(1))?.segment, .hot, "the hot expert is the last to go")
        cache.setBudget(0)
        XCTAssertNil(cache.peek(unit(1)))
    }

    func testDemandedExpertsStayPinnedThroughTheNextStep() {
        let (cache, _) = engine(budget: 3 * CacheEngineTests.size)  // pinSteps 1
        demand(cache, 1)  // step 0: pinned through step 1
        cache.advanceStep()
        demand(cache, 2)  // step 1: pinned through step 2; 1 still pinned
        demand(cache, 3)
        cache.advanceStep()
        demand(cache, 4)  // step 2: 1 is no longer pinned and gives way
        XCTAssertNil(cache.peek(unit(1)))
        XCTAssertNotNil(cache.peek(unit(2)))
        XCTAssertNotNil(cache.peek(unit(3)))
        XCTAssertNotNil(cache.peek(unit(4)))
        cache.advanceStep()
        demand(cache, 5)  // step 3: 2 and 3 are unpinned, the least recent goes
        XCTAssertNil(cache.peek(unit(2)))
        XCTAssertNotNil(cache.peek(unit(4)), "a demand of the previous step survives")
        XCTAssertEqual(cache.used, 30)
    }

    func testPrefetchedExpertsWaitUntilDemanded() {
        let (cache, telemetry) = engine(budget: 1_000)
        XCTAssertEqual(cache.insert(unit(1), payload: Payload(), prefetched: true, probability: 0.5), .admitted(.prefetch))
        XCTAssertEqual(cache.units(in: .prefetch), 1)
        cache.markDemanded(unit(1))
        XCTAssertEqual(cache.peek(unit(1))?.segment, CacheSegment.warm, "a demand admits the prediction")
        XCTAssertEqual(cache.peek(unit(1))?.prefetched, true)
        XCTAssertEqual(telemetry.snapshot().prefetchHits, 0, "the engine counts the hit, not the cache")
        // A low-confidence prediction is not kept.
        XCTAssertEqual(cache.insert(unit(2), payload: Payload(), prefetched: true, probability: 0.05), .rejected)
        XCTAssertNil(cache.peek(unit(2)))
        XCTAssertEqual(telemetry.snapshot().prefetchRefused, 1)
    }

    func testSpeculativeReadsNeverEvictDemandedExperts() {
        let (cache, telemetry) = engine(budget: 10 * CacheEngineTests.size)
        for expert in 0 ..< 8 { demand(cache, expert) }
        XCTAssertEqual(cache.insert(unit(20), payload: Payload(), prefetched: true, probability: 0.9), .admitted(.prefetch))
        XCTAssertEqual(cache.used, 90)
        // The unused budget holds a second prediction.
        XCTAssertEqual(cache.insert(unit(21), payload: Payload(), prefetched: true, probability: 0.95), .admitted(.prefetch))
        XCTAssertEqual(cache.units(in: .prefetch), 2)
        XCTAssertEqual(cache.used, 100)
        // Full: a weaker prediction than everything queued is refused without touching anyone.
        XCTAssertEqual(cache.insert(unit(22), payload: Payload(), prefetched: true, probability: 0.3), .rejected)
        XCTAssertEqual(telemetry.snapshot().prefetchRefused, 1)
        // A stronger one replaces the weakest prediction, never a demanded expert.
        XCTAssertEqual(cache.insert(unit(23), payload: Payload(), prefetched: true, probability: 0.92), .admitted(.prefetch))
        XCTAssertNil(cache.peek(unit(20)), "the weakest prediction was wasted")
        XCTAssertEqual(telemetry.snapshot().prefetchWasted, 1)
        XCTAssertEqual(Set(cache.all.filter { $0.segment == .prefetch }.map(\.unit.expert)), [21, 23])
        for expert in 0 ..< 8 { XCTAssertNotNil(cache.peek(unit(expert))) }
    }

    func testUnusedPredictionsAreWastedWhenTheBudgetShrinks() {
        let (cache, telemetry) = engine(budget: 4 * CacheEngineTests.size)
        demand(cache, 1)
        cache.insert(unit(2), payload: Payload(), prefetched: true, probability: 0.9)
        demand(cache, 3)
        cache.insert(unit(4), payload: Payload(), prefetched: true, probability: 0.9)
        cache.setBudget(2 * CacheEngineTests.size)
        XCTAssertEqual(cache.used, 20)
        XCTAssertEqual(telemetry.snapshot().prefetchWasted, 2, "unused predictions go before demanded experts")
        XCTAssertNotNil(cache.peek(unit(1)))
        XCTAssertNotNil(cache.peek(unit(3)))
    }

    func testOversizedExpertIsRejected() {
        let (cache, _) = engine(budget: 5)
        XCTAssertEqual(demand(cache, 1), .rejected)
        XCTAssertEqual(cache.count, 0)
    }

    func testFrequencyDecayDemotesStaleHotExperts() {
        var policy = CachePolicy()
        policy.pinSteps = 0
        policy.halfLife = 64
        let (cache, _) = engine(budget: 1_000, policy: policy)
        demand(cache, 1)
        for _ in 0 ..< 3 { cache.lookup(unit(1)) }
        XCTAssertEqual(cache.peek(unit(1))?.segment, CacheSegment.hot)
        // Time passes: many other accesses halve the frequency every 64 ticks.
        for tick in 0 ..< 2_000 { demand(cache, 100 + tick) }
        XCTAssertNotNil(cache.lookup(unit(1)))
        XCTAssertEqual(cache.peek(unit(1))?.segment, CacheSegment.warm, "the frequency decayed below the hot threshold")
    }

    func testInsertingTheSameExpertTwiceKeepsOneEntry() {
        let (cache, _) = engine(budget: 1_000)
        let payload = Payload()
        XCTAssertEqual(demand(cache, 1), .admitted(.probation))
        XCTAssertEqual(cache.insert(unit(1), payload: Payload(), prefetched: false), .admitted(.warm))
        XCTAssertEqual(cache.count, 1)
        XCTAssertEqual(cache.used, CacheEngineTests.size)
        XCTAssertFalse(cache.peek(unit(1))?.payload === payload, "the second payload replaced the first")
        XCTAssertEqual(cache.insert(unit(1), payload: Payload(), prefetched: true), .rejected)
    }

    func testRemoveAllClearsBytes() {
        let (cache, telemetry) = engine(budget: 1_000)
        demand(cache, 1)
        demand(cache, 2)
        cache.removeAll()
        XCTAssertEqual(cache.used, 0)
        XCTAssertEqual(telemetry.snapshot().cacheBytes, 0)
    }
}

final class RoutePredictorTests: XCTestCase {
    private func record(_ predictor: RoutePredictor, _ step: Int, _ group: Int, _ experts: [Int]) {
        predictor.record(group: group, experts: experts, step: step)
    }

    func testLearnsTheExpertsOfTheNextPass() {
        let predictor = RoutePredictor()
        for step in 0 ..< 20 {
            record(predictor, 2 * step, 0, [1, 2])
            record(predictor, 2 * step + 1, 0, [7, 9])
        }
        record(predictor, 40, 0, [1, 2])
        let prediction = predictor.predictNextPass(group: 0, experts: [1, 2])
        // The transitions carry most of the mass; a little stays on the
        // experts seen at all (the popularity prior).
        XCTAssertEqual(Set(prediction.prefix(2).map(\.expert)), [7, 9])
        XCTAssertGreaterThan(prediction.prefix(2).map(\.probability).reduce(0, +), 0.9)
        XCTAssertEqual(prediction.map(\.probability).reduce(0, +), 1, accuracy: 1e-9)
        XCTAssertEqual(predictor.predictNextPass(group: 0, experts: [2, 1]).map(\.expert), prediction.map(\.expert))
    }

    func testLearnsTheExpertsOfTheNextBlockWithinThePass() {
        let predictor = RoutePredictor()
        for step in 0 ..< 10 {
            record(predictor, step, 0, [1])
            record(predictor, step, 1, [5, 6])
        }
        let cross = predictor.predictNextBlock(group: 0, experts: [1])
        // Predictions for the next block name the next block's experts.
        XCTAssertEqual(Set(cross.map(\.expert)), [5, 6])
        XCTAssertGreaterThan(cross[0].probability, 0.4)
        XCTAssertEqual(cross.map(\.probability).reduce(0, +), 1, accuracy: 1e-9)
        // The next pass of block 0 is block 0 again, not the next block.
        XCTAssertEqual(predictor.predictNextPass(group: 0, experts: [1]).first?.expert, 1)
    }

    func testOnlyConsecutivePassesCountAsNextPassTransitions() {
        let predictor = RoutePredictor()
        record(predictor, 0, 0, [1])
        record(predictor, 9, 0, [8])
        // No transition was learned; the prior is popularity: 8 seen once, 1 seen once.
        let prediction = predictor.predictNextPass(group: 0, experts: [1])
        XCTAssertEqual(Set(prediction.map(\.expert)), [1, 8])
        XCTAssertEqual(prediction[0].probability, 0.5, accuracy: 0.01)
    }

    func testUnseenSetsFallBackToPopularity() {
        let predictor = RoutePredictor()
        for step in 0 ..< 30 {
            record(predictor, step, 0, step % 3 == 0 ? [5] : [5, 8])
        }
        let prior = predictor.predictNextPass(group: 0, experts: [99])
        XCTAssertEqual(prior.first?.expert, 5)
        XCTAssertEqual(prior.map(\.probability).reduce(0, +), 1, accuracy: 1e-9)
        XCTAssertEqual(predictor.popularity(group: 0).first?.expert, 5)
    }

    func testBlocksAreIndependentAndProbabilitiesAreSortedAndBounded() {
        let predictor = RoutePredictor()
        for step in 0 ..< 5 {
            record(predictor, step, 0, [1])
            record(predictor, step, 1, [4])
            record(predictor, step, 2, [16])
        }
        // Block 1 predicts block 1's experts, never block 0's.
        XCTAssertEqual(predictor.predictNextPass(group: 1, experts: [4]).map(\.expert), [4])
        XCTAssertEqual(predictor.statistics(group: 1).nextPassStates, 1)
        let all = (0 ..< 3).flatMap { predictor.predictNextPass(group: $0, experts: [1, 4, 16]) }
        for list in [all] {
            for (a, b) in zip(list, list.dropFirst()) { XCTAssertGreaterThanOrEqual(a.probability, b.probability) }
            XCTAssertTrue(list.allSatisfy { $0.probability >= 0 && $0.probability <= 1 })
        }
    }

    func testOldTransitionsFade() {
        var tuning = RoutePredictor.Tuning()
        tuning.decay = 0.8
        let predictor = RoutePredictor(tuning: tuning)
        for step in 0 ..< 10 { record(predictor, step, 0, step % 2 == 0 ? [1] : [3]) }
        record(predictor, 10, 0, [1])
        let early = predictor.predictNextPass(group: 0, experts: [1]).first { $0.expert == 3 }!.probability
        for step in 11 ..< 40 { record(predictor, step, 0, step % 2 == 0 ? [1] : [4]) }
        record(predictor, 40, 0, [1])
        let late = predictor.predictNextPass(group: 0, experts: [1])
        XCTAssertGreaterThan(late.first { $0.expert == 4 }!.probability, late.first { $0.expert == 3 }!.probability)
        XCTAssertLessThan(late.first { $0.expert == 3 }!.probability, early)
    }

    func testStatesStayBounded() {
        var tuning = RoutePredictor.Tuning()
        tuning.maxStates = 8
        let predictor = RoutePredictor(tuning: tuning)
        for step in 0 ..< 200 { record(predictor, step, 0, [step, step + 100]) }
        XCTAssertLessThanOrEqual(predictor.statistics(group: 0).nextPassStates, 8)
    }

    func testRemoveAllForgets() {
        let predictor = RoutePredictor()
        for step in 0 ..< 5 { record(predictor, step, 0, [1]) }
        predictor.removeAll()
        XCTAssertTrue(predictor.popularity(group: 0).isEmpty)
        XCTAssertTrue(predictor.predictNextPass(group: 0, experts: [1]).isEmpty)
    }
}

final class PrefetchQueueTests: XCTestCase {
    private func request(_ expert: Int, probability: Double = 0.5, deadline: Int = 1, bytes: Int64 = 10) -> PrefetchRequest {
        PrefetchRequest(unit: ExpertUnit(group: 0, expert: expert), bytes: bytes, probability: probability, deadlineStep: deadline)
    }

    func testEnqueueIsUniqueAndKeepsTheStrongerPrediction() {
        var queue = PrefetchQueue()
        XCTAssertTrue(queue.enqueue(request(1, probability: 0.4, deadline: 5), budget: 100))
        XCTAssertTrue(queue.enqueue(request(1, probability: 0.8, deadline: 2), budget: 100))
        XCTAssertEqual(queue.count, 1)
        XCTAssertEqual(queue.bytes, 10)
        XCTAssertEqual(queue.ordered.first?.probability, 0.8)
        XCTAssertEqual(queue.ordered.first?.deadlineStep, 2)
    }

    func testByteBudgetBoundsTheQueue() {
        var queue = PrefetchQueue()
        XCTAssertTrue(queue.enqueue(request(1), budget: 25))
        XCTAssertTrue(queue.enqueue(request(2), budget: 25))
        XCTAssertFalse(queue.enqueue(request(3), budget: 25))
        XCTAssertEqual(queue.count, 2)
        XCTAssertEqual(queue.bytes, 20)
    }

    func testUrgencyIsDeadlineThenProbability() {
        var queue = PrefetchQueue()
        queue.enqueue(request(1, probability: 0.9, deadline: 2), budget: 1000)
        queue.enqueue(request(2, probability: 0.3, deadline: 1), budget: 1000)
        queue.enqueue(request(3, probability: 0.7, deadline: 1), budget: 1000)
        XCTAssertEqual(queue.ordered.map(\.unit.expert), [3, 2, 1])
        XCTAssertEqual(queue.pop()?.unit.expert, 3)
        XCTAssertEqual(queue.pop()?.unit.expert, 2)
        XCTAssertEqual(queue.pop()?.unit.expert, 1)
        XCTAssertNil(queue.pop())
        XCTAssertEqual(queue.bytes, 0)
    }

    func testStaleRequestsAreCancelled() {
        var queue = PrefetchQueue()
        queue.enqueue(request(1, deadline: 3), budget: 1000)
        queue.enqueue(request(2, deadline: 3), budget: 1000)
        queue.enqueue(request(3, deadline: 4), budget: 1000)
        XCTAssertEqual(queue.cancelStale(currentStep: 4), 2)
        XCTAssertEqual(queue.ordered.map(\.unit.expert), [3])
        XCTAssertEqual(queue.bytes, 10)
        XCTAssertNotNil(queue.remove(ExpertUnit(group: 0, expert: 3)))
        XCTAssertNil(queue.remove(ExpertUnit(group: 0, expert: 3)))
        queue.enqueue(request(9, bytes: 500), budget: 1000)
        queue.removeAll()
        XCTAssertEqual(queue.bytes, 0)
        XCTAssertTrue(queue.isEmpty)
    }
}

final class MemoryBudgetTests: XCTestCase {
    private let megabyte: Int64 = 1_048_576

    func testWantedSubtractsTheReserveAndClamps() {
        var policy = BudgetPolicy()
        policy.minBytes = 64 * megabyte
        policy.maxBytes = 8 * 1024 * megabyte
        policy.reserveBytes = 512 * megabyte
        // The configured budget is the cap; the clamps apply below it.
        let controller = MemoryBudgetController(policy: policy, budget: 8 * 1024 * megabyte)
        XCTAssertEqual(controller.wanted(available: 4 * 1024 * megabyte), Int64(Double((4096 - 512) * megabyte) * 0.85))
        XCTAssertEqual(controller.wanted(available: 0), 64 * megabyte, "never below the minimum")
        XCTAssertEqual(controller.wanted(available: 64 * 1024 * megabyte), 8 * 1024 * megabyte, "never above the maximum")
    }

    func testPressurePenalizesTheBudget() {
        var controller = MemoryBudgetController(policy: BudgetPolicy(), budget: 8 * 1024 * megabyte)
        let free = 8 * 1024 * megabyte
        controller.setPressure(1)
        XCTAssertEqual(controller.wanted(available: free), Int64(Double(free - 512 * megabyte) * 0.85 * 0.75))
        controller.setPressure(2)
        XCTAssertEqual(controller.wanted(available: free), Int64(Double(free - 512 * megabyte) * 0.85 * 0.5))
        controller.setPressure(99)
        XCTAssertEqual(controller.pressure, 3)
        controller.setPressure(-1)
        XCTAssertEqual(controller.pressure, 0)
    }

    func testAdjustShrinksAtOnceButGrowsGraduallyAndOnlyWhenFull() {
        var policy = BudgetPolicy()
        policy.hysteresis = 0.10
        policy.growStep = 0.5
        policy.minBytes = 16 * megabyte
        policy.maxBytes = 8 * 1024 * megabyte
        // The configured budget is the cap; growth never passes it.
        let controller = MemoryBudgetController(policy: policy, budget: 100 * megabyte)
        XCTAssertEqual(controller.cap, 100 * megabyte)
        var budget = controller
        // Within the hysteresis band nothing moves.
        XCTAssertEqual(budget.adjust(available: 640 * megabyte, cacheUsed: 100 * megabyte), 100 * megabyte)
        // Plenty of memory, cache full: growth is bounded by the configured cap.
        XCTAssertEqual(budget.adjust(available: 10 * 1024 * megabyte, cacheUsed: 100 * megabyte), 100 * megabyte)
        // Plenty of memory, cache underused: no growth.
        XCTAssertEqual(budget.adjust(available: 10 * 1024 * megabyte, cacheUsed: 10 * megabyte), 100 * megabyte)
        // Memory vanished: shrinks immediately to the target.
        // Nothing above the reserve: the minimum budget applies at once.
        XCTAssertEqual(budget.adjust(available: 500 * megabyte, cacheUsed: 100 * megabyte), 16 * megabyte)
    }

    func testAPressureLevelShrinksBelowTheConfiguredCap() {
        var controller = MemoryBudgetController(policy: BudgetPolicy(), budget: 128 * megabyte)
        XCTAssertEqual(controller.cap, 128 * megabyte)
        let free = 8 * 1024 * megabyte
        XCTAssertEqual(controller.adjust(available: free, cacheUsed: 128 * megabyte), 128 * megabyte, "never above the cap")
        controller.setPressure(2)
        XCTAssertEqual(controller.wanted(available: free), 64 * megabyte)
        XCTAssertEqual(controller.adjust(available: free, cacheUsed: 128 * megabyte), 64 * megabyte)
        controller.setPressure(0)
        // Recovery grows back gradually toward the cap, not past it.
        _ = controller.adjust(available: free, cacheUsed: 64 * megabyte)
        XCTAssertLessThanOrEqual(controller.budget, 128 * megabyte)
        XCTAssertGreaterThanOrEqual(controller.budget, 64 * megabyte)
    }

    func testPressureRecoveryEasesTheLevelWhenMemoryIsPlentiful() {
        var policy = BudgetPolicy()
        policy.pressureRecoverySteps = 4
        var controller = MemoryBudgetController(policy: policy, budget: 128 * megabyte)
        controller.setPressure(2)
        let free = 8 * 1024 * megabyte
        for _ in 0 ..< 4 { _ = controller.adjust(available: free, cacheUsed: 0) }
        XCTAssertEqual(controller.pressure, 1)
    }
}
