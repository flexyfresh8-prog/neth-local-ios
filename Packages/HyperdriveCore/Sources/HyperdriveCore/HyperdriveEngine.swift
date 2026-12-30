// The expert engine of Neth Local Hyperdrive: the three storage tiers under
// one lock.
//
//   Tier 1  GPU / unified memory -- the expert tensors of the current pass
//            and the resident biases (held by the storage-backed modules)
//   Tier 2  RAM cache          -- the segmented expert cache
//   Tier 3  SSD                 -- the weight files, read through `ExpertLoader`
//
// The inference thread calls `acquire` for the experts a projection routes to
// (cache first, then demand reads, joining a speculative read of the same
// expert rather than reading it twice) and `observe` for every routed set,
// which teaches the predictor and queues speculative reads. Prefetch worker
// threads perform the speculative reads; they pause while a demand read is in
// flight so that a prediction never delays a demand.

import Foundation

/// Reads one expert's tensors from storage.
public protocol ExpertLoader: AnyObject {
    /// Returns the tensors of the expert, loaded into memory. `speculative`
    /// is true for prefetch reads.
    func load(_ unit: ExpertUnit, speculative: Bool) throws -> AnyObject
}

public struct EngineConfiguration: Sendable, Equatable {
    public var cache = CachePolicy()
    public var predictor = RoutePredictor.Tuning()
    /// Speculative reads enabled.
    public var prefetchEnabled = true
    /// Predicted probability a speculative read needs.
    public var prefetchProbability = 0.30
    /// Fraction of the cache budget one pass may speculate.
    public var prefetchByteShare = 0.25
    /// Speculative reads in flight at once.
    public var prefetchConcurrency = 1
    /// Passes between budget checks.
    public var budgetCheckInterval = 16

    public init() {}
}

public final class HyperdriveEngine: @unchecked Sendable {
    public let plan: ExpertPlan
    public let telemetry: Telemetry
    public let predictor: RoutePredictor
    public let configuration: EngineConfiguration

    private let loader: ExpertLoader
    /// Guards every mutable state below.
    private let condition = NSCondition()
    private var cache: CacheEngine
    private var inFlight: [ExpertUnit: Flight] = [:]
    private var queue = PrefetchQueue()
    private var demandInFlight = 0
    private var stopped = false
    private var step = 0
    private var lastGroup = Int.max
    private var lastStepWasDecode = false
    private var observed: [Int: Int] = [:]
    private var budgetController: MemoryBudgetController
    private let availableMemory: () -> Int64
    private var workers: [Thread] = []
    private var finishedWorkers = 0

    /// One load in flight; joiners wait for its result.
    private final class Flight {
        let speculative: Bool
        private let done = NSCondition()
        private var result: Result<AnyObject, Error>?

        init(speculative: Bool) {
            self.speculative = speculative
        }

        func finish(_ result: Result<AnyObject, Error>) {
            done.lock()
            self.result = result
            done.broadcast()
            done.unlock()
        }

        func wait() throws -> AnyObject {
            done.lock()
            defer { done.unlock() }
            while result == nil { done.wait() }
            return try result!.get()
        }
    }

    public init(
        plan: ExpertPlan, loader: ExpertLoader, configuration: EngineConfiguration = EngineConfiguration(),
        budget: Int64, budgetPolicy: BudgetPolicy = BudgetPolicy(), telemetry: Telemetry = Telemetry(),
        availableMemory: @escaping () -> Int64 = { 0 }
    ) {
        self.plan = plan
        self.loader = loader
        self.configuration = configuration
        self.telemetry = telemetry
        self.predictor = RoutePredictor(tuning: configuration.predictor)
        self.availableMemory = availableMemory
        self.budgetController = MemoryBudgetController(policy: budgetPolicy, budget: budget)
        let bytesPerUnit = Dictionary(uniqueKeysWithValues: plan.groups.map { ($0.id, $0.bytesPerExpert) })
        self.cache = CacheEngine(
            budget: budget, policy: configuration.cache,
            bytesOfUnit: { bytesPerUnit[$0.group] ?? 0 }, telemetry: telemetry)
        if configuration.prefetchEnabled {
            for index in 0 ..< max(1, configuration.prefetchConcurrency) {
                let thread = Thread { [weak self] in self?.work() }
                thread.name = "neth-hyperdrive-prefetch-\(index)"
                thread.qualityOfService = .utility
                workers.append(thread)
            }
            for thread in workers { thread.start() }
        }
    }

    deinit {
        release()
    }

    // MARK: - Budget

    /// The memory budget of the cache.
    public var budget: Int64 {
        condition.lock()
        defer { condition.unlock() }
        return cache.budget
    }

    public func setBudget(_ bytes: Int64) {
        condition.lock()
        defer { condition.unlock() }
        cache.setBudget(bytes)
    }

    /// Reports a memory pressure level (0 none ... 2 critical) and adapts.
    public func setPressure(_ level: Int) {
        condition.lock()
        defer { condition.unlock() }
        budgetController.setPressure(level)
        cache.setBudget(budgetController.wanted(available: availableMemory()))
    }

    /// Drops cached experts so that the next demand reads them again.
    public func evict(_ units: [ExpertUnit]) {
        condition.lock()
        defer { condition.unlock() }
        for unit in units {
            if let entry = cache.peek(unit) { cache.remove(entry, wasted: false) }
        }
    }

    /// Re-evaluates the budget against the memory the app still has.
    public func adjustBudget() {
        condition.lock()
        defer { condition.unlock() }
        checkBudgetLocked()
    }

    private func checkBudgetLocked() {
        let bytes = budgetController.adjust(available: availableMemory(), cacheUsed: cache.used)
        if bytes != cache.budget { cache.setBudget(bytes) }
    }

    // MARK: - Demand

    /// Returns the experts' tensors, reading the ones the cache lacks. Blocks
    /// until every expert is in memory; joins speculative reads in flight.
    public func acquire(_ units: [ExpertUnit]) throws -> [ExpertUnit: AnyObject] {
        var unique: [ExpertUnit] = []
        var seen = Set<ExpertUnit>()
        for unit in units where seen.insert(unit).inserted { unique.append(unit) }

        condition.lock()
        var results: [ExpertUnit: AnyObject] = [:]
        var loads: [(unit: ExpertUnit, flight: Flight, owner: Bool)] = []
        for unit in unique {
            if let entry = cache.lookup(unit) {
                results[unit] = entry.payload
                continue
            }
            cache.tickMiss()
            if let flight = inFlight[unit] {
                // A speculative read of this expert is under way: wait for it.
                telemetry.recordJoined()
                loads.append((unit, flight, false))
            } else {
                let flight = Flight(speculative: false)
                inFlight[unit] = flight
                telemetry.record(hit: false, prefetched: false)
                loads.append((unit, flight, true))
            }
        }
        condition.unlock()

        guard !loads.isEmpty else { return results }

        let failure = FailureBox()
        DispatchQueue.concurrentPerform(iterations: loads.count) { index in
            self.perform(loads[index], into: &results, failure: failure)
        }
        if let error = failure.error { throw error }
        condition.lock()
        defer { condition.unlock() }
        return results
    }

    /// Loads (or joins) one expert; called from the concurrent fan-out.
    private func perform(
        _ load: (unit: ExpertUnit, flight: Flight, owner: Bool), into results: inout [ExpertUnit: AnyObject],
        failure: FailureBox
    ) {
        let started = DispatchTime.now()
        if load.owner {
            condition.lock()
            demandInFlight += 1
            condition.unlock()
            let result = Result { try self.loader.load(load.unit, speculative: false) }
            let elapsed = Int64(DispatchTime.now().uptimeNanoseconds - started.uptimeNanoseconds)
            condition.lock()
            demandInFlight -= 1
            switch result {
            case .success(let payload):
                telemetry.recordRead(bytes: plan.bytes(of: load.unit), nanoseconds: elapsed, speculative: false)
                telemetry.recordDemandWait(nanoseconds: elapsed)
                cache.insert(load.unit, payload: payload, prefetched: false)
                results[load.unit] = payload
            case .failure(let error):
                failure.set(error)
            }
            inFlight[load.unit] = nil
            load.flight.finish(result)
            condition.broadcast()
            condition.unlock()
            return
        }
        // Join the read in flight; it was started by a prefetch thread.
        let outcome = Result { try load.flight.wait() }
        let elapsed = Int64(DispatchTime.now().uptimeNanoseconds - started.uptimeNanoseconds)
        telemetry.recordDemandWait(nanoseconds: elapsed)
        condition.lock()
        switch outcome {
        case .success(let payload):
            telemetry.record(hit: load.flight.speculative, prefetched: load.flight.speculative)
            if cache.peek(load.unit) == nil {
                // The speculative read was refused by the cache; adopt it.
                cache.insert(load.unit, payload: payload, prefetched: false)
            } else {
                cache.markDemanded(load.unit)
            }
            results[load.unit] = payload
        case .failure(let error):
            failure.set(error)
        }
        condition.unlock()
    }

    private final class FailureBox: @unchecked Sendable {
        private let lock = NSLock()
        private var stored: Error?

        var error: Error? {
            lock.withLock { stored }
        }

        func set(_ error: Error) {
            lock.withLock {
                if stored == nil { stored = error }
            }
        }
    }

    // MARK: - Observation and prefetch

    /// Records that `group` routed to `experts` during the current pass and
    /// schedules speculative reads for the experts likely to follow.
    public func observe(group: Int, experts: [Int], decode: Bool) {
        condition.lock()
        defer { condition.unlock() }
        guard !stopped, plan.group(id: group) != nil else { return }
        // Blocks run in order; a lower block index starts a new pass.
        if group <= lastGroup {
            step += 1
            cache.advanceStep()
            telemetry.recordStep(decode: lastStepWasDecode)
            let cancelled = queue.cancelStale(currentStep: step)
            for _ in 0 ..< cancelled { telemetry.recordPrefetchCancelled() }
            if configuration.budgetCheckInterval > 0, step % configuration.budgetCheckInterval == 0 {
                checkBudgetLocked()
            }
        }
        lastGroup = group
        lastStepWasDecode = decode
        // Three projections of one block route to the same experts: observe once.
        guard observed[group] != step else { return }
        observed[group] = step
        let ordered = Array(Set(experts)).sorted()
        predictor.record(group: group, experts: ordered, step: step)
        guard configuration.prefetchEnabled, let block = plan.group(id: group) else { return }
        let threshold = configuration.prefetchProbability
        let queueBudget = Int64(Double(cache.budget) * configuration.prefetchByteShare)
        func enqueue(_ prediction: RoutePredictor.Prediction, _ target: ExpertGroup, deadline: Int) {
            guard prediction.expert < target.experts else { return }
            let unit = ExpertUnit(group: target.id, expert: prediction.expert)
            guard cache.peek(unit) == nil, inFlight[unit] == nil else { return }
            let request = PrefetchRequest(
                unit: unit, bytes: target.bytesPerExpert, probability: prediction.probability, deadlineStep: deadline)
            if !queue.enqueue(request, budget: queueBudget) {
                telemetry.recordPrefetchRefused()
            }
        }
        // The experts this block will route to on the next pass, and the ones
        // the next block of this pass will route to (needed sooner).
        for prediction in predictor.predictNextPass(group: group, experts: ordered)
        where prediction.probability >= threshold {
            enqueue(prediction, block, deadline: step + 1)
        }
        if let next = plan.group(id: group + 1) {
            for prediction in predictor.predictNextBlock(group: group, experts: ordered)
            where prediction.probability >= threshold {
                enqueue(prediction, next, deadline: step)
            }
        }
        condition.broadcast()
    }

    /// Prefetch thread: takes the most urgent request and reads it.
    private func work() {
        while true {
            condition.lock()
            while !stopped, queue.isEmpty || demandInFlight > 0 {
                // Idle: no work, or a demand read has the storage to itself.
                condition.wait()
            }
            if stopped {
                finishedWorkers += 1
                condition.broadcast()
                condition.unlock()
                return
            }
            guard let request = queue.pop() else {
                condition.unlock()
                continue
            }
            if cache.peek(request.unit) != nil || inFlight[request.unit] != nil {
                condition.unlock()
                continue
            }
            let flight = Flight(speculative: true)
            inFlight[request.unit] = flight
            condition.unlock()

            let started = DispatchTime.now()
            let result = Result { try self.loader.load(request.unit, speculative: true) }
            let elapsed = Int64(DispatchTime.now().uptimeNanoseconds - started.uptimeNanoseconds)

            condition.lock()
            switch result {
            case .success(let payload):
                telemetry.recordRead(
                    bytes: plan.bytes(of: request.unit), nanoseconds: elapsed, speculative: true)
                if !stopped { cache.insert(request.unit, payload: payload, prefetched: true, probability: request.probability) }
            case .failure:
                // A speculative read that failed costs nothing: the demand
                // path will report the problem if the expert is really needed.
                break
            }
            inFlight[request.unit] = nil
            flight.finish(result)
            if stopped {
                finishedWorkers += 1
                condition.broadcast()
                condition.unlock()
                return
            }
            condition.broadcast()
            condition.unlock()
        }
    }

    // MARK: - Lifecycle

    /// Stops the prefetch threads and forgets every expert.
    public func release() {
        condition.lock()
        stopped = true
        queue.removeAll()
        cache.removeAll()
        condition.broadcast()
        let workerCount = workers.count
        // Wait for the workers to leave: each one reports back on exit. A
        // worker blocked in a read finishes that read first.
        let deadline = Date().addingTimeInterval(10)
        while finishedWorkers < workerCount, Date() < deadline {
            _ = condition.wait(until: deadline)
        }
        condition.unlock()
        workers.removeAll()
        predictor.removeAll()
    }

    // MARK: - Introspection

    /// The experts currently cached.
    public func cachedUnits() -> [ExpertUnit] {
        condition.lock()
        defer { condition.unlock() }
        return cache.all.map(\.unit)
    }

    /// The speculative reads waiting to start.
    public func queuedPrefetches() -> [PrefetchRequest] {
        condition.lock()
        defer { condition.unlock() }
        return queue.ordered
    }

    /// The experts being read right now.
    public func reading() -> [ExpertUnit] {
        condition.lock()
        defer { condition.unlock() }
        return Array(inFlight.keys)
    }

    /// Blocks until no speculative read is queued or under way, or `timeout`
    /// passes; for tests and shutdown.
    public func waitUntilIdle(timeout: TimeInterval = 5) {
        let deadline = Date().addingTimeInterval(timeout)
        condition.lock()
        while (Date() < deadline) {
            if queue.isEmpty, inFlight.isEmpty { break }
            condition.unlock()
            Thread.sleep(forTimeInterval: 0.002)
            condition.lock()
        }
        condition.unlock()
    }

    /// The cache statistics of a snapshot.
    public func snapshot() -> TelemetrySnapshot {
        telemetry.snapshot()
    }
}
