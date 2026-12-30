// The predictive prefetch engine.
//
// A predictor learns, for every expert block, which experts follow a given
// routed set: on the next forward pass (the same block, one token later) and
// on the next block of the same pass. A request queue holds the resulting
// speculative reads in priority order, drops the ones a later prediction
// superseded, and bounds the bytes a step may speculate.

import Foundation

/// Predicts the experts a block will route to, with a probability each.
public final class RoutePredictor: @unchecked Sendable {
    /// A routed set: the sorted expert ids of one block and pass.
    public typealias SetKey = [Int]

    public struct Prediction: Equatable, Sendable {
        public let expert: Int
        public let probability: Double
    }

    public struct Tuning: Sendable, Equatable {
        /// Count multiplier per observation: how fast old transitions fade.
        public var decay: Double = 0.995
        /// Observations of a set before its transitions outweigh popularity.
        public var shrinkage: Double = 2.0
        /// Sets kept per block and kind; the smallest counts are halved past it.
        public var maxStates: Int = 4096

        public init() {}
    }

    private struct Block {
        /// The set routed on the previous pass, and its step.
        var previous: SetKey?
        var previousStep: Int = -1
        /// Previous set -> decaying counts of the experts routed next pass.
        var nextPass: [SetKey: [Int: Double]] = [:]
        var nextPassVisits: [SetKey: Double] = [:]
        /// Set at this block -> decaying counts of the experts the next block
        /// routed in the same pass.
        var nextBlock: [SetKey: [Int: Double]] = [:]
        var nextBlockVisits: [SetKey: Double] = [:]
        /// Decaying per-expert access counts.
        var popularity: [Int: Double] = [:]
        var popularityTotal: Double = 0
    }

    private var blocks: [Int: Block] = [:]
    public let tuning: Tuning
    private let lock = NSLock()

    public init(tuning: Tuning = Tuning()) {
        self.tuning = tuning
    }

    /// The canonical key of a routed set.
    public static func key(_ experts: [Int]) -> SetKey {
        Array(Set(experts)).sorted()
    }

    /// Records that `group` routed to `experts` at `step` and learns the
    /// transitions the observation completes.
    public func record(group: Int, experts: [Int], step: Int) {
        let key = Self.key(experts)
        lock.lock()
        defer { lock.unlock() }
        var block = blocks[group] ?? Block()
        let decay = tuning.decay
        for expert in block.popularity.keys {
            block.popularity[expert, default: 0] *= decay
        }
        for expert in key {
            block.popularity[expert, default: 0] = block.popularity[expert, default: 0] + 1
        }
        block.popularityTotal = block.popularityTotal * decay + Double(key.count)
        if let previous = block.previous, block.previousStep == step - 1 {
            var counts = block.nextPass[previous] ?? [:]
            for expert in key { counts[expert, default: 0] = counts[expert, default: 0] * decay + 1 }
            block.nextPass[previous] = counts
            block.nextPassVisits[previous, default: 0] = block.nextPassVisits[previous, default: 0] * decay + 1
            if block.nextPass.count > tuning.maxStates { halve(&block.nextPass, &block.nextPassVisits) }
        }
        // The block recorded just before this one in the same pass routes to
        // this one next: a within-pass transition.
        if group > 0, var earlier = blocks[group - 1], earlier.previousStep == step, let lead = earlier.previous {
            var counts = earlier.nextBlock[lead] ?? [:]
            for expert in key { counts[expert, default: 0] = counts[expert, default: 0] * decay + 1 }
            earlier.nextBlock[lead] = counts
            earlier.nextBlockVisits[lead, default: 0] = earlier.nextBlockVisits[lead, default: 0] * decay + 1
            if earlier.nextBlock.count > tuning.maxStates { halve(&earlier.nextBlock, &earlier.nextBlockVisits) }
            blocks[group - 1] = earlier
        }
        block.previous = key
        block.previousStep = step
        blocks[group] = block
    }

    private func halve(_ counts: inout [SetKey: [Int: Double]], _ visits: inout [SetKey: Double]) {
        for key in counts.keys {
            var halved: [Int: Double] = [:]
            for (expert, count) in counts[key] ?? [:] {
                let value = count / 2
                if value >= 0.25 { halved[expert] = value }
            }
            counts[key] = halved
            visits[key, default: 0] /= 2
        }
        counts = counts.filter { !$0.value.isEmpty && (visits[$0.key] ?? 0) >= 0.25 }
    }

    /// Experts the block is likely to route to on the next pass, by
    /// descending probability.
    public func predictNextPass(group: Int, experts: [Int]) -> [Prediction] {
        predict(group: group, from: Self.key(experts), transitions: { $0.nextPass }, visits: { $0.nextPassVisits })
    }

    /// Experts the next block is likely to route to in the same pass. The
    /// prior is the popularity of that block, whose experts they are.
    public func predictNextBlock(group: Int, experts: [Int]) -> [Prediction] {
        predict(
            group: group, priorBlock: group + 1, from: Self.key(experts), transitions: { $0.nextBlock },
            visits: { $0.nextBlockVisits })
    }

    /// The experts routed most often at a block, regardless of context.
    public func popularity(group: Int) -> [Prediction] {
        lock.lock()
        defer { lock.unlock() }
        guard let block = blocks[group], block.popularityTotal > 0 else { return [] }
        return block.popularity
            .map { Prediction(expert: $0.key, probability: $0.value / block.popularityTotal) }
            .sorted { $0.probability > $1.probability }
    }

    private func predict(
        group: Int, priorBlock: Int? = nil, from key: SetKey,
        transitions: (Block) -> [SetKey: [Int: Double]], visits: (Block) -> [SetKey: Double]
    ) -> [Prediction] {
        lock.lock()
        defer { lock.unlock() }
        guard let block = blocks[group] else { return [] }
        var scores: [Int: Double] = [:]
        let seen = visits(block)[key] ?? 0
        let counts = seen > 0 ? transitions(block)[key] : nil
        // Shrink the transition estimate toward the prior until it has been
        // seen often enough; the two parts always add up to one.
        let weight = counts == nil ? 0.0 : seen / (seen + tuning.shrinkage)
        if let prior = blocks[priorBlock ?? group], prior.popularityTotal > 0 {
            for expert in prior.popularity.keys {
                scores[expert] = prior.popularity[expert, default: 0] / prior.popularityTotal * (1 - weight)
            }
        }
        if let counts {
            var total = 0.0
            for count in counts.values { total += count }
            guard total > 0 else { return [] }
            for (expert, count) in counts {
                scores[expert, default: 0] += weight * count / total
            }
        }
        return scores.map { Prediction(expert: $0.key, probability: $0.value) }
            .sorted { $0.probability > $1.probability }
    }

    /// Prediction quality so far: observations and distinct states per kind.
    public struct Statistics: Sendable, Equatable {
        public var nextPassStates: Int
        public var nextBlockStates: Int
    }

    public func statistics(group: Int) -> Statistics {
        lock.lock()
        defer { lock.unlock() }
        guard let block = blocks[group] else { return Statistics(nextPassStates: 0, nextBlockStates: 0) }
        return Statistics(nextPassStates: block.nextPass.count, nextBlockStates: block.nextBlock.count)
    }

    public func removeAll() {
        lock.lock()
        defer { lock.unlock() }
        blocks.removeAll()
    }
}

/// One speculative read, waiting to start.
public struct PrefetchRequest: Equatable, Sendable {
    public let unit: ExpertUnit
    public let bytes: Int64
    /// Predicted probability of being routed to.
    public var probability: Double
    /// The step by which the expert is needed.
    public let deadlineStep: Int

    public init(unit: ExpertUnit, bytes: Int64, probability: Double, deadlineStep: Int) {
        self.unit = unit
        self.bytes = bytes
        self.probability = probability
        self.deadlineStep = deadlineStep
    }
}

/// Queued speculative reads: unique per expert, in priority order, bounded by
/// the bytes a step may speculate. Not synchronized; callers hold a lock.
public struct PrefetchQueue {
    private var requests: [ExpertUnit: PrefetchRequest] = [:]
    public private(set) var bytes: Int64 = 0
    /// Most urgent first: the nearest deadline, then the highest probability.
    public var ordered: [PrefetchRequest] {
        requests.values.sorted {
            if $0.deadlineStep != $1.deadlineStep { return $0.deadlineStep < $1.deadlineStep }
            return $0.probability > $1.probability
        }
    }

    public init() {}

    public var isEmpty: Bool { requests.isEmpty }
    public var count: Int { requests.count }

    public func contains(_ unit: ExpertUnit) -> Bool {
        requests[unit] != nil
    }

    /// Adds a request, keeping the higher probability when the expert is
    /// already queued. Returns false (and changes nothing) when `budget` does
    /// not cover the bytes.
    @discardableResult
    public mutating func enqueue(_ request: PrefetchRequest, budget: Int64) -> Bool {
        if let existing = requests[request.unit] {
            if request.probability > existing.probability {
                requests[request.unit] = PrefetchRequest(
                    unit: request.unit, bytes: request.bytes, probability: request.probability,
                    deadlineStep: min(existing.deadlineStep, request.deadlineStep))
            }
            return true
        }
        guard bytes + request.bytes <= budget else { return false }
        requests[request.unit] = request
        bytes += request.bytes
        return true
    }

    /// Removes the request for `unit`, if any.
    @discardableResult
    public mutating func remove(_ unit: ExpertUnit) -> PrefetchRequest? {
        guard let request = requests.removeValue(forKey: unit) else { return nil }
        bytes -= request.bytes
        return request
    }

    /// Drops requests whose step has passed. Returns how many were dropped.
    public mutating func cancelStale(currentStep: Int) -> Int {
        var dropped = 0
        for (unit, request) in requests where request.deadlineStep < currentStep {
            _ = remove(unit)
            dropped += 1
        }
        return dropped
    }

    /// Removes and returns the most urgent request.
    public mutating func pop() -> PrefetchRequest? {
        guard let next = ordered.first else { return nil }
        _ = remove(next.unit)
        return next
    }

    public mutating func removeAll() {
        requests.removeAll()
        bytes = 0
    }
}
