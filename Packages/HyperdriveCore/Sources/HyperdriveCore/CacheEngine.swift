// Tier 2: the expert cache.
//
// A segmented least-recently-used cache bounded by bytes. Every expert enters
// on probation; a second use within the decay window admits it to the warm
// segment, and repeated use promotes it to hot. Prefetched experts wait in
// their own segment until a token demands them. Eviction empties probation
// first, then unused prefetches, then warm, and only then hot experts.

import Foundation

public enum CacheSegment: Int, Sendable, CaseIterable {
    /// First access, not yet admitted: one-time reads churn here.
    case probation
    /// Read speculatively and not demanded yet.
    case prefetch
    /// Admitted by a second use: retained while warmer experts exist.
    case warm
    /// Frequently used: evicted last.
    case hot
}

/// Tunables of the cache policy.
public struct CachePolicy: Sendable, Equatable {
    /// Share of the budget each segment may occupy.
    public var hotShare: Double = 0.60
    public var warmShare: Double = 0.25
    public var probationShare: Double = 0.05
    public var prefetchShare: Double = 0.10
    /// Decayed access count at which an expert becomes hot (its third use).
    public var hotThreshold: Double = 2.5
    /// Decayed access count at which a second use admits an expert to warm.
    public var admitThreshold: Double = 1.5
    /// Ticks (expert accesses) after which a frequency halves.
    public var halfLife: Double = 256.0
    /// Steps a demanded expert is protected from eviction.
    public var pinSteps: Int = 1
    /// Predicted probability below which a speculative read is not kept.
    public var keepPrefetchAbove: Double = 0.15

    public init() {}
}

/// One cached expert.
public final class CacheEntry {
    public let unit: ExpertUnit
    public let bytes: Int64
    public var payload: AnyObject
    public var segment: CacheSegment
    /// Decayed access count.
    public var frequency: Double
    public var lastUse: UInt64
    /// Brought in by a speculative read.
    public let prefetched: Bool
    /// Demanded at least once since insertion.
    public var used: Bool
    /// Step until which a demand protects the entry.
    public var pinnedUntil: Int
    /// The predicted probability of a speculative read, to rank prefetch entries.
    public var probability: Double

    init(
        unit: ExpertUnit, bytes: Int64, payload: AnyObject, segment: CacheSegment, prefetched: Bool,
        frequency: Double, tick: UInt64, step: Int, probability: Double, pinSteps: Int
    ) {
        self.unit = unit
        self.bytes = bytes
        self.payload = payload
        self.segment = segment
        self.prefetched = prefetched
        self.frequency = frequency
        self.lastUse = tick
        self.used = segment != .prefetch
        self.pinnedUntil = segment == .prefetch ? -1 : step + pinSteps + 1
        self.probability = probability
    }
}

/// Result of admitting a loaded expert.
public enum Admission: Equatable {
    /// Inserted into the cache.
    case admitted(CacheSegment)
    /// Read and returned, but not kept (no room for it).
    case rejected
}

/// The byte-bounded expert cache. Callers hold the engine lock; the cache
/// itself is not synchronized.
public final class CacheEngine {
    public private(set) var entries: [ExpertUnit: CacheEntry] = [:]
    public private(set) var used: Int64 = 0
    public private(set) var budget: Int64
    public let policy: CachePolicy
    private let bytesOfUnit: (ExpertUnit) -> Int64
    private var tick: UInt64 = 0
    private var step: Int = 0
    private let telemetry: Telemetry
    /// Decayed frequencies of evicted experts, so that a second demand
    /// admits an expert even when admitted experts fill the budget.
    private var history: [ExpertUnit: (frequency: Double, tick: UInt64)] = [:]
    private var historyOrder: [ExpertUnit] = []

    public init(
        budget: Int64, policy: CachePolicy = CachePolicy(), bytesOfUnit: @escaping (ExpertUnit) -> Int64,
        telemetry: Telemetry
    ) {
        self.budget = max(0, budget)
        self.policy = policy
        self.bytesOfUnit = bytesOfUnit
        self.telemetry = telemetry
        telemetry.recordCache(bytes: 0, units: 0, budget: self.budget, hot: 0, warm: 0, probation: 0, prefetch: 0)
    }

    public var count: Int { entries.count }

    public func bytes(in segment: CacheSegment) -> Int64 {
        entries.values.reduce(0) { $0 + ($1.segment == segment ? $1.bytes : 0) }
    }

    public func units(in segment: CacheSegment) -> Int {
        entries.values.reduce(0) { $0 + ($1.segment == segment ? 1 : 0) }
    }

    /// Advances the step counter and drops expired pins.
    public func advanceStep() {
        step += 1
    }

    public func setBudget(_ bytes: Int64) {
        budget = max(0, bytes)
        evictIfNeeded(force: true)
        publish()
    }

    /// Finds a cached expert, counts the access and promotes it; nil on a miss.
    public func lookup(_ unit: ExpertUnit) -> CacheEntry? {
        tick += 1
        guard let entry = entries[unit] else { return nil }
        let elapsed = Double(tick &- entry.lastUse)
        entry.frequency = entry.frequency * pow(0.5, elapsed / policy.halfLife) + 1
        entry.lastUse = tick
        if entry.segment == .prefetch {
            // A prediction paid off: the expert joins the warm segment.
            entry.segment = .warm
            entry.used = true
            entry.pinnedUntil = step + policy.pinSteps + 1
        } else {
            entry.pinnedUntil = max(entry.pinnedUntil, step + policy.pinSteps + 1)
            if entry.segment == .probation, entry.frequency >= policy.admitThreshold {
                entry.segment = .warm
            } else if entry.segment == .warm, entry.frequency >= policy.hotThreshold {
                entry.segment = .hot
            } else if entry.segment == .hot, entry.frequency < policy.hotThreshold / 2 {
                entry.segment = .warm
            }
        }
        telemetry.record(hit: true, prefetched: entry.prefetched)
        rebalance()
        return entry
    }

    /// Counts a miss so that time advances for the decay of the frequencies.
    public func tickMiss() {
        tick += 1
    }

    /// Finds a cached expert without counting an access.
    public func peek(_ unit: ExpertUnit) -> CacheEntry? {
        entries[unit]
    }

    /// A demand arrived for a cached expert that a speculative read brought
    /// in: it counts as a prefetch hit and joins the warm segment.
    public func markDemanded(_ unit: ExpertUnit) {
        tick += 1
        guard let entry = entries[unit] else { return }
        entry.lastUse = max(entry.lastUse, tick)
        entry.pinnedUntil = max(entry.pinnedUntil, step + policy.pinSteps + 1)
        if entry.segment == .prefetch {
            entry.segment = .warm
            entry.used = true
            entry.frequency += 1
        }
    }

    /// Admits a loaded expert. Demand reads always stay; speculative reads stay
    /// only while the prefetch segment has room.
    @discardableResult
    public func insert(_ unit: ExpertUnit, payload: AnyObject, prefetched: Bool, probability: Double = 0) -> Admission {
        if let existing = entries[unit] {
            // Loaded twice (a speculative read raced a demand): keep the cached one.
            if prefetched { return .rejected }
            existing.payload = payload
            existing.segment = .warm
            existing.frequency += 1
            existing.lastUse = tick
            return .admitted(existing.segment)
        }
        tick += 1
        let size = bytesOfUnit(unit)
        if size > budget {
            return .rejected
        }
        if prefetched {
            guard probability >= policy.keepPrefetchAbove else {
                telemetry.recordPrefetchRefused()
                return .rejected
            }
            let share = max(Int64(Double(budget) * policy.prefetchShare), budget - demandedBytes())
            if prefetchUsed() + size > max(share, size) {
                // Make room among the weaker predictions, never among demanded experts.
                while prefetchUsed() + size > max(share, size) {
                    guard let victim = weakestPrefetch(below: probability) else {
                        telemetry.recordPrefetchRefused()
                        return .rejected
                    }
                    remove(victim, wasted: true)
                }
            }
        }
        var frequency: Double = prefetched ? 0 : 1
        if !prefetched, let remembered = history.removeValue(forKey: unit) {
            frequency = remembered.frequency * pow(0.5, Double(tick &- remembered.tick) / policy.halfLife) + 1
        }
        let segment: CacheSegment = prefetched ? .prefetch
            : frequency >= policy.hotThreshold ? .hot
            : frequency >= policy.admitThreshold ? .warm : .probation
        let entry = CacheEntry(
            unit: unit, bytes: size, payload: payload, segment: segment,
            prefetched: prefetched, frequency: frequency, tick: tick, step: step,
            probability: probability, pinSteps: policy.pinSteps)
        entries[unit] = entry
        used += size
        if !prefetched {
            // One-time accesses replace each other within the probation share
            // before touching any admitted expert.
            // Probation may use everything the other segments leave unused.
            let others = used - self.bytes(in: .probation)
            let share = max(Int64(Double(budget) * policy.probationShare), budget - others)
            let probationBytes = self.bytes(in: .probation)
            if probationBytes > max(share, size) {
                if let victim = leastRecentlyUsed(in: .probation, pinned: false) {
                    remove(victim, wasted: false)
                }
            }
        }
        evictIfNeeded(force: false)
        publish()
        return .admitted(entry.segment)
    }

    /// Removes an expert (to make room, or because it was never demanded). A
    /// demanded expert remembers its frequency for its next admission.
    public func remove(_ entry: CacheEntry, wasted: Bool) {
        guard entries.removeValue(forKey: entry.unit) != nil else { return }
        used -= entry.bytes
        if !wasted, entry.segment != .prefetch {
            remember(entry)
        }
        telemetry.recordEviction(bytes: entry.bytes, fromPrefetch: wasted)
    }

    private func remember(_ entry: CacheEntry) {
        if history.updateValue((entry.frequency, tick), forKey: entry.unit) == nil {
            historyOrder.append(entry.unit)
        }
        let cap = max(64, 4 * entries.count)
        while historyOrder.count > cap, let oldest = historyOrder.first {
            historyOrder.removeFirst()
            history.removeValue(forKey: oldest)
        }
    }

    public func removeAll() {
        entries.removeAll()
        used = 0
        publish()
    }

    private func prefetchUsed() -> Int64 {
        entries.values.reduce(0) { $0 + ($1.segment == .prefetch ? $1.bytes : 0) }
    }

    private func demandedBytes() -> Int64 {
        used - prefetchUsed()
    }

    /// Evicts the next victim: probation, then prefetch, then warm, then hot;
    /// within a segment the least recently used unpinned expert.
    public func evictOne() -> CacheEntry? {
        for segment in [CacheSegment.probation, .prefetch, .warm, .hot] {
            if let victim = leastRecentlyUsed(in: segment, pinned: false) {
                remove(victim, wasted: segment == .prefetch)
                return victim
            }
        }
        // Everything is pinned: the oldest pin gives way.
        for segment in [CacheSegment.probation, .prefetch, .warm, .hot] {
            if let victim = leastRecentlyUsed(in: segment, pinned: true) {
                remove(victim, wasted: segment == .prefetch)
                return victim
            }
        }
        return nil
    }

    func evictIfNeeded(force: Bool) {
        if !force, used <= budget { return }
        var guard_ = 0
        while used > budget, evictOne() != nil {
            guard_ += 1
            if guard_ > 100_000 { break }
        }
    }

    /// The least recently used expert of a segment.
    private func leastRecentlyUsed(in segment: CacheSegment, pinned: Bool) -> CacheEntry? {
        var victim: CacheEntry?
        for entry in entries.values where entry.segment == segment {
            let isPinned = entry.pinnedUntil > step
            guard isPinned == pinned else { continue }
            if victim == nil || entry.lastUse < victim!.lastUse
                || (entry.lastUse == victim!.lastUse && entry.probability < victim!.probability)
            {
                victim = entry
            }
        }
        return victim
    }

    /// The weakest prediction in the prefetch segment, provided it is weaker
    /// than a new one with `probability`.
    private func weakestPrefetch(below probability: Double) -> CacheEntry? {
        var victim: CacheEntry?
        for entry in entries.values where entry.segment == .prefetch && entry.probability < probability {
            if victim == nil || entry.probability < victim!.probability
                || (entry.probability == victim!.probability && entry.lastUse < victim!.lastUse)
            {
                victim = entry
            }
        }
        return victim
    }

    /// Keeps the segments near their shares: a hot segment over its share
    /// hands its least-used expert to warm, and a warm segment over its share
    /// with a hot expert takes one from hot.
    private func rebalance() {
        let hotBytes = bytes(in: .hot)
        let hotShare = Int64(Double(budget) * policy.hotShare)
        if hotBytes > hotShare, let coldest = coldestHot() {
            coldest.segment = .warm
        }
        let warmBytes = bytes(in: .warm)
        let warmShare = Int64(Double(budget) * policy.warmShare)
        if warmBytes > warmShare, let hottest = hottestWarm() {
            hottest.segment = .hot
        }
    }

    private func coldestHot() -> CacheEntry? {
        var victim: CacheEntry?
        for entry in entries.values where entry.segment == .hot {
            if victim == nil || entry.frequency < victim!.frequency
                || (entry.frequency == victim!.frequency && entry.lastUse < victim!.lastUse)
            {
                victim = entry
            }
        }
        return victim
    }

    private func hottestWarm() -> CacheEntry? {
        var candidate: CacheEntry?
        for entry in entries.values where entry.segment == .warm && entry.frequency >= policy.hotThreshold {
            if candidate == nil || entry.frequency > candidate!.frequency {
                candidate = entry
            }
        }
        return candidate
    }

    private func publish() {
        telemetry.recordCache(
            bytes: used, units: entries.count, budget: budget, hot: units(in: .hot), warm: units(in: .warm),
            probation: units(in: .probation), prefetch: units(in: .prefetch))
    }

    /// Every entry, for diagnostics.
    public var all: [CacheEntry] { Array(entries.values) }
}
