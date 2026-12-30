// Telemetry of the expert storage engine: every counter the cache, the
// storage reads and the prefetch engine move, readable as one snapshot.
//
// The counters are grouped so that a snapshot answers the questions that
// matter for sustained decoding: how often routed experts were already in
// memory, how many bytes the storage moved per step, how long the inference
// thread waited for reads, and whether speculative reads paid off.

import Foundation

/// One reading of every expert storage counter.
public struct TelemetrySnapshot: Sendable, Equatable {
    /// Routed experts found in the cache.
    public var hits: Int = 0
    /// Routed experts found in the cache that a speculative read brought in.
    public var prefetchHits: Int = 0
    /// Routed experts that were not in the cache (or joined a read in flight).
    public var misses: Int = 0
    /// Routed experts that joined a speculative read instead of starting one.
    public var joinedReads: Int = 0

    /// Entries removed to respect the memory budget.
    public var evictions: Int = 0
    public var evictionBytes: Int64 = 0
    /// Evicted entries that a speculative read had brought in and no token used.
    public var prefetchWasted: Int = 0

    /// Completed reads from storage, demand and speculative alike.
    public var ssdReads: Int = 0
    public var ssdBytesRead: Int64 = 0
    /// Wall time spent inside storage reads (demand and speculative, summed
    /// across the threads that read).
    public var readNanoseconds: Int64 = 0
    /// Time the inference thread spent waiting for demand reads.
    public var demandWaitNanoseconds: Int64 = 0

    public var prefetchIssued: Int = 0
    public var prefetchBytes: Int64 = 0
    /// Speculative requests removed from the queue before they started.
    public var prefetchCancelled: Int = 0
    /// Speculative reads the budget or the queue refused to issue.
    public var prefetchRefused: Int = 0

    /// Forward passes observed (one per prefill chunk and one per token).
    public var steps: Int = 0
    /// Decode tokens observed, i.e. steps that processed one token.
    public var decodeSteps: Int = 0

    public var cacheBytes: Int64 = 0
    public var cacheUnits: Int = 0
    public var peakCacheBytes: Int64 = 0
    public var budgetBytes: Int64 = 0

    public var hotUnits: Int = 0
    public var warmUnits: Int = 0
    public var probationUnits: Int = 0
    public var prefetchUnits: Int = 0

    /// A snapshot with explicit values; every field defaults to zero.
    public init(hits: Int = 0, prefetchHits: Int = 0, misses: Int = 0, joinedReads: Int = 0, evictions: Int = 0, evictionBytes: Int64 = 0, prefetchWasted: Int = 0, ssdReads: Int = 0, ssdBytesRead: Int64 = 0, readNanoseconds: Int64 = 0, demandWaitNanoseconds: Int64 = 0, prefetchIssued: Int = 0, prefetchBytes: Int64 = 0, prefetchCancelled: Int = 0, prefetchRefused: Int = 0, steps: Int = 0, decodeSteps: Int = 0, cacheBytes: Int64 = 0, cacheUnits: Int = 0, peakCacheBytes: Int64 = 0, budgetBytes: Int64 = 0, hotUnits: Int = 0, warmUnits: Int = 0, probationUnits: Int = 0, prefetchUnits: Int = 0) {
        self.hits = hits
        self.prefetchHits = prefetchHits
        self.misses = misses
        self.joinedReads = joinedReads
        self.evictions = evictions
        self.evictionBytes = evictionBytes
        self.prefetchWasted = prefetchWasted
        self.ssdReads = ssdReads
        self.ssdBytesRead = ssdBytesRead
        self.readNanoseconds = readNanoseconds
        self.demandWaitNanoseconds = demandWaitNanoseconds
        self.prefetchIssued = prefetchIssued
        self.prefetchBytes = prefetchBytes
        self.prefetchCancelled = prefetchCancelled
        self.prefetchRefused = prefetchRefused
        self.steps = steps
        self.decodeSteps = decodeSteps
        self.cacheBytes = cacheBytes
        self.cacheUnits = cacheUnits
        self.peakCacheBytes = peakCacheBytes
        self.budgetBytes = budgetBytes
        self.hotUnits = hotUnits
        self.warmUnits = warmUnits
        self.probationUnits = probationUnits
        self.prefetchUnits = prefetchUnits
    }

    /// Fraction of routed experts served from memory, by count.
    public var hitRate: Double {
        let total = hits + misses
        return total == 0 ? 0 : Double(hits) / Double(total)
    }

    /// Fraction of issued speculative reads that a later token demanded.
    public var prefetchAccuracy: Double {
        prefetchIssued == 0 ? 0 : Double(prefetchHits) / Double(prefetchIssued)
    }

    /// Mean latency of one storage read.
    public var averageReadMilliseconds: Double {
        ssdReads == 0 ? 0 : Double(readNanoseconds) / 1e6 / Double(ssdReads)
    }

    /// Storage bytes moved per forward pass.
    public var ssdBytesPerStep: Double {
        steps == 0 ? 0 : Double(ssdBytesRead) / Double(steps)
    }

    /// Fraction of the inference time spent waiting for demand reads.
    public var demandWaitFraction: Double {
        steps == 0 ? 0 : Double(demandWaitNanoseconds) / Double(max(1, readNanoseconds + demandWaitNanoseconds))
    }

    public init() {}

    /// Returns the snapshot with every counter relative to `base`.
    public func delta(since base: TelemetrySnapshot) -> TelemetrySnapshot {
        var result = self
        func sub(_ a: Int, _ b: Int) -> Int { max(0, a - b) }
        func sub64(_ a: Int64, _ b: Int64) -> Int64 { max(0, a - b) }
        result.hits = sub(hits, base.hits)
        result.prefetchHits = sub(prefetchHits, base.prefetchHits)
        result.misses = sub(misses, base.misses)
        result.joinedReads = sub(joinedReads, base.joinedReads)
        result.evictions = sub(evictions, base.evictions)
        result.evictionBytes = sub64(evictionBytes, base.evictionBytes)
        result.prefetchWasted = sub(prefetchWasted, base.prefetchWasted)
        result.ssdReads = sub(ssdReads, base.ssdReads)
        result.ssdBytesRead = sub64(ssdBytesRead, base.ssdBytesRead)
        result.readNanoseconds = sub64(readNanoseconds, base.readNanoseconds)
        result.demandWaitNanoseconds = sub64(demandWaitNanoseconds, base.demandWaitNanoseconds)
        result.prefetchIssued = sub(prefetchIssued, base.prefetchIssued)
        result.prefetchBytes = sub64(prefetchBytes, base.prefetchBytes)
        result.prefetchCancelled = sub(prefetchCancelled, base.prefetchCancelled)
        result.prefetchRefused = sub(prefetchRefused, base.prefetchRefused)
        result.steps = sub(steps, base.steps)
        result.decodeSteps = sub(decodeSteps, base.decodeSteps)
        result.peakCacheBytes = result.cacheBytes
        return result
    }

    public static func == (a: TelemetrySnapshot, b: TelemetrySnapshot) -> Bool {
        a.hits == b.hits && a.prefetchHits == b.prefetchHits && a.misses == b.misses
            && a.joinedReads == b.joinedReads && a.evictions == b.evictions
            && a.evictionBytes == b.evictionBytes && a.prefetchWasted == b.prefetchWasted
            && a.ssdReads == b.ssdReads && a.ssdBytesRead == b.ssdBytesRead
            && a.readNanoseconds == b.readNanoseconds
            && a.demandWaitNanoseconds == b.demandWaitNanoseconds
            && a.prefetchIssued == b.prefetchIssued && a.prefetchBytes == b.prefetchBytes
            && a.prefetchCancelled == b.prefetchCancelled && a.prefetchRefused == b.prefetchRefused
            && a.steps == b.steps && a.decodeSteps == b.decodeSteps && a.cacheBytes == b.cacheBytes
            && a.cacheUnits == b.cacheUnits && a.peakCacheBytes == b.peakCacheBytes
            && a.budgetBytes == b.budgetBytes && a.hotUnits == b.hotUnits
            && a.warmUnits == b.warmUnits && a.probationUnits == b.probationUnits
            && a.prefetchUnits == b.prefetchUnits
    }
}

/// Counters shared by the engine's threads.
public final class Telemetry: @unchecked Sendable {
    private let lock = NSLock()
    private var value = TelemetrySnapshot()

    public init() {}

    public func snapshot() -> TelemetrySnapshot {
        lock.withLock { value }
    }

    public func record(hit: Bool, prefetched: Bool) {
        lock.withLock {
            if hit {
                value.hits += 1
                if prefetched { value.prefetchHits += 1 }
            } else {
                value.misses += 1
            }
        }
    }

    public func recordJoined() {
        lock.withLock { value.joinedReads += 1 }
    }

    public func recordRead(bytes: Int64, nanoseconds: Int64, speculative: Bool) {
        lock.withLock {
            value.ssdReads += 1
            value.ssdBytesRead += bytes
            value.readNanoseconds += nanoseconds
            if speculative {
                value.prefetchIssued += 1
                value.prefetchBytes += bytes
            }
        }
    }

    public func recordDemandWait(nanoseconds: Int64) {
        lock.withLock { value.demandWaitNanoseconds += nanoseconds }
    }

    public func recordEviction(bytes: Int64, fromPrefetch: Bool) {
        lock.withLock {
            value.evictions += 1
            value.evictionBytes += bytes
            if fromPrefetch { value.prefetchWasted += 1 }
        }
    }

    public func recordPrefetchCancelled() {
        lock.withLock { value.prefetchCancelled += 1 }
    }

    public func recordPrefetchRefused() {
        lock.withLock { value.prefetchRefused += 1 }
    }

    public func recordStep(decode: Bool) {
        lock.withLock {
            value.steps += 1
            if decode { value.decodeSteps += 1 }
        }
    }

    public func recordCache(
        bytes: Int64, units: Int, budget: Int64, hot: Int, warm: Int, probation: Int, prefetch: Int
    ) {
        lock.withLock {
            value.cacheBytes = bytes
            value.cacheUnits = units
            value.budgetBytes = budget
            value.peakCacheBytes = max(value.peakCacheBytes, bytes)
            value.hotUnits = hot
            value.warmUnits = warm
            value.probationUnits = probation
            value.prefetchUnits = prefetch
        }
    }
}
