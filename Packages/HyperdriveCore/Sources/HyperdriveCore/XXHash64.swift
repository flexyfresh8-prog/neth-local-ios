// xxHash64 in pure Swift, streaming, for expert checksums.
//
// Follows the XXH64 specification: four accumulators over 32-byte stripes for
// inputs of 32 bytes or more, then the 8/4/1-byte tail and the avalanche.
// Streaming callers feed bytes in any chunking; one-shot callers use `digest`.

import Foundation

/// Accumulates bytes and produces a 64-bit xxHash. A value type: copies are
/// independent, and the 32-byte hold buffer lives inside the value.
public struct XXHash64: Sendable {
    public static let defaultSeed: UInt64 = 0

    private static let p1: UInt64 = 1_140_071_478_507_469_479_1
    private static let p2: UInt64 = 14_029_467_366_897_019_727
    private static let p3: UInt64 = 1_609_587_929_392_839_161
    private static let p4: UInt64 = 9_650_029_242_287_828_579
    private static let p5: UInt64 = 2_870_177_450_012_600_261

    private static let stripe = 32

    private var acc1: UInt64
    private var acc2: UInt64
    private var acc3: UInt64
    private var acc4: UInt64
    /// Bytes absorbed so far.
    public private(set) var count: Int = 0
    private var hold: (UInt64, UInt64, UInt64, UInt64) = (0, 0, 0, 0)
    private var held: Int = 0
    private let seed: UInt64

    public init(seed: UInt64 = Self.defaultSeed) {
        self.seed = seed
        // Reference XXH64_initAccs: P1+P2, P2, 0 and -P1, each plus the seed.
        acc1 = Self.p1 &+ Self.p2 &+ seed
        acc2 = Self.p2 &+ seed
        acc3 = seed
        acc4 = seed &- Self.p1
    }

    /// Absorbs `length` bytes starting at `pointer`.
    public mutating func update(_ pointer: UnsafeRawPointer, count length: Int) {
        guard length > 0 else { return }
        count += length
        var p = pointer
        var remaining = length

        // Complete a stripe from the hold buffer, then absorb whole stripes.
        if held > 0 {
            let take = min(remaining, Self.stripe - held)
            _ = withUnsafeMutableBytes(of: &hold) { raw in
                memcpy(raw.baseAddress! + held, p, take)
            }
            held += take
            p += take
            remaining -= take
            if held == Self.stripe {
                withUnsafeBytes(of: hold) { raw in absorbStripe(raw.baseAddress!) }
                held = 0
            }
        }
        while remaining >= Self.stripe {
            absorbStripe(p)
            p += Self.stripe
            remaining -= Self.stripe
        }
        if remaining > 0 {
            _ = withUnsafeMutableBytes(of: &hold) { raw in
                memcpy(raw.baseAddress!, p, remaining)
            }
            held = remaining
        }
    }

    public mutating func update(_ data: Data) {
        data.withUnsafeBytes { raw in
            if let base = raw.baseAddress { update(base, count: raw.count) }
        }
    }

    public mutating func update(_ bytes: [UInt8]) {
        bytes.withUnsafeBytes { raw in
            if let base = raw.baseAddress { update(base, count: raw.count) }
        }
    }

    private static func rotateLeft(_ x: UInt64, _ r: UInt64) -> UInt64 {
        (x << r) | (x >> (64 - r))
    }

    private static func read64(_ p: UnsafeRawPointer) -> UInt64 {
        p.loadUnaligned(as: UInt64.self)  // little-endian on every supported target
    }

    private static func read32(_ p: UnsafeRawPointer) -> UInt32 {
        p.loadUnaligned(as: UInt32.self)
    }

    private static func round(_ acc: UInt64, _ lane: UInt64) -> UInt64 {
        rotateLeft(acc &+ lane &* p2, 31) &* p1
    }

    private mutating func absorbStripe(_ p: UnsafeRawPointer) {
        acc1 = Self.round(acc1, Self.read64(p))
        acc2 = Self.round(acc2, Self.read64(p + 8))
        acc3 = Self.round(acc3, Self.read64(p + 16))
        acc4 = Self.round(acc4, Self.read64(p + 24))
    }

    private static func mergeRound(_ acc: UInt64, _ value: UInt64) -> UInt64 {
        (acc ^ round(0, value)) &* p1 &+ p4
    }

    private static func avalanche(_ h0: UInt64) -> UInt64 {
        var h = h0
        h ^= h >> 33
        h = h &* p2
        h ^= h >> 29
        h = h &* p3
        h ^= h >> 32
        return h
    }

    private static func tail(_ acc: UInt64, buffer: UnsafeRawPointer, length: Int) -> UInt64 {
        var h = acc
        var p = buffer
        var remaining = length
        while remaining >= 8 {
            h ^= round(0, read64(p))
            h = rotateLeft(h, 27) &* p1 &+ p4
            p += 8
            remaining -= 8
        }
        if remaining >= 4 {
            h ^= UInt64(read32(p)) &* p1
            h = rotateLeft(h, 23) &* p2 &+ p3
            p += 4
            remaining -= 4
        }
        while remaining > 0 {
            h ^= (UInt64(p.load(as: UInt8.self)) &* p5)
            h = rotateLeft(h, 11) &* p1
            p += 1
            remaining -= 1
        }
        return avalanche(h)
    }

    /// Finalizes the hash over everything absorbed so far; the state is reset.
    public mutating func finalize() -> UInt64 {
        var result: UInt64
        if count >= Self.stripe {
            var h = Self.rotateLeft(acc1, 1) &+ Self.rotateLeft(acc2, 7) &+ Self.rotateLeft(acc3, 12)
                &+ Self.rotateLeft(acc4, 18)
            h = Self.mergeRound(h, acc1)
            h = Self.mergeRound(h, acc2)
            h = Self.mergeRound(h, acc3)
            h = Self.mergeRound(h, acc4)
            // Reference XXH64_endian_align adds the length on both paths.
            h = h &+ UInt64(count)
            result = withUnsafeBytes(of: hold) { raw in
                Self.tail(h, buffer: raw.baseAddress!, length: held)
            }
        } else {
            let acc = Self.p5 &+ seed &+ UInt64(count)
            result = withUnsafeBytes(of: hold) { raw in
                Self.tail(acc, buffer: raw.baseAddress!, length: held)
            }
        }
        self = XXHash64(seed: seed)
        return result
    }

    /// The hash of `data` (one-shot).
    public static func digest(_ data: Data, seed: UInt64 = defaultSeed) -> UInt64 {
        var hasher = XXHash64(seed: seed)
        hasher.update(data)
        return hasher.finalize()
    }

    /// The hash of a memory range (one-shot).
    public static func digest(_ pointer: UnsafeRawPointer, count: Int, seed: UInt64 = defaultSeed) -> UInt64 {
        var hasher = XXHash64(seed: seed)
        hasher.update(pointer, count: count)
        return hasher.finalize()
    }
}
