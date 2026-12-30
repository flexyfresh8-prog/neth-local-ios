// Memory budgets: how much memory the expert cache may hold, adapted to the
// memory the app still has, shrinking at once under pressure and growing
// gradually when the cache is full and memory is plentiful.

import Foundation

public struct BudgetPolicy: Sendable, Equatable {
    /// Memory kept free for the key/value cache and working buffers.
    public var reserveBytes: Int64 = 512 * 1024 * 1024
    public var minBytes: Int64 = 64 * 1024 * 1024
    public var maxBytes: Int64 = 8 * 1024 * 1024 * 1024
    /// Fraction of the room above the reserve the cache may take.
    public var safetyShare: Double = 0.85
    /// Relative difference below which the budget stays put.
    public var hysteresis: Double = 0.10
    /// Fraction of the budget the cache may add per check when growing.
    public var growStep: Double = 0.125
    /// Budget multiplier under each pressure level (none to critical).
    public var pressurePenalty: [Double] = [1, 0.75, 0.5, 0.25]
    /// Steps after which an unconfirmed pressure level eases off by one.
    public var pressureRecoverySteps = 32

    public init() {}
}

/// Adapts the cache budget to the memory situation. Pure logic: the platform
/// layer reports available memory and pressure levels.
public struct MemoryBudgetController: Sendable, Equatable {
    public let policy: BudgetPolicy
    public private(set) var pressure: Int = 0
    private var pressureAge: Int = 0
    public private(set) var budget: Int64
    /// The budget the caller configured; memory pressure can only lower it.
    public let cap: Int64

    public init(policy: BudgetPolicy = BudgetPolicy(), budget: Int64) {
        self.policy = policy
        self.budget = max(0, budget)
        self.cap = max(0, budget)
    }

    /// Reports a pressure level: 0 none, 1 warning, 2 critical.
    public mutating func setPressure(_ level: Int) {
        pressure = min(max(0, level), policy.pressurePenalty.count - 1)
        pressureAge = 0
    }

    /// The budget the memory situation calls for right now.
    public func wanted(available: Int64) -> Int64 {
        let penalty = policy.pressurePenalty[min(pressure, policy.pressurePenalty.count - 1)]
        return Int64(Double(unpenalized(available: available)) * penalty)
    }

    /// The budget the memory situation allows without a pressure penalty.
    public func unpenalized(available: Int64) -> Int64 {
        let room = max(0, available - policy.reserveBytes)
        let wanted = Int64(Double(room) * policy.safetyShare)
        // Critical pressure may take the budget below the minimum.
        let floor = pressure >= 2 ? 0 : policy.minBytes
        return min(cap, policy.maxBytes, max(floor, wanted))
    }

    /// Moves the budget toward what the memory situation calls for: down at
    /// once, up gradually. `cacheFull` tells whether the cache is using its
    /// budget; an underused cache never grows.
    public mutating func adjust(available: Int64, cacheUsed: Int64) -> Int64 {
        let target = wanted(available: available)
        pressureAge += 1
        if pressure > 0, pressureAge >= policy.pressureRecoverySteps, unpenalized(available: available) > budget {
            // The pressure level was never lowered by the platform; stop
            // applying it once memory is plentiful again.
            pressure -= 1
            pressureAge = 0
        }
        if target < budget, Double(budget - target) > Double(budget) * policy.hysteresis {
            budget = target
        } else if target > budget, Double(target - budget) > Double(budget) * policy.hysteresis,
            cacheUsed >= budget - budget / 16
        {
            budget = min(cap, target, budget + max(policy.minBytes, Int64(Double(budget) * policy.growStep)))
        }
        return budget
    }
}

#if canImport(Darwin)
/// Delivers the system's memory pressure level to a handler.
public final class MemoryPressureMonitor: @unchecked Sendable {
    private let source: DispatchSourceMemoryPressure
    private let handler: @Sendable (Int) -> Void

    public init(handler: @escaping @Sendable (Int) -> Void) {
        self.handler = handler
        source = DispatchSource.makeMemoryPressureSource(
            eventMask: [.warning, .critical, .normal], queue: .global(qos: .utility))
        source.setEventHandler { [source, handler] in
            switch source.data {
            case .critical: handler(2)
            case .warning: handler(1)
            default: handler(0)
            }
        }
        source.resume()
    }

    deinit {
        source.setEventHandler {}
        source.cancel()
    }
}
#endif
