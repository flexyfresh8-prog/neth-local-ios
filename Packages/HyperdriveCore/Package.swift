// swift-tools-version:5.9
// HyperdriveCore: the storage-backed MoE expert engine of Neth Local
// Hyperdrive. It is pure Swift (Foundation only) so that the planning, cache,
// prefetch, I/O layout and telemetry logic compile and test on Linux as well
// as on Apple platforms; the MLX glue lives in Packages/NethMLX/Storage.
import PackageDescription

let package = Package(
    name: "HyperdriveCore",
    platforms: [
        .macOS(.v13),
        .iOS(.v16),
    ],
    products: [
        .library(name: "HyperdriveCore", targets: ["HyperdriveCore"])
    ],
    targets: [
        .target(
            name: "HyperdriveCore",
            path: "Sources/HyperdriveCore",
            swiftSettings: [.define("HYPERDRIVE_BUILD")]
        ),
        .testTarget(
            name: "HyperdriveCoreTests",
            dependencies: ["HyperdriveCore"],
            path: "Tests/HyperdriveCoreTests"
        ),
    ]
)
