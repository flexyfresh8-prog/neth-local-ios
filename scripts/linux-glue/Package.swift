// swift-tools-version: 6.2
// Manifest of the Linux CPU check of the storage glue (scripts/check-glue-linux.sh
// copies it over the mlx-swift 0.33.1 manifest): mlx-swift's Cmlx (mlx built
// from its sources) and the MLX / MLXNN Swift layer, plus the storage glue
// and its tests. CUDA and Metal are compiled out, as upstream's own Linux CPU
// configuration does. @CORE@, @LIBDIR@ and @INCDIR@ are substituted by the script.

import PackageDescription

let core = "@CORE@"

let noMetal = [
    "mlx/mlx/backend/metal/allocator.cpp",
    "mlx/mlx/backend/metal/binary.cpp",
    "mlx/mlx/backend/metal/compiled.cpp",
    "mlx/mlx/backend/metal/conv.cpp",
    "mlx/mlx/backend/metal/copy.cpp",
    "mlx/mlx/backend/metal/cross_entropy.cpp",
    "mlx/mlx/backend/metal/custom_kernel.cpp",
    "mlx/mlx/backend/metal/device.cpp",
    "mlx/mlx/backend/metal/device_info.cpp",
    "mlx/mlx/backend/metal/distributed.cpp",
    "mlx/mlx/backend/metal/eval.cpp",
    "mlx/mlx/backend/metal/event.cpp",
    "mlx/mlx/backend/metal/fence.cpp",
    "mlx/mlx/backend/metal/fft.cpp",
    "mlx/mlx/backend/metal/gated_delta_update.cpp",
    "mlx/mlx/backend/metal/hadamard.cpp",
    "mlx/mlx/backend/metal/indexing.cpp",
    "mlx/mlx/backend/metal/jit_kernels.cpp",
    "mlx/mlx/backend/metal/logsumexp.cpp",
    "mlx/mlx/backend/metal/matmul.cpp",
    "mlx/mlx/backend/metal/metal.cpp",
    "mlx/mlx/backend/metal/normalization.cpp",
    "mlx/mlx/backend/metal/primitives.cpp",
    "mlx/mlx/backend/metal/quantized.cpp",
    "mlx/mlx/backend/metal/reduce.cpp",
    "mlx/mlx/backend/metal/resident.cpp",
    "mlx/mlx/backend/metal/rope.cpp",
    "mlx/mlx/backend/metal/scaled_dot_product_attention.cpp",
    "mlx/mlx/backend/metal/scan.cpp",
    "mlx/mlx/backend/metal/slicing.cpp",
    "mlx/mlx/backend/metal/softmax.cpp",
    "mlx/mlx/backend/metal/sort.cpp",
    "mlx/mlx/backend/metal/ternary.cpp",
    "mlx/mlx/backend/metal/unary.cpp",
    "mlx/mlx/backend/metal/utils.cpp",
    "mlx/mlx/backend/metal/kernels",
    "mlx/mlx/backend/metal/jit",
]

let noCuda = [
    "mlx/mlx/backend/cuda/allocator.cpp",
    "mlx/mlx/backend/cuda/compiled.cpp",
    "mlx/mlx/backend/cuda/conv.cpp",
    "mlx/mlx/backend/cuda/cublas_utils.cpp",
    "mlx/mlx/backend/cuda/cudnn_utils.cpp",
    "mlx/mlx/backend/cuda/cusolver_utils.cpp",
    "mlx/mlx/backend/cuda/custom_kernel.cpp",
    "mlx/mlx/backend/cuda/delayload.cpp",
    "mlx/mlx/backend/cuda/device_info.cpp",
    "mlx/mlx/backend/cuda/device.cpp",
    "mlx/mlx/backend/cuda/dirs.cpp",
    "mlx/mlx/backend/cuda/eval.cpp",
    "mlx/mlx/backend/cuda/fence.cpp",
    "mlx/mlx/backend/cuda/fft.cu",
    "mlx/mlx/backend/cuda/indexing.cpp",
    "mlx/mlx/backend/cuda/jit_module.cpp",
    "mlx/mlx/backend/cuda/load.cpp",
    "mlx/mlx/backend/cuda/matmul.cpp",
    "mlx/mlx/backend/cuda/primitives.cpp",
    "mlx/mlx/backend/cuda/scaled_dot_product_attention.cpp",
    "mlx/mlx/backend/cuda/slicing.cpp",
    "mlx/mlx/backend/cuda/utils.cpp",
    "mlx/mlx/backend/cuda/wddm.cpp",
    "mlx/mlx/backend/cuda/worker.cpp",
    "mlx/mlx/backend/cuda/binary",
    "mlx/mlx/backend/cuda/conv",
    "mlx/mlx/backend/cuda/copy",
    "mlx/mlx/backend/cuda/device",
    "mlx/mlx/backend/cuda/gemms",
    "mlx/mlx/backend/cuda/quantized",
    "mlx/mlx/backend/cuda/reduce",
    "mlx/mlx/backend/cuda/steel",
    "mlx/mlx/backend/cuda/unary",
]

let platform: [String] = [
    "framework",
    "include-framework",
    "metal-cpp",
    "mlx/mlx/backend/gpu",
    "mlx/mlx/backend/no_cpu",
    "mlx/mlx/backend/cpu/gemms/bnns.cpp",
    "mlx-conditional",
    "mlx-c/mlx/c/metal.cpp",
] + noMetal + noCuda

let vendor: [String] = [
    "vendor-README.md",
    "mlx-c/examples",
    "json",
    "fmt/test",
    "fmt/doc",
    "fmt/support",
    "fmt/src/os.cc",
    "fmt/src/fmt.cc",
    "mlx/mlx/backend/no_cpu/compiled.cpp",
    "mlx/ACKNOWLEDGMENTS.md",
    "mlx/CMakeLists.txt",
    "mlx/CODE_OF_CONDUCT.md",
    "mlx/CONTRIBUTING.md",
    "mlx/LICENSE",
    "mlx/MANIFEST.in",
    "mlx/README.md",
    "mlx/benchmarks",
    "mlx/cmake",
    "mlx/docs",
    "mlx/examples",
    "mlx/mlx.pc.in",
    "mlx/pyproject.toml",
    "mlx/python",
    "mlx/setup.py",
    "mlx/tests",
    "mlx/build",
    "mlx/mlx/io/no_safetensors.cpp",
    "mlx/mlx/io/gguf.cpp",
    "mlx/mlx/io/gguf_quants.cpp",
    "mlx/mlx/backend/metal/kernels",
    "mlx/mlx/backend/metal/nojit_kernels.cpp",
    "mlx/mlx/distributed/mpi/mpi.cpp",
    "mlx/mlx/distributed/ring/no_ring.cpp",
    "mlx/mlx/distributed/nccl/nccl.cpp",
    "mlx/mlx/distributed/jaccl/jaccl.cpp",
    "mlx/mlx/distributed/jaccl/lib",
]

let cSettings: [CSetting] = [
    .headerSearchPath("mlx"),
    .headerSearchPath("mlx-c"),
]
var cxxSettings: [CXXSetting] = [
    .headerSearchPath("mlx"),
    .headerSearchPath("mlx-c"),
    .headerSearchPath("json/single_include/nlohmann"),
    .headerSearchPath("fmt/include"),
    .unsafeFlags(["-I@INCDIR@"]),
    .define("MLX_VERSION", to: "\"0.33.0\""),
    .disableWarning("shorten-64-to-32"),
    // SwiftPM compiles C++ in the driver's default standard; mlx needs C++20/23.
    .unsafeFlags(["-std=c++23"]),
]

let linker: [LinkerSetting] = [
    .linkedLibrary("gfortran"),
    .linkedLibrary("blas"),
    .linkedLibrary("lapack"),
    .unsafeFlags(["-L@LIBDIR@"]),
]

let coreDependency: [Package.Dependency] = [.package(path: core)]

let package = Package(
    name: "mlx-swift-linux",
    products: [
        .library(name: "MLX", targets: ["MLX"]),
        .library(name: "MLXNN", targets: ["MLXNN"]),
        .library(name: "HyperdriveGlue", targets: ["HyperdriveGlue"]),
    ],
    dependencies: [
        .package(url: "https://github.com/apple/swift-numerics", from: "1.0.0"),
    ] + coreDependency,
    targets: [
        .target(
            name: "Cmlx",
            path: "Source/Cmlx",
            exclude: platform + vendor,
            cSettings: cSettings,
            cxxSettings: cxxSettings,
            linkerSettings: linker
        ),
        .target(
            name: "MLX",
            dependencies: [
                "Cmlx",
                .product(name: "Numerics", package: "swift-numerics"),
            ],
            path: "Source/MLX",
            exclude: ["GPU+Metal.swift", "GPU+CUDA.swift", "MLXArray+Metal.swift"]
        ),
        .target(
            name: "MLXNN",
            dependencies: ["MLX"],
            path: "Source/MLXNN",
            exclude: ["Documentation.docc"]
        ),
        .target(
            name: "HyperdriveGlue",
            dependencies: ["MLX", "MLXNN", "Cmlx", .product(name: "HyperdriveCore", package: "HyperdriveCore")],
            path: "Source/HyperdriveGlue",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .testTarget(
            name: "HyperdriveGlueTests",
            dependencies: ["HyperdriveGlue", "MLX", "MLXNN", "Cmlx", .product(name: "HyperdriveCore", package: "HyperdriveCore")],
            path: "Source/HyperdriveGlueTests",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
    ]
)
