#!/usr/bin/env bash
# Build the MLX engine for iPad: the vendored MLX Swift layer, the mlx-swift-lm
# libraries, the Hugging Face tokenizer and the NethMLX glue compile for
# arm64 iOS through SwiftPM's iOS static SDK and merge into one static
# archive, next to the prebuilt Cmlx framework.
set -euo pipefail

cd "$(dirname "$0")/.."
root="$PWD"
work="$root/.build"
package="$(python3 scripts/prepare-mlx.py)"
output="$work/mlx-ios"
sdk="arm64-apple-ios"

rm -rf "$output" "$package/.build/$sdk"
mkdir -p "$output/Modules" "$output/Frameworks"

cd "$package"
swift build -c release --swift-sdk "$sdk" --product NethMLX
cd "$root"

# The swift-sdk build produces an Xcode-style tree under .build/out with
# every target's objects and modules under Intermediates.noindex.
products="$package/.build/out"

# Harvest the compiled objects of every package target into one static
# archive. The swift-sdk build may produce per-target archives or plain
# object folders; take both, and never the mlx-check executable's objects.
objects=()
while IFS= read -r -d '' object; do
    case "$object" in */mlx-check.build/*) continue ;; esac
    objects+=("$object")
done < <(find "$products" \( -name '*.a' -o -name '*.o' \) -print0 | sort -z)
if [ "${#objects[@]}" -eq 0 ]; then
    echo "No compiled objects were produced by the MLX build." >&2
    find "$products" -maxdepth 4 -type d | head -20 >&2
    exit 1
fi
xcrun libtool -static -o "$output/libNethMLXAll.a" "${objects[@]}"
echo "merged ${#objects[@]} compiled objects: $(du -h "$output/libNethMLXAll.a" | cut -f1)"

# Collect one copy of every Swift module the app needs to import. SwiftPM
# writes each module as a directory (or a single file in older layouts).
while IFS= read -r -d '' module; do
    name="$(basename "$module" .swiftmodule)"
    destination="$output/Modules/$name.swiftmodule"
    rm -rf "$destination"
    if [ -d "$module" ]; then
        cp -R "$module" "$destination"
    else
        mkdir -p "$destination"
        cp "$module" "$destination/"
    fi
done < <(find "$products" -name '*.swiftmodule' -print0 2>/dev/null || true)
for required in NethMLX MLX MLXLLM MLXLMCommon Tokenizers; do
    if [ ! -d "$output/Modules/$required.swiftmodule" ]; then
        echo "The MLX build did not produce the $required module." >&2
        exit 1
    fi
done

# Embed the prebuilt Cmlx framework (C++ core and Metal kernels); the MLX
# Swift layer and the vendored libraries are in the static archive.
ditto "$package/Vendor/Cmlx.xcframework/ios-arm64/Cmlx.framework" \
    "$output/Frameworks/Cmlx.framework"

echo "MLX engine ready: $output"
