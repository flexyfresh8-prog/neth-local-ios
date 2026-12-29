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
products="$(swift build -c release --swift-sdk "$sdk" --show-bin-path)"
cd "$root"

# Harvest the static libraries of every package target into one archive.
# The same library can appear in several build folders; keep one copy of each.
# (macOS still ships bash 3.2, so no associative arrays here.)
libraries=()
seen=" "
while IFS= read -r -d '' archive; do
    name="$(basename "$archive")"
    case "$seen" in *" $name "*) continue ;; esac
    seen="$seen $name "
    libraries+=("$archive")
done < <(find "$products" -name '*.a' -print0 | sort -z)
if [ "${#libraries[@]}" -eq 0 ]; then
    echo "No static libraries were produced by the MLX build." >&2
    exit 1
fi
xcrun libtool -static -o "$output/libNethMLXAll.a" "${libraries[@]}"
echo "merged ${#libraries[@]} static libraries: $(du -h "$output/libNethMLXAll.a" | cut -f1)"

# Collect one copy of every Swift module the app needs to import.
while IFS= read -r -d '' module; do
    name="$(basename "$module" .swiftmodule)"
    rm -rf "$output/Modules/$name.swiftmodule"
    cp -R "$module" "$output/Modules/$name.swiftmodule"
done < <(find "$products/Modules" -name '*.swiftmodule' -type d -print0 2>/dev/null || true)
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
