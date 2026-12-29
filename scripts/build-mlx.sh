#!/usr/bin/env bash
# Build the MLX engine for iPad: the vendored mlx-swift-lm libraries, the
# Hugging Face tokenizer and the NethMLX glue compile for arm64 iOS and merge
# into one static archive, next to the prebuilt MLX frameworks.
set -euo pipefail

cd "$(dirname "$0")/.."
root="$PWD"
work="$root/.build"
package="$(python3 scripts/prepare-mlx.py)"
derived="$work/mlx-derived"
output="$work/mlx-ios"

rm -rf "$derived" "$output"
mkdir -p "$output/Modules" "$output/Frameworks"

cd "$package"
set +e
xcodebuild -scheme NethMLX -destination 'generic/platform=iOS' \
    -configuration Release -derivedDataPath "$derived" build \
    -skipPackagePluginValidation -skipMacroValidation \
    CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO > "$work/mlx-xcodebuild.log" 2>&1
status=$?
set -e
if [ $status -ne 0 ]; then
    grep -E "error:|fatal error:" "$work/mlx-xcodebuild.log" | head -50 || true
    tail -20 "$work/mlx-xcodebuild.log"
    echo "The MLX iOS build failed." >&2
    exit $status
fi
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
done < <(find "$derived/Build" -name '*.a' -print0 | sort -z)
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
done < <(find "$derived/Build" -name '*.swiftmodule' -type d -print0)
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
