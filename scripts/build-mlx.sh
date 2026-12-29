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

rm -rf "$output" "$package/.build"
mkdir -p "$output/Modules" "$output/Frameworks"

cd "$package"
swift build -c release --swift-sdk "$sdk" --product NethMLX
cd "$root"

# The swift-sdk build produces an Xcode-style tree under .build/out with
# every target's objects and modules under Intermediates.noindex.
products="$package/.build/out"

# Diagnostics: show what the swift-sdk build actually produced and where.
echo "swift sdk list:"
swift sdk list 2>/dev/null | sed 's/^/  /' || true
echo "configuration directories:"
find "$products" -type d -name 'Release*' | sort -u | sed 's/^/  /' || true
sample="$(find "$products" -path '*NethMLX-t.build*' -name '*.o' -print 2>/dev/null | head -1 || true)"
if [ -n "$sample" ]; then
    echo "platform of $sample:"
    xcrun vtool -show-build "$sample" 2>/dev/null | grep -E "platform|sdk" | sed 's/^/  /' || true
fi
echo "swiftmodules:"
find "$products" -name '*.swiftmodule' | sort | sed 's/^/  /' || true

# Harvest the compiled iPhoneOS objects of every package target into one
# static archive. The build tree also carries host-platform objects for
# build planning, so only the Release-iphoneos paths belong in the app.
objects=()
while IFS= read -r -d '' object; do
    case "$object" in */mlx-check.build/*) continue ;; esac
    objects+=("$object")
done < <(find "$products" -path '*Release-iphoneos*' \( -name '*.a' -o -name '*.o' \) -print0 | sort -z)
if [ "${#objects[@]}" -eq 0 ]; then
    echo "No iPhoneOS objects were produced by the MLX build." >&2
    find "$products" -maxdepth 4 -type d | sort | head -30 >&2
    exit 1
fi
xcrun libtool -static -o "$output/libNethMLXAll.a" "${objects[@]}"
echo "merged ${#objects[@]} compiled objects: $(du -h "$output/libNethMLXAll.a" | cut -f1)"

# Collect one copy of every Swift module the app needs to import. SwiftPM
# writes each module as a directory (or a single file in older layouts) and
# also leaves host-platform modules in the tree, so only the iPhoneOS copies
# are used.
copy_module() {
    name="$(basename "$1" .swiftmodule)"
    destination="$output/Modules/$name.swiftmodule"
    rm -rf "$destination"
    if [ -d "$1" ]; then
        cp -R "$1" "$destination"
    else
        mkdir -p "$destination"
        cp "$1" "$destination/"
    fi
}
while IFS= read -r -d '' module; do
    copy_module "$module"
done < <(find "$products" -path '*Release-iphoneos*' -name '*.swiftmodule' -print0 2>/dev/null | sort -z || true)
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
