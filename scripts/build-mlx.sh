#!/usr/bin/env bash
# Build the MLX engine for iPad: the vendored MLX Swift layer, the mlx-swift-lm
# libraries, the Hugging Face tokenizer and the NethMLX glue compile for
# arm64 iOS with xcodebuild and merge into one static archive, next to the
# prebuilt Cmlx framework.
set -euo pipefail

cd "$(dirname "$0")/.."
root="$PWD"
work="$root/.build"
package="$(python3 scripts/prepare-mlx.py)"
derived="$work/mlx-derived"
output="$work/mlx-ios"

rm -rf "$derived" "$output" "$package/.build"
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

# Diagnostics: show the configuration directories the build produced.
echo "configuration directories:"
find "$derived/Build" -type d -name 'Release*' | sort -u | sed 's/^/  /' || true

# The library targets of a package scheme compile to whole-module objects
# instead of archived libraries. Keep only the configuration directories
# whose objects really target iPhoneOS.
ios_configs=()
while IFS= read -r -d '' config; do
    sample="$(find "$config" -name '*.o' -print -quit 2>/dev/null || true)"
    [ -n "$sample" ] || continue
    if xcrun vtool -show-build "$sample" 2>/dev/null | grep -q "platform IOS"; then
        ios_configs+=("$config")
    fi
done < <(find "$derived/Build" -type d -name 'Release*' -print0 | sort -z)

if [ "${#ios_configs[@]}" -eq 0 ]; then
    echo "No iPhoneOS objects were produced by the MLX build." >&2
    find "$derived/Build" -maxdepth 4 -type d | sort | head -30 >&2
    exit 1
fi

objects=()
modules=()
for config in "${ios_configs[@]}"; do
    while IFS= read -r -d '' object; do
        case "$object" in */mlx-check.build/*) continue ;; esac
        objects+=("$object")
    done < <(find "$config" \( -name '*.a' -o -name '*.o' \) -print0 | sort -z)
    while IFS= read -r -d '' module; do
        modules+=("$module")
    done < <(find "$config" -name '*.swiftmodule' -print0 2>/dev/null | sort -z || true)
done

if [ "${#objects[@]}" -eq 0 ]; then
    echo "No compiled objects were produced by the MLX build." >&2
    exit 1
fi
xcrun libtool -static -o "$output/libNethMLXAll.a" "${objects[@]}"
echo "merged ${#objects[@]} compiled objects: $(du -h "$output/libNethMLXAll.a" | cut -f1)"

# Collect one copy of every Swift module the app needs to import. SwiftPM
# writes each module as a directory (or a single file in older layouts).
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
for module in "${modules[@]}"; do
    copy_module "$module"
done
for required in NethMLX MLX MLXLLM MLXLMCommon Tokenizers; do
    if [ ! -d "$output/Modules/$required.swiftmodule" ]; then
        echo "The MLX build did not produce the $required module." >&2
        echo "found: ${modules[*]}" >&2
        exit 1
    fi
done

# The Swift interfaces of the archive re-export clang modules from the
# package dependency graph (_NumericsShims, yyjson, BoringSSL and friends).
# Some of those module maps only exist as files generated into the build
# tree, so collect every top-level clang module declared anywhere under the
# derived data behind one extern module map; the app compiler then finds
# them all with a single include path.
headers="$output/Headers"
mkdir -p "$headers"
shims_map="$headers/module.modulemap"
seen=":"
{
    echo "// clang modules of the MLX package dependency graph"
    while IFS= read -r -d '' map; do
        names="$(sed -n 's/^module[[:space:]][[:space:]]*\([A-Za-z0-9_]*\).*/\1/p' "$map")"
        for name in $names; do
            case "$seen" in *":$name:"*) continue ;; esac
            seen="$seen$name:"
            printf 'extern module %s "%s"\n' "$name" "$map"
        done
    done < <(find "$derived" -name '*.modulemap' -print0 2>/dev/null | sort -zu)
} > "$shims_map"
echo "clang modules: $(sed -n 's/^extern module \([A-Za-z0-9_]*\).*/\1/p' "$shims_map" | tr '\n' ' ')"
for required_shim in _NumericsShims yyjson; do
    if ! grep -q "extern module $required_shim " "$shims_map"; then
        echo "The $required_shim module map was not found in the MLX build tree." >&2
        exit 1
    fi
done

# Embed the prebuilt Cmlx framework (C++ core and Metal kernels); the MLX
# Swift layer and the vendored libraries are in the static archive.
ditto "$package/Vendor/Cmlx.xcframework/ios-arm64/Cmlx.framework" \
    "$output/Frameworks/Cmlx.framework"

echo "MLX engine ready: $output"
