#!/usr/bin/env bash
# Builds MLX from the sources the app pins (mlx-swift 0.33.1 with its mlx and
# mlx-c submodules) on Linux and runs the storage glue's tests against it on
# the CPU backend: the reader vtable and the lazy expert loads, the per-expert
# decode path, the chunked prefill path, the resident biases and checksum
# verification, each compared with the resident module that holds the same
# tensors. Needs a Swift 6.2 toolchain, liblapack, libblas and libgfortran.
#
#   scripts/check-glue-linux.sh [work-directory]
#
# The build takes a quarter of an hour on two cores; the tests a minute.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
work="${1:-/tmp/neth-glue-linux}"
here="$root/scripts/linux-glue"
mlx_commit=cfc675e9e59cb6ee29a647cf8fe87ef844eff879
mlx_c_commit=663004b70284a9b0dae055bd7e6391224446d7d9

mkdir -p "$work/lib" "$work/include"
gfortran="$(ldconfig -p | awk '/libgfortran\.so/ { print $NF; exit }')"
[ -n "$gfortran" ] || { echo "libgfortran is not installed" >&2; exit 1; }
ln -sf "$gfortran" "$work/lib/libgfortran.so"
# mlx includes <lapack.h>, which Debian does not ship: the names it uses suffice.
cp "$here/lapack.h" "$work/include/lapack.h"

if [ ! -d "$work/mlx-swift/Source/Cmlx/mlx/mlx" ]; then
  archive="$work/mlx-swift-0.33.1.tar.gz"
  curl -sSL -o "$archive" https://github.com/ml-explore/mlx-swift/archive/refs/tags/0.33.1.tar.gz
  echo "fe0d6ffc87fce6f543d8389543c3095567f7ddcd0b3109bc5b8765d4ba115f30  $archive" | sha256sum -c -
  tar -xzf "$archive" -C "$work"
  for name in mlx mlx-c; do
    if [ "$name" = mlx ]; then commit="$mlx_commit"; else commit="$mlx_c_commit"; fi
    directory="$work/mlx-swift-0.33.1/Source/Cmlx/$name"
    rm -rf "$directory"
    git init -q "$directory"
    git -C "$directory" remote add origin "https://github.com/ml-explore/mlx${name#mlx}"
    git -C "$directory" fetch -q --depth 1 origin "$commit"
    git -C "$directory" checkout -q FETCH_HEAD
    [ "$(git -C "$directory" rev-parse HEAD)" = "$commit" ]
    rm -rf "$directory/.git"
  done
  mv "$work/mlx-swift-0.33.1" "$work/mlx-swift"
fi

package="$work/mlx-swift"
[ -d "$package/Source" ] || { echo "$package is incomplete; remove it and rerun" >&2; exit 1; }
# libstdc++ rejects binding the rvalue stream temporary this helper forwards.
python3 - "$package/Source/Cmlx/mlx-c/mlx/c/private/io.h" <<'PY'
import pathlib, sys
path = pathlib.Path(sys.argv[1])
text = path.read_text()
old = "  static T& as_lvalue(T&& t) {\n    return t;\n  }"
new = "  static T& as_lvalue(T&& t) {\n    return static_cast<T&>(t);\n  }"
if old in text:
    path.write_text(text.replace(old, new))
PY

sed -e "s#@CORE@#$root/Packages/HyperdriveCore#" -e "s#@LIBDIR@#$work/lib#" -e "s#@INCDIR@#$work/include#" \
  "$here/Package.swift" > "$package/Package.swift"
glue="$package/Source/HyperdriveGlue"
tests="$package/Source/HyperdriveGlueTests"
mkdir -p "$glue" "$tests"
cp "$here/Sources/Stubs.swift" "$here/Sources/SwitchLayersLinux.swift" "$glue/"
for source in "$root"/Packages/NethMLX/Storage/*.swift; do
  ln -sf "$source" "$glue/$(basename "$source")"
done
cp "$here/Sources/GlueTests.swift" "$tests/"

cd "$package"
swift test --filter GlueTests
