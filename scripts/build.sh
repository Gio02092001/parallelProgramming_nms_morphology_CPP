#!/usr/bin/env bash
# Configure, build and test one build of the project.
# Usage: bash scripts/build.sh [clang|gcc] [vec|novec] [extra CMake arguments...]
# Example: bash scripts/build.sh clang novec -DPP_VEC_REPORT=ON
# Each build has its own folder, e.g. build-clang-vec or build-clang-vec-thread.
set -euo pipefail

compiler="${1:-clang}"
mode="${2:-vec}"
shift $(( $# > 2 ? 2 : $# ))

case "$compiler" in
    clang) cxx=clang++ ;;
    gcc) cxx=g++ ;;
    *) echo "unknown compiler '$compiler' (clang or gcc)" >&2; exit 1 ;;
esac
case "$mode" in
    vec) vectorize=ON ;;
    novec) vectorize=OFF ;;
    *) echo "unknown mode '$mode' (vec or novec)" >&2; exit 1 ;;
esac

sanitizer=""
for arg in "$@"; do
    case "$arg" in
        -DPP_SANITIZER=*) sanitizer="${arg#-DPP_SANITIZER=}" ;;
    esac
done

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dir="$root/build-$compiler-$mode${sanitizer:+-$sanitizer}"

# Set all options at each call, because CMake remembers the old values.
cmake -S "$root" -B "$dir" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$cxx" -DPP_VECTORIZE="$vectorize" \
    -DPP_VEC_REPORT=OFF -DPP_SANITIZER= -DPP_CACHE_LINE_SIZE= "$@"
cmake --build "$dir" -j "$(nproc)"
ctest --test-dir "$dir" --output-on-failure --no-tests=error
