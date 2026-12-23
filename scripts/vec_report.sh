#!/usr/bin/env bash
# List the loops vectorized in the vec build and check that novec has none.
# Usage: bash scripts/vec_report.sh [clang|gcc]
# Exit status: 0 if vec has vectorized loops and novec has none, 1 otherwise.
set -euo pipefail

compiler="${1:-clang}"
case "$compiler" in
    clang) cxx=clang++; done_text="vectorized loop"; missed_text="loop not vectorized" ;;
    gcc) cxx=g++; done_text="loop vectorized"; missed_text="couldn't vectorize loop" ;;
    *) echo "unknown compiler '$compiler' (clang or gcc)" >&2; exit 1 ;;
esac

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Builds one mode from scratch: the report is printed only for compiled files.
# -Otarget keeps the output of files compiled at the same time separate.
# Arguments:
#   $1  name of the mode, vec or novec
#   $2  value of PP_VECTORIZE, ON or OFF
# Outputs:
#   the file report.log in the build folder; if the build fails, prints it and stops the script
build_report() {
    local mode="$1" vectorize="$2"
    local dir="$root/build-report-$compiler-$mode"
    mkdir -p "$dir"
    cmake -S "$root" -B "$dir" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_COMPILER="$cxx" -DPP_VECTORIZE="$vectorize" \
        -DPP_VEC_REPORT=ON -DPP_SANITIZER= > "$dir/report.log" 2>&1 &&
        cmake --build "$dir" --clean-first -j "$(nproc)" -- -Otarget >> "$dir/report.log" 2>&1 ||
        { cat "$dir/report.log" >&2; exit 1; }
}

# Prints the project lines of a log that contain a text, without repetitions.
# awk is used because grep fails when it finds nothing, the expected novec case.
# Arguments:
#   $1  the log file
#   $2  the text to look for
# Outputs:
#   the lines found, sorted by file and line number, with paths from the project folder
find_loops() {
    awk -v root="$root/" -v text="$2" \
        'index($0, root) == 1 && index($0, text) { print substr($0, length(root) + 1) }' \
        "$1" | sort -u -t: -k1,1 -k2,2n -k3
}

build_report vec ON
build_report novec OFF
vec_loops="$(find_loops "$root/build-report-$compiler-vec/report.log" "$done_text")"
missed_loops="$(find_loops "$root/build-report-$compiler-vec/report.log" "$missed_text")"
novec_loops="$(find_loops "$root/build-report-$compiler-novec/report.log" "$done_text")"

echo "== $compiler vec: vectorized loops"
echo "${vec_loops:-none}"
echo "== $compiler vec: loops not vectorized"
echo "${missed_loops:-none}"
echo "== $compiler novec: vectorized loops (expected: none)"
echo "${novec_loops:-none}"

[[ -n "$vec_loops" && -z "$novec_loops" ]]
