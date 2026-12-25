#!/usr/bin/env bash
# Count the cache misses of NMS with callgrind (experiment X26): boxes as AoS and as SoA, and
# suppression matrix read by rows and by columns.
# Usage: bash scripts/cache_nms.sh CSV
# Callgrind simulates the first and the last level of the cache (D1 and LL) and measures no time.
# The build is novec, so each read is one value: a SIMD read of 32 bytes would count as one.
# Exit status: 0 if every version is counted, otherwise that of the first failure.
set -euo pipefail

csv="${1:?usage: bash scripts/cache_nms.sh CSV}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
bash "$root/scripts/build.sh" clang novec
folder="$(mktemp -d)"
trap 'rm -r "$folder"' EXIT

# The threads must not wait actively, because valgrind runs only one of them at a time.
export OMP_WAIT_POLICY=passive

# Reads, and read misses in D1 and LL, added over all the runs of a version. The two versions of a
# program do the same number of runs. They go to CSV at the end, so an error leaves it unchanged.
counts="$folder/counts.csv"
echo "boxes,variant,reads,d1_misses,ll_misses" > "$counts"
for boxes in 1000 10000; do
    # A program, and how the names of its two functions to count begin.
    for run in nms_bench:greedy_seq_ nms_matrix:read_by_; do
        valgrind --tool=callgrind --simulate-cache=yes --callgrind-out-file="$folder/profile" \
            "$root/build-clang-novec/bench/${run%:*}" --boxes "$boxes" --batch 1 --reps 1
        # awk removes the percentages, and the commas inside the numbers. It fails if one of the
        # two functions is missing.
        callgrind_annotate --threshold=100 --auto=no --show=Dr,D1mr,DLmr "$folder/profile" |
            awk -v boxes="$boxes" -v function_name=":${run#*:}[a-z]+[(]" '
                match($0, function_name) {
                    name = substr($0, RSTART + 1, RLENGTH - 2)
                    gsub(/\([^)]*%\)|,/, "")
                    reads[name] += $1; d1[name] += $2; ll[name] += $3
                }
                END {
                    for (name in reads)
                        print boxes "," name "," reads[name] "," d1[name] "," ll[name]
                    exit length(reads) != 2
                }' >> "$counts"
    done
done
mv "$counts" "$csv"
cat "$csv"
