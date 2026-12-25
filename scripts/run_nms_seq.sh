#!/usr/bin/env bash
# Measure the sequential greedy NMS on every size of the scenes (experiment X4).
# Usage: bash scripts/run_nms_seq.sh CSV [DIVISOR]
# CSV is a new file. DIVISOR makes the batches smaller for a quick trial, e.g. 100; without it
# the measurement takes about half an hour.
# Exit status: 0 if all the sizes are measured, otherwise that of the first failure.
set -euo pipefail

csv="${1:?usage: bash scripts/run_nms_seq.sh CSV [DIVISOR]}"
divisor="${2:-1}"
if [[ ! "$divisor" =~ ^[1-9][0-9]*$ ]]; then
    echo "DIVISOR must be a positive integer, not '$divisor'" >&2
    exit 1
fi
# nms_bench adds rows to an existing file: two series would be mixed.
if [[ -e "$csv" ]]; then
    echo "$csv already exists" >&2
    exit 1
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
bash "$root/scripts/build.sh" clang vec

# Boxes in a scene and scenes in a measured run. With these batches the faster version takes
# about 12.5 s on the laptop of the measurements: more than the 10 s required, with a margin.
for size in 100:2500000 1000:140000 10000:3700 100000:45; do
    boxes="${size%:*}"
    batch=$(( ${size#*:} / divisor ))
    "$root/build-clang-vec/bench/nms_bench" --boxes "$boxes" \
        --batch "$(( batch > 0 ? batch : 1 ))" --reps 10 --csv "$csv"
done
