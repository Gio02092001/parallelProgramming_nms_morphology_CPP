#!/usr/bin/env bash
# Run the long measurements of NMS one after the other (experiments X5 to X8, X10 to X15,
# X27 and X28).
# Usage: bash scripts/run_nms_grid.sh [DIVISOR]
# Without DIVISOR it adds the times to the CSV files in results. With DIVISOR, e.g. 1000, it is a
# quick trial: smaller batches, one repetition, and everything goes in build-nms-grid-trial.
# A series is one execution of a program. A complete series has its own CSV file in build-nms-grid
# and is not measured again: after an interruption, the same command continues with the next one.
# Exit status: 0 if all the series are complete, 1 if one failed or if the queue cannot start.
set -uo pipefail

divisor="${1:-1}"
if [[ ! "$divisor" =~ ^[1-9][0-9]*$ ]]; then
    echo "DIVISOR must be a positive integer, not '$divisor'" >&2
    exit 1
fi

# Two queues together would disturb each other. The programs inherit the lock, so it stays closed
# until the last one ends, even if this script is killed.
exec 9> /tmp/nms-grid.lock
if ! flock -n 9; then
    echo "another queue is running" >&2
    exit 1
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
series="$root/build-nms-grid"
results="$root/results"
if [[ "$divisor" != 1 ]]; then
    series="$root/build-nms-grid-trial"
    results="$series/results"
    rm -rf "$series"
fi
mkdir -p "$series" "$results" || exit 1
bash "$root/scripts/build.sh" clang vec || exit 1
bash "$root/scripts/build.sh" clang novec || exit 1

failed=() # names of the series that failed

# Print a batch divided by DIVISOR, at least 1.
# Arguments: the batch.
scaled() {
    echo $(( $1 / divisor > 0 ? $1 / divisor : 1 ))
}

# Measure a series, unless it is already complete, and add it to the CSV file of its experiment,
# unless its rows are already there.
# Arguments: name of the series, which starts with the experiment and "_"; repetitions; program,
# as build/name; options of the program.
# Outputs: NAME.csv and NAME.log in the folder of the series. A failure goes in the list failed.
measure() {
    local name="$1" reps="$2" program="$root/build-${3%/*}/bench/${3#*/}"
    local csv="$results/${1%%_*}.csv" part="$series/$1.part"
    shift 3
    if [[ "$divisor" != 1 ]]; then reps=1; fi

    if [[ -e "$series/$name.csv" ]]; then
        echo "$name: already complete"
    else
        echo "$(date '+%F %T') $name"
        # An interrupted series leaves some rows here, never in the file of the experiment.
        rm -f "$part"
        if ! { "$program" "$@" --reps "$reps" --csv "$part" 2>&1 | tee "$series/$name.log" &&
            mv "$part" "$series/$name.csv"; }; then
            failed+=("$name")
            return
        fi
    fi

    # The first row has its timestamp: it is in the file only if this series was already added.
    touch "$csv"
    if grep -qxF -- "$(sed -n 2p "$series/$name.csv")" "$csv"; then return; fi
    # All the rows together: mv replaces the file only when the new one is complete. The line with
    # the names of the columns is taken only once.
    if ! { awk 'NR == 1 || FNR > 1' "$csv" "$series/$name.csv" > "$part" &&
        mv "$part" "$csv"; }; then
        failed+=("$name")
    fi
}

measure X10_sync 30 clang-vec/sync_cost --batch "$(scaled 100)"

# Here and below: boxes in a scene and scenes in a measured run.
for size in 1000:15000 10000:320 100000:4; do
    measure "X13_${size%:*}" 10 clang-vec/nms_matrix \
        --boxes "${size%:*}" --batch "$(scaled "${size#*:}")"
done

measure X8_schedules 10 clang-vec/nms_strategies --exp X8 --passes "$(scaled 136)"
measure X7_strategies 10 clang-vec/nms_strategies \
    --exp X7 --passes "$(scaled 136)" --max-threads 8

# Group of versions, boxes, scenes and largest number of threads.
for run in inner:100000:45:32 inner:1000:140000:8 inner:100:2500000:8 blocks:100000:45:32 \
    blocks:10000:3700:32 matrix:10000:3700:8 soft:10000:30:8; do
    IFS=: read -r group boxes batch threads <<< "$run"
    measure "X5_${group}_$boxes" 10 clang-vec/nms_speedup --group "$group" --boxes "$boxes" \
        --batch "$(scaled "$batch")" --max-threads "$threads"
done
for run in optimistic:3700 grid:3700 matrix_nms:30; do
    measure "X5_${run%:*}" 10 clang-vec/nms_relaxed \
        --group "${run%:*}" --batch "$(scaled "${run#*:}")"
done

measure X14_quality 10 clang-vec/nms_quality

# X11 must last at most one hour. A trial with 100 scenes gives the time of one round, and a series
# has 12 rounds: 2 of warm-up and 10 measured.
trial="$series/X11_trial.part"
rm -f "$trial"
if [[ -e "$series/X11_locks.csv" ]]; then
    measure X11_locks 10 clang-vec/nms_locks # already complete: the options are not used
elif "$root/build-clang-vec/bench/nms_locks" --batch 100 --reps 1 --csv "$trial"; then
    # Sum of the column wall_s, whose position is in the first line.
    batch="$(awk -F, '
        NR == 1 { for (i = 1; i <= NF; i++) if ($i == "wall_s") column = i; next }
        { sum += $column }
        END { batch = int(100 * 3600 / (12 * sum)); print batch < 5000 ? batch : 5000 }
    ' "$trial")"
    measure X11_locks 10 clang-vec/nms_locks --batch "$(scaled "$batch")"
else
    failed+=(X11_locks)
fi

for size in 1000:70000 10000:1000 100000:10; do
    measure "X12_seq_${size%:*}" 10 clang-novec/nms_bench \
        --boxes "${size%:*}" --batch "$(scaled "${size#*:}")"
done
measure X12_blocks_10000 10 clang-novec/nms_speedup \
    --group blocks --boxes 10000 --batch "$(scaled 1000)" --max-threads 4

# X6: for each threshold, in hundredths, about 12 s of the sequential version. With a higher
# threshold more boxes are kept, so fewer scenes are enough. X5 has the threshold 50.
measure X5_inner_10000 10 clang-vec/nms_speedup \
    --group inner --boxes 10000 --batch "$(scaled 3700)" --max-threads 4
for run in 30:3700 70:1750; do
    measure "X6_inner_${run%:*}" 10 clang-vec/nms_speedup --group inner --boxes 10000 \
        --batch "$(scaled "${run#*:}")" --max-threads 4 --threshold "${run%:*}"
done

# X15: up to the logical processors. With images, the batch is that of each thread.
measure X15_images 10 clang-vec/nms_weak \
    --group images --boxes 2000 --batch "$(scaled 50000)" --max-threads 8
measure X15_scene 10 clang-vec/nms_weak \
    --group scene --boxes 10000 --batch "$(scaled 5120)" --max-threads 8

# X14, X27 and X28 on real boxes, which get_real_data.py and make_real_boxes.py prepare. X27 also
# has synthetic images with as many boxes as those of COCO, so that only the kind of boxes changes.
# The programs read copies on the Linux disk: reading from /mnt/c takes longer.
boxes="$(mktemp -d)" || exit 1
trap 'rm -rf "$boxes"' EXIT
"$root/build-clang-vec/bench/make_scenes" --boxes 350 --images 100 --out "$boxes/synthetic_350" ||
    exit 1
measure X27_synthetic_350 10 clang-vec/nms_strategies \
    --exp X27 --data "$boxes/synthetic_350" --passes "$(scaled 5000)"
# Name of the images and passes in a measured run.
for run in coco_frcnn:4400 voc_frcnn:3000 voc_yolo:5500; do
    IFS=: read -r name passes <<< "$run"
    if ! cp "$root/data/raw/${name}_boxes.csv" "$root/data/raw/${name}_objects.csv" "$boxes"; then
        failed+=("$name")
        continue
    fi
    measure "X14_$name" 10 clang-vec/nms_quality --data "$boxes/$name"
    measure "X27_$name" 10 clang-vec/nms_strategies \
        --exp X27 --data "$boxes/$name" --passes "$(scaled "$passes")"
    measure "X28_$name" 10 clang-vec/nms_strategies \
        --exp X28 --data "$boxes/$name" --passes "$(scaled "$passes")"
done

if [[ ${#failed[@]} -gt 0 ]]; then
    echo "failed: ${failed[*]}" >&2
    exit 1
fi
echo "all the series are complete"
