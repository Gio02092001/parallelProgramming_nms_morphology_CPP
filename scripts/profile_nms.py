#!/usr/bin/env python3
"""Profile the sequential greedy NMS (experiment X3): where do the time and instructions go?

Usage: python3 scripts/profile_nms.py CSV [--boxes N ...] [--reps R]

It runs bench/nms_bench with two profilers. gperftools stops the program at regular intervals
and counts in which function it is: the samples show the time. Callgrind simulates the program
and counts the instructions, exactly but slowly. The script writes both numbers in the CSV file
for each phase of NMS, and prints their shares. It runs on Linux, with the clang++ vec build.
"""
import argparse
import csv
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROFILER = "/usr/lib/x86_64-linux-gnu/libprofiler.so.0"

# For each layout, the beginning of the names that callgrind gives to the function of NMS and to
# those of its phases. The rest of the name lists the types of the parameters.
SORT = "std::vector<int, std::allocator<int> > order_by<order_by_score(std::vector"
CALLGRIND_NAMES = {
    "aos": {"nms": "greedy_seq_aos(", "sort": SORT + "<Box",
            "copy": "std::vector<Box, std::allocator<Box> > arrange<"},
    "soa": {"nms": "greedy_seq_soa(", "sort": SORT + "<float", "copy": "arrange(Boxes const&"},
}
# The names given by gperftools, which leaves out the types.
GPERFTOOLS_NAMES = {
    "aos": {"nms": "greedy_seq_aos", "sort": "order_by_score", "copy": "std::vector arrange"},
    "soa": {"nms": "greedy_seq_soa", "sort": "order_by_score", "copy": "arrange"},
}
PHASES = ("sort", "copy", "loop", "other")


def run(command, **variables):
    """Run a command and stop the script if it fails.

    Args:
        command (list): the program and its arguments.
        **variables (str): environment variables to add for this command.

    Returns:
        str: what the command printed.

    Raises:
        SystemExit: if the command fails, with what it printed.
    """
    result = subprocess.run([str(part) for part in command], env={**os.environ, **variables},
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            check=False)
    if result.returncode != 0:
        raise SystemExit(f"{command[0]} failed:\n{result.stdout}")
    return result.stdout


def build(folder):
    """Build nms_bench with the options of the measurements, plus -g for the function names.

    Args:
        folder (Path): build folder. google-pprof finds no function names if its path has spaces.

    Returns:
        Path: the program.

    Raises:
        SystemExit: if the build fails.
    """
    run(["cmake", "-S", ROOT, "-B", folder, "-DCMAKE_BUILD_TYPE=Release", "-DPP_VECTORIZE=ON",
         "-DCMAKE_CXX_COMPILER=clang++", "-DCMAKE_CXX_FLAGS=-g"])
    run(["cmake", "--build", folder, "--target", "nms_bench"])
    return folder / "bench" / "nms_bench"


def scenes(boxes, work):
    """Choose how many scenes to run, so that every size does about the same work.

    The number of pairs of boxes to compare grows with the square of the number of boxes.

    Args:
        boxes (int): boxes in a scene.
        work (int): square of the number of boxes, summed over the scenes.

    Returns:
        int: number of scenes, at least 1.
    """
    return max(1, work // boxes**2)


def split_phases(total, sort, copy, loop):
    """Name the parts of a profile and compute what is left.

    Args:
        total (int): samples or instructions of the whole NMS.
        sort (int): those of the sorting by score.
        copy (int): those of the copy of the boxes in the order of the visit.
        loop (int): those of the code of NMS itself: the loops that compute the IoU.

    Returns:
        dict: the number of each phase; "other" is the rest, for example the memory requests.
    """
    return {"sort": sort, "copy": copy, "loop": loop, "other": total - sort - copy - loop}


def count_samples(program, boxes, repetitions):
    """Profile the time with gperftools.

    Args:
        program (Path): nms_bench; the profile is written next to it.
        boxes (int): boxes in a scene.
        repetitions (int): number of measured runs of nms_bench: more runs give more samples.

    Returns:
        dict: for each layout, the samples of each phase.

    Raises:
        SystemExit: if a function is not in the profile.
    """
    profile = program.with_name(f"{boxes}.prof")
    # The kernel of WSL2 has 250 ticks per second: a higher frequency gives no more samples.
    run([program, "--boxes", boxes, "--batch", scenes(boxes, 10**10), "--reps", repetitions],
        LD_PRELOAD=PROFILER, CPUPROFILE=str(profile), CPUPROFILE_FREQUENCY="250")
    samples = {}
    for layout, names in GPERFTOOLS_NAMES.items():
        # With --focus only the samples inside this version of NMS are left.
        text = run(["google-pprof", "--text", f"--focus={names['nms']}", program, profile])
        own, inclusive = {}, {}
        for line in text.splitlines():
            # Samples in the function itself, two shares, samples with the functions it calls,
            # their share, name. A function copied into its caller is marked "(inline)".
            match = re.match(r"\s*(\d+)\s+\S+%\s+\S+%\s+(\d+)\s+\S+%\s+(.+?)(?: \(inline\))?$",
                             line)
            if match:
                own[match[3]] = int(match[1])
                inclusive[match[3]] = int(match[2])
        missing = [name for name in names.values() if name not in inclusive]
        if missing:
            raise SystemExit(f"{boxes} boxes: {missing} not in the gperftools profile")
        samples[layout] = split_phases(inclusive[names["nms"]], inclusive[names["sort"]],
                                       inclusive[names["copy"]], own[names["nms"]])
    return samples


def count_instructions(program, boxes):
    """Count the instructions with callgrind.

    Args:
        program (Path): nms_bench; the profile is written next to it.
        boxes (int): boxes in a scene.

    Returns:
        dict: for each layout, the instructions of each phase.

    Raises:
        SystemExit: if a function is not in the profile.
    """
    profile = program.with_name(f"{boxes}.callgrind")
    # One repetition is enough: the count does not change from one run to the next.
    run(["valgrind", "--tool=callgrind", f"--callgrind-out-file={profile}", program,
         "--boxes", boxes, "--batch", scenes(boxes, 10**8), "--reps", 1])
    rows = {}
    for inclusive in ("yes", "no"):
        text = run(["callgrind_annotate", f"--inclusive={inclusive}", "--threshold=100",
                    "--auto=no", profile])
        # Instructions, share, file, function.
        found = re.findall(r"^\s*([\d,]+) \([^)]*\)\s+(.*?):(?!:)(\S.*)$", text, re.MULTILINE)
        rows[inclusive] = [(int(count.replace(",", "")), name) for count, _, name in found]

    instructions = {}
    for layout, names in CALLGRIND_NAMES.items():
        # A function has one row for each file from which the compiler copied code into it. The
        # row of its own file, the largest one, includes the others and the called functions.
        inclusive = {}
        for key, start in names.items():
            counts = [count for count, name in rows["yes"] if name.startswith(start)]
            if not counts:
                raise SystemExit(f"{boxes} boxes: '{start}' not in the callgrind profile")
            inclusive[key] = max(counts)
        own = sum(count for count, name in rows["no"] if name.startswith(names["nms"]))
        instructions[layout] = split_phases(inclusive["nms"], inclusive["sort"],
                                            inclusive["copy"], own)
    return instructions


def main():
    """Profile every size, write the CSV file and print the shares of the phases.

    Raises:
        SystemExit: if an option is wrong, a command fails or a function is not in a profile.
    """
    parser = argparse.ArgumentParser(description="Profile the sequential greedy NMS.")
    parser.add_argument("csv", type=Path, help="output file, replaced if it exists")
    parser.add_argument("--boxes", type=int, nargs="+", default=[100, 1000, 10000, 100000],
                        help="sizes of the scenes")
    parser.add_argument("--reps", type=int, default=50,
                        help="runs for gperftools, about 1 to 10 seconds each")
    options = parser.parse_args()
    if min(options.boxes) < 1 or options.reps < 1:
        parser.error("--boxes and --reps must be at least 1")

    with tempfile.TemporaryDirectory() as folder, \
            open(options.csv, "w", newline="", encoding="utf-8") as file:
        program = build(Path(folder))
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["boxes", "layout", "phase", "samples", "instructions"])
        print(f"{'boxes':>7} {'layout':6} {'phase':6} {'samples':>8} {'time %':>7} "
              f"{'instructions':>15} {'instr. %':>8}")
        for boxes in options.boxes:
            samples = count_samples(program, boxes, options.reps)
            instructions = count_instructions(program, boxes)
            for layout in samples:
                for phase in PHASES:
                    ticks, count = samples[layout][phase], instructions[layout][phase]
                    writer.writerow([boxes, layout, phase, ticks, count])
                    print(f"{boxes:7} {layout:6} {phase:6} {ticks:8} "
                          f"{100 * ticks / sum(samples[layout].values()):7.1f} {count:15,} "
                          f"{100 * count / sum(instructions[layout].values()):8.1f}")
            file.flush()


if __name__ == "__main__":
    main()
