#!/usr/bin/env python3
"""Print and plot the memory bandwidth measured by bench/stream (experiment X1).

Usage: python3 scripts/plot_stream.py CSV OUTPUT_FOLDER [--theoretical GB_PER_S]

The CSV file has one row for each run, with the time of one kernel (copy, scale,
add or triad) with one number of threads. The script puts together the runs of the
same kernel and number of threads, turns their median time into a bandwidth, prints
the table and writes the plot stream_bandwidth.pdf in the output folder.
GB means 10^9 bytes.
"""
import argparse
import math
from pathlib import Path

import matplotlib
import matplotlib.ticker

# Draw to a file, without a window. It must come before the import of pyplot.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# For each kernel: the bytes that it reads and writes for one element, as in
# bench/stream_kernels.hpp, then the color and the marker of its line.
KERNELS = {
    "copy": (16, "#257de0", "o"),
    "scale": (16, "#f47230", "s"),
    "add": (24, "#00b894", "^"),
    "triad": (24, "#f2a600", "D"),
}


def median_ci_rank(n):
    """Return the position r of the ends of the 95% interval of the median.

    With n sorted times, the interval goes from the r-th smallest to the r-th
    largest. Same rule as in src/common/stats.hpp.

    Args:
        n (int): number of times.

    Returns:
        int: the position r, counted from 1, or 0 if n is too small for a 95% interval.
    """
    # Each time is below the true median with probability 1/2, like a coin toss.
    # The interval misses the median only if fewer than r times fall on one side:
    # tail counts these cases, out of 2^n, for one side.
    tail, r = 0, 0
    while r < n // 2:
        tail += math.comb(n, r)
        # Stop when a narrower interval would cover the median less than 95% of the time.
        if 1 - 2 * tail / 2**n < 0.95:
            break
        r += 1
    return r


def summarize(times):
    """Summarize the times of one kernel with one number of threads.

    Args:
        times (pd.Series): time of each run, in seconds.

    Returns:
        pd.Series: five values with these names:
            runs: number of runs.
            median_s: median time, in seconds.
            low_s, high_s: ends of the 95% interval of the median, in seconds.
            cv: standard deviation divided by the mean, which tells how much the runs differ.

    Raises:
        SystemExit: if the runs are too few for the interval.
    """
    values = sorted(times)
    r = median_ci_rank(len(values))
    if r == 0:
        raise SystemExit("at least 6 repetitions are needed for the interval")
    # values[r - 1] is the r-th smallest time, values[-r] the r-th largest.
    return pd.Series({"runs": len(values), "median_s": times.median(), "low_s": values[r - 1],
                      "high_s": values[-r], "cv": times.std() / times.mean()})


def read_runs(path):
    """Read the CSV file and check that its runs can be compared.

    Args:
        path (Path): CSV file written by bench/stream.

    Returns:
        pd.DataFrame: one row for each run, with the columns of the file.

    Raises:
        SystemExit: if the file mixes array sizes, builds or compilers, because
            their times would end in the same median.
    """
    data = pd.read_csv(path)
    for column in ("n_or_size", "build", "compiler"):
        if data[column].nunique() != 1:
            raise SystemExit(f"more than one value of {column} in {path}")
    return data


def compute_bandwidth(data):
    """Compute the bandwidth of each kernel with each number of threads.

    Args:
        data (pd.DataFrame): the runs, as returned by read_runs.

    Returns:
        pd.DataFrame: one row for each pair (kernel, number of threads). The columns
            are the values of summarize, plus:
            gb_s: bandwidth from the median time, in GB/s.
            gb_s_low, gb_s_high: ends of its 95% interval, in GB/s.
    """
    table = data.groupby(["variant", "p_actual"])["wall_s"].apply(summarize).unstack()

    # Bandwidth = bytes moved / time. All the runs have the same number of elements.
    elements = int(data["n_or_size"].iloc[0])
    bytes_per_element = table.index.get_level_values("variant").map(lambda name: KERNELS[name][0])
    gigabytes = bytes_per_element * elements / 1e9
    table["gb_s"] = gigabytes / table["median_s"]
    # The ends are swapped, because the longest time gives the lowest bandwidth.
    table["gb_s_low"] = gigabytes / table["high_s"]
    table["gb_s_high"] = gigabytes / table["low_s"]
    return table


def plot_bandwidth(table, theoretical, path):
    """Write the plot of the bandwidth against the number of threads, one line per kernel.

    The bars on the points are the 95% intervals. The labels are in Italian, as in the report.

    Args:
        table (pd.DataFrame): the bandwidths, as returned by compute_bandwidth.
        theoretical (float or None): theoretical bandwidth in GB/s, drawn as a dashed
            line. With None there is no line.
        path (Path): PDF file to write. Its folder must exist.
    """
    # Type 42 embeds the fonts as TrueType. The width fits one column of the report.
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.linewidth": 0.6})
    figure, axes = plt.subplots(figsize=(3.3, 2.6))

    for name, (_, color, marker) in KERNELS.items():
        rows = table.loc[name]
        # errorbar wants the distances from the point, not the ends of the interval.
        errors = [rows["gb_s"] - rows["gb_s_low"], rows["gb_s_high"] - rows["gb_s"]]
        axes.errorbar(rows.index, rows["gb_s"], yerr=errors, color=color, marker=marker,
                      markersize=4, linewidth=1.2, capsize=2, elinewidth=0.7, label=name)
    if theoretical:
        axes.axhline(theoretical, color="#666666", linewidth=0.8, linestyle="--",
                     label="$B_T$ teorica")

    # The vertical axis starts from 0, so that the heights can be compared.
    axes.set_xlabel("thread")
    axes.set_ylabel("banda (GB/s)")
    axes.set_xticks(sorted(table.index.get_level_values("p_actual").unique()))
    axes.set_ylim(bottom=0)
    axes.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))

    # Light grid behind the lines, no frame at the top and on the right.
    axes.grid(axis="y", color="#dddddd", linewidth=0.4)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(fontsize=7, ncol=3, frameon=False, loc="lower center")

    figure.tight_layout()
    figure.savefig(path)


def main():
    """Read the options and the CSV file, print the table and write the plot."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", type=Path, help="CSV file written by bench/stream")
    parser.add_argument("output", type=Path, help="folder of the plot, created if missing")
    parser.add_argument("--theoretical", type=float, help="theoretical bandwidth in GB/s")
    args = parser.parse_args()

    table = compute_bandwidth(read_runs(args.csv))
    # Print the kernels in the order of KERNELS, not in alphabetical order.
    print(table.loc[list(KERNELS), ["runs", "gb_s", "gb_s_low", "gb_s_high", "cv"]].round(3))

    args.output.mkdir(parents=True, exist_ok=True)
    plot_bandwidth(table, args.theoretical, args.output / "stream_bandwidth.pdf")


if __name__ == "__main__":
    main()
