#!/usr/bin/env python3
"""Print and plot the time of NMS on blocks measured by bench/nms_blocks (experiment X9).

Usage: python3 scripts/plot_nms_blocks.py CSV OUTPUT_FOLDER

The CSV file has one row for each run: the sequential version, and the block version with
several block sizes and numbers of threads. The script divides the median time by the number
of scenes in a run, prints the table with the two speedups and writes the plot
nms_blocks.pdf in the output folder.
"""
import matplotlib.ticker

import plot_common

# For each number of threads: color and marker of its line. The machine has 8 logical
# processors: blue lines, darker with more threads, up to 8, orange lines above 8.
THREADS = {
    1: ("#84b9f3", "o"),
    2: ("#338ced", "s"),
    4: ("#1b64be", "^"),
    8: ("#0e3d7e", "D"),
    16: ("#f47230", "v"),
    32: ("#a8400c", "P"),
}


def summarize_versions(data):
    """Compute the times and the speedups of every version.

    Args:
        data (pd.DataFrame): the runs, as returned by plot_common.read_runs.

    Returns:
        tuple: two values:
            pd.Series: the sequential version, with the values of plot_common.summarize and
                time, time_low, time_high: median time of one scene and ends of its 95%
                interval, in milliseconds.
            pd.DataFrame: one row for each pair (number of threads, block size), with the
                same values, plus:
                speedup: sequential time over this time.
                speedup_low, speedup_high: from the least favourable to the most favourable
                    ends of the intervals of the two times.
                relative: time with one thread and the same block over this time.
                serial_ms: median time of the part done by one thread inside the blocks.

    Raises:
        SystemExit: if some version has too few runs for the interval.
    """
    to_ms = 1e3 / int(data["batch"].iloc[0])
    is_block = data["variant"] == "greedy_blocks_omp_soa"

    sequential = plot_common.summarize(data[~is_block]["wall_s"])
    groups = data[is_block].astype({"block": int}).groupby(["p_actual", "block"])
    table = groups["wall_s"].apply(plot_common.summarize).unstack()
    for times in (sequential, table):
        times["time"] = times["median_s"] * to_ms
        times["time_low"] = times["low_s"] * to_ms
        times["time_high"] = times["high_s"] * to_ms

    table["speedup"] = sequential["time"] / table["time"]
    table["speedup_low"] = sequential["time_low"] / table["time_high"]
    table["speedup_high"] = sequential["time_high"] / table["time_low"]
    table["relative"] = table.loc[1]["time"] / table["time"]
    table["serial_ms"] = groups["t_serial_s"].median() * to_ms
    return sequential, table


def plot_times(sequential, table):
    """Plot the time of one scene against the block size, one line per number of threads.

    The bars on the points are the 95% intervals. The labels are in Italian, as in the report.

    Args:
        sequential (pd.Series): the sequential version, from summarize_versions.
        table (pd.DataFrame): the block versions, from summarize_versions.

    Returns:
        matplotlib.figure.Figure: the plot.
    """
    figure, axes = plot_common.new_plot()
    axes.axhline(sequential["time"], color="#666666", linewidth=0.8, linestyle="--",
                 label="sequenziale")
    for threads, (color, marker) in THREADS.items():
        # A run with --max-threads has fewer lines.
        if threads not in table.index.get_level_values("p_actual"):
            continue
        rows = table.loc[threads]
        axes.errorbar(rows.index, rows["time"], yerr=plot_common.error_lengths(rows, "time"),
                      color=color, marker=marker, markersize=4, linewidth=1.2, capsize=2,
                      elinewidth=0.7, label=f"{threads} thread")

    # Logarithmic axes: each block is 4 times the previous one, and the times with more
    # threads than processors and small blocks are much longer than the others.
    axes.set_xscale("log", base=2)
    axes.set_yscale("log")
    axes.set_xticks(sorted(table.index.get_level_values("block").unique()))
    axes.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes.yaxis.set_major_locator(matplotlib.ticker.FixedLocator((100, 150, 200, 300, 500, 800)))
    axes.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes.set_ylim(100, 900)
    axes.set_xlabel("box per blocco")
    axes.set_ylabel("tempo di una scena (ms)")
    # A white background, or the grid would cross the text.
    axes.legend(fontsize=7, facecolor="white", edgecolor="none", framealpha=1, loc="upper right")
    return figure


def main():
    """Read the options and the CSV file, print the table and write the plot.

    Raises:
        SystemExit: for wrong options or for a CSV file that cannot be summarized.
    """
    args = plot_common.make_parser(__doc__.splitlines()[0]).parse_args()
    data = plot_common.read_runs(args.csv, "X9", "batch")
    sequential, table = summarize_versions(data)
    print("milliseconds for one scene")
    print("sequential:", sequential[["runs", "time", "time_low", "time_high", "cv"]]
          .astype(float).round(3).to_dict())
    print(table[["runs", "time", "time_low", "time_high", "cv", "speedup", "speedup_low",
                 "speedup_high", "relative", "serial_ms"]].astype(float).round(3).to_string())
    plot_common.save_plot(plot_times(sequential, table), args.output, "nms_blocks.pdf")


if __name__ == "__main__":
    main()
