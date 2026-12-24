#!/usr/bin/env python3
"""Print and plot the memory bandwidth measured by bench/stream (experiment X1).

Usage: python3 scripts/plot_stream.py CSV OUTPUT_FOLDER [--theoretical GB_PER_S]

The CSV file has one row for each run, with the time of one kernel (copy, scale,
add or triad) with one number of threads. The script puts together the runs of the
same kernel and number of threads, turns their median time into a bandwidth, prints
the table and writes the plot stream_bandwidth.pdf in the output folder.
GB means 10^9 bytes.
"""
import matplotlib.ticker

import plot_common

# For each kernel: the bytes that it reads and writes for one element, as in
# bench/stream_kernels.hpp, then the color and the marker of its line.
KERNELS = {
    "copy": (16, "#257de0", "o"),
    "scale": (16, "#f47230", "s"),
    "add": (24, "#00b894", "^"),
    "triad": (24, "#f2a600", "D"),
}


def compute_bandwidth(data):
    """Compute the bandwidth of each kernel with each number of threads.

    Args:
        data (pd.DataFrame): the runs, as returned by plot_common.read_runs.

    Returns:
        pd.DataFrame: one row for each pair (kernel, number of threads). The columns
            are the values of plot_common.summarize, plus:
            gb_s: bandwidth from the median time, in GB/s.
            gb_s_low, gb_s_high: ends of its 95% interval, in GB/s.

    Raises:
        SystemExit: if some variant has too few runs for the interval.
    """
    table = plot_common.summarize_runs(data)

    # Bandwidth = bytes moved / time. All the runs have the same number of elements.
    elements = int(data["n_or_size"].iloc[0])
    bytes_per_element = table.index.get_level_values("variant").map(lambda name: KERNELS[name][0])
    gigabytes = bytes_per_element * elements / 1e9
    table["gb_s"] = gigabytes / table["median_s"]
    # The ends are swapped, because the longest time gives the lowest bandwidth.
    table["gb_s_low"] = gigabytes / table["high_s"]
    table["gb_s_high"] = gigabytes / table["low_s"]
    return table


def plot_bandwidth(table, theoretical):
    """Plot the bandwidth against the number of threads, one line per kernel.

    The bars on the points are the 95% intervals. The labels are in Italian, as in the report.

    Args:
        table (pd.DataFrame): the bandwidths, as returned by compute_bandwidth.
        theoretical (float or None): theoretical bandwidth in GB/s, drawn as a dashed
            line. With None there is no line.

    Returns:
        matplotlib.figure.Figure: the plot.
    """
    figure, axes = plot_common.new_plot()
    for name, (_, color, marker) in KERNELS.items():
        rows = table.loc[name]
        axes.errorbar(rows.index, rows["gb_s"], yerr=plot_common.error_lengths(rows, "gb_s"),
                      color=color, marker=marker, markersize=4, linewidth=1.2, capsize=2,
                      elinewidth=0.7, label=name)
    if theoretical:
        axes.axhline(theoretical, color="#666666", linewidth=0.8, linestyle="--",
                     label="$B_T$ teorica")

    # The vertical axis starts from 0, so that the heights can be compared.
    axes.set_xlabel("thread")
    axes.set_ylabel("banda (GB/s)")
    axes.set_xticks(sorted(table.index.get_level_values("p_actual").unique()))
    axes.set_ylim(bottom=0)
    axes.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    axes.legend(fontsize=7, ncol=3, frameon=False, loc="lower center")
    return figure


def main():
    """Read the options and the CSV file, print the table and write the plot.

    Raises:
        SystemExit: for wrong options or for a CSV file that cannot be summarized.
    """
    parser = plot_common.make_parser(__doc__.splitlines()[0])
    parser.add_argument("--theoretical", type=float, help="theoretical bandwidth in GB/s")
    args = parser.parse_args()

    table = compute_bandwidth(plot_common.read_runs(args.csv, "X1", "n_or_size"))
    # Print the kernels in the order of KERNELS, not in alphabetical order.
    print(table.loc[list(KERNELS), ["runs", "gb_s", "gb_s_low", "gb_s_high", "cv"]].round(3))
    plot_common.save_plot(plot_bandwidth(table, args.theoretical), args.output,
                          "stream_bandwidth.pdf")


if __name__ == "__main__":
    main()
