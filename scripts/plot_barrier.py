#!/usr/bin/env python3
"""Print and plot the cost of a parallel loop measured by bench/barrier (experiment X2).

Usage: python3 scripts/plot_barrier.py CSV OUTPUT_FOLDER

The CSV file has one row for each run, with the time of many almost empty loops. The
script divides the median time by the number of loops, prints the time of one loop in
microseconds and writes the plot barrier_cost.pdf in the output folder.
"""
import matplotlib.ticker

import plot_common

# For each variant of bench/barrier.cpp: label, color and marker of its line.
VARIANTS = {
    "region": ("una regione per ciclo", "#f47230", "s"),
    "loop": ("una sola regione", "#257de0", "o"),
}


def plot_cost(table):
    """Plot the time of one loop against the number of threads, one line per variant.

    The bars on the points are the 95% intervals. The labels are in Italian, as in the report.

    Args:
        table (pd.DataFrame): the times in microseconds, as returned by
            plot_common.time_per_operation.

    Returns:
        matplotlib.figure.Figure: the plot.
    """
    figure, axes = plot_common.new_plot()
    for name, (label, color, marker) in VARIANTS.items():
        rows = table.loc[name]
        axes.errorbar(rows.index, rows["time"], yerr=plot_common.error_lengths(rows, "time"),
                      color=color, marker=marker, markersize=4, linewidth=1.2, capsize=2,
                      elinewidth=0.7, label=label)

    # Logarithmic axes: the threads double at each step, and the times with more threads
    # than processors are much longer than the others.
    axes.set_xscale("log", base=2)
    axes.set_yscale("log")
    axes.set_xticks(sorted(table.index.get_level_values("p_actual").unique()))
    # Marks at 1, 2 and 5 times each power of 10, written as plain numbers.
    axes.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
    axes.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}".replace(".", ",")))
    axes.set_xlabel("thread")
    axes.set_ylabel("tempo di un ciclo (µs)")
    plot_common.legend_above(axes)
    return figure


def main():
    """Read the options and the CSV file, print the table and write the plot.

    Raises:
        SystemExit: for wrong options or for a CSV file that cannot be summarized.
    """
    args = plot_common.make_parser(__doc__.splitlines()[0]).parse_args()
    table = plot_common.time_per_operation(plot_common.read_runs(args.csv, "X2", "batch"), 1e-6)
    print("microseconds for one loop")
    print(table.loc[list(VARIANTS), ["runs", "time", "time_low", "time_high", "cv"]].round(3))
    plot_common.save_plot(plot_cost(table), args.output, "barrier_cost.pdf")


if __name__ == "__main__":
    main()
