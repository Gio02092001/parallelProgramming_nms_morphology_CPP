#!/usr/bin/env python3
"""Print and plot the cost of false sharing measured by bench/false_sharing (experiment X25).

Usage: python3 scripts/plot_false_sharing.py CSV OUTPUT_FOLDER

The CSV file has one row for each run, with the time that the threads need to increment
their counters many times. The script divides the median time by the number of increments
of a thread, prints the time of one increment in nanoseconds and writes the plot
false_sharing.pdf in the output folder.
"""
import plot_common

# For each variant of bench/false_sharing.cpp: label and color of its bars.
VARIANTS = {
    "adjacent": ("contatori adiacenti", "#f47230"),
    "padded": ("contatori con padding", "#257de0"),
}

# Width of a bar. The groups are 1 apart, so two bars leave a space between groups.
BAR_WIDTH = 0.38


def plot_times(table):
    """Plot the time of one increment, with one group of bars for each number of threads.

    The lines on the bars are the 95% intervals. The labels are in Italian, as in the report.

    Args:
        table (pd.DataFrame): the times in nanoseconds, as returned by
            plot_common.time_per_operation.

    Returns:
        matplotlib.figure.Figure: the plot.
    """
    figure, axes = plot_common.new_plot()
    threads = sorted(table.index.get_level_values("p_actual").unique())
    for i, (name, (label, color)) in enumerate(VARIANTS.items()):
        rows = table.loc[name]
        # The first variant is on the left of the center of the group, the second on the right.
        positions = [group + (i - 0.5) * (BAR_WIDTH + 0.02) for group in range(len(threads))]
        axes.bar(positions, rows["time"], BAR_WIDTH, color=color, label=label,
                 yerr=plot_common.error_lengths(rows, "time"), capsize=2,
                 error_kw={"elinewidth": 0.7, "ecolor": "#333333", "capthick": 0.7})

    axes.set_xticks(range(len(threads)), threads)
    axes.tick_params(axis="x", length=0)
    axes.set_xlabel("thread")
    axes.set_ylabel("tempo di un incremento (ns)")
    plot_common.legend_above(axes)
    return figure


def main():
    """Read the options and the CSV file, print the table and write the plot.

    Raises:
        SystemExit: for wrong options or for a CSV file that cannot be summarized.
    """
    args = plot_common.make_parser(__doc__.splitlines()[0]).parse_args()
    table = plot_common.time_per_operation(plot_common.read_runs(args.csv, "X25", "batch"), 1e-9)
    print("nanoseconds for one increment")
    print(table.loc[list(VARIANTS), ["runs", "time", "time_low", "time_high", "cv"]].round(3))
    plot_common.save_plot(plot_times(table), args.output, "false_sharing.pdf")


if __name__ == "__main__":
    main()
