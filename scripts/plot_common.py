"""Functions shared by the plot scripts: reading of the CSV files, statistics and style."""
import argparse
import math
from pathlib import Path

import matplotlib

# Draw to a file, without a window. It must come before the import of pyplot.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def make_parser(description):
    """Create the reader of the command line, with the two arguments that every script has.

    Args:
        description (str): what the script does, shown by --help.

    Returns:
        argparse.ArgumentParser: the reader, to which a script can add its own options.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("csv", type=Path, help="CSV file written by the benchmark")
    parser.add_argument("output", type=Path, help="folder of the plot, created if missing")
    return parser


def read_runs(path, experiment, size_column):
    """Read a CSV file and check that its runs can be compared.

    Args:
        path (Path): CSV file written by a benchmark.
        experiment (str): expected value of the column exp, e.g. "X1".
        size_column (str): column with the amount of work of a run, e.g. "n_or_size".

    Returns:
        pd.DataFrame: one row for each run, with the columns of the file.

    Raises:
        SystemExit: if the file is of another experiment, or if it mixes amounts of work,
            builds, compilers or OpenMP settings, because their times would end in the
            same median.
    """
    data = pd.read_csv(path)
    if set(data["exp"]) != {experiment}:
        raise SystemExit(f"{path} is not a file of experiment {experiment}")
    for column in (size_column, "build", "compiler", "wait_policy", "spin"):
        if data[column].nunique() != 1:
            raise SystemExit(f"more than one value of {column} in {path}")
    return data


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
    """Summarize the times of one variant with one number of threads.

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


def summarize_runs(data):
    """Summarize the runs of each variant with each number of threads.

    Args:
        data (pd.DataFrame): the runs, as returned by read_runs.

    Returns:
        pd.DataFrame: one row for each pair (variant, number of threads), with the values
            of summarize as columns.

    Raises:
        SystemExit: if some variant has too few runs for the interval.
    """
    return data.groupby(["variant", "p_actual"])["wall_s"].apply(summarize).unstack()


def time_per_operation(data, unit):
    """Compute the time of one operation, for the benchmarks that repeat it many times.

    Args:
        data (pd.DataFrame): the runs, as returned by read_runs; the column batch has the
            number of operations in a run.
        unit (float): length in seconds of the unit of the result, e.g. 1e-6 for microseconds.

    Returns:
        pd.DataFrame: the table of summarize_runs, plus:
            time: median time of one operation.
            time_low, time_high: ends of its 95% interval.

    Raises:
        SystemExit: if some variant has too few runs for the interval.
    """
    table = summarize_runs(data)
    scale = int(data["batch"].iloc[0]) * unit
    table["time"] = table["median_s"] / scale
    table["time_low"] = table["low_s"] / scale
    table["time_high"] = table["high_s"] / scale
    return table


def error_lengths(rows, name):
    """Compute the lengths of the error bars, which matplotlib wants instead of the ends.

    Args:
        rows (pd.DataFrame): rows with the columns name, name_low and name_high.
        name (str): column of the plotted value, e.g. "time".

    Returns:
        list: two pd.Series, the lengths below and above the value.
    """
    return [rows[name] - rows[f"{name}_low"], rows[f"{name}_high"] - rows[name]]


def new_plot():
    """Create an empty plot with the style of the report.

    Returns:
        tuple: the matplotlib figure and its axes.
    """
    # Type 42 embeds the fonts as TrueType. The width fits one column of the report.
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.linewidth": 0.6})
    figure, axes = plt.subplots(figsize=(3.3, 2.6))
    # Light grid behind the data, no frame at the top and on the right.
    axes.grid(axis="y", color="#dddddd", linewidth=0.4)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)
    return figure, axes


def legend_above(axes):
    """Put the legend above the plot, on one row, where no line crosses its text.

    Args:
        axes (matplotlib.axes.Axes): axes with the labels of the variants.
    """
    axes.legend(fontsize=7, ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))


def save_plot(figure, folder, name):
    """Write the plot.

    Args:
        figure (matplotlib.figure.Figure): the plot.
        folder (Path): folder of the file, created if missing.
        name (str): name of the file, e.g. "barrier_cost.pdf".
    """
    folder.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(folder / name)
