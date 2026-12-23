#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

// Summary of the repeated measurements of one configuration.
struct Stats {
    double median;
    double ci_low;  // 95% confidence interval of the median
    double ci_high;
    double mean;
    double stddev; // sample standard deviation, with n - 1
    double min;
    double max;
    double cv; // coefficient of variation: stddev / mean
};

/// Finds the position r of the ends of the 95% confidence interval of the median: the interval
/// goes from the r-th smallest to the r-th largest value.
/// @param n number of values
/// @return the largest r, counted from 1, for which the interval contains the median with
///         probability at least 95%, or 0 if n is less than 6, because no interval is wide enough
inline int median_ci_rank(const int n) {
    // Each value is below the median with probability 1/2, so the number of
    // values below it is binomial. The interval misses the median if fewer than
    // r values are on one side: tail is the probability for that side.
    double tail = 0.0;
    int r = 0;
    while (r < n / 2) {
        // Logarithms, because 2^-n is too small for a double when n is large.
        const double log_binomial =
            std::lgamma(n + 1.0) - std::lgamma(r + 1.0) - std::lgamma(n - r + 1.0);
        tail += std::exp(log_binomial - n * std::log(2.0));
        if (1.0 - 2.0 * tail < 0.95) break;
        r++;
    }
    return r;
}

/// Computes the statistics of the repetitions of one configuration.
/// @param values the measurements, at least one, in any order
/// @return the statistics, in the unit of the values (cv has no unit). One that needs more values
///         is NaN: the interval needs 6, stddev and cv need 2
inline Stats summarize(std::vector<double> values) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const int n = static_cast<int>(values.size());
    std::sort(values.begin(), values.end());

    Stats stats;
    stats.min = values[0];
    stats.max = values[n - 1];
    // The two indices are the same element when n is odd.
    stats.median = (values[(n - 1) / 2] + values[n / 2]) / 2.0;

    const int r = median_ci_rank(n);
    stats.ci_low = r > 0 ? values[r - 1] : nan;
    stats.ci_high = r > 0 ? values[n - r] : nan;

    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        sum += values[i];
    }
    stats.mean = sum / n;

    double squares = 0.0;
    for (int i = 0; i < n; i++) {
        squares += (values[i] - stats.mean) * (values[i] - stats.mean);
    }
    stats.stddev = n > 1 ? std::sqrt(squares / (n - 1)) : nan;
    stats.cv = stats.stddev / stats.mean;
    return stats;
}
