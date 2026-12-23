#include <cmath>
#include <vector>

#include "check.hpp"
#include "common/stats.hpp"

/// Compares two numbers.
/// @param a first number
/// @param b second number
/// @return true if they differ only by rounding
bool is_close(const double a, const double b) {
    return std::abs(a - b) < 1e-12;
}

/// Checks the statistics on values with known results.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    // Ranks computed with exact integer arithmetic. For n = 10 the coverage is
    // 1 - 2 * (1 + 10) / 1024 = 0.979 with r = 2 and 0.891 with r = 3.
    CHECK(median_ci_rank(1) == 0);
    CHECK(median_ci_rank(5) == 0);
    CHECK(median_ci_rank(6) == 1);
    CHECK(median_ci_rank(8) == 1);
    CHECK(median_ci_rank(9) == 2);
    CHECK(median_ci_rank(10) == 2);
    CHECK(median_ci_rank(20) == 6);
    CHECK(median_ci_rank(100) == 40);
    CHECK(median_ci_rank(2000) == 956);

    // Sorted: 1 2 3 3 4 6 8 10 11 12. The sum is 60 and the squared distances
    // from the mean add up to 144, so stddev is sqrt(144 / 9) = 4.
    const Stats even = summarize({8, 3, 12, 1, 6, 11, 3, 2, 10, 4});
    CHECK(even.median == 5.0);
    CHECK(even.ci_low == 2.0);
    CHECK(even.ci_high == 11.0);
    CHECK(is_close(even.mean, 6.0));
    CHECK(is_close(even.stddev, 4.0));
    CHECK(even.min == 1.0);
    CHECK(even.max == 12.0);
    CHECK(is_close(even.cv, 4.0 / 6.0));

    // Odd count: the median is the middle value. Three values are too few for
    // the interval.
    const Stats odd = summarize({9, 1, 2});
    CHECK(odd.median == 2.0);
    CHECK(is_close(odd.mean, 4.0));
    CHECK(is_close(odd.stddev, std::sqrt(19.0)));
    CHECK(std::isnan(odd.ci_low));
    CHECK(std::isnan(odd.ci_high));

    // One value has no spread to estimate.
    const Stats one = summarize({7});
    CHECK(one.median == 7.0);
    CHECK(one.mean == 7.0);
    CHECK(one.min == 7.0);
    CHECK(one.max == 7.0);
    CHECK(std::isnan(one.stddev));
    CHECK(std::isnan(one.cv));

    // Two values are enough for stddev: sqrt((1 + 1) / 1).
    const Stats two = summarize({3, 1});
    CHECK(is_close(two.stddev, std::sqrt(2.0)));

    // Equal values have no spread.
    const Stats equal = summarize({2, 2, 2, 2, 2, 2});
    CHECK(equal.ci_low == 2.0);
    CHECK(equal.ci_high == 2.0);
    CHECK(equal.stddev == 0.0);

    return check_status();
}
