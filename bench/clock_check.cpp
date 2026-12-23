// Checks which clock omp_get_wtime reads: the system clock, which can be adjusted
// during a measurement, or the steady one, which never goes back.
// The answer depends on the OpenMP runtime, so on the compiler.
// Usage: clock_check

#include <chrono>
#include <cstdio>
#include <omp.h>

#include "common/build_info.hpp"

// Number of times that the clocks are compared.
constexpr int READS = 1000;

// Tolerance in seconds of the comparison. omp_get_wtime of libomp counts whole
// microseconds, so its value can fall just outside the two reads around it.
constexpr double MARGIN = 2e-6;

/// Reads a clock.
/// @tparam Clock a clock of std::chrono, e.g. std::chrono::steady_clock
/// @return its time in seconds
template <typename Clock>
double seconds() {
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

/// Compares omp_get_wtime with a clock, by reading the clock just before and just after it.
/// @tparam Clock a clock of std::chrono, e.g. std::chrono::steady_clock
/// @return how many times omp_get_wtime falls between the two reads: READS if both read the same
///         clock. Two different clocks count from different moments, so the result is then 0
template <typename Clock>
int count_inside() {
    int inside = 0;
    for (int i = 0; i < READS; i++) {
        const double before = seconds<Clock>();
        const double omp_time = omp_get_wtime();
        const double after = seconds<Clock>();
        if (before - MARGIN <= omp_time && omp_time <= after + MARGIN) inside++;
    }
    return inside;
}

/// Compares omp_get_wtime with both clocks and prints the results.
/// @return always 0
int main() {
    // The first call starts the OpenMP runtime, which takes longer.
    omp_get_wtime();
    std::printf("%s: omp_get_wtime agrees with\n", COMPILER_NAME);
    std::printf("  system_clock %4d times of %d\n",
                count_inside<std::chrono::system_clock>(), READS);
    std::printf("  steady_clock %4d times of %d\n",
                count_inside<std::chrono::steady_clock>(), READS);
    return 0;
}
