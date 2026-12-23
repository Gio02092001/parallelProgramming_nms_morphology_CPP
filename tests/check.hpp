#pragma once

#include <iostream>

// Number of failed checks. It is not atomic: use CHECK only outside parallel regions.
inline int check_failures = 0;

/// Checks a condition. If it is false, prints file, line and condition and increments
/// check_failures. The test continues, so one run shows all failures.
/// @param condition expression that must be true
#define CHECK(condition)                                                   \
    do {                                                                   \
        if (!(condition)) {                                                \
            ++check_failures;                                              \
            std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: " \
                      << #condition << "\n";                               \
        }                                                                  \
    } while (false)

/// Gives the exit status for main, read by ctest.
/// @return 0 if all checks passed, 1 if at least one failed
inline int check_status() { return check_failures == 0 ? 0 : 1; }
