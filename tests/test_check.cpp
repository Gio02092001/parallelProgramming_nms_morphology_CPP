#include "check.hpp"

/// Checks that CHECK counts only the false conditions.
/// @return 0 if CHECK works, 1 otherwise
int main() {
    // A true condition is not counted.
    CHECK(true);
    if (check_failures != 0 || check_status() != 0) return 1;

    // A false condition is counted once and the exit status becomes 1.
    CHECK(1 + 1 == 3);
    if (check_failures != 1 || check_status() != 1) return 1;

    // The exit status is not the count: the shell would read 256 as 0.
    check_failures = 256;
    if (check_status() != 1) return 1;

    // The failures above are intentional, so they are cleared.
    check_failures = 0;
    return check_status();
}
