// Checks if tasks created inside "single nowait" can crash the OpenMP runtime when the number of
// threads changes from one parallel region to the next. The tasks share no data, so the program
// is correct in both modes and a crash comes from the runtime. With libomp 18 the nowait mode
// crashes in some of the runs: run it many times and count the failures.
// Usage: task_nowait nowait|barrier P1 P2
// The regions have P1 and P2 threads in turn, e.g. 4 8, or 8 8 for a constant number.

#include <cstdio>
#include <exception>
#include <omp.h>
#include <stdexcept>
#include <string>

#include "common/cli.hpp"

// Number of parallel regions in one run.
constexpr int REGIONS = 4000;

// Each task creates others until this depth, so a region creates 2^8 - 1 = 255 tasks.
constexpr int DEPTH = 8;

/// Creates a binary tree of tasks that only pass values to each other.
/// @param depth levels of the tree still to create; 0 creates no task
/// @param a a value to copy into the next task
/// @param b another value to copy into the next task
void create_tasks(const int depth, const long a, const long b) {
    if (depth == 0) return;
#pragma omp task default(none) firstprivate(depth, a, b)
    create_tasks(depth - 1, a + 1, b + 1);
    create_tasks(depth - 1, a + 2, b + 2);
#pragma omp taskwait
}

/// Runs all the regions, each with one tree of tasks.
/// @param nowait true to create the tasks inside "single nowait", false to keep its barrier
/// @param first number of threads of the regions 0, 2, 4, ...
/// @param second number of threads of the regions 1, 3, 5, ...
void run_regions(const bool nowait, const int first, const int second) {
    // Not set_threads: it opens a region of its own, which would change the sequence.
    omp_set_dynamic(0);
    for (int r = 0; r < REGIONS; r++) {
        omp_set_num_threads(r % 2 == 0 ? first : second);
        if (nowait) {
#pragma omp parallel default(none)
#pragma omp single nowait
            create_tasks(DEPTH, 0, 0);
        } else {
#pragma omp parallel default(none)
#pragma omp single
            create_tasks(DEPTH, 0, 0);
        }
    }
}

/// Reads the options and runs the regions.
/// @return 0 at the end, 1 for a wrong option. A crash ends the program with a signal instead
int main(int argc, char** argv) {
    try {
        const std::string mode = argc == 4 ? argv[1] : "";
        if (mode != "nowait" && mode != "barrier") {
            throw std::invalid_argument("usage: task_nowait nowait|barrier P1 P2");
        }
        run_regions(mode == "nowait", parse_positive(argv[2]), parse_positive(argv[3]));
        std::printf("%s: %d regions without a crash\n", mode.c_str(), REGIONS);
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    return 0;
}
