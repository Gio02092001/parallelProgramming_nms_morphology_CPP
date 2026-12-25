#pragma once

#include <chrono>
#include <ctime>
#include <vector>

// Number of runs that measure executes and discards before the recorded ones.
inline constexpr int WARMUP_RUNS = 2;

// Times of one run, in seconds. The names are those of the CSV columns.
struct RunTime {
    double wall_s; // elapsed time, used for the speedup
    double cpu_s;  // CPU time of the process, summed over its threads
};

/// Reads the clock used for the elapsed time. steady_clock never goes back, while omp_get_wtime
/// of libomp follows the system clock, which can be adjusted.
/// @return seconds from a fixed but unknown moment: only the difference of two calls has a meaning
inline double wall_time() {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration<double>(now).count();
}

/// Reads the CPU time of the process.
/// @return seconds used so far, summed over all the threads. They include the threads that wait
///         actively, e.g. at a barrier
inline double cpu_time() {
    return static_cast<double>(std::clock()) / CLOCKS_PER_SEC;
}

/// Runs a computation once and measures it.
/// @tparam Function type of run, deduced by the compiler
/// @param run function without arguments that does the computation. Reading, writing and creating
///        the input data must stay outside it; the temporary memory of the algorithm is part of
///        the computation. Its result must be used later, or the compiler can remove the
///        computation
/// @return wall and CPU time of the run
template <typename Function>
RunTime time_run(const Function &run) {
    const double cpu_start = cpu_time();
    const double wall_start = wall_time();
    run();
    const double wall_end = wall_time();
    const double cpu_end = cpu_time();
    return {wall_end - wall_start, cpu_end - cpu_start};
}

/// Runs a computation WARMUP_RUNS times without recording, then repeats and measures it.
/// @tparam Function type of run, deduced by the compiler
/// @param repetitions number of recorded runs
/// @param run function to measure, with the same rules as in time_run
/// @return times of the recorded runs, in order of execution
template <typename Function>
std::vector<RunTime> measure(const int repetitions, const Function &run) {
    for (int i = 0; i < WARMUP_RUNS; i++) {
        run();
    }
    std::vector<RunTime> times;
    times.reserve(repetitions);
    for (int i = 0; i < repetitions; i++) {
        times.push_back(time_run(run));
    }
    return times;
}
