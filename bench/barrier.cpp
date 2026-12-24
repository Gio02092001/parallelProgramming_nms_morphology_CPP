// Cost of the synchronization of a parallel loop (experiment X2), with 1, 2, 4, ... threads.
// Usage: barrier [--loops M] [--reps R] [--max-threads P] [--csv FILE]
// Without --csv the times are only printed.

#include <cstdio>
#include <exception>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bench.hpp"
#include "common/aligned.hpp"
#include "common/cli.hpp"
#include "common/omp_setup.hpp"
#include "common/stats.hpp"
#include "common/timer.hpp"

// One counter per thread. Padded, or the time would include false sharing.
using Counters = std::vector<Padded<int>>;

/// Runs many parallel regions, each with one loop of one iteration per thread: every loop pays the
/// start of the threads and the barrier at its end.
/// @param counters one counter per thread, increased by 1 in every loop
/// @param threads number of threads, already set with set_threads
/// @param loops number of loops
void repeat_region(Counters &counters, const int threads, const int loops) {
    for (int m = 0; m < loops; m++) {
#pragma omp parallel for default(none) shared(counters, threads) schedule(static)
        for (int i = 0; i < threads; i++) {
            counters[i].value++;
        }
    }
}

/// Runs the same loops inside one parallel region: every loop pays the barrier, but the threads
/// start only once.
/// @param counters one counter per thread, increased by 1 in every loop
/// @param threads number of threads, already set with set_threads
/// @param loops number of loops
void repeat_loop(Counters &counters, const int threads, const int loops) {
#pragma omp parallel default(none) shared(counters, threads, loops)
    {
        for (int m = 0; m < loops; m++) {
#pragma omp for schedule(static)
            for (int i = 0; i < threads; i++) {
                counters[i].value++;
            }
        }
    }
}

// One way to repeat the loop, with its name in the CSV file.
struct Variant {
    const char* name;
    void (*run)(Counters &counters, int threads, int loops);
};

const Variant VARIANTS[] = {{"region", repeat_region}, {"loop", repeat_loop}};

/// Runs a variant once and checks its counters.
/// @param variant the variant to run
/// @param threads number of threads, already set with set_threads
/// @param loops number of loops
/// @return wall and CPU time of all the loops together
/// @throws std::runtime_error if some iteration was not executed in every loop. Which thread
///         executed it is not checked
RunTime run_checked(const Variant &variant, const int threads, const int loops) {
    Counters counters(threads);
    const RunTime time = time_run([&] { variant.run(counters, threads, loops); });
    for (const Padded<int> &counter: counters) {
        if (counter.value != loops) {
            throw std::runtime_error(std::string(variant.name) + ": wrong number of iterations");
        }
    }
    return time;
}

/// Measures both variants with every number of threads, writes the CSV file if one is given and
/// prints the time of one loop.
/// @param argc number of arguments, as in main
/// @param argv the arguments, as in main
/// @throws std::exception for a wrong option, for a build or a CSV file that cannot be used and
///         for a wrong result
void run(const int argc, char** argv) {
    const Options options(argc, argv,
                          {{"loops", "10000"}, {"reps", "10"}, {"max-threads", "32"}, {"csv", ""}});
    const int loops = options.integer("loops");
    const int repetitions = options.integer("reps");
    const int max_threads = options.integer("max-threads");
    std::optional<CsvWriter> csv = open_csv(options.text("csv"));

    // The key is the number of threads and the name of the variant.
    std::map<std::pair<int, std::string>, std::vector<double>> loop_times;
    // As in stream.cpp: rounds outside, and the first rounds are warm-up.
    for (int round = 0; round < WARMUP_RUNS + repetitions; round++) {
        let_threads_sleep();
        set_threads(1);
        run_checked(VARIANTS[0], 1, loops);
        for (int threads = 1; threads <= max_threads; threads *= 2) {
            const int actual = set_threads(threads);
            for (int i = 0; i < 2; i++) {
                // The order changes at every round, so that no variant always runs first.
                const Variant &variant = VARIANTS[(round + i) % 2];
                const RunTime time = run_checked(variant, actual, loops);
                if (round < WARMUP_RUNS) continue;
                loop_times[{actual, variant.name}].push_back(time.wall_s / loops);
                if (csv) {
                    csv->write({{"exp", "X2"},
                                {"variant", variant.name},
                                {"problem", "machine"},
                                {"batch", std::to_string(loops)},
                                {"p_req", std::to_string(threads)},
                                {"p_actual", std::to_string(actual)},
                                {"rep", std::to_string(round - WARMUP_RUNS)},
                                {"wall_s", to_text(time.wall_s)},
                                {"cpu_s", to_text(time.cpu_s)}});
                }
            }
        }
    }

    std::printf("build %s, %s, %d loops in each run\n", BUILD_NAME, COMPILER_NAME, loops);
    std::printf("%-6s %3s %10s %24s %6s\n", "variant", "P", "median us", "95% CI us", "CV %");
    for (const auto &[key, seconds]: loop_times) {
        const Stats stats = summarize(seconds);
        std::printf("%-6s  %3d %10.3f   [%9.3f, %9.3f] %6.1f\n", key.second.c_str(), key.first,
                    stats.median * 1e6, stats.ci_low * 1e6, stats.ci_high * 1e6, stats.cv * 100.0);
    }
}

/// Runs the benchmark and prints the error, if there is one.
/// @param argc number of arguments
/// @param argv name of the program and options, listed at the top of the file
/// @return 0, or 1 after an error
int main(int argc, char** argv) {
    try {
        run(argc, argv);
    } catch (const std::exception &error) {
        std::fprintf(stderr, "barrier: %s\n", error.what());
        return 1;
    }
    return 0;
}
