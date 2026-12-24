// Cost of false sharing (experiment X25): each thread increments its own counter, with the
// counters next to each other or alone in their cache lines, with 1, 2, 4, ... threads.
// Usage: false_sharing [--increments N] [--reps R] [--max-threads P] [--csv FILE]
// Without --csv the times are only printed.

#include <cstdint>
#include <cstdio>
#include <exception>
#include <map>
#include <optional>
#include <set>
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

/// Adds 1 many times to one counter per thread. Both variants run this function, so that only
/// the position of the counters changes.
/// @param counters address of the counter of each thread, one for each thread of the region
/// @param increments number of increments made by each thread
void increment_all(const std::vector<int*> &counters, const int increments) {
    // firstprivate: the loop must not read a shared variable at every iteration.
#pragma omp parallel default(none) shared(counters) firstprivate(increments)
    {
        // Without volatile the compiler replaces the loop with one addition, and the
        // counter is written only once.
        volatile int* counter = counters[omp_get_thread_num()];
        for (int i = 0; i < increments; i++) {
            *counter = *counter + 1;
        }
    }
}

// One position of the counters, with its name in the CSV file.
struct Variant {
    const char* name;
    bool padded; // true if each counter is alone in its cache line
};

const Variant VARIANTS[] = {{"adjacent", false}, {"padded", true}};

/// Counts the cache lines that hold the counters.
/// @param counters address of each counter
/// @return number of different cache lines
int count_lines(const std::vector<int*> &counters) {
    std::set<std::uintptr_t> lines;
    for (const int* counter: counters) {
        lines.insert(reinterpret_cast<std::uintptr_t>(counter) / CACHE_LINE_SIZE);
    }
    return static_cast<int>(lines.size());
}

/// Runs a variant once on new counters and checks their positions and final values.
/// @param variant the variant to run
/// @param threads number of threads, already set with set_threads
/// @param increments number of increments made by each thread
/// @return wall and CPU time of the run
/// @throws std::runtime_error if the counters are not in the expected number of cache lines or
///         if some thread did not make all its increments
RunTime run_checked(const Variant &variant, const int threads, const int increments) {
    // Both start at the beginning of a cache line, so the position is the same in every run.
    AlignedVector<int> adjacent(threads);
    std::vector<Padded<int>> padded(threads);
    std::vector<int*> counters(threads);
    for (int t = 0; t < threads; t++) {
        counters[t] = variant.padded ? &padded[t].value : &adjacent[t];
    }

    // Adjacent counters fill as few lines as possible.
    const int per_line = variant.padded ? 1 : CACHE_LINE_SIZE / sizeof(int);
    if (count_lines(counters) != (threads + per_line - 1) / per_line) {
        throw std::runtime_error(std::string(variant.name) + ": wrong number of cache lines");
    }

    const RunTime time = time_run([&] { increment_all(counters, increments); });
    for (const int* counter: counters) {
        if (*counter != increments) {
            throw std::runtime_error(std::string(variant.name) + ": wrong number of increments");
        }
    }
    return time;
}

/// Measures both variants with every number of threads, writes the CSV file if one is given and
/// prints the time of one increment.
/// @param argc number of arguments, as in main
/// @param argv the arguments, as in main
/// @throws std::exception for a wrong option, for a build or a CSV file that cannot be used and
///         for a wrong result
void run(const int argc, char** argv) {
    const Options options(argc, argv,
                          {{"increments", "50000000"},
                           {"reps", "10"},
                           {"max-threads", "8"},
                           {"csv", ""}});
    const int increments = options.integer("increments");
    const int repetitions = options.integer("reps");
    const int max_threads = options.integer("max-threads");
    std::optional<CsvWriter> csv = open_csv(options.text("csv"));

    // The key is the number of threads and the name of the variant.
    std::map<std::pair<int, std::string>, std::vector<double>> increment_times;
    // As in stream.cpp: rounds outside, and the first rounds are warm-up.
    for (int round = 0; round < WARMUP_RUNS + repetitions; round++) {
        let_threads_sleep();
        set_threads(1);
        run_checked(VARIANTS[0], 1, increments);
        for (int threads = 1; threads <= max_threads; threads *= 2) {
            const int actual = set_threads(threads);
            for (int i = 0; i < 2; i++) {
                // The order changes at every round, so that no variant always runs first.
                const Variant &variant = VARIANTS[(round + i) % 2];
                const RunTime time = run_checked(variant, actual, increments);
                if (round < WARMUP_RUNS) continue;
                increment_times[{actual, variant.name}].push_back(time.wall_s / increments);
                if (csv) {
                    csv->write({{"exp", "X25"},
                                {"variant", variant.name},
                                {"problem", "machine"},
                                {"batch", std::to_string(increments)},
                                {"p_req", std::to_string(threads)},
                                {"p_actual", std::to_string(actual)},
                                {"rep", std::to_string(round - WARMUP_RUNS)},
                                {"wall_s", to_text(time.wall_s)},
                                {"cpu_s", to_text(time.cpu_s)}});
                }
            }
        }
    }

    std::printf("build %s, %s, %d increments per thread\n", BUILD_NAME, COMPILER_NAME, increments);
    std::printf("bytes from one counter to the next: adjacent %zu, padded %zu (cache line %zu)\n",
                sizeof(int), sizeof(Padded<int>), CACHE_LINE_SIZE);
    std::printf("%-8s %3s %10s %24s %6s\n", "variant", "P", "median ns", "95% CI ns", "CV %");
    for (const auto &[key, seconds]: increment_times) {
        const Stats stats = summarize(seconds);
        std::printf("%-8s  %3d %10.3f   [%9.3f, %9.3f] %6.1f\n", key.second.c_str(), key.first,
                    stats.median * 1e9, stats.ci_low * 1e9, stats.ci_high * 1e9, stats.cv * 100.0);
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
        std::fprintf(stderr, "false_sharing: %s\n", error.what());
        return 1;
    }
    return 0;
}
