// STREAM benchmark (experiment X1): bandwidth of main memory with 1, 2, ... threads.
// Usage: stream [--n N] [--reps R] [--max-threads P] [--csv FILE]
// Without --csv the times are only printed.

#include <cstdio>
#include <exception>
#include <map>
#include <memory>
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
#include "stream_kernels.hpp"

// Frees the memory of an Array.
struct ArrayDeleter {
    /// Frees the memory.
    /// @param p pointer to the first element, returned by AlignedAllocator
    void operator()(double* p) const { AlignedAllocator<double>().deallocate(p, 0); }
};

// Array of doubles that starts on a cache line and is not initialized.
using Array = std::unique_ptr<double[], ArrayDeleter>;

/// Allocates an array without writing in it, so that the first write is the parallel one of fill.
/// @param n number of elements
/// @return the array, not initialized
/// @throws std::bad_alloc if there is not enough memory
Array make_array(const int n) {
    return Array(AlignedAllocator<double>().allocate(n));
}

/// Writes the three arrays for the first time, in parallel and with the static schedule of the
/// kernels (first touch). The four kernels give four different values for every element, and none
/// of them gives -1.
/// @param a first input array of the kernels, overwritten
/// @param b second input array of the kernels, overwritten
/// @param c output array of the kernels, filled with -1
/// @param n number of elements of each array
void fill(double* a, double* b, double* c, const int n) {
#pragma omp parallel for default(none) shared(a, b, c, n) schedule(static)
    for (int i = 0; i < n; i++) {
        a[i] = 1 + i % 100;
        b[i] = 1000 + i % 7;
        c[i] = -1.0;
    }
}

/// Prints median, confidence interval, CV and bandwidth of each configuration.
/// @param wall_times times in seconds; the key is the number of threads and the index of the
///        kernel in STREAM_KERNELS
/// @param n number of elements of each array
void print_summary(const std::map<std::pair<int, int>, std::vector<double>> &wall_times,
                   const int n) {
    std::printf("%-6s %3s %10s %22s %6s %6s\n", "kernel", "P", "median ms", "95% CI ms", "CV %",
                "GB/s");
    for (const auto &[key, seconds]: wall_times) {
        const auto [threads, k] = key;
        const Stats stats = summarize(seconds);
        const double bytes = static_cast<double>(STREAM_KERNELS[k].bytes_per_element) * n;
        std::printf("%-6s %3d %10.3f     [%7.3f, %7.3f] %6.1f %6.2f%s\n", STREAM_KERNELS[k].name,
                    threads, stats.median * 1e3, stats.ci_low * 1e3, stats.ci_high * 1e3,
                    stats.cv * 100.0, bytes / stats.median / 1e9,
                    stats.cv > 0.05 ? "  CV above 5%: more repetitions needed" : "");
    }
}

/// Measures every kernel with every number of threads, writes the CSV file if one is given and
/// prints the summary.
/// @param argc number of arguments, as in main
/// @param argv the arguments, as in main
/// @throws std::exception for a wrong option, for a build or a CSV file that cannot be used, for
///         too little memory and for a wrong result
void run(const int argc, char** argv) {
    const Options options(argc, argv,
                          {{"n", "40000000"}, {"reps", "10"}, {"max-threads", "8"}, {"csv", ""}});
    const int n = options.integer("n");
    const int repetitions = options.integer("reps");
    const int max_threads = options.integer("max-threads");
    std::optional<CsvWriter> csv = open_csv(options.text("csv"));

    set_threads(max_threads);
    const Array a = make_array(n);
    const Array b = make_array(n);
    const Array c = make_array(n);
    fill(a.get(), b.get(), c.get(), n);

    std::printf("build %s, %s, n = %d doubles (%.0f MiB per array)\n", BUILD_NAME, COMPILER_NAME,
                n, n * sizeof(double) / (1024.0 * 1024.0));

    std::map<std::pair<int, int>, std::vector<double>> wall_times;
    // Rounds outside and configurations inside, so that a slow change of the
    // machine affects all configurations alike. The first rounds are warm-up.
    for (int round = 0; round < WARMUP_RUNS + repetitions; round++) {
        let_threads_sleep();
        set_threads(1);
        stream_triad_omp(c.get(), a.get(), b.get(), n);
        for (int threads = 1; threads <= max_threads; threads++) {
            const int actual = set_threads(threads);
            int k = 0;
            for (const StreamKernel &kernel: STREAM_KERNELS) {
                const RunTime time =
                    time_run([&] { kernel.run(c.get(), a.get(), b.get(), n); });
                // Outside the measured time. The previous run was of another
                // kernel, so an element that this run did not write is found.
                const int wrong = count_wrong(kernel, c.get(), a.get(), b.get(), n);
                if (wrong > 0) {
                    throw std::runtime_error(std::string(kernel.name) + ": " +
                                             std::to_string(wrong) + " wrong elements");
                }
                if (round >= WARMUP_RUNS) {
                    wall_times[{actual, k}].push_back(time.wall_s);
                    if (csv) {
                        csv->write({{"exp", "X1"},
                                    {"variant", kernel.name},
                                    {"problem", "machine"},
                                    {"n_or_size", std::to_string(n)},
                                    {"p_req", std::to_string(threads)},
                                    {"p_actual", std::to_string(actual)},
                                    {"rep", std::to_string(round - WARMUP_RUNS)},
                                    {"wall_s", to_text(time.wall_s)},
                                    {"cpu_s", to_text(time.cpu_s)},
                                    {"diff", std::to_string(wrong)}});
                    }
                }
                k++;
            }
        }
    }
    print_summary(wall_times, n);
}

/// Runs the benchmark and prints the error, if there is one.
/// @param argc number of arguments
/// @param argv name of the program and options, listed at the top of the file
/// @return 0, or 1 after an error
int main(int argc, char** argv) {
    try {
        run(argc, argv);
    } catch (const std::exception &error) {
        std::fprintf(stderr, "stream: %s\n", error.what());
        return 1;
    }
    return 0;
}
