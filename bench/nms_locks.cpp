// Granularity of the locks on a shared structure (experiment X11), with 1, 2, 4, ... threads. The
// threads put the boxes of an image in the lists of the cells of a grid: with one lock for all the
// cells, with one lock for each cell, or without locks, in lists of their own that are then joined.
// Usage: nms_locks [--boxes N] [--side L] [--batch B] [--reps R] [--max-threads P] [--seed S]
//                  [--csv FILE]
// One measured run fills the grids of B scenes of N boxes, with cells of L x L pixels. The creation
// and the destruction of the locks and of the lists are measured too, the size of the grid is not.
// After each measured run of the versions with locks, a second one measures the time that the
// threads wait for the locks. It reads the clock during the waits, so its time is not used for the
// speedup. It has 10 times fewer scenes, because it gives only a ratio. In the CSV file it has its
// own row: the variant ends with _wait, and t_thread_max_s and t_thread_mean_s are the wait of the
// thread that waits the most and the mean wait. Without --csv the times are only printed.

#include <algorithm>
#include <cstdio>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "bench.hpp"
#include "common/cli.hpp"
#include "common/omp_setup.hpp"
#include "common/stats.hpp"
#include "common/thread_times.hpp"
#include "common/timer.hpp"
#include "nms/cells_omp.hpp"
#include "nms/grid_omp.hpp"
#include "nms/scene.hpp"
#include "scenes.hpp"

// The run that measures the wait has this number of times fewer scenes than the measured run.
constexpr int WAIT_DIVISOR = 10;

// One way to fill the cells. The versions without locks do not use waits.
struct Version {
    const char* name; // in the CSV file
    std::vector<std::vector<int>> (*fill)(const Boxes &boxes, const Grid &grid, ThreadTimes* waits);
    bool locks; // true if the threads can wait for a lock
};

const Version SEQ = {"cells_seq",
                     [](const Boxes &boxes, const Grid &grid, ThreadTimes*) {
                         return fill_cells_seq(boxes, grid);
                     },
                     false};
const Version PARALLEL[] = {{"cells_lock_coarse_omp",
                             [](const Boxes &boxes, const Grid &grid, ThreadTimes* const waits) {
                                 return fill_cells_lock_omp(boxes, grid, LockGrain::COARSE, waits);
                             },
                             true},
                            {"cells_lock_fine_omp",
                             [](const Boxes &boxes, const Grid &grid, ThreadTimes* const waits) {
                                 return fill_cells_lock_omp(boxes, grid, LockGrain::FINE, waits);
                             },
                             true},
                            {"cells_local_omp",
                             [](const Boxes &boxes, const Grid &grid, ThreadTimes*) {
                                 return fill_cells_local_omp(boxes, grid);
                             },
                             false}};

// A version with a number of threads, and its results.
struct Configuration {
    Version version;
    int threads;
    std::vector<double> wall_s; // one value for each measured run
    // Mean wait of the threads divided by the time of the run that measures it. It is empty for
    // the versions without locks.
    std::vector<double> wait_ratio;
};

/// Lists what to measure: the sequential reference, then every parallel version with 1, 2, 4, ...
/// threads.
/// @param max_threads largest number of threads
/// @return the configurations: the first one is the reference
std::vector<Configuration> make_configurations(const int max_threads) {
    std::vector<Configuration> configurations = {{SEQ, 1, {}, {}}};
    for (const Version &version: PARALLEL) {
        for (int threads = 1; threads <= max_threads; threads *= 2)
            configurations.push_back({version, threads, {}, {}});
    }
    return configurations;
}

/// Fills the grids of a batch. This is the measured part.
/// @param version the version to run
/// @param scenes the different scenes, repeated in turn until the batch is complete
/// @param grids the grid of each scene
/// @param batch number of grids to fill
/// @param waits given to the version: null for the runs that are measured
/// @return number of boxes in all the cells of the whole batch
/// @throws std::bad_alloc if there is not enough memory
long long run_batch(const Version &version, const std::vector<Boxes> &scenes,
                    const std::vector<Grid> &grids, const int batch, ThreadTimes* const waits) {
    long long boxes = 0;
    for (int i = 0; i < batch; i++) {
        const int s = i % scenes.size();
        for (const std::vector<int> &cell: version.fill(scenes[s], grids[s], waits))
            boxes += cell.size();
    }
    return boxes;
}

/// Checks that every configuration puts the same boxes in the same cells as make_grid, in the same
/// order.
/// @param configurations what to check
/// @param scenes the different scenes
/// @param grids the grid of each scene
/// @throws std::runtime_error if a result is different
/// @throws std::bad_alloc if there is not enough memory
void check_results(const std::vector<Configuration> &configurations,
                   const std::vector<Boxes> &scenes, const std::vector<Grid> &grids) {
    for (const Configuration &configuration: configurations) {
        set_threads(configuration.threads);
        for (std::size_t s = 0; s < scenes.size(); s++) {
            if (configuration.version.fill(scenes[s], grids[s], nullptr) != grids[s].cells)
                throw std::runtime_error(std::string(configuration.version.name) + ": wrong cells");
        }
    }
}

/// Prints the times, the speedup over the reference and the wait for the locks.
/// @param configurations the configurations with their times: the first one is the reference
void print_results(const std::vector<Configuration> &configurations) {
    const double sequential = summarize(configurations[0].wall_s).median;
    std::printf("%-22s %2s %10s %24s %6s %6s %6s\n", "variant", "P", "median s", "95% CI s",
                "CV %", "S", "wait %");
    for (const Configuration &configuration: configurations) {
        const Stats stats = summarize(configuration.wall_s);
        std::printf("%-22s %2d %10.3f   [%9.3f, %9.3f] %6.1f %6.2f", configuration.version.name,
                    configuration.threads, stats.median, stats.ci_low, stats.ci_high,
                    stats.cv * 100.0, sequential / stats.median);
        if (configuration.version.locks)
            std::printf(" %6.1f", summarize(configuration.wait_ratio).median * 100.0);
        std::printf("\n");
    }
}

/// Measures all the versions, writes the CSV file if one is given and prints the times.
/// @param argc number of arguments, as in main
/// @param argv the arguments, as in main
/// @throws std::exception for a wrong option, for a build or a CSV file that cannot be used and
///         for a wrong result
void run(const int argc, char** argv) {
    const Options options(argc, argv,
                          {{"boxes", "10000"},
                           {"side", "200"},
                           {"batch", "100"},
                           {"reps", "10"},
                           {"max-threads", "32"},
                           {"seed", "1"},
                           {"csv", ""}});
    SceneOptions scene_options;
    scene_options.boxes = options.integer("boxes");
    scene_options.seed = options.integer("seed");
    const int side = options.integer("side");
    const int batch = options.integer("batch");
    const int wait_batch = std::max(1, batch / WAIT_DIVISOR);
    const int repetitions = options.integer("reps");
    std::vector<Configuration> configurations = make_configurations(options.integer("max-threads"));
    std::optional<CsvWriter> csv = open_csv(options.text("csv"));

    const std::vector<Boxes> scenes =
        make_scenes(scene_options, count_different_scenes(scene_options.boxes, batch));
    std::vector<Grid> grids;
    for (const Boxes &scene: scenes)
        grids.push_back(make_grid(scene, side));
    check_results(configurations, scenes, grids);
    const long long expected_boxes = static_cast<long long>(scene_options.boxes) * batch;

    // Common to all the rows of the CSV file.
    const CsvRow common = {{"exp", "X11"},
                           {"problem", "nms"},
                           {"n_or_size", std::to_string(scene_options.boxes)},
                           {"block", std::to_string(side)},
                           {"layout", "soa"},
                           {"dataset", "synthetic"},
                           {"seed", std::to_string(scene_options.seed)},
                           {"diff", "0"}}; // checked above: otherwise the program stops

    const int count = configurations.size();
    // Every round runs all the configurations. The first rounds are warm-up.
    for (int round = 0; round < WARMUP_RUNS + repetitions; round++) {
        for (int i = 0; i < count; i++) {
            // The order changes at every round, so that no configuration always runs first.
            Configuration &configuration = configurations[(round + i) % count];
            const Version &version = configuration.version;
            const int actual = set_threads(configuration.threads);
            // Every configuration starts from the same state: the threads of the previous one
            // sleep, and one scene that is not recorded has already used the memory.
            let_threads_sleep();
            run_batch(version, scenes, grids, 1, nullptr);

            long long boxes = 0;
            const RunTime time =
                time_run([&] { boxes = run_batch(version, scenes, grids, batch, nullptr); });
            if (boxes != expected_boxes)
                throw std::runtime_error(std::string(version.name) + ": wrong number of boxes");
            if (round < WARMUP_RUNS) continue;
            configuration.wall_s.push_back(time.wall_s);

            CsvRow row = common;
            row["variant"] = version.name;
            row["batch"] = std::to_string(batch);
            row["p_req"] = std::to_string(configuration.threads);
            row["p_actual"] = std::to_string(actual);
            row["rep"] = std::to_string(round - WARMUP_RUNS);
            row["wall_s"] = to_text(time.wall_s);
            row["cpu_s"] = to_text(time.cpu_s);
            if (csv) csv->write(row);
            if (!version.locks) continue;

            ThreadTimes waits(actual);
            const RunTime wait_time =
                time_run([&] { run_batch(version, scenes, grids, wait_batch, &waits); });
            configuration.wait_ratio.push_back(waits.mean() / wait_time.wall_s);
            row["variant"] = std::string(version.name) + "_wait";
            row["batch"] = std::to_string(wait_batch);
            row["wall_s"] = to_text(wait_time.wall_s);
            row["cpu_s"] = to_text(wait_time.cpu_s);
            row["t_thread_max_s"] = to_text(waits.max());
            row["t_thread_mean_s"] = to_text(waits.mean());
            if (csv) csv->write(row);
        }
    }

    std::printf("build %s, %s\n", BUILD_NAME, COMPILER_NAME);
    std::printf("%d scenes of %d boxes in a run (%zu different), %zu cells in the first one\n",
                batch, scene_options.boxes, scenes.size(), grids[0].cells.size());
    print_results(configurations);
}

/// Runs the benchmark and prints the error, if there is one.
/// @param argc number of arguments
/// @param argv name of the program and options, listed at the top of the file
/// @return 0, or 1 after an error
int main(int argc, char** argv) {
    try {
        run(argc, argv);
    } catch (const std::exception &error) {
        std::fprintf(stderr, "nms_locks: %s\n", error.what());
        return 1;
    }
    return 0;
}
