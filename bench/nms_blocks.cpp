// Time of greedy NMS on blocks of the sorted list, with 1, 2, 4, ... threads and blocks of
// different sizes (experiment X9). The reference is sequential greedy NMS.
// All the versions are measured in the same way, so that their times can be compared.
// Usage: nms_blocks [--boxes N] [--batch B] [--reps R] [--max-threads P] [--seed S] [--csv FILE]
// One measured run elaborates the same scene B times. Without --csv the times are only printed.

#include <cstdio>
#include <exception>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bench.hpp"
#include "common/cli.hpp"
#include "common/omp_setup.hpp"
#include "common/stats.hpp"
#include "common/timer.hpp"
#include "nms/greedy.hpp"
#include "nms/greedy_omp.hpp"
#include "nms/scene.hpp"

// Largest IoU allowed between two kept boxes.
constexpr float THRESHOLD = 0.5f;

// Boxes in a block.
constexpr int BLOCKS[] = {16, 64, 256, 1024, 4096};

// Block size of the sequential version, which has no blocks.
constexpr int NO_BLOCK = 0;

// One version to measure.
struct Configuration {
    int threads;
    int block; // boxes in a block, or NO_BLOCK for the sequential version
};

// One measured run.
struct Run {
    RunTime time;    // of the whole batch
    double serial_s; // time in the sequential part of the blocks, in the whole batch
};

/// Lists the versions to measure: the sequential one, then every block size with 1, 2, 4, ...
/// threads.
/// @param max_threads largest number of threads
/// @return the versions
std::vector<Configuration> make_configurations(const int max_threads) {
    std::vector<Configuration> configurations = {{1, NO_BLOCK}};
    for (int threads = 1; threads <= max_threads; threads *= 2) {
        for (const int block: BLOCKS)
            configurations.push_back({threads, block});
    }
    return configurations;
}

/// Runs one version once on a scene.
/// @param scene the boxes
/// @param block boxes in a block, or NO_BLOCK for the sequential version
/// @param serial_s the time in the sequential part of the blocks is added here, in seconds
/// @return positions of the kept boxes
/// @throws std::bad_alloc if there is not enough memory
std::vector<int> run_nms(const Boxes &scene, const int block, double &serial_s) {
    if (block == NO_BLOCK) return greedy_seq_soa(scene, THRESHOLD);
    return greedy_blocks_omp_soa(scene, THRESHOLD, block, &serial_s);
}

/// Measures one version on a batch: the whole algorithm, sorting included.
/// @param scene the boxes, the same for the whole batch
/// @param block boxes in a block, or NO_BLOCK for the sequential version
/// @param batch how many times the scene is elaborated
/// @param expected_kept number of boxes that must be kept each time
/// @return times of the batch
/// @throws std::runtime_error if the number of kept boxes is wrong
/// @throws std::bad_alloc if there is not enough memory
Run run_batch(const Boxes &scene, const int block, const int batch, const int expected_kept) {
    long long kept = 0;
    double serial_s = 0.0;
    const RunTime time = time_run([&] {
        for (int i = 0; i < batch; i++)
            kept += run_nms(scene, block, serial_s).size();
    });
    if (kept != static_cast<long long>(expected_kept) * batch)
        throw std::runtime_error("blocks of " + std::to_string(block) + ": wrong number of boxes");
    return {time, serial_s};
}

/// Checks that every version keeps the same boxes as the sequential one, in the same order.
/// @param scene the boxes
/// @param configurations the versions
/// @return number of kept boxes
/// @throws std::runtime_error if a result is different
/// @throws std::bad_alloc if there is not enough memory
int check_results(const Boxes &scene, const std::vector<Configuration> &configurations) {
    const std::vector<int> expected = greedy_seq_soa(scene, THRESHOLD);
    double serial_s = 0.0; // not used
    for (const Configuration &configuration: configurations) {
        set_threads(configuration.threads);
        if (run_nms(scene, configuration.block, serial_s) != expected) {
            throw std::runtime_error("blocks of " + std::to_string(configuration.block) +
                                     ": wrong boxes");
        }
    }
    return expected.size();
}

/// Measures all the versions, writes the CSV file if one is given and prints the times.
/// @param argc number of arguments, as in main
/// @param argv the arguments, as in main
/// @throws std::exception for a wrong option, for a build or a CSV file that cannot be used and
///         for a wrong result
void run(const int argc, char** argv) {
    const Options options(argc, argv,
                          {{"boxes", "100000"},
                           {"batch", "1"},
                           {"reps", "10"},
                           {"max-threads", "32"},
                           {"seed", "1"},
                           {"csv", ""}});
    SceneOptions scene_options;
    scene_options.boxes = options.integer("boxes");
    scene_options.seed = options.integer("seed");
    const int batch = options.integer("batch");
    const int repetitions = options.integer("reps");
    const std::vector<Configuration> configurations =
        make_configurations(options.integer("max-threads"));
    std::optional<CsvWriter> csv = open_csv(options.text("csv"));

    // Equal parts for the threads: the boxes of a block have the same cost.
    set_schedule({"static", 0});
    const Schedule schedule = get_schedule();
    const Boxes scene = to_soa(make_scene(scene_options).boxes);
    const int kept = check_results(scene, configurations);

    // Common to all the rows of the CSV file.
    const CsvRow common = {{"exp", "X9"},
                           {"problem", "nms"},
                           {"n_or_size", std::to_string(scene_options.boxes)},
                           {"classes", std::to_string(scene_options.classes)},
                           {"batch", std::to_string(batch)},
                           {"nt", to_text(THRESHOLD)},
                           {"layout", "soa"},
                           {"dataset", "synthetic"},
                           {"seed", std::to_string(scene_options.seed)},
                           {"kept", std::to_string(kept)},
                           {"diff", "0"}}; // checked above: otherwise the program stops

    // The key is the number of threads and the size of the block.
    std::map<std::pair<int, int>, std::vector<double>> times;
    std::map<std::pair<int, int>, std::vector<double>> serial_times;
    const int count = configurations.size();
    // Every round runs all the versions. The first rounds are warm-up.
    for (int round = 0; round < WARMUP_RUNS + repetitions; round++) {
        for (int i = 0; i < count; i++) {
            // The order changes at every round, so that no version always runs first.
            const Configuration &configuration = configurations[(round + i) % count];
            const int block = configuration.block;
            const int actual = set_threads(configuration.threads);
            if (round < WARMUP_RUNS) {
                run_batch(scene, block, batch, kept);
                continue;
            }
            // Every version starts from the same state: the threads of the previous one sleep,
            // and one run that is not recorded has already used the data.
            let_threads_sleep();
            run_batch(scene, block, 1, kept);
            const Run result = run_batch(scene, block, batch, kept);
            times[{actual, block}].push_back(result.time.wall_s);
            serial_times[{actual, block}].push_back(result.serial_s);
            if (!csv) continue;

            CsvRow row = common;
            row["p_req"] = std::to_string(configuration.threads);
            row["p_actual"] = std::to_string(actual);
            row["rep"] = std::to_string(round - WARMUP_RUNS);
            row["wall_s"] = to_text(result.time.wall_s);
            row["cpu_s"] = to_text(result.time.cpu_s);
            row["variant"] = block == NO_BLOCK ? "greedy_seq_soa" : "greedy_blocks_omp_soa";
            if (block != NO_BLOCK) {
                row["schedule_req"] = "static";
                row["schedule_eff"] = schedule.kind;
                row["chunk"] = std::to_string(schedule.chunk);
                row["block"] = std::to_string(block);
                row["t_serial_s"] = to_text(result.serial_s);
            }
            csv->write(row);
        }
    }

    const Stats sequential = summarize(times[{1, NO_BLOCK}]);
    std::printf("build %s, %s\n", BUILD_NAME, COMPILER_NAME);
    std::printf("%d boxes, %d kept, scene repeated %d times in a run\n", scene_options.boxes, kept,
                batch);
    std::printf("sequential: median %.3f s, 95%% CI [%.3f, %.3f], CV %.1f %%\n", sequential.median,
                sequential.ci_low, sequential.ci_high, sequential.cv * 100.0);
    // S is the speedup over the sequential version, S1 over the same block with one thread.
    std::printf("%2s %5s %10s %24s %6s %6s %6s %9s\n", "P", "block", "median s", "95% CI s", "CV %",
                "S", "S1", "serial %");
    for (const auto &[key, seconds]: times) {
        if (key.second == NO_BLOCK) continue; // already printed
        const Stats stats = summarize(seconds);
        const double one_thread = summarize(times[{1, key.second}]).median;
        const double serial = summarize(serial_times[key]).median;
        std::printf("%2d %5d %10.3f   [%9.3f, %9.3f] %6.1f %6.2f %6.2f %9.1f\n", key.first,
                    key.second, stats.median, stats.ci_low, stats.ci_high, stats.cv * 100.0,
                    sequential.median / stats.median, one_thread / stats.median,
                    100.0 * serial / stats.median);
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
        std::fprintf(stderr, "nms_blocks: %s\n", error.what());
        return 1;
    }
    return 0;
}
