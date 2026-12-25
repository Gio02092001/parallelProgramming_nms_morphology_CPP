// Time of greedy NMS with the suppression matrix, read by rows and by columns, with 1 and 4
// threads (experiment X13). The threads compute the matrix in the same way for both orders, and
// one thread reads it: the time of the reading is also measured alone.
// Usage: nms_matrix [--boxes N] [--batch B] [--reps R] [--seed S] [--csv FILE]
// One measured run elaborates B scenes of N boxes. Without --csv the times are only printed.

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
#include "common/timer.hpp"
#include "nms/greedy.hpp"
#include "nms/greedy_matrix_omp.hpp"
#include "nms/scene.hpp"

// Largest IoU allowed between two kept boxes.
constexpr float THRESHOLD = 0.5f;

// Boxes in all the different scenes of a batch, as in nms_bench.cpp.
constexpr int DIFFERENT_BOXES = 100000;

// One version to measure, with its times.
struct Configuration {
    int threads;
    ReadOrder read_order;
    const char* order_name;     // in the CSV file
    std::vector<double> wall_s; // whole algorithm, one value for each measured run
    std::vector<double> read_s; // only the reading of the matrix
};

/// Creates the scenes of a batch. They are different, because the same small scene repeated many
/// times would be faster than real images.
/// @param scene_options size of a scene, and seed of the first one: each other scene adds 1
/// @param batch number of scenes in a measured run
/// @return the different scenes, at least one scene and at most batch
/// @throws std::bad_alloc if there is not enough memory
std::vector<Boxes> make_scenes(SceneOptions scene_options, const int batch) {
    const int count = std::clamp(DIFFERENT_BOXES / scene_options.boxes, 1, batch);
    std::vector<Boxes> scenes;
    for (int i = 0; i < count; i++) {
        scenes.push_back(to_soa(make_scene(scene_options).boxes));
        scene_options.seed++;
    }
    return scenes;
}

/// Checks that every version keeps the same boxes as the sequential one, in the same order.
/// @param scenes the different scenes
/// @param configurations the versions
/// @param batch number of scenes in a measured run
/// @return number of boxes that each version must keep in the whole batch
/// @throws std::runtime_error if a result is different
/// @throws std::bad_alloc if there is not enough memory
long long check_results(const std::vector<Boxes> &scenes,
                        const std::vector<Configuration> &configurations, const int batch) {
    const int count = scenes.size();
    long long kept = 0;
    for (int s = 0; s < count; s++) {
        const std::vector<int> expected = greedy_seq_soa(scenes[s], THRESHOLD);
        for (const Configuration &configuration: configurations) {
            set_threads(configuration.threads);
            if (greedy_matrix_omp_soa(scenes[s], THRESHOLD, configuration.read_order) != expected)
                throw std::runtime_error(std::string(configuration.order_name) + ": wrong boxes");
        }
        // The scenes are repeated in turn: the first ones can have one run more than the others.
        const int runs = batch / count + (s < batch % count ? 1 : 0);
        kept += expected.size() * runs;
    }
    return kept;
}

/// Runs one version on a batch. This is the measured part: the whole algorithm, sorting included.
/// @param scenes the different scenes, repeated in turn until the batch is complete
/// @param read_order how the matrix is read
/// @param batch number of scenes to elaborate
/// @param read_s the time spent reading the matrix is added here, in seconds
/// @return number of boxes kept in the whole batch
/// @throws std::bad_alloc if there is not enough memory
long long run_batch(const std::vector<Boxes> &scenes, const ReadOrder read_order, const int batch,
                    double &read_s) {
    long long kept = 0;
    for (int i = 0; i < batch; i++) {
        const Boxes &scene = scenes[i % scenes.size()];
        kept += greedy_matrix_omp_soa(scene, THRESHOLD, read_order, &read_s).size();
    }
    return kept;
}

/// Measures all the versions, writes the CSV file if one is given and prints the times.
/// @param argc number of arguments, as in main
/// @param argv the arguments, as in main
/// @throws std::exception for a wrong option, for a build or a CSV file that cannot be used and
///         for a wrong result
void run(const int argc, char** argv) {
    const Options options(
        argc, argv,
        {{"boxes", "10000"}, {"batch", "1"}, {"reps", "10"}, {"seed", "1"}, {"csv", ""}});
    SceneOptions scene_options;
    scene_options.boxes = options.integer("boxes");
    scene_options.seed = options.integer("seed");
    const int batch = options.integer("batch");
    const int repetitions = options.integer("reps");
    std::optional<CsvWriter> csv = open_csv(options.text("csv"));

    // The two orders of the same number of threads are next to each other: see the end.
    std::vector<Configuration> configurations = {{1, ReadOrder::ROWS, "rows", {}, {}},
                                                 {1, ReadOrder::COLUMNS, "columns", {}, {}},
                                                 {4, ReadOrder::ROWS, "rows", {}, {}},
                                                 {4, ReadOrder::COLUMNS, "columns", {}, {}}};
    // The first rows of the matrix have more pairs than the last ones, so equal parts would not
    // have the same cost.
    set_schedule({"dynamic", 16});
    const Schedule schedule = get_schedule();
    const std::vector<Boxes> scenes = make_scenes(scene_options, batch);
    const long long expected_kept = check_results(scenes, configurations, batch);
    const double kept_per_scene = static_cast<double>(expected_kept) / batch;

    const int count = configurations.size();
    // Every round runs all the versions. The first rounds are warm-up.
    for (int round = 0; round < WARMUP_RUNS + repetitions; round++) {
        for (int i = 0; i < count; i++) {
            // The order changes at every round, so that no version always runs first.
            Configuration &configuration = configurations[(round + i) % count];
            const int actual = set_threads(configuration.threads);
            // Every version starts from the same state: the threads of the previous one sleep,
            // and one scene that is not recorded has already used the memory.
            let_threads_sleep();
            double read_s = 0.0;
            run_batch(scenes, configuration.read_order, 1, read_s);

            read_s = 0.0;
            long long kept = 0;
            const RunTime time = time_run(
                [&] { kept = run_batch(scenes, configuration.read_order, batch, read_s); });
            if (kept != expected_kept) {
                throw std::runtime_error(std::string(configuration.order_name) +
                                         ": wrong number of boxes");
            }
            if (round < WARMUP_RUNS) continue;
            configuration.wall_s.push_back(time.wall_s);
            configuration.read_s.push_back(read_s);
            if (csv) {
                csv->write({{"exp", "X13"},
                            {"variant", "greedy_matrix_omp_soa"},
                            {"problem", "nms"},
                            {"n_or_size", std::to_string(scene_options.boxes)},
                            {"classes", std::to_string(scene_options.classes)},
                            {"batch", std::to_string(batch)},
                            {"nt", to_text(THRESHOLD)},
                            {"p_req", std::to_string(configuration.threads)},
                            {"p_actual", std::to_string(actual)},
                            {"schedule_req", "dynamic"},
                            {"schedule_eff", schedule.kind},
                            {"chunk", std::to_string(schedule.chunk)},
                            {"layout", "soa"},
                            {"order", configuration.order_name},
                            {"dataset", "synthetic"},
                            {"seed", std::to_string(scene_options.seed)},
                            {"rep", std::to_string(round - WARMUP_RUNS)},
                            {"wall_s", to_text(time.wall_s)},
                            {"cpu_s", to_text(time.cpu_s)},
                            {"t_serial_s", to_text(read_s)},
                            {"kept", to_text(kept_per_scene)},
                            {"diff", "0"}}); // checked above: otherwise the program stops
            }
        }
    }

    std::printf("build %s, %s\n", BUILD_NAME, COMPILER_NAME);
    std::printf("%d scenes of %d boxes in a run (%zu different), %.1f boxes kept in a scene\n",
                batch, scene_options.boxes, scenes.size(), kept_per_scene);
    // The ratios divide the time by columns by the time by rows, with the same threads.
    std::printf("%2s %-8s %10s %24s %6s %7s %14s %6s %7s\n", "P", "order", "median s", "95% CI s",
                "CV %", "ratio", "read ms/scene", "CV %", "ratio");
    for (int i = 0; i < count; i++) {
        const Configuration &configuration = configurations[i];
        const Configuration &rows = configurations[i - i % 2];
        const Stats wall = summarize(configuration.wall_s);
        const Stats read = summarize(configuration.read_s);
        std::printf("%2d %-8s %10.3f   [%9.3f, %9.3f] %6.1f %7.2f %14.4f %6.1f %7.2f\n",
                    configuration.threads, configuration.order_name, wall.median, wall.ci_low,
                    wall.ci_high, wall.cv * 100.0, wall.median / summarize(rows.wall_s).median,
                    read.median * 1e3 / batch, read.cv * 100.0,
                    read.median / summarize(rows.read_s).median);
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
        std::fprintf(stderr, "nms_matrix: %s\n", error.what());
        return 1;
    }
    return 0;
}
