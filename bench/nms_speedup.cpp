// Speedup of the exact parallel versions of NMS with 1, 2, 4, ... threads: experiment X5, or X6 if
// the threshold is not 50, or X12 in the novec build, which measures the effect of SIMD.
// Usage: nms_speedup [--group inner|blocks|matrix|soft] [--boxes N] [--batch B] [--reps R]
//                    [--threshold T] [--max-threads P] [--seed S] [--csv FILE]
// One execution measures one group of versions, always together with its sequential reference.
// The groups are separate because their times are very different, so each one needs its own batch.
// One measured run elaborates B scenes of N boxes. Without --csv the times are only printed.
// T is the largest IoU allowed between two kept boxes, in hundredths: 50 means 0.5. The group soft
// does not use it and accepts only 50.
// The group matrix needs N * N / 8 bytes: 1.25 GB with 100 000 boxes.

#include <cstdio>
#include <exception>
#include <functional>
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
#include "nms/greedy_omp.hpp"
#include "nms/scene.hpp"
#include "nms/soft_omp.hpp"
#include "scenes.hpp"

// Boxes in a block. In experiment X9, with 100 000 boxes, this size has the shortest median time
// with 4 threads, the number of physical cores.
constexpr int BLOCK = 256;

// One version of NMS.
struct Version {
    const char* name; // in the CSV file; _sort means that the threads also share the sorting
    std::function<std::vector<int>(const Boxes &)> nms;
};

// The versions that are measured together.
struct Group {
    Schedule schedule;             // of the parallel loops
    std::vector<Version> versions; // the first one is the sequential reference
};

// A version with a number of threads, and its times.
struct Configuration {
    Version version;
    int threads;
    std::vector<double> wall_s; // one value for each measured run
};

/// Lists the versions of a group.
/// @param name name of the group: inner, blocks, matrix or soft
/// @param threshold largest IoU allowed between two kept boxes. Soft-NMS uses its default options
///        instead
/// @return the versions and their schedule
/// @throws std::invalid_argument if the group does not exist
Group make_group(const std::string &name, const float threshold) {
    const Version greedy = {"greedy_seq_soa",
                            [=](const Boxes &boxes) { return greedy_seq_soa(boxes, threshold); }};
    // Equal parts for the threads, because all the iterations of a loop have the same cost.
    const Schedule equal_parts = {"static", 0};
    if (name == "inner") {
        return {equal_parts,
                {greedy,
                 {"greedy_omp_soa",
                  [=](const Boxes &boxes) { return greedy_omp_soa(boxes, threshold); }}}};
    }
    if (name == "blocks") {
        return {equal_parts,
                {greedy,
                 {"greedy_blocks_omp_soa",
                  [=](const Boxes &boxes) {
                      return greedy_blocks_omp_soa(boxes, threshold, BLOCK);
                  }},
                 {"greedy_blocks_omp_soa_sort",
                  [=](const Boxes &boxes) {
                      return greedy_blocks_omp_soa(boxes, threshold, BLOCK, nullptr, true);
                  }}}};
    }
    if (name == "matrix") {
        // The first rows of the matrix have more pairs than the last ones: see nms_matrix.cpp.
        return {{"dynamic", 16},
                {greedy,
                 {"greedy_matrix_omp_soa",
                  [=](const Boxes &boxes) {
                      return greedy_matrix_omp_soa(boxes, threshold, ReadOrder::ROWS);
                  }}}};
    }
    if (name == "soft") {
        return {equal_parts,
                {{"soft_seq_soa",
                  [](const Boxes &boxes) {
                      return positions_of(soft_seq_soa(boxes, SoftOptions()));
                  }},
                 {"soft_omp_soa",
                  [](const Boxes &boxes) {
                      return positions_of(soft_omp_soa(boxes, SoftOptions()));
                  }}}};
    }
    throw std::invalid_argument("unknown group '" + name + "'");
}

/// Lists what to measure: the sequential reference, then every parallel version with 1, 2, 4, ...
/// threads.
/// @param versions the versions of a group
/// @param max_threads largest number of threads
/// @return the configurations: the first one is the reference
std::vector<Configuration> make_configurations(const std::vector<Version> &versions,
                                               const int max_threads) {
    std::vector<Configuration> configurations = {{versions[0], 1, {}}};
    for (std::size_t v = 1; v < versions.size(); v++) {
        for (int threads = 1; threads <= max_threads; threads *= 2)
            configurations.push_back({versions[v], threads, {}});
    }
    return configurations;
}

/// Runs one version on a batch. This is the measured part: the whole algorithm, sorting included.
/// @param version the version to run
/// @param scenes the different scenes, repeated in turn until the batch is complete
/// @param batch number of scenes to elaborate
/// @return number of boxes kept in the whole batch
/// @throws std::bad_alloc if there is not enough memory
long long run_batch(const Version &version, const std::vector<Boxes> &scenes, const int batch) {
    long long kept = 0;
    for (int i = 0; i < batch; i++)
        kept += version.nms(scenes[i % scenes.size()]).size();
    return kept;
}

/// Checks that every configuration keeps the same boxes as the reference, in the same order.
/// @param configurations what to check: the first one is the reference
/// @param scenes the different scenes
/// @throws std::runtime_error if a result is different
/// @throws std::bad_alloc if there is not enough memory
void check_results(const std::vector<Configuration> &configurations,
                   const std::vector<Boxes> &scenes) {
    std::vector<std::vector<int>> expected;
    for (const Boxes &scene: scenes)
        expected.push_back(configurations[0].version.nms(scene));

    for (const Configuration &configuration: configurations) {
        set_threads(configuration.threads);
        for (std::size_t s = 0; s < scenes.size(); s++) {
            if (configuration.version.nms(scenes[s]) != expected[s])
                throw std::runtime_error(std::string(configuration.version.name) + ": wrong boxes");
        }
    }
}

/// Prints the times and the speedups.
/// @param configurations the configurations with their times: the first one is the reference
void print_results(const std::vector<Configuration> &configurations) {
    const double sequential = summarize(configurations[0].wall_s).median;
    double one_thread = sequential; // time of the same version with one thread
    // S is the speedup over the sequential reference, S1 over the same version with one thread,
    // and E is the efficiency S / P.
    std::printf("%-26s %2s %10s %24s %6s %6s %6s %6s\n", "variant", "P", "median s", "95% CI s",
                "CV %", "S", "S1", "E");
    for (const Configuration &configuration: configurations) {
        const Stats stats = summarize(configuration.wall_s);
        // The configurations of a version start from one thread.
        if (configuration.threads == 1) one_thread = stats.median;
        const double speedup = sequential / stats.median;
        std::printf("%-26s %2d %10.3f   [%9.3f, %9.3f] %6.1f %6.2f %6.2f %6.2f\n",
                    configuration.version.name, configuration.threads, stats.median, stats.ci_low,
                    stats.ci_high, stats.cv * 100.0, speedup, one_thread / stats.median,
                    speedup / configuration.threads);
    }
}

/// Measures a group of versions, writes the CSV file if one is given and prints the times.
/// @param argc number of arguments, as in main
/// @param argv the arguments, as in main
/// @throws std::exception for a wrong option, for a build or a CSV file that cannot be used and
///         for a wrong result
void run(const int argc, char** argv) {
    const Options options(argc, argv,
                          {{"group", "inner"},
                           {"boxes", "10000"},
                           {"batch", "1"},
                           {"reps", "10"},
                           {"threshold", "50"},
                           {"max-threads", "32"},
                           {"seed", "1"},
                           {"csv", ""}});
    const std::string group_name = options.text("group");
    const int threshold = options.integer("threshold");
    if (threshold > 100) throw std::invalid_argument("the threshold must be at most 100");
    if (group_name == "soft" && threshold != 50)
        throw std::invalid_argument("the group soft has no threshold: only 50 is accepted");
    const Group group = make_group(group_name, threshold / 100.0f);
    SceneOptions scene_options;
    scene_options.boxes = options.integer("boxes");
    scene_options.seed = options.integer("seed");
    const int batch = options.integer("batch");
    const int repetitions = options.integer("reps");
    std::vector<Configuration> configurations =
        make_configurations(group.versions, options.integer("max-threads"));
    std::optional<CsvWriter> csv = open_csv(options.text("csv"));

    set_schedule(group.schedule);
    const Schedule schedule = get_schedule();
    const std::vector<Boxes> scenes =
        make_scenes(scene_options, count_different_scenes(scene_options.boxes, batch));
    check_results(configurations, scenes);
    // The reference gives the number of boxes that every run must keep.
    const long long expected_kept = run_batch(group.versions[0], scenes, batch);
    const double kept_per_scene = static_cast<double>(expected_kept) / batch;

    std::string experiment = threshold == 50 ? "X5" : "X6";
    if (BUILD_NAME != std::string("vec")) experiment = "X12";
    // Common to all the rows of the CSV file.
    CsvRow common = {{"exp", experiment},
                     {"problem", "nms"},
                     {"n_or_size", std::to_string(scene_options.boxes)},
                     {"classes", std::to_string(scene_options.classes)},
                     {"batch", std::to_string(batch)},
                     {"layout", "soa"},
                     {"dataset", "synthetic"},
                     {"seed", std::to_string(scene_options.seed)},
                     {"kept", to_text(kept_per_scene)},
                     {"diff", "0"}}; // checked above: otherwise the program stops
    // Soft-NMS with the default options has no threshold.
    if (group_name != "soft") common["nt"] = to_text(threshold / 100.0);

    const int count = configurations.size();
    // Every round runs all the configurations. The first rounds are warm-up.
    for (int round = 0; round < WARMUP_RUNS + repetitions; round++) {
        for (int i = 0; i < count; i++) {
            // The order changes at every round, so that no configuration always runs first.
            const int index = (round + i) % count;
            Configuration &configuration = configurations[index];
            const Version &version = configuration.version;
            const int actual = set_threads(configuration.threads);
            // Every configuration starts from the same state: the threads of the previous one
            // sleep, and one scene that is not recorded has already used the memory.
            let_threads_sleep();
            run_batch(version, scenes, 1);

            long long kept = 0;
            const RunTime time = time_run([&] { kept = run_batch(version, scenes, batch); });
            if (kept != expected_kept)
                throw std::runtime_error(std::string(version.name) + ": wrong number of boxes");
            if (round < WARMUP_RUNS) continue;
            configuration.wall_s.push_back(time.wall_s);
            if (!csv) continue;

            CsvRow row = common;
            row["variant"] = version.name;
            row["p_req"] = std::to_string(configuration.threads);
            row["p_actual"] = std::to_string(actual);
            row["rep"] = std::to_string(round - WARMUP_RUNS);
            row["wall_s"] = to_text(time.wall_s);
            row["cpu_s"] = to_text(time.cpu_s);
            if (index > 0) { // these columns are empty for the sequential reference
                row["schedule_req"] = group.schedule.kind;
                row["schedule_eff"] = schedule.kind;
                row["chunk"] = std::to_string(schedule.chunk);
                if (group_name == "blocks") row["block"] = std::to_string(BLOCK);
                if (group_name == "matrix") row["order"] = "rows";
            }
            csv->write(row);
        }
    }

    std::printf("build %s, %s\n", BUILD_NAME, COMPILER_NAME);
    std::printf("%d scenes of %d boxes in a run (%zu different), %.1f boxes kept in a scene\n",
                batch, scene_options.boxes, scenes.size(), kept_per_scene);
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
        std::fprintf(stderr, "nms_speedup: %s\n", error.what());
        return 1;
    }
    return 0;
}
