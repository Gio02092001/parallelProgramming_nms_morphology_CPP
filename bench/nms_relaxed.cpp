// Times of the versions of NMS whose result can differ from the sequential one (experiment X5).
// nms_quality measures the quality of the same versions, except matrix_seq_soa, on the same scenes:
// the names in the column variant and the columns block, schedule_req, schedule_eff and chunk are
// the same in the two CSV files.
// Usage: nms_relaxed [--group optimistic|grid|matrix_nms] [--boxes N] [--batch B] [--reps R]
//                    [--threads P] [--seed S] [--csv FILE]
// One execution measures one group of versions, always together with its sequential reference.
// Each parallel version runs with 1 and with P threads. One thread is needed because these versions
// also do a different work: the grid, for example, compares a box only with those of its cell or,
// with the halo, more than once, because several cells can read the same box.
// One measured run elaborates B scenes of N boxes. With 10 000 boxes there are 10 different scenes,
// so B should be a multiple of 10. Without --csv the times are only printed.

#include <cstdio>
#include <exception>
#include <functional>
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
#include "nms/boxes.hpp"
#include "nms/greedy.hpp"
#include "nms/grid_omp.hpp"
#include "nms/optimistic_omp.hpp"
#include "nms/order.hpp"
#include "nms/scene.hpp"
#include "nms/soft.hpp"
#include "nms/soft_omp.hpp"
#include "scenes.hpp"

// Largest IoU allowed between two kept boxes. Soft-NMS and Matrix NMS do not use it.
constexpr float THRESHOLD = 0.5f;

// What must be true for the result of a version.
enum class Check {
    SEQUENTIAL,   // nothing: a sequential version is the reference of the versions after it
    EXACT,        // the same boxes as the last sequential version before it
    SAME_BOXES,   // the same boxes with every number of threads: they can differ from the reference
    VALID_RESULT, // with one thread as EXACT. With more threads the result can change at every
                  // run, but valid_result must be true
};

// One version of NMS with its options.
struct Version {
    std::string name; // in the CSV file
    std::function<std::vector<int>(const Boxes &)> nms;
    Check check;
    Schedule schedule; // of the parallel loops; the sequential versions do not use it
    int side = 0;      // side of a grid cell in pixels, or 0 without a grid
};

// A version with a number of threads, and its results.
struct Configuration {
    Version version;
    int threads;
    long long kept = 0;              // boxes kept in the last run of a batch
    std::vector<double> wall_s = {}; // one time for each measured run
};

/// Lists the versions of a group.
/// @param group name of the group: optimistic, grid or matrix_nms
/// @return the versions: the first one is sequential, and the speedups refer to it
/// @throws std::invalid_argument if the group does not exist
std::vector<Version> make_versions(const std::string &group) {
    const Schedule equal_parts = {"static", 0};
    const Schedule one_by_one = {"dynamic", 1};
    const Version greedy = {"greedy_seq_soa",
                            [](const Boxes &boxes) { return greedy_seq_soa(boxes, THRESHOLD); },
                            Check::SEQUENTIAL, equal_parts};
    if (group == "optimistic") {
        std::vector<Version> versions = {greedy};
        // The schedule changes both the time and the result.
        for (const Schedule &schedule: {equal_parts, one_by_one}) {
            versions.push_back({"optimistic_omp_soa",
                                [](const Boxes &boxes) {
                                    return optimistic_omp_soa(boxes, THRESHOLD);
                                },
                                Check::VALID_RESULT, schedule});
        }
        return versions;
    }
    if (group == "grid") {
        std::vector<Version> versions = {greedy};
        for (const auto &[name, border]: {std::pair("grid_omp_soa_none", Border::NONE),
                                          std::pair("grid_omp_soa_halo", Border::HALO),
                                          std::pair("grid_omp_soa_refine", Border::REFINE)}) {
            for (const int side: {64, 256, 1024}) {
                versions.push_back({name,
                                    [side, border = border](const Boxes &boxes) {
                                        return grid_omp_soa(boxes, THRESHOLD, side, border);
                                    },
                                    Check::SAME_BOXES, one_by_one, side});
            }
        }
        return versions;
    }
    if (group == "matrix_nms") {
        // Soft-NMS is the reference of the quality too. The time of matrix_seq_soa tells how much
        // of the speedup comes from the algorithm, before the threads.
        return {{"soft_seq_soa",
                 [](const Boxes &boxes) {
                     return positions_of(soft_seq_soa(boxes, SoftOptions()));
                 },
                 Check::SEQUENTIAL, equal_parts},
                {"matrix_seq_soa",
                 [](const Boxes &boxes) {
                     return positions_of(matrix_seq_soa(boxes, SoftOptions()));
                 },
                 Check::SEQUENTIAL, equal_parts},
                // Small chunks, because the last boxes need more work than the first ones.
                {"matrix_omp_soa",
                 [](const Boxes &boxes) {
                     return positions_of(matrix_omp_soa(boxes, SoftOptions()));
                 },
                 Check::EXACT,
                 {"dynamic", 16}}};
    }
    throw std::invalid_argument("unknown group '" + group + "'");
}

/// Lists what to measure: each sequential version once, each parallel one with 1 thread and then
/// with the given number.
/// @param versions the versions of a group
/// @param threads number of threads
/// @return the configurations, in the order of the versions
std::vector<Configuration> make_configurations(const std::vector<Version> &versions,
                                               const int threads) {
    std::vector<Configuration> configurations;
    for (const Version &version: versions) {
        configurations.push_back({version, 1});
        if (version.check != Check::SEQUENTIAL && threads > 1)
            configurations.push_back({version, threads});
    }
    return configurations;
}

/// Checks what the optimistic version guarantees with more than one thread: the best box is kept,
/// the kept boxes go from the highest score to the lowest and no two of them overlap too much. It
/// cannot see how many boxes are missing: nms_quality counts them.
/// @param scene the input of NMS, at least one box
/// @param kept the positions to check
/// @param greedy the positions kept by greedy NMS
/// @return true if the result is valid
/// @throws std::bad_alloc if there is not enough memory
bool valid_result(const Boxes &scene, const std::vector<int> &kept,
                  const std::vector<int> &greedy) {
    if (kept.empty() || kept[0] != greedy[0])
        return false;
    // Greedy NMS sorts the kept boxes and removes those that overlap too much with a better one.
    // If the result is valid, nothing changes.
    return arrange(kept, greedy_seq_soa(arrange(scene, kept), THRESHOLD)) == kept;
}

/// Runs every configuration once on each scene and checks the result, before the measurements.
/// @param configurations what to check, from make_configurations. The number of boxes that each one
///        keeps in a batch is written in kept
/// @param scenes the different scenes
/// @param batch number of scenes in a measured run
/// @throws std::runtime_error if a result is wrong
/// @throws std::bad_alloc if there is not enough memory
void check_results(std::vector<Configuration> &configurations, const std::vector<Boxes> &scenes,
                   const int batch) {
    // The kept boxes of each scene, to compare with those of the next configurations.
    std::vector<std::vector<int>> expected;
    for (Configuration &configuration: configurations) {
        const Version &version = configuration.version;
        set_threads(configuration.threads);
        set_schedule(version.schedule);
        std::vector<std::vector<int>> results;
        for (const Boxes &scene: scenes)
            results.push_back(version.nms(scene));

        // The result with one thread is the one that the other numbers of threads must give.
        const bool first = version.check == Check::SAME_BOXES && configuration.threads == 1;
        bool correct = true;
        if (version.check == Check::SEQUENTIAL || first) {
            expected = results;
        } else if (version.check == Check::VALID_RESULT && configuration.threads > 1) {
            for (std::size_t s = 0; s < scenes.size(); s++)
                correct = correct && valid_result(scenes[s], results[s], expected[s]);
        } else {
            correct = results == expected;
        }
        if (!correct) throw std::runtime_error(version.name + ": wrong boxes");

        for (int i = 0; i < batch; i++)
            configuration.kept += results[i % results.size()].size();
    }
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

/// Prints the times and the speedups.
/// @param configurations the configurations with their times: the first one is the reference
/// @param batch number of scenes in a measured run
void print_results(const std::vector<Configuration> &configurations, const int batch) {
    const double sequential = summarize(configurations[0].wall_s).median;
    double one_thread = sequential; // time of the same version with one thread
    // kept is the mean number of boxes kept in a scene, in the last run. S is the speedup over the
    // first version, S1 over the same version with one thread.
    std::printf("%-20s %-10s %5s %2s %8s %10s %24s %6s %6s %6s\n", "variant", "schedule", "side",
                "P", "kept", "median s", "95% CI s", "CV %", "S", "S1");
    for (const Configuration &configuration: configurations) {
        const Version &version = configuration.version;
        const Stats stats = summarize(configuration.wall_s);
        // The configurations of a version start from one thread.
        if (configuration.threads == 1) one_thread = stats.median;
        const std::string schedule =
            version.schedule.kind + "," + std::to_string(version.schedule.chunk);
        std::printf("%-20s %-10s %5d %2d %8.1f %10.3f   [%9.3f, %9.3f] %6.1f %6.2f %6.2f\n",
                    version.name.c_str(),
                    version.check == Check::SEQUENTIAL ? "" : schedule.c_str(), version.side,
                    configuration.threads, static_cast<double>(configuration.kept) / batch,
                    stats.median, stats.ci_low, stats.ci_high, stats.cv * 100.0,
                    sequential / stats.median, one_thread / stats.median);
    }
}

/// Measures a group of versions, writes the CSV file if one is given and prints the times.
/// @param argc number of arguments, as in main
/// @param argv the arguments, as in main
/// @throws std::exception for a wrong option, for a build or a CSV file that cannot be used and
///         for a wrong result
void run(const int argc, char** argv) {
    // As many threads as physical cores, as in nms_quality.
    const Options options(argc, argv,
                          {{"group", "optimistic"},
                           {"boxes", "10000"},
                           {"batch", "10"},
                           {"reps", "10"},
                           {"threads", "4"},
                           {"seed", "1"},
                           {"csv", ""}});
    const std::string group = options.text("group");
    SceneOptions scene_options;
    scene_options.boxes = options.integer("boxes");
    scene_options.seed = options.integer("seed");
    const int batch = options.integer("batch");
    const int repetitions = options.integer("reps");
    std::vector<Configuration> configurations =
        make_configurations(make_versions(group), options.integer("threads"));
    std::optional<CsvWriter> csv = open_csv(options.text("csv"));

    const std::vector<Boxes> scenes =
        make_scenes(scene_options, count_different_scenes(scene_options.boxes, batch));
    check_results(configurations, scenes, batch);

    // Common to all the rows of the CSV file.
    CsvRow common = {{"exp", "X5"},
                     {"problem", "nms"},
                     {"n_or_size", std::to_string(scene_options.boxes)},
                     {"classes", std::to_string(scene_options.classes)},
                     {"batch", std::to_string(batch)},
                     {"layout", "soa"},
                     {"dataset", "synthetic"},
                     {"seed", std::to_string(scene_options.seed)}};
    // Soft-NMS and Matrix NMS with the default options have no threshold.
    if (group != "matrix_nms") common["nt"] = to_text(THRESHOLD);

    const int count = configurations.size();
    // Every round runs all the configurations. The first rounds are warm-up.
    for (int round = 0; round < WARMUP_RUNS + repetitions; round++) {
        for (int i = 0; i < count; i++) {
            // The order changes at every round, so that no configuration always runs first.
            Configuration &configuration = configurations[(round + i) % count];
            const Version &version = configuration.version;
            const int actual = set_threads(configuration.threads);
            set_schedule(version.schedule);
            const Schedule schedule = get_schedule();
            // Every configuration starts from the same state: the threads of the previous one
            // sleep, and one scene that is not recorded has already used the memory.
            let_threads_sleep();
            run_batch(version, scenes, 1);

            long long kept = 0;
            const RunTime time = time_run([&] { kept = run_batch(version, scenes, batch); });
            // Only the optimistic version can keep a different number of boxes at each run.
            if (version.check != Check::VALID_RESULT && kept != configuration.kept)
                throw std::runtime_error(version.name + ": wrong number of boxes");
            configuration.kept = kept;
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
            row["kept"] = to_text(static_cast<double>(kept) / batch);
            // Empty for the versions that can differ from the sequential one: see nms_quality.
            if (version.check == Check::SEQUENTIAL || version.check == Check::EXACT)
                row["diff"] = "0"; // checked above: otherwise the program stops
            if (version.side > 0) row["block"] = std::to_string(version.side);
            if (version.check != Check::SEQUENTIAL) { // empty for the sequential versions
                row["schedule_req"] = version.schedule.kind;
                row["schedule_eff"] = schedule.kind;
                row["chunk"] = std::to_string(schedule.chunk);
            }
            csv->write(row);
        }
    }

    std::printf("build %s, %s\n", BUILD_NAME, COMPILER_NAME);
    std::printf("%d scenes of %d boxes in a run (%zu different)\n", batch, scene_options.boxes,
                scenes.size());
    print_results(configurations, batch);
}

/// Runs the benchmark and prints the error, if there is one.
/// @param argc number of arguments
/// @param argv name of the program and options, listed at the top of the file
/// @return 0, or 1 after an error
int main(int argc, char** argv) {
    try {
        run(argc, argv);
    } catch (const std::exception &error) {
        std::fprintf(stderr, "nms_relaxed: %s\n", error.what());
        return 1;
    }
    return 0;
}
