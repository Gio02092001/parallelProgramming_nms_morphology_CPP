// Weak scaling of NMS (experiment X15): with P threads the work is P times that of one thread, so
// the ideal time is constant.
// Usage: nms_weak [--group images|scene] [--boxes N] [--batch B] [--reps R] [--max-threads P]
//                 [--seed S] [--csv FILE]
// images: the threads share B * P images of N boxes, and each thread elaborates whole images. B is
//         rounded down to a multiple of the number of different images.
// scene: the threads share the boxes of one scene after the other, B scenes of N * sqrt(P) boxes.
//        The density of the boxes is constant, so the comparisons between blocks grow as the
//        square of their number. The other parts grow less, so the work is not exactly P times
//        that of one thread.
// The scaled speedup S is the time of the same program with one thread, for the same work, divided
// by the time with P threads. The first is computed from the time of a scene, because to measure it
// would take P times longer.
// Gustafson's law gives P + (1 - P) * alpha, where alpha is the share of the parallel time spent
// in the sequential parts, measured here in each run. Without --csv the times are only printed.

#include <algorithm>
#include <cmath>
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
#include "nms/greedy.hpp"
#include "nms/greedy_omp.hpp"
#include "nms/images_omp.hpp"
#include "nms/scene.hpp"
#include "scenes.hpp"

// Largest IoU allowed between two kept boxes.
constexpr float THRESHOLD = 0.5f;

// Boxes in a block, as in nms_speedup.cpp.
constexpr int BLOCK = 256;

/// Runs the version where the threads share the images.
/// @param scenes the images, elaborated together in one parallel region
/// @param batch number of images to elaborate, a multiple of those in scenes
/// @param serial_s the time outside the work of the slowest thread is added here, in seconds. It
///        also includes the start and the end of the region, so it is not less than the time of the
///        sequential parts
/// @return number of boxes kept in the whole batch
long long run_images(const std::vector<Boxes> &scenes, const int batch, double &serial_s) {
    ThreadTimes times(omp_get_max_threads());
    long long kept = 0;
    for (int done = 0; done < batch; done += scenes.size()) {
        const double start = wall_time();
        for (const std::vector<int> &kept_of_image:
             greedy_images_omp_soa(scenes, THRESHOLD, &times))
            kept += kept_of_image.size();
        serial_s += wall_time() - start - times.max();
        times.reset();
    }
    return kept;
}

/// Runs the version where the threads share the boxes of a scene, in blocks.
/// @param scenes the different scenes, repeated in turn until the batch is complete
/// @param batch number of scenes to elaborate
/// @param serial_s the time of the sequential parts is added here, in seconds: sorting, copy of the
///        sorted boxes and, in each block, the part done by one thread
/// @return number of boxes kept in the whole batch
long long run_scene(const std::vector<Boxes> &scenes, const int batch, double &serial_s) {
    long long kept = 0;
    double region_s = 0.0;
    const double start = wall_time();
    for (int i = 0; i < batch; i++) {
        kept += greedy_blocks_omp_soa(scenes[i % scenes.size()], THRESHOLD, BLOCK, &serial_s, false,
                                      &region_s)
                    .size();
    }
    serial_s += wall_time() - start - region_s;
    return kept;
}

// What to measure, and its results.
struct Configuration {
    const char* name; // in the CSV file
    long long (*run)(const std::vector<Boxes> &scenes, int batch, double &serial_s);
    int reference; // index of the configuration with one thread and scenes of the same size
    int threads;
    int boxes; // in a scene
    std::vector<Boxes> scenes;
    int batch;                       // scenes elaborated in a measured run
    long long kept = 0;              // boxes that a measured run must keep
    std::vector<double> wall_s = {}; // one value for each measured run
    std::vector<double> alpha = {};  // the same
};

/// Lists the configurations of the group images, with 1, 2, 4, ... threads. Each thread has a copy
/// of the same images, so the work is exactly P times larger.
/// @param options size of an image, and seed
/// @param batch number of images for each thread. It is rounded down to a multiple of the number of
///        different images
/// @param max_threads largest number of threads
/// @return the configurations, not measured yet
std::vector<Configuration> make_images(const SceneOptions &options, int batch,
                                       const int max_threads) {
    const std::vector<Boxes> images =
        make_scenes(options, count_different_scenes(options.boxes, batch));
    batch -= batch % images.size();
    std::vector<Configuration> configurations;
    for (int threads = 1; threads <= max_threads; threads *= 2) {
        std::vector<Boxes> copies;
        for (int t = 0; t < threads; t++)
            copies.insert(copies.end(), images.begin(), images.end());
        configurations.push_back({"greedy_images_omp_soa", run_images, 0, threads, options.boxes,
                                  copies, batch * threads});
    }
    return configurations;
}

/// Lists the configurations of the group scene, with 1, 2, 4, ... threads. Before each one with
/// more threads there is its reference, one thread on scenes of the same size.
/// @param options size of a scene for one thread, and seed
/// @param batch number of scenes. A reference elaborates batch / P of them, at least 1, because
///        each one needs about P times more work
/// @param max_threads largest number of threads
/// @return the configurations, not measured yet
std::vector<Configuration> make_scene_sizes(const SceneOptions &options, const int batch,
                                            const int max_threads) {
    std::vector<Configuration> configurations;
    for (int threads = 1; threads <= max_threads; threads *= 2) {
        SceneOptions larger = options;
        larger.boxes = std::lround(options.boxes * std::sqrt(threads));
        // The different scenes are not more than those of the reference: otherwise the two times
        // would come from different scenes.
        const int reference_batch = std::max(1, batch / threads);
        const std::vector<Boxes> scenes =
            make_scenes(larger, count_different_scenes(larger.boxes, reference_batch));
        const int reference = configurations.size();
        configurations.push_back({"greedy_blocks_omp_soa", run_scene, reference, 1, larger.boxes,
                                  scenes, reference_batch});
        if (threads == 1) continue; // it is its own reference
        configurations.push_back({"greedy_blocks_omp_soa", run_scene, reference, threads,
                                  larger.boxes, scenes, batch});
    }
    return configurations;
}

/// Checks that every configuration keeps the same boxes as the sequential version, in the same
/// order, and records how many a measured run must keep.
/// @param group images or scene
/// @param configurations what to check: kept is filled
/// @throws std::runtime_error if a result is different
void check_results(const std::string &group, std::vector<Configuration> &configurations) {
    for (Configuration &configuration: configurations) {
        set_threads(configuration.threads);
        std::vector<std::vector<int>> expected;
        std::vector<std::vector<int>> results;
        for (const Boxes &scene: configuration.scenes) {
            expected.push_back(greedy_seq_soa(scene, THRESHOLD));
            if (group == "scene")
                results.push_back(greedy_blocks_omp_soa(scene, THRESHOLD, BLOCK));
        }
        if (group == "images")
            results = greedy_images_omp_soa(configuration.scenes, THRESHOLD);
        if (results != expected)
            throw std::runtime_error(std::string(configuration.name) + ": wrong boxes");
        for (int i = 0; i < configuration.batch; i++)
            configuration.kept += expected[i % expected.size()].size();
    }
}

/// Prints the times, the scaled speedup and the one of Gustafson's law.
/// @param configurations the configurations with their times
void print_results(const std::vector<Configuration> &configurations) {
    std::printf("%-22s %2s %6s %7s %10s %24s %6s %8s %6s %9s\n", "variant", "P", "boxes", "scenes",
                "median s", "95% CI s", "CV %", "alpha %", "S", "Gustafson");
    for (const Configuration &configuration: configurations) {
        const Stats stats = summarize(configuration.wall_s);
        const Configuration &reference = configurations[configuration.reference];
        const double scene_s = summarize(reference.wall_s).median / reference.batch;
        const double alpha = summarize(configuration.alpha).median;
        const int threads = configuration.threads;
        std::printf("%-22s %2d %6d %7d %10.3f   [%9.3f, %9.3f] %6.1f %8.3f %6.2f %9.2f\n",
                    configuration.name, threads, configuration.boxes, configuration.batch,
                    stats.median, stats.ci_low, stats.ci_high, stats.cv * 100.0, alpha * 100.0,
                    scene_s * configuration.batch / stats.median, threads + (1 - threads) * alpha);
    }
}

/// Measures a group, writes the CSV file if one is given and prints the times.
/// @param argc number of arguments, as in main
/// @param argv the arguments, as in main
/// @throws std::exception for a wrong option, for a build or a CSV file that cannot be used and
///         for a wrong result
void run(const int argc, char** argv) {
    const Options options(argc, argv,
                          {{"group", "images"},
                           {"boxes", "2000"},
                           {"batch", "50"},
                           {"reps", "10"},
                           {"max-threads", "32"},
                           {"seed", "1"},
                           {"csv", ""}});
    const std::string group = options.text("group");
    if (group != "images" && group != "scene")
        throw std::invalid_argument("unknown group '" + group + "'");
    SceneOptions scene_options;
    scene_options.boxes = options.integer("boxes");
    scene_options.seed = options.integer("seed");
    const int batch = options.integer("batch");
    const int repetitions = options.integer("reps");
    const int max_threads = options.integer("max-threads");
    std::optional<CsvWriter> csv = open_csv(options.text("csv"));

    std::vector<Configuration> configurations =
        group == "images" ? make_images(scene_options, batch, max_threads)
                          : make_scene_sizes(scene_options, batch, max_threads);
    // Equal parts for the threads: in weak scaling the work of a thread is fixed.
    set_schedule({"static", 0});
    check_results(group, configurations);

    const int count = configurations.size();
    // Every round runs all the configurations. The first rounds are warm-up.
    for (int round = 0; round < WARMUP_RUNS + repetitions; round++) {
        for (int i = 0; i < count; i++) {
            // The order changes at every round, so that no configuration always runs first.
            Configuration &configuration = configurations[(round + i) % count];
            const int actual = set_threads(configuration.threads);
            const Schedule schedule = get_schedule();
            // Every configuration starts from the same state: the threads of the previous one
            // sleep, and each scene, elaborated once without recording, is already in use.
            let_threads_sleep();
            double serial_s = 0.0;
            configuration.run(configuration.scenes, configuration.scenes.size(), serial_s);

            serial_s = 0.0;
            long long kept = 0;
            const RunTime time = time_run([&] {
                kept = configuration.run(configuration.scenes, configuration.batch, serial_s);
            });
            if (kept != configuration.kept)
                throw std::runtime_error(std::string(configuration.name) +
                                         ": wrong number of boxes");
            if (round < WARMUP_RUNS) continue;
            configuration.wall_s.push_back(time.wall_s);
            configuration.alpha.push_back(serial_s / time.wall_s);
            if (!csv) continue;

            CsvRow row = {{"exp", "X15"},
                          {"variant", configuration.name},
                          {"problem", "nms"},
                          {"n_or_size", std::to_string(configuration.boxes)},
                          {"classes", std::to_string(scene_options.classes)},
                          {"batch", std::to_string(configuration.batch)},
                          {"nt", to_text(THRESHOLD)},
                          {"p_req", std::to_string(configuration.threads)},
                          {"p_actual", std::to_string(actual)},
                          {"schedule_req", "static"},
                          {"schedule_eff", schedule.kind},
                          {"chunk", std::to_string(schedule.chunk)},
                          {"layout", "soa"},
                          {"dataset", "synthetic"},
                          {"seed", std::to_string(scene_options.seed)},
                          {"rep", std::to_string(round - WARMUP_RUNS)},
                          {"wall_s", to_text(time.wall_s)},
                          {"cpu_s", to_text(time.cpu_s)},
                          {"t_serial_s", to_text(serial_s)},
                          {"kept", to_text(static_cast<double>(kept) / configuration.batch)},
                          {"diff", "0"}}; // checked above: otherwise the program stops
            if (group == "scene") row["block"] = std::to_string(BLOCK);
            csv->write(row);
        }
    }

    std::printf("build %s, %s, group %s\n", BUILD_NAME, COMPILER_NAME, group.c_str());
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
        std::fprintf(stderr, "nms_weak: %s\n", error.what());
        return 1;
    }
    return 0;
}
