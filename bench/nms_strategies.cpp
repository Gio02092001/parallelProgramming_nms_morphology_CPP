// Two experiments on how to divide the work of NMS among the threads.
// X7 compares three strategies with 1, 2, 4, ... threads: the threads share the inner loop, the
// classes of an image or the images. Each strategy has its own sequential reference, because with
// the classes the result is different: a box suppresses only boxes of its own class.
// X8 compares the schedules of the loop on the classes, with 4 threads.
// Usage: nms_strategies [--exp X7|X8] [--boxes N] [--classes C] [--images I] [--passes B]
//                       [--reps R] [--max-threads P] [--seed S] [--csv FILE]
// One measured run elaborates I different images of N boxes, B times. The working time of each
// thread gives the load imbalance: slowest thread divided by the mean, 1 if they work equally.
// --max-threads is only for X7. Without --csv the times are only printed.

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
#include "nms/classes.hpp"
#include "nms/classes_omp.hpp"
#include "nms/greedy.hpp"
#include "nms/greedy_omp.hpp"
#include "nms/images_omp.hpp"
#include "nms/scene.hpp"
#include "scenes.hpp"

// Largest IoU allowed between two kept boxes.
constexpr float THRESHOLD = 0.5f;

// The kept boxes of each image.
using Results = std::vector<std::vector<int>>;

// Working time of the threads, in seconds. If a thread is the slowest on an image and another one
// on the next image, the total time of each thread would hide the imbalance. So the two values are
// computed after each call of a parallel version, and then added.
struct WorkingTime {
    double max_s = 0.0;  // of the slowest thread
    double mean_s = 0.0; // mean of the threads
};

/// Adds the times of the last call to the total and sets them to zero.
/// @param times time of each thread
/// @param total the total to update
void collect(ThreadTimes &times, WorkingTime &total) {
    total.max_s += times.max();
    total.mean_s += times.mean();
    times.reset();
}

/// Runs the sequential class-agnostic version, the reference of run_inner and run_images. The
/// other parameters are not used: all the versions need the same ones.
/// @param images the boxes of each image
/// @return the kept boxes of each image
Results run_seq(const std::vector<Boxes> &images, ThreadTimes &, WorkingTime &) {
    Results results;
    for (const Boxes &image: images)
        results.push_back(greedy_seq_soa(image, THRESHOLD));
    return results;
}

/// Runs the sequential class-specific version, the reference of run_classes. The other parameters
/// are not used.
/// @param images the boxes of each image
/// @return the kept boxes of each image
Results run_class_seq(const std::vector<Boxes> &images, ThreadTimes &, WorkingTime &) {
    Results results;
    for (const Boxes &image: images)
        results.push_back(greedy_class_seq_soa(image, THRESHOLD));
    return results;
}

/// Runs the version where the threads share the inner loop, on one image after the other.
/// @param images the boxes of each image
/// @param times time of each thread, zero at the start and at the end
/// @param total the working time of the threads is added here
/// @return the kept boxes of each image
Results run_inner(const std::vector<Boxes> &images, ThreadTimes &times, WorkingTime &total) {
    Results results;
    for (const Boxes &image: images) {
        results.push_back(greedy_omp_soa(image, THRESHOLD, false, &times));
        collect(times, total);
    }
    return results;
}

/// Runs the version where the threads share the classes, on one image after the other.
/// @param images the boxes of each image
/// @param times time of each thread, zero at the start and at the end
/// @param total the working time of the threads is added here
/// @return the kept boxes of each image
Results run_classes(const std::vector<Boxes> &images, ThreadTimes &times, WorkingTime &total) {
    Results results;
    for (const Boxes &image: images) {
        results.push_back(greedy_class_omp_soa(image, THRESHOLD, &times));
        collect(times, total);
    }
    return results;
}

/// Runs the version where the threads share the images.
/// @param images the boxes of each image
/// @param times time of each thread, zero at the start and at the end
/// @param total the working time of the threads is added here
/// @return the kept boxes of each image
Results run_images(const std::vector<Boxes> &images, ThreadTimes &times, WorkingTime &total) {
    const Results results = greedy_images_omp_soa(images, THRESHOLD, &times);
    collect(times, total);
    return results;
}

// One version of NMS.
struct Version {
    const char* name; // in the CSV file
    Results (*run)(const std::vector<Boxes> &images, ThreadTimes &times, WorkingTime &total);
};

const Version SEQ = {"greedy_seq_soa", run_seq};
const Version CLASS_SEQ = {"greedy_class_seq_soa", run_class_seq};
const Version INNER = {"greedy_omp_soa", run_inner};
const Version CLASSES = {"greedy_class_omp_soa", run_classes};
const Version IMAGES = {"greedy_images_omp_soa", run_images};

// What to measure, and its results.
struct Configuration {
    Version version;
    int reference; // index of its sequential reference; a reference has its own index
    int threads;
    Schedule schedule;             // the references do not use it
    long long kept;                // boxes kept in one pass on the images
    std::vector<double> wall_s;    // one value for each measured run
    std::vector<double> imbalance; // the same, empty for the references
};

/// Lists the configurations of X7: the two sequential references, then the three strategies with
/// 1, 2, 4, ... threads.
/// @param max_threads largest number of threads
/// @return the configurations, not measured yet
std::vector<Configuration> make_strategies(const int max_threads) {
    const Schedule equal_parts = {"static", 0};
    // One class or image at a time to the first free thread, because their costs are different.
    const Schedule one_by_one = {"dynamic", 1};
    std::vector<Configuration> configurations = {{SEQ, 0, 1, equal_parts, 0, {}, {}},
                                                 {CLASS_SEQ, 1, 1, equal_parts, 0, {}, {}}};
    for (int threads = 1; threads <= max_threads; threads *= 2) {
        configurations.push_back({INNER, 0, threads, equal_parts, 0, {}, {}});
        configurations.push_back({CLASSES, 1, threads, one_by_one, 0, {}, {}});
        configurations.push_back({IMAGES, 0, threads, one_by_one, 0, {}, {}});
    }
    return configurations;
}

/// Lists the configurations of X8: the sequential reference, then all the schedules with 4
/// threads, the number of physical cores.
/// @return the configurations, not measured yet
std::vector<Configuration> make_schedules() {
    const int threads = 4;
    const Schedule equal_parts = {"static", 0};
    // Only static has a different meaning without a chunk: equal parts. For dynamic and guided the
    // runtime then uses a chunk of 1, which is already in the list.
    std::vector<Configuration> configurations = {{CLASS_SEQ, 0, 1, equal_parts, 0, {}, {}},
                                                 {CLASSES, 0, threads, equal_parts, 0, {}, {}}};
    for (const char* kind: {"static", "dynamic", "guided"}) {
        // With 80 classes, a chunk of 64 would already leave two threads without work.
        for (const int chunk: {1, 4, 16})
            configurations.push_back({CLASSES, 0, threads, {kind, chunk}, 0, {}, {}});
    }
    return configurations;
}

/// Checks that every configuration keeps the same boxes as its reference, in the same order, and
/// records how many they are.
/// @param configurations what to check: kept is filled
/// @param images the boxes of each image
/// @throws std::runtime_error if a result is different
/// @throws std::bad_alloc if there is not enough memory
void check_results(std::vector<Configuration> &configurations, const std::vector<Boxes> &images) {
    std::vector<Results> expected; // of the references, which are the first configurations
    WorkingTime total;             // not used
    const int count = configurations.size();
    for (int i = 0; i < count; i++) {
        Configuration &configuration = configurations[i];
        ThreadTimes times(set_threads(configuration.threads));
        set_schedule(configuration.schedule);
        const Results results = configuration.version.run(images, times, total);
        if (configuration.reference == i)
            expected.push_back(results);
        else if (results != expected[configuration.reference])
            throw std::runtime_error(std::string(configuration.version.name) + ": wrong boxes");
        for (const std::vector<int> &kept_of_image: results)
            configuration.kept += kept_of_image.size();
    }
}

/// Prints the times, the speedup over the reference and the imbalance.
/// @param configurations the configurations with their times
void print_results(const std::vector<Configuration> &configurations) {
    std::printf("%-22s %2s %-11s %10s %24s %6s %6s %9s\n", "variant", "P", "schedule", "median s",
                "95% CI s", "CV %", "S", "imbalance");
    const int count = configurations.size();
    for (int i = 0; i < count; i++) {
        const Configuration &configuration = configurations[i];
        const Stats stats = summarize(configuration.wall_s);
        const double sequential = summarize(configurations[configuration.reference].wall_s).median;
        const bool parallel = configuration.reference != i;
        const std::string schedule =
            configuration.schedule.kind + "," + std::to_string(configuration.schedule.chunk);
        std::printf("%-22s %2d %-11s %10.3f   [%9.3f, %9.3f] %6.1f %6.2f",
                    configuration.version.name, configuration.threads,
                    parallel ? schedule.c_str() : "", stats.median, stats.ci_low, stats.ci_high,
                    stats.cv * 100.0, sequential / stats.median);
        if (parallel) std::printf(" %9.2f", summarize(configuration.imbalance).median);
        std::printf("\n");
    }
}

/// Measures all the configurations of an experiment, writes the CSV file if one is given and prints
/// the times.
/// @param argc number of arguments, as in main
/// @param argv the arguments, as in main
/// @throws std::exception for a wrong option, for a build or a CSV file that cannot be used and
///         for a wrong result
void run(const int argc, char** argv) {
    // 64 images can be divided equally among 1, 2, 4, ... 32 threads.
    const Options options(argc, argv,
                          {{"exp", "X7"},
                           {"boxes", "10000"},
                           {"classes", "80"},
                           {"images", "64"},
                           {"passes", "1"},
                           {"reps", "10"},
                           {"max-threads", "32"},
                           {"seed", "1"},
                           {"csv", ""}});
    const std::string experiment = options.text("exp");
    if (experiment != "X7" && experiment != "X8")
        throw std::invalid_argument("unknown experiment '" + experiment + "'");
    SceneOptions scene_options;
    scene_options.boxes = options.integer("boxes");
    scene_options.classes = options.integer("classes");
    scene_options.seed = options.integer("seed");
    const int image_count = options.integer("images");
    const int passes = options.integer("passes");
    const int repetitions = options.integer("reps");
    const int max_threads = options.integer("max-threads");
    std::vector<Configuration> configurations =
        experiment == "X7" ? make_strategies(max_threads) : make_schedules();
    std::optional<CsvWriter> csv = open_csv(options.text("csv"));

    const std::vector<Boxes> images = make_scenes(scene_options, image_count);
    check_results(configurations, images);

    // Common to all the rows of the CSV file.
    const CsvRow common = {{"exp", experiment},
                           {"problem", "nms"},
                           {"n_or_size", std::to_string(scene_options.boxes)},
                           {"classes", std::to_string(scene_options.classes)},
                           {"batch", std::to_string(image_count * passes)},
                           {"nt", to_text(THRESHOLD)},
                           {"layout", "soa"},
                           {"dataset", "synthetic"},
                           {"seed", std::to_string(scene_options.seed)},
                           {"diff", "0"}}; // checked above: otherwise the program stops

    const int count = configurations.size();
    // Every round runs all the configurations. The first rounds are warm-up.
    for (int round = 0; round < WARMUP_RUNS + repetitions; round++) {
        for (int i = 0; i < count; i++) {
            // The order changes at every round, so that no configuration always runs first.
            const int index = (round + i) % count;
            Configuration &configuration = configurations[index];
            const Version &version = configuration.version;
            const int actual = set_threads(configuration.threads);
            set_schedule(configuration.schedule);
            const Schedule schedule = get_schedule();
            ThreadTimes times(actual);
            // Every configuration starts from the same state: the threads of the previous one
            // sleep, and one pass that is not recorded has already used the memory.
            let_threads_sleep();
            WorkingTime total;
            version.run(images, times, total);

            total = WorkingTime();
            long long kept = 0;
            const RunTime time = time_run([&] {
                for (int pass = 0; pass < passes; pass++) {
                    for (const std::vector<int> &kept_of_image: version.run(images, times, total))
                        kept += kept_of_image.size();
                }
            });
            if (kept != configuration.kept * passes)
                throw std::runtime_error(std::string(version.name) + ": wrong number of boxes");
            if (round < WARMUP_RUNS) continue;
            const bool parallel = configuration.reference != index;
            configuration.wall_s.push_back(time.wall_s);
            if (parallel) configuration.imbalance.push_back(total.max_s / total.mean_s);
            if (!csv) continue;

            CsvRow row = common;
            row["variant"] = version.name;
            row["p_req"] = std::to_string(configuration.threads);
            row["p_actual"] = std::to_string(actual);
            row["rep"] = std::to_string(round - WARMUP_RUNS);
            row["wall_s"] = to_text(time.wall_s);
            row["cpu_s"] = to_text(time.cpu_s);
            row["kept"] = to_text(static_cast<double>(configuration.kept) / image_count);
            if (parallel) { // these columns are empty for the references
                row["schedule_req"] = configuration.schedule.kind;
                row["schedule_eff"] = schedule.kind;
                row["chunk"] = std::to_string(schedule.chunk);
                row["t_thread_max_s"] = to_text(total.max_s);
                row["t_thread_mean_s"] = to_text(total.mean_s);
            }
            csv->write(row);
        }
    }

    std::printf("build %s, %s\n", BUILD_NAME, COMPILER_NAME);
    std::printf("%s: %d images of %d boxes and %d classes, elaborated %d times in a run\n",
                experiment.c_str(), image_count, scene_options.boxes, scene_options.classes,
                passes);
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
        std::fprintf(stderr, "nms_strategies: %s\n", error.what());
        return 1;
    }
    return 0;
}
