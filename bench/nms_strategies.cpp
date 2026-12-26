// Experiments on how to divide the work of NMS among the threads.
// X7 compares three strategies with 1, 2, 4, ... threads: the threads share the inner loop, the
// classes of an image or the images. Each strategy has its own sequential reference, because with
// the classes the result is different: a box suppresses only boxes of its own class.
// X8 compares the schedules of the loop on the classes, with 4 threads.
// X27 measures the classes and the images on the images of a file, with 4 threads. These images
// have few boxes, too few to share the inner loop: nms_speedup shows it with 100 and 1000 boxes.
// X28 measures the preparation of the same images: the reading of the file and the conversion to
// SoA, and the sequential NMS to compare them with.
// Usage: nms_strategies [--exp X7|X8] [--boxes N] [--classes C] [--images I] [--passes B]
//                       [--reps R] [--max-threads P] [--seed S] [--csv FILE]
//        nms_strategies --exp X27|X28 --data PREFIX [--passes B] [--reps R] [--csv FILE]
// One measured run elaborates I different images of N boxes, or the images of PREFIX_boxes.csv, B
// times. In X28 only NMS is repeated B times: the file is read and converted once in each run.
// The working time of each thread gives the load imbalance: slowest thread divided by the mean, 1
// if they work equally.
// --max-threads is only for X7. Without --csv the times are only printed.

#include <cstddef>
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
#include "nms/box.hpp"
#include "nms/box_file.hpp"
#include "nms/boxes.hpp"
#include "nms/classes.hpp"
#include "nms/classes_omp.hpp"
#include "nms/greedy.hpp"
#include "nms/greedy_omp.hpp"
#include "nms/images_omp.hpp"
#include "nms/scene.hpp"
#include "scenes.hpp"

// Largest IoU allowed between two kept boxes.
constexpr float THRESHOLD = 0.5f;

// Threads of the experiments with a fixed number of them: one for each physical core.
constexpr int REFERENCE_THREADS = 4;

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

/// Lists the configurations of X27: the two sequential references, then the classes and the images
/// with REFERENCE_THREADS threads.
/// @return the configurations, not measured yet
std::vector<Configuration> make_real() {
    const Schedule equal_parts = {"static", 0};
    const Schedule one_by_one = {"dynamic", 1}; // as in X7
    return {{SEQ, 0, 1, equal_parts, 0, {}, {}},
            {CLASS_SEQ, 1, 1, equal_parts, 0, {}, {}},
            {CLASSES, 1, REFERENCE_THREADS, one_by_one, 0, {}, {}},
            {IMAGES, 0, REFERENCE_THREADS, one_by_one, 0, {}, {}}};
}

/// Lists the configurations of X8: the sequential reference, then all the schedules with
/// REFERENCE_THREADS threads.
/// @return the configurations, not measured yet
std::vector<Configuration> make_schedules() {
    const int threads = REFERENCE_THREADS;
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

/// Reads the boxes of the images of a file.
/// @param data beginning of the path, which ends with _boxes.csv
/// @return the boxes of each image, at least one image
/// @throws std::runtime_error if the file cannot be read, has a wrong line or has no boxes
/// @throws std::bad_alloc if there is not enough memory
std::vector<std::vector<Box>> read_images(const std::string &data) {
    std::vector<std::vector<Box>> images = read_boxes(data + "_boxes.csv");
    if (images.empty()) throw std::runtime_error("no boxes in " + data + "_boxes.csv");
    return images;
}

/// Converts the boxes of some images to the layout that NMS uses.
/// @param images the boxes of each image
/// @return the same boxes as SoA
/// @throws std::bad_alloc if there is not enough memory
std::vector<Boxes> convert(const std::vector<std::vector<Box>> &images) {
    std::vector<Boxes> converted;
    for (const std::vector<Box> &image: images)
        converted.push_back(to_soa(image));
    return converted;
}

/// Computes the mean number of boxes of some images.
/// @param images the boxes of each image, at least one image
/// @return the mean
double mean_boxes(const std::vector<Boxes> &images) {
    std::size_t boxes = 0;
    for (const Boxes &image: images)
        boxes += image.x1.size();
    return static_cast<double>(boxes) / images.size();
}

/// Measures the two steps that prepare the images of a file and the sequential NMS, writes the CSV
/// file if one is given and prints the times. This is X28.
/// @param data beginning of the path of the file
/// @param passes how many times a measured run of NMS elaborates the images
/// @param repetitions number of recorded runs of each step
/// @param csv the CSV file, if any
/// @throws std::exception for a file that cannot be used and if there is not enough memory
void measure_preprocessing(const std::string &data, const int passes, const int repetitions,
                           std::optional<CsvWriter> &csv) {
    std::vector<std::vector<Box>> boxes;
    const std::vector<RunTime> reading = measure(repetitions, [&] { boxes = read_images(data); });
    std::vector<Boxes> images;
    const std::vector<RunTime> conversion = measure(repetitions, [&] { images = convert(boxes); });
    long long kept = 0;
    const std::vector<RunTime> nms = measure(repetitions, [&] {
        kept = 0;
        for (int pass = 0; pass < passes; pass++) {
            for (const Boxes &image: images)
                kept += greedy_seq_soa(image, THRESHOLD).size();
        }
    });

    const int count = images.size();
    // Common to all the rows of the CSV file.
    const CsvRow common = {{"exp", "X28"}, {"problem", "nms"}, {"p_req", "1"}, {"n_or_size", to_text(mean_boxes(images))}, {"p_actual", "1"}, {"dataset", dataset_name(data)}};
    std::printf("build %s, %s\n", BUILD_NAME, COMPILER_NAME);
    std::printf("X28: %s, %d images of %.1f boxes on average\n", data.c_str(), count,
                mean_boxes(images));
    std::printf("%-16s %6s %24s %24s\n", "step", "passes", "median ms, one pass",
                "95% CI ms, one pass");

    // Prints the times of a step and writes its rows, with the values that only this step has.
    const auto report = [&](const char* name, const std::vector<RunTime> &times,
                            const int step_passes, const CsvRow &other_values) {
        std::vector<double> pass_ms; // time of one pass on the images
        for (std::size_t rep = 0; rep < times.size(); rep++) {
            pass_ms.push_back(times[rep].wall_s * 1000.0 / step_passes);
            if (!csv) continue;
            CsvRow row = common;
            row.insert(other_values.begin(), other_values.end());
            row["variant"] = name;
            row["batch"] = std::to_string(count * step_passes);
            row["rep"] = std::to_string(rep);
            row["wall_s"] = to_text(times[rep].wall_s);
            row["cpu_s"] = to_text(times[rep].cpu_s);
            csv->write(row);
        }
        const Stats stats = summarize(pass_ms);
        std::printf("%-16s %6d %24.3f   [%9.3f, %9.3f]\n", name, step_passes, stats.median,
                    stats.ci_low, stats.ci_high);
    };
    report("read_boxes", reading, 1, {});
    report("to_soa", conversion, 1, {});
    report("greedy_seq_soa", nms, passes,
           {{"nt", to_text(THRESHOLD)},
            {"layout", "soa"},
            {"kept", to_text(static_cast<double>(kept) / passes / count)}});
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
                           {"data", ""},
                           {"boxes", "10000"},
                           {"classes", "80"},
                           {"images", "64"},
                           {"passes", "1"},
                           {"reps", "10"},
                           {"max-threads", "32"},
                           {"seed", "1"},
                           {"csv", ""}});
    const std::string experiment = options.text("exp");
    const std::string data = options.text("data");
    if (experiment == "X27" || experiment == "X28") {
        if (data.empty()) throw std::invalid_argument(experiment + " needs --data");
        options.refuse({"boxes", "classes", "images", "seed", "max-threads"}, "in " + experiment);
    } else if (experiment == "X7" || experiment == "X8") {
        options.refuse({"data"}, "in " + experiment);
    } else {
        throw std::invalid_argument("unknown experiment '" + experiment + "'");
    }
    SceneOptions scene_options;
    scene_options.boxes = options.integer("boxes");
    scene_options.classes = options.integer("classes");
    scene_options.seed = options.integer("seed");
    const int passes = options.integer("passes");
    const int repetitions = options.integer("reps");
    std::vector<Configuration> configurations;
    if (experiment == "X7")
        configurations = make_strategies(options.integer("max-threads"));
    else if (experiment == "X8")
        configurations = make_schedules();
    else
        configurations = make_real(); // X27
    std::optional<CsvWriter> csv = open_csv(options.text("csv"));
    if (experiment == "X28") {
        measure_preprocessing(data, passes, repetitions, csv);
        return;
    }

    const std::vector<Boxes> images = data.empty()
                                          ? make_scenes(scene_options, options.integer("images"))
                                          : convert(read_images(data));
    const int image_count = images.size();
    check_results(configurations, images);

    // Common to all the rows of the CSV file.
    CsvRow common = {{"exp", experiment},
                     {"problem", "nms"},
                     {"batch", std::to_string(image_count * passes)},
                     {"nt", to_text(THRESHOLD)},
                     {"layout", "soa"},
                     {"diff", "0"}}; // checked above: otherwise the program stops
    if (data.empty()) {
        common["n_or_size"] = std::to_string(scene_options.boxes);
        common["classes"] = std::to_string(scene_options.classes);
        common["dataset"] = "synthetic";
        common["seed"] = std::to_string(scene_options.seed);
    } else {
        common["n_or_size"] = to_text(mean_boxes(images));
        common["dataset"] = dataset_name(data);
    }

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
    if (data.empty())
        std::printf("%s: %d images of %d boxes and %d classes, elaborated %d times in a run\n",
                    experiment.c_str(), image_count, scene_options.boxes, scene_options.classes,
                    passes);
    else
        std::printf("%s: %s, %d images of %.1f boxes on average, elaborated %d times in a run\n",
                    experiment.c_str(), data.c_str(), image_count, mean_boxes(images), passes);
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
