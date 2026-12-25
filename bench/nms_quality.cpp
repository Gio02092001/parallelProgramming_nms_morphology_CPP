// Quality of the versions of NMS whose result can differ from the sequential one (experiment X14).
// It does not measure times.
// Usage: nms_quality [--boxes N] [--images I] [--reps R] [--threads P] [--seed S] [--csv FILE]
// Each version runs on I scenes of N boxes and is compared with two references:
// - a sequential version: greedy NMS with the same threshold or, for Matrix NMS, Soft-NMS. The
//   columns extra, missing and jaccard say how different the kept boxes are;
// - the real objects of the scene: precision, recall and average precision (AP).
// The result of the optimistic version can change from run to run, so it runs R times on each
// scene. The others always give the same result and run once. There is one row for each run.
// Without --csv only the means are printed.

#include <cstdio>
#include <exception>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "bench.hpp"
#include "common/cli.hpp"
#include "common/omp_setup.hpp"
#include "nms/boxes.hpp"
#include "nms/greedy.hpp"
#include "nms/grid_omp.hpp"
#include "nms/metrics.hpp"
#include "nms/optimistic_omp.hpp"
#include "nms/scene.hpp"
#include "nms/soft.hpp"
#include "nms/soft_omp.hpp"
#include "scenes.hpp"

// The boxes kept in one run, compared with the two references.
struct Result {
    int kept;
    Agreement agreement;
    Quality quality;
};

// One version of NMS with its options, and its results.
struct Version {
    std::string name; // in the CSV file
    std::function<std::vector<ScoredBox>(const Boxes &)> nms;
    bool sequential;  // true for a reference: the versions after it are compared with it
    double threshold; // largest IoU between two kept boxes, or 0 if the version does not use it
    Schedule schedule; // the sequential versions do not use it
    int side = 0;        // side of a grid cell in pixels, or 0 without a grid
    int repetitions = 1; // runs on each scene
    std::vector<Result> results = {}; // one for each run
};

/// Adds the scores of the input to the result of a version that does not change them.
/// @param boxes the input of NMS
/// @param kept positions of the kept boxes
/// @return the kept boxes with their scores, in the same order
/// @throws std::bad_alloc if there is not enough memory
std::vector<ScoredBox> with_scores(const Boxes &boxes, const std::vector<int> &kept) {
    std::vector<ScoredBox> scored;
    for (const int position: kept)
        scored.push_back({position, boxes.score[position]});
    return scored;
}

/// Lists the versions to compare, each one after its sequential reference.
/// @param repetitions runs of the optimistic version on each scene
/// @return the versions, without results
std::vector<Version> make_versions(const int repetitions) {
    const Schedule equal_parts = {"static", 0};
    const Schedule one_by_one = {"dynamic", 1};
    std::vector<Version> versions;
    for (const double threshold: {0.3, 0.5, 0.7}) {
        const float t = threshold;
        versions.push_back({"greedy_seq_soa",
                            [t](const Boxes &boxes) {
                                return with_scores(boxes, greedy_seq_soa(boxes, t));
                            },
                            true, threshold, equal_parts});
        // The schedule decides which boxes are visited at the same time, so it changes the result.
        for (const Schedule &schedule: {equal_parts, one_by_one}) {
            versions.push_back({"optimistic_omp_soa",
                                [t](const Boxes &boxes) {
                                    return with_scores(boxes, optimistic_omp_soa(boxes, t));
                                },
                                false, threshold, schedule, 0, repetitions});
        }
        for (const auto &[name, border]: {std::pair("grid_omp_soa_none", Border::NONE),
                                          std::pair("grid_omp_soa_halo", Border::HALO),
                                          std::pair("grid_omp_soa_refine", Border::REFINE)}) {
            for (const int side: {64, 256, 1024}) {
                versions.push_back({name,
                                    [t, side, border = border](const Boxes &boxes) {
                                        return with_scores(boxes,
                                                           grid_omp_soa(boxes, t, side, border));
                                    },
                                    false, threshold, one_by_one, side});
            }
        }
    }

    // With the default options, the Gaussian decay, these two versions have no threshold.
    versions.push_back({"soft_seq_soa",
                        [](const Boxes &boxes) { return soft_seq_soa(boxes, SoftOptions()); },
                        true, 0.0, equal_parts});
    // Small chunks, because the last boxes need more work than the first ones.
    const Schedule small_chunks = {"dynamic", 16};
    versions.push_back({"matrix_omp_soa",
                        [](const Boxes &boxes) { return matrix_omp_soa(boxes, SoftOptions()); },
                        false, 0.0, small_chunks});
    return versions;
}

/// Compares the result of one run with the two references.
/// @param scene the input of NMS and the real objects
/// @param kept the boxes kept in this run, with their final scores
/// @param reference positions of the boxes kept by the sequential reference
/// @return number of kept boxes, differences and quality
/// @throws std::bad_alloc if there is not enough memory
Result evaluate(const Scene &scene, const std::vector<ScoredBox> &kept,
                const std::vector<int> &reference) {
    std::vector<int> positions;
    std::vector<Box> detections;
    for (const ScoredBox &box: kept) {
        positions.push_back(box.position);
        detections.push_back(scene.boxes[box.position]);
        detections.back().score = box.score; // Soft-NMS and Matrix NMS change it
    }
    return {static_cast<int>(kept.size()), compare_kept(positions, reference),
            measure_quality({detections}, {scene.objects})};
}

/// Computes the mean of one number over all the runs of a version.
/// @tparam Number type of number, deduced by the compiler
/// @param results the results of the runs, at least one
/// @param number function that takes the number from a result
/// @return the mean
template <typename Number>
double mean_of(const std::vector<Result> &results, const Number &number) {
    double sum = 0.0;
    for (const Result &result: results)
        sum += number(result);
    return sum / results.size();
}

/// Prints the means over the scenes and the repetitions.
/// @param versions the versions with their results
void print_results(const std::vector<Version> &versions) {
    std::printf("%-20s %4s %-10s %5s %8s %7s %7s %8s %9s %7s %7s\n", "variant", "nt", "schedule",
                "side", "kept", "extra", "missing", "jaccard", "precision", "recall", "AP");
    for (const Version &version: versions) {
        const std::vector<Result> &results = version.results;
        const std::string schedule =
            version.schedule.kind + "," + std::to_string(version.schedule.chunk);
        std::printf("%-20s %4.1f %-10s %5d %8.1f %7.1f %7.1f %8.4f %9.4f %7.4f %7.4f\n",
                    version.name.c_str(), version.threshold,
                    version.sequential ? "" : schedule.c_str(), version.side,
                    mean_of(results, [](const Result &r) { return r.kept; }),
                    mean_of(results, [](const Result &r) { return r.agreement.extra; }),
                    mean_of(results, [](const Result &r) { return r.agreement.missing; }),
                    mean_of(results, [](const Result &r) { return r.agreement.jaccard; }),
                    mean_of(results, [](const Result &r) { return r.quality.precision; }),
                    mean_of(results, [](const Result &r) { return r.quality.recall; }),
                    mean_of(results, [](const Result &r) { return r.quality.ap; }));
    }
}

/// Evaluates all the versions, writes the CSV file if one is given and prints the means.
/// @param argc number of arguments, as in main
/// @param argv the arguments, as in main
/// @throws std::exception for a wrong option and for a build or a CSV file that cannot be used
void run(const int argc, char** argv) {
    // The same 10 scenes as nms_speedup with 10 000 boxes, and as many threads as physical cores.
    const Options options(argc, argv,
                          {{"boxes", "10000"},
                           {"images", "10"},
                           {"reps", "10"},
                           {"threads", "4"},
                           {"seed", "1"},
                           {"csv", ""}});
    SceneOptions scene_options;
    scene_options.boxes = options.integer("boxes");
    scene_options.seed = options.integer("seed");
    const int images = options.integer("images");
    const int threads = options.integer("threads");
    std::vector<Version> versions = make_versions(options.integer("reps"));
    std::optional<CsvWriter> csv = open_csv(options.text("csv"));

    for (int image = 0; image < images; image++) {
        const Scene scene = make_scene(scene_options);
        const Boxes boxes = to_soa(scene.boxes);
        std::vector<int> expected; // the boxes kept by the last sequential reference
        for (Version &version: versions) {
            const int requested = version.sequential ? 1 : threads;
            set_schedule(version.schedule);
            const Schedule schedule = get_schedule();
            for (int rep = 0; rep < version.repetitions; rep++) {
                // This also wakes the threads, which are awake in the timed programs too. If some
                // of them started late, the optimistic version could give another result.
                const int actual = set_threads(requested);
                const std::vector<ScoredBox> kept = version.nms(boxes);
                if (version.sequential) expected = positions_of(kept);
                const Result result = evaluate(scene, kept, expected);
                version.results.push_back(result);
                if (!csv) continue;

                CsvRow row = {{"exp", "X14"},
                              {"variant", version.name},
                              {"problem", "nms"},
                              {"n_or_size", std::to_string(scene_options.boxes)},
                              {"classes", std::to_string(scene_options.classes)},
                              {"p_req", std::to_string(requested)},
                              {"p_actual", std::to_string(actual)},
                              {"layout", "soa"},
                              {"dataset", "synthetic"},
                              {"seed", std::to_string(scene_options.seed)},
                              {"rep", std::to_string(rep)},
                              {"kept", std::to_string(result.kept)},
                              {"precision", to_text(result.quality.precision)},
                              {"recall", to_text(result.quality.recall)},
                              {"ap", to_text(result.quality.ap)}};
                if (version.threshold > 0.0) row["nt"] = to_text(version.threshold);
                if (version.side > 0) row["block"] = std::to_string(version.side);
                if (!version.sequential) { // these columns are empty for the references
                    row["schedule_req"] = version.schedule.kind;
                    row["schedule_eff"] = schedule.kind;
                    row["chunk"] = std::to_string(schedule.chunk);
                    row["extra"] = std::to_string(result.agreement.extra);
                    row["missing"] = std::to_string(result.agreement.missing);
                    row["jaccard"] = to_text(result.agreement.jaccard);
                }
                csv->write(row);
            }
        }
        scene_options.seed++; // each scene is different
    }

    std::printf("build %s, %s\n", BUILD_NAME, COMPILER_NAME);
    std::printf("%d scenes of %d boxes, %d threads\n", images, scene_options.boxes, threads);
    print_results(versions);
}

/// Runs the program and prints the error, if there is one.
/// @param argc number of arguments
/// @param argv name of the program and options, listed at the top of the file
/// @return 0, or 1 after an error
int main(int argc, char** argv) {
    try {
        run(argc, argv);
    } catch (const std::exception &error) {
        std::fprintf(stderr, "nms_quality: %s\n", error.what());
        return 1;
    }
    return 0;
}
