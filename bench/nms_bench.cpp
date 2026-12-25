// Time of NMS on synthetic scenes. For now it has the sequential greedy versions, the reference
// of every speedup (experiment X4, or X12 in the novec build).
// Usage: nms_bench [--boxes N] [--batch B] [--reps R] [--seed S] [--csv FILE]
// One measured run elaborates B scenes of N boxes: with small scenes a run needs many of them to
// last long enough. Without --csv the times are only printed.

#include <algorithm>
#include <cstdio>
#include <exception>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "bench.hpp"
#include "common/cli.hpp"
#include "common/stats.hpp"
#include "common/timer.hpp"
#include "nms/greedy.hpp"
#include "nms/scene.hpp"

// Largest IoU allowed between two kept boxes.
constexpr float THRESHOLD = 0.5f;

// Boxes in all the different scenes of a batch. They need 2.4 MB in each
// layout, whatever the size of a scene.
constexpr int DIFFERENT_BOXES = 100000;

// The boxes of a scene, already in both layouts: each version reads its own.
struct Input {
    std::vector<Box> aos;
    Boxes soa;
};

// One version of NMS, with its names in the CSV file.
struct Variant {
    const char* name;
    const char* layout;
    std::vector<int> (*nms)(const Input &, float);
};

/// Runs greedy_seq_aos on its layout.
/// @param input the boxes of a scene
/// @param threshold largest IoU allowed between two kept boxes
/// @return positions of the kept boxes
std::vector<int> run_aos(const Input &input, const float threshold) {
    return greedy_seq_aos(input.aos, threshold);
}

/// Runs greedy_seq_soa on its layout.
/// @param input the boxes of a scene
/// @param threshold largest IoU allowed between two kept boxes
/// @return positions of the kept boxes
std::vector<int> run_soa(const Input &input, const float threshold) {
    return greedy_seq_soa(input.soa, threshold);
}

const Variant VARIANTS[] = {{"greedy_seq_aos", "aos", run_aos},
                            {"greedy_seq_soa", "soa", run_soa}};
constexpr int VARIANT_COUNT = 2;

/// Creates the scenes of a batch. They must be different: in a trial with 100 boxes, one scene
/// repeated many times took less than half the time of 1000 different scenes. Real images are
/// not all equal, so that time would be wrong.
/// @param scene_options size of a scene, and seed of the first one: each other scene adds 1
/// @param batch number of scenes in a measured run
/// @return the different scenes, at least one scene and at most batch
/// @throws std::bad_alloc if there is not enough memory
std::vector<Input> make_inputs(SceneOptions scene_options, const int batch) {
    const int scenes = std::clamp(DIFFERENT_BOXES / scene_options.boxes, 1, batch);
    std::vector<Input> inputs;
    for (int i = 0; i < scenes; i++) {
        const Scene scene = make_scene(scene_options);
        inputs.push_back({scene.boxes, to_soa(scene.boxes)});
        scene_options.seed++;
    }
    return inputs;
}

/// Runs a version of NMS on a batch. This is the measured part: the whole algorithm, sorting
/// included. The boxes are already in the layout of the version, so the time does not include the
/// change of layout.
/// @param variant the version to run
/// @param inputs the different scenes, repeated in turn until the batch is complete
/// @param batch number of scenes to elaborate
/// @return number of boxes kept in the whole batch
/// @throws std::bad_alloc if there is not enough memory
long long run_batch(const Variant &variant, const std::vector<Input> &inputs, const int batch) {
    long long kept = 0;
    for (int i = 0; i < batch; i++)
        kept += variant.nms(inputs[i % inputs.size()], THRESHOLD).size();
    return kept;
}

/// Checks that all the versions keep the same boxes, in the same order, as the first one. Each
/// version runs once on each scene, so a profile of the program compares equal work.
/// @param inputs the different scenes
/// @param batch number of scenes in a measured run
/// @return number of boxes that each version must keep in the whole batch
/// @throws std::runtime_error if a result is different
long long check_results(const std::vector<Input> &inputs, const int batch) {
    const int scenes = inputs.size();
    long long kept = 0;
    for (int s = 0; s < scenes; s++) {
        const std::vector<int> expected = VARIANTS[0].nms(inputs[s], THRESHOLD);
        for (int v = 1; v < VARIANT_COUNT; v++) {
            if (VARIANTS[v].nms(inputs[s], THRESHOLD) != expected)
                throw std::runtime_error(std::string(VARIANTS[v].name) + ": wrong boxes");
        }
        // The scenes are repeated in turn: the first ones can have one run more than the others.
        const int runs = batch / scenes + (s < batch % scenes ? 1 : 0);
        kept += expected.size() * runs;
    }
    return kept;
}

/// Measures all the versions on the same scenes, writes the CSV file if one is given and prints
/// the times.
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

    const std::vector<Input> inputs = make_inputs(scene_options, batch);
    const long long expected_kept = check_results(inputs, batch);
    const double kept_per_scene = static_cast<double>(expected_kept) / batch;

    std::map<std::string, std::vector<double>> times; // the key is the name of the version
    // The versions alternate, so that a slow moment of the machine does not hit only one of
    // them. The first rounds are warm-up.
    for (int round = 0; round < WARMUP_RUNS + repetitions; round++) {
        for (int i = 0; i < VARIANT_COUNT; i++) {
            // The order changes at every round, so that no version always runs first.
            const Variant &variant = VARIANTS[(round + i) % VARIANT_COUNT];
            long long kept = 0;
            const RunTime time = time_run([&] { kept = run_batch(variant, inputs, batch); });
            if (kept != expected_kept)
                throw std::runtime_error(std::string(variant.name) + ": wrong number of boxes");
            if (round < WARMUP_RUNS) continue;
            times[variant.name].push_back(time.wall_s);
            if (csv) {
                // The novec build is used only to measure the effect of SIMD.
                csv->write({{"exp", BUILD_NAME == std::string("vec") ? "X4" : "X12"},
                            {"variant", variant.name},
                            {"problem", "nms"},
                            {"n_or_size", std::to_string(scene_options.boxes)},
                            {"classes", std::to_string(scene_options.classes)},
                            {"batch", std::to_string(batch)},
                            {"nt", to_text(THRESHOLD)},
                            {"p_req", "1"},
                            {"p_actual", "1"},
                            {"layout", variant.layout},
                            {"dataset", "synthetic"},
                            {"seed", std::to_string(scene_options.seed)},
                            {"rep", std::to_string(round - WARMUP_RUNS)},
                            {"wall_s", to_text(time.wall_s)},
                            {"cpu_s", to_text(time.cpu_s)},
                            {"kept", to_text(kept_per_scene)},
                            {"diff", "0"}}); // checked above: otherwise the program stops
            }
        }
    }

    std::printf("build %s, %s\n", BUILD_NAME, COMPILER_NAME);
    std::printf("%d scenes of %d boxes in a run (%zu different), %.1f boxes kept in a scene\n",
                batch, scene_options.boxes, inputs.size(), kept_per_scene);
    std::printf("%-15s %10s %24s %6s %12s\n", "variant", "median s", "95% CI s", "CV %",
                "ms per scene");
    for (const auto &[name, seconds]: times) {
        const Stats stats = summarize(seconds);
        std::printf("%-15s %10.3f   [%9.3f, %9.3f] %6.1f %12.4f\n", name.c_str(), stats.median,
                    stats.ci_low, stats.ci_high, stats.cv * 100.0, stats.median * 1e3 / batch);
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
        std::fprintf(stderr, "nms_bench: %s\n", error.what());
        return 1;
    }
    return 0;
}
