// Cost of reduction, atomic and critical for the same shared update (experiment X10), with 1, 2,
// 4, ... threads. There are two updates: a counter, and the search for the highest score, which
// is the one of Soft-NMS. The search has no atomic version, because atomic protects one simple
// update of one number, while here the score and the position must change together.
// Usage: sync_cost [--boxes N] [--batch B] [--reps R] [--max-threads P] [--seed S] [--csv FILE]
// One measured run repeats the same loop B times, or 100 * B times with reduction, which is much
// faster. The result is the time of one update. Without --csv the times are only printed.
// Each thread has its own copy of the pointer to the scores, so that in the loop the threads share
// only the variable to update.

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
#include "nms/scene.hpp"
#include "nms/soft_omp.hpp"

// The counter counts the boxes with at least this score.
constexpr float MIN_SCORE = 0.5f;

/// Counts the boxes with a high score. Each thread has its own counter, and OpenMP adds them at
/// the end.
/// @param score score of each box
/// @param n number of boxes
/// @return number of boxes with a score of at least MIN_SCORE
int count_reduction(const float* score, const int n) {
    int count = 0;
#pragma omp parallel for default(none) firstprivate(score, n) schedule(static) reduction(+ : count)
    for (int j = 0; j < n; j++)
        count += score[j] >= MIN_SCORE;
    return count;
}

/// Counts the boxes with a high score. The threads share the counter and update it with atomic,
/// once for every box.
/// @param score score of each box
/// @param n number of boxes
/// @return number of boxes with a score of at least MIN_SCORE
int count_atomic(const float* score, const int n) {
    int count = 0;
#pragma omp parallel for default(none) firstprivate(score, n) shared(count) schedule(static)
    for (int j = 0; j < n; j++) {
#pragma omp atomic
        count += score[j] >= MIN_SCORE;
    }
    return count;
}

/// Counts the boxes with a high score. The threads share the counter and update it in a critical
/// section, once for every box.
/// @param score score of each box
/// @param n number of boxes
/// @return number of boxes with a score of at least MIN_SCORE
int count_critical(const float* score, const int n) {
    int count = 0;
#pragma omp parallel for default(none) firstprivate(score, n) shared(count) schedule(static)
    for (int j = 0; j < n; j++) {
#pragma omp critical(count_update)
        count += score[j] >= MIN_SCORE;
    }
    return count;
}

/// Finds the box with the highest score, with the reduction of soft_omp_soa.
/// @param score score of each box; none may be NaN
/// @param n number of boxes, at least 1
/// @return position of the box
int best_reduction(const float* score, const int n) {
    BestBox best;
#pragma omp parallel for default(none) firstprivate(score, n) schedule(static) reduction(best_box : best)
    for (int j = 0; j < n; j++)
        best = better_of(best, {score[j], j, j});
    return best.position;
}

/// Finds the box with the highest score. The threads share the best box and update it in a
/// critical section, once for every box.
/// @param score score of each box; none may be NaN
/// @param n number of boxes, at least 1
/// @return position of the box
int best_critical(const float* score, const int n) {
    BestBox best;
#pragma omp parallel for default(none) firstprivate(score, n) shared(best) schedule(static)
    for (int j = 0; j < n; j++) {
#pragma omp critical(best_update)
        best = better_of(best, {score[j], j, j});
    }
    return best.position;
}

// One way to protect one update, with its name in the CSV file.
struct Variant {
    const char* name;
    int (*run)(const float* score, int n);
    bool counts; // true for the counter, false for the search
    int repeat;  // the batch is multiplied by this number: a run that is too short is not precise
};

const Variant VARIANTS[] = {{"count_reduction", count_reduction, true, 100},
                            {"count_atomic", count_atomic, true, 1},
                            {"count_critical", count_critical, true, 1},
                            {"best_reduction", best_reduction, false, 100},
                            {"best_critical", best_critical, false, 1}};
constexpr int VARIANT_COUNT = 5;

/// Runs a variant many times and checks every result.
/// @param variant the variant to run
/// @param score score of each box
/// @param batch number of times
/// @param expected the right result, found by one thread without OpenMP
/// @return wall and CPU time of the whole batch
/// @throws std::runtime_error if a result is wrong
RunTime run_checked(const Variant &variant, const AlignedVector<float> &score, const int batch,
                    const int expected) {
    const int n = score.size();
    int wrong = 0;
    const RunTime time = time_run([&] {
        for (int i = 0; i < batch; i++)
            wrong += variant.run(score.data(), n) != expected;
    });
    if (wrong > 0) throw std::runtime_error(std::string(variant.name) + ": wrong result");
    return time;
}

/// Measures all the variants with every number of threads, writes the CSV file if one is given
/// and prints the time of one update.
/// @param argc number of arguments, as in main
/// @param argv the arguments, as in main
/// @throws std::exception for a wrong option, for a build or a CSV file that cannot be used and
///         for a wrong result
void run(const int argc, char** argv) {
    const Options options(argc, argv,
                          {{"boxes", "10000"},
                           {"batch", "100"},
                           {"reps", "10"},
                           {"max-threads", "32"},
                           {"seed", "1"},
                           {"csv", ""}});
    SceneOptions scene_options;
    scene_options.boxes = options.integer("boxes");
    scene_options.seed = options.integer("seed");
    const int n = scene_options.boxes;
    const int batch = options.integer("batch");
    const int repetitions = options.integer("reps");
    const int max_threads = options.integer("max-threads");
    std::optional<CsvWriter> csv = open_csv(options.text("csv"));

    // The right results, without OpenMP.
    const AlignedVector<float> score = to_soa(make_scene(scene_options).boxes).score;
    int expected_count = 0;
    int expected_best = 0;
    for (int j = 0; j < n; j++) {
        expected_count += score[j] >= MIN_SCORE;
        if (score[j] > score[expected_best]) expected_best = j;
    }

    // The key is the name of the variant and the number of threads.
    std::map<std::pair<std::string, int>, std::vector<double>> update_times;
    // As in barrier.cpp: rounds outside, and the first rounds are warm-up.
    for (int round = 0; round < WARMUP_RUNS + repetitions; round++) {
        let_threads_sleep();
        set_threads(1);
        run_checked(VARIANTS[0], score, batch * VARIANTS[0].repeat, expected_count);
        for (int threads = 1; threads <= max_threads; threads *= 2) {
            const int actual = set_threads(threads);
            for (int i = 0; i < VARIANT_COUNT; i++) {
                // The order changes at every round, so that no variant always runs first.
                const Variant &variant = VARIANTS[(round + i) % VARIANT_COUNT];
                const int expected = variant.counts ? expected_count : expected_best;
                const int loops = batch * variant.repeat;
                const RunTime time = run_checked(variant, score, loops, expected);
                if (round < WARMUP_RUNS) continue;
                update_times[{variant.name, actual}].push_back(time.wall_s / loops / n);
                if (csv) {
                    csv->write({{"exp", "X10"},
                                {"variant", variant.name},
                                {"problem", "nms"},
                                {"n_or_size", std::to_string(n)},
                                {"batch", std::to_string(loops)},
                                {"p_req", std::to_string(threads)},
                                {"p_actual", std::to_string(actual)},
                                {"layout", "soa"},
                                {"dataset", "synthetic"},
                                {"seed", std::to_string(scene_options.seed)},
                                {"rep", std::to_string(round - WARMUP_RUNS)},
                                {"wall_s", to_text(time.wall_s)},
                                {"cpu_s", to_text(time.cpu_s)},
                                {"diff", "0"}}); // checked: otherwise the program stops
                }
            }
        }
    }

    std::printf("build %s, %s, %d boxes, batch %d\n", BUILD_NAME, COMPILER_NAME, n, batch);
    std::printf("%-15s %3s %10s %24s %6s\n", "variant", "P", "median ns", "95% CI ns", "CV %");
    for (const auto &[key, seconds]: update_times) {
        const Stats stats = summarize(seconds);
        std::printf("%-15s %3d %10.3f   [%9.3f, %9.3f] %6.1f\n", key.first.c_str(), key.second,
                    stats.median * 1e9, stats.ci_low * 1e9, stats.ci_high * 1e9, stats.cv * 100.0);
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
        std::fprintf(stderr, "sync_cost: %s\n", error.what());
        return 1;
    }
    return 0;
}
