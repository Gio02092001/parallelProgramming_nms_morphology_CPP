#include <iostream>
#include <vector>

#include "check.hpp"
#include "common/omp_setup.hpp"
#include "exact.hpp"
#include "nms/soft_omp.hpp"

/// Says if two versions of Soft-NMS kept the same boxes, in the same order and with exactly the
/// same scores.
/// @param a result of the first version
/// @param b result of the second version
/// @return true if the results are identical
bool same_boxes(const std::vector<ScoredBox> &a, const std::vector<ScoredBox> &b) {
    if (a.size() != b.size())
        return false;
    for (std::size_t i = 0; i < a.size(); i++) {
        if (a[i].position != b[i].position || a[i].score != b[i].score)
            return false;
    }
    return true;
}

/// Lists the options for the tests.
/// @return three groups of options, with both kinds of decay
std::vector<SoftOptions> test_options() {
    // The threshold, sigma and the minimum differ from each other and from the default ones. With
    // the high minimum the algorithm stops while many boxes are left. Some scores are equal to it,
    // because they are in sixteenths: these boxes stay.
    std::vector<SoftOptions> cases(3);
    cases[0].decay = Decay::LINEAR;
    cases[0].threshold = 0.3f;
    cases[1].sigma = 0.25f;
    cases[2].min_score = 0.75f;
    return cases;
}

/// Compares a parallel version with the sequential one, on all the scenes and options.
/// @param parallel the version to check
/// @param reference the sequential version
/// @param threads number of threads to use
void check_version(std::vector<ScoredBox> (*parallel)(const Boxes &, const SoftOptions &),
                   std::vector<ScoredBox> (*reference)(const Boxes &, const SoftOptions &),
                   const int threads) {
    CHECK(set_threads(threads) == threads);
    const std::vector<SoftOptions> cases = test_options();
    for (const Boxes &scene: exact_scenes()) {
        for (std::size_t i = 0; i < cases.size(); i++) {
            const bool same = same_boxes(parallel(scene, cases[i]), reference(scene, cases[i]));
            CHECK(same);
            if (!same) {
                std::cerr << scene.score.size() << " boxes, case " << i << ", " << threads
                          << " threads\n";
            }
        }
    }
}

/// Compares the parallel versions of Soft-NMS and Matrix NMS with the sequential ones, with 1 to 8
/// threads. Matrix NMS also uses different schedules.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    for (int threads = 1; threads <= 8; threads++) {
        check_version(soft_omp_soa, soft_seq_soa, threads);
        for (const char* schedule: {"static", "static,1", "dynamic,1", "dynamic,16", "guided,1"}) {
            set_schedule(parse_schedule(schedule));
            check_version(matrix_omp_soa, matrix_seq_soa, threads);
        }
    }
    return check_status();
}
