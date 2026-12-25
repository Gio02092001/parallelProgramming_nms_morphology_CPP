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

/// Compares the parallel version of Soft-NMS with the sequential one, with 1 to 8 threads, every
/// kind of schedule and both kinds of decay.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    // The threshold, sigma and the minimum differ from each other and from the default ones. With
    // the high minimum the algorithm stops while many boxes are left. Some scores are equal to it,
    // because they are in sixteenths: these boxes stay.
    std::vector<SoftOptions> cases(3);
    cases[0].decay = Decay::LINEAR;
    cases[0].threshold = 0.3f;
    cases[1].sigma = 0.25f;
    cases[2].min_score = 0.75f;

    const std::vector<Boxes> scenes = exact_scenes();
    for (int threads = 1; threads <= 8; threads++) {
        CHECK(set_threads(threads) == threads);
        for (const char* schedule: {"static", "static,1", "static,16", "dynamic,1", "dynamic,16",
                                    "guided,1", "guided,16"}) {
            set_schedule(parse_schedule(schedule));
            for (const Boxes &scene: scenes) {
                for (std::size_t i = 0; i < cases.size(); i++) {
                    const bool same =
                        same_boxes(soft_omp_soa(scene, cases[i]), soft_seq_soa(scene, cases[i]));
                    CHECK(same);
                    if (!same) {
                        std::cerr << scene.score.size() << " boxes, case " << i << ", " << threads
                                  << " threads, " << schedule << "\n";
                    }
                }
            }
        }
    }
    return check_status();
}
