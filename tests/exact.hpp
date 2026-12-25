#pragma once

#include <cmath>
#include <iostream>
#include <vector>

#include "check.hpp"
#include "common/omp_setup.hpp"
#include "nms/greedy.hpp"
#include "nms/scene.hpp"

/// Creates the scenes for check_exact: from no box, so that some threads have nothing to do, to
/// 1000 boxes. There are sizes around 8 too, because SIMD handles 8 boxes at a time.
/// @return the scenes
inline std::vector<Boxes> exact_scenes() {
    std::vector<Boxes> scenes = {Boxes()};
    for (const int n: {1, 2, 3, 7, 8, 9, 100, 1000}) {
        SceneOptions options;
        options.boxes = n;
        options.seed = n;
        std::vector<Box> boxes = make_scene(options).boxes;
        // Scores in sixteenths: many boxes have the same one, so the order of the ties counts.
        for (Box &box: boxes)
            box.score = std::round(box.score * 16.0f) / 16.0f;
        scenes.push_back(to_soa(boxes));
    }
    return scenes;
}

/// Checks that a parallel version of NMS keeps the same boxes as greedy_seq_soa, in the same
/// order, with 1 to 8 threads, every kind of schedule and three thresholds.
/// @tparam Nms type of nms, deduced by the compiler
/// @param nms the version to check: it takes the boxes and the threshold, and returns the
///        positions of the kept boxes
template <typename Nms>
void check_exact(const Nms &nms) {
    const std::vector<Boxes> scenes = exact_scenes();
    for (int threads = 1; threads <= 8; threads++) {
        CHECK(set_threads(threads) == threads);
        for (const char* schedule: {"static", "static,1", "static,16", "dynamic,1", "dynamic,16",
                                    "guided,1", "guided,16"}) {
            set_schedule(parse_schedule(schedule));
            for (const Boxes &scene: scenes) {
                for (const float threshold: {0.3f, 0.5f, 0.7f}) {
                    const bool same = nms(scene, threshold) == greedy_seq_soa(scene, threshold);
                    CHECK(same);
                    if (!same) {
                        std::cerr << scene.score.size() << " boxes, threshold " << threshold
                                  << ", " << threads << " threads, " << schedule << "\n";
                    }
                }
            }
        }
    }
}
