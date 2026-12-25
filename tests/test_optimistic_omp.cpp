#include <algorithm>
#include <iostream>
#include <vector>

#include "check.hpp"
#include "common/omp_setup.hpp"
#include "exact.hpp"
#include "nms/box.hpp"
#include "nms/boxes.hpp"
#include "nms/greedy.hpp"
#include "nms/metrics.hpp"
#include "nms/optimistic_omp.hpp"
#include "nms/order.hpp"

/// Visits the boxes one after the other in a given order, as the threads could do.
/// @param sorted the boxes, from the highest score to the lowest
/// @param visits the positions in sorted, in the order of the visits
/// @return positions in sorted of the boxes that are not suppressed at the end
std::vector<int> visit_in_order(const Boxes &sorted, const std::vector<int> &visits) {
    std::vector<unsigned char> flags(visits.size(), 0);
    for (const int i: visits)
        visit_box(sorted, i, 0.5f, flags.data());
    std::vector<int> kept;
    for (std::size_t i = 0; i < flags.size(); i++) {
        if (!flags[i])
            kept.push_back(i);
    }
    return kept;
}

/// Shows with four boxes why the result can differ from greedy NMS. One thread repeats the visits
/// that several threads could make, so the test always does the same thing.
void test_counterexample() {
    // Each box overlaps only the next one too much: their IoU is 80 / 120. Two boxes that are not
    // neighbours have an IoU of 60 / 140 or less.
    const Boxes boxes = to_soa({{0, 0, 10, 10, 0.9f},
                                {2, 0, 12, 10, 0.8f},
                                {4, 0, 14, 10, 0.7f},
                                {6, 0, 16, 10, 0.6f}});
    const std::vector<int> greedy = {0, 2};
    CHECK(greedy_seq_soa(boxes, 0.5f) == greedy);

    // In the order of the scores the result is that of greedy NMS.
    CHECK(visit_in_order(boxes, {0, 1, 2, 3}) == greedy);

    // Box 1 is visited before box 0 has suppressed it, and suppresses box 2. Then box 2 cannot
    // suppress box 3. With two threads and schedule(static,1) this order is possible: one thread
    // visits boxes 0 and 2, the other boxes 1 and 3.
    const std::vector<int> late = visit_in_order(boxes, {1, 0, 2, 3});
    CHECK((late == std::vector<int>{0, 3}));
    const Agreement one_each = compare_kept(late, greedy);
    CHECK(one_each.missing == 1);
    CHECK(one_each.extra == 1);

    // Box 2 can also be visited before box 1 has suppressed it. Then it suppresses box 3, and
    // only box 0 is left.
    const std::vector<int> later = visit_in_order(boxes, {2, 1, 0, 3});
    CHECK(later == std::vector<int>{0});
    const Agreement only_missing = compare_kept(later, greedy);
    CHECK(only_missing.missing == 1);
    CHECK(only_missing.extra == 0);
}

/// Tells if a list of kept boxes has the properties that hold for every order of the visits:
/// valid positions from the highest score to the lowest, each at most once; the best box is kept;
/// no two boxes overlap too much; the first difference from greedy NMS is a missing box, because
/// an extra box needs a box that is missing before it.
/// @param boxes the input of NMS
/// @param kept the positions to check
/// @param threshold the threshold given to NMS
/// @return true if all the properties hold
bool well_formed(const Boxes &boxes, const std::vector<int> &kept, const float threshold) {
    const std::vector<int> order = order_by_score(boxes.score);
    if (order.empty())
        return kept.empty();
    if (kept.empty() || kept[0] != order[0])
        return false;

    // Each kept box is searched after the previous one, so the order must be the same.
    auto next = order.begin();
    for (const int k: kept) {
        next = std::find(next, order.end(), k);
        if (next == order.end())
            return false;
        ++next;
    }

    for (std::size_t a = 0; a < kept.size(); a++) {
        for (std::size_t b = a + 1; b < kept.size(); b++) {
            if (iou(box_at(boxes, kept[a]), box_at(boxes, kept[b])) > threshold)
                return false;
        }
    }

    const std::vector<int> greedy = greedy_seq_soa(boxes, threshold);
    for (const int i: order) {
        const bool here = std::find(kept.begin(), kept.end(), i) != kept.end();
        const bool in_greedy = std::find(greedy.begin(), greedy.end(), i) != greedy.end();
        if (here != in_greedy)
            return in_greedy;
    }
    return true;
}

/// Checks the results with 1 to 8 threads and every kind of schedule. With one thread they must
/// be those of the sequential version, with more threads they must be well formed.
void test_threads() {
    const std::vector<Boxes> scenes = exact_scenes();
    for (int threads = 1; threads <= 8; threads++) {
        CHECK(set_threads(threads) == threads);
        for (const char* schedule: {"static", "static,1", "dynamic,1", "dynamic,16", "guided,1"}) {
            set_schedule(parse_schedule(schedule));
            for (const Boxes &scene: scenes) {
                for (const float threshold: {0.3f, 0.5f, 0.7f}) {
                    const std::vector<int> kept = optimistic_omp_soa(scene, threshold);
                    const bool correct = threads == 1 ? kept == greedy_seq_soa(scene, threshold)
                                                      : well_formed(scene, kept, threshold);
                    CHECK(correct);
                    if (!correct) {
                        std::cerr << scene.score.size() << " boxes, threshold " << threshold
                                  << ", " << threads << " threads, " << schedule << "\n";
                    }
                }
            }
        }
    }
}

/// Checks the optimistic version of NMS.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    test_counterexample();
    test_threads();
    return check_status();
}
