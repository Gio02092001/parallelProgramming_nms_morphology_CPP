#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "check.hpp"
#include "common/omp_setup.hpp"
#include "exact.hpp"
#include "nms/box.hpp"
#include "nms/boxes.hpp"
#include "nms/greedy.hpp"
#include "nms/grid_omp.hpp"
#include "nms/order.hpp"

/// Shows with few boxes why the result can differ from greedy NMS, for each kind of border.
void test_counterexamples() {
    // Each box overlaps only its neighbours too much: their IoU is 60 / 140. For the others it is
    // 20 / 180 or 0. The centres have x = 9, 13, 17 and 21, so with cells of 10 pixels box 0 is in
    // the first cell, boxes 1 and 2 are in the second one, and box 3 is in the third one.
    const Boxes chain = to_soa({{4, 0, 14, 10, 0.9f},
                                {8, 0, 18, 10, 0.8f},
                                {12, 0, 22, 10, 0.7f},
                                {16, 0, 26, 10, 0.6f}});
    CHECK((greedy_seq_soa(chain, 0.3f) == std::vector<int>{0, 2}));

    // The second cell does not see box 0, so it keeps box 1, which suppresses box 2. The third
    // cell keeps box 3, because it does not see box 2.
    CHECK((grid_omp_soa(chain, 0.3f, 10, Border::NONE) == std::vector<int>{0, 1, 3}));

    // Now box 0 suppresses box 1, but box 2 is already lost and box 3 stays.
    CHECK((grid_omp_soa(chain, 0.3f, 10, Border::REFINE) == std::vector<int>{0, 3}));

    // The second cell sees all the boxes and is right. The third one sees boxes 1, 2 and 3, but not
    // box 0: for it box 1 is kept and suppresses box 2, so it keeps box 3. Boxes 2 and 3 overlap
    // too much and are both kept.
    CHECK((grid_omp_soa(chain, 0.3f, 10, Border::HALO) == std::vector<int>{0, 2, 3}));

    // With cells of 3 pixels, boxes 2 and 3 are two cells apart. The halo has four cells on each
    // side, so all the cells with a box see the whole chain.
    CHECK((grid_omp_soa(chain, 0.3f, 3, Border::HALO) == std::vector<int>{0, 2}));

    // The same chain, vertical and with boxes 2 pixels wide: the halo must be as large in this
    // direction too, and it depends on the longest side, not on the width.
    const Boxes tall = to_soa({{0, 4, 2, 14, 0.9f},
                               {0, 8, 2, 18, 0.8f},
                               {0, 12, 2, 22, 0.7f},
                               {0, 16, 2, 26, 0.6f}});
    CHECK((greedy_seq_soa(tall, 0.3f) == std::vector<int>{0, 2}));
    CHECK((grid_omp_soa(tall, 0.3f, 3, Border::HALO) == std::vector<int>{0, 2}));

    // With the halo a box can also be missing. Here the neighbours have an IoU of 19 / 61, and
    // boxes 0 and 2 are apart. The centres have x = 39, 60 and 81, so with cells of 40 pixels each
    // box has its own cell. The third cell does not see box 0, so box 1 suppresses box 2.
    const Boxes far = to_soa(
        {{19, 0, 59, 40, 0.9f}, {40, 0, 80, 40, 0.8f}, {61, 0, 101, 40, 0.7f}});
    CHECK((greedy_seq_soa(far, 0.3f) == std::vector<int>{0, 2}));
    CHECK(grid_omp_soa(far, 0.3f, 40, Border::HALO) == std::vector<int>{0});
}

/// Checks the borders of a cell in all the directions. Two boxes with an IoU of at least 81 / 119
/// are in the same cell or in two cells that touch, also only at a corner. They have the same
/// score, so the first one of the input is the best, also when its cell comes after the other.
void test_directions() {
    const std::vector<int> both = {0, 1};
    const std::vector<int> best = {0};
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            // The first centre is in the cell from 10 to 20, half a pixel from the border in the
            // direction to check. The second one is on the other side of that border.
            const float x = 10.0f + 4.5f * dx;
            const float y = 10.0f + 4.5f * dy;
            const Boxes pair = to_soa({{x, y, x + 10, y + 10, 0.9f},
                                       {x + dx, y + dy, x + dx + 10, y + dy + 10, 0.9f}});
            const bool same_cell = dx == 0 && dy == 0;
            CHECK(grid_omp_soa(pair, 0.5f, 10, Border::NONE) == (same_cell ? best : both));
            CHECK(grid_omp_soa(pair, 0.5f, 10, Border::HALO) == best);
            CHECK(grid_omp_soa(pair, 0.5f, 10, Border::REFINE) == best);
        }
    }
}

/// Checks a grid of one cell, where the result must be exact, and the sides that are not valid.
void test_side() {
    const int huge = std::numeric_limits<int>::max();
    for (const Boxes &scene: exact_scenes()) {
        for (const Border border: {Border::NONE, Border::HALO, Border::REFINE})
            CHECK(grid_omp_soa(scene, 0.5f, huge, border) == greedy_seq_soa(scene, 0.5f));
    }

    // A box partly outside the image can have a negative centre. Here the first centre is at -11
    // and the second one at -9: both boxes must go in the first cell, not one cell apart.
    const Boxes left = to_soa({{-36, 0, 14, 30, 0.9f}, {-34, 0, 16, 30, 0.8f}});
    const Boxes above = to_soa({{0, -36, 30, 14, 0.9f}, {0, -34, 30, 16, 0.8f}});
    CHECK(grid_omp_soa(left, 0.5f, 10, Border::NONE) == std::vector<int>{0});
    CHECK(grid_omp_soa(above, 0.5f, 10, Border::NONE) == std::vector<int>{0});

    // With a side of 1 pixel the second scene needs 10^10 cells.
    const Boxes wide = to_soa({{0, 0, 200000, 200000, 0.9f}});
    for (const auto &[scene, side]: {std::pair(left, 0), std::pair(wide, 1)}) {
        bool thrown = false;
        try {
            grid_omp_soa(scene, 0.5f, side, Border::NONE);
        } catch (const std::invalid_argument &) {
            thrown = true;
        }
        CHECK(thrown);
    }
}

/// Tells if a list of kept boxes has the properties that hold for every kind of border: valid
/// positions from the highest score to the lowest, each at most once, and the best box is kept.
/// @param boxes the input of NMS
/// @param kept the positions to check
/// @return true if all the properties hold
bool well_formed(const Boxes &boxes, const std::vector<int> &kept) {
    const int n = boxes.score.size();
    for (std::size_t a = 0; a < kept.size(); a++) {
        if (kept[a] < 0 || kept[a] >= n)
            return false;
        if (a > 0 && !visited_before(boxes.score[kept[a - 1]], kept[a - 1], boxes.score[kept[a]],
                                     kept[a]))
            return false;
    }
    return n == 0 ? kept.empty() : !kept.empty() && kept[0] == order_by_score(boxes.score)[0];
}

/// Tells if two kept boxes overlap too much.
/// @param boxes the input of NMS
/// @param kept positions of the kept boxes
/// @param threshold the threshold given to NMS
/// @return true if there is at least one such pair
bool overlapping_pair(const Boxes &boxes, const std::vector<int> &kept, const float threshold) {
    for (std::size_t a = 0; a < kept.size(); a++) {
        for (std::size_t b = a + 1; b < kept.size(); b++) {
            if (iou(box_at(boxes, kept[a]), box_at(boxes, kept[b])) > threshold)
                return true;
        }
    }
    return false;
}

/// Checks the results with 1 to 8 threads and every kind of schedule: they must be well formed, the
/// same as with one thread and, with REFINE, without boxes that overlap too much. The boxes of
/// make_scene have sides from 14 to 156 pixels, so some cells are smaller than most boxes and the
/// others are larger than all.
void test_threads() {
    for (const Boxes &scene: exact_scenes()) {
        for (const Border border: {Border::NONE, Border::HALO, Border::REFINE}) {
            for (const int side: {32, 200}) {
                for (const float threshold: {0.3f, 0.5f, 0.7f}) {
                    set_threads(1);
                    set_schedule({"static", 0});
                    const std::vector<int> one = grid_omp_soa(scene, threshold, side, border);
                    CHECK(well_formed(scene, one));
                    if (border == Border::REFINE)
                        CHECK(!overlapping_pair(scene, one, threshold));

                    for (int threads = 2; threads <= 8; threads++) {
                        CHECK(set_threads(threads) == threads);
                        for (const char* kind: {"static", "static,1", "dynamic,1", "guided,1"}) {
                            set_schedule(parse_schedule(kind));
                            const bool same = grid_omp_soa(scene, threshold, side, border) == one;
                            CHECK(same);
                            if (!same) {
                                std::cerr << scene.score.size() << " boxes, threshold " << threshold
                                          << ", side " << side << ", " << threads << " threads, "
                                          << kind << "\n";
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Checks the version of NMS with a grid.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    test_counterexamples();
    test_directions();
    test_side();
    test_threads();
    return check_status();
}
