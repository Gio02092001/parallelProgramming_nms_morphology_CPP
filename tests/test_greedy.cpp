#include <vector>

#include "check.hpp"
#include "nms/greedy.hpp"

/// Checks greedy NMS on examples computed by hand.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    // Squares of side 10, moved along x. Two squares at distance d have IoU (10 - d) / (10 + d).
    const std::vector<Box> boxes = {
        {20, 0, 30, 10, 0.6f}, // 0: kept, far from 1 and 3
        {0, 0, 10, 10, 0.9f},  // 1: kept, highest score
        {2, 0, 12, 10, 0.8f},  // 2: suppressed by 1, IoU 8 / 12
        {5, 0, 15, 10, 0.7f},  // 3: kept, IoU 5 / 15 with 1; 7 / 13 with 2, which is suppressed
        {20, 0, 30, 10, 0.6f}, // 4: suppressed by 0, same box and score but higher position
        {1, 0, 11, 10, 0.5f},  // 5: suppressed by 1, IoU 9 / 11; 3 must not undo it, IoU 6 / 14
    };
    CHECK((greedy_seq_aos(boxes, 0.5f) == std::vector<int>{1, 3, 0}));
    // With a lower threshold box 1 suppresses box 3 too.
    CHECK((greedy_seq_aos(boxes, 0.25f) == std::vector<int>{1, 0}));

    // An IoU equal to the threshold does not suppress: here it is 50 / 100.
    const std::vector<Box> half = {{0, 0, 10, 10, 0.9f}, {0, 0, 5, 10, 0.8f}};
    CHECK((greedy_seq_aos(half, 0.5f) == std::vector<int>{0, 1}));
    CHECK((greedy_seq_aos(half, 0.49f) == std::vector<int>{0}));

    CHECK(greedy_seq_aos({}, 0.5f).empty());
    CHECK((greedy_seq_aos({{0, 0, 10, 10, 0.9f}}, 0.5f) == std::vector<int>{0}));

    return check_status();
}
