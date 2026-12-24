#pragma once

#include <algorithm>
#include <numeric>
#include <vector>

#include "nms/box.hpp"

/// Finds the order in which NMS visits the boxes: from the highest score to the lowest. Boxes
/// with the same score keep the order they have in the input. The boxes are not moved.
/// @param boxes the boxes; no score may be NaN, because NaN cannot be compared
/// @return positions of the boxes in the input: the first one has the highest score
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<int> order_by_score(const std::vector<Box> &boxes) {
    std::vector<int> order(boxes.size());
    std::iota(order.begin(), order.end(), 0); // 0, 1, 2, ...
    std::sort(order.begin(), order.end(), [&boxes](const int a, const int b) {
        if (boxes[a].score != boxes[b].score)
            return boxes[a].score > boxes[b].score;
        // std::sort may swap equal elements. Comparing the positions leaves no equal elements,
        // so the result is always the same.
        return a < b;
    });
    return order;
}
