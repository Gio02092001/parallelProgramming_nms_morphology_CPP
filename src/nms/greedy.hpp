#pragma once

#include <vector>

#include "nms/box.hpp"
#include "nms/order.hpp"

/// Runs greedy NMS on one core, with the boxes as an array of structures (AoS). It visits the
/// boxes from the highest score to the lowest, keeps each box that is not suppressed, and
/// suppresses the later boxes that overlap it too much.
/// @param boxes the boxes, in any order; no score may be NaN
/// @param threshold largest IoU allowed between two kept boxes, from 0 to 1
/// @return positions in the input of the kept boxes, from the highest score to the lowest
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<int> greedy_seq_aos(const std::vector<Box> &boxes, const float threshold) {
    const std::vector<int> order = order_by_score(boxes);
    const int n = order.size();

    // The hot loop reads the boxes one after the other, so they are copied in the order of
    // the visit.
    std::vector<Box> sorted;
    sorted.reserve(n);
    for (const int position: order)
        sorted.push_back(boxes[position]);

    std::vector<unsigned char> suppressed(n, 0); // 1 if a kept box overlaps this one too much
    std::vector<int> kept;
    for (int i = 0; i < n; i++) {
        if (suppressed[i])
            continue;
        kept.push_back(order[i]);
        const Box current = sorted[i];
        // The loop has no if: it also computes the IoU of the boxes already suppressed. All the
        // iterations do the same work, which SIMD needs, and |= never clears a 1.
        for (int j = i + 1; j < n; j++)
            suppressed[j] |= iou(current, sorted[j]) > threshold;
    }
    return kept;
}
