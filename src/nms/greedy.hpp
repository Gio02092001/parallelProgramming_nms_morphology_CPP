#pragma once

#include <vector>

#include "nms/box.hpp"
#include "nms/boxes.hpp"
#include "nms/order.hpp"

/// Copies the boxes in the order of the visit, so that the hot loop of NMS reads them one after
/// the other.
/// @param boxes the boxes
/// @param order positions in boxes, in the order of the visit
/// @return the boxes: the first one is boxes[order[0]]
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<Box> arrange(const std::vector<Box> &boxes, const std::vector<int> &order) {
    std::vector<Box> arranged;
    arranged.reserve(order.size());
    for (const int position: order)
        arranged.push_back(boxes[position]);
    return arranged;
}

/// Runs greedy NMS on one core, with the boxes as an array of structures (AoS). It visits the
/// boxes from the highest score to the lowest, keeps each box that is not suppressed, and
/// suppresses the later boxes that overlap it too much.
/// @param boxes the boxes, in any order; no score may be NaN
/// @param threshold largest IoU allowed between two kept boxes, from 0 to 1
/// @return positions in the input of the kept boxes, from the highest score to the lowest
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<int> greedy_seq_aos(const std::vector<Box> &boxes, const float threshold) {
    const std::vector<int> order = order_by_score(boxes);
    const std::vector<Box> sorted = arrange(boxes, order);
    const int n = sorted.size();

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

/// Runs the same algorithm as greedy_seq_aos, with the boxes as a structure of arrays (SoA) in
/// the hot loop. The result is the same.
/// @param boxes the boxes, in any order; no score may be NaN
/// @param threshold largest IoU allowed between two kept boxes, from 0 to 1
/// @return positions in the input of the kept boxes, from the highest score to the lowest
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<int> greedy_seq_soa(const std::vector<Box> &boxes, const float threshold) {
    const std::vector<int> order = order_by_score(boxes);
    const Boxes sorted = to_soa(arrange(boxes, order));
    const int n = order.size();

    std::vector<unsigned char> suppressed(n, 0); // 1 if a kept box overlaps this one too much
    std::vector<int> kept;
    for (int i = 0; i < n; i++) {
        if (suppressed[i])
            continue;
        kept.push_back(order[i]);
        const Box current = box_at(sorted, i);
        for (int j = i + 1; j < n; j++)
            suppressed[j] |= iou(current, box_at(sorted, j)) > threshold;
    }
    return kept;
}
