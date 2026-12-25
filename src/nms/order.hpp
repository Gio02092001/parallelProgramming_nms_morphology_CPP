#pragma once

#include <algorithm>
#include <numeric>
#include <vector>

#include "common/aligned.hpp"
#include "nms/box.hpp"
#include "nms/boxes.hpp"

/// Says which of two boxes NMS visits first: the one with the higher score or, if the scores are
/// equal, the one at the lower position. Two boxes are never equal, so there is only one order.
/// @param score_a score of the first box; not NaN, because NaN cannot be compared
/// @param a position of the first box in the input
/// @param score_b score of the second box; not NaN
/// @param b position of the second box in the input
/// @return true if the first box comes before the second one
inline bool visited_before(const float score_a, const int a, const float score_b, const int b) {
    if (score_a != score_b)
        return score_a > score_b;
    return a < b;
}

/// Finds the order in which NMS visits the boxes: from the highest score to the lowest. Boxes
/// with the same score keep the order they have in the input.
/// @tparam Score type of score, deduced by the compiler
/// @param n number of boxes
/// @param score function that gives the score of the box at a position; no score may be NaN,
///        because NaN cannot be compared
/// @return positions of the boxes in the input: the first one has the highest score
/// @throws std::bad_alloc if there is not enough memory
template <typename Score>
std::vector<int> order_by(const int n, const Score &score) {
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0); // 0, 1, 2, ...
    std::sort(order.begin(), order.end(), [&score](const int a, const int b) {
        return visited_before(score(a), a, score(b), b);
    });
    return order;
}

/// Finds the order of the visit for boxes in an array of structures, as in order_by.
/// @param boxes the boxes; no score may be NaN. They are not moved
/// @return positions of the boxes, from the highest score to the lowest
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<int> order_by_score(const std::vector<Box> &boxes) {
    return order_by(boxes.size(), [&boxes](const int i) { return boxes[i].score; });
}

/// Finds the order of the visit for boxes in a structure of arrays, as in order_by.
/// @param scores the scores of the boxes; none may be NaN
/// @return positions of the boxes, from the highest score to the lowest
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<int> order_by_score(const AlignedVector<float> &scores) {
    return order_by(scores.size(), [&scores](const int i) { return scores[i]; });
}

/// Copies some elements, for example the boxes in the order of the visit, so that the hot loop of
/// NMS reads them one after the other.
/// @tparam Vector a std::vector or an AlignedVector
/// @param elements the elements
/// @param positions positions of the elements to copy
/// @return the copied elements: the first one is elements[positions[0]]
/// @throws std::bad_alloc if there is not enough memory
template <typename Vector>
Vector arrange(const Vector &elements, const std::vector<int> &positions) {
    Vector arranged;
    arranged.reserve(positions.size());
    for (const int position: positions)
        arranged.push_back(elements[position]);
    return arranged;
}

/// Copies some boxes of a structure of arrays, one field at a time.
/// @param boxes the boxes, one array per field
/// @param positions positions of the boxes to copy
/// @return the copied boxes: the first one is the box at positions[0]
/// @throws std::bad_alloc if there is not enough memory
inline Boxes arrange(const Boxes &boxes, const std::vector<int> &positions) {
    return {arrange(boxes.x1, positions), arrange(boxes.y1, positions),
            arrange(boxes.x2, positions), arrange(boxes.y2, positions),
            arrange(boxes.score, positions), arrange(boxes.label, positions)};
}
