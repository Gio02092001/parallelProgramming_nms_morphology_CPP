#pragma once

#include <vector>

#include "nms/box.hpp"
#include "nms/boxes.hpp"
#include "nms/order.hpp"

/// Runs greedy NMS with the inner loop divided among the threads: for each kept box, they
/// suppress together the later boxes that overlap it. The result is the same as that of
/// greedy_seq_soa. The number of threads and the schedule are those set before the call, with
/// set_threads and set_schedule.
/// @param boxes the boxes, in any order; no score may be NaN
/// @param threshold largest IoU allowed between two kept boxes, from 0 to 1
/// @return positions in the input of the kept boxes, from the highest score to the lowest
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<int> greedy_omp_soa(const Boxes &boxes, const float threshold) {
    const std::vector<int> order = order_by_score(boxes.score);
    const Boxes sorted = arrange(boxes, order);
    const int n = order.size();

    std::vector<unsigned char> suppressed(n, 0); // 1 if a kept box overlaps this one too much
    // One region for the whole algorithm, so the threads start only once.
#pragma omp parallel default(none) shared(sorted, suppressed, n, threshold)
    {
        // Each thread has its own pointers. If the loop used the shared vectors, the compilers
        // would not vectorize it: a write to a flag might change the address of an array.
        const float* x1 = sorted.x1.data();
        const float* y1 = sorted.y1.data();
        const float* x2 = sorted.x2.data();
        const float* y2 = sorted.y2.data();
        unsigned char* flags = suppressed.data();

        // Every thread runs the outer loop and finds the same kept boxes.
        for (int i = 0; i < n; i++) {
            if (flags[i])
                continue;
            const Box current = box_at(sorted, i);
            // The barrier at the end of this loop is needed: the next boxes can be visited only
            // when the suppressions of this one are complete.
#pragma omp for schedule(runtime)
            for (int j = i + 1; j < n; j++) {
                const Box other = {x1[j], y1[j], x2[j], y2[j], 0.0f}; // iou ignores the score
                flags[j] |= iou(current, other) > threshold;
            }
        }
    }

    std::vector<int> kept;
    for (int i = 0; i < n; i++) {
        if (!suppressed[i])
            kept.push_back(order[i]);
    }
    return kept;
}
