#pragma once

#include <algorithm>
#include <vector>

#include "nms/box.hpp"
#include "nms/boxes.hpp"
#include "nms/order.hpp"

// Number of boxes that visit_box compares before it writes their flags.
constexpr int COMPARE_BLOCK = 64;

/// Visits one box: if no thread has suppressed it yet, suppresses the later boxes that overlap it
/// too much. Different threads can visit different boxes at the same time.
/// @param sorted the boxes, from the highest score to the lowest
/// @param i the box to visit, as a position in sorted
/// @param threshold largest IoU allowed between two kept boxes, from 0 to 1
/// @param flags one flag for each box: 1 if it is suppressed, otherwise 0. The flags of the boxes
///        after i can change from 0 to 1, never back
inline void visit_box(const Boxes &sorted, const int i, const float threshold,
                      unsigned char* flags) {
    // Another thread can write this flag now, so the access must be atomic. If that thread is
    // late, box i still looks not suppressed: this is why the result can differ from greedy NMS.
    unsigned char suppressed;
#pragma omp atomic read
    suppressed = flags[i];
    if (suppressed)
        return;

    const float* x1 = sorted.x1.data();
    const float* y1 = sorted.y1.data();
    const float* x2 = sorted.x2.data();
    const float* y2 = sorted.y2.data();
    const int n = sorted.score.size();
    const Box current = box_at(sorted, i);
    for (int begin = i + 1; begin < n; begin += COMPARE_BLOCK) {
        const int count = std::min(COMPARE_BLOCK, n - begin);
        // The compilers do not vectorize a loop with atomic writes, so the comparisons have their
        // own loop, which writes only memory of this thread.
        unsigned char overlaps[COMPARE_BLOCK];
        unsigned char any = 0;
        for (int b = 0; b < count; b++) {
            const int j = begin + b;
            const Box other = {x1[j], y1[j], x2[j], y2[j], 0.0f}; // iou ignores the score
            overlaps[b] = iou(current, other) > threshold;
            any |= overlaps[b];
        }
        // With many boxes, most blocks have nothing to suppress.
        if (!any)
            continue;
        for (int b = 0; b < count; b++) {
            if (overlaps[b]) {
#pragma omp atomic write
                flags[begin + b] = 1;
            }
        }
    }
}

/// Runs NMS with the boxes divided among the threads, which do not wait for each other. A box can
/// be visited before a better box has suppressed it. Then it suppresses other boxes, although
/// greedy NMS would not let it, and it can be suppressed later. So with more than one thread the
/// result can change from run to run, and it can differ from that of greedy_seq_soa: some boxes
/// are missing, and because of them others can be extra. Two kept boxes never overlap too much.
/// The number of threads and the schedule are those set before the call, with set_threads and
/// set_schedule.
/// @param boxes the boxes, in any order; no score may be NaN
/// @param threshold largest IoU allowed between two kept boxes, from 0 to 1
/// @return positions in the input of the kept boxes, from the highest score to the lowest
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<int> optimistic_omp_soa(const Boxes &boxes, const float threshold) {
    const std::vector<int> order = order_by_score(boxes.score);
    const Boxes sorted = arrange(boxes, order);
    const int n = order.size();

    std::vector<unsigned char> suppressed(n, 0); // 1 if a visited box overlaps this one too much
#pragma omp parallel for default(none) shared(sorted, suppressed, n, threshold) schedule(runtime)
    for (int i = 0; i < n; i++)
        visit_box(sorted, i, threshold, suppressed.data());

    // The flags are read after the barrier at the end of the loop, when they are final.
    std::vector<int> kept;
    for (int i = 0; i < n; i++) {
        if (!suppressed[i])
            kept.push_back(order[i]);
    }
    return kept;
}
