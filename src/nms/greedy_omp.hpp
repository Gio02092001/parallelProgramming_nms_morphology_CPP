#pragma once

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "common/thread_times.hpp"
#include "common/timer.hpp"
#include "nms/box.hpp"
#include "nms/boxes.hpp"
#include "nms/order.hpp"
#include "nms/order_omp.hpp"

/// Runs greedy NMS with the inner loop divided among the threads: for each kept box, they
/// suppress together the later boxes that overlap it. The result is the same as that of
/// greedy_seq_soa. The number of threads is the one set before the call, with set_threads.
/// @param boxes the boxes, in any order; no score may be NaN
/// @param threshold largest IoU allowed between two kept boxes, from 0 to 1
/// @param parallel_sort true if the threads also share the sorting of the boxes
/// @param times if given, each thread adds the time that it spends in its parts of the inner loop,
///        without the waits. It must have a slot for each thread
/// @return positions in the input of the kept boxes, from the highest score to the lowest
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<int> greedy_omp_soa(const Boxes &boxes, const float threshold,
                                       const bool parallel_sort = false,
                                       ThreadTimes* const times = nullptr) {
    const std::vector<int> order =
        parallel_sort ? order_by_score_omp(boxes.score) : order_by_score(boxes.score);
    const Boxes sorted = arrange(boxes, order);
    const int n = order.size();

    std::vector<unsigned char> suppressed(n, 0); // 1 if a kept box overlaps this one too much
    // One region for the whole algorithm, so the threads start only once.
#pragma omp parallel default(none) shared(sorted, suppressed, n, threshold, times)
    {
        // Each thread has its own pointers. If the loop used the shared vectors, the compilers
        // would not vectorize it: a write to a flag might change the address of an array.
        const float* x1 = sorted.x1.data();
        const float* y1 = sorted.y1.data();
        const float* x2 = sorted.x2.data();
        const float* y2 = sorted.y2.data();
        unsigned char* flags = suppressed.data();
        double working_s = 0.0; // time of this thread in the inner loops

        // Every thread runs the outer loop and finds the same kept boxes.
        for (int i = 0; i < n; i++) {
            if (flags[i])
                continue;
            const Box current = box_at(sorted, i);
            const double start = times != nullptr ? wall_time() : 0.0;
            // Equal parts, because all the iterations have the same cost. This loop starts once for
            // each kept box, and schedule(runtime) would cost more than the work with few boxes.
            // With nowait the time of a thread does not include the wait for the others.
#pragma omp for schedule(static) nowait
            for (int j = i + 1; j < n; j++) {
                const Box other = {x1[j], y1[j], x2[j], y2[j], 0.0f}; // iou ignores the score
                flags[j] |= iou(current, other) > threshold;
            }
            if (times != nullptr)
                working_s += wall_time() - start;
            // This barrier is needed: the next boxes can be visited only when the suppressions of
            // this one are complete.
#pragma omp barrier
        }
        if (times != nullptr)
            times->add(working_s);
    }

    std::vector<int> kept;
    for (int i = 0; i < n; i++) {
        if (!suppressed[i])
            kept.push_back(order[i]);
    }
    return kept;
}

/// Runs greedy NMS on blocks of consecutive boxes, from the highest scores to the lowest. In each
/// block the threads first divide the boxes and compare them with those kept in the previous
/// blocks. Then one thread runs the sequential algorithm inside the block. The result is the same
/// as that of greedy_seq_soa. The number of threads and the schedule are those set before the
/// call, with set_threads and set_schedule.
/// @param boxes the boxes, in any order; no score may be NaN
/// @param threshold largest IoU allowed between two kept boxes, from 0 to 1
/// @param block number of boxes in a block; the last block can have fewer
/// @param serial_s if given, the time spent in the part done by one thread is added here, in
///        seconds. It does not include the sorting and the waits of the other threads
/// @param parallel_sort true if the threads also share the sorting of the boxes
/// @param region_s if given, the time spent in the parallel region is added here, in seconds. The
///        rest of the time of the function is sequential, unless parallel_sort is true
/// @return positions in the input of the kept boxes, from the highest score to the lowest
/// @throws std::invalid_argument if block is not positive
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<int> greedy_blocks_omp_soa(const Boxes &boxes, const float threshold,
                                              const int block, double* const serial_s = nullptr,
                                              const bool parallel_sort = false,
                                              double* const region_s = nullptr) {
    if (block < 1) throw std::invalid_argument("the block size must be positive");
    const std::vector<int> order =
        parallel_sort ? order_by_score_omp(boxes.score) : order_by_score(boxes.score);
    Boxes sorted = arrange(boxes, order);
    const int n = order.size();

    std::vector<unsigned char> suppressed(n, 0); // 1 if a kept box overlaps this one too much
    // All the memory is allocated here, because an exception must not leave a parallel region.
    std::vector<int> kept(n);
    int kept_count = 0;
    const double region_start = region_s != nullptr ? wall_time() : 0.0;
#pragma omp parallel default(none) shared(order, sorted, suppressed, kept, kept_count, n, threshold, block, serial_s)
    {
        // Each thread has its own pointers, as in greedy_omp_soa.
        const float* x1 = sorted.x1.data();
        const float* y1 = sorted.y1.data();
        const float* x2 = sorted.x2.data();
        const float* y2 = sorted.y2.data();
        unsigned char* flags = suppressed.data();

        int begin = 0;
        while (begin < n) {
            const int end = begin + std::min(block, n - begin);

            // The boxes kept so far are at the start of the arrays: see below.
            const int previous = kept_count;
#pragma omp for schedule(runtime)
            for (int j = begin; j < end; j++) {
                const Box other = {x1[j], y1[j], x2[j], y2[j], 0.0f}; // iou ignores the score
                // A local variable: the threads write each shared flag only once.
                int overlaps = 0;
                for (int k = 0; k < previous; k++) {
                    const Box current = {x1[k], y1[k], x2[k], y2[k], 0.0f};
                    overlaps |= iou(current, other) > threshold;
                }
                flags[j] = overlaps;
            }

            // The boxes of a block depend on each other, so one thread visits them in order. The
            // other threads wait at the end of single: the next block needs all the kept boxes.
#pragma omp single
            {
                const double start = serial_s != nullptr ? wall_time() : 0.0;
                for (int i = begin; i < end; i++) {
                    if (flags[i])
                        continue;
                    const Box current = box_at(sorted, i);
                    for (int j = i + 1; j < end; j++) {
                        const Box other = {x1[j], y1[j], x2[j], y2[j], 0.0f};
                        flags[j] |= iou(current, other) > threshold;
                    }
                    kept[kept_count] = order[i];
                    // Kept boxes move to the start of the arrays, so the next blocks read them one
                    // after the other. This replaces only boxes already visited: kept_count <= i.
                    copy_box(sorted, i, kept_count);
                    kept_count++;
                }
                if (serial_s != nullptr)
                    *serial_s += wall_time() - start;
            }
            begin = end;
        }
    }
    if (region_s != nullptr)
        *region_s += wall_time() - region_start;

    kept.resize(kept_count);
    return kept;
}
