#pragma once

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "common/aligned.hpp"
#include "nms/order.hpp"

// Largest part that one task sorts alone. On the laptop of the measurements sorting this many
// boxes takes about 11 microseconds, 5 times a synchronization of 8 threads: with much smaller
// parts the management of the tasks could cost more than the work.
constexpr int SORT_CUTOFF = 256;

/// Sorts some positions of boxes by score, with merge sort: one task sorts the first half, the
/// current one sorts the second half, then the two halves are merged. Call it from one thread of
/// a parallel region: the other threads execute the tasks.
/// @param scores the scores of all the boxes; none may be NaN
/// @param order the positions to sort, replaced by the sorted ones
/// @param buffer space for n positions, overwritten
/// @param n number of positions
/// @param cutoff largest part sorted without new tasks, at least 1
inline void sort_with_tasks(const float* scores, int* order, int* buffer, const int n,
                            const int cutoff) {
    const auto comes_before = [scores](const int a, const int b) {
        return visited_before(scores[a], a, scores[b], b);
    };
    if (n <= cutoff) {
        std::sort(order, order + n, comes_before);
        return;
    }

    const int half = n / 2;
#pragma omp task default(none) firstprivate(scores, order, buffer, half, cutoff)
    sort_with_tasks(scores, order, buffer, half, cutoff);
    sort_with_tasks(scores, order + half, buffer + half, n - half, cutoff);
    // Both halves must be sorted before the merge.
#pragma omp taskwait
    std::merge(order, order + half, order + half, order + n, buffer, comes_before);
    std::copy(buffer, buffer + n, order);
}

/// Finds the order of the visit as order_by_score, but the threads share the work. The result is
/// the same. The number of threads is the one set before the call, with set_threads.
/// @param scores the scores of the boxes; none may be NaN
/// @param cutoff largest part that one task sorts alone
/// @return positions of the boxes, from the highest score to the lowest
/// @throws std::invalid_argument if cutoff is not positive
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<int> order_by_score_omp(const AlignedVector<float> &scores,
                                           const int cutoff = SORT_CUTOFF) {
    if (cutoff < 1) throw std::invalid_argument("the cutoff must be positive");
    const int n = scores.size();
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0); // 0, 1, 2, ...
    // Allocated here, because an exception must not leave a parallel region.
    std::vector<int> buffer(n);
#pragma omp parallel default(none) shared(scores, order, buffer, n, cutoff)
    {
        // One thread starts the sort. The others execute the tasks while they wait at the end of
        // single. Do not add nowait: with it libomp 18 sometimes crashes when the number of
        // threads is not the same as in the previous region.
#pragma omp single
        sort_with_tasks(scores.data(), order.data(), buffer.data(), n, cutoff);
    }
    return order;
}
