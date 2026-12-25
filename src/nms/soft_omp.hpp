#pragma once

#include <limits>
#include <numeric>
#include <vector>

#include "nms/box.hpp"
#include "nms/boxes.hpp"
#include "nms/order.hpp"
#include "nms/soft.hpp"

// The best box found so far in a search among the boxes that are left. The initial values mean
// that no box has been found yet: every box is better.
struct BestBox {
    float score = -std::numeric_limits<float>::infinity();
    int position = std::numeric_limits<int>::max(); // in the input: it decides the ties
    int index = -1;                                 // in the arrays of the boxes that are left
};

/// Chooses the better of two boxes. The order of the calls does not change the final result,
/// because two boxes are never equal: this is what a reduction needs.
/// @param a first box; its score is not NaN
/// @param b second box; its score is not NaN
/// @return the box that Soft-NMS visits first
inline BestBox better_of(const BestBox &a, const BestBox &b) {
    return visited_before(b.score, b.position, a.score, a.position) ? b : a;
}

// Teaches OpenMP a new reduction, because max gives the highest score but not which box has it.
// Each thread starts with no box, and at the end OpenMP joins the results with better_of.
#pragma omp declare reduction(best_box:BestBox : omp_out = better_of(omp_out, omp_in)) initializer(omp_priv = BestBox())

/// Runs Soft-NMS with two loops divided among the threads: the search for the highest score and
/// the update of the scores. The result is the same as that of soft_seq_soa. The number of
/// threads is the one set before the call, with set_threads.
/// @param boxes the boxes, in any order; no score may be NaN
/// @param options kind of decay, its parameter and the minimum score
/// @return the kept boxes with their new scores, from the highest to the lowest
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<ScoredBox> soft_omp_soa(const Boxes &boxes, const SoftOptions &options) {
    Boxes left = boxes; // a copy: the first n boxes are still to be visited
    const int total = boxes.score.size();
    std::vector<int> position(total);
    std::iota(position.begin(), position.end(), 0); // 0, 1, 2, ...

    std::vector<ScoredBox> kept;
    // All the memory is allocated here, because an exception must not leave a parallel region.
    kept.reserve(total);
    BestBox best;
    Box chosen = {}; // the box with the highest score, which the threads compare with the others
#pragma omp parallel default(none) shared(left, position, kept, best, chosen, options, total)
    {
        // Each thread has its own pointers, as in greedy_omp_soa.
        const float* x1 = left.x1.data();
        const float* y1 = left.y1.data();
        const float* x2 = left.x2.data();
        const float* y2 = left.y2.data();
        float* score = left.score.data();
        const int* place = position.data();

        for (int n = total; n > 0; n--) {
            // Each thread searches its own part. The results are joined at the end of the loop.
            // Both loops use schedule(static), for the same reason as in greedy_omp_soa.
#pragma omp for schedule(static) reduction(best_box : best)
            for (int j = 0; j < n; j++)
                best = better_of(best, {score[j], place[j], j});

            // One thread changes the shared data. The others wait at the end of single, because
            // they need the chosen box and the arrays already in order.
            const int last = n - 1;
#pragma omp single
            {
                chosen = box_at(left, best.index);
                if (chosen.score >= options.min_score) {
                    kept.push_back({best.position, chosen.score});
                    // The last box takes the place of the one just kept, as in soft_seq_soa.
                    copy_box(left, last, best.index);
                    position[best.index] = position[last];
                }
                best = BestBox(); // the next search starts again
            }

            // Every thread reads the same box, so all of them stop at the same time.
            const Box current = chosen;
            if (current.score < options.min_score)
                break;
            // No barrier is needed here. The next search has the same number of iterations and the
            // same static schedule, so each thread reads only the scores that it has updated.
#pragma omp for schedule(static) nowait
            for (int j = 0; j < last; j++) {
                const Box other = {x1[j], y1[j], x2[j], y2[j], 0.0f}; // iou ignores the score
                score[j] *= decay_factor(iou(current, other), options);
            }
        }
    }
    return kept;
}

/// Runs Matrix NMS with the boxes divided among the threads. The result is the same as that of
/// matrix_seq_soa, because one thread does all the work for a box, with the same operations in the
/// same order. The number of threads and the schedule are those set before the call, with
/// set_threads and set_schedule. Each box is compared with all the better ones, so the last boxes
/// need more work than the first ones: with equal parts the last thread is the slowest.
/// @param boxes the boxes, in any order; no score may be NaN
/// @param options kind of decay, sigma and the minimum score, as in matrix_seq_soa
/// @return the kept boxes with their new scores, from the highest to the lowest
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<ScoredBox> matrix_omp_soa(const Boxes &boxes, const SoftOptions &options) {
    SoftOptions any_overlap = options;
    any_overlap.threshold = 0.0f;
    const std::vector<int> order = order_by_score(boxes.score);
    const Boxes sorted = arrange(boxes, order);
    const int n = order.size();

    // For each box, the factor of its largest IoU with a better box: 1 if it overlaps none.
    std::vector<float> own_factor(n);
    AlignedVector<float> decayed = boxes.score; // the new scores, in the order of the input
#pragma omp parallel default(none) shared(sorted, order, own_factor, decayed, any_overlap, n)
    {
#pragma omp for schedule(runtime)
        for (int i = 0; i < n; i++)
            own_factor[i] = own_decay(sorted, i, any_overlap);

        // The barrier at the end of the first loop is needed: a box reads the factors of all the
        // better ones, which other threads may have computed.
#pragma omp for schedule(runtime)
        for (int j = 0; j < n; j++)
            decayed[order[j]] *= matrix_decay(sorted, own_factor, j, any_overlap);
    }
    return keep_high_scores(decayed, options.min_score); // the order can be a new one
}
