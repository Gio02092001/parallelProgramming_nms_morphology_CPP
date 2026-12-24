#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include "nms/box.hpp"
#include "nms/boxes.hpp"
#include "nms/order.hpp"

// How Soft-NMS lowers the score of a box that overlaps a better one.
enum class Decay {
    LINEAR,  // times 1 - IoU, only if the IoU is larger than the threshold
    GAUSSIAN // times exp(-IoU^2 / sigma), always
};

// The options of Soft-NMS.
struct SoftOptions {
    Decay decay = Decay::GAUSSIAN;
    float threshold = 0.5f;   // used only by LINEAR, from 0 to 1
    float sigma = 0.5f;       // used only by GAUSSIAN, larger than 0: a small one decays more
    float min_score = 0.001f; // at least 0: boxes with a lower score are discarded
};

// A box kept by Soft-NMS.
struct ScoredBox {
    int position; // in the input
    float score;  // after the decay
};

/// Computes the factor that multiplies the score of a box.
/// @param overlap IoU between the box and a better one
/// @param options kind of decay and its parameter
/// @return factor from 0 to 1: 1 leaves the score as it is
inline float decay_factor(const float overlap, const SoftOptions &options) {
    if (options.decay == Decay::GAUSSIAN)
        return std::exp(-overlap * overlap / options.sigma);
    return overlap > options.threshold ? 1.0f - overlap : 1.0f;
}

/// Finds the highest score. If more boxes have it, the one that comes first in the input wins.
/// @param score score of each box; none may be NaN
/// @param position position in the input of each box
/// @param n number of boxes to look at, at least 1
/// @return index of the box in the two arrays
inline int index_of_best(const AlignedVector<float> &score, const std::vector<int> &position,
                         const int n) {
    int best = 0;
    for (int j = 1; j < n; j++) {
        if (score[j] > score[best] || (score[j] == score[best] && position[j] < position[best]))
            best = j;
    }
    return best;
}

/// Runs Soft-NMS on one core, with the boxes as a structure of arrays (SoA). It takes the box
/// with the highest score and lowers the scores of the boxes that overlap it, then repeats with
/// the boxes that are left. Only a score below the minimum removes a box.
/// @param boxes the boxes, in any order; no score may be NaN
/// @param options kind of decay, its parameter and the minimum score
/// @return the kept boxes with their new scores, from the highest to the lowest
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<ScoredBox> soft_seq_soa(const std::vector<Box> &boxes,
                                           const SoftOptions &options) {
    Boxes left = to_soa(boxes); // the first n boxes are still to be visited
    std::vector<int> position(boxes.size());
    std::iota(position.begin(), position.end(), 0); // 0, 1, 2, ...

    std::vector<ScoredBox> kept;
    for (int n = boxes.size(); n > 0; n--) {
        const int best = index_of_best(left.score, position, n);
        const Box current = box_at(left, best);
        // Scores never grow, so all the boxes that are left are below the minimum too.
        if (current.score < options.min_score)
            break;
        kept.push_back({position[best], current.score});

        // The last box takes the place of the one just kept, so the boxes that are left stay
        // one after the other.
        const int last = n - 1;
        copy_box(left, last, best);
        position[best] = position[last];

        for (int j = 0; j < last; j++)
            left.score[j] *= decay_factor(iou(current, box_at(left, j)), options);
    }
    return kept;
}

/// Runs Matrix NMS on one core, with the boxes as a structure of arrays (SoA). It is a Soft-NMS
/// that uses only the scores of the input, so the new score of a box does not depend on the new
/// scores of the others. A box lowers the scores of the later ones less if it is itself covered
/// by a better box.
/// @param boxes the boxes, in any order; no score may be NaN
/// @param options kind of decay, sigma and the minimum score. The threshold is not used: the
///        linear decay applies to any overlap
/// @return the kept boxes with their new scores, from the highest to the lowest
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<ScoredBox> matrix_seq_soa(const std::vector<Box> &boxes,
                                             const SoftOptions &options) {
    SoftOptions any_overlap = options;
    any_overlap.threshold = 0.0f;
    const std::vector<int> order = order_by_score(boxes);
    const Boxes sorted = to_soa(arrange(boxes, order));
    const int n = order.size();

    // For each box, the factor of its largest IoU with a better box: 1 if it overlaps none.
    std::vector<float> own_factor(n);
    for (int i = 0; i < n; i++) {
        const Box current = box_at(sorted, i);
        float largest = 0.0f;
        for (int k = 0; k < i; k++)
            largest = std::max(largest, iou(box_at(sorted, k), current));
        own_factor[i] = decay_factor(largest, any_overlap);
    }

    std::vector<Box> decayed = boxes;
    for (int j = 0; j < n; j++) {
        const Box current = box_at(sorted, j);
        float factor = 1.0f;
        for (int i = 0; i < j; i++) {
            // Linear decay: a box identical to a better one has factor 0 and does not count.
            if (own_factor[i] > 0.0f) {
                const float overlap = iou(box_at(sorted, i), current);
                factor = std::min(factor, decay_factor(overlap, any_overlap) / own_factor[i]);
            }
        }
        decayed[order[j]].score *= factor;
    }

    // The new scores can change the order.
    std::vector<ScoredBox> kept;
    for (const int position: order_by_score(decayed)) {
        if (decayed[position].score < options.min_score)
            break;
        kept.push_back({position, decayed[position].score});
    }
    return kept;
}
