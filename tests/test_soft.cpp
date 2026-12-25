#include <cmath>
#include <vector>

#include "check.hpp"
#include "nms/soft.hpp"

/// Checks the kept boxes against a result computed by hand.
/// @param kept result of Soft-NMS or Matrix NMS
/// @param expected kept boxes with their new scores, which may differ by at most 1e-6
void check_kept(const std::vector<ScoredBox> &kept, const std::vector<ScoredBox> &expected) {
    CHECK(kept.size() == expected.size());
    if (kept.size() != expected.size())
        return;
    for (std::size_t i = 0; i < kept.size(); i++) {
        CHECK(kept[i].position == expected[i].position);
        CHECK(std::abs(kept[i].score - expected[i].score) <= 1e-6f);
    }
}

/// Runs Soft-NMS and checks its result.
/// @param boxes the boxes
/// @param options options of Soft-NMS
/// @param expected kept boxes with their new scores
void check_soft(const std::vector<Box> &boxes, const SoftOptions &options,
                const std::vector<ScoredBox> &expected) {
    check_kept(soft_seq_soa(to_soa(boxes), options), expected);
}

/// Runs Matrix NMS and checks its result.
/// @param boxes the boxes
/// @param options options of Matrix NMS
/// @param expected kept boxes with their new scores
void check_matrix(const std::vector<Box> &boxes, const SoftOptions &options,
                  const std::vector<ScoredBox> &expected) {
    check_kept(matrix_seq_soa(to_soa(boxes), options), expected);
}

/// Checks Soft-NMS and Matrix NMS, with both kinds of decay, on examples computed by hand.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    // Squares of side 10, moved along x. Two squares at distance d have IoU (10 - d) / (10 + d):
    // 8 / 12 between 0 and 1, 5 / 15 between 0 and 2, 7 / 13 between 1 and 2.
    const std::vector<Box> boxes = {
        {0, 0, 10, 10, 0.9f},
        {2, 0, 12, 10, 0.8f},
        {5, 0, 15, 10, 0.7f},
        {20, 0, 30, 10, 0.25f}, // far from the others
    };

    // Linear: box 1 becomes 0.8 * 4 / 12 because of box 0, then * 6 / 13 because of box 2.
    // Box 2 keeps its score, because its IoU with box 0 is below the threshold.
    SoftOptions linear;
    linear.decay = Decay::LINEAR;
    check_soft(boxes, linear, {{0, 0.9f}, {2, 0.7f}, {3, 0.25f}, {1, 0.123077f}});

    // Gaussian: with sigma 0.5 the factor is exp(-2 * IoU^2), also below the threshold. Box 2
    // becomes 0.7 * exp(-2 / 9). Box 1 becomes 0.8 * exp(-8 / 9) * exp(-98 / 169).
    const SoftOptions gaussian;
    check_soft(boxes, gaussian, {{0, 0.9f}, {2, 0.560516f}, {3, 0.25f}, {1, 0.184167f}});

    // Box 1 ends below the minimum score, box 3 is equal to it and stays.
    SoftOptions high_minimum;
    high_minimum.min_score = 0.25f;
    check_soft(boxes, high_minimum, {{0, 0.9f}, {2, 0.560516f}, {3, 0.25f}});

    // Box 2 takes the place of box 0, which differs in every field, and must keep its own values:
    // its IoU with box 1 is 50 / 100, so its score becomes 0.7 * exp(-1 / 2).
    const std::vector<Box> moved = {
        {100, 100, 120, 130, 0.9f}, {0, 0, 10, 10, 0.8f}, {0, 0, 10, 5, 0.7f}};
    check_soft(moved, gaussian, {{0, 0.9f}, {1, 0.8f}, {2, 0.424571f}});

    // With the linear decay an IoU equal to the threshold leaves the score as it is.
    check_soft({{0, 0, 10, 10, 0.9f}, {0, 0, 5, 10, 0.8f}}, linear, {{0, 0.9f}, {1, 0.8f}});
    // The same boxes with other parameters, because the threshold and sigma are both 0.5 above. The
    // IoU is 0.5, so the score becomes 0.8 * (1 - 0.5) and 0.8 * exp(-0.25 / 0.25).
    SoftOptions low_threshold = linear;
    low_threshold.threshold = 0.3f;
    check_soft({{0, 0, 10, 10, 0.9f}, {0, 0, 5, 10, 0.8f}}, low_threshold, {{0, 0.9f}, {1, 0.4f}});
    SoftOptions small_sigma;
    small_sigma.sigma = 0.25f;
    check_soft({{0, 0, 10, 10, 0.9f}, {0, 0, 5, 10, 0.8f}}, small_sigma,
               {{0, 0.9f}, {1, 0.294304f}});
    // Two identical boxes: the factor of the second one is 0.
    check_soft({{0, 0, 10, 10, 0.9f}, {0, 0, 10, 10, 0.8f}}, linear, {{0, 0.9f}});

    // Same score and no overlap: the boxes come out in the order of the input.
    std::vector<Box> row;
    std::vector<ScoredBox> same;
    for (int i = 0; i < 10; i++) {
        row.push_back({20.0f * i, 0, 20.0f * i + 10, 10, 0.5f});
        same.push_back({i, 0.5f});
    }
    check_soft(row, gaussian, same);

    // Matrix NMS, linear. Box 1 becomes 0.8 * 4 / 12. For box 2 the factor of box 0 is 10 / 15 and
    // the one of box 1 is (6 / 13) / (4 / 12), larger than 1: box 1 is covered by box 0, so it
    // does not count. Box 2 becomes 0.7 * 10 / 15, although its IoU is below the threshold.
    check_matrix(boxes, linear, {{0, 0.9f}, {2, 0.466667f}, {1, 0.266667f}, {3, 0.25f}});
    check_matrix(boxes, gaussian, {{0, 0.9f}, {2, 0.560516f}, {1, 0.328889f}, {3, 0.25f}});
    // Box 3 is equal to the minimum score and stays; with a higher minimum it goes.
    check_matrix(boxes, high_minimum, {{0, 0.9f}, {2, 0.560516f}, {1, 0.328889f}, {3, 0.25f}});
    SoftOptions linear_high_minimum = linear;
    linear_high_minimum.min_score = 0.26f;
    check_matrix(boxes, linear_high_minimum, {{0, 0.9f}, {2, 0.466667f}, {1, 0.266667f}});

    // Here the best box is 1, then 3, 2 and 0. For box 0 the factor of box 2, which is covered by
    // box 1, is (4 / 12) / (10 / 15) = 0.5: it wins against the 14 / 17 of box 1. Box 3 is far
    // from all of them, and comes just before box 2 to check that box 2 still finds box 1.
    const std::vector<Box> chain = {
        {7, 0, 17, 10, 0.7f}, {0, 0, 10, 10, 0.9f}, {5, 0, 15, 10, 0.8f}, {50, 0, 60, 10, 0.85f}};
    check_matrix(chain, linear, {{1, 0.9f}, {3, 0.85f}, {2, 0.533333f}, {0, 0.35f}});
    check_matrix(chain, gaussian, {{1, 0.9f}, {3, 0.85f}, {2, 0.640590f}, {0, 0.359392f}});

    // Same score: the box that comes first in the input is the better one. The sigma is not the
    // default one. Box 1 has IoU 0.5 with box 0 and becomes 0.8 * exp(-0.25 / 0.25). Box 2 has IoU
    // 0.8 with box 1 and becomes 0.8 * exp(-0.64 / 0.25) / exp(-0.25 / 0.25).
    check_matrix({{0, 0, 10, 10, 0.8f}, {0, 0, 5, 10, 0.8f}, {0, 0, 4, 10, 0.8f}}, small_sigma,
                 {{0, 0.8f}, {1, 0.294304f}, {2, 0.168109f}});

    // Box 1 is identical to box 0: its score becomes 0 and it does not count for box 2.
    check_matrix({{0, 0, 10, 10, 0.9f}, {0, 0, 10, 10, 0.8f}, {0, 0, 5, 10, 0.7f}}, linear,
                 {{0, 0.9f}, {2, 0.35f}});
    check_matrix(row, gaussian, same);
    check_matrix({}, gaussian, {});
    check_matrix({{0, 0, 10, 10, 0.9f}}, gaussian, {{0, 0.9f}});

    check_soft({}, gaussian, {});
    check_soft({{0, 0, 10, 10, 0.9f}}, gaussian, {{0, 0.9f}});

    return check_status();
}
