#include <vector>

#include "check.hpp"
#include "nms/order.hpp"

/// Builds boxes that differ only in the score, the only field that the order uses.
/// @param scores one score for each box
/// @return the boxes, in the order of the scores
std::vector<Box> boxes_with(const std::vector<float> &scores) {
    std::vector<Box> boxes;
    for (const float score: scores)
        boxes.push_back({0, 0, 1, 1, score});
    return boxes;
}

/// Checks the order by score on small examples and on many equal scores.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    CHECK((order_by_score(boxes_with({0.3f, 0.9f, 0.5f})) == std::vector<int>{1, 2, 0}));

    // Boxes 0 and 2 have the same score, and so do 1 and 3: the lower position comes first.
    CHECK((order_by_score(boxes_with({0.5f, 0.9f, 0.5f, 0.9f})) == std::vector<int>{1, 3, 0, 2}));

    CHECK(order_by_score({}).empty());
    CHECK((order_by_score(boxes_with({0.7f})) == std::vector<int>{0}));

    // On a few elements std::sort may keep equal scores in order by chance, so the ties are
    // checked on many boxes too: all with the same score, the order is 0, 1, 2, ...
    const int n = 1000;
    const std::vector<int> order = order_by_score(boxes_with(std::vector<float>(n, 0.5f)));
    CHECK(order.size() == n);
    int misplaced = 0;
    for (int i = 0; i < n; i++)
        misplaced += order[i] != i;
    CHECK(misplaced == 0);

    return check_status();
}
