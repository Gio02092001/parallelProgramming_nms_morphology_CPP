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

/// Checks the order of some boxes, as an array of structures and as a structure of arrays.
/// @param scores one score for each box
/// @param expected positions of the boxes, from the highest score to the lowest
void check_order(const std::vector<float> &scores, const std::vector<int> &expected) {
    const std::vector<Box> boxes = boxes_with(scores);
    CHECK(order_by_score(boxes) == expected);
    CHECK(order_by_score(to_soa(boxes).score) == expected);
}

/// Checks the order by score on small examples and on many equal scores, and the copy of some
/// boxes.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    check_order({0.3f, 0.9f, 0.5f}, {1, 2, 0});

    // Boxes 0 and 2 have the same score, and so do 1 and 3: the lower position comes first.
    check_order({0.5f, 0.9f, 0.5f, 0.9f}, {1, 3, 0, 2});

    check_order({}, {});
    check_order({0.7f}, {0});

    // On a few elements std::sort may keep equal scores in order by chance, so the ties are
    // checked on many boxes too: all with the same score, the order is 0, 1, 2, ...
    const int n = 1000;
    std::vector<int> increasing;
    for (int i = 0; i < n; i++)
        increasing.push_back(i);
    check_order(std::vector<float>(n, 0.5f), increasing);

    // The arrays of a structure of arrays are copied one by one: all the values are different, so
    // a field copied to the wrong array is found.
    const std::vector<Box> boxes = {
        {1, 2, 3, 4, 0.5f, 20}, {5, 6, 7, 8, 0.25f, 21}, {9, 10, 11, 12, 0.75f, 22}};
    const Boxes some = arrange(to_soa(boxes), {2, 0});
    CHECK((some.x1 == AlignedVector<float>{9, 1}));
    CHECK((some.y1 == AlignedVector<float>{10, 2}));
    CHECK((some.x2 == AlignedVector<float>{11, 3}));
    CHECK((some.y2 == AlignedVector<float>{12, 4}));
    CHECK((some.score == AlignedVector<float>{0.75f, 0.5f}));
    CHECK((some.label == AlignedVector<int>{22, 20}));

    return check_status();
}
