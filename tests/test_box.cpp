#include "check.hpp"
#include "nms/box.hpp"

/// Checks the IoU of two boxes in both orders, because the order must not matter.
/// @param a first box
/// @param b second box
/// @param expected IoU computed by hand
void check_iou(const Box &a, const Box &b, const float expected) {
    CHECK(iou(a, b) == expected);
    CHECK(iou(b, a) == expected);
}

/// Checks the area and the IoU on boxes computed by hand. The coordinates are small integers, so
/// the areas are exact and the results can be compared with ==.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    const Box square = {0, 0, 10, 10, 0.9f}; // area 100
    CHECK(area(square) == 100.0f);
    CHECK(area({1, 2, 4, 7, 0.5f}) == 15.0f); // 3 x 5

    // Identical boxes. The score and the class do not matter.
    check_iou(square, square, 1.0f);
    check_iou(square, {0, 0, 10, 10, 0.1f, 3}, 1.0f);
    CHECK(square.label == 0); // the class of a box that does not give one

    // Partial overlap: common part 8 x 5 = 40, covered area 100 + 100 - 40 = 160.
    check_iou(square, {2, 5, 12, 15, 0.8f}, 0.25f);
    // Boxes that are not squares: common part 2 x 1 = 2, covered area 8 + 6 - 2 = 12.
    check_iou({0, 0, 4, 2, 0.9f}, {2, 1, 5, 3, 0.8f}, 2.0f / 12.0f);

    // One box inside the other: 50 / 100 at an edge, then 25 / 100 away from the edges.
    check_iou(square, {0, 0, 5, 10, 0.8f}, 0.5f);
    check_iou(square, {2, 2, 7, 7, 0.8f}, 0.25f);

    // Apart in x only, in y only and in both: with both sides negative, a product without the
    // max with 0 would be positive.
    check_iou(square, {20, 0, 30, 10, 0.8f}, 0.0f);
    check_iou(square, {0, 20, 10, 30, 0.8f}, 0.0f);
    check_iou(square, {20, 20, 30, 30, 0.8f}, 0.0f);
    // They touch along a side.
    check_iou(square, {10, 0, 20, 10, 0.8f}, 0.0f);

    // Boxes without area: one inside a normal box, then two identical ones (0 / 0).
    const Box point = {5, 5, 5, 5, 0.7f};
    check_iou(square, point, 0.0f);
    check_iou(point, point, 0.0f);

    return check_status();
}
