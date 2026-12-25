#include <random>
#include <vector>

#include "check.hpp"
#include "nms/classes.hpp"

/// Creates boxes with random position, size, score and class. The coordinates are integers, so
/// the areas are exact even after a box is moved.
/// @param n number of boxes
/// @param classes number of classes
/// @param seed the same seed always gives the same boxes
/// @return the boxes, with sides from 10 to 40 in an area of 200 x 200
std::vector<Box> random_boxes(const int n, const int classes, const unsigned seed) {
    std::mt19937 generator(seed);
    std::uniform_int_distribution<int> corner(0, 160);
    std::uniform_int_distribution<int> side(10, 40);
    std::uniform_int_distribution<int> sixteenths(0, 16);
    std::uniform_int_distribution<int> label(0, classes - 1);
    std::vector<Box> boxes;
    for (int i = 0; i < n; i++) {
        Box box;
        box.x1 = corner(generator);
        box.y1 = corner(generator);
        box.x2 = box.x1 + side(generator);
        box.y2 = box.y1 + side(generator);
        box.score = sixteenths(generator) / 16.0f;
        box.label = label(generator);
        boxes.push_back(box);
    }
    return boxes;
}

/// Checks the groups and class-specific NMS on an example computed by hand and on random boxes.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    // All at the same place except box 4. Class 1 has no boxes.
    const std::vector<Box> boxes = {
        {0, 0, 10, 10, 0.6f, 2},   // 0: kept, same score as 3 and 4 but lower position
        {0, 0, 10, 10, 0.9f, 0},   // 1: kept
        {0, 0, 10, 10, 0.8f, 0},   // 2: suppressed by 1, same class
        {0, 0, 10, 10, 0.6f, 2},   // 3: suppressed by 0, same class
        {50, 0, 60, 10, 0.6f, 0},  // 4: kept, far from 1
        {0, 0, 10, 10, 0.95f, 3},  // 5: kept, highest score
    };
    const Boxes soa = to_soa(boxes);
    CHECK((group_by_class(soa) == std::vector<std::vector<int>>{{1, 2, 4}, {}, {0, 3}, {5}}));
    CHECK((greedy_class_seq_soa(soa, 0.5f) == std::vector<int>{5, 1, 0, 4}));
    // Class-agnostic NMS keeps one box for each place.
    CHECK((greedy_seq_soa(soa, 0.5f) == std::vector<int>{5, 4}));

    CHECK(group_by_class(to_soa({})).empty());
    CHECK(greedy_class_seq_soa(to_soa({}), 0.5f).empty());

    for (const float threshold: {0.3f, 0.5f, 0.7f}) {
        // With one class the two modes are the same.
        const Boxes one_class = to_soa(random_boxes(500, 1, 1));
        CHECK(greedy_class_seq_soa(one_class, threshold) == greedy_seq_soa(one_class, threshold));

        // If every class is moved to a place of its own, boxes of different classes never
        // overlap, so class-agnostic NMS must give the class-specific result.
        std::vector<Box> scene = random_boxes(2000, 80, 2);
        const Boxes mixed = to_soa(scene);
        for (Box &box: scene) {
            box.x1 += 1000.0f * box.label;
            box.x2 += 1000.0f * box.label;
        }
        const Boxes apart = to_soa(scene);
        CHECK(greedy_class_seq_soa(mixed, threshold) == greedy_seq_soa(apart, threshold));
        CHECK(greedy_class_seq_soa(mixed, threshold) != greedy_seq_soa(mixed, threshold));
    }

    return check_status();
}
