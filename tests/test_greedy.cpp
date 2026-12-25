#include <random>
#include <vector>

#include "check.hpp"
#include "nms/greedy.hpp"

/// Checks the two versions of greedy NMS, AoS and SoA, against a result computed by hand.
/// @param boxes the boxes
/// @param threshold largest IoU allowed between two kept boxes
/// @param expected positions of the kept boxes, from the highest score to the lowest
void check_greedy(const std::vector<Box> &boxes, const float threshold,
                  const std::vector<int> &expected) {
    CHECK(greedy_seq_aos(boxes, threshold) == expected);
    CHECK(greedy_seq_soa(to_soa(boxes), threshold) == expected);
}

/// Creates boxes with random position, size and score. The scores are multiples of 1/16, so
/// many boxes have the same one.
/// @param n number of boxes
/// @param seed the same seed always gives the same boxes
/// @return the boxes, with sides from 10 to 40 in an area of 200 x 200
std::vector<Box> random_boxes(const int n, const unsigned seed) {
    std::mt19937 generator(seed);
    std::uniform_real_distribution<float> corner(0.0f, 160.0f);
    std::uniform_real_distribution<float> side(10.0f, 40.0f);
    std::uniform_int_distribution<int> sixteenths(0, 16);
    std::vector<Box> boxes;
    for (int i = 0; i < n; i++) {
        const float x = corner(generator);
        const float y = corner(generator);
        const float width = side(generator);
        const float height = side(generator);
        boxes.push_back({x, y, x + width, y + height, sixteenths(generator) / 16.0f});
    }
    return boxes;
}

/// Checks greedy NMS on examples computed by hand, then compares the two versions on random
/// boxes.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    // Squares of side 10, moved along x. Two squares at distance d have IoU (10 - d) / (10 + d).
    const std::vector<Box> boxes = {
        {20, 0, 30, 10, 0.6f}, // 0: kept, far from 1 and 3
        {0, 0, 10, 10, 0.9f},  // 1: kept, highest score
        {2, 0, 12, 10, 0.8f},  // 2: suppressed by 1, IoU 8 / 12
        {5, 0, 15, 10, 0.7f},  // 3: kept, IoU 5 / 15 with 1; 7 / 13 with 2, which is suppressed
        {20, 0, 30, 10, 0.6f}, // 4: suppressed by 0, same box and score but higher position
        {1, 0, 11, 10, 0.5f},  // 5: suppressed by 1, IoU 9 / 11; 3 must not undo it, IoU 6 / 14
    };
    check_greedy(boxes, 0.5f, {1, 3, 0});
    // With a lower threshold box 1 suppresses box 3 too.
    check_greedy(boxes, 0.25f, {1, 0});

    // An IoU equal to the threshold does not suppress: here it is 50 / 100.
    const std::vector<Box> half = {{0, 0, 10, 10, 0.9f}, {0, 0, 5, 10, 0.8f}};
    check_greedy(half, 0.5f, {0, 1});
    check_greedy(half, 0.49f, {0});

    check_greedy({}, 0.5f, {});
    check_greedy({{0, 0, 10, 10, 0.9f}}, 0.5f, {0});

    // Around multiples of 8 too, because SIMD handles 8 boxes at a time and then the rest.
    for (const int n: {2, 7, 8, 9, 100, 1000}) {
        for (const float threshold: {0.3f, 0.5f, 0.7f}) {
            const std::vector<Box> scene = random_boxes(n, n);
            CHECK(greedy_seq_soa(to_soa(scene), threshold) == greedy_seq_aos(scene, threshold));
        }
    }
    // The comparison means something only if some boxes are kept and many are suppressed.
    const int kept = greedy_seq_aos(random_boxes(1000, 1000), 0.5f).size();
    CHECK(kept > 100 && kept < 900);

    return check_status();
}
