#include <algorithm>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "check.hpp"
#include "common/omp_setup.hpp"
#include "nms/order_omp.hpp"

/// Creates scores in random order.
/// @param n number of scores
/// @param levels number of different values: with few levels many boxes have the same score
/// @return the scores, from 0 to 1
AlignedVector<float> random_scores(const int n, const int levels) {
    std::mt19937 generator(n);
    AlignedVector<float> scores(n);
    for (float &score: scores)
        score = static_cast<float>(generator() % levels) / levels;
    return scores;
}

/// Compares the parallel order with the sequential one, with 1 to 8 threads.
/// @param scores the scores of the boxes
/// @param cutoff largest part that one task sorts alone
void check_order(const AlignedVector<float> &scores, const int cutoff) {
    const std::vector<int> expected = order_by_score(scores);
    for (int threads = 1; threads <= 8; threads++) {
        CHECK(set_threads(threads) == threads);
        const bool same = order_by_score_omp(scores, cutoff) == expected;
        CHECK(same);
        if (!same) {
            std::cerr << scores.size() << " boxes, cutoff " << cutoff << ", " << threads
                      << " threads\n";
        }
    }
}

/// Checks random scores: all the sizes from no box to 20, sizes around the cutoff and around a
/// power of two, and a large one. With one level all the scores are equal, with 16 there are
/// many ties, with a million there are few.
void test_random() {
    for (const int levels: {1, 16, 1000000}) {
        for (int n = 0; n <= 20; n++) {
            for (const int cutoff: {1, 2, 7})
                check_order(random_scores(n, levels), cutoff);
        }
        for (const int n: {63, 64, 65, 128, 129, 1000, 1023, 1025})
            check_order(random_scores(n, levels), 64);
        for (const int n: {SORT_CUTOFF, SORT_CUTOFF + 1, 100000})
            check_order(random_scores(n, levels), SORT_CUTOFF);
    }
}

/// Checks scores that are already in the order of the visit, and in the opposite one.
void test_sorted() {
    AlignedVector<float> scores = random_scores(5000, 1000);
    std::sort(scores.begin(), scores.end());
    check_order(scores, 64);
    std::reverse(scores.begin(), scores.end());
    check_order(scores, 64);
}

/// Checks that a cutoff of zero is refused: the parts would be divided forever.
void test_wrong_cutoff() {
    bool rejected = false;
    try {
        order_by_score_omp({0.5f}, 0);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    CHECK(rejected);
}

/// Checks the parallel sort of the boxes by score.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    test_random();
    test_sorted();
    test_wrong_cutoff();
    return check_status();
}
