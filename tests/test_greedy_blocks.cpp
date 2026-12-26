#include <iostream>
#include <stdexcept>
#include <vector>

#include "common/omp_setup.hpp"
#include "common/timer.hpp"
#include "exact.hpp"
#include "nms/greedy_omp.hpp"

/// Compares the version with blocks with the sequential one. The scenes have at most 1000 boxes:
/// the sizes go from one box in each block to one block for the whole scene.
void test_blocks() {
    for (const int block: {1, 7, 64, 1024}) {
        std::cerr << "blocks of " << block << " boxes\n"; // says where a failure is
        check_exact([block](const Boxes &boxes, const float threshold) {
            return greedy_blocks_omp_soa(boxes, threshold, block);
        });
    }
}

/// Compares the version with blocks and the parallel sort with the sequential one. One size of the
/// blocks is enough: the sort comes before the blocks and does not depend on them.
void test_parallel_sort() {
    check_exact([](const Boxes &boxes, const float threshold) {
        return greedy_blocks_omp_soa(boxes, threshold, 64, nullptr, true);
    });
}

/// Checks that blocks without boxes are refused: the algorithm would never end.
void test_empty_blocks() {
    bool rejected = false;
    try {
        greedy_blocks_omp_soa(Boxes(), 0.5f, 0);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    CHECK(rejected);
}

/// Checks the times of the sequential part and of the parallel region, which includes it: asking
/// for them does not change the result, and they are added to the values already there.
void test_serial_time() {
    const Boxes scene = exact_scenes().back();
    set_threads(4);
    double serial_s = 100.0;
    double region_s = 100.0;
    const double start = wall_time();
    const std::vector<int> kept =
        greedy_blocks_omp_soa(scene, 0.5f, 64, &serial_s, false, &region_s);
    const double elapsed = wall_time() - start;
    CHECK(kept == greedy_seq_soa(scene, 0.5f));
    CHECK(serial_s > 100.0);
    CHECK(region_s > serial_s);
    CHECK(region_s - 100.0 < elapsed);
}

/// Checks the parallel version of greedy NMS with blocks.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    test_blocks();
    test_parallel_sort();
    test_empty_blocks();
    test_serial_time();
    return check_status();
}
