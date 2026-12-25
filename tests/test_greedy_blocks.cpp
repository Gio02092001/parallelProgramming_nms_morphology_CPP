#include <iostream>
#include <stdexcept>
#include <vector>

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

/// Checks the parallel version of greedy NMS with blocks.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    test_blocks();
    test_empty_blocks();
    return check_status();
}
