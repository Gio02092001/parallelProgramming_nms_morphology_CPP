#include <iostream>
#include <vector>

#include "exact.hpp"
#include "nms/greedy_omp.hpp"

/// Compares the parallel version of greedy NMS with the sequential one, first with the sequential
/// sort and then with the parallel one.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    for (const bool parallel_sort: {false, true}) {
        std::cerr << (parallel_sort ? "parallel" : "sequential") << " sort\n";
        check_exact([parallel_sort](const Boxes &boxes, const float threshold) {
            return greedy_omp_soa(boxes, threshold, parallel_sort);
        });
    }
    return check_status();
}
