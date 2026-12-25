#include <iostream>
#include <vector>

#include "exact.hpp"
#include "nms/greedy_omp.hpp"

/// Compares the parallel version of greedy NMS with the sequential one, first with the sequential
/// sort and then with the parallel one. Then checks the times of the threads.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    for (const bool parallel_sort: {false, true}) {
        std::cerr << (parallel_sort ? "parallel" : "sequential") << " sort\n";
        check_exact([parallel_sort](const Boxes &boxes, const float threshold) {
            return greedy_omp_soa(boxes, threshold, parallel_sort);
        });
    }

    // The threads have equal parts, so this cannot show if the times also include the waits.
    const Boxes scene = exact_scenes().back();
    check_thread_times([&scene](ThreadTimes &times) {
        CHECK(greedy_omp_soa(scene, 0.5f, false, &times) == greedy_seq_soa(scene, 0.5f));
    });
    return check_status();
}
