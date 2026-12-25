#include <iostream>
#include <vector>

#include "check.hpp"
#include "common/omp_setup.hpp"
#include "common/timer.hpp"
#include "exact.hpp"
#include "nms/greedy.hpp"
#include "nms/greedy_matrix_omp.hpp"
#include "nms/scene.hpp"

/// Compares the version with the matrix with the sequential one, on the scenes of all the exact
/// versions.
/// @param read_order how the matrix is read
void test_exact(const ReadOrder read_order) {
    check_exact([read_order](const Boxes &boxes, const float threshold) {
        return greedy_matrix_omp_soa(boxes, threshold, read_order);
    });
}

/// Compares the two versions on scenes that end just before, at and just after the end of a word
/// of 64 bits.
/// @param read_order how the matrix is read
void test_word_limits(const ReadOrder read_order) {
    set_threads(4);
    set_schedule({"dynamic", 16});
    for (const int n: {63, 64, 65, 127, 128, 129}) {
        SceneOptions options;
        options.boxes = n;
        const Boxes scene = to_soa(make_scene(options).boxes);
        const bool same =
            greedy_matrix_omp_soa(scene, 0.5f, read_order) == greedy_seq_soa(scene, 0.5f);
        CHECK(same);
        if (!same)
            std::cerr << n << " boxes\n";
    }
}

/// Checks the time of the second phase: asking for it does not change the result, and it is added
/// to the value already there.
/// @param read_order how the matrix is read
void test_read_time(const ReadOrder read_order) {
    const Boxes scene = exact_scenes().back();
    set_threads(4);
    double read_s = 100.0;
    const double start = wall_time();
    const std::vector<int> kept = greedy_matrix_omp_soa(scene, 0.5f, read_order, &read_s);
    const double elapsed = wall_time() - start;
    CHECK(kept == greedy_seq_soa(scene, 0.5f));
    CHECK(read_s > 100.0);
    CHECK(read_s - 100.0 < elapsed);
}

/// Checks the parallel version of greedy NMS with the suppression matrix, read by rows and then
/// by columns.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    for (const ReadOrder read_order: {ReadOrder::ROWS, ReadOrder::COLUMNS}) {
        // Says where a failure is.
        std::cerr << (read_order == ReadOrder::ROWS ? "rows" : "columns") << "\n";
        test_exact(read_order);
        test_word_limits(read_order);
        test_read_time(read_order);
    }
    return check_status();
}
