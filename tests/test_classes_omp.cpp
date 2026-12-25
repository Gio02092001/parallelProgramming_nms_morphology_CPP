#include <vector>

#include "exact.hpp"
#include "nms/classes_omp.hpp"

/// Changes the classes of a scene so that their sizes are very different.
/// @param boxes the boxes, taken by value because their classes change
/// @return the same boxes: one in ten has a class of its own, with empty classes in between, and
///         all the others are in class 5
Boxes one_large_class(Boxes boxes) {
    const int n = boxes.label.size();
    for (int i = 0; i < n; i++)
        boxes.label[i] = i % 10 == 0 ? 10 + i : 5;
    return boxes;
}

/// Compares the version with parallel classes with the sequential one, with the classes of the
/// scenes and with one class much larger than the others.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    check_exact(greedy_class_omp_soa, greedy_class_seq_soa);
    check_exact(
        [](const Boxes &boxes, const float threshold) {
            return greedy_class_omp_soa(one_large_class(boxes), threshold);
        },
        [](const Boxes &boxes, const float threshold) {
            return greedy_class_seq_soa(one_large_class(boxes), threshold);
        });
    return check_status();
}
