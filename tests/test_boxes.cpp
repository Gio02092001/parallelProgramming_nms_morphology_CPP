#include <vector>

#include "check.hpp"
#include "nms/boxes.hpp"

/// Checks that the copy to one array per field keeps every value and the order of the boxes.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    // All the values are different, so a field copied to the wrong array is found.
    const std::vector<Box> boxes = {
        {1, 2, 3, 4, 0.5f}, {5, 6, 7, 8, 0.25f}, {9, 10, 11, 12, 0.75f}};
    const Boxes soa = to_soa(boxes);
    CHECK((soa.x1 == AlignedVector<float>{1, 5, 9}));
    CHECK((soa.y1 == AlignedVector<float>{2, 6, 10}));
    CHECK((soa.x2 == AlignedVector<float>{3, 7, 11}));
    CHECK((soa.y2 == AlignedVector<float>{4, 8, 12}));
    CHECK((soa.score == AlignedVector<float>{0.5f, 0.25f, 0.75f}));

    // Without boxes all the arrays are empty.
    const Boxes none = to_soa({});
    CHECK(none.x1.empty() && none.y1.empty() && none.x2.empty() && none.y2.empty());
    CHECK(none.score.empty());

    return check_status();
}
