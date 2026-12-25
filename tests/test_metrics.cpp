#include <cmath>
#include <stdexcept>
#include <vector>

#include "check.hpp"
#include "nms/greedy.hpp"
#include "nms/metrics.hpp"
#include "nms/scene.hpp"

/// Compares two numbers, allowing for the rounding of double.
/// @param a first number
/// @param b second number
/// @return true if they differ by less than 1e-12
bool close(const double a, const double b) { return std::abs(a - b) < 1e-12; }

/// Checks the metrics on small examples computed by hand.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    // Kept by both: 7 and 2. Only by the variant: 9. Only by sequential NMS: 4, 5 and 0.
    const Agreement agreement = compare_kept({9, 7, 2}, {7, 4, 2, 5, 0});
    CHECK(agreement.extra == 1);
    CHECK(agreement.missing == 3);
    CHECK(close(agreement.jaccard, 2.0 / 6.0));
    CHECK(compare_kept({3, 1}, {1, 3}).jaccard == 1.0);
    CHECK(compare_kept({}, {}).jaccard == 1.0);
    CHECK(compare_kept({1}, {}).jaccard == 0.0);

    // Two images. The objects have score 1, which is not used. Class 0 has four objects, class 1
    // and class 3 have one each, class 2 has none.
    const std::vector<std::vector<Box>> objects = {
        {{0, 0, 10, 10, 1, 0}, {100, 0, 110, 10, 1, 0}, {0, 0, 10, 10, 1, 1}},
        {{0, 0, 10, 10, 1, 0}, {200, 0, 210, 10, 1, 0}, {50, 0, 60, 10, 1, 3}}};
    const std::vector<std::vector<Box>> detections = {
        {{103, 0, 113, 10, 0.5f, 0},    // class 0, fifth: IoU 70 / 130, correct
         {0, 0, 10, 10, 0.9f, 0},       // class 0, first: correct
         {0, 0, 10, 10, 0.4f, 1},       // class 1, second: correct
         {100, 0, 110, 5, 0.6f, 0},     // class 0, fourth: IoU exactly 0.5, false
         {0, 0, 10, 9, 0.8f, 0}},       // class 0, second: object already found, false
        {{0, 0, 10, 10, 0.7f, 0},       // class 0, third: correct, it is another image
         {0, 0, 10, 10, 0.95f, 1},      // class 1, first: its object is in image 0, false
         {0, 0, 10, 10, 0.3f, 2},       // class 2: no object of this class, false
         {200, 0, 210, 10, 0.2f, 2}}};  // class 2: the same
    // Class 0, precision and recall after each correct detection: 1/1 and 1/4, 2/3 and 2/4, 3/5
    // and 3/4. So the precision is 1 at the recall levels 0, 0.1 and 0.2, then 2/3 at 0.3, 0.4
    // and 0.5, then 3/5 at 0.6 and 0.7, and 0 at the last three.
    const double ap_0 = (3 * 1.0 + 3 * (2.0 / 3.0) + 2 * (3.0 / 5.0)) / 11.0;
    const double ap_1 = 1.0 / 2.0; // one object, found by the second detection
    const double ap_3 = 0.0;       // one object, never found
    const Quality quality = measure_quality(detections, objects);
    CHECK(close(quality.precision, 4.0 / 9.0));
    CHECK(close(quality.recall, 4.0 / 6.0));
    CHECK(close(quality.ap, (ap_0 + ap_1 + ap_3) / 3.0)); // class 2 has no AP

    // The precision can rise again. One false detection, then two correct ones: 1/2 at the first,
    // 2/3 at the second. The higher one also counts for the lower levels.
    const std::vector<std::vector<Box>> two = {{{0, 0, 10, 10, 1, 0}, {100, 0, 110, 10, 1, 0}}};
    const Quality rising = measure_quality(
        {{{50, 0, 60, 10, 0.9f, 0}, {0, 0, 10, 10, 0.8f, 0}, {100, 0, 110, 10, 0.7f, 0}}}, two);
    CHECK(close(rising.ap, 2.0 / 3.0));

    // Two objects with IoU 80 / 120. The first detection overlaps both by more than 0.5 and takes
    // the second object, which it overlaps most, so the next one can still take the first.
    const std::vector<std::vector<Box>> near = {{{0, 0, 10, 10, 1, 0}, {2, 0, 12, 10, 1, 0}}};
    const Box on_second = {2, 0, 12, 10, 0.9f, 0};
    CHECK(measure_quality({{on_second, {0, 0, 10, 10, 0.8f, 0}}}, near).recall == 1.0);
    // Here the second detection also overlaps most the second object, already found. It is false,
    // even if its IoU with the first object is 85 / 115.
    CHECK(measure_quality({{on_second, {1.5f, 0, 11.5f, 10, 0.8f, 0}}}, near).recall == 0.5);

    // Image 0 is empty. In image 1 three of the five objects are found, one of them twice. The
    // recall is exactly 3 / 5, so the precision is 1 at the seven levels from 0 to 0.6.
    const std::vector<Box> five = {{0, 0, 10, 10, 1, 0},
                                   {100, 0, 110, 10, 1, 0},
                                   {200, 0, 210, 10, 1, 0},
                                   {300, 0, 310, 10, 1, 0},
                                   {400, 0, 410, 10, 1, 0}};
    const Quality three = measure_quality({{}, {five[0], five[1], five[2], five[2]}}, {{}, five});
    CHECK(close(three.ap, 7.0 / 11.0));
    CHECK(three.precision == 3.0 / 4.0);

    // Nothing to divide by.
    const Quality nothing_found = measure_quality({{}}, two);
    CHECK(nothing_found.precision == 0 && nothing_found.recall == 0 && nothing_found.ap == 0);
    const Quality no_objects = measure_quality(two, {{}});
    CHECK(no_objects.precision == 0 && no_objects.recall == 0 && no_objects.ap == 0);
    // Fewer or more images of detections than the one image of objects.
    for (const int images: {0, 2}) {
        bool refused = false;
        try {
            measure_quality(std::vector<std::vector<Box>>(images), two);
        } catch (const std::invalid_argument &) {
            refused = true;
        }
        CHECK(refused);
    }

    // On a synthetic scene the objects themselves are perfect detections. NMS removes most of the
    // repeated boxes, so the precision grows.
    const Scene scene = make_scene({});
    const Quality perfect = measure_quality({scene.objects}, {scene.objects});
    CHECK(perfect.precision == 1.0 && perfect.recall == 1.0 && close(perfect.ap, 1.0));
    const std::vector<Box> kept = arrange(scene.boxes, greedy_seq_soa(to_soa(scene.boxes), 0.5f));
    CHECK(measure_quality({kept}, {scene.objects}).precision >
          measure_quality({scene.boxes}, {scene.objects}).precision);

    return check_status();
}
