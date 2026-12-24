#include <vector>

#include "check.hpp"
#include "nms/scene.hpp"

/// Compares two lists of boxes.
/// @param a first list
/// @param b second list
/// @return true if they have the same boxes, field by field, in the same order
bool same_boxes(const std::vector<Box> &a, const std::vector<Box> &b) {
    if (a.size() != b.size())
        return false;
    for (std::size_t i = 0; i < a.size(); i++) {
        if (a[i].x1 != b[i].x1 || a[i].y1 != b[i].y1 || a[i].x2 != b[i].x2 ||
            a[i].y2 != b[i].y2 || a[i].score != b[i].score || a[i].label != b[i].label)
            return false;
    }
    return true;
}

/// Checks that a scene can be repeated, and that its boxes look like those of a detector.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    SceneOptions options;
    options.seed = 42;
    const Scene scene = make_scene(options);

    // Same seed, same scene. The values of the first box also find a system that draws other
    // numbers.
    CHECK(same_boxes(make_scene(options).boxes, scene.boxes));
    CHECK(same_boxes(make_scene(options).objects, scene.objects));
    CHECK(same_boxes({scene.boxes[0]}, {{431.097137f, 109.461754f, 457.182007f, 127.904747f,
                                         0.626619697f, 3}}));
    SceneOptions other_seed = options;
    other_seed.seed = 43;
    CHECK(!same_boxes(make_scene(other_seed).boxes, scene.boxes));

    // 100 false boxes, and 900 boxes for 900 / 20 objects.
    CHECK(scene.boxes.size() == 1000);
    CHECK(scene.objects.size() == 45);

    int wrong = 0; // boxes that break a rule
    for (const Box &box: scene.boxes) {
        const bool inside = box.x1 >= 0 && box.y1 >= 0 && box.x2 <= 1007 && box.y2 <= 1007;
        const bool valid = box.x1 < box.x2 && box.y1 < box.y2 && box.score >= 0 && box.score <= 1;
        wrong += !inside || !valid || box.label < 0 || box.label >= 80;
    }
    CHECK(wrong == 0); // 150 * sqrt(45) = 1006.2 pixels

    // The ground truth is known: every object has some boxes of its class that fit well, and the
    // boxes that fit no object have a low score.
    std::vector<int> found(scene.objects.size(), 0);
    int false_boxes = 0;
    int high_false_boxes = 0;
    int wrong_class = 0;
    for (const Box &box: scene.boxes) {
        bool near_object = false;
        bool right_class = false;
        for (std::size_t i = 0; i < scene.objects.size(); i++) {
            if (iou(box, scene.objects[i]) > 0.45f) {
                near_object = true;
                right_class |= box.label == scene.objects[i].label;
                found[i] += box.label == scene.objects[i].label;
            }
        }
        false_boxes += !near_object;
        high_false_boxes += !near_object && box.score >= 0.3f;
        wrong_class += near_object && !right_class;
    }
    for (const int boxes: found)
        CHECK(boxes >= 10);
    CHECK(false_boxes > 80 && false_boxes <= 100);
    CHECK(high_false_boxes == 0);
    CHECK(wrong_class > 50 && wrong_class < 130); // about one in ten of 900

    // The boxes are not in the order of the objects: the first 45 are not one for each object.
    int in_order = 0;
    for (std::size_t i = 0; i < scene.objects.size(); i++)
        in_order += iou(scene.boxes[i], scene.objects[i]) > 0.45f;
    CHECK(in_order < 10);

    // In a large scene all the classes appear, and the first one is much more common. Some boxes
    // reach the border of the image, at 150 * sqrt(450) = 3182.0 pixels, and none goes beyond.
    options.boxes = 10000;
    std::vector<int> per_class(80, 0);
    int outside = 0;
    for (const Box &box: make_scene(options).boxes) {
        per_class[box.label]++;
        outside += box.x1 < 0 || box.y1 < 0 || box.x2 > 3182.0f || box.y2 > 3182.0f;
    }
    CHECK(outside == 0);
    CHECK(*std::min_element(per_class.begin(), per_class.end()) > 0);
    CHECK(per_class[0] > 5 * per_class[79]);

    // The smallest scene: one box, one object.
    options.boxes = 1;
    CHECK(make_scene(options).boxes.size() == 1 && make_scene(options).objects.size() == 1);
    // One class.
    options.boxes = 100;
    options.classes = 1;
    for (const Box &box: make_scene(options).boxes)
        CHECK(box.label == 0);

    return check_status();
}
