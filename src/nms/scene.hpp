#pragma once

#include <algorithm>
#include <cmath>
#include <random>
#include <utility>
#include <vector>

#include "nms/box.hpp"

// The options of a synthetic scene. All the numbers must be at least 1.
struct SceneOptions {
    int boxes = 1000;          // boxes that the detector returns
    int classes = 80;          // number of classes, 80 as in COCO
    int boxes_per_object = 20; // more boxes per object give more overlap
    unsigned seed = 1;         // the same seed always gives the same scene
};

// A synthetic image: what a detector could return, and the objects that are really there.
struct Scene {
    std::vector<Box> boxes;   // the input of NMS, in random order
    std::vector<Box> objects; // the ground truth, with score 1
};

/// Draws a random number. The distributions of the standard library can give different numbers
/// on another system, this one cannot.
/// @param generator source of random bits
/// @param low smallest value
/// @param high end of the range, larger than low
/// @return a number from low to high, high excluded
inline double uniform(std::mt19937 &generator, const double low, const double high) {
    return low + (high - low) * (generator() / 4294967296.0); // 2^32
}

/// Draws a random class. The low classes are more frequent, because in real images some objects
/// are much more common than others.
/// @param generator source of random bits
/// @param classes number of classes
/// @return a class from 0 to classes - 1
inline int random_label(std::mt19937 &generator, const int classes) {
    const double u = uniform(generator, 0.0, 1.0);
    return classes * u * u;
}

/// Draws a box with random position, size and class.
/// @param generator source of random bits
/// @param side side of the square image, in pixels, at least 120
/// @param classes number of classes
/// @return a box inside the image, with sides from 20 to 120 pixels and score 1
inline Box random_box(std::mt19937 &generator, const double side, const int classes) {
    const double width = uniform(generator, 20.0, 120.0);
    const double height = uniform(generator, 20.0, 120.0);
    const double x = uniform(generator, 0.0, side - width);
    const double y = uniform(generator, 0.0, side - height);
    Box box;
    box.x1 = x;
    box.y1 = y;
    box.x2 = x + width;
    box.y2 = y + height;
    box.score = 1.0f;
    box.label = random_label(generator, classes);
    return box;
}

/// Imitates a box that a detector returns for an object: near the object, with a higher score if
/// it fits better, and sometimes with a wrong class.
/// @param generator source of random bits
/// @param object the object
/// @param side side of the square image, in pixels
/// @param classes number of classes
/// @return a box inside the image
inline Box detect(std::mt19937 &generator, const Box &object, const double side,
                  const int classes) {
    // Each side of the box moves by at most 15% of the size of the object.
    const double dx = 0.15 * (object.x2 - object.x1);
    const double dy = 0.15 * (object.y2 - object.y1);
    Box box;
    box.x1 = std::clamp(object.x1 + uniform(generator, -dx, dx), 0.0, side);
    box.y1 = std::clamp(object.y1 + uniform(generator, -dy, dy), 0.0, side);
    box.x2 = std::clamp(object.x2 + uniform(generator, -dx, dx), 0.0, side);
    box.y2 = std::clamp(object.y2 + uniform(generator, -dy, dy), 0.0, side);
    box.score = iou(box, object) * uniform(generator, 0.8, 1.0);
    const bool right_class = uniform(generator, 0.0, 1.0) < 0.9;
    box.label = right_class ? object.label : random_label(generator, classes);
    return box;
}

/// Creates a synthetic scene. One box in ten is a false detection, at a random place and with a
/// low score; the others are divided among the objects. The image grows with the number of
/// objects, so a larger scene is not more crowded.
/// @param options size of the scene and seed
/// @return the boxes and the objects
/// @throws std::bad_alloc if there is not enough memory
inline Scene make_scene(const SceneOptions &options) {
    std::mt19937 generator(options.seed);
    const int false_boxes = options.boxes / 10;
    const int true_boxes = options.boxes - false_boxes;
    const int objects = std::max(1, true_boxes / options.boxes_per_object);
    const double side = 150.0 * std::sqrt(objects); // 150 x 150 pixels for each object

    Scene scene;
    for (int i = 0; i < objects; i++)
        scene.objects.push_back(random_box(generator, side, options.classes));
    for (int i = 0; i < true_boxes; i++) {
        const Box &object = scene.objects[i % objects];
        scene.boxes.push_back(detect(generator, object, side, options.classes));
    }
    for (int i = 0; i < false_boxes; i++) {
        Box box = random_box(generator, side, options.classes);
        box.score = uniform(generator, 0.0, 0.3);
        scene.boxes.push_back(box);
    }

    // A detector does not return the boxes object by object. Each box, from the last one, changes
    // place with a random one before it or stays.
    for (int i = options.boxes - 1; i > 0; i--) {
        const int other = uniform(generator, 0.0, i + 1.0);
        std::swap(scene.boxes[i], scene.boxes[other]);
    }
    return scene;
}
