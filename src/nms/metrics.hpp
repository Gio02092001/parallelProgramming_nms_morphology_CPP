#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <map>
#include <stdexcept>
#include <vector>

#include "nms/box.hpp"
#include "nms/order.hpp"

// How far the boxes kept by a relaxed variant are from those of sequential NMS.
struct Agreement {
    int extra;      // boxes kept only by the variant
    int missing;    // boxes kept only by sequential NMS
    double jaccard; // boxes kept by both, divided by the boxes kept by at least one
};

/// Compares the boxes kept by a relaxed variant with those kept by sequential NMS. The order of
/// the boxes does not matter.
/// @param kept positions of the boxes kept by the variant
/// @param reference positions of the boxes kept by sequential NMS on the same input
/// @return the differences; if both lists are empty, they agree and jaccard is 1
/// @throws std::bad_alloc if there is not enough memory
inline Agreement compare_kept(std::vector<int> kept, std::vector<int> reference) {
    std::sort(kept.begin(), kept.end());
    std::sort(reference.begin(), reference.end());
    std::vector<int> both;
    std::set_intersection(kept.begin(), kept.end(), reference.begin(), reference.end(),
                          std::back_inserter(both));

    Agreement result;
    result.extra = kept.size() - both.size();
    result.missing = reference.size() - both.size();
    const double all = both.size() + result.extra + result.missing;
    result.jaccard = all > 0 ? both.size() / all : 1.0;
    return result;
}

// How well the detections match the real objects. Each number goes from 0 to 1.
struct Quality {
    double precision; // correct detections divided by all the detections
    double recall;    // objects found divided by all the objects
    double ap;        // average precision (AP) of each class, then the mean over the classes
};

// What is known of one class while its detections are visited.
struct ClassCount {
    int objects = 0;
    int detections = 0;
    int correct = 0;
    // Element k is the highest precision measured with a recall of at least k / 10.
    std::array<double, 11> precision{};
};

/// Compares detections with the real objects, as in the Pascal VOC 2007 challenge. The
/// detections of all the images are visited from the highest score to the lowest. Each one is
/// compared with the object of its image and class that it overlaps most. It is correct if the
/// IoU is larger than 0.5 and the object was not already found: two detections of the same object
/// are one correct and one false.
/// @param detections the boxes left by NMS in each image, with their final scores; no score may
///        be NaN
/// @param objects the real objects of the same images
/// @return precision and recall over all the detections, and the mean AP of the classes that have
///         at least one object. A number is 0 if there is nothing to divide by
/// @throws std::invalid_argument if the two lists do not have the same number of images
/// @throws std::bad_alloc if there is not enough memory
inline Quality measure_quality(const std::vector<std::vector<Box>> &detections,
                               const std::vector<std::vector<Box>> &objects) {
    if (detections.size() != objects.size())
        throw std::invalid_argument("detections and objects have different numbers of images");

    std::map<int, ClassCount> classes;
    std::vector<Box> boxes;               // the detections of all the images
    std::vector<int> image;               // the image of each of them
    std::vector<std::vector<bool>> found; // for each image, the objects already found
    for (std::size_t i = 0; i < objects.size(); i++) {
        for (const Box &object: objects[i])
            classes[object.label].objects++;
        boxes.insert(boxes.end(), detections[i].begin(), detections[i].end());
        image.resize(boxes.size(), i);
        found.emplace_back(objects[i].size(), false);
    }

    for (const int d: order_by_score(boxes)) {
        const std::vector<Box> &candidates = objects[image[d]];
        int best = -1;
        float best_overlap = 0.5f; // the IoU must be larger than this
        for (std::size_t j = 0; j < candidates.size(); j++) {
            const float overlap = iou(boxes[d], candidates[j]);
            if (candidates[j].label == boxes[d].label && overlap > best_overlap) {
                best = j;
                best_overlap = overlap;
            }
        }

        ClassCount &count = classes[boxes[d].label];
        count.detections++;
        if (best < 0 || found[image[d]][best]) continue; // a false detection
        found[image[d]][best] = true;
        count.correct++;
        // Precision and recall of the class if its detections ended here. The recall reaches
        // k / 10 if correct / objects >= k / 10, written without divisions to have no rounding.
        const double precision = static_cast<double>(count.correct) / count.detections;
        for (int k = 0; k <= 10; k++) {
            if (10 * count.correct >= k * count.objects)
                count.precision[k] = std::max(count.precision[k], precision);
        }
    }

    ClassCount total;
    int classes_with_objects = 0;
    double sum_ap = 0.0;
    for (const auto &[label, count]: classes) {
        total.objects += count.objects;
        total.detections += count.detections;
        total.correct += count.correct;
        if (count.objects == 0) continue;
        classes_with_objects++;
        double sum = 0.0;
        for (const double precision: count.precision)
            sum += precision;
        sum_ap += sum / 11;
    }

    Quality result{0.0, 0.0, 0.0};
    if (total.detections > 0)
        result.precision = static_cast<double>(total.correct) / total.detections;
    if (total.objects > 0) {
        result.recall = static_cast<double>(total.correct) / total.objects;
        result.ap = sum_ap / classes_with_objects;
    }
    return result;
}
