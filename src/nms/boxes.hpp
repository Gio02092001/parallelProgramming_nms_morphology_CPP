#pragma once

#include <vector>

#include "common/aligned.hpp"
#include "nms/box.hpp"

// The same boxes as a std::vector<Box>, but with one array per field (structure of arrays,
// SoA): box i is x1[i], y1[i], x2[i], y2[i], score[i]. All arrays have the same length.
struct Boxes {
    AlignedVector<float> x1;
    AlignedVector<float> y1;
    AlignedVector<float> x2;
    AlignedVector<float> y2;
    AlignedVector<float> score;
};

/// Copies boxes from an array of structures to a structure of arrays, in the same order.
/// @param boxes the boxes, one structure each
/// @return the same boxes, one array per field
/// @throws std::bad_alloc if there is not enough memory
inline Boxes to_soa(const std::vector<Box> &boxes) {
    Boxes soa;
    // Reserving the space first avoids moving the arrays while they grow.
    soa.x1.reserve(boxes.size());
    soa.y1.reserve(boxes.size());
    soa.x2.reserve(boxes.size());
    soa.y2.reserve(boxes.size());
    soa.score.reserve(boxes.size());
    for (const Box &box: boxes) {
        soa.x1.push_back(box.x1);
        soa.y1.push_back(box.y1);
        soa.x2.push_back(box.x2);
        soa.y2.push_back(box.y2);
        soa.score.push_back(box.score);
    }
    return soa;
}

/// Reads one box from a structure of arrays. In a loop the compiler removes the Box and loads
/// only the fields that are used.
/// @param boxes the boxes, one array per field
/// @param i position of the box
/// @return the box
inline Box box_at(const Boxes &boxes, const int i) {
    return {boxes.x1[i], boxes.y1[i], boxes.x2[i], boxes.y2[i], boxes.score[i]};
}
