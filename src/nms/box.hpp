#pragma once

#include <algorithm>

// A detection: a rectangle with its sides parallel to the axes, its score and its class.
// (x1, y1) is the corner with the smallest coordinates and (x2, y2) the opposite
// one, in pixels, so x1 <= x2 and y1 <= y2.
struct Box {
    float x1;
    float y1;
    float x2;
    float y2;
    float score;   // how sure the detector is
    int label = 0; // class of the object, from 0; it stays 0 if there is only one class
};

/// Computes the area of a box.
/// @param box the box
/// @return width times height, in square pixels
inline float area(const Box &box) { return (box.x2 - box.x1) * (box.y2 - box.y1); }

/// Computes how much two boxes overlap (intersection over union, IoU). Scores and
/// classes are not used.
/// @param a first box
/// @param b second box
/// @return area of the common part divided by the area covered by the two boxes together: 0 if
///         they have no common area, 1 if they are identical. 0 also if both areas are 0
inline float iou(const Box &a, const Box &b) {
    // If the boxes are apart, the difference is negative. Two negative sides would give a
    // positive area, so each side is set to 0 before the product.
    const float width = std::max(0.0f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
    const float height = std::max(0.0f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
    const float common = width * height;
    // The sum of the areas counts the common part twice.
    const float covered = area(a) + area(b) - common;
    return covered > 0.0f ? common / covered : 0.0f;
}
