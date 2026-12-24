#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

#include "nms/box.hpp"
#include "nms/greedy.hpp"
#include "nms/order.hpp"

/// Groups the boxes by class.
/// @param boxes the boxes; no class may be negative
/// @return one list per class, from 0 to the highest one: the positions of its boxes in the
///         input, in increasing order. The list of a class without boxes is empty
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<std::vector<int>> group_by_class(const std::vector<Box> &boxes) {
    std::vector<std::vector<int>> groups;
    const int n = boxes.size();
    for (int i = 0; i < n; i++) {
        const std::size_t label = boxes[i].label;
        if (label >= groups.size())
            groups.resize(label + 1);
        groups[label].push_back(i);
    }
    return groups;
}

/// Runs class-specific greedy NMS on one core: a box can suppress only boxes of its own class.
/// The other versions of greedy NMS are class-agnostic: they compare all the boxes.
/// @param boxes the boxes, in any order; no score may be NaN and no class negative
/// @param threshold largest IoU allowed between two kept boxes of the same class, from 0 to 1
/// @return positions in the input of the kept boxes of all the classes, from the highest score
///         to the lowest
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<int> greedy_class_seq_soa(const std::vector<Box> &boxes,
                                             const float threshold) {
    std::vector<int> kept;
    for (const std::vector<int> &group: group_by_class(boxes)) {
        // Positions in the group become positions in the input.
        for (const int i: greedy_seq_soa(arrange(boxes, group), threshold))
            kept.push_back(group[i]);
    }

    // The boxes are now in the order of the classes. With increasing positions, order_by_score
    // gives equal scores the same order as in the other versions.
    std::sort(kept.begin(), kept.end());
    return arrange(kept, order_by_score(arrange(boxes, kept)));
}
