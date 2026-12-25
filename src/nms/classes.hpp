#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

#include "nms/boxes.hpp"
#include "nms/greedy.hpp"
#include "nms/order.hpp"

/// Groups the boxes by class.
/// @param boxes the boxes; no class may be negative
/// @return one list per class, from 0 to the highest one: the positions of its boxes in the
///         input, in increasing order. The list of a class without boxes is empty
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<std::vector<int>> group_by_class(const Boxes &boxes) {
    std::vector<std::vector<int>> groups;
    const int n = boxes.label.size();
    for (int i = 0; i < n; i++) {
        const std::size_t label = boxes.label[i];
        if (label >= groups.size())
            groups.resize(label + 1);
        groups[label].push_back(i);
    }
    return groups;
}

/// Runs greedy NMS on the boxes of one class.
/// @param boxes the boxes of all the classes; no score may be NaN
/// @param group positions of the boxes of the class, in increasing order: the order of equal scores
///        depends on it
/// @param threshold largest IoU allowed between two kept boxes, from 0 to 1
/// @return positions in boxes of the kept boxes of the class
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<int> greedy_one_class(const Boxes &boxes, const std::vector<int> &group,
                                         const float threshold) {
    std::vector<int> kept = greedy_seq_soa(arrange(boxes, group), threshold);
    for (int &position: kept)
        position = group[position]; // from the position in the group to the one in boxes
    return kept;
}

/// Puts together the kept boxes of all the classes.
/// @param boxes the boxes of all the classes; no score may be NaN
/// @param kept_by_class for each class, positions in boxes of its kept boxes
/// @return the same positions, from the highest score to the lowest
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<int> join_classes(const Boxes &boxes,
                                     const std::vector<std::vector<int>> &kept_by_class) {
    std::vector<int> kept;
    for (const std::vector<int> &kept_of_class: kept_by_class)
        kept.insert(kept.end(), kept_of_class.begin(), kept_of_class.end());

    // With increasing positions, order_by_score gives equal scores the same order as in the
    // other versions.
    std::sort(kept.begin(), kept.end());
    return arrange(kept, order_by_score(arrange(boxes.score, kept)));
}

/// Runs class-specific greedy NMS on one core: a box can suppress only boxes of its own class.
/// The other versions of greedy NMS are class-agnostic: they compare all the boxes.
/// @param boxes the boxes, in any order; no score may be NaN and no class negative
/// @param threshold largest IoU allowed between two kept boxes of the same class, from 0 to 1
/// @return positions in the input of the kept boxes of all the classes, from the highest score
///         to the lowest
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<int> greedy_class_seq_soa(const Boxes &boxes, const float threshold) {
    std::vector<std::vector<int>> kept_by_class;
    for (const std::vector<int> &group: group_by_class(boxes))
        kept_by_class.push_back(greedy_one_class(boxes, group, threshold));
    return join_classes(boxes, kept_by_class);
}
