#pragma once

#include <vector>

#include "common/thread_times.hpp"
#include "common/timer.hpp"
#include "nms/boxes.hpp"
#include "nms/classes.hpp"

/// Runs class-specific greedy NMS with the classes divided among the threads: each class is
/// processed by one thread, with the sequential algorithm. The result is the same as that of
/// greedy_class_seq_soa. The number of threads and the schedule are those set before the call,
/// with set_threads and set_schedule. If a thread finds no memory, the program stops: an exception
/// cannot leave a parallel region.
/// @param boxes the boxes, in any order; no score may be NaN and no class negative
/// @param threshold largest IoU allowed between two kept boxes of the same class, from 0 to 1
/// @param times if given, each thread adds the time that it spends on its classes, without the
///        wait for the others. It must have a slot for each thread
/// @return positions in the input of the kept boxes of all the classes, from the highest score
///         to the lowest
/// @throws std::bad_alloc if there is not enough memory outside the parallel region
inline std::vector<int> greedy_class_omp_soa(const Boxes &boxes, const float threshold,
                                             ThreadTimes* const times = nullptr) {
    const std::vector<std::vector<int>> groups = group_by_class(boxes);
    const int classes = groups.size();
    // One result for each class: two threads never write the same one.
    std::vector<std::vector<int>> kept_by_class(classes);
#pragma omp parallel default(none) shared(boxes, threshold, groups, classes, kept_by_class, times)
    {
        const double start = times != nullptr ? wall_time() : 0.0;
        // With nowait the time of a thread does not include the wait for the others: they wait at
        // the end of the region.
#pragma omp for schedule(runtime) nowait
        for (int c = 0; c < classes; c++)
            kept_by_class[c] = greedy_one_class(boxes, groups[c], threshold);
        if (times != nullptr)
            times->add(wall_time() - start);
    }
    return join_classes(boxes, kept_by_class);
}
