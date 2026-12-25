#pragma once

#include <vector>

#include "common/thread_times.hpp"
#include "common/timer.hpp"
#include "nms/boxes.hpp"
#include "nms/greedy.hpp"

/// Runs greedy NMS on many images divided among the threads: each image is processed by one
/// thread, with greedy_seq_soa. The number of threads and the schedule are those set before the
/// call, with set_threads and set_schedule. If a thread finds no memory, the program stops: an
/// exception cannot leave a parallel region.
/// @param images the boxes of each image, in any order; no score may be NaN
/// @param threshold largest IoU allowed between two kept boxes, from 0 to 1
/// @param times if given, each thread adds the time that it spends on its images, without the wait
///        for the others. It must have a slot for each thread
/// @return for each image, the result of greedy_seq_soa
/// @throws std::bad_alloc if there is not enough memory outside the parallel region
inline std::vector<std::vector<int>> greedy_images_omp_soa(const std::vector<Boxes> &images,
                                                           const float threshold,
                                                           ThreadTimes* const times = nullptr) {
    const int count = images.size();
    // One result for each image: two threads never write the same one.
    std::vector<std::vector<int>> kept(count);
#pragma omp parallel default(none) shared(images, threshold, count, kept, times)
    {
        const double start = times != nullptr ? wall_time() : 0.0;
        // With nowait the time of a thread does not include the wait for the others: they wait at
        // the end of the region.
#pragma omp for schedule(runtime) nowait
        for (int i = 0; i < count; i++)
            kept[i] = greedy_seq_soa(images[i], threshold);
        if (times != nullptr)
            times->add(wall_time() - start);
    }
    return kept;
}
