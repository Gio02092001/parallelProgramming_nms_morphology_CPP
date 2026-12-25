#pragma once

#include <vector>

#include "nms/boxes.hpp"
#include "nms/greedy.hpp"

/// Runs greedy NMS on many images divided among the threads: each image is processed by one
/// thread, with greedy_seq_soa. The number of threads and the schedule are those set before the
/// call, with set_threads and set_schedule. If a thread finds no memory, the program stops: an
/// exception cannot leave a parallel region.
/// @param images the boxes of each image, in any order; no score may be NaN
/// @param threshold largest IoU allowed between two kept boxes, from 0 to 1
/// @return for each image, the result of greedy_seq_soa
/// @throws std::bad_alloc if there is not enough memory outside the parallel region
inline std::vector<std::vector<int>> greedy_images_omp_soa(const std::vector<Boxes> &images,
                                                           const float threshold) {
    const int count = images.size();
    // One result for each image: two threads never write the same one.
    std::vector<std::vector<int>> kept(count);
#pragma omp parallel for default(none) shared(images, threshold, count, kept) schedule(runtime)
    for (int i = 0; i < count; i++)
        kept[i] = greedy_seq_soa(images[i], threshold);
    return kept;
}
