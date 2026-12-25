#include <vector>

#include "exact.hpp"
#include "nms/images_omp.hpp"

/// Compares the version with parallel images with the sequential one on each image, with 1 to 8
/// threads and every kind of schedule.
/// @param images the boxes of each image
void check_images(const std::vector<Boxes> &images) {
    for (const float threshold: {0.3f, 0.5f, 0.7f}) {
        std::vector<std::vector<int>> expected;
        for (const Boxes &image: images)
            expected.push_back(greedy_seq_soa(image, threshold));
        for (int threads = 1; threads <= 8; threads++) {
            CHECK(set_threads(threads) == threads);
            for (const char* schedule: {"static", "static,1", "dynamic,1", "guided,1"}) {
                set_schedule(parse_schedule(schedule));
                CHECK(greedy_images_omp_soa(images, threshold) == expected);
            }
        }
    }
}

/// Checks the version with parallel images: no image, one image, so that the other threads have
/// nothing to do, and images from 0 to 1000 boxes.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    check_images({});
    check_images({exact_scenes().back()});
    check_images(exact_scenes());
    return check_status();
}
