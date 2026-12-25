#include <omp.h>

#include <iostream>
#include <limits>
#include <vector>

#include "check.hpp"
#include "common/omp_setup.hpp"
#include "common/thread_times.hpp"
#include "common/timer.hpp"
#include "exact.hpp"
#include "nms/box.hpp"
#include "nms/boxes.hpp"
#include "nms/cells_omp.hpp"
#include "nms/grid_omp.hpp"
#include "nms/scene.hpp"

/// Creates the scenes to divide into cells.
/// @return the scenes of exact_scenes, one with a box partly outside the image, and one with 10 000
///         boxes, so that the threads have time to meet at the locks
std::vector<Boxes> cell_scenes() {
    std::vector<Boxes> scenes = exact_scenes();
    scenes.push_back(to_soa({{-20, -20, 10, 10, 0.9f}, {40, 40, 90, 90, 0.8f}}));
    SceneOptions options;
    options.boxes = 10000;
    scenes.push_back(to_soa(make_scene(options).boxes));
    return scenes;
}

/// Checks that all the versions put the same boxes in the same cells as make_grid, in the same
/// order, with 1 to 8 threads. The largest side gives only one cell, so all the threads need the
/// same list.
void test_same_cells() {
    const std::vector<Boxes> scenes = cell_scenes();
    for (const int side: {32, 200, std::numeric_limits<int>::max()}) {
        for (const Boxes &scene: scenes) {
            const Grid grid = make_grid(scene, side);
            CHECK(fill_cells_seq(scene, grid) == grid.cells);
            for (int threads = 1; threads <= 8; threads++) {
                CHECK(set_threads(threads) == threads);
                const bool local = fill_cells_local_omp(scene, grid) == grid.cells;
                CHECK(local);
                bool locks = true;
                for (const LockGrain grain: {LockGrain::COARSE, LockGrain::FINE})
                    locks = locks && fill_cells_lock_omp(scene, grid, grain) == grid.cells;
                CHECK(locks);
                if (!local || !locks) {
                    std::cerr << scene.score.size() << " boxes, side " << side << ", " << threads
                              << " threads\n";
                }
            }
        }
    }
}

/// Checks the measure of the wait: the cells are the same, a thread alone never waits, and no
/// thread waits longer than the whole call.
void test_waits() {
    const Boxes scene = cell_scenes().back();
    const Grid grid = make_grid(scene, 200);
    for (const LockGrain grain: {LockGrain::COARSE, LockGrain::FINE}) {
        for (const int threads: {1, 4}) {
            set_threads(threads);
            ThreadTimes waits(threads);
            const double start = wall_time();
            CHECK(fill_cells_lock_omp(scene, grid, grain, &waits) == grid.cells);
            CHECK(waits.max() <= wall_time() - start);
            if (threads == 1)
                CHECK(waits.max() == 0.0);
        }
    }

    // With one lock for all the cells, in 20 calls some of the 4 threads must wait.
    set_threads(4);
    ThreadTimes waits(4);
    for (int i = 0; i < 20; i++)
        fill_cells_lock_omp(scene, grid, LockGrain::COARSE, &waits);
    CHECK(waits.max() > 0.0);
}

/// Checks a lock: it can be taken when it is free, and not while another task has it.
void test_lock_array() {
    LockArray locks(2);
    CHECK(set_lock_timed(locks.get(0)) == 0.0);
    // The test is in a region, so in another task: with a lock that the caller already has, the
    // result of omp_test_lock is unspecified.
    int first = 1;
    int second = 0;
#pragma omp parallel num_threads(2) default(none) shared(locks, first, second)
    {
#pragma omp single
        {
            first = omp_test_lock(locks.get(0));
            second = omp_test_lock(locks.get(1)); // the two locks are independent
            if (second != 0) omp_unset_lock(locks.get(1));
        }
    }
    CHECK(first == 0);
    CHECK(second != 0);
    omp_unset_lock(locks.get(0));
}

/// Checks the versions that put the boxes in the cells of a grid.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    test_same_cells();
    test_waits();
    test_lock_array();
    return check_status();
}
