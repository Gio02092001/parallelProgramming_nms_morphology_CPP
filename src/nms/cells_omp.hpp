#pragma once

#include <omp.h>

#include <algorithm>
#include <new>
#include <vector>

#include "common/thread_times.hpp"
#include "common/timer.hpp"
#include "nms/box.hpp"
#include "nms/boxes.hpp"
#include "nms/grid_omp.hpp"

// How many locks protect the lists of the cells, when all the threads add boxes to them.
enum class LockGrain {
    COARSE, // one lock for all the cells: only one thread at a time adds a box
    FINE    // one lock for each cell: two threads wait only if they need the same cell
};

// Locks that are ready to use, and that are always destroyed at the end.
class LockArray {
  public:
    /// Creates the locks, all free.
    /// @param count number of locks
    /// @throws std::bad_alloc if there is not enough memory
    explicit LockArray(const int count) : locks(count) {
        for (omp_lock_t &lock: locks)
            omp_init_lock(&lock);
    }

    /// Destroys the locks. No thread may have one of them.
    ~LockArray() {
        for (omp_lock_t &lock: locks)
            omp_destroy_lock(&lock);
    }

    // A copy would destroy the same locks twice.
    LockArray(const LockArray &) = delete;
    LockArray &operator=(const LockArray &) = delete;

    /// Gives access to a lock.
    /// @param i position of the lock
    /// @return pointer for the OpenMP functions
    omp_lock_t* get(const int i) { return &locks[i]; }

  private:
    std::vector<omp_lock_t> locks;
};

/// Takes a lock, and measures the wait if another thread has it. The clock is read only in that
/// case, so a free lock costs almost the same as without the measure.
/// @param lock the lock; the calling thread must not have it already
/// @return seconds of wait, 0 if the lock was free
inline double set_lock_timed(omp_lock_t* const lock) {
    if (omp_test_lock(lock)) return 0.0;
    const double start = wall_time();
    omp_set_lock(lock);
    return wall_time() - start;
}

/// Adds a box to a list, inside a parallel region. An exception must not leave the region or skip
/// the release of a lock, so it becomes a flag.
/// @param list positions of the boxes of a cell; no other thread may use it during the call
/// @param position position of the box to add
/// @param no_memory shared by the threads, set to true if there is not enough memory
inline void add_box(std::vector<int> &list, const int position, bool &no_memory) {
    try {
        list.push_back(position);
    } catch (const std::bad_alloc &) {
#pragma omp atomic write
        no_memory = true;
    }
}

/// Puts each box in its cell, with one thread. It is the last step of make_grid, alone.
/// @param boxes the boxes
/// @param grid the grid that make_grid made with the same boxes: only its size is used
/// @return for each cell, the positions of its boxes in increasing order, equal to grid.cells
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<std::vector<int>> fill_cells_seq(const Boxes &boxes, const Grid &grid) {
    const int n = boxes.score.size();
    std::vector<std::vector<int>> cells(grid.cells.size());
    for (int i = 0; i < n; i++)
        cells[cell_of(grid, box_at(boxes, i))].push_back(i);
    return cells;
}

/// Puts each box in its cell. The threads divide the boxes and add them to the same lists, which
/// are protected by locks. The order in a list depends on which thread arrives first, so at the end
/// each list is sorted: the positions are all different, so only one order is possible, and the
/// result is the same as that of fill_cells_seq. The number of threads is the one set before the
/// call, with set_threads.
/// @param boxes the boxes
/// @param grid the grid that make_grid made with the same boxes: only its size is used
/// @param grain one lock for all the cells, or one for each cell
/// @param waits if given, each thread adds the time that it waits for the locks. It must have a
///        slot for each thread. This changes the time of the function: use it in a separate run
/// @return for each cell, the positions of its boxes in increasing order
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<std::vector<int>> fill_cells_lock_omp(const Boxes &boxes, const Grid &grid,
                                                         const LockGrain grain,
                                                         ThreadTimes* const waits = nullptr) {
    const int n = boxes.score.size();
    const int count = grid.cells.size();
    std::vector<std::vector<int>> cells(count);
    LockArray locks(grain == LockGrain::FINE ? count : 1);
    bool no_memory = false;
#pragma omp parallel default(none) shared(boxes, grid, grain, waits, n, count, cells, locks, no_memory)
    {
        double waited = 0.0;
#pragma omp for schedule(static)
        for (int i = 0; i < n; i++) {
            // Outside the lock, to hold it for less time.
            const int c = cell_of(grid, box_at(boxes, i));
            omp_lock_t* const lock = locks.get(grain == LockGrain::FINE ? c : 0);
            if (waits != nullptr)
                waited += set_lock_timed(lock);
            else
                omp_set_lock(lock);
            add_box(cells[c], i, no_memory);
            omp_unset_lock(lock);
        }
        if (waits != nullptr)
            waits->add(waited);
        // The barrier of the first loop is needed: here all the lists are complete.
#pragma omp for schedule(static)
        for (int c = 0; c < count; c++)
            std::sort(cells[c].begin(), cells[c].end());
    }
    if (no_memory) throw std::bad_alloc();
    return cells;
}

/// Puts each box in its cell, without locks. Each thread has its own list for every cell, and then
/// the lists of the same cell are joined. The number of threads is the one set before the call,
/// with set_threads.
/// @param boxes the boxes
/// @param grid the grid that make_grid made with the same boxes: only its size is used
/// @return for each cell, the positions of its boxes in increasing order, as fill_cells_seq
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<std::vector<int>> fill_cells_local_omp(const Boxes &boxes, const Grid &grid) {
    const int n = boxes.score.size();
    const int count = grid.cells.size();
    std::vector<std::vector<int>> cells(count);
    // local[t][c] has the boxes of cell c found by thread t.
    std::vector<std::vector<std::vector<int>>> local(omp_get_max_threads(), cells);
    bool no_memory = false;
#pragma omp parallel default(none) shared(boxes, grid, n, count, cells, local, no_memory)
    {
        std::vector<std::vector<int>> &mine = local[omp_get_thread_num()];
        // This schedule gives the first boxes to thread 0, the next ones to thread 1 and so on. So
        // the lists joined in the order of the threads are already sorted.
#pragma omp for schedule(static)
        for (int i = 0; i < n; i++)
            add_box(mine[cell_of(grid, box_at(boxes, i))], i, no_memory);
#pragma omp for schedule(static)
        for (int c = 0; c < count; c++) {
            // As in add_box, an exception must not leave the region.
            try {
                for (const std::vector<std::vector<int>> &lists: local)
                    cells[c].insert(cells[c].end(), lists[c].begin(), lists[c].end());
            } catch (const std::bad_alloc &) {
#pragma omp atomic write
                no_memory = true;
            }
        }
    }
    if (no_memory) throw std::bad_alloc();
    return cells;
}
