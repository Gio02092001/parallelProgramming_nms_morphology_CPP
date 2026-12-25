#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

#include "nms/box.hpp"
#include "nms/boxes.hpp"
#include "nms/classes.hpp"
#include "nms/greedy.hpp"
#include "nms/order.hpp"

// What happens to two boxes that overlap too much but are in different cells.
enum class Border {
    NONE,  // they do not see each other, so both can be kept
    HALO,  // each cell also reads the boxes around it, but decides only for its own boxes
    REFINE // as NONE, then one thread runs greedy NMS on the boxes that are left
};

// An image divided into square cells. Each box is in one cell, the one with the centre of the box.
struct Grid {
    int side;    // side of a cell, in pixels
    int columns; // number of cells in a row
    int rows;    // number of cells in a column
    int reach;   // how many cells apart, in each direction, two boxes that overlap can be
    // The cells, one row after the other. Each one has the positions of its boxes in the input, in
    // increasing order.
    std::vector<std::vector<int>> cells;
};

/// Finds the cell of a box.
/// @param grid the grid; its cells can still be empty
/// @param box the box; its centre must not be beyond the last column or row
/// @return position of the cell in grid.cells
inline int cell_of(const Grid &grid, const Box &box) {
    // A box partly outside the image can have a negative centre: it goes in the first cells.
    const int column = std::max(0.0f, (box.x1 + box.x2) / 2 / grid.side);
    const int row = std::max(0.0f, (box.y1 + box.y2) / 2 / grid.side);
    return row * grid.columns + column;
}

/// Divides the image into cells and puts each box in its cell. The first cell starts at the point
/// (0, 0) of the image, and the last row and column are those of the farthest boxes.
/// @param boxes the boxes; no coordinate may be NaN
/// @param side side of a cell, in pixels
/// @return the grid
/// @throws std::invalid_argument if side is not positive, or so small that the cells are too many
///         for an int
/// @throws std::bad_alloc if there is not enough memory
inline Grid make_grid(const Boxes &boxes, const int side) {
    if (side < 1) throw std::invalid_argument("the side of a cell must be positive");
    const int n = boxes.score.size();
    float right = 0.0f;   // largest x of a centre
    float bottom = 0.0f;  // largest y of a centre
    float longest = 0.0f; // longest side of a box
    for (int i = 0; i < n; i++) {
        const Box box = box_at(boxes, i);
        right = std::max(right, (box.x1 + box.x2) / 2);
        bottom = std::max(bottom, (box.y1 + box.y2) / 2);
        longest = std::max({longest, box.x2 - box.x1, box.y2 - box.y1});
    }

    // These are double because the numbers can be too large for an int.
    const double columns = std::floor(right / side) + 1.0;
    const double rows = std::floor(bottom / side) + 1.0;
    if (columns * rows > std::numeric_limits<int>::max())
        throw std::invalid_argument("the side of a cell is too small for this image");

    Grid grid;
    grid.side = side;
    grid.columns = columns;
    grid.rows = rows;
    // In each direction, the centres of two boxes that overlap are closer than the longest side.
    grid.reach = std::min<double>(std::ceil(longest / side), std::max(columns, rows));
    grid.cells.resize(grid.columns * grid.rows);
    for (int i = 0; i < n; i++)
        grid.cells[cell_of(grid, box_at(boxes, i))].push_back(i);
    return grid;
}

/// Collects the boxes of a cell and those of its halo, the cells around it that can have boxes
/// that overlap its own.
/// @param grid the grid
/// @param cell position of the cell in grid.cells
/// @return positions of the boxes in the input, in increasing order
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<int> with_halo(const Grid &grid, const int cell) {
    const int row = cell / grid.columns;
    const int column = cell % grid.columns;
    // Written so that no sum can be too large for an int.
    const int last_row = row + std::min(grid.reach, grid.rows - 1 - row);
    const int last_column = column + std::min(grid.reach, grid.columns - 1 - column);
    std::vector<int> group;
    for (int r = std::max(0, row - grid.reach); r <= last_row; r++) {
        for (int c = std::max(0, column - grid.reach); c <= last_column; c++) {
            const std::vector<int> &boxes = grid.cells[r * grid.columns + c];
            group.insert(group.end(), boxes.begin(), boxes.end());
        }
    }
    std::sort(group.begin(), group.end()); // the order of equal scores depends on it
    return group;
}

/// Runs greedy NMS on one cell, without the results of the other cells.
/// @param boxes the boxes of all the cells; no score may be NaN
/// @param threshold largest IoU allowed between two kept boxes of the cell, from 0 to 1
/// @param grid the grid that make_grid made with the same boxes
/// @param cell position of the cell in grid.cells
/// @param border HALO to compare the boxes of the cell also with those around it
/// @return positions in boxes of the kept boxes of the cell
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<int> greedy_one_cell(const Boxes &boxes, const float threshold,
                                        const Grid &grid, const int cell, const Border border) {
    if (grid.cells[cell].empty())
        return {};
    // greedy_one_class takes any group of boxes, and does not read their classes.
    if (border != Border::HALO)
        return greedy_one_class(boxes, grid.cells[cell], threshold);

    // The boxes of the halo only suppress: whether they are kept is decided by their own cells.
    std::vector<int> kept;
    for (const int position: greedy_one_class(boxes, with_halo(grid, cell), threshold)) {
        if (cell_of(grid, box_at(boxes, position)) == cell)
            kept.push_back(position);
    }
    return kept;
}

/// Runs NMS with the image divided into a grid, and the cells divided among the threads. Each cell
/// is processed by one thread with greedy NMS, without waiting for the other cells. So the result
/// does not depend on the number of threads and on the schedule, but it can differ from that of
/// greedy_seq_soa: some boxes can be missing and others extra. If all the boxes are in one cell,
/// the result is the same. Two kept boxes never overlap too much with REFINE; with NONE and HALO
/// they can, if they are in different cells. The number of threads and the schedule are those set
/// before the call, with set_threads and set_schedule.
/// @param boxes the boxes, in any order; no score or coordinate may be NaN. The classes are ignored
/// @param threshold largest IoU allowed between two kept boxes, from 0 to 1
/// @param side side of a cell, in pixels
/// @param border what to do with the boxes that overlap across two cells
/// @return positions in the input of the kept boxes, from the highest score to the lowest
/// @throws std::invalid_argument if side is not positive, or so small that the cells are too many
///         for an int
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<int> grid_omp_soa(const Boxes &boxes, const float threshold, const int side,
                                     const Border border) {
    const Grid grid = make_grid(boxes, side);
    const int cells = grid.cells.size();
    // One result for each cell: two threads never write the same one.
    std::vector<std::vector<int>> kept_by_cell(cells);
    bool no_memory = false;
#pragma omp parallel for default(none) shared(boxes, threshold, grid, cells, border, kept_by_cell, no_memory) schedule(runtime)
    for (int c = 0; c < cells; c++) {
        // An exception must not leave a parallel region, so it is thrown again after the region.
        try {
            kept_by_cell[c] = greedy_one_cell(boxes, threshold, grid, c, border);
        } catch (const std::bad_alloc &) {
#pragma omp atomic write
            no_memory = true;
        }
    }
    if (no_memory) throw std::bad_alloc();

    // The kept boxes of the cells are put together as those of the classes.
    std::vector<int> kept = join_classes(boxes, kept_by_cell);
    if (border == Border::REFINE) {
        // The boxes are already in the order of the visit, so equal scores keep their order.
        kept = arrange(kept, greedy_seq_soa(arrange(boxes, kept), threshold));
    }
    return kept;
}
