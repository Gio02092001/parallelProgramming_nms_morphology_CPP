#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include "common/timer.hpp"
#include "nms/box.hpp"
#include "nms/boxes.hpp"
#include "nms/order.hpp"

// Number of boxes in one word of the suppression matrix: one bit each.
constexpr int WORD_BITS = 64;

// How the suppression matrix is read. The matrix is stored by rows, as usual in C++.
enum class ReadOrder {
    ROWS,   // the words of a row, one after the other: they are neighbours in memory
    COLUMNS // the words of a column, from top to bottom: each one is in a different row
};

/// Chooses the kept boxes, reading the suppression matrix by rows. When a box is kept, its whole
/// row is added to the set of the suppressed boxes.
/// @param matrix the suppression matrix, made by greedy_matrix_omp_soa
/// @param words number of words in a row
/// @param n number of boxes, which is also the number of rows
/// @return the kept boxes, as positions in the sorted order
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<int> read_by_rows(const std::uint64_t* matrix, const long words, const int n) {
    std::vector<std::uint64_t> suppressed(words, 0); // one bit for each box
    std::vector<int> kept;
    for (int i = 0; i < n; i++) {
        if ((suppressed[i / WORD_BITS] >> (i % WORD_BITS)) & 1)
            continue;
        kept.push_back(i);
        const std::uint64_t* row = matrix + i * words;
        for (long w = i / WORD_BITS; w < words; w++)
            suppressed[w] |= row[w];
    }
    return kept;
}

/// Chooses the kept boxes, reading the suppression matrix by columns. It reads the same words as
/// read_by_rows, each one once, but the two loops are exchanged. The result is the same.
/// @param matrix the suppression matrix, made by greedy_matrix_omp_soa
/// @param words number of words in a row
/// @param n number of boxes, which is also the number of rows
/// @return the kept boxes, as positions in the sorted order
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<int> read_by_columns(const std::uint64_t* matrix, const long words,
                                        const int n) {
    std::vector<int> kept;
    for (long w = 0; w < words; w++) {
        // First the rows of the boxes already kept: they all come before the boxes of this word.
        std::uint64_t suppressed = 0; // only the boxes of this word
        for (const int i: kept)
            suppressed |= matrix[i * words + w];
        // The boxes of this word can suppress each other, so they are visited in order.
        const int begin = w * WORD_BITS;
        const int end = std::min(begin + WORD_BITS, n);
        for (int i = begin; i < end; i++) {
            if ((suppressed >> (i - begin)) & 1)
                continue;
            kept.push_back(i);
            suppressed |= matrix[i * words + w];
        }
    }
    return kept;
}

/// Runs greedy NMS in two phases. First the threads compute the suppression matrix: bit j of row
/// i is 1 if boxes i and j overlap too much. Then one thread reads the matrix and chooses the
/// kept boxes. The result is the same as that of greedy_seq_soa, but all the pairs of boxes are
/// compared and the matrix needs n * n / 8 bytes: 1.25 GB with 100 000 boxes. The number of
/// threads and the schedule are those set before the call, with set_threads and set_schedule.
/// @param boxes the boxes, in any order; no score may be NaN
/// @param threshold largest IoU allowed between two kept boxes, from 0 to 1
/// @param read_order how the second phase reads the matrix; it does not change the result
/// @param read_s if given, the time of the second phase is added here, in seconds
/// @return positions in the input of the kept boxes, from the highest score to the lowest
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<int> greedy_matrix_omp_soa(const Boxes &boxes, const float threshold,
                                              const ReadOrder read_order,
                                              double* const read_s = nullptr) {
    const std::vector<int> order = order_by_score(boxes.score);
    const Boxes sorted = arrange(boxes, order);
    const int n = order.size();

    // It is long because the matrix can have more words than the largest int.
    const long words = (n + WORD_BITS - 1L) / WORD_BITS;
    // A std::vector would first write 0 everywhere with one thread. Here the memory starts with
    // unknown values, and each thread writes its rows for the first time (first touch).
    const std::unique_ptr<std::uint64_t[]> matrix(new std::uint64_t[n * words]);
#pragma omp parallel default(none) shared(sorted, matrix, n, words, threshold, WORD_BITS)
    {
        // Each thread has its own pointers, as in greedy_omp_soa.
        const float* x1 = sorted.x1.data();
        const float* y1 = sorted.y1.data();
        const float* x2 = sorted.x2.data();
        const float* y2 = sorted.y2.data();
        std::uint64_t* bits = matrix.get();

        // A row starts with a new word, so two threads never write the same word: there is no
        // race and atomic is not needed.
#pragma omp for schedule(runtime)
        for (int i = 0; i < n; i++) {
            const Box current = box_at(sorted, i);
            // The words before this one are not written: they have only boxes that come before
            // box i, and nobody reads them. This first word also has box i and some boxes before
            // it. Their bits have no effect, because those boxes have already been visited when
            // row i is read.
            for (long w = i / WORD_BITS; w < words; w++) {
                const int begin = w * WORD_BITS;
                const int count = std::min(WORD_BITS, n - begin);
                // The comparisons are separate from the bits, so that they use SIMD.
                unsigned char overlaps[WORD_BITS];
                for (int b = 0; b < count; b++) {
                    const int j = begin + b;
                    const Box other = {x1[j], y1[j], x2[j], y2[j], 0.0f}; // iou ignores the score
                    overlaps[b] = iou(current, other) > threshold;
                }
                std::uint64_t word = 0;
                for (int b = 0; b < count; b++)
                    word |= static_cast<std::uint64_t>(overlaps[b]) << b;
                bits[i * words + w] = word;
            }
        }
    }

    // One thread is enough: a kept box depends on the previous ones, and this phase is short.
    const double start = read_s != nullptr ? wall_time() : 0.0;
    std::vector<int> kept = read_order == ReadOrder::ROWS ? read_by_rows(matrix.get(), words, n)
                                                          : read_by_columns(matrix.get(), words, n);
    if (read_s != nullptr)
        *read_s += wall_time() - start;

    // From the sorted order to the positions in the input.
    for (int &position: kept)
        position = order[position];
    return kept;
}
