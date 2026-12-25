#pragma once

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/build_info.hpp"

// Columns of the CSV files, which have one row per repetition. A value that does
// not apply to a row is left empty.
inline const std::vector<std::string> CSV_COLUMNS = {
    "exp",            // experiment, e.g. X5
    "variant",        // algorithm or kernel that was run
    "problem",        // nms, morph or machine
    "operation",      // erosion, dilation, opening or closing
    "n_or_size",      // boxes, WIDTHxHEIGHT of images, or array elements
    "classes",        // number of classes of the boxes
    "batch",          // inputs, loops (X2) or increments (X25) in one measured run
    "k",              // side of the structuring element
    "shape",          // shape of the structuring element
    "nt",             // IoU threshold of NMS, not the number of threads
    "p_req",          // requested threads
    "p_actual",       // threads that the region really had
    "schedule_req",   // requested kind of schedule, empty if the program does not set it
    "schedule_eff",   // kind read back from OpenMP, empty in the same case
    "wait_policy",    // OMP_WAIT_POLICY, or default
    "spin",           // KMP_BLOCKTIME or GOMP_SPINCOUNT, or default
    "chunk",          // chunk of the runtime, 0 = equal parts (static)
    "block",          // size of the block, grid cell or strip
    "layout",         // aos or soa
    "order",          // rows or columns
    "build",          // vec or novec
    "compiler",       // name and version
    "dataset",        // name of the input data
    "seed",           // seed of the synthetic data
    "rep",            // number of the repetition, from 0
    "wall_s",         // elapsed time in seconds
    "cpu_s",          // CPU time in seconds, summed over the threads
    "t_thread_max_s", // working time of the slowest thread
    "t_thread_mean_s", // mean working time of the threads
    "t_serial_s",     // time of the sequential parts of a parallel run
    "kept",           // boxes kept by NMS
    "diff",           // differences from the sequential result, exact variants
    "extra",          // boxes kept here and not by the sequential NMS
    "missing",        // boxes kept by the sequential NMS and not here
    "jaccard",        // quality of the relaxed variants, with the next three
    "precision",
    "recall",
    "ap",
    "timestamp"};     // UTC time at which the row was written

// The values of one row, by column name.
using CsvRow = std::map<std::string, std::string>;

// The variable that says how long a waiting thread keeps the CPU busy. clang++
// uses the OpenMP library libomp, g++ uses libgomp.
#ifdef __clang__
inline constexpr const char* SPIN_VARIABLE = "KMP_BLOCKTIME";
#else
inline constexpr const char* SPIN_VARIABLE = "GOMP_SPINCOUNT";
#endif

/// Converts a number to text without losing digits.
/// @param value the number
/// @return the shortest text that reads back as exactly the same number
inline std::string to_text(const double value) {
    char text[32];
    const std::to_chars_result result = std::to_chars(text, text + sizeof(text), value);
    return std::string(text, result.ptr);
}

/// Reads an environment variable.
/// @param name name of the variable
/// @return its value, or "default" if it is not set or empty: both OpenMP runtimes ignore an
///         empty value
inline std::string environment_value(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return "default";
    return value;
}

/// Reads the current time.
/// @return the time in UTC, e.g. 2026-12-23T14:03:05Z
inline std::string utc_timestamp() {
    const std::time_t now = std::time(nullptr);
    std::tm parts{};
    gmtime_r(&now, &parts);
    char text[32];
    std::strftime(text, sizeof(text), "%Y-%m-%dT%H:%M:%SZ", &parts);
    return text;
}

// Appends rows to a CSV file, so that new repetitions do not delete old ones.
class CsvWriter {
  public:
    /// Opens the file and writes the header if the file is new or empty.
    /// @param path the CSV file; its folder must exist
    /// @throws std::runtime_error if the file cannot be opened, if it has another header or if its
    ///         last line has no newline
    explicit CsvWriter(const std::string &path) {
        const std::string header = join(CSV_COLUMNS);

        std::ifstream old_file(path);
        std::string first_line;
        const bool has_header = static_cast<bool>(std::getline(old_file, first_line));
        if (has_header && first_line != header) {
            throw std::runtime_error("other columns in " + path);
        }
        // A row appended after an unfinished line would be glued to it.
        if (has_header && old_file.seekg(-1, std::ios::end).get() != '\n') {
            throw std::runtime_error("unfinished last line in " + path);
        }

        file.open(path, std::ios::app);
        if (!file) throw std::runtime_error("cannot open " + path);
        if (!has_header) write_line(header);
    }

    /// Writes one row. The columns build, compiler, wait_policy, spin and timestamp are filled
    /// here.
    /// @param row the other values, by column name; a missing column is left empty
    /// @throws std::invalid_argument if row has one of the columns filled here or an unknown
    ///         one, or a value with a comma, a quote or a newline
    /// @throws std::runtime_error if the file cannot be written
    void write(CsvRow row) {
        const CsvRow automatic = {{"build", BUILD_NAME},
                                  {"compiler", COMPILER_NAME},
                                  {"wait_policy", environment_value("OMP_WAIT_POLICY")},
                                  {"spin", environment_value(SPIN_VARIABLE)},
                                  {"timestamp", utc_timestamp()}};
        for (const auto &[column, value]: automatic) {
            if (!row.emplace(column, value).second) {
                throw std::invalid_argument("column '" + column + "' is filled by CsvWriter");
            }
        }
        for (const auto &[column, value]: row) {
            if (std::find(CSV_COLUMNS.begin(), CSV_COLUMNS.end(), column) == CSV_COLUMNS.end()) {
                throw std::invalid_argument("unknown column '" + column + "'");
            }
            if (value.find_first_of(",\"\r\n") != std::string::npos) {
                throw std::invalid_argument("comma, quote or newline in '" + column + "'");
            }
        }

        // row[column] is empty for the columns that the caller did not set.
        std::vector<std::string> cells;
        for (const std::string &column: CSV_COLUMNS) {
            cells.push_back(row[column]);
        }
        write_line(join(cells));
    }

  private:
    /// Builds a line of the file.
    /// @param cells the values, at least one
    /// @return the cells separated by commas, without the newline
    static std::string join(const std::vector<std::string> &cells) {
        std::string line = cells[0];
        for (int i = 1; i < static_cast<int>(cells.size()); i++) {
            line += "," + cells[i];
        }
        return line;
    }

    /// Writes a line and flushes it, so a crash does not lose the previous ones.
    /// @param line the text, without the newline
    /// @throws std::runtime_error if the file cannot be written
    void write_line(const std::string &line) {
        file << line << '\n'
             << std::flush;
        if (!file) throw std::runtime_error("cannot write the CSV file");
    }

    std::ofstream file;
};
