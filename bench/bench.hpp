#pragma once

#include <chrono>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

#include "common/build_info.hpp"
#include "common/csv.hpp"

/// Opens the CSV file of a benchmark.
/// @param path the file, or an empty text for no file
/// @return the writer of the file, or nothing if path is empty
/// @throws std::runtime_error for a build that is not valid for measurements, before the file is
///         created, or if CsvWriter cannot use the file
inline std::optional<CsvWriter> open_csv(const std::string &path) {
    std::optional<CsvWriter> csv;
    if (path.empty()) return csv;
    const std::string build = BUILD_NAME;
    if (build != "vec" && build != "novec") {
        throw std::runtime_error("the " + build + " build cannot be recorded");
    }
    csv.emplace(path);
    return csv;
}

/// Waits until the threads of the last parallel region sleep: libomp keeps them busy for 200 ms
/// (KMP_BLOCKTIME), which would disturb a run with fewer threads.
/// The first run after the pause is slower, so it must not be timed.
inline void let_threads_sleep() {
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
}
