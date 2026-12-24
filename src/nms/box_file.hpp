#pragma once

#include <cstddef>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "nms/box.hpp"

// First line of a file of boxes. Each other line is one box; image is the number of its image,
// from 0.
inline const std::string BOX_FILE_HEADER = "image,x1,y1,x2,y2,score,label";

/// Writes the boxes of some images to a CSV file, replacing the file if it exists.
/// @param path the file; its folder must exist
/// @param images the boxes of each image. An empty image leaves no line, so it is lost if no
///        other image follows
/// @throws std::runtime_error if the file cannot be written
inline void write_boxes(const std::string &path, const std::vector<std::vector<Box>> &images) {
    std::ofstream file(path);
    // With this many digits every float reads back as the same number.
    file << std::setprecision(std::numeric_limits<float>::max_digits10);
    file << BOX_FILE_HEADER << '\n';
    for (std::size_t i = 0; i < images.size(); i++) {
        for (const Box &box: images[i]) {
            file << i << ',' << box.x1 << ',' << box.y1 << ',' << box.x2 << ',' << box.y2 << ','
                 << box.score << ',' << box.label << '\n';
        }
    }
    file.close();
    if (!file) throw std::runtime_error("cannot write " + path);
}

/// Reads the boxes of some images from a CSV file. A wrong line stops the program, so that it
/// cannot silently change a measurement.
/// @param path the file, with the columns of BOX_FILE_HEADER
/// @return the boxes of each image, in the order of the file
/// @throws std::runtime_error if the file cannot be read, if it has other columns, or if a line
///         is not a valid box: seven finite numbers, x1 <= x2, y1 <= y2, image and label not
///         negative
/// @throws std::bad_alloc if there is not enough memory, also for a very large image number
inline std::vector<std::vector<Box>> read_boxes(const std::string &path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open " + path);
    std::string line;
    std::getline(file, line);
    if (line != BOX_FILE_HEADER) throw std::runtime_error("other columns in " + path);

    std::vector<std::vector<Box>> images;
    for (int number = 2; std::getline(file, line); number++) {
        std::istringstream row(line);
        int image = -1;
        Box box{};
        std::string commas(6, ' ');
        row >> image >> commas[0] >> box.x1 >> commas[1] >> box.y1 >> commas[2] >> box.x2 >>
            commas[3] >> box.y2 >> commas[4] >> box.score >> commas[5] >> box.label;
        const bool complete = !row.fail() && commas == ",,,,,," && (row >> std::ws).eof();
        if (!complete || image < 0 || box.label < 0 || box.x1 > box.x2 || box.y1 > box.y2) {
            throw std::runtime_error("wrong box in " + path + ", line " + std::to_string(number));
        }
        // As an int, the largest image number plus 1 would overflow.
        const std::size_t count = static_cast<std::size_t>(image) + 1;
        if (images.size() < count) images.resize(count);
        images[image].push_back(box);
    }
    if (file.bad()) throw std::runtime_error("cannot read " + path);
    return images;
}
