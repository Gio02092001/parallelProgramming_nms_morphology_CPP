#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.hpp"
#include "nms/box_file.hpp"
#include "nms/scene.hpp"

// The file that the checks write, in the working directory.
const std::string PATH = "test_box_file.csv";

/// Writes a text to the file.
/// @param text the whole content
void write_text(const std::string &text) { std::ofstream(PATH) << text; }

/// Reads the whole file as text.
/// @return its content
std::string read_text() {
    std::ostringstream text;
    text << std::ifstream(PATH).rdbuf();
    return text.str();
}

/// Tries to read a file with one line after the header.
/// @param line the line, without the newline
/// @return true if the line is refused
bool refused(const std::string &line) {
    write_text(BOX_FILE_HEADER + "\n" + line + "\n");
    try {
        read_boxes(PATH);
    } catch (const std::runtime_error &) {
        return true;
    }
    return false;
}

/// Checks that boxes read back as they were written, and that wrong files are refused.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    // Image 1 has no boxes.
    const std::vector<std::vector<Box>> small = {
        {{1, 2.5f, 3, 4, 0.5f, 7}, {0, 0, 1, 1, 0.1f}}, {}, {{5, 6, 7, 8, 1, 2}}};
    write_boxes(PATH, small);
    CHECK(read_text() == "image,x1,y1,x2,y2,score,label\n"
                         "0,1,2.5,3,4,0.5,7\n"
                         "0,0,0,1,1,0.100000001,0\n"
                         "2,5,6,7,8,1,2\n");
    const std::vector<std::vector<Box>> read_back = read_boxes(PATH);
    CHECK(read_back.size() == 3 && read_back[0].size() == 2 && read_back[1].empty());
    CHECK(read_back[2].size() == 1);

    // A real scene: every field of every box is the same after a round trip, bit by bit.
    SceneOptions options;
    options.boxes = 10000;
    const std::vector<Box> boxes = make_scene(options).boxes;
    write_boxes(PATH, {boxes});
    const std::vector<std::vector<Box>> images = read_boxes(PATH);
    CHECK(images.size() == 1 && images[0].size() == boxes.size());
    int different = 0;
    for (std::size_t i = 0; i < boxes.size(); i++) {
        const Box &a = boxes[i];
        const Box &b = images.at(0).at(i);
        different += a.x1 != b.x1 || a.y1 != b.y1 || a.x2 != b.x2 || a.y2 != b.y2 ||
                     a.score != b.score || a.label != b.label;
    }
    CHECK(different == 0);

    // The same seed gives the same file.
    const std::string first = read_text();
    write_boxes(PATH, {make_scene(options).boxes});
    CHECK(read_text() == first);

    write_boxes(PATH, {});
    CHECK(read_boxes(PATH).empty());

    // The lines can be in any order of image.
    write_text(BOX_FILE_HEADER + "\n1,1,2,3,4,0.5,7\n0,1,2,3,4,0.5,8\n1,1,2,3,4,0.5,9\n");
    const std::vector<std::vector<Box>> mixed = read_boxes(PATH);
    CHECK(mixed.size() == 2 && mixed[0].size() == 1 && mixed[1].size() == 2);
    CHECK(mixed.at(0).at(0).label == 8 && mixed.at(1).at(1).label == 9);

    CHECK(!refused("0,1,2,3,4,0.5,7"));
    CHECK(!refused("0,1,2,1,2,0.5,7"));    // a box without area is valid
    CHECK(refused("0,1,2,3,4,0.5"));       // a column is missing
    CHECK(refused("0,1,2,3,4,0.5,7,8"));   // one too many
    CHECK(refused("0,1,2,3,4,0.5,7 8"));   // text after the last column
    CHECK(refused("0,1,2,3,4,0.5,7.5"));   // the label is not an integer
    CHECK(refused("0;1;2;3;4;0.5;7"));     // another separator
    CHECK(refused("0,1,2,3,4,nan,7"));     // NMS cannot order NaN
    CHECK(refused("0,1,2,inf,4,0.5,7"));   // not finite
    CHECK(refused("0,1,2,3,1e99,0.5,7"));  // too large for a float
    CHECK(refused("0,3,2,1,4,0.5,7"));     // x1 > x2
    CHECK(refused("0,1,4,3,2,0.5,7"));     // y1 > y2
    CHECK(refused("-1,1,2,3,4,0.5,7"));    // negative image
    CHECK(refused("0,1,2,3,4,0.5,-7"));    // negative label
    CHECK(refused(""));                    // empty line

    // The same columns in another order, then a file that does not exist.
    int errors = 0;
    write_text("image,x1,x2,y1,y2,score,label\n0,1,2,3,4,0.5,7\n");
    for (int i = 0; i < 2; i++) {
        try {
            read_boxes(PATH);
        } catch (const std::runtime_error &) {
            errors++;
        }
        std::remove(PATH.c_str());
    }
    CHECK(errors == 2);
    try {
        write_boxes("no_such_folder/boxes.csv", small);
    } catch (const std::runtime_error &) {
        errors++;
    }
    CHECK(errors == 3);

    return check_status();
}
