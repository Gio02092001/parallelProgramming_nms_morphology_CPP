#pragma once

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "nms/box.hpp"
#include "nms/box_file.hpp"
#include "nms/boxes.hpp"
#include "nms/scene.hpp"
#include "nms/soft.hpp"

// Boxes in all the different scenes of a batch, as in nms_bench.cpp.
constexpr int DIFFERENT_BOXES = 100000;

/// Chooses how many scenes of a batch are different. The same small scene repeated many times
/// would be faster than real images, but all the scenes of a large batch need too much memory.
/// @param boxes number of boxes in a scene, at least 1
/// @param batch number of scenes in a measured run, at least 1
/// @return number of different scenes, from 1 to batch: the batch repeats them in turn
inline int count_different_scenes(const int boxes, const int batch) {
    return std::clamp(DIFFERENT_BOXES / boxes, 1, batch);
}

/// Creates scenes of the same size, all different.
/// @param scene_options size of a scene, and seed of the first one: each other scene adds 1
/// @param count number of scenes
/// @return the scenes
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<Boxes> make_scenes(SceneOptions scene_options, const int count) {
    std::vector<Boxes> scenes;
    for (int i = 0; i < count; i++) {
        scenes.push_back(to_soa(make_scene(scene_options).boxes));
        scene_options.seed++;
    }
    return scenes;
}

/// Reads the images written by make_scenes or by scripts/make_real_boxes.py.
/// @param prefix beginning of the two paths: PREFIX_boxes.csv and PREFIX_objects.csv
/// @return the boxes and the real objects of each image
/// @throws std::runtime_error if a file cannot be read or has a wrong line
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<Scene> read_scenes(const std::string &prefix) {
    const std::vector<std::vector<Box>> boxes = read_boxes(prefix + "_boxes.csv");
    const std::vector<std::vector<Box>> objects = read_boxes(prefix + "_objects.csv");
    // An empty image at the end leaves no line in its file, so one list can be shorter.
    std::vector<Scene> scenes(std::max(boxes.size(), objects.size()));
    for (std::size_t i = 0; i < boxes.size(); i++)
        scenes[i].boxes = boxes[i];
    for (std::size_t i = 0; i < objects.size(); i++)
        scenes[i].objects = objects[i];
    return scenes;
}

/// Names the images read from a file, for the column dataset of the CSV files.
/// @param prefix beginning of the paths of the files, e.g. data/raw/voc_yolo
/// @return the prefix without the folders, e.g. voc_yolo
inline std::string dataset_name(const std::string &prefix) {
    return prefix.substr(prefix.rfind('/') + 1);
}

/// Takes only the positions from the result of Soft-NMS, so that all the versions have the same
/// type of result.
/// @param boxes the boxes kept by Soft-NMS
/// @return their positions in the input, in the same order
/// @throws std::bad_alloc if there is not enough memory
inline std::vector<int> positions_of(const std::vector<ScoredBox> &boxes) {
    std::vector<int> positions;
    positions.reserve(boxes.size());
    for (const ScoredBox &box: boxes)
        positions.push_back(box.position);
    return positions;
}
