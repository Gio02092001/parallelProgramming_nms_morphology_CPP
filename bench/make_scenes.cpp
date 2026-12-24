#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "common/cli.hpp"
#include "nms/box_file.hpp"
#include "nms/scene.hpp"

/// Writes synthetic scenes for the NMS programs: the boxes to OUT_boxes.csv and the real objects
/// to OUT_objects.csv. The same options always give the same files.
/// @param argc number of arguments
/// @param argv options: --boxes in each image, --classes, --boxes-per-object, --images, --seed of
///        the first image (each other image adds 1) and --out, the beginning of the two paths
/// @return 0, or 1 if an option is wrong or a file cannot be written
int main(int argc, char** argv) {
    try {
        const Options options(argc, argv,
                              {{"boxes", "1000"},
                               {"classes", "80"},
                               {"boxes-per-object", "20"},
                               {"images", "1"},
                               {"seed", "1"},
                               {"out", "scene"}});
        SceneOptions scene_options;
        scene_options.boxes = options.integer("boxes");
        scene_options.classes = options.integer("classes");
        scene_options.boxes_per_object = options.integer("boxes-per-object");
        scene_options.seed = options.integer("seed");

        std::vector<std::vector<Box>> boxes;
        std::vector<std::vector<Box>> objects;
        for (int i = 0; i < options.integer("images"); i++) {
            const Scene scene = make_scene(scene_options);
            boxes.push_back(scene.boxes);
            objects.push_back(scene.objects);
            scene_options.seed++;
        }
        const std::string out = options.text("out");
        write_boxes(out + "_boxes.csv", boxes);
        write_boxes(out + "_objects.csv", objects);
        std::cout << boxes.size() << " images, " << boxes[0].size() << " boxes and "
                  << objects[0].size() << " objects in each: " << out << "_boxes.csv, " << out
                  << "_objects.csv\n";
    } catch (const std::exception &error) {
        std::cerr << "make_scenes: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
