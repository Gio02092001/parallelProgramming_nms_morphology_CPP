#!/usr/bin/env python3
"""Write the real inputs of NMS: boxes of detectors, before their final NMS, and real objects.

Usage: python scripts/make_real_boxes.py [--images N] [--folder data/raw]

It needs torch and torchvision, and the files downloaded by scripts/get_real_data.py. It writes
FOLDER/NAME_boxes.csv and FOLDER/NAME_objects.csv, the format of bench/make_scenes, for:
- coco_frcnn: boxes of Faster R-CNN on COCO, computed by the authors of the dataset;
- voc_frcnn: boxes of the Faster R-CNN of torchvision on Pascal VOC 2007;
- voc_yolo: boxes of YOLOv3-tiny on the same pictures of Pascal VOC 2007.
torchvision downloads the weights of its Faster R-CNN (168 MB) in FOLDER the first time.
"""
import argparse
import json
import pathlib
import pickle
import xml.etree.ElementTree
import zipfile

import numpy as np
import PIL.Image
import PIL.ImageOps
import torch
from torch import nn
from torchvision.models import detection
from torchvision.transforms.functional import to_tensor

# The two detectors discard the boxes with a lower score, as Soft-NMS does (src/nms/soft.hpp).
# In the COCO detections the lowest score is 0.01.
MIN_SCORE = 0.001

# Side of the pictures that YOLO reads, in pixels.
YOLO_SIDE = 416
# Width and height of the anchors of YOLOv3-tiny in pixels: three for each of its two outputs.
YOLO_ANCHORS = [[(81, 82), (135, 169), (344, 319)], [(10, 14), (23, 27), (37, 58)]]

# The classes of Pascal VOC and their names in torchvision, which has the 80 classes of COCO.
VOC_CLASSES = {
    "aeroplane": "airplane", "bicycle": "bicycle", "bird": "bird", "boat": "boat",
    "bottle": "bottle", "bus": "bus", "car": "car", "cat": "cat", "chair": "chair",
    "cow": "cow", "diningtable": "dining table", "dog": "dog", "horse": "horse",
    "motorbike": "motorcycle", "person": "person", "pottedplant": "potted plant",
    "sheep": "sheep", "sofa": "couch", "train": "train", "tvmonitor": "tv",
}


class ArrayUnpickler(pickle.Unpickler):
    """Reads a pickle file that has only numbers, lists and NumPy arrays.

    A pickle file can run any function when it is read. This class refuses all of them but the
    three that build an array.
    """

    ALLOWED = {
        ("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
        ("numpy", "ndarray"): np.ndarray,
        ("numpy", "dtype"): np.dtype,
    }

    def find_class(self, module, name):
        """Find a function or a type named in the file.

        Args:
            module (str): its module.
            name (str): its name.

        Returns:
            object: the function or the type.

        Raises:
            pickle.UnpicklingError: if it is not one of those allowed.
        """
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"{module}.{name} is not allowed")
        return self.ALLOWED[module, name]


def read_coco(folder, count):
    """Read the first images of the COCO detections and their real objects.

    Args:
        folder (pathlib.Path): folder of the downloaded files.
        count (int): number of images.

    Returns:
        tuple: two lists, boxes and objects, with an array for each image: one row per box,
            with x1, y1, x2, y2, score and label. The labels go from 0 to 79.

    Raises:
        OSError: if a file cannot be read.
        KeyError: if an image is not among those with known objects.
    """
    # detections[c][i] has the boxes of class c in image i. Class 0 is the background, always
    # empty, and categories[c] is the number of class c in the annotations.
    with open(folder / "coco_detections.pkl", "rb") as file:
        detections, images, categories = ArrayUnpickler(file, encoding="latin1").load()
    with zipfile.ZipFile(folder / "annotations_trainval2017.zip") as archive:
        annotations = json.loads(archive.read("annotations/instances_val2017.json"))

    objects = {image["id"]: [] for image in annotations["images"]}
    for item in annotations["annotations"]:
        # A crowd is an area with many objects, not an object. A box on it then counts as a false
        # detection.
        if not item["iscrowd"]:
            x, y, width, height = item["bbox"]
            label = categories.index(item["category_id"]) - 1
            objects[item["image_id"]].append([x, y, x + width, y + height, 1, label])

    boxes = []
    for i in range(count):
        parts = [np.insert(detections[c][i], 5, c - 1, axis=1)
                 for c in range(1, len(categories)) if len(detections[c][i]) > 0]
        boxes.append(np.concatenate(parts) if parts else [])
    return boxes, [objects[image] for image in images[:count]]


def read_voc_objects(path):
    """Read the real objects of a picture of Pascal VOC.

    Args:
        path (pathlib.Path): the .xml file.

    Returns:
        list: one row per object, with x1, y1, x2, y2, score (always 1) and label. The objects
            marked as difficult are left out. A box on one of them then counts as a false
            detection, while the VOC evaluation ignores that box.

    Raises:
        OSError: if the file cannot be read.
    """
    rows = []
    for item in xml.etree.ElementTree.parse(path).iter("object"):
        if item.findtext("difficult") != "1":
            x1, y1, x2, y2 = (float(item.findtext(f"bndbox/{side}"))
                              for side in ("xmin", "ymin", "xmax", "ymax"))
            label = list(VOC_CLASSES).index(item.findtext("name"))
            # In VOC the first pixel is 1, and the box includes the pixels x2 and y2.
            rows.append([x1 - 1, y1 - 1, x2, y2, 1, label])
    return rows


def to_rows(boxes, scores, numbers):
    """Keep the classes of Pascal VOC and the scores that are high enough.

    Args:
        boxes (torch.Tensor): N x 4, the corners of the boxes.
        scores (torch.Tensor): N x C, the score of each box for each class of the detector.
        numbers (list): for each class of Pascal VOC, its column in scores.

    Returns:
        np.ndarray: one row for each pair of box and class, with x1, y1, x2, y2, score, label.
    """
    scores = scores[:, numbers]
    box, label = torch.nonzero(scores >= MIN_SCORE, as_tuple=True)
    columns = (boxes[box], scores[box, label, None], label[:, None])
    return torch.cat(columns, dim=1).numpy()


def load_faster_rcnn():
    """Create the Faster R-CNN of torchvision, trained on COCO, without its final NMS.

    Returns:
        function: takes a PIL.Image.Image and returns its boxes, in the format of to_rows.

    Raises:
        OSError: if the weights cannot be downloaded.
    """
    weights = detection.FasterRCNN_ResNet50_FPN_Weights.COCO_V1
    # NMS removes a box if its IoU with a better one is larger than the threshold: never with 1.
    model = detection.fasterrcnn_resnet50_fpn(weights=weights, box_nms_thresh=1.0,
                                              box_score_thresh=MIN_SCORE,
                                              box_detections_per_img=1000000).eval()
    names = weights.meta["categories"]
    numbers = [names.index(name) for name in VOC_CLASSES.values()]

    def detect(picture):
        """Run the network on a picture.

        Args:
            picture (PIL.Image.Image): the picture.

        Returns:
            np.ndarray: its boxes, in the format of to_rows.
        """
        result = model([to_tensor(picture)])[0]
        # The model gives one class for each box, to_rows expects one column for each class.
        scores = result["scores"][:, None] * nn.functional.one_hot(result["labels"], len(names))
        return to_rows(result["boxes"], scores, numbers)

    return detect


def convolution(inputs, outputs, side=3):
    """Create a convolution of YOLO, with normalization and activation.

    Args:
        inputs (int): input channels.
        outputs (int): output channels.
        side (int): side of the kernel, 1 or 3.

    Returns:
        nn.Sequential: the three layers.
    """
    return nn.Sequential(nn.Conv2d(inputs, outputs, side, padding=side // 2, bias=False),
                         nn.BatchNorm2d(outputs), nn.LeakyReLU(0.1))


class TinyYolo(nn.Module):
    """The network of YOLOv3-tiny, as in the file cfg/yolov3-tiny.cfg of Darknet."""

    def __init__(self):
        """Create the layers, in the order of the file with the weights."""
        super().__init__()
        self.early = nn.Sequential(
            convolution(3, 16), nn.MaxPool2d(2), convolution(16, 32), nn.MaxPool2d(2),
            convolution(32, 64), nn.MaxPool2d(2), convolution(64, 128), nn.MaxPool2d(2),
            convolution(128, 256))
        # The padding is for a MaxPool2d that moves by 1 pixel: the size does not change.
        self.late = nn.Sequential(
            nn.MaxPool2d(2), convolution(256, 512), nn.ConstantPad2d((0, 1, 0, 1), -torch.inf),
            nn.MaxPool2d(2, stride=1), convolution(512, 1024), convolution(1024, 256, 1))
        self.large = nn.Sequential(convolution(256, 512), nn.Conv2d(512, 255, 1))
        self.up = nn.Sequential(convolution(256, 128, 1), nn.Upsample(scale_factor=2))
        self.small = nn.Sequential(convolution(384, 256), nn.Conv2d(256, 255, 1))

    def forward(self, picture):
        """Run the network.

        Args:
            picture (torch.Tensor): 1 x 3 x YOLO_SIDE x YOLO_SIDE, with values from 0 to 1.

        Returns:
            list: two tensors, 1 x 255 x S x S, for large and for small objects: in each of the
                S x S cells, 85 numbers for each of 3 anchors.
        """
        early = self.early(picture)
        late = self.late(early)
        return [self.large(late), self.small(torch.cat((self.up(late), early), dim=1))]

    def load(self, path):
        """Read the weights from a file of Darknet: 20 bytes, then only float numbers.

        Args:
            path (pathlib.Path): the file.

        Raises:
            OSError: if the file cannot be read.
            RuntimeError: if the file is for another network.
        """
        layers = [layer for layer in self.modules()
                  if isinstance(layer, (nn.Conv2d, nn.BatchNorm2d))]
        tensors = []
        for i, layer in enumerate(layers):
            if isinstance(layer, nn.Conv2d):
                # The numbers of the normalization come before those of its convolution.
                if layer.bias is None:
                    norm = layers[i + 1]
                    tensors += [norm.bias, norm.weight, norm.running_mean, norm.running_var]
                else:
                    tensors.append(layer.bias)
                tensors.append(layer.weight)
        numbers = torch.from_numpy(np.fromfile(path, np.float32, offset=20))
        # split fails if the file has more or fewer numbers than the network.
        for tensor, part in zip(tensors, numbers.split([t.numel() for t in tensors])):
            tensor.data.copy_(part.view_as(tensor))


def decode_yolo(output, anchors):
    """Compute the boxes and the scores from an output of YOLO.

    Args:
        output (torch.Tensor): 1 x 255 x S x S, from TinyYolo.
        anchors (list): width and height of the 3 anchors of this output.

    Returns:
        tuple: two tensors: the corners of the boxes in the picture that the network reads, in
            pixels (N x 4), and their scores (N x 80), with N = 3 * S * S.
    """
    cells = output.shape[-1]
    output = output.view(3, 85, cells, cells).permute(0, 2, 3, 1)  # anchor, row, column, number
    row, column = torch.meshgrid(torch.arange(cells), torch.arange(cells), indexing="ij")
    centre = (output[..., 0:2].sigmoid() + torch.stack((column, row), dim=-1)) * YOLO_SIDE / cells
    half = output[..., 2:4].exp() * torch.tensor(anchors).view(3, 1, 1, 2) / 2
    # Number 4 is the probability that there is an object, the last 80 those of its class.
    scores = output[..., 4:5].sigmoid() * output[..., 5:].sigmoid()
    corners = torch.cat((centre - half, centre + half), dim=-1)
    return corners.flatten(0, 2), scores.flatten(0, 2)


def load_yolo(folder):
    """Create YOLOv3-tiny, trained on COCO. NMS is not part of the network.

    Args:
        folder (pathlib.Path): folder of the downloaded files.

    Returns:
        function: takes a PIL.Image.Image and returns its boxes, in the format of to_rows.

    Raises:
        OSError: if the weights cannot be read.
        RuntimeError: if the weights are for another network.
    """
    model = TinyYolo().eval()
    model.load(folder / "yolov3-tiny.weights")
    # The same 80 classes as in torchvision, in the same order, without the unused numbers.
    names = [name for name in detection.FasterRCNN_ResNet50_FPN_Weights.COCO_V1.meta["categories"]
             if name not in ("__background__", "N/A")]
    numbers = [names.index(name) for name in VOC_CLASSES.values()]

    def detect(picture):
        """Run the network on a picture.

        Args:
            picture (PIL.Image.Image): the picture.

        Returns:
            np.ndarray: its boxes, in the format of to_rows.
        """
        # The picture becomes a square: its longest side fills it and the rest is gray.
        square = PIL.ImageOps.pad(picture, (YOLO_SIDE, YOLO_SIDE), color=(128, 128, 128))
        outputs = model(to_tensor(square)[None])
        parts = [decode_yolo(output, anchors) for output, anchors in zip(outputs, YOLO_ANCHORS)]
        boxes = torch.cat([part[0] for part in parts])
        scores = torch.cat([part[1] for part in parts])
        # Back to the pixels of the picture.
        scale = YOLO_SIDE / max(picture.size)
        border = (YOLO_SIDE - scale * torch.tensor(picture.size * 2)) / 2
        return to_rows((boxes - border) / scale, scores, numbers)

    return detect


def write_boxes(path, images):
    """Write boxes in the format that src/nms/box_file.hpp reads.

    Args:
        path (pathlib.Path): the CSV file.
        images (list): for each image, its rows with x1, y1, x2, y2, score and label.

    Raises:
        OSError: if the file cannot be written.
    """
    with open(path, "w", encoding="utf-8") as file:
        file.write("image,x1,y1,x2,y2,score,label\n")
        for i, rows in enumerate(images):
            for *numbers, label in rows:
                # 9 digits are enough to read back the same float.
                text = ",".join(f"{number:.9g}" for number in numbers)
                file.write(f"{i},{text},{int(label)}\n")
    print(f"{path}: {len(images)} images, {sum(map(len, images))} rows")


def main():
    """Read the command line and write the three datasets.

    Raises:
        OSError: if a file cannot be read, written or downloaded.
        SystemExit: if an option is wrong or there are too few pictures.
    """
    parser = argparse.ArgumentParser(description="Write the real inputs of NMS.")
    parser.add_argument("--images", type=int, default=100, help="images of each dataset")
    parser.add_argument("--folder", type=pathlib.Path, default=pathlib.Path("data/raw"))
    options = parser.parse_args()
    folder = options.folder

    boxes, objects = read_coco(folder, options.images)
    write_boxes(folder / "coco_frcnn_boxes.csv", boxes)
    write_boxes(folder / "coco_frcnn_objects.csv", objects)

    paths = sorted((folder / "voc2007").glob("*.jpg"))[:options.images]
    if len(paths) < options.images:
        raise SystemExit(f"only {len(paths)} pictures: run scripts/get_real_data.py")
    pictures = [PIL.Image.open(path).convert("RGB") for path in paths]
    objects = [read_voc_objects(path.with_suffix(".xml")) for path in paths]
    torch.hub.set_dir(folder)  # where torchvision downloads the weights
    for name, detect in (("voc_frcnn", load_faster_rcnn()), ("voc_yolo", load_yolo(folder))):
        with torch.inference_mode():
            boxes = [detect(picture) for picture in pictures]
        write_boxes(folder / f"{name}_boxes.csv", boxes)
        write_boxes(folder / f"{name}_objects.csv", objects)


if __name__ == "__main__":
    main()
