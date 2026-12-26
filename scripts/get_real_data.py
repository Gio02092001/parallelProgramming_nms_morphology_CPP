#!/usr/bin/env python3
"""Download the public data for the real inputs of NMS (experiments X14, X27, X28).

Usage: python3 scripts/get_real_data.py [--images N] [--folder data/raw]

It downloads about 370 MB with 100 images. A file that is already in the folder is not
downloaded again. scripts/make_real_boxes.py turns these files into boxes:
- coco_detections.pkl: boxes of Faster R-CNN on 5000 COCO images, saved before NMS by the
  authors of "Learning non-maximum suppression" (Hosang et al., CVPR 2017);
- annotations_trainval2017.zip: the real objects of the COCO images;
- voc2007/: the first N test pictures of Pascal VOC 2007, with their real objects;
- yolov3-tiny.weights: a YOLOv3-tiny network trained on COCO.
"""
import argparse
import pathlib
import tarfile
import urllib.request

COCO_DETECTIONS = "https://datasets.d2.mpi-inf.mpg.de/hosang17cvpr/coco_2014_FRCN.tar.gz"
COCO_OBJECTS = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
VOC_TEST = "http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar"
YOLO_WEIGHTS = "https://github.com/ultralytics/yolov3/releases/download/v8/yolov3-tiny.weights"


def download(url, path):
    """Download a file, unless it is already there.

    Args:
        url (str): address of the file.
        path (pathlib.Path): where to write it.

    Raises:
        OSError: if the download fails or stops before the end.
    """
    if path.exists():
        return
    print("downloading", path.name)
    # With another name until it is complete, a broken download is not taken for a good one.
    partial = path.with_name(path.name + ".part")
    urllib.request.urlretrieve(url, partial)
    partial.rename(path)


def download_coco_detections(path):
    """Download the detections of the 5000 COCO images, the first file of a larger archive.

    The archive is read while it arrives, so only its first 40 MB of 873 are downloaded.

    Args:
        path (pathlib.Path): where to write the detections.

    Raises:
        OSError: if the download fails.
        SystemExit: if the archive starts with another file.
    """
    if path.exists():
        return
    print("downloading", path.name)
    with urllib.request.urlopen(COCO_DETECTIONS) as response:
        with tarfile.open(fileobj=response, mode="r|gz") as archive:
            member = archive.next()
            if member.name != "coco_2014_minival_FRCN_train.pkl":
                raise SystemExit(f"unexpected file in the archive: {member.name}")
            path.write_bytes(archive.extractfile(member).read())


def download_voc(folder, count):
    """Download the first test pictures of Pascal VOC 2007 and their annotations.

    The archive has all the annotations, then the pictures. It is read while it arrives and
    the download stops at the last picture needed: about 25 MB of 451 for 100 pictures.

    Args:
        folder (pathlib.Path): where to write a .jpg and a .xml file for each picture.
        count (int): number of pictures.

    Raises:
        OSError: if the download fails.
        KeyError: if a picture has no annotation before it in the archive.
    """
    if len(list(folder.glob("*.jpg"))) >= count:
        return
    print("downloading", count, "pictures of Pascal VOC")
    folder.mkdir(exist_ok=True)
    annotations = {}
    pictures = 0
    with urllib.request.urlopen(VOC_TEST) as response:
        with tarfile.open(fileobj=response, mode="r|") as archive:
            for member in archive:
                name = pathlib.PurePosixPath(member.name)
                if name.suffix == ".xml":
                    annotations[name.stem] = archive.extractfile(member).read()
                elif name.suffix == ".jpg":
                    (folder / f"{name.stem}.xml").write_bytes(annotations[name.stem])
                    (folder / f"{name.stem}.jpg").write_bytes(archive.extractfile(member).read())
                    pictures += 1
                    if pictures == count:
                        break


def main():
    """Read the command line and download the files that are missing.

    Raises:
        OSError: if a download fails.
        SystemExit: if an option is wrong or an archive has other files.
    """
    parser = argparse.ArgumentParser(description="Download the public data for NMS.")
    parser.add_argument("--images", type=int, default=100, help="pictures of Pascal VOC")
    parser.add_argument("--folder", type=pathlib.Path, default=pathlib.Path("data/raw"))
    options = parser.parse_args()

    options.folder.mkdir(parents=True, exist_ok=True)
    download_coco_detections(options.folder / "coco_detections.pkl")
    download(COCO_OBJECTS, options.folder / "annotations_trainval2017.zip")
    download_voc(options.folder / "voc2007", options.images)
    download(YOLO_WEIGHTS, options.folder / "yolov3-tiny.weights")


if __name__ == "__main__":
    main()
