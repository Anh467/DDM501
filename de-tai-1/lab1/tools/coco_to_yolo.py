r"""Convert a COCO detection annotation file into YOLO ``.txt`` labels.

COCO stores one JSON per split with absolute ``[x, y, width, height]`` boxes.
YOLO wants one ``.txt`` per image with one line per object::

    class_id x_center y_center width height     # all normalised to [0, 1]

Use it for any team-labelled data exported from Label Studio, CVAT or
Roboflow in COCO format::

    python -m tools.coco_to_yolo --coco data/annotations/instances_train.json \
        --labels-dir data/train/labels
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def coco_box_to_yolo(
    box: list[float], image_width: int, image_height: int
) -> tuple[float, float, float, float]:
    """Convert a COCO ``[x, y, w, h]`` pixel box to normalised YOLO values.

    Args:
        box: Top-left x, top-left y, width and height in pixels.
        image_width: Image width in pixels.
        image_height: Image height in pixels.

    Returns:
        ``(x_center, y_center, width, height)``, each clipped to ``[0, 1]``.
    """
    x, y, w, h = box
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(image_width), x + w), min(float(image_height), y + h)
    xc = (x1 + x2) / 2 / image_width
    yc = (y1 + y2) / 2 / image_height
    return xc, yc, (x2 - x1) / image_width, (y2 - y1) / image_height


def convert(coco: dict[str, Any], labels_dir: Path) -> dict[str, int]:
    """Write one YOLO label file per COCO image.

    Category ids are remapped to contiguous ``0..N-1`` in the order of the
    ``categories`` list, which must match ``names`` in ``data/dataset.yaml``.
    Images without annotations get an empty file (background images).

    Args:
        coco: Parsed COCO JSON.
        labels_dir: Output folder for the ``.txt`` files.

    Returns:
        Counters: ``images``, ``boxes`` and ``skipped`` (degenerate boxes).
    """
    labels_dir.mkdir(parents=True, exist_ok=True)
    class_index = {cat["id"]: i for i, cat in enumerate(coco["categories"])}
    by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in coco["annotations"]:
        by_image[ann["image_id"]].append(ann)

    stats = {"images": 0, "boxes": 0, "skipped": 0}
    for image in coco["images"]:
        lines: list[str] = []
        for ann in by_image.get(image["id"], []):
            xc, yc, w, h = coco_box_to_yolo(ann["bbox"], image["width"], image["height"])
            if w <= 0 or h <= 0:
                stats["skipped"] += 1
                continue
            lines.append(f"{class_index[ann['category_id']]} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
        label_file = labels_dir / f"{Path(image['file_name']).stem}.txt"
        label_file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        stats["images"] += 1
        stats["boxes"] += len(lines)
    return stats


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coco", type=Path, required=True, help="COCO JSON file")
    parser.add_argument("--labels-dir", type=Path, required=True, help="output folder")
    args = parser.parse_args()
    coco = json.loads(args.coco.read_text(encoding="utf-8"))
    print(convert(coco, args.labels_dir))


if __name__ == "__main__":
    main()
