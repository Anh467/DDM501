r"""Build the traffic-sign dataset from GTSDB (German Traffic Sign Detection Benchmark).

Steps (same workflow as for hand-labelled data):

1. Read ``FullIJCNN2013/gt.txt`` (``file;x1;y1;x2;y2;class_id``, 43 sign types).
2. Group the 43 types into the 4 standard GTSDB super-categories.
3. Convert the ``.ppm`` frames to JPEG in ``data/{train,val}/images``.
4. Write COCO annotations to ``data/annotations/instances_{train,val}.json``.
5. Convert COCO to YOLO labels in ``data/{train,val}/labels`` (``tools.coco_to_yolo``).

Split: the official GTSDB split, images 00000-00599 for training and
00600-00899 for validation. Frames without signs are kept as background images.

Usage::

    curl -L -o datasets_raw/FullIJCNN2013.zip \
        https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/FullIJCNN2013.zip
    python -m tools.prepare_gtsdb --zip datasets_raw/FullIJCNN2013.zip
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from tools.coco_to_yolo import convert

#: Super-categories used as YOLO classes (order = class id).
CATEGORIES: list[str] = ["prohibitory", "danger", "mandatory", "other"]

#: GTSDB sign type (0-42) -> index in ``CATEGORIES``.
GTSDB_TO_CATEGORY: dict[int, int] = {
    **{c: 0 for c in (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 15, 16)},  # speed limits, no overtaking...
    **{c: 1 for c in (11, *range(18, 32))},  # triangular warning signs
    **{c: 2 for c in range(33, 41)},  # blue round "must" signs
    **{c: 3 for c in (6, 12, 13, 14, 17, 32, 41, 42)},  # priority road, stop, yield, end-of...
}

TRAIN_LAST_INDEX = 599
JPEG_QUALITY = 95


def parse_ground_truth(text: str) -> dict[str, list[tuple[int, int, int, int, int]]]:
    """Parse ``gt.txt`` into ``{file_name: [(x1, y1, x2, y2, sign_type), ...]}``."""
    boxes: dict[str, list[tuple[int, int, int, int, int]]] = defaultdict(list)
    for line in text.splitlines():
        if not line.strip():
            continue
        name, x1, y1, x2, y2, cls = line.strip().split(";")
        boxes[name].append((int(x1), int(y1), int(x2), int(y2), int(cls)))
    return boxes


def build(zip_path: Path, data_dir: Path) -> dict[str, Any]:
    """Extract, convert and label the dataset.

    Args:
        zip_path: Path to ``FullIJCNN2013.zip``.
        data_dir: Project ``data`` folder.

    Returns:
        Statistics per split (images, boxes, boxes per class).
    """
    with zipfile.ZipFile(zip_path) as archive:
        gt_name = next(n for n in archive.namelist() if n.endswith("gt.txt"))
        root = gt_name[: -len("gt.txt")]
        ground_truth = parse_ground_truth(archive.read(gt_name).decode("utf-8"))
        frames = sorted(
            n
            for n in archive.namelist()
            if n.startswith(root) and n.count("/") == root.count("/") and n.endswith(".ppm")
        )

        coco: dict[str, dict[str, Any]] = {
            split: {
                "info": {"description": f"GTSDB {split} split, 4 super-categories"},
                "categories": [{"id": i + 1, "name": n} for i, n in enumerate(CATEGORIES)],
                "images": [],
                "annotations": [],
            }
            for split in ("train", "val")
        }
        ann_id = 1
        for image_id, member in enumerate(frames, start=1):
            name = Path(member).name
            split = "train" if int(Path(name).stem) <= TRAIN_LAST_INDEX else "val"
            raw = np.frombuffer(archive.read(member), dtype=np.uint8)
            image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            height, width = image.shape[:2]
            out_name = f"gtsdb_{Path(name).stem}.jpg"
            out_dir = data_dir / split / "images"
            out_dir.mkdir(parents=True, exist_ok=True)
            ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                raise RuntimeError(f"JPEG encoding failed for {name}")
            (out_dir / out_name).write_bytes(io.BytesIO(encoded.tobytes()).getvalue())

            coco[split]["images"].append(
                {"id": image_id, "file_name": out_name, "width": width, "height": height}
            )
            for x1, y1, x2, y2, sign_type in ground_truth.get(name, []):
                coco[split]["annotations"].append(
                    {
                        "id": ann_id,
                        "image_id": image_id,
                        "category_id": GTSDB_TO_CATEGORY[sign_type] + 1,
                        "bbox": [x1, y1, x2 - x1 + 1, y2 - y1 + 1],
                        "area": (x2 - x1 + 1) * (y2 - y1 + 1),
                        "iscrowd": 0,
                        "gtsdb_type": sign_type,
                    }
                )
                ann_id += 1

    stats: dict[str, Any] = {}
    ann_dir = data_dir / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    for split, data in coco.items():
        (ann_dir / f"instances_{split}.json").write_text(json.dumps(data), encoding="utf-8")
        result = convert(data, data_dir / split / "labels")
        per_class = Counter(CATEGORIES[a["category_id"] - 1] for a in data["annotations"])
        stats[split] = {**result, "per_class": dict(per_class)}
    return stats


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Prepare the GTSDB traffic-sign dataset")
    parser.add_argument("--zip", type=Path, default=Path("datasets_raw/FullIJCNN2013.zip"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    print(json.dumps(build(args.zip, args.data_dir), indent=2))


if __name__ == "__main__":
    main()
