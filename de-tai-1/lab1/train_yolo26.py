"""Fine-tune YOLO26-Nano on the traffic-sign dataset (Task 3).

Transfer learning: start from the COCO-pretrained ``yolo26n.pt`` and freeze
the first ``--freeze`` layers (the backbone, layers 0-9 by default) so the
small dataset only has to adapt the neck and the detection head.

Outputs:

* ``runs/train/``: Ultralytics run (``results.csv``, ``results.png``, PR/F1
  curves, confusion matrix, ``weights/best.pt``).
* ``models/best.pt``: copy of the best weights used by the inference service.
* ``models/metrics.json``: final validation metrics (mAP50, mAP50-95, ...).

Usage::

    python train_yolo26.py                       # defaults below
    python train_yolo26.py --epochs 80 --imgsz 960 --device mps
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
#: Minimum mAP50 on the validation split considered good enough to deploy.
TARGET_MAP50 = 0.70


def pick_device(requested: str) -> str:
    """Choose the training device.

    Args:
        requested: ``"auto"``, ``"cpu"``, ``"mps"``, ``"0"`` (CUDA GPU 0), ...

    Returns:
        The device string passed to Ultralytics.
    """
    if requested != "auto":
        return requested
    import torch

    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description="Fine-tune YOLO26-Nano")
    parser.add_argument("--weights", default="yolo26n.pt", help="pretrained checkpoint")
    parser.add_argument("--data", default=str(ROOT / "data" / "dataset.yaml"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=960, help="signs are small: keep >= 960")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--freeze", type=int, default=10, help="freeze the first N layers")
    parser.add_argument("--patience", type=int, default=20, help="early-stopping patience")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def summarize(metrics: Any, model: YOLO) -> dict[str, Any]:
    """Collect the validation metrics worth reporting.

    Args:
        metrics: ``DetMetrics`` returned by ``model.val()``.
        model: The trained model (for class names).

    Returns:
        A JSON-serialisable dictionary.
    """
    box = metrics.box
    names = model.names
    per_class = {
        names[int(c)]: round(float(ap), 4)
        for c, ap in zip(box.ap_class_index, box.ap50, strict=False)
    }
    return {
        "mAP50": round(float(box.map50), 4),
        "mAP50-95": round(float(box.map), 4),
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "mAP50_per_class": per_class,
        "target_mAP50": TARGET_MAP50,
        "meets_target": bool(box.map50 >= TARGET_MAP50),
    }


def main() -> None:
    """Train, validate, then export ``best.pt`` and the metrics to ``models/``."""
    args = parse_args()
    device = pick_device(args.device)
    model = YOLO(args.weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        freeze=args.freeze,
        patience=args.patience,
        device=device,
        workers=args.workers,
        seed=args.seed,
        project=str(ROOT / "runs"),
        name="train",
        exist_ok=True,
        plots=True,
        # Horizontal flips are kept: a mirrored "keep left" sign is a "keep right"
        # sign, and both belong to the same super-category.
        fliplr=0.5,
        close_mosaic=10,
    )

    best = Path(model.trainer.best)
    MODELS_DIR.mkdir(exist_ok=True)
    shutil.copy2(best, MODELS_DIR / "best.pt")

    trained = YOLO(MODELS_DIR / "best.pt")
    metrics = trained.val(
        data=args.data,
        imgsz=args.imgsz,
        device=device,
        project=str(ROOT / "runs"),
        name="val",
        exist_ok=True,
        plots=True,
    )
    summary = summarize(metrics, trained)
    summary.update({"epochs": args.epochs, "imgsz": args.imgsz, "freeze": args.freeze})
    (MODELS_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    status = "meets" if summary["meets_target"] else "is BELOW"
    print(f"mAP50 = {summary['mAP50']:.3f} {status} the target of {TARGET_MAP50}")


if __name__ == "__main__":
    main()
