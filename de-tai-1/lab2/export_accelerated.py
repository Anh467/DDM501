"""Compile ``models/best.pt`` to accelerated runtimes (Task 2).

Targets and precisions:

=============  ==============================  ===========================================
``--format``   Output                          Runtime / hardware
=============  ==============================  ===========================================
``onnx``       ``models/best_<prec>.onnx``     ONNX Runtime (CPU, CUDA, CoreML EPs)
``openvino``   ``models/best_<prec>_openvino_  OpenVINO (Intel/ARM CPU, Intel iGPU/NPU)
               model/``
``engine``     ``models/best_<prec>.engine``   TensorRT (NVIDIA GPU only, needs CUDA)
=============  ==============================  ===========================================

``<prec>`` is ``fp32``, ``fp16`` (half precision: weights stored in 16 bits) or
``int8`` (post-training quantization calibrated on *training* images, so the
validation set stays unseen).

All models use a dynamic batch axis (up to ``--max-batch``) and the training
input size, so the batched server can send any batch size from 1 to N.

Every run appends to ``models/export_log.json`` (size, export time and,
with ``--validate``, mAP on the Lab 1 validation set) and rewrites
``reports/export_report.md``.

Examples::

    python export_accelerated.py --format onnx openvino --precision fp32 fp16 --validate
    python export_accelerated.py --format openvino --precision int8 --validate
    python export_accelerated.py --format engine --precision fp16      # NVIDIA GPU
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
LOG_FILE = MODELS_DIR / "export_log.json"
DEFAULT_DATA = ROOT.parent / "lab1" / "data" / "dataset.yaml"


def output_path(fmt: str, precision: str, models_dir: Path = MODELS_DIR) -> Path:
    """Return the final file/folder name of an export.

    Args:
        fmt: ``onnx``, ``openvino`` or ``engine``.
        precision: ``fp32``, ``fp16`` or ``int8``.
        models_dir: Folder holding the models.

    Returns:
        The destination path.
    """
    if fmt == "openvino":
        return models_dir / f"best_{precision}_openvino_model"
    return models_dir / f"best_{precision}.{fmt}"


def size_mb(path: Path) -> float:
    """Size of a file or of all files in a folder, in megabytes."""
    if path.is_dir():
        total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    else:
        total = path.stat().st_size
    return round(total / 1e6, 2)


def weights_size_mb(path: Path) -> float:
    """Size of the weight payload only (the ``.bin`` of an OpenVINO folder)."""
    if path.is_dir():
        return round(sum(p.stat().st_size for p in path.glob("*.bin")) / 1e6, 2)
    return size_mb(path)


def export_one(
    weights: Path,
    fmt: str,
    precision: str,
    imgsz: int,
    max_batch: int,
    data: Path,
    device: str,
) -> dict[str, Any]:
    """Export one (format, precision) pair and move it into ``models/``.

    Args:
        weights: Source ``best.pt``.
        fmt: Target format.
        precision: Target precision.
        imgsz: Square input size used in training.
        max_batch: Largest batch the dynamic axis must support.
        data: Dataset YAML (INT8 calibration and validation).
        device: Export device (``cpu`` or a CUDA index for TensorRT).

    Returns:
        A log entry with the path, sizes and export time.
    """
    from ultralytics import YOLO

    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "best.pt"
        shutil.copy2(weights, source)
        started = time.perf_counter()
        exported = YOLO(str(source)).export(
            format=fmt,
            imgsz=imgsz,
            dynamic=True,
            batch=max_batch,
            half=precision == "fp16",
            int8=precision == "int8",
            data=str(data) if precision == "int8" else None,
            split="train",  # INT8 calibration on training images only
            fraction=0.25,  # 150 calibration images
            simplify=True,
            device=device,
        )
        seconds = time.perf_counter() - started
        destination = output_path(fmt, precision)
        if destination.exists():
            shutil.rmtree(destination) if destination.is_dir() else destination.unlink()
        shutil.move(str(exported), destination)

    return {
        "format": fmt,
        "precision": precision,
        "path": str(destination.relative_to(ROOT)),
        "size_mb": size_mb(destination),
        "weights_mb": weights_size_mb(destination),
        "export_seconds": round(seconds, 1),
        "imgsz": imgsz,
        "max_batch": max_batch,
        "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def validate(path: Path, data: Path, imgsz: int) -> dict[str, float]:
    """Run Ultralytics validation of an exported model on the validation split.

    Args:
        path: Exported model (file or OpenVINO folder) or ``best.pt``.
        data: Dataset YAML.
        imgsz: Input size.

    Returns:
        ``mAP50`` and ``mAP50-95``.
    """
    from ultralytics import YOLO

    metrics = YOLO(str(path), task="detect").val(
        data=str(data), imgsz=imgsz, batch=8, device="cpu", plots=False, verbose=False
    )
    return {
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50-95": round(float(metrics.box.map), 4),
    }


def load_log() -> list[dict[str, Any]]:
    """Read the existing export log (one entry per format/precision)."""
    if LOG_FILE.is_file():
        return json.loads(LOG_FILE.read_text(encoding="utf-8"))
    return []


def save_log(entries: list[dict[str, Any]]) -> None:
    """Write the JSON log and the Markdown report, keeping one row per model."""
    unique = {(e["format"], e["precision"]): e for e in entries}
    order = {"pytorch": 0, "onnx": 1, "openvino": 2, "engine": 3}
    prec = {"fp32": 0, "fp16": 1, "int8": 2}
    rows = sorted(unique.values(), key=lambda e: (order[e["format"]], prec[e["precision"]]))
    LOG_FILE.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    base = next((r for r in rows if r["format"] == "pytorch"), None)
    lines = [
        "# Export report",
        "",
        "| Format | Precision | Size (MB) | Weights (MB) | vs FP32 same format | "
        "mAP50 | mAP50-95 | Export (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        fp32 = unique.get((row["format"], "fp32"))
        ratio = f"{row['weights_mb'] / fp32['weights_mb']:.2f}x" if fp32 else "–"
        lines.append(
            f"| {row['format']} | {row['precision']} | {row['size_mb']} | {row['weights_mb']} | "
            f"{ratio} | {row.get('mAP50', '–')} | {row.get('mAP50-95', '–')} | "
            f"{row.get('export_seconds', '–')} |"
        )
    if base:
        lines += ["", f"PyTorch `best.pt` reference: {base['size_mb']} MB."]
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "export_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description="Export YOLO26 to accelerated runtimes")
    parser.add_argument("--weights", type=Path, default=MODELS_DIR / "best.pt")
    parser.add_argument(
        "--format", nargs="+", choices=["onnx", "openvino", "engine"], default=["onnx", "openvino"]
    )
    parser.add_argument(
        "--precision", nargs="+", choices=["fp32", "fp16", "int8"], default=["fp32", "fp16"]
    )
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--max-batch", type=int, default=16)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--device", default="cpu", help="'0' for TensorRT on CUDA GPU 0")
    parser.add_argument("--validate", action="store_true", help="measure mAP on the val split")
    return parser.parse_args()


def main() -> None:
    """Export every requested (format, precision) pair."""
    args = parse_args()
    if "engine" in args.format and args.device == "cpu":
        raise SystemExit("TensorRT needs an NVIDIA GPU: pass --device 0 on a CUDA machine")
    entries = load_log()

    if args.validate and not any(e["format"] == "pytorch" for e in entries):
        entry = {
            "format": "pytorch",
            "precision": "fp32",
            "path": str(args.weights.relative_to(ROOT)),
            "size_mb": size_mb(args.weights),
            "weights_mb": size_mb(args.weights),
        }
        entry.update(validate(args.weights, args.data, args.imgsz))
        entries.append(entry)

    for fmt in args.format:
        for precision in args.precision:
            print(f"==> exporting {fmt} {precision}")
            entry = export_one(
                args.weights,
                fmt,
                precision,
                args.imgsz,
                args.max_batch,
                args.data,
                args.device,
            )
            if args.validate:
                entry.update(validate(ROOT / entry["path"], args.data, args.imgsz))
            print(json.dumps(entry))
            entries.append(entry)
            save_log(entries)
    save_log(entries)
    print((REPORTS_DIR / "export_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
