"""Build a demo "camera" video from validation frames (for the RTSP simulator).

Each selected frame is shown for ``--hold`` seconds. Frames with signs come
first so the demo shows detections quickly.

Usage::

    python -m tools.make_demo_video --count 60 --out data/demo/demo.mp4
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path


def pick_frames(images_dir: Path, labels_dir: Path, count: int) -> list[Path]:
    """Return ``count`` frames, those containing signs first."""
    images = sorted(images_dir.glob("*.jpg"))

    def has_signs(image: Path) -> bool:
        label = labels_dir / f"{image.stem}.txt"
        return label.is_file() and label.stat().st_size > 0

    with_signs = [p for p in images if has_signs(p)]
    without = [p for p in images if not has_signs(p)]
    return (with_signs + without)[:count]


def main() -> None:
    """Write an H.264 MP4 with ffmpeg."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images-dir", type=Path, default=Path("data/val/images"))
    parser.add_argument("--labels-dir", type=Path, default=Path("data/val/labels"))
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--hold", type=float, default=1.0, help="seconds per frame")
    parser.add_argument("--out", type=Path, default=Path("data/demo/demo.mp4"))
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is required (brew install ffmpeg / apt install ffmpeg)")
    frames = pick_frames(args.images_dir, args.labels_dir, args.count)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for i, frame in enumerate(frames):
            (Path(tmp) / f"{i:05d}.jpg").symlink_to(frame.resolve())
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                str(1 / args.hold),
                "-i",
                f"{tmp}/%05d.jpg",
                "-vf",
                "scale=960:-2",
                "-r",
                "10",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "30",
                "-g",
                "10",
                str(args.out),
            ],
            check=True,
        )
    print(f"wrote {args.out} ({len(frames)} frames, {args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
