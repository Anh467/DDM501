"""Build a smooth demo "camera" video from validation frames (for the RTSP simulator).

GTSDB only contains still photos, so the demo video animates them like a
documentary ("Ken Burns" effect): every photo slowly zooms and pans towards
its traffic signs, and consecutive photos cross-fade. The motion is gentle
(at most ``--zoom`` magnification), so the signs stay in view and the
detector sees a continuously changing image, as from a real camera.

Photos with signs come first so the demo shows detections quickly. They come
from the validation split, which the model never saw during training.

Usage::

    python -m tools.make_demo_video --count 50 --hold 2.5 --fps 20 --out data/demo/demo.mp4
    python -m tools.make_demo_video --static          # previous slideshow style
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

#: Output size: the frame size the ingestion service sends (960 px wide).
WIDTH, HEIGHT = 960, 564


def pick_frames(images_dir: Path, labels_dir: Path, count: int) -> list[Path]:
    """Return ``count`` frames, those containing signs first."""
    images = sorted(images_dir.glob("*.jpg"))

    def has_signs(image: Path) -> bool:
        label = labels_dir / f"{image.stem}.txt"
        return label.is_file() and label.stat().st_size > 0

    with_signs = [p for p in images if has_signs(p)]
    without = [p for p in images if not has_signs(p)]
    return (with_signs + without)[:count]


def sign_center(label: Path) -> tuple[float, float]:
    """Mean centre of the YOLO boxes in ``label`` (normalised), or the image centre."""
    if not label.is_file():
        return 0.5, 0.5
    rows = [line.split() for line in label.read_text().splitlines() if line.strip()]
    if not rows:
        return 0.5, 0.5
    xs = [float(r[1]) for r in rows]
    ys = [float(r[2]) for r in rows]
    return float(np.mean(xs)), float(np.mean(ys))


def ease(t: float) -> float:
    """Smooth start and stop (cosine ease-in-out) for t in [0, 1]."""
    return 0.5 - 0.5 * np.cos(np.pi * min(max(t, 0.0), 1.0))


def ken_burns(
    image: np.ndarray, focus: tuple[float, float], t: float, zoom: float, zoom_in: bool
) -> np.ndarray:
    """One frame of a slow zoom/pan from the full photo towards ``focus``.

    Args:
        image: Source photo (any size).
        focus: Normalised point to zoom towards (the traffic signs).
        t: Progress in [0, 1].
        zoom: Final magnification (e.g. 1.18).
        zoom_in: Zoom in (True) or out (False), alternated between photos.

    Returns:
        A ``WIDTH`` x ``HEIGHT`` frame.
    """
    h, w = image.shape[:2]
    p = ease(t if zoom_in else 1.0 - t)
    scale = 1.0 + (zoom - 1.0) * p
    cw, ch = w / scale, h / scale
    # centre moves from the image centre towards the focus point, staying inside the photo
    cx = w / 2 + (focus[0] * w - w / 2) * p
    cy = h / 2 + (focus[1] * h - h / 2) * p
    cx = min(max(cx, cw / 2), w - cw / 2)
    cy = min(max(cy, ch / 2), h - ch / 2)
    # sub-pixel accurate crop + resize in one affine warp (no jitter between frames)
    sx, sy = WIDTH / cw, HEIGHT / ch
    matrix = np.array([[sx, 0, -(cx - cw / 2) * sx], [0, sy, -(cy - ch / 2) * sy]], np.float32)
    return cv2.warpAffine(image, matrix, (WIDTH, HEIGHT), flags=cv2.INTER_AREA)


def render_frames(
    photos: list[Path], labels_dir: Path, hold: float, fade: float, fps: int, zoom: float
) -> Iterator[np.ndarray]:
    """Yield the animated frames.

    Every photo has its own motion timeline of ``hold + fade`` seconds. It is the
    main picture for ``hold`` seconds and fades in during the last ``fade``
    seconds of the previous photo, so the motion never jumps. The last photo
    fades into the first one, so the video loops seamlessly (the RTSP simulator
    and the virtual cameras play it in a loop).
    """
    per_photo = round(hold * fps)
    fade_frames = round(fade * fps)
    span = per_photo + fade_frames - 1
    images = [cv2.imread(str(p)) for p in photos]
    focuses = [sign_center(labels_dir / f"{p.stem}.txt") for p in photos]

    def frame_of(index: int, local: int) -> np.ndarray:
        index %= len(images)
        return ken_burns(images[index], focuses[index], local / span, zoom, index % 2 == 0)

    for g in range(len(images) * per_photo):
        i = g // per_photo
        local = g - i * per_photo + fade_frames  # this photo's own frame number
        frame = frame_of(i, local)
        incoming = local - per_photo  # next photo's frame number, >= 0 while fading in
        if fade_frames and incoming >= 0:
            k = ease((incoming + 1) / (fade_frames + 1))
            frame = cv2.addWeighted(frame, 1.0 - k, frame_of(i + 1, incoming), k, 0)
        yield frame


def encode(frames: Iterator[np.ndarray], out: Path, fps: int, crf: int) -> None:
    """Pipe raw BGR frames into ffmpeg (H.264, yuv420p, keyframe every second)."""
    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "slow", "-pix_fmt", "yuv420p", "-crf", str(crf),
        "-g", str(fps), "-movflags", "+faststart", str(out),
    ]  # fmt: skip
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        for frame in frames:
            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise SystemExit("ffmpeg failed")


def main() -> None:
    """Write the demo MP4."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images-dir", type=Path, default=Path("data/val/images"))
    parser.add_argument("--labels-dir", type=Path, default=Path("data/val/labels"))
    parser.add_argument("--count", type=int, default=50, help="number of photos")
    parser.add_argument("--hold", type=float, default=2.5, help="seconds per photo")
    parser.add_argument("--fade", type=float, default=0.5, help="cross-fade seconds")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--zoom", type=float, default=1.18, help="max zoom towards the signs")
    parser.add_argument("--crf", type=int, default=34, help="H.264 quality (lower = bigger)")
    parser.add_argument("--static", action="store_true", help="plain slideshow, no motion")
    parser.add_argument("--out", type=Path, default=Path("data/demo/demo.mp4"))
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is required (brew install ffmpeg / apt install ffmpeg)")
    photos = pick_frames(args.images_dir, args.labels_dir, args.count)
    if not photos:
        raise SystemExit(f"no images in {args.images_dir}: run python -m tools.prepare_gtsdb")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    zoom = 1.0 if args.static else args.zoom
    fade = 0.0 if args.static else args.fade
    encode(
        render_frames(photos, args.labels_dir, args.hold, fade, args.fps, zoom),
        args.out,
        args.fps,
        args.crf,
    )
    seconds = len(photos) * args.hold
    print(
        f"wrote {args.out}: {len(photos)} photos, {seconds:.0f} s at {args.fps} fps, "
        f"{args.out.stat().st_size / 1e6:.1f} MB"
    )


if __name__ == "__main__":
    main()
