"""Detection's labels: YOLO `class cx cy w h` lines (label.txt), and the overlay COLLECT draws back
from each label file and checks against the recorded boxes."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

LABEL_NAME = "label.txt"
LABEL_TOLERANCE_PX = 1.0


def yolo_label_lines(boxes: list[dict], W: int, H: int) -> str:
    """Class-0 normalized `cx cy w h` lines for the kept boxes."""
    lines = []
    for b in boxes:
        x0, y0, x1, y1 = b["xyxy"]
        cx, cy = (x0 + x1) / 2 / W, (y0 + y1) / 2 / H
        w, h = (x1 - x0) / W, (y1 - y0) / H
        lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def read_label(label_path: Path, W: int, H: int) -> list:
    """YOLO `class cx cy w h` (normalized) -> absolute-pixel xyxy (the inverse of
    `yolo_label_lines`)."""
    out = []
    for line in Path(label_path).read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cx, cy, w, h = (float(v) for v in parts[1:5])
        cx, cy, w, h = cx * W, cy * H, w * W, h * H
        out.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    return out


def write_viz(image_path: Path, label_path: Path, dest: Path, quality: int = 85) -> list:
    """A full-resolution overlay drawn from the label FILE (so it shows exactly what training
    reads). Returns the boxes drawn, in pixels."""
    with Image.open(image_path) as src:
        im = src.convert("RGB")
    W, H = im.size
    boxes = read_label(label_path, W, H)
    d = ImageDraw.Draw(im)
    width = max(2, round(min(W, H) / 300))
    for b in boxes:
        d.rectangle(b, outline=(30, 220, 140), width=width)
    dest.parent.mkdir(parents=True, exist_ok=True)
    im.save(dest, quality=int(quality))
    return boxes


def label_mismatch(drawn: list, recorded: list) -> float | None:
    """The largest coordinate disagreement between the label file and the record, or None if the
    box counts differ."""
    if len(drawn) != len(recorded):
        return None
    worst = 0.0
    for a, b in zip(drawn, recorded):
        worst = max(worst, max(abs(float(x) - float(y)) for x, y in zip(a, b)))
    return worst
