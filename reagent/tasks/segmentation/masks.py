"""Segmentation's labels and mask measurements.

The label is a mask PNG beside the image (label.png: 0 background, 255 the class, the image's own
size). The trainer reads it through ultralytics' semantic dataset, which drops an image whose mask
file is missing; so a rejected image is left out of the training set explicitly, never linked
without its label.

`mask_metrics` measures one mask per image: the share of the frame it covers (mask_frac), its
connected components (n_components), whether it reaches the frame border (edge_prox) and the mean
brightness inside it (fg_brightness). `write_mask_viz` draws a label back from its file; COLLECT
checks what it read against the record (a PNG round trip is exact, so any difference is a bug).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .annotator import mask_components

LABEL_NAME = "label.png"
MASK_FRAC_TOLERANCE = 0.0
EDGE_TOUCH_PX = 2        # foreground within this many px of the frame edge -> "touching"
EDGE_NEAR_FRAC = 0.02    # ... or within this fraction of min(W, H)


def write_mask_label(result: dict, path) -> bool:
    """Write an annotation's mask to `path` as the label PNG. False (nothing written) if the image
    was rejected."""
    if result.get("reject_reason") or not result.get("mask_png"):
        return False
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(result["mask_png"])
    return True


def read_mask_label(label_path, W: int, H: int) -> np.ndarray:
    """The label PNG -> a 0/1 uint8 array, checked to be the size of its image."""
    arr = np.array(Image.open(Path(label_path)))
    if arr.shape[:2] != (H, W):
        raise ValueError(f"[segment] label {label_path} is {arr.shape[:2][::-1]} but its image is "
                         f"{(W, H)}; a mask and its image must be the same size")
    return (arr > 0).astype(np.uint8)


def write_mask_viz(image_path, label_path, dest, quality: int = 85, alpha: float = 0.45) -> dict:
    """The full-resolution overlay drawn from the label FILE (a translucent fill and a contour).
    Returns what it measured on the mask it drew."""
    import cv2
    with Image.open(image_path) as src:
        im = src.convert("RGB")
    W, H = im.size
    mask = read_mask_label(label_path, W, H)
    rgb = np.array(im)
    fill = np.zeros_like(rgb)
    fill[mask > 0] = (30, 220, 140)
    out = np.where(mask[..., None] > 0,
                   (rgb * (1 - alpha) + fill * alpha).astype(np.uint8), rgb)
    out = np.ascontiguousarray(out, dtype=np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 255, 255), max(1, round(min(W, H) / 400)))
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out).save(dest, quality=int(quality))
    n_comp, comps = mask_components(mask)
    return {"mask_frac": round(float(mask.sum()) / float(mask.size), 6),
            "n_components": n_comp,
            "dominant_bbox": [int(v) for v in comps[0][1]] if comps else None}


def mask_roundtrip_delta(drawn: dict, recorded: dict) -> dict | None:
    """How far the mask read back from the label file is from the record's own numbers (None when
    the record has nothing to compare)."""
    if not recorded or recorded.get("mask_frac") is None:
        return None
    return {
        "mask_frac_delta": round(abs(float(drawn["mask_frac"]) - float(recorded["mask_frac"])), 6),
        "n_components_delta": abs(int(drawn["n_components"]) - int(recorded.get("n_components", 0))),
    }


def mask_metrics(image_path, mask) -> dict:
    """{mask_frac, n_components, edge_prox, fg_brightness, dominant_bbox, dominant_frac} of one
    binary mask over the whole frame (the image's own size). An empty mask (a negative image) has
    mask_frac 0 and no value for the axes that need foreground."""
    import cv2
    m = (np.asarray(mask) > 0).astype(np.uint8)
    with Image.open(image_path) as im:
        W, H = im.size
        if m.shape[:2] != (H, W):
            raise ValueError(f"[geometric] mask is {m.shape[:2][::-1]} but {Path(image_path).name} "
                             f"is {(W, H)}; they must be the same frame.")
        gray = np.asarray(im.convert("L"), dtype=np.float64)

    total = float(m.size)
    fg = int(m.sum())
    out = {"mask_frac": round(fg / total, 6) if total else 0.0}
    if fg == 0:
        out.update({"n_components": 0, "edge_prox": None, "fg_brightness": None,
                    "dominant_bbox": None, "dominant_frac": 0.0})
        return out

    n, _lab, stats, _c = cv2.connectedComponentsWithStats(m, connectivity=8)
    comps = sorted(
        ((int(stats[i, cv2.CC_STAT_AREA]),
          (int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
           int(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH]),
           int(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT])))
         for i in range(1, n)),
        key=lambda t: -t[0])
    dom_area, dom_bbox = comps[0]

    ys, xs = np.nonzero(m)
    near_px = max(EDGE_TOUCH_PX, EDGE_NEAR_FRAC * min(W, H))
    d_edge = min(int(xs.min()), int(ys.min()), W - 1 - int(xs.max()), H - 1 - int(ys.max()))
    out["edge_prox"] = "touching" if d_edge <= near_px else "interior"

    out["n_components"] = len(comps)
    out["fg_brightness"] = round(float(gray[m > 0].mean()), 2)
    out["dominant_bbox"] = [int(v) for v in dom_bbox]
    out["dominant_frac"] = round(dom_area / total, 6)
    return out


def make_contour_image(image_path, mask, out_path) -> Path:
    """The whole frame with every component of `mask` outlined in magenta (the image agent's
    second picture of a positive case). Reused if it exists."""
    import cv2
    out_path = Path(out_path)
    if out_path.exists():
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    m = np.ascontiguousarray((np.asarray(mask) > 0).astype(np.uint8))
    with Image.open(image_path) as im:
        rgb = np.ascontiguousarray(np.array(im.convert("RGB")), dtype=np.uint8)
    if m.shape[:2] != rgb.shape[:2]:
        raise ValueError(f"[outline] mask {m.shape[:2]} does not match image {rgb.shape[:2]} for "
                         f"{image_path}")
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(rgb, contours, -1, (255, 0, 255), max(2, round(min(rgb.shape[:2]) / 300)))
    Image.fromarray(rgb).save(out_path, quality=95)
    return out_path
