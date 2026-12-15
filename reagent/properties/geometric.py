"""The geometric properties (no model): per image noise, sharpness, brightness, size and shape;
per box area, distance to the frame edge and brightness. Boxes are absolute-pixel xyxy.

Noise is Immerkaer's (1996) single-image estimator and sharpness the variance of the Laplacian,
both on a grayscale copy capped at 768 px.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.signal import convolve2d

EDGE_TOUCH_PX = 2        # box side within this many px of the frame edge -> "touching"
EDGE_NEAR_FRAC = 0.02    # within this fraction of min(W, H) -> "near"
LAPLACIAN_KERNEL = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
IMMERKAER_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)


def _laplacian_var(gray: np.ndarray) -> float:
    return float(convolve2d(gray, LAPLACIAN_KERNEL, mode="valid").var())


def _immerkaer_noise_sigma(gray: np.ndarray) -> float:
    H, W = gray.shape
    conv = convolve2d(gray, IMMERKAER_KERNEL, mode="valid")
    return float(np.sqrt(np.pi / 2) * np.abs(conv).sum() / (6 * (W - 2) * (H - 2)))


def analyze_one(path: str, max_side: int = 768) -> dict:
    """{laplacian_var, noise_sigma, mean_brightness} for one image."""
    im = Image.open(path).convert("L")
    if max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)
    gray = np.asarray(im, dtype=np.float64)
    return {
        "laplacian_var": round(_laplacian_var(gray), 2),
        "noise_sigma": round(_immerkaer_noise_sigma(gray), 3),
        "mean_brightness": round(float(gray.mean()), 2),
    }


def image_metrics(image_path: str | Path) -> dict:
    """{noise_sigma, mean_intensity, sharpness, megapixels, aspect_ratio, width, height}."""
    with Image.open(image_path) as im:
        W, H = im.size
    m = analyze_one(str(image_path))
    return {
        "noise_sigma": m["noise_sigma"],
        "mean_intensity": m["mean_brightness"],
        "sharpness": m["laplacian_var"],
        "megapixels": round(W * H / 1e6, 4),
        "aspect_ratio": round(W / H, 4) if H else None,
        "width": W, "height": H,
    }


def box_metrics(image_path: str | Path, box_xyxy) -> dict:
    """{area_frac, edge_prox, fg_brightness} for one absolute-pixel xyxy box."""
    with Image.open(image_path) as im:
        W, H = im.size
        x0, y0, x1, y1 = [float(v) for v in box_xyxy]
        x0, y0 = max(0.0, x0), max(0.0, y0)
        x1, y1 = min(float(W), x1), min(float(H), y1)
        area_frac = max(0.0, (x1 - x0) * (y1 - y0)) / max(1.0, W * H)
        near_px = max(EDGE_TOUCH_PX, EDGE_NEAR_FRAC * min(W, H))
        d_edge = min(x0, y0, W - x1, H - y1)
        edge_prox = ("touching" if d_edge <= EDGE_TOUCH_PX
                     else "near" if d_edge <= near_px else "interior")
        crop = im.convert("L").crop((int(x0), int(y0), max(int(x0) + 1, int(x1)),
                                     max(int(y0) + 1, int(y1))))
        fg = float(np.asarray(crop, dtype=np.float64).mean()) if crop.size[0] else None
    return {"area_frac": round(area_frac, 5), "edge_prox": edge_prox,
            "fg_brightness": round(fg, 2) if fg is not None else None}
