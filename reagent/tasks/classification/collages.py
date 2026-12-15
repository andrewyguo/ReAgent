"""ImageFeedback's pictures for classification: confusion-pair collages.

For each of the iteration's most frequent ordered confusions (true class A predicted as B), three
collages of SIZE x SIZE pixels, which the image agent opens with Read:

    confused.jpg    the val images of A the model called B, most confidently wrong first; a pair
                    with fewer than PAD_MIN such images is padded with the reverse direction
                    (true B, predicted A), and caption.txt says so
    reference.jpg   real val images of the two classes (A in the top half, B in the bottom), a
                    seeded draw that leaves out the confused images
    synthetic.jpg   the iteration's training pool for the two classes, the same layout, a seeded
                    draw

Tiles keep their aspect ratio, on a dark background, row-major in the order given. Verbatim from
the paper's classification harness, so the same run draws the same tiles.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

from PIL import Image

BG = (24, 24, 24)
SIZE = 960
PAD_MIN = 4           # fewer direct cases than this: pad with the reverse direction


def top_pairs(confusions: list, n_pairs: int) -> list[tuple[str, str, int]]:
    """The `n_pairs` most frequent ordered pairs of eval.json's [[true, pred, count], ...], by
    count, then by names (zero counts dropped)."""
    pairs = [(str(t), str(p), int(n)) for t, p, n in (confusions or []) if int(n) > 0]
    pairs.sort(key=lambda r: (-r[2], r[0], r[1]))
    return pairs[:n_pairs]


def confused_files(matched: dict, true_cls: str, pred_cls: str) -> list[str]:
    """The val images of `true_cls` predicted as `pred_cls`, the lowest probability of the true
    class first (file name breaks ties)."""
    rows = [(float(m.get("p_true") or 0.0), f) for f, m in matched.items()
            if m.get("true") == true_cls and m.get("pred") == pred_cls
            and not m.get("correct")]
    return [f for _, f in sorted(rows)]


def pair_dir_name(a: str, b: str) -> str:
    return f"pair_{a.replace(' ', '_')}__{b.replace(' ', '_')}"


def sample_reference(labels: dict, classes: list, cls_name: str, exclude: set,
                     k: int, seed_key: str) -> list[str]:
    """A seeded draw of up to `k` val images of `cls_name` ({file: class index}), leaving out
    `exclude`."""
    idx = classes.index(cls_name)
    files = sorted(f for f, y in labels.items() if int(y) == idx and f not in exclude)
    rng = random.Random(seed_key)
    rng.shuffle(files)
    return files[:k]


def sample_synthetic(train_imagefolder: Path, cls_name: str, k: int, seed_key: str) -> list:
    """A seeded draw of up to `k` images of `cls_name` from the iteration's training ImageFolder
    (absolute paths; empty when the class has none)."""
    d = Path(train_imagefolder) / cls_name.replace(" ", "_").replace("/", "_")
    files = sorted(d.glob("*")) if d.is_dir() else []
    rng = random.Random(seed_key)
    rng.shuffle(files)
    return files[:k]


def _open(path: Path) -> Image.Image:
    img = Image.open(path)
    return img.convert("RGB")


def _paste_grid(canvas: Image.Image, imgs: list[Image.Image],
                x0: int, y0: int, w: int, h: int, cols: int, rows: int) -> None:
    """Row-major aspect-preserved tiles into the (x0, y0, w, h) region of `canvas`."""
    cw, ch = w // cols, h // rows
    pad = 3
    for i, img in enumerate(imgs[:cols * rows]):
        r, c = divmod(i, cols)
        tw, th = cw - 2 * pad, ch - 2 * pad
        t = img.copy()
        t.thumbnail((tw, th), Image.LANCZOS)
        px = x0 + c * cw + pad + (tw - t.width) // 2
        py = y0 + r * ch + pad + (th - t.height) // 2
        canvas.paste(t, (px, py))


def build_collage(paths: list[Path], out_path: Path, size: int = SIZE,
                  max_tiles: int = 36) -> int:
    """Up to `max_tiles` tiles on a square canvas; returns the number drawn. An image that cannot
    be opened raises."""
    paths = list(paths)[:max_tiles]
    if not paths:
        raise ValueError("build_collage: no images to tile")
    imgs = [_open(Path(p)) for p in paths]
    cols = math.ceil(math.sqrt(len(imgs)))
    rows = math.ceil(len(imgs) / cols)
    canvas = Image.new("RGB", (size, size), BG)
    _paste_grid(canvas, imgs, 0, 0, size, size, cols, rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)
    return len(imgs)


def build_reference_collage(paths_a: list[Path], paths_b: list[Path], out_path: Path,
                            size: int = SIZE, per_half: int = 18) -> tuple[int, int]:
    """A's tiles in the top half, B's in the bottom, up to `per_half` each; returns (n_a, n_b)."""
    paths_a, paths_b = list(paths_a)[:per_half], list(paths_b)[:per_half]
    if not paths_a or not paths_b:
        raise ValueError("build_reference_collage: both classes need at least one image")
    imgs_a = [_open(Path(p)) for p in paths_a]
    imgs_b = [_open(Path(p)) for p in paths_b]
    # each half is 2:1, so about twice as many columns as rows (18 tiles: 6 x 3)
    cols = max(1, math.ceil(math.sqrt(2 * per_half)))
    rows = math.ceil(per_half / cols)
    half = size // 2
    canvas = Image.new("RGB", (size, size), BG)
    _paste_grid(canvas, imgs_a, 0, 0, size, half, cols, rows)
    _paste_grid(canvas, imgs_b, 0, half, size, half, cols, rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)
    return len(imgs_a), len(imgs_b)


def caption_text(a: str, b: str, count: int, n_direct: int, n_padded: int,
                 n_ref_a: int, n_ref_b: int) -> str:
    """caption.txt beside the collages: the pair, the counts, and the tile order."""
    lines = [
        f"Confusion pair: true={a} predicted={b} — {count} val image(s) confused this "
        f"direction this iteration.",
        "",
        f"confused.jpg — the val images whose TRUE class is {a} but which the classifier "
        f"called {b} this iteration; row-major, most confidently wrong first, dark "
        f"background between tiles.",
    ]
    if n_padded:
        lines.append(
            f"  Only {n_direct} direct case(s) existed, so the collage is PADDED with "
            f"{n_padded} image(s) of the REVERSE direction (true={b} predicted={a}) — the "
            f"first {n_direct} tile(s) are the direct cases, the rest the reverse ones.")
    lines += [
        "",
        f"reference.jpg — REAL images of the two classes for comparison: TOP half = {a} "
        f"({n_ref_a} tiles), BOTTOM half = {b} ({n_ref_b} tiles), drawn seeded from the "
        f"task's val split, EXCLUDING the confused images above.",
        "",
    ]
    return "\n".join(lines)
