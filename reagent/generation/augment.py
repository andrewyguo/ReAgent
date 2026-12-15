"""Augment: two pixel transforms on the annotated images, at the top of COLLECT.

    motion_blur   directional blur; strength = kernel side as a fraction of the image's short side
    jpeg          re-encode at a JPEG quality (lower is stronger)

Each closes one measured synthetic/real gap (FLUX renders are sharper and cleaner than the real
photos). Both preserve the frame exactly, so no label moves; `raw.jpg` is kept and the result is
written beside it as `aug.jpg`. `augment.params` gives, per augmentation, the fraction of images
that get it and the strength range drawn from. Which images get which strength is a pure function
of (seed key, iteration, candidate ids), so a resume reproduces it, and a candidate already
augmented with the same parameters is not re-encoded (JPEG would compound).

Blockiness (mean gradient across 8x8 block boundaries over the mean within blocks) is the jpeg
augmentation's proxy axis; augmentation.json reports it for the synthetic images before and after,
and for the real val positives.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

import cv2
import numpy as np

RAW_QUALITY = 95


# ---------------------------------------------------------------- the transforms
def apply_motion_blur(img: np.ndarray, value: float, rng: np.random.Generator) -> np.ndarray:
    """Directional blur, kernel side = `value` * the image's short side (odd, >= 3)."""
    short = min(img.shape[:2])
    k = int(round(value * short))
    k = max(3, k | 1)
    if k >= short:
        k = max(3, (short - 1) | 1)
    kernel = np.zeros((k, k), dtype=np.float32)
    c = k // 2
    angle = float(rng.uniform(0.0, 180.0))
    cos_a, sin_a = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    for i in range(k):
        off = i - c
        x = int(round(c + off * cos_a))
        y = int(round(c + off * sin_a))
        if 0 <= x < k and 0 <= y < k:
            kernel[y, x] = 1.0
    kernel /= kernel.sum()
    return cv2.filter2D(img, -1, kernel)


def apply_jpeg(img: np.ndarray, value: float, rng: np.random.Generator) -> np.ndarray:
    """Re-encode at JPEG quality `value` and decode back, leaving the artifacts in the pixels."""
    q = int(round(value))
    q = min(100, max(1, q))
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        return img
    out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return img if out is None else out


@dataclass(frozen=True)
class AugSpec:
    name: str
    apply: Callable[[np.ndarray, float, np.random.Generator], np.ndarray]
    proxy_axis: str
    integer: bool = False


REGISTRY_ORDER = ("motion_blur", "jpeg")          # also the order they are applied in
AUG_REGISTRY: dict[str, AugSpec] = {
    "motion_blur": AugSpec("motion_blur", apply_motion_blur, proxy_axis="sharpness"),
    "jpeg": AugSpec("jpeg", apply_jpeg, proxy_axis="jpeg_blockiness", integer=True),
}


def _rng_for(seed_key: str) -> np.random.Generator:
    """A generator seeded from a string (blake2b, not Python's per-process salted hash)."""
    h = hashlib.blake2b(seed_key.encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(h, "big"))


def plan_assignments(cand_ids, params: dict, seed_key: str) -> dict:
    """{cand_id: {aug_name: value}}: for each augmentation, round(frac * n) candidates drawn
    without replacement, each with a strength drawn uniformly from [lo, hi]."""
    ids = sorted(cand_ids)
    n = len(ids)
    out = {cid: {} for cid in ids}
    if not n:
        return out
    for name in REGISTRY_ORDER:
        p = (params or {}).get(name)
        if not p:
            continue
        frac = float(p.get("frac", 0.0))
        if frac <= 0:
            continue
        k = int(round(frac * n))
        if k <= 0:
            continue
        k = min(n, k)
        rng = _rng_for(f"{seed_key}|{name}")
        order = rng.permutation(n)
        lo, hi = float(p["lo"]), float(p["hi"])
        for idx in order[:k]:
            v = float(rng.uniform(lo, hi)) if hi > lo else lo
            out[ids[int(idx)]][name] = (round(v) if AUG_REGISTRY[name].integer else round(v, 5))
    return out


def apply_to_image(img: np.ndarray, assignment: dict, seed_key: str) -> tuple[np.ndarray, list]:
    """Apply one candidate's assignment in REGISTRY_ORDER. Returns (image, names applied)."""
    applied = []
    for name in REGISTRY_ORDER:
        if name not in (assignment or {}):
            continue
        rng = _rng_for(f"{seed_key}|{name}|apply")
        img = AUG_REGISTRY[name].apply(img, float(assignment[name]), rng)
        applied.append(name)
    return img, applied


# ---------------------------------------------------------------- blockiness (jpeg's proxy axis)
AXIS = "jpeg_blockiness"
BINS = [("clean", 0.0, 1.05), ("light", 1.05, 1.15), ("heavy", 1.15, 1e9)]
BIN_NAMES = [b[0] for b in BINS]
MIN_SIDE = 32


def bin_of(value) -> str | None:
    if value is None:
        return None
    v = float(value)
    for name, lo, hi in BINS:
        if lo <= v < hi:
            return name
    return BINS[0][0] if v < BINS[0][1] else BINS[-1][0]


def blockiness_gray(gray: np.ndarray) -> float | None:
    """Mean |gradient| across the 8x8 block boundaries over the mean within blocks (1.0 = no
    blocking; real val images at Q75 ~1.21, Q45 ~1.46)."""
    if gray is None or min(gray.shape[:2]) < MIN_SIDE:
        return None
    g = gray.astype(np.float32)
    dh = np.abs(np.diff(g, axis=1))
    dv = np.abs(np.diff(g, axis=0))
    bh = (np.arange(dh.shape[1]) % 8) == 7
    bv = (np.arange(dv.shape[0]) % 8) == 7
    if not bh.any() or not bv.any() or (~bh).sum() == 0 or (~bv).sum() == 0:
        return None
    on = (float(dh[:, bh].mean()) + float(dv[bv, :].mean())) / 2
    off = (float(dh[:, ~bh].mean()) + float(dv[~bv, :].mean())) / 2
    return round(on / (off + 1e-6), 4)


def blockiness(image_path) -> float | None:
    """Blockiness of an image file at native resolution."""
    return blockiness_gray(cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE))


def val_blockiness(run) -> dict:
    """{file_name: blockiness} over the real val split, read from the analysis cache (and
    completed there if images are missing from it)."""
    path = run.blockiness_val_path()
    have = {}
    if path.exists():
        try:
            have = json.loads(path.read_text()).get("values") or {}
        except Exception as e:  # noqa: BLE001
            print(f"[blockiness] cache at {path} unreadable ({e!r}); re-measuring.", flush=True)
            have = {}
    img_dir = run.val_image_dir()
    names = sorted({name for name, _pos in run.task.val_items(run)})
    todo = [img_dir / n for n in names if n not in have and (img_dir / n).exists()]
    if todo:
        print(f"[blockiness] measuring {len(todo)} val images ({len(have)} cached) -> {path}",
              flush=True)
        for p in todo:
            v = blockiness(p)
            if v is not None:
                have[p.name] = v
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(
            {"axis": AXIS, "split": "val", "cls": run.cls, "bins": BINS,
             "n": len(have), "values": dict(sorted(have.items()))}, indent=2))
    return have


def positive_file_names(run) -> set:
    """File names of the val images that contain the class."""
    return {name for name, pos in run.task.val_items(run) if pos}


def distribution(values) -> dict:
    """{bin: frac} over blockiness values."""
    vals = [v for v in values if v is not None]
    if not vals:
        return {}
    counts = {b: 0 for b in BIN_NAMES}
    for v in vals:
        b = bin_of(v)
        if b:
            counts[b] += 1
    return {b: round(counts[b] / len(vals), 4) for b in BIN_NAMES}


def _median(vals):
    v = sorted(x for x in vals if x is not None)
    if not v:
        return None
    n = len(v)
    return round(v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2, 4)


# ---------------------------------------------------------------- the pool step
def augment_pool(run, it: int, annotated: list) -> dict:
    """Augment this iteration's annotated candidates (records) and write augmentation.json.
    Returns its content."""
    from ..properties.geometric import image_metrics
    from . import records as recmod

    params, source, complaints = run.cfg["augment"]["params"], "fixed", []
    seed_key = f"{run.seed_key}|iter{it}"
    assignments = plan_assignments([r.cand_id for r in annotated], params, seed_key)

    def _one(r):
        cdir, an = r.dir, (r.data.get("analysis") or {})
        assign = assignments.get(r.cand_id) or {}
        raw_path = cdir / recmod.RAW_NAME
        prev = r.data.get("augmentation") or {}
        b_raw = prev.get("blockiness_raw")
        if b_raw is None:
            b_raw = blockiness(raw_path)
        if not assign:
            r.set("augmentation", {"applied": {}, "source": source, "seed_key": seed_key,
                                   "blockiness_raw": b_raw, "blockiness_aug": b_raw})
            r.save()
            return r.cand_id, {}, b_raw, b_raw
        if prev.get("applied") == assign and (cdir / recmod.AUG_NAME).exists():
            return r.cand_id, assign, b_raw, prev.get("blockiness_aug", b_raw)
        img = cv2.imread(str(raw_path), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[augment] iter {it}: could not read {raw_path}; leaving it un-augmented.",
                  flush=True)
            return r.cand_id, {}, b_raw, b_raw
        out, applied = apply_to_image(img, assign, f"{seed_key}|{r.cand_id}")
        aug_path = cdir / recmod.AUG_NAME
        cv2.imwrite(str(aug_path), out, [int(cv2.IMWRITE_JPEG_QUALITY), RAW_QUALITY])
        b_aug = blockiness(aug_path)
        r.add_image("aug", aug_path)
        recmod.set_aug_analysis(an, image_metrics(aug_path))
        r.set("analysis", an)
        r.set("augmentation", {"applied": {k: assign[k] for k in applied}, "source": source,
                               "seed_key": seed_key,
                               "blockiness_raw": b_raw, "blockiness_aug": b_aug})
        r.save()
        return r.cand_id, assign, b_raw, b_aug

    counts = Counter()
    b_raw_all, b_aug_all = [], []
    with ThreadPoolExecutor(max_workers=8, thread_name_prefix="augment") as ex:
        for _cid, assign, b_raw, b_aug in ex.map(_one, annotated):
            for name in assign:
                counts[name] += 1
            if b_raw is not None:
                b_raw_all.append(b_raw)
            if b_aug is not None:
                b_aug_all.append(b_aug)

    n = len(annotated)
    per_aug = {}
    for name in REGISTRY_ORDER:
        p = params.get(name) or {}
        per_aug[name] = {
            "frac_requested": p.get("frac"), "lo": p.get("lo"), "hi": p.get("hi"),
            "n_applied": counts.get(name, 0),
            "frac_realised": round(counts.get(name, 0) / n, 4) if n else None,
            "proxy_axis": AUG_REGISTRY[name].proxy_axis,
        }
    val_bl = {}
    try:
        val_bl = val_blockiness(run)
        pos_names = positive_file_names(run)
        val_bl = {fn: v for fn, v in val_bl.items() if fn in pos_names}
    except Exception as e:  # noqa: BLE001 - the synthetic side is still reported
        print(f"[augment] iter {it}: val blockiness unavailable ({e!r})", flush=True)
    summary = {
        "iter": it, "written_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": run.cfg["augment"]["mode"], "source": source,
        "n_annotated": n, "params": params, "clamped": complaints,
        "augmentations": per_aug,
        "jpeg_blockiness": {
            "bins": BIN_NAMES,
            "synth_raw": distribution(b_raw_all),
            "synth_aug": distribution(b_aug_all),
            "val": distribution(val_bl.values()) if val_bl else {},
        },
    }
    run.aug_applied_path(it).parent.mkdir(parents=True, exist_ok=True)
    run.aug_applied_path(it).write_text(json.dumps(summary, indent=2))
    print(f"[augment] iter {it}: " + ", ".join(f"{k} {v['n_applied']}/{n}" for k, v in per_aug.items())
          + f"; blockiness raw->aug medians {_median(b_raw_all)}->{_median(b_aug_all)} "
            f"(val {_median(list(val_bl.values()))})", flush=True)
    return summary
