"""Segmentation's feedback evidence, against the SAM3 masks of the val split (labels/val), the masks
the reported IoU is scored on. (The paper's runs measured these against ADE20K's annotations of the
class; the release uses the same masks for the evidence as for the score.)

ModelFeedback: the trained model runs once over every val image, and each image keeps its
intersection, union, GT and predicted pixel counts. Every number is a pooled IoU over a group of
images, sum(intersection) / sum(union): the headline's own estimator restricted to the group, so a
bin's IoU is directly comparable to the overall. Every axis is per image, so an axis's bins
partition the positives and their counts sum back to the whole (checked).
    diagnosis_stage/inputs/eval.json          IoU, pixel precision and recall, and the strata
    diagnosis_stage/inputs/eval_detail.json   the per-image counts every other view groups

The style agent's cells group the same counts by capture-style facet (an image is in every bin of
a multi-select facet, so those do not sum). ImageFeedback ranks images by repair gain: how much
the pooled val IoU would rise if that one image were segmented perfectly,
    gain = (I - inter + gt) / (U - union + gt) - I / U,
the metric itself recomputed with the image perfected. It surfaces both missed targets and
over-painting (false-positive pixels sit in the union), and ranks negatives too. The gains are
marginal, not additive.
    diagnosis_stage/inputs/worst_images/   a copy of each image, and for positives the same frame
                                           with the target's boundary outlined in magenta
    diagnosis_stage/inputs/image_eval.json the ranked dossiers
"""
from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ...properties import axes as spec
from ...properties.reference import FACETS, facet_bins, image_value
from .masks import make_contour_image


# ---------------------------------------------------------------- ModelFeedback
def _mask(run, stem: str) -> np.ndarray:
    return (np.array(Image.open(run.val_mask_dir() / f"{stem}.png")) > 0).astype(np.uint8)


def per_image_counts(run, weights: str, manifest: list) -> dict:
    """{stem: {label, inter_px, gt_px, pred_px, union_px, file_name}}: the iteration's one
    inference pass over the val split."""
    import torch
    from ultralytics import YOLO
    img_dir = run.val_image_dir()
    model = YOLO(weights)
    out = {}
    for it in manifest:
        stem, label = it["id"], it["label"]
        p = img_dir / f"{stem}.jpg"
        if not p.exists():
            continue
        r = model.predict(str(p), verbose=False)[0]
        pred = r.semantic_mask.data
        pred = pred.cpu().numpy() if hasattr(pred, "cpu") else np.asarray(pred)
        pred = (pred > 0).astype(np.uint8)
        gt = _mask(run, stem)
        if gt.shape != pred.shape:
            raise ValueError(f"[strata] {stem}: GT {gt.shape} != prediction {pred.shape}")
        inter = int(np.sum((pred == 1) & (gt == 1)))
        gt_px, pred_px = int(gt.sum()), int(pred.sum())
        out[stem] = {"label": label, "inter_px": inter, "gt_px": gt_px, "pred_px": pred_px,
                     "union_px": gt_px + pred_px - inter,
                     "file_name": f"{stem}.jpg"}
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def pooled_iou(rows) -> float | None:
    """sum(intersection) / sum(union) over per-image count rows; None for a group with no union
    (correctly empty negatives have no IoU rather than an IoU of 0)."""
    inter = sum(r["inter_px"] for r in rows)
    union = sum(r["union_px"] for r in rows)
    return round(inter / union, 4) if union else None


def aggregate_iou(groups: dict) -> dict:
    """{group: [count rows]} -> {group: {n_img, gt_px, pred_px, iou}}: the one place a set of
    images becomes a number (axis bins and style cells alike)."""
    return {g: {"n_img": len(rows),
                "gt_px": sum(r["gt_px"] for r in rows),
                "pred_px": sum(r["pred_px"] for r in rows),
                "iou": pooled_iou(rows)}
            for g, rows in groups.items()}


def _check_partition(strata: dict, counts: dict, axis: str) -> str | None:
    """A message when an axis's bins hold more images than the split (an image counted twice)."""
    binned = sum(s["n_img"] for s in strata.values())
    if binned > len(counts):
        return (f"axis {axis!r}: bins hold {binned} images but the split has {len(counts)} — "
                f"an image landed in more than one bin, so its pixels are double-counted")
    return None


def strata_eval(run, it: int, weights: str, ref: dict) -> dict:
    """Pooled IoU overall and per (axis, bin) over the positives; writes eval.json and
    eval_detail.json (once)."""
    out_path = run.eval_path(it)
    if out_path.exists():
        return json.load(open(out_path))
    manifest = json.loads(run.val_selection_path().read_text())
    counts = per_image_counts(run, weights, manifest)
    overall = pooled_iou(counts.values())
    tp = sum(r["inter_px"] for r in counts.values())
    fp = sum(r["pred_px"] - r["inter_px"] for r in counts.values())
    fn = sum(r["gt_px"] - r["inter_px"] for r in counts.values())
    ref_images = ref.get("images") or {}
    pos = {s: r for s, r in counts.items()
           if (ref_images.get(s) or {}).get("label") == "positive"}
    strata, warnings = {}, []
    for axis, meta in spec.AXES.items():
        groups = {b: [] for b in meta["bins"]}
        for stem, row in pos.items():
            b = spec.bin_of(axis, image_value(ref_images.get(stem) or {}, axis))
            if b:
                groups[b].append(row)
        strata[axis] = aggregate_iou(groups)
        w = _check_partition(strata[axis], pos, axis)
        if w:
            warnings.append(w)
    result = {
        "iter": it, "weights": weights,
        "metric": "pooled foreground IoU (sum inter / sum union)",
        "n_images": len(counts), "n_positive": len(pos),
        "iou": overall,
        "iou_positives_only": pooled_iou(pos.values()),
        "tp_px": tp, "fp_px": fp, "fn_px": fn,
        "pixel_precision": round(tp / (tp + fp), 4) if (tp + fp) else None,
        "pixel_recall": round(tp / (tp + fn), 4) if (tp + fn) else None,
        "strata": strata,
    }
    if warnings:
        result["partition_warnings"] = warnings
        for w in warnings:
            print(f"[strata] WARNING {w}", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    dump_eval_detail(run.eval_detail_path(it), counts)
    return result


def dump_eval_detail(path: Path, per_image: dict) -> None:
    """eval_detail.json: the per-image counts (pooled IoU over a group needs counts, not ratios)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({
        "metric": "pooled foreground IoU inputs (per image)",
        "per_image": {k: v for k, v in sorted((per_image or {}).items())},
    }, indent=2))


def load_detail(path: Path) -> dict:
    """eval_detail.json -> {stem: {label, inter_px, union_px, gt_px, pred_px, file_name}}."""
    doc = json.loads(Path(path).read_text())
    return dict(doc.get("per_image") or {})


# ---------------------------------------------------------------- the style agent's cells
def load_style_join(run) -> dict:
    """The capture-style reference, joined to the val split by image id (the manifest's stems)."""
    from ...properties.reference import load_style_reference
    return load_style_reference(run.style_reference_path(), manifest_path=run.val_selection_path())


def style_strata(per_image: dict, ref: dict, facets=FACETS) -> dict:
    """{facet: {bin: {n_img, gt_px, pred_px, iou}}}, bins by decreasing n_img. Images the
    reference does not cover are skipped."""
    by_id = ref["by_id"]
    out = {}
    for f in facets:
        groups = {}
        for stem, row in per_image.items():
            ans = by_id.get(stem)
            if ans is None:
                continue
            for b in facet_bins(ans, f):
                groups.setdefault(b, []).append(row)
        scored = aggregate_iou(groups)
        out[f] = dict(sorted(scored.items(), key=lambda kv: -kv[1]["n_img"]))
    return out


def weakest_cells(strata: dict, overall: float | None, min_n: int = 15,
                  band: float = 0.05, limit: int = 8) -> list[dict]:
    """The cells at least `band` below `overall` IoU over at least `min_n` images, worst first."""
    if overall is None:
        return []
    rows = []
    for facet, bins in strata.items():
        for b, s in bins.items():
            if s["n_img"] >= min_n and s["iou"] is not None and s["iou"] <= overall - band:
                rows.append({"facet": facet, "bin": b, "n_img": s["n_img"],
                             "gt_px": s["gt_px"], "iou": s["iou"],
                             "deficit": round(overall - s["iou"], 3)})
    rows.sort(key=lambda r: -r["deficit"])
    return rows[:limit]


# ---------------------------------------------------------------- ImageFeedback
def pooled_totals(per_image: dict) -> tuple[int, int]:
    """(sum of intersections, sum of unions) over every image: the headline's two numbers."""
    return (sum(int(r.get("inter_px", 0)) for r in per_image.values()),
            sum(int(r.get("union_px", 0)) for r in per_image.values()))


def repair_gain(row: dict, I: int, U: int) -> float:
    """How much the pooled IoU would rise if this one image were segmented perfectly."""
    if not U:
        return 0.0
    inter, gt, union = (int(row.get("inter_px", 0)), int(row.get("gt_px", 0)),
                        int(row.get("union_px", 0)))
    U2 = U - union + gt
    if U2 <= 0:
        return 0.0
    return ((I - inter + gt) / U2) - (I / U)


def rank_worst(per_image: dict, ref: dict, n: int, min_mask_frac: float = 0.0,
               positives_only: bool = False) -> list:
    """The `n` images whose repair would raise the pooled IoU most (ties by file name). The totals
    are the whole split's; `min_mask_frac` (images whose target is smaller are not ranked; it also
    drops negatives) and `positives_only` only decide what is ranked."""
    images = ref.get("images") or {}
    I, U = pooled_totals(per_image)
    rows = []
    for stem, row in per_image.items():
        im = images.get(stem)
        if not im:
            continue
        if positives_only and im.get("label") != "positive":
            continue
        if (im.get("mask_frac") or 0.0) < min_mask_frac:
            continue
        gt_px, inter, pred = row.get("gt_px", 0), row.get("inter_px", 0), row.get("pred_px", 0)
        union = row.get("union_px") or 0
        gain = repair_gain(row, I, U)
        if gain <= 0:
            continue
        rows.append({
            "stem": stem, "file_name": im.get("file_name"), "label": im.get("label"),
            "repair_gain": round(gain, 6),
            "iou": round(inter / union, 4) if union else None,
            "gt_px": gt_px, "inter_px": inter, "pred_px": pred,
            "fp_px": max(0, pred - inter),
            "missed_px": max(0, gt_px - inter),
            "coverage": round(inter / gt_px, 4) if gt_px else None,
        })
    rows.sort(key=lambda r: (-r["repair_gain"], str(r["file_name"])))
    return rows[:n]


def image_facts(im: dict, axes=None) -> dict:
    """An image's measured axis values, read off rho_R."""
    out = {}
    for ax in (axes if axes is not None else spec.AXES):
        v = image_value(im, ax)
        if v is not None:
            out[ax] = round(v, 5) if isinstance(v, float) else v
    return out


def dossier(row: dict, ref: dict, style: dict | None) -> dict:
    """One image's case file: why it ranked, what it got wrong, and how it was captured."""
    im = (ref.get("images") or {}).get(row["stem"]) or {}
    return {
        "file_name": row["file_name"], "stem": row["stem"],
        "repair_gain": row["repair_gain"],
        "label": row.get("label"),
        "segmentation": {k: row[k] for k in ("gt_px", "inter_px", "pred_px", "fp_px",
                                             "missed_px", "iou", "coverage")},
        "axes": image_facts(im),
        "style": {k: v for k, v in (style or {}).items()} or None,
    }


def stage_worst_images(run, it: int, val_ref: dict) -> dict | None:
    """Rank the worst images, copy them (and, for a positive, its outline) into the iteration, and
    write image_eval.json. Returns the document, or None when there is nothing to show."""
    from ...properties.reference import load_style_reference
    icfg = run.cfg["image_feedback"]
    try:
        per_image = load_detail(run.eval_detail_path(it))
    except Exception as e:
        print(f"[image] iter {it}: SKIPPED — no eval detail ({e!r})", flush=True)
        return None
    n = int(icfg.get("n_images", 12))
    worst = rank_worst(per_image, val_ref, n, min_mask_frac=float(icfg.get("min_area_frac", 0.0)))
    if not worst:
        print(f"[image] iter {it}: no image has a missed target — nothing to analyse", flush=True)
        return None
    n_any = sum(1 for r in per_image.values()
                if r.get("gt_px", 0) > r.get("inter_px", 0)
                or r.get("pred_px", 0) > r.get("inter_px", 0))
    styles = {}
    try:
        styles = load_style_reference(run.style_reference_path()).get("by_file", {})
    except Exception as e:
        print(f"[image] iter {it}: no style reference for the dossiers ({e!r})", flush=True)
    src_dir = run.val_image_dir()
    look_dir = run.image_look_dir(it)
    look_dir.mkdir(parents=True, exist_ok=True)
    docs = []
    for rank, row in enumerate(worst, 1):
        d = dossier(row, val_ref, styles.get(row["file_name"]))
        src = src_dir / row["file_name"]
        dst = look_dir / f"{rank:02d}_{row['file_name']}"
        try:
            dst.write_bytes(src.read_bytes())
            d["image_path"] = str(dst)
        except Exception as e:
            print(f"[image] iter {it}: could not stage {row['file_name']}: {e!r}", flush=True)
            continue
        if row.get("label") == "positive":
            try:
                d["crop_path"] = str(make_contour_image(
                    dst, _mask(run, row["stem"]), look_dir / f"{rank:02d}_outline_{row['file_name']}"))
            except Exception as e:
                print(f"[image] iter {it}: outline failed on {row['file_name']}: {e!r}", flush=True)
        docs.append(d)
    if not docs:
        print(f"[image] iter {it}: no image could be staged for viewing — skipping", flush=True)
        return None
    doc = {"iter": it, "n_images_with_misses": n_any,
           "ranking": "repair_gain: how much pooled val IoU would rise if this one image were "
                      "segmented perfectly. Marginal and NOT additive -- do not read a top-N list "
                      "as worth their sum.",
           "viewed_by": "image_agent (Read)", "worst": docs}
    run.image_eval_path(it).parent.mkdir(parents=True, exist_ok=True)
    run.image_eval_path(it).write_text(json.dumps(doc, indent=2))
    print(f"[image] iter {it}: {len(docs)} worst images of {n_any} with misses staged for "
          f"viewing -> {look_dir}", flush=True)
    return doc
