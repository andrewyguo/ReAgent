"""Pooled foreground IoU of a one-class semantic model on the real val split or the held-out set
(segmentation's metric; training/evaluate.py runs it as a subprocess of the loop).

One confusion matrix is accumulated over every image of the split, so

    IoU = TP / (TP + FP + FN) = sum over images of intersection / sum over images of union,

not the mean of per-image IoUs. That is ultralytics' SemanticMetrics estimator (the in-training
`metrics/mIoU` column; for one class its "mIoU" is the foreground IoU), and `score_split` checks
the two agree on every run. A subset's IoU is the same estimator restricted to that subset, which
is what ModelFeedback's per-bin numbers rely on. The ground truth is the split's masks (SAM3's for
positives, all-zero for negatives): the masks the trainer selects best.pt on.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image


def load_manifest(selection_path) -> list:
    """[{id, label: positive | negative}] of a split."""
    items = json.loads(Path(selection_path).read_text())
    for it in items:
        if "id" not in it or "label" not in it:
            raise ValueError(f"[semantic_eval] {selection_path}: every entry needs 'id' and "
                             f"'label'; got {it!r}")
        if it["label"] not in ("positive", "negative"):
            raise ValueError(f"[semantic_eval] {selection_path}: label must be positive|negative, "
                             f"got {it['label']!r} for {it['id']!r}")
    return items


def gt_mask(stem: str, mask_dir: Path) -> np.ndarray:
    """The split's mask for one image, as 0/1."""
    return (np.array(Image.open(Path(mask_dir) / f"{stem}.png")) > 0).astype(np.int64)


def predict_mask(model, image_path) -> np.ndarray:
    """The model's binary foreground mask for one image, at the image's own resolution."""
    r = model.predict(str(image_path), verbose=False)[0]
    pred = r.semantic_mask.data
    pred = pred.cpu().numpy() if hasattr(pred, "cpu") else np.asarray(pred)
    return (pred > 0).astype(np.int64)


def score_split(model, items: list, image_dir, mask_dir, class_name: str,
                progress_every: int = 0) -> dict:
    """{foreground_iou, pixel_accuracy, tp, fp, fn, tn, n_images, n_positive, n_negative,
    per_image: {id: {label, inter_px, union_px, gt_px, pred_px, iou}}}."""
    import torch
    from ultralytics.utils.metrics import SemanticMetrics
    image_dir = Path(image_dir)
    metrics = SemanticMetrics(names={0: class_name})
    tp = fp = fn = tn = 0
    per_image, n_pos, n_neg = {}, 0, 0
    for i, it in enumerate(items, start=1):
        stem, label = it["id"], it["label"]
        img_path = image_dir / f"{stem}.jpg"
        if not img_path.exists():
            raise FileNotFoundError(f"[semantic_eval] missing image {img_path}")
        pred = predict_mask(model, img_path)
        gt = gt_mask(stem, mask_dir)
        if gt.shape != pred.shape:
            raise ValueError(f"[semantic_eval] {stem}: mask {gt.shape} != prediction {pred.shape}")
        n_pos += label == "positive"
        n_neg += label == "negative"
        inter = int(np.sum((pred == 1) & (gt == 1)))
        pred_px = int(np.sum(pred == 1))
        gt_px = int(np.sum(gt == 1))
        union = pred_px + gt_px - inter
        tp += inter
        fp += pred_px - inter
        fn += gt_px - inter
        tn += int(pred.size) - union
        per_image[stem] = {"label": label, "inter_px": inter, "union_px": union, "gt_px": gt_px,
                           "pred_px": pred_px, "iou": round(inter / union, 4) if union else None}
        metrics.update_stats(torch.from_numpy(pred)[None], torch.from_numpy(gt)[None])
        if progress_every and i % progress_every == 0:
            print(f"[semantic_eval] {i}/{len(items)}", flush=True)
    metrics.process()
    pooled_iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    if abs(float(metrics._miou) - pooled_iou) > 2e-3:
        raise AssertionError(f"[semantic_eval] SemanticMetrics reports foreground IoU "
                             f"{metrics._miou:.6f} but the pooled count gives {pooled_iou:.6f}")
    return {"foreground_iou": round(float(metrics._miou), 4),
            "pixel_accuracy": round(float(metrics._pixel_accuracy), 4),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "n_images": len(items), "n_positive": n_pos, "n_negative": n_neg,
            "per_image": per_image}


def run_split(cfg: dict, class_dir: Path, weights: str, split: str, out_path=None,
              per_image_out=None, progress_every: int = 100) -> dict:
    """Score `weights` on `split` ("val": the fold's val split; "heldout_test": the held-out set)
    and write the result (validate.json / heldout.json). The metric's key is named after the
    split (val_mIoU / heldout_mIoU)."""
    from ultralytics import YOLO
    if split == "val":
        sel = class_dir / "splits" / f"fold_{int(cfg['run']['real_n']):04d}.json"
        img_dir, mask_dir, short = class_dir / "images" / "val", class_dir / "labels" / "val", "val"
    else:
        sel = class_dir / "splits" / "heldout.json"
        img_dir, mask_dir = class_dir / "images" / "heldout", class_dir / "labels" / "heldout"
        short = "heldout"
    for p, what in ((img_dir, "image dir"), (sel, "split file"), (mask_dir, "mask dir")):
        if not Path(p).exists():
            raise SystemExit(f"[semantic_eval] FATAL: missing {split} {what}: {p}")
    cls = cfg["class"]["name"]
    items = load_manifest(sel)
    model = YOLO(weights)
    print(f"[semantic_eval] weights={weights} class='{cls}' split={split} images={len(items)} "
          f"gt={mask_dir}", flush=True)
    r = score_split(model, items, img_dir, mask_dir, cls, progress_every=progress_every)
    per_image = r.pop("per_image")
    result = {
        "weights": str(Path(weights).resolve()), "class": cls, "split": split,
        "metric": cfg["eval"]["metric"], "aggregation": cfg["eval"]["aggregation"],
        f"{short}_mIoU": r["foreground_iou"], f"{short}_pixel_accuracy": r["pixel_accuracy"],
        "foreground_iou": r["foreground_iou"], "pixel_accuracy": r["pixel_accuracy"],
        **{k: r[k] for k in ("tp", "fp", "fn", "tn", "n_images", "n_positive", "n_negative")},
    }
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(result, indent=2))
        print(f"[semantic_eval] wrote {out_path}")
    if per_image_out:
        Path(per_image_out).parent.mkdir(parents=True, exist_ok=True)
        Path(per_image_out).write_text(json.dumps(
            {"split": split, "class": cls, "per_image": per_image}, indent=2))
    return result
