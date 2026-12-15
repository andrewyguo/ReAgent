"""Balanced accuracy of a trained classifier on the fold's real val split or the held-out set
(a subprocess of the loop, through training/evaluate.py).

Per-image inference at the trained image size; the labels are the dataset's ({file name: class
index} in splits/), in classes.json's order, which must match the model's class order (ultralytics
sorts ImageFolder directories; a mismatch stops the evaluation rather than permuting every number).
Reports balanced accuracy (the mean per-class recall over the classes present), top-1 accuracy,
the worst class's recall, every class's recall and the most frequent confusions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def derive_model_class_map(model, classes) -> dict:
    """{model class index: dataset class index}; fails on any mismatch."""
    dir_of = {c.replace(" ", "_"): i for i, c in enumerate(classes)}
    mapping = {}
    for mi, name in model.names.items():
        if name not in dir_of:
            raise SystemExit(f"[eval] FATAL: model class '{name}' is not one of the dataset's classes")
        mapping[int(mi)] = dir_of[name]
    if len(mapping) != len(dir_of):
        raise SystemExit(f"[eval] FATAL: the model has {len(mapping)} classes, the dataset {len(dir_of)}")
    return mapping


def evaluate_classification(model, image_dir, labels: dict, classes: list, imgsz: int = 224) -> dict:
    k = len(classes)
    conf = np.zeros((k, k), dtype=np.int64)          # conf[true, pred]
    mapping = derive_model_class_map(model, classes)
    for fname in sorted(labels):
        r = model.predict(str(Path(image_dir) / fname), imgsz=imgsz, verbose=False)[0]
        probs = r.probs.data.cpu().numpy()
        conf[int(labels[fname]), mapping[int(probs.argmax())]] += 1
    n = int(conf.sum())
    per_class, recalls = {}, []
    for c in range(k):
        n_c = int(conf[c].sum())
        rec = float(conf[c, c] / n_c) if n_c else None
        per_class[classes[c]] = {"n": n_c, "recall": rec}
        if rec is not None:
            recalls.append(rec)
    pairs = [(classes[t], classes[p], int(conf[t, p]))
             for t in range(k) for p in range(k) if t != p and conf[t, p] > 0]
    pairs.sort(key=lambda x: -x[2])
    return {"top1": round(float(np.trace(conf) / n) if n else 0.0, 4),
            "balanced_accuracy": round(float(np.mean(recalls)) if recalls else 0.0, 4),
            "n_images": n, "per_class": per_class,
            "worst_class_recall": round(min(recalls), 4) if recalls else None,
            "confusions": pairs[:50]}


def run_split(cfg: dict, class_dir: Path, weights: str, split: str, out_path=None) -> dict:
    """Score `weights` on `split` ("val": the fold's val split; "heldout_test": the held-out set)
    and write validate.json / heldout.json."""
    from ultralytics import YOLO
    class_dir = Path(class_dir)
    if split == "val":
        labels_path = class_dir / "splits" / f"fold_{int(cfg['run']['real_n']):04d}.json"
        img_dir, short = class_dir / "images" / "val", "val"
    else:
        labels_path, img_dir, short = class_dir / "splits" / "heldout.json", class_dir / "images" / "heldout", "heldout"
    for p, what in ((img_dir, "image dir"), (labels_path, "labels")):
        if not p.exists():
            raise SystemExit(f"[classify_eval] FATAL: missing {split} {what}: {p}")
    classes = json.loads((class_dir / "classes.json").read_text())
    model = YOLO(weights)
    print(f"[classify_eval] weights={weights} dataset='{cfg['class']['name']}' ({len(classes)} classes) "
          f"split={split}", flush=True)
    r = evaluate_classification(model, img_dir, json.loads(labels_path.read_text()), classes,
                                imgsz=int(cfg["train"]["imgsz"]))
    result = {"weights": weights, "class": cfg["class"]["name"], "split": split,
              "metric": cfg["eval"]["metric"],
              f"{short}_BAL": r["balanced_accuracy"], f"{short}_ACC": r["top1"],
              "worst_class_recall": r["worst_class_recall"], "n_images": r["n_images"],
              "per_class": r["per_class"], "confusions": r["confusions"][:20]}
    if out_path:
        Path(out_path).write_text(json.dumps(result, indent=2))
    return result
