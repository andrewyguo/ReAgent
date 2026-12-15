"""rho_R, the val reference: the properties of every image of the fold's val split, measured with the
same instrument the runs measure their candidates with, so a run compares like with like.

  detection       per image the photo metrics; per (non-crowd) box the box metrics and the VLM's
                  answers, one call per box with the full scene and a padded crop of the box
  segmentation    per image the photo metrics, the mask metrics on the val masks (labels/val: SAM3's,
                  all-zero for negatives) and, for each positive with foreground, the VLM's answers
                  about the whole scene (one call per image)
  classification  per image the photo metrics and its true class; no VLM

The file's layout is the paper's (its reference builder for each task); the release's instrument names
the class plainly, where the paper's named it with its fold. `vlm_frac` is 1.0: every box or
positive is asked (the paper's builders sampled a fraction, and every paper reference used 1.0).
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from ..properties import axes, reference, vlm
from ..properties.geometric import box_metrics, image_metrics

VLM_FRAC = 1.0
VLM_SAMPLE_SEED = 42


def _vlm_subset(items: list, frac: float = VLM_FRAC) -> list:
    """The paper's selection of what the VLM is asked about: a seeded sample of `frac`, in sorted
    order (with frac 1.0, everything)."""
    rng = random.Random(VLM_SAMPLE_SEED)
    n = int(round(frac * len(items)))
    return sorted(set(rng.sample(items, min(n, len(items)))))


def _image(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"[analyze] val image missing: {path} (set up the data first)")
    return path


def _header(run, engine) -> dict:
    return {"instrument_version": axes.INSTRUMENT_VERSION,
            "vlm_model": getattr(engine, "model_id", None),
            "vlm_instrument_tag": engine.instrument_tag,
            "class": run.cls, "class_text": vlm.CLASS_NAME or None, "real_n": run.real_n}


def build_detection(run, engine, progress_every: int = 50) -> dict:
    gt = json.loads(run.val_gt_path().read_text())
    img_dir = run.val_image_dir()
    crops_dir = run.cache_root / "val_crops" / f"{run.cls}_fold{run.real_n:04d}"
    by_img = defaultdict(list)
    for a in gt["annotations"]:
        if not a.get("iscrowd"):
            by_img[a["image_id"]].append(a["bbox"])            # [x, y, w, h]
    images, boxes, paths = {}, [], []
    for im in gt["images"]:
        p = _image(img_dir / Path(im["file_name"]).name)
        images[str(im["id"])] = {"file_name": im["file_name"], **image_metrics(p)}
        for j, (x, y, w, h) in enumerate(by_img[im["id"]]):
            xyxy = [x, y, x + w, y + h]
            boxes.append({"image_id": im["id"], "box_index": j, "xyxy": xyxy,
                          **box_metrics(p, xyxy), "vlm": None})
            paths.append(p)
    print(f"[analyze] {run.cls} fold {run.real_n}: photo and box metrics of {len(images)} images, "
          f"{len(boxes)} boxes", flush=True)
    chosen = _vlm_subset(list(range(len(boxes))))
    answers = vlm.measure_boxes(
        engine, run.vlm_cache_dir(),
        [(paths[i], boxes[i]["xyxy"],
          crops_dir / f"{boxes[i]['image_id']}_{boxes[i]['box_index']}.jpg") for i in chosen],
        progress_every=progress_every, label="analyze rho_R")
    for i, ans in zip(chosen, answers):
        boxes[i]["vlm"] = ans
    ref = {**_header(run, engine), "n_images": len(images), "n_boxes": len(boxes),
           "vlm_frac": VLM_FRAC, "images": images, "boxes": boxes}
    ref["distributions"] = reference.val_distributions(ref)
    return ref


def build_segmentation(run, engine, progress_every: int = 50) -> dict:
    from ..tasks.segmentation.masks import mask_metrics
    manifest = json.loads(run.val_selection_path().read_text())
    img_dir, mask_dir = run.val_image_dir(), run.val_mask_dir()
    images, positives, paths = {}, [], {}
    for it in manifest:
        stem, label = it["id"], it["label"]
        p = _image(img_dir / f"{stem}.jpg")
        mask = np.array(Image.open(_image(mask_dir / f"{stem}.png"))) > 0
        rec = {"file_name": f"{stem}.jpg", "label": label, **image_metrics(p),
               **mask_metrics(p, mask), "vlm": None}
        images[stem] = rec
        paths[stem] = p
        # asked only with foreground to describe (every positive has a mask)
        if label == "positive" and rec.get("mask_frac"):
            positives.append(stem)
    print(f"[analyze] {run.cls} fold {run.real_n}: photo and mask metrics of {len(images)} images, "
          f"{len(positives)} positive", flush=True)
    if axes.VLM_KEYS and positives:
        chosen = _vlm_subset(positives)
        answers = vlm.measure_images(engine, run.vlm_cache_dir(), [paths[s] for s in chosen],
                                     progress_every=progress_every, label="analyze rho_R")
        for s, ans in zip(chosen, answers):
            images[s]["vlm"] = ans
    ref = {**_header(run, engine), "n_images": len(images), "n_positive": len(positives),
           "vlm_frac": VLM_FRAC, "images": images}
    ref["distributions"] = reference.val_distributions(ref)
    return ref


def build_classification(run, engine=None, progress_every: int = 0) -> dict:
    labels = json.loads(run.val_selection_path().read_text())
    img_dir = run.val_image_dir()
    images = {}
    for fname in sorted(labels):
        images[fname] = {"file_name": fname, "true": int(labels[fname]),
                         **image_metrics(_image(img_dir / fname))}
    print(f"[analyze] {run.cls} fold {run.real_n}: photo metrics of {len(images)} images", flush=True)
    ref = {"instrument_version": axes.INSTRUMENT_VERSION, "class": run.cls, "real_n": run.real_n,
           "n_images": len(images), "images": images}
    ref["distributions"] = reference.val_distributions(ref)
    return ref


BUILDERS = {"detection": build_detection, "segmentation": build_segmentation,
            "classification": build_classification}


def build_val_reference(run, engine, progress_every: int = 50) -> dict:
    """rho_R for the run's class and fold (`engine`: the runs' VLM instrument, properties/vlm.py;
    classification's NoInstrument)."""
    if run.task.vlm_framing:
        engine.ensure_loaded()              # resolves the served model id, which the file records
    return BUILDERS[run.cfg["class"]["task"]](run, engine, progress_every)


def write(ref: dict, path: Path) -> None:
    """One line of JSON, as the paper's builders wrote it (written to a temporary name, then moved)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(ref))
    tmp.replace(path)
