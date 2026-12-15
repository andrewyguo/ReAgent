"""A detection class from Objects365 (the official zhiyuan_objv2_{train,val}.json and images).

Positives are images with at least one non-crowd box of the category and no crowd box of it;
negatives are images with no box of it at all. R comes from Objects365 train, the held-out set
from Objects365 val, as in the paper.

  held-out (`heldout_spec`, the paper's recipe): Random(42) draws the positives
    (sorted(sample(sorted(pool), n_pos))), then the negatives with the same generator. Labelled by
    the annotator; a new class drops the positives it cannot label (the paper kept them, unboxed).
  folds: a seeded shuffle of the positives, labelled in that order until the largest fold is full
    (positives the annotator cannot label are skipped), and a seeded shuffle of the negatives; the
    base folds are prefixes of the two, fold 50 and fold 750 come from them as in common.py.
  cross-validation: common.cv_splits with seed 20260830 (detection's; segmentation's is 20260829).

The paper's own folds cannot be rebuilt this way (their negatives came from one host's image pool,
their labels from an unpinned GroundingDINO, and helicopter's and saxophone's extra positives carry
Objects365's human boxes); what the recipes above do reproduce, checked against the paper's files:
the held-out membership, fold 50 and fold 750 from fold 1000, and every cv file.

Negatives keep their Objects365 ids (the paper gave them synthetic ids from 990000000; nothing in
the release reads the id ranges).
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

from common import (NEG_RATIO, cv_splits, drop_every_4th, dump_compact, dump_indent2, fold50,
                    fold_name, place, write_text)

HELDOUT_SEED = 42
FOLD_SEED = 20260830
CV_SEED = 20260830

# GroundingDINO on real images, with the settings the paper relabelled its held-out sets with.
REAL_GD = {"text": None, "box_thr": 0.30, "text_thr": 0.25, "min_area": 0.0, "max_area": 0.9,
           "max_boxes": 8, "tile_recovery": True, "rotation_recovery": True}


def load_annotations(path: Path, cat_ids) -> dict:
    """The parts of an Objects365 annotation file the builder reads, for the given categories:
    {"images": {id: {id, file_name, width, height}}, "cats": {cat: {"noncrowd", "crowd", "any",
    "anns"}}} (file names reduced to the base name)."""
    with open(path) as f:
        raw = json.load(f)
    images = {im["id"]: {"id": im["id"], "file_name": os.path.basename(im["file_name"]),
                         "width": im["width"], "height": im["height"]} for im in raw["images"]}
    cats = {c: {"noncrowd": set(), "crowd": set(), "any": set(), "anns": []} for c in cat_ids}
    for a in raw["annotations"]:
        c = cats.get(a["category_id"])
        if c is None:
            continue
        c["any"].add(a["image_id"])
        c["anns"].append(a)
        (c["noncrowd"] if a.get("iscrowd", 0) == 0 else c["crowd"]).add(a["image_id"])
    return {"images": images, "cats": cats}


def pools(ann: dict, cat_id: int) -> tuple[list, list]:
    c = ann["cats"][cat_id]
    return sorted(c["noncrowd"] - c["crowd"]), sorted(set(ann["images"]) - c["any"])


def heldout_spec(val: dict, cat_id: int, cls: str, n_pos: int, n_neg: int,
                 seed: int = HELDOUT_SEED) -> dict:
    """heldout.json: the membership and how it was drawn, in the paper's format."""
    pos_pool, neg_pool = pools(val, cat_id)
    rng = random.Random(seed)
    pos_sel = sorted(rng.sample(pos_pool, min(n_pos, len(pos_pool))))
    neg_sel = sorted(rng.sample(neg_pool, n_neg))
    sel = set(pos_sel) | set(neg_sel)
    n_inst = sum(1 for a in val["cats"][cat_id]["anns"]
                 if a["image_id"] in sel and a.get("iscrowd", 0) == 0)
    return {"class_name": cls, "category_id": cat_id, "seed": seed,
            "source": "object365 val (zhiyuan_objv2_val.json)",
            "positive_def": "image has >=1 non-crowd box of the class AND ZERO crowd boxes of the class",
            "negative_def": "image has NO box of the class (crowd or not)",
            "n_images": len(sel), "n_positive": len(pos_sel), "n_negative": len(neg_sel),
            "n_instances": n_inst, "positive_image_ids": pos_sel, "negative_image_ids": neg_sel,
            "crowd_free_positive_pool_available": len(pos_pool)}


def subset_gt(gt: dict, pos_ids, neg_ids) -> dict:
    """A COCO file for a subset of a larger one: the positives' images (sorted) with their boxes
    renumbered from 1, then the negatives' (as the paper's fold 50 and fold 750 files are)."""
    images_by_id = {im["id"]: im for im in gt["images"]}
    anns_by_img: dict = {}
    for a in gt["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)
    images, annotations, aid = [], [], 1
    for iid in sorted(pos_ids):
        images.append(images_by_id[iid])
        for a in anns_by_img[iid]:
            annotations.append({**a, "id": aid})
            aid += 1
    for iid in sorted(neg_ids):
        images.append(images_by_id[iid])
    return {"images": images, "annotations": annotations, "categories": gt["categories"]}


def pos_neg(gt: dict) -> tuple[list, list]:
    """A COCO file's positives (images with a box) and negatives."""
    pos = sorted({a["image_id"] for a in gt["annotations"]})
    return pos, sorted({im["id"] for im in gt["images"]} - set(pos))


def derived_folds(gt1000: dict, sizes) -> dict:
    """Fold 50 and fold 750 from fold 1000's COCO file: {n: (fold ids, COCO file)}."""
    pos, neg = pos_neg(gt1000)
    out = {}
    if 50 in sizes:
        p, n = fold50(pos, neg)
        out[50] = (sorted(set(p) | set(n)), subset_gt(gt1000, p, n))
    if 750 in sizes:
        p, n = drop_every_4th(pos), drop_every_4th(neg)
        out[750] = (sorted(p + n), subset_gt(gt1000, p, n))
    return out


def cv_texts(gt: dict, n: int, seed: int = CV_SEED) -> dict:
    pos, neg = pos_neg(gt)
    return {f"cv_{n:04d}_cv{k}.json": dump_indent2({"train": tr, "val": vp + vn})
            for k, (tr, vp, vn) in enumerate(cv_splits(pos, neg, n, seed))}


# ---- labelling -----------------------------------------------------------------------------------
class Labeller:
    """`boxes(image_id, path)` -> [{"xyxy", "score"}] or [] (no label), memoized.
    `gd`: the release's GroundingDINO with the paper's real-image settings; `dataset`: Objects365's
    own non-crowd boxes (no model: for CPU sanity runs, or human-labelled data)."""

    def __init__(self, kind: str, display: str, ann: dict, cat_id: int, text: str | None = None):
        self.kind, self.display, self.ann, self.cat_id = kind, display, ann, cat_id
        self.text = text
        self.cache: dict = {}
        self._det = None

    def boxes(self, image_id: int, path: Path) -> list:
        if image_id not in self.cache:
            if self.kind == "dataset":
                out = [{"xyxy": [a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2],
                                 a["bbox"][1] + a["bbox"][3]], "score": 1.0}
                       for a in self.ann["cats"][self.cat_id]["anns"]
                       if a["image_id"] == image_id and a.get("iscrowd", 0) == 0]
            elif self.kind == "gd":
                if self._det is None:
                    from reagent.models import HF_MODELS
                    from reagent.tasks.detection.annotator import Detector
                    m = HF_MODELS["gd"]
                    self._det = Detector(m.repo, m.revision)
                r = self._det.annotate(path, {**REAL_GD, "text": self.text}, self.display)
                out = r["boxes"]
            else:
                raise SystemExit(f"unknown annotator {self.kind!r} (gd, dataset)")
            self.cache[image_id] = out
        return self.cache[image_id]

    def close(self):
        if self._det is not None:
            self._det.unload()


def coco(images: list, boxes: dict, cat_id: int, cls: str) -> dict:
    """A COCO file over `images` (positives first, each with its boxes; then negatives)."""
    anns, aid = [], 1
    for im in images:
        for b in boxes.get(im["id"], []):
            x0, y0, x1, y1 = b["xyxy"]
            anns.append({"id": aid, "image_id": im["id"], "category_id": cat_id,
                         "bbox": [x0, y0, x1 - x0, y1 - y0], "area": (x1 - x0) * (y1 - y0),
                         "iscrowd": 0})
            aid += 1
    return {"images": images, "annotations": anns, "categories": [{"id": cat_id, "name": cls}]}


def take_labelled(order: list, n: int, lab: Labeller, ann: dict, image_path) -> tuple[list, dict]:
    """The first n positives of `order` the annotator labels, and their boxes."""
    kept, boxes = [], {}
    for iid in order:
        b = lab.boxes(iid, image_path(ann["images"][iid]["file_name"]))
        if b:
            kept.append(iid)
            boxes[iid] = b
            if len(kept) == n:
                return kept, boxes
    raise SystemExit(f"only {len(kept)} labelled positives; the largest fold needs {n}")


def image_finder(src: Path):
    """file name -> path under an Objects365 image tree (any layout: the official patch*/ dirs)."""
    index: dict = {}

    def find(name: str) -> Path:
        if not index:
            for root, _dirs, files in os.walk(src):
                for f in files:
                    index.setdefault(f, Path(root) / f)
        if name not in index:
            raise SystemExit(f"{name} is not under {src}")
        return index[name]
    return find


def build(train: dict, val: dict, cat_id: int, cls: str, display: str, sizes, *, out: Path,
          images_train: Path, images_val: Path, annotator: str, text: str | None,
          heldout_pos: int, heldout_neg: int, link: bool, seed: int = FOLD_SEED) -> dict:
    """Write splits/, images/ and labels/ for a new class. Returns a summary."""
    from reagent.tasks.detection.labels import yolo_label_lines
    sizes = sorted(sizes)
    base = [n for n in sizes if n not in (50, 750)] or [max(sizes)]
    n_max = max(base)
    find_tr, find_va = image_finder(images_train), image_finder(images_val)
    pos_pool, neg_pool = pools(train, cat_id)
    rng = random.Random(seed)
    pos_order = rng.sample(pos_pool, len(pos_pool))
    lab_tr = Labeller(annotator, display, train, cat_id, text)
    val_pos, val_boxes = take_labelled(pos_order, n_max, lab_tr, train, find_tr)
    if len(neg_pool) < n_max * NEG_RATIO:
        raise SystemExit(f"only {len(neg_pool)} negatives; fold {n_max} needs {n_max * NEG_RATIO}")
    val_neg = rng.sample(neg_pool, n_max * NEG_RATIO)
    pool_imgs = ([train["images"][i] for i in sorted(val_pos)]
                 + [train["images"][i] for i in sorted(val_neg)])
    pool_gt = coco(pool_imgs, val_boxes, cat_id, cls)
    files, fold_gts = {}, {}
    for n in base:
        p, q = sorted(val_pos[:n]), sorted(val_neg[:n * NEG_RATIO])
        fold_gts[n] = (sorted(p + q), subset_gt(pool_gt, p, q))
    if 1000 in fold_gts:
        fold_gts.update(derived_folds(fold_gts[1000][1], [s for s in sizes if s == 750]))
    elif 750 in sizes:
        raise SystemExit("fold 750 is fold 1000 minus every 4th image: build fold 1000 too")
    if 50 in sizes and 50 not in fold_gts:
        p, q = fold50(*pos_neg(fold_gts[n_max][1]))
        fold_gts[50] = (sorted(p + q), subset_gt(fold_gts[n_max][1], p, q))
    for n in sizes:
        ids, gt = fold_gts[n]
        files[f"{fold_name(n)}.json"] = dump_compact(ids)
        files[f"{fold_name(n)}_gt.json"] = dump_compact(gt)
        files.update(cv_texts(gt, n))

    spec = heldout_spec(val, cat_id, cls, heldout_pos, heldout_neg)
    lab_va = Labeller(annotator, display, val, cat_id, text)
    h_boxes = {i: lab_va.boxes(i, find_va(val["images"][i]["file_name"]))
               for i in spec["positive_image_ids"]}
    dropped = sorted(i for i, b in h_boxes.items() if not b)
    kept = [i for i in spec["positive_image_ids"] if h_boxes[i]]
    spec = {**spec, "n_images": len(kept) + spec["n_negative"], "n_positive": len(kept),
            "positive_image_ids": kept, "dropped_unlabelled_positives": dropped,
            "annotator": annotator}
    h_imgs = [val["images"][i] for i in kept] + [val["images"][i] for i in spec["negative_image_ids"]]
    files["heldout.json"] = dump_compact(spec)
    files["heldout_gt.json"] = dump_compact(coco(h_imgs, h_boxes, cat_id, cls))
    for name, text_ in files.items():
        write_text(out / "splits" / name, text_)

    union_pos = sorted({i for n in sizes for i in pos_neg(fold_gts[n][1])[0]})
    union_all = sorted({im["id"] for n in sizes for im in fold_gts[n][1]["images"]})
    for split, ids, ann, find, bx in (("val", union_all, train, find_tr, val_boxes),
                                      ("heldout", [im["id"] for im in h_imgs], val, find_va, h_boxes)):
        for iid in ids:
            im = ann["images"][iid]
            place(find(im["file_name"]), out / "images" / split / im["file_name"], link)
            if bx.get(iid):
                write_text(out / "labels" / split / (Path(im["file_name"]).stem + ".txt"),
                           yolo_label_lines(bx[iid], im["width"], im["height"]))
    lab_tr.close()
    lab_va.close()
    return {"folds": {n: len(fold_gts[n][0]) for n in sizes}, "val_positives": len(union_pos),
            "heldout": {"positives": len(kept), "negatives": spec["n_negative"],
                        "dropped": len(dropped)}}
