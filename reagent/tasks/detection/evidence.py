"""Detection's feedback evidence: ModelFeedback's recall per (axis, bin), the style agent's recall
per capture-style cell, and ImageFeedback's worst images with their dossiers.

ModelFeedback: the trained model runs over every val image (conf 0.25, NMS 0.7); a prediction
matches a GT box at IoU >= 0.5, greedily, highest confidence first. Each GT box carries its bins
from rho_R (the val reference, measured once and only loaded), so recall per bin is a join, not a
re-measurement.
    diagnosis_stage/inputs/eval.json          recall / TP / FP / precision / F1, and the strata
    diagnosis_stage/inputs/eval_detail.json   per-box hit or miss, and per-image counts

The style agent's evidence is a join of that pass's per-box hit map with the capture style of every
val image (style reference): an image's boxes all carry its style; `n` counts boxes and `n_img`
images; `degradation` is multi-select, so an image can be in several of its bins.
    diagnosis_stage/inputs/style_eval.json    the strata, the weakest cells, and real capture
                                              descriptions of val images in each of them

ImageFeedback: severity is the sum of `area_frac` over an image's GT boxes the model MISSED (how
much of the frame it failed to find), so a fully detected image never appears and big misses rank
first. False positives do not rank an image but travel in its dossier.
    diagnosis_stage/inputs/worst_images/   a copy of each image, and a crop of its first missed box
    diagnosis_stage/inputs/image_eval.json the ranked dossiers
"""
from __future__ import annotations

import gc
import json
from collections import defaultdict
from pathlib import Path

from ...properties import axes as spec
from ...properties.reference import FACETS, box_value, facet_bins

CONF = 0.25
IOU_THR = 0.5


def _iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def strata_eval(run, it: int, weights: str, ref: dict) -> dict:
    """Recall per (axis, bin) on the val split; writes eval.json and eval_detail.json (once)."""
    out_path = run.eval_path(it)
    if out_path.exists():
        return json.load(open(out_path))

    import torch
    from ultralytics import YOLO
    gt = json.load(open(run.val_gt_path()))
    img_dir = run.val_image_dir()
    by_img, crowd_by_img = defaultdict(list), defaultdict(list)
    for a in gt["annotations"]:
        x, y, w, h = a["bbox"]
        (crowd_by_img if a.get("iscrowd") else by_img)[a["image_id"]].append([x, y, x + w, y + h])
    model = YOLO(weights)

    matched = {}    # (image_id, box_index) -> found
    per_image = {}  # image_id -> {file_name, n_gt, n_hit, n_fp, n_pred, max_conf}
    TP = FP = 0
    for im in gt["images"]:
        p = img_dir / Path(im["file_name"]).name
        if not p.exists():
            continue
        gtb = by_img[im["id"]]
        try:
            r = model.predict(str(p), conf=CONF, iou=0.7, max_det=300, verbose=False)[0]
        except ValueError:
            # a truncated JPEG: ultralytics' decoder returns nothing; cv2.imread reads what is there
            import cv2
            arr = cv2.imread(str(p))
            if arr is None:
                raise
            r = model.predict(arr, conf=CONF, iou=0.7, max_det=300, verbose=False)[0]
        preds = sorted(
            (list(map(float, xyxy)) + [float(c)]
             for xyxy, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())),
            key=lambda z: -z[4])
        hit = set()
        img_fp = 0
        for pb in preds:
            best_j, best_v = -1, 0.0
            for j, g in enumerate(gtb):
                if j in hit:
                    continue
                v = _iou(pb[:4], g)
                if v > best_v:
                    best_v, best_j = v, j
            if best_v >= IOU_THR and best_j >= 0:
                hit.add(best_j)
                TP += 1
            elif not any(_iou(pb[:4], cb) >= 0.3 for cb in crowd_by_img[im["id"]]):
                FP += 1
                img_fp += 1
        for j in range(len(gtb)):
            matched[(im["id"], j)] = j in hit
        per_image[im["id"]] = {"file_name": im["file_name"], "n_gt": len(gtb),
                               "n_hit": len(hit), "n_fp": img_fp, "n_pred": len(preds),
                               "max_conf": round(max((p[4] for p in preds), default=0.0), 4)}
    del model
    gc.collect()
    torch.cuda.empty_cache()

    img_bin = {}
    for iid, imref in ref["images"].items():
        img_bin[int(iid)] = {ax: spec.bin_of(ax, imref.get(ax)) for ax in spec.IMAGE_AXES}
    strata = {}
    for axis, meta in spec.AXES.items():
        per_bin = {b: [0, 0] for b in meta["bins"]}   # bin -> [n_gt, n_hit]
        # `n` counts GT boxes on every axis (an image axis counts the boxes inside its images);
        # `n_img` counts distinct images
        imgs = {b: set() for b in meta["bins"]}
        for box in ref["boxes"]:
            key = (box["image_id"], box["box_index"])
            if key not in matched:
                continue
            b = (spec.bin_of(axis, box_value(box, axis)) if meta["unit"] == "box"
                 else img_bin.get(box["image_id"], {}).get(axis))
            if not b:
                continue
            per_bin[b][0] += 1
            per_bin[b][1] += int(matched[key])
            imgs[b].add(box["image_id"])
        strata[axis] = {b: {"n": n, "n_img": len(imgs[b]),
                            "recall": round(h / n, 3) if n else None}
                        for b, (n, h) in per_bin.items()}

    n_gt = sum(1 for v in matched.values())
    n_hit = sum(1 for v in matched.values() if v)
    recall = n_hit / n_gt if n_gt else None
    precision = TP / (TP + FP) if TP + FP else None
    result = {"iter": it, "weights": weights, "conf": CONF, "iou": IOU_THR,
              "n_gt_boxes": n_gt, "recall": round(recall, 4) if recall is not None else None,
              "TP": TP, "FP": FP,
              "precision": round(precision, 4) if precision is not None else None,
              # one operating point (conf CONF, IoU IOU_THR); not comparable to AP
              "f1": round(2 * precision * recall / (precision + recall), 4)
                    if precision and recall else None,
              "strata": strata}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    dump_eval_detail(run.eval_detail_path(it), matched, per_image)
    return result


def style_strata(matched: dict, ref: dict, facets=FACETS) -> dict:
    """{facet: {bin: {n, n_img, recall}}}, bins by decreasing n. Boxes in images the reference does
    not cover are skipped."""
    by_id = ref["by_id"]
    out = {}
    for f in facets:
        per_bin, imgs = {}, {}
        for (iid, _bi), hit in matched.items():
            ans = by_id.get(int(iid))
            if ans is None:
                continue
            for b in facet_bins(ans, f):
                n, h = per_bin.get(b, (0, 0))
                per_bin[b] = (n + 1, h + int(bool(hit)))
                imgs.setdefault(b, set()).add(int(iid))
        out[f] = {b: {"n": n, "n_img": len(imgs[b]),
                      "recall": round(h / n, 3) if n else None}
                  for b, (n, h) in sorted(per_bin.items(), key=lambda kv: -kv[1][0])}
    return out


def weakest_cells(strata: dict, overall: float | None, min_n: int = 15,
                  band: float = 0.05, limit: int = 8) -> list[dict]:
    """The cells at least `band` below `overall` recall with n >= `min_n`, worst first."""
    if overall is None:
        return []
    rows = []
    for facet, bins in strata.items():
        for b, s in bins.items():
            if s["n"] >= min_n and s["recall"] is not None and s["recall"] <= overall - band:
                rows.append({"facet": facet, "bin": b, "n": s["n"], "n_img": s["n_img"],
                             "recall": s["recall"], "deficit": round(overall - s["recall"], 3)})
    rows.sort(key=lambda r: -r["deficit"])
    return rows[:limit]


def load_style_join(run) -> dict:
    """The capture-style reference, joined to the val split's image ids (the COCO-style GT)."""
    from ...properties.reference import load_style_reference
    return load_style_reference(run.style_reference_path(), run.val_gt_path())


def load_matched(path: Path) -> dict:
    """eval_detail.json -> {(image_id, box_index): found}."""
    doc = json.loads(Path(path).read_text())
    return {(int(a), int(b)): bool(h) for a, b, h in doc["matched"]}


def load_per_image(path: Path) -> dict:
    """eval_detail.json -> {image_id: {file_name, n_gt, n_hit, n_fp, n_pred, max_conf}}."""
    doc = json.loads(Path(path).read_text())
    return {int(k): v for k, v in (doc.get("per_image") or {}).items()}


def dump_eval_detail(path: Path, matched: dict, per_image: dict | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({
        "matched": [[int(k[0]), int(k[1]), bool(v)] for k, v in sorted(matched.items())],
        "per_image": {str(k): v for k, v in sorted((per_image or {}).items())},
    }))


def severity(image_id: int, matched: dict, boxes_by_image: dict) -> tuple[float, list]:
    """(sum of missed area_frac, the missed boxes). A box the eval did not cover is skipped."""
    total, missed = 0.0, []
    for b in boxes_by_image.get(image_id, []):
        key = (b["image_id"], b["box_index"])
        if key not in matched or matched[key]:
            continue
        area = box_value(b, "area_frac") or 0.0
        total += float(area)
        missed.append(b)
    return total, missed


def rank_worst(matched: dict, ref_boxes: list, per_image: dict, n: int,
               min_area_frac: float = 0.0) -> list:
    """The `n` worst images by severity (ties by file name), each with its missed boxes. Misses
    smaller than `min_area_frac` are left out of the sum."""
    by_img = {}
    for b in ref_boxes:
        if (box_value(b, "area_frac") or 0.0) >= min_area_frac:
            by_img.setdefault(b["image_id"], []).append(b)

    rows = []
    for iid in {k[0] for k in matched}:
        s, missed = severity(iid, matched, by_img)
        if s <= 0 or not missed:
            continue
        meta = per_image.get(iid, {}) or per_image.get(str(iid), {}) or {}
        rows.append({
            "image_id": iid, "file_name": meta.get("file_name"),
            "severity": round(s, 5),
            "n_gt": meta.get("n_gt"), "n_hit": meta.get("n_hit"),
            "n_missed": len(missed), "n_fp": meta.get("n_fp"),
            "n_pred": meta.get("n_pred"), "max_conf": meta.get("max_conf"),
            "missed_boxes": missed,
        })
    rows.sort(key=lambda r: (-r["severity"], str(r["file_name"])))
    return rows[:n]


# The attributes a dossier shows for a missed box: the geometric ones and the fire-extinguisher
# questions, as in the paper's runs (a helicopter or saxophone box shows its geometric ones).
DOSSIER_AXES = ("area_frac", "edge_prox", "fg_brightness",
                "fe_occlusion", "fe_color", "fe_orientation", "fe_mount")


def box_facts(box: dict, axes=DOSSIER_AXES) -> dict:
    """The measured attributes of one missed box, read off rho_R."""
    out = {}
    for ax in axes:
        v = box_value(box, ax)
        if v is not None:
            out[ax] = round(v, 5) if isinstance(v, float) else v
    return out


def dossier(row: dict, style: dict | None) -> dict:
    """One image's case file: why it ranked, what was missed, and how it was captured."""
    return {
        "file_name": row["file_name"], "image_id": row["image_id"],
        "severity": row["severity"],
        "detection": {k: row[k] for k in ("n_gt", "n_hit", "n_missed", "n_fp",
                                          "n_pred", "max_conf")},
        "missed": [box_facts(b) for b in row["missed_boxes"]],
        "style": {k: v for k, v in (style or {}).items()} or None,
    }


def stage_worst_images(run, it: int, val_ref: dict) -> dict | None:
    """Rank the worst images, copy them (and a crop of the first missed box) into the iteration,
    and write image_eval.json. Returns the document, or None when there is nothing to show."""
    from ...properties.reference import load_style_reference
    from ...properties.vlm import make_crop

    icfg = run.cfg["image_feedback"]
    try:
        matched = load_matched(run.eval_detail_path(it))
        per_image = load_per_image(run.eval_detail_path(it))
    except Exception as e:  # noqa: BLE001
        print(f"[image] iter {it}: SKIPPED — no eval detail ({e!r})", flush=True)
        return None

    n = int(icfg.get("n_images", 12))
    worst = rank_worst(matched, val_ref.get("boxes") or [], per_image, n,
                       min_area_frac=float(icfg.get("min_area_frac", 0.0)))
    if not worst:
        print(f"[image] iter {it}: no image has a missed target — nothing to analyse", flush=True)
        return None
    n_any = len({iid for (iid, _bi), hit in matched.items() if not hit})

    styles = {}
    try:
        styles = load_style_reference(run.style_reference_path()).get("by_file", {})
    except Exception as e:  # noqa: BLE001 - the dossiers are fine without capture styles
        print(f"[image] iter {it}: no style reference for the dossiers ({e!r})", flush=True)

    # copies, so the pixels a diagnosis was drawn from stay with the iteration
    src_dir = run.val_image_dir()
    look_dir = run.image_look_dir(it)
    look_dir.mkdir(parents=True, exist_ok=True)
    docs = []
    for rank, row in enumerate(worst, 1):
        d = dossier(row, styles.get(row["file_name"]))
        src = src_dir / row["file_name"]
        dst = look_dir / f"{rank:02d}_{row['file_name']}"
        try:
            dst.write_bytes(src.read_bytes())
            d["image_path"] = str(dst)
        except Exception as e:  # noqa: BLE001
            print(f"[image] iter {it}: could not stage {row['file_name']}: {e!r}", flush=True)
            continue
        # the crop is what tells which object in a busy frame was missed
        if row["missed_boxes"]:
            b = row["missed_boxes"][0]
            try:
                d["crop_path"] = str(make_crop(dst, b["xyxy"],
                                               look_dir / f"{rank:02d}_crop_{row['file_name']}"))
            except Exception as e:  # noqa: BLE001
                print(f"[image] iter {it}: crop failed on {row['file_name']}: {e!r}", flush=True)
        docs.append(d)

    if not docs:
        print(f"[image] iter {it}: no image could be staged for viewing — skipping", flush=True)
        return None

    doc = {"iter": it, "n_images_with_misses": n_any, "ranking": "sum of missed area_frac",
           "viewed_by": "image_agent (Read)", "worst": docs}
    run.image_eval_path(it).parent.mkdir(parents=True, exist_ok=True)
    run.image_eval_path(it).write_text(json.dumps(doc, indent=2))
    print(f"[image] iter {it}: {len(docs)} worst images of {n_any} with misses staged for "
          f"viewing -> {look_dir}", flush=True)
    return doc


load_detail = load_matched          # what the style cells are grouped from: the per-box hit map
