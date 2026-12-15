"""The task's metric of a trained student on the real val split or the held-out set (a subprocess
of the loop): COCO AP for detection (here), pooled foreground IoU for segmentation
(training/semantic_eval.py), balanced accuracy for classification (training/classify_eval.py).

    python -m reagent.training.evaluate --run-config <run>/config.yaml --split val|heldout_test \
        --weights best.pt --out validate.json [--data-root DIR]

Detections at conf 0.001, NMS IoU 0.7, at most 300 per image (`eval:` in the task config); AP is
COCO's AP@[.5:.95] for the class. Also reports precision and recall at confidence 0.25 (greedy
matching at IoU 0.5).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
from pathlib import Path

PR_CONF_THR = 0.25
PR_IOU_THR = 0.5


def _iou_xywh(a, b):
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ax1, ay1, bx1, by1 = ax0 + aw, ay0 + ah, bx0 + bw, by0 + bh
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def greedy_precision_recall(detections, gt, image_ids, cat_id, iou_thr=PR_IOU_THR,
                            conf_thr=PR_CONF_THR):
    """One confusion matrix at one confidence: greedy score-sorted matching at IoU >= iou_thr."""
    gt_by_image = {}
    n_gt = 0
    for img_id in image_ids:
        ann_ids = gt.getAnnIds(imgIds=[img_id], catIds=[cat_id], iscrowd=False)
        boxes = [gt.anns[a]["bbox"] for a in ann_ids]
        gt_by_image[img_id] = {"boxes": boxes, "claimed": [False] * len(boxes)}
        n_gt += len(boxes)
    dets = sorted((d for d in detections
                   if d["image_id"] in gt_by_image and d["score"] >= conf_thr),
                  key=lambda d: -d["score"])
    tp = fp = 0
    for d in dets:
        bucket = gt_by_image[d["image_id"]]
        best_iou, best_j = 0.0, -1
        for j, gtb in enumerate(bucket["boxes"]):
            if bucket["claimed"][j]:
                continue
            iou = _iou_xywh(d["bbox"], gtb)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou >= iou_thr:
            bucket["claimed"][best_j] = True
            tp += 1
        else:
            fp += 1
    fn = n_gt - tp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {"precision_at_conf": conf_thr, "precision": round(precision, 4),
            "recall": round(recall, 4), "tp": tp, "fp": fp, "fn": fn, "n_gt": n_gt}


def evaluate_detection_ap(model, image_dir, image_id_list, gt_coco_json, cat_id,
                          model_class_index, imgsz=640, conf=0.001, iou=0.7, max_det=300,
                          verbose=True) -> dict:
    """{AP, AP50, n_dets, n_images, precision_at_conf, precision, recall, tp, fp, fn, n_gt}."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO(gt_coco_json)
    if model_class_index is None:
        pr = greedy_precision_recall([], gt, image_id_list, cat_id)
        return {"AP": 0.0, "AP50": 0.0, "n_dets": 0, "n_images": len(image_id_list), **pr}
    id2name = {img_id: gt.loadImgs([img_id])[0]["file_name"] for img_id in image_id_list}
    paths, ids, missing = [], [], 0
    for img_id in image_id_list:
        p = os.path.join(image_dir, os.path.basename(id2name[img_id]))
        if os.path.exists(p):
            paths.append(p)
            ids.append(img_id)
        else:
            missing += 1
    if missing and verbose:
        print(f"[eval] WARNING: {missing} image files not found in {image_dir}", flush=True)
    detections = []
    for img_id, p in zip(ids, paths):
        kw = dict(conf=conf, iou=iou, max_det=max_det, imgsz=imgsz, verbose=False)
        try:
            r = model.predict(p, **kw)[0]
        except ValueError:                  # a truncated JPEG: score cv2's decode of it
            import cv2
            arr = cv2.imread(p)
            if arr is None:
                raise
            print(f"[eval] WARNING: ultralytics could not read {p}; scored cv2.imread's decode",
                  flush=True)
            r = model.predict(arr, **kw)[0]
        b = r.boxes
        if b is None or b.shape[0] == 0:
            continue
        cls = b.cls.cpu().numpy().astype(int)
        xywh = b.xywh.cpu().numpy()
        confs = b.conf.cpu().numpy()
        for i in range(len(cls)):
            if cls[i] != model_class_index:
                continue
            cx, cy, w, h = xywh[i]
            detections.append({"image_id": int(img_id), "category_id": int(cat_id),
                               "bbox": [float(cx - w / 2.0), float(cy - h / 2.0), float(w), float(h)],
                               "score": float(confs[i])})
    if not detections:
        pr = greedy_precision_recall([], gt, ids, cat_id)
        return {"AP": 0.0, "AP50": 0.0, "n_dets": 0, "n_images": len(ids), **pr}
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(detections)
        ev = COCOeval(gt, dt, iouType="bbox")
        ev.params.imgIds = list(ids)
        ev.params.catIds = [cat_id]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    ap, ap50 = float(ev.stats[0]), float(ev.stats[1])
    pr = greedy_precision_recall(detections, gt, ids, cat_id)
    if verbose:
        print(f"[eval] images={len(ids)} dets={len(detections)} AP={ap:.4f} AP50={ap50:.4f} "
              f"P@{pr['precision_at_conf']}={pr['precision']:.4f} "
              f"R@{pr['precision_at_conf']}={pr['recall']:.4f}", flush=True)
    return {"AP": round(ap, 4), "AP50": round(ap50, 4),
            "n_dets": len(detections), "n_images": len(ids), **pr}


def derive_model_class_index(model, class_name):
    """The model's class index named `class_name`; 0 for a one-class model; None if a multi-class
    model has no such class."""
    names = model.names
    matches = [i for i, nm in names.items() if nm == class_name]
    if len(matches) == 1:
        return matches[0]
    if len(names) == 1:
        return list(names.keys())[0]
    if len(matches) == 0:
        return None
    raise ValueError(f"ambiguous: {len(matches)} classes named '{class_name}' in model.names")


def main(argv=None) -> int:
    import yaml
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--split", choices=["val", "heldout_test"], required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--data-root", default=None)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.run_config).read_text())
    # Paths as reagent/rundir.py lays them out; the loop's modules are not imported here, so this
    # process keeps PIL's defaults, as the paper's evaluation did.
    from ..config import REPO
    data_root = Path(a.data_root or os.environ.get("REAGENT_DATA") or REPO / "data")
    class_dir = data_root / cfg["data"]["dir"]
    if cfg["class"]["task"] in ("segmentation", "classification"):
        if cfg["class"]["task"] == "segmentation":
            from .semantic_eval import run_split
        else:
            from .classify_eval import run_split
        result = run_split(cfg, class_dir, a.weights, a.split, out_path=a.out)
        print(json.dumps({k: v for k, v in result.items() if k not in ("per_class", "confusions")},
                         indent=2))
        return 0
    cls = cfg["class"]["name"]
    if a.split == "val":
        img_dir = class_dir / "images" / "val"
        gt = class_dir / "splits" / f"fold_{int(cfg['run']['real_n']):04d}_gt.json"
        keys, tag = ("val_AP", "val_AP50"), "val"
    else:
        img_dir, gt = class_dir / "images" / "heldout", class_dir / "splits" / "heldout_gt.json"
        keys, tag = ("heldout_AP", "heldout_AP50"), "heldout_test"
    for p, what in [(img_dir, f"{tag} image dir"), (gt, f"{tag} GT")]:
        if not Path(p).exists():
            sys.exit(f"[eval] FATAL: missing {what}: {p}")
    ev = cfg["eval"]
    from ultralytics import YOLO
    model = YOLO(a.weights)
    idx = derive_model_class_index(model, cls)
    ids = [im["id"] for im in json.load(open(gt))["images"]]
    print(f"[eval] weights={a.weights} class='{cls}' split={tag} images={len(ids)} "
          f"conf={ev['conf']}", flush=True)
    r = evaluate_detection_ap(model, str(img_dir), ids, str(gt), cfg["data"]["category_id"], idx,
                              imgsz=cfg["train"]["imgsz"], conf=ev["conf"], iou=ev["nms_iou"],
                              max_det=ev["max_det"])
    result = {"weights": a.weights, "class": cls, "split": tag, "metric": ev["metric"],
              keys[0]: r["AP"], keys[1]: r["AP50"],
              "n_dets": r["n_dets"], "n_images": r["n_images"],
              "precision_at_conf": r["precision_at_conf"], "precision": r["precision"],
              "recall": r["recall"], "tp": r["tp"], "fp": r["fp"], "fn": r["fn"], "n_gt": r["n_gt"]}
    print(json.dumps(result, indent=2))
    if a.out:
        json.dump(result, open(a.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
