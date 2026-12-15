"""Classification's feedback evidence: ModelFeedback's accuracy per (axis, bin) and per class, the
style agent's accuracy per capture-style cell, and ImageFeedback's confusion-pair collages.

ModelFeedback: the trained model classifies every val image once (top-1, at the trained image
size). eval.json keeps detection's field names with classification's meanings, so the shared
formatters read it: the unit is the image (`n == n_img`), a bin's `recall` is its accuracy, the
top-level `recall`, `precision` and `f1` are all top-1 accuracy, `TP` / `FP` count right and wrong
images and `n_gt_boxes` the images. Classification adds:
    accuracy, balanced_accuracy, worst_class_recall
    per_class    {class: {n, recall}}
    confusions   [[true, predicted, n], ...], most frequent first
    matched      {file: {pred, true, correct, p_true}}
The strata are the five photo axes (joined against rho_R by file name) and a `class` axis whose bins
are the classes (per-class recall).
    diagnosis_stage/inputs/eval.json          the above
    diagnosis_stage/inputs/eval_detail.json   `matched` alone (the style agent's join)

The style agent's evidence: accuracy per capture-style cell, the val images joined to the style
reference by file name; `n` counts images.
    diagnosis_stage/inputs/style_eval.json

ImageFeedback: the iteration's most frequent confusions (image_feedback.n_pairs), three collages
each (collages.py).
    diagnosis_stage/inputs/confusion_collages/pair_<A>__<B>/   confused.jpg, reference.jpg,
                                                               synthetic.jpg, caption.txt
    diagnosis_stage/inputs/image_eval.json    the pairs (`file_name` is the pair's folder name)
Verbatim from the paper's classification harness.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path

from ...properties import axes as spec
from ...properties.reference import FACETS, facet_bins
from . import collages as cc

CONF = 0.25     # recorded in eval.json as the paper's was; classification takes the argmax


def strata_eval(run, it: int, weights: str, ref: dict) -> dict:
    """Accuracy per (axis, bin) and per class on the val split; writes eval.json and
    eval_detail.json (once)."""
    out_path = run.eval_path(it)
    if out_path.exists():
        return json.load(open(out_path))

    import numpy as np
    import torch
    from ultralytics import YOLO
    from ...training.classify_eval import derive_model_class_map

    labels = json.load(open(run.val_selection_path()))
    img_dir = Path(run.val_image_dir())
    classes = run.classes
    k = len(classes)
    imgsz = int(run.cfg["train"]["imgsz"])

    model = YOLO(weights)
    mapping = derive_model_class_map(model, classes)     # model index -> dataset index
    inv = {v: kk for kk, v in mapping.items()}

    conf = np.zeros((k, k), dtype=np.int64)          # conf[true, pred]
    matched = {}
    for fname in sorted(labels):
        p = img_dir / fname
        if not p.exists():
            continue
        r = model.predict(str(p), imgsz=imgsz, verbose=False)[0]
        probs = r.probs.data.cpu().numpy()
        pred = mapping[int(probs.argmax())]
        true = int(labels[fname])
        conf[true, pred] += 1
        matched[fname] = {"pred": classes[pred], "true": classes[true],
                          "correct": bool(pred == true),
                          "p_true": round(float(probs[inv[true]]), 4)}
    del model
    gc.collect()
    torch.cuda.empty_cache()

    n = int(conf.sum())
    n_correct = int(np.trace(conf))
    n_wrong = n - n_correct
    accuracy = round(n_correct / n, 4) if n else None

    per_class, recalls = {}, []
    for c in range(k):
        n_c = int(conf[c].sum())
        rec = round(float(conf[c, c] / n_c), 3) if n_c else None
        per_class[classes[c]] = {"n": n_c, "recall": rec}
        if rec is not None:
            recalls.append(rec)
    balanced = round(float(np.mean(recalls)), 4) if recalls else None
    worst = round(min(recalls), 4) if recalls else None

    pairs = [[classes[t], classes[p], int(conf[t, p])]
             for t in range(k) for p in range(k) if t != p and conf[t, p] > 0]
    pairs.sort(key=lambda x: -x[2])

    strata = {}
    for axis, meta in spec.AXES.items():
        per_bin = {b: [0, 0] for b in meta["bins"]}   # bin -> [n, n correct]
        for fname, m in matched.items():
            imref = (ref.get("images") or {}).get(fname)
            if not imref:
                continue
            b = spec.bin_of(axis, imref.get(axis))
            if not b:
                continue
            per_bin[b][0] += 1
            per_bin[b][1] += int(m["correct"])
        strata[axis] = {b: {"n": nb, "n_img": nb,
                            "recall": round(h / nb, 3) if nb else None}
                        for b, (nb, h) in per_bin.items()}
    strata["class"] = {name: {"n": v["n"], "n_img": v["n"], "recall": v["recall"]}
                       for name, v in per_class.items()}

    result = {"iter": it, "weights": weights, "conf": CONF, "iou": None,
              "n_gt_boxes": n,
              "recall": accuracy, "precision": accuracy, "f1": accuracy,
              "TP": n_correct, "FP": n_wrong,
              "accuracy": accuracy, "balanced_accuracy": balanced,
              "worst_class_recall": worst,
              "per_class": per_class,
              "confusions": pairs,
              "matched": matched,
              "strata": strata}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    dump_eval_detail(run.eval_detail_path(it), matched)
    return result


def dump_eval_detail(path: Path, matched: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({
        "matched": {fn: matched[fn] for fn in sorted(matched)},
    }))


def load_detail(path: Path) -> dict:
    """eval_detail.json -> {file name: classified correctly}."""
    doc = json.loads(Path(path).read_text())
    return {fn: bool(m.get("correct")) for fn, m in doc["matched"].items()}


# ---------------------------------------------------------------- the style agent's evidence
def load_style_join(run) -> dict:
    """The capture-style reference, joined to the fold's val split by file name."""
    from ...properties.reference import load_style_reference
    return load_style_reference(run.style_reference_path(), labels_path=run.val_selection_path())


def style_strata(matched: dict, ref: dict, facets=FACETS) -> dict:
    """{facet: {bin: {n, n_img, recall}}}, bins by decreasing n; `recall` is the cell's accuracy.
    Images the reference does not cover are skipped."""
    by_file = ref["by_file"]
    out = {}
    for f in facets:
        per_bin = {}
        for fn, hit in matched.items():
            ans = by_file.get(Path(fn).name)
            if ans is None:
                continue
            for b in facet_bins(ans, f):
                n, h = per_bin.get(b, (0, 0))
                per_bin[b] = (n + 1, h + int(bool(hit)))
        out[f] = {b: {"n": n, "n_img": n,
                      "recall": round(h / n, 3) if n else None}
                  for b, (n, h) in sorted(per_bin.items(), key=lambda kv: -kv[1][0])}
    return out


def weakest_cells(strata: dict, overall: float | None, min_n: int = 15,
                  band: float = 0.05, limit: int = 8) -> list[dict]:
    """The cells at least `band` below `overall` with n >= `min_n`, worst first."""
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


# ---------------------------------------------------------------- ImageFeedback
def collages_dir(run, it: int) -> Path:
    return run.diag_in_dir(it) / "confusion_collages"


def stage_worst_images(run, it: int, val_ref: dict) -> dict | None:
    """Build the confusion-pair collages and write image_eval.json. Returns the document, or None
    when there is nothing to show."""
    icfg = run.cfg["image_feedback"]
    eval_result = run.read_json(run.eval_path(it), {}) or {}
    matched = eval_result.get("matched") or {}
    if not matched:
        print(f"[image] iter {it}: SKIPPED — eval.json carries no matched map", flush=True)
        return None

    confusions = eval_result.get("confusions") or []
    n_avail = sum(1 for _t, _p, n in confusions if int(n) > 0)
    pairs = cc.top_pairs(confusions, int(icfg.get("n_pairs", 12)))
    if not pairs:
        print(f"[image] iter {it}: no confusion pair — nothing to analyse", flush=True)
        return None

    # copies of the pixels (not links), so the evidence stays with the iteration that drew it
    labels = json.load(open(run.val_selection_path()))
    classes = run.classes
    src_dir = run.val_image_dir()
    tiles = int(icfg.get("tiles_per_collage", 36))
    per_half = max(1, tiles // 2)
    base = collages_dir(run, it)
    train_folder = run.train_in_dir(it) / "imagefolder" / "train"
    docs = []
    for a, b, count in pairs:
        direct = cc.confused_files(matched, a, b)
        padded = cc.confused_files(matched, b, a) if len(direct) < cc.PAD_MIN else []
        conf_files = (direct + padded)[:tiles]
        pdir = base / cc.pair_dir_name(a, b)
        try:
            n_tiles = cc.build_collage([src_dir / f for f in conf_files],
                                       pdir / "confused.jpg", max_tiles=tiles)
            exclude = set(direct) | set(padded)
            ref_a = cc.sample_reference(labels, classes, a, exclude, per_half,
                                        f"confref|{it}|{a}|{b}|true")
            ref_b = cc.sample_reference(labels, classes, b, exclude, per_half,
                                        f"confref|{it}|{a}|{b}|pred")
            n_a, n_b = cc.build_reference_collage([src_dir / f for f in ref_a],
                                                  [src_dir / f for f in ref_b],
                                                  pdir / "reference.jpg", per_half=per_half)
            syn_a = cc.sample_synthetic(train_folder, a, per_half, f"confsyn|{it}|{a}|{b}|true")
            syn_b = cc.sample_synthetic(train_folder, b, per_half, f"confsyn|{it}|{a}|{b}|pred")
            n_sa, n_sb = cc.build_reference_collage(syn_a, syn_b,
                                                    pdir / "synthetic.jpg", per_half=per_half)
        except Exception as e:  # noqa: BLE001 - a pair that cannot be drawn is left out
            print(f"[image] iter {it}: could not build collages for ({a} -> {b}): {e!r}",
                  flush=True)
            continue
        n_padded = len(conf_files) - min(len(direct), tiles)
        (pdir / "caption.txt").write_text(
            cc.caption_text(a, b, count, min(len(direct), tiles), n_padded, n_a, n_b))
        docs.append({
            "file_name": cc.pair_dir_name(a, b),     # what submit_image_diagnosis's cases name
            "true": a, "pred": b, "count": count,
            "n_direct": min(len(direct), tiles), "n_padded": n_padded,
            "n_confused_tiles": n_tiles, "n_ref_true": n_a, "n_ref_pred": n_b,
            "n_syn_true": n_sa, "n_syn_pred": n_sb,
            "confused_files": conf_files, "reference_true": ref_a, "reference_pred": ref_b,
            "confused_path": str(pdir / "confused.jpg"),
            "reference_path": str(pdir / "reference.jpg"),
            "synthetic_path": str(pdir / "synthetic.jpg"),
        })

    if not docs:
        print(f"[image] iter {it}: no collage could be built — skipping", flush=True)
        return None

    doc = {"iter": it, "n_pairs_available": n_avail,
           "ranking": "confusion count desc over ordered (true, pred) pairs; `worst` entries "
                      "are PAIRS and file_name is the pair directory name",
           "viewed_by": "image_agent (Read, three collages per pair: confused/reference/synthetic)",
           "worst": docs}
    run.image_eval_path(it).parent.mkdir(parents=True, exist_ok=True)
    run.image_eval_path(it).write_text(json.dumps(doc, indent=2))
    print(f"[image] iter {it}: {len(docs)} confusion pair(s) of {n_avail} collaged for "
          f"viewing -> {base}", flush=True)
    return doc
