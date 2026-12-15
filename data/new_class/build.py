#!/usr/bin/env python3
"""Prepare a class the paper did not use: its folds, its held-out set, their labels, and the class
files a run needs.

    # segmentation, from ADE20K (ADEChallengeData2016; the class's index in objectInfo150.txt)
    python data/new_class/build.py ade20k --class bed --ade-id 8 --ade-dir DIR

    # detection, from Objects365 (the official annotation files and image folders)
    python data/new_class/build.py objects365 --class kite --category-id ID \
        --train-json zhiyuan_objv2_train.json --val-json zhiyuan_objv2_val.json \
        --images-train DIR --images-val DIR

    # classification, from two ImageFolders (one folder per class)
    python data/new_class/build.py imagefolder --class mydata --train-dir DIR --heldout-dir DIR

Writes <data root>/<dataset>/<class>/ in the layout the paper's classes have (splits/, images/,
labels/ or views/), then configs/classes/<class>.yaml and reagent/assets/axes/<task>/<class>.yaml.
Then build the analysis a run reads before iteration 1 (scripts/analyze.py) and run as usual
(scripts/run.py --class <class>).

  --annotator   who labels R and the held-out set: the task's annotator (sam3 for segmentation,
                gd for detection, with the paper's real-image settings), or `dataset`: the
                dataset's own labels (ADE20K's annotation of the class, Objects365's human boxes),
                no model, for a CPU sanity run or human-labelled data. Positives the annotator
                cannot label are dropped (fold positives are replaced from a seeded reserve, so
                the folds keep their sizes).
  --folds       the real-data budgets (default 50,100,250,500, the harness's).
  --link        symlink images instead of copying them (a scratch data root).
  --splits-only only the split files (no images, labels or class files).
  --paper NAME  (ade20k) the paper's arguments for chair, lamp or painting: rebuilds the paper's
                split files byte for byte (checked against the paper's files).

The data root is --data-root, else $REAGENT_DATA, else <repo>/data, as for scripts/run.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import ade20k  # noqa: E402
import common  # noqa: E402
import imagefolder  # noqa: E402
import objects365  # noqa: E402

HELDOUT_TOTAL = 1200           # ADE20K: every val-split positive, negatives up to 1,200 images
                               # (the paper's three classes)


def cmd_ade20k(a) -> dict:
    root = common.data_root(a.data_root)
    out = root / "ade20k" / a.cls
    index = ade20k.presence_index(Path(a.ade_dir), root / "ade20k" / "presence_index.json",
                                  workers=a.workers)
    sizes = common.parse_sizes(a.folds)
    if a.paper:
        p = ade20k.PAPER[a.paper]
        sizes = sorted(ade20k.PAPER_FOLDS)
        base = list(ade20k.PAPER_BASE)
        kw = {k: p[k] for k in ("train_n", "val_pos_n", "val_neg_n", "heldout_pos_n", "heldout_neg_n")}
        ade_id, recipe = p["ade_id"], p["recipe"]
    else:
        ade_id, recipe = a.ade_id, "standard"
        # nested prefixes of one draw; with --train-n, folds above 1000 extend fold 1000 instead
        nested = [n for n in sizes if n not in (50, 750)] or [max(sizes)]
        base = nested if a.train_n == 0 else [n for n in nested if n <= 1000]
        if not base:
            raise SystemExit("folds above 1000 extend fold 1000: build fold 1000 too")
        n_hp = len(ade20k.positives(index, "val", ade_id))
        if n_hp >= HELDOUT_TOTAL:
            raise SystemExit(f"{n_hp} val-split positives: more than a {HELDOUT_TOTAL}-image held-out")
        n_hn = min(HELDOUT_TOTAL - n_hp, len(ade20k.stems(index, "val")) - n_hp)
        kw = dict(train_n=a.train_n, val_pos_n=max(base), val_neg_n=max(base) * common.NEG_RATIO,
                  heldout_pos_n=None, heldout_neg_n=n_hn)
    part = ade20k.partition(index, ade_id, recipe, base_sizes=base, **kw)
    lab = None
    if not a.splits_only:
        lab = ade20k.Labeller(a.annotator or "sam3", Path(a.ade_dir), ade_id, a.display or a.cls)
        if not a.paper:
            part = ade20k.replace_unlabelled(part, lambda sp, s: lab.mask(sp, s) is not None, base)
    folds = ade20k.folds_from(part, index, ade_id, sizes, base)
    for name, text in ade20k.split_texts(folds, part["heldout"]).items():
        common.write_text(out / "splits" / name, text)
    summary = {"folds": {n: [len(p), len(q)] for n, (p, q) in folds.items()},
               "heldout": [len(part["heldout"][0]), len(part["heldout"][1])],
               "dropped": part.get("dropped", {})}
    if lab is not None:
        m = ade20k.materialize(out, folds, part["heldout"], lab, a.link)
        lab.close()
        if not a.no_config:
            bins = common.tertile_bins(m["val_mask_frac"])
            summary["class_files"] = [str(p) for p in common.write_class_files(
                a.cls, a.display or a.cls, "segmentation",
                {"dataset": "ade20k", "dir": f"ade20k/{a.cls}", "ade_class_id": ade_id},
                axes_numeric={"mask_frac": {"unit": "image", "bins": bins}}, force=a.force)]
    common.write_text(out / "build.json", json.dumps({"args": vars(a), **summary}, indent=1,
                                                     default=str))
    return summary


def cmd_objects365(a) -> dict:
    root = common.data_root(a.data_root)
    out = root / "object365" / a.cls
    train = objects365.load_annotations(Path(a.train_json), [a.category_id])
    val = objects365.load_annotations(Path(a.val_json), [a.category_id])
    display = a.display or a.cls.replace("_", " ")
    summary = objects365.build(
        train, val, a.category_id, a.cls, display, common.parse_sizes(a.folds), out=out,
        images_train=Path(a.images_train), images_val=Path(a.images_val),
        annotator=a.annotator or "gd", text=a.text, heldout_pos=a.heldout_pos,
        heldout_neg=a.heldout_neg, link=a.link)
    if not a.no_config:
        summary["class_files"] = [str(p) for p in common.write_class_files(
            a.cls, display, "detection",
            {"dataset": "object365", "dir": f"object365/{a.cls}", "category_id": a.category_id},
            annotator_text=a.text, force=a.force)]
    common.write_text(out / "build.json", json.dumps({"args": vars(a), **summary}, indent=1,
                                                     default=str))
    return summary


def cmd_imagefolder(a) -> dict:
    root = common.data_root(a.data_root)
    out = root / a.dataset / a.cls
    summary = imagefolder.build(Path(a.train_dir), Path(a.heldout_dir), out, a.cls,
                                common.parse_sizes(a.folds), link=a.link)
    if not a.no_config:
        summary["class_files"] = [str(p) for p in common.write_class_files(
            a.cls, a.display or a.cls, "classification",
            {"dataset": a.dataset, "dir": f"{a.dataset}/{a.cls}"}, force=a.force)]
    common.write_text(out / "build.json", json.dumps({"args": vars(a), **summary}, indent=1,
                                                     default=str))
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="source", required=True)

    def common_args(p):
        p.add_argument("--class", dest="cls", required=True)
        p.add_argument("--display", help="the class as the prompts name it (default: the class)")
        p.add_argument("--folds", default="50,100,250,500")
        p.add_argument("--data-root")
        p.add_argument("--link", action="store_true")
        p.add_argument("--no-config", action="store_true", help="do not write the class files")
        p.add_argument("--force", action="store_true", help="overwrite existing class files")

    p = sub.add_parser("ade20k")
    common_args(p)
    p.add_argument("--ade-dir", required=True, help="ADEChallengeData2016/")
    p.add_argument("--ade-id", type=int, help="the class's index in objectInfo150.txt")
    p.add_argument("--annotator", choices=("sam3", "dataset"))
    p.add_argument("--train-n", type=int, default=0,
                   help="train-split positives held back for folds above 1000 (the paper: 1500)")
    p.add_argument("--paper", choices=sorted(ade20k.PAPER))
    p.add_argument("--splits-only", action="store_true")
    p.add_argument("--workers", type=int, default=16)
    p = sub.add_parser("objects365")
    common_args(p)
    p.add_argument("--category-id", type=int, required=True)
    p.add_argument("--train-json", required=True)
    p.add_argument("--val-json", required=True)
    p.add_argument("--images-train", required=True)
    p.add_argument("--images-val", required=True)
    p.add_argument("--annotator", choices=("gd", "dataset"))
    p.add_argument("--text", help="GroundingDINO's text query (default \"<display>.\")")
    p.add_argument("--heldout-pos", type=int, default=500)
    p.add_argument("--heldout-neg", type=int, default=1500)
    p = sub.add_parser("imagefolder")
    common_args(p)
    p.add_argument("--train-dir", required=True, help="the pool R is drawn from: <dir>/<class>/*")
    p.add_argument("--heldout-dir", required=True, help="the held-out set: <dir>/<class>/*")
    p.add_argument("--dataset", default="imagefolder", help="the data root folder it goes in")
    a = ap.parse_args(argv)
    if a.source == "ade20k" and not a.paper and a.ade_id is None:
        ap.error("--ade-id is required (or --paper)")
    if a.source == "ade20k" and a.paper:
        a.splits_only = True
    summary = {"ade20k": cmd_ade20k, "objects365": cmd_objects365,
               "imagefolder": cmd_imagefolder}[a.source](a)
    print(json.dumps(summary, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
