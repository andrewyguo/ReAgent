"""A classification dataset from two ImageFolders (one folder per class): a pool R is drawn from,
and a held-out set.

  classes.json   the class names in sorted folder order (the order torchvision's ImageFolder and the
                 student use), with "_" read as a space ("American_Bulldog" -> "American Bulldog")
  splits/fold_<NNNN>.json         the fold's val split, {file: class index}: N images, N // C per
                                  class
  splits/fold_<NNNN>_train.json   its train subset (inside val by design): all but a quarter of
                                  the fold, the quarter spread over the classes by a seeded draw
  splits/heldout.json             every held-out image, {file: class index}, sorted
  splits/cv_<NNNN>_cv<k>.json     the Real baseline's five cross-validation splits of the fold,
                                  stratified by class (common.stratified_cv)
  images/val/, images/heldout/    the images, flat (file names must be unique across classes; when
                                  they are not, every name gets its folder as a prefix)
  views/fold_<NNNN>/val/<Class>/  the fold as an ImageFolder of links into images/val/

The per-class draw is the paper's recipe (the paper's Pets fold builder, as committed): the
class's files sorted, shuffled with Random(f"{name}{N}|{seed}|{class index}"), the first N // C
taken. The paper's own Pets folds were drawn by an earlier version of that script that is lost, so
they cannot be rebuilt (they ship as data); the class order and the held-out set do reproduce.
"""
from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

from common import cv_name, dump_indent2, fold_name, place, stratified_cv, write_text

SEED = 42
VAL_FRACTION = 0.25
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def class_dirs(root: Path) -> list[str]:
    return sorted(d.name for d in root.iterdir() if d.is_dir())


def display(dir_name: str) -> str:
    return dir_name.replace("_", " ")


def listing(root: Path, dirs: list[str]) -> dict:
    """{class index: sorted file names} (files directly in each class folder)."""
    return {ci: sorted(f.name for f in (root / d).iterdir() if f.suffix.lower() in IMAGE_EXT)
            for ci, d in enumerate(dirs)}


def flat_names(*listings: dict, dirs: list[str]) -> dict:
    """(class index, file) -> the flat file name: the file name itself, or `<folder>_<file>` for
    every image when any name repeats across the two folders' classes."""
    seen, clash = set(), False
    for lst in listings:
        for files in lst.values():
            for f in files:
                clash = clash or f in seen
                seen.add(f)
    return {(ci, f): (f"{dirs[ci]}_{f}" if clash else f)
            for lst in listings for ci, files in lst.items() for f in files}


def draw_fold(pool: dict, n_total: int, name: str, seed: int = SEED) -> tuple[dict, dict]:
    """(val, train) for a fold of n_total images: {file: class index} each, val = train + the
    quarter held back, in the paper's dict order (train entries first)."""
    n_cls = len(pool)
    per_class = n_total // n_cls
    val_total = math.floor(VAL_FRACTION * n_total + 0.5)
    base_val = val_total // n_cls
    extra = val_total - base_val * n_cls
    plus_one = set(random.Random(seed).sample(range(n_cls), extra))
    btrain, bval = {}, {}
    for ci in range(n_cls):
        files = sorted(pool[ci])
        random.Random(f"{name}{n_total}|{seed}|{ci}").shuffle(files)
        if len(files) < per_class:
            raise SystemExit(f"class {ci} has {len(files)} images; fold {n_total} needs {per_class}")
        picked = files[:per_class]
        n_val = base_val + (1 if ci in plus_one else 0)
        for f in picked[:n_val]:
            bval[f] = ci
        for f in picked[n_val:]:
            btrain[f] = ci
    return {**btrain, **bval}, btrain


def build(train_dir: Path, heldout_dir: Path, out: Path, name: str, sizes, *, link: bool,
          seed: int = SEED) -> dict:
    dirs = class_dirs(train_dir)
    if class_dirs(heldout_dir) != dirs:
        raise SystemExit(f"{heldout_dir} has other class folders than {train_dir}")
    pool, held = listing(train_dir, dirs), listing(heldout_dir, dirs)
    flat = flat_names(pool, held, dirs=dirs)
    classes = [display(d) for d in dirs]
    write_text(out / "classes.json", json.dumps(classes, indent=1))
    heldout = {flat[(ci, f)]: ci for ci, files in held.items() for f in files}
    write_text(out / "splits" / "heldout.json", json.dumps(heldout, indent=0, sort_keys=True))
    for ci, files in held.items():
        for f in files:
            place(heldout_dir / dirs[ci] / f, out / "images" / "heldout" / flat[(ci, f)], link)
    flat_pool = {ci: [flat[(ci, f)] for f in files] for ci, files in pool.items()}
    src = {flat[(ci, f)]: train_dir / dirs[ci] / f for ci, files in pool.items() for f in files}
    summary = {}
    for n in sorted(sizes):
        val, train = draw_fold(flat_pool, n, name, seed)
        write_text(out / "splits" / f"{fold_name(n)}.json", json.dumps(val, indent=0))
        write_text(out / "splits" / f"{fold_name(n)}_train.json", json.dumps(train, indent=0))
        for k, split in enumerate(stratified_cv(val, n)):
            write_text(out / "splits" / cv_name(n, k), dump_indent2(split))
        view = out / "views" / fold_name(n) / "val"
        for f, ci in val.items():
            place(src[f], out / "images" / "val" / f, link)
            dst = view / dirs[ci] / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            dst.symlink_to(os.path.relpath(out / "images" / "val" / f, dst.parent))
        summary[n] = {"val": len(val), "train": len(train)}
    return {"classes": classes, "heldout": len(heldout), "folds": summary}
