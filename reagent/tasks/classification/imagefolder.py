"""Classification's training set as ultralytics' ImageFolder: the class directory IS the label.

COLLECT links each labelled candidate under its teacher label,
    generate_stage/outputs/synth/<Class_Dir>/<cand>.jpg  -> the candidate's aug.jpg (or raw.jpg)
and the pool links every pooled iteration's images into one tree,
    training_stage/inputs/imagefolder/train/<Class_Dir>/iter<k>_<cand>.jpg
    training_stage/inputs/imagefolder/val -> the fold's real val split as an ImageFolder
                                             (data/.../views/fold_<NNNN>/val)
with every class directory present, even an empty one, so the trained model's classes always
match the dataset's classes.json (the scorer refuses a mismatch). Class directories are the class
names with spaces underscored.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from ...properties import composition as comp


def class_dir_name(name: str) -> str:
    return name.replace(" ", "_")


def link(src: Path, dest: Path) -> Path:
    """A relative symlink dest -> src, replacing whatever is at dest."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink() or dest.exists():
        dest.unlink()
    dest.symlink_to(os.path.relpath(Path(src).absolute(), dest.parent.absolute()))
    return dest


def link_synth(run, it: int, annotated: list, raw_name: str) -> list:
    """synth/<Class_Dir>/<cand>.jpg for every labelled candidate, rebuilt from scratch (a resumed run
    cannot leave a candidate under a stale class)."""
    synth = run.synth_dir(it)
    synth.mkdir(parents=True, exist_ok=True)
    for stale in sorted(synth.glob("*/*.jpg")):
        if stale.is_symlink():
            stale.unlink()
    out = []
    for r in annotated:
        src = r.image_path("aug") or (r.dir / raw_name)
        label = (r.data.get("annotation") or {}).get("label")
        out.append((r, link(src, synth / class_dir_name(label) / f"{r.cand_id}.jpg")))
    return out


def val_view(run) -> Path:
    return run.class_data_dir() / "views" / f"fold_{run.real_n:04d}" / "val"


def assemble(run, it: int) -> dict:
    """This iteration's ImageFolder tree, pool.json and pool_metrics.json."""
    in_dir = run.train_in_dir(it)
    in_dir.mkdir(parents=True, exist_ok=True)
    run.train_out_dir(it).mkdir(parents=True, exist_ok=True)
    pool_iters = run.pool_iters(it)
    root = in_dir / "imagefolder"
    train_root = root / "train"
    if train_root.exists():
        for p in sorted(train_root.glob("*/*")):
            if p.is_symlink():
                p.unlink()
    for c in run.classes:
        (train_root / class_dir_name(c)).mkdir(parents=True, exist_ok=True)
    per_iter, n_train = {}, 0
    for k in pool_iters:
        n_k = 0
        synth = run.synth_dir(k)
        if synth.exists():
            for src in sorted(synth.glob("*/*.jpg")):
                cdir = train_root / src.parent.name
                if not cdir.exists():
                    raise RuntimeError(f"[training] iter {it}: {src} sits in class dir "
                                       f"{src.parent.name!r}, which is not one of the dataset's classes")
                dst = cdir / f"iter{k}_{src.name}"
                if dst.is_symlink():
                    dst.unlink()
                dst.symlink_to(os.path.relpath(src.absolute(), cdir.absolute()))
                n_k += 1
        per_iter[k] = n_k
        n_train += n_k
    val_link, val_target = root / "val", val_view(run)
    if val_link.is_symlink() and Path(os.readlink(val_link)) != val_target:
        val_link.unlink()
    if not val_link.is_symlink():
        val_link.symlink_to(val_target)
    (in_dir / "pool.json").write_text(json.dumps({
        "iter": it, "pool_mode": "cumulative",
        "pool_iters": pool_iters, "n_train": n_train, "n_new": per_iter.get(it, 0),
        "per_iteration": {str(k): v for k, v in per_iter.items()},
        "imagefolder": str(root), "val_imagefolder": str(val_target),
        "init": "pretrained (every iteration re-inits from the benchmark config's weights)",
    }, indent=2))
    run.pool_metrics_path(it).write_text(json.dumps({
        "iter": it, "pool_iters": pool_iters,
        **comp.compose_from_manifests(run, pool_iters),
    }, indent=2, default=str))
    return {"n_train": n_train, "n_new": per_iter.get(it, 0), "pool_iters": pool_iters,
            "n_synth": n_train, "n_real": 0}


def count_train(in_dir: Path) -> int:
    return sum(1 for _ in (Path(in_dir) / "imagefolder" / "train").glob("*/*.jpg"))
