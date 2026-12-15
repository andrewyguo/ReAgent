#!/usr/bin/env python
"""Set up segmentation's data (ADE20K: chair, lamp, painting) as the paper's runs read it.

    python data/setup_ade20k.py                          # every class
    python data/setup_ade20k.py --classes chair
    python data/setup_ade20k.py --source /path/to/ADEChallengeData2016   # an ADE20K copy you have

Writes <data root>/ade20k/<class>/ (data root: --data-root, else $REAGENT_DATA, else ./data):
  splits/     fold_<NNNN>.json for budgets 50-2000 and heldout.json ([{id, label}]),
              cv_<NNNN>_cv<k>.json (the Real baseline's folds)
  images/     val/ (from ADE20K training) and heldout/ (from ADE20K validation)
  labels/     val/ and heldout/: the masks (0/255 PNG; all zero for a negative)
  analysis/   fold_<NNNN>/ for 50-500: the analysis of R a run loads (scripts/analyze.py rebuilds it)
The images come from ADEChallengeData2016.zip (about 1 GB), or with --source from an unpacked copy.
The split files rebuild exactly from ADE20K (data/new_class/ does it); they ship frozen here. The
masks are SAM3's on the positives, from a checkpoint revision that was not recorded, so they ship
too (data/manifests/ade20k/<class>/masks.tar.gz); --regenerate-masks makes them again with SAM3
instead (a GPU; most masks come out nearly the same as ours, about 1% clearly different:
data/README.md). Every image and mask is checked against its sha256 (except regenerated masks).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # works without the editable install

from reagent import datasetup as S  # noqa: E402

CLASSES = ("chair", "lamp", "painting")
ADE_SPLIT = {"ADE_train_": "training", "ADE_val_": "validation"}


def ade_member(name: str) -> str:
    """Where an image sits in ADEChallengeData2016: images/training/ or images/validation/."""
    for prefix, split in ADE_SPLIT.items():
        if name.startswith(prefix):
            return f"images/{split}/{name}"
    raise ValueError(f"not an ADEChallengeData2016 image name: {name}")


def get_images(todo: set[str], dst: Path, a, root: Path, found: dict | None) -> None:
    if found is not None:
        missing = sorted(r for r in todo if Path(r).name not in found)
        if missing:
            sys.exit(f"{len(missing)} images are not under --source, e.g. {missing[:3]}")
        for rel in sorted(todo):
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(found[Path(rel).name], dst / rel)
        return
    archive = S.fetch(S.downloads()["ade20k_images"], Path(a.download_dir or root / "downloads"))
    with zipfile.ZipFile(archive) as z:
        members = {n.split("ADEChallengeData2016/", 1)[-1]: n for n in z.namelist()}
        for rel in sorted(todo):
            m = members.get(ade_member(Path(rel).name))
            if m is None:
                sys.exit(f"{archive.name} lacks {ade_member(Path(rel).name)}")
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(dst / rel, "wb") as f:
                shutil.copyfileobj(src, f, 1 << 20)


def regenerate_masks(cls: str, dst: Path, masks: dict, segmenter=None) -> int:
    """SAM3 on every positive, as the paper labelled them (data/new_class/ade20k.py: the semantic
    mask at threshold 0.5, prompted with the class name); all-zero masks for the negatives. Returns
    how many positives came back empty (written all-zero; the paper's every positive had a mask)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent / "new_class"))
    import ade20k as NC  # noqa: E402
    positives = set()
    for f in (dst / "splits").glob("*.json"):
        data = json.loads(f.read_text())
        if isinstance(data, list):
            positives |= {it["id"] for it in data if it["label"] == "positive"}
    if segmenter is None:
        from reagent.models import HF_MODELS
        from reagent.tasks.segmentation.annotator import Segmenter
        m = HF_MODELS["sam3"]
        segmenter = Segmenter(m.repo, m.revision)
    text, empty = cls.replace("_", " "), 0
    try:
        for i, rel in enumerate(sorted(masks)):
            split, stem = Path(rel).parent.name, Path(rel).stem
            image = dst / "images" / split / f"{stem}.jpg"
            png = None
            if stem in positives:
                png = segmenter.annotate(image, {**NC.REAL_SAM3, "text": text}, text)["mask_png"]
                empty += png is None
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            (dst / rel).write_bytes(png if png is not None else NC.zero_mask(image))
            if i % 500 == 0:
                print(f"[setup] {cls}: {i}/{len(masks)} masks", flush=True)
    finally:
        segmenter.unload()
    return empty


def get_masks(cls: str, dst: Path, regenerate: bool) -> None:
    man = S.MANIFESTS / "ade20k" / cls
    masks = S.load_json(man / "masks.json")["files"]
    if regenerate:
        for sub in ("labels/val", "labels/heldout"):
            if (dst / sub).exists():
                shutil.rmtree(dst / sub)
        empty = regenerate_masks(cls, dst, masks)
        print(f"[setup] {cls}: {len(masks)} masks regenerated with SAM3, {empty} positives empty "
              "(not checked against ours: SAM3's checkpoint revision then was not recorded)", flush=True)
        return
    for sub in ("labels/val", "labels/heldout"):
        if (dst / sub).exists():
            shutil.rmtree(dst / sub)
    S.extract_tar(man / "masks.tar.gz", dst, set(masks))
    S.verify(masks, dst, f"{cls} masks")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--classes", default=",".join(CLASSES))
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--source", default=None, help="an unpacked ADEChallengeData2016 (images found by file name)")
    ap.add_argument("--regenerate-masks", action="store_true", help="run SAM3 instead of using our masks (GPU)")
    ap.add_argument("--download-dir", default=None, help="where ADE20K's zip goes (default <data root>/downloads)")
    a = ap.parse_args()
    root = S.data_root(a.data_root)
    classes = a.classes.split(",")
    per_class = {c: S.load_json(S.MANIFESTS / "ade20k" / c / "images.json")["files"] for c in classes}
    found = None
    if a.source:
        names = {Path(r).name for files in per_class.values() for r in files}
        print(f"[setup] indexing {a.source} for {len(names)} images", flush=True)
        found = S.index_tree(Path(a.source), names)
    for cls in classes:
        dst = root / "ade20k" / cls
        dst.mkdir(parents=True, exist_ok=True)
        S.copy_manifest(S.MANIFESTS / "ade20k" / cls, dst)
        images = per_class[cls]
        todo = {rel for rel, rec in images.items()
                if not ((dst / rel).is_file() and (dst / rel).stat().st_size == rec["bytes"])}
        if todo:
            get_images(todo, dst, a, root, found)
        S.verify(images, dst, f"{cls} images")
        get_masks(cls, dst, a.regenerate_masks)
    print(f"[setup] done: {root / 'ade20k'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
