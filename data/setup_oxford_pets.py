#!/usr/bin/env python
"""Set up classification's data (Oxford-IIIT Pet, the paper's 10 breeds) as the paper's runs read it.

    python data/setup_oxford_pets.py                       # from the official images.tar.gz (0.8 GB)
    python data/setup_oxford_pets.py --source /path/to/oxford-iiit-pet/images   # a copy you have

Writes <data root>/oxford_pet/pets10/ (data root: --data-root, else $REAGENT_DATA, else ./data):
  classes.json   the 10 breeds, in the teacher's and the student's class order
  splits/        fold_<NNNN>.json (the fold's val split: {file name: class index}),
                 fold_<NNNN>_train.json (its train subset, inside val), heldout.json (the official
                 test images of the 10 breeds, 986)
  images/        val/ (the union of the folds' val images) and heldout/
  views/         fold_<NNNN>/val/<Breed>/<file>: the val split as an ImageFolder (links into images/val)
  analysis/      fold_<NNNN>/: the analysis of R a run loads, with the teacher's probe
The folds can't be regenerated (the builder that drew them was edited after the run), so they ship
frozen in data/manifests/oxford_pet/. Every image is checked against its sha256.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # works without the editable install

from reagent import datasetup as S  # noqa: E402


def write_views(dst: Path) -> int:
    classes = json.loads((dst / "classes.json").read_text())
    if (dst / "views").exists():
        shutil.rmtree(dst / "views")
    n = 0
    for fold in sorted((dst / "splits").glob("fold_[0-9][0-9][0-9][0-9].json")):
        view = dst / "views" / fold.stem / "val"
        for c in classes:
            (view / c.replace(" ", "_")).mkdir(parents=True)
        for name, idx in json.loads(fold.read_text()).items():
            d = view / classes[idx].replace(" ", "_")
            (d / name).symlink_to(os.path.relpath(dst / "images" / "val" / name, d))
            n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--source", default=None, help="a folder holding the Pet images (found by file name)")
    ap.add_argument("--download-dir", default=None, help="where the archive goes (default <data root>/downloads)")
    a = ap.parse_args()
    root = S.data_root(a.data_root)
    man, dst = S.MANIFESTS / "oxford_pet" / "pets10", root / "oxford_pet" / "pets10"
    dst.mkdir(parents=True, exist_ok=True)
    S.copy_manifest(man, dst)
    images = S.load_json(man / "images.json")["files"]
    todo = {rel for rel, rec in images.items()
            if not ((dst / rel).is_file() and (dst / rel).stat().st_size == rec["bytes"])}
    by_name: dict[str, list[str]] = {}
    for rel in todo:
        by_name.setdefault(Path(rel).name, []).append(rel)
    if todo and a.source:
        found = S.index_tree(Path(a.source), set(by_name))
        missing = sorted(set(by_name) - set(found))
        if missing:
            sys.exit(f"{len(missing)} images are not under --source, e.g. {missing[:3]}")
        for name, rels in by_name.items():
            for rel in rels:
                (dst / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(found[name], dst / rel)
    elif todo:
        archive = S.fetch(S.downloads()["oxford_pet_images"], Path(a.download_dir or root / "downloads"))
        with tarfile.open(archive) as tar:
            for m in tar:
                rels = by_name.pop(Path(m.name).name, None) if m.isfile() and m.name.startswith("images/") else None
                for rel in rels or ():
                    (dst / rel).parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(m) as src, open(dst / rel, "wb") as f:
                        shutil.copyfileobj(src, f, 1 << 20)
        if by_name:
            sys.exit(f"{archive.name} lacks {len(by_name)} images, e.g. {sorted(by_name)[:3]}")
    S.verify(images, dst, "pets10 images")
    print(f"[setup] views: {write_views(dst)} links", flush=True)
    print(f"[setup] done: {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
