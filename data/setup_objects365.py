#!/usr/bin/env python
"""Set up detection's data (Objects365: fire extinguisher, helicopter, saxophone) as the paper's runs read it.

    python data/setup_objects365.py                                # every class
    python data/setup_objects365.py --classes helicopter
    python data/setup_objects365.py --source /path/to/Objects365   # from an Objects365 copy you have

Writes <data root>/object365/<class>/ (data root: --data-root, else $REAGENT_DATA, else ./data):
  splits/     fold_<NNNN>.json and fold_<NNNN>_gt.json for budgets 50-2000 (the real set R and its
              boxes), heldout.json and heldout_gt.json, cv_<NNNN>_cv<k>.json (the Real baseline's folds)
  labels/     val/ and heldout/: the YOLO label files
  images/     val/ (from Objects365 train) and heldout/ (from Objects365 val)
  analysis/   fold_<NNNN>/ for 50-500: the analysis of R a run loads (scripts/analyze.py rebuilds it)
The split files and labels are frozen data (data/manifests/object365/): they can't be regenerated,
because the val negatives were drawn from one machine's image pool and the GroundingDINO boxes came
from an unpinned checkpoint.

Objects365's terms don't allow us to host its images, so they come from its official archives. The
paper's images are listed by file name, with the archive that holds each, in
data/manifests/object365/archives.json. For each archive the script downloads it, takes the images
on the list, and deletes it. The images are spread over all 95 archives, so this downloads 368 GB
(about 2.5 hours at 43 MB/s) to keep 2 GB per class, whichever classes are set up: set up all you
need in one go. It needs up to 10 GB of free disk per parallel download (--jobs). Stopped, it carries
on where it was when run again. Every image is checked against its sha256; one that is missing or
differs doesn't stop the rest, and is listed at the end.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tarfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # works without the editable install

from reagent import datasetup as S  # noqa: E402

CLASSES = ("fire_extinguisher", "helicopter", "saxophone")


def write_frozen(cls: str, dst: Path) -> None:
    """The class's splits, analysis and label files, from data/manifests/."""
    man = S.MANIFESTS / "object365" / cls
    dst.mkdir(parents=True, exist_ok=True)
    S.copy_manifest(man, dst)
    labels = S.load_json(man / "labels.json")
    for sub in ("labels/val", "labels/heldout"):
        if (dst / sub).exists():
            shutil.rmtree(dst / sub)
        (dst / sub).mkdir(parents=True)
    for rel, text in labels.items():
        (dst / rel).write_bytes(text.encode())
    print(f"[setup] {cls}: splits, analysis and {len(labels)} label files written", flush=True)


def take_images(archive: Path, wanted: dict[str, tuple[str, list[Path]]]) -> list[str]:
    """Write the wanted images ({file name: (sha256, where to)}) out of one official archive. Returns
    what went wrong, as lines to print: images that differ or are missing, a damaged archive."""
    left, wrong = dict(wanted), []
    try:
        with tarfile.open(archive, "r|gz") as tar:
            for m in tar:
                name = Path(m.name).name
                if not m.isfile() or name not in left:
                    continue
                data = tar.extractfile(m).read()
                digest, places = left.pop(name)
                if hashlib.sha256(data).hexdigest() != digest:
                    wrong.append(f"{archive.name}: {name} differs from the image we list")
                else:
                    for p in places:
                        p.parent.mkdir(parents=True, exist_ok=True)
                        tmp = p.with_suffix(".part")
                        tmp.write_bytes(data)
                        tmp.rename(p)
                if not left:
                    break
    except (tarfile.TarError, EOFError) as e:
        return wrong + [f"{archive.name} is damaged ({e}): {len(left)} images not taken"]
    if left:
        wrong.append(f"{archive.name} lacks {len(left)} images, e.g. {sorted(left)[:3]}")
    return wrong


def download_images(todo: dict[str, tuple[str, list[Path]]], cache: Path, jobs: int, url_base: str | None,
                    keep: bool) -> None:
    """Each official archive that holds an image still missing: download, take the images, delete."""
    src = S.downloads()["objects365"]
    base = (url_base or src["url"]).rstrip("/")
    plan = {}
    for archive, names in S.load_json(S.MANIFESTS / "object365" / "archives.json").items():
        wanted = {n: todo[n] for n in names if n in todo}
        if wanted:
            plan[archive] = wanted
    size = sum(src["archives"][a] for a in plan)
    print(f"[setup] {len(todo)} images to get, from {len(plan)} of Objects365's archives: "
          f"{size / 1e9:.0f} GB to download, {jobs} at a time", flush=True)

    def one(archive: str) -> tuple[str, list[str]]:
        entry = {"file": archive.replace("/", "_") + ".tar.gz", "url": f"{base}/{archive}.tar.gz",
                 "bytes": src["archives"][archive]}
        path = S.fetch(entry, cache)
        wrong = take_images(path, plan[archive])
        if wrong or not keep:                          # after a problem, a rerun downloads it afresh
            path.unlink()
        return archive, wrong

    got, problems, ex = 0, [], ThreadPoolExecutor(jobs)
    futures = [ex.submit(one, a) for a in plan]
    try:
        for i, f in enumerate(as_completed(futures), 1):
            archive, wrong = f.result()
            got += src["archives"][archive]
            problems += wrong
            print(f"[setup] {archive}: {'; '.join(wrong) or f'{len(plan[archive])} images taken'}. {i} of "
                  f"{len(plan)} archives done, {got / 1e9:.0f} of {size / 1e9:.0f} GB", flush=True)
    except (SystemExit, KeyboardInterrupt) as e:       # leave at once, not after the running downloads
        print(e.code if isinstance(e, SystemExit) else "stopped", "\n[setup] run the same command again to "
              "carry on from here", file=sys.stderr, flush=True)
        os._exit(1)
    ex.shutdown()
    if problems:
        sys.exit("\n".join(["Not every image could be taken:", *problems, "Everything else is in place. Run the "
                            "same command again to download only these archives once more."]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--classes", default=",".join(CLASSES))
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--source", default=None, help="an Objects365 copy (any layout; images found by file name)")
    ap.add_argument("--jobs", type=int, default=4, help="archives to download at once (default 4)")
    ap.add_argument("--url-base", default=None, help="a mirror of the official archives, in the same layout")
    ap.add_argument("--download-dir", default=None, help="where archives go (default <data root>/downloads)")
    ap.add_argument("--keep-archives", action="store_true", help="keep the archives after taking our images")
    a = ap.parse_args()
    root = S.data_root(a.data_root)
    classes = a.classes.split(",")
    images = {cls: S.load_json(S.MANIFESTS / "object365" / cls / "images.json")["files"] for cls in classes}
    todo = defaultdict(lambda: ("", []))              # file name -> (sha256, every place it goes)
    for cls in classes:
        dst = root / "object365" / cls
        write_frozen(cls, dst)
        for rel, rec in images[cls].items():
            if not ((dst / rel).is_file() and (dst / rel).stat().st_size == rec["bytes"]):
                name = Path(rel).name
                todo[name] = (rec["sha256"], todo[name][1] + [dst / rel])
    if todo and a.source:
        print(f"[setup] indexing {a.source} for {len(todo)} images", flush=True)
        found = S.index_tree(Path(a.source), set(todo))
        missing = sorted(set(todo) - set(found))
        if missing:
            sys.exit(f"{len(missing)} images are not under --source, e.g. {missing[:3]}")
        for name, (_, places) in sorted(todo.items()):
            for p in places:
                p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(found[name], p)
    elif todo:
        download_images(todo, Path(a.download_dir or root / "downloads"), a.jobs, a.url_base, a.keep_archives)
    for cls in classes:
        S.verify(images[cls], root / "object365" / cls, f"{cls} images")
    print(f"[setup] done: {root / 'object365'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
