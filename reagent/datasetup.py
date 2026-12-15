"""Shared code of the data setup scripts (data/setup_objects365.py, setup_ade20k.py, setup_oxford_pets.py).

A class's data is rebuilt from two parts:
  data/manifests/<dataset>/<class>/   in git: the split files, the labels that ship as text (detection's
                                      YOLO files, in labels.json), every image's size and sha256
                                      (images.json), segmentation's masks (masks.tar.gz, with their
                                      sizes and sha256 in masks.json), and the analysis caches of R
                                      (analysis/fold_<NNNN>/)
  downloads (data/downloads.yaml)     the images, from the public datasets' own archives
Every image and mask is checked against its sha256, so the result is byte-identical to the data
the paper's runs read.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

from .config import REPO

MANIFESTS = REPO / "data" / "manifests"
DOWNLOADS_YAML = REPO / "data" / "downloads.yaml"


def data_root(arg: str | None) -> Path:
    """--data-root, else $REAGENT_DATA, else ./data: the same rule as a run (reagent/rundir.py)."""
    return Path(arg or os.environ.get("REAGENT_DATA") or REPO / "data").resolve()


def downloads() -> dict:
    return yaml.safe_load(DOWNLOADS_YAML.read_text())


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


DOWNLOAD_ATTEMPTS, DOWNLOAD_RETRY_S = 3, 20


def _download(url: str, name: str, part: Path, expected: int | None) -> None:
    """One attempt: stream url into part, with progress every 30 s. Goes on from what an earlier
    attempt left in part, if the server allows it."""
    have = part.stat().st_size if part.exists() else 0
    if have and expected and have == expected:
        return
    headers = {"User-Agent": "reagent-data-setup"}
    if have and expected and have < expected:
        headers["Range"] = f"bytes={have}-"
    t0, last = time.monotonic(), time.monotonic()
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
        resumed = r.status == 206
        done = start = have if resumed else 0
        total = start + int(r.headers.get("Content-Length") or 0) or expected or 0
        print(f"[setup] downloading {name} from {url}" + (f", from {start / 1e9:.2f} GB on" if resumed else ""),
              flush=True)
        with open(part, "ab" if resumed else "wb") as f:
            for chunk in iter(lambda: r.read(1 << 22), b""):
                f.write(chunk)
                done += len(chunk)
                if time.monotonic() - last > 30:
                    last = time.monotonic()
                    pct = f" {100 * done / total:.0f}%" if total else ""
                    print(f"[setup]   {name}: {done / 1e9:.2f} GB{pct} "
                          f"({(done - start) / 1e6 / (last - t0):.0f} MB/s)", flush=True)
    if total and done < total:
        raise OSError(f"the connection closed after {done} of {total} bytes")


def fetch(entry: dict, cache: Path) -> Path:
    """Download one archive into cache/ (kept, so a rerun doesn't download again) and check its size.
    Its files are checked one by one, by sha256, after unpacking."""
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / entry["file"]
    if dest.exists() and dest.stat().st_size == entry.get("bytes", dest.stat().st_size):
        print(f"[setup] {dest.name}: already downloaded", flush=True)
    else:
        url, part = entry["url"], dest.with_suffix(dest.suffix + ".part")
        failed = best = 0                          # failures in a row without getting any further
        while True:
            try:
                _download(url, dest.name, part, entry.get("bytes"))
                break
            except (urllib.error.URLError, OSError) as e:   # DNS, connection, a dropped transfer
                have = part.stat().st_size if part.exists() else 0
                failed, best = (1, have) if have > best else (failed + 1, best)
                if failed == DOWNLOAD_ATTEMPTS:
                    sys.exit(f"{dest.name}: download from {url} failed {failed} times ({e}). Check the "
                             "network and rerun, or use the option that takes a local copy (see --help).")
                print(f"[setup] {dest.name}: attempt failed ({e}); retrying in {DOWNLOAD_RETRY_S} s",
                      flush=True)
                time.sleep(DOWNLOAD_RETRY_S)
        part.rename(dest)
    if entry.get("bytes") and dest.stat().st_size != entry["bytes"]:
        sys.exit(f"{dest}: {dest.stat().st_size} bytes, expected {entry['bytes']}. Delete it and rerun.")
    return dest


def safe_members(tar: tarfile.TarFile, wanted: set[str]) -> list[tarfile.TarInfo]:
    """The regular-file members named in `wanted`; refuses any absolute or parent-relative path."""
    out = []
    for m in tar:
        if m.name in wanted:
            if m.name.startswith("/") or ".." in Path(m.name).parts or not m.isfile():
                sys.exit(f"refusing archive member {m.name!r}")
            out.append(m)
    return out


def extract_tar(archive: Path, dest: Path, wanted: set[str]) -> int:
    """Extract the listed members (paths relative to dest) and nothing else."""
    with tarfile.open(archive) as tar:
        members = safe_members(tar, wanted)
        missing = wanted - {m.name for m in members}
        if missing:
            sys.exit(f"{archive.name} lacks {len(missing)} files, e.g. {sorted(missing)[:3]}")
        for m in members:
            out = dest / m.name
            out.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(m) as src, open(out, "wb") as f:
                shutil.copyfileobj(src, f, 1 << 20)
    return len(members)


def index_tree(root: Path, names: set[str]) -> dict[str, Path]:
    """Find the named files anywhere under root (the datasets' file names are unique)."""
    found = {}
    for d, _, files in os.walk(root, followlinks=True):
        for n in files:
            if n in names and n not in found:
                found[n] = Path(d) / n
    return found


def copy_manifest(manifest: Path, class_dir: Path) -> None:
    """The class's frozen files: splits/, analysis/ and (classification) classes.json, verbatim."""
    for sub in ("splits", "analysis"):
        if (manifest / sub).is_dir():
            if (class_dir / sub).exists():
                shutil.rmtree(class_dir / sub)
            shutil.copytree(manifest / sub, class_dir / sub)
    for name in ("classes.json",):
        if (manifest / name).is_file():
            shutil.copyfile(manifest / name, class_dir / name)


def verify(files: dict[str, dict], base: Path, what: str) -> None:
    """Every listed file exists under base with its size and sha256 ({rel path: {bytes, sha256}})."""
    bad = []
    for rel, rec in sorted(files.items()):
        p = base / rel
        if not p.is_file() or p.stat().st_size != rec["bytes"] or sha256(p) != rec["sha256"]:
            bad.append(rel)
    if bad:
        sys.exit(f"{what}: {len(bad)} of {len(files)} files are missing or differ, e.g. {bad[:3]}")
    print(f"[setup] {what}: {len(files)} files, every sha256 checked", flush=True)


def load_json(path: Path):
    return json.loads(path.read_text())
