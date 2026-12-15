#!/usr/bin/env python
"""Download the model weights ReAgent uses, at the revisions the paper's runs used.

    python scripts/download_models.py                  # everything, about 64 GB
    python scripts/download_models.py --only gd,yolo   # a subset
    python scripts/download_models.py --check-access   # download nothing; report what is missing

Weights go to $REAGENT_MODELS (default ./models). Hugging Face repos go in an HF hub cache under
models/hf, and the YOLO checkpoints under models/yolo. The pins are in reagent/models.py.
Gated repos need a Hugging Face token with access: set HF_TOKEN, or run `hf auth login`.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # works without the editable install

# Plain HTTPS downloads by default. Hugging Face's Xet transfer path stalled on our network while
# HTTPS ran at full speed. Set HF_HUB_DISABLE_XET=0 to use Xet.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from reagent.models import (HF_MODELS, YOLO_WEIGHTS, hf_cache_dir, models_dir,  # noqa: E402
                            yolo_dir)

HOW_TO_GET_ACCESS = {
    "auto": "accept the license on the model page (access is granted immediately)",
    "manual": "request access on the model page (the owner approves by hand, which can take a while)",
}


ATTEMPTS, RETRY_S = 3, 20       # a network failure is retried; an access problem is reported at once


def retrying(what: str, fn):
    """fn(), tried again after a network failure. Hugging Face's "no access" and "not found" errors
    are raised at once: they don't go away by themselves."""
    import httpx
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    for attempt in range(1, ATTEMPTS + 1):
        try:
            return fn()
        except (GatedRepoError, RepositoryNotFoundError):
            raise
        except (httpx.TransportError, OSError) as e:
            if attempt == ATTEMPTS:
                raise
            print(f"  {what}: attempt {attempt} failed ({type(e).__name__}: {e}); retrying in "
                  f"{RETRY_S} s", flush=True)
            time.sleep(RETRY_S)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def access_problems(keys: list[str]) -> list[str]:
    """One line per Hugging Face repo that the current token cannot download, or that could not be
    checked."""
    from huggingface_hub import auth_check
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    problems = []
    for key in keys:
        m = HF_MODELS[key]
        try:
            retrying(m.repo, lambda: auth_check(m.repo))
        except GatedRepoError:
            how = HOW_TO_GET_ACCESS.get(m.gated, "request access on the model page")
            problems.append(f"{m.repo}: no access with this token. To fix: {how}, "
                            f"https://huggingface.co/{m.repo}, then set HF_TOKEN.")
        except RepositoryNotFoundError:
            problems.append(f"{m.repo}: not found for this token")
        except Exception as e:  # network or authentication failure
            problems.append(f"{m.repo}: could not reach Hugging Face to check access "
                            f"({type(e).__name__}: {e}). Check the network and rerun.")
    return problems


def download_hf(key: str) -> Path:
    from huggingface_hub import snapshot_download

    m = HF_MODELS[key]
    return Path(snapshot_download(m.repo, revision=m.revision, cache_dir=hf_cache_dir(),
                                  ignore_patterns=list(m.ignore_patterns) or None))


def download_yolo(key: str) -> Path:
    w = YOLO_WEIGHTS[key]
    dest = yolo_dir() / w.filename
    if dest.exists() and sha256(dest) == w.sha256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".part", delete=False) as tmp:
        with urllib.request.urlopen(w.url, timeout=120) as r:
            for chunk in iter(lambda: r.read(1 << 20), b""):
                tmp.write(chunk)
    part = Path(tmp.name)
    got = sha256(part)
    if got != w.sha256:
        part.unlink()
        raise RuntimeError(f"{w.filename}: sha256 {got} does not match the pinned {w.sha256}")
    part.replace(dest)
    return dest


def main() -> int:
    choices = [*HF_MODELS, "yolo"]
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="", help=f"comma-separated subset of: {','.join(choices)}")
    ap.add_argument("--check-access", action="store_true",
                    help="only check Hugging Face access; download nothing")
    args = ap.parse_args()

    wanted = [k.strip() for k in args.only.split(",") if k.strip()] or choices
    unknown = sorted(set(wanted) - set(choices))
    if unknown:
        ap.error(f"unknown model(s) {unknown}; choose from {choices}")
    hf_keys = [k for k in wanted if k in HF_MODELS]

    print(f"models dir: {models_dir()}")
    problems = access_problems(hf_keys)
    for line in problems:
        print(f"  [problem] {line}")
    if args.check_access:
        if not problems:
            print(f"  access OK for: {', '.join(HF_MODELS[k].repo for k in hf_keys)}")
        return 1 if problems else 0
    if problems:
        print("Fix the problems above, or skip those models with --only.")
        return 1

    for key in hf_keys:
        m = HF_MODELS[key]
        print(f"  {m.repo} @ {m.revision[:12]} (~{m.download_gb} GB) ...", flush=True)
        print(f"    -> {retrying(m.repo, lambda: download_hf(key))}")
    if "yolo" in wanted:
        for key in YOLO_WEIGHTS:
            print(f"  {YOLO_WEIGHTS[key].filename} ...", flush=True)
            dest = retrying(YOLO_WEIGHTS[key].filename, lambda: download_yolo(key))
            print(f"    -> {dest} (sha256 verified)")
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
