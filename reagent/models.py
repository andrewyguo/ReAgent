"""The model weights ReAgent uses, pinned to the exact revisions the paper's runs used.

This is the one place those pins live. scripts/download_models.py, scripts/check_env.py and
servers/launch.sh all read it. `python reagent/models.py` prints the table.

Where weights go: $REAGENT_MODELS (default <repo>/models), with Hugging Face repos in an HF hub
cache under hf/ and the YOLO checkpoints under yolo/.
"""
from __future__ import annotations

import os
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def models_dir() -> Path:
    return Path(os.environ.get("REAGENT_MODELS", REPO_ROOT / "models")).expanduser().resolve()


def hf_cache_dir() -> Path:
    return models_dir() / "hf"


def yolo_dir() -> Path:
    return models_dir() / "yolo"


@dataclass(frozen=True)
class HFModel:
    key: str
    repo: str
    revision: str            # the commit the paper's runs used
    used_for: str
    gated: str               # "no"; "auto" = accept the license, approved at once; "manual" = owner approves
    download_gb: float       # with ignore_patterns applied
    ignore_patterns: tuple[str, ...] = ()   # files we never load (duplicate weight formats, samples)


@dataclass(frozen=True)
class URLWeights:
    key: str
    filename: str
    url: str
    sha256: str
    used_for: str


HF_MODELS: dict[str, HFModel] = {m.key: m for m in [
    HFModel("qwen", "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4", "3af5ca2972faf6de1fd6f4efc4d8d319ca751e8b",
            "prompt writing, VLM property measurements, Qwen diagnosis (vLLM server)", "no", 24.5),
    # HF main moved on after the paper's runs (2026-11-19); this is the revision they used.
    HFModel("flux", "black-forest-labs/FLUX.2-klein-9B", "92196c8e11f7b6cf2b7493e037d8c5345c559216",
            "image generation (FLUX server)", "auto", 34.7,
            ignore_patterns=("flux-2-klein-9b.safetensors", "*.jpg")),
    HFModel("gd", "IDEA-Research/grounding-dino-base", "12bdfa3120f3e7ec7b434d90674b3396eccf88eb",
            "detection annotator (GroundingDINO)", "no", 0.9,
            ignore_patterns=("pytorch_model.bin",)),
    HFModel("sam3", "facebook/sam3", "3c879f39826c281e95690f02c7821c4de09afae7",
            "segmentation annotator (SAM3)", "manual", 3.4,
            ignore_patterns=("sam3.pt",)),
    HFModel("dinov3", "facebook/dinov3-vitb16-pretrain-lvd1689m", "5931719e67bbdb9737e363e781fb0c67687896bc",
            "classification teacher backbone (DINOv3-B)", "manual", 0.3),
]}

_ASSETS = "https://github.com/ultralytics/assets/releases/download/v8.4.0"

# Byte-identical to the checkpoints the paper's runs started from.
YOLO_WEIGHTS: dict[str, URLWeights] = {w.key: w for w in [
    URLWeights("yolo26n", "yolo26n.pt", f"{_ASSETS}/yolo26n.pt",
               "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef",
               "detection student S_0"),
    URLWeights("yolo26n-sem", "yolo26n-sem.pt", f"{_ASSETS}/yolo26n-sem.pt",
               "f3f293cca764de1f93044030d8d5612de9c5ffbf37c9c8ea1b69418b73038999",
               "segmentation student S_0 (19-class Cityscapes; the head is rebuilt for one class)"),
    URLWeights("yolo26n-cls", "yolo26n-cls.pt", f"{_ASSETS}/yolo26n-cls.pt",
               "0dd6f8dbc448870ac98a3cbb7156f923f7ce21fed3755d4019169ffffd279e81",
               "classification student S_0"),
]}


def snapshot_path(m: HFModel) -> Path:
    """Where the pinned revision lands in the HF hub cache."""
    return hf_cache_dir() / ("models--" + m.repo.replace("/", "--")) / "snapshots" / m.revision


def pretrained(repo: str, revision: str | None) -> tuple[str, dict]:
    """What to give `from_pretrained`: the folder of the downloaded weights, or the repo and its
    revision if they aren't there. By name, transformers also asks the Hub for files a repo doesn't
    have, so a run needed the network and, for a gated repo, a token."""
    folder = hf_cache_dir() / ("models--" + repo.replace("/", "--")) / "snapshots" / str(revision)
    if (folder / "config.json").is_file() and any(folder.glob("*.safetensors")):
        return str(folder), {}
    return repo, {"revision": revision}


def _print_shell() -> None:
    """Shell assignments for servers/launch.sh: eval "$(python reagent/models.py --shell)"."""
    for key in ("qwen", "flux"):
        m = HF_MODELS[key]
        print(f"{key.upper()}_REPO={shlex.quote(m.repo)}")
        print(f"{key.upper()}_REV={shlex.quote(m.revision)}")


def _print_table() -> None:
    print(f"models dir: {models_dir()}")
    for m in HF_MODELS.values():
        print(f"  {m.key:12s} {m.repo:42s} rev {m.revision[:12]}  {m.download_gb:5.1f} GB  "
              f"gated={m.gated:6s}  {m.used_for}")
    for w in YOLO_WEIGHTS.values():
        print(f"  {w.key:12s} {w.filename:42s} sha {w.sha256[:12]}  {w.used_for}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--shell"]:
        _print_shell()
    else:
        _print_table()
