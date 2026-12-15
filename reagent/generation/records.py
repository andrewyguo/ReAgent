"""The per-candidate record: one record.yaml per generated image (generate_stage/intermediate/
3_candidates/<cand_id>/), written once the candidate is fully measured, so an interrupted candidate
leaves no record and is regenerated. It holds the FLUX request, the annotation, the measurements
with their bins (per image, and per box for detection: the task's `analysis` block, built by its
adapter), and the augmentation applied. COLLECT and the pool read it back.
"""
from __future__ import annotations
from pathlib import Path

import yaml

from ..properties import axes as spec


class _NoAliasDumper(yaml.SafeDumper):
    """Repeated dicts would otherwise come out as YAML anchors/aliases (`&id001` / `*id001`).
    Valid YAML, unreadable record — this dumper writes the value out every time instead."""
    def ignore_aliases(self, data):
        return True


def _block_str(dumper, value):
    """Emit any multi-line string as a `|` block scalar rather than one quoted line with `\n`
    escapes — matters for the prompt text, which is a paragraph."""
    style = "|" if "\n" in value else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


_NoAliasDumper.add_representer(str, _block_str)


def dump_yaml(data) -> str:
    """The harness's one YAML rendering: insertion order kept, no aliases, block scalars for
    anything multi-line."""
    return yaml.dump(data, Dumper=_NoAliasDumper, sort_keys=False, width=100,
                     allow_unicode=True, default_flow_style=False)


def bins_of_image(im: dict) -> dict:
    return {ax: spec.bin_of(ax, im.get(ax)) for ax in spec.IMAGE_AXES}


def set_aug_analysis(analysis: dict, image_metrics: dict) -> dict:
    """Add the POST-AUGMENTATION image measurement beside the raw one, in place. The photo metrics
    are re-measured on the augmented pixels; every other image axis (segmentation's mask axes and
    VLM answers) is carried over, since the augmentations keep the frame."""
    analysis["image_aug"] = {**(analysis.get("image") or {}),
                             **{ax: image_metrics[ax] for ax in spec.IMAGE_AXES
                                if ax in image_metrics}}
    analysis["image_aug_bins"] = bins_of_image(analysis["image_aug"])
    return analysis


def effective_image(analysis: dict) -> dict:
    """The image metrics of the pixels that actually reach TRAINING — augmented if there was an
    augmentation, raw otherwise. ONE definition, because `batch_metrics.json`, `pool_metrics.json`
    and `manifest.csv` must agree about which pixels they are describing."""
    an = analysis or {}
    return an.get("image_aug") or an.get("image") or {}


def effective_image_bins(analysis: dict) -> dict:
    """`effective_image`'s bins. See that function."""
    an = analysis or {}
    return an.get("image_aug_bins") or an.get("image_bins") or {}


DETAIL_KEYS = ("generation", "annotation", "analysis", "augmentation", "vlm_calls", "flags")

OUTCOME_ANNOTATED = "annotated"
OUTCOME_UNANNOTATABLE = "unannotatable"


def _render(d: dict) -> dict:
    """The flat working dict -> the on-disk document: summary first, evidence under `details`."""
    doc = {k: d.get(k) for k in ("cand_id", "iter", "prompt_id", "scene_id", "style", "prompt")}
    doc["outcome"] = d.get("outcome")
    if d.get("outcome_reason"):
        doc["outcome_reason"] = d["outcome_reason"]
    doc["images"] = d.get("images") or {}

    ann, an = d.get("annotation") or {}, d.get("analysis") or {}
    if ann or an:
        doc["summary"] = {
            "n_boxes": ann.get("n_boxes"),
            "annotation_recovery": ann.get("recovery"),
            **({"reject_reason": ann["reject_reason"]} if ann.get("reject_reason") else {}),
            **({"image_bins": an.get("image_bins"),
                "box_bins": [b.get("bins") for b in an.get("boxes") or []]} if an else {}),
        }
    doc["details"] = {k: d[k] for k in DETAIL_KEYS if k in d}
    return doc


def _unrender(doc: dict) -> dict:
    """The on-disk document -> the flat working dict. The summary carries nothing `details` does
    not, so it is simply dropped."""
    if "details" not in doc:
        return dict(doc)
    d = {k: doc.get(k) for k in ("cand_id", "iter", "prompt_id", "scene_id", "style", "prompt")}
    for k in ("outcome", "outcome_reason"):
        if doc.get(k) is not None:
            d[k] = doc[k]
    d["images"] = doc.get("images") or {}
    d.update(doc.get("details") or {})
    return d


RECORD_NAME = "record.yaml"
PROMPT_NAME = "prompt.txt"
RAW_NAME = "raw.jpg"
AUG_NAME = "aug.jpg"


class ImageRecord:
    """Accumulates one candidate's record and writes it into the candidate's own folder. The
    internal `data` dict is flat and keyed the way the stage code expects; the staged layout is
    produced at save time."""

    def __init__(self, cand_id: str, iter: int, meta: dict, dir: Path | None = None):
        self.cand_id = cand_id
        self.dir = Path(dir) if dir else None
        self.data = {
            "cand_id": cand_id,
            "iter": iter,
            "prompt_id": meta.get("prompt_id"),
            "scene_id": meta.get("scene_id"),
            "style": meta.get("style"),
            "prompt": meta.get("prompt"),
            "generation": {"seed": meta.get("seed"), "width": meta.get("width"),
                           "height": meta.get("height")},
            "images": {},
        }

    @property
    def path(self) -> Path | None:
        return (self.dir / RECORD_NAME) if self.dir else None

    def image_path(self, stage: str = "raw") -> Path | None:
        """Resolve one stage's image to an absolute path. `images` holds bare filenames so a copied
        candidate folder stays self-describing; this is the only place they get joined."""
        name = self.data.get("images", {}).get(stage)
        if not name or self.dir is None:
            return None
        return self.dir / name

    def set(self, key: str, value) -> "ImageRecord":
        self.data[key] = value
        return self

    def add_image(self, stage: str, path) -> "ImageRecord":
        """Register one stage's image by FILENAME (it lives in this candidate's folder)."""
        self.data["images"][stage] = Path(path).name
        return self

    def write_prompt(self) -> None:
        if self.dir and self.data.get("prompt"):
            (self.dir / PROMPT_NAME).write_text(str(self.data["prompt"]).rstrip() + "\n")

    def save(self, candidates_root: Path | None = None) -> Path:
        """Write record.yaml into this candidate's folder, creating it on first save."""
        if candidates_root is not None:
            self.dir = Path(candidates_root) / self.cand_id
        if self.dir is None:
            raise ValueError(f"[record] {self.cand_id}: no candidate dir to save into")
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / RECORD_NAME).write_text(dump_yaml(_render(self.data)))
        return self.dir / RECORD_NAME

    @classmethod
    def from_data(cls, doc: dict, dir: Path | None = None) -> "ImageRecord":
        rec = cls(doc["cand_id"], doc.get("iter"), {}, dir=dir)
        rec.data = _unrender(doc)
        return rec


def load_records(candidates_root: Path, iter: int | None = None) -> dict:
    """{cand_id: ImageRecord} for every candidate folder already on disk. Unreadable or truncated
    records are skipped with a warning rather than killing a resume — the candidate is simply
    re-generated."""
    out = {}
    d = Path(candidates_root)
    if not d.exists():
        return out
    for p in sorted(d.glob(f"*/{RECORD_NAME}")):
        try:
            data = yaml.safe_load(p.read_text())
        except yaml.YAMLError as e:
            print(f"[record] WARNING {p.parent.name}/{p.name} unreadable ({e}); ignoring",
                  flush=True)
            continue
        if not isinstance(data, dict) or "cand_id" not in data:
            continue
        if iter is not None and data.get("iter") != iter:
            continue
        out[data["cand_id"]] = ImageRecord.from_data(data, dir=p.parent)
    return out
