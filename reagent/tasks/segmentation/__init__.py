"""Segmentation (ADE20K classes): SAM3 labels, YOLO26n-sem trains, pooled foreground IoU measures.

    annotator.py   SAM3 with the presence and area gates, in a worker process
    masks.py       mask labels (label.png), the overlay drawn back from each label, mask metrics
    heads.py       the one-class head cut into the Cityscapes-pretrained YOLO26n-sem

Every property is per image: a pooled IoU cannot be split per object, since a false-positive pixel
belongs to no object. A candidate is measured by the photo metrics, the mask metrics of its label,
and one VLM call on the plain photograph about the class content of the whole scene. The real val
split is a manifest (`splits/fold_<NNNN>.json`: [{id, label: positive | negative}]) with a mask per
image in labels/val/ (SAM3's; all-zero for a negative).
"""
from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from ...generation.plan import flux_dims
from ...properties import axes as spec
from ..base import TaskAdapter
from . import evidence as _evidence, text as _text
from .annotator import Segmenter, annotate_image, decode_mask_png
from .masks import (LABEL_NAME, MASK_FRAC_TOLERANCE, mask_metrics, mask_roundtrip_delta,
                    write_mask_label, write_mask_viz)

MANIFEST_FIELDS = [
    "cand_id", "iter", "prompt_id", "scene_id", "style", "seed", "width", "height",
    "n_components", "presence", "outcome", "outcome_reason",
    "vlm_calls", "flags", "image_metrics",
    "augmentation", "blockiness",
    "prompt",
]


def analysis_block(measurements: dict, vlm: dict | None = None) -> dict:
    """The measured state of one image: every axis's raw value and bin (photo metrics, mask
    metrics and VLM answers in one `image` dict), the component count and the largest component's
    box. Measured on `raw.jpg`, the pixels the annotator saw."""
    from ...generation.records import bins_of_image
    merged = {**(measurements or {}), **(vlm or {})}
    return {
        "image": {ax: merged.get(ax) for ax in spec.IMAGE_AXES},
        "image_bins": bins_of_image(merged),
        "n_components": measurements.get("n_components"),
        "dominant_bbox": measurements.get("dominant_bbox"),
        **({"vlm_free_text": {k: v for k, v in (vlm or {}).items() if k not in spec.AXES}}
           if vlm and any(k not in spec.AXES for k in vlm) else {}),
    }


class Segmentation(TaskAdapter):
    name = "segmentation"
    annotator_name = "SAM3"
    label_name = LABEL_NAME
    label_suffix = ".png"
    vlm_framing = "image"
    manifest_fields = MANIFEST_FIELDS
    evidence = _evidence
    text = _text

    # -- the real set R --------------------------------------------------------------------------
    def val_items(self, run) -> list[tuple[str, bool]]:
        manifest = json.loads(run.val_selection_path().read_text())
        return [(f"{i['id']}.jpg", i.get("label") == "positive") for i in manifest]

    def resolution_pool(self, run) -> list[tuple[int, int]]:
        """The val POSITIVES' sizes (read from the images), snapped to klein's grid: the negatives
        are photographs of something else."""
        img_dir, pool = run.val_image_dir(), []
        for name, positive in self.val_items(run):
            p = img_dir / name
            if not positive or not p.exists():
                continue
            with Image.open(p) as im:
                w, h = im.size
            pool.append(flux_dims(int(w), int(h)))
        return pool or [(1024, 1024)]

    # -- the annotator ---------------------------------------------------------------------------
    def make_annotator(self, in_process: bool = False, run=None):
        from ...models import HF_MODELS
        sam3 = HF_MODELS["sam3"]
        return Segmenter(sam3.repo, sam3.revision, in_process=in_process)

    def annotator_settings(self, run) -> dict:
        """The run's annotator settings with the concept filled in (inputs/annotator.yaml)."""
        a = run.cfg["annotator"]
        return {**a, "text": a.get("text") or run.display}

    def annotator_record_name(self) -> str:
        return "annotator.yaml"

    def annotator_record_header(self) -> str:
        return ("# SAM3 settings used for THIS iteration's annotation. With no admission gate, these are\n"
                "# the only thing deciding which generated images become training data.\n"
                "#\n"
                "# `min_presence` is the one that matters. SAM3 does NOT return an empty mask for a concept\n"
                "# that is absent from the image -- it returns a confident, plausibly-sized, wrong one\n"
                "# (measured 2026-08-19: median 31% of the frame, and 56% of those inside the range of real\n"
                "# targets), so the area gates cannot catch a generation that missed the target. The\n"
                "# presence head can: present vs absent separate at 0.9731 vs 0.0301.\n")

    def annotate(self, annotator, image_path, run, row=None) -> dict:
        return annotate_image(annotator, image_path, run.cfg["annotator"], run.display)

    def annotation_record(self, ann: dict) -> dict:
        return {"mask_frac": ann["mask_frac"], "n_components": ann["n_components"],
                "presence": ann.get("presence"), "reject_reason": ann["reject_reason"]}

    def accepted(self, ann: dict) -> bool:
        return not ann["reject_reason"]

    # -- properties and labels -------------------------------------------------------------------
    def measure(self, run, engine, it: int, cand_id: str, image_path, ann: dict) -> tuple[dict, int]:
        """The photo and mask metrics, and one VLM call on the plain photograph (none for an image
        with no foreground, or a class without VLM questions)."""
        from ...properties.geometric import image_metrics
        from ...properties.vlm import measure_image
        mask = decode_mask_png(ann["mask_png"])
        m = {**image_metrics(image_path), **mask_metrics(image_path, mask)}
        if not spec.VLM_KEYS or not m.get("mask_frac"):
            return analysis_block(m, None), 0
        return analysis_block(m, measure_image(engine, run.vlm_cache_dir(), image_path)), 1

    def write_label(self, cdir: Path, image_path: Path, ann: dict, analysis: dict) -> None:
        write_mask_label(ann, cdir / LABEL_NAME)

    def check_labels(self, run, it: int, records: list, quality: int) -> dict:
        """Each mask drawn back from its file; its coverage and component count checked against
        record.yaml (exactly: a PNG round trip is lossless)."""
        stats = {"written": 0, "frac_mismatch": 0, "component_mismatch": 0, "worst_frac_delta": 0.0}

        def _one(r):
            drawn = write_mask_viz(run.synth_img_dir(it) / f"{r.cand_id}.jpg",
                                   run.synth_lbl_dir(it) / f"{r.cand_id}{self.label_suffix}",
                                   run.synth_viz_dir(it) / f"{r.cand_id}.jpg", quality=quality)
            return r.cand_id, mask_roundtrip_delta(drawn, r.data.get("analysis", {}).get("image"))

        with ThreadPoolExecutor(max_workers=8, thread_name_prefix="viz") as ex:
            for cand_id, delta in ex.map(_one, records):
                stats["written"] += 1
                if delta is None:
                    continue
                if delta["n_components_delta"]:
                    stats["component_mismatch"] += 1
                    print(f"[genloop] iter {it}: LABEL MISMATCH {cand_id} — label.png has "
                          f"{delta['n_components_delta']} more/fewer components than record.yaml",
                          flush=True)
                if delta["mask_frac_delta"] > MASK_FRAC_TOLERANCE:
                    stats["frac_mismatch"] += 1
                    print(f"[genloop] iter {it}: LABEL MISMATCH {cand_id} — label.png covers "
                          f"{delta['mask_frac_delta']:.6f} more/less of the frame than recorded",
                          flush=True)
                stats["worst_frac_delta"] = max(stats["worst_frac_delta"], delta["mask_frac_delta"])
        return stats

    # -- reports ---------------------------------------------------------------------------------
    def manifest_columns(self, d: dict) -> dict:
        ann = d.get("annotation") or {}
        return {"n_components": ann.get("n_components"), "presence": ann.get("presence")}

    def batch_counts(self, items: list) -> tuple[dict, dict]:
        """The components per annotated image, and SAM3's presence scores over the whole batch
        (present and absent concepts separate far apart, so a batch with many in the middle band
        is producing scenes SAM3 half-recognizes)."""
        components, presences = Counter(), []
        for _d, row in items:
            if row.get("presence") is not None:
                presences.append(float(row["presence"]))
            if row["outcome"] == "annotated":
                components[int(row["n_components"] or 0)] += 1
        presence = ({"n": len(presences),
                     "min": round(min(presences), 4), "max": round(max(presences), 4),
                     "median": round(sorted(presences)[len(presences) // 2], 4),
                     "frac_mid_band": round(
                         sum(1 for p in presences if 0.05 <= p <= 0.95) / len(presences), 4)}
                    if presences else None)
        return ({"components_per_image": {str(k): v for k, v in sorted(components.items())}},
                {"presence": presence})

    # -- the student -----------------------------------------------------------------------------
    def data_yaml(self, run, in_dir: Path) -> str:
        """Ultralytics' semantic dataset: masks in the `labels/` sibling of each image folder,
        0 -> background, 255 -> the class."""
        return (f"train: {in_dir / 'train.txt'}\n"
                f"val: {in_dir / 'realval.txt'}\n"
                f"masks_dir: labels\n"
                f"nc: 1\n"
                f"names:\n  0: {run.cls}\n"
                f"label_mapping:\n  0: 0\n  255: 1\n"
                f"ignore_label: 255\n")

    def trainer_args(self, run, it: int) -> list:
        """Cut YOLO26n-sem's head to this class, drawn with `train.head_init_seed`, into
        `iter_<N>/m0_<class>_init.pt`."""
        seed = run.cfg["train"].get("head_init_seed")
        return ["--single-head", run.cls, "--head-seed", "none" if seed is None else int(seed),
                "--head-out", run.run_dir(it) / f"m0_{run.cls}_init.pt"]

    def eval_summary(self, split: str, r: dict) -> dict:
        """`AP` holds the pooled foreground IoU: the key the loop's verdict reads, as in the
        paper's segmentation harness."""
        short = "val" if split == "val" else "heldout"
        return {"AP": r.get(f"{short}_mIoU"), "pixel_accuracy": r.get(f"{short}_pixel_accuracy"),
                "n_images": r.get("n_images"), "n_positive": r.get("n_positive")}
