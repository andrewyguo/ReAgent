"""Detection (Objects365 classes): GroundingDINO labels, YOLO26n trains, COCO AP measures.

    annotator.py   GroundingDINO with tile and rotation recovery, in a worker process
    labels.py      YOLO label lines, the overlay drawn back from each label file

Properties are per box: the geometric box metrics and the VLM instrument on a padded crop of each
box, plus the photo metrics per image. The real val split is a COCO-style label file
(`splits/fold_<NNNN>_gt.json`).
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
from .annotator import Detector, annotate_image
from .labels import LABEL_NAME, LABEL_TOLERANCE_PX, label_mismatch, write_viz, yolo_label_lines

MANIFEST_FIELDS = [
    "cand_id", "iter", "prompt_id", "scene_id", "style", "seed", "width", "height",
    "n_boxes", "recovery", "outcome", "outcome_reason",
    "vlm_calls", "flags", "image_metrics", "boxes",
    "augmentation", "blockiness",
    "prompt",
]


def bins_of_box(box: dict) -> dict:
    return {ax: spec.bin_of(ax, box.get(ax)) for ax in spec.BOX_AXES}


def analysis_block(image_metrics: dict, boxes: list[dict]) -> dict:
    """The measured state of one image: raw values + the bin each falls in, in the shared
    vocabulary of the task's axes (`spec`). Measured on `raw.jpg`, i.e. on the pixels the ANNOTATOR saw."""
    from ...generation.records import bins_of_image
    return {
        "image": {ax: image_metrics.get(ax) for ax in spec.IMAGE_AXES},
        "image_bins": bins_of_image(image_metrics),
        "n_boxes": len(boxes),
        "boxes": [{"xyxy": b.get("xyxy"), "gd_conf": b.get("gd_conf"),
                   **{ax: b.get(ax) for ax in spec.BOX_AXES},
                   "bins": bins_of_box(b)} for b in boxes],
    }


class Detection(TaskAdapter):
    name = "detection"
    annotator_name = "GroundingDINO"
    label_name = LABEL_NAME
    label_suffix = ".txt"
    label_tolerance = LABEL_TOLERANCE_PX
    vlm_framing = "box"
    manifest_fields = MANIFEST_FIELDS
    evidence = _evidence
    text = _text

    # -- the real set R --------------------------------------------------------------------------
    def val_items(self, run) -> list[tuple[str, bool]]:
        """Every image the fold's val GT lists; positive = it has a (non-crowd) box."""
        gt = json.loads(run.val_gt_path().read_text())
        with_box = {a["image_id"] for a in gt.get("annotations") or [] if not a.get("iscrowd")}
        return [(Path(im["file_name"]).name, im["id"] in with_box) for im in gt.get("images") or []]

    def resolution_pool(self, run) -> list[tuple[int, int]]:
        """Every image the fold's val GT lists (positives and negatives), snapped to klein's grid."""
        gt = json.loads(run.val_gt_path().read_text())
        pool = [flux_dims(int(im["width"]), int(im["height"]))
                for im in gt["images"] if im.get("width") and im.get("height")]
        return pool or [(1024, 1024)]

    # -- the annotator ---------------------------------------------------------------------------
    def make_annotator(self, in_process: bool = False, run=None):
        from ...models import HF_MODELS
        gd = HF_MODELS["gd"]
        return Detector(gd.repo, gd.revision, in_process=in_process)

    def annotator_settings(self, run) -> dict:
        """The run's annotator settings with the text query filled in (inputs/detector.yaml)."""
        a = run.cfg["annotator"]
        return {**a, "text": a.get("text") or f"{run.display}."}

    def annotator_record_name(self) -> str:
        return "detector.yaml"

    def annotator_record_header(self) -> str:
        return ("# GroundingDINO settings used for THIS iteration's annotation. With no admission gate,\n"
                "# these thresholds are the only thing deciding which generated images become training\n"
                "# data — an image with no box has no label and is dropped.\n")

    def annotate(self, annotator, image_path, run, row=None) -> dict:
        return annotate_image(annotator, image_path, run.cfg["annotator"], run.display)

    def annotation_record(self, ann: dict) -> dict:
        return {"n_boxes": len(ann["boxes"]), "recovery": ann["recovery"],
                "reject_reason": ann["reject_reason"]}

    def accepted(self, ann: dict) -> bool:
        return bool(ann["boxes"])

    # -- properties and labels -------------------------------------------------------------------
    def measure(self, run, engine, it: int, cand_id: str, image_path, ann: dict) -> tuple[dict, int]:
        """The photo metrics, and per box the geometric metrics and the VLM instrument on a padded
        crop (one call per box)."""
        from ...properties.geometric import box_metrics, image_metrics
        from ...properties.vlm import measure_box
        im = image_metrics(image_path)
        out_boxes, n_vlm = [], 0
        for i, b in enumerate(ann["boxes"]):
            rec = dict(b)
            rec.update(box_metrics(image_path, b["xyxy"]))
            crop = run.crops_dir(it) / f"{cand_id}_b{i}.jpg"
            rec.update(measure_box(engine, run.vlm_cache_dir(), image_path, b["xyxy"], crop))
            n_vlm += 1
            rec["gd_conf"] = b.get("score", rec.get("gd_conf"))
            out_boxes.append(rec)
        return analysis_block(im, out_boxes), n_vlm

    def write_label(self, cdir: Path, image_path: Path, ann: dict, analysis: dict) -> None:
        """The YOLO label, normalized against the image the boxes are in."""
        with Image.open(image_path) as im:
            W, H = im.size
        (cdir / LABEL_NAME).write_text(
            yolo_label_lines([{"xyxy": b["xyxy"]} for b in analysis["boxes"]], W, H))

    def check_labels(self, run, it: int, records: list, quality: int) -> dict:
        """Each label drawn back from its file; the box count and every coordinate checked against
        record.yaml (within LABEL_TOLERANCE_PX)."""
        stats = {"written": 0, "count_mismatch": 0, "coord_mismatch": 0, "worst_delta_px": 0.0}

        def _one(r):
            drawn = write_viz(run.synth_img_dir(it) / f"{r.cand_id}.jpg",
                              run.synth_lbl_dir(it) / f"{r.cand_id}{self.label_suffix}",
                              run.synth_viz_dir(it) / f"{r.cand_id}.jpg", quality=quality)
            return r.cand_id, len(drawn), label_mismatch(
                drawn, [b["xyxy"] for b in r.data["analysis"]["boxes"]])

        with ThreadPoolExecutor(max_workers=8, thread_name_prefix="viz") as ex:
            for cand_id, n_drawn, worst in ex.map(_one, records):
                stats["written"] += 1
                if worst is None:
                    stats["count_mismatch"] += 1
                    print(f"[genloop] iter {it}: LABEL MISMATCH {cand_id} — {n_drawn} labels in "
                          f"the file, a different count in record.yaml", flush=True)
                elif worst > self.label_tolerance:
                    stats["coord_mismatch"] += 1
                    stats["worst_delta_px"] = max(stats["worst_delta_px"], round(worst, 3))
                    print(f"[genloop] iter {it}: LABEL MISMATCH {cand_id} — the label file is "
                          f"{worst:.2f}px from the recorded box", flush=True)
                else:
                    stats["worst_delta_px"] = max(stats["worst_delta_px"], round(worst, 3))
        return stats

    # -- reports ---------------------------------------------------------------------------------
    def manifest_columns(self, d: dict) -> dict:
        ann = d.get("annotation") or {}
        return {"n_boxes": ann.get("n_boxes"), "recovery": ann.get("recovery"),
                "boxes": (d.get("analysis") or {}).get("boxes", [])}

    def batch_counts(self, items: list) -> tuple[dict, dict]:
        """How each image was annotated (`annotation_recovery`: none, tile, rotation) and the boxes
        per annotated image."""
        recovery, boxes_per_image = Counter(), Counter()
        for d, row in items:
            recovery[str((d.get("annotation") or {}).get("recovery"))] += 1
            if row["outcome"] == "annotated":
                boxes_per_image[int(row["n_boxes"] or 0)] += 1
        return ({"annotation_recovery": dict(recovery),
                 "boxes_per_image": {str(k): v for k, v in sorted(boxes_per_image.items())}}, {})

    # -- the student -----------------------------------------------------------------------------
    def data_yaml(self, run, in_dir: Path) -> str:
        return (f"train: {in_dir / 'train.txt'}\nval: {in_dir / 'realval.txt'}\nnc: 1\n"
                f"names: ['{run.cls}']\n")

    def eval_summary(self, split: str, r: dict) -> dict:
        short = "val" if split == "val" else "heldout"
        return {"AP": r.get(f"{short}_AP"), "AP50": r.get(f"{short}_AP50"),
                "n_dets": r.get("n_dets"), "n_images": r.get("n_images")}
