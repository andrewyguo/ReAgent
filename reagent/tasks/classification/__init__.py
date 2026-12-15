"""Classification (Oxford-IIIT Pet, the paper's 10 breeds): one run covers every class of a dataset.

    teacher.py      DINOv3-B and the fold's linear probe, in a worker process
    imagefolder.py  the training set as an ImageFolder (the class directory is the label)
    evidence.py     the feedback evidence: accuracy per stratum and class, the confusions, the
                    style cells, the confusion-pair collages (collages.py)
    text.py         the classification wording of the scene writer, the agents and the reports

The scene writer writes each prompt for an assigned class (per-class allocation and slots:
prompts/allocation.py), and the plan carries that class to the teacher. The teacher's top class is
the label: an image the teacher puts in another class is kept under that class, and one whose
prompted class is not in the teacher's top 5 (or whose top score is below `annotator.min_conf`) gets
no label. `budget.images_per_iter` counts GENERATED candidates, as in the paper's classification
harness, and every candidate is measured (the five photo metrics; there is no VLM instrument). The
student is YOLO26n-cls on one GPU; the metric is balanced accuracy, against the dataset's labels.

The agents all run on Claude, as in the paper: the diagnosis agent, the style agent and the image
agent, which opens the confusion collages with Claude Code's Read. RealizationFeedback is the
delivery audit (the agents see what they asked for last iteration), and the diagnosis agent must
read `prompts.yaml` in every run.

The real val split is `splits/fold_<NNNN>.json` ({file name: class index}); the held-out set is
`splits/heldout.json`.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from ...generation.plan import flux_dims
from ...properties import axes as spec
from ..base import TaskAdapter
from . import evidence as _evidence, imagefolder, text as _text
from .teacher import Teacher

MANIFEST_FIELDS = [
    "cand_id", "iter", "prompt_id", "scene_id", "style", "seed", "width", "height",
    "prompted_class", "teacher_label", "teacher_conf", "agrees",
    "outcome", "outcome_reason", "flags", "image_metrics",
    "augmentation", "blockiness",
    "prompt",
]


def infer_prompted_class(prompt: str, classes: list) -> str | None:
    """The class a prompt names (the longest match), for a plan row that does not carry one."""
    t = " " + re.sub(r"[^a-z0-9 ]+", " ", prompt.lower().replace("_", " ")) + " "
    t = re.sub(r"\s+", " ", t)
    best = None
    for c in classes:
        name = " " + re.sub(r"\s+", " ", c.replace("_", " ").lower()) + " "
        if name in t and (best is None or len(name) > len(best)):
            best = name
    if best is None:
        return None
    for c in classes:
        if c.replace("_", " ").lower() == best.strip():
            return c
    return None


def analysis_block(measurements: dict) -> dict:
    """The photo metrics of one candidate and their bins (no boxes, no VLM answers)."""
    from ...generation.records import bins_of_image
    return {"image": {ax: measurements.get(ax) for ax in spec.IMAGE_AXES},
            "image_bins": bins_of_image(measurements), "n_boxes": 0, "boxes": []}


class Classification(TaskAdapter):
    name = "classification"
    annotator_name = "the DINOv3 teacher"
    label_name = ""                 # no label file: the class directory is the label
    label_suffix = ""
    vlm_framing = ""                # no VLM instrument
    manifest_fields = MANIFEST_FIELDS
    multi_class = True
    counts_generated = True
    measures_rejected = True
    results_column = "accuracy_top1"
    realization = "delivery_audit"
    artifact_catalogue = "prompts"
    evidence = _evidence
    text = _text

    # -- the real set R --------------------------------------------------------------------------
    def val_items(self, run) -> list[tuple[str, bool]]:
        return [(name, True) for name in json.loads(run.val_selection_path().read_text())]

    def resolution_pool(self, run) -> list[tuple[int, int]]:
        """Every val image's size (from rho_R, in its order), snapped to klein's grid."""
        ref = json.loads(run.val_reference_path().read_text())
        pool = [flux_dims(int(im["width"]), int(im["height"]))
                for im in (ref.get("images") or {}).values() if im.get("width") and im.get("height")]
        return pool or [(1024, 1024)]

    # -- the annotator ---------------------------------------------------------------------------
    def make_annotator(self, in_process: bool = False, run=None):
        from ...models import HF_MODELS
        d = HF_MODELS["dinov3"]
        return Teacher(d.repo, d.revision, run.classes, self.probe_path(run), in_process=in_process)

    @staticmethod
    def probe_path(run) -> Path:
        return run.analysis_dir() / "teacher_probe.pt"

    def annotator_settings(self, run) -> dict:
        from ...models import HF_MODELS
        a = run.cfg["annotator"]
        return {"model": HF_MODELS["dinov3"].repo,
                "probe": str(self.probe_path(run).relative_to(run.data_root)),
                "min_conf": float(a["min_conf"]), "require_top5": bool(a["require_top5"]),
                "n_classes": len(run.classes)}

    def annotator_record_name(self) -> str:
        return "annotator.yaml"

    def annotator_record_header(self) -> str:
        return ("# The teacher settings used for THIS iteration's annotation: DINOv3-B and the fold's\n"
                "# linear probe. The teacher's top class IS the training label (prompted X, teacher\n"
                "# says Y: kept as Y); an image gets no label when the prompted class is not in the\n"
                "# teacher's top 5 (require_top5), or the top score is below min_conf.\n")

    def annotate(self, annotator, image_path, run, row=None) -> dict:
        prompted = (((row or {}).get("cls") or "").strip()
                    or infer_prompted_class((row or {}).get("prompt") or "", run.classes))
        ann = annotator.annotate_images([image_path], [prompted])[0]
        a = run.cfg["annotator"]
        min_conf, require_top5 = float(a["min_conf"]), bool(a["require_top5"])
        below = ann["conf"] < min_conf
        off_prompt = require_top5 and ann.get("prompted_in_top5") is False
        ann["reject_reason"] = (f"teacher_conf {ann['conf']} < min_conf {min_conf}" if below else
                                (f"prompted class '{prompted}' not in teacher top-5 {ann.get('top5')}"
                                 if off_prompt else None))
        return ann

    def annotation_record(self, ann: dict) -> dict:
        return {"label": ann["label_name"], "label_idx": ann["label_idx"], "conf": ann["conf"],
                "prompted_class": ann["prompted_class"], "agrees": ann["agrees_with_prompt"],
                "prompted_in_top5": ann.get("prompted_in_top5"),
                "reject_reason": ann["reject_reason"]}

    def accepted(self, ann: dict) -> bool:
        return not ann["reject_reason"]

    # -- properties and labels -------------------------------------------------------------------
    def measure(self, run, engine, it: int, cand_id: str, image_path, ann: dict):
        """The five photo metrics; no VLM call (and no `vlm_calls` in the record)."""
        from ...properties.geometric import image_metrics
        return analysis_block(image_metrics(image_path)), None

    def write_label(self, cdir: Path, image_path: Path, ann: dict, analysis: dict) -> None:
        return None                 # the label is the class directory COLLECT links into

    def link_training_set(self, run, it: int, annotated: list) -> list:
        from ...generation.records import RAW_NAME
        return imagefolder.link_synth(run, it, annotated, RAW_NAME)

    def label_report(self, run, it: int, records: dict, linked: list, viz_on: bool,
                     quality: int) -> dict:
        return {}                   # no label file to draw back

    # -- reports ---------------------------------------------------------------------------------
    def manifest_columns(self, d: dict) -> dict:
        ann = d.get("annotation") or {}
        return {"prompted_class": ann.get("prompted_class"), "teacher_label": ann.get("label"),
                "teacher_conf": ann.get("conf"), "agrees": ann.get("agrees")}

    def prompt_tally(self) -> dict:
        return {"agreed": 0}

    def count_prompt(self, st: dict, row: dict) -> None:
        if row["outcome"] == "annotated" and row["agrees"]:
            st["agreed"] += 1

    def batch_counts(self, items: list) -> tuple[dict, dict]:
        """Generation fidelity (does the teacher see the prompted class?) and the images per label,
        which the next iteration's allocation reads."""
        labels, per_class, n_ok, n_yes, n_unann = Counter(), {}, 0, 0, 0
        for _d, row in items:
            if row["outcome"] == "annotated":
                labels[str(row["teacher_label"])] += 1
                if row["agrees"] is not None:
                    n_ok += 1
                    n_yes += int(bool(row["agrees"]))
                    pc = per_class.setdefault(str(row["prompted_class"]), [0, 0])
                    pc[0] += 1
                    pc[1] += int(bool(row["agrees"]))
            elif row["outcome"] == "unannotatable":
                n_unann += 1
        fidelity = {
            "agreement_rate": round(n_yes / n_ok, 4) if n_ok else None,
            "n_with_prompted_class": n_ok,
            "unannotatable_rate": round(n_unann / len(items), 4) if items else None,
            "per_class": {c: {"n": v[0], "agreement": round(v[1] / v[0], 4)}
                          for c, v in sorted(per_class.items())}}
        return ({"fidelity": fidelity, "teacher_label_counts": dict(sorted(labels.items()))}, {})

    # -- the student -----------------------------------------------------------------------------
    def assemble_pool(self, run, it: int) -> dict:
        return imagefolder.assemble(run, it)

    def count_train(self, in_dir: Path) -> int:
        return imagefolder.count_train(in_dir)

    def trainer_data(self, run, it: int) -> Path:
        return run.train_in_dir(it) / "imagefolder"

    def eval_summary(self, split: str, r: dict) -> dict:
        short = "val" if split == "val" else "heldout"
        return {"BAL": r.get(f"{short}_BAL"), "ACC": r.get(f"{short}_ACC"),
                "worst_class_recall": r.get("worst_class_recall"), "n_images": r.get("n_images")}
