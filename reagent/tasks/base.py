"""The task adapter: everything that differs between detection, segmentation and classification.

The core (prompt construction, generation, the pool, training, feedback and diagnosis) calls these
hooks and nothing else task-specific. Each task is a package under reagent/tasks/:

    detection/      Objects365 classes: GroundingDINO boxes, YOLO26n, COCO AP
    segmentation/   ADE20K classes: SAM3 masks, YOLO26n-sem, pooled foreground IoU
    classification/ Oxford-IIIT Pet breeds (one run covers the dataset): a DINOv3 teacher,
                    YOLO26n-cls, balanced accuracy

What a task decides:
  the real set R      which val images there are and which contain the class (`val_items`), and
                      the sizes generated images are drawn from (`resolution_pool`)
  the annotator       how a generated image gets its label, and when it gets none
  the property unit   per box (detection) or per image (segmentation): the measured record of one
                      candidate (`measure`), and how the VLM instrument frames its question
                      (`vlm_framing`, properties/vlm.py)
  the label           the file the trainer reads, its overlay and the round-trip check
  the reports         the manifest's task columns and the batch report's annotation counts
  the student         the trainer's data.yaml, its model initialization and the metric

The diagnosis side is two modules of each task package, `evidence` and `text` (below).
"""
from __future__ import annotations

from pathlib import Path


class TaskAdapter:
    name = ""                     # configs/tasks/<name>.yaml
    annotator_name = ""           # named in the generate stage's legend (intermediate/README.md)
    label_name = ""               # the label file in a candidate's folder
    label_suffix = ""             # the label's suffix in synth/labels/
    vlm_framing = ""              # "box": one call per box (scene + crop); "image": one per image
    manifest_fields: list = []    # manifest.csv's columns, in order
    multi_class = False           # one run covers several classes (per-class allocation, slots)
    counts_generated = False      # `images_per_iter` counts generated candidates, not labelled ones
    measures_rejected = False     # also measure the candidates the annotator gives no label
    results_column = "mAP50-95"   # the trainer's results.csv column its best epoch is chosen on
    # What RealizationFeedback (feedback.realization) is for the task, in the paper's harnesses:
    #   "check"           the diagnosis agent must read the scenes it steered before it submits,
    #                     and its standing prompt asks it to tell omission from non-realization
    #                     (detection, segmentation)
    #   "delivery_audit"  the agents are shown what they asked for last iteration (classification;
    #                     the required read stays without it)
    realization = "check"
    artifact_catalogue = "scenes"   # read_artifact's catalogue (feedback/tools/artifacts.py)
    # The diagnosis side, as two modules of the task package (reagent/tasks/<task>/):
    #   evidence  strata_eval (eval.json, eval_detail.json), load_detail, load_style_join,
    #             style_strata, weakest_cells, stage_worst_images (image_eval.json)
    #   text      the task's wording in the agents' tasks and the run's reports (its metric, its
    #             unit), verbatim from the paper's harness for that task
    # and the standing prompts in reagent/assets/diagnosis/<task>/.
    evidence = None
    text = None

    # -- the real set R --------------------------------------------------------------------------
    def val_items(self, run) -> list[tuple[str, bool]]:
        """(file name, contains the class) of every image of the fold's val split, in the split
        file's order."""
        raise NotImplementedError

    def resolution_pool(self, run) -> list[tuple[int, int]]:
        """The (width, height) pairs generated images draw their size from: real val sizes,
        snapped to what FLUX.2 klein generates."""
        raise NotImplementedError

    # -- the annotator ---------------------------------------------------------------------------
    def make_annotator(self, in_process: bool = False, run=None):
        """The annotator, unloaded (`ensure_loaded()` / `annotate()` / `unload()`). `run` for an
        annotator that depends on the fold (classification's probe)."""
        raise NotImplementedError

    def annotator_settings(self, run) -> dict:
        """The run's annotator settings as recorded in generate_stage/inputs/."""
        raise NotImplementedError

    def annotator_record_name(self) -> str:
        raise NotImplementedError

    def annotator_record_header(self) -> str:
        raise NotImplementedError

    def annotate(self, annotator, image_path, run, row=None) -> dict:
        """The annotator's result for one generated image (`row`: its plan row, which carries the
        prompted class of a multi-class task)."""
        raise NotImplementedError

    def annotation_record(self, ann: dict) -> dict:
        """What record.yaml keeps of an annotation (under `annotation`)."""
        raise NotImplementedError

    def accepted(self, ann: dict) -> bool:
        """Whether the image has a label (and so becomes training data)."""
        raise NotImplementedError

    # -- properties and labels -------------------------------------------------------------------
    def measure(self, run, engine, it: int, cand_id: str, image_path, ann: dict) -> tuple[dict, int]:
        """(the candidate's `analysis` block, the number of VLM calls) for an accepted image (None
        calls: the task has no VLM instrument, and the record names none)."""
        raise NotImplementedError

    def write_label(self, cdir: Path, image_path: Path, ann: dict, analysis: dict) -> None:
        """The label file the trainer reads, in the candidate's folder."""
        raise NotImplementedError

    def link_training_set(self, run, it: int, annotated: list) -> list:
        """COLLECT's training set: [(record, linked image)]. By default the image and its label
        file, side by side: synth/images/<cand>.jpg and synth/labels/<cand><suffix>."""
        from ..generation.collect import link
        from ..generation.records import RAW_NAME
        for d in (run.synth_img_dir(it), run.synth_lbl_dir(it), run.synth_viz_dir(it)):
            d.mkdir(parents=True, exist_ok=True)
        linked = []
        for r in annotated:
            src = r.image_path("aug") or (r.dir / RAW_NAME)
            img = link(src, run.synth_img_dir(it) / f"{r.cand_id}.jpg")
            link(r.dir / self.label_name, run.synth_lbl_dir(it) / f"{r.cand_id}{self.label_suffix}")
            linked.append((r, img))
        return linked

    def label_report(self, run, it: int, records: dict, linked: list, viz_on: bool,
                     quality: int) -> dict:
        """batch_metrics.json's VLM call count and label round trip (check_labels)."""
        return {"vlm_calls": sum(r.data.get("vlm_calls", 0) for r in records.values()),
                "label_roundtrip": (self.check_labels(run, it, [r for r, _img in linked], quality)
                                    if viz_on else {"skipped": "viz.enabled is false"})}

    def check_labels(self, run, it: int, records: list, quality: int) -> dict:
        """Draw every linked training label back from its file (synth/viz/) and check it against
        the record. Returns batch_metrics.json's `label_roundtrip`."""
        raise NotImplementedError

    # -- reports ---------------------------------------------------------------------------------
    def manifest_columns(self, d: dict) -> dict:
        """The task's columns of one candidate's manifest row."""
        raise NotImplementedError

    def prompt_tally(self) -> dict:
        """Extra per-prompt counters in prompt_stats.json."""
        return {}

    def count_prompt(self, st: dict, row: dict) -> None:
        """Count one manifest row into its prompt's extra counters."""
        return None

    def batch_counts(self, items: list) -> tuple[dict, dict]:
        """batch_metrics.json's annotation counts over [(record data, manifest row)]: the block
        after `outcomes` and the block after `unannotatable_reasons`."""
        raise NotImplementedError

    # -- the student -----------------------------------------------------------------------------
    def assemble_pool(self, run, it: int) -> dict:
        """This iteration's training set (training/pool.py: train.txt, realval.txt, data.yaml)."""
        from ..training.pool import assemble_training_set
        return assemble_training_set(run, it)

    def count_train(self, in_dir: Path) -> int:
        """Training images in an assembled training set without a train.txt."""
        raise NotImplementedError

    def trainer_data(self, run, it: int) -> Path:
        """What the trainer's --data names."""
        return run.train_in_dir(it) / "data.yaml"

    def data_yaml(self, run, in_dir: Path) -> str:
        """The trainer's data.yaml for this iteration's training set."""
        raise NotImplementedError

    def trainer_args(self, run, it: int) -> list:
        """Task-specific trainer arguments (reagent.training.yolo_train)."""
        return []

    def eval_summary(self, split: str, result: dict) -> dict:
        """The loop's view of one evaluation (validate.json / heldout.json): `AP` is the metric
        the pool verdict compares."""
        raise NotImplementedError
