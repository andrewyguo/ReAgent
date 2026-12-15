"""A run: its resolved config, where its data is, and the folder tree it writes.

    <run>/                          one run (= one class, one real-data budget, one seed, one arm)
      config.yaml                   the resolved config (reagent/config.py)
      runs/iter_<N>/                one folder per iteration, laid out exactly as in the paper's runs:
        generate_stage/
          inputs/                   feedback_in.md, style_in.md: what this iteration was told
          intermediate/             one numbered folder per task (GEN_TASKS), plus a legend
            1_prompts/              every scene-writer call byte for byte, scenes.yaml, prompts.yaml
            2_expand/               generation_plan.csv: one row per image, before anything runs
            3_candidates/<cand>/    one folder per generated image
          outputs/                  the training set and the generation reports
        training_stage/{inputs,outputs}
        diagnosis_stage/{inputs,outputs}
      llm_usage.jsonl               every Qwen call's token usage
      agent_log.jsonl               the journal: every agent call (task, tool calls, reply) and
                                    every iteration's outcome
      diagnosis_memory.yaml         the diagnosis agent's memory, one entry per iteration
      pool_state.json               the pool verdicts
      RUN.md                        one row per iteration

The data of a class lives under `<data root>/<data.dir>/` (data/README.md): `splits/fold_<NNNN>.json`
lists the real set R for a budget of NNNN positives. Detection's labels of R are in
`splits/fold_<NNNN>_gt.json`; segmentation's are the masks in `labels/val/`.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import yaml

from . import config as C
from .backends import usage_log
from .tasks import get_task

DEFAULT_DATA_ROOT = C.REPO / "data"
DEFAULT_CACHE = C.REPO / "cache"


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Run:
    STAGES = ("generate_stage", "training_stage", "diagnosis_stage")
    STAGE_IO = {"generate_stage": ("inputs", "intermediate", "outputs"),
                "training_stage": ("inputs", "outputs"),
                "diagnosis_stage": ("inputs", "outputs")}
    # generate_stage's tasks: {number: (NAME, intermediate folder, what it does)}
    GEN_TASKS = {
        1: ("PROMPTS", "1_prompts",
            "author the weighted prompt set on the local LLM server"),
        2: ("EXPAND", "2_expand",
            "expand the prompt weights into one planned row per image"),
        3: ("GENERATE", "3_candidates",
            "FLUX -> {annotator} -> measure, one folder per candidate"),
        4: ("COLLECT", None,
            "[augment the pixels, if augmentation.mode is on] then link the training set, draw "
            "viz, write the reports -> ../outputs/"),
    }

    def __init__(self, cfg: dict, out: Path, data_root: Path | None = None):
        self.cfg = cfg
        # Absolute: the trainer and the scorer run from inside the run directory, and ultralytics
        # reads relative paths in data.yaml against the yaml's own folder.
        self.out = Path(os.path.abspath(out))
        self.data_root = Path(os.path.abspath(data_root or os.environ.get("REAGENT_DATA")
                                              or DEFAULT_DATA_ROOT))
        run = cfg["run"]
        self.seed_key = run["seed_key"]
        self.real_n = int(run["real_n"])
        self.cls = cfg["class"]["name"]
        self.display = cfg["class"]["display"]
        self.task = get_task(cfg["class"]["task"])
        self.llm_url = cfg["servers"]["llm_url"]
        self.llm_model = cfg["servers"]["llm_model"]
        self.cache_root = Path(os.path.abspath(os.environ.get("REAGENT_CACHE") or DEFAULT_CACHE))
        self.current_iter = 0          # the iteration the loop is in (the agents' tools read it)
        self.configure_properties()

    def configure_properties(self) -> None:
        """Select this class's property vocabulary and VLM instrument for the process (every
        property module reads them at call time)."""
        from .properties import axes, vlm
        axes.configure(self.cfg["class"]["task"], self.cls, self.cfg["properties"]["exclude"])
        vlm.configure_instrument(self.display, self.task.vlm_framing)

    @classmethod
    def create(cls, cfg: dict, out: Path, data_root: Path | None = None) -> "Run":
        """Open the run directory for `cfg`: write config.yaml (or check it describes this run; an
        extended run continues with its extended settings) and start the Qwen usage log there."""
        run = cls(cfg, out, data_root)
        run.out.mkdir(parents=True, exist_ok=True)
        effective = C.open_resolved(cfg, run.out)
        if effective is not cfg:
            run = cls(effective, out, data_root)
        usage_log.configure(run.out / "llm_usage.jsonl")
        return run

    @classmethod
    def extend(cls, cfg: dict, out: Path, data_root: Path | None = None,
               command: list | None = None) -> "Run":
        """Continue the run in `out` with the settings `cfg` from its next iteration (run.py
        --extend). Every iteration started so far must be complete: an extension changes what
        later iterations do, never one half done."""
        out = Path(out)
        runs = out / "runs"
        started = sorted(int(p.name[5:]) for p in runs.glob("iter_*")
                         if p.is_dir() and p.name[5:].isdigit()) if runs.is_dir() else []
        if not started:
            raise C.ConfigError(f"--extend: {out} has no complete iteration to continue from; "
                                f"start the run with the settings you want instead")
        half = [i for i in started if not (runs / f"iter_{i}" / "summary.yaml").exists()]
        if half:
            raise C.ConfigError(f"--extend: iteration {half[0]} of {out} is half done. Finish it "
                                f"first (re-run the run's command without --extend), then extend.")
        if started != list(range(1, started[-1] + 1)):
            raise C.ConfigError(f"--extend: {out} has iterations {started}, not 1..{started[-1]}")
        from_iter = started[-1] + 1
        run = cls(cfg, out, data_root)          # validates before anything is written
        effective = C.extend_resolved(cfg, out, from_iter, command)
        usage_log.configure(run.out / "llm_usage.jsonl")
        print(f"run {out} extended from iteration {from_iter} "
              f"(config_history.yaml: {len(C.load_history(out))} extension(s))")
        return cls(effective, out, data_root) if effective is not cfg else run

    def config_stamp(self) -> dict:
        """What the iteration ran under, for its summary.yaml: the settings' fingerprint and how
        many extensions the run had by then."""
        return {"sha256": C.config_sha(self.cfg), "extensions": len(C.load_history(self.out))}

    @property
    def classes(self) -> list[str]:
        """The task's classes: a multi-class task's dataset (its classes.json, in the order the
        teacher and the student score them), else the run's one class."""
        if self.task.multi_class:
            return json.loads((self.class_data_dir() / "classes.json").read_text())
        return [self.cls]

    # ---- settings, in the paper's terms -------------------------------------------------------
    @property
    def n_images(self) -> int:
        return int(self.cfg["budget"]["images_per_iter"])

    @property
    def feedback_image(self) -> bool:
        return bool(self.cfg["feedback"]["image"])

    @property
    def factorized_prompts(self) -> bool:
        return bool(self.cfg["prompts"]["factorized"])

    @property
    def diagnosis_enabled(self) -> bool:
        """False is the No FB baseline: the diagnosis stage measures (eval.json) but no agent runs."""
        return bool(self.cfg["diagnosis"]["enabled"])

    @property
    def feedback_model(self) -> bool:
        """ModelFeedback: the diagnosis agent sees the model's own accuracy."""
        return bool(self.cfg["feedback"]["model"])

    @property
    def feedback_distribution(self) -> bool:
        """DistributionFeedback: the diagnosis agent sees generated-vs-real composition."""
        return bool(self.cfg["feedback"]["distribution"])

    @property
    def feedback_realization(self) -> bool:
        """RealizationFeedback, as the task defines it (the adapter's `realization`)."""
        return bool(self.cfg["feedback"]["realization"])

    @property
    def required_read(self) -> bool:
        """The diagnosis agent must read the text it steered before it submits: detection's and
        segmentation's RealizationFeedback; always, for classification."""
        return self.task.realization != "check" or self.feedback_realization

    @property
    def delivery_audit(self) -> bool:
        """The agents are shown what they asked for last iteration: classification's
        RealizationFeedback; always, for detection and segmentation."""
        return self.task.realization != "delivery_audit" or self.feedback_realization

    # ---- data ---------------------------------------------------------------------------------
    def class_data_dir(self) -> Path:
        return self.data_root / self.cfg["data"]["dir"]

    def val_selection_path(self) -> Path:
        return self.class_data_dir() / "splits" / f"fold_{self.real_n:04d}.json"

    def val_gt_path(self) -> Path:
        """Detection: the fold's val split with its boxes (COCO format)."""
        return self.class_data_dir() / "splits" / f"fold_{self.real_n:04d}_gt.json"

    def val_image_dir(self) -> Path:
        return self.class_data_dir() / "images" / "val"

    def val_mask_dir(self) -> Path:
        """Segmentation: the val masks (SAM3's, all-zero for negatives)."""
        return self.class_data_dir() / "labels" / "val"

    def heldout_selection_path(self) -> Path:
        return self.class_data_dir() / "splits" / "heldout.json"

    def heldout_gt_path(self) -> Path:
        """Detection: the held-out set with its boxes (COCO format)."""
        return self.class_data_dir() / "splits" / "heldout_gt.json"

    def heldout_image_dir(self) -> Path:
        return self.class_data_dir() / "images" / "heldout"

    def heldout_mask_dir(self) -> Path:
        """Segmentation: the held-out masks."""
        return self.class_data_dir() / "labels" / "heldout"

    # ---- the analysis of R (scripts/analyze.py builds it; runs only read it) --------------------
    def analysis_dir(self) -> Path:
        return self.class_data_dir() / "analysis" / f"fold_{self.real_n:04d}"

    def val_reference_path(self) -> Path:
        return self.analysis_dir() / "val_reference.json"

    def style_reference_path(self) -> Path:
        s = self.cfg["styles"]
        return self.analysis_dir() / "style_reference" / f"{s.get('split', 'val')}_{s['reference_model']}.yaml"

    def blockiness_val_path(self) -> Path:
        return self.analysis_dir() / "blockiness" / "val.json"

    # ---- caches and scratch ---------------------------------------------------------------------
    def vlm_cache_dir(self) -> Path:
        """The VLM answer cache, shared by all runs (keyed by instrument, prompt and image hashes)."""
        return self.cache_root / "vlm"

    def scratch_dir(self) -> Path:
        return self.out / "_scratch"

    def crops_dir(self, it: int) -> Path:
        """The VLM's padded box crops (inputs to the instrument, not evidence)."""
        return self.scratch_dir() / f"iter_{it}" / "crops"

    def val_reference_link_path(self) -> Path:
        return self.out / "val_reference.link.json"

    # ---- the iteration tree -------------------------------------------------------------------
    def runs_dir(self) -> Path:
        return self.out / "runs"

    def run_dir(self, it: int) -> Path:
        return self.runs_dir() / f"iter_{it}"

    def stage_dir(self, it: int, stage: str, io: str | None = None) -> Path:
        if stage not in self.STAGES:
            raise KeyError(f"unknown stage {stage!r} (known: {self.STAGES})")
        if io is not None and io not in self.STAGE_IO[stage]:
            raise KeyError(f"{stage} has no {io!r} folder (has: {self.STAGE_IO[stage]})")
        d = self.run_dir(it) / stage
        return d / io if io else d

    def ensure_stage_dirs(self, it: int) -> None:
        """Create every stage and task folder at the top of an iteration (an empty folder shows a
        step was reached and produced nothing), and write the task legend."""
        for s in self.STAGES:
            for io in self.STAGE_IO[s]:
                self.stage_dir(it, s, io).mkdir(parents=True, exist_ok=True)
        for n in sorted(self.GEN_TASKS):
            if self.GEN_TASKS[n][1]:
                self.gen_task_dir(it, n).mkdir(parents=True, exist_ok=True)
        (self.gen_mid_dir(it) / "README.md").write_text(
            "# generate_stage/intermediate/ — one folder per TASK\n\n"
            "A **stage** is one of the three steps of an iteration; a **task** is a step within a\n"
            "stage, and only the generate stage has them. Each task that produces working files\n"
            "owns the numbered folder below, so a file's provenance is the folder it is in.\n\n"
            "These are the stage's internals. `../inputs/` is what came from outside the stage;\n"
            "`../outputs/` is what the training and diagnosis stages read.\n\n"
            + "".join(f"- **{n}. {name}** — {desc.format(annotator=self.task.annotator_name)}\n"
                      + (f"    → `{folder}/`\n" if folder else "")
                      for n, (name, folder, desc) in sorted(self.GEN_TASKS.items()))
            + "\nTask 4 writes no intermediates: what it produces IS `../outputs/`.\n")

    def gen_in_dir(self, it: int) -> Path:
        return self.stage_dir(it, "generate_stage", "inputs")

    def gen_mid_dir(self, it: int) -> Path:
        return self.stage_dir(it, "generate_stage", "intermediate")

    def gen_task_dir(self, it: int, task: int) -> Path:
        name, folder, _ = self.GEN_TASKS[task]
        if folder is None:
            raise KeyError(f"task {task} ({name}) has no intermediate folder; use gen_out_dir()")
        return self.gen_mid_dir(it) / folder

    def gen_out_dir(self, it: int) -> Path:
        return self.stage_dir(it, "generate_stage", "outputs")

    def feedback_in_path(self, it: int) -> Path:
        return self.gen_in_dir(it) / "feedback_in.md"

    def style_in_path(self, it: int) -> Path:
        return self.gen_in_dir(it) / "style_in.md"

    def prompt_set_path(self, it: int) -> Path:
        """One entry per (scene, capture style) pair: the texts FLUX is sent."""
        return self.gen_task_dir(it, 1) / "prompts.yaml"

    def scenes_path(self, it: int) -> Path:
        """The authored scenes, before style mixing (what the diagnosis agent must read)."""
        return self.gen_task_dir(it, 1) / "scenes.yaml"

    def style_set_path(self, it: int) -> Path:
        """This iteration's generated capture styles."""
        return self.gen_task_dir(it, 1) / "styles.yaml"

    def generation_plan_path(self, it: int) -> Path:
        return self.gen_task_dir(it, 2) / "generation_plan.csv"

    def cand_dir(self, it: int) -> Path:
        return self.gen_task_dir(it, 3)

    def candidate_dir(self, it: int, cand_id: str) -> Path:
        return self.cand_dir(it) / cand_id

    def manifest_path(self, it: int) -> Path:
        return self.gen_out_dir(it) / "manifest.csv"

    def batch_metrics_path(self, it: int) -> Path:
        return self.gen_out_dir(it) / "batch_metrics.json"

    def aug_applied_path(self, it: int) -> Path:
        return self.gen_out_dir(it) / "augmentation.json"

    def synth_dir(self, it: int) -> Path:
        return self.gen_out_dir(it) / "synth"

    def synth_img_dir(self, it: int) -> Path:
        """The training set: relative symlinks to the candidates' images."""
        return self.synth_dir(it) / "images"

    def synth_lbl_dir(self, it: int) -> Path:
        return self.synth_dir(it) / "labels"

    def synth_viz_dir(self, it: int) -> Path:
        return self.synth_dir(it) / "viz"

    def train_in_dir(self, it: int) -> Path:
        return self.stage_dir(it, "training_stage", "inputs")

    def train_out_dir(self, it: int) -> Path:
        return self.stage_dir(it, "training_stage", "outputs")

    def weights_path(self, it: int) -> Path:
        return self.train_out_dir(it) / "weights" / "best.pt"

    def pool_metrics_path(self, it: int) -> Path:
        return self.train_in_dir(it) / "pool_metrics.json"

    def train_summary_path(self, it: int) -> Path:
        return self.train_out_dir(it) / "train_summary.json"

    # ---- the accumulated pool -------------------------------------------------------------------
    def pool_state_path(self) -> Path:
        """The pool verdicts: accepted and provisional iterations, the bar, the history."""
        return self.out / "pool_state.json"

    def load_pool_state(self) -> dict:
        p = self.pool_state_path()
        if p.exists():
            return json.load(open(p))
        return {"experiment": f"exp_{self.cls}_fold{self.real_n:04d}", "accepted_iters": [],
                "provisional_iters": [], f"accepted_val_{self.task.text.METRIC_KEY}": None,
                "accepted_at_iter": None,
                "bar_set_at_iter": None, "accepted_n_images": 0, "history": []}

    def save_pool_state(self, s: dict) -> None:
        json.dump(s, open(self.pool_state_path(), "w"), indent=2)

    def pool_iters(self, it: int) -> list:
        """The iterations whose images make up iteration `it`'s training set."""
        s = self.load_pool_state()
        return sorted(set(s["accepted_iters"]) | set(s.get("provisional_iters") or []) | {it})

    def diag_in_dir(self, it: int) -> Path:
        return self.stage_dir(it, "diagnosis_stage", "inputs")

    def diag_out_dir(self, it: int) -> Path:
        return self.stage_dir(it, "diagnosis_stage", "outputs")

    def eval_path(self, it: int) -> Path:
        """ModelFeedback's measurement: recall per (axis, bin) on the real val split."""
        return self.diag_in_dir(it) / "eval.json"

    def eval_detail_path(self, it: int) -> Path:
        """Per-box hit/miss and per-image counts of the same pass (the style and image agents
        join against it)."""
        return self.diag_in_dir(it) / "eval_detail.json"

    def image_eval_path(self, it: int) -> Path:
        """ImageFeedback's evidence: the worst real images and their dossiers."""
        return self.diag_in_dir(it) / "image_eval.json"

    def image_look_dir(self, it: int) -> Path:
        """Copies of the worst real images and crops of their largest missed box."""
        return self.diag_in_dir(it) / "worst_images"

    def diagnosis_path(self, it: int) -> Path:
        """The diagnosis agent's submission. Its `feedback` steers the next iteration; the file is
        also the diagnosis stage's resume marker."""
        return self.diag_out_dir(it) / "diagnosis.json"

    def feedback_out_path(self, it: int) -> Path:
        """The same feedback as prose, for a reader and for later iterations' read_artifact."""
        return self.diag_out_dir(it) / "feedback.md"

    def synthesis_path(self, it: int) -> Path:
        """Never written by the release (the sectioned format that wrote it is dropped); kept
        because read_artifact's catalogue, which the agents are shown, names it."""
        return self.diag_out_dir(it) / "synthesis.json"

    def diagnosis_memory_path(self) -> Path:
        """Append-only across iterations, and never reverted when the pool backtracks."""
        return self.out / "diagnosis_memory.yaml"

    def style_eval_path(self, it: int) -> Path:
        """Recall per capture-style cell, the weakest cells and their real examples."""
        return self.diag_in_dir(it) / "style_eval.json"

    def style_diagnosis_path(self, it: int) -> Path:
        """The style agent's analysis and priorities, which drive the next style writer."""
        return self.diag_out_dir(it) / "style_diagnosis.json"

    def image_diagnosis_path(self, it: int) -> Path:
        """The image agent's scene and style feedback (ImageFeedback)."""
        return self.diag_out_dir(it) / "image_diagnosis.json"

    # ---- iteration level --------------------------------------------------------------------
    def summary_path(self, it: int) -> Path:
        """The iteration's rollup; also the marker that the iteration is complete."""
        return self.run_dir(it) / "summary.yaml"

    def timings_path(self, it: int) -> Path:
        return self.run_dir(it) / "timings.yaml"

    # ---- the journal ----------------------------------------------------------------------------
    def journal_path(self) -> Path:
        return self.out / "agent_log.jsonl"

    def append_journal(self, record: dict) -> None:
        p = self.journal_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def journal_has(self, record_type: str, it: int) -> bool:
        p = self.journal_path()
        if not p.exists():
            return False
        with open(p) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("type") == record_type and rec.get("iter") == it:
                    return True
        return False

    # ---- helpers ------------------------------------------------------------------------------
    @staticmethod
    def read_json(path, default=None):
        """The parsed file, or `default` if it is missing or unreadable."""
        try:
            return json.loads(Path(path).read_text())
        except Exception:  # noqa: BLE001
            return default

    @staticmethod
    def read_yaml(path, default=None):
        """The parsed file (None if empty), or `default` if it is missing or unreadable."""
        try:
            return yaml.safe_load(Path(path).read_text())
        except Exception:  # noqa: BLE001
            return default
