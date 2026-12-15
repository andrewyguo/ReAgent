"""Task 4 (COLLECT): from the candidate records on disk, augment (if on), link the training set,
draw the label overlays, and write the generation reports into generate_stage/outputs/:

    synth/images/<cand>.jpg, synth/labels/<cand><label suffix>   relative symlinks: the training set
    synth/viz/<cand>.jpg      each label drawn back from its file, checked against the record
    manifest.csv              one row per candidate (the task adapter adds its own columns)
    prompt_stats.json         per prompt: generated, annotated, unannotatable
    batch_metrics.json        the batch's composition beside the real split's, and the counts
    augmentation.json         what was augmented (generation/augment.py)

A pure function of the records: re-running it rebuilds the same files.
"""
from __future__ import annotations

import csv
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from ..properties import composition as comp
from ..properties import reference
from . import records as recmod
from .augment import augment_pool
from .records import OUTCOME_ANNOTATED, OUTCOME_UNANNOTATABLE

_JSON_FIELDS = ("image_metrics", "boxes", "flags", "augmentation")


class ManifestWriter:
    """manifest.csv, written from scratch: the first `write()` truncates, the rest append. The
    columns are the task adapter's `manifest_fields`."""

    def __init__(self, path: Path, fields: list):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fields = list(fields)
        self._started = False

    def write(self, row: dict) -> None:
        with open(self.path, "a" if self._started else "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.fields, extrasaction="ignore")
            if not self._started:
                w.writeheader()
                self._started = True
            r = dict(row)
            for k in _JSON_FIELDS:
                if k in self.fields and not isinstance(r.get(k), str):
                    r[k] = json.dumps(r.get(k), default=str)
            w.writerow(r)


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def link(src: Path, dest: Path) -> Path:
    """A relative symlink dest -> src, replacing whatever is at dest."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink() or dest.exists():
        dest.unlink()
    dest.symlink_to(os.path.relpath(Path(src).absolute(), dest.parent.absolute()))
    return dest


def manifest_row(d: dict, task) -> dict:
    a = d.get("analysis") or {}
    aug = d.get("augmentation") or {}
    return {
        "cand_id": d["cand_id"], "iter": d["iter"],
        "prompt_id": d.get("prompt_id"), "scene_id": d.get("scene_id"), "style": d.get("style"),
        "seed": (d.get("generation") or {}).get("seed"),
        "width": (d.get("generation") or {}).get("width"),
        "height": (d.get("generation") or {}).get("height"),
        **task.manifest_columns(d),
        "outcome": d.get("outcome"),
        "outcome_reason": d.get("outcome_reason", ""),
        "vlm_calls": d.get("vlm_calls", 0),
        "flags": d.get("flags", []),
        "image_metrics": recmod.effective_image(a),
        "augmentation": aug.get("applied", {}),
        "blockiness": aug.get("blockiness_aug"),
        "prompt": d.get("prompt"),
    }


def collect(run, it: int, records: dict, prompt_set, val_ref: dict, gen_stats: dict,
            minutes: float) -> dict:
    """Task 4. Returns the batch metrics it wrote."""
    task = run.task
    vcfg = run.cfg.get("viz") or {}
    viz_on = bool(vcfg.get("enabled", True))
    annotated = [r for cid, r in sorted(records.items())
                 if r.data.get("outcome") == OUTCOME_ANNOTATED and r.data.get("analysis")]

    aug_summary = None
    if run.cfg["augment"]["mode"] != "off" and annotated:
        aug_summary = augment_pool(run, it, annotated)

    linked = task.link_training_set(run, it, annotated)
    label_report = task.label_report(run, it, records, linked, viz_on, int(vcfg.get("quality", 85)))

    manifest = ManifestWriter(run.manifest_path(it), task.manifest_fields)
    outcomes, reasons, prompt_stats, tallied = Counter(), Counter(), {}, []
    for cid in sorted(records):
        d = records[cid].data
        row = manifest_row(d, task)
        manifest.write(row)
        tallied.append((d, row))
        outcomes[row["outcome"] or "incomplete"] += 1
        if row["outcome"] != OUTCOME_ANNOTATED and row["outcome_reason"]:
            reasons[str(row["outcome_reason"])[:80]] += 1
        st = prompt_stats.setdefault(row["prompt_id"] or "?",
                                     {"generated": 0, "annotated": 0, "unannotatable": 0,
                                      **task.prompt_tally()})
        st["generated"] += 1
        st["annotated" if row["outcome"] == OUTCOME_ANNOTATED else "unannotatable"] += 1
        task.count_prompt(st, row)

    ents = {e["id"]: e for e in prompt_set.entries}
    by_prompt = {pid: {**st, "scene_id": (ents.get(pid) or {}).get("scene_id", pid),
                       "style": (ents.get(pid) or {}).get("style", ""),
                       "text": ((ents.get(pid) or {}).get("text") or "")[:200]}
                 for pid, st in sorted(prompt_stats.items())}
    (run.gen_out_dir(it) / "prompt_stats.json").write_text(json.dumps(by_prompt, indent=2))

    counts_head, counts_tail = task.batch_counts(tallied)
    batch = comp.compose_from_records(annotated)
    val_dist = (val_ref or {}).get("distributions") or {}
    try:
        val_num = reference.val_numeric_summary(val_ref or {})
    except Exception as e:  # noqa: BLE001
        print(f"[genloop] iter {it}: val medians unavailable ({e})", flush=True)
        val_num = {}
    n_plan_rows = sum(1 for _ in csv.DictReader(open(run.generation_plan_path(it)))) \
        if run.generation_plan_path(it).exists() else None
    metrics = {
        "iter": it, "written_at": _now(),
        "n_planned": gen_stats.get("n_planned"),
        "n_plan_rows": n_plan_rows,
        "n_generated": len(records),
        "n_annotated": len(annotated),
        "n_unannotatable": outcomes.get(OUTCOME_UNANNOTATABLE, 0),
        "annotation_rate": (round(len(annotated) / len(records), 4) if records else None),
        "train_images": len(annotated),
        "outcomes": dict(outcomes),
        **counts_head,
        "unannotatable_reasons": dict(reasons.most_common(12)),
        **counts_tail,
        **label_report,
        "n_prompts": len(prompt_set), "n_scenes": prompt_set.n_scenes,
        "batch": batch,
        "val_distribution": val_dist,
        "val_numeric_summary": val_num,
        "batch_vs_val": comp.side_by_side(batch["distribution"], val_dist, min_delta=0.03),
        "batch_vs_val_medians": comp.summary_side_by_side(batch.get("numeric_summary"), val_num),
        **({"augmentation": aug_summary} if aug_summary else {}),
        "last_invocation": {
            "minutes": round(minutes, 1),
            "generation_failures": gen_stats.get("generation_failures", 0),
            "plan_rows_walked": gen_stats.get("rows_consumed"),
            "overflow_rows_used": len(gen_stats.get("overflow_rows") or []),
        },
    }
    run.batch_metrics_path(it).write_text(json.dumps(metrics, indent=2, default=str))
    return metrics
