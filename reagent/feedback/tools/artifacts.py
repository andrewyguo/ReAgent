"""read_artifact: the diagnosis agent's read path into its own run.

A whitelist of names, not a filesystem: each name resolves through a Run path, every call is
logged (diagnosis_stage/outputs/artifacts_read.md), and the arguments are in the agent's journal.
One read is required before submit_diagnosis accepts: the text the last feedback turned into. The
rest are optional.

Each task has the paper's catalogue for it (the adapter's `artifact_catalogue`), word for word: the
descriptions are part of the agent's task (AVAILABLE ARTIFACTS), and the names are in the tool's
description and in the Qwen backend's action schema.
    scenes    detection and segmentation: `scenes.yaml` required, unless RealizationFeedback is
              off. `synthesis.json` belongs to the dropped sectioned format and never exists, as in
              every paper run.
    prompts   classification: `prompts.yaml` required in every run (its RealizationFeedback is the
              delivery audit, reagent/feedback/sections.py).
The tool is built once per catalogue (`read_artifact_tool`).
"""
from __future__ import annotations

from dataclasses import dataclass

from claude_agent_sdk import tool

from .common import current, fail, now_utc, ok

GEN, TRAIN, RUN = "from_generate_stage", "from_training_stage", "from_run"

# name -> (Run method taking `it`, or a function (run, it); the stage that wrote it; description)
SCENES_ARTIFACTS = {
    "eval.json": ("eval_path", None,
                  "full stratified eval: recall/TP/FP per (axis, bin) with n, plus the per-image "
                  "detail the digest summarizes"),
    "scenes.yaml": ("scenes_path", GEN,
                    "THE SCENES THIS ITERATION WAS AUTHORED FROM — one entry per authored scene, "
                    "verbatim, before capture styles are mixed in, with its image weight. This is "
                    "what your last feedback actually turned into. REQUIRED (see below)."),
    "prompt_stats.json": (lambda run, it: run.gen_out_dir(it) / "prompt_stats.json", GEN,
                          "per-prompt generated / annotated / unannotatable with the prompt text "
                          "(the digest lists only the worst 10)"),
    "batch_metrics.json": ("batch_metrics_path", GEN,
                           "this iteration's batch: full composition on every REPORTED axis (12 "
                           "unless metrics.exclude_axes drops some), generation "
                           "report, unannotatable reasons, batch_vs_val"),
    "feedback_in.md": ("feedback_in_path", GEN,
                       "the feedback text that was spliced into this iteration's prompt authoring"),
    "styles.yaml": ("style_set_path", GEN,
                    "the weighted CAPTURE-STYLE phrases mixed into this iteration's images — what "
                    "styles this iteration is actually generating (not per-scene assignment; that "
                    "is deliberately absent from scenes.yaml too, so scene diagnosis is not reading "
                    "camera language). Only exists when enable_agentic_image_styles is on or the "
                    "hand-maintained style_examples.yaml is being used."),
    "augmentation.json": ("aug_applied_path", GEN,
                          "what pixel augmentations (motion_blur, jpeg) were ACTUALLY applied this "
                          "iteration: params, source (agent plan vs config fixed triples), realised "
                          "per-augmentation counts, and the resulting proxy-axis distribution beside "
                          "val's. Only exists when augmentation.mode is 'fixed' or 'agent'."),
    "pool_metrics.json": ("pool_metrics_path", TRAIN,
                          "the whole standing training pool's composition, the same axes as "
                          "batch_metrics.json"),
    "train_summary.json": ("train_summary_path", TRAIN,
                           "what training actually did: epochs run, patience, early stop, val/"
                           "heldout AP"),
    "feedback_out.md": ("feedback_out_path", RUN,
                        "the feedback an iteration's diagnosis produced (exists only for "
                        "iterations already diagnosed — pass an EARLIER iter). Under "
                        "feedback_format=sectioned this is the DIAGNOSIS AGENT'S PART only; for "
                        "the assembled string the prompt author actually read, open the NEXT "
                        "iteration's feedback_in.md"),
    "synthesis.json": ("synthesis_path", RUN,
                       "the conclusion + prose weighting a past iteration's synthesis agent wrote "
                       "over its feedback sections (feedback_format=sectioned only; absent "
                       "otherwise)"),
    "diagnosis_memory.yaml": (lambda run, it: run.diagnosis_memory_path(), RUN,
                              "append-only memory across ALL iterations (run-level; `iter` is "
                              "ignored)"),
    "pool_state.json": (lambda run, it: run.pool_state_path(), RUN,
                        "the accept/reject decision log for every iteration (run-level; `iter` is "
                        "ignored)"),
}

PROMPTS_ARTIFACTS = {
    "eval.json": ("eval_path", None,
                  "full stratified eval: recall/TP/FP per (axis, bin) with n, plus the per-image "
                  "detail the digest summarizes"),
    "prompts.yaml": ("prompt_set_path", GEN,
                     "THE PROMPTS THIS ITERATION GENERATED FROM — every (scene, capture style) "
                     "entry, verbatim, with its image weight. This is what your last feedback "
                     "actually turned into"),
    "prompt_stats.json": (lambda run, it: run.gen_out_dir(it) / "prompt_stats.json", GEN,
                          "per-prompt generated / annotated / unannotatable with the prompt text "
                          "(the digest lists only the worst 10)"),
    "batch_metrics.json": ("batch_metrics_path", GEN,
                           "this iteration's batch: full composition on every REPORTED axis (12 "
                           "unless metrics.exclude_axes drops some), generation "
                           "report, unannotatable reasons, batch_vs_val"),
    "feedback_in.md": ("feedback_in_path", GEN,
                       "the feedback text that was spliced into this iteration's prompt authoring"),
    "pool_metrics.json": ("pool_metrics_path", TRAIN,
                          "the whole standing training pool's composition, the same axes as "
                          "batch_metrics.json"),
    "train_summary.json": ("train_summary_path", TRAIN,
                           "what training actually did: epochs run, patience, early stop, val/"
                           "heldout AP"),
    "feedback_out.md": ("feedback_out_path", RUN,
                        "the feedback an iteration's diagnosis produced (exists only for "
                        "iterations already diagnosed — pass an EARLIER iter)"),
    "diagnosis_memory.yaml": (lambda run, it: run.diagnosis_memory_path(), RUN,
                              "append-only memory across ALL iterations (run-level; `iter` is "
                              "ignored)"),
    "pool_state.json": (lambda run, it: run.pool_state_path(), RUN,
                        "the accept/reject decision log for every iteration (run-level; `iter` is "
                        "ignored)"),
}


@dataclass(frozen=True)
class Catalogue:
    name: str
    artifacts: dict           # name -> (resolver, group, description)
    required_read: str
    description: str          # the tool's description, as the agent sees it
    range_check_first: bool   # the order of the paper's checks: iter range, then withheld names


_TAIL = ("The rest are optional: use them when a specific claim needs checking. `iter` defaults to "
         "the current iteration; pass an earlier one to look back. Valid names: ")
SCENES = Catalogue(
    "scenes", SCENES_ARTIFACTS, "scenes.yaml",
    "Read one of this run's artifacts in full, for detail the task message only summarizes. "
    "`scenes.yaml` for the current iteration is REQUIRED — submit_diagnosis is rejected "
    "until you have read it (unless this run has enable_realization_feedback: false, in which "
    "case there is no such requirement). " + _TAIL + ", ".join(SCENES_ARTIFACTS),
    range_check_first=True)
PROMPTS = Catalogue(
    "prompts", PROMPTS_ARTIFACTS, "prompts.yaml",
    "Read one of this run's artifacts in full, for detail the task message only summarizes. "
    "`prompts.yaml` for the current iteration is REQUIRED — submit_diagnosis is rejected "
    "until you have read it. " + _TAIL + ", ".join(PROMPTS_ARTIFACTS),
    range_check_first=False)
CATALOGUES = {c.name: c for c in (SCENES, PROMPTS)}


def catalogue(run) -> Catalogue:
    """The run's catalogue (its task's)."""
    return CATALOGUES[run.task.artifact_catalogue]


# Withheld without ModelFeedback: they carry the model's own accuracy.
PERFORMANCE_ARTIFACTS = {"eval.json", "train_summary.json", "pool_state.json"}
# Withheld without DistributionFeedback: they carry the generated-vs-val composition.
DISTRIBUTION_ARTIFACTS = {"pool_metrics.json", "batch_metrics.json"}
MAX_CHARS = 60_000


def resolve(run, name: str, it: int):
    spec = catalogue(run).artifacts[name][0]
    return spec(run, it) if callable(spec) else getattr(run, spec)(it)


def available(run, it: int) -> list[tuple[str, int, str]]:
    """(name, size in bytes, description) of everything that exists for iteration `it` and this
    run's feedback lets the agent see."""
    out = []
    hide_perf = not run.feedback_model
    hide_dist = not run.feedback_distribution
    for name, (_, _group, desc) in catalogue(run).artifacts.items():
        if hide_perf and name in PERFORMANCE_ARTIFACTS:
            continue
        if hide_dist and name in DISTRIBUTION_ARTIFACTS:
            continue
        try:
            p = resolve(run, name, it)
        except Exception:  # noqa: BLE001
            continue
        if p and p.exists():
            out.append((name, p.stat().st_size, desc))
    return out


def resolve_exists(run, name: str, it: int) -> bool:
    try:
        p = resolve(run, name, it)
        return bool(p and p.exists())
    except Exception:  # noqa: BLE001
        return False


# The read log lives on the Run: a retried agent call in the same iteration keeps its reads.
def record_read(run, name: str, it: int, **fields) -> None:
    if getattr(run, "_artifact_reads", None) is None:
        run._artifact_reads, run._artifact_read_log = set(), []
    run._artifact_reads.add((name, it))
    run._artifact_read_log.append({"name": name, "iter": it, **fields})


def was_read(run, name: str, it: int) -> bool:
    return (name, it) in getattr(run, "_artifact_reads", set())


def reads(run) -> list[dict]:
    """Every read since the last reset, in call order."""
    return list(getattr(run, "_artifact_read_log", []))


def reset_reads(run) -> None:
    """Clear the log at the top of a diagnosis stage."""
    run._artifact_reads, run._artifact_read_log = set(), []


async def _read(cat: Catalogue, args: dict) -> dict:
    run = current()
    name = (args.get("name") or "").strip()
    if name not in cat.artifacts:
        return fail(f"unknown artifact {name!r}. Valid names: {', '.join(cat.artifacts)}")
    it = args.get("iter") or run.current_iter
    try:
        it = int(it)
    except (TypeError, ValueError):
        return fail(f"iter must be an integer, got {args.get('iter')!r}")
    out_of_range = not 1 <= it <= run.current_iter
    if out_of_range and cat.range_check_first:
        return _out_of_range(run)
    if name in PERFORMANCE_ARTIFACTS and not run.feedback_model:
        return fail(f"{name} is withheld in this run (enable_model_performance_feedback: false) — "
                    f"only the image-distribution comparison is shown, not the model's own "
                    f"accuracy. Available for iter {it}: "
                    f"{', '.join(n for n, _, _ in available(run, it)) or '(nothing)'}")
    if name in DISTRIBUTION_ARTIFACTS and not run.feedback_distribution:
        return fail(f"{name} is withheld in this run (enable_distribution_feedback: false) — "
                    f"only the model's own accuracy is shown, not the generated-vs-val composition "
                    f"comparison. Available for iter {it}: "
                    f"{', '.join(n for n, _, _ in available(run, it)) or '(nothing)'}")
    if out_of_range:
        return _out_of_range(run)
    path = resolve(run, name, it)
    if not path.exists():
        return fail(f"{name} does not exist for iteration {it} ({path.name} not written). "
                    f"Available for iter {it}: "
                    f"{', '.join(n for n, _, _ in available(run, it)) or '(nothing)'}")
    text = path.read_text(errors="replace")
    truncated = len(text) > MAX_CHARS
    record_read(run, name, it, at=now_utc(), chars=len(text), truncated=truncated,
                path=str(path), group=cat.artifacts[name][1] or "diagnosis_stage")
    return ok({"name": name, "iter": it, "chars": len(text), "truncated": truncated,
               "content": (text[:MAX_CHARS] + f"\n\n...[TRUNCATED — {len(text) - MAX_CHARS} more "
                           f"chars not shown. This is a PARTIAL read; do not treat it as the "
                           f"whole file.]" if truncated else text)})


def _out_of_range(run) -> dict:
    return fail(f"iter must be between 1 and the current iteration ({run.current_iter}); "
                f"a later iteration has not happened yet")


def _make_tool(cat: Catalogue):
    @tool("read_artifact", cat.description, {"name": str, "iter": int})
    async def read_artifact(args):
        return await _read(cat, args)
    return read_artifact


READ_ARTIFACT = {name: _make_tool(cat) for name, cat in CATALOGUES.items()}


def read_artifact_tool(catalogue_name: str):
    """The read_artifact tool of one catalogue."""
    return READ_ARTIFACT[catalogue_name]
