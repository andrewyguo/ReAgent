"""The diagnosis agent's task: this iteration's measurements, as ordered (heading, body) sections.

What the agent is told is gated by the feedback flags:
    ModelFeedback (feedback.model)            HEADLINE, POOL VERDICT, STRATIFIED RECALL (or
                                              ACCURACY), the task's extra sections (classification:
                                              TOP CONFUSION PAIRS), RECALL CHANGE, WHAT IS
                                              CURRENTLY WORKING (the task's metric and unit, from
                                              reagent/tasks/<task>/text.py)
    DistributionFeedback (feedback.distribution)  WHAT THE TRAINING POOL CONTAINS, WHAT THIS
                                              ITERATION CONTRIBUTED (generated vs real composition)
    always                                    WHAT YOU ARE DIAGNOSING, GENERATION REPORT (the
                                              task's, if its text has one), YOUR DIAGNOSIS MEMORY,
                                              YOUR PREVIOUS FEEDBACK, AVAILABLE ARTIFACTS
RealizationFeedback (feedback.realization) is the task's (its adapter's `realization`): for
detection and segmentation, the standing prompt's realization check and submit_diagnosis's
required read (`run.required_read`); for classification, the delivery audit (`run.delivery_audit`):
without it, YOUR PREVIOUS FEEDBACK is withheld, as are the style and image agents' look at what they
asked for last iteration. A section that is off is left out, not blanked (the delivery audit's are
replaced by a note, as in the paper); read_artifact withholds the files behind it.

The request is archived as it was sent, in diagnosis_stage/inputs/:
    diagnosis_agent_instructions.md   the standing system prompt (the same every iteration)
    diagnosis_agent_data.md           this iteration's task (rendered by prompts.scenes.render_task,
                                      the same function that renders the wire payload)
    agent_params.yaml                 backend, model, turn cap, tools, and a section index
    from_*/                           one link per file read_artifact can open, by the stage that
                                      wrote it
    history.json                      the per-iteration AP history and the pool's decision log
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import yaml

from ..properties import composition as comp
from .tools import artifacts

BAND = 0.05     # |delta| below this is noise at these n


def _rel_link(src: Path, dest: Path) -> None:
    """A relative symlink to a file another stage wrote; a missing source is skipped."""
    try:
        if not Path(src).exists():
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_symlink() or dest.exists():
            dest.unlink()
        dest.symlink_to(os.path.relpath(Path(src).absolute(), dest.parent.absolute()))
    except OSError as e:
        print(f"[diagnosis] could not link {dest.name} -> {src}: {e}", flush=True)


def link_read_surface(run, in_dir: Path, it: int) -> None:
    """One relative link per name read_artifact can open, in a folder named for the stage that
    wrote it (from_generate_stage/, from_training_stage/, from_run/), plus the previous
    iteration's eval.json as from_run/eval_prev.json."""
    cat = artifacts.catalogue(run)
    for name in cat.artifacts:
        stale = in_dir / name
        if stale.is_symlink():
            stale.unlink()
    for name, (_, group, _desc) in cat.artifacts.items():
        if group is None:
            continue
        dest = in_dir / group
        dest.mkdir(parents=True, exist_ok=True)
        try:
            _rel_link(artifacts.resolve(run, name, it), dest / name)
        except Exception as e:  # noqa: BLE001
            print(f"[diagnosis] could not resolve {name} for iter {it}: {e}", flush=True)
    if it > 1:
        _rel_link(run.eval_path(it - 1), in_dir / artifacts.RUN / "eval_prev.json")


def write_read_log(run, out_dir: Path, it: int) -> None:
    """outputs/artifacts_read.md: every read_artifact call in order, and what was not read."""
    log = [r for r in artifacts.reads(run)]
    cat = artifacts.catalogue(run)
    lines = [
        f"# Artifacts the diagnosis agent read — iteration {it}",
        "",
        "Every `read_artifact` call, in the order it was made. Reading is the agent's own choice "
        f"except `{cat.required_read}` for the current iteration, which submit_diagnosis "
        "rejects without. The same calls appear in `agent_response.md` alongside their (clipped) "
        "results; this file is the index, and it also lists what was NOT read.",
        "",
        f"{len(log)} call(s).",
        "",
    ]
    if log:
        lines += ["| # | artifact | iter | source | chars | truncated | at |",
                  "|---|---|---|---|---|---|---|"]
        for i, r in enumerate(log, 1):
            lines.append(f"| {i} | `{r['name']}` | {r['iter']} | {r.get('group', '')} | "
                         f"{r.get('chars', '')} | {'YES' if r.get('truncated') else ''} | "
                         f"{r.get('at', '')} |")
    else:
        lines.append("_No artifact was read._")
    unread = [n for n in cat.artifacts
              if not any(r["name"] == n for r in log)
              and artifacts.resolve_exists(run, n, it)]
    lines += ["", "## Available but not read", "",
              ("\n".join(f"- `{n}`" for n in unread) if unread
               else "_None — everything available for this iteration was read._"), ""]
    (out_dir / "artifacts_read.md").write_text("\n".join(lines))


def agent_model_label(run) -> tuple[str, str]:
    """(backend, the model it was asked for), as agent_params.yaml records them."""
    d = run.cfg["diagnosis"]
    backend = str(d.get("backend") or "claude").lower()
    if backend == "qwen":
        return backend, d.get("qwen_model") or "(served model at servers.llm_url)"
    if backend == "codex":
        return backend, (f"{d.get('codex_model')} (codex, effort="
                         f"{d.get('codex_reasoning_effort') or 'CLI default'})")
    return backend, d.get("model") or "(unpinned — CLI default)"


def write_agent_inputs(run, in_dir: Path, it: int, task: str, sections: list, prompt: str) -> None:
    """The request as sent: the standing prompt, the task, and their parameters."""
    from ..backends.claude import MAX_TURNS, PERMISSION_MODE
    from .agents import AGENTS, SERVER_NAME
    a = AGENTS["diagnosis_agent"]
    backend, model = agent_model_label(run)
    (in_dir / "diagnosis_agent_data.md").write_text(task)
    (in_dir / "diagnosis_agent_instructions.md").write_text(
        f"<!-- The diagnosis agent's standing system prompt (reagent/assets/diagnosis/"
        f"{run.task.name}/diagnosis_agent.md, as loaded for this run), verbatim: identical in every "
        f"iteration. This iteration's measurements are in diagnosis_agent_data.md. -->\n\n"
        f"{prompt}\n")
    (in_dir / "agent_params.yaml").write_text(yaml.safe_dump({
        "iter": it, "agent": "diagnosis_agent",
        "backend": backend,
        "model": model,
        "permission_mode": PERMISSION_MODE,
        "max_turns": int(run.cfg["diagnosis"].get("max_turns") or MAX_TURNS),
        "tools": list(a.tools), "mcp_server": SERVER_NAME,
        "instructions_file": "diagnosis_agent_instructions.md",
        "instructions_chars": len(prompt),
        "data_file": "diagnosis_agent_data.md",
        "data_chars": len(task),
        "sections": [{"heading": h, "chars": len(b.strip())}
                     for h, b in sections if b and b.strip()],
    }, sort_keys=False, width=100, allow_unicode=True))


# ---------------------------------------------------------------- formatters
def _fmt_vs_val(block: dict, val_dist: dict, label: str, min_delta: float = 0.03) -> str:
    """A set of images' composition against the val split's, widest gap first."""
    if not (block or {}).get("distribution"):
        return f"({label}: nothing measured)"
    rows = comp.side_by_side(block["distribution"], val_dist, min_delta=min_delta)
    head = (f"{label}: {block.get('n_images')} images / {block.get('n_boxes')} boxes. "
            f"Axes where it differs from real val by >{min_delta:.0%} "
            f"(+ = the generated data has MORE of this bin than val):")
    if not rows:
        return head + "\n  (none — this set matches val on every axis within the threshold)"
    return head + "\n" + "\n".join(
        f"  {r['axis']}/{r['bin']}: generated {r['mix']:.3f} vs val {r['val']:.3f} "
        f"({r['delta']:+.3f})" for r in rows[:20])


def _fmt_generation(batch_metrics: dict, prompt_stats: dict) -> str:
    """Did generation deliver, and which scenes produced images the annotator could not label
    (detection's and segmentation's GENERATION REPORT; a task's text may have its own)."""
    if not batch_metrics:
        return "(no generation report)"
    lines = [
        f"- asked for {batch_metrics.get('n_planned')} images, generated "
        f"{batch_metrics.get('n_generated')}"
        + (f", {(batch_metrics.get('last_invocation') or {}).get('generation_failures')} "
           f"generation failures on the last pass"
           if (batch_metrics.get("last_invocation") or {}).get("generation_failures") else ""),
        f"- {batch_metrics.get('n_annotated')} were annotatable and became training data "
        f"(annotation rate {batch_metrics.get('annotation_rate')}); "
        f"{batch_metrics.get('n_unannotatable')} produced no box and were dropped",
        f"- boxes per image: {json.dumps(batch_metrics.get('boxes_per_image', {}))}",
        f"- annotator recovery passes used: "
        f"{json.dumps(batch_metrics.get('annotation_recovery', {}))}",
        f"- authored from {batch_metrics.get('n_scenes')} scenes / "
        f"{batch_metrics.get('n_prompts')} (scene, capture-style) prompts",
    ]
    worst = sorted(((v.get("unannotatable", 0), k, v) for k, v in (prompt_stats or {}).items()
                    if v.get("unannotatable", 0) >= 2), reverse=True)[:10]
    if worst:
        lines.append("- scenes whose images the annotator most often could NOT label "
                     "(these prompts are wasting generation):")
        for n_bad, pid, v in worst:
            lines.append(f"    {v.get('scene_id', pid)} [{v.get('style', '')}]: "
                         f"{n_bad}/{v.get('generated')} unlabellable — "
                         f"\"{(v.get('text') or '')[:110]}\"")
    return "\n".join(lines)


def _fmt_artifacts(run, it: int) -> str:
    """What read_artifact can open for this iteration, with sizes, and which earlier iterations
    it can look back at."""
    lines = [f"read_artifact(name, iter={it}). Grouped by the stage that produced it:"]
    cat = artifacts.catalogue(run)
    have = {n: (s, d) for n, s, d in artifacts.available(run, it)}
    for group, label in ((artifacts.GEN, "from the generate stage"),
                         (artifacts.TRAIN, "from the training stage"),
                         (artifacts.RUN, "run-level, spanning all iterations")):
        rows = [(n, *have[n]) for n, (_, g, _d) in cat.artifacts.items()
                if g == group and n in have]
        if not rows:
            continue
        lines.append(f"\n{label}:")
        for name, size, desc in rows:
            star = "  [REQUIRED — submit_diagnosis is rejected until you read it]" \
                if name == cat.required_read and run.required_read else ""
            lines.append(f"  {name:22s} {size / 1024:7.1f} KB  {desc}{star}")
    if it > 1:
        prior = [i for i in range(1, it) if run.run_dir(i).exists()]
        lines += ["", f"Earlier iterations, via read_artifact(name, iter=N) for N in "
                      f"{prior or '(none)'}: same names, whatever each one wrote."]
    return "\n".join(lines)


# ---------------------------------------------------------------- the task
def build_sections(run, it: int, eval_result: dict, val_ref: dict, val_ap, heldout_ap,
                   history_rows: list, pool: dict, pool_metrics: dict, batch_metrics: dict,
                   prompt_stats: dict, prev_eval: dict | None, prev_feedback: str,
                   memory: str) -> list:
    """The ordered sections of the diagnosis agent's task (only this iteration's measurements;
    every standing instruction is in the system prompt)."""
    t = run.task.text
    k = t.METRIC_KEY
    verdict = next((h for h in pool["history"] if h["iter"] == it), {}) or {}
    val_dist = (val_ref or {}).get("distributions") or {}
    init_from = ((run.read_json(run.train_out_dir(it) / "train_done.json") or {})
                 .get("init_from", "config-default"))
    perf_sections = []
    if run.feedback_model:
        perf_sections = [
            ("HEADLINE",
             t.headline(val_ap, heldout_ap, eval_result) + "\n"
             f"init_from: {init_from}\n"
             f"per-iteration history: {json.dumps(history_rows)}"),
            ("POOL VERDICT ON THIS ITERATION",
             f"  decision: {verdict.get('decision', '(pending)')} — {verdict.get('reason', '')}\n"
             f"  bar to beat (last accepted pool's {t.BAR_METRIC}): {pool[f'accepted_val_{k}']} "
             f"set at iter {pool.get('bar_set_at_iter') or pool['accepted_at_iter']}\n"
             f"  full decision log: "
             + json.dumps([{c: h[c] for c in ('iter', f'val_{k}', 'decision', 'n_train')}
                           for h in pool["history"]])),
            (t.STRATA_HEADING,
             t.STRATA_NOTE + t.fmt_strata(eval_result["strata"])),
            *t.extra_sections(eval_result),
            (f"RECALL CHANGE VS ITERATION {it - 1}" if it > 1 else "RECALL CHANGE",
             f"(noise band at these n: |delta| < {BAND})\n\n"
             + t.fmt_deltas(eval_result["strata"], (prev_eval or {}).get("strata"), BAND)),
            ("WHAT IS CURRENTLY WORKING",
             t.working_note(eval_result)
             + t.fmt_strengths(eval_result["strata"], t.overall(eval_result))),
        ]
    brief = f"Iteration {it}. Class: '{run.display}'."
    dist_sections = []
    if run.feedback_distribution:
        dist_sections = [
            ("WHAT THE TRAINING POOL CONTAINS",
             _fmt_vs_val(pool_metrics, val_dist, "STANDING POOL")),
            ("WHAT THIS ITERATION CONTRIBUTED",
             _fmt_vs_val((batch_metrics or {}).get("batch") or {}, val_dist, "THIS BATCH")),
        ]
    return [
        ("WHAT YOU ARE DIAGNOSING", brief),
        *perf_sections,
        *dist_sections,
        ("GENERATION REPORT",
         getattr(t, "fmt_generation", _fmt_generation)(batch_metrics, prompt_stats)),
        ("YOUR DIAGNOSIS MEMORY",
         memory),
        ("YOUR PREVIOUS FEEDBACK",
         (prev_feedback or "(none — this is the first iteration)") if run.delivery_audit else
         "(withheld this run: enable_delivery_audit is false — judge this iteration's evidence "
         "on its own, without auditing whether your earlier asks were delivered)"),
        ("AVAILABLE ARTIFACTS",
         _fmt_artifacts(run, it)),
    ]
