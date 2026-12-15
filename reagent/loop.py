"""Algorithm 1: the iterations of one run.

    for t = 1, 2, ...:
        generate_stage    ConstructPrompts from F_{t-1}, then GenerateImages     (reagent/generation)
        training_stage    the pool -> train -> the task's metric (COCO AP, pooled IoU, balanced
                          accuracy) on val (the signal) and held-out (reported)
                          -> the pool verdict                                   (reagent/training)
        diagnosis_stage   Feedback (eval.json, ...) -> Diagnose -> F_t           (reagent/feedback)

The training set accumulates. Every iteration re-trains from the pretrained weights on the pool of
accepted iterations plus its own images; `accept_or_reject` then keeps or drops the iteration's
images (the hill-climb is on the data, not the weights). The loop stops after `budget.max_iters`
iterations, or before an iteration starts once the accepted pool holds `budget.target_images`
images.

Every step is resumable: re-running the same command skips what is on disk (summary.yaml marks a
complete iteration; gen_done.json, train_done.json, eval.json and diagnosis.json mark the stages),
so a killed run continues where it stopped.

Every iteration, the last included, ends with its diagnosis, so a finished run can be continued
(scripts/run.py --extend): its next iteration reads the last one's feedback, pool verdict and the
diagnosis memory exactly as an iteration of the original run would. summary.yaml records the
settings each iteration ran under (`config`).

Run-level outputs: RUN.md (one row per iteration), agent_log.jsonl (the journal: every agent call
and every iteration's outcome), pool_state.json, diagnosis_memory.yaml. Per iteration:
iteration.md (one page to read), summary.yaml, timings.yaml.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .backends import usage_log


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ------------------------------------------------------------------ history (reporting only)
def read_history(run) -> dict:
    """Per-iteration val and held-out metric (val_AP / val_iou, as the task names it), and the best
    iteration so far (reporting only: the verdict reads pool_state.json's bar)."""
    k = run.task.text.METRIC_KEY
    rows = []
    for d in sorted(run.runs_dir().glob("iter_*"), key=lambda p: int(p.name.split("_")[1])):
        s = run.read_yaml(d / "summary.yaml")
        if s:
            mv = run.task.text.SUMMARY_KEY
            rows.append({"iter": s["iter"], f"val_{k}": (s.get("val") or {}).get(mv),
                         f"heldout_{k}": (s.get("heldout") or {}).get(mv)})
    best = max((r for r in rows if r[f"val_{k}"] is not None),
               key=lambda r: r[f"val_{k}"], default=None)
    return {"iterations": rows, "best_so_far": best}


# ------------------------------------------------------------------ the pool verdict
def accept_or_reject(run, it: int, val_ap: float | None, n_train: int) -> dict:
    """Keep or drop iteration `it`'s images, from its val AP against the bar (the best val AP an
    accepted pool has reached).

        accept       val AP beat the bar: the pool is confirmed and the bar rises
        accept_flat  within `pool.accept_tolerance` below the bar: the images are kept, the bar
                     does not move
        probation    further below: the images wait; after `pool.backtrack_patience` such
        / reject     iterations in a row they are dropped and the pool returns to the last
                     accepted one (rejected images stay on disk, they are just not trained on)

    The paper's runs used accept_tolerance 1.0, so every iteration was kept. Idempotent: a verdict
    already recorded for `it` is returned as is. The keys carry the task's metric name
    (accepted_val_AP / accepted_val_iou)."""
    t = run.task.text
    k = t.METRIC_KEY
    s = run.load_pool_state()
    prior = next((h for h in s["history"] if h["iter"] == it), None)
    if prior:
        print(f"[main] iter {it}: pool verdict already recorded ({prior['decision']}) -> skip")
        return {"decision": prior["decision"], "reason": prior["reason"],
                "dropped": prior.get("dropped") or [], "accepted_iters": s["accepted_iters"],
                f"accepted_val_{k}": s[f"accepted_val_{k}"], "skipped": True,
                "accepted_n_images": s.get("accepted_n_images", 0),
                "next_pool_iters": sorted(set(s["accepted_iters"])
                                          | set(s.get("provisional_iters") or []))}
    patience = int(run.cfg["pool"].get("backtrack_patience", 1))
    tol = float(run.cfg["pool"].get("accept_tolerance", 0.02) or 0.0)
    prov = list(s.get("provisional_iters") or [])
    bar = s.get(f"accepted_val_{k}")
    bar_it = s.get("bar_set_at_iter") or s.get("accepted_at_iter")
    trained_on = sorted(set(s["accepted_iters"]) | set(prov) | {it})

    if patience == 0:
        decision, reason = "accept", "backtrack_patience=0 — pure accumulation, never reverts"
    elif val_ap is None:
        decision, reason = "probation", f"{t.VERDICT_UNAVAILABLE} — treated as no improvement"
    elif bar is None:
        decision, reason = "accept", "first accepted pool — no bar to beat yet"
    elif val_ap > bar:
        decision, reason = "accept", f"{val_ap} > {bar} (the bar, set at iter {bar_it})"
    elif val_ap >= bar - tol:
        # this wording is what the diagnosis agent reads in POOL VERDICT
        decision = "accept_flat"
        reason = (f"{t.VERDICT_METRIC} did NOT improve ({val_ap} <= {bar}, delta "
                  f"{val_ap - bar:+.4f}) but is within accept_tolerance {tol} of the bar (set at "
                  f"iter {bar_it}), so the images are KEPT. A delta this small is not "
                  f"distinguishable from val-split noise. The bar stays at {bar} — it is not "
                  f"lowered to this iteration's {t.VERDICT_SCORE}.")
    else:
        decision, reason = "probation", (f"{val_ap} < {bar} - {tol} (the bar, set at iter "
                                         f"{bar_it})")

    dropped = []
    if decision in ("accept", "accept_flat"):
        s["accepted_iters"] = trained_on
        s["provisional_iters"] = []
        s["accepted_at_iter"] = it
        if val_ap is not None and (bar is None or val_ap > bar):     # the bar only rises
            s[f"accepted_val_{k}"] = val_ap
            s["bar_set_at_iter"] = it
        s["accepted_n_images"] = n_train
    else:
        prov.append(it)
        if len(prov) >= patience:
            decision, dropped, s["provisional_iters"] = "reject", prov, []
            reason += f"; {len(prov)} consecutive non-improving (patience {patience}) — dropping {prov}"
        else:
            s["provisional_iters"] = prov
            reason += f"; on probation {len(prov)}/{patience}"

    s["history"].append({"iter": it, f"val_{k}": val_ap, "decision": decision, "n_train": n_train,
                         "trained_on": trained_on, "dropped": dropped, "reason": reason,
                         "written_at": _now()})
    run.save_pool_state(s)
    print(f"[main] iter {it}: POOL {decision.upper()} — {reason}")
    return {"decision": decision, "reason": reason, "dropped": dropped,
            "accepted_iters": s["accepted_iters"], f"accepted_val_{k}": s[f"accepted_val_{k}"],
            "accepted_n_images": s.get("accepted_n_images", 0),
            "next_pool_iters": sorted(set(s["accepted_iters"]) | set(s["provisional_iters"]))}


def note_backtrack(run, it: int, verdict: dict) -> None:
    """Mark a backtrack in the diagnosis memory, which is never reverted: the lessons stand."""
    dropped = verdict["dropped"]
    with open(run.diagnosis_memory_path(), "a") as f:
        f.write(f"# BACKTRACK at iter {it}: pool reverted — images from iter(s) {dropped} dropped "
                f"from the training set ({verdict['reason']}). The training set is back to iters "
                f"{verdict['accepted_iters']}; entries for {dropped} describe data that is no "
                f"longer trained on — the lessons stand.\n")


# ------------------------------------------------------------------ the human-facing outputs
class StageTimer:
    """Wall-clock seconds per stage in timings.yaml, written after each stage (a resumed iteration
    adds only the stages it re-runs)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.data = (yaml.safe_load(self.path.read_text()) or {}) if self.path.exists() else {}

    def mark(self, name: str, seconds: float) -> None:
        self.data[name] = round(seconds, 1)
        self.path.write_text(yaml.safe_dump(self.data, sort_keys=False))


def write_iteration_md(run_dir: Path, it: int, sections: dict) -> None:
    """iteration.md: one page per iteration, {heading: text}."""
    lines = [f"# Iteration {it} — {_now()}", ""]
    for heading, text in sections.items():
        lines += [f"## {heading}", "", str(text).rstrip(), ""]
    (run_dir / "iteration.md").write_text("\n".join(lines))


def _detail_cols(metric: str) -> list:
    return ["iter", "generated", "trained on", "ann%", "pool", f"val_{metric}", f"heldout_{metric}",
            "best?", "pool verdict"]


_TRAJECTORY_FROM = [0, 4, 5, 6]         # iter, pool, val, heldout


def _parse_detail_rows(text: str) -> list[list[str]]:
    rows = []
    for line in text.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if len(cells) == len(_detail_cols("")) and cells[0].isdigit():
            rows.append(cells)
    return rows


def _render_run_md(title: str, rows: list[list[str]], metric: str) -> str:
    def table(cols, body):
        return [f"| {' | '.join(cols)} |", "|" + "---|" * len(cols)] + body

    detail = _detail_cols(metric)
    L = [f"# Run rollup ({title})", "", "## Trajectory", ""]
    L += table([detail[i] for i in _TRAJECTORY_FROM],
               [f"| {' | '.join(r[i] for i in _TRAJECTORY_FROM)} |" for r in rows])
    L += ["", "## Detail", ""]
    L += table(detail, [f"| {' | '.join(r)} |" for r in rows])
    return "\n".join(L) + "\n"


def append_run_md(run, it: int, row: dict) -> None:
    """One row per iteration in RUN.md: a trajectory table and a detail table, re-rendered from
    the rows already there."""
    p = run.out / "RUN.md"
    rows = _parse_detail_rows(p.read_text()) if p.exists() else []
    k = run.task.text.METRIC_KEY
    rows.append([str(it), f"{row.get('n_generated')}", f"{row.get('train_images')}",
                 f"{row.get('annotation_rate')}", f"{row.get('n_train')}", f"{row.get(f'val_{k}')}",
                 f"{row.get(f'heldout_{k}')}", "YES" if row.get("is_new_best") else "",
                 f"{row.get('pool_decision', '')}"])
    p.write_text(_render_run_md(f"{run.cls}, real_n {run.real_n}", rows, run.task.text.METRIC))


def _generation_md(bm: dict, aug_line: str) -> str:
    """iteration.md's Generation section (detection's and segmentation's; a task's text may have
    its own `generation_md`)."""
    return (f"asked for {bm.get('n_planned')}, generated {bm.get('n_generated')}, "
            f"annotated {bm.get('n_annotated')} "
            f"(rate {bm.get('annotation_rate')}), "
            f"{bm.get('n_unannotatable')} unannotatable, "
            f"{(bm.get('last_invocation') or {}).get('generation_failures')} "
            f"generation failures\n"
            f"boxes/image: {json.dumps(bm.get('boxes_per_image', {}))} | "
            f"recovery: {json.dumps(bm.get('annotation_recovery', {}))}\n"
            f"label round-trip: {json.dumps(bm.get('label_roundtrip') or {})}\n"
            f"furthest from val: " + "; ".join(
                f"{r['axis']}/{r['bin']} {r['delta']:+.3f}"
                for r in (bm.get("batch_vs_val") or [])[:6])
            + aug_line)


# ------------------------------------------------------------------ the loop
async def run_loop(run) -> None:
    from .feedback.diagnose import run_diagnosis_stage, skip_diagnosis_stage
    from .feedback.tools import bind
    from .generation import generate_images
    from .generation.flux import Flux2KleinClient
    from .prompts import feedback_for
    from .properties.reference import load_val_reference
    from .properties.vlm import NoInstrument, make_vlm_engine
    from .training.train import evaluate, train

    cfg = run.cfg
    t, k, m = run.task.text, run.task.text.METRIC_KEY, run.task.text.METRIC
    mv = t.SUMMARY_KEY                  # the evaluation summary's key that holds the metric
    max_iters = int(cfg["budget"]["max_iters"])
    target = cfg["budget"].get("target_images")
    bind(run)
    vlm_engine = make_vlm_engine(cfg) if run.task.vlm_framing else NoInstrument()
    annotator = run.task.make_annotator(run=run)
    flux = Flux2KleinClient(cfg["servers"]["flux_url"],
                            output_dir=str(run.scratch_dir() / "flux_tmp"))
    # rho_R is loaded, never built here (scripts/analyze.py builds it once per fold)
    val_ref = load_val_reference(run, vlm_engine)

    for it in range(1, max_iters + 1):
        run.current_iter = it
        usage_log.set_iter(it)
        run_dir = run.run_dir(it)
        if run.summary_path(it).exists():
            print(f"[main] iter {it} already complete -> skip")
            continue
        if target is not None:
            acc_n = run.load_pool_state().get("accepted_n_images", 0)
            if acc_n >= target:
                print(f"[main] iter {it}: accepted-image target reached ({acc_n} >= {target}) "
                      f"before this iteration started -- stopping.")
                break
        history = read_history(run)
        run.ensure_stage_dirs(it)
        iter_t0 = time.monotonic()
        timer = StageTimer(run.timings_path(it))

        feedback = feedback_for(run, it)
        pool_before = run.load_pool_state()
        inherited = sorted(set(pool_before["accepted_iters"])
                           | set(pool_before.get("provisional_iters") or []))
        print(f"[main] === iter {it} === inheriting pool from iters {inherited or '(none)'} "
              f"| bar to beat: val_{m} {pool_before[f'accepted_val_{k}']} "
              f"| n_images={run.n_images} "
              f"| feedback in: {'yes, ' + str(len(feedback)) + ' chars' if feedback else 'none (cold start)'}")

        # ---- generate stage ----
        gen_done_before = (run.gen_out_dir(it) / "gen_done.json").exists()
        t0 = time.monotonic()
        gen = await generate_images(run, it, feedback, vlm_engine, annotator, flux, val_ref)
        if not gen_done_before:
            timer.mark("generate", time.monotonic() - t0)
        vlm_engine.unload()
        annotator.unload()          # free the GPU for training

        # ---- training stage ----
        t0 = time.monotonic()
        comp = run.task.assemble_pool(run, it)
        timer.mark("assemble", time.monotonic() - t0)
        if comp["n_train"] == 0:
            raise RuntimeError(f"[main] iter {it}: empty training set — refusing to train.")
        t0 = time.monotonic()
        tr = await train(run, it)
        if not tr.get("skipped"):
            timer.mark("train", time.monotonic() - t0)
        weights = tr["weights_path"]
        t0 = time.monotonic()
        val = await evaluate(run, it, weights, "val")
        timer.mark("eval_val", time.monotonic() - t0)
        t0 = time.monotonic()
        held = await evaluate(run, it, weights, "heldout_test")
        timer.mark("eval_heldout", time.monotonic() - t0)
        warn = ""
        # Console only. Not for classification: YOLO26n-cls peaks within a few epochs on a small
        # pool, so an early best epoch there is normal rather than a sign of tight patience.
        if tr.get("stalled") and run.task.name != "classification":
            warn = (f"  [STALLED — best epoch {tr.get('best_epoch')} of {tr.get('epochs_run')} "
                    f"({tr.get('best_epoch_frac')}); patience too TIGHT, this {m} is a training "
                    f"artifact not a data verdict]")
        elif tr.get("stopped_early") is False:
            warn = ("  [HIT THE BACKSTOP — patience never fired, still improving at epochs_cap; "
                    "raise training.epochs_cap]")
        print(f"[main] iter {it}: val_{m}={val[mv]} heldout_{m}={held[mv]} | "
              f"trained {comp['n_train']} imgs for {tr.get('epochs_run')}/"
              f"{tr.get('epochs_requested')} epochs at patience {tr.get('patience')}"
              f" (best ep {tr.get('best_epoch')})" + warn)
        run.train_summary_path(it).write_text(json.dumps({
            "iter": it, "written_at": _now(), "weights": weights,
            "n_train": comp["n_train"], "n_new": comp["n_new"], "pool_iters": comp["pool_iters"],
            "epochs_run": tr.get("epochs_run"), "epochs_backstop": tr.get("epochs_requested"),
            "patience": tr.get("patience"), "stopped_early": tr.get("stopped_early"),
            "best_epoch": tr.get("best_epoch"), "best_epoch_frac": tr.get("best_epoch_frac"),
            "stalled": tr.get("stalled"), "init_from": tr.get("init_from"),
            "val": val, "heldout": held,
        }, indent=2, default=str))

        # ---- the pool verdict ----
        verdict = accept_or_reject(run, it, val[mv], comp["n_train"])
        if verdict["decision"] == "reject" and not verdict.get("skipped"):
            note_backtrack(run, it, verdict)
        is_new_best = bool(val[mv] is not None and (not history.get("best_so_far")
                                                    or val[mv] > history["best_so_far"][f"val_{k}"]))
        if not run.journal_has("iter_outcome", it):
            run.append_journal({
                "type": "iter_outcome", "iter": it, "written_at": _now(),
                **t.outcome(val, held),
                "is_new_best": is_new_best,
                "n_generated": gen.get("n_generated"), "train_images": gen.get("train_images"),
                "annotation_rate": gen.get("annotation_rate"),
                **({"agreement_rate": gen.get("agreement_rate")} if "agreement_rate" in gen else {}),
                "n_train": comp["n_train"], "pool_iters": comp["pool_iters"],
                "pool_decision": verdict["decision"], "pool_dropped": verdict["dropped"],
                "epochs_run": tr.get("epochs_run"), "patience": tr.get("patience"),
                "stopped_early": tr.get("stopped_early"),
                "best_epoch": tr.get("best_epoch"), "stalled": tr.get("stalled")})

        # ---- diagnosis stage ----
        eval_done_before = run.eval_path(it).exists()
        t0 = time.monotonic()
        eval_result = run.task.evidence.strata_eval(run, it, weights, val_ref)
        if not eval_done_before:
            timer.mark("strata_eval", time.monotonic() - t0)
        hist_rows = [{"iter": r["iter"], f"val_{k}": r[f"val_{k}"], f"heldout_{k}": r[f"heldout_{k}"]}
                     for r in history["iterations"]]
        diag_done_before = run.diagnosis_path(it).exists()
        t0 = time.monotonic()
        if run.diagnosis_enabled:
            diag = await run_diagnosis_stage(run, it, eval_result, val_ref, val[mv], held[mv],
                                             hist_rows)
        else:
            diag = skip_diagnosis_stage(run, it)
        if not diag_done_before:
            timer.mark("diagnosis", time.monotonic() - t0)

        # ---- the iteration's outputs; summary.yaml last (it marks the iteration complete) ----
        bm = run.read_json(run.batch_metrics_path(it), {}) or {}
        worst = t.weakest(eval_result["strata"])
        aug = bm.get("augmentation") or {}
        aug_line = ""
        if aug:
            jb = aug.get("jpeg_blockiness") or {}
            aug_line = (
                "\naugmentation (" + str(aug.get("source")) + "): "
                + "; ".join(f"{k} {v.get('frac_realised')} of images @ {v.get('lo')}-{v.get('hi')}"
                            for k, v in (aug.get("augmentations") or {}).items())
                + f"\n  jpeg_blockiness  synth raw {json.dumps(jb.get('synth_raw', {}))}"
                  f"\n                   synth aug {json.dumps(jb.get('synth_aug', {}))}"
                  f"\n                   real  val {json.dumps(jb.get('val', {}))}")
        write_iteration_md(run_dir, it, {
            "Prompts": f"{bm.get('n_scenes')} scenes -> {bm.get('n_prompts')} (scene, style) "
                       f"prompts\nfeedback in: {(feedback or '(none — cold start)')[:600]}",
            "Generation": getattr(t, "generation_md", _generation_md)(bm, aug_line),
            "Training": f"pool: {comp['n_train']} images from iters {comp['pool_iters']} "
                        f"({comp['n_new']} new this iter)\n"
                        f"epochs={tr.get('epochs_run')}/{tr.get('epochs_requested')} (backstop) "
                        f"patience={tr.get('patience')} init={tr.get('init_from')}\n"
                        f"best epoch {tr.get('best_epoch')} of {tr.get('epochs_run')} "
                        f"({tr.get('best_epoch_frac')}) | stopped_early "
                        f"{tr.get('stopped_early')} | stalled {tr.get('stalled')}"
                        + (warn if warn else "  <- healthy: peaked well inside the run"),
            "Evaluation": t.evaluation_md(val, held, verdict, worst, eval_result),
            "Diagnosis": (f"feedback out ({len(diag.get('feedback', ''))} chars):\n"
                          f"{diag.get('feedback', '')}\n\nmemory: "
                          f"{json.dumps(diag.get('memory_entry', {}), default=str)}"
                          + ("\n\n** FALLBACK — the agent did not submit; this feedback is "
                             "carried over from the previous iteration **"
                             if diag.get("fallback") else "")),
            "Timing": f"{round((time.monotonic() - iter_t0) / 60, 1)} min this invocation "
                      f"(per-stage breakdown: timings.yaml)",
        })
        append_run_md(run, it, {
            "n_generated": gen.get("n_generated"), "train_images": gen.get("train_images"),
            "annotation_rate": gen.get("annotation_rate"), "n_train": comp["n_train"],
            f"val_{k}": val[mv], f"heldout_{k}": held[mv],
            "pool_decision": verdict["decision"], "is_new_best": is_new_best})
        timer.mark("iter_wall_this_invocation", time.monotonic() - iter_t0)
        run.summary_path(it).write_text(yaml.safe_dump({
            "iter": it, "written_at": _now(),
            "class": run.cls, "metric": cfg["eval"]["metric"], "weights": weights,
            "generation": {"n_planned": gen.get("n_planned"),
                           "n_generated": gen.get("n_generated"),
                           "train_images": gen.get("train_images"),
                           "annotation_rate": gen.get("annotation_rate"),
                           **({"agreement_rate": gen.get("agreement_rate")}
                              if "agreement_rate" in gen else {}),
                           "generation_failures": gen.get("generation_failures")},
            "pool": {"n_train": comp["n_train"], "n_new": comp["n_new"],
                     "pool_iters": comp["pool_iters"], "decision": verdict["decision"],
                     "reason": verdict["reason"], "dropped": verdict["dropped"],
                     "next_pool_iters": verdict["next_pool_iters"],
                     "epochs_run": tr.get("epochs_run"),
                     "init_from": tr.get("init_from"),
                     "epochs_backstop": tr.get("epochs_requested"),
                     "patience": tr.get("patience"),
                     "stopped_early": tr.get("stopped_early"),
                     "best_epoch": tr.get("best_epoch"),
                     "best_epoch_frac": tr.get("best_epoch_frac"),
                     "stalled": tr.get("stalled")},
            "val": dict(val), "heldout": dict(held),
            "config": run.config_stamp(),
        }, sort_keys=False))
        print(f"[main] iter {it} complete.")

    print("[main] loop complete.")
