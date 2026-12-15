"""GenerateImages (Algorithm 1): the generate stage of one iteration, four tasks.

    1 PROMPTS   ConstructPrompts (reagent/prompts)              -> intermediate/1_prompts/
    2 EXPAND    one planned row per image (plan.py)              -> intermediate/2_expand/
    3 GENERATE  FLUX -> annotator -> properties (generate.py)    -> intermediate/3_candidates/
    4 COLLECT   augment, link, overlays, reports (collect.py)    -> outputs/

Only task 1 calls a model to decide anything. Every annotated image becomes training data; an image
is left out only when the annotator finds no target in it. `outputs/gen_done.json` marks the stage
complete for a resume.
"""
from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone

import yaml

from ..prompts import construct_prompts
from .collect import collect
from .flux import wait_flux_healthy
from .generate import generate_and_measure
from .plan import GenerationPlan, expand, plan_fields
from .records import OUTCOME_ANNOTATED, load_records


async def generate_images(run, it: int, feedback: str, vlm_engine, annotator, flux_client,
                          val_ref: dict) -> dict:
    """Run (or resume) the generate stage of iteration `it`. Returns gen_done.json's content."""
    done_marker = run.gen_out_dir(it) / "gen_done.json"
    if done_marker.exists():
        return json.load(open(done_marker))
    cfg = run.cfg
    n_images = run.n_images
    loop = asyncio.get_event_loop()
    t0 = time.monotonic()

    prompt_set = construct_prompts(run, it, feedback, n_images)
    (run.gen_in_dir(it) / run.task.annotator_record_name()).write_text(
        run.task.annotator_record_header()
        + yaml.safe_dump(run.task.annotator_settings(run), sort_keys=False))
    plan = expand(run, it, prompt_set)

    if not await wait_flux_healthy(flux_client, cfg["flux"]["health_wait_minutes"]):
        raise RuntimeError("[genloop] the FLUX server never became reachable")
    resumed = load_records(run.cand_dir(it), it)
    if resumed:
        print(f"[genloop] iter {it}: resume — {len(resumed)} candidate records on disk", flush=True)
    annotator.ensure_loaded()
    vlm_engine.ensure_loaded()
    records, gen_stats = await generate_and_measure(run, it, plan, annotator, vlm_engine,
                                                    flux_client, loop, resumed)
    gen_stats["n_planned"] = n_images
    GenerationPlan.append_overflow(run.generation_plan_path(it), gen_stats.get("overflow_rows") or [],
                                   plan_fields(run))
    n_annotated = sum(1 for r in records.values() if r.data.get("outcome") == OUTCOME_ANNOTATED)
    print(f"[genloop] iter {it}: generated {len(records)}, annotated {n_annotated} "
          f"({round((time.monotonic() - t0) / 60, 1)} min)", flush=True)
    if not n_annotated:
        raise RuntimeError(f"[genloop] iter {it}: no candidate could be annotated")

    metrics = collect(run, it, records, prompt_set, val_ref, gen_stats, (time.monotonic() - t0) / 60)
    summary = {"iter": it, "n_generated": len(records), "n_annotated": n_annotated,
               "train_images": n_annotated, "n_planned": n_images,
               "annotation_rate": metrics["annotation_rate"],
               **({"agreement_rate": (metrics.get("fidelity") or {}).get("agreement_rate")}
                  if "fidelity" in metrics else {}),
               "generation_failures": gen_stats.get("generation_failures", 0),
               "minutes": metrics["last_invocation"]["minutes"],
               "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    done_marker.write_text(json.dumps(summary, indent=2))
    return summary
