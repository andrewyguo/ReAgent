"""submit_style_diagnosis: the style agent's one write path.

The style agent reads recall by capture-style cell and names the cells worth targeting; this
validates its submission against the cells this iteration measured and writes
diagnosis_stage/outputs/style_diagnosis.json, which the next iteration's style writer reads. It
steers only the capture-style phrases, never the scenes. On Claude the agent calls the tool; on
Qwen (the paper's detection and segmentation runs) the stage calls `submit_style_diagnosis_core`
with the agent's JSON.
"""
from __future__ import annotations

import json

from claude_agent_sdk import tool

from .common import current, fail, now_utc, ok

MIN_ANALYSIS_CHARS = 150
MAX_PRIORITIES = 6


def submit_style_diagnosis_core(run, it: int, args: dict) -> dict:
    analysis = (args.get("analysis") or "").strip()
    if len(analysis) < MIN_ANALYSIS_CHARS:
        return fail(f"analysis is {len(analysis)} chars; it is the only input to the style-writing "
                    f"call next iteration, so it must be substantive "
                    f"(>= {MIN_ANALYSIS_CHARS} chars naming specific styles and what to do).")

    prio = args.get("priorities") or []
    if not isinstance(prio, list) or not prio:
        return fail("priorities must be a non-empty list of "
                    "{facet, bin, why} objects naming the cells worth targeting.")
    if len(prio) > MAX_PRIORITIES:
        return fail(f"{len(prio)} priorities is too many (max {MAX_PRIORITIES}). An iteration's "
                    f"images split across more cells than that leaves none of them with enough "
                    f"images to move recall. Pick the ones that matter.")

    se = run.read_json(run.style_eval_path(it), {}) or {}
    known = {f: set(b) for f, b in (se.get("strata") or {}).items()}
    clean = []
    for i, p in enumerate(prio):
        if not isinstance(p, dict):
            return fail(f"priorities[{i}] must be an object with facet, bin and why.")
        f, b = str(p.get("facet", "")).strip(), str(p.get("bin", "")).strip()
        why = str(p.get("why", "")).strip()
        if f not in known:
            return fail(f"priorities[{i}].facet={f!r} is not a measured facet. "
                        f"Choose from: {sorted(known)}")
        if b not in known[f]:
            return fail(f"priorities[{i}].bin={b!r} is not a bin of {f!r}. "
                        f"Choose from: {sorted(known[f])}")
        if not why:
            return fail(f"priorities[{i}].why is required — say what about that style is failing.")
        cell = (se.get("strata") or {}).get(f, {}).get(b, {})
        # the cell's numbers are copied from the measurement, never from the agent
        clean.append({"facet": f, "bin": b, "why": why,
                      "n": cell.get("n"), "n_img": cell.get("n_img"),
                      "recall": cell.get("recall")})

    doc = {"iter": it, "written_at": now_utc(), "analysis": analysis,
           "priorities": clean, "why": args.get("why", "")}
    run.style_diagnosis_path(it).parent.mkdir(parents=True, exist_ok=True)
    run.style_diagnosis_path(it).write_text(json.dumps(doc, indent=2))
    return ok({"accepted": True, "analysis_chars": len(analysis),
               "priorities": [f"{p['facet']}={p['bin']}" for p in clean],
               "written": str(run.style_diagnosis_path(it).name)})


@tool(
    "submit_style_diagnosis",
    "Submit the capture-style analysis: which photographic styles the detector is weakest on, why, "
    "and which are worth targeting in the next iteration's generated images. This steers ONLY the "
    "capture-style weighting; the scene-level feedback is submitted separately. Call ONCE.",
    {"analysis": str, "priorities": list, "why": str},
)
async def submit_style_diagnosis(args):
    run = current()
    return submit_style_diagnosis_core(run, run.current_iter, args)
