"""submit_image_diagnosis: the image agent's one write path (ImageFeedback).

The image agent looks at the real images the model failed worst on and returns two pieces of
prose: `scene_feedback` for the next iteration's scene writer and `style_feedback` for its style
writer (kept apart so camera language never reaches the scene text), plus the cases they rest on.
This validates the submission against the images the agent was shown (classification: the
confusion pairs, `file_name` being a pair's folder name) and writes
diagnosis_stage/outputs/image_diagnosis.json. On Claude (classification) the agent calls the tool;
on Qwen (detection, segmentation) the stage calls `submit_image_diagnosis_core` with its JSON.
"""
from __future__ import annotations

import json

from claude_agent_sdk import tool

from .common import current, fail, now_utc, ok

MIN_CHARS = 150


def submit_image_diagnosis_core(run, it: int, args: dict) -> dict:
    scene = (args.get("scene_feedback") or "").strip()
    style = (args.get("style_feedback") or "").strip()
    for name, val in (("scene_feedback", scene), ("style_feedback", style)):
        if len(val) < MIN_CHARS:
            return fail(f"{name} is {len(val)} chars; it is inserted verbatim into next "
                        f"iteration's prompts, so it must be substantive (>= {MIN_CHARS} chars of "
                        f"concrete, actionable guidance drawn from the images you were shown).")

    shown = {r["file_name"] for r in
             (run.read_json(run.image_eval_path(it), {}) or {}).get("worst", [])}
    cases = args.get("cases") or []
    if not isinstance(cases, list) or not cases:
        return fail("cases must be a non-empty list of {file_name, takeaway} objects — the images "
                    "your feedback is drawn from.")
    clean = []
    for i, c in enumerate(cases):
        if not isinstance(c, dict):
            return fail(f"cases[{i}] must be an object with file_name and takeaway.")
        fn = str(c.get("file_name", "")).strip()
        tw = str(c.get("takeaway", "")).strip()
        if shown and fn not in shown:
            return fail(f"cases[{i}].file_name={fn!r} was not among the images you were shown. "
                        f"Use one of the file names in the dossiers.")
        if not tw:
            return fail(f"cases[{i}].takeaway is required — what that image specifically taught.")
        clean.append({"file_name": fn, "takeaway": tw})

    doc = {"iter": it, "written_at": now_utc(),
           "scene_feedback": scene, "style_feedback": style,
           "cases": clean, "why": args.get("why", "")}
    run.image_diagnosis_path(it).parent.mkdir(parents=True, exist_ok=True)
    run.image_diagnosis_path(it).write_text(json.dumps(doc, indent=2))
    return ok({"accepted": True, "scene_chars": len(scene), "style_chars": len(style),
               "n_cases": len(clean), "written": str(run.image_diagnosis_path(it).name)})


@tool(
    "submit_image_diagnosis",
    "Submit the image-level diagnosis drawn from the worst-performing validation images: what "
    "kinds of SCENE the next iteration should generate (scene_feedback) and how those images "
    "should be CAPTURED (style_feedback). Call ONCE.",
    {"scene_feedback": str, "style_feedback": str, "cases": list, "why": str},
)
async def submit_image_diagnosis(args):
    run = current()
    return submit_image_diagnosis_core(run, run.current_iter, args)
