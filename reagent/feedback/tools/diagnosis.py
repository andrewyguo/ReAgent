"""submit_diagnosis: the diagnosis agent's one write path (Diagnose, V_D).

It takes the feedback that steers the next iteration's scene writer, the agent's memory entry for
this iteration, and its reasoning, and writes:

    diagnosis_stage/outputs/diagnosis.json   what the loop runs on: `feedback` is the next
                                             iteration's F_{t-1}; the file is the stage's resume
                                             marker
    diagnosis_stage/outputs/feedback.md      the same prose, for a reader and for later iterations'
                                             read_artifact (feedback_out.md)
    <run>/diagnosis_memory.yaml              one appended entry (never reverted on a backtrack)

It refuses until the agent has read this iteration's required artifact (the run's catalogue:
scenes.yaml, or classification's prompts.yaml), when the run requires that read
(`run.required_read`).
"""
from __future__ import annotations

import json

from claude_agent_sdk import tool

from . import artifacts
from .common import current, fail, now_utc, ok

VERDICTS = ("achieved", "right_direction", "no_effect", "regressed", "first_iteration")
MEM_KEYS = ("addressed", "outcome", "verdict", "strengths", "next_focus")
MIN_FEEDBACK_CHARS = 200


@tool(
    "submit_diagnosis",
    "Submit the diagnosis: the high-level feedback for the next iteration's prompt-authoring "
    "stage (inserted verbatim into its context — this is the ONLY thing steering what gets "
    "generated) and the structured memory entry for this iteration. Call ONCE.",
    {"feedback": str, "memory_entry": dict, "why": str},
)
async def submit_diagnosis(args):
    run = current()
    it = run.current_iter
    required = artifacts.catalogue(run).required_read
    if run.required_read and not artifacts.was_read(run, required, it):
        return fail(f"read {required} for iteration {it} before submitting: "
                    f"call read_artifact(name='{required}', iter={it}). Your "
                    f"feedback steers prompt authoring, so you must see what the last round of "
                    f"it actually produced before you judge whether it worked.")
    feedback = (args.get("feedback") or "").strip()
    if len(feedback) < MIN_FEEDBACK_CHARS:
        return fail(f"feedback is {len(feedback)} chars; it is the ONLY input to the next "
                    f"iteration's prompt authoring, so it must be substantive "
                    f"(>= {MIN_FEEDBACK_CHARS} chars of concrete, actionable guidance).")
    mem = args.get("memory_entry") or {}
    for k in MEM_KEYS:
        if not (mem.get(k) or "").strip():
            return fail(f"memory_entry.{k} is required ({'/'.join(MEM_KEYS)})")
    if mem["verdict"] not in VERDICTS:
        return fail("memory_entry.verdict must be one of " + "|".join(VERDICTS))
    return _persist(run, it, feedback, mem, args.get("why", ""))


def _persist(run, it: int, feedback: str, mem: dict, why: str) -> dict:
    diagnosis = {"iter": it, "written_at": now_utc(), "feedback": feedback,
                 "memory_entry": mem, "why": why}
    run.diagnosis_path(it).parent.mkdir(parents=True, exist_ok=True)
    run.diagnosis_path(it).write_text(json.dumps(diagnosis, indent=2))
    run.feedback_out_path(it).write_text(
        f"<!-- written by iter_{it} diagnosis_agent at {diagnosis['written_at']}. A RENDERING of "
        f"diagnosis.json['feedback'], which is what iter_{it + 1} actually reads; editing this "
        f"file changes nothing. -->\n\n"
        f"# Feedback out of iteration {it}\n\n{feedback}\n")
    with open(run.diagnosis_memory_path(), "a") as f:
        f.write(f"- iter: {it}\n")
        for k in MEM_KEYS:
            f.write(f"  {k}: {json.dumps(str(mem[k]))}\n")
        f.write("  backtracked: false\n")
    return ok({"accepted": True, "feedback_chars": len(feedback),
               "written": [str(run.feedback_out_path(it).name),
                           str(run.diagnosis_path(it).name)]})
