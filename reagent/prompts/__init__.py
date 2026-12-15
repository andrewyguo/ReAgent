"""ConstructPrompts (Algorithm 1): P_t from the previous iteration's feedback F_{t-1}.

    feedback_for(run, it)                         F_{t-1}: what iteration `it` is told
    construct_prompts(run, it, feedback, n)       scenes (+ capture styles) -> 1_prompts/prompts.yaml
"""
from __future__ import annotations

from .scenes import construct_prompts


def feedback_for(run, it: int) -> str:
    """The feedback that steers iteration `it`: the previous iteration's diagnosis
    (`diagnosis.json["feedback"]`), or "" on iteration 1."""
    if it <= 1:
        return ""
    prev = run.read_json(run.diagnosis_path(it - 1))
    if not prev:
        raise RuntimeError(f"[plan] iter {it}: no diagnosis.json from iter {it - 1} at "
                           f"{run.diagnosis_path(it - 1)}: nothing to steer the scene writer with")
    return prev.get("feedback", "")


__all__ = ["construct_prompts", "feedback_for"]
