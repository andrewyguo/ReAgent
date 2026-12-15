"""Feedback evidence shared by the tasks (each task's own is in reagent/tasks/<task>/evidence.py)."""
from __future__ import annotations

import json
from pathlib import Path

from ..properties.reference import MULTI, facet_bins


def examples_for(cells: list, ref: dict, k: int = 4) -> dict:
    """{"facet=bin": [capture description, ...]}: up to k real descriptions of val images in each
    cell, in file-name order (deterministic)."""
    out = {}
    for c in cells:
        picks = []
        for fn in sorted(ref["by_file"]):
            ans = ref["by_file"][fn]
            if c["bin"] in facet_bins(ans, c["facet"]):
                sp = (ans.get("style_prompt") or "").strip()
                if sp:
                    picks.append(sp)
            if len(picks) >= k:
                break
        out[f"{c['facet']}={c['bin']}"] = picks
    return out


def write_style_eval(path: Path, it: int, strata: dict, overall: float | None, ref: dict,
                     cells: list, examples: dict, overall_key: str) -> dict:
    """style_eval.json: the style strata, the weakest cells and their examples. `overall_key` names
    the overall the cells are measured against (overall_recall, overall_iou)."""
    doc = {"iter": it, overall_key: overall,
           "reference": ref["meta"], "n_joined": ref["n_joined"],
           "multi_select_facets": list(MULTI),
           "strata": strata, "weakest_cells": cells, "cell_examples": examples}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(doc, indent=2))
    return doc

