"""EXPAND: the generation plan and the detection resolution pool."""
from __future__ import annotations

import csv
import json

from reagent import config as C
from reagent.generation.plan import PLAN_FIELDS, GenerationPlan, expand, flux_dims
from reagent.prompts.prompt_set import PromptSet
from reagent.rundir import Run


def test_flux_dims_snap_to_the_grid():
    assert flux_dims(4000, 3000) == (1024, 768)
    assert flux_dims(640, 427) == (640, 432)
    assert flux_dims(100, 2000) == (256, 1024)


def prompt_set():
    return PromptSet([{"id": "p001s01", "scene_id": "p001", "style": "Grainy phone photo of",
                       "weight": 3, "text": "Grainy phone photo of a hall."},
                      {"id": "p002", "weight": 2, "text": "A kitchen."}])


def test_plan_rows_are_deterministic():
    pool = [(640, 480), (1024, 768)]
    a = GenerationPlan(3, prompt_set(), 5, pool, seed_key="run|iter3")
    b = GenerationPlan(3, prompt_set(), 5, pool, seed_key="run|iter3")
    rows = [a.row(i) for i in range(a.max_rows)]
    assert rows == [b.row(i) for i in range(b.max_rows)] and a.max_rows == 5 * 2 + 8
    assert rows[0]["cand_id"] == "i03_c00000" and rows[0]["seed"] == 3_000_000
    assert [r["overflow"] for r in rows[4:6]] == [False, True]
    assert {r["prompt_id"] for r in rows[:5]} == {"p001s01", "p002"}
    assert rows[1]["scene_id"] in ("p001", "p002")


def test_expand_writes_the_plan_once(tmp_path):
    data = tmp_path / "data" / "object365" / "fire_extinguisher" / "splits"
    data.mkdir(parents=True)
    (data / "fold_0050_gt.json").write_text(json.dumps(
        {"images": [{"id": 1, "width": 4000, "height": 3000}, {"id": 2, "width": 640, "height": 427}],
         "annotations": [], "categories": []}))
    run = Run(C.resolve("fire_extinguisher", 50), tmp_path / "run", tmp_path / "data")
    assert sorted(run.task.resolution_pool(run)) == [(640, 432), (1024, 768)]
    run.ensure_stage_dirs(1)
    expand(run, 1, prompt_set())
    with open(run.generation_plan_path(1)) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 250 and list(rows[0]) == PLAN_FIELDS
    assert {(r["width"], r["height"]) for r in rows} <= {("640", "432"), ("1024", "768")}
