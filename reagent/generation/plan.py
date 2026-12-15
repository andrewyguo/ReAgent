"""EXPAND: which image comes from which prompt, at which seed and size, decided before anything is
generated and written to `2_expand/generation_plan.csv`.

The plan is a pure function of (iteration, prompts.yaml, seed key), so a resumed run derives the
same plan and the CSV is a record rather than state. Its first `n_images` rows are the intent;
`row()` extends past them for the overflow rows a FLUX failure consumes, which are appended to the
CSV as they are used, flagged `overflow`.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

FLUX_MULTIPLE, FLUX_MAX_SIDE, FLUX_MIN_SIDE = 16, 1024, 256
OVERFLOW_FACTOR, OVERFLOW_SLACK = 2, 8
PLAN_FIELDS = ["cand_id", "prompt_id", "scene_id", "style", "seed", "width", "height", "overflow"]
CLASS_FIELD = "cls"                 # a multi-class task's plan also says which class each row is for


def flux_dims(w, h, max_side=FLUX_MAX_SIDE):
    """A real image's size, scaled down to at most `max_side` and snapped to klein's 16 px grid."""
    scale = min(1.0, max_side / max(w, h))

    def snap(x):
        return max(FLUX_MIN_SIDE, int(round(x * scale / FLUX_MULTIPLE)) * FLUX_MULTIPLE)
    return snap(w), snap(h)


class GenerationPlan:
    def __init__(self, it: int, prompt_set, n_images: int, res_pool: list, seed_key: str,
                 fields: list = PLAN_FIELDS):
        self.it = it
        self.fields = list(fields)
        self.n_images = int(n_images)
        self.max_rows = self.n_images * OVERFLOW_FACTOR + OVERFLOW_SLACK
        self._order = prompt_set.generation_order(self.max_rows, seed=seed_key)
        self._res_pool = res_pool

    def row(self, counter: int) -> dict:
        entry = self._order[counter % len(self._order)]
        w, h = random.Random(f"{self.it}|{counter}").choice(self._res_pool)
        return {"cand_id": f"i{self.it:02d}_c{counter:05d}",
                "prompt_id": entry["id"],
                "scene_id": entry.get("scene_id") or entry["id"],
                "style": entry.get("style", ""),
                "prompt": entry["text"],
                "cls": entry.get("cls", ""),
                "seed": 1_000_000 * self.it + counter,
                "width": w, "height": h,
                "overflow": counter >= self.n_images}

    def write(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=self.fields, extrasaction="ignore")
            wr.writeheader()
            for i in range(self.n_images):
                wr.writerow(self.row(i))

    @staticmethod
    def append_overflow(path: Path, rows: list, fields: list = PLAN_FIELDS) -> None:
        if not rows:
            return
        with open(path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields, extrasaction="ignore").writerows(rows)


def plan_fields(run) -> list:
    return PLAN_FIELDS + [CLASS_FIELD] if run.task.multi_class else PLAN_FIELDS


def expand(run, it: int, prompt_set) -> GenerationPlan:
    """Task 2 (EXPAND): the plan for iteration `it`, written to 2_expand/ unless already there."""
    plan = GenerationPlan(it, prompt_set, run.n_images, run.task.resolution_pool(run),
                          seed_key=f"{run.seed_key}|iter{it}", fields=plan_fields(run))
    path = run.generation_plan_path(it)
    if not path.exists():
        plan.write(path)
    print(f"[expand] iter {it}: {run.n_images} images over {len(prompt_set)} prompts "
          f"({prompt_set.n_scenes} scenes) -> {path.name}", flush=True)
    return plan
