"""The loop's own logic: the pool verdict, the backtrack note, the history and the reports."""
from __future__ import annotations

import yaml

from reagent import config as C
from reagent import loop as L
from reagent.rundir import Run


def _run(tmp_path, *sets) -> Run:
    run = Run(C.resolve("fire_extinguisher", 50, sets=list(sets)), tmp_path / "run", tmp_path / "data")
    run.out.mkdir(parents=True)
    return run


def test_every_iteration_is_kept_at_the_paper_tolerance(tmp_path):
    run = _run(tmp_path)
    assert L.accept_or_reject(run, 1, 0.30, 250)["decision"] == "accept"
    assert L.accept_or_reject(run, 2, 0.35, 500)["decision"] == "accept"
    v = L.accept_or_reject(run, 3, 0.10, 750)
    assert v["decision"] == "accept_flat" and "The bar stays at 0.35" in v["reason"]
    s = run.load_pool_state()
    assert s["accepted_val_AP"] == 0.35 and s["bar_set_at_iter"] == 2 and s["accepted_iters"] == [1, 2, 3]
    assert s["accepted_n_images"] == 750
    assert L.accept_or_reject(run, 3, 0.99, 750)["skipped"] is True        # idempotent


def test_a_strict_tolerance_puts_an_iteration_on_probation_and_drops_it(tmp_path):
    run = _run(tmp_path, "pool.accept_tolerance=0.01", "pool.backtrack_patience=1")
    L.accept_or_reject(run, 1, 0.30, 250)
    v = L.accept_or_reject(run, 2, 0.20, 500)
    assert v["decision"] == "reject" and v["dropped"] == [2] and v["next_pool_iters"] == [1]
    L.note_backtrack(run, 2, v)
    assert run.diagnosis_memory_path().read_text().startswith("# BACKTRACK at iter 2: pool reverted")
    assert run.pool_iters(3) == [1, 3]


def test_history_and_reports(tmp_path):
    run = _run(tmp_path)
    for it, ap in ((1, 0.3), (2, 0.4)):
        run.run_dir(it).mkdir(parents=True)
        run.summary_path(it).write_text(yaml.safe_dump({"iter": it, "val": {"AP": ap}, "heldout": {"AP": ap - 0.1}}))
        L.append_run_md(run, it, {"n_generated": 12, "train_images": 12, "annotation_rate": 1.0,
                                  "n_train": 12 * it, "val_AP": ap, "heldout_AP": ap - 0.1,
                                  "pool_decision": "accept", "is_new_best": True})
    h = L.read_history(run)
    assert h["best_so_far"] == {"iter": 2, "val_AP": 0.4, "heldout_AP": 0.30000000000000004}
    md = (run.out / "RUN.md").read_text()
    assert md.startswith("# Run rollup (fire_extinguisher, real_n 50)") and md.count("| 2 |") == 2
    t = L.StageTimer(run.timings_path(1))
    t.mark("train", 12.345)
    assert yaml.safe_load(run.timings_path(1).read_text()) == {"train": 12.3}
