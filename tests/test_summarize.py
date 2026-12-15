"""scripts/summarize.py's reading rules (reagent/summarize.py) on synthetic runs."""
from __future__ import annotations

import json
import statistics

import pytest
import yaml

from reagent import experiments as E
from reagent import summarize as S
from reagent.summarize import Row


def rows(*spec):
    """rows((iter, pool, heldout), ...)"""
    return [Row(i, p, None, h) for i, p, h in spec]


def test_at_iter_and_last():
    r = rows((1, 250, 0.1), (2, 500, 0.3), (3, 750, 0.2))
    assert S.at_iter(r, 2) == 0.3 and S.at_iter(r, 9) is None
    assert S.last(r) == 0.2
    assert S.last(rows((1, 250, None))) is None


def test_best_so_far_carries_a_short_run_and_counts_who_reached():
    r = rows((1, 250, 0.1), (2, 500, 0.3), (3, 740, 0.2))
    assert S.best_so_far(r, [250, 500, 750, 1000]) == [(0.1, True), (0.3, True), (0.3, False), (0.3, False)]
    assert S.best_so_far(rows((1, 500, 0.4)), [250]) == [(None, True)]


def test_window_takes_the_largest_pool_in_each_window():
    r = rows((1, 250, 0.1), (2, 500, 0.2), (3, 1000, 0.3), (4, 1400, 0.4), (5, 2600, 0.5))
    assert S.window(r, [500, 1500, 2500]) == [0.2, 0.4, None]
    # two iterations at one pool: the larger score (the paper's max over (pool, score))
    assert S.window(rows((1, 500, 0.2), (2, 500, 0.6)), [500]) == [0.6]


def test_snap_series_never_puts_two_iterations_on_one_point():
    grid = S.pool_grid([{"start": 250, "stop": 2500, "step": 250}])
    r = rows((1, 250, 0.1), (2, 500, 0.2), (8, 1873, 0.3), (9, 2123, 0.4), (10, 2373, 0.5))
    assert S.snap_series(r, grid) == {250: 0.1, 500: 0.2, 1750: 0.3, 2000: 0.4, 2250: 0.5}
    r = rows((1, 1860, 0.3), (2, 1870, 0.4))           # both nearest 1750: the second moves up
    assert S.snap_series(r, grid) == {1750: 0.3, 2000: 0.4}
    assert S.snap_series(rows((1, 2490, 0.1), (2, 2495, 0.2)), grid) == {2500: 0.1}   # past the end


def test_pool_grid_and_within_class_sd():
    assert S.pool_grid([{"start": 250, "stop": 750, "step": 250}, {"start": 1000, "stop": 2000, "step": 500}]) \
        == [250, 500, 750, 1000, 1500, 2000]
    g = {"a": [1.0, 3.0], "b": [2.0, 2.0, 2.0], "c": [5.0]}
    assert S.within_class_sd(g) == pytest.approx(((1.0 + 0.0) / 2) ** 0.5)


def test_cell_and_fmt():
    assert S.fmt(S.cell([])) == "--"
    assert S.fmt(S.cell([101.94])) == "101.9"
    c = S.cell([100.0, 110.0])
    assert S.fmt(c) == "105.0 ± 5.0" and c["n"] == 2
    assert S.fmt({**S.cell([99.0, 101.0]), "anchor": "35.4 mAP"}) == "100.0 [35.4 mAP]"


def _world(tmp_path):
    """A two-class detection world: groups `main` (real_n 50, seeds 0-1) and `ext` (continues
    main), a Real baseline per class, and a tables.yaml with one artifact per kind."""
    cfgs = tmp_path / "experiments.yaml"
    cfgs.write_text(yaml.safe_dump({
        "groups": {
            "main": {"classes": ["fire_extinguisher", "helicopter"], "real_n": [50], "seeds": [0, 1]},
            "ext": {"classes": ["fire_extinguisher", "helicopter"], "real_n": [50], "seeds": [0, 1],
                    "continues": "main", "steps": [{"from_iter": 3, "set": ["budget.images_per_iter=500"]}]},
        },
        "real_baseline": [{"classes": ["fire_extinguisher", "helicopter"], "real_n": [50, 500], "folds": 2}],
    }))
    tables = tmp_path / "tables.yaml"
    tables.write_text(yaml.safe_dump({
        "reference": 500,
        "tasks": {"detection": {"label": "Det.", "metric_key": "AP", "unit": "mAP"}},
        "artifacts": {
            "t1": {"kind": "table", "columns": {"real_n": [50]}, "read": {"rule": "at_iter", "iter": 2},
                   "rows": {"Real": {"real": True}, "Ours": {"groups": ["main"]}}},
            "t3": {"kind": "table", "columns": {"real_n": [50]}, "read": {"rule": "last"},
                   "rows": {"Ours": {"groups": ["main"]}}},
            "t2": {"kind": "table", "columns": {"images": [500, 1000]}, "read": {"rule": "window", "require_all": True},
                   "rows": {"Ours": {"groups": ["ext"]}}},
            "hm": {"kind": "grid", "real_n": [50], "read": {"rule": "best_so_far", "start": 250, "step": 250, "count": 3},
                   "rows": {"Ours": {"groups": ["main"]}}},
            "cv": {"kind": "curves", "read": {"rule": "curve", "grid": [{"start": 250, "stop": 1000, "step": 250}],
                                              "min_pool": 500, "require_all": True},
                   "rows": {"Real": {"real": True, "real_n": [50, 500]}, "Ours": {"groups": ["ext"]}}},
        }}))
    runs, real = tmp_path / "runs", tmp_path / "real"
    refs = {"fire_extinguisher": (0.40, 0.44), "helicopter": (0.20, 0.30)}      # folds at 500
    for cls, (a, b) in refs.items():
        (real / cls).mkdir(parents=True)
        (real / cls / "real_baseline.json").write_text(json.dumps({"budgets": {
            "50": {"folds": {"0": {"heldout": a / 2}, "1": {"heldout": b / 2}}, "n_folds": 2},
            "500": {"folds": {"0": {"heldout": a}, "1": {"heldout": b}}, "n_folds": 2}}}))

    def write(run_id, traj):
        for it, pool, ho in traj:
            d = runs / run_id / "runs" / f"iter_{it}"
            d.mkdir(parents=True)
            (d / "summary.yaml").write_text(yaml.safe_dump({"iter": it, "pool": {"n_train": pool},
                                                            "heldout": {"AP": ho}}))
    for cls in refs:
        for s in (0, 1):
            base = [(1, 250, 0.10 + s / 100), (2, 500, 0.21 + s / 100)]
            write(f"main/{cls}/fold0050_r{s}", base)
            write(f"ext/{cls}/fold0050_r{s}", base + [(3, 1000, 0.30 + s / 100)] * (cls == "fire_extinguisher" or s == 0))
    return runs, real, tables, cfgs


def test_summarize_end_to_end(tmp_path):
    runs, real, tables, cfgs = _world(tmp_path)
    res = S.summarize(runs, real, tables_path=tables, experiments_path=cfgs)
    ref = {"fire_extinguisher": 0.42, "helicopter": 0.25}
    det = res["t1"]["data"]["detection"]
    want = [100 * v / ref[c] for c in ref for v in (0.21, 0.22)]
    assert det["Ours"][50]["mean"] == pytest.approx(statistics.mean(want))
    assert det["Ours"][50]["std"] == pytest.approx(statistics.pstdev(want))
    real_want = [100 * v / ref["fire_extinguisher"] for v in (0.20, 0.22)] + \
                [100 * v / ref["helicopter"] for v in (0.10, 0.15)]
    assert det["Real"][50]["mean"] == pytest.approx(statistics.mean(real_want))
    assert "anchor" not in det["Real"][50]
    # window + require_all: helicopter r1 has no iteration in (500, 1000], so the cell is blank
    t2 = res["t2"]["data"]["detection"]["Ours"]
    assert t2[500]["n"] == 4 and t2[1000]["n"] == 0
    assert any("only 3 of 4" in n for n in res["t2"]["notes"])
    # best so far: x=750 carries the 500 value (no run reached 750)
    hm = res["hm"]["data"]["detection"]["Ours"]
    assert hm[(50, 750)]["mean"] == pytest.approx(hm[(50, 500)]["mean"]) and hm[(50, 750)]["n_reached"] == 0
    assert hm[(50, 500)]["n_reached"] == 4
    # curves: from min_pool, 1000 dropped (not every run reaches it); Real at both sizes
    cv = res["cv"]["data"]["detection"]
    assert list(cv["Ours"]) == [500] and set(cv["Real"]) == {50, 500}
    assert cv["Real"][500]["mean"] == pytest.approx(100.0)
    md = S.render_markdown(res, S.load_spec(tables))
    assert "## t1" in md and "| Ours |" in md
    written = S.write_csv(res, tmp_path / "out")
    assert {p.name for p in written} == {"t1.csv", "t3.csv", "t2.csv", "hm.csv", "cv.csv"}


def test_missing_runs_and_real_are_listed_not_fatal(tmp_path):
    runs, real, tables, cfgs = _world(tmp_path)
    import shutil
    shutil.rmtree(runs / "main" / "helicopter")
    shutil.rmtree(real / "helicopter")
    res = S.summarize(runs, real, tables_path=tables, experiments_path=cfgs, labels=["t1"])
    assert res["t1"]["data"]["detection"]["Ours"][50]["n"] == 2
    miss = res["t1"]["missing"]
    assert any("main/helicopter/fold0050_r0" in m for m in miss)
    assert any("Real baseline of helicopter" in m for m in miss)


def test_shipped_tables_name_known_groups_and_metric_keys():
    spec = S.load_spec()
    groups = set(E.load()["groups"])
    for label, art in spec["artifacts"].items():
        assert art["kind"] in S.KINDS, label
        for name, row in art["rows"].items():
            assert row.get("real") or set(row["groups"]) <= groups, (label, name)
    from reagent.tasks.classification import text as ct
    from reagent.tasks.detection import text as dt
    from reagent.tasks.segmentation import text as st
    keys = {"detection": dt.SUMMARY_KEY, "segmentation": st.SUMMARY_KEY, "classification": ct.SUMMARY_KEY}
    assert {t: v["metric_key"] for t, v in spec["tasks"].items()} == keys


def test_run_tokens_reads_planning_and_usage(tmp_path):
    for it, n in ((1, 200), (2, 220)):
        d = tmp_path / "runs" / f"iter_{it}" / "generate_stage" / "intermediate" / "1_prompts"
        d.mkdir(parents=True)
        (d / "planning.yaml").write_text(yaml.safe_dump({"n_prompts_after_styles": n}))
    lines = [{"iter": 1, "component": "prompt_authoring", "completion_tokens": 5000},
             {"iter": 1, "component": "style_writing", "completion_tokens": 1000},
             {"iter": 1, "component": "vlm_instrument", "completion_tokens": 99999},
             {"iter": 2, "component": "prompt_authoring", "completion_tokens": 7000}]
    (tmp_path / "llm_usage.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    st = S.run_tokens(tmp_path, {"prompt_authoring", "style_writing"})
    assert st == {"unique": 210, "out": 6500, "n_iters": 2}
