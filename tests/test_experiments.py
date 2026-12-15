"""The paper's experiment list (configs/paper/experiments.yaml) and scripts/sweep.py's planning."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

from reagent import config as C
from reagent import experiments as E

REPO = Path(__file__).resolve().parents[1]


def _sweep():
    spec = importlib.util.spec_from_file_location("sweep", REPO / "scripts" / "sweep.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_list_holds_the_papers_480_runs():
    runs = E.runs()
    assert len(runs) == 480
    assert sum(r.task == "classification" for r in runs) == 66
    assert len({r.id for r in runs}) == 480
    # base runs come before the extensions that copy them
    first_ext = next(i for i, r in enumerate(runs) if r.is_extension)
    assert all(r.is_extension for r in runs[first_ext:])


def test_filters_and_budget_qualifiers():
    assert len(E.runs(groups=["main"])) == 72
    assert len(E.runs(used_by=["tab:ablation_3"])) == 396
    diag = E.runs(used_by=["tab:diagnosis_agent"])
    assert len(diag) == 54 and {r.real_n for r in diag} == {50}       # main's fold-50 column only
    assert {r.group for r in E.runs(used_by=["tab:perf_vs_syn_images_500"], tasks=["classification"])} == \
        {"cls_main", "cls_ext_fold0500"}
    assert all(r.real_n == 500 for r in E.runs(groups=["cls_main"], used_by=["tab:perf_vs_syn_images_500"]))
    assert len(E.runs(classes=["chair"], real_n=[50], seeds=[0])) == 9


def test_an_extension_continues_its_main_run_in_steps():
    r = next(x for x in E.runs(groups=["ext_fold0500"]) if x.cls == "helicopter" and x.seed == 1)
    assert r.continues == "main/helicopter/fold0500_r1"
    assert r.seed_key == "main_results_od31/helicopter/fold0500_r1"            # iterations 1-10
    assert [s.from_iter for s in r.steps] == [11, 16]
    assert r.steps[0].seed_key == "main_extended/helicopter/fold0500_r1"
    assert "budget.max_iters=19" in r.steps[1].sets                             # detection to 19
    seg = next(x for x in E.runs(groups=["ext_fold0500"]) if x.cls == "lamp")
    assert "budget.max_iters=17" in seg.steps[1].sets                           # segmentation to 17
    f50 = next(x for x in E.runs(groups=["ext_fold0050"]) if x.cls == "chair")
    assert "training.patience_floor=50" in f50.steps[0].sets


def test_seed_key_overrides_and_run_args():
    r = next(x for x in E.runs(groups=["plus_if"]) if x.id == "plus_if/painting/fold0250_r1")
    assert r.seed_key == "ablations/no_distribution_matching/painting/fold0250_r2"
    assert r.run_args() == ["--class", "painting", "--real-n", "250", "--seed", "1", "--ablate", "no_df",
                            "--seed-key", r.seed_key]
    cls = E.runs(groups=["cls_no_fb"])[0]
    assert cls.seed_key is None and "--seed-key" not in cls.run_args()


@pytest.mark.parametrize("group", ["main", "no_fb_seg", "qwen_diagnosis", "cls_plus_rf", "cls_ext_fold0500"])
def test_every_group_resolves(group):
    for r in E.runs(groups=[group])[:3]:
        sets = list(r.sets) + [s for st in r.steps for s in st.sets]
        cfg = C.resolve(r.cls, r.real_n, seed=r.seed, ablations=list(r.ablate), sets=sets, seed_key=r.seed_key)
        assert cfg["run"]["class"] == r.cls


def _write(tmp_path, groups):
    p = tmp_path / "experiments.yaml"
    p.write_text(yaml.safe_dump({"groups": groups}))
    return p


def test_list_errors(tmp_path):
    g = {"classes": ["chair"], "real_n": [50], "seeds": [0]}
    with pytest.raises(E.ExperimentError, match="unknown group"):
        E.runs(_write(tmp_path, {"x": {**g, "continues": "nope", "steps": [{"from_iter": 11}]}}))
    with pytest.raises(E.ExperimentError, match="no steps"):
        E.runs(_write(tmp_path, {"a": g, "x": {**g, "continues": "a"}}))
    with pytest.raises(E.ExperimentError, match="non-empty"):
        E.runs(_write(tmp_path, {"a": {**g, "seeds": []}}))
    with pytest.raises(E.ExperimentError, match="only in its steps"):
        E.runs(_write(tmp_path, {"a": g, "x": {**g, "ablate": ["no_df"], "continues": "a",
                                               "steps": [{"from_iter": 11}]}}))
    with pytest.raises(E.ExperimentError, match="itself an extension"):
        E.runs(_write(tmp_path, {"a": g, "b": {**g, "continues": "a", "steps": [{"from_iter": 2}]},
                                 "c": {**g, "continues": "b", "steps": [{"from_iter": 3}]}}))


def _iters(out: Path, n: int):
    for i in range(1, n + 1):
        (out / "runs" / f"iter_{i}").mkdir(parents=True, exist_ok=True)
        (out / "runs" / f"iter_{i}" / "summary.yaml").write_text("iter: %d\n" % i)
    (out / "config.yaml").write_text("{}\n")


def test_sweep_plans_runs_and_extension_steps(tmp_path):
    S = _sweep()
    a = S.parse_args(["--runs", str(tmp_path)])
    main = E.runs(groups=["main"], classes=["chair"], real_n=[500], seeds=[0])[0]
    ext = E.runs(groups=["ext_fold0500"], classes=["chair"], seeds=[0])[0]
    state, acts = S.plan(main, a)
    assert state == "new" and len(acts) == 1 and "--out" in acts[0]
    state, acts = S.plan(ext, a)
    assert acts[0][0] == "copy" and len(acts) == 3                     # copy, then one --extend per step
    assert "--extend" in acts[1] and "budget.images_per_iter=500" in acts[1]
    # step 2's command carries step 1's settings too (a later value wins) and the latest seed key
    s2 = acts[2]
    assert s2.index("budget.images_per_iter=500") < s2.index("budget.images_per_iter=1000")
    assert "budget.target_images=null" in s2 and s2.count("--seed-key") == 1
    assert s2[s2.index("--seed-key") + 1] == "main_extended/chair/fold0500_r0"
    # the base run must have completed exactly the iterations the extension continues
    base = tmp_path / main.id
    _iters(base, 9)
    with pytest.raises(RuntimeError, match="not completed iteration 10"):
        S.copy_base(base, tmp_path / ext.id, ext.steps[0])
    _iters(base, 10)
    S.copy_base(base, tmp_path / ext.id, ext.steps[0])
    assert S.iterations_done(tmp_path / ext.id) == 10
    # one step begun: finish it with a plain re-run, then extend with the next
    (tmp_path / ext.id / S.HISTORY).write_text(yaml.safe_dump([{"from_iter": 11}]))
    state, acts = S.plan(ext, a)
    assert "1 of 2 steps" in state and "--extend" not in acts[0] and "--extend" in acts[1] and len(acts) == 2
    assert "budget.max_iters=15" in acts[0] and "main_extended/chair/fold0500_r0" in acts[0]
