"""Continuing a run with other settings (scripts/run.py --extend): the recorded history, which
commands resume an extended run, and what is refused."""
from __future__ import annotations

import pytest
import yaml

from reagent import config as C
from reagent.rundir import Run

BASE = ["budget.images_per_iter=12", "budget.target_images=null", "budget.max_iters=2"]
STEP1 = BASE + ["budget.images_per_iter=24", "budget.max_iters=3"]
STEP2 = STEP1 + ["budget.max_iters=4", "training.patience_floor=50"]


def cfg(sets, seed_key=None, **kw):
    return C.resolve("fire_extinguisher", 50, sets=list(sets), seed_key=seed_key, **kw)


def finish_iters(out, n):
    """Pretend iterations 1..n ran to completion (summary.yaml marks a complete iteration)."""
    for i in range(1, n + 1):
        d = out / "runs" / f"iter_{i}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "summary.yaml").write_text(f"iter: {i}\n")


def test_diff_and_apply_round_trip():
    a, b = cfg(BASE), cfg(STEP1, seed_key="ext/fe")
    ch = C.config_diff(a, b)
    assert ch == {"budget.images_per_iter": {"old": 12, "new": 24},
                  "budget.max_iters": {"old": 2, "new": 3},
                  "run.seed_key": {"old": "fire_extinguisher/fold0050_r0", "new": "ext/fe"}}
    assert C.method_part(C.apply_changes(a, ch)) == C.method_part(b)
    # server addresses and the overlay/--set provenance are not settings
    moved = cfg(BASE + ["servers.llm_url=http://elsewhere:1"])
    assert C.config_diff(a, moved) == {}
    # a setting present on one side only
    c = C.apply_changes(a, {"diagnosis.qwen_model": {"new": "q"}})
    assert C.config_diff(a, c) == {"diagnosis.qwen_model": {"new": "q"}}
    assert C.method_part(C.apply_changes(c, {"diagnosis.qwen_model": {"old": "q"}})) == C.method_part(a)


def test_extend_records_history_and_resumes_from_any_command(tmp_path):
    out = tmp_path / "run"
    run = Run.create(cfg(BASE), out, tmp_path / "data")
    sha0 = run.config_stamp()["sha256"]
    finish_iters(out, 2)
    ext = Run.extend(cfg(STEP1, seed_key="ext/fe"), out, tmp_path / "data", command=["x"])
    assert ext.n_images == 24 and ext.seed_key == "ext/fe"
    hist = C.load_history(out)
    assert len(hist) == 1 and hist[0]["from_iter"] == 3 and hist[0]["config_sha256_before"] == sha0
    assert set(hist[0]["changes"]) == {"budget.images_per_iter", "budget.max_iters", "run.seed_key"}
    saved = yaml.safe_load((out / "config.yaml").read_text())
    assert saved["budget"]["images_per_iter"] == 24 and saved["run"]["seed_key"] == "ext/fe"
    assert ext.config_stamp() == {"sha256": C.config_sha(saved), "extensions": 1}
    # the original command resumes it, with the extended settings (and its own server address)
    again = Run.create(cfg(BASE + ["servers.llm_url=http://moved:9"]), out, tmp_path / "data")
    assert again.n_images == 24 and again.seed_key == "ext/fe" and again.llm_url == "http://moved:9"
    # so does the extension's own command
    assert Run.create(cfg(STEP1, seed_key="ext/fe"), out, tmp_path / "data").n_images == 24


def test_a_second_extension_and_every_command_in_between(tmp_path):
    out = tmp_path / "run"
    Run.create(cfg(BASE), out)
    finish_iters(out, 2)
    Run.extend(cfg(STEP1, seed_key="ext/fe"), out)
    finish_iters(out, 3)
    Run.extend(cfg(STEP2, seed_key="ext/fe"), out)
    hist = C.load_history(out)
    assert [h["from_iter"] for h in hist] == [3, 4]
    assert set(hist[1]["changes"]) == {"budget.max_iters", "training.patience_floor"}
    for sets, key in ((BASE, None), (STEP1, "ext/fe"), (STEP2, "ext/fe")):
        r = Run.create(cfg(sets, seed_key=key), out)
        assert r.cfg["budget"]["max_iters"] == 4 and r.cfg["training"]["patience_floor"] == 50


def test_other_changes_are_still_refused(tmp_path):
    out = tmp_path / "run"
    Run.create(cfg(BASE), out)
    finish_iters(out, 2)
    Run.extend(cfg(STEP1, seed_key="ext/fe"), out)
    with pytest.raises(C.ConfigError, match="prompts.temperature"):
        Run.create(cfg(BASE + ["prompts.temperature=0.5"]), out)
    with pytest.raises(C.ConfigError, match="different run"):
        Run.create(cfg(STEP1), out)                 # the extension without its seed key
    with pytest.raises(C.ConfigError, match="images_per_iter"):   # the history never overrides
        Run.create(cfg(STEP1 + ["budget.images_per_iter=36"], seed_key="ext/fe"), out)
    with pytest.raises(C.ConfigError, match="images_per_iter"):
        Run.create(cfg(BASE + ["budget.images_per_iter=36"]), out)


def test_extend_refusals(tmp_path):
    out = tmp_path / "run"
    with pytest.raises(C.ConfigError, match="no complete iteration"):
        Run.extend(cfg(STEP1), out)
    Run.create(cfg(BASE), out)
    with pytest.raises(C.ConfigError, match="no complete iteration"):
        Run.extend(cfg(STEP1), out)
    finish_iters(out, 2)
    (out / "runs" / "iter_3").mkdir()               # iteration 3 started, not finished
    with pytest.raises(C.ConfigError, match="iteration 3 .* half done"):
        Run.extend(cfg(STEP1), out)
    (out / "runs" / "iter_3").rmdir()
    with pytest.raises(C.ConfigError, match="nothing to extend"):
        Run.extend(cfg(BASE + ["servers.flux_url=http://moved:1"]), out)
    with pytest.raises(C.ConfigError, match="identity"):
        Run.extend(C.resolve("fire_extinguisher", 100, sets=STEP1), out)
    with pytest.raises(C.ConfigError, match="identity"):
        Run.extend(cfg(STEP1, seed=1), out)
    assert C.load_history(out) == []
