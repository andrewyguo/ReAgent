"""The pool verdict (accept_or_reject), ported from the paper harness's tests of the same rules:
the bar is the last ACCEPTED pool's val AP and only ever rises, probation and rejection follow
`pool.backtrack_patience`, `pool.accept_tolerance` keeps near-misses without moving the bar, and
`accepted_n_images` (what `budget.target_images` polls) counts only confirmed images."""
from __future__ import annotations

import json

from reagent import config as C
from reagent.loop import accept_or_reject
from reagent.rundir import Run


def _run(tmp_path, tol=0.0, patience=1) -> Run:
    run = Run(C.resolve("fire_extinguisher", 50, sets=[f"pool.accept_tolerance={tol}",
                                                        f"pool.backtrack_patience={patience}"]),
              tmp_path / "run", tmp_path / "data")
    run.out.mkdir(parents=True)
    return run


def test_first_iteration_always_accepted(tmp_path):
    run = _run(tmp_path)
    assert accept_or_reject(run, 1, 0.3702, 300)["decision"] == "accept"
    s = run.load_pool_state()
    assert s["accepted_val_AP"] == 0.3702 and s["accepted_iters"] == [1]


def test_bar_is_last_accepted_not_last_iteration(tmp_path):
    run = _run(tmp_path)
    accept_or_reject(run, 1, 0.3702, 300)
    assert accept_or_reject(run, 2, 0.3655, 600)["decision"] == "reject"
    assert run.load_pool_state()["accepted_iters"] == [1]
    assert accept_or_reject(run, 3, 0.3660, 600)["decision"] == "reject"     # vs 0.3702, not 0.3655
    assert run.load_pool_state()["accepted_val_AP"] == 0.3702
    assert accept_or_reject(run, 4, 0.3981, 600)["decision"] == "accept"
    assert run.load_pool_state()["accepted_iters"] == [1, 4]


def test_accepted_chain_is_monotone(tmp_path):
    run = _run(tmp_path)
    for it, ap in [(1, 0.30), (2, 0.25), (3, 0.40), (4, 0.35), (5, 0.45)]:
        accept_or_reject(run, it, ap, 100 * it)
    s = run.load_pool_state()
    assert [h["val_AP"] for h in s["history"] if h["decision"] == "accept"] == [0.30, 0.40, 0.45]
    assert s["accepted_iters"] == [1, 3, 5]


def test_patience_zero_never_rejects(tmp_path):
    run = _run(tmp_path, patience=0)
    assert all(accept_or_reject(run, it, ap, 100)["decision"] == "accept"
               for it, ap in [(1, 0.30), (2, 0.10), (3, 0.05)])
    s = run.load_pool_state()
    assert s["accepted_iters"] == [1, 2, 3] and s["accepted_val_AP"] == 0.30


def test_patience_two_holds_then_drops_together(tmp_path):
    run = _run(tmp_path, patience=2)
    accept_or_reject(run, 1, 0.40, 300)
    v2 = accept_or_reject(run, 2, 0.38, 600)
    assert v2["decision"] == "probation" and run.load_pool_state()["provisional_iters"] == [2]
    assert run.pool_iters(3) == [1, 2, 3]                  # a probationary iteration still trains
    v3 = accept_or_reject(run, 3, 0.39, 900)
    assert v3["decision"] == "reject" and v3["dropped"] == [2, 3]
    assert run.load_pool_state()["accepted_iters"] == [1]


def test_probation_clears_on_a_win(tmp_path):
    run = _run(tmp_path, patience=3)
    accept_or_reject(run, 1, 0.40, 300)
    accept_or_reject(run, 2, 0.38, 600)
    assert accept_or_reject(run, 3, 0.44, 900)["decision"] == "accept"
    s = run.load_pool_state()
    assert s["accepted_iters"] == [1, 2, 3] and s["provisional_iters"] == []


def test_verdict_is_idempotent_on_resume(tmp_path):
    run = _run(tmp_path)
    accept_or_reject(run, 1, 0.40, 300)
    accept_or_reject(run, 2, 0.30, 600)
    before = json.dumps(run.load_pool_state(), sort_keys=True)
    assert accept_or_reject(run, 2, 0.30, 600).get("skipped") is True
    assert json.dumps(run.load_pool_state(), sort_keys=True) == before


def test_missing_ap_is_not_an_improvement(tmp_path):
    run = _run(tmp_path)
    accept_or_reject(run, 1, 0.40, 300)
    assert accept_or_reject(run, 2, None, 600)["decision"] == "reject"


def test_within_tolerance_keeps_data_but_does_not_move_the_bar(tmp_path):
    run = _run(tmp_path, tol=0.01)
    accept_or_reject(run, 1, 0.4277, 300)
    v2 = accept_or_reject(run, 2, 0.4246, 600)
    assert v2["decision"] == "accept_flat" and "did NOT improve" in v2["reason"] and "KEPT" in v2["reason"]
    s = run.load_pool_state()
    assert s["accepted_iters"] == [1, 2] and s["accepted_val_AP"] == 0.4277
    assert s["bar_set_at_iter"] == 1 and s["accepted_at_iter"] == 2


def test_tolerance_cannot_ratchet_the_pool_downhill(tmp_path):
    run = _run(tmp_path, tol=0.01)
    accept_or_reject(run, 1, 0.400, 300)
    assert accept_or_reject(run, 2, 0.392, 600)["decision"] == "accept_flat"
    assert accept_or_reject(run, 3, 0.384, 900)["decision"] == "reject"     # vs the bar 0.400
    assert run.load_pool_state()["accepted_val_AP"] == 0.400


def test_tolerance_zero_rejects_any_shortfall(tmp_path):
    run = _run(tmp_path)
    accept_or_reject(run, 1, 0.400, 300)
    assert accept_or_reject(run, 2, 0.3999, 600)["decision"] == "reject"


def test_accepted_n_images_counts_confirmed_images_only(tmp_path):
    run = _run(tmp_path, tol=0.01, patience=2)
    assert run.load_pool_state()["accepted_n_images"] == 0
    assert accept_or_reject(run, 1, 0.4277, 300)["accepted_n_images"] == 300
    assert accept_or_reject(run, 2, 0.4246, 620)["accepted_n_images"] == 620     # accept_flat
    assert accept_or_reject(run, 3, 0.30, 900)["accepted_n_images"] == 620       # probation
    assert accept_or_reject(run, 4, 0.10, 1200)["accepted_n_images"] == 620      # reject


def test_accepted_n_images_is_the_pool_size_across_a_backtrack(tmp_path):
    run = _run(tmp_path)
    decisions = [accept_or_reject(run, it, ap, n)["decision"]
                 for it, ap, n in [(1, 0.30, 100), (2, 0.25, 150), (3, 0.40, 300), (4, 0.35, 350),
                                   (5, 0.45, 500)]]
    assert decisions == ["accept", "reject", "accept", "reject", "accept"]
    assert run.load_pool_state()["accepted_n_images"] == 500
