"""Feedback and Diagnose on a scratch run: the tools, the standing prompt, the task sections, the
evidence, the Qwen loop, the Claude backend's usage-limit wait, and the fallback."""
from __future__ import annotations

import asyncio
import json

import pytest

from reagent import config as C
from reagent.feedback import agents, diagnose, sections
from reagent.feedback import evidence as fe
from reagent.tasks.detection import evidence as images
from reagent.tasks.detection import evidence as style_eval
from reagent.tasks.detection import text as dtext
from reagent.feedback.tools import artifacts, bind
from reagent.feedback.tools import diagnosis as tdiag
from reagent.feedback.tools.image import submit_image_diagnosis_core
from reagent.feedback.tools.style import submit_style_diagnosis_core
from reagent.rundir import Run

from .stub_llm import StubLLM


def _run(tmp_path, *ablate, sets=()) -> Run:
    run = Run(C.resolve("fire_extinguisher", 50, ablations=list(ablate), sets=list(sets)),
              tmp_path / "run", tmp_path / "data")
    run.out.mkdir(parents=True, exist_ok=True)
    for it in (1, 2):
        run.ensure_stage_dirs(it)
    run.current_iter = 2
    bind(run)
    return run


def _call(tool, args) -> dict:
    out = asyncio.run(tool.handler(args))
    return json.loads(out["content"][0]["text"])


GOOD = {"feedback": "x" * 250, "why": "w",
        "memory_entry": {"addressed": "a", "outcome": "o", "verdict": "right_direction",
                         "strengths": "s", "next_focus": "n"}}


# ---------------------------------------------------------------- tools
def test_read_artifact_whitelist_range_withheld_and_log(tmp_path):
    run = _run(tmp_path)
    assert "unknown artifact" in _call(artifacts.read_artifact_tool("scenes"), {"name": "x.txt", "iter": 2})["error"]
    assert "between 1 and the current" in _call(artifacts.read_artifact_tool("scenes"), {"name": "scenes.yaml", "iter": 3})["error"]
    assert "does not exist" in _call(artifacts.read_artifact_tool("scenes"), {"name": "scenes.yaml", "iter": 2})["error"]
    run.scenes_path(2).write_text("s" * (artifacts.MAX_CHARS + 10))
    got = _call(artifacts.read_artifact_tool("scenes"), {"name": "scenes.yaml", "iter": 2})
    assert got["truncated"] and "TRUNCATED — 10 more" in got["content"]
    assert artifacts.was_read(run, "scenes.yaml", 2) and artifacts.reads(run)[0]["truncated"]

    run = _run(tmp_path / "nomf", "no_mf")
    run.eval_path(2).write_text("{}")
    assert "withheld in this run (enable_model_performance_feedback" in \
        _call(artifacts.read_artifact_tool("scenes"), {"name": "eval.json", "iter": 2})["error"]
    run = _run(tmp_path / "nodf", "no_df")
    run.batch_metrics_path(2).write_text("{}")
    assert "withheld" in _call(artifacts.read_artifact_tool("scenes"), {"name": "batch_metrics.json", "iter": 2})["error"]


def test_submit_diagnosis_requires_the_scenes_read_and_writes_three_files(tmp_path):
    run = _run(tmp_path)
    artifacts.reset_reads(run)
    assert "read scenes.yaml for iteration 2" in _call(tdiag.submit_diagnosis, GOOD)["error"]
    run.scenes_path(2).write_text("scenes: []\n")
    _call(artifacts.read_artifact_tool("scenes"), {"name": "scenes.yaml", "iter": 2})
    assert "chars" in _call(tdiag.submit_diagnosis, {**GOOD, "feedback": "short"})["error"]
    bad = {**GOOD, "memory_entry": {**GOOD["memory_entry"], "verdict": "great"}}
    assert "verdict must be one of" in _call(tdiag.submit_diagnosis, bad)["error"]
    ok = _call(tdiag.submit_diagnosis, GOOD)
    assert ok["accepted"] and ok["written"] == ["feedback.md", "diagnosis.json"]
    assert json.loads(run.diagnosis_path(2).read_text())["feedback"] == "x" * 250
    assert run.feedback_out_path(2).read_text().startswith("<!-- written by iter_2 diagnosis_agent")
    assert run.diagnosis_memory_path().read_text().startswith("- iter: 2\n  addressed: \"a\"\n")


def test_submit_diagnosis_without_realization_feedback_needs_no_read(tmp_path):
    run = _run(tmp_path, "no_rf")
    artifacts.reset_reads(run)
    assert _call(tdiag.submit_diagnosis, GOOD)["accepted"]


def test_style_and_image_submissions_are_checked_against_what_was_measured(tmp_path):
    run = _run(tmp_path)
    run.style_eval_path(2).write_text(json.dumps(
        {"strata": {"lighting_render": {"low_light": {"n": 20, "n_img": 9, "recall": 0.3}}}}))
    args = {"analysis": "a" * 160, "priorities": [{"facet": "lighting_render", "bin": "dusk", "why": "w"}]}
    assert "not a bin" in json.loads(submit_style_diagnosis_core(run, 2, args)["content"][0]["text"])["error"]
    args["priorities"][0]["bin"] = "low_light"
    assert json.loads(submit_style_diagnosis_core(run, 2, args)["content"][0]["text"])["accepted"]
    assert json.loads(run.style_diagnosis_path(2).read_text())["priorities"][0]["recall"] == 0.3

    run.image_eval_path(2).write_text(json.dumps({"worst": [{"file_name": "a.jpg"}]}))
    args = {"scene_feedback": "s" * 160, "style_feedback": "t" * 160,
            "cases": [{"file_name": "b.jpg", "takeaway": "x"}]}
    assert "not among" in json.loads(submit_image_diagnosis_core(run, 2, args)["content"][0]["text"])["error"]
    args["cases"][0]["file_name"] = "a.jpg"
    assert json.loads(submit_image_diagnosis_core(run, 2, args)["content"][0]["text"])["accepted"]


# ---------------------------------------------------------------- agents and the task
def test_standing_prompt_and_tools():
    on, off = agents.load_diagnosis_prompt(True), agents.load_diagnosis_prompt(False)
    assert "READING `scenes.yaml` FOR THIS ITERATION IS REQUIRED" in on and "REQUIRED" not in off.split("## READ THE DETAIL")[1].split("Also worth")[0]
    assert "[[" not in on and "<!--" not in on and on.endswith(".\n")
    assert agents.AGENTS["diagnosis_agent"].tools == ("mcp__reagent__submit_diagnosis", "mcp__reagent__read_artifact")
    assert [t.name for t in agents.tool_objects("diagnosis_agent")] == ["submit_diagnosis", "read_artifact"]


def _eval(recall=0.5):
    return {"recall": recall, "precision": 0.6, "f1": 0.55, "TP": 30, "FP": 20, "n_gt_boxes": 60,
            "strata": {"area_frac": {"lt0.5pct": {"n": 30, "n_img": 20, "recall": 0.3},
                                     "gt5pct": {"n": 12, "n_img": 12, "recall": 0.9}}}}


def _sections(run):
    pool = {"history": [{"iter": 2, "val_AP": 0.4, "decision": "accept", "n_train": 500, "reason": "r"}],
            "accepted_val_AP": 0.4, "accepted_at_iter": 2, "bar_set_at_iter": 2}
    secs = sections.build_sections(run, 2, _eval(), {"distributions": {}}, 0.4, 0.38, [], pool,
                                   {"distribution": {}}, {}, {}, {"strata": _eval()["strata"]}, "", "(mem)")
    return [h for h, _ in secs], dict(secs)


def test_sections_follow_the_feedback_flags(tmp_path):
    heads, secs = _sections(_run(tmp_path))
    assert heads[:2] == ["WHAT YOU ARE DIAGNOSING", "HEADLINE"] and "WHAT THE TRAINING POOL CONTAINS" in heads
    assert secs["WHAT YOU ARE DIAGNOSING"] == "Iteration 2. Class: 'fire extinguisher'."
    heads, _ = _sections(_run(tmp_path / "a", "no_mf"))
    assert "HEADLINE" not in heads and "STRATIFIED RECALL ON THE REAL VAL SPLIT" not in heads
    heads, _ = _sections(_run(tmp_path / "b", "no_df"))
    assert "WHAT THIS ITERATION CONTRIBUTED" not in heads and "HEADLINE" in heads


def test_recall_deltas_name_their_direction_and_small_strata():
    prev = {"a": {"x": {"recall": 0.5, "n": 30}, "y": {"recall": 0.5, "n": 5}}}
    cur = {"a": {"x": {"recall": 0.3, "n": 30}, "y": {"recall": 1.0, "n": 5}}}
    out = dtext.fmt_deltas(cur, prev, sections.BAND)
    assert out.splitlines()[0].startswith("  a/x: 0.5 -> 0.3 -0.200  REGRESSED")
    assert "n<10, not a signal" in out


# ---------------------------------------------------------------- evidence
def test_style_strata_cells_and_examples_are_deterministic():
    ref = {"by_id": {1: {"lighting_render": "low_light"}, 2: {"lighting_render": "daylight"}},
           "by_file": {"b.jpg": {"lighting_render": "low_light", "style_prompt": "dim"},
                       "a.jpg": {"lighting_render": "low_light", "style_prompt": "dark"}}}
    matched = {(1, 0): False, (1, 1): False, (2, 0): True}
    st = style_eval.style_strata(matched, ref, facets=("lighting_render",))
    assert st["lighting_render"] == {"low_light": {"n": 2, "n_img": 1, "recall": 0.0},
                                     "daylight": {"n": 1, "n_img": 1, "recall": 1.0}}
    cells = style_eval.weakest_cells(st, 0.33, min_n=2)
    assert [c["bin"] for c in cells] == ["low_light"]
    assert fe.examples_for(cells, ref) == {"lighting_render=low_light": ["dark", "dim"]}


def test_worst_images_rank_by_missed_area(tmp_path):
    boxes = [{"image_id": 1, "box_index": 0, "area_frac": 0.02}, {"image_id": 1, "box_index": 1, "area_frac": 0.5},
             {"image_id": 2, "box_index": 0, "area_frac": 0.1}, {"image_id": 3, "box_index": 0, "area_frac": 0.3}]
    matched = {(1, 0): False, (1, 1): True, (2, 0): False, (3, 0): True}
    per = {1: {"file_name": "one.jpg"}, 2: {"file_name": "two.jpg"}}
    rows = images.rank_worst(matched, boxes, per, n=5)
    assert [r["file_name"] for r in rows] == ["two.jpg", "one.jpg"] and rows[0]["n_missed"] == 1
    assert images.box_facts({"area_frac": 0.123456789, "vlm": {"fe_mount": "wall_mounted"}}) == \
        {"area_frac": 0.12346, "fe_mount": "wall_mounted"}
    p = tmp_path / "d.json"
    style_eval.dump_eval_detail(p, matched, {1: {"n_gt": 2}})
    assert style_eval.load_matched(p) == matched and style_eval.load_per_image(p) == {1: {"n_gt": 2}}


# ---------------------------------------------------------------- the diagnosis agent on Qwen
def _diag_answer(body):
    if body.get("max_tokens") == 1:
        return 200, "", "length"
    text = json.dumps(body["messages"])
    s = body["response_format"]["json_schema"]["schema"]
    if "anyOf" in s and "TOOL RESULT" not in text:
        return 200, json.dumps({"reasoning": "read first", "action": "read_artifact",
                                "name": "scenes.yaml", "iter": 2}), "stop"
    return 200, json.dumps({"reasoning": "done", "action": "submit_diagnosis", **GOOD}), "stop"


def test_qwen_diagnosis_loop_reads_then_submits(tmp_path):
    with StubLLM(_diag_answer) as llm:
        run = _run(tmp_path, "qwen_diagnosis", sets=[f"servers.llm_url={llm.url}"])
        artifacts.reset_reads(run)
        run.scenes_path(2).write_text("scenes:\n- a hall\n")
        from reagent.feedback.qwen_loop import run_qwen_diagnosis_loop
        out = asyncio.run(run_qwen_diagnosis_loop(run, 2, "THE TASK", "SYSTEM", run.cfg["diagnosis"],
                                                  run.diag_out_dir(2) / "qwen_transcript.json"))
    assert [c["tool"] for c in out["tool_calls"]] == ["read_artifact", "submit_diagnosis"]
    assert run.diagnosis_path(2).exists() and out["num_turns"] == 2 and not out["is_error"]
    tr = json.loads((run.diag_out_dir(2) / "qwen_transcript.json").read_text())
    assert tr["system"].startswith("SYSTEM\n\n## HOW YOU ACT IN THIS RUN") and "max_turns" in tr
    assert "TOOL RESULT — read_artifact(name='scenes.yaml', iter=2)" in tr["messages"][2]["content"]
    assert json.loads(run.journal_path().read_text().splitlines()[-1])["backend"] == "qwen"


def test_a_diagnosis_that_never_submits_carries_the_previous_feedback(tmp_path, monkeypatch):
    run = _run(tmp_path)
    run.diagnosis_path(1).write_text(json.dumps({"feedback": "previous feedback"}))
    run.save_pool_state({**run.load_pool_state(), "history": []})
    calls = []

    async def never_submits(run_, it, agent, task, **kw):
        calls.append(task)
        return {"final_text": "", "tool_calls": [], "model": "m", "num_turns": 1}
    monkeypatch.setattr(diagnose, "run_stage", never_submits)
    monkeypatch.setattr(diagnose, "run_style_stage", lambda *a, **k: asyncio.sleep(0))
    monkeypatch.setattr(diagnose, "run_image_stage", lambda *a, **k: asyncio.sleep(0))
    d = asyncio.run(diagnose.run_diagnosis_stage(run, 2, _eval(), {"distributions": {}}, 0.4, 0.3, []))
    assert d["fallback"] is True and d["feedback"] == "previous feedback" and len(calls) == 2
    assert calls[1].endswith("# REMINDER\n\nYou MUST call submit_diagnosis exactly once.")
    assert (run.diag_in_dir(2) / "diagnosis_agent_data.retry.md").exists()
    assert "CARRIED FORWARD" in run.feedback_out_path(2).read_text()


def test_no_feedback_skips_the_agents(tmp_path):
    run = _run(tmp_path, "no_feedback")
    d = diagnose.skip_diagnosis_stage(run, 1)
    assert d["skipped"] is True and d["feedback"] == "" and run.diagnosis_path(1).exists()


# ---------------------------------------------------------------- the Claude backend
def test_claude_waits_out_a_usage_limit_and_refuses_when_forbidden(tmp_path, monkeypatch):
    from reagent.backends import claude
    run = _run(tmp_path)
    replies = iter([{"model": "<synthetic>", "final_text": "You've hit your session limit · resets 3pm"},
                    {"model": "claude-sonnet-5", "final_text": "ok"}])

    async def once(*a, **k):
        return next(replies)
    monkeypatch.setattr(claude, "_run_stage_once", once)
    monkeypatch.setattr(claude, "LIMIT_POLL_S", 0)
    assert asyncio.run(claude.run_stage(run, 2, "diagnosis_agent", "t"))["final_text"] == "ok"
    assert not claude.is_usage_limit({"model": "claude-sonnet-5", "final_text": "usage limit"})
    run = _run(tmp_path / "q", "qwen_diagnosis")
    with pytest.raises(RuntimeError, match="forbid_claude"):
        asyncio.run(claude.run_stage(run, 2, "diagnosis_agent", "t"))
