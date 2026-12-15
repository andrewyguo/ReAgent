"""Classification's feedback and diagnosis on a scratch run: the agents' standing prompts and tools,
read_artifact's catalogue, the delivery audit (classification's RealizationFeedback), the task
sections, the style evidence, the confusion-pair collages and the config's agent backends."""
from __future__ import annotations

import asyncio
import json

import pytest
from PIL import Image

from reagent import config as C
from reagent.feedback import agents, diagnose, sections
from reagent.feedback.tools import artifacts, bind, tools_for
from reagent.properties.reference import load_style_reference
from reagent.rundir import Run
from reagent.tasks.classification import collages as cc
from reagent.tasks.classification import evidence as ev
from reagent.tasks.classification import text as T

from .test_classification import CLASSES, _data


def _run(tmp_path, *ablate) -> Run:
    run = Run(C.resolve("pets10", 50, ablations=list(ablate)), tmp_path / "run", _data(tmp_path))
    run.out.mkdir(parents=True, exist_ok=True)
    for it in (1, 2):
        run.ensure_stage_dirs(it)
    run.current_iter = 2
    bind(run)
    return run


def _call(tool, args) -> dict:
    return json.loads(asyncio.run(tool.handler(args))["content"][0]["text"])


GOOD = {"feedback": "x" * 250, "why": "w",
        "memory_entry": {"addressed": "a", "outcome": "o", "verdict": "right_direction",
                         "strengths": "s", "next_focus": "n"}}


# ---------------------------------------------------------------- agents and tools
def test_the_standing_prompts_and_tools():
    p = agents.load_diagnosis_prompt(True, "classification", T.DIAGNOSIS_PROMPT_NEWLINE)
    assert p == agents.load_diagnosis_prompt(False, "classification", T.DIAGNOSIS_PROMPT_NEWLINE)
    assert "READING `prompts.yaml` FOR THIS ITERATION IS REQUIRED" in p and "scenes.yaml" not in p
    assert not p.endswith("\n") and "<!--" not in p
    img = agents.load_image_prompt("classification")
    assert img.startswith("You are the image-level analyst of a synthetic-data classification loop")
    with pytest.raises(FileNotFoundError):
        agents.load_image_prompt("detection")
    assert agents.AGENTS["image_agent"].builtin == ("Read",)
    assert agents.AGENTS["style_agent"].tools == ("mcp__reagent__submit_style_diagnosis",)
    assert [t.name for t in tools_for("prompts")] == [
        "submit_diagnosis", "submit_style_diagnosis", "submit_image_diagnosis", "read_artifact"]


def test_the_catalogue_is_classifications(tmp_path):
    run = _run(tmp_path)
    cat = artifacts.catalogue(run)
    assert cat.required_read == "prompts.yaml" and len(cat.artifacts) == 10
    assert "scenes.yaml" not in cat.artifacts and "styles.yaml" not in cat.artifacts
    tool = artifacts.read_artifact_tool("prompts")
    assert "Valid names: eval.json, prompts.yaml" in tool.description
    assert "enable_realization_feedback" not in tool.description
    assert "unknown artifact" in _call(tool, {"name": "scenes.yaml", "iter": 2})["error"]
    run.prompt_set_path(2).parent.mkdir(parents=True, exist_ok=True)
    run.prompt_set_path(2).write_text("prompts: []\n")
    assert _call(tool, {"name": "prompts.yaml", "iter": 2})["content"] == "prompts: []\n"


def test_withheld_before_range_in_classifications_order(tmp_path):
    run = _run(tmp_path, "no_mf")
    tool = artifacts.read_artifact_tool("prompts")
    assert "withheld" in _call(tool, {"name": "eval.json", "iter": 5})["error"]
    assert "between 1 and the current" in _call(artifacts.read_artifact_tool("scenes"),
                                                {"name": "eval.json", "iter": 5})["error"]
    assert run.required_read


def test_the_required_read_stays_without_the_delivery_audit(tmp_path):
    run = _run(tmp_path, "no_rf")
    assert run.required_read and not run.delivery_audit
    artifacts.reset_reads(run)
    sub = [t for t in tools_for("prompts") if t.name == "submit_diagnosis"][0]
    assert "read prompts.yaml for iteration 2" in _call(sub, GOOD)["error"]
    det = Run(C.resolve("fire_extinguisher", 50, ablations=["no_rf"]), tmp_path / "d", tmp_path / "x")
    assert not det.required_read and det.delivery_audit


# ---------------------------------------------------------------- the tasks
def _eval():
    strata = {"sharpness": {"blurry": {"n": 20, "n_img": 20, "recall": 0.5},
                            "sharp": {"n": 30, "n_img": 30, "recall": 0.9}},
              "class": {"Bengal": {"n": 5, "n_img": 5, "recall": 0.6}}}
    return {"recall": 0.74, "precision": 0.74, "f1": 0.74, "TP": 37, "FP": 13, "n_gt_boxes": 50,
            "accuracy": 0.74, "balanced_accuracy": 0.7, "worst_class_recall": 0.2,
            "per_class": {"Bengal": {"n": 5, "recall": 0.6}}, "confusions": [["Bengal", "Abyssinian", 2]],
            "strata": strata}


def _sections(run, prev_feedback="last time"):
    run.prompt_set_path(2).parent.mkdir(parents=True, exist_ok=True)
    run.prompt_set_path(2).write_text("prompts: []\n")
    pool = {"history": [{"iter": 2, "val_BAL": 0.7, "decision": "accept", "n_train": 40, "reason": "r"}],
            "accepted_val_BAL": 0.7, "accepted_at_iter": 2, "bar_set_at_iter": 2}
    bm = {"n_planned": 20, "fidelity": {"agreement_rate": 0.8, "n_with_prompted_class": 20,
                                        "per_class": {"Bengal": {"n": 4, "agreement": 0.5}}}}
    secs = sections.build_sections(run, 2, _eval(), {"distributions": {}}, 0.7, 0.68, [], pool,
                                   {"distribution": {}}, bm, {}, {"strata": _eval()["strata"]},
                                   prev_feedback, "(mem)")
    return [h for h, _ in secs], dict(secs)


def test_the_diagnosis_task_has_classifications_wording(tmp_path):
    heads, secs = _sections(_run(tmp_path))
    assert heads[:6] == ["WHAT YOU ARE DIAGNOSING", "HEADLINE", "POOL VERDICT ON THIS ITERATION",
                         "STRATIFIED ACCURACY ON THE REAL VAL SPLIT", "TOP CONFUSION PAIRS",
                         "RECALL CHANGE VS ITERATION 1"]
    assert secs["WHAT YOU ARE DIAGNOSING"] == "Iteration 2. Class: 'pets'."
    assert "(last accepted pool's val balanced accuracy): 0.7" in secs["POOL VERDICT ON THIS ITERATION"]
    assert "blurry: recall=0.5 (n=20 imgs)" in secs["STRATIFIED ACCURACY ON THE REAL VAL SPLIT"]
    assert "Bengal -> misread as Abyssinian: 2 image(s)" in secs["TOP CONFUSION PAIRS"]
    assert "teacher/prompt AGREEMENT 0.8" in secs["GENERATION REPORT"]
    assert "Bengal: agreement 0.5 over 4 images" in secs["GENERATION REPORT"]
    assert secs["YOUR PREVIOUS FEEDBACK"] == "last time"
    assert "prompts.yaml" in secs["AVAILABLE ARTIFACTS"] and "[REQUIRED" in secs["AVAILABLE ARTIFACTS"]


def test_the_delivery_audit_withholds_what_was_asked_last_time(tmp_path):
    run = _run(tmp_path, "no_rf")
    _heads, secs = _sections(run)
    assert secs["YOUR PREVIOUS FEEDBACK"].startswith("(withheld this run: enable_delivery_audit is false")
    assert "[REQUIRED" in secs["AVAILABLE ARTIFACTS"]          # the read stays required
    doc = {"n_pairs_available": 1, "worst": [{
        "true": "Bengal", "pred": "Abyssinian", "count": 2, "n_direct": 2, "n_padded": 0,
        "n_confused_tiles": 2, "n_ref_true": 1, "n_ref_pred": 1, "n_syn_true": 1, "n_syn_pred": 1,
        "confused_path": "/c.jpg", "reference_path": "/r.jpg", "synthetic_path": "/s.jpg"}]}
    on = dict(T.image_sections("pets", 2, _eval(), doc, "fb", {"scene_feedback": "s"}, True, True))
    off = dict(T.image_sections("pets", 2, _eval(), doc, "fb", {"scene_feedback": "s"}, False, False))
    assert "READ THE SYNTHETIC COLLAGE:  /s.jpg" in on["THE CONFUSION PAIRS, MOST CONFUSED FIRST"]
    assert "/s.jpg" not in off["THE CONFUSION PAIRS, MOST CONFUSED FIRST"]
    assert "scene_feedback" in on["YOUR PREVIOUS IMAGE-LEVEL FEEDBACK"]
    assert off["YOUR PREVIOUS IMAGE-LEVEL FEEDBACK"] == "(withheld this run: enable_delivery_audit is false)"


# ---------------------------------------------------------------- evidence
def test_style_cells_join_by_file_name(tmp_path):
    run = _run(tmp_path)
    labels = json.loads(run.val_selection_path().read_text())
    ref_path = tmp_path / "style.yaml"
    ref_path.write_text("images:\n" + "".join(
        f"  {fn}:\n    capture_device: {'phone' if i % 2 else 'dslr'}\n    style_prompt: p{i}\n"
        for i, fn in enumerate(sorted(labels))))
    ref = load_style_reference(ref_path, labels_path=run.val_selection_path())
    assert ref["n_joined"] == len(labels) and set(ref["by_id"]) == set(labels)
    matched = {fn: i % 2 == 0 for i, fn in enumerate(sorted(labels))}       # dslr right, phone wrong
    st = ev.style_strata(matched, ref)["capture_device"]
    assert st["dslr"]["recall"] == 1.0 and st["phone"]["recall"] == 0.0 and st["phone"]["n"] == st["phone"]["n_img"]
    cells = ev.weakest_cells({"capture_device": st}, 0.5, min_n=5)
    assert [c["bin"] for c in cells] == ["phone"]


def test_collages_pairs_padding_and_seeded_draws(tmp_path):
    assert cc.top_pairs([["a", "b", 2], ["c", "d", 5], ["a", "c", 2], ["x", "y", 0]], 2) == \
        [("c", "d", 5), ("a", "b", 2)]
    matched = {"1.jpg": {"true": "a", "pred": "b", "correct": False, "p_true": 0.3},
               "2.jpg": {"true": "a", "pred": "b", "correct": False, "p_true": 0.1},
               "3.jpg": {"true": "a", "pred": "a", "correct": True, "p_true": 0.9}}
    assert cc.confused_files(matched, "a", "b") == ["2.jpg", "1.jpg"]
    labels = {f"{i}.jpg": i % 2 for i in range(20)}
    draw = cc.sample_reference(labels, ["a", "b"], "a", {"0.jpg"}, 4, "k")
    assert draw == cc.sample_reference(labels, ["a", "b"], "a", {"0.jpg"}, 4, "k") and "0.jpg" not in draw
    imgs = []
    for i in range(3):
        p = tmp_path / f"{i}.jpg"
        Image.new("RGB", (40 + i * 10, 30), (i * 60, 10, 10)).save(p)
        imgs.append(p)
    assert cc.build_collage(imgs, tmp_path / "c.jpg") == 3
    assert Image.open(tmp_path / "c.jpg").size == (cc.SIZE, cc.SIZE)
    assert cc.build_reference_collage(imgs[:2], imgs[2:], tmp_path / "r.jpg", per_half=2) == (2, 1)
    cap = cc.caption_text("a", "b", 3, 1, 2, 4, 4)
    assert "PADDED with 2 image(s) of the REVERSE direction" in cap


def test_the_image_stage_collages_the_top_pairs(tmp_path):
    run = _run(tmp_path)
    labels = json.loads(run.val_selection_path().read_text())
    src = run.val_image_dir()
    src.mkdir(parents=True)
    for i, fn in enumerate(sorted(labels)):
        Image.new("RGB", (64, 48), (i * 10 % 255, 50, 90)).save(src / fn)
    for k, c in enumerate(CLASSES):
        d = run.train_in_dir(2) / "imagefolder" / "train" / c.replace(" ", "_")
        d.mkdir(parents=True)
        Image.new("RGB", (48, 48), (k * 20, 90, 30)).save(d / f"iter1_{k}.jpg")
    matched = {fn: {"true": CLASSES[y], "pred": CLASSES[(y + 1) % 10] if fn.endswith("_0.jpg") else CLASSES[y],
                    "correct": not fn.endswith("_0.jpg"), "p_true": 0.2} for fn, y in labels.items()}
    conf = [[CLASSES[y], CLASSES[(y + 1) % 10], 1] for y in range(10)]
    run.eval_path(2).write_text(json.dumps({"matched": matched, "confusions": conf}))
    doc = ev.stage_worst_images(run, 2, {})
    assert len(doc["worst"]) == 10 and doc["n_pairs_available"] == 10
    first = doc["worst"][0]
    assert first["file_name"] == "pair_Abyssinian__American_Bulldog" and first["n_direct"] == 1
    for k in ("confused_path", "reference_path", "synthetic_path"):
        assert (run.diag_in_dir(2) / "confusion_collages" / first["file_name"]).exists()
    assert json.loads(run.image_eval_path(2).read_text())["worst"][0]["true"] == "Abyssinian"


# ---------------------------------------------------------------- config
def test_classification_runs_its_agents_on_claude_and_only_it_has_the_claude_image_agent():
    with pytest.raises(C.ConfigError, match="classification runs its agents on Claude"):
        C.resolve("pets10", 50, sets=["styles.backend=qwen"])
    with pytest.raises(C.ConfigError, match="Claude form"):
        C.resolve("fire_extinguisher", 50, sets=["image_feedback.backend=claude"])
    assert C.resolve("fire_extinguisher", 50, sets=["styles.backend=claude"])["styles"]["backend"] == "claude"


def test_the_verdict_names_balanced_accuracy(tmp_path):
    from reagent.loop import accept_or_reject
    run = _run(tmp_path)
    run.save_pool_state(run.load_pool_state())
    accept_or_reject(run, 1, 0.8, 100)
    v = accept_or_reject(run, 2, 0.79, 200)
    assert v["decision"] == "accept_flat"
    assert v["reason"].startswith("val balanced accuracy did NOT improve")
    assert v["reason"].endswith("it is not lowered to this iteration's score.")
    assert run.load_pool_state()["accepted_val_BAL"] == 0.8


def test_the_style_agent_on_claude_writes_its_response(tmp_path, monkeypatch):
    run = _run(tmp_path)

    async def fake_stage(run_, it, agent, task, max_turns=None, model=None, truncate_at=None,
                         system_prompt=None):
        assert agent == "style_agent" and max_turns == 8 and system_prompt == agents.STYLE_AGENT_PROMPT
        return {"final_text": "done", "tool_calls": [], "model": model, "num_turns": 1,
                "total_cost_usd": 0.0}
    monkeypatch.setattr(diagnose, "run_stage", fake_stage)
    out = asyncio.run(diagnose._run_claude_style_stage(run, 2, "task", run.cfg["styles"]))
    assert out is None
    resp = (run.diag_out_dir(2) / "style_agent_response.md").read_text()
    assert resp.startswith("# style_agent — iteration 2\n\nmodel: claude-sonnet-5 | turns: 1 | cost_usd: 0.0")
