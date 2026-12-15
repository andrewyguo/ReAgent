"""ConstructPrompts on a stub Qwen server: the prompt-set arithmetic, the style mix, reply parsing,
and a whole iteration's artifacts. (The byte-for-byte check against the paper's recorded prompts
needs the paper's runs and is not part of these tests.)"""
from __future__ import annotations

import json
import re
from collections import Counter

import yaml

from reagent import config as C
from reagent.prompts import construct_prompts, feedback_for
from reagent.prompts import scenes as S
from reagent.prompts import styles as ST
from reagent.prompts.prompt_set import PromptSet
from reagent.rundir import Run

from .stub_llm import StubLLM


def answer_scenes(body) -> tuple:
    """Answer a scene batch with exactly the number of scenes it asks for."""
    n = int(re.search(r"author exactly (\d+) prompts", body["messages"][0]["content"]).group(1))
    return 200, scene_reply(n), "stop"


def scene_reply(n: int, start: int = 0) -> str:
    items = "".join(f"  - weight: {i % 4 + 1}\n    text: >-\n      A loading dock number {start + i}, "
                    f"pallets stacked, a forklift parked, the fire extinguisher on a pillar.\n"
                    for i in range(n))
    return f"reasoning: |\n  Spread the weight.\nprompts:\n{items}"


def make_run(tmp_path, url, **kw) -> Run:
    cfg = C.resolve("fire_extinguisher", 50, sets=[f"servers.llm_url={url}"], **kw)
    run = Run(cfg, tmp_path / "run", tmp_path / "data")
    run.ensure_stage_dirs(1)
    return run


# ---------------------------------------------------------------- arithmetic
def test_weights_normalize_to_the_quota():
    ps = PromptSet([{"id": f"p{i}", "weight": w, "text": "t"} for i, w in enumerate([5, 1, 0, 30])])
    norm = ps.normalize_weights(250)
    assert norm == {"before": 36, "after": 250, "n_prompts": 4}
    assert all(e["weight"] >= 1 for e in ps.entries)
    assert ps.entries[3]["weight"] > ps.entries[0]["weight"] > ps.entries[1]["weight"]


def test_generation_order_is_deterministic_and_cycles():
    ps = PromptSet([{"id": "a", "weight": 2, "text": "x"}, {"id": "b", "weight": 1, "text": "y"}])
    order = ps.generation_order(7, seed="k")
    assert order == ps.generation_order(7, seed="k") and len(order) == 7
    assert Counter(e["id"] for e in order[:3]) == {"a": 2, "b": 1}


def test_style_mix_is_exact_per_image():
    styles = [{"phrase": "Grainy phone photo of", "weight": 3.0}, {"phrase": "Clean DSLR photo of", "weight": 1.0}]
    entries = [{"id": "p001", "weight": 6, "text": "A kitchen."}, {"id": "p002", "weight": 2, "text": "The garage."}]
    out, info = ST.mix_styles(entries, seed="s|iter1", styles=styles)
    assert sum(e["weight"] for e in out) == 8 and info["n_images"] == 8
    assert info["distribution"] == {"Grainy phone photo of": 6, "Clean DSLR photo of": 2}
    assert all(re.fullmatch(r"p00[12]s0[12]", e["id"]) for e in out)
    assert any(e["text"] == "Grainy phone photo of a kitchen." for e in out)
    assert ST.mix_styles(out, seed="s|iter1", styles=styles)[0] == out      # idempotent


def test_style_validation_drops_unusable_phrases():
    kept, bad = ST.validate([{"phrase": "Grainy phone photo of", "weight": 2},
                             {"phrase": "Grainy phone photo", "weight": 2},
                             {"phrase": "Grainy phone photo of", "weight": 1},
                             {"phrase": "Dim photo of", "weight": 0}])
    assert kept == [{"phrase": "Grainy phone photo of", "weight": 3.0, "targets": []}]
    assert len(bad) == 3


def test_reply_parsing_salvages_common_shapes():
    good = scene_reply(2)
    assert len(S._extract_yaml(good)[1]) == 2
    assert len(S._extract_yaml(f"Sure!\n```yaml\n{good}```\nDone.")[1]) == 2
    unindented = "reasoning: |\nNot indented.\nprompts:\n  - weight: 2\n    text: A hall.\n"
    assert S._extract_yaml(unindented)[1] == [{"weight": 2, "text": "A hall."}]
    assert S._extract_yaml("no yaml here") == (None, [])


def test_render_drops_empty_sections():
    assert S.render_task([("A", "x"), ("B", " "), ("C", "y")]) == "# A\n\nx\n\n# C\n\ny\n"


def test_class_assets():
    assert len(S.load_prompt_exemplars("fire extinguisher", "fire_extinguisher.md")) > 10
    assert S.load_additional_instructions("helicopter", "helicopter.md")
    assert S.load_additional_instructions("fire extinguisher", None) == ""
    assert "[TARGET]" not in S.load_guidelines("saxophone", "prompt_writing_brief.md")


# ---------------------------------------------------------------- one iteration end to end
def test_iteration_one(tmp_path):
    with StubLLM(answer_scenes) as llm:
        run = make_run(tmp_path, llm.url)
        ps = construct_prompts(run, 1, feedback_for(run, 1), run.n_images)
    assert len(llm.requests) == 4                                # ceil(50 / 15) batches
    first = llm.requests[0]
    assert first["chat_template_kwargs"] == {"enable_thinking": False} and "seed" not in first
    assert first["temperature"] == 1.3 and first["max_tokens"] == 6000
    task = first["messages"][0]["content"]
    assert task.startswith("# YOUR ROLE\n\n") and S.COLD_START in task
    assert "BATCH 1 OF 4: author exactly 15 prompts" in task
    assert "ADDITIONAL INSTRUCTIONS" not in task                 # fire extinguisher has none
    d = run.gen_task_dir(1, 1)
    assert (d / "batch_04.params.yaml").exists() and (d / "prompt_diversity.yaml").exists()
    assert yaml.safe_load((d / "batch_04.params.yaml").read_text())["prompts_requested"] == 5
    assert sum(e["weight"] for e in ps.entries) == 250 and ps.n_scenes == 50
    assert all(e.get("style") for e in ps.entries)                # styled from style_examples.yaml
    planning = yaml.safe_load((d / "planning.yaml").read_text())
    assert planning["styles_source"] == "style_examples.yaml" and planning["scenes_authored"] == 50
    assert yaml.safe_load(run.scenes_path(1).read_text())["n_scenes"] == 50
    assert "NO GENERATED STYLES" in run.style_in_path(1).read_text()


def test_unparseable_reply_is_retried(tmp_path):
    replies = iter([(200, "not yaml", "stop")])
    with StubLLM(lambda body: next(replies, None) or answer_scenes(body)) as llm:
        run = make_run(tmp_path, llm.url)
        construct_prompts(run, 1, "", run.n_images)
    res = yaml.safe_load((run.gen_task_dir(1, 1) / "batch_01.result.yaml").read_text())
    assert [a["parsed"] for a in res["attempts"]] == [0, 15]
    assert (run.gen_task_dir(1, 1) / "batch_01.attempt2.response.txt").exists()


def test_iteration_two_reads_the_previous_iteration(tmp_path):
    styles_yaml = "styles:\n" + "".join(f"  - phrase: Style number {i} photo of\n    weight: {i + 1}\n"
                                        f"    targets: []\n" for i in range(10))

    def answer(body):
        text = body["messages"][0]["content"]
        if text.startswith("# YOUR ROLE\n\nYou write the CAPTURE-STYLE"):
            return 200, styles_yaml, "stop"
        return answer_scenes(body)

    with StubLLM(answer) as llm:
        run = make_run(tmp_path, llm.url)
        run.ensure_stage_dirs(2)
        run.diagnosis_path(1).write_text(json.dumps({"feedback": "Generate more warehouses."}))
        run.style_diagnosis_path(1).write_text(json.dumps({"analysis": "Low light is weak.",
                                                            "priorities": [{"facet": "lighting_render", "bin": "low_light"}]}))
        run.image_diagnosis_path(1).write_text(json.dumps({"scene_feedback": "Partly hidden ones.",
                                                            "style_feedback": "Dark frames."}))
        ps = construct_prompts(run, 2, feedback_for(run, 2), run.n_images)
    scene_task = llm.requests[0]["messages"][0]["content"]
    assert "Generate more warehouses." in scene_task and "Partly hidden ones." in scene_task
    style_task = (run.gen_task_dir(2, 1) / "styles.prompt.md").read_text()
    assert "Low light is weak." in style_task and "Dark frames." in style_task
    assert yaml.safe_load(run.style_set_path(2).read_text())["source"] == "generated"
    assert {e["style"] for e in ps.entries} <= {f"Style number {i} photo of" for i in range(10)}


def test_unified_prompts_skip_the_style_mix(tmp_path):
    with StubLLM(answer_scenes) as llm:
        run = make_run(tmp_path, llm.url, ablations=["unified_prompts"])
        ps = construct_prompts(run, 1, "", run.n_images)
    task = llm.requests[0]["messages"][0]["content"]
    assert "# CAPTURE STYLE FOR THIS ITERATION" in task and "ALSO write in ONE capture-style" in task
    assert len(llm.requests) == 4 and len(ps) == 50 and not run.style_in_path(1).exists()
