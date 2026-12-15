"""The layered configuration: layer order, the paper's arms as overlay compositions, validation."""
from __future__ import annotations

import shutil

import pytest
import yaml

from reagent import config as C

ARMS = {  # paper arm -> overlays (S3_PLAN.md)
    "3_2": ["no_df", "no_if"],
    "6_5_4_3_2_1": ["no_df", "no_if", "no_mf", "no_rf", "no_aug", "unified_prompts"],
    "oneshot_4_3_2_1": ["no_feedback", "oneshot"],
}


def test_class_values_override_the_recipe():
    fe = C.resolve("fire_extinguisher", 50)
    heli = C.resolve("helicopter", 50)
    sax = C.resolve("saxophone", 100, seed=2)
    assert fe["annotator"]["max_area"] == 0.9 and fe["properties"]["exclude"] == ["fe_color"]
    assert heli["prompts"]["temperature"] == 0.9 and heli["training"]["patience_floor"] == 50
    assert heli["annotator"]["text"] == "helicopter ." and heli["prompts"]["additional_instructions"] == "helicopter.md"
    assert sax["prompts"]["temperature"] == 1.3 and sax["annotator"]["max_area"] == 1.0
    assert sax["run"]["seed_key"] == "saxophone/fold0100_r2"
    assert C.resolve("fire_extinguisher", 50, seed_key="x/y")["run"]["seed_key"] == "x/y"


def test_paper_arms_compose():
    c = C.resolve("fire_extinguisher", 50, ablations=ARMS["6_5_4_3_2_1"])
    assert c["feedback"] == {"model": False, "image": False, "distribution": False, "realization": False}
    assert c["augment"]["mode"] == "off" and c["prompts"]["factorized"] is False
    assert c["diagnosis"]["enabled"] is True
    c = C.resolve("fire_extinguisher", 50, ablations=ARMS["oneshot_4_3_2_1"])
    assert c["diagnosis"]["enabled"] is False and c["augment"]["mode"] == "fixed"
    assert c["budget"] == {"images_per_iter": 2500, "max_iters": 1, "target_images": None}
    assert c["prompts"]["n_scenes"] == 500


@pytest.mark.parametrize("cls", C.available("classes"))
@pytest.mark.parametrize("abl", C.available("ablations"))
def test_every_class_and_overlay_resolves(cls, abl):
    task = C.resolve(cls, 50)["class"]["task"]
    if abl == "no_feedback_minimal" and task != "segmentation":
        with pytest.raises(C.ConfigError, match="prompt_writing_minimal.md"):    # seg-only guide
            C.resolve(cls, 50, ablations=[abl])
        return
    if abl in ("qwen_diagnosis", "gpt_diagnosis") and task == "classification":
        # detection's and segmentation's arms: classification's style and image agents run on
        # Claude (the paper's), so forbid_claude refuses them
        with pytest.raises(C.ConfigError, match="would call Claude"):
            C.resolve(cls, 50, ablations=[abl])
        return
    C.resolve(cls, 50, ablations=[abl])


@pytest.mark.parametrize("kw, message", [
    (dict(ablations=["no_such"]), "no ablation"),
    (dict(sets=["feedback.modle=false"]), "no config defines"),
    (dict(sets=["feedback.model=1"]), "must be true or false"),
    (dict(sets=["augment.mode=true"]), "YAML boolean true"),
    (dict(sets=["augment.mode=agent"]), "must be fixed or off"),
    (dict(sets=["augment.params.jpeg.hi=99"]), "outside"),
    (dict(sets=["diagnosis.backend=codex"]), "codex_model"),
    (dict(ablations=["qwen_diagnosis"], sets=["styles.backend=claude"]), "would call Claude"),
    (dict(sets=["prompts.guide=missing.md"]), "no file"),
    (dict(sets=["budget.max_iters=0"]), "positive integer"),
])
def test_invalid_settings_are_refused(kw, message):
    with pytest.raises(C.ConfigError, match=message):
        C.resolve("fire_extinguisher", 50, **kw)


def test_unquoted_off_means_off():
    assert C.resolve("fire_extinguisher", 50, sets=["augment.mode=off"])["augment"]["mode"] == "off"


def test_class_file_typo_is_refused(tmp_path):
    shutil.copytree(C.CONFIG_DIR, tmp_path / "configs")
    p = tmp_path / "configs" / "classes" / "fire_extinguisher.yaml"
    d = yaml.safe_load(p.read_text())
    d["prompts"]["temprature"] = 1.0
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(C.ConfigError, match="temprature"):
        C.resolve("fire_extinguisher", 50, config_dir=tmp_path / "configs")


def test_task_must_match_the_class():
    with pytest.raises(C.ConfigError, match="detection class"):
        C.resolve("fire_extinguisher", 50, task="segmentation")


def test_saved_config_refuses_a_different_run(tmp_path):
    cfg = C.resolve("fire_extinguisher", 50)
    C.save_resolved(cfg, tmp_path)
    moved = C.resolve("fire_extinguisher", 50, sets=["servers.llm_url=http://other:8000"])
    C.save_resolved(moved, tmp_path)                       # a server address is not the method
    with pytest.raises(C.ConfigError, match="prompts.temperature"):
        C.save_resolved(C.resolve("fire_extinguisher", 50, sets=["prompts.temperature=0.5"]), tmp_path)
