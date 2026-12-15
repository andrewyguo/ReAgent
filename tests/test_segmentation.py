"""Segmentation on stubs: its configs, the per-image vocabulary and VLM framing, SAM3's gates, the
mask labels and metrics, the generate loop and COLLECT, the pool, head surgery and the pooled-IoU
scorer."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from reagent import config as C
from reagent.generation import records as R
from reagent.generation.collect import collect
from reagent.generation.generate import generate_and_measure
from reagent.generation.plan import GenerationPlan
from reagent.properties import axes, vlm
from reagent.prompts.prompt_set import PromptSet
from reagent.rundir import Run
from reagent.tasks.segmentation import annotator as SA
from reagent.tasks.segmentation import masks as SM
from reagent.training.pool import assemble_training_set


# ---------------------------------------------------------------- configs
def test_seg_classes_resolve_to_the_paper_settings():
    c = C.resolve("chair", 50)
    assert (c["class"]["task"], c["data"]["dir"], c["train"]["model"]) == ("segmentation", "ade20k/chair", "yolo26n-sem")
    assert (c["prompts"]["n_scenes"], c["prompts"]["batch_size"], c["prompts"]["temperature"]) == (40, 15, 0.9)
    assert c["annotator"]["max_area"] == 0.55 and c["train"]["head_init_seed"] == 42
    c500 = C.resolve("chair", 500)                     # chair's 500-image runs (per_real_n)
    assert (c500["prompts"]["n_scenes"], c500["prompts"]["batch_size"]) == (50, 10)
    lamp = C.resolve("lamp", 100)
    assert (lamp["prompts"]["n_scenes"], lamp["prompts"]["batch_size"], lamp["annotator"]["max_area"]) == (50, 10, 0.5)
    assert "per_real_n" not in c


def test_oneshot_scales_the_class_scenes_and_minimal_overrides():
    nofb = ["no_feedback", "no_aug", "unified_prompts", "oneshot"]
    assert C.resolve("chair", 50, ablations=nofb)["prompts"]["n_scenes"] == 400
    assert C.resolve("chair", 500, ablations=nofb)["prompts"]["n_scenes"] == 500
    assert C.resolve("fire_extinguisher", 50, ablations=["oneshot"])["prompts"]["n_scenes"] == 500
    p = C.resolve("painting", 50, ablations=nofb + ["no_feedback_minimal"])["prompts"]
    assert (p["n_scenes"], p["batch_size"], p["guide"], p["exemplars_per_batch"], p["plain_output_format"]) == \
        (100, 10, "prompt_writing_minimal.md", 0, True)


def test_head_init_seed_validation_and_task_assets():
    assert C.resolve("chair", 50, sets=["train.head_init_seed=null"])["train"]["head_init_seed"] is None
    with pytest.raises(C.ConfigError, match="head_init_seed"):
        C.resolve("chair", 50, sets=["train.head_init_seed=seven"])
    with pytest.raises(C.ConfigError, match="head_init_seed"):     # a detection key it does not have
        C.resolve("fire_extinguisher", 50, sets=["train.head_init_seed=1"])
    with pytest.raises(C.ConfigError, match="segmentation/exemplars"):
        C.resolve("chair", 50, sets=["prompts.exemplars=fire_extinguisher.md"])


# ---------------------------------------------------------------- vocabulary and the VLM framing
def test_seg_vocabulary_is_per_image_with_derived_versions():
    want = {"chair": "s1+18b15e67", "lamp": "s1+785a5e60", "painting": "s1+c2fb1fac"}
    for cls, version in want.items():
        axes.configure("segmentation", cls, [])
        assert axes.INSTRUMENT_VERSION == version and axes.BOX_AXES == [] and axes.VLM_MULTI_KEYS
        assert "mask_frac" in axes.IMAGE_AXES and not set(axes.VLM_MULTI_KEYS) & set(axes.AXES)
    axes.configure("detection", "fire_extinguisher", ["fe_color"])
    assert axes.INSTRUMENT_VERSION == "v4c"


def test_image_framing_asks_once_about_the_whole_scene(tmp_path):
    axes.configure("segmentation", "chair", [])
    prompt = vlm.configure_instrument("chair", "image")
    assert prompt.startswith("Look at this photograph, which contains at least one chair.")
    assert "SELECT ALL THAT APPLY" in prompt and '"chair_types_present": [<value>, ...]' in prompt
    img = tmp_path / "a.jpg"
    Image.new("RGB", (64, 48), (90, 90, 90)).save(img)

    class Eng:
        instrument_tag, model_id, max_new_tokens, calls = "stub|ms2048", "stub", 400, []

        def ask(self, paths, text, max_new_tokens=None):
            self.calls.append(list(paths))
            return json.dumps({"chair_type": "dining", "chair_material": "nope", "chair_setting": "other",
                               "chair_count": "1", "chair_types_present": ["dining", "bogus", "dining", "outdoor"]})
    eng = Eng()
    a = vlm.measure_image(eng, tmp_path / "cache", img)
    assert eng.calls == [[img]] and a["chair_material"] is None
    assert a["chair_types_present"] == ["dining", "outdoor"]
    assert vlm.measure_image(eng, tmp_path / "cache", img) == a and len(eng.calls) == 1   # cached
    axes.configure("detection", "fire_extinguisher", ["fe_color"])
    assert vlm.configure_instrument("fire extinguisher", "box").startswith(
        "Look at this image, which shows a scene containing a fire extinguisher.")


# ---------------------------------------------------------------- SAM3's gates, labels, metrics
class _Seg:
    def __init__(self, mask, presence):
        self.mask, self.presence = mask, presence

    def run(self, image, text, threshold):
        return self.mask, self.presence


def _img(tmp_path, w=80, h=60):
    p = tmp_path / "raw.jpg"
    Image.new("RGB", (w, h), (120, 120, 120)).save(p)
    return p


def test_sam3_gates(tmp_path):
    img, cfg = _img(tmp_path), {"threshold": 0.5, "min_presence": 0.5, "min_area": 0.01, "max_area": 0.5}
    m = np.zeros((60, 80), np.uint8)
    m[10:20, 10:20] = 1
    m[40:50, 50:70] = 1
    ok = SA._annotate_in_process(_Seg(m, 0.98), img, cfg, "chair")
    assert ok["reject_reason"] is None and ok["n_components"] == 2 and ok["mask_frac"] == round(300 / 4800, 6)
    assert (SA.decode_mask_png(ok["mask_png"]) == m).all() and ok["dominant_bbox"] == [50, 40, 70, 50]
    assert SA._annotate_in_process(_Seg(m, 0.2), img, cfg, "chair")["reject_reason"].startswith("concept_absent")
    assert SA._annotate_in_process(_Seg(np.zeros_like(m), 0.9), img, cfg, "chair")["reject_reason"] == "no_segmentation"
    tiny = np.zeros_like(m)
    tiny[0, 0] = 1
    assert SA._annotate_in_process(_Seg(tiny, 0.9), img, cfg, "chair")["reject_reason"].startswith("mask_too_small")
    assert SA._annotate_in_process(_Seg(np.ones_like(m), 0.9), img, cfg, "chair")["reject_reason"].startswith("mask_too_large")


def test_mask_label_round_trip_and_metrics(tmp_path):
    img = _img(tmp_path)
    m = np.zeros((60, 80), np.uint8)
    m[0:10, 0:30] = 1
    ann = {"mask_png": SA.encode_mask_png(m), "reject_reason": None}
    assert SM.write_mask_label(ann, tmp_path / "label.png")
    assert not SM.write_mask_label({"mask_png": None, "reject_reason": "x"}, tmp_path / "no.png")
    back = SM.read_mask_label(tmp_path / "label.png", 80, 60)
    assert (back == m).all()
    met = SM.mask_metrics(img, back)
    assert (met["mask_frac"], met["n_components"], met["edge_prox"], met["fg_brightness"]) == (0.0625, 1, "touching", 120.0)
    drawn = SM.write_mask_viz(img, tmp_path / "label.png", tmp_path / "viz.jpg")
    assert SM.mask_roundtrip_delta(drawn, met) == {"mask_frac_delta": 0.0, "n_components_delta": 0}
    assert SM.mask_metrics(img, np.zeros_like(m))["edge_prox"] is None
    with pytest.raises(ValueError, match="same frame"):
        SM.mask_metrics(img, np.zeros((10, 10), np.uint8))


# ---------------------------------------------------------------- the generate loop and COLLECT
class _Flux:
    def __init__(self, tmp):
        self.tmp, self.n = tmp, 0

    def health(self):
        return {"status": "ok", "healthy_workers": 1}

    def generate(self, prompt, seed=None, width=1024, height=1024, steps=4, guidance=1.0):
        self.n += 1
        p = self.tmp / f"gen_{self.n}.png"
        Image.new("RGB", (width, height), (seed % 255, 80, 120)).save(p)
        return type("R", (), {"image_path": str(p)})()


class _Annotator:
    """A mask for every image but the 2nd (concept absent)."""
    def __init__(self):
        self.n = 0

    def ensure_loaded(self):
        return None

    def annotate(self, image_path, cfg, cls_display):
        self.n += 1
        with Image.open(image_path) as im:
            W, H = im.size
        m = np.zeros((H, W), np.uint8)
        m[H // 4: H // 2, W // 4: W // 2] = 1
        return SA._annotate_in_process(_Seg(m, 0.1 if self.n == 2 else 0.97), image_path, cfg, cls_display)


class _VLM:
    max_parallel = 2
    instrument_tag = "stub|ms2048"
    model_id = "stub"
    max_new_tokens = 400

    def ensure_loaded(self):
        return None

    def ask(self, image_paths, text, max_new_tokens=None):
        assert len(image_paths) == 1
        return json.dumps({"chair_type": "dining", "chair_material": "wood", "chair_setting": "dining_room",
                           "chair_count": "1", "chair_types_present": ["dining"]})


def test_generate_and_collect_on_stubs(tmp_path, monkeypatch):
    monkeypatch.setenv("REAGENT_CACHE", str(tmp_path / "cache"))
    cfg = C.resolve("chair", 50, sets=["budget.images_per_iter=4", "augment.mode=off"])
    run = Run(cfg, tmp_path / "run", tmp_path / "data")
    run.ensure_stage_dirs(1)
    assert "FLUX -> SAM3 -> measure" in (run.gen_mid_dir(1) / "README.md").read_text()
    ps = PromptSet([{"id": "p001", "weight": 4, "text": "A dining room."}])
    plan = GenerationPlan(1, ps, 4, [(256, 256)], seed_key="k|iter1")
    annot = _Annotator()

    async def go():
        return await generate_and_measure(run, 1, plan, annot, _VLM(), _Flux(tmp_path),
                                          asyncio.get_running_loop(), {})
    recs, stats = asyncio.run(go())
    assert sum(r.data["outcome"] == R.OUTCOME_ANNOTATED for r in recs.values()) == 4 and len(recs) == 5
    one = next(r for r in recs.values() if r.data["outcome"] == R.OUTCOME_ANNOTATED)
    an = one.data["analysis"]
    assert an["image"]["chair_type"] == "dining" and an["vlm_free_text"] == {"chair_types_present": ["dining"]}
    assert an["image"]["mask_frac"] == 0.0625 and (one.dir / "label.png").exists() and one.data["vlm_calls"] == 1
    rej = next(r for r in recs.values() if r.data["outcome"] != R.OUTCOME_ANNOTATED)
    assert rej.data["annotation"]["reject_reason"].startswith("concept_absent") and not (rej.dir / "label.png").exists()
    back = R.load_records(run.cand_dir(1), 1)
    m = collect(run, 1, back, ps, {"distributions": {}, "images": {}}, {"n_planned": 4, **stats}, 0.1)
    assert m["label_roundtrip"] == {"written": 4, "frac_mismatch": 0, "component_mismatch": 0, "worst_frac_delta": 0.0}
    assert m["components_per_image"] == {"1": 4} and m["presence"]["n"] == 5 and "boxes_per_image" not in m
    assert "n_boxes" not in m["batch"] and m["batch"]["n_images"] == 4
    assert sorted(p.name for p in run.synth_lbl_dir(1).iterdir()) == sorted(f"{c}.png" for c in back if back[c].data["outcome"] == "annotated")
    header = run.manifest_path(1).read_text().splitlines()[0]
    assert header.startswith("cand_id,iter,prompt_id") and "n_components,presence" in header and "boxes" not in header


# ---------------------------------------------------------------- the pool and the student
def _seg_data(root: Path, cls="chair"):
    d = root / "ade20k" / cls
    (d / "splits").mkdir(parents=True)
    (d / "images" / "val").mkdir(parents=True)
    items = [{"id": "a", "label": "positive"}, {"id": "b", "label": "negative"}, {"id": "c", "label": "positive"}]
    (d / "splits" / "fold_0050.json").write_text(json.dumps(items))
    Image.new("RGB", (640, 480)).save(d / "images" / "val" / "a.jpg")
    Image.new("RGB", (100, 900)).save(d / "images" / "val" / "b.jpg")
    Image.new("RGB", (512, 512)).save(d / "images" / "val" / "c.jpg")
    return d


def test_pool_data_yaml_and_resolution_pool(tmp_path):
    d = _seg_data(tmp_path / "data")
    run = Run(C.resolve("chair", 50), tmp_path / "run", tmp_path / "data")
    assert run.task.val_items(run) == [("a.jpg", True), ("b.jpg", False), ("c.jpg", True)]
    assert len(run.task.resolution_pool(run)) == 2                    # positives only
    run.synth_img_dir(1).mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(run.synth_img_dir(1) / "i01_c00000.jpg")
    out = assemble_training_set(run, 1)
    in_dir = run.train_in_dir(1)
    assert out["n_train"] == 1
    assert (in_dir / "realval.txt").read_text().splitlines() == [str(d / "images" / "val" / f"{s}.jpg") for s in "abc"]
    dy = (in_dir / "data.yaml").read_text()
    assert "masks_dir: labels\n" in dy and "names:\n  0: chair\n" in dy and "ignore_label: 255\n" in dy
    args = run.task.trainer_args(run, 1)
    assert args[:4] == ["--single-head", "chair", "--head-seed", 42]
    assert str(args[5]).endswith("runs/iter_1/m0_chair_init.pt")
    assert run.task.eval_summary("val", {"val_mIoU": 0.4, "n_images": 3})["AP"] == 0.4


def test_head_surgery_is_seeded(tmp_path):
    from reagent.models import yolo_dir
    w = yolo_dir() / "yolo26n-sem.pt"
    if not w.exists():
        pytest.skip("yolo26n-sem.pt not downloaded")
    import torch
    from reagent.tasks.segmentation.heads import make_single_head
    a = make_single_head(w, "chair", tmp_path / "a.pt", seed=42).model
    b = make_single_head(w, "chair", tmp_path / "b.pt", seed=42).model
    assert a.nc == 1 and a.names == {0: "chair"}
    sa, sb = a.state_dict(), b.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert sa["model.17.classifier.1.weight"].shape[0] == 1


def test_pooled_iou_is_one_confusion_matrix(tmp_path):
    from reagent.training import semantic_eval as SE
    (tmp_path / "img").mkdir()
    (tmp_path / "msk").mkdir()
    gts = {"a": np.zeros((4, 4), np.uint8), "b": np.zeros((4, 4), np.uint8)}
    gts["a"][:2, :] = 255                                   # 8 gt pixels
    preds = {"a": np.zeros((4, 4), np.int64), "b": np.zeros((4, 4), np.int64)}
    preds["a"][:1, :] = 1                                   # 4 hits
    preds["b"][3, :2] = 1                                   # 2 false positives on a negative
    for s in gts:
        Image.new("RGB", (4, 4)).save(tmp_path / "img" / f"{s}.jpg")
        Image.fromarray(gts[s]).save(tmp_path / "msk" / f"{s}.png")

    class M:
        def predict(self, path, verbose=False):
            mask = preds[Path(path).stem]
            return [type("R", (), {"semantic_mask": type("S", (), {"data": mask})()})()]
    items = [{"id": "a", "label": "positive"}, {"id": "b", "label": "negative"}]
    r = SE.score_split(M(), items, tmp_path / "img", tmp_path / "msk", "chair")
    assert (r["tp"], r["fp"], r["fn"]) == (4, 2, 4) and r["foreground_iou"] == round(4 / 10, 4)
    assert r["per_image"]["b"] == {"label": "negative", "inter_px": 0, "union_px": 2, "gt_px": 0,
                                   "pred_px": 2, "iou": 0.0}
