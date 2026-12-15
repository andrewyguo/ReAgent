"""GenerateImages on stubs: augmentation, labels, records, the generate loop and COLLECT."""
from __future__ import annotations

import asyncio
import json

import numpy as np
from PIL import Image

from reagent import config as C
from reagent.generation import augment as A
from reagent.generation import records as R
from reagent.generation.collect import collect
from reagent.generation.generate import generate_and_measure
from reagent.generation.plan import GenerationPlan
from reagent.prompts.prompt_set import PromptSet
from reagent.rundir import Run
from reagent.tasks import detection as D
from reagent.tasks.detection import labels as DL


def test_augmentation_assignment_is_exact_and_deterministic():
    ids = [f"c{i:03d}" for i in range(40)]
    params = C.resolve("fire_extinguisher", 50)["augment"]["params"]
    a = A.plan_assignments(ids, params, "run|iter2")
    assert a == A.plan_assignments(list(reversed(ids)), params, "run|iter2")
    assert sum("jpeg" in v for v in a.values()) == round(0.65 * 40)
    assert sum("motion_blur" in v for v in a.values()) == round(0.15 * 40)
    assert all(40 <= v["jpeg"] <= 80 and isinstance(v["jpeg"], int) for v in a.values() if "jpeg" in v)
    img = (np.random.default_rng(0).random((64, 80, 3)) * 255).astype("uint8")
    out1, names = A.apply_to_image(img, {"motion_blur": 0.01, "jpeg": 50}, "k")
    out2, _ = A.apply_to_image(img, {"motion_blur": 0.01, "jpeg": 50}, "k")
    assert names == ["motion_blur", "jpeg"] and (out1 == out2).all()


def test_blockiness_rises_with_jpeg_compression():
    rng = np.random.default_rng(1)
    gray = (np.kron(rng.random((16, 16)), np.ones((8, 8))) * 255).astype("uint8")
    assert A.blockiness_gray(gray) > 1.2                  # pure 8x8 blocks
    assert A.blockiness_gray(np.zeros((16, 16), "uint8")) is None


def test_label_round_trip(tmp_path):
    img = tmp_path / "raw.jpg"
    Image.new("RGB", (640, 480), (90, 90, 90)).save(img)
    boxes = [{"xyxy": [10.0, 20.0, 110.0, 220.0]}, {"xyxy": [300.5, 100.2, 400.0, 479.0]}]
    D.Detection().write_label(tmp_path, img, {"boxes": boxes}, {"boxes": boxes})
    back = DL.read_label(tmp_path / "label.txt", 640, 480)
    assert DL.label_mismatch(back, [b["xyxy"] for b in boxes]) < 0.01
    drawn = DL.write_viz(img, tmp_path / "label.txt", tmp_path / "viz.jpg")
    assert len(drawn) == 2 and (tmp_path / "viz.jpg").exists()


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
    """Boxes for every image but the 3rd (no detection)."""
    def __init__(self):
        self.n = 0

    def ensure_loaded(self):
        return None

    def annotate(self, image_path, cfg, cls_display):
        self.n += 1
        if self.n == 3:
            return {"boxes": [], "recovery": None, "reject_reason": "no_detection"}
        return {"boxes": [{"xyxy": [10.0, 10.0, 90.0, 120.0], "score": 0.5}], "recovery": None,
                "reject_reason": None}


class _VLM:
    max_parallel = 2
    instrument_tag = "stub|ms2048"
    model_id = "stub"
    max_new_tokens = 400

    def ensure_loaded(self):
        return None

    def ask(self, image_paths, text, max_new_tokens=None):
        return json.dumps({"fe_occlusion": "none", "fe_color": "red", "fe_orientation": "upright",
                           "fe_mount": "wall_mounted"})


def test_generate_and_collect_on_stubs(tmp_path, monkeypatch):
    monkeypatch.setenv("REAGENT_CACHE", str(tmp_path / "cache"))
    cfg = C.resolve("fire_extinguisher", 50, sets=["budget.images_per_iter=4", "augment.mode=off"])
    run = Run(cfg, tmp_path / "run", tmp_path / "data")
    run.ensure_stage_dirs(1)
    ps = PromptSet([{"id": "p001", "weight": 4, "text": "A hall."}])
    plan = GenerationPlan(1, ps, 4, [(256, 256)], seed_key="k|iter1")
    annot = _Annotator()
    task = run.task
    monkeypatch.setattr(task, "annotate", lambda a, path, r, row=None: a.annotate(path, r.cfg["annotator"], r.display))
    async def go():
        return await generate_and_measure(run, 1, plan, annot, _VLM(), _Flux(tmp_path),
                                          asyncio.get_running_loop(), {})
    recs, stats = asyncio.run(go())
    assert sum(r.data["outcome"] == R.OUTCOME_ANNOTATED for r in recs.values()) == 4
    assert len(recs) == 5 and stats["rows_consumed"] == 5           # one reject, replaced
    back = R.load_records(run.cand_dir(1), 1)
    assert set(back) == set(recs)
    val_ref = {"distributions": {}, "images": {}, "boxes": []}
    m = collect(run, 1, back, ps, val_ref, {"n_planned": 4, **stats}, 0.1)
    assert m["n_annotated"] == 4 and m["label_roundtrip"]["count_mismatch"] == 0
    assert len(list(run.synth_img_dir(1).glob("*.jpg"))) == 4
    assert (run.manifest_path(1).read_text().count("\n")) == 6           # header + 5 candidates
