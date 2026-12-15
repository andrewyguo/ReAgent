"""The style and image agents' evidence, ported from the paper harness's tests: the capture-style
reference and its strata, and the worst-image ranking and dossiers."""
from __future__ import annotations

import json

import pytest
import yaml

from reagent.feedback import diagnose
from reagent.feedback import evidence as fe
from reagent.tasks.detection import evidence as wi
from reagent.tasks.detection import evidence as ss
from reagent.tasks.detection import text as dtext
from reagent.properties import reference as sr

REF_DOC = {
    "instrument": "spec_v2.yaml", "model": "test", "class": "fire_extinguisher",
    "split": "val", "n_images": 4,
    "images": {
        "a.jpg": {"capture_device": "compact", "degradation": ["noise", "soft_focus"],
                  "lighting_render": "low_light", "time_of_day": "interior",
                  "style_prompt": "Dim compact photo, warm cast, of", "style_notes": "x"},
        "b.jpg": {"capture_device": "dslr", "degradation": ["clean"],
                  "lighting_render": "bright_even", "time_of_day": "day",
                  "style_prompt": "Clean bright photo, neutral balance, of", "style_notes": "y"},
        "c.jpg": {"capture_device": "compact", "degradation": ["noise"],
                  "lighting_render": "low_light", "time_of_day": "interior",
                  "style_prompt": "Dim noisy snapshot, inside", "style_notes": "z"},
        "d.jpg": {"capture_device": "smartphone", "degradation": ["compression", "noise"],
                  "lighting_render": "flash", "time_of_day": "night",
                  "style_prompt": "Flash-lit phone snapshot, of", "style_notes": "w"},
    },
}
GT_DOC = {"images": [{"id": i, "file_name": f, "width": 640, "height": 480}
                     for i, f in enumerate(["a.jpg", "b.jpg", "c.jpg", "d.jpg"], start=1)]}


@pytest.fixture
def ref(tmp_path):
    p, g = tmp_path / "val_test.yaml", tmp_path / "val_gt.json"
    p.write_text(yaml.safe_dump(REF_DOC))
    g.write_text(json.dumps(GT_DOC))
    return sr.load_style_reference(p, g)


# ---------------------------------------------------------------- the style reference
def test_reference_joins_by_file_name(ref):
    assert (ref["n_images"], ref["n_joined"]) == (4, 4)
    assert ref["by_id"][1]["lighting_render"] == "low_light"


def test_a_missing_reference_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="analyze.py"):
        sr.load_style_reference(tmp_path / "nope.yaml")


def test_a_reference_for_another_split_raises(tmp_path):
    p, g = tmp_path / "r.yaml", tmp_path / "g.json"
    p.write_text(yaml.safe_dump(REF_DOC))
    g.write_text(json.dumps({"images": [{"id": 9, "file_name": "other.jpg"}]}))
    with pytest.raises(ValueError, match="joined 0 of"):
        sr.load_style_reference(p, g)


def test_multi_select_facets_and_missing_answers(ref):
    assert set(sr.facet_bins(ref["by_file"]["a.jpg"], "degradation")) == {"noise", "soft_focus"}
    assert sr.facet_bins(ref["by_file"]["a.jpg"], "lighting_render") == ["low_light"]
    assert sr.facet_bins({"capture_device": ""}, "capture_device") == [] == sr.facet_bins({}, "intent")
    dist = sr.style_distribution(ref)
    assert sum(dist["lighting_render"].values()) == 4 and sum(dist["degradation"].values()) == 6


# ---------------------------------------------------------------- the style strata
def test_recall_per_bin_counts_boxes_and_images(ref):
    matched = {(1, 0): False, (1, 1): False, (3, 0): True, (2, 0): True, (4, 0): True}
    low = ss.style_strata(matched, ref)["lighting_render"]["low_light"]
    assert (low["n"], low["n_img"], low["recall"]) == (3, 2, round(1 / 3, 3))
    assert ss.style_strata({(999, 0): True, (1, 0): False}, ref)["lighting_render"]["low_light"]["n"] == 1


def test_weakest_cells_respect_min_n(ref):
    st = ss.style_strata({(1, 0): False, (3, 0): False, (2, 0): True, (4, 0): True}, ref)

    def cells(min_n):
        return {(c["facet"], c["bin"]) for c in ss.weakest_cells(st, 0.5, min_n=min_n)}
    assert ("lighting_render", "low_light") not in cells(3) and ("lighting_render", "low_light") in cells(1)


def test_examples_are_real_phrases_and_deterministic(ref):
    cells = [{"facet": "lighting_render", "bin": "low_light"}]
    a = fe.examples_for(cells, ref, k=2)
    assert a == fe.examples_for(cells, ref, k=2)
    assert a["lighting_render=low_light"] == ["Dim compact photo, warm cast, of", "Dim noisy snapshot, inside"]


# ---------------------------------------------------------------- the worst images
def _box(iid, bi, area, **vlm):
    return {"image_id": iid, "box_index": bi, "xyxy": [0, 0, 10, 10], "area_frac": area,
            "edge_prox": "interior", "fg_brightness": 80.0,
            "vlm": {"fe_occlusion": "none", "fe_color": "red", **vlm}}


BOXES = [_box(1, 0, 0.09), _box(2, 0, 0.004), _box(3, 0, 0.02), _box(3, 1, 0.03), _box(4, 0, 0.50)]
PER_IMAGE = {i: {"file_name": f"img{i}.jpg", "n_gt": 1, "n_hit": 0, "n_fp": 2, "n_pred": 2,
                 "max_conf": 0.4} for i in (1, 2, 3, 4)}


def test_a_bigger_miss_outranks_a_smaller_one_and_misses_sum():
    got = wi.rank_worst({(1, 0): False, (2, 0): False}, BOXES, PER_IMAGE, n=5)
    assert [r["image_id"] for r in got] == [1, 2]
    sev = {r["image_id"]: r["severity"] for r in
           wi.rank_worst({(3, 0): False, (3, 1): False, (1, 0): False}, BOXES, PER_IMAGE, n=5)}
    assert sev == {3: 0.05, 1: 0.09}


def test_detected_and_uncovered_boxes_are_not_misses():
    assert [r["image_id"] for r in wi.rank_worst({(1, 0): True, (2, 0): False}, BOXES, PER_IMAGE, n=5)] == [2]
    assert all(r["image_id"] != 1 for r in wi.rank_worst({(2, 0): False}, BOXES, PER_IMAGE, n=5))


def test_min_area_floor_and_deterministic_ties():
    got = wi.rank_worst({(1, 0): False, (2, 0): False}, BOXES, PER_IMAGE, n=5, min_area_frac=0.01)
    assert [r["image_id"] for r in got] == [1]
    boxes = [_box(1, 0, 0.02), _box(2, 0, 0.02)]
    per = {i: {"file_name": f"img{i}.jpg"} for i in (1, 2)}
    m = {(1, 0): False, (2, 0): False}
    assert [r["image_id"] for r in wi.rank_worst(m, boxes, per, 5)] == [1, 2]


def test_box_facts_flatten_the_vlm_axes():
    f = wi.box_facts(BOXES[0])
    assert f["area_frac"] == 0.09 and f["fe_occlusion"] == "none" and f["edge_prox"] == "interior"


def test_the_dossier_leads_with_the_paths_to_open_and_the_vlm_sees_none():
    d = {"file_name": "a.jpg", "image_id": 1, "severity": 0.09,
         "image_path": "/run/inputs/worst_images/01_a.jpg",
         "crop_path": "/run/inputs/worst_images/01_crop_a.jpg",
         "detection": {"n_gt": 2, "n_hit": 1, "n_missed": 1, "n_fp": 3, "n_pred": 4, "max_conf": 0.4},
         "missed": [{"area_frac": 0.09, "fe_occlusion": "gt50"}],
         "style": {"style_prompt": "Dim compact photo, of", "style_notes": "noisy"}}
    body = dtext.fmt_dossier(1, d)
    assert "READ THIS PHOTOGRAPH" in body.splitlines()[1] and d["crop_path"] in body
    assert "fe_occlusion=gt50" in body and "Dim compact photo, of" in body
    facts = diagnose._case_facts(dtext, 1, d)
    assert "READ THIS" not in facts and "/run/" not in facts
    d.pop("crop_path")
    assert "READ THIS CROP" not in dtext.fmt_dossier(1, d)
