"""Segmentation's feedback: the pooled-IoU strata and style cells, the worst-image ranking by
repair gain and its dossiers (ported from the paper harness's seg tests), the outline image, and
the loop's IoU names."""
from __future__ import annotations

import json

import numpy as np
import pytest
import yaml
from PIL import Image

from reagent import config as C
from reagent import loop as L
from reagent.feedback import agents, diagnose
from reagent.properties import axes
from reagent.properties import reference as sr
from reagent.rundir import Run
from reagent.tasks.segmentation import evidence as ev
from reagent.tasks.segmentation import text as stext
from reagent.tasks.segmentation.masks import make_contour_image

# A 1000x1000 frame, so a gt_px of 90000 is a mask_frac of 0.09.
FRAME = 1000 * 1000


def _ref_image(stem, mask_frac, label="positive"):
    return {"file_name": f"{stem}.jpg", "label": label, "width": 1000, "height": 1000,
            "mask_frac": mask_frac, "n_components": 1, "edge_prox": "interior",
            "fg_brightness": 80.0, "sharpness": 900.0, "vlm": None}


def _counts(gt_frac, found_frac, pred_extra=0.0):
    """One image's counts; `found_frac` is the share of the frame correctly segmented."""
    gt_px, inter = int(gt_frac * FRAME), int(found_frac * FRAME)
    pred = inter + int(pred_extra * FRAME)
    return {"label": "positive", "inter_px": inter, "gt_px": gt_px, "pred_px": pred,
            "union_px": gt_px + pred - inter}


REF = {"images": {f"img{i}": _ref_image(f"img{i}", f) for i, f in ((1, 0.09), (2, 0.004), (3, 0.05), (4, 0.50))}}
PER_IMAGE = {"img1": _counts(0.09, 0.0), "img2": _counts(0.004, 0.0), "img3": _counts(0.05, 0.0),
             "img4": _counts(0.50, 0.50)}


# ---------------------------------------------------------------- the worst images (ported)
def test_repair_gain_is_exactly_the_headline_delta():
    I, U = ev.pooled_totals(PER_IMAGE)
    for stem, r in PER_IMAGE.items():
        want = ((I - r["inter_px"] + r["gt_px"]) / (U - r["union_px"] + r["gt_px"])) - I / U
        assert abs(ev.repair_gain(r, I, U) - want) < 1e-12, stem


def test_a_bigger_drag_outranks_a_smaller_one():
    ref = {"images": {"big_bad": _ref_image("big_bad", 0.30), "small_total_miss": _ref_image("small_total_miss", 0.01)}}
    per = {"big_bad": _counts(0.30, 0.03), "small_total_miss": _counts(0.01, 0.0)}
    got = ev.rank_worst(per, ref, n=5)
    assert [r["stem"] for r in got] == ["big_bad", "small_total_miss"]
    assert got[0]["repair_gain"] > got[1]["repair_gain"]


def test_over_painting_is_ranked_even_with_nothing_missed():
    ref = {"images": {"overpaint": _ref_image("overpaint", 0.02), "small_miss": _ref_image("small_miss", 0.01)}}
    per = {"overpaint": {"label": "positive", "inter_px": int(0.02 * FRAME), "gt_px": int(0.02 * FRAME),
                         "pred_px": int(0.42 * FRAME), "union_px": int(0.42 * FRAME)},
           "small_miss": _counts(0.01, 0.0)}
    got = ev.rank_worst(per, ref, n=5)
    assert got[0]["stem"] == "overpaint" and got[0]["missed_px"] == 0
    assert got[0]["fp_px"] > 0 and got[0]["coverage"] == 1.0


def test_negatives_are_ranked_when_the_model_paints_on_them():
    ref = {"images": {"neg": _ref_image("neg", 0.0, label="negative"), "pos": _ref_image("pos", 0.01)}}
    per = {"neg": {"label": "negative", "inter_px": 0, "gt_px": 0, "pred_px": int(0.30 * FRAME),
                   "union_px": int(0.30 * FRAME)},
           "pos": _counts(0.01, 0.005)}
    got = ev.rank_worst(per, ref, n=5)
    assert got[0]["stem"] == "neg" and got[0]["label"] == "negative"
    assert [r["stem"] for r in ev.rank_worst(per, ref, n=5, positives_only=True)] == ["pos"]


def test_the_counts_that_travel_with_each_case():
    rows = {r["stem"]: r for r in ev.rank_worst({k: PER_IMAGE[k] for k in ("img1", "img3")}, REF, n=5)}
    for stem, gt_frac in (("img1", 0.09), ("img3", 0.05)):
        r = rows[stem]
        assert r["missed_px"] == int(gt_frac * FRAME) and r["coverage"] == 0.0 and r["iou"] == 0.0
        assert r["repair_gain"] > 0


def test_a_perfect_image_never_appears():
    assert [r["stem"] for r in ev.rank_worst({k: PER_IMAGE[k] for k in ("img4", "img2")}, REF, n=5)] == ["img2"]


def test_an_image_the_reference_does_not_cover_is_skipped():
    per = {"img2": PER_IMAGE["img2"], "not_in_reference": _counts(0.9, 0.0)}
    assert [r["stem"] for r in ev.rank_worst(per, REF, n=5)] == ["img2"]


def test_the_mask_floor_drops_small_targets_without_moving_the_baseline():
    per = {k: PER_IMAGE[k] for k in ("img1", "img2", "img3")}
    unfiltered = {r["stem"]: r["repair_gain"] for r in ev.rank_worst(per, REF, n=9)}
    filtered = {r["stem"]: r["repair_gain"] for r in ev.rank_worst(per, REF, n=9, min_mask_frac=0.01)}
    assert "img2" in unfiltered and set(filtered) == {"img1", "img3"}
    assert all(abs(g - unfiltered[s]) < 1e-12 for s, g in filtered.items())


def test_ties_break_by_file_name():
    ref = {"images": {"imgB": _ref_image("imgB", 0.02), "imgA": _ref_image("imgA", 0.02)}}
    per = {"imgB": _counts(0.02, 0.0), "imgA": _counts(0.02, 0.0)}
    assert [r["stem"] for r in ev.rank_worst(per, ref, 5)] == ["imgA", "imgB"]


def test_image_facts_flatten_the_measured_axes():
    axes.configure("segmentation", "chair", [])
    f = ev.image_facts(REF["images"]["img1"])
    assert f["mask_frac"] == 0.09 and f["edge_prox"] == "interior" and f["fg_brightness"] == 80.0


def _dossier(**extra):
    return {"file_name": "a.jpg", "stem": "a", "repair_gain": 0.0177, "label": "positive",
            "image_path": "/run/inputs/worst_images/01_a.jpg",
            "segmentation": {"gt_px": 90000, "inter_px": 0, "pred_px": 1000, "fp_px": 1000,
                             "missed_px": 90000, "iou": 0.0, "coverage": 0.0},
            "axes": {"mask_frac": 0.09, "edge_prox": "touching"},
            "style": {"style_prompt": "Dim compact photo, of", "style_notes": "noisy"}, **extra}


def test_the_dossier_leads_with_the_photograph_then_the_outline():
    d = _dossier(crop_path="/run/inputs/worst_images/01_outline_a.jpg")
    lines = [ln for ln in stext.fmt_dossier(1, d).splitlines() if ln.strip()]
    assert "READ THIS PHOTOGRAPH" in lines[1] and "READ THIS OUTLINE" in lines[2] and d["crop_path"] in lines[2]
    body = "\n".join(lines)
    assert "edge_prox=touching" in body and "Dim compact photo, of" in body and "+0.0177" in body
    facts = diagnose._case_facts(stext, 1, d)
    assert "READ THIS" not in facts and "/run/" not in facts and "edge_prox=touching" in facts


def test_a_case_without_an_outline_still_renders_and_a_negative_says_so():
    d = _dossier(label="negative")
    body = stext.fmt_dossier(1, d)
    assert "READ THIS OUTLINE" not in body and "/run/inputs/worst_images/01_a.jpg" in body
    # the paper's wording, kept: it names the label, not the class
    assert body.splitlines()[0].endswith("+0.0177; this image contains NO negative)")


# ---------------------------------------------------------------- ModelFeedback and the style cells
def test_pooled_iou_is_the_headline_estimator_and_an_empty_group_has_none():
    rows = [_counts(0.10, 0.05), _counts(0.30, 0.30, pred_extra=0.10)]
    inter = sum(r["inter_px"] for r in rows)
    union = sum(r["union_px"] for r in rows)
    assert ev.pooled_iou(rows) == round(inter / union, 4)
    neg = {"label": "negative", "inter_px": 0, "gt_px": 0, "pred_px": 0, "union_px": 0}
    assert ev.pooled_iou([neg]) is None
    agg = ev.aggregate_iou({"a": rows, "b": [neg]})
    assert agg["a"]["n_img"] == 2 and agg["a"]["gt_px"] == int(0.40 * FRAME) and agg["b"]["iou"] is None


def test_an_axis_whose_bins_overlap_is_caught():
    counts = {"a": {}, "b": {}}
    assert ev._check_partition({"x": {"n_img": 1}, "y": {"n_img": 1}}, counts, "ax") is None
    assert "double-counted" in ev._check_partition({"x": {"n_img": 2}, "y": {"n_img": 1}}, counts, "ax")


STYLE_DOC = {"instrument": "spec", "model": "test", "class": "chair", "split": "val", "n_images": 3,
             "images": {"a.jpg": {"capture_device": "compact", "degradation": ["noise", "soft_focus"],
                                  "lighting_render": "low_light", "time_of_day": "interior",
                                  "style_prompt": "Dim compact photo, of"},
                        "b.jpg": {"capture_device": "dslr", "degradation": ["clean"],
                                  "lighting_render": "bright_even", "time_of_day": "day",
                                  "style_prompt": "Clean bright photo, of"},
                        "c.jpg": {"capture_device": "compact", "degradation": ["noise"],
                                  "lighting_render": "low_light", "time_of_day": "interior",
                                  "style_prompt": "Dim noisy snapshot, of"}}}


@pytest.fixture
def style_ref(tmp_path):
    p, m = tmp_path / "val_test.yaml", tmp_path / "val.json"
    p.write_text(yaml.safe_dump(STYLE_DOC))
    m.write_text(json.dumps([{"id": s, "label": "positive"} for s in ("a", "b", "c", "d")]))
    return sr.load_style_reference(p, manifest_path=m)


def test_the_style_reference_joins_the_manifest_by_stem(style_ref, tmp_path):
    assert set(style_ref["by_id"]) == {"a", "b", "c"} and style_ref["by_id"]["a"]["lighting_render"] == "low_light"
    other = tmp_path / "other.json"
    other.write_text(json.dumps([{"id": "zzz"}]))
    with pytest.raises(ValueError, match="joined 0 of 1"):
        sr.load_style_reference(tmp_path / "val_test.yaml", manifest_path=other)


def test_style_cells_pool_pixels_and_a_multi_select_image_sits_in_each_of_its_bins(style_ref):
    per = {"a": _counts(0.10, 0.0), "b": _counts(0.10, 0.10), "c": _counts(0.10, 0.05),
           "d": _counts(0.50, 0.0)}                     # d: no style answers, skipped
    st = ev.style_strata(per, style_ref)
    low = st["lighting_render"]["low_light"]
    assert low["n_img"] == 2 and low["iou"] == round(int(0.05 * FRAME) / int(0.20 * FRAME), 4)
    assert st["degradation"]["noise"]["n_img"] == 2 and st["degradation"]["soft_focus"]["n_img"] == 1
    assert list(st["lighting_render"]) == ["low_light", "bright_even"]          # by decreasing n_img
    cells = ev.weakest_cells(st, 0.5, min_n=2)
    assert {(c["facet"], c["bin"]) for c in cells} >= {("lighting_render", "low_light")}
    assert all(c["n_img"] >= 2 for c in cells) and ev.weakest_cells(st, None) == []
    assert ev.weakest_cells(st, 0.5, min_n=3) == []


# ---------------------------------------------------------------- the outline
def test_the_outline_traces_the_mask_in_magenta_and_leaves_the_rest(tmp_path):
    img = tmp_path / "a.jpg"
    Image.fromarray(np.full((60, 80, 3), 128, np.uint8)).save(img)
    mask = np.zeros((60, 80), np.uint8)
    mask[20:40, 30:50] = 1
    out = make_contour_image(img, mask, tmp_path / "01_outline_a.png")
    a = np.array(Image.open(out).convert("RGB")).astype(int)
    assert tuple(a[20, 40]) == (255, 0, 255) and tuple(a[30, 30]) == (255, 0, 255)   # on the boundary
    assert tuple(a[30, 40]) == (128, 128, 128) and tuple(a[5, 5]) == (128, 128, 128)  # inside, outside
    with pytest.raises(ValueError, match="does not match"):
        make_contour_image(img, np.zeros((10, 10), np.uint8), tmp_path / "bad.png")


# ---------------------------------------------------------------- the loop's names, the prompts
def test_a_seg_run_keeps_its_verdict_and_history_in_iou(tmp_path):
    run = Run(C.resolve("chair", 50), tmp_path / "run", tmp_path / "data")
    run.out.mkdir(parents=True)
    assert L.accept_or_reject(run, 1, 0.30, 250)["decision"] == "accept"
    s = run.load_pool_state()
    assert s["accepted_val_iou"] == 0.30 and "accepted_val_AP" not in s and s["history"][0]["val_iou"] == 0.30
    for it, iou in ((1, 0.3), (2, 0.4)):
        run.run_dir(it).mkdir(parents=True)
        run.summary_path(it).write_text(yaml.safe_dump({"iter": it, "val": {"AP": iou}, "heldout": {"AP": iou - 0.1}}))
        L.append_run_md(run, it, {"n_generated": 12, "train_images": 12, "annotation_rate": 1.0,
                                  "n_train": 12 * it, "val_iou": iou, "heldout_iou": iou - 0.1,
                                  "pool_decision": "accept", "is_new_best": it == 2})
    assert L.read_history(run)["best_so_far"]["val_iou"] == 0.4
    md = (run.out / "RUN.md").read_text()
    assert "| iter | pool | val_IoU | heldout_IoU |" in md and "| 2 | 24 | 0.4 |" in md


def test_the_seg_agent_reads_segmentation_prompts():
    seg, det = agents.load_diagnosis_prompt(True, "segmentation"), agents.load_diagnosis_prompt(True, "detection")
    # the paper's seg prompt: detection's plus what works on the image generator, in masks and pixels
    assert "## WHAT ACTUALLY WORKS ON THE IMAGE GENERATOR" in seg and "WHAT ACTUALLY WORKS" not in det
    assert "mask" in seg and "mask" not in det
    assert len(agents.load_diagnosis_prompt(False, "segmentation")) < len(seg)
    assert "magenta" in stext.QWEN_CASE_PROMPT_TMPL and "{facts}" in stext.QWEN_CASE_PROMPT_TMPL
    e = {"iou": 0.41, "pixel_precision": 0.6, "pixel_recall": 0.5, "tp_px": 1, "fp_px": 2, "fn_px": 3}
    assert stext.headline(0.4, 0.3, e).startswith("val_IoU=0.4  heldout_IoU=0.3\nstratified val IoU=0.41")
