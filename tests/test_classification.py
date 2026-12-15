"""Classification: its config, the per-class allocation and slots, the scene writer's class
assignment, the teacher's label decision, the batch report's fidelity, the ImageFolder pool and the
balanced-accuracy scorer."""
from __future__ import annotations

import json
import random
from types import SimpleNamespace

import numpy as np
import pytest

from reagent import config as C
from reagent.prompts import allocation as A
from reagent.prompts import scenes as S
from reagent.rundir import Run
from reagent.tasks.classification import Classification, infer_prompted_class
from reagent.tasks.classification import imagefolder as IF
from reagent.tasks.classification import text as T
from reagent.training import classify_eval as E

CLASSES = ["Abyssinian", "American Bulldog", "Bengal", "Birman", "Bombay", "Havanese", "Maine Coon",
           "Russian Blue", "Shiba Inu", "Sphynx"]


def _data(tmp_path, n_per_class=2):
    """A tiny pets10 data root: classes.json, the fold-50 val split and its ImageFolder view."""
    d = tmp_path / "data" / "oxford_pet" / "pets10"
    (d / "splits").mkdir(parents=True)
    (d / "classes.json").write_text(json.dumps(CLASSES))
    val = {f"{c.replace(' ', '_')}_{i}.jpg": k for k, c in enumerate(CLASSES) for i in range(n_per_class)}
    (d / "splits" / "fold_0050.json").write_text(json.dumps(val))
    for name, k in val.items():
        v = d / "views" / "fold_0050" / "val" / CLASSES[k].replace(" ", "_")
        v.mkdir(parents=True, exist_ok=True)
        (v / name).write_bytes(b"x")
    return tmp_path / "data"


def _run(tmp_path, *sets, seed=41) -> Run:
    root = _data(tmp_path)
    run = Run(C.resolve("pets10", 50, seed=seed, sets=list(sets)), tmp_path / "run", root)
    run.out.mkdir(parents=True)
    return run


# ---------------------------------------------------------------- config
def test_the_dataset_resolves_with_the_run_seed_and_one_gpu():
    c = C.resolve("pets10", 500, seed=42)
    assert c["class"]["task"] == "classification" and c["class"]["display"] == "pets"
    assert c["prompts"]["seed"] == 42 and c["prompts"]["n_scenes"] == 25
    assert c["training"]["devices"] == "0" and c["train"]["model"] == "yolo26n-cls"
    assert c["styles"]["backend"] == c["image_feedback"]["backend"] == "claude"
    with pytest.raises(C.ConfigError, match="one GPU"):
        C.resolve("pets10", 50, sets=["training.devices=auto"])
    assert C.resolve("fire_extinguisher", 50, seed=3)["prompts"]["seed"] is None


def test_the_ladder_rungs_are_the_feedback_overlays():
    pr_ag = C.resolve("pets10", 50, ablations=["no_df", "no_if", "no_mf", "no_rf"])
    assert pr_ag["feedback"] == {"model": False, "image": False, "distribution": False, "realization": False}
    assert pr_ag["augment"]["mode"] == "fixed" and pr_ag["prompts"]["factorized"] is True


# ---------------------------------------------------------------- allocation and slots
def test_normalization_sums_exactly_with_a_floor_and_degrades_to_even():
    raw = {c: (100 if c == "Bombay" else 0) for c in CLASSES}
    out = A.normalize_allocation(CLASSES, raw, 250, floor=2)
    assert sum(out.values()) == 250 and min(out.values()) == 2 and out["Bombay"] == 232
    assert A.normalize_allocation(CLASSES, {}, 250, floor=2) == A.even_allocation(CLASSES, 250)
    assert set(A.even_allocation(CLASSES, 250).values()) == {25}
    with pytest.raises(ValueError):
        A.normalize_allocation(CLASSES, raw, 15, floor=2)


def test_the_allocation_reply_is_salvaged_and_bad_values_reported():
    body = "Sure!\n```yaml\nreasoning: |\n  more Bombay\nallocation:\n  Bombay: 40\n  Sphynx: lots\n  Pug: 9\n```\nok"
    reasoning, alloc, notes = A.parse_allocation_reply(body, CLASSES)
    assert reasoning == "more Bombay" and alloc == {"Bombay": 40}
    assert any("Pug" in n for n in notes) and any("Sphynx" in n for n in notes)
    assert A.parse_allocation_reply("no yaml here", CLASSES)[1] is None


def test_slots_follow_the_budget_with_one_each_and_the_assignment_is_seeded():
    budgets = A.even_allocation(CLASSES, 250)
    slots = A.allocate_slots(CLASSES, budgets, 25)
    assert sum(slots.values()) == 25 and list(slots.values()) == [3, 3, 3, 3, 3, 2, 2, 2, 2, 2]
    a1, a2 = (A.class_assignment(CLASSES, slots, 41, 2) for _ in range(2))
    assert a1 == a2 and sorted(a1) == sorted(c for c in CLASSES for _ in range(slots[c]))
    assert a1 != A.class_assignment(CLASSES, slots, 42, 2)
    with pytest.raises(ValueError, match="at least one"):
        A.allocate_slots(CLASSES, budgets, 9)


def test_answers_land_on_the_slot_of_the_class_they_name():
    assigned = ["Bengal", "Bombay", "Sphynx"]
    # two answers for Bombay first, none for Sphynx: the paper's positional rule mislabelled these
    ents = [{"class": "bombay", "text": "b1"}, {"class": "Bombay", "text": "b2"},
            {"class": "Bengal", "text": "g"}]
    pairs, mode, idx = A.slot_entries(ents, assigned)
    assert mode == "by_class" and [(c, e["text"]) for c, e in pairs] == [("Bengal", "g"), ("Bombay", "b1")]
    assert idx == [2, 0]
    pairs, mode, _ = A.slot_entries([{"text": "x"}, {"text": "y"}], assigned)
    assert mode == "positional" and [c for c, _ in pairs] == ["Bengal", "Bombay"]


def test_weights_are_rescaled_to_each_classes_budget_and_balance_is_checked():
    from reagent.prompts.prompt_set import PromptSet
    budgets = {"Bengal": 30, "Bombay": 10}
    written = [{"id": "p001", "cls": "Bengal", "weight": 1, "text": "a"},
               {"id": "p002", "cls": "Bengal", "weight": 3, "text": "b"},
               {"id": "p003", "cls": "Bombay", "weight": 5, "text": "c"}]
    A.rescale_to_budgets(written, budgets)
    ps = PromptSet([dict(e) for e in written], iter=2, quota=40)
    ps.normalize_weights(40)
    assert A.assert_class_balance(ps.entries, budgets, 40, 2) == {"Bengal": 30, "Bombay": 10}
    with pytest.raises(RuntimeError, match="no class"):
        A.assert_class_balance([{"cls": None, "weight": 5}], budgets, 5, 2)
    with pytest.raises(RuntimeError, match="not honoured|realized"):
        A.assert_class_balance([{"cls": "Bengal", "weight": 2}, {"cls": "Bengal", "weight": 2}],
                               {"Bengal": 30}, 4, 2)


def test_iteration_one_and_modelfeedback_off_split_evenly_without_a_call(tmp_path):
    run = _run(tmp_path)
    assert A.decide(run, 1, None, CLASSES, 250, "", run.out, 41, None, None)["source"] == "even_iter1"
    off = _run(tmp_path / "off", "feedback.model=false")
    d = A.decide(off, 3, None, CLASSES, 250, "fb", off.out, 41, None, None)
    assert d["source"] == "even_distonly" and d["allocation"] == A.even_allocation(CLASSES, 250)


# ---------------------------------------------------------------- the scene writer
def test_a_batch_names_each_slots_class_and_only_its_classes_budgets():
    secs = dict(T.scene_sections("pets", 250, 3, "", "guide", 1, 2, assigned_classes=["Bengal", "Bombay", "Bengal"],
                                 class_budgets=A.even_allocation(CLASSES, 250)))
    body = secs["MANDATORY CLASS ASSIGNMENT FOR THIS BATCH"]
    assert "prompt 1: Bengal\n  prompt 2: Bombay\n  prompt 3: Bengal" in body
    assert "Bengal: 25 images\n  Bombay: 25 images" in body and "Sphynx" not in body
    assert "class: <the class assigned to this slot" in secs["OUTPUT FORMAT"]
    assert "'pets' image classifier" in secs["YOUR ROLE"]
    plain = dict(T.scene_sections("pets", 250, 1, "", "g", 1, 1, plain_format=True, assigned_classes=["Bombay"]))
    assert "40-90 WORDS" not in plain["OUTPUT FORMAT"]


def test_the_guide_lists_the_classes_and_answers_keep_their_class(tmp_path):
    g = S.load_guidelines("pets", "prompt_writing_brief.md", "classification", classes=CLASSES)
    assert "[CLASS_LIST]" not in g and "Abyssinian, American Bulldog, Bengal" in g and "[TARGET]" not in g
    _r, ents = S._extract_yaml("reasoning: |\n  r\nprompts:\n  - class: Bombay\n    weight: 2\n    text: a cat\n"
                               "  - weight: 1\n    text: b cat\n")
    assert ents == [{"weight": 2, "text": "a cat", "class": "Bombay"}, {"weight": 1, "text": "b cat"}]


def test_the_plan_carries_the_class_for_classification_only(tmp_path):
    from reagent.generation.plan import PLAN_FIELDS, plan_fields
    assert plan_fields(_run(tmp_path)) == PLAN_FIELDS + ["cls"]
    det = Run(C.resolve("fire_extinguisher", 50), tmp_path / "det", tmp_path / "data")
    assert plan_fields(det) == PLAN_FIELDS


# ---------------------------------------------------------------- the teacher's decision
class _Teacher:
    def __init__(self, label, conf, top5):
        self.out = (label, conf, top5)

    def annotate_images(self, paths, prompted):
        idx, conf, top5 = self.out
        p = prompted[0]
        pi = CLASSES.index(p) if p else None
        return [{"label_idx": idx, "label_name": CLASSES[idx], "conf": conf, "top5": top5,
                 "prompted_class": p, "agrees_with_prompt": (CLASSES[idx] == p) if p else None,
                 "prompted_in_top5": (pi in top5) if pi is not None else None}]


def test_a_relabel_is_kept_and_an_off_prompt_image_is_dropped(tmp_path):
    run, task = _run(tmp_path), Classification()
    ann = task.annotate(_Teacher(4, 0.9, [4, 2, 1, 0, 3]), "x.jpg", run, {"cls": "Bengal", "prompt": ""})
    rec = task.annotation_record(ann)
    assert task.accepted(ann) and rec["label"] == "Bombay" and rec["agrees"] is False
    ann = task.annotate(_Teacher(4, 0.9, [4, 2, 1, 0, 3]), "x.jpg", run, {"cls": "Sphynx", "prompt": ""})
    assert not task.accepted(ann) and "not in teacher top-5" in ann["reject_reason"]
    ann = task.annotate(_Teacher(4, 0.05, [4, 9, 1, 0, 3]), "x.jpg", run, {"cls": "Sphynx", "prompt": ""})
    assert "min_conf" in ann["reject_reason"]
    # a row without a class: the class the prompt names (the longest match)
    ann = task.annotate(_Teacher(8, 0.9, [8]), "x.jpg", run, {"cls": "", "prompt": "a Shiba Inu on a rug"})
    assert ann["prompted_class"] == "Shiba Inu" and task.accepted(ann)
    assert infer_prompted_class("a Maine Coon and a coon", CLASSES) == "Maine Coon"
    assert infer_prompted_class("a dog", CLASSES) is None


def test_fidelity_and_per_prompt_agreement():
    task = Classification()
    rows = [{"outcome": "annotated", "teacher_label": "Bengal", "agrees": True, "prompted_class": "Bengal"},
            {"outcome": "annotated", "teacher_label": "Bombay", "agrees": False, "prompted_class": "Bengal"},
            {"outcome": "unannotatable", "teacher_label": "Birman", "agrees": False, "prompted_class": "Sphynx"}]
    head, tail = task.batch_counts([({}, r) for r in rows])
    f = head["fidelity"]
    assert f["agreement_rate"] == 0.5 and f["unannotatable_rate"] == round(1 / 3, 4)
    assert f["per_class"] == {"Bengal": {"n": 2, "agreement": 0.5}} and tail == {}
    assert head["teacher_label_counts"] == {"Bengal": 1, "Bombay": 1}
    st = {"agreed": 0}
    for r in rows:
        task.count_prompt(st, r)
    assert st == {"agreed": 1}


# ---------------------------------------------------------------- the pool and the scorer
def test_the_pool_is_an_imagefolder_with_every_class_and_the_real_val_view(tmp_path):
    run = _run(tmp_path)
    for it, names in ((1, [("Bengal", "i01_c00000")]), (2, [("Bombay", "i02_c00003"), ("Bengal", "i02_c00004")])):
        for cls, cand in names:
            p = run.synth_dir(it) / cls / f"{cand}.jpg"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"jpg")
    run.pool_state_path().write_text(json.dumps({"accepted_iters": [1], "provisional_iters": []}))
    comp = IF.assemble(run, 2)
    root = run.train_in_dir(2) / "imagefolder"
    assert comp["n_train"] == 3 and comp["n_new"] == 2 and comp["pool_iters"] == [1, 2]
    assert sorted(p.name for p in (root / "train").iterdir()) == sorted(c.replace(" ", "_") for c in CLASSES)
    assert (root / "train" / "Bengal" / "iter1_i01_c00000.jpg").is_symlink()
    assert (root / "val").resolve() == IF.val_view(run).resolve() and IF.count_train(run.train_in_dir(2)) == 3


def test_balanced_accuracy_weighs_every_class_equally(tmp_path):
    classes = ["A B", "C"]
    labels = {f"a{i}.jpg": 0 for i in range(8)} | {"c0.jpg": 1, "c1.jpg": 1}

    class _Model:
        names = {0: "A_B", 1: "C"}

        def predict(self, path, imgsz, verbose):           # every image predicted as class 0
            return [SimpleNamespace(probs=SimpleNamespace(data=SimpleNamespace(
                cpu=lambda: SimpleNamespace(numpy=lambda: np.array([0.9, 0.1])))))]
    r = E.evaluate_classification(_Model(), tmp_path, labels, classes)
    assert r["top1"] == 0.8 and r["balanced_accuracy"] == 0.5 and r["worst_class_recall"] == 0.0
    assert r["confusions"] == [("C", "A B", 2)]
    _Model.names = {0: "A_B", 1: "Z"}
    with pytest.raises(SystemExit, match="not one of"):
        E.evaluate_classification(_Model(), tmp_path, labels, classes)


def test_the_assignment_shuffle_matches_the_paper_rule():
    slots = A.allocate_slots(CLASSES, A.even_allocation(CLASSES, 250), 25)
    want = [c for c in CLASSES for _ in range(slots[c])]
    random.Random("assign|41|3").shuffle(want)
    assert A.class_assignment(CLASSES, slots, 41, 3) == want
