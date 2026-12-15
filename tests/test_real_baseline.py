"""The Real baseline (reagent/training/real_baseline.py, scripts/real_baseline.py) and
classification's cross-validation splits (data/new_class/common.py). CPU only, no training."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import pytest
import yaml

from reagent import config as C
from reagent.training import real_baseline as RB

sys.path.insert(0, str(C.REPO / "data" / "new_class"))
import common as NC  # noqa: E402


def _labels(per_class: dict) -> dict:
    return {f"c{ci}_{j}.jpg": ci for ci, n in per_class.items() for j in range(n)}


def test_stratified_cv_spreads_every_class_and_validates_each_image_once():
    labels = _labels({0: 10, 1: 10, 2: 10})
    splits = NC.stratified_cv(labels, 30)
    assert len(splits) == 5
    seen = [f for s in splits for f in s["val"]]
    assert sorted(seen) == sorted(labels)                      # every image in val exactly once
    for s in splits:
        assert sorted(s["train"]) == sorted(set(labels) - set(s["val"]))
        per = {ci: sum(1 for f in s["val"] if labels[f] == ci) for ci in range(3)}
        assert per == {0: 2, 1: 2, 2: 2}
        assert s["val"] == sorted(s["val"]) and s["train"] == sorted(s["train"])
    assert NC.stratified_cv(labels, 30) == splits                # seeded
    assert NC.stratified_cv(labels, 30, seed=1) != splits


def test_stratified_cv_group_sizes_differ_by_at_most_one():
    labels = _labels({0: 3, 1: 4, 2: 6})
    sizes = [len(s["val"]) for s in NC.stratified_cv(labels, 13)]
    assert sum(sizes) == 13 and max(sizes) - min(sizes) <= 1


def test_the_shipped_pets_cv_files_are_the_generators():
    man = C.REPO / "data" / "manifests" / "oxford_pet" / "pets10" / "splits"
    for n in (50, 100, 250, 500):
        fold = json.loads((man / f"fold_{n:04d}.json").read_text())
        for k, split in enumerate(NC.stratified_cv(fold, n)):
            assert (man / NC.cv_name(n, k)).read_text() == NC.dump_indent2(split)


def _det_class(tmp_path: Path) -> Path:
    cdir = tmp_path / "object365" / "helicopter"
    (cdir / "splits").mkdir(parents=True)
    (cdir / "splits" / "cv_0050_cv0.json").write_text(json.dumps({"train": [7, 3], "val": [5]}))
    (cdir / "splits" / "fold_0050_gt.json").write_text(json.dumps({"images": [
        {"id": i, "file_name": f"objects365_v1_{i:08d}.jpg"} for i in (3, 5, 7)]}))
    return cdir


def test_detection_lists_and_data_yaml(tmp_path):
    cfg = C.resolve("helicopter", 50)
    cdir = _det_class(tmp_path)
    assert RB.cv_lists(cfg, cdir, 50, 0) == (["objects365_v1_00000007.jpg", "objects365_v1_00000003.jpg"],
                                              ["objects365_v1_00000005.jpg"])
    fdir = tmp_path / "out" / "helicopter" / "fold0050_cv0"
    inp = RB.write_inputs(cfg, cdir, fdir, 50, 0)
    assert inp["n_train"] == 2 and inp["n_val"] == 1
    lines = (fdir / "inputs" / "train.txt").read_text().split()
    assert lines[0].endswith("object365/helicopter/images/val/objects365_v1_00000007.jpg")
    y = (fdir / "inputs" / "data.yaml").read_text()
    assert "realval.txt" in y and "names: ['helicopter']" in y
    with pytest.raises(FileNotFoundError):
        RB.cv_lists(cfg, cdir, 100, 0)


def test_segmentation_lists_and_head(tmp_path):
    cfg = C.resolve("chair", 50)
    cdir = tmp_path / "ade20k" / "chair"
    (cdir / "splits").mkdir(parents=True)
    (cdir / "splits" / "cv_0050_cv1.json").write_text(json.dumps(
        {"train": [{"id": "ADE_train_1", "label": "positive"}],
         "val": [{"id": "ADE_train_2", "label": "negative"}]}))
    assert RB.cv_lists(cfg, cdir, 50, 1) == (["ADE_train_1.jpg"], ["ADE_train_2.jpg"])
    rec = RB.recipe(cfg)
    cmd = RB.trainer_command(cfg, tmp_path / "f", tmp_path / "f" / "data.yaml", rec)
    assert cmd[cmd.index("--single-head") + 1] == "chair"
    assert cmd[cmd.index("--head-seed") + 1] == str(cfg["train"]["head_init_seed"])
    assert cmd[cmd.index("--batch") + 1] == "16" and cmd[cmd.index("--device") + 1] == "0"
    det = RB.trainer_command(C.resolve("helicopter", 50), tmp_path, tmp_path / "d.yaml",
                             RB.recipe(C.resolve("helicopter", 50)))
    assert "--single-head" not in det


def test_recipe_is_the_papers_fold_50_recipe():
    for cls in ("helicopter", "chair", "pets10"):
        r = RB.recipe(C.resolve(cls, 50))
        assert (r["epochs"], r["patience"], r["batch"], r["seed"], r["n_folds"]) == (300, 50, 16, 42, 5)
    assert RB.recipe(C.resolve("pets10", 50))["imgsz"] == 224
    assert RB.recipe(C.resolve("helicopter", 50), epochs=1)["epochs"] == 1


def test_classification_imagefolder_has_every_class(tmp_path):
    cfg = C.resolve("pets10", 50)
    cdir = tmp_path / "oxford_pet" / "pets10"
    (cdir / "splits").mkdir(parents=True)
    (cdir / "images" / "val").mkdir(parents=True)
    classes = ["Abyssinian", "American Bulldog", "Bengal"]
    (cdir / "classes.json").write_text(json.dumps(classes))
    fold = {"a.jpg": 0, "b.jpg": 1, "c.jpg": 0}
    (cdir / "splits" / "fold_0050.json").write_text(json.dumps(fold))
    (cdir / "splits" / "cv_0050_cv0.json").write_text(json.dumps({"train": ["a.jpg", "b.jpg"], "val": ["c.jpg"]}))
    for f in fold:
        (cdir / "images" / "val" / f).write_bytes(b"x")
    fdir = tmp_path / "out" / "pets10" / "fold0050_cv0"
    inp = RB.write_inputs(cfg, cdir, fdir, 50, 0)
    root = fdir / "inputs" / "imagefolder"
    assert inp["data"] == root
    for split in ("train", "val"):
        assert sorted(p.name for p in (root / split).iterdir()) == ["Abyssinian", "American_Bulldog", "Bengal"]
    link = root / "train" / "American_Bulldog" / "b.jpg"
    assert link.is_symlink() and link.resolve() == (cdir / "images" / "val" / "b.jpg").resolve()
    assert (root / "val" / "Abyssinian" / "c.jpg").exists()


def test_read_val_takes_the_best_epoch(tmp_path):
    p = tmp_path / "results.csv"
    p.write_text("   epoch,  metrics/mIoU,x\n1,0.10,0\n2,0.30,0\n3,0.25,0\n")
    assert RB.read_val(p, "segmentation") == {"metric": "metrics/mIoU", "val": 0.3, "best_epoch": 2,
                                              "epochs_run": 3}


def _scored(cls_dir: Path, n: int, k: int, held: dict, val: float):
    d = cls_dir / f"fold{n:04d}_cv{k}"
    d.mkdir(parents=True)
    (d / "heldout.json").write_text(json.dumps(held))
    (d / "val.json").write_text(json.dumps({"val": val}))


def test_summary_mean_and_population_std(tmp_path):
    cfg = C.resolve("chair", 50)
    cls_dir = tmp_path / "chair"
    vals = [0.1, 0.2, 0.3, 0.4, 0.6]
    for k, v in enumerate(vals):
        _scored(cls_dir, 50, k, {"heldout_mIoU": v}, v / 2)
    _scored(cls_dir, 100, 0, {"heldout_mIoU": 0.5}, 0.4)
    (cls_dir / "fold0100_cv1").mkdir()                     # unscored: not counted
    s = RB.write_summary(cls_dir, cfg, RB.recipe(cfg))
    assert s["metric"] == "AP" and s["metric_name"] == "IoU_fg"
    b = s["budgets"]["50"]
    assert b["n_folds"] == 5 and b["heldout_mean"] == round(statistics.fmean(vals), 6)
    assert b["heldout_std"] == round(statistics.pstdev(vals), 6)
    assert s["budgets"]["100"]["n_folds"] == 1
    assert json.loads((cls_dir / "real_baseline.json").read_text())["budgets"] == s["budgets"]
    md = (cls_dir / "REAL.md").read_text()
    assert "| 50 | 5/5 | 0.3200 ± " in md and "| 100 | 0 | 0.5000 | 0.4000 |" in md


def test_classification_summary_reads_balanced_accuracy(tmp_path):
    cfg = C.resolve("pets10", 50)
    _scored(tmp_path / "pets10", 50, 0, {"heldout_BAL": 0.7, "heldout_ACC": 0.9}, 0.8)
    s = RB.write_summary(tmp_path / "pets10", cfg, RB.recipe(cfg))
    assert s["metric"] == "BAL" and s["budgets"]["50"]["folds"]["0"] == {"val": 0.8, "heldout": 0.7}


def test_a_scored_split_is_skipped(tmp_path):
    class NoRun:
        def run(self, *a, **k):
            raise AssertionError("nothing should run")
    d = tmp_path / "fold0050_cv0"
    d.mkdir()
    (d / "heldout.json").write_text("{}")
    (d / "val.json").write_text("{}")
    job = {"cfg": C.resolve("helicopter", 50), "dir": d, "data_root": tmp_path}
    assert RB.run_fold(job, "cpu", NoRun()) == {"status": "skipped"}


def test_a_fold_folder_made_with_other_settings_is_refused(tmp_path):
    root = tmp_path / "data"
    _det_class(root)
    cfgs = {50: C.resolve("helicopter", 50)}
    jobs = RB.plan(cfgs, [0], tmp_path / "out", root, None)
    assert jobs[0]["dir"] == tmp_path / "out" / "helicopter" / "fold0050_cv0"
    assert (jobs[0]["dir"] / "config.yaml").exists()
    RB.plan(cfgs, [0], tmp_path / "out", root, None)       # the same settings: fine
    with pytest.raises(C.ConfigError):
        RB.plan(cfgs, [0], tmp_path / "out", root, 1)
    with pytest.raises(FileNotFoundError):
        RB.plan(cfgs, [1], tmp_path / "out", root, None)


def test_devices_are_indices_among_the_visible_gpus(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,6")
    assert RB.physical_gpu("1") == "6" and RB.physical_gpu("cpu") == ""
    with pytest.raises(ValueError):
        RB.physical_gpu("2")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert RB.physical_gpu("3") == "3"


def test_relative_folders_give_absolute_trainer_inputs(tmp_path, monkeypatch):
    # `--out runs/real` is the default; ultralytics reads data.yaml's relative paths against the
    # yaml's own folder, so everything written for the trainer must be absolute
    monkeypatch.chdir(tmp_path)
    _det_class(tmp_path / "data")
    (job,) = RB.plan({50: C.resolve("helicopter", 50)}, [0], Path("runs/real"), Path("data"), None)
    assert job["dir"] == tmp_path / "runs" / "real" / "helicopter" / "fold0050_cv0"
    inp = RB.write_inputs(job["cfg"], job["class_dir"], job["dir"], 50, 0)
    doc = yaml.safe_load(Path(inp["data"]).read_text())
    assert Path(doc["train"]).is_absolute() and Path(doc["val"]).is_absolute()
    assert all(Path(x).is_absolute() for x in Path(doc["train"]).read_text().split())
