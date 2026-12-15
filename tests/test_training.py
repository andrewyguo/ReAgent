"""Training helpers: patience, devices and batch, the DDP last-batch guard, the pool, evaluation."""
from __future__ import annotations

import json
from pathlib import Path

from reagent import config as C
from reagent.rundir import Run
from reagent.training import evaluate as E
from reagent.training import train as T
from reagent.training.pool import assemble_training_set


def _run(tmp_path, *sets):
    return Run(C.resolve("fire_extinguisher", 50, sets=list(sets)), tmp_path / "run", tmp_path / "data")


def test_patience_is_capped_then_scaled_then_floored(tmp_path):
    run = _run(tmp_path)
    assert [T.epochs_and_patience(run, n) for n in (835, 4000, 10000, 40000)] == \
        [(300, 50), (300, 50), (300, 20), (300, 10)]


def test_devices_and_batch(tmp_path):
    assert T.device_batch_args(_run(tmp_path)) == (["--device", "auto", "--per-gpu-batch", 16], True)
    assert T.device_batch_args(_run(tmp_path), force_device="0")[1] is False
    assert T.device_batch_args(_run(tmp_path, "training.devices=[0, 1]"))[0][:2] == ["--device", "0,1"]


def test_ddp_singleton_last_batch_guard(tmp_path, monkeypatch):
    run = _run(tmp_path)
    (tmp_path / "train.txt").write_text("".join(f"/x/{i}.jpg\n" for i in range(1025)))
    monkeypatch.setattr(T, "resolved_world_size", lambda r: 4)
    assert T.avoid_singleton_last_batch(run, tmp_path) == 1024
    monkeypatch.setattr(T, "resolved_world_size", lambda r: 1)
    assert T.avoid_singleton_last_batch(run, tmp_path) == 1024


def test_pool_assembly(tmp_path):
    data = tmp_path / "data" / "object365" / "fire_extinguisher" / "splits"
    data.mkdir(parents=True)
    (data / "fold_0050_gt.json").write_text(json.dumps(
        {"images": [{"id": 1, "file_name": "a.jpg"}, {"id": 2, "file_name": "b.jpg"}],
         "annotations": [{"image_id": 1, "bbox": [0, 0, 1, 1]}], "categories": []}))
    run = _run(tmp_path)
    for it in (1, 2):
        run.ensure_stage_dirs(it)
        (run.synth_img_dir(it)).mkdir(parents=True, exist_ok=True)
        for k in range(it + 1):
            (run.synth_img_dir(it) / f"i0{it}_c0000{k}.jpg").write_text("x")
    run.save_pool_state({**run.load_pool_state(), "accepted_iters": [1]})
    comp = assemble_training_set(run, 2)
    assert comp["pool_iters"] == [1, 2] and comp["n_train"] == 5 and comp["n_new"] == 3
    assert (run.train_in_dir(2) / "data.yaml").read_text().endswith("names: ['fire_extinguisher']\n")
    assert (run.train_in_dir(2) / "realval.txt").read_text().count("\n") == 2


def test_greedy_precision_recall_and_class_index(tmp_path):
    from pycocotools.coco import COCO
    gt_path = tmp_path / "gt.json"
    gt_path.write_text(json.dumps({"images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 100}],
                                   "annotations": [{"id": 1, "image_id": 1, "category_id": 7, "bbox": [10, 10, 20, 20],
                                                    "area": 400, "iscrowd": 0}],
                                   "categories": [{"id": 7, "name": "x"}]}))
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(gt_path))
    dets = [{"image_id": 1, "bbox": [11, 11, 20, 20], "score": 0.9},
            {"image_id": 1, "bbox": [60, 60, 10, 10], "score": 0.8},
            {"image_id": 1, "bbox": [10, 10, 20, 20], "score": 0.1}]
    pr = E.greedy_precision_recall(dets, gt, [1], 7)
    assert (pr["tp"], pr["fp"], pr["fn"]) == (1, 1, 0)
    model = type("M", (), {"names": {0: "fire_extinguisher_fold0050"}})()
    assert E.derive_model_class_index(model, "fire_extinguisher") == 0
    model.names = {0: "cat", 1: "dog"}
    assert E.derive_model_class_index(model, "fire_extinguisher") is None


def test_a_resumed_training_does_not_mix_with_the_interrupted_one(tmp_path, monkeypatch):
    """A run killed mid-training leaves results.csv rows (and maybe a best.pt) behind; the retrain
    must start clean, with the interrupted attempt's outputs kept aside."""
    import asyncio
    run = _run(tmp_path, "training.epochs_cap=1")
    run.ensure_stage_dirs(1)
    (run.train_in_dir(1) / "train.txt").write_text("".join(f"/x/{i}.jpg\n" for i in range(12)))
    out = run.train_out_dir(1)
    (out / "results.csv").write_text("epoch,time,metrics/mAP50-95(B)\n1,10.0,0.1\n")

    async def fake_sh(cmd, cwd, log, **kw):
        assert not (out / "results.csv").exists()
        with open(out / "results.csv", "a") as f:
            f.write("epoch,time,metrics/mAP50-95(B)\n1,11.0,0.1\n")
        run.weights_path(1).parent.mkdir(parents=True, exist_ok=True)
        run.weights_path(1).write_text("w")
        return 0, ""
    monkeypatch.setattr(T, "sh", fake_sh)
    tr = asyncio.run(T.train(run, 1))
    assert tr["epochs_run"] == 1 and tr["best_epoch_frac"] == 1.0
    assert (out.parent / "outputs.interrupted" / "results.csv").read_text().endswith("1,10.0,0.1\n")


def test_leaving_the_runner_early_kills_the_child(tmp_path):
    """Ctrl-C (a cancelled run) must not leave the trainer running in its own session."""
    import asyncio
    import os
    import sys
    pid_file = tmp_path / "pid"

    async def main():
        child = [sys.executable, "-c", f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(120)"]
        task = asyncio.ensure_future(T.sh(child, cwd=tmp_path, log=tmp_path / "log.txt"))
        for _ in range(100):
            await asyncio.sleep(0.05)
            if pid_file.exists() and pid_file.read_text():
                break
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    asyncio.run(main())
    pid = int(pid_file.read_text())
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        import time
        time.sleep(0.1)
    raise AssertionError(f"child {pid} survived its cancelled runner")


def test_the_amp_check_uses_the_pinned_yolo26n(tmp_path, monkeypatch):
    """ultralytics' AMP self-check reads yolo26n.pt from ultralytics.utils.WEIGHTS_DIR (downloading
    it into ./weights when missing): during training it is redirected to $REAGENT_MODELS/yolo, and
    for multi-GPU children the pinned file is linked into the configured directory, then removed."""
    import ultralytics.utils as uu

    from reagent.training.yolo_train import pinned_amp_weights
    models = tmp_path / "models"
    (models / "yolo").mkdir(parents=True)
    (models / "yolo" / "yolo26n.pt").write_bytes(b"pinned")
    monkeypatch.setenv("REAGENT_MODELS", str(models))
    run = tmp_path / "run"
    run.mkdir()
    monkeypatch.chdir(run)
    monkeypatch.setattr(uu, "WEIGHTS_DIR", Path("weights"))     # ultralytics' default: relative

    with pinned_amp_weights(multi_gpu=False):
        assert uu.WEIGHTS_DIR == models / "yolo"
        assert not (run / "weights").exists()
    assert uu.WEIGHTS_DIR == Path("weights") and not (run / "weights").exists()

    with pinned_amp_weights(multi_gpu=True):
        link = run / "weights" / "yolo26n.pt"
        assert link.is_symlink() and link.resolve() == (models / "yolo" / "yolo26n.pt").resolve()
    assert not (run / "weights").exists()                       # link and the directory removed

    (models / "yolo" / "yolo26n.pt").unlink()                    # nothing pinned: left alone
    with pinned_amp_weights(multi_gpu=True):
        assert uu.WEIGHTS_DIR == Path("weights") and not (run / "weights").exists()
