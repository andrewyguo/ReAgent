"""The training set of one iteration: the synthetic images of every accepted iteration plus this
one's (`pool_iters`), with the real val split as the trainer's validation set (early stopping and
best-weights selection; R is never trained on).

    training_stage/inputs/train.txt      one synthetic image path per line (ultralytics finds each
                                         label by replacing /images/ with /labels/)
    training_stage/inputs/realval.txt    the fold's val images
    training_stage/inputs/data.yaml      the task's (detection: YOLO detect; segmentation: the
                                         semantic dataset's mask folder, label mapping, ignore label)
    training_stage/inputs/pool.json      which iterations, how many images
    training_stage/inputs/pool_metrics.json   the pool's composition (from the manifests)
"""
from __future__ import annotations

import json

from ..properties import composition as comp


def assemble_training_set(run, it: int) -> dict:
    in_dir = run.train_in_dir(it)
    in_dir.mkdir(parents=True, exist_ok=True)
    run.train_out_dir(it).mkdir(parents=True, exist_ok=True)
    pool_iters = run.pool_iters(it)
    per_iter = {k: sorted(run.synth_img_dir(k).glob("*.jpg")) for k in pool_iters}
    imgs = [p for k in pool_iters for p in per_iter[k]]
    n_new = len(per_iter.get(it, []))
    (in_dir / "train.txt").write_text("".join(str(p) + "\n" for p in imgs))

    img_dir = run.val_image_dir()
    val_lines = [str(img_dir / name) for name, _pos in run.task.val_items(run)]
    (in_dir / "realval.txt").write_text("".join(p + "\n" for p in val_lines))
    (in_dir / "data.yaml").write_text(run.task.data_yaml(run, in_dir))
    for stale in (in_dir / "labels.cache", in_dir / "train.cache",
                  run.train_out_dir(it) / "labels.cache"):
        stale.unlink(missing_ok=True)
    (in_dir / "pool.json").write_text(json.dumps({
        "iter": it, "pool_mode": "cumulative",
        "pool_iters": pool_iters, "n_train": len(imgs), "n_new": n_new,
        "per_iteration": {str(k): len(v) for k, v in per_iter.items()},
        "n_val_images": len(val_lines),
        "n_synth": len(imgs),
        "init": "pretrained (every iteration re-inits from the benchmark config's weights)",
    }, indent=2))
    run.pool_metrics_path(it).write_text(json.dumps({
        "iter": it, "pool_iters": pool_iters,
        **comp.compose_from_manifests(run, pool_iters),
    }, indent=2, default=str))
    return {"n_train": len(imgs), "n_new": n_new, "pool_iters": pool_iters,
            "n_synth": len(imgs), "n_real": 0}
