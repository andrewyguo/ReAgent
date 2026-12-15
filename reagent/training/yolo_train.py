"""The trainer: one YOLO training run, as a subprocess of the loop (training/train.py).

    python -m reagent.training.yolo_train --data data.yaml --weights yolo26n.pt --project DIR \
        --name outputs --epochs 300 --patience 50 --imgsz 640 --seed 42 --deterministic true \
        --device auto --per-gpu-batch 16 [--single-head chair --head-seed 42 --head-out m0.pt]

Detection: from the COCO-pretrained weights, with the head rebuilt for one class by ultralytics.
Segmentation (`--single-head`): the Cityscapes-pretrained YOLO26n-sem's head is first cut to one
class (tasks/segmentation/heads.py; the new head drawn with `--head-seed`, or unseeded with
`none`), written to `--head-out` and trained from there. `--device auto` uses every visible GPU
(ultralytics DDP); the global batch is the per-GPU batch times the GPU count, so the per-rank
(BatchNorm) batch stays the recipe on any machine. Without a GPU it trains on the CPU.
"""
from __future__ import annotations

import argparse
import os
import sys
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def pinned_amp_weights(multi_gpu: bool):
    """ultralytics' AMP self-check (`check_amp`, before the first epoch on a GPU) runs a reference
    yolo26n.pt from ultralytics' weights directory, and downloads it from GitHub when it is not
    there; with ultralytics' default settings that directory is ./weights, i.e. the run directory.
    Point the check at the pinned yolo26n.pt instead ($REAGENT_MODELS/yolo, the same v8.4.0 file;
    scripts/download_models.py), so training needs no network for it and leaves no unpinned copy in
    the run. The check itself is unchanged, and so is training (whatever the task, the check loads
    the detection model).

    In this process the weights directory is redirected. ultralytics' multi-GPU (DDP) training
    starts fresh processes that read the directory from ultralytics' settings, so for those the
    pinned file is also linked there for the duration of the training, and the link (and a
    directory it had to create) removed afterwards."""
    import ultralytics.utils as uu

    from reagent.models import yolo_dir
    pinned = yolo_dir() / "yolo26n.pt"
    if not pinned.is_file():               # nothing pinned: ultralytics' own behaviour
        yield
        return
    configured = Path(uu.WEIGHTS_DIR)
    made_dir = link = None
    if multi_gpu and not (configured / "yolo26n.pt").exists():
        if not configured.exists():
            configured.mkdir(parents=True)
            made_dir = configured
        link = configured / "yolo26n.pt"
        link.symlink_to(pinned)
    uu.WEIGHTS_DIR = pinned.parent
    try:
        yield
    finally:
        uu.WEIGHTS_DIR = configured
        if link is not None and link.is_symlink():
            link.unlink()
        if made_dir is not None and made_dir.exists() and not any(made_dir.iterdir()):
            made_dir.rmdir()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", required=True, help="the S_0 checkpoint (yolo26n.pt)")
    ap.add_argument("--project", required=True)
    ap.add_argument("--name", default="outputs")
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--patience", type=int, required=True, help="0 disables early stopping")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--deterministic", default="true")
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=None, help="global batch")
    ap.add_argument("--per-gpu-batch", type=int, default=None)
    ap.add_argument("--single-head", default=None, metavar="CLASS",
                    help="segmentation: cut the checkpoint's head to this one class first")
    ap.add_argument("--head-seed", default="none", help="seeds the new head: an integer, or none")
    ap.add_argument("--head-out", default=None, help="where the one-class checkpoint is written")
    a = ap.parse_args(argv)
    if a.batch and a.per_gpu_batch:
        sys.exit("[train] FATAL: pass --batch (global) or --per-gpu-batch, not both.")
    batch = a.batch or 16
    deterministic = str(a.deterministic).lower() in ("1", "true", "yes")

    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        device = "cpu"
    elif str(a.device).strip().lower() == "auto":
        device = list(range(torch.cuda.device_count())) or "cpu"
    else:
        ids = [int(d) for d in str(a.device).split(",") if d.strip() != ""]
        if not ids:
            sys.exit(f"[train] FATAL: --device {a.device!r} parsed to no devices")
        device = ids[0] if len(ids) == 1 else ids
    world_size = len(device) if isinstance(device, list) else 1
    if a.per_gpu_batch:
        batch = a.per_gpu_batch * world_size
    if world_size > 1 and batch % world_size:
        sys.exit(f"[train] FATAL: --batch {batch} is not a multiple of the {world_size} devices")
    if world_size > 1:
        os.environ.setdefault("NCCL_P2P_DISABLE", "1")
        os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")
        os.environ.setdefault("NCCL_DEBUG", "WARN")

    if not os.path.exists(a.weights):
        sys.exit(f"[train] FATAL: missing S_0 weights {a.weights} (scripts/download_models.py)")
    if a.single_head:
        from reagent.tasks.segmentation.heads import make_single_head
        head_seed = None if str(a.head_seed).strip().lower() in ("", "none", "null") \
            else int(a.head_seed)
        m0 = a.head_out or os.path.join(os.path.dirname(a.project.rstrip(os.sep)) or a.project,
                                        f"m0_{a.single_head}_init.pt")
        make_single_head(a.weights, a.single_head, m0, seed=head_seed)
        model = YOLO(m0)
        init_desc = f"pretrained<-{os.path.basename(a.weights)}+freshhead(seed={head_seed})"
        extra = {}
    else:
        model = YOLO(a.weights)             # COCO-pretrained; the head is rebuilt to nc
        init_desc = f"pretrained<-{os.path.basename(a.weights)}"
        extra = {"pretrained": True}
    print(f"[train] init={init_desc} epochs={a.epochs} "
          f"imgsz={a.imgsz} batch={batch} seed={a.seed} deterministic={deterministic} "
          f"patience={a.patience} device={device}", flush=True)
    with pinned_amp_weights(multi_gpu=world_size > 1):
        model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=batch,
                    seed=a.seed, deterministic=deterministic, patience=a.patience,
                    **extra, resume=False, val=True,
                    project=a.project, name=a.name, exist_ok=True,
                    device=device, verbose=True, plots=False, save_period=-1)
    print(f"[train] DONE -> {os.path.join(a.project, a.name, 'weights', 'best.pt')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
