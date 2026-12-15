"""Classification's teacher probe: a linear head on frozen DINOv3-B features of the fold's real val
images (teacher_probe.pt, read by tasks/classification/teacher.py).

The recipe is the paper's committed one (VECA A.5.1): features from the
frozen backbone in bf16 (short side resized to 288, center crop 256, the checkpoint's normalisation,
the pooled/CLS output), then SGD with momentum 0.9, lr 0.05, no weight decay, batch 128 drawn with
replacement, 12,500 steps on a cosine schedule, seed 42. The probe the paper's runs used was trained
on the val images by a script that is lost; with no other images to
select a checkpoint on, this keeps the last step. The shipped probes are the paper's; this trainer is
for new data; rebuilt with it, the paper's probes come out within a small tolerance of the shipped ones.

`heldout_acc` (the held-out split's accuracy) and `train_agreement` (the val images' accuracy) are
recorded for information only: nothing is selected on them.
"""
from __future__ import annotations

import json
from pathlib import Path

CROP, RESIZE = 256, 288
STEPS = 12_500
BATCH = 128
LR = 0.05
MOMENTUM = 0.9
SEED = 42
RECIPE = ("VECA arXiv:2605.12491 A.5.1 on the fold's val images: frozen DINOv3-B (bf16, short side "
          "288, center crop 256), SGD m0.9 lr0.05 wd0 bs128, 12500 steps cosine, seed 42, last step")


def load_backbone(device: str):
    import torch
    from transformers import AutoModel, AutoProcessor

    from ..models import HF_MODELS, pretrained
    d = HF_MODELS["dinov3"]
    source, kw = pretrained(d.repo, d.revision)
    model = AutoModel.from_pretrained(source, dtype=torch.bfloat16, **kw).to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    proc = AutoProcessor.from_pretrained(source, **kw)
    return model, getattr(proc, "image_processor", proc), d


def extract_features(model, proc, paths: list, device: str, batch: int = 64,
                     progress: str = ""):
    """The global feature of each image, preprocessed as the teacher preprocesses (float32, [N, D])."""
    import torch
    import torchvision.transforms.functional as TF
    from PIL import Image
    feats = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            ims = []
            for p in paths[i:i + batch]:
                im = Image.open(p).convert("RGB")
                w, h = im.size
                s = RESIZE / min(w, h)
                im = im.resize((round(w * s), round(h * s)))
                ims.append(TF.center_crop(im, CROP))
            ii = proc(images=ims, return_tensors="pt", do_resize=False,
                      do_center_crop=False).to(device)
            pv = ii["pixel_values"].to(model.dtype)
            if hasattr(model, "get_image_features"):
                g = model.get_image_features(pixel_values=pv)
                g = g if hasattr(g, "norm") else g.pooler_output
            else:
                out = model(pixel_values=pv)
                g = out.pooler_output if getattr(out, "pooler_output", None) is not None \
                    else out.last_hidden_state[:, 0]
            feats.append(g.float().cpu())
            if progress:
                print(f"[{progress}] features {min(i + batch, len(paths))}/{len(paths)}", flush=True)
    return torch.cat(feats)


def fit(X, y, n_classes: int, device: str = "cpu", seed: int = SEED, steps: int = STEPS):
    """The linear head after `steps` of the recipe's SGD (W [C, D], b [C], on the CPU)."""
    import torch
    torch.manual_seed(seed)
    head = torch.nn.Linear(X.shape[1], n_classes).to(device)
    opt = torch.optim.SGD(head.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    lossf = torch.nn.CrossEntropyLoss()
    Xd, yd = X.to(device), y.to(device)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, len(Xd), (BATCH,), generator=g).to(device)
        loss = lossf(head(Xd[idx]), yd[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return head.weight.detach().cpu().clone(), head.bias.detach().cpu().clone()


def accuracy(W, b, X, y) -> float:
    return float(((X @ W.T + b).argmax(1) == y).float().mean())


def train_probe(run, device: str | None = None) -> dict:
    """The probe for the run's dataset and fold, as teacher_probe.pt's dict."""
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    classes = run.classes
    val = json.loads(run.val_selection_path().read_text())
    held = json.loads(run.heldout_selection_path().read_text())
    vf, hf = sorted(val), sorted(held)
    model, proc, d = load_backbone(device)
    Xv = extract_features(model, proc, [run.val_image_dir() / f for f in vf], device, progress="probe val")
    Xh = extract_features(model, proc, [run.heldout_image_dir() / f for f in hf], device,
                          progress="probe heldout")
    yv = torch.tensor([int(val[f]) for f in vf])
    yh = torch.tensor([int(held[f]) for f in hf])
    W, b = fit(Xv, yv, len(classes), device)
    return {"W": W, "b": b, "classes": list(classes), "model": d.repo, "revision": d.revision,
            "crop": CROP, "resize": RESIZE, "trained_on": "val", "real_n": run.real_n,
            "heldout_acc": accuracy(W, b, Xh, yh), "train_agreement": accuracy(W, b, Xv, yv),
            "recipe": RECIPE}


def write(probe: dict, path: Path) -> None:
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(probe, tmp)
    tmp.replace(path)
