"""Head surgery: the Cityscapes-pretrained YOLO26n-sem (19 classes) with its head cut to one class.

The final 1x1 convolution of the SemanticSegment head, and of its auxiliary head, is replaced by a
one-channel convolution; the backbone, the neck and the 3x3 convolutions before those layers stay
pretrained. None of the paper's classes (chair, lamp, painting) has a Cityscapes counterpart, so
the new head starts fresh. Its initialization is drawn with `seed` (`train.head_init_seed`); the
paper's runs drew it unseeded (`seed=None`), so the same data trained differently on every run.
"""
from __future__ import annotations

from pathlib import Path


def make_single_head(weights, target_class: str, out_path, seed: int | None = None):
    """Rebuild `weights`' head for one class named `target_class`, save it to `out_path` and
    return the model."""
    import torch
    import torch.nn as nn
    from ultralytics import YOLO
    from ultralytics.nn.modules.head import SemanticSegment

    model = YOLO(str(weights))
    head = model.model.model[-1]
    if not isinstance(head, SemanticSegment):
        raise TypeError(f"[heads] expected a SemanticSegment head, got {type(head)}")
    with torch.random.fork_rng(devices=[]):
        if seed is not None:
            torch.manual_seed(int(seed))
        for seq in (head.classifier, head.aux_head):
            if seq is not None:
                seq[-1] = nn.Conv2d(seq[-1].in_channels, 1, kernel_size=1)
    head.nc = 1
    model.model.nc = 1
    model.model.names = {0: target_class}
    if isinstance(model.model.yaml, dict):
        model.model.yaml["nc"] = 1
        model.model.yaml["names"] = {0: target_class}
    print(f"[heads] '{target_class}' head: 1 channel, fresh "
          f"({'seed ' + str(seed) if seed is not None else 'unseeded'}), trunk pretrained from "
          f"{Path(weights).name}", flush=True)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out_path))
    return model
