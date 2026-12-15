"""Task adapters: the only task-specific code. See base.py for what an adapter provides."""
from __future__ import annotations

from .base import TaskAdapter

TASKS = ("detection", "segmentation", "classification")


def get_task(name: str) -> TaskAdapter:
    if name == "detection":
        from .detection import Detection
        return Detection()
    if name == "segmentation":
        from .segmentation import Segmentation
        return Segmentation()
    if name == "classification":
        from .classification import Classification
        return Classification()
    raise KeyError(f"no task adapter {name!r} (have: {', '.join(TASKS)})")
