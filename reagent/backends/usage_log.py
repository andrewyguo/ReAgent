"""Per-call token accounting for the local Qwen server.

Every completion the harness gets back appends one line to the run's `llm_usage.jsonl`:

    {"ts", "iter", "component", "model", "prompt_tokens", "completion_tokens", "cached_tokens",
     "n_images", "latency_s", "finish_reason", "pid"}

`component` names what the call was for (the client's `usage_tag`: prompt_authoring,
style_writing, vlm_instrument, style_agent, image_agent, diagnosis_agent, ...). Claude calls
report their own cost, so this covers the Qwen half of a run.

`configure()` names the file and `set_iter()` the iteration stamped on each line; both go through
the environment so child processes inherit them. Unconfigured, nothing is logged. Logging never
raises: accounting must not be able to stop a run.
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

_ENV_PATH = "REAGENT_USAGE_LOG"
_ENV_ITER = "REAGENT_USAGE_ITER"
_lock = threading.Lock()
_warned = False


def configure(path) -> None:
    os.environ[_ENV_PATH] = str(path)


def set_iter(it) -> None:
    os.environ[_ENV_ITER] = "" if it is None else str(it)


def record(component: str, usage: dict | None, *, model: str | None = None, n_images: int = 0,
           latency_s: float | None = None, finish_reason: str | None = None) -> None:
    global _warned
    path = os.environ.get(_ENV_PATH)
    if not path:
        return
    u = usage or {}
    details = u.get("prompt_tokens_details") or {}
    it = os.environ.get(_ENV_ITER) or None
    rec = {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "iter": int(it) if it and it.lstrip("-").isdigit() else it,
        "component": component, "model": model,
        "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
        "cached_tokens": details.get("cached_tokens") if isinstance(details, dict) else None,
        "n_images": int(n_images),
        "latency_s": None if latency_s is None else round(float(latency_s), 3),
        "finish_reason": finish_reason, "pid": os.getpid(),
    }
    try:
        p = Path(path)
        if not p.parent.exists():
            return
        with _lock, open(p, "a") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception as e:  # noqa: BLE001 - accounting must never take a run down
        if not _warned:
            _warned = True
            print(f"[usage_log] WARNING could not write {path}: {e!r} (further errors silent)",
                  flush=True)
