"""What every tool handler shares: the run it acts on, and the result format.

The handlers run inside the agent's tool calls, so they reach the run through `bind(run)` (done by
the diagnosis stage before any agent is called) and act on `run.current_iter`.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

_RUN = None


def bind(run):
    """Make `run` the run every tool handler acts on."""
    global _RUN
    _RUN = run
    return run


def current():
    if _RUN is None:
        raise RuntimeError("[tools] no run is bound: call reagent.feedback.tools.bind(run) first")
    return _RUN


def ok(data: dict) -> dict:
    """A tool result: the JSON of `data` as one text block."""
    return {"content": [{"type": "text", "text": json.dumps(data, indent=2, default=str)}]}


def fail(message: str, **extra) -> dict:
    """A refused call. An ordinary result carrying {"error": ...}, so the agent reads why."""
    return ok({"error": message, **extra})


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
