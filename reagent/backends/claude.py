"""The Claude backend: one Claude Agent SDK `query()` per agent call.

`run_stage(run, it, agent_name, task, ...)` sends the agent's system prompt (or `system_prompt`)
and the task, with the in-process MCP server's tools (reagent/feedback/agents.py), and returns
the trajectory: the final text, every tool call with its result, and the completion metadata. The
same record is appended to the run's journal (agent_log.jsonl). It never raises on an SDK error:
the caller checks for the agent's artifact and retries once.

Usage limits. When the account is out of usage (or logged out) the CLI answers at once with a
synthetic one-line reply. That is not an answer, so run_stage waits REAGENT_CLAUDE_LIMIT_POLL_S
(default 300 s) and sends the same call again, for up to REAGENT_CLAUDE_LIMIT_MAX_WAIT_S (default
48 h); then it raises, and re-running the command resumes at this call. A fallback would silently
turn the run into a different experiment.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
from datetime import datetime, timezone

# The CLI's output-token ceiling for one reply (its default is 32000), as in the paper's runs.
os.environ.setdefault("CLAUDE_CODE_MAX_OUTPUT_TOKENS", "60000")

from claude_agent_sdk import (AssistantMessage, ClaudeAgentOptions, ResultMessage,  # noqa: E402
                              TextBlock, ToolResultBlock, ToolUseBlock, UserMessage, query)

PERMISSION_MODE = "bypassPermissions"
MAX_TURNS = 20
TRUNCATE_AT = 4000            # clip of tool arguments and results in the journal (None = whole)

_USAGE_LIMIT_RE = re.compile(r"hit your [a-z ]*limit|usage limit|limit reached|limit .{0,40}resets"
                             r"|not logged in|run /login|disabled claude subscription access",
                             re.IGNORECASE)
LIMIT_POLL_S = int(os.environ.get("REAGENT_CLAUDE_LIMIT_POLL_S", "300"))
LIMIT_MAX_WAIT_S = int(os.environ.get("REAGENT_CLAUDE_LIMIT_MAX_WAIT_S", str(48 * 3600)))


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_usage_limit(out: dict) -> bool:
    """The CLI's synthetic out-of-usage (or logged-out) reply: no model ran, and the text says so."""
    return (out.get("model") == "<synthetic>"
            and bool(_USAGE_LIMIT_RE.search(out.get("final_text") or "")))


def _clip(value, limit: int | None = TRUNCATE_AT):
    s = value if isinstance(value, str) else json.dumps(value, default=str)
    if limit is None or len(s) <= limit:
        return s
    return s[:limit] + f"...[{len(s) - limit} more]"


async def _run_stage_once(run, it: int, agent_name: str, task: str, max_turns: int = MAX_TURNS,
                          model: str | None = None, truncate_at: int | None = TRUNCATE_AT,
                          system_prompt: str | None = None) -> dict:
    from ..feedback import agents as roster
    a = roster.AGENTS[agent_name]
    builtin = list(a.builtin)
    opts = ClaudeAgentOptions(
        mcp_servers={roster.SERVER_NAME: roster.server(run.task.artifact_catalogue)},
        tools=builtin,
        allowed_tools=list(a.tools) + builtin,
        system_prompt=system_prompt if system_prompt is not None else a.prompt,
        permission_mode=PERMISSION_MODE,
        max_turns=max_turns,
        **({"model": model} if model else {}),
    )
    started_at = _now()
    chunks, calls_by_id, call_order = [], {}, []
    model_seen = result_msg = None
    sdk_error = None
    try:
        async for msg in query(prompt=task, options=opts):
            if isinstance(msg, ResultMessage):
                result_msg = msg
                continue
            if not isinstance(msg, (AssistantMessage, UserMessage)):
                continue
            if isinstance(msg, AssistantMessage):
                model_seen = msg.model
            for block in (msg.content if isinstance(msg.content, list) else []):
                if isinstance(block, TextBlock):
                    chunks.append(block.text)
                elif isinstance(block, ToolUseBlock):
                    calls_by_id[block.id] = {"tool": block.name,
                                             "args": _clip(block.input, truncate_at),
                                             "result": None}
                    call_order.append(block.id)
                elif isinstance(block, ToolResultBlock):
                    entry = calls_by_id.get(block.tool_use_id)
                    if entry is not None:
                        entry["result"] = _clip(block.content, truncate_at)
                        entry["is_error"] = bool(block.is_error)
    except Exception as e:  # noqa: BLE001 - an SDK flake is a failed call; the caller retries
        sdk_error = repr(e)
        print(f"[stage] WARNING iter {it} {agent_name}: SDK raised {sdk_error} — treating as "
              f"a failed stage call (caller retries on missing artifact).", flush=True)
    out = {
        "final_text": "\n".join(chunks).strip(),
        "tool_calls": [calls_by_id[i] for i in call_order],
        "model": model_seen,
        "num_turns": getattr(result_msg, "num_turns", None),
        "is_error": getattr(result_msg, "is_error", None),
        "sdk_error": sdk_error,
        "total_cost_usd": getattr(result_msg, "total_cost_usd", None),
        "duration_ms": getattr(result_msg, "duration_ms", None),
    }
    run.append_journal({
        "type": "stage_call", "iter": it, "stage": agent_name,
        "started_at": started_at, "ended_at": _now(),
        "task_prompt": task,
        "tool_calls": out["tool_calls"],
        "final_text": out["final_text"],
        "completion": {k: out[k] for k in ("model", "num_turns", "is_error", "sdk_error",
                                           "total_cost_usd", "duration_ms")},
    })
    if out["is_error"]:
        print(f"[stage] WARNING iter {it} {agent_name}: is_error={out['is_error']}")
    return out


async def run_stage(run, it: int, agent_name: str, task: str, max_turns: int = MAX_TURNS,
                    model: str | None = None, truncate_at: int | None = TRUNCATE_AT,
                    system_prompt: str | None = None) -> dict:
    """One agent call on Claude, re-sent while the account is out of usage. Returns
    {final_text, tool_calls, model, num_turns, is_error, sdk_error, total_cost_usd, duration_ms}."""
    if (getattr(run, "cfg", None) or {}).get("forbid_claude"):
        raise RuntimeError(f"[stage] iter {it} {agent_name}: forbid_claude is set -- refusing a "
                           f"Claude call. Put this agent on `backend: qwen` or turn it off.")
    waited = 0
    while True:
        out = await _run_stage_once(run, it, agent_name, task, max_turns=max_turns, model=model,
                                    truncate_at=truncate_at, system_prompt=system_prompt)
        if not is_usage_limit(out):
            return out
        if waited >= LIMIT_MAX_WAIT_S:
            raise RuntimeError(
                f"[stage] iter {it} {agent_name}: Claude account still out of usage after "
                f"{waited / 3600:.1f} h ({out['final_text']!r}) -- refusing to fall back.")
        print(f"[stage] iter {it} {agent_name}: Claude UNAVAILABLE ({out['final_text']!r}) -- "
              f"waiting {LIMIT_POLL_S}s and retrying the same call (waited {waited / 60:.0f} min "
              f"so far; NOT a failed stage, no fallback).", flush=True)
        await asyncio.sleep(LIMIT_POLL_S)
        waited += LIMIT_POLL_S
