"""The Codex backend: the diagnosis agent on a GPT model through the Codex CLI (the GPT-diagnosis
ablation), as a drop-in for the Claude call.

Kept the same as the Claude path:
  * the same tool objects: this process serves the agent's tools (read_artifact, submit_diagnosis)
    from the same in-process MCP server class, over streamable HTTP on 127.0.0.1, and Codex
    connects to it, so the handlers run here against the live run;
  * the standing prompt as the system prompt (it replaces Codex's own base instructions in the
    model catalogue entry) and the task as the user turn;
  * the turn cap (diagnosis.max_turns, as a tool-call budget), the caller's retry and fallback, and
    waiting out account usage limits instead of falling back.

Switched off so Codex is a drop-in: its built-in tools (shell, exec, image viewing, multi-agent,
apps, plugins, browser and computer use, image generation, skills, web search, ...), and code mode
(tools are called as plain functions, so a 60K-character read arrives whole; the tool-output
limit is 25,000 tokens, Claude Code's MCP default).

The model entry comes from the Codex login's own catalogue ($CODEX_HOME/models_cache.json) and is
copied into the iteration's outputs (codex_catalog.json); everything Codex emitted is in
outputs/codex_events[.retry].jsonl. Install the CLI with `bash setup.sh --with-codex` and log in
once with `codex login`.
"""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

CODEX_HOME = Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex"))

DISABLED_FEATURES = (
    "shell_tool", "unified_exec", "view_image", "multi_agent", "multi_agent_v2", "apps", "plugins",
    "browser_use", "computer_use", "image_generation", "skill_search", "goals", "sleep_tool",
    "hooks", "tool_suggest", "in_app_browser",
)
TOOL_OUTPUT_TOKENS = 25_000

_LIMIT_RE = re.compile(r"usage limit|hit your [a-z ]*limit|rate.?limit|too many requests|\b429\b|"
                       r"quota|try again (in|at|later)|not logged in|log ?in again|sign ?in again|"
                       r"unauthori[sz]ed|\b401\b|token (has )?expired|refresh token", re.I)
_TRANSIENT_RE = re.compile(r"stream disconnected|connection (reset|refused|closed|error)|"
                           r"timed? ?out|\b50[0234]\b|server error|overloaded|"
                           r"temporarily unavailable|network", re.I)
LIMIT_POLL_S = int(os.environ.get("REAGENT_CODEX_LIMIT_POLL_S", "300"))
LIMIT_MAX_WAIT_S = int(os.environ.get("REAGENT_CODEX_LIMIT_MAX_WAIT_S", str(48 * 3600)))
TRANSIENT_TRIES = int(os.environ.get("REAGENT_CODEX_TRANSIENT_TRIES", "3"))
TRANSIENT_WAIT_S = int(os.environ.get("REAGENT_CODEX_TRANSIENT_WAIT_S", "60"))
CALL_TIMEOUT_S = int(os.environ.get("REAGENT_CODEX_TIMEOUT_S", "1800"))


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def codex_bin() -> str:
    """The codex executable, symlinks RESOLVED: the standalone install's `current` link can move on
    an auto-update, and a multi-day run must not change CLI versions between iterations."""
    b = os.environ.get("REAGENT_CODEX_BIN") or shutil.which("codex") or str(CODEX_HOME / "bin" / "codex")
    real = os.path.realpath(b)
    if not os.access(real, os.X_OK):
        raise FileNotFoundError(f"[codex] no executable codex at {b!r} (set REAGENT_CODEX_BIN)")
    return real


def codex_version(binary: str) -> str:
    try:
        return subprocess.run([binary, "--version"], capture_output=True, text=True,
                              timeout=60).stdout.strip()
    except Exception as e:
        return f"(unknown: {e!r})"


def build_catalog(model: str, system_prompt: str) -> dict:
    """The user's own catalog entry for `model`, with the four drop-in changes in the module doc."""
    src = CODEX_HOME / "models_cache.json"
    cache = json.loads(src.read_text())
    entries = [m for m in cache.get("models", []) if m.get("slug") == model]
    if not entries:
        raise ValueError(f"[codex] model {model!r} is not in {src} -- the Codex login cannot use it. "
                         f"Available: {[m.get('slug') for m in cache.get('models', [])]}")
    e = json.loads(json.dumps(entries[0]))
    mm = dict(e.get("model_messages") or {})
    mm["instructions_template"] = system_prompt
    e["model_messages"] = mm
    e["tool_mode"] = "direct"
    e["supports_search_tool"] = False
    e["truncation_policy"] = {"mode": "tokens", "limit": TOOL_OUTPUT_TOKENS}
    e.pop("multi_agent_version", None)
    e.pop("multi_agent_reasoning_effort", None)
    e["experimental_supported_tools"] = []
    return {"models": [e]}


class _ToolBridge:
    """Wraps the agent's tool objects: records every call exactly as the Claude journal does (tool,
    args, result, is_error) and enforces `max_turns` as a call budget."""

    def __init__(self, tools: list, max_calls: int):
        self.calls: list[dict] = []
        self.max_calls = max_calls
        self.accepted_submit = False
        self.tools = [dataclasses.replace(t, handler=self._wrap(t)) for t in tools]

    def _wrap(self, t):
        async def handler(args):
            entry = {"tool": t.name, "args": json.dumps(args, default=str), "result": None}
            self.calls.append(entry)
            if len(self.calls) > self.max_calls:
                res = {"content": [{"type": "text", "text": json.dumps({
                    "ok": False, "error": f"turn budget exhausted ({self.max_calls} tool calls)"})}],
                    "is_error": True}
            else:
                res = await t.handler(args)
            texts = [c.get("text", "") for c in res.get("content", []) if c.get("type") == "text"]
            entry["result"] = "\n".join(texts)
            entry["is_error"] = bool(res.get("is_error"))
            if t.name.startswith("submit_"):
                with contextlib.suppress(Exception):
                    if json.loads(entry["result"]).get("accepted") is True:
                        self.accepted_submit = True
            return res
        return handler


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.asynccontextmanager
async def serve_tools(server_name: str, tools: list):
    """The SDK's own MCP Server for `tools`, served over streamable HTTP for the life of the block."""
    import uvicorn
    from claude_agent_sdk import create_sdk_mcp_server
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

    srv = create_sdk_mcp_server(name=server_name, version="0.1.0", tools=tools)["instance"]
    mgr = StreamableHTTPSessionManager(app=srv, json_response=True, stateless=True)

    async def app(scope, receive, send):
        if scope["type"] == "lifespan":
            await receive()
            await send({"type": "lifespan.startup.complete"})
            await receive()
            await send({"type": "lifespan.shutdown.complete"})
            return
        await mgr.handle_request(scope, receive, send)

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning",
                                           lifespan="on"))
    async with mgr.run():
        task = asyncio.create_task(server.serve())
        try:
            for _ in range(400):
                if server.started or task.done():
                    break
                await asyncio.sleep(0.05)
            if not server.started:
                raise RuntimeError(f"[codex] MCP bridge did not start on 127.0.0.1:{port}")
            yield f"http://127.0.0.1:{port}/mcp"
        finally:
            server.should_exit = True
            with contextlib.suppress(Exception):
                await asyncio.wait_for(task, 30)


async def _run_once(binary: str, task: str, *, system_prompt: str, tools: list, model: str,
                    effort: str | None, max_turns: int, server_name: str, events_path: Path,
                    catalog_copy: Path | None) -> dict:
    bridge = _ToolBridge(tools, max_turns)
    catalog = build_catalog(model, system_prompt)
    if catalog_copy is not None:
        with contextlib.suppress(OSError):
            catalog_copy.write_text(json.dumps(catalog, indent=1))
    texts, items, errors, usage = [], [], [], {}
    rc, timed_out, cmd, out, err = None, False, [], b"", b""
    with tempfile.TemporaryDirectory(prefix="codex_cfg_") as cfgdir, \
            tempfile.TemporaryDirectory(prefix="codex_wd_") as workdir:
        cat_path = Path(cfgdir) / "catalog.json"
        cat_path.write_text(json.dumps(catalog))
        async with serve_tools(server_name, bridge.tools) as url:
            cmd = [binary, "exec", "--json", "--ephemeral", "--skip-git-repo-check",
                   "--ignore-user-config", "--ignore-rules", "-m", model,
                   "-s", "read-only", "-C", workdir,
                   "-c", f"model_catalog_json={json.dumps(str(cat_path))}",
                   "-c", 'web_search="disabled"',
                   "-c", "skills.include_instructions=false",
                   "-c", "skills.bundled.enabled=false",
                   "-c", f"mcp_servers.{server_name}.url={json.dumps(url)}",
                   "-c", f'mcp_servers.{server_name}.default_tools_approval_mode="approve"']
            if effort:
                cmd += ["-c", f"model_reasoning_effort={json.dumps(effort)}"]
            for f in DISABLED_FEATURES:
                cmd += ["--disable", f]
            cmd.append("-")
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, cwd=workdir)
            try:
                out, err = await asyncio.wait_for(proc.communicate(task.encode()), CALL_TIMEOUT_S)
            except asyncio.TimeoutError:
                timed_out = True
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                out, err = await proc.communicate()
            rc = proc.returncode
    lines = out.decode(errors="replace").splitlines()
    with contextlib.suppress(OSError):
        events_path.parent.mkdir(parents=True, exist_ok=True)
        with open(events_path, "w") as f:
            f.write(json.dumps({"_harness": {"cmd": cmd, "rc": rc, "timed_out": timed_out,
                                             "stderr_tail": err.decode(errors="replace")[-4000:]}})
                    + "\n")
            for line in lines:
                f.write(line + "\n")
    for line in lines:
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = ev.get("type")
        if t == "item.completed":
            item = ev.get("item") or {}
            it_type = item.get("type")
            if it_type == "agent_message":
                texts.append(item.get("text") or "")
            elif it_type == "error":
                errors.append("warning: " + str(item.get("message")))
            elif it_type not in ("reasoning", "mcp_tool_call"):
                items.append(item)
        elif t == "turn.completed":
            for k, v in (ev.get("usage") or {}).items():
                if isinstance(v, (int, float)):
                    usage[k] = usage.get(k, 0) + v
        elif t in ("turn.failed", "error"):
            msg = (ev.get("error") or {}).get("message") if t == "turn.failed" else ev.get("message")
            errors.append(str(msg))
    fatal = [e for e in errors if not e.startswith("warning: ")]
    if timed_out:
        fatal.append(f"codex exec timed out after {CALL_TIMEOUT_S}s")
    elif rc not in (0, None) and not fatal:
        fatal.append(f"codex exec exited {rc}: {err.decode(errors='replace')[-800:]}")
    blob = " | ".join(fatal)
    return {"final_text": "\n\n".join(t for t in texts if t).strip(),
            "tool_calls": bridge.calls, "accepted_submit": bridge.accepted_submit,
            "usage": usage, "warnings": [e for e in errors if e.startswith("warning: ")],
            "other_items": items, "error": blob or None,
            "limit": bool(blob) and bool(_LIMIT_RE.search(blob)),
            "transient": bool(blob) and bool(_TRANSIENT_RE.search(blob))}


async def run_codex_stage(run, it: int, agent_name: str, task: str, *, system_prompt: str,
                          tools: list, model: str, effort: str | None, max_turns: int,
                          server_name: str, events_path: Path,
                          catalog_copy: Path | None = None) -> dict:
    """Same return shape as claude.run_stage (+ `backend`, `usage`, `codex_version`). Never raises on
    a model/transport failure (the caller retries on a missing artifact, then falls back); RAISES when
    the account stays out of usage past LIMIT_MAX_WAIT_S, so the run stops and re-running it resumes
    here instead of writing a fallback (claude.run_stage's rule)."""
    binary = codex_bin()
    version = codex_version(binary)
    t0, started_at = time.monotonic(), _now()
    waited, transient_tries, attempts = 0, 0, 0
    total_usage: dict = {}
    while True:
        attempts += 1
        r = await _run_once(binary, task, system_prompt=system_prompt, tools=tools, model=model,
                            effort=effort, max_turns=max_turns, server_name=server_name,
                            events_path=events_path if attempts == 1 else
                            events_path.with_name(f"{events_path.stem}.try{attempts}.jsonl"),
                            catalog_copy=catalog_copy)
        for k, v in r["usage"].items():
            total_usage[k] = total_usage.get(k, 0) + v
        if r["error"] and not r["accepted_submit"]:
            if r["limit"]:
                if waited >= LIMIT_MAX_WAIT_S:
                    raise RuntimeError(f"[codex] iter {it} {agent_name}: account still unavailable "
                                       f"after {waited / 3600:.1f} h ({r['error'][:300]!r}) -- "
                                       f"refusing to fall back.")
                print(f"[codex] iter {it} {agent_name}: account UNAVAILABLE ({r['error'][:300]!r}) "
                      f"-- waiting {LIMIT_POLL_S}s and retrying the same call (waited "
                      f"{waited / 60:.0f} min so far; NOT a failed stage, no fallback).", flush=True)
                await asyncio.sleep(LIMIT_POLL_S)
                waited += LIMIT_POLL_S
                continue
            if r["transient"] and transient_tries < TRANSIENT_TRIES:
                transient_tries += 1
                print(f"[codex] iter {it} {agent_name}: transient failure ({r['error'][:300]!r}) -- "
                      f"retry {transient_tries}/{TRANSIENT_TRIES} in {TRANSIENT_WAIT_S}s.", flush=True)
                await asyncio.sleep(TRANSIENT_WAIT_S)
                continue
        break
    for w in r["warnings"]:
        print(f"[codex] iter {it} {agent_name}: {w}", flush=True)
    if r["other_items"]:
        print(f"[codex] iter {it} {agent_name}: WARNING the model used non-harness items: "
              f"{[i.get('type') for i in r['other_items']]}", flush=True)
    label = f"{model} (codex, effort={effort or 'default'})"
    out = {"final_text": r["final_text"], "tool_calls": r["tool_calls"], "model": label,
           "num_turns": len(r["tool_calls"]) + 1, "is_error": r["error"] is not None,
           "sdk_error": r["error"], "total_cost_usd": None,
           "duration_ms": int((time.monotonic() - t0) * 1000), "backend": "codex",
           "usage": total_usage, "codex_version": version, "attempts": attempts,
           "other_items": [i.get("type") for i in r["other_items"]]}
    run.append_journal({
        "type": "stage_call", "iter": it, "stage": agent_name, "backend": "codex",
        "started_at": started_at, "ended_at": _now(),
        "task_prompt": task, "tool_calls": out["tool_calls"], "final_text": out["final_text"],
        "completion": {k: out[k] for k in ("model", "num_turns", "is_error", "sdk_error",
                                           "total_cost_usd", "duration_ms", "usage",
                                           "codex_version", "attempts")},
    })
    if out["is_error"]:
        print(f"[codex] WARNING iter {it} {agent_name}: {out['sdk_error'][:500]}", flush=True)
    return out
