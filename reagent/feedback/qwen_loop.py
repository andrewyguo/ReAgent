"""The diagnosis agent on the local Qwen server (the all-Qwen ablation), keeping its read loop.

The agent's defining move is choosing what to read before it writes, so this is a loop, not one
guided-JSON call. Each turn is one completion whose schema is anyOf {read_artifact,
submit_diagnosis}; the action goes to the same tool handlers the Claude agent calls (so the
whitelist, the withheld artifacts, the required scenes.yaml read and every submit check are the
same code), and the handler's result is the next user turn, until a submission is accepted or
`diagnosis.max_turns` actions are used.

What the server forces (its context is max_model_len, 32,768 tokens as launched):
  * a read that would not leave `qwen_submit_reserve_tokens` for the submission is cut to fit,
    with a visible TRUNCATED marker, and every tool result says how much room is left; when too
    little is left for another read, or on the last turn, the schema allows only a submission;
  * a read is shown as a header plus the file's raw text (not JSON-escaped);
  * no thinking mode; the schema's `reasoning` field is kept as the final text.
Everything sent and received is in outputs/qwen_transcript[.retry].json.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from ..backends.claude import MAX_TURNS
from ..backends.qwen import AsyncLLMClient, GuidedJSONError
from .tools import artifacts
from .tools.diagnosis import MEM_KEYS, VERDICTS, submit_diagnosis

_QWEN_DIAG_LOOP_SUFFIX = """

## HOW YOU ACT IN THIS RUN (Qwen backend — read this, it overrides how tools are called)
You do not call tools directly. Every reply you write is exactly ONE JSON object, an ACTION, and nothing else. Two kinds:
  {{"reasoning": "...", "action": "read_artifact", "name": "<artifact name>", "iter": <iteration>}}
  {{"reasoning": "...", "action": "submit_diagnosis", "feedback": "...", "memory_entry": {{"addressed": "...", "outcome": "...", "verdict": "...", "strengths": "...", "next_focus": "..."}}, "why": "..."}}
`reasoning` is a short note (1-3 sentences) on what you are about to do and why. read_artifact and submit_diagnosis mean exactly what the instructions above say: same artifact names, same arguments, same rules — including the required read before submitting.
After each action the next message is that tool's result: the artifact's text or an error for a read; for a submit, either acceptance (you are then done) or the reason it was rejected, which you fix before submitting again.
CONTEXT LIMIT: this conversation has a hard limit of {ctx} tokens, shared by everything you read and everything you write. Every tool result says how much room remains. A read that would not fit is cut short with a visible TRUNCATED marker, so read selectively. About {reserve} tokens are always held back for your submission. Each reply may be at most {per_turn} tokens long — a longer one is cut off and wasted — so your whole submission must fit in that. When the room for reading is gone, or on your last action, only submit_diagnosis is accepted.
You have at most {max_turns} actions in total."""

_QWEN_CTX_TRUNC_MARK = ("\n\n...[TRUNCATED TO FIT THIS CONVERSATION'S CONTEXT LIMIT — {more} more "
                        "chars not shown. This is a PARTIAL read; do not treat it as the whole "
                        "file.]")


class QwenDiagnosisFatal(RuntimeError):
    """Retrying cannot help: the LLM server is down, or the task alone does not fit its context.
    The run stops, and re-running it resumes at this diagnosis stage (no fallback). A model
    failure (unusable replies, turns exhausted) is not this: it takes the ordinary retry and
    fallback, because it is part of what the ablation measures."""


_QWEN_FOOTER_TOKENS = 120
_QWEN_MIN_READ_TOKENS = 512


def _qwen_diag_schema(names: list, cur_iter: int, allow_read: bool) -> dict:
    """The action schema. No `maxLength` on any string: a cap that is hit forces the string shut
    mid-sentence and the model pads with whitespace (the only tokens the grammar then allows) until
    max_tokens. Length is bounded by the per-reply max_tokens instead; a reply cut there is an
    unusable turn the model is told about. `verdict` is an enum, so guided decoding cannot produce
    an invalid one."""
    mem_props = {k: {"type": "string"} for k in MEM_KEYS}
    mem_props["verdict"] = {"enum": list(VERDICTS)}
    submit = {"type": "object", "properties": {
        "reasoning": {"type": "string"},
        "action": {"const": "submit_diagnosis"},
        "feedback": {"type": "string"},
        "memory_entry": {"type": "object", "properties": mem_props,
                         "required": list(MEM_KEYS), "additionalProperties": False},
        "why": {"type": "string"}},
        "required": ["reasoning", "action", "feedback", "memory_entry", "why"],
        "additionalProperties": False}
    if not allow_read:
        return submit
    read = {"type": "object", "properties": {
        "reasoning": {"type": "string"},
        "action": {"const": "read_artifact"},
        "name": {"enum": list(names)},
        "iter": {"type": "integer", "minimum": 1, "maximum": int(cur_iter)}},
        "required": ["reasoning", "action", "name", "iter"], "additionalProperties": False}
    return {"anyOf": [read, submit]}


async def _qwen_fit_text(client, msgs: list, system: str, header: str, body: str,
                         budget_floor: int) -> tuple[str, int, int]:
    """Largest prefix of `body` such that the conversation `msgs + [header + prefix]` still leaves
    `budget_floor` tokens free below the server's limit. Returns (shown_text, n_chars_cut,
    prompt_tokens_after). Token counts are EXACT (server-side probes), never estimated: the first
    guess is a char count that cannot overflow at the lowest chars/token measured on these files
    (JSON, ~1.85), then it grows or shrinks on measured ratios -- 2-4 probes in practice."""
    base = await client.count_prompt_tokens(msgs + [{"role": "user", "content": header}], system)
    budget = budget_floor - base
    if budget <= 0:
        return "", len(body), base

    async def tokens_for(n: int) -> int:
        text = body[:n] + (_QWEN_CTX_TRUNC_MARK.format(more=len(body) - n) if n < len(body) else "")
        return await client.count_prompt_tokens(
            msgs + [{"role": "user", "content": header + text}], system) - base

    best, best_t = 0, 0
    n = min(len(body), max(1, int(budget * 1.5)))
    for _ in range(6):
        t = await tokens_for(n)
        if t <= budget:
            best, best_t = n, t
            if n == len(body):
                break
            nxt = min(len(body), int(n * budget / max(t, 1) * 0.98))
            if nxt <= int(n * 1.01):
                break
            n = nxt
        else:
            nxt = int(n * budget / max(t, 1) * 0.98)
            if nxt >= n:
                nxt = n - max(1, n // 20)
            n = max(nxt, best)
            if n == best:
                break
    if best < len(body):
        nl = body.rfind("\n", 0, best)
        if nl > best * 0.8:
            best = nl
        shown = body[:best] + _QWEN_CTX_TRUNC_MARK.format(more=len(body) - best)
    else:
        shown = body
    return shown, len(body) - best, base + best_t


def _qwen_render_read(name, it_arg, payload: dict) -> tuple[str, str]:
    """(header, body) for one read_artifact result. An error has no body."""
    call = f"read_artifact(name={name!r}, iter={it_arg})"
    if payload.get("error"):
        return f"TOOL RESULT — {call}: ERROR. {payload['error']}", ""
    head = (f"TOOL RESULT — {call}\n"
            f"name: {payload.get('name')} | iter: {payload.get('iter')} | "
            f"chars: {payload.get('chars')}"
            + (" | truncated at the tool's own 60,000-char cap" if payload.get("truncated") else "")
            + "\n----- BEGIN CONTENT -----\n")
    return head, (payload.get("content") or "")


async def run_qwen_diagnosis_loop(run, it: int, task: str, system_prompt: str, dcfg: dict,
                                   transcript_path: Path) -> dict:
    """`diagnosis_agent` on Qwen: the read-then-submit loop described above. Returns the same dict
    shape `run_stage` does, so the caller's retry / fallback / agent_response.md code is shared.
    Raises only when the TASK ALONE cannot fit the server's context -- no number of turns fixes
    that, and a fallback would quietly turn this ablation into a no-feedback run."""
    model = dcfg.get("qwen_model") or run.llm_model
    url = dcfg.get("qwen_url") or run.llm_url
    max_turns = int(dcfg.get("max_turns") or MAX_TURNS)
    reserve = int(dcfg.get("qwen_submit_reserve_tokens") or 4096)
    per_turn = int(dcfg.get("qwen_max_tokens_per_turn") or reserve)
    temperature = float(dcfg.get("qwen_temperature", 0.3))
    names = list(artifacts.catalogue(run).artifacts)
    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t0 = time.monotonic()
    client = AsyncLLMClient(url, model, max_parallel=1, timeout=900.0, max_retries=1,
                            usage_tag="diagnosis_agent")
    tool_calls, reasonings, turns_log = [], [], []
    msgs, system, ctx, error, n_turns, bad_streak = [], "", None, None, 0, 0

    async def server_down_or(e: Exception) -> None:
        """Re-raise as fatal when the server itself is unreachable; otherwise return."""
        h = await client.health()
        if h.get("status") != "ok":
            raise QwenDiagnosisFatal(f"[diagnosis/qwen] iter {it}: LLM server at {url} is down "
                                     f"({h.get('error') or h}) after: {e!r}") from e

    async def count(conv: list) -> int:
        try:
            return await client.count_prompt_tokens(conv, system)
        except Exception as e:
            await server_down_or(e)
            raise

    try:
        h = await client.health()
        if h.get("status") != "ok":
            raise QwenDiagnosisFatal(f"[diagnosis/qwen] iter {it}: LLM server at {url} not ok: {h}")
        served = (h.get("models") or [None])[0]
        if served and model != served:
            print(f"[diagnosis/qwen] WARNING iter {it}: asked for {model!r}, server serves "
                  f"{served!r}.", flush=True)
        ctx = int(dcfg.get("qwen_max_model_len") or h.get("max_model_len") or 32768)
        system = system_prompt + _QWEN_DIAG_LOOP_SUFFIX.format(ctx=ctx, reserve=reserve,
                                                               per_turn=per_turn,
                                                               max_turns=max_turns)
        msgs = [{"role": "user", "content": task}]
        prompt_tokens = await count(msgs)
        if prompt_tokens + reserve > ctx:
            raise QwenDiagnosisFatal(
                f"[diagnosis/qwen] iter {it}: the task alone is {prompt_tokens} tokens; with the "
                f"{reserve}-token submission reserve it exceeds the server's max_model_len={ctx}. "
                f"Relaunch Qwen with a larger --max-model-len (servers/launch.sh) -- refusing to fall back.")
        print(f"[diagnosis/qwen] iter {it}: {model} ctx={ctx} task={prompt_tokens} tok "
              f"reserve={reserve} max_turns={max_turns}", flush=True)

        for turn in range(1, max_turns + 1):
            n_turns = turn
            room_for_reading = ctx - reserve - prompt_tokens - _QWEN_FOOTER_TOKENS
            force_submit = turn == max_turns or room_for_reading < _QWEN_MIN_READ_TOKENS
            schema = _qwen_diag_schema(names, it, allow_read=not force_submit)
            rec = {"turn": turn, "prompt_tokens": prompt_tokens, "forced_submit": force_submit}
            try:
                comp = await client.chat_json(
                    None, schema, system=system, schema_name="diagnosis_action",
                    max_tokens=max(64, min(per_turn, ctx - prompt_tokens - 16)),
                    temperature=temperature,
                    messages=msgs)
            except GuidedJSONError as e:
                await server_down_or(e)
                bad_streak += 1
                rec.update(error=str(e)[:500], finish_reason=e.last_finish,
                           raw_head=(e.last_raw or "")[:2000])
                turns_log.append(rec)
                print(f"[diagnosis/qwen] iter {it} turn {turn}: unusable reply ({e}); "
                      f"{bad_streak} in a row", flush=True)
                if bad_streak >= 3:
                    error = f"3 unusable replies in a row; last: {e}"
                    break
                why_bad = (f"it ran past the {per_turn}-token limit on one reply and was cut off"
                           if e.last_finish == "length" else "it was malformed or rejected")
                msgs[-1] = {"role": "user", "content": msgs[-1]["content"] + (
                    f"\n\n[NOTE: your previous reply could not be used — {why_bad} — so nothing "
                    f"was executed. Reply again with ONE complete, more concise action.]")}
                prompt_tokens = await count(msgs)
                continue
            bad_streak = 0
            obj, usage = comp["obj"], comp.get("usage") or {}
            rec.update(completion_tokens=usage.get("completion_tokens"),
                       finish_reason=comp.get("finish_reason"), latency_s=comp.get("latency_s"),
                       action=obj.get("action"))
            turns_log.append(rec)
            if obj.get("reasoning"):
                reasonings.append(str(obj["reasoning"]))
            msgs.append({"role": "assistant", "content": comp["raw"]})
            turns_left = max_turns - turn

            if obj.get("action") == "read_artifact":
                args = {"name": obj.get("name"), "iter": obj.get("iter")}
                n_reads_before = len(artifacts.reads(run))
                res = await artifacts.read_artifact_tool(run.task.artifact_catalogue).handler(args)
                payload = json.loads(res["content"][0]["text"])
                header, body = _qwen_render_read(args["name"], args["iter"], payload)
                cut = 0
                if body:
                    body, cut, used = await _qwen_fit_text(
                        client, msgs, system, header, body,
                        budget_floor=ctx - reserve - _QWEN_FOOTER_TOKENS)
                    if cut and len(artifacts.reads(run)) > n_reads_before:
                        entry = run._artifact_read_log[-1]
                        entry.update(truncated=True, context_truncated=True,
                                     shown_chars=entry.get("chars", 0) - cut)
                    body += "\n----- END CONTENT -----"
                else:
                    used = await count(msgs + [{"role": "user", "content": header}])
                remain = ctx - used
                footer = (f"\n\n[context: about {used} of {ctx} tokens used; {remain} remain, of "
                          f"which ~{reserve} are held for your submission. {turns_left} action(s) "
                          f"left."
                          + (" No room is left for further reading: your next action must be "
                             "submit_diagnosis." if remain - reserve - _QWEN_FOOTER_TOKENS
                             < _QWEN_MIN_READ_TOKENS else "") + "]")
                result_text = header + body + footer
                msgs.append({"role": "user", "content": result_text})
                tool_calls.append({"tool": "read_artifact", "args": json.dumps(args),
                                   "result": result_text, "is_error": bool(payload.get("error")),
                                   "context_cut_chars": cut})
                prompt_tokens = await count(msgs)
                continue

            if obj.get("action") == "submit_diagnosis":
                args = {"feedback": obj.get("feedback") or "",
                        "memory_entry": obj.get("memory_entry") or {}, "why": obj.get("why") or ""}
                res = await submit_diagnosis.handler(args)
                payload = json.loads(res["content"][0]["text"])
                tool_calls.append({"tool": "submit_diagnosis", "args": json.dumps(args),
                                   "result": res["content"][0]["text"],
                                   "is_error": bool(payload.get("error"))})
                if not payload.get("error") and run.diagnosis_path(it).exists():
                    break
                msgs.append({"role": "user", "content": (
                    f"TOOL RESULT — submit_diagnosis: REJECTED, nothing was written. "
                    f"{payload.get('error')}\nFix this and act again. [{turns_left} action(s) "
                    f"left.]")})
                prompt_tokens = await count(msgs)
                continue
            error = f"unknown action {obj.get('action')!r}"
            break
    except QwenDiagnosisFatal:
        raise
    except Exception as e:
        try:
            await server_down_or(e)
        except QwenDiagnosisFatal:
            raise
        except Exception:
            pass
        error = repr(e)
        print(f"[diagnosis/qwen] WARNING iter {it}: loop raised {error} — treating as a failed "
              f"stage call (caller retries on missing artifact).", flush=True)
    finally:
        await client.aclose()
        try:
            transcript_path.parent.mkdir(parents=True, exist_ok=True)
            transcript_path.write_text(json.dumps({
                "backend": "qwen", "model": model, "url": url, "max_model_len": ctx,
                "submit_reserve_tokens": reserve, "max_tokens_per_turn": per_turn,
                "temperature": temperature,
                "max_turns": max_turns, "turns": turns_log, "system": system,
                "messages": msgs}, indent=2, default=str))
        except OSError as e:
            print(f"[diagnosis/qwen] could not write {transcript_path}: {e}", flush=True)

    out = {"final_text": "\n\n".join(reasonings).strip(), "tool_calls": tool_calls,
           "model": model, "num_turns": n_turns, "is_error": error is not None,
           "sdk_error": error, "total_cost_usd": 0.0,
           "duration_ms": int((time.monotonic() - t0) * 1000), "backend": "qwen"}
    run.append_journal({
        "type": "stage_call", "iter": it, "stage": "diagnosis_agent", "backend": "qwen",
        "started_at": started_at,
        "ended_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "task_prompt": task, "tool_calls": tool_calls, "final_text": out["final_text"],
        "completion": {k: out[k] for k in ("model", "num_turns", "is_error", "sdk_error",
                                           "total_cost_usd", "duration_ms")},
    })
    return out
