"""Clients for the local Qwen server (vLLM, OpenAI-compatible API).

    LLMClient       synchronous, standard library only, free-text answers. The scene and style
                    writers use it: they ask for YAML and parse it with a salvage ladder.
    AsyncLLMClient  asynchronous (httpx), schema-constrained JSON. For many small structured calls
                    (the VLM-free agents on Qwen, the Qwen diagnosis loop).

Every request passes `chat_template_kwargs: {enable_thinking: false}`: Qwen3.x otherwise spends the
token budget on a reasoning block and truncates the answer. The server's context (32,768 tokens for
Qwen3.5-35B-A3B) covers prompt and completion together, so callers size their requests.

A per-request `seed` fixes the sampler, not the answer: this MoE's forward pass is not bitwise
stable, so identical seeded requests still diverge at authoring length. The paper's runs sent no
seed.
"""
from __future__ import annotations

import asyncio
import json
import time
import urllib.request

from . import usage_log


class LLMClient:
    def __init__(self, base_url: str, model: str, timeout: float = 900.0, usage_tag: str = "llm"):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.usage_tag = usage_tag

    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            f"{self.base_url}{path}", method="POST", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def health(self) -> dict:
        try:
            with urllib.request.urlopen(f"{self.base_url}/v1/models", timeout=15) as r:
                d = json.loads(r.read())
            ids = [m["id"] for m in d.get("data", [])]
            served = d.get("data", [{}])[0] if d.get("data") else {}
            return {"status": "ok" if ids else "empty", "models": ids,
                    "max_model_len": served.get("max_model_len")}
        except Exception as e:  # noqa: BLE001 - reported to the caller, which decides
            return {"status": "error", "error": repr(e)}

    def chat(self, prompt: str, max_tokens: int = 4096, temperature: float = 0.9,
             top_p: float = 0.95, system: str | None = None, seed: int | None = None) -> dict:
        """One completion: {text, finish_reason, usage}. finish_reason "length" means the answer
        was cut off at max_tokens."""
        messages = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": prompt}]
        payload = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                   "temperature": temperature, "top_p": top_p,
                   "chat_template_kwargs": {"enable_thinking": False}}
        if seed is not None:
            payload["seed"] = int(seed)
        t0 = time.monotonic()
        d = self._post("/v1/chat/completions", payload)
        ch = d["choices"][0]
        usage_log.record(self.usage_tag, d.get("usage"), model=self.model,
                         latency_s=time.monotonic() - t0, finish_reason=ch.get("finish_reason"))
        return {"text": ch["message"]["content"] or "", "finish_reason": ch.get("finish_reason"),
                "usage": d.get("usage", {})}


class GuidedJSONError(RuntimeError):
    """A guided-JSON call that never produced a parseable object, with the last attempt's
    diagnostics."""

    def __init__(self, message: str, *, attempts: int, last_finish: str | None = None,
                 last_raw: str = ""):
        super().__init__(message)
        self.attempts = attempts
        self.last_finish = last_finish
        self.last_raw = last_raw


class AsyncLLMClient:
    """Schema-constrained completions, with the concurrency budget held by the client (16 is the
    measured knee for this server)."""
    RETRY_SLEEPS = (1, 2, 4)

    def __init__(self, base_url: str, model: str, max_parallel: int = 16, timeout: float = 120.0,
                 max_retries: int = 3, usage_tag: str = "llm"):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_parallel = max(1, int(max_parallel))
        self.timeout = float(timeout)
        self.max_retries = max(1, int(max_retries))
        self.usage_tag = usage_tag
        self._client = None
        self._sem: asyncio.Semaphore | None = None

    def _ensure(self):
        if self._client is None:
            import httpx
            self._client = httpx.AsyncClient(
                timeout=self.timeout,
                limits=httpx.Limits(max_connections=self.max_parallel,
                                    max_keepalive_connections=self.max_parallel))
            self._sem = asyncio.Semaphore(self.max_parallel)
        return self._client

    async def aclose(self):
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self):
        self._ensure()
        return self

    async def __aexit__(self, *exc):
        await self.aclose()

    async def health(self) -> dict:
        try:
            r = await self._ensure().get(f"{self.base_url}/v1/models", timeout=15.0)
            r.raise_for_status()
            d = r.json()
            ids = [m["id"] for m in d.get("data", [])]
            served = d.get("data", [{}])[0] if d.get("data") else {}
            return {"status": "ok" if ids else "empty", "models": ids,
                    "max_model_len": served.get("max_model_len")}
        except Exception as e:  # noqa: BLE001
            return {"status": "error", "error": repr(e)}

    async def count_prompt_tokens(self, messages: list, system: str | None = None) -> int:
        """The exact prompt token count of a conversation, chat template included: a one-token
        completion read back for usage.prompt_tokens (the gateway does not proxy /tokenize)."""
        client = self._ensure()
        msgs = ([{"role": "system", "content": system}] if system else []) + list(messages)
        payload = {"model": self.model, "messages": msgs, "max_tokens": 1, "temperature": 0.0,
                   "chat_template_kwargs": {"enable_thinking": False}}
        t0 = time.monotonic()
        async with self._sem:
            r = await client.post(f"{self.base_url}/v1/chat/completions", json=payload)
        if r.status_code >= 400:
            raise GuidedJSONError(f"[llm] {r.status_code} counting tokens: {r.text[:300]}",
                                  attempts=1, last_raw=r.text[:2000])
        usage = r.json()["usage"]
        usage_log.record(self.usage_tag + "_probe", usage, model=self.model,
                         latency_s=time.monotonic() - t0, finish_reason="probe")
        return int(usage["prompt_tokens"])

    async def chat_json(self, user: str | None, json_schema: dict, system: str | None = None,
                        schema_name: str = "response", max_tokens: int = 1000,
                        temperature: float = 0.2, enable_thinking: bool = False,
                        seed: int | None = None, messages: list | None = None) -> dict:
        """One schema-constrained completion:
        {obj, raw, finish_reason, usage, latency_s, attempts}. Raises GuidedJSONError when every
        attempt failed.

        `messages` passes a whole multi-turn conversation (without the system turn, which comes
        from `system`); `user` is then ignored. Transport errors, 5xx and unparseable bodies are
        retried, 4xx is not. A truncated answer is invalid JSON, so each retry after a "length"
        finish gets 1.5x the token budget."""
        import httpx
        client = self._ensure()
        turns = list(messages) if messages is not None else [{"role": "user", "content": user}]
        msgs = ([{"role": "system", "content": system}] if system else []) + turns
        payload = {
            "model": self.model, "messages": msgs,
            "max_tokens": int(max_tokens), "temperature": float(temperature),
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": schema_name, "schema": json_schema}},
        }
        if seed is not None:
            payload["seed"] = int(seed)
        t0 = time.monotonic()
        budget, last_finish, last_raw, last_exc = int(max_tokens), None, "", None
        for attempt in range(self.max_retries):
            payload["max_tokens"] = budget
            try:
                t_req = time.monotonic()
                async with self._sem:
                    r = await client.post(f"{self.base_url}/v1/chat/completions", json=payload)
                if r.status_code >= 400:
                    if r.status_code < 500:
                        raise GuidedJSONError(
                            f"[llm] {r.status_code} from {self.base_url}: {r.text[:300]}",
                            attempts=attempt + 1, last_raw=r.text[:2000])
                    last_exc = httpx.HTTPStatusError(f"{r.status_code}", request=r.request,
                                                     response=r)
                else:
                    body = r.json()
                    ch = body["choices"][0]
                    last_raw = ch["message"]["content"] or ""
                    last_finish = ch.get("finish_reason")
                    # logged before parsing: a rejected answer still cost the server the tokens
                    usage_log.record(self.usage_tag, body.get("usage"), model=self.model,
                                     latency_s=time.monotonic() - t_req, finish_reason=last_finish)
                    try:
                        obj = json.loads(last_raw)
                    except json.JSONDecodeError as e:
                        last_exc = e
                        if last_finish == "length":
                            budget = int(budget * 1.5)
                    else:
                        return {"obj": obj, "raw": last_raw, "finish_reason": last_finish,
                                "usage": body.get("usage", {}),
                                "latency_s": round(time.monotonic() - t0, 3),
                                "attempts": attempt + 1}
            except GuidedJSONError:
                raise
            except (httpx.TransportError, KeyError, IndexError, ValueError) as e:
                last_exc = e
            if attempt < self.max_retries - 1:
                await asyncio.sleep(self.RETRY_SLEEPS[min(attempt, len(self.RETRY_SLEEPS) - 1)])
        raise GuidedJSONError(
            f"[llm] guided-JSON call failed after {self.max_retries} attempts against "
            f"{self.base_url} (last finish_reason={last_finish!r}): {last_exc!r}",
            attempts=self.max_retries, last_finish=last_finish, last_raw=last_raw[:2000])
