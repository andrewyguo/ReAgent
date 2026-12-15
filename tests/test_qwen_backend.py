"""The Qwen clients against a stub server: request shape, retries, and the usage log."""
from __future__ import annotations

import asyncio
import json

import pytest

from reagent.backends.qwen import AsyncLLMClient, GuidedJSONError, LLMClient

from .stub_llm import MODEL, StubLLM


def test_chat_request_and_usage_log(tmp_path, monkeypatch):
    log = tmp_path / "llm_usage.jsonl"
    monkeypatch.setenv("REAGENT_USAGE_LOG", str(log))
    monkeypatch.setenv("REAGENT_USAGE_ITER", "3")
    with StubLLM(lambda body: (200, "hello", "stop")) as llm:
        c = LLMClient(llm.url, MODEL, usage_tag="prompt_authoring")
        assert c.health()["models"] == [MODEL]
        out = c.chat("hi", max_tokens=10, temperature=1.3, seed=7)
    assert out == {"text": "hello", "finish_reason": "stop",
                   "usage": {"prompt_tokens": 100, "completion_tokens": 20}}
    body = llm.requests[0]
    assert body["chat_template_kwargs"] == {"enable_thinking": False} and body["seed"] == 7
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    rec = json.loads(log.read_text())
    assert rec["component"] == "prompt_authoring" and rec["iter"] == 3 and rec["prompt_tokens"] == 100


def test_health_reports_an_unreachable_server():
    assert LLMClient("http://127.0.0.1:9", MODEL).health()["status"] == "error"


def test_guided_json_retries_a_truncated_answer(monkeypatch):
    monkeypatch.setattr(AsyncLLMClient, "RETRY_SLEEPS", (0, 0, 0))
    replies = iter([('{"a": ', "length"), ('{"a": 1}', "stop")])

    def answer(body):
        text, finish = next(replies)
        return 200, text, finish

    async def go(url):
        async with AsyncLLMClient(url, MODEL) as c:
            return await c.chat_json("q", {"type": "object"}, max_tokens=100)

    with StubLLM(answer) as llm:
        out = asyncio.run(go(llm.url))
    assert out["obj"] == {"a": 1} and out["attempts"] == 2
    assert [r["max_tokens"] for r in llm.requests] == [100, 150]
    assert llm.requests[0]["response_format"]["type"] == "json_schema"


def test_guided_json_does_not_retry_a_4xx():
    async def go(url):
        async with AsyncLLMClient(url, MODEL) as c:
            return await c.chat_json("q", {"type": "object"})

    with StubLLM(lambda body: (400, "bad schema", None)) as llm:
        with pytest.raises(GuidedJSONError):
            asyncio.run(go(llm.url))
    assert len(llm.requests) == 1
