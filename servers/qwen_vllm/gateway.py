"""Gateway in front of the Qwen3.5 vLLM replicas (one per GPU).

vLLM serves the whole OpenAI-compatible API (/v1/chat/completions, /v1/models, ...), so any /v1/*
request is proxied to the healthy replica with the fewest requests in flight, taking turns on
ties. Streaming responses are relayed chunk by chunk.

    python servers/qwen_vllm/gateway.py --port 8000 --workers http://127.0.0.1:8100,http://127.0.0.1:8101
"""

import argparse
import asyncio
import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("qwen_vllm.gateway")


class Settings:
    """Set from the command line in main(), or by tests before the app starts."""
    workers: list[str] = ["http://127.0.0.1:8100"]
    request_timeout = 300.0  # as in the paper's gateway
    health_interval = 10.0


S = Settings()
_in_flight: dict[str, int] = {}
_healthy: dict[str, bool] = {}
_turn = 0


async def check_worker_health() -> None:
    async with httpx.AsyncClient(timeout=5.0) as client:
        for url in S.workers:
            try:
                _healthy[url] = (await client.get(f"{url}/health")).status_code == 200
            except Exception:  # noqa: BLE001 - any failure means unhealthy
                _healthy[url] = False


def pick_worker() -> str | None:
    """The healthy replica with the fewest requests in flight; take turns on ties."""
    global _turn
    healthy = [u for u in S.workers if _healthy.get(u)]
    if not healthy:
        return None
    least = min(_in_flight.get(u, 0) for u in healthy)
    candidates = [u for u in healthy if _in_flight.get(u, 0) == least]
    worker = candidates[_turn % len(candidates)]
    _turn += 1
    return worker


async def _health_loop() -> None:
    while True:
        await asyncio.sleep(S.health_interval)
        await check_worker_health()


@asynccontextmanager
async def lifespan(app: FastAPI):
    for url in S.workers:
        _in_flight.setdefault(url, 0)
    await check_worker_health()
    logger.info(f"{sum(_healthy.values())}/{len(S.workers)} replicas healthy: {S.workers}")
    task = asyncio.create_task(_health_loop())
    yield
    task.cancel()


app = FastAPI(title="Qwen3.5 vLLM gateway", lifespan=lifespan)


@app.get("/health")
async def health():
    await check_worker_health()
    workers = [{"url": u, "healthy": bool(_healthy.get(u)), "in_flight": _in_flight.get(u, 0)}
               for u in S.workers]
    n = sum(w["healthy"] for w in workers)
    return {"status": "ok" if n else "degraded", "healthy_workers": n,
            "total_workers": len(workers), "workers": workers}


@app.api_route("/v1/{path:path}", methods=["GET", "POST"])
async def proxy(path: str, request: Request):
    worker = pick_worker()
    if worker is None:
        raise HTTPException(status_code=503, detail="no healthy replicas")
    body = await request.body()
    headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length")}
    client = httpx.AsyncClient(timeout=S.request_timeout)
    _in_flight[worker] += 1
    try:
        upstream = await client.send(
            client.build_request(request.method, f"{worker}/v1/{path}", params=request.query_params,
                                 headers=headers, content=body),
            stream=True)
    except (httpx.ConnectError, httpx.TimeoutException) as e:
        _in_flight[worker] -= 1
        await client.aclose()
        if isinstance(e, httpx.ConnectError):
            _healthy[worker] = False
            raise HTTPException(status_code=503, detail=f"replica {worker} unreachable")
        raise HTTPException(status_code=504, detail=f"replica {worker} timed out")

    async def relay():
        # The in-flight count stays up until the whole response (or stream) has been relayed.
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            await upstream.aclose()
            await client.aclose()
            _in_flight[worker] -= 1

    return StreamingResponse(relay(), status_code=upstream.status_code,
                             media_type=upstream.headers.get("content-type"))


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description="Qwen3.5 vLLM gateway")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--workers", required=True, help="comma-separated replica URLs")
    a = ap.parse_args()
    S.workers = [u.rstrip("/") for u in a.workers.split(",") if u]
    uvicorn.run(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
