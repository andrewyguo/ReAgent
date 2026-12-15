"""Gateway in front of the FLUX.2 [klein] workers (one per GPU).

Sends each POST /generate to a healthy worker: an idle one if there is one, taking turns among
them. Serves the images the workers write to their shared output directory.

    python servers/flux2_klein/gateway.py --port 8180 \
        --workers http://127.0.0.1:8190,http://127.0.0.1:8191 --output-dir runs/servers/flux/outputs
"""

import argparse
import asyncio
import logging
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("flux2_klein.gateway")


class Settings:
    """Set from the command line in main(), or by tests before the app starts."""
    workers: list[str] = ["http://127.0.0.1:8190"]
    output_dir = Path("runs/servers/flux/outputs")
    request_timeout = 300.0
    health_interval = 10.0


S = Settings()
_busy: dict[str, bool] = {}
_healthy: dict[str, bool] = {}
_turn = 0
_IMAGE_NAME = re.compile(r"^[0-9a-f-]+\.png$")


async def check_worker_health() -> None:
    async with httpx.AsyncClient(timeout=5.0) as client:
        for url in S.workers:
            try:
                _healthy[url] = (await client.get(f"{url}/health")).status_code == 200
            except Exception:  # noqa: BLE001 - any failure means unhealthy
                _healthy[url] = False


def pick_worker() -> str | None:
    """An idle healthy worker if there is one (else any healthy one), taking turns."""
    global _turn
    healthy = [u for u in S.workers if _healthy.get(u)]
    candidates = [u for u in healthy if not _busy.get(u)] or healthy
    if not candidates:
        return None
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
        _busy.setdefault(url, False)
    await check_worker_health()
    logger.info(f"{sum(_healthy.values())}/{len(S.workers)} workers healthy: {S.workers}")
    task = asyncio.create_task(_health_loop())
    yield
    task.cancel()


app = FastAPI(title="FLUX.2 [klein] gateway", lifespan=lifespan)


@app.get("/health")
async def health():
    await check_worker_health()
    workers = [{"url": u, "healthy": bool(_healthy.get(u)), "busy": bool(_busy.get(u))}
               for u in S.workers]
    n = sum(w["healthy"] for w in workers)
    return {"status": "ok" if n else "degraded", "healthy_workers": n,
            "total_workers": len(workers), "workers": workers}


@app.post("/generate")
async def generate(request: Request):
    body = await request.json()
    worker = pick_worker()
    if worker is None:
        raise HTTPException(status_code=503, detail="no healthy workers")
    _busy[worker] = True
    try:
        async with httpx.AsyncClient(timeout=S.request_timeout) as client:
            t0 = time.time()
            resp = await client.post(f"{worker}/generate", json=body)
            latency = time.time() - t0
        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        result = resp.json()
        result["gateway"] = {"worker_url": worker, "gateway_latency_seconds": round(latency, 2)}
        return JSONResponse(content=result)
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail=f"worker {worker} timed out")
    except httpx.ConnectError:
        _healthy[worker] = False
        raise HTTPException(status_code=503, detail=f"worker {worker} unreachable")
    finally:
        _busy[worker] = False


@app.get("/images/{filename}")
def get_image(filename: str):
    path = S.output_dir / filename
    if not _IMAGE_NAME.match(filename) or not path.is_file():
        raise HTTPException(status_code=404, detail="image not found")
    return FileResponse(path, media_type="image/png")


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description="FLUX.2 [klein] gateway")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8180)
    ap.add_argument("--workers", required=True, help="comma-separated worker URLs")
    ap.add_argument("--output-dir", type=Path, required=True, help="the workers' shared output directory")
    a = ap.parse_args()
    S.workers = [u.rstrip("/") for u in a.workers.split(",") if u]
    S.output_dir = a.output_dir.resolve()
    uvicorn.run(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
