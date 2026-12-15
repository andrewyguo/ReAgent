"""The FLUX.2 klein client (servers/flux2_klein): text-to-image `generate` only, which is all the
loop asks of the server, and waiting for the server to come up."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import requests


@dataclass
class GenerationResult:
    image_path: str
    seed: int
    latency: float
    peak_vram_gb: float
    worker_id: str
    request_id: str
    metadata: dict


class Flux2KleinClient:
    def __init__(self, server_url: str, output_dir: str = "./flux2_klein_outputs"):
        self.server_url = server_url.rstrip("/")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def health(self) -> dict:
        resp = requests.get(f"{self.server_url}/health", timeout=10)
        resp.raise_for_status()
        return resp.json()

    def generate(self, prompt: str, seed: Optional[int] = None, width: int = 1024,
                 height: int = 1024, steps: int = 4, guidance: float = 1.0) -> GenerationResult:
        """One image; the server seeds a CPU generator from `seed`, so (prompt, seed, size, steps)
        determine the image on a given GPU type."""
        payload = {"prompt": prompt, "seed": seed, "width": width, "height": height,
                   "num_inference_steps": steps, "guidance_scale": guidance}
        resp = requests.post(f"{self.server_url}/generate",
                             json={k: v for k, v in payload.items() if v is not None}, timeout=300)
        resp.raise_for_status()
        data = resp.json()
        meta = data["metadata"]
        img_resp = requests.get(f"{self.server_url}{data['image_url']}", timeout=60)
        img_resp.raise_for_status()
        local_path = self.output_dir / f"{meta['request_id']}.png"
        local_path.write_bytes(img_resp.content)
        return GenerationResult(image_path=str(local_path), seed=meta["seed"],
                                latency=meta["latency_seconds"], peak_vram_gb=meta["peak_vram_gb"],
                                worker_id=meta["worker_id"], request_id=meta["request_id"],
                                metadata=meta)


async def wait_flux_healthy(client, max_minutes: float, poll_s: float = 15) -> bool:
    """Poll the server until it reports a healthy worker, or `max_minutes` pass (always probes at
    least once)."""
    deadline = time.monotonic() + max_minutes * 60
    k = 0
    while True:
        try:
            h = client.health()
            if h.get("status") == "ok" and h.get("healthy_workers", 0) > 0:
                return True
        except Exception as e:  # noqa: BLE001
            if k % 20 == 0:
                print(f"[genloop] FLUX unreachable ({e}); waiting ...", flush=True)
        k += 1
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(poll_s)
