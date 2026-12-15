"""FLUX.2 [klein] 9B image-generation worker: one GPU, one request at a time.

Wraps diffusers' Flux2KleinPipeline in bf16, as the paper's runs did. Text-to-image only.
servers/launch.sh runs one worker per GPU behind gateway.py:

    CUDA_VISIBLE_DEVICES=1 python servers/flux2_klein/server.py --port 8190 --worker-id flux-0 \
        --output-dir runs/servers/flux/outputs --revision <pinned revision>

The API is the one the paper's server had, so the harness's client works unchanged:
    GET  /health
    POST /generate {"prompt", "seed", "width", "height", "num_inference_steps", "guidance_scale"}
         -> {"metadata": {...}, "image_url": "/images/<request_id>.png"}
    GET  /images/<request_id>.png
"""

import argparse
import hashlib
import json
import logging
import random
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("flux2_klein")


class Settings:
    """Set from the command line in main(). The defaults let tests import the module."""
    repo = "black-forest-labs/FLUX.2-klein-9B"
    revision: Optional[str] = None
    device = "cuda:0"
    worker_id = "flux-0"
    output_dir = Path("runs/servers/flux/outputs")
    log_dir = Path("runs/servers/flux/requests")
    compile = False


S = Settings()


class GenerationRequest(BaseModel):
    # Unknown fields (the old server's edit/inpaint inputs, e.g. `image` or `mask`) are rejected
    # rather than silently ignored.
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(..., min_length=1)
    width: int = Field(1024, ge=256, le=2048)
    height: int = Field(1024, ge=256, le=2048)
    # FLUX.2 klein is guidance-distilled for 4 steps: 4 steps and guidance 1.0 are its defaults.
    num_inference_steps: int = Field(4, ge=1, le=100)
    guidance_scale: float = Field(1.0, ge=0.0, le=20.0)
    seed: Optional[int] = Field(None, description="RNG seed; random if omitted")


class GenerationMetadata(BaseModel):
    request_id: str
    worker_id: str
    timestamp: str
    model_id: str
    model_revision: Optional[str]
    prompt: str
    mode: str = "t2i"
    width: int
    height: int
    num_inference_steps: int
    guidance_scale: float
    seed: int
    latency_seconds: float
    peak_vram_gb: float
    output_path: str
    content_hash: str
    library_versions: dict


class GenerationResponse(BaseModel):
    metadata: GenerationMetadata
    image_url: str


_pipeline = None
_generate_lock = threading.Lock()
_IMAGE_NAME = re.compile(r"^[0-9a-f-]+\.png$")


def local_snapshot(repo: str, revision: Optional[str]) -> Optional[Path]:
    """The folder of the pinned weights in the Hugging Face cache, or None if they aren't there.

    Loaded by folder rather than by name: scripts/download_models.py leaves out the repo's files
    nobody loads (a second copy of the weights, sample images), and offline, huggingface_hub
    refuses a snapshot that misses any file of the repo."""
    from huggingface_hub.constants import HF_HUB_CACHE

    folder = Path(HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}" / "snapshots" / str(revision)
    return folder if revision and (folder / "model_index.json").is_file() else None


def load_pipeline() -> None:
    global _pipeline
    from diffusers import Flux2KleinPipeline

    logger.info(f"Loading {S.repo} @ {S.revision or 'default revision'} in bf16 on {S.device}")
    folder = local_snapshot(S.repo, S.revision)
    if folder is not None:
        pipe = Flux2KleinPipeline.from_pretrained(str(folder), torch_dtype=torch.bfloat16)
    else:
        pipe = Flux2KleinPipeline.from_pretrained(S.repo, revision=S.revision, torch_dtype=torch.bfloat16)
    # The 9B model (~29 GB of bf16 weights) fits whole on a 48 GB GPU, so it stays resident.
    pipe.to(S.device)
    if S.compile:
        pipe.transformer = torch.compile(pipe.transformer)
    _pipeline = pipe
    logger.info(f"Pipeline ready; GPU memory {torch.cuda.memory_allocated() / 1e9:.2f} GB")


def starting_noise(pipe, width: int, height: int, generator: torch.Generator) -> torch.Tensor:
    """The latents a seed starts from, drawn in float32; the pipeline converts them to its bf16.

    Left to the pipeline, the noise is drawn in bf16, and PyTorch 2.11 and 2.12 draw different bf16
    numbers from one seed (their float32 numbers are the same, and 2.12's bf16 ones are those,
    rounded). The paper's server ran 2.12, so this also gives a seed the paper's noise."""
    cell = pipe.vae_scale_factor * 2            # pixels per latent cell, after packing
    shape = (1, pipe.transformer.config.in_channels, height // cell, width // cell)
    return torch.randn(shape, generator=generator, dtype=torch.float32)


def generate_image(req: GenerationRequest) -> GenerationMetadata:
    with _generate_lock:  # one generation at a time on this GPU
        return _generate_locked(req)


def _generate_locked(req: GenerationRequest) -> GenerationMetadata:
    import diffusers

    request_id = str(uuid.uuid4())
    timestamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    seed = req.seed if req.seed is not None else random.randint(0, 2**63 - 1)
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    # Seeded on the CPU, as in the paper's server, so a seed gives the same starting noise
    # whatever the GPU.
    generator = torch.Generator(device="cpu").manual_seed(seed)
    result = _pipeline(
        prompt=req.prompt,
        image=None,
        num_inference_steps=req.num_inference_steps,
        guidance_scale=req.guidance_scale,
        width=req.width,
        height=req.height,
        generator=generator,
        latents=starting_noise(_pipeline, req.width, req.height, generator),
    )
    image = result.images[0]
    latency = time.time() - t0
    peak_vram = torch.cuda.max_memory_allocated() / 1e9 if cuda else 0.0

    S.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = S.output_dir / f"{request_id}.png"
    image.save(output_path)
    meta = GenerationMetadata(
        request_id=request_id,
        worker_id=S.worker_id,
        timestamp=timestamp,
        model_id=S.repo,
        model_revision=S.revision,
        prompt=req.prompt,
        width=req.width,
        height=req.height,
        num_inference_steps=req.num_inference_steps,
        guidance_scale=req.guidance_scale,
        seed=seed,
        latency_seconds=round(latency, 2),
        peak_vram_gb=round(peak_vram, 2),
        output_path=str(output_path),
        content_hash=hashlib.sha256(output_path.read_bytes()).hexdigest(),
        library_versions={"torch": torch.__version__, "diffusers": diffusers.__version__},
    )
    S.log_dir.mkdir(parents=True, exist_ok=True)
    (S.log_dir / f"{request_id}.json").write_text(json.dumps(meta.model_dump(), indent=2))
    logger.info(f"Generated {request_id}: {req.width}x{req.height}, {req.num_inference_steps} steps, "
                f"seed={seed}, {latency:.1f}s, peak {peak_vram:.1f} GB")
    return meta


@asynccontextmanager
async def lifespan(app: FastAPI):
    if _pipeline is None:  # tests install a stub pipeline before starting the app
        load_pipeline()
    yield


app = FastAPI(title="FLUX.2 [klein] 9B worker", lifespan=lifespan)


@app.get("/health")
def health():
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="model still loading")
    return {
        "status": "ok",
        "worker_id": S.worker_id,
        "model": S.repo,
        "revision": S.revision,
        "device": S.device,
        "gpu_memory_allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2)
        if torch.cuda.is_available() else 0.0,
    }


@app.post("/generate", response_model=GenerationResponse)
def generate(req: GenerationRequest):
    try:
        meta = generate_image(req)
    except Exception as e:  # noqa: BLE001 - report the failure to the client
        logger.exception(f"generation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    return GenerationResponse(metadata=meta, image_url=f"/images/{meta.request_id}.png")


@app.get("/images/{filename}")
def get_image(filename: str):
    path = S.output_dir / filename
    if not _IMAGE_NAME.match(filename) or not path.is_file():
        raise HTTPException(status_code=404, detail="image not found")
    return FileResponse(path, media_type="image/png")


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description="FLUX.2 [klein] worker (one GPU)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8190)
    ap.add_argument("--worker-id", default=S.worker_id)
    ap.add_argument("--repo", default=S.repo)
    ap.add_argument("--revision", default=None, help="pinned revision (see reagent/models.py)")
    ap.add_argument("--device", default=S.device)
    ap.add_argument("--output-dir", type=Path, default=S.output_dir, help="where images are written")
    ap.add_argument("--log-dir", type=Path, default=None,
                    help="one JSON per request (default: <output-dir>/../requests)")
    ap.add_argument("--compile", action="store_true", help="torch.compile the transformer (off in the paper)")
    a = ap.parse_args()
    S.repo, S.revision, S.device, S.worker_id = a.repo, a.revision, a.device, a.worker_id
    S.output_dir = a.output_dir.resolve()
    S.log_dir = (a.log_dir or a.output_dir.parent / "requests").resolve()
    S.compile = a.compile
    uvicorn.run(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
