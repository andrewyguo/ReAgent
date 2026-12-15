"""CPU-only tests of the model servers, with stub models in place of FLUX and vLLM.

They check the FLUX worker's API, the arguments it hands the pipeline (seeding included), and both
gateways' routing and proxying.
"""
from __future__ import annotations

import importlib.util
import itertools
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
_ids = itertools.count()

# The request body the paper's harness sends for every image (FLUX client -> /generate).
HARNESS_REQUEST = {"prompt": "A loading bay at night - a fire extinguisher on the wall by the shutter",
                   "seed": 2000000, "width": 1024, "height": 768,
                   "num_inference_steps": 4, "guidance_scale": 1.0}
QWEN = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"


def load(rel_path: str):
    """A fresh copy of a server module, so module-level state never leaks between tests."""
    name = f"server_under_test_{next(_ids)}"
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # FastAPI resolves the request models through sys.modules
    spec.loader.exec_module(mod)
    return mod


class StubPipeline:
    """Stands in for Flux2KleinPipeline: records each call and returns a flat-colour image."""

    vae_scale_factor = 8
    transformer = SimpleNamespace(config=SimpleNamespace(in_channels=128))

    def __init__(self):
        self.calls = []

    def __call__(self, **kw):
        self.calls.append(kw)
        return type("Output", (), {"images": [Image.new("RGB", (kw["width"], kw["height"]), (40, 80, 120))]})()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Serve:
    """Runs an ASGI app with uvicorn on a free local port, in a background thread."""

    def __init__(self, app):
        self.port = free_port()
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.url = f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        self.thread.start()
        for _ in range(400):
            if self.server.started:
                return self
            time.sleep(0.05)
        raise RuntimeError("test server did not start")

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join(timeout=10)


def flux_worker(out_dir: Path, worker_id: str):
    mod = load("servers/flux2_klein/server.py")
    mod.S.output_dir = out_dir / "outputs"
    mod.S.log_dir = out_dir / "requests"
    mod.S.worker_id = worker_id
    mod._pipeline = StubPipeline()
    return mod


def test_flux_worker_generate(tmp_path):
    worker = flux_worker(tmp_path, "flux-0")
    with TestClient(worker.app) as client:
        assert client.get("/health").json()["status"] == "ok"
        r = client.post("/generate", json=HARNESS_REQUEST)
        assert r.status_code == 200, r.text
        data = r.json()
        meta = data["metadata"]
        # The fields the harness's FLUX client reads.
        assert meta["seed"] == 2000000 and meta["worker_id"] == "flux-0"
        assert {"request_id", "latency_seconds", "peak_vram_gb"} <= meta.keys()
        image = client.get(data["image_url"])
        assert image.status_code == 200 and image.headers["content-type"] == "image/png"
    assert (tmp_path / "requests" / f"{meta['request_id']}.json").exists()

    # The pipeline gets exactly the arguments the paper's server passed it, and a CPU generator
    # seeded with the request's seed.
    call = worker._pipeline.calls[-1]
    assert {k: v for k, v in call.items() if k not in ("generator", "latents")} == {
        "prompt": HARNESS_REQUEST["prompt"], "image": None, "num_inference_steps": 4,
        "guidance_scale": 1.0, "width": 1024, "height": 768}
    assert call["generator"].device.type == "cpu"
    assert call["generator"].initial_seed() == 2000000
    # The starting noise is the seed's float32 draw, which doesn't depend on the PyTorch version.
    want = torch.randn((1, 128, 48, 64), generator=torch.Generator("cpu").manual_seed(2000000), dtype=torch.float32)
    assert call["latents"].dtype == torch.float32 and torch.equal(call["latents"], want)
    assert [round(v, 4) for v in want.flatten()[:4].tolist()] == [-0.0099, 0.6437, 0.269, -0.6269]


@pytest.mark.parametrize("removed", [{"mask": "m.png"}, {"image": "i.png"}, {"json_prompt": {"a": 1}}])
def test_flux_worker_rejects_removed_modes(tmp_path, removed):
    with TestClient(flux_worker(tmp_path, "flux-0").app) as client:
        assert client.post("/generate", json={**HARNESS_REQUEST, **removed}).status_code == 422


def test_flux_worker_serves_only_its_images(tmp_path):
    (tmp_path / "outputs").mkdir()
    (tmp_path / "outputs" / "notes.txt").write_text("not an image")
    with TestClient(flux_worker(tmp_path, "flux-0").app) as client:
        assert client.get("/images/notes.txt").status_code == 404
        assert client.get("/images/0000-missing.png").status_code == 404


def test_flux_gateway_takes_turns_and_serves_images(tmp_path):
    w0, w1 = flux_worker(tmp_path, "flux-0"), flux_worker(tmp_path, "flux-1")
    with Serve(w0.app) as s0, Serve(w1.app) as s1:
        gw = load("servers/flux2_klein/gateway.py")
        gw.S.workers = [s0.url, s1.url]
        gw.S.output_dir = tmp_path / "outputs"
        with TestClient(gw.app) as client:
            health = client.get("/health").json()
            assert health["healthy_workers"] == 2
            used = []
            for _ in range(4):
                r = client.post("/generate", json=HARNESS_REQUEST)
                assert r.status_code == 200, r.text
                used.append(r.json()["metadata"]["worker_id"])
                assert client.get(r.json()["image_url"]).status_code == 200
            assert used == ["flux-0", "flux-1", "flux-0", "flux-1"]


def test_flux_gateway_without_workers(tmp_path):
    gw = load("servers/flux2_klein/gateway.py")
    gw.S.workers = [f"http://127.0.0.1:{free_port()}"]  # nothing listens there
    gw.S.output_dir = tmp_path
    with TestClient(gw.app) as client:
        assert client.get("/health").json()["status"] == "degraded"
        assert client.post("/generate", json=HARNESS_REQUEST).status_code == 503


def stub_vllm() -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    def health():
        return {}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": QWEN, "object": "model", "max_model_len": 32768}]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        if body.get("stream"):
            def events():
                for piece in ("Hel", "lo"):
                    yield 'data: {"choices": [{"delta": {"content": "%s"}}]}\n\n' % piece
                yield "data: [DONE]\n\n"
            return StreamingResponse(events(), media_type="text/event-stream")
        return {"choices": [{"message": {"role": "assistant", "content": "Hello"}}], "echo": body}

    return app


def test_qwen_gateway_proxies_requests_and_streams():
    with Serve(stub_vllm()) as replica:
        gw = load("servers/qwen_vllm/gateway.py")
        gw.S.workers = [replica.url]
        with TestClient(gw.app) as client:
            assert client.get("/v1/models").json()["data"][0]["id"] == QWEN
            # A request shaped like the harness's: constrained JSON, thinking off.
            body = {"model": QWEN, "messages": [{"role": "user", "content": "hi"}], "temperature": 1.3,
                    "top_p": 0.95, "max_tokens": 6000, "chat_template_kwargs": {"enable_thinking": False},
                    "response_format": {"type": "json_schema",
                                        "json_schema": {"name": "x", "schema": {"type": "object"}}}}
            r = client.post("/v1/chat/completions", json=body)
            assert r.status_code == 200
            assert r.json()["echo"] == body  # passed through unchanged
            streamed = client.post("/v1/chat/completions", json={**body, "stream": True}).text
            assert '"Hel"' in streamed and '"lo"' in streamed and "[DONE]" in streamed


def test_qwen_gateway_balances_replicas():
    with Serve(stub_vllm()) as a, Serve(stub_vllm()) as b:
        gw = load("servers/qwen_vllm/gateway.py")
        gw.S.workers = [a.url, b.url]
        with TestClient(gw.app):
            picks = [gw.pick_worker() for _ in range(4)]
        assert picks == [a.url, b.url, a.url, b.url]


# ---------------------------------------------------------------- starting up
def test_flux_worker_finds_the_pinned_snapshot_folder(tmp_path, monkeypatch):
    # loaded by folder: offline, huggingface_hub refuses a snapshot without every file of the repo,
    # and ours leaves out the ones nobody loads
    from huggingface_hub import constants
    server = load("servers/flux2_klein/server.py")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    snap = tmp_path / "models--org--flux" / "snapshots" / "abc"
    assert server.local_snapshot("org/flux", "abc") is None
    snap.mkdir(parents=True)
    (snap / "model_index.json").write_text("{}")
    assert server.local_snapshot("org/flux", "abc") == snap
    assert server.local_snapshot("org/flux", None) is None


def test_launcher_stops_waiting_when_any_server_dies(tmp_path):
    """A FLUX worker that fails at once is reported while Qwen is still starting."""
    import os
    import subprocess
    import sys
    import time

    from reagent import models
    root = Path(__file__).resolve().parents[1]
    for key in ("qwen", "flux"):
        m = models.HF_MODELS[key]
        (tmp_path / "models" / "hf" / f"models--{m.repo.replace('/', '--')}" / "snapshots" / m.revision).mkdir(parents=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "vllm").write_text("#!/bin/bash\nsleep 120\n")
    (bin_dir / "python").write_text("#!/bin/bash\ncase \"$*\" in *flux2_klein*) echo no weights; exit 1;; esac\n"
                                    f"exec {sys.executable} \"$@\"\n")
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    cmd = ["bash", str(root / "servers" / "launch.sh")]
    run = ["--run-dir", str(tmp_path / "run")]
    start = [*cmd, "start", "--models-dir", str(tmp_path / "models"), *run]
    ports = ["--qwen-port", str(free_port()), "--flux-port", str(free_port())]
    # a port somebody else's server has is refused, not taken for ours
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        r = subprocess.run([*start, "--qwen-port", str(s.getsockname()[1])], env=env, capture_output=True,
                           text=True, timeout=60)
        assert r.returncode != 0 and "already in use" in r.stderr and not (tmp_path / "run" / "pids").exists()
    t0 = time.monotonic()
    r = subprocess.run([*start, *ports], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and "flux-0 exited" in r.stderr and "no weights" in r.stderr
    assert time.monotonic() - t0 < 30
    # a replica whose main process was killed leaves its engine behind; stop ends that too
    qwen = int((tmp_path / "run" / "pids" / "qwen-0.pid").read_text())
    os.kill(qwen, 9)
    time.sleep(0.5)
    os.killpg(qwen, 0)
    subprocess.run([*cmd, "stop", *run], env=env, check=True, capture_output=True, timeout=60)
    assert not list((tmp_path / "run" / "pids").glob("*.pid"))
    with pytest.raises(ProcessLookupError):
        os.killpg(qwen, 0)


def test_launcher_gives_vllm_the_environments_cuda_toolkit(tmp_path):
    """vLLM's flashinfer compiles kernels with CUDA_HOME's nvcc and links them to libcudart.so: the
    environment's, whatever the system has (or lacks) and the shell exports."""
    import os
    import subprocess
    import sysconfig
    root = Path(__file__).resolve().parents[1]
    src = (root / "servers" / "launch.sh").read_text()
    fn = src[src.index("use_env_cuda_toolkit() {"):]
    fn = fn[:fn.index("\n}\n") + 3]
    home = Path(sys.prefix) / "cuda-12.9"                      # setup.sh --cuda 12.9
    if not home.is_dir():
        home = Path(sysconfig.get_path("purelib")) / "nvidia" / "cu13"
    if not (home / "bin" / "nvcc").is_file():
        pytest.skip("no CUDA toolkit in this environment")
    r = subprocess.run(["bash", "-c", f'die() {{ echo "$*"; exit 1; }}; PY={sys.executable}; RUN_DIR={tmp_path}\n'
                        f'{fn}\nuse_env_cuda_toolkit; echo "$CUDA_HOME"; command -v nvcc; echo "$NVCC_APPEND_FLAGS"; '
                        'echo "$FLASHINFER_EXTRA_LDFLAGS"; echo "$VLLM_CACHE_ROOT"; echo "$FLASHINFER_WORKSPACE_BASE"'],
                       env={**{k: v for k, v in os.environ.items() if k not in ("VLLM_CACHE_ROOT", "FLASHINFER_WORKSPACE_BASE")},
                            "CUDA_HOME": "/usr/local/cuda-11.5"}, capture_output=True, text=True)
    got_home, nvcc, flags, link, *caches = r.stdout.split("\n")[:6]
    assert Path(got_home) == home and Path(nvcc) == home / "bin" / "nvcc", r.stdout + r.stderr
    assert "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK" in flags
    assert link.startswith(f"-L'{tmp_path}/cuda-link'")
    runtime = tmp_path / "cuda-link" / "libcudart.so"
    assert runtime.exists() and runtime.resolve().is_relative_to(home.resolve())
    assert all(Path(c).is_relative_to(Path(sys.prefix) / "server-cache" / home.name) for c in caches)
