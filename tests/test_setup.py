"""Tests of the setup pieces that need no GPU: the model pins, lock parsing, and the server
launcher's command lines (via --dry-run)."""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reagent import models  # noqa: E402

# The flags the paper's Qwen server ran with (server-ad/qwen3.5-vllm-server/launch.sh defaults).
PAPER_QWEN_FLAGS = [
    ("--quantization", "moe_wna16"), ("--dtype", "bfloat16"), ("--tensor-parallel-size", "1"),
    ("--enable-prefix-caching", None),
    ("--structured-outputs-config", '{"backend": "xgrammar"}'), ("--reasoning-parser", "qwen3"),
    ("--default-chat-template-kwargs", '{"enable_thinking": false}'),
    ("--max-num-seqs", "128"), ("--max-model-len", "32768"), ("--gpu-memory-utilization", "0.90"),
    ("--trust-remote-code", None),
]


def test_pins_are_full_commits():
    for m in models.HF_MODELS.values():
        assert len(m.revision) == 40 and all(c in "0123456789abcdef" for c in m.revision), m.repo
    for w in models.YOLO_WEIGHTS.values():
        assert len(w.sha256) == 64


def _download_script(monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("download_models", ROOT / "scripts" / "download_models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "RETRY_S", 0)
    return mod


def test_weight_downloads_retry_network_failures_only(monkeypatch):
    import httpx
    import huggingface_hub
    from huggingface_hub.errors import GatedRepoError
    D = _download_script(monkeypatch)
    calls = []

    def flaky(repo):
        calls.append(repo)
        if len(calls) < 3:
            raise httpx.ConnectError("[Errno 101] Network is unreachable")
    monkeypatch.setattr(huggingface_hub, "auth_check", flaky)
    assert D.access_problems(["gd"]) == [] and len(calls) == 3

    def down(repo):
        calls.append(repo)
        raise httpx.ConnectError("[Errno 101] Network is unreachable")
    calls.clear()
    monkeypatch.setattr(huggingface_hub, "auth_check", down)
    (line,) = D.access_problems(["gd"])
    assert len(calls) == D.ATTEMPTS and "Check the network" in line and "no access" not in line

    def gated(repo):
        calls.append(repo)
        raise GatedRepoError("403", response=httpx.Response(403, request=httpx.Request("GET", "https://hf.co")))
    calls.clear()
    monkeypatch.setattr(huggingface_hub, "auth_check", gated)
    (line,) = D.access_problems(["sam3"])
    assert len(calls) == 1 and "no access with this token" in line


def test_snapshot_path_layout(tmp_path, monkeypatch):
    monkeypatch.setenv("REAGENT_MODELS", str(tmp_path))
    m = models.HF_MODELS["qwen"]
    assert models.snapshot_path(m) == (tmp_path / "hf" / "models--Qwen--Qwen3.5-35B-A3B-GPTQ-Int4"
                                       / "snapshots" / m.revision)


def test_downloaded_weights_load_from_their_folder(tmp_path, monkeypatch):
    """No network and no token at run time (SAM3 and DINOv3 are gated)."""
    monkeypatch.setenv("REAGENT_MODELS", str(tmp_path))
    m = models.HF_MODELS["sam3"]
    by_name = (m.repo, {"revision": m.revision})
    assert models.pretrained(m.repo, m.revision) == by_name
    folder = models.snapshot_path(m)
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    assert models.pretrained(m.repo, m.revision) == by_name          # a download cut short
    (folder / "model.safetensors").write_text("")
    assert models.pretrained(m.repo, m.revision) == (str(folder), {})
    assert models.pretrained("my/other", None) == ("my/other", {"revision": None})


def test_lock_parsing(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import check_env

    lock = tmp_path / "x.lock"
    lock.write_text(
        "# header\n"
        "numpy==2.3.5\n    # via vllm\n"
        "uvicorn[standard]==0.49.0 ; python_version >= '3.8'\n"
        "torch @ https://download.pytorch.org/whl/cu129/torch-2.11.0%2Bcu129-cp311-cp311-manylinux_2_28_x86_64.whl\n"
        "Pillow==12.2.0\n")
    assert check_env.lock_pins(lock) == {"numpy": "2.3.5", "uvicorn": "0.49.0",
                                         "torch": "2.11.0+cu129", "pillow": "12.2.0"}


def dry_run(*args: str) -> list[list[str]]:
    env = {**os.environ, "PATH": os.environ.get("PATH", "")}
    out = subprocess.run(["bash", str(ROOT / "servers" / "launch.sh"), "start", "--dry-run", *args],
                         capture_output=True, text=True, check=True, env=env).stdout
    return [shlex.split(line) for line in out.splitlines() if "server.py" in line or "vllm" in line
            or "gateway.py" in line]


def test_launcher_uses_the_paper_flags(tmp_path):
    cmds = dry_run("--qwen-gpus", "0", "--flux-gpus", "1,2,3", "--models-dir", str(tmp_path))
    qwen = [c for c in cmds if "vllm" in c]
    flux = [c for c in cmds if any(p.endswith("flux2_klein/server.py") for p in c)]
    assert len(qwen) == 1 and len(flux) == 3
    q = qwen[0]
    assert q[0] == "CUDA_VISIBLE_DEVICES=0" and q[1:4] == ["vllm", "serve", models.HF_MODELS["qwen"].repo]
    for flag, value in PAPER_QWEN_FLAGS:
        assert flag in q, flag
        if value is not None:
            assert q[q.index(flag) + 1] == value, flag
    assert q[q.index("--revision") + 1] == models.HF_MODELS["qwen"].revision
    assert [c[0] for c in flux] == ["CUDA_VISIBLE_DEVICES=1", "CUDA_VISIBLE_DEVICES=2", "CUDA_VISIBLE_DEVICES=3"]
    for c in flux:
        assert c[c.index("--revision") + 1] == models.HF_MODELS["flux"].revision


def test_launcher_refuses_shared_gpus(tmp_path):
    r = subprocess.run(["bash", str(ROOT / "servers" / "launch.sh"), "start", "--dry-run",
                        "--qwen-gpus", "0", "--flux-gpus", "0,1", "--models-dir", str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "GPU 0 is in both" in r.stderr
