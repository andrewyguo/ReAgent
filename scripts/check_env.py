#!/usr/bin/env python
"""Check a ReAgent environment: Python, pinned packages, imports, GPUs, model weights, CLIs,
and, with --servers, the two model servers.

    python scripts/check_env.py
    python scripts/check_env.py --servers [--llm-url http://host:8000] [--flux-url http://host:8180]

Exits with 1 if any check FAILs. A WARN (for example "no GPU", or weights not downloaded yet) does
not fail the check.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata as md
import json
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))  # works without the editable install

from reagent.models import HF_MODELS, YOLO_WEIGHTS, models_dir, snapshot_path, yolo_dir  # noqa: E402

IMPORTS = ["torch", "torchvision", "torchcodec", "transformers", "diffusers", "vllm", "ultralytics",
           "claude_agent_sdk", "mcp", "pycocotools", "cv2", "numpy", "scipy", "PIL", "yaml",
           "httpx", "fastapi", "uvicorn"]
CODEX_VERSION = "0.163.0"
CUDA13_MIN_DRIVER = 580

results: list[tuple[str, str, str]] = []


def report(status: str, check: str, detail: str = "") -> None:
    results.append((status, check, detail))
    print(f"{status:5s} {check}" + (f": {detail}" if detail else ""), flush=True)


def canon(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def lock_pins(lock: Path) -> dict[str, str]:
    """name -> version from a `uv pip compile` lock (both `name==ver` and `name @ url` lines)."""
    pins = {}
    for line in lock.read_text().splitlines():
        if m := re.match(r"^([A-Za-z0-9][A-Za-z0-9_.\-]*)(\[[^\]]*\])?==([^\s;]+)", line):
            pins[canon(m.group(1))] = m.group(3)
        elif m := re.match(r"^([A-Za-z0-9][A-Za-z0-9_.\-]*) @ (\S+)", line):
            wheel = urllib.parse.unquote(m.group(2).rsplit("/", 1)[-1])
            pins[canon(m.group(1))] = wheel.split("-")[1]
    return pins


def check_python() -> None:
    v = sys.version_info
    status = "OK" if (v.major, v.minor) == (3, 11) else "FAIL"
    report(status, "python", f"{v.major}.{v.minor}.{v.micro} at {sys.prefix} (needs 3.11)")


def check_packages() -> None:
    marker = Path(sys.prefix) / ".reagent-lock"
    lock = REPO_ROOT / (marker.read_text().strip() if marker.exists() else "requirements.lock")
    if not lock.exists():
        report("FAIL", "packages", f"{lock} not found")
        return
    pins = lock_pins(lock)
    installed = {canon(d.metadata["Name"]): d.version for d in md.distributions()}
    wrong = [f"{n} {installed.get(n, 'missing')} (lock {v})"
             for n, v in sorted(pins.items()) if installed.get(n) != v]
    if wrong:
        report("FAIL", "packages", f"{len(wrong)} differ from {lock.name}: " + "; ".join(wrong[:10]))
    else:
        report("OK", "packages", f"all {len(pins)} match {lock.name}")


def check_imports() -> None:
    failed = []
    for mod in IMPORTS:
        try:
            importlib.import_module(mod)
        except Exception as e:  # noqa: BLE001 - report every failure, keep going
            failed.append(f"{mod} ({type(e).__name__}: {e})")
    if failed:
        report("FAIL", "imports", "; ".join(failed))
    else:
        report("OK", "imports", f"{len(IMPORTS)} modules")


def driver_version() -> str | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.split()
        return out[0] if out else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def check_gpus() -> None:
    import torch

    built = torch.version.cuda
    drv = driver_version()
    hint = ""
    if drv and built and built.startswith("13.") and int(drv.split(".")[0]) < CUDA13_MIN_DRIVER:
        hint = (f". This build uses CUDA {built}, which needs driver >= {CUDA13_MIN_DRIVER}; "
                f"rebuild with `bash setup.sh --cuda 12.9`")
    try:
        # With a too-old driver is_available() can still say True; initialising CUDA then fails.
        n = torch.cuda.device_count() if torch.cuda.is_available() else 0
        names = ", ".join(torch.cuda.get_device_name(i) for i in range(n))
    except RuntimeError as e:
        report("WARN", "gpus", f"CUDA unusable: {str(e).splitlines()[0][:120]} "
               f"(torch CUDA {built}, driver {drv or 'not found'}){hint}")
        return
    if n:
        report("OK", "gpus", f"{n}: {names} (torch CUDA {built}, driver {drv})")
    else:
        report("WARN", "gpus", f"no usable GPU (torch CUDA {built}, driver {drv or 'not found'}){hint}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_models() -> None:
    for m in HF_MODELS.values():
        if snapshot_path(m).is_dir():
            report("OK", f"weights {m.key}", f"{m.repo} @ {m.revision[:12]}")
        else:
            report("WARN", f"weights {m.key}", f"{m.repo} @ {m.revision[:12]} not in {models_dir()} "
                   f"(python scripts/download_models.py --only {m.key})")
    for w in YOLO_WEIGHTS.values():
        path = yolo_dir() / w.filename
        if not path.exists():
            report("WARN", f"weights {w.key}", f"{path} missing (python scripts/download_models.py --only yolo)")
        elif sha256(path) != w.sha256:
            report("FAIL", f"weights {w.key}", f"{path} does not match the pinned sha256")
        else:
            report("OK", f"weights {w.key}", w.filename)


def check_clis() -> None:
    try:
        import claude_agent_sdk
        pkg = Path(claude_agent_sdk.__file__).parent
        cli = next((p for p in pkg.rglob("claude") if p.is_file()), None)
        if cli:
            report("OK", "claude cli", f"bundled with claude-agent-sdk ({cli.relative_to(pkg)})")
        else:
            report("WARN", "claude cli", "no CLI bundled in claude-agent-sdk; install Claude Code")
    except Exception as e:  # noqa: BLE001
        report("FAIL", "claude cli", f"{type(e).__name__}: {e}")
    codex = shutil.which("codex") or str(Path(sys.prefix) / "bin" / "codex")
    if not Path(codex).exists():
        report("OK", "codex cli", "not installed (only the GPT-diagnosis ablation needs it: "
               "bash setup.sh --with-codex)")
        return
    out = subprocess.run([codex, "--version"], capture_output=True, text=True).stdout.strip()
    report("OK" if CODEX_VERSION in out else "WARN", "codex cli",
           f"{out} at {codex}" + ("" if CODEX_VERSION in out else f" (the paper used {CODEX_VERSION})"))


def get_json(url: str):
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.load(r)


def check_servers(llm_url: str, flux_url: str) -> None:
    want = HF_MODELS["qwen"].repo
    try:
        served = [m["id"] for m in get_json(f"{llm_url}/v1/models")["data"]]
        report("OK" if want in served else "FAIL", "qwen server", f"{llm_url} serves {served}")
    except Exception as e:  # noqa: BLE001
        report("FAIL", "qwen server", f"{llm_url}: {type(e).__name__}: {e}")
    try:
        h = get_json(f"{flux_url}/health")
        ok = h.get("status") == "ok"
        report("OK" if ok else "FAIL", "flux server",
               f"{flux_url}: {h.get('healthy_workers', '?')}/{h.get('total_workers', '?')} workers healthy")
    except Exception as e:  # noqa: BLE001
        report("FAIL", "flux server", f"{flux_url}: {type(e).__name__}: {e}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--servers", action="store_true", help="also check the two model servers")
    ap.add_argument("--llm-url", default="http://localhost:8000")
    ap.add_argument("--flux-url", default="http://localhost:8180")
    args = ap.parse_args()

    check_python()
    check_packages()
    check_imports()
    check_gpus()
    check_models()
    check_clis()
    if args.servers:
        check_servers(args.llm_url.rstrip("/"), args.flux_url.rstrip("/"))

    n = {s: sum(1 for r in results if r[0] == s) for s in ("OK", "WARN", "FAIL")}
    print(f"\n{n['OK']} OK, {n['WARN']} WARN, {n['FAIL']} FAIL")
    return 1 if n["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
