"""Training one iteration's student, and evaluating it.

Every iteration re-initializes from S_0 (detection: the COCO-pretrained YOLO26n; segmentation: the
Cityscapes-pretrained YOLO26n-sem with its head rebuilt for one class) and trains on the accumulated
pool; the real val split drives early stopping and best-weights selection.

Epochs and patience: patience = clamp(anchor / n_train, floor, cap), never above the epoch cap,
which is only a backstop (`training.*`). At the paper's pool sizes the cap binds, so patience is
50. The batch is per GPU (`per_gpu_batch`, the BatchNorm batch); `devices: auto` is expanded by the
trainer process on the machine that trains. A multi-GPU run whose last batch would hold one image
per rank deadlocks DDP, so the last image or two are dropped from train.txt in that case.

The trainer runs as a subprocess under two watchdogs: a total timeout, and a stall timeout (no log
output for `training.stall_timeout_minutes`), which kills the whole process tree. A stalled multi-GPU
attempt is retried once on a single GPU with the same per-GPU recipe.
"""
from __future__ import annotations

import asyncio
import csv
import json
import os
import shutil
import signal
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PER_GPU_BATCH = 16
STALL_FRAC = 0.20
DEFAULT_STALL_MINUTES = 25
RC_TIMEOUT = 124
RC_STALL = 125
SPLIT_NAME = {"val": "val", "heldout_test": "heldout"}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def tc_stall_minutes(run) -> float:
    v = (run.cfg.get("training") or {}).get("stall_timeout_minutes", DEFAULT_STALL_MINUTES)
    return float(v) if v else 0.0


def epochs_and_patience(run, n_train: int) -> tuple[int, int]:
    tc = run.cfg["training"]
    epochs = max(1, int(tc["epochs_cap"]))
    patience = round(float(tc["patience_anchor_image_epochs"]) / max(1, n_train))
    patience = int(min(max(int(tc["patience_floor"]), patience), int(tc["patience_cap"]), epochs))
    return epochs, patience


def device_batch_args(run, force_device=None) -> tuple[list, bool]:
    """(trainer CLI args, is_multi_gpu) from `training.devices` and the batch."""
    tc = run.cfg.get("training", {})
    devices = force_device if force_device is not None else tc.get("devices", "auto")
    spec = (",".join(str(d) for d in devices) if isinstance(devices, (list, tuple))
            else str(devices).strip())
    args = ["--device", spec]
    if tc.get("per_gpu_batch") and tc.get("batch"):
        raise ValueError("[train] training: names both `per_gpu_batch` and `batch`; keep one")
    if tc.get("batch"):
        args += ["--batch", int(tc["batch"])]
    else:
        args += ["--per-gpu-batch", int(tc.get("per_gpu_batch") or DEFAULT_PER_GPU_BATCH)]
    multi = spec.lower() == "auto" or len([s for s in spec.split(",") if s.strip()]) > 1
    return args, multi


def resolved_world_size(run) -> int:
    devices = (run.cfg.get("training") or {}).get("devices", "auto")
    if isinstance(devices, (list, tuple)):
        return max(1, len(devices))
    if str(devices).strip().lower() != "auto":
        return max(1, len([d for d in str(devices).split(",") if d.strip()]))
    try:
        import torch
        return max(1, torch.cuda.device_count())
    except Exception:  # noqa: BLE001
        return 1


def avoid_singleton_last_batch(run, in_dir: Path) -> int:
    """n_train, after dropping up to `world_size` images from train.txt if multi-GPU training would
    otherwise end each epoch on a batch of one image per rank (which deadlocks DDP)."""
    train_txt = in_dir / "train.txt"
    lines = [ln for ln in train_txt.read_text().splitlines() if ln.strip()]
    n = len(lines)
    world = resolved_world_size(run)
    if world < 2 or n == 0:
        return n
    tc = run.cfg.get("training") or {}
    per_gpu = (int(tc["batch"]) // world if tc.get("batch")
               else int(tc.get("per_gpu_batch") or DEFAULT_PER_GPU_BATCH))
    if per_gpu < 2:
        return n
    for k in range(0, world + 1):
        if (-(-(n - k) // world)) % per_gpu != 1:
            if k:
                train_txt.write_text("\n".join(lines[:n - k]) + "\n")
                print(f"[training] dropped {k} image(s) from train.txt: {n} images over {world} "
                      f"ranks at {per_gpu}/rank would end each epoch on a batch of one.", flush=True)
            return n - k
    return n


def _health(ep_run: int | None, best_ep: int | None) -> dict:
    frac = round(best_ep / ep_run, 3) if (ep_run and best_ep) else None
    return {"best_epoch": best_ep, "best_epoch_frac": frac,
            "stalled": (frac < STALL_FRAC) if frac is not None else None}


def epoch_stats(run, it: int) -> tuple[int | None, int | None]:
    """(epochs run, best epoch 1-indexed) from the trainer's results.csv, on the task's column
    (detection and segmentation: mAP50-95; classification: top-1 accuracy)."""
    try:
        with open(run.train_out_dir(it) / "results.csv") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return None, None
        col = next((c for c in rows[0] if run.task.results_column in c), None)
        if col is None:
            return len(rows), None
        aps = [float(r[col]) for r in rows]
        return len(rows), max(range(len(aps)), key=lambda j: aps[j]) + 1
    except Exception:  # noqa: BLE001
        return None, None


def _training_finished(run, it: int, out_dir: Path) -> bool:
    """Did the trainer reach an end (train_done.json, or results.csv at the epoch cap or past an
    early stop), as opposed to leaving the best.pt of a killed run?"""
    if (out_dir / "train_done.json").exists():
        return True
    args = run.read_yaml(out_dir / "args.yaml") or {}
    ep_run, _ = epoch_stats(run, it)
    ep_req = args.get("epochs")
    if not ep_run or not ep_req:
        return False
    patience = args.get("patience") or 0
    finished = ep_run >= int(ep_req) or (patience and ep_run > int(patience))
    if not finished:
        print(f"[training] iter {it}: weights from an UNFINISHED run ({ep_run} of {ep_req} "
              f"epochs) — retraining.", flush=True)
    return bool(finished)


# ---------------------------------------------------------------- the subprocess runner
def descendant_pids(root: int) -> list[int]:
    """Every PID beneath `root` (collected before killing it: torch's ranks leave the group)."""
    out, frontier = [], [int(root)]
    while frontier:
        parent = frontier.pop()
        try:
            kids = [int(x) for x in subprocess.run(
                ["pgrep", "-P", str(parent)], capture_output=True, text=True, timeout=10).stdout.split()]
        except Exception:  # noqa: BLE001
            kids = []
        out.extend(kids)
        frontier.extend(kids)
    return out


async def sh(cmd, cwd, log: Path, timeout=None, stall_timeout=None, env=None) -> tuple[int, str]:
    """Run a subprocess, appending its output to `log`, under a total timeout and a stall timeout
    (no log growth). Either kills the whole process tree, and so does leaving early (Ctrl-C,
    SIGTERM): the child runs in its own session, so nothing else would stop it, and an orphaned
    trainer would keep writing into the run a resumed run is using. Returns (returncode, log tail)."""
    cmd = [str(c) for c in cmd]
    logfile = Path(log)
    logfile.parent.mkdir(parents=True, exist_ok=True)
    child_env = {**os.environ, **{k: str(v) for k, v in env.items()}} if env else None
    with open(logfile, "a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        proc = await asyncio.create_subprocess_exec(
            *cmd, cwd=str(cwd), stdout=f, stderr=asyncio.subprocess.STDOUT,
            start_new_session=True, env=child_env)

        def kill_group() -> None:
            victims = descendant_pids(proc.pid)
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass
            for pid in victims:
                try:
                    os.kill(pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass

        reason, waiter = None, asyncio.ensure_future(proc.wait())
        loop = asyncio.get_event_loop()
        started = last_growth = loop.time()
        last_size = logfile.stat().st_size if logfile.exists() else 0
        poll = max(5.0, min(30.0, (stall_timeout or 60) / 4))
        try:
            while True:
                done, _ = await asyncio.wait({waiter}, timeout=poll)
                if waiter in done:
                    break
                now = loop.time()
                size = logfile.stat().st_size if logfile.exists() else last_size
                if size != last_size:
                    last_size, last_growth = size, now
                if stall_timeout and (now - last_growth) >= stall_timeout:
                    reason = ("STALL", int(now - last_growth), stall_timeout)
                    break
                if timeout and (now - started) >= timeout:
                    reason = ("TIMEOUT", int(now - started), timeout)
                    break
        finally:
            if proc.returncode is None and not reason:     # leaving early: take the child with us
                kill_group()
        if reason:
            kind, elapsed, limit = reason
            kill_group()
            await waiter
            f.write(f"\n[sh] {kind} after {elapsed}s (limit {limit}s) -> killed the process tree\n")
            f.flush()
            print(f"[sh] {kind}: {' '.join(cmd[:3])}... killed after {elapsed}s; see {logfile}",
                  flush=True)
            tail = subprocess.run(["tail", "-n", "12", str(logfile)],
                                  capture_output=True, text=True).stdout
            return (RC_STALL if kind == "STALL" else RC_TIMEOUT), tail
    tail = subprocess.run(["tail", "-n", "12", str(logfile)], capture_output=True, text=True).stdout
    return proc.returncode, tail


def trainer_command(run, it: int, epochs: int, patience: int, dev_args: list) -> list:
    """The trainer subprocess's command line."""
    from ..models import yolo_dir
    t = run.cfg["train"]
    return [sys.executable, "-m", "reagent.training.yolo_train",
            "--data", run.task.trainer_data(run, it),
            "--weights", yolo_dir() / t["weights"],
            "--project", run.stage_dir(it, "training_stage"), "--name", "outputs",
            "--epochs", epochs, "--patience", patience if t.get("early_stopping", True) else 0,
            "--imgsz", t["imgsz"], "--seed", t["seed"],
            "--deterministic", str(bool(t.get("deterministic", True))).lower(),
            *dev_args, *run.task.trainer_args(run, it)]


async def train(run, it: int, epochs_cap: int | None = None) -> dict:
    """Train (or resume past) iteration `it`'s student. Returns the training summary."""
    out_dir = run.train_out_dir(it)
    in_dir = run.train_in_dir(it)
    best = run.weights_path(it)
    if best.exists() and _training_finished(run, it, out_dir):
        args = run.read_yaml(out_dir / "args.yaml") or {}
        ep_run, best_ep = epoch_stats(run, it)
        ep_req = args.get("epochs")
        done = run.read_json(out_dir / "train_done.json") or {}
        return {"weights_path": str(best), "epochs_run": ep_run, "epochs_requested": ep_req,
                "patience": args.get("patience"),
                "stopped_early": (ep_run < ep_req) if (ep_run and ep_req) else None,
                **_health(ep_run, best_ep), "n_train": None, "skipped": True,
                "init_from": done.get("init_from", "config-default (not recorded)")}
    if out_dir.exists() and any(out_dir.iterdir()):
        # An earlier invocation was killed mid-training. Its results.csv rows and its best.pt (from
        # an unfinished run) must not mix with this run's: under DDP ultralytics wipes the folder
        # itself, on one device it would append to them. Kept aside, like a killed attempt below.
        stale = out_dir.parent / "outputs.interrupted"
        shutil.rmtree(stale, ignore_errors=True)
        out_dir.rename(stale)
        out_dir.mkdir(parents=True)
        print(f"[training] iter {it}: an interrupted attempt's outputs moved to {stale.name}/",
              flush=True)
    n_train = (avoid_singleton_last_batch(run, in_dir) if (in_dir / "train.txt").exists()
               else run.task.count_train(in_dir))
    epochs, patience = epochs_and_patience(run, n_train)
    clamped = bool(epochs_cap) and epochs_cap < epochs
    if epochs_cap:
        epochs = max(1, min(epochs, epochs_cap))
        patience = min(patience, epochs)
    env = {"OMP_NUM_THREADS": "1", "OPENCV_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "YOLO_CONFIG_DIR": str(run.scratch_dir() / ".ultralytics")}
    live_log = out_dir.parent / "train.log"
    stall_s = float(tc_stall_minutes(run)) * 60
    init_from = "config-default"
    ladder = [(device_batch_args(run), "config")]
    if device_batch_args(run)[1] and bool(run.cfg.get("training", {}).get("single_gpu_fallback", True)):
        ladder.append(((device_batch_args(run, force_device="0")[0], False), "single-GPU fallback"))
    rc, tail, used = None, "", None
    for attempt, ((dev_args, _multi), how) in enumerate(ladder, start=1):
        if attempt > 1 and out_dir.exists():
            dead = out_dir.parent / f"outputs.attempt{attempt - 1}_killed"
            shutil.rmtree(dead, ignore_errors=True)
            out_dir.rename(dead)
        cmd = trainer_command(run, it, epochs, patience, dev_args)
        print(f"[training] iter {it}: attempt {attempt}/{len(ladder)} ({how}) "
              f"{' '.join(str(a) for a in dev_args)}", flush=True)
        rc, tail = await sh(cmd, cwd=run.out, log=live_log, timeout=86400,
                            stall_timeout=stall_s, env=env)
        used = how
        if rc == 0 and best.exists():
            break
        if rc == RC_STALL and attempt < len(ladder):
            print(f"[training] iter {it}: attempt {attempt} STALLED; retrying on a single GPU",
                  flush=True)
            continue
        break
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        if live_log.exists():
            with open(out_dir / "train.log", "a") as dst, open(live_log) as src:
                shutil.copyfileobj(src, dst)
            live_log.unlink()
    except Exception as e:  # noqa: BLE001 - log plumbing must not mask a result
        print(f"[training] WARNING could not move {live_log} into outputs/: {e}", flush=True)
    if rc != 0 or not best.exists():
        raise RuntimeError(f"[training] iter {it}: the trainer failed (rc={rc}); tail:\n{tail}")
    (out_dir / "train_done.json").write_text(json.dumps(
        {"finished_at": _now(), "attempt": used, "n_train": n_train,
         "epochs_requested": epochs, "patience": patience, "init_from": init_from}, indent=2))
    ep_run, best_ep = epoch_stats(run, it)
    ep_run = ep_run or epochs
    return {"weights_path": str(best), "epochs_run": ep_run, "epochs_requested": epochs,
            "patience": patience, "n_train": n_train,
            "stopped_early": None if clamped else ep_run < epochs,
            **_health(ep_run, best_ep), "device_attempt": used, "init_from": init_from}


async def evaluate(run, it: int, weights: str, split: str) -> dict:
    """The task's metric of `weights` on the real val split or the held-out set (a subprocess,
    like the trainer): COCO AP for detection, pooled foreground IoU for segmentation. Writes
    validate.json / heldout.json beside the weights. The summary's `AP` is the metric either way
    (the key the loop's verdict reads)."""
    out_dir = run.train_out_dir(it)
    out = out_dir / ("validate.json" if split == "val" else "heldout.json")
    if not out.exists():
        rc, tail = await sh([sys.executable, "-m", "reagent.training.evaluate",
                             "--run-config", run.out / "config.yaml",
                             "--data-root", run.data_root, "--split", split,
                             "--weights", weights, "--out", out],
                            cwd=run.out, log=out_dir / "train.log")
        if rc != 0:
            raise RuntimeError(f"[training] evaluation on {split} failed rc={rc}; tail:\n{tail}")
    return run.task.eval_summary(split, run.read_json(out) or {})
