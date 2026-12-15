"""The Real baseline: the task's student trained on the real images R alone, with the paper's 5-fold
cross-validation (scripts/real_baseline.py).

For a budget N and split k (`splits/cv_<NNNN>_cv<k>.json`, shipped with the data):
  train   detection, segmentation: 4/5 of the fold's N positives, no negatives;
          classification: 4/5 of the fold's N images, stratified by class
  val     the remaining 1/5 (detection, segmentation: of the positives and of the 3N negatives); it
          drives early stopping and picks best.pt, as R does in the loop
Every image of the fold is in val exactly once over the five splits.

The student and its recipe are the loop's: the task's `train:` block (S_0, image size, seed 42,
deterministic; segmentation's head cut to the class with `train.head_init_seed`), at most
`training.epochs_cap` (300) epochs with patience `training.patience_cap` (50), batch
`training.per_gpu_batch` (16) on one GPU. The paper's Real baseline used this recipe at fold 50;
some of its other budgets departed from it (other models, patience or warm starts). The held-out set is scored by
the loop's scorer (training/evaluate.py: COCO AP, pooled foreground IoU, balanced accuracy); val is
the trainer's own best on the split's val images (results.csv).

Per class, under the output folder:
  <class>/fold<NNNN>_cv<k>/config.yaml      the resolved config (a rerun with other settings is refused)
  <class>/fold<NNNN>_cv<k>/inputs/          train.txt, realval.txt, data.yaml (detection,
                                            segmentation) or imagefolder/{train,val}/<Class>/ (links)
  <class>/fold<NNNN>_cv<k>/train/           the trainer's output (weights/best.pt, results.csv, args.yaml)
  <class>/fold<NNNN>_cv<k>/val.json         the in-training best
  <class>/fold<NNNN>_cv<k>/heldout.json     the scorer's output
  <class>/real_baseline.json                every budget: per-fold val and held-out, mean, population std
  <class>/REAL.md                           the same as a table
A fold whose heldout.json exists is skipped; a fold trained but not scored is only scored.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from .. import config as C

N_FOLDS = 5
# The trainer's results.csv column its val number is read from (the max over epochs).
VAL_COLUMN = {"detection": "metrics/mAP50-95(B)", "segmentation": "metrics/mIoU",
              "classification": "metrics/accuracy_top1"}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fold_dir(out: Path, cls: str, n: int, k: int) -> Path:
    return Path(out) / cls / f"fold{n:04d}_cv{k}"


def cv_path(class_dir: Path, n: int, k: int) -> Path:
    return Path(class_dir) / "splits" / f"cv_{n:04d}_cv{k}.json"


def recipe(cfg: dict, epochs: int | None = None) -> dict:
    """The training recipe of every fold (recorded in each fold's config.yaml and in
    real_baseline.json)."""
    tc, t, task = cfg["training"], cfg["train"], cfg["class"]["task"]
    ep = int(epochs if epochs is not None else tc["epochs_cap"])
    patience = int(tc["patience_cap"]) if t.get("early_stopping", True) else 0
    r = {"student": t["model"], "weights": t["weights"], "imgsz": int(t["imgsz"]),
         "seed": int(t["seed"]), "deterministic": bool(t.get("deterministic", True)),
         "epochs": ep, "patience": patience, "batch": int(tc.get("per_gpu_batch") or 16),
         "gpus_per_fold": 1, "n_folds": N_FOLDS, "val": f"in-training best of {VAL_COLUMN[task]}",
         "heldout": f"reagent.training.evaluate ({cfg['eval']['metric']})"}
    if task == "segmentation":
        r["head_init_seed"] = t.get("head_init_seed")
    return r


def cv_lists(cfg: dict, class_dir: Path, n: int, k: int) -> tuple[list[str], list[str]]:
    """(train, val) image file names (in images/val/) of split k of budget n, in the split file's
    order."""
    p = cv_path(class_dir, n, k)
    if not p.exists():
        raise FileNotFoundError(f"no cross-validation split {p} (set up the data: data/setup_*.py, "
                                f"or data/new_class/build.py)")
    split = json.loads(p.read_text())
    task = cfg["class"]["task"]
    if task == "detection":
        gt = json.loads((Path(class_dir) / "splits" / f"fold_{n:04d}_gt.json").read_text())
        names = {im["id"]: Path(im["file_name"]).name for im in gt["images"]}
        conv = names.__getitem__
    elif task == "segmentation":
        def conv(item):
            return f"{item['id']}.jpg"
    else:
        def conv(item):
            return str(item)
    return [conv(x) for x in split["train"]], [conv(x) for x in split["val"]]


def write_inputs(cfg: dict, class_dir: Path, fdir: Path, n: int, k: int) -> dict:
    """The trainer's inputs for split k of budget n under fdir/inputs/. Returns what --data names
    and the counts."""
    from ..tasks import get_task
    from ..tasks.classification.imagefolder import class_dir_name
    train, val = cv_lists(cfg, class_dir, n, k)
    in_dir = fdir / "inputs"
    if in_dir.exists():
        shutil.rmtree(in_dir)
    in_dir.mkdir(parents=True)
    img_dir = Path(os.path.abspath(class_dir)) / "images" / "val"
    task = cfg["class"]["task"]
    if task == "classification":
        classes = json.loads((Path(class_dir) / "classes.json").read_text())
        labels = json.loads((Path(class_dir) / "splits" / f"fold_{n:04d}.json").read_text())
        root = in_dir / "imagefolder"
        for split, names in (("train", train), ("val", val)):
            for c in classes:                      # every class directory, so the model has them all
                (root / split / class_dir_name(c)).mkdir(parents=True, exist_ok=True)
            for name in names:
                dst = root / split / class_dir_name(classes[int(labels[name])]) / name
                dst.symlink_to(os.path.relpath(img_dir / name, dst.parent))
        data = root
    else:
        (in_dir / "train.txt").write_text("".join(f"{img_dir / x}\n" for x in train))
        (in_dir / "realval.txt").write_text("".join(f"{img_dir / x}\n" for x in val))
        adapter = get_task(task)
        (in_dir / "data.yaml").write_text(adapter.data_yaml(SimpleNamespace(cls=cfg["class"]["name"]),
                                                            in_dir))
        data = in_dir / "data.yaml"
    return {"data": data, "n_train": len(train), "n_val": len(val)}


def trainer_command(cfg: dict, fdir: Path, data: Path, rec: dict) -> list:
    """reagent.training.yolo_train on one GPU (CUDA_VISIBLE_DEVICES picks it; device 0 within)."""
    from ..models import yolo_dir
    t = cfg["train"]
    cmd = [sys.executable, "-m", "reagent.training.yolo_train", "--data", data,
           "--weights", yolo_dir() / t["weights"], "--project", fdir, "--name", "train",
           "--epochs", rec["epochs"], "--patience", rec["patience"], "--imgsz", rec["imgsz"],
           "--seed", rec["seed"], "--deterministic", str(rec["deterministic"]).lower(),
           "--device", "0", "--batch", rec["batch"]]
    if cfg["class"]["task"] == "segmentation":
        seed = rec.get("head_init_seed")
        cls = cfg["class"]["name"]
        cmd += ["--single-head", cls, "--head-seed", "none" if seed is None else int(seed),
                "--head-out", fdir / f"m0_{cls}_init.pt"]
    return [str(x) for x in cmd]


def score_command(fdir: Path, weights: Path, data_root: Path, out: Path,
                  split: str = "heldout_test") -> list:
    """The loop's scorer, on the fold's config."""
    return [sys.executable, "-m", "reagent.training.evaluate", "--run-config", str(fdir / "config.yaml"),
            "--split", split, "--weights", str(weights), "--out", str(out),
            "--data-root", str(data_root)]


def read_val(results_csv: Path, task: str) -> dict:
    """The trainer's best val number (max of the task's column), its epoch and the epochs run."""
    with open(results_csv) as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    col = VAL_COLUMN[task]
    vals = [(float(r[col]), int(float(r["epoch"]))) for r in rows if r.get(col) not in (None, "")]
    if not vals:
        raise ValueError(f"{results_csv}: no {col} column values")
    best, epoch = max(vals, key=lambda x: (x[0], -x[1]))
    return {"metric": col, "val": best, "best_epoch": epoch, "epochs_run": len(rows)}


def heldout_value(task: str, result: dict) -> float:
    from ..tasks import get_task
    adapter = get_task(task)
    return adapter.eval_summary("heldout_test", result)[adapter.text.SUMMARY_KEY]


# ------------------------------------------------------------------ one fold
class _Procs:
    """The running subprocesses (each in its own session), killed together on Ctrl-C/SIGTERM."""
    def __init__(self):
        self.lock, self.procs = threading.Lock(), set()

    def run(self, cmd: list, log: Path, env: dict) -> int:
        with open(log, "a") as f:
            f.write(f"\n# {_now()} {' '.join(cmd)}\n")
            f.flush()
            p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env,
                                 start_new_session=True)
            with self.lock:
                self.procs.add(p)
            try:
                return p.wait()
            finally:
                with self.lock:
                    self.procs.discard(p)

    def kill_all(self):
        with self.lock:
            for p in self.procs:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def run_fold(job: dict, device: str, procs: _Procs) -> dict:
    """Train (unless done) and score one split. Returns {"status", ...}."""
    cfg, fdir, data_root = job["cfg"], job["dir"], job["data_root"]
    task = cfg["class"]["task"]
    held, valf = fdir / "heldout.json", fdir / "val.json"
    if held.exists() and valf.exists():
        return {"status": "skipped"}
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": physical_gpu(device)}
    best = fdir / "train" / "weights" / "best.pt"
    done = fdir / "train_done.json"
    t0 = time.monotonic()
    if not (done.exists() and best.exists()):
        if (fdir / "train").exists():          # an interrupted attempt: start the split over
            shutil.rmtree(fdir / "train")
        done.unlink(missing_ok=True)
        inputs = write_inputs(cfg, job["class_dir"], fdir, job["n"], job["k"])
        cmd = trainer_command(cfg, fdir, inputs["data"], job["recipe"])
        rc = procs.run(cmd, fdir / "train.log", env)
        if rc != 0 or not best.exists():
            return {"status": "failed", "stage": "train", "rc": rc, "log": str(fdir / "train.log")}
        done.write_text(json.dumps({"finished_at": _now(), "device": device,
                                    "n_train": inputs["n_train"], "n_val": inputs["n_val"],
                                    "seconds": round(time.monotonic() - t0, 1)}, indent=2))
    valf.write_text(json.dumps(read_val(fdir / "train" / "results.csv", task), indent=2))
    rc = procs.run(score_command(fdir, best, data_root, held), fdir / "eval.log", env)
    if rc != 0 or not held.exists():
        held.unlink(missing_ok=True)
        return {"status": "failed", "stage": "heldout", "rc": rc, "log": str(fdir / "eval.log")}
    return {"status": "done", "seconds": round(time.monotonic() - t0, 1)}


# ------------------------------------------------------------------ the summary
def collect(cls_dir: Path, task: str) -> dict:
    """{budget: {"folds": {k: {"val", "heldout"}}, ...}} from every scored split under cls_dir."""
    budgets: dict = {}
    for d in sorted(Path(cls_dir).glob("fold*_cv*")):
        held, valf = d / "heldout.json", d / "val.json"
        if not (held.exists() and valf.exists()):
            continue
        n, k = d.name[len("fold"):].split("_cv")
        rec = {"val": json.loads(valf.read_text())["val"],
               "heldout": heldout_value(task, json.loads(held.read_text()))}
        budgets.setdefault(int(n), {})[int(k)] = rec
    out = {}
    for n in sorted(budgets):
        folds = budgets[n]
        hs = [folds[k]["heldout"] for k in sorted(folds)]
        vs = [folds[k]["val"] for k in sorted(folds)]
        out[str(n)] = {"folds": {str(k): folds[k] for k in sorted(folds)}, "n_folds": len(folds),
                       "heldout_mean": round(statistics.fmean(hs), 6),
                       "heldout_std": round(statistics.pstdev(hs), 6),
                       "val_mean": round(statistics.fmean(vs), 6)}
    return out


def write_summary(cls_dir: Path, cfg: dict, rec: dict) -> dict:
    from ..tasks import get_task
    task = cfg["class"]["task"]
    summary = {"class": cfg["class"]["name"], "task": task,
               "metric": get_task(task).text.SUMMARY_KEY, "metric_name": cfg["eval"]["metric"],
               "recipe": rec, "written_at": _now(), "budgets": collect(cls_dir, task)}
    cls_dir.mkdir(parents=True, exist_ok=True)
    tmp = cls_dir / "real_baseline.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.replace(cls_dir / "real_baseline.json")
    (cls_dir / "REAL.md").write_text(real_md(summary))
    return summary


def real_md(s: dict) -> str:
    r = s["recipe"]
    lines = [f"# Real baseline: {s['class']} ({s['task']})", "",
             f"{r['student']} trained on the real images alone, {r['n_folds']}-fold cross-validation "
             f"(scripts/real_baseline.py): at most {r['epochs']} epochs, patience {r['patience']}, "
             f"batch {r['batch']} on one GPU. Held-out {s['metric_name']}: mean ± population std "
             f"over the folds; val: the {r['val']}.", "",
             "| budget | folds | held-out | val |", "|---|---|---|---|"]
    for n, b in s["budgets"].items():
        lines.append(f"| {n} | {b['n_folds']}/{r['n_folds']} | {b['heldout_mean']:.4f} ± "
                     f"{b['heldout_std']:.4f} | {b['val_mean']:.4f} |")
    lines += ["", "## Per fold", "", "| budget | fold | held-out | val |", "|---|---|---|---|"]
    for n, b in s["budgets"].items():
        for k, f in b["folds"].items():
            lines.append(f"| {n} | {k} | {f['heldout']:.4f} | {f['val']:.4f} |")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ the driver
def plan(cfgs: dict, folds: list[int], out: Path, data_root: Path, epochs: int | None) -> list[dict]:
    """One job per (budget, split): each fold's config.yaml written, or checked against the one
    there (C.save_resolved refuses a fold folder made with other settings)."""
    # absolute: ultralytics reads relative paths in data.yaml against the yaml's own folder
    out, data_root = Path(os.path.abspath(out)), Path(os.path.abspath(data_root))
    jobs = []
    for n, cfg in sorted(cfgs.items()):
        cfg = dict(cfg)
        rec = recipe(cfg, epochs)
        cfg["real_baseline"] = rec
        class_dir = data_root / cfg["data"]["dir"]
        for k in folds:
            if not cv_path(class_dir, n, k).exists():
                raise FileNotFoundError(f"no cross-validation split {cv_path(class_dir, n, k)} "
                                        f"(set up the data: data/setup_*.py, or data/new_class/build.py)")
            fdir = fold_dir(out, cfg["class"]["name"], n, k)
            C.save_resolved(cfg, fdir)
            jobs.append({"cfg": cfg, "n": n, "k": k, "dir": fdir, "class_dir": class_dir,
                         "data_root": data_root, "recipe": rec})
    return jobs


def run_all(jobs: list[dict], devices: list[str], out: Path) -> list[dict]:
    """Every job, at most one per device at a time. Returns [(job, result)]."""
    if not jobs:
        return []
    cls_dir = Path(out) / jobs[0]["cfg"]["class"]["name"]
    procs, lock, queue, results = _Procs(), threading.Lock(), list(jobs), []

    def worker(device: str):
        while True:
            with lock:
                if not queue:
                    return
                job = queue.pop(0)
            tag = f"{job['cfg']['class']['name']} fold {job['n']} split {job['k']}"
            print(f"[real] {tag}: start on {'CPU' if device == 'cpu' else 'GPU ' + device}", flush=True)
            try:
                r = run_fold(job, device, procs)
            except Exception as e:             # one split's failure does not stop the others
                r = {"status": "failed", "stage": "setup", "error": repr(e)}
            with lock:
                results.append((job, r))
                write_summary(cls_dir, job["cfg"], job["recipe"])
            print(f"[real] {tag}: {r['status']}" + (f" ({r})" if r["status"] == "failed" else ""),
                  flush=True)

    threads = [threading.Thread(target=worker, args=(d,), daemon=True) for d in devices]
    for t in threads:
        t.start()
    try:
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(timeout=1.0)
    except KeyboardInterrupt:
        with lock:
            queue.clear()
        procs.kill_all()
        raise
    return results


def physical_gpu(device: str) -> str:
    """CUDA_VISIBLE_DEVICES for a job on `device` (an index among the GPUs this process sees, or
    "cpu": none)."""
    if device == "cpu":
        return ""
    outer = os.environ.get("CUDA_VISIBLE_DEVICES")
    if outer:
        ids = [x.strip() for x in outer.split(",") if x.strip()]
        if int(device) >= len(ids):
            raise ValueError(f"GPU {device}: only {len(ids)} visible (CUDA_VISIBLE_DEVICES={outer})")
        return ids[int(device)]
    return str(int(device))


def default_devices() -> list[str]:
    """The first visible GPU, else the CPU."""
    try:
        import torch
        return ["0"] if torch.cuda.device_count() > 0 else ["cpu"]
    except Exception:
        return ["cpu"]
