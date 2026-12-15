#!/usr/bin/env python3
"""Build the analysis of the real set R for one class and budget, which every run reads before
iteration 1 (and never builds itself):

    python scripts/analyze.py --class fire_extinguisher --real-n 50
    python scripts/analyze.py --class chair --real-n 50,100,250,500 --what rho,style
    python scripts/analyze.py --class pets10 --real-n 100 --what probe --force

Into <data root>/<dataset>/<class>/analysis/fold_<NNNN>/:
  rho        val_reference.json        rho_R, through the runs' own instrument (Qwen server)
  style      style_reference/val_<styles.reference_model>.yaml   the capture style (Qwen server)
  blockiness blockiness/val.json       JPEG blockiness of every val image (no model)
  probe      teacher_probe.pt          classification only: the teacher's linear probe (DINOv3-B;
                                       a GPU if there is one)

--what defaults to all of them (probe for classification only). A file that exists is left alone
unless --force is given. The Qwen server must be up for rho (detection, segmentation) and style
(servers/launch.sh); the config is resolved as scripts/run.py resolves it, so --set and --ablate
reach the same keys (e.g. --set servers.llm_url=http://host:8000).
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

from reagent import config as C

PARTS = ("rho", "style", "blockiness", "probe")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--class", dest="cls", required=True,
                    help=f"one of: {', '.join(C.available('classes'))}")
    ap.add_argument("--real-n", required=True,
                    help="real-data budget(s): the fold size, or a comma-separated list")
    ap.add_argument("--task", default=None, help="checked against the class (optional)")
    ap.add_argument("--what", default=",".join(PARTS),
                    help=f"comma-separated subset of {','.join(PARTS)} (default: all that apply)")
    ap.add_argument("--force", action="store_true", help="rebuild files that exist")
    ap.add_argument("--ablate", default="", help="overlays, as for scripts/run.py")
    ap.add_argument("--set", dest="sets", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--data-root", default=None, help="default: $REAGENT_DATA or ./data")
    ap.add_argument("--device", default=None, help="the probe's torch device (default: cuda if any)")
    return ap.parse_args(argv)


def analyze_fold(a, real_n: int, what: list[str]) -> int:
    from reagent.rundir import Run
    cfg = C.resolve(a.cls, real_n, task=a.task, seed=0,
                    ablations=[x for x in a.ablate.split(",") if x], sets=a.sets)
    # The Run object only locates the data and configures the instrument; nothing is written
    # outside the analysis directory.
    run = Run(cfg, Path(tempfile.gettempdir()) / "reagent-analyze",
              Path(a.data_root) if a.data_root else None)
    task = cfg["class"]["task"]
    if not run.val_selection_path().exists():
        print(f"[analyze] no split {run.val_selection_path()}: set up the data first "
              f"(data/setup_*.py, or data/new_class/)", file=sys.stderr)
        return 1
    print(f"[analyze] {a.cls} ({task}), fold {real_n}: {run.analysis_dir()}", flush=True)
    for part in what:
        if part == "probe" and task != "classification":
            continue
        path = {"rho": run.val_reference_path(), "style": run.style_reference_path(),
                "blockiness": run.blockiness_val_path(),
                "probe": run.analysis_dir() / "teacher_probe.pt"}[part]
        if path.exists() and not a.force:
            print(f"[analyze] {part}: {path} exists; left alone (--force rebuilds it)", flush=True)
            continue
        t0 = time.monotonic()
        if part == "rho":
            from reagent.analysis import rho
            from reagent.properties.vlm import NoInstrument, make_vlm_engine
            engine = make_vlm_engine(cfg, usage_tag="analyze") if run.task.vlm_framing else NoInstrument()
            rho.write(rho.build_val_reference(run, engine), path)
        elif part == "style":
            from reagent.analysis import style
            style.write(style.build_style_reference(run), path)
        elif part == "blockiness":
            from reagent.generation.augment import val_blockiness
            if path.exists():
                path.unlink()
            val_blockiness(run)
        else:
            from reagent.analysis import probe
            p = probe.train_probe(run, a.device)
            probe.write(p, path)
            print(f"[analyze] probe: held-out accuracy {p['heldout_acc']:.4f}, val accuracy "
                  f"{p['train_agreement']:.4f}", flush=True)
        print(f"[analyze] {part}: wrote {path} ({time.monotonic() - t0:.0f}s)", flush=True)
    return 0


def main(argv=None) -> int:
    a = parse_args(argv)
    what = [w.strip() for w in a.what.split(",") if w.strip()]
    bad = [w for w in what if w not in PARTS]
    if bad:
        print(f"--what: unknown part(s) {bad} (choose from {', '.join(PARTS)})", file=sys.stderr)
        return 2
    try:
        budgets = [int(x) for x in str(a.real_n).split(",") if x.strip()]
    except ValueError:
        print(f"--real-n: {a.real_n!r} is not a number or a comma-separated list", file=sys.stderr)
        return 2
    rc = 0
    for n in budgets:
        try:
            rc = max(rc, analyze_fold(a, n, what))
        except C.ConfigError as e:
            print(f"config error: {e}", file=sys.stderr)
            return 2
    return rc


if __name__ == "__main__":
    sys.exit(main())
