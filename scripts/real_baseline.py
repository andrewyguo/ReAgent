#!/usr/bin/env python3
"""Train and score the Real baseline: the task's student trained on the real images alone, with the
paper's 5-fold cross-validation of each budget's fold (reagent/training/real_baseline.py).

    python scripts/real_baseline.py --class chair --real-n 50
    python scripts/real_baseline.py --class fire_extinguisher --real-n 50,100,250,500 --devices 0,1,2,3
    python scripts/real_baseline.py --class pets10 --real-n 500 --folds 0,1 --out runs/real

Writes <out>/<class>/fold<NNNN>_cv<k>/ per split, and <out>/<class>/real_baseline.json and REAL.md:
held-out mean +- population std per budget (scripts/summarize.py reads real_baseline.json as the
reference the paper's relative numbers divide by). Re-running skips the splits already scored.
--devices runs up to that many splits at once, one GPU each (indices among the visible GPUs; `cpu`
trains on the CPU); the default is the first GPU, else the CPU. No model server is needed.
"""
from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path

from reagent import config as C


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--class", dest="cls", required=True,
                    help=f"one of: {', '.join(C.available('classes'))}")
    ap.add_argument("--real-n", required=True, help="budget(s): the fold size, or a comma-separated list")
    ap.add_argument("--folds", default="0,1,2,3,4", help="the cross-validation splits (default all five)")
    ap.add_argument("--devices", default=None,
                    help="comma-separated GPU indices, one split per GPU at a time, or cpu")
    ap.add_argument("--out", default="runs/real", help="output folder (default runs/real)")
    ap.add_argument("--data-root", default=None, help="default: $REAGENT_DATA or ./data")
    ap.add_argument("--set", dest="sets", action="append", default=[], metavar="KEY=VALUE",
                    help="config overrides, as for scripts/run.py (e.g. training.epochs_cap=100)")
    ap.add_argument("--epochs", type=int, default=None,
                    help="cap the epochs (a smoke test; the recipe is training.epochs_cap)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    from reagent.rundir import DEFAULT_DATA_ROOT
    from reagent.training import real_baseline as RB
    import os
    try:
        budgets = [int(x) for x in a.real_n.split(",") if x.strip()]
        folds = [int(x) for x in a.folds.split(",") if x.strip()]
        cfgs = {n: C.resolve(a.cls, n, sets=a.sets) for n in budgets}
    except (ValueError, C.ConfigError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    bad = [k for k in folds if not 0 <= k < RB.N_FOLDS]
    if bad:
        print(f"error: --folds {bad}: the splits are 0-{RB.N_FOLDS - 1}", file=sys.stderr)
        return 2
    data_root = Path(a.data_root or os.environ.get("REAGENT_DATA") or DEFAULT_DATA_ROOT)
    devices = [d.strip() for d in a.devices.split(",") if d.strip()] if a.devices else RB.default_devices()
    try:
        jobs = RB.plan(cfgs, folds, Path(a.out), data_root, a.epochs)
    except (FileNotFoundError, C.ConfigError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.default_int_handler)
    try:
        results = RB.run_all(jobs, devices, Path(a.out))
    except KeyboardInterrupt:
        print("interrupted; re-run the same command to resume", file=sys.stderr)
        return 130
    summary = RB.write_summary(Path(a.out) / a.cls, jobs[0]["cfg"], jobs[0]["recipe"])
    print((Path(a.out) / a.cls / "REAL.md").read_text(), end="")
    failed = [r for _j, r in results if r["status"] == "failed"]
    if failed:
        print(f"{len(failed)} split(s) failed; see their train.log / eval.log", file=sys.stderr)
        return 1
    return 0 if summary["budgets"] else 1


if __name__ == "__main__":
    sys.exit(main())
