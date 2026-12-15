#!/usr/bin/env python3
"""Run ReAgent on one class: resolve the config, open the run directory, run the loop.

    python scripts/run.py --class fire_extinguisher --real-n 50 --seed 0 --out runs/fe50_s0
    python scripts/run.py --class helicopter --real-n 50 --ablate no_df,no_if --out runs/heli_32
    python scripts/run.py --class saxophone --real-n 100 --set prompts.temperature=1.0 --print-config

--ablate takes overlays from configs/ablations/ (comma-separated, applied in order); --set takes
key.path=value (repeatable, YAML values). --print-config prints the resolved config and exits;
--dry-run also creates the run directory and writes its config.yaml.

Re-running the same command resumes the run where it stopped (the run directory's config.yaml must
describe the same experiment; only the server addresses may change). The Qwen and FLUX servers
must be up (servers/launch.sh), and rho_R built for the class and budget (scripts/analyze.py).

Continuing a run with other settings (--extend). A finished run, or one stopped between
iterations, continues from its next iteration with the settings the command describes: the run's
command with the new values added. For example a larger budget and, as the paper's extended runs
had, a seed key of their own:

    python scripts/run.py --class chair --real-n 500 --seed 1 --out runs/chair500_s1     # 10 x 250
    python scripts/run.py --class chair --real-n 500 --seed 1 --out runs/chair500_s1 --extend \\
        --set budget.images_per_iter=500 --set budget.target_images=5000 \\
        --seed-key main_extended/chair/fold0500_r1                                       # 11-15

The difference from the run's current settings is the extension. It is recorded in the run's
config_history.yaml (from which iteration; each setting before and after), config.yaml becomes the
new settings, and each iteration's summary.yaml records the settings it ran under. The iterations
already run are left as they are. Refused if an iteration is half done (finish it first by
re-running without --extend), if nothing changes, or if the run's identity (class, budget, seed)
would. A later extension's command carries every earlier extension's values too (the last
extension's command plus the new values). After an extension, re-running the command that started
the run, or any extension's command without --extend, resumes it with its extended settings.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from reagent import config as C


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--class", dest="cls", required=True,
                    help=f"one of: {', '.join(C.available('classes'))}")
    ap.add_argument("--real-n", type=int, required=True,
                    help="real-data budget: the number of positives in the real set R (fold size)")
    ap.add_argument("--task", default=None, help="checked against the class (optional)")
    ap.add_argument("--seed", type=int, default=0, help="replicate index (default 0)")
    ap.add_argument("--ablate", default="",
                    help=f"comma-separated overlays: {', '.join(C.available('ablations'))}")
    ap.add_argument("--set", dest="sets", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--seed-key", default=None,
                    help="string every random draw is keyed on (default <class>/fold<NNNN>_r<seed>)")
    ap.add_argument("--out", default=None, help="the run directory (runs/<name>)")
    ap.add_argument("--data-root", default=None, help="default: $REAGENT_DATA or ./data")
    ap.add_argument("--extend", action="store_true",
                    help="continue the run in --out from its next iteration with the settings this "
                         "command describes (recorded in its config_history.yaml)")
    ap.add_argument("--print-config", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        cfg = C.resolve(a.cls, a.real_n, task=a.task, seed=a.seed,
                        ablations=[x for x in a.ablate.split(",") if x], sets=a.sets,
                        seed_key=a.seed_key)
    except C.ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    if a.print_config:
        print(C.dump(cfg), end="")
        return 0
    if not a.out:
        print("--out is required (the run directory)", file=sys.stderr)
        return 2
    if a.extend and a.dry_run:
        print("--extend records the extension at once; to see the settings first, use "
              "--print-config", file=sys.stderr)
        return 2
    from reagent.rundir import Run
    data_root = Path(a.data_root) if a.data_root else None
    try:
        if a.extend:
            run = Run.extend(cfg, Path(a.out), data_root,
                             command=list(sys.argv[1:] if argv is None else argv))
        else:
            run = Run.create(cfg, Path(a.out), data_root)
    except C.ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    print(f"run directory {run.out} (config.yaml {'extended' if a.extend else 'written'})")
    if a.dry_run:
        return 0
    import asyncio
    import signal
    from reagent.loop import run_loop
    # SIGTERM and SIGHUP stop the run the way Ctrl-C does, so the trainer and evaluation
    # subprocesses (each in its own session) are killed with it; re-running resumes.
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.default_int_handler)
    try:
        asyncio.run(run_loop(run))
    except KeyboardInterrupt:
        print("interrupted; re-run the same command to resume", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
