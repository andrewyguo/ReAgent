#!/usr/bin/env python3
"""Run a selection of the paper's runs (configs/paper/experiments.yaml), one after another.

    python scripts/sweep.py --group main --class chair --real-n 50 --dry-run
    python scripts/sweep.py --used-by tab:ablation_3 --task segmentation --seed 0
    python scripts/sweep.py --group ext_fold0050 --print > commands.txt     # for a scheduler
    python scripts/sweep.py --real --class fire_extinguisher --real-n 50 --devices 0,1,2,3

Selection (comma-separated lists, combined): --group, --used-by (a paper label such as
tab:ablation_3), --task, --class, --real-n, --seed. With none, the whole list (480 runs: thousands of
GPU-hours and, for most runs, about $11 of Claude each; see the README). --list takes another list
in the same format (your own experiments).

Each run lands in <runs>/<group>/<class>/fold<NNNN>_r<seed> (default runs/paper/...). A run already
complete is a quick no-op and an interrupted one resumes, so re-running a sweep continues it. An
extension (a group that `continues` another) starts as a copy of its base run's directory, which must
be complete, then continues it step by step with `run.py --extend`.

--real runs the Real baseline grid instead (scripts/real_baseline.py, into <runs>/real/<class>/),
for the classes and budgets selected; --devices spreads its folds over GPUs.

The Qwen and FLUX servers must be up (servers/launch.sh), and each run's analysis built
(scripts/analyze.py). --set values (e.g. servers.llm_url=...) are passed to every run.
--dry-run prints the commands with each run's state; --print prints only the commands, one per line.
"""
from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from reagent import experiments as E  # noqa: E402

RUN_PY = REPO / "scripts" / "run.py"
REAL_PY = REPO / "scripts" / "real_baseline.py"
HISTORY = "config_history.yaml"


def csv(s: str | None) -> list[str] | None:
    return None if s is None else [x.strip() for x in s.split(",") if x.strip()]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--group")
    ap.add_argument("--used-by", help="paper labels, e.g. tab:ablation_3")
    ap.add_argument("--task")
    ap.add_argument("--class", dest="cls")
    ap.add_argument("--real-n")
    ap.add_argument("--seed")
    ap.add_argument("--runs", default="runs/paper", help="the runs root (default runs/paper)")
    ap.add_argument("--list", default=str(E.EXPERIMENTS),
                    help="the experiment list (default configs/paper/experiments.yaml)")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--set", dest="sets", action="append", default=[], metavar="KEY=VALUE",
                    help="passed to every run (e.g. servers.llm_url=http://host:8000/v1)")
    ap.add_argument("--real", action="store_true", help="run the Real baseline grid instead")
    ap.add_argument("--devices", default=None, help="--real: GPUs to spread the folds over (e.g. 0,1,2,3)")
    ap.add_argument("--dry-run", action="store_true", help="print the commands and each run's state")
    ap.add_argument("--print", dest="print_only", action="store_true", help="print the commands only")
    ap.add_argument("--keep-going", action="store_true", help="go on to the next run after a failure")
    return ap.parse_args(argv)


def select(a) -> list[E.PaperRun]:
    return E.runs(a.list, groups=csv(a.group), used_by=csv(a.used_by), tasks=csv(a.task),
                  classes=csv(a.cls), real_n=csv(a.real_n), seeds=csv(a.seed))


def iterations_done(out: Path) -> int:
    """The highest iteration with a summary.yaml (an iteration is complete once it has one)."""
    done = [int(p.parent.name.split("_")[1]) for p in (out / "runs").glob("iter_*/summary.yaml")]
    return max(done, default=0)


def history_len(out: Path) -> int:
    """How many extensions the run has begun (scripts/run.py --extend records each one)."""
    p = out / HISTORY
    return len(yaml.safe_load(p.read_text()) or []) if p.exists() else 0


def common(a) -> list[str]:
    args = []
    for s in a.sets:
        args += ["--set", s]
    if a.data_root:
        args += ["--data-root", a.data_root]
    return args


def run_command(r: E.PaperRun, a, out: Path, upto: int | None = None) -> list[str]:
    """The run's command. For an extension, `upto` = k gives the command of its step k: the base
    run's arguments with steps 0..k's settings added (a later value overrides an earlier one) and the
    latest seed key. Re-running any of these resumes the run (scripts/run.py)."""
    args = r.run_args()
    if upto is not None:
        key = r.seed_key
        if "--seed-key" in args:
            i = args.index("--seed-key")
            del args[i:i + 2]
        for st in r.steps[:upto + 1]:
            for s in st.sets:
                args += ["--set", s]
            key = st.seed_key or key
        if key:
            args += ["--seed-key", key]
    return [sys.executable, str(RUN_PY), *args, *common(a), "--out", str(out)]


def extend_command(r: E.PaperRun, a, out: Path, k: int) -> list[str]:
    """Continue the run from step k's first iteration under its settings (scripts/run.py --extend)."""
    return run_command(r, a, out, upto=k) + ["--extend"]


def plan(r: E.PaperRun, a) -> tuple[str, list]:
    """(state, actions) for one run; an action is a command (list) or ("copy", src, dst)."""
    out = r.out(a.runs)
    done = iterations_done(out)
    if not r.is_extension:
        state = "new" if not (out / "config.yaml").exists() else f"{done} iterations done"
        return state, [run_command(r, a, out)]
    acts = []
    base = Path(a.runs) / r.continues
    if not out.exists():
        state = f"new: starts as a copy of {base}"
        acts.append(("copy", base, out))
        h = 0
    else:
        h = history_len(out)
        state = f"{done} iterations done, {h} of {len(r.steps)} steps begun"
        if h:
            acts.append(run_command(r, a, out, upto=h - 1))     # finish the step under way
    for k in range(h, len(r.steps)):
        acts.append(extend_command(r, a, out, k))
    return state, acts


def show(cmd) -> str:
    if isinstance(cmd, tuple):
        return f"cp -a {shlex.quote(str(cmd[1]))} {shlex.quote(str(cmd[2]))}"
    return shlex.join(str(c) for c in cmd)


def copy_base(src: Path, dst: Path, first_step: E.Step) -> None:
    need = first_step.from_iter - 1
    if iterations_done(src) < need:
        raise RuntimeError(f"{dst.name}: its base run {src} has not completed iteration {need} yet "
                           f"(run its group first)")
    if iterations_done(src) > need:
        raise RuntimeError(f"{src} already went past iteration {need}: it is not the run this "
                           f"extension continues")
    shutil.copytree(src, dst, symlinks=True)


def real_commands(a) -> list[list[str]]:
    cmds = []
    for e in E.real_baseline(a.list, classes=csv(a.cls), real_n=csv(a.real_n)):
        cmd = [sys.executable, str(REAL_PY), "--class", e["class"],
               "--real-n", ",".join(str(n) for n in e["real_n"]),
               "--folds", ",".join(str(i) for i in range(e["folds"])),
               "--out", str(Path(a.runs) / "real")]
        if a.devices:
            cmd += ["--devices", a.devices]
        if a.data_root:
            cmd += ["--data-root", a.data_root]
        for s in a.sets:
            cmd += ["--set", s]
        cmds.append(cmd)
    return cmds


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.real:
        cmds = real_commands(a)
        for cmd in cmds:
            if a.dry_run or a.print_only:
                print(show(cmd))
            elif subprocess.run(cmd).returncode != 0 and not a.keep_going:
                return 1
        return 0
    try:
        sel = select(a)
    except E.ExperimentError as e:
        print(f"experiment list error: {e}", file=sys.stderr)
        return 2
    if not sel:
        print("no run matches the selection", file=sys.stderr)
        return 2
    failed = []
    for r in sel:
        state, acts = plan(r, a)
        if a.dry_run or a.print_only:
            if a.dry_run:
                print(f"# run {r.id}: {state}")
            for act in acts:
                print(show(act))
            continue
        print(f"[sweep] {r.id}: {state}", flush=True)
        try:
            for act in acts:
                if isinstance(act, tuple):
                    copy_base(act[1], act[2], r.steps[0])
                    continue
                rc = subprocess.run(act).returncode
                if rc != 0:
                    raise RuntimeError(f"exit {rc}: {show(act)}")
        except (RuntimeError, OSError) as e:
            print(f"[sweep] {r.id} FAILED: {e}", file=sys.stderr, flush=True)
            failed.append(r.id)
            if not a.keep_going:
                break
        except KeyboardInterrupt:
            print("[sweep] interrupted; re-run the same command to continue", file=sys.stderr)
            return 130
    if not (a.dry_run or a.print_only):
        print(f"[sweep] {len(sel)} runs selected, {len(failed)} failed" +
              (f": {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
