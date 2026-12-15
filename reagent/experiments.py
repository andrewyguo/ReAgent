"""The paper's runs: configs/paper/experiments.yaml, expanded to one entry per run.

A group lists classes, budgets (real_n) and seeds; each combination is one run, with the id
`<group>/<class>/fold<NNNN>_r<seed>` and the directory `<runs root>/<id>`. A group that `continues`
another is an extension: its run starts as a copy of the other group's run of the same class, budget
and seed, and each of its steps continues it from `from_iter` under the step's settings
(`scripts/run.py --extend`). `scripts/sweep.py` runs a selection of them; `scripts/summarize.py`
reads them back.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import CONFIG_DIR, load_layer

EXPERIMENTS = CONFIG_DIR / "paper" / "experiments.yaml"


class ExperimentError(ValueError):
    pass


@dataclass(frozen=True)
class Step:
    """One step of an extension: from `from_iter` on, the run continues under `sets` (and, if given,
    a new seed key)."""
    from_iter: int
    sets: tuple[str, ...]
    seed_key: str | None = None


@dataclass(frozen=True)
class PaperRun:
    id: str
    group: str
    cls: str
    task: str
    real_n: int
    seed: int
    ablate: tuple[str, ...] = ()
    sets: tuple[str, ...] = ()
    seed_key: str | None = None
    continues: str | None = None          # the id of the run an extension starts from
    steps: tuple[Step, ...] = ()
    used_by: tuple[str, ...] = field(default=(), compare=False)

    def run_args(self) -> list[str]:
        """scripts/run.py's identity arguments for this run (its base run's, for an extension)."""
        args = ["--class", self.cls, "--real-n", str(self.real_n), "--seed", str(self.seed)]
        if self.ablate:
            args += ["--ablate", ",".join(self.ablate)]
        for s in self.sets:
            args += ["--set", s]
        if self.seed_key:
            args += ["--seed-key", self.seed_key]
        return args

    def out(self, runs_root: Path | str) -> Path:
        return Path(runs_root) / self.id

    @property
    def is_extension(self) -> bool:
        return self.continues is not None


def run_id(group: str, cls: str, real_n: int, seed: int) -> str:
    return f"{group}/{cls}/fold{int(real_n):04d}_r{int(seed)}"


def class_task(cls: str, config_dir: Path = CONFIG_DIR) -> str:
    path = Path(config_dir) / "classes" / f"{cls}.yaml"
    if not path.exists():
        raise ExperimentError(f"no class config {path}")
    task = (load_layer(path).get("class") or {}).get("task")
    if not task:
        raise ExperimentError(f"{path.name} names no task")
    return task


def load(path: Path | str = EXPERIMENTS) -> dict:
    d = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(d.get("groups"), dict):
        raise ExperimentError(f"{path}: no `groups:` mapping")
    return d


def _fmt(template: str | None, cls: str, real_n: int, seed: int) -> str | None:
    if template is None:
        return None
    return template.format(**{"class": cls, "real_n": int(real_n), "seed": int(seed)})


def expand(d: dict, config_dir: Path = CONFIG_DIR) -> list[PaperRun]:
    """Every run of the list, base runs first."""
    groups = d["groups"]
    out = []
    for name, g in groups.items():
        for key in ("classes", "real_n", "seeds"):
            if not isinstance(g.get(key), list) or not g[key]:
                raise ExperimentError(f"group {name}: `{key}` must be a non-empty list")
        base = g.get("continues")
        if base is not None and base not in groups:
            raise ExperimentError(f"group {name} continues an unknown group {base!r}")
        if base is not None and groups[base].get("continues"):
            raise ExperimentError(f"group {name} continues {base}, itself an extension")
        if base is not None and any((g.get(k) or []) != (groups[base].get(k) or [])
                                    for k in ("ablate", "set")):
            raise ExperimentError(f"group {name} continues {base}: its `ablate` and `set` must be "
                                  f"{base}'s (an extension changes settings only in its steps)")
        overrides = g.get("seed_key_overrides") or {}
        for cls in g["classes"]:
            task = class_task(cls, config_dir)
            for n in g["real_n"]:
                for s in g["seeds"]:
                    short = f"{cls}/fold{int(n):04d}_r{int(s)}"
                    steps = []
                    for st in g.get("steps") or []:
                        sets = list(st.get("set") or []) + list((st.get("set_by_task") or {}).get(task, []))
                        steps.append(Step(int(st["from_iter"]), tuple(sets), _fmt(st.get("seed_key"), cls, n, s)))
                    if base is not None and not steps:
                        raise ExperimentError(f"group {name} continues {base} but has no steps")
                    if [x.from_iter for x in steps] != sorted({x.from_iter for x in steps}):
                        raise ExperimentError(f"group {name}: steps must start at increasing iterations")
                    out.append(PaperRun(
                        id=run_id(name, cls, n, s), group=name, cls=cls, task=task, real_n=int(n),
                        seed=int(s), ablate=tuple(g.get("ablate") or ()), sets=tuple(g.get("set") or ()),
                        seed_key=overrides.get(short) or _fmt(g.get("seed_key"), cls, n, s),
                        continues=run_id(base, cls, n, s) if base else None, steps=tuple(steps),
                        used_by=tuple(g.get("used_by") or ())))
    ids = [r.id for r in out]
    if len(ids) != len(set(ids)):
        raise ExperimentError("the list names a run twice")
    known = set(ids)
    for r in out:
        if r.continues and r.continues not in known:
            raise ExperimentError(f"{r.id} continues {r.continues}, which the list doesn't hold")
    return sorted(out, key=lambda r: (r.is_extension, ids.index(r.id)))


def runs(path: Path | str = EXPERIMENTS, *, groups=None, classes=None, tasks=None, real_n=None,
         seeds=None, used_by=None, config_dir: Path = CONFIG_DIR) -> list[PaperRun]:
    """The list's runs, filtered. Each filter is a collection (None = all); `used_by` takes paper
    labels (`tab:ablation_3`) and keeps the runs a group's `used_by` entry for that label covers."""
    sel = []
    for r in expand(load(path), config_dir):
        if groups is not None and r.group not in groups:
            continue
        if classes is not None and r.cls not in classes:
            continue
        if tasks is not None and r.task not in tasks:
            continue
        if real_n is not None and r.real_n not in {int(x) for x in real_n}:
            continue
        if seeds is not None and r.seed not in {int(x) for x in seeds}:
            continue
        if used_by is not None and not any(reads(u, r) for u in r.used_by if u.split(" ")[0] in used_by):
            continue
        sel.append(r)
    return sel


def reads(tag: str, r: PaperRun) -> bool:
    """Whether a group's `used_by` entry covers this run: `label (real_n 50, 500)` limits it to those
    budgets; any other note in parentheses covers the whole group."""
    m = re.search(r"\(real_n ([\d, ]+)\)", tag)
    return m is None or r.real_n in {int(x) for x in m.group(1).split(",")}


def real_baseline(path: Path | str = EXPERIMENTS, *, classes=None, real_n=None) -> list[dict]:
    """The Real baseline's grid: one entry per class, with its budgets and fold count."""
    out = []
    for e in load(path).get("real_baseline") or []:
        for cls in e["classes"]:
            if classes is not None and cls not in classes:
                continue
            ns = [int(n) for n in e["real_n"] if real_n is None or int(n) in {int(x) for x in real_n}]
            if ns:
                out.append({"class": cls, "real_n": ns, "folds": int(e.get("folds", 5)),
                            "used_by": list(e.get("used_by") or [])})
    return out
