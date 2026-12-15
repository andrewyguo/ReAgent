"""What the three new-class builders share: the paper's fold recipes, the split-file writers, the
image layout, and the class files a run needs (configs/classes/<class>.yaml, the axis file).

The fold recipes are the paper's, so a builder run with the paper's arguments writes the paper's
files byte for byte (checked against the paper's files):
  - a fold of N is N positives and 3N negatives (`NEG_RATIO`);
  - the base folds are nested prefixes of one seeded shuffle of the positives and one of the
    negatives;
  - fold 50 is a seeded draw from the largest base fold (`FOLD50_SEED` for the positives,
    `FOLD50_SEED + 1` for the negatives), not a prefix: the paper added it later;
  - fold 750 is fold 1000 with every 4th image (in sorted order) dropped, positives and negatives
    separately;
  - every fold gets five cross-validation splits for the Real baseline (`cv_splits`): its
    positives and its negatives each shuffled with `Random(cv_seed + N)` and cut into five; split k
    validates on the k-th fifth of both and trains on the other four fifths of the positives.
  - a classification fold (N images over C classes) gets five splits stratified by class
    (`stratified_cv`, seed `CLS_CV_SEED + N`). The paper's Pets splits were drawn on another machine
    and are lost; these are the release's own.
"""
from __future__ import annotations

import json
import os
import random
import shutil
from pathlib import Path

NEG_RATIO = 3
FOLD50_SEED = 20260902
N_CV = 5
CLS_CV_SEED = 20260916   # the date of the paper's Pets cross-validation
REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = REPO / "data"


def data_root(arg: str | None) -> Path:
    """--data-root, else $REAGENT_DATA, else <repo>/data (as scripts/run.py resolves it)."""
    return Path(arg or os.environ.get("REAGENT_DATA") or DEFAULT_DATA_ROOT)


def drop_every_4th(items: list) -> list:
    """The 4th, 8th, 12th, ... item (1-indexed) removed: fold 750 from fold 1000."""
    return [x for i, x in enumerate(items, start=1) if i % 4 != 0]


def fold50(pos: list, neg: list, n: int = 50, seed: int = FOLD50_SEED) -> tuple[list, list]:
    """A seeded draw of n positives and 3n negatives from a larger fold (both lists sorted)."""
    sel_pos = sorted(random.Random(seed).sample(sorted(pos), n))
    sel_neg = sorted(random.Random(seed + 1).sample(sorted(neg), n * NEG_RATIO))
    return sel_pos, sel_neg


def kfold_groups(items: list, n_folds: int, rng: random.Random) -> list[list]:
    if len(items) % n_folds != 0:
        raise ValueError(f"{len(items)} items do not split evenly into {n_folds} folds")
    shuffled = items.copy()
    rng.shuffle(shuffled)
    size = len(items) // n_folds
    return [sorted(shuffled[i * size:(i + 1) * size]) for i in range(n_folds)]


def cv_splits(pos: list, neg: list, n: int, seed: int, n_folds: int = N_CV) -> list[tuple]:
    """[(train positives, val positives, val negatives)] for the fold of n positives."""
    pos, neg = sorted(pos), sorted(neg)
    if len(pos) != n:
        raise ValueError(f"fold {n} has {len(pos)} positives")
    rng = random.Random(seed + n)
    pos_groups = kfold_groups(pos, n_folds, rng)
    neg_groups = kfold_groups(neg, n_folds, rng)
    out = []
    for i in range(n_folds):
        train = sorted(s for g in range(n_folds) if g != i for s in pos_groups[g])
        out.append((train, pos_groups[i], neg_groups[i]))
    return out


def stratified_cv(labels: dict, n: int, seed: int = CLS_CV_SEED,
                  n_folds: int = N_CV) -> list[dict]:
    """[{"train": [...], "val": [...]}] for a classification fold `labels` ({file: class index}),
    the fold of budget n. One `Random(seed + n)` shuffles each class's sorted files in turn (classes in index
    order), and the files are dealt into the n_folds groups round-robin, continuing where the
    previous class stopped, so every class is spread evenly and the groups' sizes differ by at most
    one. Split k validates on group k and trains on the others; every file is in val exactly once.
    File lists are sorted."""
    rng = random.Random(seed + n)
    groups: list[list] = [[] for _ in range(n_folds)]
    offset = 0
    for ci in sorted(set(labels.values())):
        files = sorted(f for f, c in labels.items() if c == ci)
        rng.shuffle(files)
        for j, f in enumerate(files):
            groups[(offset + j) % n_folds].append(f)
        offset += len(files)
    return [{"train": sorted(f for g in range(n_folds) if g != k for f in groups[g]),
             "val": sorted(groups[k])} for k in range(n_folds)]


def cv_name(n: int, k: int) -> str:
    return f"cv_{n:04d}_cv{k}.json"


def fold_name(n: int) -> str:
    return f"fold_{n:04d}"


def parse_sizes(text: str) -> list[int]:
    return sorted({int(s) for s in str(text).split(",") if s.strip()})


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def place(src: Path, dst: Path, link: bool) -> None:
    """One image into the data layout: a copy, or with `link` a symlink (a scratch data root)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    if link:
        dst.symlink_to(Path(src).resolve())
    else:
        shutil.copyfile(src, dst)


def tertile_bins(values: list[float]) -> list:
    """mask_frac bins at the tertiles of the class's real val masks (as the paper's class files)."""
    v = sorted(values)
    if len(v) < 3:
        raise ValueError("need at least 3 labelled positives to bin mask_frac")
    t1, t2 = v[len(v) // 3], v[2 * len(v) // 3]
    t1, t2 = round(t1, 4), round(t2, 4)
    if not 0.0 < t1 < t2 < 1.0:
        raise ValueError(f"degenerate mask_frac tertiles {t1}, {t2}")
    return [["small", 0.0, t1], ["mid", t1, t2], ["large", t2, 1.001]]


def write_class_files(cls: str, display: str, task: str, data_block: dict, *, repo: Path = REPO,
                      axes_numeric: dict | None = None, annotator_text: str | None = None,
                      force: bool = False) -> list[Path]:
    """configs/classes/<cls>.yaml and reagent/assets/axes/<task>/<cls>.yaml for a new class.

    The minimal runnable choice: no hand-written exemplars (the scene writer then sees none) and no
    class VLM questions (only the task's class-agnostic axes are measured). For real use, write both
    by hand: `assets/prompt/<task>/exemplars/<cls>.md` (then set `prompts.exemplars`) and the
    class's `vlm:` questions in the axis file, as the paper's classes have.
    """
    cfg_path = repo / "configs" / "classes" / f"{cls}.yaml"
    axes_path = repo / "reagent" / "assets" / "axes" / task / f"{cls}.yaml"
    for p in (cfg_path, axes_path):
        if p.exists() and not force:
            raise SystemExit(f"{p} exists (pass --force to overwrite)")
    lines = [
        f"# {display}: written by data/new_class/build.py. No hand-written exemplars yet: the scene",
        f"# writer sees none until reagent/assets/prompt/{task}/exemplars/{cls}.md exists and",
        "# prompts.exemplars names it (the paper's classes all have one).",
        "class:",
        f"  name: {cls}",
        f"  display: {json.dumps(display)}",
        f"  task: {task}",
        "",
        "data:",
    ]
    lines += [f"  {k}: {json.dumps(v) if isinstance(v, str) else v}" for k, v in data_block.items()]
    if annotator_text:
        lines += ["", "annotator:", f"  text: {json.dumps(annotator_text)}"]
    write_text(cfg_path, "\n".join(lines) + "\n")
    ax = [
        f"# {display}'s own axes: written by data/new_class/build.py. No class VLM questions yet:",
        "# write them by hand (a `vlm:` block, as in the paper's class files) for real use; until",
        "# then only the task's class-agnostic axes are measured.",
    ]
    if axes_numeric:
        ax += ["", "numeric:"]
        for a, spec in axes_numeric.items():
            ax += [f"  {a}:", f"    unit: {spec['unit']}",
                   "    bins: [" + ", ".join(f"[{b[0]}, {b[1]}, {b[2]}]" for b in spec["bins"]) + "]"]
    write_text(axes_path, "\n".join(ax) + "\n")
    return [cfg_path, axes_path]


def dump_compact(obj) -> str:
    return json.dumps(obj)


def dump_indent2(obj) -> str:
    return json.dumps(obj, indent=2)
