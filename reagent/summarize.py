"""The paper's numbers, rebuilt from run directories (configs/paper/tables.yaml).

Each table or figure of the paper reads the runs of configs/paper/experiments.yaml with its own
rule (at an iteration, the last iteration, the best so far, a window of pool sizes, or a curve over
pool sizes); see tables.yaml's header. A run's held-out score is divided by the mean held-out score
of its class's Real folds at the reference budget (scripts/real_baseline.py) and multiplied by 100;
a cell pools its samples over classes and seeds and is mean ± population std. Nothing here fails on
partial results: what is missing is listed with the numbers.

The rules are pure functions over a run's per-iteration rows (`Row`); `summarize()` reads the run
directories and applies them; `render_markdown()` and `write_csv()` print the result.
"""
from __future__ import annotations

import csv
import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import experiments as E
from .config import CONFIG_DIR

TABLES = CONFIG_DIR / "paper" / "tables.yaml"


@dataclass(frozen=True)
class Row:
    """One complete iteration of a run: its number, the images it trained on, its scores."""
    iter: int
    pool: int | None
    val: float | None
    heldout: float | None


# ------------------------------------------------------------------ reading runs
def read_run(run_dir: Path | str, metric_key: str) -> list[Row]:
    """The run's complete iterations (runs/iter_<N>/summary.yaml), by iteration."""
    rows = []
    for d in Path(run_dir, "runs").glob("iter_*"):
        f = d / "summary.yaml"
        if not f.exists():
            continue
        s = yaml.safe_load(f.read_text()) or {}
        pool = (s.get("pool") or {}).get("n_train")
        rows.append(Row(int(s.get("iter", d.name.split("_")[1])), None if pool is None else int(pool),
                        _num((s.get("val") or {}).get(metric_key)),
                        _num((s.get("heldout") or {}).get(metric_key))))
    return sorted(rows, key=lambda r: r.iter)


def _num(v):
    return None if v is None else float(v)


def read_real(real_root: Path | str, cls: str) -> dict | None:
    f = Path(real_root) / cls / "real_baseline.json"
    return json.loads(f.read_text()) if f.exists() else None


def fold_values(real: dict | None, n: int, folds: int | None = None) -> list[float] | None:
    """The per-fold held-out scores at budget n, in fold order; None unless every fold is there
    (`folds`, default the record's own n_folds)."""
    b = ((real or {}).get("budgets") or {}).get(str(int(n)))
    if not b:
        return None
    by_fold = {int(k): v.get("heldout") for k, v in (b.get("folds") or {}).items()}
    want = folds if folds is not None else int(b.get("n_folds") or len(by_fold))
    if any(by_fold.get(i) is None for i in range(want)):
        return None
    return [float(by_fold[i]) for i in range(want)]


def reference(real: dict | None, ref_n: int) -> float | None:
    vals = fold_values(real, ref_n)
    return statistics.mean(vals) if vals else None


# ------------------------------------------------------------------ the rules (pure)
def series(rows: list[Row]) -> list[tuple[int, float]]:
    """(pool, held-out) for every iteration with both, sorted by pool (a stable sort: of two
    iterations at one pool, the later stays later)."""
    return sorted(((r.pool, r.heldout) for r in rows if r.pool is not None and r.heldout is not None),
                  key=lambda t: t[0])


def at_iter(rows: list[Row], it: int) -> float | None:
    hits = [r.heldout for r in rows if r.iter == int(it) and r.heldout is not None]
    return hits[0] if hits else None


def last(rows: list[Row]) -> float | None:
    have = [r for r in rows if r.heldout is not None]
    return max(have, key=lambda r: r.iter).heldout if have else None


def best_so_far(rows: list[Row], xs: list[int]) -> list[tuple[float | None, bool]]:
    """For each x: (the best held-out over iterations with pool <= x, whether the run reached x)."""
    s = series(rows)
    top = max((p for p, _ in s), default=None)
    out = []
    for x in xs:
        vals = [v for p, v in s if p <= x]
        out.append((max(vals) if vals else None, top is not None and top >= x))
    return out


def window(rows: list[Row], caps: list[int]) -> list[float | None]:
    """For each cap: the score of the iteration with the largest pool in (previous cap, cap]."""
    s = series(rows)
    out, lo = [], 0.0
    for cap in caps:
        hit = [(p, v) for p, v in s if lo < p <= cap]
        out.append(max(hit)[1] if hit else None)
        lo = cap
    return out


def pool_grid(segments: list[dict]) -> list[int]:
    g = set()
    for seg in segments:
        g.update(range(int(seg["start"]), int(seg["stop"]) + 1, int(seg["step"])))
    return sorted(g)


def snap_series(rows: list[Row], grid: list[int]) -> dict[int, float]:
    """Every iteration's score at the grid point nearest its pool; two iterations never share a
    point (a collision moves to the next point up; past the grid's end it is dropped). Of two
    iterations at one pool, the later counts."""
    seen, prev = {}, None
    for pool, val in sorted(dict(series(rows)).items()):
        g = min(grid, key=lambda x: abs(x - pool))
        if prev is not None and g <= prev:
            g = next((x for x in grid if x > prev), None)
            if g is None:
                continue
        seen[g], prev = val, g
    return seen


def within_class_sd(groups: dict[str, list[float]]) -> float:
    """sqrt of the mean, over classes with at least 2 values, of each class's population variance."""
    vs = [statistics.pvariance(v) for v in groups.values() if len(v) >= 2]
    return statistics.mean(vs) ** 0.5 if vs else 0.0


def cell(samples: list[float]) -> dict:
    if not samples:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": statistics.mean(samples), "std": statistics.pstdev(samples), "n": len(samples)}


def fmt(c: dict | None) -> str:
    """As the paper prints a cell: `mean ± std`, one value alone, or `--`."""
    if not c or not c.get("n"):
        return "--"
    if c.get("anchor") is not None:
        return f"100.0 [{c['anchor']}]"
    if c["n"] == 1:
        return f"{c['mean']:.1f}"
    return f"{c['mean']:.1f} ± {c['std']:.1f}"


# ------------------------------------------------------------------ reading a whole artifact
@dataclass
class Context:
    runs_root: Path
    real_root: Path
    spec: dict
    experiments: Path = E.EXPERIMENTS
    missing: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    _rows: dict = field(default_factory=dict)
    _real: dict = field(default_factory=dict)

    def task_spec(self, task: str) -> dict:
        return self.spec["tasks"][task]

    def rows(self, run: E.PaperRun) -> list[Row] | None:
        if run.id not in self._rows:
            rows = read_run(run.out(self.runs_root), self.task_spec(run.task)["metric_key"])
            if not rows:
                self.missing.append(f"run {run.id}: no complete iteration in {run.out(self.runs_root)}")
            self._rows[run.id] = rows or None
        return self._rows[run.id]

    def real(self, cls: str) -> dict | None:
        if cls not in self._real:
            r = read_real(self.real_root, cls)
            if r is None:
                self.missing.append(f"Real baseline of {cls}: no {self.real_root / cls / 'real_baseline.json'}")
            self._real[cls] = r
        return self._real[cls]

    def ref(self, cls: str) -> float | None:
        r = reference(self.real(cls), self.spec["reference"])
        if r is None and self._real.get(cls) is not None:
            note = f"Real baseline of {cls}: no complete reference budget {self.spec['reference']}"
            if note not in self.missing:
                self.missing.append(note)
        return r

    def runs(self, groups: list[str]) -> list[E.PaperRun]:
        if "_all" not in self._rows:
            self._rows["_all"] = E.runs(self.experiments)
        return [r for r in self._rows["_all"] if r.group in set(groups)]

    def real_classes(self, task: str) -> list[str]:
        out = []
        for e in E.real_baseline(self.experiments):
            if E.class_task(e["class"]) == task and e["class"] not in out:
                out.append(e["class"])
        return out


def _tasks_in_order(spec: dict) -> list[str]:
    return list(spec["tasks"])


def table(ctx: Context, art: dict) -> dict:
    """kind: table -> {task: {row: {column: cell}}} (columns: real_n, or image counts)."""
    cols_spec = art["columns"]
    by_images = "images" in cols_spec
    cols = [int(c) for c in (cols_spec.get("images") or cols_spec.get("real_n"))]
    rule = art["read"]
    out = {}
    for task in _tasks_in_order(ctx.spec):
        panel = {}
        for name, row in art["rows"].items():
            if row.get("real"):
                if by_images:
                    continue
                panel[name] = _real_row(ctx, task, cols)
                continue
            runs = [r for r in ctx.runs(row["groups"]) if r.task == task]
            if not runs:
                continue
            samples = {c: [] for c in cols}
            n_have = 0
            for r in runs:
                rows = ctx.rows(r)
                ref = ctx.ref(r.cls)
                if rows is None or ref is None:
                    continue
                n_have += 1
                if by_images:
                    for c, v in zip(cols, window(rows, cols)):
                        if v is not None:
                            samples[c].append(100.0 * v / ref)
                    continue
                if r.real_n not in samples:
                    continue
                v = at_iter(rows, rule["iter"]) if rule["rule"] == "at_iter" else last(rows)
                if v is None:
                    ctx.notes.append(f"{r.id}: no iteration {rule.get('iter')} (left out)")
                    continue
                samples[r.real_n].append(100.0 * v / ref)
            if by_images and rule.get("require_all"):
                for c in cols:
                    if samples[c] and len(samples[c]) < n_have:
                        ctx.notes.append(f"{task} {name} @ {c}: only {len(samples[c])} of {n_have} "
                                         f"runs got there (left blank)")
                        samples[c] = []
            panel[name] = {c: cell(samples[c]) for c in cols}
        if panel:
            out[task] = panel
    return out


def _real_row(ctx: Context, task: str, cols: list[int]) -> dict:
    classes = ctx.real_classes(task)
    samples = {c: [] for c in cols}
    refs = []
    for cls in classes:
        ref = ctx.ref(cls)
        if ref is None:
            continue
        refs.append(ref)
        for c in cols:
            vals = fold_values(ctx.real(cls), c)
            if vals:
                samples[c].extend(100.0 * v / ref for v in vals)
    row = {c: cell(samples[c]) for c in cols}
    ref_n = int(ctx.spec["reference"])
    if ref_n in row and row[ref_n]["n"]:
        row[ref_n]["anchor"] = f"{100.0 * statistics.mean(refs):.1f} {ctx.task_spec(task)['unit']}"
    return row


def grid(ctx: Context, art: dict) -> dict:
    """kind: grid (best so far) -> {task: {row: {(real_n, x): cell + n_reached}}}."""
    rd = art["read"]
    xs = [int(rd["start"]) + i * int(rd["step"]) for i in range(int(rd["count"]))]
    real_ns = [int(n) for n in art["real_n"]]
    out = {}
    for task in _tasks_in_order(ctx.spec):
        panel = {}
        for name, row in art["rows"].items():
            runs = [r for r in ctx.runs(row["groups"]) if r.task == task]
            if not runs:
                continue
            samples, reached = {}, {}
            for r in runs:
                rows, ref = ctx.rows(r), ctx.ref(r.cls)
                if rows is None or ref is None or r.real_n not in real_ns:
                    continue
                for x, (v, hit) in zip(xs, best_so_far(rows, xs)):
                    if v is None:
                        continue
                    samples.setdefault((r.real_n, x), []).append(100.0 * v / ref)
                    reached[(r.real_n, x)] = reached.get((r.real_n, x), 0) + int(hit)
            panel[name] = {k: {**cell(samples.get(k, [])), "n_reached": reached.get(k, 0)}
                           for k in [(n, x) for n in real_ns for x in xs]}
        if panel:
            out[task] = panel
    return out


def curves(ctx: Context, art: dict) -> dict:
    """kind: curves -> {task: {row: {x: cell + band}}}."""
    rd = art["read"]
    out = {}
    for task in _tasks_in_order(ctx.spec):
        panel = {}
        for name, row in art["rows"].items():
            if row.get("real"):
                pts = _real_curve(ctx, task, [int(n) for n in row["real_n"]])
                if pts:
                    panel[name] = pts
                continue
            runs = [r for r in ctx.runs(row["groups"]) if r.task == task]
            if not runs:
                continue
            g = pool_grid(row.get("grid") or rd["grid"])
            points, groups, n_have = {}, {}, 0
            for r in runs:
                rows, ref = ctx.rows(r), ctx.ref(r.cls)
                if rows is None or ref is None:
                    continue
                n_have += 1
                for x, v in snap_series(rows, g).items():
                    points.setdefault(x, []).append(100.0 * v / ref)
                    groups.setdefault(x, {}).setdefault(r.cls, []).append(100.0 * v / ref)
            if rd.get("require_all", True):
                points = {x: v for x, v in points.items() if len(v) == n_have}
            lo = rd.get("min_pool")
            hi = (rd.get("max_pool") or {}).get(task)
            pts = {}
            for x in sorted(points):
                if (lo is not None and x < lo) or (hi is not None and x > hi):
                    continue
                pts[x] = {**cell(points[x]), "band": within_class_sd(groups[x])}
            panel[name] = pts
        if panel:
            out[task] = panel
    return out


def _real_curve(ctx: Context, task: str, sizes: list[int]) -> dict:
    classes = [c for c in ctx.real_classes(task) if ctx.ref(c) is not None]
    pts = {}
    for n in sizes:
        by_cls, complete = {}, True
        for cls in classes:
            vals = fold_values(ctx.real(cls), n)
            if vals is None:
                complete = False
                break
            by_cls[cls] = [100.0 * v / ctx.ref(cls) for v in vals]
        if not complete or not by_cls:
            ctx.notes.append(f"{task} Real @ {n}: not every class has all folds (left out)")
            continue
        allv = [v for vs in by_cls.values() for v in vs]
        pts[n] = {**cell(allv), "band": within_class_sd(by_cls)}
    return pts


def tokens(ctx: Context, art: dict) -> dict:
    """kind: tokens -> {row: {unique, tokens_out, perf: cell, n_token_runs}} (performance by the
    artifact's rule, pooled over tasks)."""
    comps = set(art.get("token_components") or [])
    real_ns = [int(n) for n in art["columns"]["real_n"]]
    out = {}
    for name, row in art["rows"].items():
        perf, per_run = [], []
        for r in ctx.runs(row["groups"]):
            if r.real_n not in real_ns:
                continue
            rows, ref = ctx.rows(r), ctx.ref(r.cls)
            if rows is None or ref is None:
                continue
            v = last(rows)
            if v is not None:
                perf.append(100.0 * v / ref)
            st = run_tokens(r.out(ctx.runs_root), comps)
            if st is None:
                ctx.notes.append(f"{r.id}: no token records (performance only)")
            else:
                per_run.append(st)
        out[name] = {"unique": statistics.mean(s["unique"] for s in per_run) if per_run else None,
                     "tokens_out": statistics.mean(s["out"] for s in per_run) if per_run else None,
                     "n_token_runs": len(per_run), "perf": cell(perf)}
    return out


def run_tokens(run_dir: Path, components: set[str]) -> dict | None:
    """Per-iteration means of the distinct prompts (planning.yaml) and the output tokens of
    `components` (llm_usage.jsonl), over the run's iterations that have both."""
    run_dir = Path(run_dir)
    usage = {}
    f = run_dir / "llm_usage.jsonl"
    if f.exists():
        for line in f.read_text().splitlines():
            try:
                u = json.loads(line)
            except ValueError:
                continue
            if u.get("component") in components and u.get("iter") not in (None, ""):
                it = int(u["iter"])
                usage[it] = usage.get(it, 0) + int(u.get("completion_tokens") or 0)
    per = []
    for d in run_dir.glob("runs/iter_*"):
        it = int(d.name.split("_")[1])
        plans = list(d.glob("generate_stage/intermediate/*/planning.yaml"))
        if not plans or it not in usage:
            continue
        plan = yaml.safe_load(plans[0].read_text()) or {}
        if plan.get("n_prompts_after_styles") is None:
            continue
        per.append((int(plan["n_prompts_after_styles"]), usage[it]))
    if not per:
        return None
    return {"unique": statistics.mean(p[0] for p in per), "out": statistics.mean(p[1] for p in per),
            "n_iters": len(per)}


KINDS = {"table": table, "grid": grid, "curves": curves, "tokens": tokens}


def load_spec(path: Path | str = TABLES) -> dict:
    return yaml.safe_load(Path(path).read_text())


def summarize(runs_root: Path | str, real_root: Path | str | None = None, *, labels=None,
              tables_path: Path | str = TABLES, experiments_path: Path | str = E.EXPERIMENTS) -> dict:
    """{label: {"kind", "title", "data", "missing", "notes"}} for every artifact (or `labels`)."""
    spec = load_spec(tables_path)
    runs_root = Path(runs_root)
    real_root = Path(real_root) if real_root else runs_root / "real"
    out = {}
    for label, art in spec["artifacts"].items():
        if labels and label not in labels and label.split("/")[0] not in labels:
            continue
        ctx = Context(runs_root, real_root, spec, Path(experiments_path))
        data = KINDS[art["kind"]](ctx, art)
        out[label] = {"kind": art["kind"], "title": art.get("title", label), "data": data,
                      "missing": sorted(set(ctx.missing)), "notes": ctx.notes}
    return out


# ------------------------------------------------------------------ printing
def render_markdown(results: dict, spec: dict | None = None) -> str:
    spec = spec or load_spec()
    L = []
    for label, res in results.items():
        L += [f"## {res['title']}", ""]
        data, kind = res["data"], res["kind"]
        if kind == "table":
            for task, panel in data.items():
                cols = sorted({c for row in panel.values() for c in row})
                L.append(f"**{spec['tasks'][task]['label']}** (rel. %; n per cell in brackets)")
                L.append("")
                L.append("| | " + " | ".join(str(c) for c in cols) + " |")
                L.append("|---|" + "---|" * len(cols))
                for name, row in panel.items():
                    L.append(f"| {name} | " + " | ".join(
                        fmt(row.get(c)) + (f" ({row[c]['n']})" if row.get(c, {}).get("n") else "")
                        for c in cols) + " |")
                L.append("")
        elif kind == "grid":
            for task, panel in data.items():
                for name, cells in panel.items():
                    real_ns = sorted({k[0] for k in cells})
                    xs = sorted({k[1] for k in cells})
                    L.append(f"**{spec['tasks'][task]['label']} {name}** (rows: generated images; "
                             f"columns: real images)")
                    L.append("")
                    L.append("| | " + " | ".join(str(n) for n in real_ns) + " |")
                    L.append("|---|" + "---|" * len(real_ns))
                    for x in xs:
                        L.append(f"| {x} | " + " | ".join(fmt(cells[(n, x)]) for n in real_ns) + " |")
                    L.append("")
        elif kind == "curves":
            for task, panel in data.items():
                L.append(f"**{spec['tasks'][task]['label']}** (rel. %: mean ± std [band] (n))")
                L.append("")
                for name, pts in panel.items():
                    L.append(f"- {name}: " + ", ".join(
                        f"{x}: {p['mean']:.1f} ± {p['std']:.1f} [{p['band']:.1f}] ({p['n']})"
                        for x, p in pts.items()))
                L.append("")
        elif kind == "tokens":
            L.append("| prompting | distinct prompts / iter | tokens out / iter (k) | rel. perf. (%) |")
            L.append("|---|---|---|---|")
            for name, r in data.items():
                u = "--" if r["unique"] is None else f"{r['unique']:.0f}"
                t = "--" if r["tokens_out"] is None else f"{r['tokens_out'] / 1000:.1f}"
                L.append(f"| {name} | {u} | {t} | {fmt(r['perf'])} ({r['perf']['n']}) |")
            L.append("")
        for m in res["missing"]:
            L.append(f"- missing: {m}")
        if res["missing"]:
            L.append("")
    return "\n".join(L).rstrip() + "\n"


def csv_rows(label: str, res: dict) -> tuple[list[str], list[list]]:
    kind, data = res["kind"], res["data"]
    if kind == "table":
        head = ["task", "row", "column", "mean_pct", "std_pct", "n", "anchor"]
        rows = [[t, name, c, v["mean"], v["std"], v["n"], v.get("anchor", "")]
                for t, panel in data.items() for name, row in panel.items() for c, v in row.items()]
    elif kind == "grid":
        head = ["task", "row", "real_images", "generated_images", "mean_pct", "std_pct", "n", "n_reached"]
        rows = [[t, name, n, x, v["mean"], v["std"], v["n"], v["n_reached"]]
                for t, panel in data.items() for name, cells in panel.items()
                for (n, x), v in sorted(cells.items())]
    elif kind == "curves":
        head = ["task", "series", "images", "mean_pct", "std_pct", "band_pct", "n"]
        rows = [[t, name, x, v["mean"], v["std"], v["band"], v["n"]]
                for t, panel in data.items() for name, pts in panel.items() for x, v in pts.items()]
    else:
        head = ["row", "distinct_prompts_per_iter", "tokens_out_per_iter", "n_token_runs",
                "perf_mean_pct", "perf_std_pct", "perf_n"]
        rows = [[name, r["unique"], r["tokens_out"], r["n_token_runs"], r["perf"]["mean"],
                 r["perf"]["std"], r["perf"]["n"]] for name, r in data.items()]
    return head, rows


def file_stem(label: str) -> str:
    return label.replace(":", "_").replace("/", "_")


def write_csv(results: dict, out_dir: Path | str) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for label, res in results.items():
        head, rows = csv_rows(label, res)
        p = out_dir / f"{file_stem(label)}.csv"
        with open(p, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(head)
            w.writerows([["" if x is None else x for x in r] for r in rows])
        written.append(p)
    return written
