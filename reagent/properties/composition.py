"""What a set of images contains, in the property vocabulary: per-axis bin fractions, raw counts and
numeric summaries, for one batch (from its records), for the training pool (from the manifests) and
for the real split (from rho_R); and the batch-vs-real comparisons. Descriptive only.

Box-unit axes (detection) are fractions over boxes and image-unit axes over images, so a vocabulary
with box axes reports both denominators (`n_images`, `n_boxes`); segmentation's, all per image,
reports `n_images` only. Classification's, also all per image, reports `n_boxes: 0` as well (its
axes file's `box_count`), as the paper's classification harness did: its diagnosis agent reads
"N images / 0 boxes".
"""
from __future__ import annotations
import json
from collections import defaultdict
from statistics import median as _stats_median

from . import axes as spec


def tally(items) -> tuple[dict, int, int]:
    """`items`: iterable of (image_bins, [box_bins, ...]). Returns (counts, n_images, n_boxes)."""
    counts = {ax: defaultdict(int) for ax in spec.AXES}
    n_images = n_boxes = 0
    for image_bins, box_bins in items:
        n_images += 1
        for ax in spec.IMAGE_AXES:
            b = (image_bins or {}).get(ax)
            if b:
                counts[ax][b] += 1
        for bb in (box_bins or []):
            n_boxes += 1
            for ax in spec.BOX_AXES:
                b = (bb or {}).get(ax)
                if b:
                    counts[ax][b] += 1
    return counts, n_images, n_boxes


def fractions(counts: dict) -> dict:
    """{axis: {bin: frac}} over the axis's own measured total. Axes with nothing measured are
    omitted entirely rather than emitted as all-zero — "not measured" and "measured as none of
    these bins" are different facts and only the first one is true here."""
    out = {}
    for ax, meta in spec.AXES.items():
        total = sum(counts.get(ax, {}).values())
        if total:
            out[ax] = {b: round(counts[ax].get(b, 0) / total, 4) for b in meta["bins"]}
    return out


EXTRA_BOX_SERIES = ("gd_conf",)


def _percentile(vals_sorted: list, q: float):
    """Nearest-rank percentile for the TAILS (p10/p90). Not interpolating and not importing numpy: at
    the counts an axis can have here, interpolating definitions disagree with each other and a
    statistic whose value depends on the estimator is worse than a coarse reproducible one."""
    if not vals_sorted:
        return None
    k = int(round(q * (len(vals_sorted) - 1)))
    return vals_sorted[min(len(vals_sorted) - 1, max(0, k))]


def numeric_summary(values: dict) -> dict:
    """{axis: {n, median, p10, p90, min, max, mean}} over the RAW measured values."""
    out = {}
    for axis, raw in (values or {}).items():
        vals = sorted(float(v) for v in raw
                      if isinstance(v, (int, float)) and not isinstance(v, bool))
        if not vals:
            continue
        out[axis] = {
            "n": len(vals),
            "median": round(_stats_median(vals), 6),
            "p10": round(_percentile(vals, 0.10), 6),
            "p90": round(_percentile(vals, 0.90), 6),
            "min": round(vals[0], 6),
            "max": round(vals[-1], 6),
            "mean": round(sum(vals) / len(vals), 6),
        }
    return out


def compose(items, values: dict | None = None) -> dict:
    """The full composition block: fractions, raw counts, the two denominators, and -- when the
    caller supplies raw `values` -- a `numeric_summary` beside them."""
    counts, n_images, n_boxes = tally(items)
    out = {"n_images": n_images}
    if spec.REPORT_BOX_COUNT:
        out["n_boxes"] = n_boxes
    out["distribution"] = fractions(counts)
    out["counts"] = {ax: dict(sorted(c.items())) for ax, c in counts.items() if c}
    summary = numeric_summary(values or {})
    if summary:
        out["numeric_summary"] = summary
    return out


def _collect(values: dict, axis: str, v) -> None:
    if v is not None:
        values.setdefault(axis, []).append(v)


def compose_from_records(records) -> dict:
    """Composition over ImageRecords that carry an `analysis` block (i.e. were measured)."""
    from ..generation.records import effective_image, effective_image_bins
    items, values = [], {}
    for r in records:
        an = r.data.get("analysis")
        if not an:
            continue
        boxes = an.get("boxes") or []
        image_eff = effective_image(an)
        items.append((effective_image_bins(an), [b.get("bins") for b in boxes]))
        numeric = spec.numeric_axes()
        for axis in numeric:
            if numeric[axis]["unit"] == "image":
                _collect(values, axis, image_eff.get(axis))
        for b in boxes:
            for axis in numeric:
                if numeric[axis]["unit"] == "box":
                    _collect(values, axis, b.get(axis))
            for axis in EXTRA_BOX_SERIES:
                _collect(values, axis, b.get(axis))
    return compose(items, values)


def compose_from_manifests(run, iters) -> dict:
    """Composition over the training images of the given iterations, read back off their
    manifest.csv files. An iteration with no manifest yet is skipped, not an error."""
    import csv as _csv
    rows, values = [], {}
    for k in iters:
        path = run.manifest_path(k)
        if not path.exists():
            continue
        with open(path) as f:
            for row in _csv.DictReader(f):
                if row.get("outcome") != "annotated":
                    continue
                im = json.loads(row.get("image_metrics") or "{}")
                boxes = json.loads(row.get("boxes") or "[]")
                rows.append(({ax: spec.bin_of(ax, im.get(ax)) for ax in spec.IMAGE_AXES},
                             [{ax: spec.bin_of(ax, b.get(ax)) for ax in spec.BOX_AXES}
                              for b in boxes]))
                numeric = spec.numeric_axes()
                for ax in numeric:
                    if numeric[ax]["unit"] == "image":
                        _collect(values, ax, im.get(ax))
                for b in boxes:
                    for ax in numeric:
                        if numeric[ax]["unit"] == "box":
                            _collect(values, ax, b.get(ax))
                    for ax in EXTRA_BOX_SERIES:
                        _collect(values, ax, b.get(ax))
    return compose(rows, values)


def summary_side_by_side(mix: dict, val: dict) -> list[dict]:
    """Rows of `{axis, mix_median, val_median, delta, ratio}`, furthest-off first — the median
    equivalent of `side_by_side`."""
    rows = []
    for axis, m in (mix or {}).items():
        v = (val or {}).get(axis) or {}
        mm, vm = m.get("median"), v.get("median")
        if mm is None or vm is None:
            continue
        rows.append({"axis": axis, "mix_median": mm, "val_median": vm,
                     "delta": round(mm - vm, 6),
                     "ratio": (round(mm / vm, 4) if vm else None),
                     "mix_n": m.get("n"), "val_n": v.get("n")})
    def _off(r):
        rt_ = r["ratio"]
        return -abs((rt_ if rt_ and rt_ >= 1 else (1 / rt_ if rt_ else 1)) - 1)
    return sorted(rows, key=_off)


def side_by_side(mix: dict, val: dict, min_delta: float = 0.0) -> list[dict]:
    """Rows of `{axis, bin, mix, val, delta}`, worst |delta| first — the only comparison anyone
    actually wants out of these files, precomputed so no reader has to join two dicts by hand."""
    rows = []
    for ax, dist in (mix or {}).items():
        vd = (val or {}).get(ax) or {}
        for b, v in dist.items():
            d = v - vd.get(b, 0.0)
            if abs(d) >= min_delta:
                rows.append({"axis": ax, "bin": b, "mix": round(v, 4),
                             "val": round(vd.get(b, 0.0), 4), "delta": round(d, 4)})
    return sorted(rows, key=lambda r: -abs(r["delta"]))
