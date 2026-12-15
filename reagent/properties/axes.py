"""The property vocabulary: every axis, its unit (box or image), its bins, and for VLM axes the
exact question with its closed set of answers.

    assets/axes/<task>/_base.yaml   the task's class-agnostic geometric axes
    assets/axes/<task>/<class>.yaml the class's VLM questions (and its own geometric axes, e.g.
                                    segmentation's mask_frac, whose bins are per class)

`configure(task, cls, exclude)` selects one class's vocabulary for the whole process, before any
stage runs (every module reads these globals at call time). `exclude` drops axes from every report
while they are still measured (`properties.exclude`: fire extinguisher's color). The order of the
axes is the order of every report and of the VLM instrument's questions.

Detection's axes are per box and per image; segmentation's are all per image. A class file may
also hold `vlm_multi` questions (segmentation's lamp and chair): multi-select, asked in the same
instrument call and recorded, but never binned or reported per bin.

The instrument version keys rho_R and the VLM answer cache. Detection's base file names it
(`instrument_version: v4c`); segmentation's names a `series`, and the version is the series plus
a hash of the resolved axis set (`s1+18b15e67` for chair), so any edit to an axis file changes it.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

AXES_DIR = Path(__file__).resolve().parent.parent / "assets" / "axes"
INSTRUMENT_VERSION = ""         # keys the val reference and the VLM answer cache (configure())

NUMERIC_AXES: dict = {}         # {axis: {unit, bins: [(name, lo, hi)]}}
CATEGORICAL_AXES: dict = {}     # {axis: {unit, bins: [names]}}
VLM_AXES: dict = {}             # {axis: {unit, question, choices: [(value, label)], free_text_key?}}
VLM_KEYS: list = []
VLM_MULTI_AXES: dict = {}       # {axis: {unit, question, choices}}: multi-select, never binned
VLM_MULTI_KEYS: list = []
EXCLUDED_AXES: set = set()
AXES: dict = {}
BOX_AXES: list = []
IMAGE_AXES: list = []
REPORT_BOX_COUNT = False        # the base file's `box_count`: report n_boxes without box axes


def _numeric_bins(axis: str, raw, where: str) -> list[tuple]:
    out = []
    for i, item in enumerate(raw or []):
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise ValueError(f"[axes] {where}: {axis!r} bin #{i} is {item!r}; expected [name, lo, hi]")
        name, lo, hi = item
        lo, hi = float(lo), float(hi)          # also turns YAML's string "1e9" into a number
        if hi <= lo:
            raise ValueError(f"[axes] {where}: {axis!r} bin {name!r} has hi <= lo")
        out.append((str(name), lo, hi))
    if not out:
        raise ValueError(f"[axes] {where}: numeric axis {axis!r} has no bins")
    for (n1, _, hi1), (n2, lo2, _) in zip(out, out[1:]):
        if abs(hi1 - lo2) > 1e-12:
            raise ValueError(f"[axes] {where}: {axis!r} has a gap or overlap between {n1!r} and {n2!r}")
    return out


def _load(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"[axes] no axis file {path}")
    doc = yaml.safe_load(path.read_text()) or {}
    if not isinstance(doc, dict):
        raise ValueError(f"[axes] {path}: expected a mapping")
    return doc


def _questions(own: dict, key: str, cls: str, taken) -> dict:
    out = {}
    for a, s in (own.get(key) or {}).items():
        if a in taken:
            raise ValueError(f"[axes] {cls}.yaml: {a!r} is defined twice (one measured value per axis)")
        choices = [(str(c[0]), str(c[1])) for c in (s.get("choices") or [])]
        if not s.get("question") or not choices:
            raise ValueError(f"[axes] {cls}.yaml: {key} axis {a!r} needs a question and choices")
        out[a] = {"unit": s.get("unit", "image"), "question": str(s["question"]), "choices": choices}
        if key == "vlm" and s.get("free_text_key"):
            out[a]["free_text_key"] = str(s["free_text_key"])
    return out


def load(task: str, cls: str) -> dict:
    """{numeric, categorical, vlm, vlm_multi, series, fixed_version} for one class: the task's base
    file plus the class file. A class file may not redefine a base axis."""
    base = _load(AXES_DIR / task / "_base.yaml")
    own = _load(AXES_DIR / task / f"{cls}.yaml")
    numeric = {a: {"unit": s.get("unit", "image"), "bins": _numeric_bins(a, s.get("bins"), "_base.yaml")}
               for a, s in (base.get("numeric") or {}).items()}
    categorical = {a: {"unit": s.get("unit", "image"), "bins": list(s.get("bins") or [])}
                   for a, s in (base.get("categorical") or {}).items()}
    for a, s in (own.get("numeric") or {}).items():
        if a in numeric or a in categorical:
            raise ValueError(f"[axes] {cls}.yaml redefines {a!r}")
        numeric[a] = {"unit": s.get("unit", "image"), "bins": _numeric_bins(a, s.get("bins"), f"{cls}.yaml")}
    for a, s in (own.get("categorical") or {}).items():
        if a in numeric or a in categorical:
            raise ValueError(f"[axes] {cls}.yaml redefines {a!r}")
        categorical[a] = {"unit": s.get("unit", "image"), "bins": list(s.get("bins") or [])}
    vlm = _questions(own, "vlm", cls, {**numeric, **categorical})
    vlm_multi = _questions(own, "vlm_multi", cls, {**numeric, **categorical, **vlm})
    return {"numeric": numeric, "categorical": categorical, "vlm": vlm, "vlm_multi": vlm_multi,
            "series": str(base.get("series") or "s0"),
            "fixed_version": base.get("instrument_version"),
            "box_count": bool(base.get("box_count"))}


def instrument_version(resolved: dict) -> str:
    """The base file's fixed `instrument_version`, or `<series>+<8 hex>`: the series plus a hash of
    the resolved axis set (bins, units, questions and choices), computed exactly as the paper's
    segmentation harness did. `vlm_multi` enters the hash only when the class has any."""
    if resolved.get("fixed_version"):
        return str(resolved["fixed_version"])
    payload = {
        "series": resolved["series"],
        "numeric": {a: [s["unit"], [list(b) for b in s["bins"]]]
                    for a, s in sorted(resolved["numeric"].items())},
        "categorical": {a: [s["unit"], list(s["bins"])]
                        for a, s in sorted(resolved["categorical"].items())},
        "vlm": {a: [s["unit"], s["question"], [list(c) for c in s["choices"]]]
                for a, s in sorted(resolved["vlm"].items())},
    }
    if resolved.get("vlm_multi"):
        payload["vlm_multi"] = {a: [s["unit"], s["question"], [list(c) for c in s["choices"]]]
                                for a, s in sorted(resolved["vlm_multi"].items())}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return f"{resolved['series']}+{hashlib.sha256(blob.encode()).hexdigest()[:8]}"


def all_axes(exclude: set | None = None) -> dict:
    """{axis: {unit, bins: [names]}} over every group, minus `exclude` (default: the configured
    exclusions)."""
    drop = EXCLUDED_AXES if exclude is None else set(exclude)
    out = {}
    for ax, spec in NUMERIC_AXES.items():
        out[ax] = {"unit": spec["unit"], "bins": [b[0] for b in spec["bins"]]}
    for ax, spec in CATEGORICAL_AXES.items():
        out[ax] = {"unit": spec["unit"], "bins": list(spec["bins"])}
    for ax, spec in VLM_AXES.items():
        out[ax] = {"unit": spec["unit"], "bins": [c[0] for c in spec["choices"]]}
    return {a: s for a, s in out.items() if a not in drop}


def numeric_axes() -> dict:
    """NUMERIC_AXES minus the excluded ones (for raw-value summaries)."""
    return {a: s for a, s in NUMERIC_AXES.items() if a not in EXCLUDED_AXES}


def configure(task: str, cls: str, exclude=()) -> list:
    """Select `cls`'s vocabulary, drop `exclude` from the reports, and return the active axes."""
    global NUMERIC_AXES, CATEGORICAL_AXES, VLM_AXES, VLM_KEYS, EXCLUDED_AXES, AXES, BOX_AXES, IMAGE_AXES
    global VLM_MULTI_AXES, VLM_MULTI_KEYS, INSTRUMENT_VERSION, REPORT_BOX_COUNT
    spec = load(task, cls)
    NUMERIC_AXES, CATEGORICAL_AXES, VLM_AXES = spec["numeric"], spec["categorical"], spec["vlm"]
    VLM_KEYS = list(VLM_AXES)
    VLM_MULTI_AXES, VLM_MULTI_KEYS = spec["vlm_multi"], list(spec["vlm_multi"])
    INSTRUMENT_VERSION = instrument_version(spec)
    names = set(exclude or ())
    unknown = sorted(names - set(all_axes(exclude=set())))
    if unknown:
        raise ValueError(f"[axes] properties.exclude names {unknown}, which is not an axis of {cls}")
    EXCLUDED_AXES = names
    AXES = all_axes()
    BOX_AXES = [a for a, s in AXES.items() if s["unit"] == "box"]
    IMAGE_AXES = [a for a, s in AXES.items() if s["unit"] == "image"]
    REPORT_BOX_COUNT = bool(BOX_AXES) or spec["box_count"]
    return sorted(AXES)


def bin_of(axis: str, value) -> str | None:
    """The bin a measured value falls in (None stays None)."""
    if value is None:
        return None
    if axis in NUMERIC_AXES:
        bins = NUMERIC_AXES[axis]["bins"]
        v = float(value)
        for name, lo, hi in bins:
            if lo <= v < hi:
                return name
        return bins[0][0] if v < bins[0][1] else bins[-1][0]
    if axis in AXES:
        return str(value) if str(value) in AXES[axis]["bins"] else None
    if axis in EXCLUDED_AXES:
        raise KeyError(f"axis {axis!r} is excluded (properties.exclude) and must not be binned")
    raise KeyError(f"unknown axis {axis!r}")
