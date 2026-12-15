"""The per-class, per-fold analysis of the real set R, measured once outside any run
(scripts/analyze.py) and only read here:

    <data root>/<dataset>/<class>/analysis/fold_<NNNN>/
      val_reference.json            rho_R: the properties of every val image, in the task's unit.
                                    Detection: `images` (photo metrics) and `boxes` (the geometric
                                    box metrics and the VLM's answers per box). Segmentation:
                                    `images` only, keyed by image id, each with its `label`
                                    (positive / negative), the photo and mask metrics and the VLM's
                                    answers (`vlm`)
      style_reference/val_<model>.yaml   the capture style of every val image (6 facets)
      blockiness/val.json           JPEG blockiness of every val image (the jpeg augmentation's axis)

A run never builds these: a run that measured its own reference could compare itself against a
yardstick no other run used.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import yaml

from . import axes as spec

FACETS = ("capture_device", "degradation", "lighting_render", "time_of_day",
          "color_render", "intent")
MULTI = ("degradation",)
FREE_TEXT = ("style_prompt", "style_notes")


class ValReferenceMissing(RuntimeError):
    pass


def load_val_reference(run, engine) -> dict:
    """rho_R for this run's class and fold, checked against the run's instrument (model and image
    size cap). Writes `<run>/val_reference.link.json`, a pointer recording which file was read."""
    engine.ensure_loaded()                  # resolves the served model id first
    path = run.val_reference_path()
    if not path.exists():
        raise ValReferenceMissing(
            f"[val_ref] no val reference at {path}. Build it once with scripts/analyze.py "
            f"(class {run.cls}, fold {run.real_n}) before the first run.")
    ref = json.load(open(path))
    want = (spec.INSTRUMENT_VERSION, engine.instrument_tag)
    have = (ref.get("instrument_version"), ref.get("vlm_instrument_tag"))
    if have != want:
        raise ValReferenceMissing(f"[val_ref] {path} was measured with instrument {have}, this run "
                                  f"measures with {want}; rebuild it with scripts/analyze.py")
    if spec.EXCLUDED_AXES and isinstance(ref.get("distributions"), dict):
        ref["distributions"] = {a: d for a, d in ref["distributions"].items() if a in spec.AXES}
    count = ({"n_boxes": ref.get("n_boxes")} if per_box(ref)
             else {"n_positive": ref.get("n_positive")})
    run.val_reference_link_path().write_text(json.dumps({
        "shared_path": str(path),
        "instrument_version": ref.get("instrument_version"),
        "vlm_model": ref.get("vlm_model"),
        "vlm_instrument_tag": ref.get("vlm_instrument_tag"),
        "class": ref.get("class"),
        "n_images": ref.get("n_images"), **count,
        "vlm_frac": ref.get("vlm_frac"),
        "bytes": path.stat().st_size,
        "distributions": ref.get("distributions"),
        "note": "POINTER, not a copy. The payload lives at shared_path and is read directly; "
                "this file exists so the experiment directory records which measurements it used.",
    }, indent=2))
    print(f"[val_ref] loaded {ref['n_images']} images / "
          + (f"{ref['n_boxes']} boxes" if per_box(ref) else f"{ref.get('n_positive')} positive")
          + f" from {path}", flush=True)
    return ref


def per_box(ref: dict) -> bool:
    """Detection's reference lists boxes (its box-unit axes are measured per box); segmentation's
    has images only."""
    return "boxes" in ref


def box_value(b: dict, axis: str):
    """A reference box's value on `axis` (geometric fields at the top level, VLM answers under
    "vlm")."""
    if axis in ("area_frac", "fg_brightness", "edge_prox"):
        return b.get(axis)
    return (b.get("vlm") or {}).get(axis)


def image_value(im: dict, axis: str):
    """A reference image's value on `axis` (VLM answers under "vlm", the rest at the top level)."""
    if axis in spec.VLM_AXES:
        return (im.get("vlm") or {}).get(axis)
    return im.get(axis)


def positive_image_ids(ref: dict) -> set:
    """Ids (as strings) of the val images that contain the class: image-level axes describe what a
    photo of the class looks like, so negatives are left out of them. Detection: the images with at
    least one box; segmentation: the images labelled positive; classification: every image (each
    shows one of the classes, and its reference records which, not a positive label)."""
    if per_box(ref):
        return {str(b["image_id"]) for b in (ref.get("boxes") or [])}
    images = ref.get("images") or {}
    if images and not any("label" in im for im in images.values()):
        return set(images)
    return {s for s, im in images.items() if im.get("label") == "positive"}


def val_numeric_summary(ref: dict) -> dict:
    """{axis: {n, median, p10, p90, ...}} of the val split, in composition.numeric_summary's shape."""
    from .composition import numeric_summary
    pos_ids = positive_image_ids(ref)
    values = {}
    for axis, meta in spec.numeric_axes().items():
        if meta["unit"] == "image":
            vals = [image_value(im, axis) for iid, im in (ref.get("images") or {}).items()
                    if iid in pos_ids]
        else:
            vals = [box_value(b, axis) for b in (ref.get("boxes") or [])]
        values[axis] = [v for v in vals if v is not None]
    return numeric_summary(values)


def val_distributions(ref: dict) -> dict:
    """{axis: {bin: frac}} over the val reference (image axes over positive images only)."""
    pos_ids = positive_image_ids(ref)
    out = {}
    for axis, meta in spec.AXES.items():
        counts = defaultdict(int)
        if meta["unit"] == "image":
            for iid, im in ref["images"].items():
                if iid not in pos_ids:
                    continue
                b = spec.bin_of(axis, image_value(im, axis))
                if b:
                    counts[b] += 1
        else:
            for box in ref["boxes"]:
                b = spec.bin_of(axis, box_value(box, axis))
                if b:
                    counts[b] += 1
        total = sum(counts.values())
        if total:
            out[axis] = {b: round(counts.get(b, 0) / total, 4) for b in meta["bins"]}
    return out


# ---------------------------------------------------------------- the capture-style reference
def load_style_reference(path: Path, gt_path: Path | None = None,
                         manifest_path: Path | None = None, labels_path: Path | None = None) -> dict:
    """{meta, by_file, by_id, n_images, n_joined}; `by_id` joins the val split's image ids by file
    name: detection's COCO-style GT (`gt_path`, integer ids), segmentation's manifest
    (`manifest_path`, the image stems) or classification's labels (`labels_path`, {file name: class
    index}; the id is the file name). Raises rather than degrading: an empty reference would read
    as "the model is fine on every style"."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"no style reference at {p}; build it with scripts/analyze.py")
    doc = yaml.safe_load(p.read_text()) or {}
    images = doc.get("images") or {}
    if not images:
        raise ValueError(f"{p} has no `images` block")
    by_file = {}
    for fn, ans in images.items():
        if not isinstance(ans, dict):
            continue
        by_file[Path(fn).name] = ans
    by_id, n_joined = {}, 0
    if gt_path is not None:
        gt = json.loads(Path(gt_path).read_text())
        for im in gt.get("images", []):
            ans = by_file.get(Path(im["file_name"]).name)
            if ans is not None:
                by_id[int(im["id"])] = ans
                n_joined += 1
        if not by_id:
            raise ValueError(f"{p} joined 0 of {len(gt.get('images', []))} images in {gt_path} by "
                             f"file name: the reference is for a different split")
    elif manifest_path is not None:
        manifest = json.loads(Path(manifest_path).read_text())
        for item in manifest:
            ans = by_file.get(f"{item['id']}.jpg")
            if ans is not None:
                by_id[item["id"]] = ans
                n_joined += 1
        if not by_id:
            raise ValueError(f"{p} joined 0 of {len(manifest)} images in {manifest_path} by file "
                             f"name: the reference is for a different split")
    elif labels_path is not None:
        labels = json.loads(Path(labels_path).read_text())
        for fn in labels:
            ans = by_file.get(Path(fn).name)
            if ans is not None:
                by_id[Path(fn).name] = ans
                n_joined += 1
        if not by_id:
            raise ValueError(f"{p} joined 0 of {len(labels)} images in {labels_path} by file "
                             f"name: the reference is for a different split")
    meta = {k: doc.get(k) for k in ("instrument", "model", "class", "split", "n_images")}
    return {"meta": meta, "by_file": by_file, "by_id": by_id,
            "n_images": len(by_file), "n_joined": n_joined}


def facet_bins(answer: dict, facet: str) -> list[str]:
    """The bin(s) one image falls in for one facet (a list: `degradation` is multi-select). A
    missing answer gives [] (no invented "unknown" bin)."""
    v = answer.get(facet)
    if v is None:
        return []
    if isinstance(v, (list, tuple, set)):
        return [str(x).strip() for x in v if str(x).strip()]
    s = str(v).strip()
    return [s] if s else []


def style_distribution(ref: dict, facets=FACETS) -> dict:
    """{facet: {bin: n_images}} over the whole style reference."""
    out = {}
    for f in facets:
        counts = {}
        for ans in ref["by_file"].values():
            for b in facet_bins(ans, f):
                counts[b] = counts.get(b, 0) + 1
        out[f] = dict(sorted(counts.items(), key=lambda kv: -kv[1]))
    return out
