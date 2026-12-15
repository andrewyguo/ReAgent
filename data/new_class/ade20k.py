"""A segmentation class from ADE20K (ADEChallengeData2016): the paper's partition, generalized.

Which images hold the class comes from ADE20K's own annotation (any pixel equal to the class's
index in objectInfo150.txt); it decides membership only and is never a label. The labels are the
annotator's masks (SAM3, as the paper's), all-zero for negatives.

The partition (`partition`), with the paper's two recipes:
  standard (chair, painting): from one Random(seed), in this order:
    train = `train_n` of the train-split positives; the val positives = `val_pos_n` of the rest;
    the val negatives = `val_neg_n` train-split images without the class; the held-out set =
    `heldout_pos_n` val-split positives and `heldout_neg_n` val-split negatives; then one shuffle
    of the val positives and one of the val negatives, whose prefixes are the base folds.
  lamp: a val pool of `val_pos_n` positives; the held-out positives are
    all val-split positives (no draw); the fold negatives are a shuffle of every train-split
    negative. Its draws come in another order.
Then, from the base folds (common.py): fold 50 (a seeded draw from fold 1000, or from the largest
base fold), fold 750 (fold 1000 minus every 4th image), and folds above the val pool
(`extend`): fold 1000's positives plus the first of the sorted train
positives, fold 1000's negatives plus a seeded sample of the remaining train-split negatives
(one shuffle, so 1500 is a prefix of 2000). train.json itself is not written (no run reads it):
its draw is kept only because the RNG sequence and the extension depend on it.

New classes drop the positives the annotator cannot label (the paper's every positive had a mask):
a val positive without a mask is replaced by the next positive of a seeded reserve, so the folds
keep their sizes; a held-out positive without one is dropped.
"""
from __future__ import annotations

import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from common import (NEG_RATIO, cv_splits, drop_every_4th, dump_compact, dump_indent2, fold50,
                    fold_name, place, write_text)

SPLITS = {"train": "training", "val": "validation"}
PARTITION_SEED = 20260824
EXTEND_SEED = 20260921
CV_SEED = 20260829
RESERVE_SEED = 20261204          # new classes only: the order replacement positives are tried in

# The paper's arguments (processed_data/ADE20K_v2/<class>/splits/build_args.json).
PAPER = {
    "chair": dict(ade_id=20, recipe="standard", train_n=1500, val_pos_n=1000, val_neg_n=3000,
                  heldout_pos_n=320, heldout_neg_n=880),
    "painting": dict(ade_id=23, recipe="standard", train_n=1500, val_pos_n=1000, val_neg_n=3000,
                     heldout_pos_n=316, heldout_neg_n=884),
    "lamp": dict(ade_id=37, recipe="lamp", train_n=1500, val_pos_n=1500, val_neg_n=None,
                 heldout_pos_n=None, heldout_neg_n=897),
}
PAPER_FOLDS = (50, 100, 250, 500, 750, 1000, 1500, 2000)
PAPER_BASE = (100, 250, 500, 1000)


# ---- which images hold which class ----------------------------------------------------------------
def _present(path: str) -> list[int]:
    return [int(v) for v in np.unique(np.array(Image.open(path)))]


def presence_index(ade_dir: Path, cache: Path | None = None, workers: int = 16) -> dict:
    """{"train"|"val": {stem: [class indices present]}} from every annotation PNG, cached as JSON
    (one pass over ADE20K's 22,210 annotations; about a minute with 16 workers)."""
    if cache and cache.exists():
        return json.loads(cache.read_text())
    out = {}
    for split, sub in SPLITS.items():
        stems = sorted(p.stem for p in (ade_dir / "images" / sub).glob("*.jpg"))
        paths = [str(ade_dir / "annotations" / sub / f"{s}.png") for s in stems]
        with ProcessPoolExecutor(workers) as ex:
            out[split] = dict(zip(stems, ex.map(_present, paths, chunksize=64)))
    if cache:
        write_text(cache, json.dumps(out))
    return out


def stems(index: dict, split: str) -> list[str]:
    return sorted(index[split])


def positives(index: dict, split: str, ade_id: int) -> list[str]:
    return sorted(s for s, ids in index[split].items() if ade_id in ids)


# ---- the partition -------------------------------------------------------------------------------
def partition(index: dict, ade_id: int, recipe: str, *, train_n: int, val_pos_n: int,
              val_neg_n: int | None, heldout_pos_n: int | None, heldout_neg_n: int,
              base_sizes, seed: int = PARTITION_SEED) -> dict:
    """{"train": [...], "heldout": (pos, neg), "val_pos": shuffled, "val_neg": shuffled}: the folds
    are prefixes of the two shuffles."""
    rng = random.Random(seed)
    train_pos_all = positives(index, "train", ade_id)
    val_split_pos = positives(index, "val", ade_id)
    if len(train_pos_all) < train_n + val_pos_n:
        raise SystemExit(f"only {len(train_pos_all)} train-split positives; need "
                         f"{train_n} + {val_pos_n}")
    our_train = sorted(rng.sample(train_pos_all, train_n))
    remaining = sorted(set(train_pos_all) - set(our_train))
    our_val_pos = sorted(rng.sample(remaining, val_pos_n))
    train_neg_pool = sorted(set(stems(index, "train")) - set(train_pos_all))
    if recipe == "standard":
        our_val_neg = sorted(rng.sample(train_neg_pool, val_neg_n))
        n_hp = len(val_split_pos) if heldout_pos_n is None else heldout_pos_n
        heldout_pos = sorted(rng.sample(val_split_pos, n_hp))
        val_neg_pool = sorted(set(stems(index, "val")) - set(val_split_pos))
        heldout_neg = sorted(rng.sample(val_neg_pool, heldout_neg_n))
    elif recipe == "lamp":
        heldout_pos = val_split_pos
        val_neg_pool = sorted(set(stems(index, "val")) - set(heldout_pos))
        heldout_neg = sorted(rng.sample(val_neg_pool, heldout_neg_n))
        our_val_neg = train_neg_pool
    else:
        raise SystemExit(f"unknown recipe {recipe!r} (standard, lamp)")
    if max(base_sizes) > val_pos_n or max(base_sizes) * NEG_RATIO > len(our_val_neg):
        raise SystemExit(f"the largest base fold {max(base_sizes)} does not fit the val pool")
    val_pos = our_val_pos.copy()
    rng.shuffle(val_pos)
    val_neg = our_val_neg.copy()
    rng.shuffle(val_neg)
    return {"train": our_train, "heldout": (heldout_pos, heldout_neg), "val_pos": val_pos,
            "val_neg": val_neg, "train_neg_pool": train_neg_pool, "train_pos_all": train_pos_all}


def extend(index: dict, ade_id: int, f1000: tuple, train_pos: list, sizes, seed: int = EXTEND_SEED
           ) -> dict:
    """Folds above 1000: {n: (pos, neg)}."""
    old_pos, old_neg = sorted(f1000[0]), sorted(f1000[1])
    max_n = max(sizes)
    extra = max_n - len(old_pos)
    old_train = sorted(train_pos)
    if extra > len(old_train):
        raise SystemExit(f"fold {max_n} needs {extra} more positives; train_n is {len(old_train)}")
    pos_pool = old_pos + old_train[:extra]
    train_pos_all = set(positives(index, "train", ade_id))
    candidates = sorted(set(stems(index, "train")) - train_pos_all - set(old_neg))
    rng = random.Random(seed)
    new_negs = sorted(rng.sample(candidates, max_n * NEG_RATIO - len(old_neg)))
    rng.shuffle(new_negs)
    return {n: (sorted(pos_pool[:n]), sorted(old_neg + new_negs[:n * NEG_RATIO - len(old_neg)]))
            for n in sorted(sizes)}


def folds_from(part: dict, index: dict, ade_id: int, sizes, base_sizes) -> dict:
    """{n: (sorted pos, sorted neg)} for every requested size."""
    sizes, base_sizes = sorted(sizes), sorted(base_sizes)
    folds = {n: (sorted(part["val_pos"][:n]), sorted(part["val_neg"][:n * NEG_RATIO]))
             for n in base_sizes}
    if 50 in sizes and 50 not in folds:
        folds[50] = fold50(*folds[max(base_sizes)])
    if 750 in sizes and 750 not in folds:
        if 1000 not in folds:
            raise SystemExit("fold 750 is fold 1000 minus every 4th image: build fold 1000 too")
        folds[750] = (drop_every_4th(folds[1000][0]), drop_every_4th(folds[1000][1]))
    ext = [n for n in sizes if n > max(base_sizes)]
    if ext:
        if 1000 not in folds:
            raise SystemExit("folds above 1000 extend fold 1000: build fold 1000 too")
        folds.update(extend(index, ade_id, folds[1000], part["train"], ext))
    missing = [n for n in sizes if n not in folds]
    if missing:
        raise SystemExit(f"no recipe for fold sizes {missing}")
    return {n: folds[n] for n in sizes}


def replace_unlabelled(part: dict, ok, base_sizes) -> dict:
    """New classes: val positives the annotator cannot label, replaced in place by the next
    labelled positive of a seeded reserve (the train-split positives nobody drew); held-out
    positives without a label dropped. `ok(ade_split, stem)` says whether the image got a label
    (fold images come from ADE20K's train split, held-out ones from its val split)."""
    n_keep = max(base_sizes)
    head = part["val_pos"][:n_keep]
    used = set(part["val_pos"]) | set(part["train"])
    reserve = sorted(set(part["train_pos_all"]) - used)
    random.Random(RESERVE_SEED).shuffle(reserve)
    out, dropped = [], []
    for s in head:
        if ok("train", s):
            out.append(s)
            continue
        dropped.append(s)
        while reserve:
            r = reserve.pop(0)
            if ok("train", r):
                out.append(r)
                break
        else:
            raise SystemExit(f"not enough labelled positives for fold {n_keep}")
    hp, hn = part["heldout"]
    kept_hp = [s for s in hp if ok("val", s)]
    return {**part, "val_pos": out + part["val_pos"][n_keep:], "heldout": (kept_hp, hn),
            "dropped": {"val": dropped, "heldout": sorted(set(hp) - set(kept_hp))}}


# ---- the files -----------------------------------------------------------------------------------
def items(pos, neg) -> list:
    return [{"id": s, "label": "positive"} for s in pos] + [{"id": s, "label": "negative"} for s in neg]


def split_texts(folds: dict, heldout: tuple, cv_seed: int = CV_SEED) -> dict:
    """{file name: text} for splits/, in the paper's formats (fold 50 and 750 compact, the rest
    indented)."""
    out = {"heldout.json": dump_indent2(items(*heldout))}
    for n, (pos, neg) in folds.items():
        dump = dump_compact if n in (50, 750) else dump_indent2
        out[f"{fold_name(n)}.json"] = dump(items(pos, neg))
        for k, (tr, vp, vn) in enumerate(cv_splits(pos, neg, n, cv_seed)):
            out[f"cv_{n:04d}_cv{k}.json"] = dump_indent2(
                {"train": items(tr, []), "val": items(vp, vn)})
    return out


def zero_mask(image_path: Path) -> bytes:
    import io
    W, H = Image.open(image_path).size
    buf = io.BytesIO()
    Image.fromarray(np.zeros((H, W), dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def dataset_mask(ade_dir: Path, split: str, stem: str, ade_id: int) -> bytes | None:
    """The `dataset` annotator: ADE20K's own annotation of the class as the mask (no model)."""
    from reagent.tasks.segmentation.annotator import encode_mask_png
    ann = np.array(Image.open(ade_dir / "annotations" / SPLITS[split] / f"{stem}.png"))
    m = (ann == ade_id).astype(np.uint8)
    return encode_mask_png(m) if m.any() else None


# SAM3 on real images, as the paper labelled its ADE20K classes: the semantic
# mask at threshold 0.5, kept when not empty; no presence or area gate.
REAL_SAM3 = {"threshold": 0.5, "min_presence": 0.0, "min_area": 0.0, "max_area": 1.0}


class Labeller:
    """`mask(ade_split, stem)` -> PNG bytes or None ("train" or "val": ADE20K's split), memoized;
    the annotator loads on first use."""

    def __init__(self, kind: str, ade_dir: Path, ade_id: int, text: str):
        self.kind, self.ade_dir, self.ade_id, self.text = kind, ade_dir, ade_id, text
        self.cache: dict = {}
        self._seg = None

    def image(self, split: str, stem: str) -> Path:
        return self.ade_dir / "images" / SPLITS[split] / f"{stem}.jpg"

    def mask(self, split: str, stem: str) -> bytes | None:
        key = (split, stem)
        if key not in self.cache:
            if self.kind == "dataset":
                self.cache[key] = dataset_mask(self.ade_dir, split, stem, self.ade_id)
            elif self.kind == "sam3":
                if self._seg is None:
                    from reagent.models import HF_MODELS
                    from reagent.tasks.segmentation.annotator import Segmenter
                    m = HF_MODELS["sam3"]
                    self._seg = Segmenter(m.repo, m.revision)
                ann = self._seg.annotate(self.image(split, stem), {**REAL_SAM3, "text": self.text},
                                         self.text)
                self.cache[key] = ann["mask_png"]
            else:
                raise SystemExit(f"unknown annotator {self.kind!r} (sam3, dataset)")
        return self.cache[key]

    def close(self):
        if self._seg is not None:
            self._seg.unload()


def materialize(out: Path, folds: dict, heldout: tuple, lab: Labeller, link: bool) -> dict:
    """images/{val,heldout}/<stem>.jpg and labels/{val,heldout}/<stem>.png for every image the folds
    and the held-out set list (fold images from ADE20K's train split, held-out ones from its val
    split). Returns the val positives' mask fractions (for the axis bins)."""
    val_pos = sorted({s for p, _ in folds.values() for s in p})
    val_neg = sorted({s for _, n in folds.values() for s in n})
    fracs = []
    for split, ade_split, pos, neg in (("val", "train", val_pos, val_neg),
                                       ("heldout", "val", heldout[0], heldout[1])):
        for s, is_pos in [(s, True) for s in pos] + [(s, False) for s in neg]:
            src = lab.image(ade_split, s)
            place(src, out / "images" / split / f"{s}.jpg", link)
            png = lab.mask(ade_split, s) if is_pos else zero_mask(src)
            if png is None:
                raise SystemExit(f"{split} positive {s} has no mask")
            write_bytes(out / "labels" / split / f"{s}.png", png)
            if split == "val" and is_pos:
                a = np.array(Image.open(out / "labels" / split / f"{s}.png")) > 0
                fracs.append(float(a.mean()))
    return {"val_mask_frac": fracs}


def write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
