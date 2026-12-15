"""The new-class builders (data/new_class/): the paper's fold recipes and each builder on a tiny
synthetic dataset. The byte-for-byte reproduction of the paper's split files is checked outside these
tests: it needs the raw datasets."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

NC = Path(__file__).resolve().parents[1] / "data" / "new_class"
sys.path.insert(0, str(NC))

import ade20k  # noqa: E402
import common  # noqa: E402
import imagefolder  # noqa: E402
import objects365  # noqa: E402


def test_drop_every_4th():
    assert common.drop_every_4th(list(range(1, 9))) == [1, 2, 3, 5, 6, 7]


def test_fold50_is_a_seeded_draw():
    pos, neg = list(range(1000)), list(range(1000, 4000))
    a, b = common.fold50(pos, neg)
    assert (len(a), len(b)) == (50, 150) and a == sorted(a) and set(a) <= set(pos)
    assert (a, b) == common.fold50(list(reversed(pos)), neg)       # input order does not matter


def test_cv_splits_partition_the_fold():
    pos, neg = list(range(50)), list(range(50, 200))
    splits = common.cv_splits(pos, neg, 50, seed=7)
    assert len(splits) == 5
    assert sorted(s for _, vp, _ in splits for s in vp) == pos
    assert sorted(s for _, _, vn in splits for s in vn) == neg
    for tr, vp, vn in splits:
        assert (len(tr), len(vp), len(vn)) == (40, 10, 30) and not set(tr) & set(vp)
    with pytest.raises(ValueError):
        common.cv_splits(pos[:-1], neg, 50, seed=7)


def test_tertile_bins():
    bins = common.tertile_bins([0.01 * i for i in range(1, 31)])
    assert [b[0] for b in bins] == ["small", "mid", "large"] and bins[0][1] == 0.0
    assert bins[-1][2] == 1.001 and bins[0][2] == bins[1][1] < bins[1][2] == bins[2][1]


def _index(n_train=400, n_val=60, every=3):
    """A synthetic ADE presence index: class 8 in every `every`-th image."""
    mk = lambda pre, n: {f"{pre}_{i:05d}": ([0, 8] if i % every == 0 else [0, 1]) for i in range(n)}
    return {"train": mk("ADE_train", n_train), "val": mk("ADE_val", n_val)}


def test_ade_partition_nested_and_disjoint():
    idx = _index()
    part = ade20k.partition(idx, 8, "standard", train_n=10, val_pos_n=50, val_neg_n=150,
                            heldout_pos_n=None, heldout_neg_n=30, base_sizes=[25, 50])
    folds = ade20k.folds_from(part, idx, 8, [25, 50], [25, 50])
    assert set(folds[25][0]) < set(folds[50][0]) and set(folds[25][1]) < set(folds[50][1])
    assert not set(part["train"]) & set(folds[50][0])
    assert len(part["heldout"][0]) == 20 and len(part["heldout"][1]) == 30
    pos = set(ade20k.positives(idx, "train", 8))
    assert set(folds[50][0]) <= pos and not set(folds[50][1]) & pos
    texts = ade20k.split_texts(folds, part["heldout"])
    assert sorted(texts) == sorted(["heldout.json", "fold_0025.json", "fold_0050.json"]
                                   + [f"cv_{n:04d}_cv{k}.json" for n in (25, 50) for k in range(5)])
    assert texts["fold_0050.json"].startswith('[{"id": ')                 # compact, as the paper's
    assert texts["fold_0025.json"].startswith('[\n  {')                    # indented


def test_ade_replace_unlabelled_keeps_fold_sizes():
    idx = _index()
    part = ade20k.partition(idx, 8, "standard", train_n=0, val_pos_n=50, val_neg_n=150,
                            heldout_pos_n=None, heldout_neg_n=30, base_sizes=[50])
    bad = set(part["val_pos"][:3]) | set(part["heldout"][0][:2])
    out = ade20k.replace_unlabelled(part, lambda sp, s: s not in bad, [50])
    assert len(out["val_pos"]) == 50 and not set(out["val_pos"]) & bad
    assert len(out["heldout"][0]) == 18 and out["dropped"]["val"] == part["val_pos"][:3]


def _toy_ade(ade, n_train=200, every=2):
    """An ADEChallengeData2016 of noise images; every `every`-th one has an object of class 8."""
    rng = np.random.default_rng(0)
    for split, sub, n in (("train", "training", n_train), ("val", "validation", 40)):
        (ade / "images" / sub).mkdir(parents=True)
        (ade / "annotations" / sub).mkdir(parents=True)
        for i in range(n):
            stem = f"ADE_{split}_{i:08d}"
            Image.fromarray(rng.integers(0, 255, (24, 32, 3), dtype=np.uint8)).save(
                ade / "images" / sub / f"{stem}.jpg")
            ann = np.ones((24, 32), np.uint8)
            if i % every == 0:
                ann[4:4 + (i % 7) + 3, 5:20] = 8
            Image.fromarray(ann).save(ade / "annotations" / sub / f"{stem}.png")


def test_ade_build_with_dataset_annotator(tmp_path):
    ade = tmp_path / "ADEChallengeData2016"
    _toy_ade(ade)
    import build
    root = tmp_path / "data"
    rc = build.main(["ade20k", "--class", "toy", "--ade-id", "8", "--ade-dir", str(ade),
                     "--data-root", str(root), "--annotator", "dataset", "--folds", "10,20",
                     "--workers", "2", "--no-config"])
    assert rc == 0
    out = root / "ade20k" / "toy"
    f20 = json.loads((out / "splits" / "fold_0020.json").read_text())
    assert sum(x["label"] == "positive" for x in f20) == 20 and len(f20) == 80
    for x in f20:
        m = np.array(Image.open(out / "labels" / "val" / f"{x['id']}.png"))
        assert (m.any()) == (x["label"] == "positive") and set(np.unique(m)) <= {0, 255}
        assert (out / "images" / "val" / f"{x['id']}.jpg").is_file()


def test_ade_build_of_fold_50_alone(tmp_path):
    # fold 50 is normally drawn from the largest other fold; asked for alone, it is its own draw
    ade = tmp_path / "ADEChallengeData2016"
    _toy_ade(ade, n_train=260, every=4)
    import build
    root = tmp_path / "data"
    assert build.main(["ade20k", "--class", "toy", "--ade-id", "8", "--ade-dir", str(ade),
                       "--data-root", str(root), "--annotator", "dataset", "--folds", "50",
                       "--workers", "2", "--no-config"]) == 0
    f50 = json.loads((root / "ade20k" / "toy" / "splits" / "fold_0050.json").read_text())
    assert sum(x["label"] == "positive" for x in f50) == 50 and len(f50) == 200


def test_class_files(tmp_path):
    import yaml
    paths = common.write_class_files(
        "toy", "toy thing", "segmentation", {"dataset": "ade20k", "dir": "ade20k/toy", "ade_class_id": 8},
        repo=tmp_path, axes_numeric={"mask_frac": {"unit": "image", "bins": common.tertile_bins(
            [0.01 * i for i in range(1, 31)])}})
    cfg = yaml.safe_load(paths[0].read_text())
    assert cfg["class"] == {"name": "toy", "display": "toy thing", "task": "segmentation"}
    assert cfg["data"]["dir"] == "ade20k/toy" and "prompts" not in cfg
    axes = yaml.safe_load(paths[1].read_text())
    assert axes["numeric"]["mask_frac"]["bins"][0][0] == "small" and "vlm" not in axes
    with pytest.raises(SystemExit):
        common.write_class_files("toy", "toy", "segmentation", {}, repo=tmp_path)


def _o365(tmp_path, n_img, cat, every, prefix, id0):
    """A tiny Objects365-style annotation file and its images: the category in every
    `every`-th image (one crowd image among them)."""
    d = tmp_path / prefix
    (d / "patch0").mkdir(parents=True)
    images, anns, aid = [], [], 1
    for i in range(n_img):
        iid = id0 + i
        name = f"objects365_v1_{iid:08d}.jpg"
        Image.new("RGB", (40, 30), (i % 255, 0, 0)).save(d / "patch0" / name)
        images.append({"id": iid, "file_name": f"images/v1/patch0/{name}", "width": 40, "height": 30})
        if i % every == 0:
            anns.append({"id": aid, "image_id": iid, "category_id": cat, "bbox": [2, 3, 10, 8],
                         "area": 80, "iscrowd": 1 if i == 0 else 0})
            aid += 1
        anns.append({"id": aid, "image_id": iid, "category_id": 1, "bbox": [0, 0, 5, 5],
                     "area": 25, "iscrowd": 0})
        aid += 1
    p = tmp_path / f"{prefix}.json"
    p.write_text(json.dumps({"images": images, "annotations": anns}))
    return p, d


def test_objects365_build_with_dataset_annotator(tmp_path):
    tj, ti = _o365(tmp_path, 300, 42, 3, "train", 1)
    vj, vi = _o365(tmp_path, 90, 42, 3, "val", 10_000)
    train = objects365.load_annotations(tj, [42])
    val = objects365.load_annotations(vj, [42])
    pos_pool, neg_pool = objects365.pools(train, 42)
    assert 1 not in pos_pool and 1 not in neg_pool                     # the crowd image: neither
    out = tmp_path / "data" / "object365" / "toy"
    s = objects365.build(train, val, 42, "toy", "toy", [10, 20], out=out, images_train=ti,
                         images_val=vi, annotator="dataset", text=None, heldout_pos=15,
                         heldout_neg=45, link=True)
    assert s["folds"] == {10: 40, 20: 80} and s["heldout"]["positives"] == 15
    f10 = json.loads((out / "splits" / "fold_0010.json").read_text())
    g20 = json.loads((out / "splits" / "fold_0020_gt.json").read_text())
    assert set(f10) < {im["id"] for im in g20["images"]}
    pos20 = {a["image_id"] for a in g20["annotations"]}
    assert len(pos20) == 20
    for im in g20["images"]:
        label = out / "labels" / "val" / (Path(im["file_name"]).stem + ".txt")
        assert label.exists() == (im["id"] in pos20)
    spec = json.loads((out / "splits" / "heldout.json").read_text())
    assert spec["n_positive"] == 15 and spec["n_negative"] == 45
    cv = json.loads((out / "splits" / "cv_0010_cv0.json").read_text())
    assert len(cv["train"]) == 8 and len(cv["val"]) == 8


def test_objects365_derived_folds_from_fold_1000():
    images = [{"id": i, "file_name": f"{i}.jpg", "width": 9, "height": 9} for i in range(4000)]
    anns = [{"id": k + 1, "image_id": i, "category_id": 5, "bbox": [0, 0, 1, 1], "area": 1,
             "iscrowd": 0} for k, i in enumerate(range(1000))]
    gt = {"images": images, "annotations": anns, "categories": [{"id": 5, "name": "x"}]}
    d = objects365.derived_folds(gt, [50, 750])
    assert len(d[50][0]) == 200 and len(d[750][0]) == 3000
    assert [a["id"] for a in d[50][1]["annotations"]] == list(range(1, 51))


def test_imagefolder_build(tmp_path):
    for split, n in (("pool", 12), ("held", 4)):
        for c in ("B_cat", "A_dog"):
            (tmp_path / split / c).mkdir(parents=True)
            for i in range(n):
                Image.new("RGB", (8, 8)).save(tmp_path / split / c / f"{c}_{i}.jpg")
    out = tmp_path / "data" / "ds" / "toy"
    s = imagefolder.build(tmp_path / "pool", tmp_path / "held", out, "toy", [8, 20], link=True)
    assert s["classes"] == ["A dog", "B cat"] and s["heldout"] == 8
    val = json.loads((out / "splits" / "fold_0020.json").read_text())
    train = json.loads((out / "splits" / "fold_0020_train.json").read_text())
    assert len(val) == 20 and set(train) < set(val) and len(train) == 15
    for f, ci in val.items():
        link = out / "views" / "fold_0020" / "val" / ["A_dog", "B_cat"][ci] / f
        assert link.is_symlink() and link.resolve() == (out / "images" / "val" / f).resolve()
    held = (out / "splits" / "heldout.json").read_text()
    assert list(json.loads(held)) == sorted(json.loads(held))
    cv_val = [f for k in range(5)                       # the Real baseline's splits, by class
              for f in json.loads((out / "splits" / f"cv_0020_cv{k}.json").read_text())["val"]]
    assert sorted(cv_val) == sorted(val)


def test_imagefolder_clashing_names_get_prefixed(tmp_path):
    for c in ("a", "b"):
        for split in ("pool", "held"):
            (tmp_path / split / c).mkdir(parents=True)
            Image.new("RGB", (8, 8)).save(tmp_path / split / c / "img.jpg")
            Image.new("RGB", (8, 8)).save(tmp_path / split / c / f"{split}2.jpg")
    flat = imagefolder.flat_names(imagefolder.listing(tmp_path / "pool", ["a", "b"]),
                                  imagefolder.listing(tmp_path / "held", ["a", "b"]), dirs=["a", "b"])
    assert len(set(flat.values())) == len(flat) and flat[(0, "img.jpg")] == "a_img.jpg"
