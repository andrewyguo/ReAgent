"""The data setup scripts' shared code (reagent/datasetup.py) and the shipped manifests."""
from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest
import yaml

from reagent import datasetup as S


def _tar(path, members):
    with tarfile.open(path, "w") as t:
        for name, data in members.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            t.addfile(ti, io.BytesIO(data))


def test_extract_takes_only_the_listed_members_and_refuses_escapes(tmp_path):
    _tar(tmp_path / "a.tar", {"images/val/a.jpg": b"A", "images/val/b.jpg": b"B", "other.txt": b"x"})
    out = tmp_path / "out"
    assert S.extract_tar(tmp_path / "a.tar", out, {"images/val/a.jpg"}) == 1
    assert (out / "images/val/a.jpg").read_bytes() == b"A" and not (out / "images/val/b.jpg").exists()
    with pytest.raises(SystemExit):
        S.extract_tar(tmp_path / "a.tar", out, {"images/val/missing.jpg"})
    _tar(tmp_path / "bad.tar", {"../evil.jpg": b"E"})
    with pytest.raises(SystemExit):
        S.extract_tar(tmp_path / "bad.tar", out, {"../evil.jpg"})


def test_verify_checks_size_and_sha256(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"abc")
    good = {"a.jpg": {"bytes": 3, "sha256": S.sha256(tmp_path / "a.jpg")}}
    S.verify(good, tmp_path, "test")
    with pytest.raises(SystemExit):
        S.verify({"a.jpg": {"bytes": 3, "sha256": "0" * 64}}, tmp_path, "test")


def test_index_tree_finds_files_by_name_in_any_layout(tmp_path):
    (tmp_path / "train/patch3").mkdir(parents=True)
    (tmp_path / "train/patch3/objects365_v1_00000001.jpg").write_bytes(b"x")
    (tmp_path / "train/patch3/objects365_v1_00000002.jpg").write_bytes(b"y")
    found = S.index_tree(tmp_path, {"objects365_v1_00000001.jpg", "objects365_v1_00000009.jpg"})
    assert list(found) == ["objects365_v1_00000001.jpg"]


@pytest.mark.parametrize("dataset,cls", [("object365", "helicopter"), ("ade20k", "chair"), ("oxford_pet", "pets10")])
def test_manifests_are_complete(dataset, cls):
    man = S.MANIFESTS / dataset / cls
    files = json.loads((man / "images.json").read_text())["files"]
    assert files and all(set(v) == {"bytes", "sha256"} for v in files.values())
    assert {r.split("/")[1] for r in files} == {"val", "heldout"}
    assert (man / "splits" / "heldout.json").is_file()
    for n in (50, 100, 250, 500):
        assert (man / "analysis" / f"fold_{n:04d}" / "val_reference.json").is_file()


def test_downloads_yaml_names_every_archive():
    d = yaml.safe_load(S.DOWNLOADS_YAML.read_text())
    assert set(d) == {"objects365", "ade20k_images", "oxford_pet_images"}
    assert d["objects365"]["url"].startswith("https://") and all(d["objects365"]["archives"].values())
    for section in ("ade20k_images", "oxford_pet_images"):
        assert d[section]["url"].startswith("https://") and d[section]["bytes"]


@pytest.mark.parametrize("cls", ["chair", "lamp", "painting"])
def test_shipped_masks_are_the_listed_ones(cls, tmp_path):
    man = S.MANIFESTS / "ade20k" / cls
    files = S.load_json(man / "masks.json")["files"]
    with tarfile.open(man / "masks.tar.gz") as tar:
        assert sorted(tar.getnames()) == sorted(files)
    assert S.extract_tar(man / "masks.tar.gz", tmp_path, set(files)) == len(files)
    S.verify(files, tmp_path, f"{cls} masks")
    images = S.load_json(man / "images.json")["files"]
    assert {Path(r).stem for r in files} == {Path(r).stem for r in images}


def test_regenerate_masks_runs_sam3_on_positives_only(tmp_path):
    import importlib.util

    import numpy as np
    from PIL import Image
    spec = importlib.util.spec_from_file_location("setup_ade20k", S.REPO / "data" / "setup_ade20k.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    dst = tmp_path / "chair"
    (dst / "splits").mkdir(parents=True)
    (dst / "splits/fold_0050.json").write_text(json.dumps([{"id": "ADE_train_1", "label": "positive"},
                                                          {"id": "ADE_train_2", "label": "negative"}]))
    (dst / "splits/heldout.json").write_text(json.dumps([{"id": "ADE_val_1", "label": "positive"}]))
    (dst / "splits/cv_0050_cv0.json").write_text(json.dumps({"train": [], "val": []}))
    for split, stem in (("val", "ADE_train_1"), ("val", "ADE_train_2"), ("heldout", "ADE_val_1")):
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (6, 4)).save(dst / "images" / split / f"{stem}.jpg")

    class FakeSAM3:
        calls, unloaded = [], False

        def annotate(self, image, cfg, text):
            self.calls.append((Path(image).name, cfg["threshold"], text))
            return {"mask_png": b"MASK"}

        def unload(self):
            FakeSAM3.unloaded = True

    masks = {f"labels/{s}/{m}.png": {} for s, m in (("val", "ADE_train_1"), ("val", "ADE_train_2"),
                                                     ("heldout", "ADE_val_1"))}
    seg = FakeSAM3()
    assert mod.regenerate_masks("chair", dst, masks, segmenter=seg) == 0
    assert sorted(c[0] for c in seg.calls) == ["ADE_train_1.jpg", "ADE_val_1.jpg"]
    assert all(c[1] == 0.5 and c[2] == "chair" for c in seg.calls) and FakeSAM3.unloaded
    assert (dst / "labels/val/ADE_train_1.png").read_bytes() == b"MASK"
    neg = np.array(Image.open(dst / "labels/val/ADE_train_2.png"))
    assert neg.shape == (4, 6) and not neg.any()


def test_fetch_retries_a_failed_download(tmp_path, monkeypatch):
    """A transient network error (DNS, a dropped connection) is retried; the last failure exits
    with a clear message instead of a traceback."""
    import urllib.error
    calls = []

    def flaky(url, name, part, expected):
        calls.append(url)
        if len(calls) < 3:
            raise urllib.error.URLError("Name or service not known")
        part.write_bytes(b"x" * 4)

    monkeypatch.setattr(S, "_download", flaky)
    monkeypatch.setattr(S, "DOWNLOAD_RETRY_S", 0)
    entry = {"file": "a.zip", "url": "https://example.org/a.zip", "bytes": 4}
    assert S.fetch(entry, tmp_path / "dl").read_bytes() == b"xxxx" and len(calls) == 3

    def down(url, name, part, expected):
        raise urllib.error.URLError("Name or service not known")

    monkeypatch.setattr(S, "_download", down)
    with pytest.raises(SystemExit, match="failed 3 times"):
        S.fetch({"file": "b.zip", "url": "https://example.org/b.zip", "bytes": 4}, tmp_path / "dl")


# ---------------------------------------------------------------- Objects365: download, take ours, delete
def test_every_objects365_image_has_one_archive():
    man = S.MANIFESTS / "object365"
    archives = S.load_json(man / "archives.json")
    listed = [n for names in archives.values() for n in names]
    assert len(listed) == len(set(listed)) and set(archives) == set(S.downloads()["objects365"]["archives"])
    where = {n: a.split("/")[0] for a, names in archives.items() for n in names}
    used = set()
    for cls in ("fire_extinguisher", "helicopter", "saxophone"):
        for rel in S.load_json(man / cls / "images.json")["files"]:
            split, name = rel.split("/")[1:]
            assert where[name] == {"val": "train", "heldout": "val"}[split]
            used.add(name)
    assert used == set(listed)


@pytest.fixture
def objects365(tmp_path):
    """A small Objects365: two classes that share an image, two official archives on a local server
    that can drop a connection, and the repo's setup script pointed at them."""
    import functools
    import hashlib
    import http.server
    import os
    import shutil
    import subprocess
    import sys
    import threading

    repo, web = tmp_path / "repo", tmp_path / "web"
    content = {f"objects365_v1_{i:08d}.jpg": bytes([i]) * 5000 for i in range(1, 7)}
    uses = {"fire_extinguisher": {"val": [1, 2], "heldout": [5]}, "helicopter": {"val": [2, 3], "heldout": [5]}}
    archives = {"train/patch0": [1, 2, 3, 4], "val/images/v1/patch0": [5, 6]}
    name = "objects365_v1_{:08d}.jpg".format
    shutil.copytree(S.REPO / "reagent", repo / "reagent", ignore=shutil.ignore_patterns("assets", "__pycache__"))
    man = repo / "data/manifests/object365"
    for cls, splits in uses.items():
        (man / cls / "splits").mkdir(parents=True)
        (man / cls / "labels.json").write_text(json.dumps({"labels/val/x.txt": "0 .5 .5 .1 .1\n"}))
        (man / cls / "images.json").write_text(json.dumps({"files": {
            f"images/{s}/{name(i)}": {"bytes": 5000, "sha256": hashlib.sha256(content[name(i)]).hexdigest()}
            for s, ids in splits.items() for i in ids}}))
    (man / "archives.json").write_text(json.dumps({a: [name(i) for i in ids if i not in (4, 6)]
                                                   for a, ids in archives.items()}))
    sizes = {}
    for a, ids in archives.items():
        path = web / f"{a}.tar.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(path, "w:gz", compresslevel=0) as t:
            for i in ids:
                ti = tarfile.TarInfo(f"{a.rsplit('/', 1)[1]}/{name(i)}")
                ti.size = 5000
                t.addfile(ti, io.BytesIO(content[name(i)]))
        sizes[a] = path.stat().st_size
    (repo / "data/downloads.yaml").write_text(yaml.safe_dump({"objects365": {"url": "http://unused", "archives": sizes}}))
    shutil.copyfile(S.REPO / "data/setup_objects365.py", repo / "data/setup_objects365.py")

    class Handler(http.server.BaseHTTPRequestHandler):
        requests, drop = [], set()             # drop: paths whose next answer stops half way

        def do_GET(self):
            data = (web / self.path.lstrip("/")).read_bytes()
            start = int((self.headers.get("Range") or "bytes=0-").split("=")[1].rstrip("-"))
            Handler.requests.append((self.path, start))
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(data) - start))
            self.end_headers()
            body = data[start:]
            if self.path in Handler.drop:
                Handler.drop.discard(self.path)
                body = body[:len(body) // 2]
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def run(*args):
        code = ("import runpy, sys; sys.path.insert(0, sys.argv[1]); import reagent.datasetup as S; "
                "S.DOWNLOAD_RETRY_S = 0; sys.argv = sys.argv[2:]; runpy.run_path(sys.argv[0], run_name='__main__')")
        return subprocess.run([sys.executable, "-c", code, str(repo), str(repo / "data/setup_objects365.py"),
                               "--data-root", str(tmp_path / "data"), "--classes", "fire_extinguisher,helicopter",
                               "--url-base", f"http://127.0.0.1:{server.server_port}", *args],
                              capture_output=True, text=True, timeout=120, env={**os.environ, "PYTHONPATH": ""})

    yield functools.partial(run), Handler, tmp_path / "data", man, content
    server.shutdown()


def test_objects365_takes_our_images_and_deletes_the_archives(objects365):
    run, web, data, _, content = objects365
    r = run()
    assert r.returncode == 0, r.stderr
    got = sorted(str(p.relative_to(data / "object365")) for p in (data / "object365").rglob("images/*/*"))
    name = "objects365_v1_{:08d}.jpg".format
    assert got == sorted([f"fire_extinguisher/images/val/{name(1)}", f"fire_extinguisher/images/val/{name(2)}",
                          f"fire_extinguisher/images/heldout/{name(5)}", f"helicopter/images/val/{name(2)}",
                          f"helicopter/images/val/{name(3)}", f"helicopter/images/heldout/{name(5)}"])
    assert all((data / "object365" / g).read_bytes() == content[Path(g).name] for g in got)
    assert not list((data / "downloads").iterdir()) and len(web.requests) == 2
    # run again: nothing to download. One image gone: only its archive.
    assert run().returncode == 0 and len(web.requests) == 2
    (data / "object365/helicopter/images/heldout" / name(5)).unlink()
    assert run().returncode == 0 and [p for p, _ in web.requests[2:]] == ["/val/images/v1/patch0.tar.gz"]


def test_objects365_download_goes_on_after_a_dropped_connection(objects365):
    run, web, data, _, _ = objects365
    web.drop.add("/train/patch0.tar.gz")
    r = run("--jobs", "1")
    assert r.returncode == 0, r.stderr
    starts = [s for p, s in web.requests if p == "/train/patch0.tar.gz"]
    assert starts[0] == 0 and len(starts) == 2 and starts[1] > 0 and "the connection closed after" in r.stdout


@pytest.mark.parametrize("change,message", [("sha256", "differs from the image we list"),
                                            ("missing", "lacks 1 images"), ("damaged", "is damaged")])
def test_objects365_finishes_the_rest_and_reports_a_bad_image_or_archive(objects365, change, message):
    run, web, data, man, _ = objects365
    if change == "sha256":
        f = man / "helicopter/images.json"
        d = json.loads(f.read_text())
        d["files"]["images/val/objects365_v1_00000003.jpg"]["sha256"] = "0" * 64
        f.write_text(json.dumps(d))
    elif change == "missing":
        f = man / "archives.json"
        d = json.loads(f.read_text())
        d["train/patch0"].append("objects365_v1_00000005.jpg")
        d["val/images/v1/patch0"] = []
        f.write_text(json.dumps(d))
    else:
        f = data.parent / "web/train/patch0.tar.gz"
        good = f.read_bytes()
        f.write_bytes(good[:200] + bytes(len(good) - 200))          # the right size, the wrong bytes
    r = run("--jobs", "1")
    assert r.returncode == 1 and message in r.stderr and "Run the same command again" in r.stderr
    assert "Traceback" not in r.stderr and not list((data / "downloads").iterdir())
    have = {p.name[-5] for p in (data / "object365").rglob("images/*/*")}
    assert have == {"sha256": set("125"), "missing": set("123"), "damaged": set("5")}[change]
    if change == "damaged":                                         # the rerun gets only that archive
        f.write_bytes(good)
        n = len(web.requests)
        assert run().returncode == 0 and [p for p, _ in web.requests[n:]] == ["/train/patch0.tar.gz"]
