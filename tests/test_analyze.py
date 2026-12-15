"""scripts/analyze.py and reagent/analysis/: the style instruments' prompts and parsing, the answer
cache and the strict retry, the classification rho_R on a tiny data root, the probe trainer, and the
CLI's refusal to overwrite. (The comparison with the paper's builders needs the paper's files and
is not part of these tests.)"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from reagent import config as C
from reagent.analysis import rho, style
from reagent.properties.vlm import STRICT_RETRY_SUFFIX
from reagent.rundir import Run

REPO = Path(__file__).resolve().parent.parent
CLASSES = ["Abyssinian", "American Bulldog", "Bengal", "Birman", "Bombay", "Havanese", "Maine Coon",
           "Russian Blue", "Shiba Inu", "Sphynx"]


def _pets(tmp_path):
    d = tmp_path / "data" / "oxford_pet" / "pets10"
    (d / "splits").mkdir(parents=True)
    (d / "images" / "val").mkdir(parents=True)
    (d / "classes.json").write_text(json.dumps(CLASSES))
    rng = np.random.default_rng(0)
    val = {}
    for k in (0, 3):
        for i in range(2):
            name = f"{CLASSES[k].replace(' ', '_')}_{i}.jpg"
            Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)).save(
                d / "images" / "val" / name, quality=90)
            val[name] = k
    (d / "splits" / "fold_0050.json").write_text(json.dumps(val))
    return tmp_path / "data"


class StubEngine:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.model_id = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"
        self.instrument_tag = f"{self.model_id}|ms2048"
        self.max_new_tokens = 400
        self.max_parallel = 1

    def ensure_loaded(self):
        return None

    def ask(self, image_paths, text, max_new_tokens=None):
        self.calls.append((text, max_new_tokens))
        return self.replies.pop(0)


def test_the_capture_prompt_names_the_class_and_asks_eight_things():
    p = style.capture_prompt("fire extinguisher")
    assert p.startswith("Look at this photograph, which contains at least one fire extinguisher.")
    assert "Do not describe the fire extinguisher" in p
    assert all(f"\n{i}. " in p for i in range(1, 9))
    assert p.endswith('"style_prompt": <string>, "style_notes": <string>}')
    assert '"degradation": [<value>, ...]' in p


def test_the_classification_prompt_has_its_vocabulary_and_no_class():
    p = style.cls_prompt()
    assert "{capture_device}" not in p and "['dslr', 'smartphone', 'compact', 'webcam']" in p
    assert "pets" not in p.lower()


def test_capture_answers_are_coerced_as_the_paper_coerced_them():
    inst = style.load_instrument(style.CAPTURE)
    raw = json.dumps({"capture_device": "dslr", "degradation": ["bogus", "noise", "noise"],
                      "lighting_render": "neon", "style_prompt": "  " + "x" * 400,
                      "style_notes": 3})
    a = style.parse_capture("Sure: " + raw, inst)
    assert a["capture_device"] == "dslr" and a["lighting_render"] is None
    assert a["degradation"] == ["noise"] and len(a["style_prompt"]) == 300 and a["style_notes"] == ""
    assert style.parse_capture(json.dumps({"degradation": []}), inst)["degradation"] == ["clean"]
    assert style.parse_capture("no json here", inst) is None


def test_classification_answers_drop_out_of_vocabulary_facets():
    inst = style.load_instrument(style.CLS)
    a = style.parse_cls(json.dumps({"capture_device": "DSLR", "degradation": "noise",
                                    "lighting_render": "neon", "style_prompt": " Dim photo of "}), inst)
    assert a == {"capture_device": "dslr", "degradation": ["noise"], "style_prompt": "Dim photo of"}
    assert style.parse_cls("{}", inst) is None and style.parse_cls("nope", inst) is None


def test_the_capture_instrument_retries_once_and_caches_only_answers(tmp_path):
    inst = style.load_instrument(style.CAPTURE)
    img = tmp_path / "a.jpg"
    Image.new("RGB", (8, 8)).save(img)
    good = json.dumps({"capture_device": "compact", "degradation": ["clean"]})
    eng = StubEngine(["not json", good])
    a = style.measure(eng, inst, "PROMPT", tmp_path / "cache", img)
    assert a["capture_device"] == "compact"
    assert eng.calls == [("PROMPT", None), ("PROMPT" + STRICT_RETRY_SUFFIX, 600)]
    assert style.measure(StubEngine([]), inst, "PROMPT", tmp_path / "cache", img) == a   # cached
    bad = StubEngine(["x", "y"])
    assert style.measure(bad, inst, "OTHER", tmp_path / "cache", img) is None
    assert len(bad.calls) == 2
    assert style.measure(StubEngine(["z", good]), inst, "OTHER", tmp_path / "cache", img) is not None


def test_the_classification_instrument_does_not_retry(tmp_path):
    inst = style.load_instrument(style.CLS)
    img = tmp_path / "a.jpg"
    Image.new("RGB", (8, 8)).save(img)
    eng = StubEngine(["not json"])
    assert style.measure(eng, inst, "P", tmp_path / "cache", img) is None and len(eng.calls) == 1


def test_every_box_or_positive_is_asked():
    assert rho._vlm_subset([5, 1, 3]) == [1, 3, 5]


def test_classification_rho_r_lists_every_val_image_sorted(tmp_path):
    data = _pets(tmp_path)
    run = Run(C.resolve("pets10", 50), tmp_path / "run", data)
    ref = rho.build_classification(run)
    assert list(ref["images"]) == sorted(json.loads(run.val_selection_path().read_text()))
    assert ref["instrument_version"] == "cls1" and ref["n_images"] == 4
    im = ref["images"]["Birman_0.jpg"]
    assert im["true"] == 3 and im["width"] == 64 and im["height"] == 48
    assert set(ref["distributions"]) and "vlm_instrument_tag" not in ref


def test_the_probe_recipe_is_seeded_and_fits_separable_features():
    torch = pytest.importorskip("torch")
    from reagent.analysis import probe
    g = torch.Generator().manual_seed(0)
    X = torch.cat([torch.randn(20, 16, generator=g) + 3, torch.randn(20, 16, generator=g) - 3])
    y = torch.tensor([0] * 20 + [1] * 20)
    W1, b1 = probe.fit(X, y, 2, steps=200)
    W2, b2 = probe.fit(X, y, 2, steps=200)
    assert torch.equal(W1, W2) and torch.equal(b1, b2)
    assert probe.accuracy(W1, b1, X, y) == 1.0


def _analyze():
    spec = importlib.util.spec_from_file_location("analyze", REPO / "scripts" / "analyze.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_cli_leaves_an_existing_file_alone_without_force(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("REAGENT_CACHE", str(tmp_path / "cache"))
    data = _pets(tmp_path)
    cli = _analyze()
    assert cli.main(["--class", "pets10", "--real-n", "50", "--what", "nope"]) == 2
    args = ["--class", "pets10", "--real-n", "50", "--what", "rho,blockiness", "--data-root", str(data)]
    assert cli.main(args) == 0
    out = data / "oxford_pet" / "pets10" / "analysis" / "fold_0050"
    assert (out / "val_reference.json").exists() and (out / "blockiness" / "val.json").exists()
    (out / "val_reference.json").write_text("{}")
    assert cli.main(args) == 0
    assert (out / "val_reference.json").read_text() == "{}"
    assert "left alone" in capsys.readouterr().out
    assert cli.main(args + ["--force"]) == 0
    assert json.loads((out / "val_reference.json").read_text())["n_images"] == 4
    assert cli.main(["--class", "pets10", "--real-n", "100", "--data-root", str(data)]) == 1
