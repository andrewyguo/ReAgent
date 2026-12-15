"""The property vocabulary, the VLM instrument prompt, composition, and the rho_R loader."""
from __future__ import annotations

import json

import pytest

from reagent import config as C
from reagent.properties import axes, composition, reference, vlm
from reagent.rundir import Run


def test_axes_order_exclusion_and_bins():
    active = axes.configure("detection", "fire_extinguisher", ["fe_color"])
    assert "fe_color" not in active and "fe_color" in axes.VLM_AXES
    assert axes.BOX_AXES == ["area_frac", "fg_brightness", "edge_prox", "fe_occlusion",
                             "fe_orientation", "fe_mount"]
    assert axes.IMAGE_AXES == ["noise_sigma", "sharpness", "mean_intensity", "megapixels", "aspect_ratio"]
    assert axes.bin_of("area_frac", 0.001) == "lt0.5pct" and axes.bin_of("area_frac", 0.9) == "gt5pct"
    assert axes.bin_of("sharpness", 5e9) == "sharp" and axes.bin_of("fe_mount", "nope") is None
    with pytest.raises(KeyError):
        axes.bin_of("fe_color", "red")
    with pytest.raises(ValueError):
        axes.configure("detection", "fire_extinguisher", ["no_such_axis"])


def test_instrument_prompt_names_the_class_plainly():
    axes.configure("detection", "helicopter", [])
    p = vlm.configure_instrument("helicopter")
    assert p.startswith("Look at this image, which shows a scene containing a helicopter.\n")
    assert "fold0" not in p
    assert '"helicopter_type_other"' in p or "free-text phrase" in p     # the free-text rider
    assert p.endswith('"helicopter_rotor": <value>}') or p.rstrip().endswith("}")


def test_numeric_summary_and_fractions():
    s = composition.numeric_summary({"area_frac": [0.1, 0.3, None, "x", 0.2, 0.4]})
    assert s["area_frac"]["n"] == 4 and s["area_frac"]["median"] == 0.25
    axes.configure("detection", "fire_extinguisher", [])
    c = composition.compose([({"megapixels": "gt1"}, [{"edge_prox": "near"}, {"edge_prox": "near"}])])
    assert c["n_images"] == 1 and c["n_boxes"] == 2
    assert c["distribution"]["edge_prox"] == {"touching": 0.0, "near": 1.0, "interior": 0.0}


class _Engine:
    instrument_tag = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4|ms2048"

    def ensure_loaded(self):
        return None


def test_val_reference_is_checked_against_the_instrument(tmp_path):
    run = Run(C.resolve("fire_extinguisher", 50), tmp_path / "run", tmp_path / "data")
    run.out.mkdir(parents=True)
    path = run.val_reference_path()
    path.parent.mkdir(parents=True)
    ref = {"instrument_version": "v4c", "vlm_instrument_tag": _Engine.instrument_tag, "n_images": 1,
           "n_boxes": 0, "images": {}, "boxes": [], "distributions": {"fe_color": {}, "area_frac": {}}}
    path.write_text(json.dumps(ref))
    got = reference.load_val_reference(run, _Engine())
    assert "fe_color" not in got["distributions"]               # excluded from reports
    assert json.loads(run.val_reference_link_path().read_text())["shared_path"] == str(path)
    ref["vlm_instrument_tag"] = "another|ms1024"
    path.write_text(json.dumps(ref))
    with pytest.raises(reference.ValReferenceMissing):
        reference.load_val_reference(run, _Engine())
