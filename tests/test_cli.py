"""scripts/run.py: resolving, printing and recording a run's configuration."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_cli", ROOT / "scripts" / "run.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def test_print_config(capsys):
    assert cli.main(["--class", "helicopter", "--real-n", "50", "--ablate", "no_df,no_if",
                     "--print-config"]) == 0
    cfg = yaml.safe_load(capsys.readouterr().out)
    assert cfg["feedback"]["distribution"] is False and cfg["run"]["ablations"] == ["no_df", "no_if"]


def test_dry_run_records_the_config_and_refuses_changes(tmp_path):
    out = tmp_path / "runs" / "fe"
    assert cli.main(["--class", "fire_extinguisher", "--real-n", "50", "--out", str(out), "--dry-run"]) == 0
    assert yaml.safe_load((out / "config.yaml").read_text())["run"]["seed_key"] == "fire_extinguisher/fold0050_r0"
    assert cli.main(["--class", "fire_extinguisher", "--real-n", "50", "--out", str(out), "--dry-run"]) == 0
    assert cli.main(["--class", "fire_extinguisher", "--real-n", "50", "--out", str(out), "--dry-run",
                     "--set", "prompts.top_p=0.5"]) == 2


def test_bad_arguments_exit_2():
    assert cli.main(["--class", "nope", "--real-n", "50", "--print-config"]) == 2
    assert cli.main(["--class", "saxophone", "--real-n", "50", "--ablate", "no_such", "--print-config"]) == 2
