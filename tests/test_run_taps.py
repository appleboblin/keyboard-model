"""Runs keep their own copies of the tap config and layout (#61)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from keyboard_model import evaluate, predict
from keyboard_model.manifest import read_manifest, sha256_file
from keyboard_model.taps import load_layout, load_tap_config
from keyboard_model.train import load_run_config, run
from test_train import trained  # noqa: F401  (the tiny trained run, a fixture)

ROOT = Path(__file__).resolve().parents[1]
SHIPPED_TAPS = ROOT / "configs" / "taps.toml"
SHIPPED_LAYOUT = ROOT / "configs" / "layouts" / "qwerty.toml"
REFITTED_TAPS = ROOT / "tests" / "data" / "taps-guessed.toml"


@pytest.fixture
def taps_run(trained, tmp_path):  # noqa: F811
    source = tmp_path / "source"
    source.mkdir()
    source_taps = source / "taps.toml"
    source_layout = source / "layout.toml"
    shutil.copyfile(SHIPPED_TAPS, source_taps)
    shutil.copyfile(SHIPPED_LAYOUT, source_layout)

    template = (trained.parent / "tiny.toml").read_text(encoding="utf-8")
    assert str(SHIPPED_TAPS) in template
    assert str(SHIPPED_LAYOUT) in template
    text = template.replace(str(SHIPPED_TAPS), str(source_taps))
    text = text.replace(str(SHIPPED_LAYOUT), str(source_layout))
    text = text.replace('name = "tiny"', 'name = "taps-run"')
    text = text.replace("max_steps = 2", "max_steps = 1")
    config_path = tmp_path / "taps-run.toml"
    config_path.write_text(text, encoding="utf-8")

    run_dir = tmp_path / "taps-run"
    assert (
        run(load_run_config(config_path), SimpleNamespace(run=run_dir, dry_run=False))
        == 0
    )
    return {
        "run": run_dir,
        "source_taps": source_taps,
        "source_layout": source_layout,
        "original_taps_text": source_taps.read_text(encoding="utf-8"),
        "original_layout_text": source_layout.read_text(encoding="utf-8"),
        "original_taps": load_tap_config(source_taps),
        "original_layout": load_layout(source_layout),
    }


def _evaluate(run_dir: Path):
    loaded = evaluate.load_run(run_dir, device="cpu")
    report = evaluate.evaluate_checkpoint(
        loaded.model,
        loaded.tokenizer,
        loaded.examples,
        loaded.layout,
        loaded.tap_config,
        torch.device("cpu"),
        words=8,
        batch=4,
        show=4,
    )
    return loaded, report


def test_a_run_keeps_its_own_taps_after_the_shipped_files_change(taps_run):
    run_dir = taps_run["run"]
    manifest = read_manifest(run_dir / "manifest.json")
    taps_copy = run_dir / "taps.toml"
    layout_copy = run_dir / "layout.toml"
    assert taps_copy.read_text(encoding="utf-8") == taps_run["original_taps_text"]
    assert layout_copy.read_text(encoding="utf-8") == taps_run["original_layout_text"]
    assert Path(manifest["taps"]["config_path"]) == taps_copy
    assert Path(manifest["taps"]["config_source_path"]) == taps_run["source_taps"]
    assert Path(manifest["taps"]["layout_path"]) == layout_copy
    assert Path(manifest["taps"]["layout_source_path"]) == taps_run["source_layout"]
    assert manifest["taps"]["config_sha256"] == sha256_file(taps_copy)
    assert manifest["taps"]["layout_sha256"] == sha256_file(layout_copy)

    loaded, report = _evaluate(run_dir)
    assert loaded.tap_config == taps_run["original_taps"]
    assert loaded.layout == taps_run["original_layout"]
    samples = predict.sample(run_dir, device="cpu")

    # Simulate the shipped files being refitted after this run trained.
    shutil.copyfile(REFITTED_TAPS, taps_run["source_taps"])
    taps_run["source_layout"].write_text(
        taps_run["original_layout_text"].replace(
            'name = "qwerty"', 'name = "refitted"'
        ),
        encoding="utf-8",
    )
    assert sha256_file(taps_run["source_taps"]) != manifest["taps"]["config_sha256"]
    assert sha256_file(taps_run["source_layout"]) != manifest["taps"]["layout_sha256"]

    loaded_after, report_after = _evaluate(run_dir)
    assert loaded_after.tap_config == taps_run["original_taps"]
    assert loaded_after.layout == taps_run["original_layout"]
    assert report_after == report
    assert predict.sample(run_dir, device="cpu") == samples


def test_an_old_run_falls_back_to_the_source_paths_and_refuses_changes(
    taps_run, tmp_path
):
    old_run = tmp_path / "old-run"
    shutil.copytree(taps_run["run"], old_run)
    (old_run / "taps.toml").unlink()
    (old_run / "layout.toml").unlink()
    manifest = read_manifest(old_run / "manifest.json")
    manifest["taps"].pop("config_source_path", None)
    manifest["taps"].pop("layout_source_path", None)
    manifest["taps"]["config_path"] = str(taps_run["source_taps"])
    manifest["taps"]["layout_path"] = str(taps_run["source_layout"])
    manifest["taps"]["config_sha256"] = sha256_file(taps_run["source_taps"])
    manifest["taps"]["layout_sha256"] = sha256_file(taps_run["source_layout"])
    manifest["config"]["resolved"]["tap_config_path"] = str(taps_run["source_taps"])
    manifest["config"]["resolved"]["layout_path"] = str(taps_run["source_layout"])
    manifest["config"]["raw"]["taps"]["config"] = "configs/taps.toml"
    manifest["config"]["raw"]["taps"]["layout"] = "configs/layouts/qwerty.toml"
    manifest["git"]["commit"] = "abc1234"
    (old_run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    loaded = evaluate.load_run(old_run, device="cpu")
    assert loaded.tap_config == taps_run["original_taps"]
    assert loaded.layout == taps_run["original_layout"]

    shutil.copyfile(REFITTED_TAPS, taps_run["source_taps"])
    with pytest.raises(RuntimeError, match="changed since the run trained: tap config") as error:
        evaluate.load_run(old_run, device="cpu")
    assert "git show abc1234:configs/taps.toml" in str(error.value)
    with pytest.raises(RuntimeError) as error:
        predict.sample(old_run, device="cpu")
    assert "git show abc1234:configs/taps.toml" in str(error.value)
