"""Training-loop and export-layout tests, run on the CPU with a tiny model."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from keyboard_model.config import load_config
from keyboard_model.download import build
from keyboard_model.export import run_export, write_hf_directory
from keyboard_model.manifest import read_manifest
from keyboard_model.tokenizer import train

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("train")
    build(
        load_config(FIXTURES / "mix-test.toml"),
        data_dir,
        scale=1.0,
        max_shard_bytes=4096,
    )
    tokenizer_dir = data_dir / "tokenizer"
    train(
        data_dir,
        tokenizer_dir,
        vocab_size=512,
        sample_bytes=1_000_000,
        seed=1234,
    )

    run_dir = tmp_path_factory.mktemp("run") / "tiny"
    config_path = run_dir.parent / "tiny.toml"
    config_path.write_text(
        f"""
name = "tiny"
seed = 1234

[data]
path = "{data_dir}"
tokenizer = "{tokenizer_dir}"
typed_share = 0.5
context_tokens = 8
max_taps = 8
max_target_tokens = 6
val_fraction = 0.5

[taps]
config = "{ROOT / 'configs' / 'taps.toml'}"
layout = "{ROOT / 'configs' / 'layouts' / 'qwerty.toml'}"

[model]
vocab_size = 512
hidden_size = 256
intermediate_size = 512
num_hidden_layers = 1
num_attention_heads = 4
num_key_value_heads = 4
max_position_embeddings = 64
rms_norm_eps = 0.00001
rope_theta = 10000.0

[training]
batch_size = 4
learning_rate = 0.002
min_learning_rate = 0.0002
weight_decay = 0.1
warmup_steps = 1
grad_clip = 1.0
max_steps = 2
log_every = 1
eval_every = 1
eval_batches = 1
eval_batch_size = 2
checkpoint_every = 1
device = "cpu"
dtype = "bfloat16"
""",
        encoding="utf-8",
    )
    from keyboard_model.train import load_run_config, run

    result = run(
        load_run_config(config_path),
        SimpleNamespace(run=run_dir, dry_run=False),
    )
    assert result == 0
    return run_dir


def test_the_tiny_run_finishes_and_writes_a_manifest(trained):
    manifest = read_manifest(trained / "manifest.json")
    assert manifest["status"] == "finished"
    assert manifest["training"]["steps"] == 2
    assert manifest["training"]["input_tokens"] > 0
    assert manifest["training"]["target_tokens"] > 0
    assert manifest["training"]["final_validation"]["next"] is not None
    assert (trained / "step-000001.pt").is_file()
    assert (trained / "final.pt").is_file()
    assert len(manifest["checkpoints"]) >= 2
    assert manifest["data"]["words"] > 0
    assert manifest["tokenizer"]["model_sha256"]
    assert manifest["taps"]["settings"]["blend_k"] == 4
    assert manifest["config"]["raw"]["training"]["dtype"] == "bfloat16"
    # CPU autocast is off, so the run trained in float32 and says so.
    assert manifest["config"]["resolved"]["dtype"] == "float32"
    assert manifest["config"]["resolved"]["dtype_requested"] == "bfloat16"
    assert manifest["git"]["commit"]
    history = manifest["training"]["history"]
    assert any("train_loss" in entry for entry in history)
    assert any("validation" in entry for entry in history)


def test_the_checkpoint_keeps_the_model_shape_and_config(trained):
    payload = torch.load(trained / "final.pt", map_location="cpu", weights_only=False)
    assert payload["model_config"]["hidden_size"] == 256
    assert payload["step"] == 2
    assert "model.layers.0.self_attn.q_proj.weight" in payload["model"]
    assert payload["tokenizer"]["letter_token_ids"]


def test_export_writes_the_hugging_face_layout(trained):
    manifest = read_manifest(trained / "manifest.json")
    payload = torch.load(trained / "final.pt", map_location="cpu", weights_only=False)
    hf_dir = write_hf_directory(
        trained,
        payload,
        Path(manifest["tokenizer"]["path"]),
        manifest["taps"]["settings"],
    )
    config = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    assert config["architectures"] == ["LlamaForCausalLM"]
    assert config["vocab_size"] == 512
    assert config["hidden_size"] == 256
    assert (hf_dir / "tokenizer.model").is_file()
    taps = json.loads((hf_dir / "taps.json").read_text(encoding="utf-8"))
    assert taps["blend_k"] == 4
    assert len(taps["letter_token_ids"]) == 26
    tokenizer_config = json.loads(
        (hf_dir / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    special = {
        entry["content"]: int(token_id)
        for token_id, entry in tokenizer_config["added_tokens_decoder"].items()
        if entry["special"]
    }
    assert special["<typed_start>"] == taps["typed_start_id"]
    assert special["<typed_end>"] == taps["typed_end_id"]
    assert "<swipe>" in special
    weights = load_file(str(hf_dir / "model.safetensors"))
    assert weights["model.embed_tokens.weight"].dtype == torch.float16
    assert "lm_head.weight" in weights

    with pytest.raises(FileExistsError):
        write_hf_directory(
            trained,
            payload,
            Path(manifest["tokenizer"]["path"]),
            manifest["taps"]["settings"],
        )


@pytest.mark.skipif(
    not os.environ.get("LLAMA_CPP_SRC") or shutil.which("llama-completion") is None,
    reason="llama.cpp conversion tools are not in this environment",
)
def test_export_builds_a_q6_k_gguf_llama_cpp_can_load(trained):
    pytest.importorskip("transformers")
    shutil.rmtree(trained / "hf", ignore_errors=True)
    export = run_export(
        trained, llama_cpp_src=Path(os.environ["LLAMA_CPP_SRC"])
    )
    gguf = Path(export["conversion"]["gguf"]["path"])
    assert gguf.is_file()
    assert gguf.stat().st_size > 0
    assert export["conversion"]["gguf"]["quantization"] == "Q6_K"
    # llama.cpp must read each marker as one token, as in training.
    tokens = subprocess.run(
        ["llama-tokenize", "-m", str(gguf), "-p", "<typed_start><typed_end>", "--ids", "--log-disable"],
        capture_output=True, text=True, check=True,
    ).stdout
    manifest = read_manifest(trained / "manifest.json")
    ids = [manifest["tokenizer"]["typed_start_id"], manifest["tokenizer"]["typed_end_id"]]
    assert tokens.strip().endswith(f"{ids[0]}, {ids[1]}]"), tokens
    # Byte fallback: text outside the vocabulary must tokenize, not abort.
    for text in ("hello\nworld", "🇬🇧"):
        result = subprocess.run(
            ["llama-tokenize", "-m", str(gguf), "-p", text, "--ids", "--log-disable"],
            capture_output=True, text=True,
        )
        assert result.returncode == 0, (text, result.stderr[-2000:])
        assert result.stdout.strip().startswith("[")
    assert export["conversion"]["f16"]["bytes"] > 0
    assert len(export["llama_cli_checks"]) == 5
    assert all(check["returncode"] == 0 for check in export["llama_cli_checks"])
    assert export["llama_cli_load"] is None or (
        export["llama_cli_load"]["returncode"] == 0
    )
    samples = json.loads((trained / "samples.json").read_text(encoding="utf-8"))
    assert len(samples["next_word"]) == 5
    assert len(samples["typo"]) == 5


def _resume_config(trained, **changes):
    from keyboard_model.train import load_run_config

    return replace(load_run_config(trained.parent / "tiny.toml"), **changes)


def _stopping_save(real, step, event):
    """Save as usual, then ask the loop to stop after this checkpoint."""

    def save_then_stop(*args, **kwargs):
        saved = real(*args, **kwargs)
        if saved["step"] == step:
            event.set()
        return saved

    return save_then_stop


def test_a_resumed_run_matches_the_uninterrupted_run(trained, tmp_path, monkeypatch):
    """N steps in one go, against N/2 then a stop and a resume to N."""
    import keyboard_model.train as training

    config = _resume_config(
        trained,
        max_steps=4,
        eval_every=0,
        checkpoint_every=1,
        checkpoint_minutes=0.0,
        checkpoint_keep=3,
        log_every=1,
    )
    full = tmp_path / "full"
    assert training.run(config, SimpleNamespace(run=full, dry_run=False)) == 0

    split = tmp_path / "split"
    stop = threading.Event()
    real = training.save_checkpoint
    monkeypatch.setattr(
        training, "save_checkpoint", _stopping_save(real, 2, stop)
    )
    assert (
        training.run(config, SimpleNamespace(run=split, dry_run=False), stop=stop)
        == 0
    )
    stopped = read_manifest(split / "manifest.json")
    assert stopped["status"] == "stopped"
    assert stopped["training"]["steps"] == 2

    monkeypatch.setattr(training, "save_checkpoint", real)
    assert (
        training.run(
            config, SimpleNamespace(run=split, dry_run=False, resume=True)
        )
        == 0
    )
    resumed = read_manifest(split / "manifest.json")
    assert resumed["status"] == "finished"
    assert resumed["training"]["steps"] == 4
    assert len(resumed["resumes"]) == 1
    assert resumed["resumes"][0]["step"] == 2

    full_payload = torch.load(full / "final.pt", map_location="cpu", weights_only=False)
    split_payload = torch.load(split / "final.pt", map_location="cpu", weights_only=False)
    assert full_payload["step"] == split_payload["step"] == 4
    for name, tensor in full_payload["model"].items():
        assert torch.equal(tensor, split_payload["model"][name]), name
    for key, state in full_payload["optimizer"]["state"].items():
        for name, value in state.items():
            other = split_payload["optimizer"]["state"][key][name]
            if isinstance(value, torch.Tensor):
                assert torch.equal(value, other), f"optimizer {key}.{name}"
            else:
                assert value == other, f"optimizer {key}.{name}"

    def rates(manifest):
        return [
            entry["learning_rate"]
            for entry in manifest["training"]["history"]
            if "learning_rate" in entry
        ]

    assert rates(resumed) == rates(read_manifest(full / "manifest.json"))


def test_resume_can_start_from_a_best_checkpoint(trained, tmp_path, monkeypatch):
    """best.pt can be newer than the last step file."""
    import keyboard_model.train as training

    config = _resume_config(
        trained,
        max_steps=4,
        eval_every=1,
        checkpoint_every=10,
        checkpoint_minutes=0.0,
        checkpoint_keep=3,
        log_every=1,
    )
    full = tmp_path / "best-full"
    assert training.run(config, SimpleNamespace(run=full, dry_run=False)) == 0

    split = tmp_path / "best-split"
    stop = threading.Event()
    real = training.save_checkpoint
    monkeypatch.setattr(
        training, "save_checkpoint", _stopping_save(real, 2, stop)
    )
    assert (
        training.run(config, SimpleNamespace(run=split, dry_run=False), stop=stop)
        == 0
    )
    assert (split / "best.pt").is_file()
    assert training.latest_checkpoint(split).name == "best.pt"
    stop.clear()
    monkeypatch.setattr(training, "save_checkpoint", real)
    assert (
        training.run(
            config, SimpleNamespace(run=split, dry_run=False, resume=True), stop=stop
        )
        == 0
    )
    resumed = read_manifest(split / "manifest.json")
    assert resumed["status"] == "finished"
    assert Path(resumed["resumes"][0]["checkpoint"]).name == "best.pt"
    full_payload = torch.load(full / "final.pt", map_location="cpu", weights_only=False)
    split_payload = torch.load(split / "final.pt", map_location="cpu", weights_only=False)
    for name, tensor in full_payload["model"].items():
        assert torch.equal(tensor, split_payload["model"][name]), name


def test_resume_refuses_settings_that_changed(trained, tmp_path, monkeypatch):
    import keyboard_model.train as training

    config = _resume_config(
        trained,
        max_steps=4,
        eval_every=0,
        checkpoint_every=1,
        checkpoint_minutes=0.0,
        checkpoint_keep=3,
        log_every=1,
    )
    run_dir = tmp_path / "changed"
    stop = threading.Event()
    real = training.save_checkpoint
    monkeypatch.setattr(
        training, "save_checkpoint", _stopping_save(real, 2, stop)
    )
    assert (
        training.run(config, SimpleNamespace(run=run_dir, dry_run=False), stop=stop)
        == 0
    )
    monkeypatch.setattr(training, "save_checkpoint", real)
    changed = replace(config, learning_rate=config.learning_rate * 2)
    with pytest.raises(ValueError, match="different settings: learning_rate"):
        training.run(
            changed, SimpleNamespace(run=run_dir, dry_run=False, resume=True)
        )


def test_old_checkpoints_are_pruned_and_the_best_is_kept(trained, tmp_path):
    import keyboard_model.train as training

    config = _resume_config(
        trained,
        max_steps=6,
        eval_every=1,
        checkpoint_every=1,
        checkpoint_minutes=0.0,
        checkpoint_keep=3,
        log_every=1,
    )
    run_dir = tmp_path / "pruned"
    assert training.run(config, SimpleNamespace(run=run_dir, dry_run=False)) == 0

    steps = sorted(path.name for path in run_dir.glob("step-*.pt"))
    assert steps == ["step-000004.pt", "step-000005.pt", "step-000006.pt"]
    assert (run_dir / "best.pt").is_file()
    manifest = read_manifest(run_dir / "manifest.json")
    assert all(
        Path(checkpoint["path"]).is_file()
        for checkpoint in manifest["checkpoints"]
    )
    assert len({checkpoint["path"] for checkpoint in manifest["checkpoints"]}) == len(
        manifest["checkpoints"]
    )
    scores = [
        entry["validation"]["next"]
        for entry in manifest["training"]["history"]
        if entry.get("validation") and entry["validation"]["next"] is not None
    ]
    best_score = min(scores)
    best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    assert best["validation"]["next"] == pytest.approx(best_score)
    assert manifest["best"]["score"] == pytest.approx(best_score)
    best_steps = [
        entry["step"]
        for entry in manifest["training"]["history"]
        if entry.get("validation")
        and entry["validation"]["next"] == pytest.approx(best_score)
    ]
    assert best["step"] in best_steps


def test_checkpoints_can_be_timed_instead_of_every_n_steps(trained, tmp_path):
    import keyboard_model.train as training

    config = _resume_config(
        trained,
        max_steps=300,
        eval_every=0,
        checkpoint_every=0,
        checkpoint_minutes=0.001,
        checkpoint_keep=3,
        log_every=100,
    )
    run_dir = tmp_path / "timed"
    assert training.run(config, SimpleNamespace(run=run_dir, dry_run=False)) == 0
    steps = sorted(int(path.stem.split("-")[1]) for path in run_dir.glob("step-*.pt"))
    assert steps, "no checkpoint was written by time"


def test_minutes_count_across_resumes(trained, tmp_path, monkeypatch):
    """A resumed run stops at the total, not at another full piece."""
    import keyboard_model.train as training

    total = 5.0
    config = _resume_config(
        trained,
        max_steps=None,
        minutes=total / 60.0,
        eval_every=0,
        checkpoint_every=1,
        checkpoint_minutes=0.0,
        checkpoint_keep=3,
        log_every=1,
    )
    run_dir = tmp_path / "budget"
    stop = threading.Event()
    real = training.save_checkpoint
    monkeypatch.setattr(
        training, "save_checkpoint", _stopping_save(real, 2, stop)
    )
    assert (
        training.run(config, SimpleNamespace(run=run_dir, dry_run=False), stop=stop)
        == 0
    )
    monkeypatch.setattr(training, "save_checkpoint", real)

    checkpoint = training.latest_checkpoint(run_dir)
    assert checkpoint is not None and checkpoint.name == "step-000002.pt"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    # As if the run had been training for all but the last 50 ms of its budget.
    payload["seconds"] = total - 0.05
    torch.save(payload, checkpoint)

    started = time.monotonic()
    assert (
        training.run(
            config, SimpleNamespace(run=run_dir, dry_run=False, resume=True)
        )
        == 0
    )
    took = time.monotonic() - started
    manifest = read_manifest(run_dir / "manifest.json")
    assert manifest["status"] == "finished"
    assert manifest["training"]["seconds"] >= total
    assert manifest["training"]["seconds"] < total + 1.5
    assert took < 2.5, "the resume restarted the whole time limit"
    assert manifest["training"]["history"][-1]["seconds"] >= total - 0.1

    before = (run_dir / "manifest.json").read_text(encoding="utf-8")
    assert (
        training.run(
            config, SimpleNamespace(run=run_dir, dry_run=False, resume=True)
        )
        == 0
    )
    assert (run_dir / "manifest.json").read_text(encoding="utf-8") == before


def test_training_from_the_cache_takes_the_same_steps(trained, tmp_path):
    """A cached array set must give the batches a fresh build gives."""
    import keyboard_model.train as training

    config = _resume_config(
        trained,
        max_steps=3,
        eval_every=0,
        checkpoint_every=1,
        checkpoint_minutes=0.0,
        checkpoint_keep=3,
        log_every=1,
    )

    fresh = tmp_path / "fresh"
    assert (
        training.run(
            config,
            SimpleNamespace(run=fresh, dry_run=False, no_examples_cache=True),
        )
        == 0
    )
    cached = tmp_path / "cached"
    assert training.run(config, SimpleNamespace(run=cached, dry_run=False)) == 0

    def losses(run_dir):
        return [
            entry["train_loss"]
            for entry in read_manifest(run_dir / "manifest.json")["training"][
                "history"
            ]
            if "train_loss" in entry
        ]

    fresh_losses = losses(fresh)
    assert len(fresh_losses) == 3
    assert losses(cached) == fresh_losses
    manifest = read_manifest(cached / "manifest.json")
    assert manifest["data"]["examples_cache"]["hit"] is True

    fresh_payload = torch.load(
        fresh / "final.pt", map_location="cpu", weights_only=False
    )
    cached_payload = torch.load(
        cached / "final.pt", map_location="cpu", weights_only=False
    )
    for name, tensor in fresh_payload["model"].items():
        assert torch.equal(tensor, cached_payload["model"][name]), name
