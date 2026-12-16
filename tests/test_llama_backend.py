"""The GGUF file through llama.cpp, with taps as blended letter embeddings (#38)."""
from __future__ import annotations

import json
import os
import random
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from keyboard_model import evaluate
from keyboard_model.data import blend_tap_tokens
from keyboard_model.evaluate import WordSearch, load_run, make_prompt
from keyboard_model.export import run_export, write_letters_only
from keyboard_model.taps import simulate_word
from test_train import trained  # noqa: F401  (the tiny trained run, a fixture)

pytestmark = pytest.mark.skipif(
    not os.environ.get("LLAMA_CPP_SRC") or shutil.which("llama-quantize") is None,
    reason="needs llama.cpp from `nix develop`",
)

from keyboard_model.llama_backend import (  # noqa: E402
    LETTERS_INFO_NAME,
    LETTERS_NAME,
    LlamaRunner,
    LlamaWordSearch,
    load_letter_embeddings,
)


@pytest.fixture(scope="module")
def exported(trained, tmp_path_factory):  # noqa: F811
    run = tmp_path_factory.mktemp("exported") / "tiny"
    shutil.copytree(trained, run)
    checkpoint = run / "final.pt" if (run / "final.pt").is_file() else run / "latest.pt"
    run_export(run, checkpoint=checkpoint, skip_check=True)
    return run, checkpoint


@pytest.fixture(scope="module")
def loaded(exported):
    run, checkpoint = exported
    return load_run(run, checkpoint, device="cpu")


@pytest.fixture(scope="module")
def runner(exported):
    run, _ = exported
    # f16 keeps the comparison with PyTorch tight; Q6_K is scored separately.
    return LlamaRunner(run / "gguf" / "model-f16.gguf", n_ctx=64, threads=1)


def _tapped_prompts(loaded, count: int, seed: int = 7):
    tokenizer, examples = loaded.tokenizer, loaded.examples
    stream = random.Random(seed)
    level = loaded.tap_config.level("normal")
    prompts = []
    for word in examples.val_next_pool[: count * 4]:
        text = tokenizer.decode(list(examples.target(int(word)))).strip()
        if not text.isalpha():
            continue
        taps = simulate_word(text.lower(), loaded.layout, level, stream).taps[: examples.max_taps]
        if not taps:
            continue
        ids, weights = blend_tap_tokens(taps, loaded.layout, loaded.tap_config, tokenizer)
        prompts.append(make_prompt(tokenizer, examples.context(int(word)), ids, weights))
        if len(prompts) == count:
            break
    assert len(prompts) == count
    return prompts


def _torch_logprobs(loaded, prompt):
    search = WordSearch(loaded.model.float(), loaded.tokenizer, torch.device("cpu"), bfloat16=False)
    return search._last_logprobs([prompt], [[]])[0]


def test_the_export_writes_the_letter_rows_of_the_checkpoint(exported):
    run, checkpoint = exported
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    table = payload["model"]["model.embed_tokens.weight"].float()
    ids = payload["tokenizer"]["letter_token_ids"]
    info = json.loads((run / "gguf" / LETTERS_INFO_NAME).read_text())
    assert info["letters"] == "abcdefghijklmnopqrstuvwxyz"
    assert info["token_ids"] == list(ids)
    assert (run / "gguf" / LETTERS_NAME).stat().st_size == 26 * table.shape[1] * 4
    letters = load_letter_embeddings(run / "gguf")
    for token_id in ids:
        assert np.array_equal(letters[token_id], table[token_id].numpy())
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["export"]["letter_embeddings"] == str(run / "gguf" / LETTERS_NAME)


def test_a_changed_letter_file_is_refused(exported, tmp_path):
    run, _ = exported
    for name in (LETTERS_NAME, LETTERS_INFO_NAME):
        shutil.copy(run / "gguf" / name, tmp_path / name)
    raw = bytearray((tmp_path / LETTERS_NAME).read_bytes())
    raw[0] ^= 1
    (tmp_path / LETTERS_NAME).write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="checksum"):
        load_letter_embeddings(tmp_path)


def test_letters_only_rewrites_the_file_from_the_exported_checkpoint(exported):
    run, _ = exported
    before = (run / "gguf" / LETTERS_NAME).read_bytes()
    (run / "gguf" / LETTERS_NAME).unlink()
    write_letters_only(run, None, None)
    assert (run / "gguf" / LETTERS_NAME).read_bytes() == before


def test_llama_cpp_with_blended_taps_matches_pytorch(loaded, runner, exported):
    run, _ = exported
    search = LlamaWordSearch(runner, loaded.tokenizer, load_letter_embeddings(run / "gguf"))
    prompts = _tapped_prompts(loaded, 4)
    for index, prompt in enumerate(prompts):
        expected = _torch_logprobs(loaded, prompt)
        got = search._last_logprobs([prompt], [[]])[0]
        # Same model in f16: close, and the same best pieces.
        assert torch.allclose(got, expected, atol=0.05), (got - expected).abs().max()
        assert got.topk(5).indices.tolist() == expected.topk(5).indices.tolist()
    # The check is sharp enough to catch taps fed wrongly: the same runner
    # with every letter's row moved to the next letter misses PyTorch.
    ids = sorted(search.letters)
    moved = {token: search.letters[ids[(i + 1) % len(ids)]] for i, token in enumerate(ids)}
    wrong = LlamaWordSearch(runner, loaded.tokenizer, moved)
    for prompt in prompts:
        expected = _torch_logprobs(loaded, prompt)
        assert not torch.allclose(wrong._last_logprobs([prompt], [[]])[0], expected, atol=0.05)


def test_the_llama_search_finds_the_pytorch_words(loaded, runner, exported):
    run, _ = exported
    llama = LlamaWordSearch(runner, loaded.tokenizer, load_letter_embeddings(run / "gguf"))
    torch_search = WordSearch(loaded.model.float(), loaded.tokenizer, torch.device("cpu"), bfloat16=False)
    prompts = _tapped_prompts(loaded, 6) + [
        make_prompt(loaded.tokenizer, loaded.examples.context(int(w))) for w in loaded.examples.val_next_pool[:6]
    ]
    assert llama.words(prompts) == torch_search.words(prompts)


def test_the_runner_reuses_a_shared_prefix_without_changing_the_answer(loaded, exported):
    run, _ = exported
    gguf = run / "gguf" / "model-f16.gguf"
    letters = load_letter_embeddings(run / "gguf")
    warm = LlamaRunner(gguf, n_ctx=64, threads=1)
    search = LlamaWordSearch(warm, loaded.tokenizer, letters)
    first, second = _tapped_prompts(loaded, 2, seed=11)
    word = [loaded.tokenizer.processor.piece_to_id("▁the")]
    search._last_logprobs([first], [[]])
    fed = warm.fed_positions
    answer = search._last_logprobs([first], [word])
    # Only the new piece went in, plus the last position again for its logits.
    assert warm.fed_positions - fed <= 2
    # A different prompt in between: the cache is trimmed, not reused wrongly.
    search._last_logprobs([second], [word])
    again = search._last_logprobs([first], [word])
    cold = LlamaWordSearch(LlamaRunner(gguf, n_ctx=64, threads=1), loaded.tokenizer, letters)
    fresh = cold._last_logprobs([first], [word])
    assert torch.allclose(answer, fresh, atol=1e-4)
    assert torch.allclose(again, fresh, atol=1e-4)
    # The same prompt with other tap rows right after: nothing may be reused
    # from the cache for the taps, only the text before them.
    ids = sorted(letters)
    moved = {token: letters[ids[(i + 1) % len(ids)]] for i, token in enumerate(ids)}
    wrong = LlamaWordSearch(warm, loaded.tokenizer, moved)._last_logprobs([first], [word])
    wrong_cold = LlamaWordSearch(LlamaRunner(gguf, n_ctx=64, threads=1), loaded.tokenizer, moved)
    assert torch.allclose(wrong, wrong_cold._last_logprobs([first], [word]), atol=1e-4)
    assert not torch.allclose(wrong, fresh, atol=1e-3)


def test_too_long_a_request_is_refused(runner):
    with pytest.raises(ValueError, match="do not fit"):
        runner.logits([1] * 65)


def test_the_evaluation_scores_the_gguf_with_one_flag(exported, tmp_path):
    run, checkpoint = exported
    output = tmp_path / "llama.json"
    evaluate.main([
        "--run", str(run), "--checkpoint", str(checkpoint), "--words", "6", "--device", "cpu",
        "--backend", "llama", "--threads", "1",
        "--gguf", str(run / "gguf" / "model-f16.gguf"), "--output", str(output),
    ])
    report = json.loads(output.read_text())
    assert report["backend"] == "llama"
    assert report["scored_gguf"].endswith("model-f16.gguf")
    assert report["next_word"]["words"] == 6
    reference = tmp_path / "torch.json"
    evaluate.main([
        "--run", str(run), "--checkpoint", str(checkpoint), "--words", "6", "--device", "cpu",
        "--output", str(reference),
    ])
    # The same words are scored either way.
    torch_report = json.loads(reference.read_text())
    assert [e["target"] for e in report["examples"]["next_word"]] == [
        e["target"] for e in torch_report["examples"]["next_word"]
    ]


def test_letters_only_refuses_a_checkpoint_other_than_the_exported_one(exported, tmp_path):
    run, checkpoint = exported
    good = (run / "gguf" / LETTERS_NAME).read_bytes()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    payload["model"]["model.embed_tokens.weight"] = payload["model"]["model.embed_tokens.weight"] * 1.01
    other = tmp_path / "resumed.pt"
    torch.save(payload, other)
    with pytest.raises(ValueError, match="another checkpoint"):
        write_letters_only(run, other, None)
    # The good rows stay.
    assert (run / "gguf" / LETTERS_NAME).read_bytes() == good


def test_a_letter_file_mapping_letters_to_other_pieces_is_refused(exported, loaded, tmp_path):
    run, _ = exported
    for name in (LETTERS_NAME, LETTERS_INFO_NAME):
        shutil.copy(run / "gguf" / name, tmp_path / name)
    info = json.loads((tmp_path / LETTERS_INFO_NAME).read_text())
    info["token_ids"][0], info["token_ids"][25] = info["token_ids"][25], info["token_ids"][0]
    (tmp_path / LETTERS_INFO_NAME).write_text(json.dumps(info))
    with pytest.raises(ValueError, match="other pieces"):
        load_letter_embeddings(tmp_path, loaded.tokenizer.letter_token_ids)
    info["n_embd"] += 1
    (tmp_path / LETTERS_INFO_NAME).write_text(json.dumps(info))
    with pytest.raises(ValueError, match="26 float32"):
        load_letter_embeddings(tmp_path)


def test_a_failed_load_raises_only_its_own_error(tmp_path, monkeypatch):
    unraisable = []
    monkeypatch.setattr("sys.unraisablehook", unraisable.append)
    with pytest.raises(RuntimeError, match="could not load"):
        LlamaRunner(tmp_path / "missing.gguf")
    import gc

    gc.collect()
    assert unraisable == []


def test_the_runner_leaves_the_process_openmp_limit_as_it_found_it(exported):
    import ctypes

    run, _ = exported
    gomp = ctypes.CDLL("libgomp.so.1")
    gomp.omp_set_num_threads(3)
    one = LlamaRunner(run / "gguf" / "model-f16.gguf", n_ctx=64, threads=1)
    one.logits([1, 2, 3])
    assert gomp.omp_get_max_threads() == 3
