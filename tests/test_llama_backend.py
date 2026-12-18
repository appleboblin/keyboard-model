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
    GgufTokenizer,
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


def test_gguf_tokenizer_matches_the_exported_runs_tokenizer(exported, loaded):
    run, _ = exported
    gguf = run / "gguf" / "model-f16.gguf"
    runner = LlamaRunner(gguf, n_ctx=64, threads=1)
    try:
        tokenizer = GgufTokenizer(runner, loaded.tokenizer.letter_token_ids)
        assert tokenizer.bos_id == loaded.tokenizer.bos_id
        assert tokenizer.eos_id == loaded.tokenizer.eos_id
        assert tokenizer.pad_id == loaded.tokenizer.pad_id
        assert tokenizer.typed_start_id == loaded.tokenizer.typed_start_id
        assert tokenizer.typed_end_id == loaded.tokenizer.typed_end_id
        assert tokenizer.letter_token_ids == loaded.tokenizer.letter_token_ids
        assert tokenizer.processor.get_piece_size() == loaded.tokenizer.vocab_size
        for token_id in range(loaded.tokenizer.vocab_size):
            assert tokenizer.processor.id_to_piece(token_id) == loaded.tokenizer.processor.id_to_piece(token_id)
        for text in ("", "the quick brown fox", "hello\nworld", "🇬🇧"):
            ids = loaded.tokenizer.encode(text)
            assert runner.tokenize(text) == ids
            assert tokenizer.decode(ids).strip() == loaded.tokenizer.decode(ids).strip()
        # The same masks and words as the SentencePiece view of the same model.
        letters = load_letter_embeddings(gguf.parent, tokenizer.letter_token_ids)
        search = LlamaWordSearch(runner, tokenizer, letters)
        torch_search = WordSearch(loaded.model.float(), loaded.tokenizer, torch.device("cpu"), bfloat16=False)
        assert torch.equal(search.start_mask, torch_search.start_mask)
        assert torch.equal(search.continue_mask, torch_search.continue_mask)
        prompts = [
            make_prompt(tokenizer, loaded.examples.context(int(word)))
            for word in loaded.examples.val_next_pool[:2]
        ]
        expected = [
            make_prompt(loaded.tokenizer, loaded.examples.context(int(word)))
            for word in loaded.examples.val_next_pool[:2]
        ]
        assert search.words(prompts) == torch_search.words(expected)
    finally:
        runner.close()


def test_bench_log_scores_a_synthetic_log_through_the_q6_k_gguf(
    exported, loaded, tmp_path, capsys
):
    from keyboard_model import bench_log
    from test_bench_log import make_log, word_letters

    run, _ = exported
    gguf = run / "gguf" / "model-q6_k.gguf"
    database = make_log(
        tmp_path / "typing_log.db",
        commits=[
            (1_000, "en-US", "teh", "the", "I saw ", ["teh", "the"], 1),
            (2_000, "en-US", "helo", "hello", "the ", ["helo", "hello"], 1),
            (3_000, "en-US", "", "world", "hello ", ["world"], 0),
        ],
        letters=[
            *word_letters(500, "teh"),
            *word_letters(1_600, "helo"),
            (4_000, "q", 0.0, 0.0),
        ],
        undos=[(1_500, "the", "teh")],
        autocorrections=[(1_010, "teh", "the")],
    )
    examples = tmp_path / "examples.jsonl"
    assert bench_log.main(
        [
            str(database),
            "--model",
            str(gguf),
            "--heliboard-before",
            "1500",
            "--threads",
            "1",
            "--examples",
            str(examples),
        ]
    ) == 0
    out = capsys.readouterr().out
    assert "English commits with taps: 2 (typed word already right: 1, typed word differs: 1)" in out
    assert (
        "Skipped: 1 English commits with no taps, 0 commits where taps don't "
        "match the typed word, 1 uncommitted letter rows, 0 non-English commits"
        in out
    )
    assert "HeliBoard's space counted on 1 of 2 words" in out
    assert "model counted on all 2" in out
    assert "Model search:" in out
    # The default output says only totals, never a word or context from the log.
    for private in ("teh", "hello", "I saw", "world"):
        assert private not in out
    entries = [json.loads(line) for line in examples.read_text(encoding="utf-8").splitlines()]
    assert len(entries) == 2
    assert entries[0]["typed"] == "teh"
    assert entries[0]["right"] == "teh"
    assert entries[0]["heliboard_space"] == "the"
    assert entries[0]["heliboard_picked_from_strip"] is False
    assert entries[1]["typed"] == "helo"
    assert entries[1]["right"] == "hello"
    assert entries[1]["heliboard_space"] is None
    assert entries[1]["heliboard_picked_from_strip"] is True
    for entry in entries:
        top = entry["model_top3"]
        assert len(top) <= 3
        assert entry["model_top1_right"] == (
            bool(top) and top[0].lower() == entry["right"].lower()
        )
        assert entry["model_top3_right"] == any(
            word.lower() == entry["right"].lower() for word in top
        )


def test_bench_log_agreement_scores_the_typed_word_through_the_gguf(
    exported, loaded, tmp_path, capsys
):
    from keyboard_model import bench_log
    from test_bench_log import make_log, word_letters

    run, _ = exported
    gguf = run / "gguf" / "model-q6_k.gguf"
    with bench_log.ModelScorer(
        gguf, loaded.layout, loaded.tap_config, threads=1
    ) as scorer:
        words, scores, typed_score = scorer.guesses_with_scores(
            "I saw ", (), "hello"
        )
        assert words and len(words) == len(scores)
        assert scores == sorted(scores, reverse=True)
        assert typed_score is not None
        assert np.isfinite(typed_score)
    database = make_log(
        tmp_path / "typing_log.db",
        commits=[
            (1_000, "en-US", "helo", "hello", "I saw ", ["helo", "hello"], -1),
        ],
        letters=word_letters(500, "helo"),
        autocorrections=[(1_050, "helo", "hello")],
    )
    assert bench_log.main(
        [
            str(database),
            "--model",
            str(gguf),
            "--threads",
            "1",
            "--agreement",
        ]
    ) == 0
    out = capsys.readouterr().out
    assert "Agreement with HeliBoard's space (HeliBoard-scored words):" in out
    assert "HeliBoard autocorrections vetoed:" in out
    for private in ("helo", "hello", "I saw"):
        assert private not in out


def test_llama_search_adds_the_exact_tap_bonus(loaded, runner, exported):
    run, _ = exported
    search = LlamaWordSearch(
        runner, loaded.tokenizer, load_letter_embeddings(run / "gguf")
    )
    prompts = _tapped_prompts(loaded, 8)
    chosen = None
    for prompt in prompts:
        exact = search._exact_tap_word(prompt)
        if exact is None:
            continue
        ids = search._exact_word_ids(exact)
        if ids is None:
            continue
        raw = search._word_logprob(prompt, ids)
        if np.isfinite(raw):
            chosen = (prompt, exact, raw)
            break
    assert chosen is not None
    prompt, exact, raw = chosen
    search.exact_tap_bonus = 100.0
    entries = search.words_with_scores([prompt], top=3)[0]
    assert entries[0][0].lower() == exact
    assert entries[0][1] == pytest.approx(raw + 100.0, abs=0.05)


def test_bench_log_exposes_the_exact_tap_bonus_and_prints_the_breakdown(
    exported, tmp_path, capsys
):
    from keyboard_model import bench_log
    from test_bench_log import make_log, word_letters

    run, _ = exported
    gguf = run / "gguf" / "model-q6_k.gguf"
    database = make_log(
        tmp_path / "typing_log.db",
        commits=[
            (1_000, "en-US", "the", "the", "I saw ", ["the"], 0),
            (2_000, "en-US", "helo", "hello", "the ", ["helo", "hello"], 1),
        ],
        letters=[*word_letters(500, "the"), *word_letters(1_500, "helo")],
    )
    assert bench_log.main(
        [
            str(database),
            "--model",
            str(gguf),
            "--threads",
            "1",
            "--exact-tap-bonus",
            "1.5",
            "--tap-temperature",
            "0.75",
        ]
    ) == 0
    out = capsys.readouterr().out
    assert "Search options: exact-tap bonus 1.5, tap blend temperature 0.75" in out
    assert "Breaks by reason:" in out
    right_line = next(
        line
        for line in out.splitlines()
        if line.startswith(bench_log.GROUP_RIGHT)
    )
    assert "n/a" in right_line


def test_model_scorer_can_produce_checks_tokenization_and_search_masks(
    exported, loaded
):
    from keyboard_model import bench_log

    run, _ = exported
    gguf = run / "gguf" / "model-q6_k.gguf"
    with bench_log.ModelScorer(
        gguf, loaded.layout, loaded.tap_config, threads=1
    ) as scorer:
        assert scorer.can_produce("the")
        assert not scorer.can_produce("")
        # More than the 12-piece word cap.
        assert not scorer.can_produce("x" * 40)
        # A byte-fallback word the model's word search cannot start.
        assert not scorer.can_produce("🇬🇧")
