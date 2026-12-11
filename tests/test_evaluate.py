from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from keyboard_model import evaluate
from keyboard_model.evaluate import WordSearch, _rates, evaluate_checkpoint, llama_speed, load_run, make_prompt
from test_train import trained  # noqa: F401  (the tiny trained run, a fixture)


@pytest.fixture(scope="module")
def loaded(trained):  # noqa: F811
    return load_run(trained, device="cpu")


def test_the_prompt_is_the_training_frame_without_the_word(loaded):
    tokenizer, examples = loaded.tokenizer, loaded.examples
    word, prefix = (int(value) for value in examples.val_typed_pool[0])
    example = examples.example(tokenizer, word, prefix)
    word_and_end = len(examples.target(word)) + 1

    tap_ids, tap_weights = examples.taps(word, prefix)
    prompt = make_prompt(tokenizer, examples.context(word), tap_ids, tap_weights)
    assert prompt.input_ids == example.input_ids[:-word_and_end]
    assert prompt.tap_positions == example.tap_positions
    assert prompt.tap_ids == example.tap_ids
    assert np.allclose(prompt.tap_weights, example.tap_weights)

    next_example = examples.example(tokenizer, word)
    next_prompt = make_prompt(tokenizer, examples.context(word))
    assert next_prompt.input_ids == next_example.input_ids[:-word_and_end]
    assert next_prompt.tap_positions == ()


def test_the_search_gives_up_to_three_distinct_whole_words(loaded):
    tokenizer, examples = loaded.tokenizer, loaded.examples
    search = WordSearch(loaded.model, tokenizer, torch.device("cpu"))
    prompts = [make_prompt(tokenizer, examples.context(int(w))) for w in examples.val_next_pool[:8]]
    for guesses in search.words(prompts):
        assert len(guesses) <= 3
        assert len(set(guesses)) == len(guesses)
        for word in guesses:
            assert word and " " not in word
            assert "<" not in word


def test_the_search_finds_the_word_the_model_is_sure_of(loaded, monkeypatch):
    tokenizer = loaded.tokenizer
    search = WordSearch(loaded.model, tokenizer, torch.device("cpu"))
    word = tokenizer.encode("the")
    assert tokenizer.processor.id_to_piece(word[0]).startswith("▁")
    wanted = [*word, tokenizer.eos_id]

    def sure(prompts, words):
        # Put all the probability on the next piece of "the", then the end.
        out = torch.full((len(prompts), loaded.model.config.vocab_size), -50.0)
        for row, so_far in enumerate(words):
            out[row, wanted[len(so_far)]] = 0.0
        return out.log_softmax(-1)

    monkeypatch.setattr(search, "_last_logprobs", sure)
    prompt = make_prompt(tokenizer, [])
    assert search.words([prompt])[0][0] == "the"


def _scripted(search, paths, vocab):
    """Make the search see fixed probabilities: each path is (first piece
    probability, pieces including the end token); every later piece of a
    path gets 0.95."""

    def logprobs(prompts, words):
        out = torch.full((len(prompts), vocab), -50.0)
        for row, so_far in enumerate(words):
            for first, pieces in paths:
                if list(pieces[: len(so_far)]) == list(so_far) and len(so_far) < len(pieces):
                    out[row, pieces[len(so_far)]] = math.log(first if not so_far else 0.95)
        return out

    search._last_logprobs = logprobs


def test_a_second_spelling_does_not_push_out_the_third_word(loaded):
    tokenizer = loaded.tokenizer
    piece = tokenizer.processor.piece_to_id
    ids = {name: piece(name) for name in ["▁the", "▁t", "▁c", "▁d", "h", "e", "a", "t", "o", "g", "y"]}
    assert 0 not in ids.values(), "the tiny tokenizer lacks a piece this test needs"
    end = tokenizer.eos_id
    search = WordSearch(loaded.model, tokenizer, torch.device("cpu"))
    _scripted(
        search,
        [
            (0.50, [ids["▁the"], end]),
            (0.17, [ids["▁t"], ids["h"], ids["e"], end]),  # "the" again, another way
            (0.16, [ids["▁c"], ids["a"], ids["t"], end]),
            (0.12, [ids["▁d"], ids["o"], ids["g"], ids["g"], ids["y"], end]),
        ],
        loaded.model.config.vocab_size,
    )
    assert search.words([make_prompt(tokenizer, [])]) == [["the", "cat", "doggy"]]


def test_the_search_reaches_words_as_long_as_training_allows(loaded):
    tokenizer = loaded.tokenizer
    letters = [tokenizer.processor.piece_to_id(c) for c in "abcdefghijk"]
    word = [tokenizer.processor.piece_to_id("▁z"), *letters, tokenizer.eos_id]  # 12 pieces
    search = WordSearch(loaded.model, tokenizer, torch.device("cpu"), max_word_tokens=12)
    _scripted(search, [(0.9, word)], loaded.model.config.vocab_size)
    assert search.words([make_prompt(tokenizer, [])])[0][0] == "zabcdefghijk"


def test_reserved_pieces_are_never_part_of_a_word(loaded):
    search = WordSearch(loaded.model, loaded.tokenizer, torch.device("cpu"))
    for name in ("<swipe>", "<typed_start>", "<typed_end>"):
        token_id = loaded.tokenizer.processor.piece_to_id(name)
        assert not search.start_mask[token_id] and not search.continue_mask[token_id]


def test_rates_ignore_case_and_count_the_first_three():
    guesses = [["The", "a"], ["x", "y", "I'm"], ["x", "y", "z", "dog"], []]
    rates = _rates(guesses, ["the", "i'm", "dog", "cat"])
    assert rates == {"top1": 0.25, "top3": 0.5, "words": 4}


def test_the_split_is_the_one_the_run_trained_with(loaded, trained):  # noqa: F811
    manifest = json.loads((trained / "manifest.json").read_text(encoding="utf-8"))
    assert len(loaded.examples.val_next_pool) == manifest["data"]["val_next_examples"]


def test_only_held_out_words_are_scored(loaded):
    examples = loaded.examples
    held_out = [int(w) for w in examples.val_next_pool[:3]]
    only_three = SimpleNamespace(
        val_next_pool=np.asarray(held_out),
        next_pool=examples.next_pool,
        target=examples.target,
        context=examples.context,
    )
    report = evaluate_checkpoint(
        loaded.model, loaded.tokenizer, only_three, loaded.layout, loaded.tap_config,
        torch.device("cpu"), words=12, batch=4, show=12,
    )
    allowed = {loaded.tokenizer.decode(examples.target(w).tolist()).strip() for w in held_out}
    assert report["words"] <= 3
    assert {item["target"] for item in report["examples"]["next_word"]} <= allowed


def test_no_held_out_words_is_an_error_not_a_zero_score(loaded):
    empty = SimpleNamespace(val_next_pool=np.asarray([], dtype=np.int64))
    with pytest.raises(ValueError, match="no held-out words"):
        evaluate_checkpoint(
            loaded.model, loaded.tokenizer, empty, loaded.layout, loaded.tap_config, torch.device("cpu"),
        )


def test_a_changed_tap_config_stops_the_evaluation(trained, tmp_path):  # noqa: F811
    run = tmp_path / "run"
    shutil.copytree(trained, run)
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    edited = tmp_path / "taps.toml"
    original = Path(manifest["config"]["resolved"]["tap_config_path"])
    edited.write_text(original.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    manifest["config"]["resolved"]["tap_config_path"] = str(edited)
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="tap config"):
        load_run(run)


def test_llama_speed_reads_llama_bench(monkeypatch):
    seen = {}

    def fake_run(command, **kwargs):
        seen["command"] = command
        rows = [
            {"n_prompt": 40, "n_gen": 0, "avg_ts": 4000.0, "stddev_ts": 10.0},
            {"n_prompt": 0, "n_gen": 4, "avg_ts": 1000.0, "stddev_ts": 5.0},
        ]
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(rows), stderr="")

    monkeypatch.setattr(evaluate.shutil, "which", lambda name: "/bin/llama-bench")
    monkeypatch.setattr(evaluate.subprocess, "run", fake_run)
    speed = llama_speed(Path("model.gguf"))
    assert seen["command"][seen["command"].index("-ub") + 1] == "16"
    assert speed["prompt_tokens_per_second"] == 4000.0
    assert speed["generate_tokens_per_second"] == 1000.0
    assert speed["ms_per_word"] == 13.0  # 40/4000 s + 3/1000 s


def test_the_report_has_every_measure_as_a_rate(loaded):
    report = evaluate_checkpoint(
        loaded.model,
        loaded.tokenizer,
        loaded.examples,
        loaded.layout,
        loaded.tap_config,
        torch.device("cpu"),
        words=12,
        batch=4,
    )
    measures = [report["next_word"], report["completion_half"], *report["typo"].values()]
    assert set(report["typo"]) == {level.name for level in loaded.tap_config.levels}
    for measure in measures:
        assert measure["words"] == report["words"] > 0
        assert 0.0 <= measure["top1"] <= measure["top3"] <= 1.0
    assert np.isfinite(report["next_word"]["top3"])
