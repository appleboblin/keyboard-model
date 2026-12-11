from __future__ import annotations

import numpy as np
import pytest
import torch

from keyboard_model.evaluate import WordSearch, evaluate_checkpoint, load_run, make_prompt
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
