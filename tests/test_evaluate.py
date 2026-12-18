from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from keyboard_model import evaluate
from keyboard_model.data import build_examples
from keyboard_model.evaluate import (
    WordSearch,
    _rates,
    evaluate_checkpoint,
    llama_speed,
    load_run,
    make_prompt,
    unseen_pools,
)
from keyboard_model.manifest import sha256_file
from keyboard_model.sample import text_hash
from test_train import trained  # noqa: F401  (the tiny trained run, a fixture)


@pytest.fixture(scope="module")
def loaded(trained):  # noqa: F811
    return load_run(trained, device="cpu")


def test_the_prompt_is_the_training_frame_without_the_word(loaded):
    tokenizer, examples = loaded.tokenizer, loaded.examples
    word, prefix = (int(value) for value in examples.val_typed_pool[0])
    example = examples.example(tokenizer, word, prefix)
    word_and_end = len(examples.target(word)) + 1

    tap_ids, tap_weights = examples.taps(tokenizer, word, prefix)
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
    assert manifest["data"]["split_rule"] == "text-hash"


# Runs trained before the split moved to text hashes held out every second
# document by position, and their manifests do not say so.  One word per
# document makes a word index a document index, so the old split is the even
# word indices and the new one is known from each document's text hash.
OLD_SPLIT_TEXTS = ["mab", "bleb", "crad", "dap", "fen", "gop", "quz", "vix"]


def _run_on(trained, data_dir: Path, path: Path, split_rule: str | None) -> Path:  # noqa: F811
    """A copy of the trained run whose manifest points at ``data_dir``."""
    run = path / "run"
    shutil.copytree(trained, run)
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["config"]["resolved"]["data_path"] = str(data_dir)
    manifest["data"]["data"]["manifest_sha256"] = sha256_file(data_dir / "manifest.json")
    if split_rule is None:
        manifest["data"].pop("split_rule", None)
    else:
        manifest["data"]["split_rule"] = split_rule
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return run


def test_a_run_without_a_split_rule_is_scored_on_the_old_split(trained, tmp_path):  # noqa: F811
    data_dir = _tiny_data_dir(tmp_path, OLD_SPLIT_TEXTS)
    run = _run_on(trained, data_dir, tmp_path, split_rule=None)
    loaded = load_run(run, device="cpu")

    assert loaded.examples.word_count == len(OLD_SPLIT_TEXTS)
    assert loaded.examples.val_next_pool.tolist() == [0, 2, 4, 6]


def test_a_run_with_the_content_split_is_scored_on_it(trained, tmp_path):  # noqa: F811
    data_dir = _tiny_data_dir(tmp_path, OLD_SPLIT_TEXTS)
    run = _run_on(trained, data_dir, tmp_path, split_rule="text-hash")
    loaded = load_run(run, device="cpu")
    expected = [
        index
        for index, text in enumerate(OLD_SPLIT_TEXTS)
        if int.from_bytes(text_hash(text)[:8], "big") % 2 == 0
    ]

    assert expected != [0, 2, 4, 6], "both rules hold out the same words; the test proves nothing"
    assert loaded.examples.word_count == len(OLD_SPLIT_TEXTS)
    assert loaded.examples.val_next_pool.tolist() == expected


def test_an_unknown_split_rule_stops_the_evaluation(trained, tmp_path):  # noqa: F811
    data_dir = _tiny_data_dir(tmp_path, OLD_SPLIT_TEXTS)
    run = _run_on(trained, data_dir, tmp_path, split_rule="by-coin-flip")
    with pytest.raises(ValueError, match="split_rule"):
        load_run(run, device="cpu")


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


# A repeated source writes every document once per repeat, and the held-out
# split takes every other document, so one copy of the first document is held
# out and the other is trained on.  The held-out words of OTHER were never
# trained on with those contexts, so the filter must keep them.
REPEATED = "mab bleb crad dap fen gop"
OTHER = "quz vix wam yat zed"
# The long last word makes the training side's longest target longer than the
# held-out side's, which once hid the repeated copy from the filter.
THIRD = "jik lom nif pug ras abcdefg"


def _tiny_data_dir(path: Path, texts: list[str]) -> Path:
    data_dir = path / "tiny"
    shards = data_dir / "shards"
    shards.mkdir(parents=True)
    (shards / "tiny-00000.jsonl").write_text(
        "".join(json.dumps({"text": text}) + "\n" for text in texts),
        encoding="utf-8",
    )
    (data_dir / "manifest.json").write_text(
        json.dumps(
            {
                "name": "tiny-unseen",
                "scale": 1.0,
                "total": {"estimated_tokens": 30},
                "sources": [
                    {"name": "tiny", "shards": [{"path": "shards/tiny-00000.jsonl"}]}
                ],
            }
        ),
        encoding="utf-8",
    )
    return data_dir


@pytest.fixture(scope="module")
def repeated(loaded, tmp_path_factory):
    data_dir = _tiny_data_dir(
        tmp_path_factory.mktemp("unseen"), [REPEATED, REPEATED, OTHER, THIRD]
    )
    return build_examples(
        data_dir,
        loaded.tokenizer,
        loaded.layout,
        loaded.tap_config,
        seed=7,
        max_context_tokens=8,
        max_taps=12,
        max_target_tokens=8,
        val_fraction=0.5,
        # The content split keeps both copies of a repeated document on the
        # same side (#17), so there would be nothing for --unseen-only to drop.
        # These tests need the older positional split, which straddles them.
        split_rule="doc-index",
        log=lambda *args, **kwargs: None,
    )


def _pair(examples, word: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    return (
        tuple(int(value) for value in examples.context(word)),
        tuple(int(value) for value in examples.target(word)),
    )


def _repeat_split(examples) -> tuple[set[int], set[int]]:
    """Held-out words a training word matches, and the held-out words that don't."""
    trained = {_pair(examples, int(word)) for word in np.flatnonzero(~examples.is_val)}
    held_out = [int(word) for word in examples.val_next_pool]
    dropped = {word for word in held_out if _pair(examples, word) in trained}
    return dropped, set(held_out) - dropped


def test_unseen_pools_drop_the_held_out_copy_of_a_repeated_document(repeated):
    examples = repeated
    dropped_words, kept_words = _repeat_split(examples)
    assert dropped_words, "the build has no held-out copy of the repeated document"
    lengths = np.asarray(
        [len(examples.target(word)) for word in range(examples.word_count)]
    )
    assert lengths[~examples.is_val].max() > lengths[examples.is_val].max()

    next_pool, typed_pool, dropped = unseen_pools(examples)

    assert set(next_pool.tolist()) == kept_words
    assert dropped["next_word"] == len(dropped_words)
    typed_words = examples.val_typed_pool[:, 0]
    assert set(typed_pool[:, 0].tolist()) == set(typed_words.tolist()) - dropped_words
    assert dropped["typed"] == int(np.isin(typed_words, list(dropped_words)).sum())


def test_unseen_only_scores_only_words_never_trained_with_that_context(repeated, loaded):
    examples = repeated
    dropped_words, kept_words = _repeat_split(examples)
    tokenizer = loaded.tokenizer
    kept_targets = {tokenizer.decode(examples.target(word).tolist()).strip() for word in kept_words}
    dropped_targets = {tokenizer.decode(examples.target(word).tolist()).strip() for word in dropped_words}
    assert dropped_targets == set(REPEATED.split())

    report = evaluate_checkpoint(
        loaded.model, tokenizer, examples, loaded.layout, loaded.tap_config,
        torch.device("cpu"), words=1000, batch=4, show=1000, unseen_only=True,
    )

    assert report["unseen_only"] is True
    assert report["dropped"]["next_word"] == len(dropped_words)
    assert report["dropped"]["typed"] > 0
    assert report["words"] == len(kept_words)
    scored = {item["target"] for item in report["examples"]["next_word"]}
    assert scored == kept_targets
    assert not scored & dropped_targets


def test_without_the_flag_the_repeated_copy_is_scored(repeated, loaded):
    examples = repeated
    dropped_words, _ = _repeat_split(examples)
    dropped_targets = {
        loaded.tokenizer.decode(examples.target(word).tolist()).strip() for word in dropped_words
    }

    report = evaluate_checkpoint(
        loaded.model, loaded.tokenizer, examples, loaded.layout, loaded.tap_config,
        torch.device("cpu"), words=1000, batch=4, show=1000,
    )

    assert report["unseen_only"] is False
    assert report["dropped"] == {"next_word": 0, "typed": 0}
    scored = {item["target"] for item in report["examples"]["next_word"]}
    assert dropped_targets <= scored


def test_a_changed_tap_config_stops_the_evaluation(trained, tmp_path):  # noqa: F811
    run = tmp_path / "run"
    shutil.copytree(trained, run)
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    edited = tmp_path / "taps.toml"
    original = Path(manifest["config"]["resolved"]["tap_config_path"])
    edited.write_text(original.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    manifest["config"]["resolved"]["tap_config_path"] = str(edited)
    manifest["taps"]["config_path"] = str(edited)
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


def test_evaluation_feeds_letter_tokens_for_taps(loaded, monkeypatch):
    # #31: the typo and half-word prompts must carry letter token ids, as
    # training and prediction do, never blend_taps' letter indices 0-25.
    tokenizer = loaded.tokenizer
    seen: list = []

    def record(self, prompts, top=3):
        seen.extend(prompts)
        return [[] for _ in prompts]

    monkeypatch.setattr(evaluate.WordSearch, "words", record)
    evaluate_checkpoint(
        loaded.model, tokenizer, loaded.examples, loaded.layout, loaded.tap_config,
        torch.device("cpu"), words=12, batch=4,
    )
    tapped = [prompt for prompt in seen if prompt.tap_ids]
    assert tapped
    for prompt in tapped:
        for row in prompt.tap_ids:
            for value in row:
                piece = tokenizer.processor.id_to_piece(int(value))
                assert len(piece) == 1 and piece.isalpha() and piece.islower()


def _reference_word_hashes(examples, words):
    """#35's old per-word loop for exception targets, kept as the reference."""
    from keyboard_model.evaluate import (
        _WORD_HASH_CONTEXT,
        _WORD_HASH_CONTEXT_LENGTH,
        _WORD_HASH_TARGET,
        _WORD_HASH_TARGET_LENGTH,
        _range_hashes,
    )

    words = np.asarray(words, dtype=np.int64)
    context_starts, context_lengths = examples.context_ranges(words)
    target_starts, target_lengths, exceptions = examples.target_ranges(words)
    context_hashes = _range_hashes(examples.tokens, context_starts, context_lengths)
    target_hashes = _range_hashes(examples.tokens, target_starts, target_lengths)
    target_lengths = target_lengths.copy()
    empty = np.zeros(1, dtype=np.int64)
    for position in np.flatnonzero(exceptions):
        target = np.asarray(examples.target(int(words[position])), dtype=np.int64)
        target_hashes[position] = _range_hashes(
            target, empty, np.asarray([target.size], dtype=np.int64)
        )[0]
        target_lengths[position] = target.size
    return (
        context_hashes * _WORD_HASH_CONTEXT
        ^ target_hashes * _WORD_HASH_TARGET
        ^ context_lengths.astype(np.uint64) * _WORD_HASH_CONTEXT_LENGTH
        ^ target_lengths.astype(np.uint64) * _WORD_HASH_TARGET_LENGTH
    )


def test_batched_exception_hashes_match_the_per_word_loop(loaded):
    from keyboard_model.evaluate import _word_hashes

    examples = loaded.examples
    assert examples.exception_words.size > 0
    words = np.arange(examples.word_count, dtype=np.int64)
    assert (_word_hashes(examples, words) == _reference_word_hashes(examples, words)).all()


def test_typo_prompts_send_at_most_max_taps(loaded, monkeypatch):
    # #33: training and the app cap a word at max_taps taps; scoring must too.
    from dataclasses import replace

    examples = replace(loaded.examples, max_taps=3)
    seen: list = []

    def record(self, prompts, top=3):
        seen.extend(prompts)
        return [[] for _ in prompts]

    monkeypatch.setattr(evaluate.WordSearch, "words", record)
    evaluate_checkpoint(
        loaded.model, loaded.tokenizer, examples, loaded.layout, loaded.tap_config,
        torch.device("cpu"), words=40, batch=8,
    )
    counts = [len(prompt.tap_positions) for prompt in seen if prompt.tap_positions]
    assert counts
    assert max(counts) == 3


def _scored(report):
    return [item["target"] for item in report["examples"]["next_word"]]


def test_a_big_pool_is_drawn_lazily_from_held_out_words(loaded, monkeypatch):
    # #35: past FULL_SHUFFLE_LIMIT the pool is never listed whole.
    monkeypatch.setattr(evaluate, "FULL_SHUFFLE_LIMIT", 0)
    examples, tokenizer = loaded.examples, loaded.tokenizer
    held_out = {
        tokenizer.decode(examples.target(int(word)).tolist()).strip()
        for word in examples.val_next_pool
    }

    def score(seed):
        return evaluate_checkpoint(
            loaded.model, tokenizer, examples, loaded.layout, loaded.tap_config,
            torch.device("cpu"), words=12, seed=seed, batch=4, show=12,
        )

    first = score(0)
    assert first["draw"] == "lazy"
    assert first["words"] == 12
    assert set(_scored(first)) <= held_out
    assert _scored(score(0)) == _scored(first)
    assert _scored(score(1)) != _scored(first)


def test_a_small_pool_keeps_the_full_shuffle(loaded):
    report = evaluate_checkpoint(
        loaded.model, loaded.tokenizer, loaded.examples, loaded.layout, loaded.tap_config,
        torch.device("cpu"), words=4, batch=4,
    )
    assert report["draw"] == "full-shuffle"


def test_lazy_unseen_only_uses_saved_training_hashes(repeated, loaded, monkeypatch, tmp_path):
    monkeypatch.setattr(evaluate, "FULL_SHUFFLE_LIMIT", 0)
    examples = repeated
    dropped_words, kept_words = _repeat_split(examples)
    tokenizer = loaded.tokenizer
    kept_targets = {tokenizer.decode(examples.target(word).tolist()).strip() for word in kept_words}

    def score():
        return evaluate_checkpoint(
            loaded.model, tokenizer, examples, loaded.layout, loaded.tap_config,
            torch.device("cpu"), words=1000, batch=4, show=1000, unseen_only=True,
            hash_dir=tmp_path,
        )

    report = score()
    assert report["draw"] == "lazy"
    # The lazy path checks every drawn word; with words=1000 that is all of them.
    assert report["dropped"]["next_word"] == len(dropped_words)
    assert report["dropped"]["typed"] is None
    assert report["drawn"] == examples.val_next_pool.size
    assert set(_scored(report)) == kept_targets

    saved = list(tmp_path.glob("training-hashes-c8-v*.npy"))
    assert len(saved) == 1
    assert not list(tmp_path.glob("*.tmp-*"))
    stamp = saved[0].stat().st_mtime_ns
    assert _scored(score()) == _scored(report)
    assert saved[0].stat().st_mtime_ns == stamp


def test_training_hashes_are_every_training_word_sorted(repeated, tmp_path):
    from keyboard_model.evaluate import _word_hashes, training_hashes

    trained = np.flatnonzero(~repeated.is_val)
    expected = np.sort(_word_hashes(repeated, trained))
    assert (training_hashes(repeated) == expected).all()
    assert (np.asarray(training_hashes(repeated, tmp_path)) == expected).all()


def test_the_lazy_draw_stops_early_and_never_scores_nothing(repeated, loaded, monkeypatch):
    # Review of #36: when --unseen-only drops nearly every drawn word, the lazy
    # draw must stop after a bounded number of draws, not walk the whole pool,
    # and finding nothing is an error, as on the full shuffle.
    monkeypatch.setattr(evaluate, "FULL_SHUFFLE_LIMIT", 0)
    monkeypatch.setattr(evaluate, "_DRAW_BLOCK", 1)
    monkeypatch.setattr(evaluate, "_DRAW_LIMIT_PER_WORD", 2)
    examples = repeated
    report = evaluate_checkpoint(
        loaded.model, loaded.tokenizer, examples, loaded.layout, loaded.tap_config,
        torch.device("cpu"), words=1, batch=4,
    )
    assert report["drawn"] <= 2

    every_word = np.sort(evaluate._word_hashes(examples, np.arange(examples.word_count)))
    monkeypatch.setattr(evaluate, "training_hashes", lambda *args, **kwargs: every_word)
    with pytest.raises(ValueError, match="no held-out words"):
        evaluate_checkpoint(
            loaded.model, loaded.tokenizer, examples, loaded.layout, loaded.tap_config,
            torch.device("cpu"), words=1, batch=4, unseen_only=True,
        )


def test_hash_building_clears_dead_writers_and_checks_free_space(repeated, tmp_path, monkeypatch):
    from keyboard_model.evaluate import training_hashes

    name = f"training-hashes-c{repeated.max_context_tokens}-v{evaluate.TRAINING_HASHES_VERSION}.npy"
    dead = tmp_path / f"{name}.tmp-999999999"
    alive = tmp_path / f"{name}.tmp-{os.getppid()}"
    dead.write_bytes(b"x")
    alive.write_bytes(b"x")
    training_hashes(repeated, tmp_path)
    assert not dead.exists()
    assert alive.exists()  # its writer is still running
    alive.unlink()
    (tmp_path / name).unlink()

    full = SimpleNamespace(free=0)
    monkeypatch.setattr(evaluate.shutil, "disk_usage", lambda path: full)
    with pytest.raises(OSError, match="GB free"):
        training_hashes(repeated, tmp_path)
    assert not list(tmp_path.glob(f"{name}*"))


def _tap_prompt(tokenizer, word, context=()):
    letters = tokenizer.letter_ids()
    tap_ids = [[letters[character]] for character in word]
    tap_weights = [[1.0] for _ in word]
    return make_prompt(tokenizer, context, tap_ids, tap_weights)


def test_exact_tap_word_uses_each_taps_nearest_letter(loaded):
    tokenizer = loaded.tokenizer
    search = WordSearch(
        loaded.model, tokenizer, torch.device("cpu"), exact_tap_bonus=1.0
    )
    assert search._exact_tap_word(make_prompt(tokenizer, [])) is None
    # The highest-weight letter of each blended tap is its nearest key.
    prompt = make_prompt(
        tokenizer,
        [],
        [
            [tokenizer.letter_ids()["t"], tokenizer.letter_ids()["r"]],
            [tokenizer.letter_ids()["h"]],
            [tokenizer.letter_ids()["e"], tokenizer.letter_ids()["a"]],
        ],
        [[0.9, 0.1], [1.0], [0.6, 0.4]],
    )
    assert search._exact_tap_word(prompt) == "the"


def test_exact_tap_bonus_reranks_a_finished_tapped_word(loaded):
    tokenizer = loaded.tokenizer
    piece = tokenizer.processor.piece_to_id
    ids = {
        name: piece(name)
        for name in ["▁the", "▁c", "▁d", "h", "e", "a", "t", "o", "g"]
    }
    end = tokenizer.eos_id
    search = WordSearch(
        loaded.model, tokenizer, torch.device("cpu"), exact_tap_bonus=0.0
    )
    _scripted(
        search,
        [
            (0.40, [ids["▁the"], end]),
            (0.30, [ids["▁c"], ids["a"], ids["t"], end]),
            (0.25, [ids["▁d"], ids["o"], ids["g"], end]),
        ],
        loaded.model.config.vocab_size,
    )
    prompt = _tap_prompt(tokenizer, "cat")
    base = search.words_with_scores([prompt], top=3)[0]
    assert base[0][0] == "the"
    base_cat = dict(base)["cat"]

    search.exact_tap_bonus = 1.5
    boosted = search.words_with_scores([prompt], top=3)[0]
    assert boosted[0][0] == "cat"
    assert boosted[0][1] == pytest.approx(base_cat + 1.5, abs=1e-6)


def test_exact_tap_bonus_scores_a_tapped_word_outside_the_beam(loaded):
    tokenizer = loaded.tokenizer
    piece = tokenizer.processor.piece_to_id
    ids = {
        name: piece(name)
        for name in ["▁the", "▁c", "▁d", "h", "e", "a", "t", "o", "g"]
    }
    end = tokenizer.eos_id
    search = WordSearch(
        loaded.model, tokenizer, torch.device("cpu"), exact_tap_bonus=5.0
    )
    _scripted(
        search,
        [
            (0.55, [ids["▁c"], ids["a"], ids["t"], end]),
            (0.40, [ids["▁d"], ids["o"], ids["g"], end]),
        ],
        loaded.model.config.vocab_size,
    )
    search._word_logprob = lambda prompt, word: -2.0
    prompt = _tap_prompt(tokenizer, "the")

    boosted = search.words_with_scores([prompt], top=3)[0]
    assert boosted[0][0].lower() == "the"
    assert boosted[0][1] == pytest.approx(3.0)

    search.exact_tap_bonus = 0.0
    base = search.words_with_scores([prompt], top=3)[0]
    words = [word for word, _ in base]
    assert words[:2] == ["cat", "dog"]
    assert "the" not in words


def test_word_score_uses_search_masks_and_exact_tap_bonus(loaded, monkeypatch):
    tokenizer = loaded.tokenizer
    search = WordSearch(
        loaded.model, tokenizer, torch.device("cpu"), exact_tap_bonus=2.0
    )
    prompt = _tap_prompt(tokenizer, "cat")
    monkeypatch.setattr(search, "_word_logprob", lambda prompt, word: -3.0)
    assert search.score_word(prompt, "cat") == pytest.approx(-1.0)
    assert search.score_word(prompt, "dog") == pytest.approx(-3.0)
    assert search.score_word(prompt, "x" * 40) is None


def test_word_score_scores_the_best_of_lowercase_and_as_typed(loaded):
    tokenizer, examples = loaded.tokenizer, loaded.examples
    search = WordSearch(loaded.model, tokenizer, torch.device("cpu"))
    prompt = make_prompt(tokenizer, examples.context(136))
    entries = dict(search.words_with_scores([prompt], top=3)[0])
    assert search.score_word(prompt, "Pa") == pytest.approx(
        search.score_word(prompt, "pa"), abs=1e-4
    )
    assert search.score_word(prompt, "Pa") == pytest.approx(entries["pa"], abs=1e-4)


def test_word_score_matches_the_beams_best_tokenisation(loaded):
    tokenizer, examples = loaded.tokenizer, loaded.examples
    search = WordSearch(loaded.model, tokenizer, torch.device("cpu"))
    prompt = make_prompt(tokenizer, examples.context(136))
    entries = search.words_with_scores([prompt], top=10)[0]
    beam_scores = dict(entries)
    # The small tokenizer encodes "pas" as ▁p + as, while the beam finds
    # ▁pa + s, which is several times more likely.
    assert tokenizer.pieces("pas")[0] != [
        tokenizer.processor.piece_to_id("▁pa"),
        tokenizer.processor.piece_to_id("s"),
    ]
    assert search.score_word(prompt, "pas") == pytest.approx(
        beam_scores["pas"], abs=1e-4
    )
    for word, score in search.words_with_scores([prompt], top=3)[0]:
        assert search.score_word(prompt, word) == pytest.approx(score, abs=1e-4)


def test_exact_tap_bonus_must_be_nonnegative_and_finite(loaded):
    for value in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="exact_tap_bonus"):
            WordSearch(
                loaded.model,
                loaded.tokenizer,
                torch.device("cpu"),
                exact_tap_bonus=value,
            )
