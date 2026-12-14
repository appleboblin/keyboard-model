"""Training example tests: option 2, contractions, limits and the sampler."""

from __future__ import annotations

import json
import random
import string
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from keyboard_model.config import load_config
from keyboard_model.data import (
    IGNORE_INDEX,
    ExampleSampler,
    blend_taps,
    build_examples,
    load_tokenizer,
)
from keyboard_model.download import build
from keyboard_model.taps import blend, load_layout, load_tap_config, simulate_word
from keyboard_model.tokenizer import train

FIXTURES = Path(__file__).parent / "fixtures"
CONFIG = FIXTURES / "mix-test.toml"
ROOT = Path(__file__).resolve().parents[1]
LAYOUT = ROOT / "configs" / "layouts" / "qwerty.toml"
TAPS = ROOT / "configs" / "taps.toml"
BLEND_K = load_tap_config(TAPS).blend_k


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("train-data")
    build(load_config(CONFIG), data_dir, scale=1.0, max_shard_bytes=4096)
    tokenizer_dir = data_dir / "tokenizer"
    train(
        data_dir,
        tokenizer_dir,
        vocab_size=512,
        sample_bytes=1_000_000,
        seed=1234,
    )
    return data_dir, load_tokenizer(tokenizer_dir)


@pytest.fixture(scope="module")
def examples(built):
    data_dir, tokenizer = built
    return build_examples(
        data_dir,
        tokenizer,
        load_layout(LAYOUT),
        load_tap_config(TAPS),
        seed=1234,
        max_context_tokens=16,
        max_taps=12,
        max_target_tokens=8,
        val_fraction=0.1,
    )


def test_a_fresh_build_has_both_kinds_of_example(examples):
    assert examples.word_count > 0
    assert len(examples.next_pool) > 0
    assert len(examples.typed_pool) > 0
    assert examples.stats["next_examples"] == len(examples.next_pool)
    assert examples.stats["typed_examples"] == len(examples.typed_pool)
    assert examples.stats["taps"] > 0


def test_next_word_example_has_context_then_the_target(examples, built):
    _, tokenizer = built
    word = int(examples.next_pool[0])
    target = examples.target(word).tolist() + [tokenizer.eos_id]
    example = examples.example(tokenizer, word)

    assert example.input_ids[0] == tokenizer.bos_id
    assert example.input_ids[-len(target) :] == tuple(target)
    # The markers with nothing between them show where the context stops.
    assert example.input_ids[-len(target) - 2 : -len(target)] == (
        tokenizer.typed_start_id,
        tokenizer.typed_end_id,
    )
    assert example.labels[-len(target) :] == tuple(target)
    assert all(value == IGNORE_INDEX for value in example.labels[: -len(target)])
    assert example.tap_positions == ()
    assert target[-1] == tokenizer.eos_id
    assert tokenizer.decode(target[:-1])


def test_typed_example_stops_after_any_number_of_taps(examples, built):
    _, tokenizer = built
    for pair in examples.val_typed_pool[:20]:
        word, prefix = int(pair[0]), int(pair[1])
        target = examples.target(word).tolist() + [tokenizer.eos_id]
        example = examples.example(tokenizer, word, prefix)

        assert example.input_ids[0] == tokenizer.bos_id
        assert tokenizer.typed_start_id in example.input_ids
        assert tokenizer.typed_end_id in example.input_ids
        start = example.input_ids.index(tokenizer.typed_start_id)
        end = example.input_ids.index(tokenizer.typed_end_id)
        assert len(example.tap_positions) == prefix
        assert end - start - 1 == prefix
        assert example.input_ids[end + 1 :] == tuple(target)
        assert example.labels[end + 1 :] == tuple(target)
        assert all(
            value == IGNORE_INDEX for value in example.labels[: end + 1]
        )
        assert len(example.tap_ids) == prefix
        assert len(example.tap_ids[0]) == BLEND_K
        assert all(
            abs(sum(row) - 1.0) < 1e-6 for row in example.tap_weights
        )


def test_targets_keep_contractions_and_taps_omit_the_apostrophe(built, tmp_path):
    _, tokenizer = built
    data_dir = tmp_path / "contractions"
    (data_dir / "shards").mkdir(parents=True)
    (data_dir / "shards" / "contract-00000.jsonl").write_text(
        json.dumps({"text": "I'm sure it's fine."}) + "\n", encoding="utf-8"
    )
    (data_dir / "manifest.json").write_text(
        json.dumps(
            {
                "name": "contractions",
                "scale": 1.0,
                "total": {"estimated_tokens": 5},
                "sources": [
                    {
                        "name": "contractions",
                        "shards": [{"path": "shards/contract-00000.jsonl"}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    examples = build_examples(
        data_dir,
        tokenizer,
        load_layout(LAYOUT),
        load_tap_config(TAPS),
        seed=5,
        max_context_tokens=8,
        max_taps=12,
        max_target_tokens=8,
        val_fraction=0.0,
    )
    words = {
        tokenizer.decode(examples.target(int(word))): int(word)
        for word in range(examples.word_count)
    }
    assert words["I'm"] is not None
    contraction = words["I'm"]
    assert examples.tap_count(contraction) == 2
    target = tuple(examples.target(contraction).tolist())
    assert tokenizer.decode(target) == "I'm"
    assert examples.example(tokenizer, contraction).input_ids[-len(target) - 1 :] == (*target, tokenizer.eos_id)


def test_validation_words_are_not_in_the_training_pools(examples):
    train_words = set(int(word) for word in examples.next_pool)
    val_words = set(int(word) for word in examples.val_next_pool)
    assert train_words & val_words == set()
    assert set(examples.typed_pool[:, 0].tolist()) & set(
        examples.val_typed_pool[:, 0].tolist()
    ) == set()


def test_copies_of_a_repeated_document_land_on_the_same_side(built, tmp_path):
    _, tokenizer = built
    config = load_config(CONFIG)
    source = config.sources[0]
    # A small target stops the build after one document, so every word in the
    # build is the same document copied three times.
    repeated = replace(config, sources=(replace(source, repeat=3, tokens=120),))
    data_dir = tmp_path / "repeated"
    manifest = build(repeated, data_dir, scale=1.0, max_shard_bytes=4096)
    assert manifest["total"]["unique_documents"] == 1
    assert manifest["total"]["documents"] == 3
    examples = build_examples(
        data_dir,
        tokenizer,
        load_layout(LAYOUT),
        load_tap_config(TAPS),
        seed=1234,
        max_context_tokens=16,
        max_taps=12,
        max_target_tokens=8,
        val_fraction=0.25,
    )

    # Every copy gives the same context and target for each word position, so
    # a group is that position in each of the three copies.
    groups: dict[tuple[bytes, bytes], list[bool]] = {}
    for word in range(examples.word_count):
        key = (examples.context(word).tobytes(), examples.target(word).tobytes())
        groups.setdefault(key, []).append(bool(examples.is_val[word]))

    assert groups
    assert all(len(labels) % 3 == 0 for labels in groups.values())
    assert any(len(labels) >= 3 for labels in groups.values())
    assert all(len(set(labels)) == 1 for labels in groups.values())


def test_context_is_cut_to_the_configured_length(built):
    data_dir, tokenizer = built
    short = build_examples(
        data_dir,
        tokenizer,
        load_layout(LAYOUT),
        load_tap_config(TAPS),
        seed=1234,
        max_context_tokens=3,
        max_taps=12,
        max_target_tokens=8,
        val_fraction=0.1,
    )
    lengths = np.diff(short.context_offsets)
    assert int(lengths.max()) <= 3


def test_sampler_mixes_the_configured_share(examples):
    sampler = ExampleSampler(examples, typed_share=0.5, seed=10)
    batch = sampler.batch(20)
    assert sum(prefix is not None for _, prefix in batch) == 10
    assert batch == ExampleSampler(
        examples, typed_share=0.5, seed=10
    ).batch(20)


def test_sampler_returns_to_the_start_of_a_pool(examples):
    sampler = ExampleSampler(examples, typed_share=1.0, seed=11)
    seen = set()
    count = len(examples.typed_pool)
    for _ in range(count):
        word, prefix = sampler.batch(1)[0]
        seen.add((word, prefix))
    assert len(seen) == count


def test_batched_blend_matches_the_scalar_blend():
    layout = load_layout(LAYOUT)
    config = load_tap_config(TAPS)
    word = simulate_word(
        "keyboard", layout, config.level("normal"), random.Random(3)
    )
    letters, weights = blend_taps(
        word.taps, layout, config.blend_k, config.blend_temperature
    )
    assert np.allclose(weights.sum(axis=1), 1.0)
    for tap, row, row_weights in zip(word.taps, letters, weights):
        scalar = {
            entry.letter: entry.weight
            for entry in blend(
                tap.x,
                tap.y,
                layout,
                k=config.blend_k,
                temperature=config.blend_temperature,
            )
        }
        batched = {
            string.ascii_lowercase[int(index)]: float(weight)
            for index, weight in zip(row, row_weights)
        }
        assert batched.keys() == scalar.keys()
        for letter in scalar:
            assert batched[letter] == pytest.approx(scalar[letter], abs=1e-6)
