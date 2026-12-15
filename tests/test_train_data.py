"""Training example tests: option 2, contractions, limits and the sampler."""

from __future__ import annotations

import json
import random
import string
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from keyboard_model.config import load_config
from keyboard_model.data import (
    EXAMPLES_ARRAYS,
    IGNORE_INDEX,
    ExampleSampler,
    blend_taps,
    build_examples,
    examples_cache_key,
    load_examples_cache,
    load_or_build_examples,
    load_tokenizer,
    save_examples_cache,
)
from keyboard_model.download import build
from keyboard_model.taps import WORD_RE, blend, load_layout, load_tap_config, simulate_word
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
    assert examples.typed_examples > 0
    assert examples.stats["next_examples"] == len(examples.next_pool)
    assert examples.stats["typed_examples"] == examples.typed_examples
    assert examples.stats["tokens"] > 0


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


def test_typed_example_stops_after_the_taps_of_its_letters(examples, built):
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
        taps = len(example.tap_positions)
        assert end - start - 1 == taps
        assert len(example.tap_ids) == taps
        assert taps <= examples.max_taps
        assert example.input_ids[end + 1 :] == tuple(target)
        assert example.labels[end + 1 :] == tuple(target)
        assert all(
            value == IGNORE_INDEX for value in example.labels[: end + 1]
        )
        if taps:
            assert len(example.tap_ids[0]) == BLEND_K
            assert all(
                abs(sum(row) - 1.0) < 1e-6 for row in example.tap_weights
            )
        # A longer prefix keeps the taps the shorter one had.
        letters = sum(
            char.isalpha() for char in tokenizer.decode(examples.target(word).tolist())
        )
        longer = min(prefix + 1, letters, examples.max_taps)
        if longer > prefix:
            next_example = examples.example(tokenizer, word, longer)
            assert next_example.tap_ids[:taps] == example.tap_ids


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
    assert examples.typed_counts[contraction] == 2
    target = tuple(examples.target(contraction).tolist())
    assert tokenizer.decode(target) == "I'm"
    assert examples.example(tokenizer, contraction).input_ids[-len(target) - 1 :] == (*target, tokenizer.eos_id)


def test_validation_words_are_not_in_the_training_pools(examples):
    train_words = set(int(word) for word in examples.next_pool)
    val_words = set(int(word) for word in examples.val_next_pool)
    assert train_words & val_words == set()
    typed_train_words = set(int(word) for word in np.flatnonzero(examples.typed_counts))
    assert typed_train_words & set(int(word) for word in examples.val_next_pool) == set()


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
    lengths = short.context_ranges(np.arange(short.word_count))[1]
    assert int(lengths.max()) <= 3


def test_sampler_mixes_the_configured_share(examples):
    sampler = ExampleSampler(examples, typed_share=0.5, seed=10)
    batch = sampler.batch(20)
    assert sum(prefix is not None for _, prefix, _epoch in batch) == 10
    assert batch == ExampleSampler(
        examples, typed_share=0.5, seed=10
    ).batch(20)


def test_sampler_returns_to_the_start_of_a_pool(examples):
    sampler = ExampleSampler(examples, typed_share=1.0, seed=11)
    seen = set()
    count = examples.typed_examples
    for _ in range(count):
        word, prefix, epoch = sampler.batch(1)[0]
        assert epoch == 0
        seen.add((word, prefix))
    assert len(seen) == count


def test_sampler_state_carries_on_with_the_same_batches(examples):
    """A resume restores both walks and the shuffle, not just a seed."""
    sampler = ExampleSampler(examples, typed_share=0.5, seed=13)
    for _ in range(3):
        sampler.batch(8)
    state = sampler.state_dict()
    expected = [sampler.batch(8) for _ in range(4)]
    resumed = ExampleSampler(examples, typed_share=0.5, seed=999)
    resumed.load_state_dict(state)
    assert [resumed.batch(8) for _ in range(4)] == expected


def test_next_word_cycle_covers_every_training_word(examples):
    sampler = ExampleSampler(examples, typed_share=0.0, seed=12)
    wanted = examples.training_word_count
    seen: list[int] = []
    while len(seen) < wanted:
        seen.extend(word for word, _prefix, _epoch in sampler.batch(1))
    assert len(seen) == wanted
    assert len(set(seen)) == wanted
    assert set(seen) == set(examples.next_pool.tolist())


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


def test_the_stream_holds_one_copy_of_each_document(examples, built):
    data_dir, tokenizer = built
    expected_tokens = 0
    expected_words: set[str] = set()
    for shard in sorted((data_dir / "shards").glob("*.jsonl")):
        for line in shard.read_text(encoding="utf-8").splitlines():
            text = json.loads(line)["text"]
            expected_tokens += len(tokenizer.encode(text))
            expected_words.update(WORD_RE.findall(text))

    assert examples.tokens.size == expected_tokens
    assert examples.doc_offsets[-1] == expected_tokens
    decoded = {
        tokenizer.decode(examples.target(word).tolist())
        for word in range(examples.word_count)
    }
    assert decoded
    assert decoded <= expected_words


def test_training_taps_change_between_epochs_and_held_out_taps_do_not(examples, built):
    _, tokenizer = built
    training_word = next(
        int(word)
        for word in np.flatnonzero(examples.typed_counts >= 4)
        if len(examples.example(tokenizer, int(word), 1).tap_ids) > 0
    )
    first = examples.example(tokenizer, training_word, 1, epoch=0)
    again = examples.example(tokenizer, training_word, 1, epoch=0)
    later = examples.example(tokenizer, training_word, 1, epoch=1)
    assert first == again
    assert first.tap_weights != later.tap_weights

    # A held-out word keeps the taps it had in every epoch, so validation and
    # evaluation compare runs on the same input.
    held_out = replace(examples, is_val=examples.is_val.copy())
    held_out.is_val[training_word] = True
    fixed = held_out.example(tokenizer, training_word, 1, epoch=0)
    assert fixed == held_out.example(tokenizer, training_word, 1, epoch=9)


def test_typed_lookup_uses_the_prefix_counts(examples):
    indices = np.arange(examples.typed_examples, dtype=np.int64)
    words, prefixes = examples.locate_typed(indices)
    assert np.all(~examples.is_val[words])
    assert np.all(prefixes >= 1)
    assert np.all(prefixes <= examples.typed_counts[words])
    pairs = np.stack((words, prefixes), axis=1)
    assert np.unique(pairs, axis=0).shape[0] == len(indices)


def test_a_word_that_shares_a_piece_keeps_its_own_target(examples, built):
    _, tokenizer = built
    word = int(np.flatnonzero(examples.typed_counts)[0])
    own = tokenizer.encode("D")
    lengths = examples.target_lengths.copy()
    lengths[word] = 0  # an exception has no stream target
    changed = replace(
        examples,
        target_lengths=lengths,
        exception_words=np.asarray([word], dtype=np.int32),
        exception_offsets=np.asarray([0, len(own)], dtype=np.int64),
        exception_targets=np.asarray(own, dtype=np.int32),
    )

    assert changed.target(word).tolist() == own
    assert changed.word_text(tokenizer, word) == "D"
    example = changed.example(tokenizer, word)
    assert example.labels[-len(own) - 1 :] == (*own, tokenizer.eos_id)
    _starts, _lengths, exceptions = changed.target_ranges(np.asarray([word]))
    assert exceptions.tolist() == [True]


CACHE_SETTINGS = {
    "seed": 1234,
    "max_context_tokens": 16,
    "max_taps": 12,
    "max_target_tokens": 8,
    "val_fraction": 0.1,
}


def _silent(*_args, **_kwargs):
    pass


def test_the_saved_arrays_and_examples_match_a_fresh_build(examples, built, tmp_path):
    data_dir, tokenizer = built
    layout = load_layout(LAYOUT)
    tap_config = load_tap_config(TAPS)
    key = examples_cache_key(
        data_dir,
        tokenizer,
        seed=1234,
        max_taps=12,
        max_target_tokens=8,
        val_fraction=0.1,
    )
    directory = tmp_path / "examples" / key
    assert save_examples_cache(examples, directory, key, log=_silent)

    loaded = load_examples_cache(
        directory,
        key=key,
        layout=layout,
        tap_config=tap_config,
        seed=1234,
        max_context_tokens=16,
        max_taps=12,
    )
    assert loaded is not None
    for name in EXAMPLES_ARRAYS:
        assert np.array_equal(
            np.asarray(getattr(examples, name)),
            np.asarray(getattr(loaded, name)),
        ), name
    assert loaded.stats["words"] == examples.stats["words"]

    words = [
        *examples.next_pool[:10].tolist(),
        *examples.val_next_pool[:10].tolist(),
    ]
    for word in words:
        word = int(word)
        assert loaded.example(tokenizer, word) == examples.example(tokenizer, word)
        for prefix in (1, 2, examples.max_taps):
            assert loaded.example(tokenizer, word, prefix) == examples.example(
                tokenizer, word, prefix
            )
            # Training taps depend on the epoch, so compare a later pass too.
            assert loaded.example(
                tokenizer, word, prefix, epoch=2
            ) == examples.example(tokenizer, word, prefix, epoch=2)

    indices = np.arange(min(64, examples.typed_examples))
    loaded_pairs = loaded.locate_typed(indices)
    fresh_pairs = examples.locate_typed(indices)
    assert np.array_equal(loaded_pairs[0], fresh_pairs[0])
    assert np.array_equal(loaded_pairs[1], fresh_pairs[1])


def test_the_key_covers_the_documents_and_build_settings(built, tmp_path):
    _, tokenizer = built
    data_dir = tmp_path / "build"
    data_dir.mkdir()
    manifest_path = data_dir / "manifest.json"
    manifest = {"name": "tiny", "sources": []}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    settings = {"seed": 1, "max_taps": 12, "max_target_tokens": 8, "val_fraction": 0.1}
    key = examples_cache_key(data_dir, tokenizer, **settings)

    assert examples_cache_key(data_dir, tokenizer, **{**settings, "seed": 2}) != key
    assert (
        examples_cache_key(data_dir, tokenizer, **{**settings, "max_taps": 13})
        != key
    )
    assert (
        examples_cache_key(data_dir, tokenizer, **{**settings, "max_target_tokens": 9})
        != key
    )
    assert (
        examples_cache_key(data_dir, tokenizer, **{**settings, "val_fraction": 0.2})
        != key
    )
    assert (
        examples_cache_key(
            data_dir, tokenizer, **{**settings, "split_rule": "doc-index"}
        )
        != key
    )

    manifest["sources"] = [{"name": "later"}]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert examples_cache_key(data_dir, tokenizer, **settings) != key


def test_a_read_time_setting_reuses_the_cache_and_a_key_setting_does_not(built):
    data_dir, tokenizer = built
    layout = load_layout(LAYOUT)
    tap_config = load_tap_config(TAPS)

    messages: list[str] = []
    first = load_or_build_examples(
        data_dir, tokenizer, layout, tap_config, **CACHE_SETTINGS, log=messages.append
    )
    assert first.stats["examples_cache"]["hit"] is False
    assert any(message.startswith("saved examples to") for message in messages)

    # A shorter context slices the stored stream differently but the arrays
    # are the same, so it must load rather than rebuild.
    messages.clear()
    short = load_or_build_examples(
        data_dir,
        tokenizer,
        layout,
        tap_config,
        **{**CACHE_SETTINGS, "max_context_tokens": 3},
        log=messages.append,
    )
    assert short.stats["examples_cache"]["hit"] is True
    assert any(message.startswith("loaded examples from") for message in messages)
    lengths = short.context_ranges(np.arange(short.word_count))[1]
    assert int(lengths.max()) <= 3

    messages.clear()
    other = load_or_build_examples(
        data_dir,
        tokenizer,
        layout,
        tap_config,
        **{**CACHE_SETTINGS, "seed": 4321},
        log=messages.append,
    )
    assert other.stats["examples_cache"]["hit"] is False
    assert any(message.startswith("saved examples to") for message in messages)


def test_the_cache_can_be_skipped(built):
    data_dir, tokenizer = built
    layout = load_layout(LAYOUT)
    tap_config = load_tap_config(TAPS)
    key = examples_cache_key(
        data_dir,
        tokenizer,
        seed=555,
        max_taps=12,
        max_target_tokens=8,
        val_fraction=0.1,
    )
    directory = data_dir / "examples" / key
    assert not directory.exists()

    built_again = load_or_build_examples(
        data_dir,
        tokenizer,
        layout,
        tap_config,
        **{**CACHE_SETTINGS, "seed": 555},
        cache=False,
        log=_silent,
    )
    assert built_again.word_count > 0
    assert not directory.exists()


def test_a_leftover_temp_directory_is_never_loaded(examples, built):
    data_dir, tokenizer = built
    layout = load_layout(LAYOUT)
    tap_config = load_tap_config(TAPS)
    key = examples_cache_key(
        data_dir,
        tokenizer,
        seed=777,
        max_taps=12,
        max_target_tokens=8,
        val_fraction=0.1,
    )
    root = data_dir / "examples"
    temporary = root / f".tmp-{key}-99999"
    # A valid-looking cache in the directory a killed write would have left.
    assert save_examples_cache(examples, temporary, key, log=_silent)

    messages: list[str] = []
    loaded = load_or_build_examples(
        data_dir,
        tokenizer,
        layout,
        tap_config,
        **{**CACHE_SETTINGS, "seed": 777},
        log=messages.append,
    )
    assert not any(message.startswith("loaded examples from") for message in messages)
    assert any(message.startswith("saved examples to") for message in messages)
    assert loaded.stats["examples_cache"]["hit"] is False
    assert (root / key / "cache.json").is_file()


def test_no_room_for_the_cache_warns_instead_of_failing(
    examples, tmp_path, monkeypatch
):
    import keyboard_model.data as data

    monkeypatch.setattr(
        data.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(total=0, used=0, free=0),
    )
    messages: list[str] = []
    assert not save_examples_cache(
        examples, tmp_path / "examples" / "key", "key", log=messages.append
    )
    assert messages and messages[0].startswith("not caching examples at")


class _SameDtypeKeys(np.ndarray):
    """An array that fails a search whose keys have another dtype: NumPy then
    converts the whole array on every call, 28 ms on a full build (#30)."""

    def __array_function__(self, func, types, args, kwargs):
        if func is np.searchsorted:
            keys = np.asarray(args[1] if len(args) > 1 else kwargs["v"])
            assert keys.dtype == self.dtype, f"searchsorted with {keys.dtype} keys on {self.dtype}"
        return super().__array_function__(func, types, args, kwargs)


def test_exception_lookups_search_with_the_arrays_dtype(examples, built):
    _, tokenizer = built
    strict = replace(
        examples, exception_words=examples.exception_words.view(_SameDtypeKeys)
    )
    assert strict.exception_words.size > 0
    exception = int(strict.exception_words[0])
    words = [exception, np.int64(exception), np.int32(exception)]
    words += [int(word) for word in np.flatnonzero(examples.typed_counts > 0)[:50]]
    for word in words:
        assert strict.target(word).tolist() == examples.target(int(word)).tolist()
    picked = np.asarray([int(word) for word in words], dtype=np.int64)
    assert strict.target_ranges(picked)[2].any()

def _piece(tokenizer, token_id):
    return tokenizer.processor.id_to_piece(int(token_id))


def test_typed_examples_embed_letter_tokens_not_letter_indices(examples, built):
    # #31: training fed blend_taps' letter indices 0-25 to the model as token
    # ids, while evaluation and prediction mapped them to the letter tokens.
    # Expected letters come from the tokens' own pieces, not from
    # letter_token_ids, so a wrong order there fails too.  The fixture holds
    # out no words, so this covers training examples, fixed and per epoch.
    _, tokenizer = built
    first_letter_hits = 0
    words = 0
    for word in np.flatnonzero(examples.typed_counts > 0)[:200]:
        word = int(word)
        prefix = min(3, int(examples.typed_counts[word]))
        for epoch in (None, 0):
            example = examples.example(tokenizer, word, prefix, epoch=epoch)
            for row in example.tap_ids:
                assert all(_piece(tokenizer, value) in string.ascii_lowercase for value in row)
        text = tokenizer.decode(examples.target(word).tolist()).strip().lower()
        example = examples.example(tokenizer, word, prefix)
        if example.tap_ids and text[:1] in string.ascii_lowercase:
            words += 1
            first_letter_hits += _piece(tokenizer, example.tap_ids[0][0]) == text[0]
    # Most first taps land on the word's first letter; a typo may move a few.
    assert words >= 20
    assert first_letter_hits / words > 0.6


def test_a_tap_on_a_key_centre_feeds_that_letters_piece(built):
    from keyboard_model.data import blend_tap_tokens
    from keyboard_model.predict import _build_batch
    from keyboard_model.taps import Tap, WordTaps

    _, tokenizer = built
    layout = load_layout(LAYOUT)
    config = load_tap_config(TAPS)
    keys = sorted(layout.keys, key=lambda key: key.label)
    taps = tuple(Tap(key.x, key.y, key.label) for key in keys)
    letters = "".join(key.label for key in keys)
    assert letters == string.ascii_lowercase

    ids, _weights = blend_tap_tokens(taps, layout, config, tokenizer)
    assert "".join(_piece(tokenizer, row[0]) for row in ids) == letters

    word = WordTaps(
        target=letters, level="clean", taps=taps, errors=(),
        letter_offsets=tuple(range(len(taps) + 1)),
    )
    batch = _build_batch(tokenizer, "my new", word, config, layout)
    nearest = batch["tap_ids"][0, :, 0].tolist()
    assert "".join(_piece(tokenizer, value) for value in nearest) == letters
