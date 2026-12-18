"""Tap and typo simulator tests: layout, determinism, rates and blends."""

from __future__ import annotations

import math
import random
import re
import string
from collections import Counter
from pathlib import Path

import pytest

from keyboard_model.taps import (
    Level,
    Passthrough,
    blend,
    blend_pieces,
    load_layout,
    load_tap_config,
    nearest_key,
    simulate_text,
    simulate_word,
)

ROOT = Path(__file__).resolve().parents[1]
LAYOUT_PATH = ROOT / "configs" / "layouts" / "qwerty.toml"
CONFIG_PATH = ROOT / "tests" / "data" / "taps-guessed.toml"
SHIPPED_CONFIG_PATH = ROOT / "configs" / "taps.toml"


@pytest.fixture(scope="module")
def layout():
    return load_layout(LAYOUT_PATH)


@pytest.fixture(scope="module")
def config():
    return load_tap_config(CONFIG_PATH)


def test_layout_is_the_phone_qwerty_grid(layout):
    assert len(layout.keys) == 26
    assert {key.label for key in layout.keys} == set(string.ascii_lowercase)

    row_starts = {}
    for key in layout.keys:
        row_starts.setdefault(key.y, []).append(key.x)
    assert min(row_starts[0.5]) == pytest.approx(0.5)
    assert min(row_starts[1.5]) == pytest.approx(1.0)
    assert min(row_starts[2.5]) == pytest.approx(2.0)
    assert all(key.width == 1.0 and key.height == 1.0 for key in layout.keys)

    # a sits under the q/w boundary, with z, s and d around its lower edge.
    assert {key.label for key in layout.neighbours["a"]} == {"q", "w", "s", "z"}


def test_config_has_the_three_levels_and_a_level_mix(config):
    names = {level.name for level in config.levels}
    assert {"clean", "normal", "sloppy"} <= names
    assert sum(level.weight for level in config.levels) == pytest.approx(1.0)
    assert config.blend_k == 4
    assert config.blend_temperature > 0


def test_same_seed_and_text_give_the_same_taps(layout, config):
    text = "The quick brown fox jumps over the lazy dog, 42 times!"
    first = simulate_text(text, layout, config, seed=1234)
    second = simulate_text(text, layout, config, seed=1234)
    assert first == second
    assert simulate_text(text, layout, config, seed=4321) != first


def test_clean_level_reads_back_the_intended_letters(layout, config):
    clean = config.level("clean")
    assert clean.neighbour == clean.drop == clean.double == clean.swap == 0
    rng = random.Random(9)
    for _ in range(200):
        length = rng.randint(3, 12)
        word = "".join(rng.choice(string.ascii_lowercase) for _ in range(length))
        result = simulate_word(word, layout, clean, rng)
        assert len(result.taps) == len(word)
        assert result.reading(layout) == word
        assert result.errors == ()


def test_error_rates_match_the_configuration(layout):
    level = Level(
        name="measured",
        weight=1.0,
        scatter_x=0.10,
        scatter_y=0.07,
        neighbour=0.03,
        drop=0.02,
        double=0.02,
        swap=0.02,
    )
    rng = random.Random(2026)
    words = 100_000
    length = 8
    counts: Counter[str] = Counter()
    letters = 0
    pairs = 0
    taps = 0

    for index in range(words):
        start = index % (len(string.ascii_lowercase) - length)
        word = string.ascii_lowercase[start : start + length]
        result = simulate_word(word, layout, level, rng)
        counts.update(error.kind for error in result.errors)
        letters += length
        pairs += length - 1
        taps += len(result.taps)

    assert abs(counts["drop"] / letters - level.drop) < 0.001
    assert abs(counts["double"] / (letters - counts["drop"]) - level.double) < 0.001
    assert abs(counts["swap"] / pairs - level.swap) < 0.001
    assert abs(counts["neighbour"] / taps - level.neighbour) < 0.001


def test_a_level_can_be_forced(layout, config):
    result = simulate_text("Hello, world!", layout, config, seed=1, level="sloppy")
    assert {word.level for word in result.words} == {"sloppy"}


def test_level_mix_chooses_words_by_weight(layout, config):
    text = " ".join(["keyboard"] * 10_000)
    result = simulate_text(text, layout, config, seed=11)
    counts = Counter(word.level for word in result.words)
    for level in config.levels:
        assert abs(counts[level.name] / 10_000 - level.weight) < 0.02


def test_blend_weights_sum_to_one_and_the_nearest_key_wins(layout, config):
    x, y = 2.31, 1.77
    entries = config.blend(x, y, layout)
    assert entries == blend(
        x, y, layout, k=config.blend_k, temperature=config.blend_temperature
    )
    assert len(entries) == 4
    assert sum(entry.weight for entry in entries) == pytest.approx(1.0)
    assert entries[0].letter == nearest_key(x, y, layout).label
    assert entries[0].weight == max(entry.weight for entry in entries)


def test_a_tap_between_two_keys_splits_evenly(layout):
    first = layout.by_label["q"]
    second = layout.by_label["w"]
    x = (first.x + second.x) / 2
    y = first.y

    two = {entry.letter: entry.weight for entry in blend(x, y, layout, k=2)}
    assert two.keys() == {"q", "w"}
    assert two["q"] == pytest.approx(0.5)
    assert two["w"] == pytest.approx(0.5)

    four = {entry.letter: entry.weight for entry in blend(x, y, layout)}
    assert four["q"] == pytest.approx(four["w"])
    assert four["q"] > four["a"]


def test_temperature_controls_how_flat_the_blend_is(layout):
    x, y = 2.31, 1.77
    cold = blend(x, y, layout, temperature=0.1)
    warm = blend(x, y, layout, temperature=10.0)
    assert cold[0].weight > warm[0].weight


def test_blend_can_name_the_tokenizer_pieces(layout):
    x = (layout.by_label["q"].x + layout.by_label["w"].x) / 2
    entries = blend(x, layout.by_label["q"].y, layout, k=2)
    assert [piece for piece, _ in blend_pieces(entries)] == ["q", "w"]
    assert [piece for piece, _ in blend_pieces(entries, word_initial=True)] == [
        "▁q",
        "▁w",
    ]


def test_digits_and_punctuation_pass_through_unchanged(layout, config):
    text = "Hello, world! 42 emails (today) cost $3.50."
    result = simulate_text(text, layout, config, seed=7)

    assert result.original_text() == text
    assert [word.target for word in result.words] == [
        "Hello",
        "world",
        "emails",
        "today",
        "cost",
    ]
    assert result.words[0].reading(layout) == "hello"

    chunks = [
        segment.text
        for segment in result.segments
        if isinstance(segment, Passthrough)
    ]
    assert chunks == [", ", "! 42 ", " (", ") ", " $3.50."]
    assert all(re.search("[A-Za-z]", chunk) is None for chunk in chunks)


def test_a_contraction_is_one_word_and_taps_drop_the_apostrophe(layout, config):
    clean = config.level("clean")
    result = simulate_word("I'm", layout, clean, random.Random(3))
    assert result.target == "I'm"
    assert len(result.taps) == 2
    assert result.reading(layout) == "im"
    assert result.errors == ()

    text = "I'm sure it's fine, don't worry."
    simulated = simulate_text(text, layout, config, seed=4)
    assert simulated.original_text() == text
    assert [word.target for word in simulated.words] == [
        "I'm",
        "sure",
        "it's",
        "fine",
        "don't",
        "worry",
    ]
    assert simulated.words[0].reading(layout) == "im"
    assert simulated.words[2].reading(layout) == "its"
    assert simulated.words[4].reading(layout) == "dont"


def test_apostrophes_must_sit_between_letters(layout, config):
    clean = config.level("clean")
    for word in ("'im", "im'", "i''m", "123", ""):
        with pytest.raises(ValueError):
            simulate_word(word, layout, clean, random.Random(1))


def test_shipped_config_loads_with_weights_summing_to_one():
    shipped = load_tap_config(SHIPPED_CONFIG_PATH)
    assert math.isclose(
        sum(level.weight for level in shipped.levels), 1.0, abs_tol=1e-9
    )
