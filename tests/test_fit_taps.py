"""Tests for fitting the tap simulator's levels to a typing log (#57)."""

from __future__ import annotations

import json
import random
import sqlite3
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from keyboard_model import fit_taps
from keyboard_model.taps import (
    Key,
    Layout,
    Level,
    Tap,
    choose_level,
    load_layout,
    load_tap_config,
    simulate_word,
)

ROOT = Path(__file__).resolve().parents[1]
LAYOUT = load_layout(ROOT / "configs" / "layouts" / "qwerty.toml")
CONFIG = load_tap_config(ROOT / "configs" / "taps.toml")

SCHEMA = """
CREATE TABLE commits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time_ms INTEGER NOT NULL,
    language TEXT NOT NULL,
    typed_text TEXT NOT NULL,
    committed_text TEXT NOT NULL,
    context_before TEXT NOT NULL,
    offered TEXT NOT NULL,
    used_index INTEGER NOT NULL
);
CREATE TABLE letters (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time_ms INTEGER NOT NULL,
    letter TEXT NOT NULL,
    x_offset REAL NOT NULL,
    y_offset REAL NOT NULL
);
CREATE TABLE autocorrections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time_ms INTEGER NOT NULL,
    typed_text TEXT NOT NULL,
    corrected_text TEXT NOT NULL
);
CREATE TABLE undos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time_ms INTEGER NOT NULL,
    corrected_text TEXT NOT NULL,
    restored_text TEXT NOT NULL
);
"""

WORDS = [
    "quick",
    "brown",
    "jumps",
    "keyboard",
    "typing",
    "message",
    "tomorrow",
    "people",
    "because",
    "different",
    "something",
    "between",
    "thought",
    "english",
    "phone",
    "hello",
    "world",
    "window",
    "computer",
    "morning",
    "night",
    "water",
]


def make_simulated_log(
    path: Path,
    count: int,
    *,
    seed: int = 2026,
    words: list[str] | None = None,
    fixed_level: Level | None = None,
    context_marker: str = "",
) -> Path:
    """Write ``count`` words of simulator taps as a HeliBoard-style log."""
    rng = random.Random(seed)
    pool = words or WORDS
    db = sqlite3.connect(path)
    try:
        db.executescript(SCHEMA)
        written = 0
        while written < count:
            target = pool[written % len(pool)]
            level = fixed_level or choose_level(CONFIG.levels, rng)
            word = simulate_word(target, LAYOUT, level, rng)
            if not word.taps:
                continue
            typed = "".join(tap.aim for tap in word.taps)
            base = written * 1000
            for offset, tap in enumerate(word.taps):
                key = LAYOUT.by_label[tap.aim]
                x_offset = (tap.x - key.x) / key.width
                y_offset = (tap.y - key.y) / key.height
                db.execute(
                    "INSERT INTO letters (time_ms, letter, x_offset, y_offset) "
                    "VALUES (?, ?, ?, ?)",
                    (base + 1 + offset, tap.aim, x_offset, y_offset),
                )
            commit_time = base + 500
            db.execute(
                "INSERT INTO commits (time_ms, language, typed_text, "
                "committed_text, context_before, offered, used_index) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    commit_time,
                    "en-US",
                    typed,
                    target,
                    context_marker,
                    json.dumps([typed, target]),
                    -1,
                ),
            )
            # Alternate real autocorrections and strip picks when the typed
            # word differs from the intended word.
            if typed != target and written % 2 == 0:
                db.execute(
                    "INSERT INTO autocorrections (time_ms, typed_text, "
                    "corrected_text) VALUES (?, ?, ?)",
                    (commit_time + 10, typed, target),
                )
            written += 1
        db.commit()
    finally:
        db.close()
    return path


@pytest.fixture(scope="module")
def fitted_simulator(tmp_path_factory):
    path = make_simulated_log(
        tmp_path_factory.mktemp("fit") / "typing_log.db",
        5000,
        context_marker="SECRET_CONTEXT_MARKER",
    )
    result = fit_taps.run_fit(path)
    return result, fit_taps.format_report(result)


def test_fit_recovers_simulator_scatter_weights_and_rates(fitted_simulator):
    result, _ = fitted_simulator
    assert result.words == 5000
    assert result.taps > 0
    assert result.matched > 0
    by_name = {level.name: level for level in result.levels}
    assert tuple(level.name for level in result.levels) == (
        "clean",
        "normal",
        "sloppy",
    )
    assert sum(level.weight for level in result.levels) == pytest.approx(1.0)
    for truth in CONFIG.levels:
        fitted = by_name[truth.name]
        assert fitted.weight == pytest.approx(truth.weight, abs=0.05)
        assert fitted.scatter_x == pytest.approx(truth.scatter_x, rel=0.15)
        assert fitted.scatter_y == pytest.approx(truth.scatter_y, rel=0.15)
        assert fitted.neighbour == pytest.approx(truth.neighbour, abs=0.01)
        assert fitted.drop == pytest.approx(truth.drop, abs=0.01)
        assert fitted.double == pytest.approx(truth.double, abs=0.01)
        assert fitted.swap == pytest.approx(truth.swap, abs=0.01)
    assert result.scatter_x > 0 and result.scatter_y > 0
    assert result.height_width_ratio == pytest.approx(1.0)


def test_fitted_block_is_valid_taps_toml_and_states_ratio(fitted_simulator):
    _, report = fitted_simulator
    assert "key height-to-width ratio = 1.000000" in report
    block_start = report.index("[levels.clean]")
    block = report[block_start:]
    parsed = tomllib.loads(block)
    weights = [parsed["levels"][name]["weight"] for name in fit_taps.LEVEL_NAMES]
    assert sum(weights) == pytest.approx(1.0, abs=1e-9)
    for name in fit_taps.LEVEL_NAMES:
        level = parsed["levels"][name]
        assert set(level) == {
            "weight",
            "scatter_x",
            "scatter_y",
            "neighbour",
            "drop",
            "double",
            "swap",
        }
        assert level["weight"] >= 0
        assert level["scatter_x"] > 0 and level["scatter_y"] > 0
        for rate in ("neighbour", "drop", "double", "swap"):
            assert 0.0 <= level[rate] <= 1.0


def test_geometry_conversion_for_tap_registered_on_neighbouring_key():
    registered = LAYOUT.by_label["f"]
    intended = LAYOUT.by_label["g"]
    tap = Tap(x=registered.x + 0.3, y=registered.y - 0.2, aim="f")

    x, y = fit_taps.offset_from_intended_key(tap, "g", LAYOUT)
    assert x == pytest.approx(registered.x + 0.3 - intended.x)
    assert y == pytest.approx(registered.y - 0.2 - intended.y)
    assert (x, y) == pytest.approx((-0.7, -0.2))

    # The y offset is in key heights; a taller layout scales it to key widths.
    tall = Layout(
        name="tall",
        keys=tuple(
            Key(
                label=key.label,
                x=key.x,
                y=key.y,
                width=key.width,
                height=key.height * 1.25,
            )
            for key in LAYOUT.keys
        ),
    )
    ratio = fit_taps.layout_height_width_ratio(tall)
    assert ratio == pytest.approx(1.25)
    x, y = fit_taps.offset_from_intended_key(tap, "g", tall, ratio)
    assert x == pytest.approx(-0.7)
    assert y == pytest.approx(-0.2 * 1.25)

    # The neighbour is counted as a neighbour error, not a scatter match.
    stats = fit_taps.measure_word("g", (tap,), LAYOUT, 1.0)
    assert stats.neighbour == 1
    assert stats.matched == 0


def test_fewer_than_300_words_refuses_with_count(tmp_path):
    clean = CONFIG.level("clean")
    too_few = make_simulated_log(
        tmp_path / "too_few.db", 299, fixed_level=clean
    )
    with pytest.raises(ValueError) as caught:
        fit_taps.run_fit(too_few)
    message = str(caught.value)
    assert "299" in message
    assert "300" in message

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "keyboard_model.fit_taps",
            str(too_few),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode != 0
    assert result.stdout == ""
    assert "299" in result.stderr
    assert "300" in result.stderr
    assert "[levels." not in result.stderr

    enough = make_simulated_log(tmp_path / "enough.db", 300, fixed_level=clean)
    assert fit_taps.run_fit(enough).words == 300


def test_heliboard_before_limits_the_commits_used(tmp_path):
    clean = CONFIG.level("clean")
    path = make_simulated_log(tmp_path / "cutoff.db", 300, fixed_level=clean)
    # Commit times are 500, 1500, ..., 299500.
    with pytest.raises(ValueError) as caught:
        fit_taps.run_fit(path, heliboard_before=150_000)
    assert "150" in str(caught.value)
    result = fit_taps.run_fit(path, heliboard_before=300_000)
    assert result.words == 300


def test_output_never_prints_words_letters_or_context(tmp_path):
    secrets = ["qxvzk", "wjmnb", "zztqy", "ktrvp", "mbxqz", "vqzwx"]
    context = "CONTEXT_SECRET_MARKER_7391"
    path = make_simulated_log(
        tmp_path / "private_like.db",
        300,
        words=secrets,
        fixed_level=CONFIG.level("normal"),
        context_marker=context,
    )
    before = set(tmp_path.iterdir())
    result = fit_taps.run_fit(path)
    report = fit_taps.format_report(result)
    assert context not in report
    for word in secrets:
        assert word not in report
    assert "Words used: 300" in report
    assert "Taps used:" in report

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "keyboard_model.fit_taps",
            str(path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    assert context not in completed.stdout
    assert context not in completed.stderr
    for word in secrets:
        assert word not in completed.stdout
        assert word not in completed.stderr
    assert set(tmp_path.iterdir()) == before


def test_intended_word_uses_corrected_or_picked_word(tmp_path):
    clean = Level("clean", 1.0, 0.02, 0.02, 0.0, 0.0, 0.0, 0.0)
    path = make_simulated_log(
        tmp_path / "intended.db", 300, fixed_level=clean
    )
    # All generated commits have either the typed word or a corrected/picked
    # intended word; each alignment should see the simulated taps cleanly.
    result = fit_taps.run_fit(path)
    assert result.words == 300
    assert result.drop == 0
    assert result.swap == 0
