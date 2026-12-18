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
    Level,
    Tap,
    choose_level,
    load_layout,
    load_tap_config,
    simulate_word,
)

ROOT = Path(__file__).resolve().parents[1]
LAYOUT = load_layout(ROOT / "configs" / "layouts" / "qwerty.toml")
CONFIG = load_tap_config(ROOT / "tests" / "data" / "taps-guessed.toml")
# HeliBoard default portrait geometry: key height / key width.
HELIBOARD_RATIO = 0.2060375 * 0.618 / 0.08911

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
    key_height_ratio: float = HELIBOARD_RATIO,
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
                # The log's y offset is in key heights; the simulator's
                # scatter_y is in key widths like scatter_x.
                y_offset = (tap.y - key.y) / key.height / key_height_ratio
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
    assert result.words + result.completions_left_out == 5000
    assert result.words > 4900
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
    assert result.height_width_ratio == pytest.approx(HELIBOARD_RATIO)


def test_default_key_height_ratio_comes_from_heliboard_portrait_geometry(
    fitted_simulator,
):
    result, report = fitted_simulator
    assert result.height_width_ratio == pytest.approx(HELIBOARD_RATIO)
    assert fit_taps.HELIBOARD_DEFAULT_KEY_HEIGHT_RATIO == pytest.approx(
        HELIBOARD_RATIO
    )
    assert f"key height-to-width ratio = {HELIBOARD_RATIO:.6f}" in report


def test_key_height_ratio_option_overrides_y_conversion_and_is_printed(
    tmp_path,
):
    clean = CONFIG.level("clean")
    ratio = 1.25
    path = make_simulated_log(
        tmp_path / "ratio.db",
        300,
        fixed_level=clean,
        key_height_ratio=ratio,
    )
    result = fit_taps.run_fit(path, key_height_ratio=ratio)
    assert result.height_width_ratio == pytest.approx(ratio)
    assert result.scatter_y == pytest.approx(clean.scatter_y, rel=0.2)
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "keyboard_model.fit_taps",
            str(path),
            "--key-height-ratio",
            str(ratio),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    assert "key height-to-width ratio = 1.250000" in completed.stdout


def test_fitted_block_is_valid_taps_toml_and_states_ratio(fitted_simulator):
    _, report = fitted_simulator
    assert f"key height-to-width ratio = {HELIBOARD_RATIO:.6f}" in report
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
    tap = Tap(x=registered.x + 0.3, y=registered.y - 0.2, aim="f")

    x, y = fit_taps.offset_from_intended_key(tap, "g", LAYOUT)
    horizontal_pitch = 0.10 / 0.08911
    assert x == pytest.approx(0.3 - horizontal_pitch)
    assert y == pytest.approx(-0.2 * HELIBOARD_RATIO)

    # A custom height/width ratio scales the y offset in key heights.
    geometry = fit_taps.TapGeometry(key_height_ratio=1.25)
    x, y = fit_taps.offset_from_intended_key(tap, "g", LAYOUT, geometry)
    assert x == pytest.approx(0.3 - horizontal_pitch)
    assert y == pytest.approx(-0.2 * 1.25)

    # The neighbour is counted as a neighbour error, not a scatter match.
    stats = fit_taps.measure_word("g", (tap,), LAYOUT, HELIBOARD_RATIO)
    assert stats.neighbour == 1
    assert stats.matched == 0


def test_neighbour_offsets_use_real_key_pitch_including_gaps():
    # Same-row neighbour: one column pitch, including the horizontal gap.
    f = LAYOUT.by_label["f"]
    tap = Tap(x=f.x + 0.3, y=f.y - 0.2, aim="f")
    x, y = fit_taps.offset_from_intended_key(tap, "g", LAYOUT)
    assert x == pytest.approx(-0.822208506340478)
    assert y == pytest.approx(-0.285784255414656)

    # Row neighbour: one row pitch, including the vertical gap, and the
    # half-column row shift is also in real key widths.
    t = LAYOUT.by_label["t"]
    f_centre = Tap(x=f.x, y=f.y, aim="f")
    x, y = fit_taps.offset_from_intended_key(f_centre, "t", LAYOUT)
    assert x == pytest.approx((f.x - t.x) * 1.122208506340478)
    assert y == pytest.approx(1.673527494108405)


def test_double_repeating_adjacent_letter_is_not_a_neighbour_error():
    taps = tuple(
        Tap(
            x=LAYOUT.by_label[letter].x,
            y=LAYOUT.by_label[letter].y,
            aim=letter,
        )
        for letter in "messaage"
    )
    stats = fit_taps.measure_word("message", taps, LAYOUT, HELIBOARD_RATIO)
    assert stats.double == 1
    assert stats.neighbour == 0
    assert stats.drop == 0
    assert stats.matched == 7


def test_insert_not_repeating_checks_the_letter_it_sits_beside():
    taps = tuple(
        Tap(
            x=LAYOUT.by_label[letter].x,
            y=LAYOUT.by_label[letter].y,
            aim=letter,
        )
        for letter in "tjhe"
    )
    stats = fit_taps.measure_word("the", taps, LAYOUT, HELIBOARD_RATIO)
    assert stats.double == 1
    assert stats.neighbour == 1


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
        fixed_level=CONFIG.level("clean"),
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


def test_undone_autocorrection_uses_restored_right_word(tmp_path):
    clean = CONFIG.level("clean")
    path = make_simulated_log(tmp_path / "undo.db", 300, fixed_level=clean)
    db = sqlite3.connect(path)
    try:
        base = 301000
        for offset, letter in enumerate("teh"):
            db.execute(
                "INSERT INTO letters (time_ms, letter, x_offset, y_offset) "
                "VALUES (?, ?, ?, ?)",
                (base + 1 + offset, letter, 0.0, 0.0),
            )
        db.execute(
            "INSERT INTO commits (time_ms, language, typed_text, "
            "committed_text, context_before, offered, used_index) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                base + 500,
                "en-US",
                "teh",
                "the",
                "",
                json.dumps(["teh", "the"]),
                -1,
            ),
        )
        db.execute(
            "INSERT INTO autocorrections (time_ms, typed_text, corrected_text) "
            "VALUES (?, ?, ?)",
            (base + 510, "teh", "the"),
        )
        db.execute(
            "INSERT INTO undos (time_ms, corrected_text, restored_text) "
            "VALUES (?, ?, ?)",
            (base + 520, "the", "teh"),
        )
        db.commit()
    finally:
        db.close()

    result = fit_taps.run_fit(path)
    assert result.words == 301
    assert result.swap == 0


def test_strip_completion_is_left_out_and_counted(tmp_path):
    clean = CONFIG.level("clean")
    path = make_simulated_log(
        tmp_path / "completion.db", 300, fixed_level=clean
    )
    db = sqlite3.connect(path)
    try:
        base = 301000
        for offset, letter in enumerate("hel"):
            db.execute(
                "INSERT INTO letters (time_ms, letter, x_offset, y_offset) "
                "VALUES (?, ?, ?, ?)",
                (base + 1 + offset, letter, 0.0, 0.0),
            )
        db.execute(
            "INSERT INTO commits (time_ms, language, typed_text, "
            "committed_text, context_before, offered, used_index) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                base + 500,
                "en-US",
                "hel",
                "hello",
                "",
                json.dumps(["hel", "hello"]),
                1,
            ),
        )
        db.commit()
    finally:
        db.close()

    result = fit_taps.run_fit(path)
    assert result.words == 300
    assert result.drop == 0
    assert result.completions_left_out == 1
    assert "Completions left out: 1" in fit_taps.format_report(result)


def test_log_is_read_only_and_keeps_sqlite_temp_store_in_memory(
    tmp_path, monkeypatch
):
    clean = CONFIG.level("clean")
    path = make_simulated_log(
        tmp_path / "readonly.db", 300, fixed_level=clean
    )
    statements: list[str] = []
    connections: list[tuple[tuple, dict]] = []
    real_connect = sqlite3.connect

    def spy_connect(*args, **kwargs):
        connection = real_connect(*args, **kwargs)
        connection.set_trace_callback(statements.append)
        connections.append((args, kwargs))
        return connection

    monkeypatch.setattr(sqlite3, "connect", spy_connect)
    fit_taps.run_fit(path)

    assert any(
        "mode=ro" in str(args[0]) and kwargs.get("uri") is True
        for args, kwargs in connections
    )
    upper = [statement.strip().upper() for statement in statements]
    pragma_index = next(
        index
        for index, statement in enumerate(upper)
        if statement.startswith("PRAGMA TEMP_STORE")
        and "MEMORY" in statement
    )
    first_select = next(
        index
        for index, statement in enumerate(upper)
        if statement.startswith("SELECT")
    )
    assert pragma_index < first_select
