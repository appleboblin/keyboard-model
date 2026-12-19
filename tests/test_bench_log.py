"""Tests for the HeliBoard typing-log comparison benchmark (#46)."""

from __future__ import annotations

import json
import math
import sqlite3
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from keyboard_model import bench_log
from keyboard_model.taps import blend, load_layout

ROOT = Path(__file__).resolve().parents[1]
LAYOUT = load_layout(ROOT / "configs" / "layouts" / "qwerty.toml")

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
CREATE TABLE zhuyin_picks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time_ms INTEGER NOT NULL,
    reading TEXT NOT NULL,
    candidates TEXT NOT NULL,
    picked_index INTEGER NOT NULL,
    picked_text TEXT NOT NULL,
    partial INTEGER NOT NULL
);
"""

DELETES_SCHEMA = """
CREATE TABLE deletes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time_ms INTEGER NOT NULL,
    count INTEGER NOT NULL,
    kind TEXT NOT NULL
);
"""


def make_log(
    path: Path,
    *,
    commits: list[tuple],
    letters: list[tuple],
    undos: list[tuple] = (),
    autocorrections: list[tuple] = (),
    deletes: list[tuple] = (),
    with_predicted: bool = False,
    with_deletes: bool = False,
) -> Path:
    """Write a small synthetic log with HeliBoard's exported schema."""
    db = sqlite3.connect(path)
    try:
        db.executescript(SCHEMA)
        if with_deletes or deletes:
            db.executescript(DELETES_SCHEMA)
        if with_predicted:
            db.execute(
                "ALTER TABLE commits ADD COLUMN predicted TEXT NOT NULL DEFAULT ''"
            )
        for commit in commits:
            if len(commit) == 8:
                if not with_predicted:
                    raise ValueError("predicted commit needs with_predicted=True")
                (
                    time_ms,
                    language,
                    typed,
                    committed,
                    context,
                    offered,
                    used,
                    predicted,
                ) = commit
            else:
                time_ms, language, typed, committed, context, offered, used = commit
                predicted = []
            if with_predicted:
                predicted_text = (
                    "" if not predicted else json.dumps(predicted)
                )
                db.execute(
                    "INSERT INTO commits (time_ms, language, typed_text, "
                    "committed_text, context_before, offered, used_index, predicted) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        time_ms,
                        language,
                        typed,
                        committed,
                        context,
                        json.dumps(offered),
                        used,
                        predicted_text,
                    ),
                )
            else:
                db.execute(
                    "INSERT INTO commits (time_ms, language, typed_text, "
                    "committed_text, context_before, offered, used_index) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        time_ms,
                        language,
                        typed,
                        committed,
                        context,
                        json.dumps(offered),
                        used,
                    ),
                )
        for time_ms, letter, x, y in letters:
            db.execute(
                "INSERT INTO letters (time_ms, letter, x_offset, y_offset) "
                "VALUES (?, ?, ?, ?)",
                (time_ms, letter, x, y),
            )
        for time_ms, typed, corrected in autocorrections:
            db.execute(
                "INSERT INTO autocorrections (time_ms, typed_text, corrected_text) "
                "VALUES (?, ?, ?)",
                (time_ms, typed, corrected),
            )
        for time_ms, corrected, restored in undos:
            db.execute(
                "INSERT INTO undos (time_ms, corrected_text, restored_text) "
                "VALUES (?, ?, ?)",
                (time_ms, corrected, restored),
            )
        for time_ms, count, kind in deletes:
            db.execute(
                "INSERT INTO deletes (time_ms, count, kind) VALUES (?, ?, ?)",
                (time_ms, count, kind),
            )
        db.commit()
    finally:
        db.close()
    return path


def word_letters(time_ms: int, word: str, offset_ms: int = 10) -> list[tuple]:
    return [
        (time_ms + index * offset_ms, letter, 0.0, 0.0)
        for index, letter in enumerate(word)
    ]


def test_skip_rules_ignore_search_boxes_no_tap_commits_and_other_languages(tmp_path):
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[
            (1_000, "en-US", "hellp", "hello", "", ["hellp", "hello"], 1),
            # A tapped suggestion with nothing typed: no taps since the commit above.
            (2_000, "en-US", "", "world", "hello ", ["world"], 0),
            # Non-English commit: skipped.
            (3_000, "zh-Hant", "", "你好", "", ["你好"], 0),
            (4_000, "en-GB", "wrold", "world", "hello ", ["wrold", "world"], 1),
        ],
        letters=[
            *word_letters(500, "hellp"),
            # Letters after the zh-Hant commit belong to the next English commit.
            *word_letters(3_200, "wrold"),
            # Letters tapped after the last commit (a search box with no commit).
            (5_000, "q", 0.0, 0.0),
            (5_100, "w", 0.0, 0.0),
            (5_200, "e", 0.0, 0.0),
        ],
        undos=[],
        autocorrections=[(1_050, "hellp", "hello")],
    )
    data = bench_log.load_log(path)
    assert len(data.commits) == 4
    assert len(data.letters) == 13

    cases, skipped = bench_log.build_cases(data, LAYOUT)

    assert [case.commit.typed_text for case in cases] == ["hellp", "wrold"]
    assert skipped.non_english_commits == 1
    assert skipped.english_no_taps == 1
    assert skipped.taps_mismatch == 0
    assert skipped.uncommitted_letter_rows == 3
    assert len(cases[0].taps) == 5
    assert cases[1].taps  # letters at 500.. were consumed by the first commit


def test_undo_makes_the_restored_word_right(tmp_path):
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[
            (1_000, "en-US", "teh", "the", "I saw ", ["teh", "the"], 1),
            (2_000, "en-US", "teh", "the", "I saw ", ["teh", "the"], 1),
            (3_000, "en-US", "helo", "hello", "the ", ["helo", "helo"], 0),
        ],
        letters=[
            *word_letters(500, "teh"),
            *word_letters(1_500, "teh"),
            *word_letters(2_500, "helo"),
        ],
        autocorrections=[(1_050, "teh", "the"), (2_050, "teh", "the"), (3_050, "helo", "hello")],
        undos=[(1_500, "the", "teh")],
    )
    data = bench_log.load_log(path)
    rights = bench_log.right_words(data.commits, data.undos)
    assert rights[1] == "teh"
    assert rights[2] == "the"
    assert rights[3] == "hello"

    cases, _ = bench_log.build_cases(data, LAYOUT)
    right = {case.commit.id: case.right for case in cases}
    assert right == {1: "teh", 2: "the", 3: "hello"}

    tally = bench_log.Tally()
    guesses = {
        1: ["the", "teh"],  # top wrong; top-3 right
        2: ["teh", "the"],  # top wrong; top-3 right, breaks HeliBoard
        3: ["hello", "helo"],  # top right, fixes HeliBoard
    }
    for case in cases:
        tally.add(case, guesses[case.commit.id])
    # Commit 1 was undone, so the typed word "teh" is already right.
    right_group = tally.groups[bench_log.GROUP_RIGHT]
    differs = tally.groups[bench_log.GROUP_DIFFERS]
    assert right_group.words == 1
    assert right_group.heliboard_right == 0
    assert right_group.model_top1 == 0
    assert right_group.model_top3 == 1
    assert differs.words == 2
    assert differs.heliboard_words == 2
    assert differs.heliboard_right == 2
    assert differs.model_top1 == 1
    assert differs.model_top3 == 2
    assert tally.total.fixes == 0  # commit 3 autocorrected hello was right
    assert tally.total.breaks == 1  # commit 2: space would commit "the"


def test_date_split_counts_heliboard_only_before_cutoff_and_model_everywhere(tmp_path):
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[
            # Before cutoff: typed already right; HeliBoard right, model wrong -> break.
            (1_000, "en-US", "the", "the", "", ["the", "the"], -1),
            # Before cutoff: typed differs; HeliBoard wrong, model top-1 right -> fix.
            (2_000, "en-US", "wrold", "world", "the ", ["wrold", "word", "world"], 2),
            # Exactly at cutoff: not before, so HeliBoard does not count it.
            (3_000, "en-US", "mispell", "misspell", "world ", ["mispell", "misspell"], 1),
            # After cutoff: model still scored.
            (4_000, "en-US", "recieve", "receive", "misspell ", ["recieve", "receive"], 1),
        ],
        letters=[
            *word_letters(500, "the"),
            *word_letters(1_500, "wrold"),
            *word_letters(2_500, "mispell"),
            *word_letters(3_500, "recieve"),
        ],
    )
    data = bench_log.load_log(path)
    cases, _ = bench_log.build_cases(data, LAYOUT)
    tally = bench_log.Tally(heliboard_before=3_000)
    guesses = {
        "the": ["teh", "the"],
        "world": ["world", "word"],
        "misspell": ["mispell", "misspell"],
        "receive": ["receive", "recieve"],
    }
    for case in cases:
        tally.add(case, guesses[case.right])

    right_group = tally.groups[bench_log.GROUP_RIGHT]
    differs = tally.groups[bench_log.GROUP_DIFFERS]
    assert right_group.words == 1
    assert right_group.heliboard_words == 1
    assert right_group.heliboard_right == 1
    assert right_group.model_top1 == 0
    assert right_group.breaks == 1
    assert differs.words == 3
    # Only the first "wrold" record is before the cutoff for HeliBoard.
    assert differs.heliboard_words == 1
    assert differs.heliboard_right == 0
    assert differs.model_top1 == 2
    assert differs.model_top3 == 3
    assert tally.total.heliboard_words == 2
    assert tally.total.heliboard_right == 1
    assert tally.total.model_top1 == 2
    assert tally.total.model_top3 == 4
    assert tally.total.fixes == 1
    assert tally.total.breaks == 1
    assert tally.total.heliboard_words == 2
    assert tally.total.heliboard_strip_right == 2
    assert tally.total.model_strip_right == 2
    assert tally.total.model_adds_right == 0
    assert tally.total.model_loses_right == 0

    report = bench_log.format_report(
        bench_log.BenchResult(
            tally=tally,
            skipped=bench_log.SkipCounts(),
            heliboard_before=3_000,
            elapsed_seconds=0.2,
            searches=4,
        )
    )
    assert "typed word already right: 1" in report
    assert "HeliBoard's space right" in report
    assert "HeliBoard's space counted on 2 of 4 words" in report
    assert "Words picked from the strip: 1 of 2" in report
    assert "model counted on all 4" in report
    assert "1/2 (50.0%)" in report
    assert "2/4 (50.0%)" in report
    assert "4/4 (100.0%)" in report
    assert "50.00 ms/word" in report


def test_tap_mapping_matches_the_app_layout():
    # Centres recorded in QwertyTapBlend.kt for the app's layout.
    published = {
        "q": (0.5, 0.5),
        "a": (1.0, 1.5),
        "f": (4.0, 1.5),
        "g": (5.0, 1.5),
        "m": (8.0, 2.5),
    }
    for letter, (x, y) in published.items():
        assert LAYOUT.by_label[letter].x == pytest.approx(x)
        assert LAYOUT.by_label[letter].y == pytest.approx(y)
        assert bench_log.map_tap(letter, 0.0, 0.0, LAYOUT) == pytest.approx((x, y))

    for letter in "abcdefghijklmnopqrstuvwxyz":
        key = LAYOUT.by_label[letter]
        assert bench_log.map_tap(letter, 0.0, 0.0, LAYOUT) == (key.x, key.y)
        # Shifted/capital letters map to the same lowercase key centre.
        assert bench_log.map_tap(letter.upper(), 0.0, 0.0, LAYOUT) == (key.x, key.y)

    # Half a key right of f is (4.5, 1.5), equidistant from f and g.
    x, y = bench_log.map_tap("f", 0.5, 0.0, LAYOUT)
    assert (x, y) == pytest.approx((4.5, 1.5))
    entries = blend(x, y, LAYOUT)
    assert [entry.letter for entry in entries[:2]] == ["f", "g"]
    assert entries[0].weight == pytest.approx(entries[1].weight)

    # Offsets in key widths and heights add to the key centre, as in the app.
    assert bench_log.map_tap("f", -0.3, 0.2, LAYOUT) == pytest.approx((3.7, 1.7))
    # EnglishTapMappingTest's 0.3-right, 0.2-up tap of f maps to (4.3, 1.3).
    assert bench_log.map_tap("f", 0.3, -0.2, LAYOUT) == pytest.approx((4.3, 1.3))
    # QwertyTapBlendTest's blend at (4.3, 1.5): f, g, t, c with these weights.
    entries = blend(*bench_log.map_tap("f", 0.3, 0.0, LAYOUT), LAYOUT)
    assert [entry.letter for entry in entries] == ["f", "g", "t", "c"]
    assert [entry.weight for entry in entries] == pytest.approx(
        [0.41238125, 0.27642742, 0.15948474, 0.15170658], abs=1e-6
    )


def test_map_letters_caps_taps_and_stops_at_a_non_letter():
    letters = [
        bench_log.LogLetter(index, index, "f", 0.0, 0.0)
        for index in range(bench_log.MAX_TAPS + 5)
    ]
    assert len(bench_log.map_letters(letters, LAYOUT)) == bench_log.MAX_TAPS

    stopped = bench_log.map_letters(
        [
            bench_log.LogLetter(1, 1, "t", 0.0, 0.0),
            bench_log.LogLetter(2, 2, "é", 0.0, 0.0),
            bench_log.LogLetter(3, 3, "e", 0.0, 0.0),
        ],
        LAYOUT,
    )
    assert [tap.aim for tap in stopped] == ["t"]


def test_parse_time_accepts_iso_and_epoch_milliseconds():
    assert bench_log.parse_time("1700000000123") == 1_700_000_000_123
    assert bench_log.parse_time("2026-12-16T00:00:00+00:00") == 1_797_379_200_000
    assert bench_log.parse_time("2026-12-16T00:00:00Z") == 1_797_379_200_000
    with pytest.raises(Exception):
        bench_log.parse_time("not a time")


def test_missing_model_is_an_error_and_empty_log_writes_no_examples(tmp_path):
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[
            (1_000, "en-US", "teh", "the", "", ["teh", "the"], 1),
            (2_000, "en-US", "", "past", "the ", ["past"], 0),
        ],
        letters=word_letters(500, "teh"),
    )
    with pytest.raises(FileNotFoundError):
        bench_log.run_bench(path, tmp_path / "missing.gguf")
    empty = make_log(
        tmp_path / "empty.db",
        commits=[],
        letters=[],
    )
    # A dummy model file is enough when there are no cases to score.
    model = tmp_path / "model-q6_k.gguf"
    model.write_bytes(b"not loaded")
    (tmp_path / "letter-embeddings.json").write_text("{}", encoding="utf-8")
    examples = tmp_path / "examples.jsonl"
    result = bench_log.run_bench(empty, model, examples_path=examples)
    assert result.searches == 0
    assert examples.read_text(encoding="utf-8") == ""
    assert "no searches" in bench_log.format_report(result)


def test_heliboard_space_uses_autocorrection_typed_word_and_counts_strip_picks(tmp_path):
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[
            # Space alone commits the typed word, not offered[1] ("stores").
            (1_000, "en-US", "store", "store", "", ["store", "stores", "stored"], -1),
            # The autocorrection logged just after the commit is what space commits.
            (2_000, "en-US", "teh", "the", "", ["teh", "wrong"], -1),
            # Picked from the strip with no autocorrection: space would not give it.
            (3_000, "en-US", "wrold", "world", "", ["wrold", "world"], 1),
        ],
        letters=[
            *word_letters(500, "store"),
            *word_letters(1_500, "teh"),
            *word_letters(2_500, "wrold"),
        ],
        autocorrections=[(2_050, "teh", "the")],
    )
    data = bench_log.load_log(path)
    assert len(data.autocorrections) == 1
    cases, skipped = bench_log.build_cases(data, LAYOUT)
    assert skipped.uncommitted_letter_rows == 0
    by_typed = {case.commit.typed_text: case for case in cases}
    assert by_typed["store"].heliboard_space == "store"
    assert not by_typed["store"].picked_from_strip
    assert by_typed["teh"].heliboard_space == "the"
    assert not by_typed["teh"].picked_from_strip
    assert by_typed["wrold"].heliboard_space is None
    assert by_typed["wrold"].picked_from_strip

    tally = bench_log.Tally()
    guesses = {"store": ["store"], "the": ["the"], "world": ["world"]}
    for case in cases:
        tally.add(case, guesses[case.right])
    assert tally.total.words == 3
    assert tally.total.heliboard_words == 3
    assert tally.total.heliboard_right == 2
    assert tally.total.picked_from_strip == 1
    report = bench_log.format_report(
        bench_log.BenchResult(
            tally=tally,
            skipped=skipped,
            heliboard_before=None,
            elapsed_seconds=0.0,
            searches=3,
        )
    )
    assert "HeliBoard's space right" in report
    assert "Words picked from the strip: 1 of 3" in report


def test_taps_match_the_typed_word_and_drop_uncommitted_rows(tmp_path):
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[
            (1_000, "en-US", "store", "store", "", ["store"], -1),
            (2_000, "en-US", "store", "store", "", ["store"], -1),
            (3_000, "en-US", "", "world", "", ["world"], -1),
            (4_000, "en-US", "store", "store", "", ["store"], -1),
        ],
        letters=[
            # Abandoned search-box run "abc" followed by "store".
            *word_letters(500, "abcstore"),
            # Typed "stp", backspaced it and typed "store".
            *word_letters(1_500, "stpstore"),
            # Letters deleted before a next-word pick with an empty typed word.
            *word_letters(2_500, "xyz"),
            # Backspacing with an overlapping prefix leaves taps that don't match.
            *word_letters(3_500, "stpore"),
            (5_000, "q", 0.0, 0.0),
            (5_100, "w", 0.0, 0.0),
            (5_200, "e", 0.0, 0.0),
        ],
    )
    data = bench_log.load_log(path)
    cases, skipped = bench_log.build_cases(data, LAYOUT)
    assert [case.commit.typed_text for case in cases] == ["store", "store"]
    assert [
        "".join(str(tap.aim) for tap in case.taps) for case in cases
    ] == ["store", "store"]
    assert skipped.english_no_taps == 1
    assert skipped.taps_mismatch == 1
    assert skipped.non_english_commits == 0
    # 3 extra rows in abcstore + 3 in stpstore + 3 xyz + 6 stpore + 3 trailing.
    assert skipped.uncommitted_letter_rows == 18


def test_backspace_and_retype_word_is_recovered_and_deleted_attempt_scored(
    tmp_path, monkeypatch
):
    # Typed "flopr", backspaced the last two letters, retyped "rp" -> "florp".
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[(1_000, "en-US", "florp", "florp", "", ["florp"], -1)],
        letters=[
            *word_letters(500, "flopr"),
            *word_letters(800, "rp"),
        ],
        deletes=[(650, 2, "composing")],
        with_deletes=True,
    )
    data = bench_log.load_log(path)
    assert data.has_deletes_table is True
    assert [(delete.time_ms, delete.count, delete.kind) for delete in data.deletes] == [
        (650, 2, "composing")
    ]

    cases, skipped = bench_log.build_cases(data, LAYOUT)
    assert skipped.taps_mismatch == 0
    assert skipped.uncommitted_letter_rows == 0
    assert len(cases) == 1
    case = cases[0]
    assert case.recovered is True
    assert "".join(tap.aim for tap in case.taps) == "florp"
    assert "".join(tap.aim for tap in case.deleted_taps) == "flopr"
    assert case.deleted_typed_text == "flopr"

    seen_aims = []

    class FakeScorer:
        def __init__(self, *args, **kwargs):
            pass

        def guesses(self, context_before, taps):
            aim = "".join(tap.aim for tap in taps)
            if not aim:
                return ["florp"]
            seen_aims.append(aim)
            if aim == "flopr":
                return ["florn", "florp", "flor"]
            return ["florp", "florn", "flor"]

        def close(self):
            pass

    monkeypatch.setattr(bench_log, "ModelScorer", FakeScorer)
    model = tmp_path / "model-q6_k.gguf"
    model.write_bytes(b"not loaded")
    (tmp_path / "letter-embeddings.json").write_text("{}", encoding="utf-8")

    result = bench_log.run_bench(path, model)
    assert seen_aims == ["florp", "flopr"]
    assert result.searches == 3  # typed word, deleted attempt, next word
    assert result.recovered_words == 1
    assert (result.tally.total.words, result.tally.total.model_top1) == (1, 1)
    assert result.tally.total.model_top3 == 1
    attempts = result.tally.deleted_attempts
    assert (attempts.words, attempts.model_top1, attempts.model_top3) == (1, 0, 1)

    report = bench_log.format_report(result)
    assert "Recovered from composing deletes: 1" in report
    deleted_line = next(
        line for line in report.splitlines() if line.startswith("Deleted attempts")
    )
    assert deleted_line.startswith(
        "Deleted attempts (taps before first composing delete): 1 words, "
        "model top 1 right: 0/1 (0.0%), model top 3 right: 1/1 (100.0%)"
    )
    assert "HeliBoard" not in deleted_line
    assert "0 commits with a non-composing delete" in report
    for private in ("florp", "flopr"):
        assert private not in report


def test_composing_delete_of_unlogged_connector_falls_back_to_unreplayed_rows(
    tmp_path,
):
    # Typed "can'", backspaced the apostrophe (a word connector in the
    # composer but not logged as a letter row), and committed "can". The
    # composing delete count is 1, which drops the logged "n" on replay.
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[(1_000, "en-US", "can", "can", "", ["can"], -1)],
        letters=word_letters(500, "can"),
        deletes=[(550, 1, "composing")],
        with_deletes=True,
    )
    data = bench_log.load_log(path)
    cases, skipped = bench_log.build_cases(data, LAYOUT)
    assert [case.commit.typed_text for case in cases] == ["can"]
    assert "".join(tap.aim for tap in cases[0].taps) == "can"
    assert cases[0].recovered is False
    assert cases[0].deleted_taps == ()
    assert skipped.taps_mismatch == 0
    assert skipped.uncommitted_letter_rows == 0


def test_composing_delete_that_drops_no_letter_rows_is_not_recovered(tmp_path):
    # A swiped word rejected with backspace logs a composing delete with no
    # letter rows; typing the word on keys afterwards is not a recovery. A
    # zero-count composing delete after letter rows also drops nothing.
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[
            (1_000, "en-US", "florp", "florp", "", ["florp"], -1),
            (3_000, "en-US", "florp", "florp", "", ["florp"], -1),
        ],
        letters=[
            *word_letters(800, "florp"),
            *word_letters(2_500, "florp"),
        ],
        deletes=[(600, 3, "composing"), (2_560, 0, "composing")],
        with_deletes=True,
    )
    data = bench_log.load_log(path)
    cases, skipped = bench_log.build_cases(data, LAYOUT)
    assert len(cases) == 2
    for case in cases:
        assert case.recovered is False
        assert case.deleted_taps == ()
    assert skipped.uncommitted_letter_rows == 0


def test_log_without_deletes_table_keeps_old_matching_and_report(tmp_path):
    path = make_log(
        tmp_path / "old_typing_log.db",
        commits=[(1_000, "en-US", "florp", "florp", "", ["florp"], -1)],
        letters=word_letters(500, "florp"),
    )
    data = bench_log.load_log(path)
    assert data.has_deletes_table is False
    assert data.deletes == ()
    cases, skipped = bench_log.build_cases(data, LAYOUT)
    assert [case.commit.typed_text for case in cases] == ["florp"]
    assert cases[0].recovered is False
    assert cases[0].deleted_taps == ()
    assert skipped.non_composing_deletes == 0
    result = bench_log.BenchResult(
        tally=bench_log.Tally(),
        skipped=skipped,
        heliboard_before=None,
        elapsed_seconds=0.0,
        searches=0,
    )
    report = bench_log.format_report(result)
    assert "Backspaced-and-retyped words are skipped" in report
    assert "Recovered from composing deletes" not in report
    assert "Deleted attempts" not in report
    skipped_line = next(
        line for line in report.splitlines() if line.startswith("Skipped:")
    )
    assert skipped_line.endswith("0 non-English commits")
    assert "non-composing delete" not in report


@pytest.mark.parametrize("kind", ["committed", "selection", "word"])
def test_delete_reaching_earlier_text_stays_skipped_under_own_count(tmp_path, kind):
    path = make_log(
        tmp_path / "delete.db",
        commits=[(1_000, "en-US", "florp", "florp", "", ["florp"], -1)],
        letters=word_letters(500, "florp"),
        deletes=[(400, 3, kind)],
        with_deletes=True,
    )
    data = bench_log.load_log(path)
    cases, skipped = bench_log.build_cases(data, LAYOUT)
    assert cases == []
    assert skipped.non_composing_deletes == 1
    assert skipped.taps_mismatch == 0
    assert skipped.english_no_taps == 0
    assert skipped.uncommitted_letter_rows == 5
    result = bench_log.BenchResult(
        tally=bench_log.Tally(),
        skipped=skipped,
        heliboard_before=None,
        elapsed_seconds=0.0,
        searches=0,
        has_deletes_table=True,
    )
    report = bench_log.format_report(result)
    assert "1 commits with a non-composing delete" in report
    assert "Recovered from composing deletes: 0" in report


def test_typed_tap_letters_stops_at_first_non_letter():
    assert bench_log.typed_tap_letters("store") == "store"
    assert bench_log.typed_tap_letters("don't") == "don"
    assert bench_log.typed_tap_letters("well-known") == "well"
    assert bench_log.typed_tap_letters("") == ""


def test_model_words_follow_phone_casing_dedup_and_typed_word(tmp_path, monkeypatch):
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[
            (1_000, "en-US", "teh", "the", "a ", ["teh", "the"], 1),
            (2_000, "en-US", "hello", "world", "b ", ["hello", "world"], 1),
            (3_000, "en-US", "store", "store", "c ", ["store"], -1),
            (4_000, "en-US", "Store", "Store", "d ", ["Store"], -1),
        ],
        letters=[
            *word_letters(500, "teh"),
            *word_letters(1_500, "hello"),
            *word_letters(2_500, "store"),
            *word_letters(3_500, "Store"),
        ],
    )
    raw_by_context = {
        "a ": ["The", "the", "teh"],
        "b ": ["Hello", "hello", "world"],
        "c ": ["Store", "shop"],
        "d ": ["Shop", "store"],
    }

    class FakeScorer:
        def __init__(self, *args, **kwargs):
            pass

        def guesses(self, context_before, taps):
            return raw_by_context[context_before]

        def close(self):
            pass

    monkeypatch.setattr(bench_log, "ModelScorer", FakeScorer)
    model = tmp_path / "model-q6_k.gguf"
    model.write_bytes(b"not loaded")
    (tmp_path / "letter-embeddings.json").write_text("{}", encoding="utf-8")
    examples = tmp_path / "examples.jsonl"
    result = bench_log.run_bench(path, model, examples_path=examples)
    entries = {
        entry["typed"]: entry
        for entry in (
            json.loads(line)
            for line in examples.read_text(encoding="utf-8").splitlines()
        )
    }
    expected = {
        "teh": ["the"],
        "hello": ["hello", "world"],
        "store": ["store", "shop"],
        "Store": ["Shop"],
    }
    for typed, top in expected.items():
        assert entries[typed]["model_top3"] == top
        assert len({word.lower() for word in top}) == len(top)
    assert entries["teh"]["model_top1_right"] is True
    assert entries["hello"]["model_top3_right"] is True
    assert entries["store"]["model_top1_right"] is True
    assert entries["Store"]["model_top1_right"] is False
    report = bench_log.format_report(result)
    assert "known-word dictionary filter is not applied" in report
    assert "20 characters of context" in report
    assert "Backspaced-and-retyped words are skipped" in report


def test_bad_log_cell_does_not_appear_in_stdout_or_stderr(tmp_path):
    path = make_log(
        tmp_path / "typing_log.db",
        # Non-English so no model is loaded for next-word scoring; this test
        # only checks that a bad log cell never reaches the output.
        commits=[(1_000, "zh-Hant", "safe", "safe", "", ["safe"], -1)],
        letters=[],
    )
    with sqlite3.connect(path) as db:
        db.execute(
            "UPDATE commits SET typed_text = CAST(? AS TEXT), "
            "context_before = CAST(? AS TEXT) WHERE id = 1",
            (b"secret_\xed\xa0\x80typed", b"secret_\xf0\x28\x8c\x28context"),
        )
        db.commit()
    model = tmp_path / "model-q6_k.gguf"
    model.write_bytes(b"not loaded")
    (tmp_path / "letter-embeddings.json").write_text("{}", encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "keyboard_model.bench_log",
            str(path),
            "--model",
            str(model),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "secret_" not in result.stdout
    assert "secret_" not in result.stderr
    data = bench_log.load_log(path)
    assert "\ufffd" in data.commits[0].typed_text


def test_bad_log_row_error_names_only_table_id_and_column(tmp_path):
    offered_path = make_log(
        tmp_path / "offered.db",
        commits=[(1_000, "en-US", "teh", "the", "", ["teh", "the"], 1)],
        letters=[],
    )
    with sqlite3.connect(offered_path) as db:
        db.execute(
            "UPDATE commits SET offered = CAST(? AS TEXT) WHERE id = 1",
            (b"not json secret_offered",),
        )
        db.commit()
    with pytest.raises(ValueError) as caught:
        bench_log.load_log(offered_path)
    message = str(caught.value)
    assert "commits" in message
    assert "1" in message
    assert "offered" in message
    assert "secret_offered" not in message

    number_path = make_log(
        tmp_path / "number.db",
        commits=[(1_000, "en-US", "teh", "the", "", ["teh", "the"], 1)],
        letters=[],
    )
    with sqlite3.connect(number_path) as db:
        db.execute(
            "UPDATE commits SET used_index = CAST(? AS TEXT) WHERE id = 1",
            (b"secret_index",),
        )
        db.commit()
    with pytest.raises(ValueError) as caught:
        bench_log.load_log(number_path)
    message = str(caught.value)
    assert "commits" in message
    assert "1" in message
    assert "used_index" in message
    assert "secret_index" not in message


def _typed_case(
    typed: str,
    right: str,
    *,
    time_ms: int = 1_000,
    heliboard_space: str | None = None,
    picked_from_strip: bool = False,
    known: bool = False,
) -> bench_log.Case:
    return bench_log.Case(
        commit=bench_log.LogCommit(
            id=time_ms,
            time_ms=time_ms,
            language="en-US",
            typed_text=typed,
            committed_text=right,
            context_before="",
            offered=(),
            used_index=-1,
        ),
        right=right,
        taps=(),
        heliboard_space=right if heliboard_space is None else heliboard_space,
        picked_from_strip=picked_from_strip,
        known=known,
    )


def test_break_reason_categories():
    def reason(typed, right, top, can_produce=lambda word: True):
        return bench_log.break_reason(
            _typed_case(typed, right), top, can_produce
        )

    assert reason("store", "store", "story") == bench_log.BREAK_ONE_LETTER
    # A transposition is one letter away too (tired -> tried).
    assert reason("tired", "tired", "tried") == bench_log.BREAK_ONE_LETTER
    assert reason("cat", "cat", "cut") == bench_log.BREAK_ONE_LETTER
    assert reason("cat", "cat", "cart") == bench_log.BREAK_ONE_LETTER
    # A longer completion is its own reason, even when it adds one letter.
    assert reason("store", "store", "stores") == bench_log.BREAK_LONGER
    assert reason("walk", "walk", "walking") == bench_log.BREAK_LONGER
    assert (
        reason("store", "store", "story", lambda word: False)
        == bench_log.BREAK_UNPRODUCIBLE
    )
    assert reason("cat", "cat", "dog") == bench_log.BREAK_OTHER
    assert reason("store", "store", "story") == bench_log.BREAK_ONE_LETTER


def test_break_breakdown_report_counts_and_na_top3():
    tally = bench_log.Tally(can_produce=lambda word: word != "dog")
    cases = [
        (bench_log.GROUP_RIGHT, _typed_case("store", "store"), ["story"]),
        (bench_log.GROUP_RIGHT, _typed_case("cat", "cat"), ["cats"]),
        (bench_log.GROUP_RIGHT, _typed_case("dog", "dog"), ["zebra"]),
        (bench_log.GROUP_RIGHT, _typed_case("sun", "sun"), ["apple"]),
        (
            bench_log.GROUP_DIFFERS,
            _typed_case(
                "teh",
                "the",
                heliboard_space="teh",
                picked_from_strip=True,
            ),
            ["the"],
        ),
    ]
    for group, case, guesses in cases:
        tally.add(case, guesses)
        assert (
            case.commit.typed_text.lower() == case.right.lower()
        ) == (group == bench_log.GROUP_RIGHT)

    right = tally.groups[bench_log.GROUP_RIGHT]
    assert right.breaks == 4
    assert right.break_reasons == {
        bench_log.BREAK_UNPRODUCIBLE: 1,
        bench_log.BREAK_ONE_LETTER: 1,
        bench_log.BREAK_LONGER: 1,
        bench_log.BREAK_OTHER: 1,
    }
    assert tally.total.break_reasons == right.break_reasons
    assert tally.total.fixes == 1

    report = bench_log.format_report(
        bench_log.BenchResult(
            tally=tally,
            skipped=bench_log.SkipCounts(),
            heliboard_before=None,
            elapsed_seconds=0.0,
            searches=5,
            exact_tap_bonus=2.0,
        )
    )
    assert "Search options: exact-tap bonus 2" in report
    assert "Breaks by reason:" in report
    for reason, expected in (
        (bench_log.BREAK_UNPRODUCIBLE, ["1", "0", "1"]),
        (bench_log.BREAK_ONE_LETTER, ["1", "0", "1"]),
        (bench_log.BREAK_LONGER, ["1", "0", "1"]),
        (bench_log.BREAK_OTHER, ["1", "0", "1"]),
    ):
        line = next(
            line for line in report.splitlines() if line.startswith(reason)
        )
        assert line.split()[-3:] == expected
    right_line = next(
        line
        for line in report.splitlines()
        if line.startswith(bench_log.GROUP_RIGHT)
    )
    assert "n/a" in right_line
    differs_line = next(
        line
        for line in report.splitlines()
        if line.startswith(bench_log.GROUP_DIFFERS)
    )
    assert "n/a" not in differs_line


def test_bench_log_option_validation(tmp_path):
    with pytest.raises(ValueError, match="nonnegative"):
        bench_log.run_bench("x.db", "m.gguf", exact_tap_bonus=-1.0)
    with pytest.raises(ValueError, match="finite"):
        bench_log.run_bench("x.db", "m.gguf", exact_tap_bonus=float("nan"))
    with pytest.raises(ValueError, match="positive"):
        bench_log.run_bench("x.db", "m.gguf", tap_temperature=0.0)
    args = bench_log.parse_args(
        [
            "log.db",
            "--model",
            "m.gguf",
            "--exact-tap-bonus",
            "2.5",
            "--tap-temperature",
            "0.5",
            "--dictionary",
            "main_en-US.dict",
        ]
    )
    assert args.exact_tap_bonus == 2.5
    assert args.tap_temperature == 0.5
    assert args.dictionary == Path("main_en-US.dict")


def _dictionary_char_bytes(character: str) -> bytes:
    code_point = ord(character)
    if 0x20 <= code_point <= 0xFF:
        return bytes([code_point])
    return code_point.to_bytes(3, "big")


def make_dictionary(path: Path, words: list[str]) -> Path:
    """Write a tiny version-202 HeliBoard binary dictionary."""

    class Node:
        def __init__(self):
            self.terminal = False
            self.children: dict[str, Node] = {}

    class Array:
        def __init__(self, nodes: list[tuple[str, Node]]):
            self.nodes = nodes
            self.address = 0
            self.child_arrays: dict[int, Array] = {}

    root = Node()
    for word in words:
        node = root
        for character in word:
            node = node.children.setdefault(character, Node())
        node.terminal = True

    def node_size(character: str, node: Node) -> int:
        return (
            1
            + len(_dictionary_char_bytes(character))
            + (1 if node.terminal else 0)
            + (3 if node.children else 0)
        )

    def array_size(nodes: list[tuple[str, Node]]) -> int:
        count_size = 1 if len(nodes) < 0x80 else 2
        return count_size + sum(
            node_size(character, node) for character, node in nodes
        )

    root_array = Array(list(root.children.items()))
    arrays = [root_array]
    offset = array_size(root_array.nodes)
    index = 0
    while index < len(arrays):
        array = arrays[index]
        index += 1
        for node_index, (_character, node) in enumerate(array.nodes):
            if not node.children:
                continue
            child_array = Array(list(node.children.items()))
            child_array.address = offset
            offset += array_size(child_array.nodes)
            arrays.append(child_array)
            array.child_arrays[node_index] = child_array

    body = bytearray(offset)
    for array in arrays:
        pos = array.address
        count = len(array.nodes)
        if count < 0x80:
            body[pos] = count
            pos += 1
        else:
            body[pos : pos + 2] = (0x8000 | count).to_bytes(2, "big")
            pos += 2
        for node_index, (character, node) in enumerate(array.nodes):
            flags = (0x10 if node.terminal else 0) | (
                0xC0 if node.children else 0
            )
            body[pos] = flags
            pos += 1
            encoded_char = _dictionary_char_bytes(character)
            body[pos : pos + len(encoded_char)] = encoded_char
            pos += len(encoded_char)
            if node.terminal:
                body[pos] = 100
                pos += 1
            if node.children:
                child_address = array.child_arrays[node_index].address
                relative = child_address - pos
                assert 0 <= relative < 1 << 24
                body[pos : pos + 3] = relative.to_bytes(3, "big")
                pos += 3

    def header_string(value: str) -> bytes:
        return (
            b"".join(_dictionary_char_bytes(character) for character in value)
            + b"\x1f"
        )

    attributes = b"".join(
        header_string(key) + header_string(value)
        for key, value in (
            ("dictionary", "test"),
            ("locale", "en_US"),
            ("version", "1"),
        )
    )
    header_size = 12 + len(attributes)
    header = struct.pack(">IHHI", 0x9BC13AFE, 202, 0, header_size)
    path.write_bytes(header + attributes + bytes(body))
    return path


def test_dictionary_reader_reads_tiny_v202_dictionary(tmp_path):
    path = make_dictionary(
        tmp_path / "tiny.dict",
        ["the", "Because", "hello", "world", "don't", "café"],
    )
    assert bench_log.load_dictionary(path) == frozenset(
        {"the", "because", "hello", "world", "don't", "café"}
    )


def test_dictionary_reader_finds_common_words_in_heliboard_dictionary():
    path = (
        Path.home()
        / "github"
        / "HeliBoard"
        / "app"
        / "src"
        / "main"
        / "assets"
        / "dicts"
        / "main_en-US.dict"
    )
    if not path.is_file():
        pytest.skip("HeliBoard's main_en-US.dict is not present")
    words = bench_log.load_dictionary(path)
    assert "the" in words
    assert "because" in words


def test_known_words_keep_typed_unknown_use_model_and_report(tmp_path, monkeypatch):
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[
            # Dictionary "the" matches "THE" ignoring case.
            (1_000, "en-US", "THE", "THE", "a ", ["THE", "the"], -1),
            # Dictionary word "Hello" is lowercased by the reader.
            (2_000, "en-US", "hello", "hello", "b ", ["hello"], -1),
            # First time this custom word is seen, so it is unknown.
            (3_000, "en-US", "florp", "florp", "c ", ["florp"], -1),
            # Committed earlier with used_index -1, so known even in upper case.
            (4_000, "en-US", "FLORP", "FLORP", "d ", ["FLORP"], -1),
            # Not a dictionary word and not committed earlier: use the model.
            (5_000, "en-US", "wrold", "world", "e ", ["wrold", "world"], 1),
        ],
        letters=[
            *word_letters(500, "THE"),
            *word_letters(1_500, "hello"),
            *word_letters(2_500, "florp"),
            *word_letters(3_500, "FLORP"),
            *word_letters(4_500, "wrold"),
        ],
    )
    raw_by_context = {
        "a ": ["teh", "the"],
        "b ": ["helo", "hello"],
        "c ": ["flop", "florp"],
        "d ": ["flop", "florp"],
        "e ": ["world", "word"],
    }

    class FakeScorer:
        def __init__(self, *args, **kwargs):
            pass

        def guesses(self, context_before, taps):
            return raw_by_context[context_before]

        def close(self):
            pass

    monkeypatch.setattr(bench_log, "ModelScorer", FakeScorer)
    model = tmp_path / "model-q6_k.gguf"
    model.write_bytes(b"not loaded")
    (tmp_path / "letter-embeddings.json").write_text("{}", encoding="utf-8")
    dictionary = make_dictionary(
        tmp_path / "tiny.dict", ["the", "Hello"]
    )

    result = bench_log.run_bench(path, model, dictionary_path=dictionary)
    known = result.tally.known_groups[bench_log.GROUP_KNOWN]
    unknown = result.tally.known_groups[bench_log.GROUP_UNKNOWN]
    total = result.tally.known_total
    assert (known.words, known.heliboard_right, known.model_top1) == (3, 3, 3)
    assert (known.model_top3, known.fixes, known.breaks) == (3, 0, 0)
    assert (unknown.words, unknown.heliboard_words, unknown.heliboard_right) == (
        2,
        2,
        1,
    )
    assert (unknown.model_top1, unknown.model_top3) == (1, 1)
    assert (unknown.fixes, unknown.breaks) == (1, 1)
    assert (total.words, total.heliboard_right, total.model_top1) == (5, 4, 4)
    assert (total.model_top3, total.fixes, total.breaks) == (4, 1, 1)

    report = bench_log.format_report(result)
    assert "Gated model by typed-word knowledge:" in report
    assert "Gated model top 1 right" in report
    known_line = next(
        line
        for line in report.splitlines()
        if line.startswith(bench_log.GROUP_KNOWN)
    )
    unknown_line = next(
        line
        for line in report.splitlines()
        if line.startswith(bench_log.GROUP_UNKNOWN)
    )
    total_line = next(
        line for line in report.splitlines() if line.startswith("gated model total")
    )
    assert known_line.split() == [
        "known",
        "typed",
        "word",
        "3",
        "3/3",
        "(100.0%)",
        "3/3",
        "(100.0%)",
        "3/3",
        "(100.0%)",
        "0",
        "0",
    ]
    assert unknown_line.split() == [
        "unknown",
        "typed",
        "word",
        "2",
        "1/2",
        "(50.0%)",
        "1/2",
        "(50.0%)",
        "1/2",
        "(50.0%)",
        "1",
        "1",
    ]
    assert total_line.split() == [
        "gated",
        "model",
        "total",
        "5",
        "4/5",
        "(80.0%)",
        "4/5",
        "(80.0%)",
        "4/5",
        "(80.0%)",
        "1",
        "1",
    ]

    without = bench_log.run_bench(path, model)
    assert "Gated model" not in bench_log.format_report(without)


def test_undo_restored_word_becomes_known_after_three_undos(tmp_path, monkeypatch):
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[
            # Typed word restored by later undos: unknown when this commit is scored.
            (1_000, "en-US", "teh", "the", "a ", ["teh", "the"], 1),
            # Same word after the 3rd undo: known, so the gated model keeps it.
            (2_000, "en-US", "teh", "the", "b ", ["teh", "the"], 1),
        ],
        letters=[*word_letters(500, "teh"), *word_letters(1_500, "teh")],
        autocorrections=[(1_050, "teh", "the"), (2_050, "teh", "the")],
        undos=[
            (1_500, "the", "TEH"),
            (1_600, "THE", "teh"),
            (1_700, "the", "Teh"),
            (2_500, "the", "teh"),
        ],
    )
    raw_by_context = {
        "a ": ["the", "tea"],
        "b ": ["the", "tea"],
    }

    class FakeScorer:
        def __init__(self, *args, **kwargs):
            pass

        def guesses(self, context_before, taps):
            return raw_by_context[context_before]

        def close(self):
            pass

    monkeypatch.setattr(bench_log, "ModelScorer", FakeScorer)
    model = tmp_path / "model-q6_k.gguf"
    model.write_bytes(b"not loaded")
    (tmp_path / "letter-embeddings.json").write_text("{}", encoding="utf-8")
    dictionary = make_dictionary(tmp_path / "tiny.dict", ["zzz"])

    result = bench_log.run_bench(path, model, dictionary_path=dictionary)
    known = result.tally.known_groups[bench_log.GROUP_KNOWN]
    unknown = result.tally.known_groups[bench_log.GROUP_UNKNOWN]
    assert (known.words, known.model_top1, known.model_top3) == (1, 1, 1)
    assert (unknown.words, unknown.model_top1, unknown.model_top3) == (1, 0, 0)


def test_three_undos_are_needed_and_known_from_the_third_undo_onward():
    commits = [
        bench_log.LogCommit(1, 1_000, "en-US", "teh", "the", "", (), 1),
        bench_log.LogCommit(2, 2_000, "en-US", "teh", "the", "", (), 1),
        bench_log.LogCommit(3, 2_500, "en-US", "teh", "the", "", (), 1),
    ]
    undos = [
        bench_log.LogUndo(1, 1_100, "the", "teh"),
        bench_log.LogUndo(2, 1_200, "the", "teh"),
        bench_log.LogUndo(3, 2_500, "the", "teh"),
    ]
    assert bench_log.known_typed_words(commits, frozenset(), undos) == {
        1: False,
        2: False,
        3: True,
    }


def test_undo_correction_count_ignores_case():
    commits = [
        bench_log.LogCommit(1, 1_500, "en-US", "teh", "the", "", (), 1),
        bench_log.LogCommit(2, 2_500, "en-US", "teh", "the", "", (), 1),
    ]
    undos = [
        bench_log.LogUndo(1, 1_000, "The", "TEH"),
        bench_log.LogUndo(2, 1_200, "the", "teh"),
        bench_log.LogUndo(3, 2_000, "THE", "Teh"),
    ]
    assert bench_log.known_typed_words(commits, frozenset(), undos) == {
        1: False,
        2: True,
    }
    assert bench_log.undo_restored_corrections(commits, undos) == {
        1: frozenset(),
        2: frozenset({"the"}),
    }


def test_three_strip_picks_lift_undo_block():
    commits = [
        bench_log.LogCommit(1, 1_000, "en-US", "teh", "teh", "", (), 0),
        bench_log.LogCommit(2, 1_500, "en-US", "teh", "the", "", (), 1),
        bench_log.LogCommit(3, 1_600, "en-US", "teh", "the", "", (), 1),
        bench_log.LogCommit(4, 1_700, "en-US", "teh", "teh", "", (), 0),
        bench_log.LogCommit(5, 1_800, "en-US", "teh", "THE", "", (), 0),
        bench_log.LogCommit(6, 1_900, "en-US", "teh", "teh", "", (), 0),
    ]
    undos = [
        bench_log.LogUndo(1, 1_100, "the", "teh"),
        bench_log.LogUndo(2, 1_200, "the", "teh"),
        bench_log.LogUndo(3, 1_300, "the", "teh"),
    ]
    assert bench_log.undo_restored_corrections(commits, undos) == {
        1: frozenset(),
        2: frozenset({"the"}),
        3: frozenset({"the"}),
        4: frozenset({"the"}),
        5: frozenset(),
        6: frozenset(),
    }
    assert bench_log.known_typed_words(commits, frozenset(), undos) == {
        1: False,
        2: True,
        3: True,
        4: True,
        5: False,
        6: False,
    }


def test_three_new_undos_block_again_after_strip_picks_lift():
    commits = [
        bench_log.LogCommit(1, 400, "en-US", "teh", "the", "", (), 1),
        bench_log.LogCommit(2, 500, "en-US", "teh", "the", "", (), 1),
        bench_log.LogCommit(3, 600, "en-US", "teh", "THE", "", (), 2),
        bench_log.LogCommit(4, 700, "en-US", "teh", "teh", "", (), 0),
        bench_log.LogCommit(5, 850, "en-US", "teh", "teh", "", (), 0),
        bench_log.LogCommit(6, 950, "en-US", "teh", "teh", "", (), 0),
        bench_log.LogCommit(7, 1_000, "en-US", "teh", "teh", "", (), 0),
        bench_log.LogCommit(8, 1_050, "en-US", "teh", "teh", "", (), 0),
    ]
    undos = [
        bench_log.LogUndo(1, 100, "the", "teh"),
        bench_log.LogUndo(2, 200, "the", "teh"),
        bench_log.LogUndo(3, 300, "the", "teh"),
        bench_log.LogUndo(4, 800, "the", "teh"),
        bench_log.LogUndo(5, 900, "the", "teh"),
        bench_log.LogUndo(6, 1_000, "the", "teh"),
    ]
    assert bench_log.undo_restored_corrections(commits, undos) == {
        1: frozenset({"the"}),
        2: frozenset({"the"}),
        3: frozenset(),
        4: frozenset(),
        5: frozenset(),
        6: frozenset(),
        7: frozenset({"the"}),
        8: frozenset({"the"}),
    }
    assert bench_log.known_typed_words(commits, frozenset(), undos) == {
        1: True,
        2: True,
        3: False,
        4: False,
        5: False,
        6: False,
        7: True,
        8: True,
    }


def test_strip_picks_of_a_different_word_do_not_lift_a_block():
    commits = [
        bench_log.LogCommit(1, 400, "en-US", "teh", "tea", "", (), 1),
        bench_log.LogCommit(2, 500, "en-US", "teh", "tea", "", (), 1),
        bench_log.LogCommit(3, 600, "en-US", "teh", "tea", "", (), 1),
        bench_log.LogCommit(4, 700, "en-US", "other", "the", "", (), 1),
        bench_log.LogCommit(5, 800, "en-US", "other", "the", "", (), 1),
        bench_log.LogCommit(6, 900, "en-US", "other", "the", "", (), 1),
        bench_log.LogCommit(7, 1_000, "en-US", "teh", "teh", "", (), 0),
        bench_log.LogCommit(8, 1_100, "en-US", "teh", "the", "", (), 1),
        bench_log.LogCommit(9, 1_200, "en-US", "teh", "the", "", (), 1),
        bench_log.LogCommit(10, 1_300, "en-US", "teh", "the", "", (), 1),
        bench_log.LogCommit(11, 1_400, "en-US", "teh", "teh", "", (), 0),
    ]
    undos = [
        bench_log.LogUndo(1, 100, "the", "teh"),
        bench_log.LogUndo(2, 200, "the", "teh"),
        bench_log.LogUndo(3, 300, "the", "teh"),
    ]
    corrections = bench_log.undo_restored_corrections(commits, undos)
    assert corrections[7] == frozenset({"the"})
    assert corrections[8] == frozenset({"the"})
    assert corrections[9] == frozenset({"the"})
    assert corrections[10] == frozenset()
    assert corrections[11] == frozenset()


def test_autocorrected_commits_do_not_count_as_strip_picks(tmp_path, monkeypatch):
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[
            # Three autocorrections of the blocked correction are not picks.
            (1_000, "en-US", "teh", "the", "a ", ["teh", "the"], 1),
            (2_000, "en-US", "teh", "the", "b ", ["teh", "the"], 1),
            (3_000, "en-US", "teh", "the", "c ", ["teh", "the"], 1),
            # The block is still active here.
            (4_000, "en-US", "teh", "teh", "d ", ["teh"], 0),
            # Three hand picks from the strip lift the block on the third one.
            (5_000, "en-US", "teh", "the", "e ", ["teh", "the"], 1),
            (6_000, "en-US", "teh", "the", "f ", ["teh", "the"], 1),
            (7_000, "en-US", "teh", "the", "g ", ["teh", "the"], 1),
            (8_000, "en-US", "teh", "teh", "h ", ["teh"], 0),
        ],
        letters=[
            row
            for time_ms in (1_000, 2_000, 3_000, 4_000, 5_000, 6_000, 7_000, 8_000)
            for row in word_letters(time_ms - 100, "teh")
        ],
        autocorrections=[
            (1_050, "teh", "the"),
            (2_050, "teh", "the"),
            (3_050, "teh", "the"),
        ],
        undos=[(100, "the", "teh"), (200, "the", "teh"), (300, "the", "teh")],
    )
    raw_guesses = ["the", "tea"]

    class FakeScorer:
        def __init__(self, *args, **kwargs):
            pass

        def guesses(self, context_before, taps):
            return raw_guesses

        def close(self):
            pass

    monkeypatch.setattr(bench_log, "ModelScorer", FakeScorer)
    model = tmp_path / "model-q6_k.gguf"
    model.write_bytes(b"not loaded")
    (tmp_path / "letter-embeddings.json").write_text("{}", encoding="utf-8")
    dictionary = make_dictionary(tmp_path / "tiny.dict", ["zzz"])

    result = bench_log.run_bench(path, model, dictionary_path=dictionary)
    known = result.tally.known_groups[bench_log.GROUP_KNOWN]
    unknown = result.tally.known_groups[bench_log.GROUP_UNKNOWN]
    assert (known.words, known.model_top1, known.model_top3) == (6, 1, 6)
    assert (unknown.words, unknown.model_top1, unknown.model_top3) == (2, 1, 1)


def test_undo_known_word_blocks_only_the_undone_correction(tmp_path, monkeypatch):
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[
            # Top word is a different correction "tea": gate lets the model fix it.
            (2_000, "en-US", "teh", "tea", "a ", ["teh", "tea"], 1),
            # Top word is the undone correction "the" (ignoring case): gate keeps
            # the typed word "teh" instead.
            (3_000, "en-US", "teh", "the", "b ", ["teh", "the"], 1),
        ],
        letters=[*word_letters(1_700, "teh"), *word_letters(2_500, "teh")],
        undos=[
            (1_000, "the", "teh"),
            (1_100, "THE", "TEH"),
            (1_200, "the", "teh"),
        ],
    )
    raw_by_context = {
        "a ": ["tea", "the"],
        "b ": ["THE", "tea"],
    }

    class FakeScorer:
        def __init__(self, *args, **kwargs):
            pass

        def guesses(self, context_before, taps):
            return raw_by_context[context_before]

        def close(self):
            pass

    monkeypatch.setattr(bench_log, "ModelScorer", FakeScorer)
    model = tmp_path / "model-q6_k.gguf"
    model.write_bytes(b"not loaded")
    (tmp_path / "letter-embeddings.json").write_text("{}", encoding="utf-8")
    dictionary = make_dictionary(tmp_path / "tiny.dict", ["zzz"])

    result = bench_log.run_bench(path, model, dictionary_path=dictionary)
    known = result.tally.known_groups[bench_log.GROUP_KNOWN]
    unknown = result.tally.known_groups[bench_log.GROUP_UNKNOWN]
    assert (known.words, known.model_top1, known.model_top3) == (1, 0, 1)
    assert (unknown.words, unknown.model_top1, unknown.model_top3) == (1, 1, 1)


def test_autocorrected_commit_does_not_make_its_correction_known(
    tmp_path, monkeypatch
):
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[
            # A space autocorrection logs used_index -1 but changed the word.
            (1_000, "en-US", "teh", "the", "a ", ["teh", "the"], -1),
            # "the" was autocorrected earlier, so it is still unknown here.
            (2_000, "en-US", "the", "the", "b ", ["the"], -1),
        ],
        letters=[*word_letters(500, "teh"), *word_letters(1_500, "the")],
        autocorrections=[(1_050, "teh", "the")],
    )
    raw_by_context = {
        "a ": ["the", "tea"],
        "b ": ["other", "the"],
    }

    class FakeScorer:
        def __init__(self, *args, **kwargs):
            pass

        def guesses(self, context_before, taps):
            return raw_by_context[context_before]

        def close(self):
            pass

    monkeypatch.setattr(bench_log, "ModelScorer", FakeScorer)
    model = tmp_path / "model-q6_k.gguf"
    model.write_bytes(b"not loaded")
    (tmp_path / "letter-embeddings.json").write_text("{}", encoding="utf-8")
    dictionary = make_dictionary(tmp_path / "tiny.dict", ["zzz"])

    data = bench_log.load_log(path)
    dictionary_words = bench_log.load_dictionary(dictionary)
    assert bench_log.known_typed_words(data.commits, dictionary_words) == {
        1: False,
        2: False,
    }
    result = bench_log.run_bench(path, model, dictionary_path=dictionary)
    known = result.tally.known_groups[bench_log.GROUP_KNOWN]
    unknown = result.tally.known_groups[bench_log.GROUP_UNKNOWN]
    assert known.words == 0
    assert (unknown.words, unknown.model_top1, unknown.model_top3) == (2, 1, 1)


def test_non_english_commit_does_not_make_typed_word_known_for_english(
    tmp_path, monkeypatch
):
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[
            # German typed-and-kept word must not teach English the word.
            (1_000, "de-DE", "florp", "florp", "a ", ["florp"], -1),
            (2_000, "en-US", "florp", "florp", "b ", ["florp"], -1),
        ],
        letters=word_letters(1_500, "florp"),
    )
    raw_by_context = {"b ": ["other", "florp"]}

    class FakeScorer:
        def __init__(self, *args, **kwargs):
            pass

        def guesses(self, context_before, taps):
            return raw_by_context[context_before]

        def close(self):
            pass

    monkeypatch.setattr(bench_log, "ModelScorer", FakeScorer)
    model = tmp_path / "model-q6_k.gguf"
    model.write_bytes(b"not loaded")
    (tmp_path / "letter-embeddings.json").write_text("{}", encoding="utf-8")
    dictionary = make_dictionary(tmp_path / "tiny.dict", ["zzz"])

    data = bench_log.load_log(path)
    dictionary_words = bench_log.load_dictionary(dictionary)
    assert bench_log.known_typed_words(data.commits, dictionary_words) == {
        1: False,
        2: False,
    }
    result = bench_log.run_bench(path, model, dictionary_path=dictionary)
    known = result.tally.known_groups[bench_log.GROUP_KNOWN]
    unknown = result.tally.known_groups[bench_log.GROUP_UNKNOWN]
    assert known.words == 0
    assert (unknown.words, unknown.model_top1, unknown.model_top3) == (1, 0, 0)


def test_gated_top3_starts_with_gated_word_dedupes_and_cuts_to_three():
    tally = bench_log.Tally()
    # Known typed word is absent from the model's guesses, but is gated top 1.
    tally.add(
        _typed_case("teh", "teh", heliboard_space="teh", known=True),
        ["the", "tea", "ten"],
    )
    # A duplicate of the gated word must not push another word out of the top 3.
    tally.add(
        _typed_case("dup", "two", heliboard_space="dup", known=True),
        ["dup", "one", "two"],
    )
    # The fourth unique word is outside the gated top 3.
    tally.add(
        _typed_case("dup", "three", heliboard_space="dup", known=True),
        ["dup", "one", "two", "three"],
    )
    known = tally.known_groups[bench_log.GROUP_KNOWN]
    assert known.model_top1 == 1
    assert known.model_top3 == 2


def test_strip_comparison_counts_heli_added_and_lost_and_next_words(
    tmp_path, monkeypatch
):
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[
            # Typed word is right and first on both strips.
            (1_000, "en-US", "store", "store", "a ", ["store", "stores", "stored"], -1),
            # Right word is absent from HeliBoard's first 3, but the model's
            # first new word adds it after the first 2 offered entries.
            (2_000, "en-US", "teh", "the", "b ", ["teh", "tea", "ten"], 1),
            # Right word is in HeliBoard's first 3, but the model adds a
            # different new word, so its strip loses the right word.
            (3_000, "en-US", "wrold", "world", "c ", ["wrold", "word", "world"], 2),
            # No taps: still counted in the next-word measurement.
            (4_000, "en-US", "", "next", "d ", ["next"], 0),
            # Non-English commits are not scored for next words.
            (5_000, "zh-Hant", "", "你好", "e ", ["你好"], 0),
        ],
        letters=[
            *word_letters(500, "store"),
            *word_letters(1_500, "teh"),
            *word_letters(2_500, "wrold"),
        ],
    )
    typed_guesses = {
        "a ": ["store", "shop"],
        "b ": ["tea", "the"],
        "c ": ["wrold", "word", "other"],
    }
    next_guesses = {
        "a ": ["store", "shop", "stop"],
        "b ": ["the", "tea", "ten"],
        "c ": ["bird", "fish", "tree"],
        "d ": ["cat", "dog", "next"],
    }
    next_calls = []

    class FakeScorer:
        def __init__(self, *args, **kwargs):
            pass

        def guesses(self, context_before, taps):
            if taps:
                return typed_guesses[context_before]
            next_calls.append((context_before, tuple(taps)))
            return next_guesses[context_before]

        def close(self):
            pass

    monkeypatch.setattr(bench_log, "ModelScorer", FakeScorer)
    model = tmp_path / "model-q6_k.gguf"
    model.write_bytes(b"not loaded")
    (tmp_path / "letter-embeddings.json").write_text("{}", encoding="utf-8")

    result = bench_log.run_bench(path, model)
    right_group = result.tally.groups[bench_log.GROUP_RIGHT]
    differs = result.tally.groups[bench_log.GROUP_DIFFERS]
    total = result.tally.total
    # The typed word is offered[0] and not on the visible strip, so the
    # already-right "store" is not counted for HeliBoard or the model.
    assert (
        right_group.heliboard_strip_right,
        right_group.model_strip_right,
        right_group.model_adds_right,
        right_group.model_loses_right,
    ) == (0, 0, 0, 0)
    assert (
        differs.heliboard_strip_right,
        differs.model_strip_right,
        differs.model_adds_right,
        differs.model_loses_right,
    ) == (1, 2, 1, 0)
    assert (total.heliboard_words, total.heliboard_strip_right, total.model_strip_right) == (
        3,
        1,
        2,
    )
    assert (total.model_adds_right, total.model_loses_right) == (1, 0)
    assert (result.tally.next_words.commits, result.tally.next_words.top3) == (4, 3)
    assert result.tally.next_words.left_out == 0
    assert len(next_calls) == 4
    assert all(taps == () for _, taps in next_calls)
    assert [context for context, _ in next_calls] == ["a ", "b ", "c ", "d "]
    assert result.searches == 7

    report = bench_log.format_report(result)
    assert "Strip comparison (HeliBoard-scored commits):" in report
    strip_section = report.split(
        "Strip comparison (HeliBoard-scored commits):", 1
    )[1].split("Next words", 1)[0]
    strip_lines = strip_section.splitlines()
    right_line = next(line for line in strip_lines if line.startswith(bench_log.GROUP_RIGHT))
    assert right_line.split()[-8:] == [
        "0/1",
        "(0.0%)",
        "0/1",
        "(0.0%)",
        "0/1",
        "(0.0%)",
        "0/1",
        "(0.0%)",
    ]
    differs_line = next(
        line for line in strip_lines if line.startswith(bench_log.GROUP_DIFFERS)
    )
    assert differs_line.split()[-8:] == [
        "1/2",
        "(50.0%)",
        "2/2",
        "(100.0%)",
        "1/2",
        "(50.0%)",
        "0/2",
        "(0.0%)",
    ]
    all_line = next(line for line in strip_lines if line.startswith("all"))
    assert all_line.split()[-8:] == [
        "1/3",
        "(33.3%)",
        "2/3",
        "(66.7%)",
        "1/3",
        "(33.3%)",
        "0/3",
        "(0.0%)",
    ]
    assert (
        "Next words (English commits with a word as the right word, "
        "20-character context, no taps):"
    ) in report
    assert "Right word in model top 3: 3/4 (75.0%)" in report
    assert "Left out (right word is not a word): 0" in report
    assert "user-history word that matches the typed word stays ahead" in report
    for private in ("wrold", "store", "world", "bird"):
        assert private not in report


def test_strip_words_follow_casing_and_duplicate_rules():
    assert bench_log.heliboard_strip(["a", "b", "c", "d"]) == ("b", "c", "d")
    assert bench_log.heliboard_strip(["typed"]) == ()
    assert bench_log.model_strip(
        ["Store", "shop", "third"],
        ["store", "SHOP", "store", "new", "later"],
    ) == ("shop", "new", "later")
    assert bench_log.model_strip(["a", "b"], []) == ("b",)
    assert bench_log.model_strip(
        [], ["first", "second", "third", "fourth"]
    ) == ("first", "second", "third")


def test_next_word_scoring_uses_last_20_chars_no_taps_without_cases(
    tmp_path, monkeypatch
):
    context = "0123456789abcdefghijklmnopqrstuvwxyz"
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[(1_000, "en-US", "", "target", context, ["target"], 0)],
        letters=[],
    )
    calls = []

    class FakeScorer:
        def __init__(self, *args, **kwargs):
            pass

        def guesses(self, context_before, taps):
            calls.append((context_before, tuple(taps)))
            return ["other", "target"]

        def close(self):
            pass

    monkeypatch.setattr(bench_log, "ModelScorer", FakeScorer)
    model = tmp_path / "model-q6_k.gguf"
    model.write_bytes(b"not loaded")
    (tmp_path / "letter-embeddings.json").write_text("{}", encoding="utf-8")

    result = bench_log.run_bench(path, model)
    assert calls == [(context[-20:], ())]
    assert result.tally.total.words == 0
    assert (result.tally.next_words.commits, result.tally.next_words.top3) == (1, 1)
    assert result.tally.next_words.left_out == 0
    assert result.searches == 1
    report = bench_log.format_report(result)
    assert "Right word in model top 3: 1/1 (100.0%)" in report
    assert "Left out (right word is not a word): 0" in report


def test_heliboard_strip_skips_typed_slot_with_pr99_tired_case():
    # From HeliBoard PR #99's table: typed "tired" has the visible strip
    # "tires / fired / tried"; offered[0] is the typed word, not on the strip.
    offered = ["tired", "tires", "fired", "tried"]
    assert bench_log.heliboard_strip(offered) == ("tires", "fired", "tried")
    case = bench_log.Case(
        commit=bench_log.LogCommit(
            id=1,
            time_ms=1_000,
            language="en-US",
            typed_text="tired",
            committed_text="tired",
            context_before="I am ",
            offered=tuple(offered),
            used_index=-1,
        ),
        right="tired",
        taps=(),
        heliboard_space="tired",
        picked_from_strip=False,
    )
    tally = bench_log.Tally()
    tally.add(case, ["tires", "fired", "tried"])
    assert tally.total.heliboard_strip_right == 0
    assert tally.total.model_strip_right == 0


def test_model_strip_keeps_heli_choice_then_all_new_model_words():
    offered = ["stroe", "stroke", "strew", "store", "stark"]
    # Two new model words both go ahead of the remaining offered[2:] words.
    assert bench_log.model_strip(
        offered, ["stork", "strong", "strew", "store"]
    ) == ("stroke", "stork", "strong")
    # With one new model word, remaining offered[2:] fills the third slot.
    assert bench_log.model_strip(offered, ["stork"]) == (
        "stroke",
        "stork",
        "strew",
    )


def test_next_words_use_right_word_after_undo(tmp_path, monkeypatch):
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[
            (1_000, "en-US", "teh", "the", "I saw ", ["teh", "the"], -1),
        ],
        letters=[],
        autocorrections=[(1_050, "teh", "the")],
        undos=[(1_500, "the", "teh")],
    )
    calls = []

    class FakeScorer:
        def __init__(self, *args, **kwargs):
            pass

        def guesses(self, context_before, taps):
            calls.append((context_before, tuple(taps)))
            return ["other", "teh", "third"]

        def close(self):
            pass

    monkeypatch.setattr(bench_log, "ModelScorer", FakeScorer)
    model = tmp_path / "model-q6_k.gguf"
    model.write_bytes(b"not loaded")
    (tmp_path / "letter-embeddings.json").write_text("{}", encoding="utf-8")

    result = bench_log.run_bench(path, model)
    assert calls == [("I saw ", ())]
    assert result.tally.next_words.commits == 1
    assert result.tally.next_words.top3 == 1
    assert "Right word in model top 3: 1/1 (100.0%)" in bench_log.format_report(
        result
    )


def test_next_words_leave_out_non_word_right_words(tmp_path, monkeypatch):
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[
            (1_000, "en-US", "", "next", "a ", ["next"], 0),
            (2_000, "en-US", "", "😀", "b ", ["😀"], 0),
            (3_000, "en-US", "", "", "c ", [""], 0),
            (4_000, "zh-Hant", "", "你好", "d ", ["你好"], 0),
        ],
        letters=[],
    )
    calls = []

    class FakeScorer:
        def __init__(self, *args, **kwargs):
            pass

        def guesses(self, context_before, taps):
            calls.append((context_before, tuple(taps)))
            return ["next", "other", "third"]

        def close(self):
            pass

    monkeypatch.setattr(bench_log, "ModelScorer", FakeScorer)
    model = tmp_path / "model-q6_k.gguf"
    model.write_bytes(b"not loaded")
    (tmp_path / "letter-embeddings.json").write_text("{}", encoding="utf-8")

    result = bench_log.run_bench(path, model)
    assert calls == [("a ", ())]
    assert (result.tally.next_words.commits, result.tally.next_words.top3) == (
        1,
        1,
    )
    assert result.tally.next_words.left_out == 2
    assert result.searches == 1
    report = bench_log.format_report(result)
    assert "Right word in model top 3: 1/1 (100.0%)" in report
    assert "Left out (right word is not a word): 2" in report


def test_next_words_with_predicted_column_compare_heliboard_and_model(
    tmp_path, monkeypatch
):
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[
            # The undo makes "teh" the right word; HeliBoard predicted it in capitals.
            (1_000, "en-US", "teh", "the", "a ", ["teh", "the"], -1, ["TEH", "tea", "ten"]),
            # Both top 3 lists contain the right word.
            (2_000, "en-US", "store", "store", "b ", ["store"], -1, ["shore", "store", "stop"]),
            # The right word is fourth in predicted, so only the model has it.
            (3_000, "en-US", "", "fox", "c ", ["fox"], 0, ["cat", "dog", "bird", "fox"]),
            # An empty predicted value is left out.
            (4_000, "en-US", "", "world", "d ", ["world"], 0, []),
            # Non-English commits are ignored.
            (5_000, "zh-Hant", "", "你好", "e ", ["你好"], 0, ["你好"]),
            # A non-word right word is left out after the predicted filter.
            (6_000, "en-US", "", "😀", "f ", ["😀"], 0, ["smile", "happy"]),
        ],
        letters=[],
        autocorrections=[(1_050, "teh", "the")],
        undos=[(1_500, "the", "teh")],
        with_predicted=True,
    )
    next_guesses = {
        "a ": ["other", "wrong", "nope"],
        "b ": ["store", "other"],
        "c ": ["fox", "frog", "far"],
        "d ": ["world", "other"],
    }
    calls = []

    class FakeScorer:
        def __init__(self, *args, **kwargs):
            pass

        def guesses(self, context_before, taps):
            calls.append((context_before, tuple(taps)))
            return next_guesses[context_before]

        def close(self):
            pass

    monkeypatch.setattr(bench_log, "ModelScorer", FakeScorer)
    model = tmp_path / "model-q6_k.gguf"
    model.write_bytes(b"not loaded")
    (tmp_path / "letter-embeddings.json").write_text("{}", encoding="utf-8")

    data = bench_log.load_log(path)
    assert data.has_predicted_column is True
    assert [commit.predicted for commit in data.commits] == [
        ("TEH", "tea", "ten"),
        ("shore", "store", "stop"),
        ("cat", "dog", "bird", "fox"),
        (),
        ("你好",),
        ("smile", "happy"),
    ]
    result = bench_log.run_bench(path, model)
    next_words = result.tally.next_words
    assert calls == [("a ", ()), ("b ", ()), ("c ", ()), ("d ", ())]
    assert result.searches == 4
    assert next_words.predicted_commits == 4
    assert (next_words.commits, next_words.top3, next_words.left_out) == (4, 3, 1)
    assert (
        next_words.comparison_commits,
        next_words.comparison_top3,
        next_words.heliboard_top3,
    ) == (3, 2, 2)
    assert (next_words.model_adds, next_words.model_loses) == (1, 1)
    assert bench_log.heliboard_prediction_strip(
        ["one", "two", "three", "four"]
    ) == ("one", "two", "three")

    report = bench_log.format_report(result)
    assert (
        "Next words (English commits with a word as the right word, "
        "20-character context, no taps):"
    ) in report
    assert "Right word in model top 3: 3/4 (75.0%)" in report
    assert "Left out (right word is not a word): 1" in report
    assert "English commits with non-empty predicted: 4" in report
    assert "Commits: 3" in report
    assert "HeliBoard top-3 right: 2/3 (66.7%)" in report
    assert "Model top-3 right: 2/3 (66.7%)" in report
    assert "Model adds: 1/3 (33.3%)" in report
    assert "Model loses: 1/3 (33.3%)" in report
    assert "predicted column is missing" not in report
    assert "SuggestedWords.wordCountToShow" in report
    assert "SuggestionStripView" in report
    assert "SuggestionStripLayoutHelper" in report
    assert "predicted[:3]" in report
    assert "HeliBoard #118" in report
    assert "#116" in report
    assert "not a clean HeliBoard-vs-model baseline" in report
    for private in ("TEH", "store", "fox", "smile", "你好"):
        assert private not in report


def test_migrated_predicted_column_keeps_model_only_output_without_comparison(
    tmp_path, monkeypatch
):
    # HeliBoard #116's migration adds predicted with '' on every old row.
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[
            (1_000, "en-US", "", "next", "a ", ["next"], 0, []),
            (2_000, "en-US", "", "world", "b ", ["world"], 0, []),
            (3_000, "zh-Hant", "", "你好", "c ", ["你好"], 0, []),
        ],
        letters=[],
        with_predicted=True,
    )
    next_guesses = {
        "a ": ["other", "next"],
        "b ": ["wrong", "other"],
    }
    calls = []

    class FakeScorer:
        def __init__(self, *args, **kwargs):
            pass

        def guesses(self, context_before, taps):
            calls.append((context_before, tuple(taps)))
            return next_guesses[context_before]

        def close(self):
            pass

    monkeypatch.setattr(bench_log, "ModelScorer", FakeScorer)
    model = tmp_path / "model-q6_k.gguf"
    model.write_bytes(b"not loaded")
    (tmp_path / "letter-embeddings.json").write_text("{}", encoding="utf-8")

    data = bench_log.load_log(path)
    assert data.has_predicted_column is True
    assert all(commit.predicted == () for commit in data.commits)
    result = bench_log.run_bench(path, model)
    next_words = result.tally.next_words
    assert calls == [("a ", ()), ("b ", ())]
    assert (next_words.commits, next_words.top3, next_words.left_out) == (2, 1, 0)
    assert next_words.predicted_commits == 0
    assert next_words.comparison_commits == 0
    report = bench_log.format_report(result)
    assert (
        "Next words (English commits with a word as the right word, "
        "20-character context, no taps):"
    ) in report
    assert "Right word in model top 3: 1/2 (50.0%)" in report
    assert "Left out (right word is not a word): 0" in report
    assert "English commits with non-empty predicted: 0" in report
    assert "predicted column is missing" not in report
    assert "HeliBoard top-3 right" not in report
    assert "Next-word comparison" not in report
    assert "Model adds: " not in report
    assert "Model loses: " not in report


def test_next_words_without_predicted_column_keep_old_output_and_say_missing(
    tmp_path, monkeypatch
):
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[
            (1_000, "en-US", "", "next", "a ", ["next"], 0),
            (2_000, "en-US", "", "world", "b ", ["world"], 0),
        ],
        letters=[],
    )
    next_guesses = {
        "a ": ["other", "next"],
        "b ": ["wrong", "other"],
    }

    class FakeScorer:
        def __init__(self, *args, **kwargs):
            pass

        def guesses(self, context_before, taps):
            return next_guesses[context_before]

        def close(self):
            pass

    monkeypatch.setattr(bench_log, "ModelScorer", FakeScorer)
    model = tmp_path / "model-q6_k.gguf"
    model.write_bytes(b"not loaded")
    (tmp_path / "letter-embeddings.json").write_text("{}", encoding="utf-8")

    data = bench_log.load_log(path)
    assert data.has_predicted_column is False
    assert all(commit.predicted == () for commit in data.commits)
    result = bench_log.run_bench(path, model)
    next_words = result.tally.next_words
    assert (next_words.commits, next_words.top3, next_words.left_out) == (2, 1, 0)
    assert next_words.predicted_commits == 0
    report = bench_log.format_report(result)
    assert (
        "Next words (English commits with a word as the right word, "
        "20-character context, no taps):"
    ) in report
    assert "Right word in model top 3: 1/2 (50.0%)" in report
    assert "Left out (right word is not a word): 0" in report
    assert "HeliBoard predicted column is missing from this log." in report
    assert "HeliBoard top-3 right" not in report
    assert "SuggestedWords" not in report


def test_bad_predicted_cell_error_names_only_table_id_and_column(tmp_path):
    path = make_log(
        tmp_path / "predicted.db",
        commits=[(1_000, "en-US", "teh", "the", "", ["teh", "the"], 1, ["the"])],
        letters=[],
        with_predicted=True,
    )
    with sqlite3.connect(path) as db:
        db.execute(
            "UPDATE commits SET predicted = CAST(? AS TEXT) WHERE id = 1",
            (b"not json secret_predicted",),
        )
        db.commit()
    with pytest.raises(ValueError) as caught:
        bench_log.load_log(path)
    message = str(caught.value)
    assert "commits" in message
    assert "1" in message
    assert "predicted" in message
    assert "secret_predicted" not in message


def _agreement_scorer(data_by_context):
    class FakeScorer:
        def __init__(self, *args, **kwargs):
            pass

        def guesses(self, context_before, taps):
            if not taps:
                return []
            words, _scores, _typed_score = data_by_context[context_before]
            return words

        def guesses_with_scores(self, context_before, taps, typed_text):
            words, scores, typed_score = data_by_context[context_before]
            return list(words), list(scores), typed_score

        def close(self):
            pass

    return FakeScorer


def test_agreement_veto_keeps_agreed_correction_and_vetoes_disagreed(
    tmp_path, monkeypatch
):
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[
            # Model agrees with HeliBoard: keep the correction.
            (1_000, "en-US", "helo", "hello", "a ", ["helo", "hello"], 0),
            # Model disagrees, and the undo says the typed word was right:
            # veto changes the correction to the typed word.
            (2_000, "en-US", "teh", "the", "b ", ["teh", "the"], 0),
            # No autocorrection: unchanged, even when the model disagrees and
            # rates the typed word close.
            (3_000, "en-US", "store", "store", "c ", ["store"], -1),
        ],
        letters=[
            *word_letters(900, "helo"),
            *word_letters(1_900, "teh"),
            *word_letters(2_900, "store"),
        ],
        autocorrections=[
            (1_050, "helo", "hello"),
            (2_050, "teh", "the"),
        ],
        undos=[(2_150, "the", "teh")],
    )
    data_by_context = {
        "a ": (["hello", "help"], [-2.0, -3.0], -5.0),
        "b ": (["tea", "ten"], [-2.0, -3.0], -2.0),
        "c ": (["story", "store"], [-1.0, -2.0], -1.0),
    }
    monkeypatch.setattr(bench_log, "ModelScorer", _agreement_scorer(data_by_context))
    model = tmp_path / "model-q6_k.gguf"
    model.write_bytes(b"not loaded")
    (tmp_path / "letter-embeddings.json").write_text("{}", encoding="utf-8")

    result = bench_log.run_bench(path, model, agreement=True)
    agreement = result.tally.agreement
    assert agreement is not None
    assert (
        agreement.heliboard.words,
        agreement.heliboard.right,
        agreement.heliboard.fixes,
        agreement.heliboard.breaks,
    ) == (3, 2, 0, 0)
    assert (
        agreement.veto.words,
        agreement.veto.right,
        agreement.veto.fixes,
        agreement.veto.breaks,
    ) == (3, 3, 1, 0)
    assert (
        agreement.veto.vetoed,
        agreement.veto.vetoed_right,
        agreement.veto.vetoed_wrong,
    ) == (1, 0, 1)
    assert (
        agreement.veto_typed_close.words,
        agreement.veto_typed_close.right,
        agreement.veto_typed_close.fixes,
        agreement.veto_typed_close.breaks,
    ) == (3, 3, 1, 0)
    assert (
        agreement.veto_typed_close.vetoed,
        agreement.veto_typed_close.vetoed_right,
        agreement.veto_typed_close.vetoed_wrong,
    ) == (1, 0, 1)

    report = bench_log.format_report(result)
    assert "Agreement with HeliBoard's space (HeliBoard-scored words):" in report
    assert "HeliBoard autocorrections vetoed:" in report
    assert "veto: 1 (0 right, 1 wrong)" in report
    assert "veto + typed close: 1 (0 right, 1 wrong)" in report
    agreement_section = report.split(
        "Agreement with HeliBoard's space (HeliBoard-scored words):", 1
    )[1].split("HeliBoard autocorrections vetoed:", 1)[0]
    heliboard_line = next(
        line
        for line in agreement_section.splitlines()
        if line.startswith("HeliBoard's space")
    )
    assert heliboard_line.split() == [
        "HeliBoard's",
        "space",
        "3",
        "2/3",
        "(66.7%)",
        "0",
        "0",
    ]
    veto_line = next(
        line
        for line in agreement_section.splitlines()
        if line.startswith("veto ") and not line.startswith("veto +")
    )
    assert veto_line.split() == ["veto", "3", "3/3", "(100.0%)", "1", "0"]

    without = bench_log.run_bench(path, model)
    assert without.tally.agreement is None
    report_without = bench_log.format_report(without)
    assert "Agreement with HeliBoard's space" not in report_without
    assert "HeliBoard autocorrections vetoed" not in report_without


def test_agreement_typed_close_keeps_the_typed_word_at_half_of_top(
    tmp_path, monkeypatch
):
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[
            # Model agrees with HeliBoard's "hello", but "helo" is well above
            # half its probability: typed close keeps the typed word.
            (1_000, "en-US", "helo", "hello", "a ", ["helo", "hello"], 0),
            # Boundary: typed word exactly log(2.5) below top is close.
            (2_000, "en-US", "teh", "the", "b ", ["teh", "the"], 0),
            # Far below 1/2.5 of top: typed close does not veto the correction.
            (3_000, "en-US", "wrold", "world", "c ", ["wrold", "world"], 0),
        ],
        letters=[
            *word_letters(900, "helo"),
            *word_letters(1_900, "teh"),
            *word_letters(2_900, "wrold"),
        ],
        autocorrections=[
            (1_050, "helo", "hello"),
            (2_050, "teh", "the"),
            (3_050, "wrold", "world"),
        ],
        undos=[
            (1_500, "hello", "helo"),
            (2_500, "the", "teh"),
        ],
    )
    data_by_context = {
        "a ": (["hello", "help"], [-2.0, -3.0], -2.5),
        "b ": (
            ["the", "tea"],
            [-2.0, -3.0],
            -2.0 - math.log(2.5) + 1e-9,
        ),
        "c ": (["world", "word"], [-1.0, -2.0], -2.0),
    }
    monkeypatch.setattr(bench_log, "ModelScorer", _agreement_scorer(data_by_context))
    model = tmp_path / "model-q6_k.gguf"
    model.write_bytes(b"not loaded")
    (tmp_path / "letter-embeddings.json").write_text("{}", encoding="utf-8")

    result = bench_log.run_bench(path, model, agreement=True)
    agreement = result.tally.agreement
    assert agreement is not None
    assert (agreement.heliboard.right, agreement.veto.right) == (1, 1)
    assert (
        agreement.veto_typed_close.right,
        agreement.veto_typed_close.fixes,
        agreement.veto_typed_close.breaks,
    ) == (3, 2, 0)
    assert (
        agreement.veto.vetoed,
        agreement.veto.vetoed_right,
        agreement.veto.vetoed_wrong,
    ) == (0, 0, 0)
    assert (
        agreement.veto_typed_close.vetoed,
        agreement.veto_typed_close.vetoed_right,
        agreement.veto_typed_close.vetoed_wrong,
    ) == (2, 0, 2)
    assert not bench_log.typed_word_close(
        -2.0, -2.0 - math.log(2.5) - 1e-9
    )


def test_agreement_ignores_case_and_keeps_non_autocorrected_commits(
    tmp_path, monkeypatch
):
    path = make_log(
        tmp_path / "typing_log.db",
        commits=[
            # Correction "The" and model top "the" agree ignoring case.
            (1_000, "en-US", "teh", "The", "a ", ["teh", "The"], 0),
            # No autocorrection: typed word stays as committed.
            (2_000, "en-US", "Store", "Store", "b ", ["Store"], -1),
        ],
        letters=[
            *word_letters(900, "teh"),
            *word_letters(1_900, "Store"),
        ],
        autocorrections=[(1_050, "teh", "The")],
    )
    data_by_context = {
        "a ": (["the", "tea"], [-1.0, -2.0], -5.0),
        "b ": (["STORY", "Store"], [-1.0, -2.0], -1.0),
    }
    monkeypatch.setattr(bench_log, "ModelScorer", _agreement_scorer(data_by_context))
    model = tmp_path / "model-q6_k.gguf"
    model.write_bytes(b"not loaded")
    (tmp_path / "letter-embeddings.json").write_text("{}", encoding="utf-8")

    result = bench_log.run_bench(path, model, agreement=True)
    agreement = result.tally.agreement
    assert agreement is not None
    assert (agreement.heliboard.words, agreement.heliboard.right) == (2, 2)
    assert (agreement.veto.words, agreement.veto.right) == (2, 2)
    assert (
        agreement.veto_typed_close.words,
        agreement.veto_typed_close.right,
    ) == (2, 2)
    assert (
        agreement.veto.vetoed,
        agreement.veto_typed_close.vetoed,
    ) == (0, 0)
    args = bench_log.parse_args(
        ["log.db", "--model", "m.gguf", "--agreement"]
    )
    assert args.agreement is True
    assert bench_log.parse_args(["log.db", "--model", "m.gguf"]).agreement is False
