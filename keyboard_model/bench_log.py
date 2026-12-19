"""Compare HeliBoard's suggestions with the English model on a typing log.

The input is the SQLite database exported by HeliBoard's opt-in typing log.
The log interface lives in `helium314.keyboard.latin.typinglog` (`TypingLog.kt`
and `SqliteTypingLog.kt`); its commits, letters, autocorrections, deletes and
undos are linked only by time.  A commit's taps are the last letter rows before
it that spell its typed word, after replaying composing deletes, and its right
word is its committed word unless an undo restored the word that was typed.

This script reads the log only and prints counts and percentages.  Nothing
from the log is printed or quoted: the real log and any `--examples FILE`
belong in ~/keyboard-model-private/.

    python -m keyboard_model.bench_log typing_log.db \\
        --model runs/full-6h/gguf/model-q6_k.gguf \\
        --heliboard-before 2026-12-16

HeliBoard's space counts only use commits before `--heliboard-before`
(an ISO 8601 date/time, or epoch milliseconds), because builds from
2026-12-16 put model words in the strip too.  The model is scored on every
record, through the GGUF's own vocabulary and `llama_backend`; its prompt uses
the logged 20 characters of context and the taps mapped onto
`configs/layouts/qwerty.toml`, the same way the app's EnglishTapMapper and
QwertyTapBlend do.  Word matches ignore case, as in evaluate.py and because
taps carry none.

HeliBoard's space is what pressing space alone would commit: the autocorrection
logged just after the commit, or the typed word when it was committed as typed.
A word picked from the suggestion strip is counted as a HeliBoard miss.  The
report breaks down breaks by reason and prints n/a for the already-right top-3
column.  It also compares the suggestion strip before and with the model on
HeliBoard-scored commits: HeliBoard's strip is the three visible logged
``offered`` entries, ``offered[1:4]`` (``offered[0]`` is the typed-word slot).
The model strip keeps ``offered[1]`` first, then adds all new model words in
model order, then the remaining ``offered[2:]``, ignoring case duplicates and
cut to 3.  For next words, English commits whose right word (after undos) is a
word are scored from their 20 logged context characters with no taps; the
report always counts how often the right word is in the model's top 3 and how
many commits were left out because their right word is not a word.  When the
log has the ``predicted`` column (HeliBoard PR #116), the report also prints
how many English commits have a non-empty ``predicted`` list, and when any do
it compares HeliBoard's ``predicted[:3]`` with the model's top 3 on those
commits plus how often the model adds or loses the right word.  ``predicted``
is HeliBoard's own list only in builds with HeliBoard PR #118; commits logged
by a build with only #116 and the model on are not a clean baseline because
Suggest merges model words into ``predicted`` first.  When the first prediction
is too wide, SuggestionStripLayoutHelper shows only that word, so
``predicted[:3]`` can count words that were not shown; the log can't tell.
Logs without that column add a line saying the column is missing, and migrated
logs whose rows all have an empty ``predicted`` keep the model-only line
without a comparison.
``--exact-tap-bonus`` adds a
search-time log-probability bonus to the word spelled by the taps' nearest
letters; ``--tap-temperature`` overrides the tap blend temperature for the run.
``--dictionary`` reads a HeliBoard main binary dictionary and adds a
gated-model table: known typed words (in the dictionary, restored by the same
correction in 3 undos, or kept as typed in an earlier English commit) keep the
typed word, and unknown ones use the model's top word.  A word known only from
undos blocks just the undone correction, until 3 English strip picks of that
correction for the typed word (commits without an autocorrection row) lift the
block and reset its undo count.  ``--agreement`` adds a table on
HeliBoard-scored words comparing HeliBoard's space with two vetoed versions:
veto keeps a HeliBoard autocorrection only when the model's top word equals it
(ignoring case) and otherwise keeps the typed word; veto + typed close also
keeps the typed word when the model scores it at least 1/2.5 of its top
word's probability.  It also counts vetoed autocorrections and how many were
right or wrong.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import re
import sqlite3
import struct
import time
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

from .data import blend_tap_tokens
from .evaluate import Prompt, make_prompt
from .llama_backend import (
    LETTERS_INFO_NAME,
    TOKEN_ATTR_BYTE,
    GgufTokenizer,
    LlamaRunner,
    LlamaWordSearch,
    load_letter_embeddings,
)
from .taps import (
    DEFAULT_CONFIG,
    DEFAULT_LAYOUT,
    Layout,
    Tap,
    TapConfig,
    load_layout,
    load_tap_config,
)

MAX_CONTEXT_TOKENS = 32  # ModelDictionary.MAX_CONTEXT_TOKENS
MAX_TAPS = 24  # EnglishTapMapper.MAX_TAPS
MAX_WORD_TOKENS = 12  # EnglishModel.MAX_WORD_TOKENS
NEXT_WORD_CONTEXT_CHARS = 20  # context_before keeps 20 characters
GROUP_RIGHT = "typed word already right"
GROUP_DIFFERS = "typed word differs"
GROUP_KNOWN = "known typed word"
GROUP_UNKNOWN = "unknown typed word"
DICTIONARY_MAGIC = 0x9BC13AFE
DICTIONARY_VERSION_202 = 202
DICTIONARY_TERMINATOR = 0x1F
DICTIONARY_HAS_MULTIPLE_CHARS = 0x20
DICTIONARY_IS_TERMINAL = 0x10
DICTIONARY_HAS_SHORTCUTS = 0x08
DICTIONARY_HAS_BIGRAMS = 0x04
DICTIONARY_IS_NOT_A_WORD = 0x02
DICTIONARY_CHILDREN_ADDRESS_BYTES = {0x40: 1, 0x80: 2, 0xC0: 3}
BREAK_UNPRODUCIBLE = "right word can't be produced by the model"
BREAK_ONE_LETTER = "right word one letter away from model top 1"
BREAK_LONGER = "model top 1 is a longer completion of the typed word"
BREAK_OTHER = "other"
BREAK_REASONS = (
    BREAK_UNPRODUCIBLE,
    BREAK_ONE_LETTER,
    BREAK_LONGER,
    BREAK_OTHER,
)
TYPED_CLOSE_RATIO = 2.5  # FUTO's LanguageModel.kt: typed * 2.5 >= top


@dataclass(frozen=True)
class LogLetter:
    id: int
    time_ms: int
    letter: str
    x_offset: float
    y_offset: float


@dataclass(frozen=True)
class LogDelete:
    id: int
    time_ms: int
    count: int
    kind: str


@dataclass(frozen=True)
class LogCommit:
    id: int
    time_ms: int
    language: str
    typed_text: str
    committed_text: str
    context_before: str
    offered: tuple[str, ...]
    used_index: int
    predicted: tuple[str, ...] = ()


@dataclass(frozen=True)
class LogUndo:
    id: int
    time_ms: int
    corrected_text: str
    restored_text: str


@dataclass(frozen=True)
class LogAutocorrect:
    id: int
    time_ms: int
    typed_text: str
    corrected_text: str


@dataclass(frozen=True)
class LogData:
    commits: tuple[LogCommit, ...]
    letters: tuple[LogLetter, ...]
    undos: tuple[LogUndo, ...]
    autocorrections: tuple[LogAutocorrect, ...]
    deletes: tuple[LogDelete, ...] = ()
    has_predicted_column: bool = False
    has_deletes_table: bool = False


@dataclass(frozen=True)
class SkipCounts:
    non_english_commits: int = 0
    english_no_taps: int = 0
    taps_mismatch: int = 0
    uncommitted_letter_rows: int = 0
    non_composing_deletes: int = 0


@dataclass(frozen=True)
class Case:
    """One English commit with taps, ready to score."""

    commit: LogCommit
    right: str
    taps: tuple[Tap, ...]
    heliboard_space: str | None
    picked_from_strip: bool
    known: bool = False
    undo_corrections: frozenset[str] = frozenset()
    heliboard_autocorrected: bool = False
    recovered: bool = False
    deleted_taps: tuple[Tap, ...] = ()
    deleted_typed_text: str = ""
    deleted_heliboard_space: str | None = None


def is_english(language: str) -> bool:
    """Whether HeliBoard's language tag is an English locale (en, en-US, ...)."""
    return language.lower().replace("_", "-").split("-")[0] == "en"


def _text(value: Any) -> str:
    """Decode log text without ever failing on a bad byte."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if value is None:
        return ""
    return str(value)


def _row_id(value: Any, table: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{table} column id: expected an integer") from None


def _int_field(value: Any, table: str, row_id: int, column: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{table} id {row_id} column {column}: expected an integer"
        ) from None


def _float_field(value: Any, table: str, row_id: int, column: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{table} id {row_id} column {column}: expected a number"
        ) from None


def load_log(path: str | Path) -> LogData:
    """Read the exported SQLite typing log without modifying the file.

    Text is read as bytes and decoded with replacement, so invalid UTF-8 never
    ends up in sqlite's exception message.  Row errors name only the table, id
    and column, never the cell's value.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no typing log database at {path}")
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        # Keep sorts and other work in memory, so reading the log never spills
        # typed text to a temporary file.  The connection itself is read-only.
        connection.execute("PRAGMA temp_store=MEMORY")
        connection.text_factory = bytes
        commit_columns = {
            _text(row[1])
            for row in connection.execute("PRAGMA table_info(commits)")
        }
        has_predicted_column = "predicted" in commit_columns
        commits = []
        commit_select = (
            "SELECT id, time_ms, language, typed_text, committed_text, "
            "context_before, offered, used_index"
            + (", predicted" if has_predicted_column else "")
            + " FROM commits ORDER BY time_ms, id"
        )
        for row in connection.execute(commit_select):
            commit_id = _row_id(row[0], "commits")
            raw_offered = _text(row[6])
            try:
                offered = json.loads(raw_offered)
            except (TypeError, ValueError):
                raise ValueError(
                    f"commits id {commit_id} column offered: not valid JSON"
                ) from None
            if not isinstance(offered, list) or not all(
                isinstance(word, str) for word in offered
            ):
                raise ValueError(
                    f"commits id {commit_id} column offered: expected a list of strings"
                )
            if has_predicted_column:
                raw_predicted = _text(row[8])
                if raw_predicted == "":
                    predicted = []
                else:
                    try:
                        predicted = json.loads(raw_predicted)
                    except (TypeError, ValueError):
                        raise ValueError(
                            f"commits id {commit_id} column predicted: not valid JSON"
                        ) from None
                if not isinstance(predicted, list) or not all(
                    isinstance(word, str) for word in predicted
                ):
                    raise ValueError(
                        f"commits id {commit_id} column predicted: expected a list of strings"
                    )
            else:
                predicted = []
            commits.append(
                LogCommit(
                    id=commit_id,
                    time_ms=_int_field(row[1], "commits", commit_id, "time_ms"),
                    language=_text(row[2]),
                    typed_text=_text(row[3]),
                    committed_text=_text(row[4]),
                    context_before=_text(row[5]),
                    offered=tuple(offered),
                    used_index=_int_field(row[7], "commits", commit_id, "used_index"),
                    predicted=tuple(predicted),
                )
            )
        letters = []
        for row in connection.execute(
            "SELECT id, time_ms, letter, x_offset, y_offset FROM letters "
            "ORDER BY time_ms, id"
        ):
            letter_id = _row_id(row[0], "letters")
            letters.append(
                LogLetter(
                    id=letter_id,
                    time_ms=_int_field(row[1], "letters", letter_id, "time_ms"),
                    letter=_text(row[2]),
                    x_offset=_float_field(row[3], "letters", letter_id, "x_offset"),
                    y_offset=_float_field(row[4], "letters", letter_id, "y_offset"),
                )
            )
        undos = []
        for row in connection.execute(
            "SELECT id, time_ms, corrected_text, restored_text FROM undos "
            "ORDER BY time_ms, id"
        ):
            undo_id = _row_id(row[0], "undos")
            undos.append(
                LogUndo(
                    id=undo_id,
                    time_ms=_int_field(row[1], "undos", undo_id, "time_ms"),
                    corrected_text=_text(row[2]),
                    restored_text=_text(row[3]),
                )
            )
        try:
            autocorrection_rows = connection.execute(
                "SELECT id, time_ms, typed_text, corrected_text FROM autocorrections "
                "ORDER BY time_ms, id"
            )
            autocorrections = []
            for row in autocorrection_rows:
                autocorrect_id = _row_id(row[0], "autocorrections")
                autocorrections.append(
                    LogAutocorrect(
                        id=autocorrect_id,
                        time_ms=_int_field(
                            row[1], "autocorrections", autocorrect_id, "time_ms"
                        ),
                        typed_text=_text(row[2]),
                        corrected_text=_text(row[3]),
                    )
                )
        except sqlite3.OperationalError as error:
            if "no such table: autocorrections" not in str(error):
                raise
            autocorrections = []
        try:
            delete_rows = connection.execute(
                'SELECT id, time_ms, "count", kind FROM deletes '
                "ORDER BY time_ms, id"
            )
            deletes = []
            for row in delete_rows:
                delete_id = _row_id(row[0], "deletes")
                count = _int_field(row[2], "deletes", delete_id, "count")
                if count < 0:
                    raise ValueError(
                        f"deletes id {delete_id} column count: expected a "
                        "nonnegative integer"
                    )
                deletes.append(
                    LogDelete(
                        id=delete_id,
                        time_ms=_int_field(
                            row[1], "deletes", delete_id, "time_ms"
                        ),
                        count=count,
                        kind=_text(row[3]),
                    )
                )
            has_deletes_table = True
        except sqlite3.OperationalError as error:
            if "no such table: deletes" not in str(error):
                raise
            deletes = []
            has_deletes_table = False
    finally:
        connection.close()
    return LogData(
        tuple(commits),
        tuple(letters),
        tuple(undos),
        tuple(autocorrections),
        deletes=tuple(deletes),
        has_predicted_column=has_predicted_column,
        has_deletes_table=has_deletes_table,
    )


def _read_dictionary_string(
    data: bytes | memoryview, pos: int, end: int, what: str
) -> tuple[str, int]:
    """Read a HeliBoard char-format string ending at 0x1f."""
    characters = []
    while pos < end:
        first = data[pos]
        pos += 1
        if first < 0x20:
            if first == DICTIONARY_TERMINATOR:
                return "".join(characters), pos
            if pos + 2 > end:
                raise ValueError(f"{what}: truncated character")
            code_point = (first << 16) | (data[pos] << 8) | data[pos + 1]
            pos += 2
        else:
            code_point = first
        characters.append(chr(code_point))
    raise ValueError(f"{what}: unterminated string")


def load_dictionary(path: str | Path) -> frozenset[str]:
    """Read the lowercased words from a HeliBoard v202 main dictionary file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no HeliBoard dictionary at {path}")
    data = path.read_bytes()
    if len(data) < 12:
        raise ValueError(f"{path} is too short to be a HeliBoard dictionary")
    magic, version, _flags, header_size = struct.unpack_from(">IHHI", data, 0)
    if magic != DICTIONARY_MAGIC:
        raise ValueError(f"{path} is not a HeliBoard binary dictionary")
    if version != DICTIONARY_VERSION_202:
        raise ValueError(
            f"{path} has HeliBoard dictionary format version {version}; "
            f"only version {DICTIONARY_VERSION_202} is supported"
        )
    if header_size < 12 or header_size > len(data):
        raise ValueError(f"{path} has an invalid dictionary header size")
    attributes: dict[str, str] = {}
    pos = 12
    while pos < header_size:
        key, pos = _read_dictionary_string(
            data, pos, header_size, "dictionary header key"
        )
        value, pos = _read_dictionary_string(
            data, pos, header_size, "dictionary header value"
        )
        attributes[key] = value
    code_point_table = None
    if "codePointTable" in attributes:
        code_point_table = [ord(character) for character in attributes["codePointTable"]]

    buffer = data[header_size:]
    size = len(buffer)

    def read_code_point(pos: int) -> tuple[int | None, int]:
        if pos >= size:
            raise ValueError("dictionary node is truncated")
        first = buffer[pos]
        pos += 1
        if first < 0x20:
            if first == DICTIONARY_TERMINATOR:
                return None, pos
            if pos + 2 > size:
                raise ValueError("dictionary node character is truncated")
            code_point = (first << 16) | (buffer[pos] << 8) | buffer[pos + 1]
            return code_point, pos + 2
        if code_point_table is not None:
            index = first - 0x20
            if index >= len(code_point_table):
                raise ValueError("dictionary code point table is too short")
            return code_point_table[index], pos
        return first, pos

    def read_string(pos: int) -> tuple[str, int]:
        characters = []
        while True:
            code_point, pos = read_code_point(pos)
            if code_point is None:
                return "".join(characters), pos
            characters.append(chr(code_point))

    words: set[str] = set()
    visited_arrays: set[int] = set()

    def read_node_array(start: int, prefix: str) -> None:
        if start in visited_arrays:
            raise ValueError("dictionary node arrays form a cycle")
        visited_arrays.add(start)
        if start < 0 or start >= size:
            raise ValueError("dictionary child array position is out of range")
        pos = start
        first = buffer[pos]
        if first < 0x80:
            node_count = first
            pos += 1
        else:
            if pos + 1 >= size:
                raise ValueError("dictionary node array is truncated")
            node_count = ((first & 0x7F) << 8) | buffer[pos + 1]
            pos += 2
        for _ in range(node_count):
            if pos >= size:
                raise ValueError("dictionary node is truncated")
            flags = buffer[pos]
            pos += 1
            if flags & DICTIONARY_HAS_MULTIPLE_CHARS:
                characters, pos = read_string(pos)
            else:
                code_point, pos = read_code_point(pos)
                characters = "" if code_point is None else chr(code_point)
            word = prefix + characters
            if flags & DICTIONARY_IS_TERMINAL:
                if pos >= size:
                    raise ValueError("dictionary node probability is truncated")
                pos += 1  # frequency byte, not needed for membership
                if not (flags & DICTIONARY_IS_NOT_A_WORD) and word:
                    words.add(word.lower())
            children = None
            high_flags = flags & 0xC0
            if high_flags:
                base = pos
                length = DICTIONARY_CHILDREN_ADDRESS_BYTES[high_flags]
                if pos + length > size:
                    raise ValueError("dictionary child address is truncated")
                offset = 0
                for _ in range(length):
                    offset = (offset << 8) | buffer[pos]
                    pos += 1
                children = base + offset
            if flags & DICTIONARY_HAS_SHORTCUTS:
                if pos + 2 > size:
                    raise ValueError("dictionary shortcut list is truncated")
                shortcut_size = (buffer[pos] << 8) | buffer[pos + 1]
                if shortcut_size < 2 or pos + shortcut_size > size:
                    raise ValueError("dictionary shortcut list has an invalid size")
                pos += shortcut_size
            if flags & DICTIONARY_HAS_BIGRAMS:
                while True:
                    if pos >= size:
                        raise ValueError("dictionary bigram list is truncated")
                    bigram_flags = buffer[pos]
                    pos += 1
                    address_size = {0x00: 0, 0x10: 1, 0x20: 2, 0x30: 3}[
                        bigram_flags & 0x30
                    ]
                    if pos + address_size > size:
                        raise ValueError("dictionary bigram address is truncated")
                    pos += address_size
                    if not (bigram_flags & 0x80):
                        break
            if children is not None:
                read_node_array(children, word)

    read_node_array(0, "")
    return frozenset(words)


def undo_restored_corrections(
    commits: Sequence[LogCommit],
    undos: Sequence[LogUndo],
    autocorrections: Sequence[LogAutocorrect] = (),
) -> dict[int, frozenset[str]]:
    """The lowercased corrected words blocked for each commit's typed word.

    For each (corrected, restored) pair, the block starts at the 3rd undo with
    those texts (ignoring case) and is active from that undo's time_ms onward.
    While a correction is blocked for a typed word, each English hand pick
    that commits that correction for that typed word from the strip
    (used_index >= 0, committed_text equal to the correction ignoring case,
    and no autocorrection row) counts as a pick.  The 3rd pick lifts the block
    from that commit's time_ms onward and resets the pair's undo count to 0,
    so 3 new undos block it again.
    """
    autocorrected = commit_autocorrections(commits, autocorrections)
    ordered_undos = sorted(undos, key=lambda item: (item.time_ms, item.id))
    ordered_commits = sorted(commits, key=lambda item: (item.time_ms, item.id))
    undo_counts: dict[tuple[str, str], int] = {}
    blocked: set[tuple[str, str]] = set()
    pick_counts: dict[tuple[str, str], int] = {}
    corrections: dict[int, frozenset[str]] = {}
    undo_index = 0
    for commit in ordered_commits:
        while (
            undo_index < len(ordered_undos)
            and ordered_undos[undo_index].time_ms <= commit.time_ms
        ):
            undo = ordered_undos[undo_index]
            undo_index += 1
            restored = undo.restored_text.lower()
            if not restored:
                continue
            pair = (restored, undo.corrected_text.lower())
            count = undo_counts.get(pair, 0) + 1
            undo_counts[pair] = count
            if count == 3 and pair not in blocked:
                blocked.add(pair)
                pick_counts[pair] = 0
        typed = commit.typed_text.lower()
        blocked_for_typed = {
            corrected for restored, corrected in blocked if restored == typed
        }
        committed = commit.committed_text.lower()
        if (
            is_english(commit.language)
            and commit.used_index >= 0
            and commit.id not in autocorrected
            and committed in blocked_for_typed
        ):
            pair = (typed, committed)
            picks = pick_counts.get(pair, 0) + 1
            if picks == 3:
                blocked.discard(pair)
                undo_counts[pair] = 0
                pick_counts[pair] = 0
            else:
                pick_counts[pair] = picks
        corrections[commit.id] = frozenset(
            corrected for restored, corrected in blocked if restored == typed
        )
    return corrections


def known_typed_words(
    commits: Sequence[LogCommit],
    dictionary_words: frozenset[str],
    undos: Sequence[LogUndo] = (),
    autocorrections: Sequence[LogAutocorrect] = (),
) -> dict[int, bool]:
    """Whether each commit's typed word was known before that commit.

    A typed word is known if, ignoring case, it is in the dictionary, has a
    correction currently blocked for it by at least 3 undos at or before the
    commit (from the 3rd undo's time_ms onward, until 3 English strip picks
    of that correction lift the block), or was kept as typed in an earlier
    English commit (used_index -1 with committed_text equal to typed_text).
    """
    ordered = sorted(commits, key=lambda item: (item.time_ms, item.id))
    restored_corrections = undo_restored_corrections(
        commits, undos, autocorrections
    )
    known_words: set[str] = set()
    known: dict[int, bool] = {}
    for commit in ordered:
        typed = commit.typed_text.lower()
        known[commit.id] = (
            typed in dictionary_words
            or typed in known_words
            or bool(restored_corrections[commit.id])
        )
        if (
            is_english(commit.language)
            and commit.used_index == -1
            and commit.committed_text.lower() == typed
            and typed
        ):
            known_words.add(typed)
    return known


def assign_letters(
    commits: Sequence[LogCommit], letters: Sequence[LogLetter]
) -> tuple[dict[int, tuple[LogLetter, ...]], int]:
    """Give each commit the letter rows since the previous commit.

    Rows after the last commit are returned as their count.  Commits of every
    language consume the rows before them; matching rows to a commit's typed
    word happens later.
    """
    ordered_commits = sorted(commits, key=lambda item: (item.time_ms, item.id))
    ordered_letters = sorted(letters, key=lambda item: (item.time_ms, item.id))
    assigned: dict[int, tuple[LogLetter, ...]] = {}
    cursor = 0
    for commit in ordered_commits:
        current = []
        while (
            cursor < len(ordered_letters)
            and ordered_letters[cursor].time_ms <= commit.time_ms
        ):
            current.append(ordered_letters[cursor])
            cursor += 1
        assigned[commit.id] = tuple(current)
    return assigned, len(ordered_letters) - cursor


def assign_deletes(
    commits: Sequence[LogCommit], deletes: Sequence[LogDelete]
) -> dict[int, tuple[LogDelete, ...]]:
    """Give each commit the delete rows since the previous commit."""
    ordered_commits = sorted(commits, key=lambda item: (item.time_ms, item.id))
    ordered_deletes = sorted(deletes, key=lambda item: (item.time_ms, item.id))
    assigned: dict[int, tuple[LogDelete, ...]] = {}
    cursor = 0
    for commit in ordered_commits:
        current = []
        while (
            cursor < len(ordered_deletes)
            and ordered_deletes[cursor].time_ms <= commit.time_ms
        ):
            current.append(ordered_deletes[cursor])
            cursor += 1
        assigned[commit.id] = tuple(current)
    return assigned


@dataclass(frozen=True)
class ReplayedRun:
    """A commit's letter rows after replaying its composing deletes."""

    rows: tuple[LogLetter, ...]
    first_delete_rows: tuple[LogLetter, ...] | None = None
    first_delete_time: int | None = None
    blocking_delete_kind: str | None = None


def replay_run(
    letters: Sequence[LogLetter], deletes: Sequence[LogDelete]
) -> ReplayedRun:
    """Replay letters and composing deletes in time order.

    A composing delete of count n drops the last n letter rows.  Any other
    delete except zhuyin marks the run blocked: committed, selection and word
    deletes can reach text from an earlier word, and an unknown kind is not
    safe to guess at.  Zhuyin deletes remove reading symbols, not letter rows.
    The first composing delete also keeps the rows just before it for the
    separate deleted-attempt score.
    """
    for delete in deletes:
        if delete.kind not in ("composing", "zhuyin"):
            return ReplayedRun(
                rows=tuple(letters),
                blocking_delete_kind=delete.kind,
            )
    events = [
        (letter.time_ms, 0, letter.id, letter) for letter in letters
    ] + [
        (delete.time_ms, 1, delete.id, delete)
        for delete in deletes
        if delete.kind in ("composing", "zhuyin")
    ]
    events.sort(key=lambda item: (item[0], item[1], item[2]))
    rows: list[LogLetter] = []
    first_delete_rows: tuple[LogLetter, ...] | None = None
    first_delete_time: int | None = None
    for _, kind, _, event in events:
        if kind == 0:
            rows.append(event)
        elif event.kind == "composing":
            if first_delete_rows is None:
                first_delete_rows = tuple(rows)
                first_delete_time = event.time_ms
            drop = min(event.count, len(rows))
            if drop > 0:
                del rows[-drop:]
    return ReplayedRun(
        rows=tuple(rows),
        first_delete_rows=first_delete_rows,
        first_delete_time=first_delete_time,
    )


def deleted_attempt_autocorrection(
    autocorrections: Sequence[LogAutocorrect],
    rows: Sequence[LogLetter],
    first_delete_time: int,
) -> LogAutocorrect | None:
    """The autocorrection logged for the deleted attempt, if any.

    It must be logged at or after the attempt's last tap and at or before the
    first composing delete, and its typed text must match the attempt's rows.
    """
    if not rows:
        return None
    typed = "".join(row.letter for row in rows).lower()
    last_tap_time = rows[-1].time_ms
    for autocorrection in sorted(
        autocorrections, key=lambda item: (item.time_ms, item.id)
    ):
        if autocorrection.time_ms < last_tap_time:
            continue
        if autocorrection.time_ms > first_delete_time:
            break
        if autocorrection.typed_text.lower() == typed:
            return autocorrection
    return None


def right_words(
    commits: Sequence[LogCommit], undos: Sequence[LogUndo]
) -> dict[int, str]:
    """The right word for each commit: committed, or restored after an undo."""
    ordered = sorted(commits, key=lambda item: (item.time_ms, item.id))
    times = [commit.time_ms for commit in ordered]
    right = {commit.id: commit.committed_text for commit in commits}
    for undo in sorted(undos, key=lambda item: (item.time_ms, item.id)):
        position = bisect.bisect_right(times, undo.time_ms) - 1
        if position < 0:
            continue
        commit = ordered[position]
        if commit.committed_text == undo.corrected_text:
            right[commit.id] = undo.restored_text
    return right


def commit_autocorrections(
    commits: Sequence[LogCommit], autocorrections: Sequence[LogAutocorrect]
) -> dict[int, LogAutocorrect]:
    """Match each commit to the autocorrection logged just after it."""
    ordered_commits = sorted(commits, key=lambda item: (item.time_ms, item.id))
    ordered_autocorrections = sorted(
        autocorrections, key=lambda item: (item.time_ms, item.id)
    )
    matched: dict[int, LogAutocorrect] = {}
    used: set[int] = set()
    for index, commit in enumerate(ordered_commits):
        next_time = (
            ordered_commits[index + 1].time_ms
            if index + 1 < len(ordered_commits)
            else None
        )
        for autocorrection in ordered_autocorrections:
            if autocorrection.id in used:
                continue
            if autocorrection.time_ms < commit.time_ms:
                continue
            if next_time is not None and autocorrection.time_ms >= next_time:
                continue
            if autocorrection.typed_text != commit.typed_text:
                continue
            matched[commit.id] = autocorrection
            used.add(autocorrection.id)
            break
    return matched


def map_tap(
    letter: str, x_offset: float, y_offset: float, layout: Layout
) -> tuple[float, float]:
    """Map a logged letter key offset onto the model's qwerty layout.

    HeliBoard records a tap's offset from its key's centre in key widths and
    heights.  The app's EnglishTapMapper adds that offset to the same letter's
    centre in QwertyTapBlend, which is this layout; uppercase letters map to
    their lowercase key.
    """
    lower = letter.lower()
    if len(lower) != 1 or lower not in layout.by_label:
        raise ValueError("tap letter is not on the layout")
    key = layout.by_label[lower]
    return key.x + float(x_offset), key.y + float(y_offset)


def map_letters(
    letters: Sequence[LogLetter], layout: Layout, max_taps: int = MAX_TAPS
) -> tuple[Tap, ...]:
    """The app's tap list: at most max_taps, stopping at a non-letter."""
    taps = []
    for row in letters:
        if len(taps) >= max_taps:
            break
        try:
            x, y = map_tap(row.letter, row.x_offset, row.y_offset, layout)
        except ValueError:
            break
        taps.append(Tap(x=x, y=y, aim=row.letter.lower()))
    return tuple(taps)


def typed_tap_letters(typed_text: str) -> str:
    """The typed word's letters up to the first non-letter (where tapping stops)."""
    letters = []
    for character in typed_text:
        if not character.isalpha():
            break
        letters.append(character)
    return "".join(letters)


def matching_tap_rows(
    rows: Sequence[LogLetter], typed_text: str
) -> tuple[LogLetter, ...] | None:
    """The last rows of the run, if they spell the typed word's letters."""
    letters = typed_tap_letters(typed_text)
    if not letters or len(rows) < len(letters):
        return None
    tail = tuple(rows[-len(letters):])
    if "".join(row.letter.lower() for row in tail) != letters.lower():
        return None
    return tail


def build_cases(
    data: LogData, layout: Layout
) -> tuple[list[Case], SkipCounts]:
    """English commits with taps, matched to their typed words.

    Composing deletes in each commit's run are replayed against its letter
    rows before matching.  A run with another text delete is skipped under
    its own count.
    """
    assigned, trailing = assign_letters(data.commits, data.letters)
    assigned_deletes = assign_deletes(data.commits, data.deletes)
    rights = right_words(data.commits, data.undos)
    autocorrections = commit_autocorrections(data.commits, data.autocorrections)
    ordered = sorted(data.commits, key=lambda item: (item.time_ms, item.id))
    cases = []
    non_english = 0
    no_taps = 0
    taps_mismatch = 0
    uncommitted_rows = trailing
    non_composing_deletes = 0
    for commit in ordered:
        run = assigned[commit.id]
        replayed = replay_run(run, assigned_deletes[commit.id])
        if not is_english(commit.language):
            non_english += 1
            if replayed.blocking_delete_kind is not None:
                uncommitted_rows += len(run)
            else:
                tail = matching_tap_rows(replayed.rows, commit.typed_text)
                uncommitted_rows += len(replayed.rows) - (
                    len(tail) if tail is not None else 0
                )
            continue
        if replayed.blocking_delete_kind is not None:
            non_composing_deletes += 1
            uncommitted_rows += len(run)
            continue
        typed_letters = typed_tap_letters(commit.typed_text)
        if not typed_letters:
            no_taps += 1
            uncommitted_rows += len(replayed.rows)
            continue
        tail = matching_tap_rows(replayed.rows, commit.typed_text)
        if tail is None:
            taps_mismatch += 1
            uncommitted_rows += len(replayed.rows)
            continue
        recovered = replayed.first_delete_rows is not None
        uncommitted_rows += len(replayed.rows) - len(tail)
        taps = map_letters(tail, layout)
        if not taps:
            no_taps += 1
            uncommitted_rows += len(tail)
            continue
        autocorrection = autocorrections.get(commit.id)
        if autocorrection is not None:
            heliboard_space = autocorrection.corrected_text
            picked_from_strip = False
        elif commit.committed_text == commit.typed_text:
            heliboard_space = commit.typed_text
            picked_from_strip = False
        else:
            heliboard_space = None
            picked_from_strip = True
        deleted_taps: tuple[Tap, ...] = ()
        deleted_typed_text = ""
        deleted_heliboard_space = None
        if recovered and replayed.first_delete_rows is not None:
            deleted_taps = map_letters(replayed.first_delete_rows, layout)
            deleted_typed_text = "".join(
                row.letter for row in replayed.first_delete_rows
            )
            if deleted_taps and replayed.first_delete_time is not None:
                deleted_autocorrection = deleted_attempt_autocorrection(
                    data.autocorrections,
                    replayed.first_delete_rows,
                    replayed.first_delete_time,
                )
                if deleted_autocorrection is not None:
                    deleted_heliboard_space = deleted_autocorrection.corrected_text
        cases.append(
            Case(
                commit=commit,
                right=rights[commit.id],
                taps=taps,
                heliboard_space=heliboard_space,
                picked_from_strip=picked_from_strip,
                heliboard_autocorrected=autocorrection is not None,
                recovered=recovered,
                deleted_taps=deleted_taps,
                deleted_typed_text=deleted_typed_text,
                deleted_heliboard_space=deleted_heliboard_space,
            )
        )
    return cases, SkipCounts(
        non_english_commits=non_english,
        english_no_taps=no_taps,
        taps_mismatch=taps_mismatch,
        uncommitted_letter_rows=uncommitted_rows,
        non_composing_deletes=non_composing_deletes,
    )


def _has_only_initial_capital(word: str) -> bool:
    return bool(word) and word[0].isupper() and not any(
        character.isupper() for character in word[1:]
    )


def heliboard_strip(offered: Sequence[str]) -> tuple[str, ...]:
    """HeliBoard's visible suggestion strip: offered[1:4].

    offered[0] is the typed-word slot HeliBoard logs, not a strip word.
    """
    return tuple(offered[1:4])


def heliboard_prediction_strip(predicted: Sequence[str]) -> tuple[str, ...]:
    """HeliBoard's visible next-word strip: the first 3 predicted entries.

    With nothing typed the list is a prediction list: SuggestedWords'
    wordCountToShow keeps the whole list (no typed-word slot), and
    SuggestionStripView lays out the first three strip entries, so the visible
    top 3 are predicted[:3].
    """
    return tuple(predicted[:3])


def model_strip(
    offered: Sequence[str], model_words: Sequence[str]
) -> tuple[str, ...]:
    """The strip with the model, in HeliBoard PR #99's merge order.

    HeliBoard's own choice (offered[1]) stays first, then all new model words
    in model order, then the remaining offered[2:], ignoring case duplicates
    and cut to 3.  Model words equal to the typed-word slot are dropped, as
    Suggest drops them after capitalization.
    """
    strip: list[str] = []
    seen: set[str] = set()

    def add(word: str) -> None:
        if not word:
            return
        key = word.lower()
        if key in seen:
            return
        seen.add(key)
        strip.append(word)

    if len(offered) > 1:
        add(offered[1])
    if offered and offered[0]:
        seen.add(offered[0].lower())
    for word in model_words:
        add(word)
    for word in offered[2:]:
        add(word)
    return tuple(strip[:3])


def _strip_has_word(strip: Sequence[str], word: str) -> bool:
    if not word:
        return False
    key = word.lower()
    return any(item.lower() == key for item in strip)


def _is_word(text: str) -> bool:
    """Whether a committed right word is a word, not empty or emoji-only."""
    return any(character.isalpha() for character in text)


def normalize_model_words(words: Sequence[str], typed_text: str) -> list[str]:
    """The model's words as ModelDictionary and Suggest would offer them.

    When the typed word has no capitals, a model word with only an initial
    capital is lowercased.  Duplicates are removed ignoring case.  Suggest
    drops model suggestions equal to the typed word; when the first model word
    is the typed word, it counts as what model autocorrect would commit, which
    keeps the typed word.
    """
    lower_typed = not any(character.isupper() for character in typed_text)
    normalized: list[str] = []
    seen: set[str] = set()
    for original in words:
        word = original
        if lower_typed and _has_only_initial_capital(word):
            word = word.lower()
        key = word.lower()
        if key in seen:
            continue
        seen.add(key)
        normalized.append(word)
    if not normalized:
        return normalized
    typed_key = typed_text.lower()
    if normalized[0].lower() == typed_key:
        normalized[0] = typed_text
    else:
        normalized = [
            word
            for index, word in enumerate(normalized)
            if index == 0 or word.lower() != typed_key
        ]
    return normalized


def _one_edit_away(first: str, second: str) -> bool:
    """Whether two words differ by one insert, delete, substitute or swap."""
    first = first.lower()
    second = second.lower()
    if first == second or abs(len(first) - len(second)) > 1:
        return False
    if len(first) == len(second):
        differences = [
            index
            for index in range(len(first))
            if first[index] != second[index]
        ]
        if len(differences) == 1:
            return True
        if len(differences) == 2:
            left, right = differences
            return (
                right == left + 1
                and first[left] == second[right]
                and first[right] == second[left]
            )
        return False
    shorter, longer = (
        (first, second) if len(first) < len(second) else (second, first)
    )
    index = 0
    skipped = False
    for character in longer:
        if index < len(shorter) and shorter[index] == character:
            index += 1
        elif skipped:
            return False
        else:
            skipped = True
    return True


def break_reason(
    case: Case,
    model_top1: str,
    can_produce: Callable[[str], bool] | None = None,
) -> str:
    """Why a break happened: the model top 1 missed a right word HeliBoard kept."""
    if can_produce is not None and not can_produce(case.right):
        return BREAK_UNPRODUCIBLE
    typed = case.commit.typed_text.lower()
    top = model_top1.lower()
    if typed and top.startswith(typed) and len(top) > len(typed):
        return BREAK_LONGER
    if top and _one_edit_away(case.right, top):
        return BREAK_ONE_LETTER
    return BREAK_OTHER


@dataclass
class GroupTally:
    words: int = 0
    heliboard_words: int = 0
    heliboard_right: int = 0
    picked_from_strip: int = 0
    model_top1: int = 0
    model_top3: int = 0
    fixes: int = 0
    breaks: int = 0
    heliboard_strip_right: int = 0
    model_strip_right: int = 0
    model_adds_right: int = 0
    model_loses_right: int = 0
    break_reasons: dict[str, int] = field(
        default_factory=lambda: {reason: 0 for reason in BREAK_REASONS}
    )

    def add(
        self,
        case: Case,
        guesses: Sequence[str],
        heliboard_scored: bool,
        can_produce: Callable[[str], bool] | None = None,
    ) -> None:
        right = case.right.lower()
        top = tuple(guesses[:3])
        model_top1 = bool(top) and top[0].lower() == right
        model_top3 = any(word.lower() == right for word in top)
        self.words += 1
        self.model_top1 += int(model_top1)
        self.model_top3 += int(model_top3)
        if not heliboard_scored:
            return
        self.heliboard_words += 1
        heliboard_strip_words = heliboard_strip(case.commit.offered)
        with_model_strip = model_strip(case.commit.offered, guesses)
        heliboard_has_right = _strip_has_word(heliboard_strip_words, case.right)
        model_has_right = _strip_has_word(with_model_strip, case.right)
        self.heliboard_strip_right += int(heliboard_has_right)
        self.model_strip_right += int(model_has_right)
        if model_has_right and not heliboard_has_right:
            self.model_adds_right += 1
        elif heliboard_has_right and not model_has_right:
            self.model_loses_right += 1
        if case.picked_from_strip:
            self.picked_from_strip += 1
            heliboard_right = False
        else:
            space = case.heliboard_space
            heliboard_right = space is not None and space.lower() == right
        self.heliboard_right += int(heliboard_right)
        if model_top1 and not heliboard_right:
            self.fixes += 1
        elif not model_top1 and heliboard_right:
            self.breaks += 1
            reason = break_reason(
                case, top[0] if top else "", can_produce
            )
            self.break_reasons[reason] += 1

    def add_gated(
        self,
        case: Case,
        guesses: Sequence[str],
        heliboard_scored: bool,
        known: bool | None = None,
    ) -> None:
        """Count the gated model: a known typed word keeps the typed word."""
        if known is None:
            known = gated_known(case, guesses)
        right = case.right.lower()
        gated_word = (
            case.commit.typed_text if known else (guesses[0] if guesses else "")
        )
        gated_top3: list[str] = []
        seen: set[str] = set()
        for word in (gated_word, *guesses):
            key = word.lower()
            if not word or key in seen:
                continue
            seen.add(key)
            gated_top3.append(word)
            if len(gated_top3) == 3:
                break
        model_top1 = bool(gated_word) and gated_word.lower() == right
        model_top3 = any(word.lower() == right for word in gated_top3)
        self.words += 1
        self.model_top1 += int(model_top1)
        self.model_top3 += int(model_top3)
        if not heliboard_scored:
            return
        self.heliboard_words += 1
        if case.picked_from_strip:
            self.picked_from_strip += 1
            heliboard_right = False
        else:
            space = case.heliboard_space
            heliboard_right = space is not None and space.lower() == right
        self.heliboard_right += int(heliboard_right)
        if model_top1 and not heliboard_right:
            self.fixes += 1
        elif not model_top1 and heliboard_right:
            self.breaks += 1


def gated_known(case: Case, guesses: Sequence[str]) -> bool:
    """Whether the gated model treats the typed word as known.

    Dictionary and earlier-typed knowledge always applies.  Knowledge from
    undos only blocks the undone correction, so it applies only when the
    model's top word is one of those corrections (ignoring case).
    """
    if case.known:
        return True
    if not case.undo_corrections or not guesses:
        return False
    top = guesses[0].lower()
    return bool(top) and top in case.undo_corrections


@dataclass
class NextWordTally:
    """Counts for next words guessed from context alone, with no taps."""

    commits: int = 0
    top3: int = 0
    left_out: int = 0
    predicted_commits: int = 0
    comparison_commits: int = 0
    comparison_top3: int = 0
    heliboard_top3: int = 0
    model_adds: int = 0
    model_loses: int = 0

    def add(
        self,
        right: str,
        guesses: Sequence[str],
        predicted: Sequence[str] | None = None,
    ) -> None:
        self.commits += 1
        target = right.lower()
        model_right = bool(target) and any(
            word.lower() == target for word in guesses[:3]
        )
        self.top3 += int(model_right)
        if not predicted:
            return
        self.comparison_commits += 1
        self.comparison_top3 += int(model_right)
        heliboard_right = bool(target) and any(
            word.lower() == target
            for word in heliboard_prediction_strip(predicted)
        )
        self.heliboard_top3 += int(heliboard_right)
        if model_right and not heliboard_right:
            self.model_adds += 1
        elif heliboard_right and not model_right:
            self.model_loses += 1


def typed_word_close(
    top_score: float | None, typed_score: float | None
) -> bool:
    """FUTO's rule: typed word at least 1/2.5 of the top word's probability."""
    if top_score is None or typed_score is None:
        return False
    if not (math.isfinite(top_score) and math.isfinite(typed_score)):
        return False
    return typed_score - top_score >= -math.log(TYPED_CLOSE_RATIO)


@dataclass
class AgreementEntry:
    words: int = 0
    right: int = 0
    fixes: int = 0
    breaks: int = 0
    vetoed: int = 0
    vetoed_right: int = 0
    vetoed_wrong: int = 0

    def add_result(self, result: str | None, case: Case) -> None:
        self.words += 1
        right = result is not None and result.lower() == case.right.lower()
        self.right += int(right)
        heliboard_right = _heliboard_right(case)
        if right and not heliboard_right:
            self.fixes += 1
        elif not right and heliboard_right:
            self.breaks += 1


@dataclass
class AgreementTally:
    """HeliBoard's space against versions that defer to the model."""

    heliboard: AgreementEntry = field(default_factory=AgreementEntry)
    veto: AgreementEntry = field(default_factory=AgreementEntry)
    veto_typed_close: AgreementEntry = field(default_factory=AgreementEntry)

    def add(
        self,
        case: Case,
        guesses: Sequence[str],
        heliboard_scored: bool,
        scores: Sequence[float] = (),
        typed_score: float | None = None,
    ) -> None:
        if not heliboard_scored:
            return
        space = None if case.picked_from_strip else case.heliboard_space
        self.heliboard.add_result(space, case)
        top = guesses[0] if guesses else ""
        top_score = float(scores[0]) if scores else None
        close = typed_word_close(top_score, typed_score)
        correction = case.heliboard_space or ""
        agrees = (
            case.heliboard_autocorrected
            and bool(top)
            and top.lower() == correction.lower()
        )
        for entry, use_typed_close in (
            (self.veto, False),
            (self.veto_typed_close, True),
        ):
            if not case.heliboard_autocorrected:
                result = space
                vetoed = False
            else:
                vetoed = not agrees or (use_typed_close and close)
                result = case.commit.typed_text if vetoed else correction
            entry.add_result(result, case)
            if vetoed:
                entry.vetoed += 1
                if correction.lower() == case.right.lower():
                    entry.vetoed_right += 1
                else:
                    entry.vetoed_wrong += 1


@dataclass
class DeletedAttemptTally:
    """Scores for the taps just before a recovered word's first composing delete."""

    words: int = 0
    model_top1: int = 0
    model_top3: int = 0
    heliboard_words: int = 0
    heliboard_right: int = 0

    def add(self, case: Case, guesses: Sequence[str]) -> None:
        self.words += 1
        right = case.right.lower()
        top = tuple(guesses[:3])
        self.model_top1 += int(bool(top) and top[0].lower() == right)
        self.model_top3 += int(
            any(word.lower() == right for word in top)
        )
        if case.deleted_heliboard_space is not None:
            self.heliboard_words += 1
            self.heliboard_right += int(
                case.deleted_heliboard_space.lower() == right
            )


class Tally:
    """Counts split by whether the typed word was already the right word."""

    def __init__(
        self,
        heliboard_before: int | None = None,
        can_produce: Callable[[str], bool] | None = None,
        agreement: bool = False,
    ) -> None:
        self.heliboard_before = heliboard_before
        self.can_produce = can_produce
        self.groups = {
            GROUP_RIGHT: GroupTally(),
            GROUP_DIFFERS: GroupTally(),
        }
        self.total = GroupTally()
        self.known_groups = {
            GROUP_KNOWN: GroupTally(),
            GROUP_UNKNOWN: GroupTally(),
        }
        self.known_total = GroupTally()
        self.next_words = NextWordTally()
        self.deleted_attempts = DeletedAttemptTally()
        self.agreement = AgreementTally() if agreement else None

    def add(
        self,
        case: Case,
        guesses: Sequence[str],
        *,
        scores: Sequence[float] = (),
        typed_score: float | None = None,
    ) -> None:
        typed_right = case.commit.typed_text.lower() == case.right.lower()
        group = self.groups[GROUP_RIGHT if typed_right else GROUP_DIFFERS]
        heliboard_scored = (
            self.heliboard_before is None
            or case.commit.time_ms < self.heliboard_before
        )
        group.add(case, guesses, heliboard_scored, self.can_produce)
        self.total.add(case, guesses, heliboard_scored, self.can_produce)
        known = gated_known(case, guesses)
        known_group = self.known_groups[GROUP_KNOWN if known else GROUP_UNKNOWN]
        known_group.add_gated(case, guesses, heliboard_scored, known)
        self.known_total.add_gated(case, guesses, heliboard_scored, known)
        if self.agreement is not None:
            self.agreement.add(
                case, guesses, heliboard_scored, scores, typed_score
            )


class ModelScorer:
    """Scores a word's context and taps through a GGUF and llama_backend."""

    def __init__(
        self,
        model_path: str | Path,
        layout: Layout,
        tap_config: TapConfig,
        threads: int | None = None,
        exact_tap_bonus: float = 0.0,
        tap_temperature: float | None = None,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"no model at {model_path}")
        if tap_temperature is not None:
            temperature = float(tap_temperature)
            if not (temperature > 0.0 and temperature < float("inf")):
                raise ValueError("tap temperature must be positive and finite")
            tap_config = replace(tap_config, blend_temperature=temperature)
        directory = model_path.parent
        info_path = directory / LETTERS_INFO_NAME
        if not info_path.is_file():
            raise FileNotFoundError(f"no {LETTERS_INFO_NAME} next to {model_path}")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        letter_ids = info.get("token_ids")
        if not isinstance(letter_ids, list):
            raise ValueError(f"{info_path} has no token_ids list")
        self.layout = layout
        self.tap_config = tap_config
        self.runner = LlamaRunner(model_path, n_ctx=256, threads=threads)
        try:
            self.tokenizer = GgufTokenizer(self.runner, letter_ids)
            self.letters = load_letter_embeddings(
                directory, self.tokenizer.letter_token_ids
            )
            self.search = LlamaWordSearch(
                self.runner,
                self.tokenizer,
                self.letters,
                max_word_tokens=MAX_WORD_TOKENS,
                exact_tap_bonus=exact_tap_bonus,
            )
        except BaseException:
            self.runner.close()
            raise

    def close(self) -> None:
        self.runner.close()

    def __enter__(self) -> ModelScorer:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _prompt(self, context_before: str, taps: Sequence[Tap]) -> Prompt:
        # ModelDictionary trims trailing spaces before tokenizing and keeps
        # its last 32 context tokens, then feeds the first 24 taps.
        context_ids = self.runner.tokenize(context_before.rstrip(" "))
        if len(context_ids) > MAX_CONTEXT_TOKENS:
            context_ids = context_ids[-MAX_CONTEXT_TOKENS:]
        tap_ids, tap_weights = blend_tap_tokens(
            taps[:MAX_TAPS], self.layout, self.tap_config, self.tokenizer
        )
        return make_prompt(self.tokenizer, context_ids, tap_ids, tap_weights)

    def guesses(
        self, context_before: str, taps: Sequence[Tap]
    ) -> list[str]:
        prompt = self._prompt(context_before, taps)
        return self.search.words([prompt], top=3)[0]

    def guesses_with_scores(
        self, context_before: str, taps: Sequence[Tap], typed_text: str
    ) -> tuple[list[str], list[float], float | None]:
        """Top words with beam log-scores, and the typed word's log-score.

        The typed word's beam score is used when it is among the top words;
        otherwise ``score_word`` scores it on the beam's scale: the best of
        its lowercase and as-typed forms and the best tokenisation of each.
        """
        prompt = self._prompt(context_before, taps)
        entries = self.search.words_with_scores([prompt], top=3)[0]
        words = [word for word, _ in entries]
        scores = [float(score) for _, score in entries]
        typed_key = typed_text.lower()
        typed_score = next(
            (
                float(score)
                for word, score in entries
                if word.lower() == typed_key
            ),
            None,
        )
        if typed_score is None:
            score = self.search.score_word(prompt, typed_text)
            typed_score = None if score is None else float(score)
        return words, scores, typed_score

    def can_produce(self, word: str) -> bool:
        """Whether the model's word search can spell ``word`` as a whole word.

        Its tokenization must fit the 12-piece cap, start with a word-initial
        piece the search allows, continue only with allowed pieces, and use
        no byte-fallback piece (a byte the general model's vocabulary never
        saw).
        """
        if not word:
            return False
        token_ids = [int(value) for value in self.tokenizer.encode(word)]
        if not token_ids or len(token_ids) > MAX_WORD_TOKENS:
            return False
        if not bool(self.search.start_mask[token_ids[0]]):
            return False
        if not all(
            bool(self.search.continue_mask[token_id])
            for token_id in token_ids[1:]
        ):
            return False
        if any(
            self.runner.token_attr(token_id) & TOKEN_ATTR_BYTE
            for token_id in token_ids
        ):
            return False
        decoded = self.tokenizer.decode(token_ids).strip()
        return decoded.lower() == word.strip().lower()


@dataclass(frozen=True)
class BenchResult:
    tally: Tally
    skipped: SkipCounts
    heliboard_before: int | None
    elapsed_seconds: float
    searches: int
    exact_tap_bonus: float = 0.0
    tap_temperature: float | None = None
    dictionary_path: Path | None = None
    has_predicted_column: bool = False
    has_deletes_table: bool = False
    recovered_words: int = 0


def _heliboard_right(case: Case) -> bool:
    if case.picked_from_strip:
        return False
    space = case.heliboard_space
    return space is not None and space.lower() == case.right.lower()


def _example_line(case: Case, guesses: Sequence[str]) -> dict[str, Any]:
    right = case.right.lower()
    top = tuple(guesses[:3])
    return {
        "time_ms": case.commit.time_ms,
        "language": case.commit.language,
        "context": case.commit.context_before,
        "typed": case.commit.typed_text,
        "right": case.right,
        "heliboard_space": case.heliboard_space,
        "heliboard_picked_from_strip": case.picked_from_strip,
        "heliboard_used_index": case.commit.used_index,
        "model_top3": list(top),
        "heliboard_right": _heliboard_right(case),
        "model_top1_right": bool(top) and top[0].lower() == right,
        "model_top3_right": any(word.lower() == right for word in top),
        "typed_was_right": case.commit.typed_text.lower() == right,
    }


def run_bench(
    db_path: str | Path,
    model_path: str | Path,
    heliboard_before: int | None = None,
    examples_path: str | Path | None = None,
    threads: int | None = None,
    layout: Layout | None = None,
    tap_config: TapConfig | None = None,
    exact_tap_bonus: float = 0.0,
    tap_temperature: float | None = None,
    dictionary_path: str | Path | None = None,
    agreement: bool = False,
) -> BenchResult:
    layout = layout or load_layout(DEFAULT_LAYOUT)
    tap_config = tap_config or load_tap_config(DEFAULT_CONFIG)
    try:
        bonus = float(exact_tap_bonus)
    except (TypeError, ValueError):
        raise ValueError("exact-tap bonus must be a number") from None
    if not (0.0 <= bonus < float("inf")):
        raise ValueError("exact-tap bonus must be nonnegative and finite")
    if tap_temperature is not None:
        try:
            temperature = float(tap_temperature)
        except (TypeError, ValueError):
            raise ValueError("tap temperature must be a number") from None
        if not (0.0 < temperature < float("inf")):
            raise ValueError("tap temperature must be positive and finite")
    else:
        temperature = None
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"no model at {model_path}")
    if not (model_path.parent / LETTERS_INFO_NAME).is_file():
        raise FileNotFoundError(f"no {LETTERS_INFO_NAME} next to {model_path}")
    dictionary = Path(dictionary_path) if dictionary_path is not None else None
    dictionary_words = load_dictionary(dictionary) if dictionary is not None else None
    data = load_log(db_path)
    cases, skipped = build_cases(data, layout)
    recovered_words = sum(1 for case in cases if case.recovered)
    rights = right_words(data.commits, data.undos)
    next_word_items: list[tuple[LogCommit, str]] = []
    next_word_left_out = 0
    next_word_predicted = 0
    for commit in sorted(
        data.commits, key=lambda item: (item.time_ms, item.id)
    ):
        if not is_english(commit.language):
            continue
        if data.has_predicted_column and commit.predicted:
            next_word_predicted += 1
        right = rights[commit.id]
        if not _is_word(right):
            next_word_left_out += 1
            continue
        next_word_items.append((commit, right))
    if dictionary_words is not None:
        known = known_typed_words(
            data.commits,
            dictionary_words,
            autocorrections=data.autocorrections,
        )
        undo_corrections = undo_restored_corrections(
            data.commits, data.undos, data.autocorrections
        )
        cases = [
            replace(
                case,
                known=known[case.commit.id],
                undo_corrections=undo_corrections[case.commit.id],
            )
            for case in cases
        ]
    elapsed = 0.0
    examples = None
    if examples_path is not None:
        examples = Path(examples_path).open("w", encoding="utf-8")
    try:
        scorer = (
            ModelScorer(
                model_path,
                layout,
                tap_config,
                threads=threads,
                exact_tap_bonus=bonus,
                tap_temperature=temperature,
            )
            if cases or next_word_items
            else None
        )
        tally = Tally(
            heliboard_before,
            can_produce=getattr(scorer, "can_produce", None)
            if scorer is not None
            else None,
            agreement=agreement,
        )
        tally.next_words.left_out = next_word_left_out
        tally.next_words.predicted_commits = next_word_predicted
        deleted_searches = 0
        try:
            for case in cases:
                started = time.perf_counter()
                scores: Sequence[float] = ()
                typed_score: float | None = None
                if scorer is not None:
                    if agreement and hasattr(scorer, "guesses_with_scores"):
                        (
                            raw_guesses,
                            scores,
                            typed_score,
                        ) = scorer.guesses_with_scores(
                            case.commit.context_before,
                            case.taps,
                            case.commit.typed_text,
                        )
                    else:
                        raw_guesses = scorer.guesses(
                            case.commit.context_before, case.taps
                        )
                    guesses = normalize_model_words(
                        raw_guesses, case.commit.typed_text
                    )
                else:
                    guesses = []
                elapsed += time.perf_counter() - started
                tally.add(
                    case,
                    guesses,
                    scores=scores,
                    typed_score=typed_score,
                )
                if examples is not None:
                    examples.write(
                        json.dumps(
                            _example_line(case, guesses),
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                if case.recovered and case.deleted_taps and scorer is not None:
                    started = time.perf_counter()
                    raw_deleted_guesses = scorer.guesses(
                        case.commit.context_before, case.deleted_taps
                    )
                    elapsed += time.perf_counter() - started
                    deleted_guesses = normalize_model_words(
                        raw_deleted_guesses, case.deleted_typed_text
                    )
                    tally.deleted_attempts.add(case, deleted_guesses)
                    deleted_searches += 1
            for commit, right_word in next_word_items:
                started = time.perf_counter()
                if scorer is not None:
                    next_guesses = scorer.guesses(
                        commit.context_before[-NEXT_WORD_CONTEXT_CHARS:], ()
                    )
                else:
                    next_guesses = []
                elapsed += time.perf_counter() - started
                tally.next_words.add(
                    right_word,
                    next_guesses,
                    commit.predicted if data.has_predicted_column else None,
                )
        finally:
            if scorer is not None:
                scorer.close()
    finally:
        if examples is not None:
            examples.close()
    return BenchResult(
        tally=tally,
        skipped=skipped,
        heliboard_before=heliboard_before,
        elapsed_seconds=elapsed,
        searches=len(cases) + len(next_word_items) + deleted_searches,
        exact_tap_bonus=bonus,
        tap_temperature=temperature,
        dictionary_path=dictionary,
        has_predicted_column=data.has_predicted_column,
        has_deletes_table=data.has_deletes_table,
        recovered_words=recovered_words,
    )


def parse_time(value: str) -> int:
    """Epoch milliseconds, or an ISO 8601 date/time (local if no offset)."""
    text = value.strip()
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    iso = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        parsed = datetime.fromisoformat(iso)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "expected epoch milliseconds or an ISO 8601 date/time"
        ) from error
    if parsed.tzinfo is None:
        parsed = parsed.astimezone()
    return int(round(parsed.timestamp() * 1000))


def _fraction(right: int, total: int) -> str:
    if total == 0:
        return "0/0"
    return f"{right}/{total} ({100.0 * right / total:.1f}%)"


def _cutoff_text(milliseconds: int | None) -> str:
    if milliseconds is None:
        return "no --heliboard-before cutoff"
    moment = datetime.fromtimestamp(milliseconds / 1000.0).astimezone()
    return moment.isoformat(timespec="seconds")


def format_report(result: BenchResult) -> str:
    tally = result.tally
    skipped = result.skipped
    total_words = tally.total.words
    lines = [
        f"English commits with taps: {total_words} "
        f"({GROUP_RIGHT}: {tally.groups[GROUP_RIGHT].words}, "
        f"{GROUP_DIFFERS}: {tally.groups[GROUP_DIFFERS].words})",
        "Skipped: "
        f"{skipped.english_no_taps} English commits with no taps, "
        f"{skipped.taps_mismatch} commits where taps don't match the typed word, "
        f"{skipped.uncommitted_letter_rows} uncommitted letter rows, "
        f"{skipped.non_english_commits} non-English commits, "
        f"{skipped.non_composing_deletes} commits with a non-composing delete",
        "HeliBoard's space counted on "
        f"{tally.total.heliboard_words} of {total_words} words "
        f"({_cutoff_text(result.heliboard_before)}); "
        f"model counted on all {total_words}",
        "Words picked from the strip: "
        f"{tally.total.picked_from_strip} of {tally.total.heliboard_words} "
        "HeliBoard-scored words (counted as HeliBoard misses)",
        "",
    ]
    if result.has_deletes_table:
        lines.insert(
            1, f"Recovered from composing deletes: {result.recovered_words}"
        )
    headers = [
        "Group",
        "Words",
        "HeliBoard's space right",
        "Model top 1 right",
        "Model top 3 right",
        "Fixes",
        "Breaks",
    ]
    rows = []
    for name in (GROUP_RIGHT, GROUP_DIFFERS):
        group = tally.groups[name]
        rows.append(
            [
                name,
                str(group.words),
                _fraction(group.heliboard_right, group.heliboard_words),
                _fraction(group.model_top1, group.words),
                "n/a"
                if name == GROUP_RIGHT
                else _fraction(group.model_top3, group.words),
                str(group.fixes),
                str(group.breaks),
            ]
        )
    total = tally.total
    rows.append(
        [
            "all",
            str(total.words),
            _fraction(total.heliboard_right, total.heliboard_words),
            _fraction(total.model_top1, total.words),
            _fraction(total.model_top3, total.words),
            str(total.fixes),
            str(total.breaks),
        ]
    )
    widths = [
        max(len(row[column]) for row in [headers, *rows])
        for column in range(len(headers))
    ]

    def format_row(row: Sequence[str]) -> str:
        cells = []
        for index, cell in enumerate(row):
            if index == 0:
                cells.append(cell.ljust(widths[index]))
            else:
                cells.append(cell.rjust(widths[index]))
        return "  ".join(cells)

    lines.append(format_row(headers))
    lines.append(format_row(["-" * width for width in widths]))
    for row in rows:
        lines.append(format_row(row))
    lines.append("")
    if result.has_deletes_table:
        attempts = tally.deleted_attempts
        heliboard_space = (
            "n/a"
            if attempts.heliboard_words == 0
            else _fraction(attempts.heliboard_right, attempts.heliboard_words)
        )
        lines.append(
            "Deleted attempts (taps before first composing delete): "
            f"{attempts.words} words, HeliBoard's space right: {heliboard_space}, "
            f"model top 1 right: {_fraction(attempts.model_top1, attempts.words)}, "
            f"model top 3 right: {_fraction(attempts.model_top3, attempts.words)}"
        )
        lines.append("")
    if tally.agreement is not None:
        agreement = tally.agreement
        agreement_headers = ["Variant", "Words", "Right", "Fixes", "Breaks"]
        agreement_rows = []
        for label, entry in (
            ("HeliBoard's space", agreement.heliboard),
            ("veto", agreement.veto),
            ("veto + typed close", agreement.veto_typed_close),
        ):
            agreement_rows.append(
                [
                    label,
                    str(entry.words),
                    _fraction(entry.right, entry.words),
                    str(entry.fixes),
                    str(entry.breaks),
                ]
            )
        agreement_widths = [
            max(len(row[column]) for row in [agreement_headers, *agreement_rows])
            for column in range(len(agreement_headers))
        ]

        def format_agreement_row(row: Sequence[str]) -> str:
            cells = []
            for index, cell in enumerate(row):
                if index == 0:
                    cells.append(cell.ljust(agreement_widths[index]))
                else:
                    cells.append(cell.rjust(agreement_widths[index]))
            return "  ".join(cells)

        lines.append("Agreement with HeliBoard's space (HeliBoard-scored words):")
        lines.append(format_agreement_row(agreement_headers))
        lines.append(
            format_agreement_row(["-" * width for width in agreement_widths])
        )
        for row in agreement_rows:
            lines.append(format_agreement_row(row))
        lines.append("")
        lines.append("HeliBoard autocorrections vetoed:")
        for label, entry in (
            ("veto", agreement.veto),
            ("veto + typed close", agreement.veto_typed_close),
        ):
            lines.append(
                f"  {label}: {entry.vetoed} "
                f"({entry.vetoed_right} right, {entry.vetoed_wrong} wrong)"
            )
        lines.append("")
    if result.dictionary_path is not None:
        gated_headers = [
            "Group",
            "Words",
            "HeliBoard's space right",
            "Gated model top 1 right",
            "Gated model top 3 right",
            "Fixes",
            "Breaks",
        ]
        gated_rows = []
        for name in (GROUP_KNOWN, GROUP_UNKNOWN):
            group = tally.known_groups[name]
            gated_rows.append(
                [
                    name,
                    str(group.words),
                    _fraction(group.heliboard_right, group.heliboard_words),
                    _fraction(group.model_top1, group.words),
                    _fraction(group.model_top3, group.words),
                    str(group.fixes),
                    str(group.breaks),
                ]
            )
        gated_total = tally.known_total
        gated_rows.append(
            [
                "gated model total",
                str(gated_total.words),
                _fraction(
                    gated_total.heliboard_right, gated_total.heliboard_words
                ),
                _fraction(gated_total.model_top1, gated_total.words),
                _fraction(gated_total.model_top3, gated_total.words),
                str(gated_total.fixes),
                str(gated_total.breaks),
            ]
        )
        gated_widths = [
            max(len(row[column]) for row in [gated_headers, *gated_rows])
            for column in range(len(gated_headers))
        ]

        def format_gated_row(row: Sequence[str]) -> str:
            cells = []
            for index, cell in enumerate(row):
                if index == 0:
                    cells.append(cell.ljust(gated_widths[index]))
                else:
                    cells.append(cell.rjust(gated_widths[index]))
            return "  ".join(cells)

        lines.append("Gated model by typed-word knowledge:")
        lines.append(format_gated_row(gated_headers))
        lines.append(
            format_gated_row(["-" * width for width in gated_widths])
        )
        for row in gated_rows:
            lines.append(format_gated_row(row))
        lines.append("")
        lines.append(
            "Known typed words are in the dictionary (ignoring case), were "
            "restored from the same corrected word by 3 undos at or before the "
            "commit, or were kept as typed in an earlier English commit "
            "(used_index -1 with committed_text equal to typed_text); the gated "
            "model keeps them. A word known only from undos blocks just that "
            "correction: it keeps the typed word only when the model's top word "
            "equals the undone correction, and otherwise uses the model's top "
            "word. While a correction is blocked for a typed word, 3 English "
            "strip picks of that correction for that typed word (used_index >= "
            "0 with committed_text equal to the correction and no "
            "autocorrection row) lift the block from the 3rd pick's time "
            "onward and reset the pair's undo count. "
            "Unknown typed words use the model's top word. Gated model "
            "top 3 right is the gated top word followed by the model's guesses, "
            "without duplicates, cut to 3. Gated Fixes/Breaks compare the gated "
            "top word with HeliBoard's space on the HeliBoard-scored words only."
        )
        lines.append("")
    lines.append(
        "Fixes/Breaks compare the model's top word with HeliBoard's space "
        "on the HeliBoard-scored words only."
    )
    if result.exact_tap_bonus or result.tap_temperature is not None:
        options = []
        if result.exact_tap_bonus:
            options.append(f"exact-tap bonus {result.exact_tap_bonus:g}")
        if result.tap_temperature is not None:
            options.append(f"tap blend temperature {result.tap_temperature:g}")
        lines.append("Search options: " + ", ".join(options))
    lines.append("")
    lines.append("Breaks by reason:")
    reason_headers = ["Reason", GROUP_RIGHT, GROUP_DIFFERS, "all"]
    reason_rows = [
        [
            reason,
            str(tally.groups[GROUP_RIGHT].break_reasons[reason]),
            str(tally.groups[GROUP_DIFFERS].break_reasons[reason]),
            str(tally.total.break_reasons[reason]),
        ]
        for reason in BREAK_REASONS
    ]
    reason_widths = [
        max(len(row[column]) for row in [reason_headers, *reason_rows])
        for column in range(len(reason_headers))
    ]

    def format_reason_row(row: Sequence[str]) -> str:
        cells = []
        for index, cell in enumerate(row):
            if index == 0:
                cells.append(cell.ljust(reason_widths[index]))
            else:
                cells.append(cell.rjust(reason_widths[index]))
        return "  ".join(cells)

    lines.append(format_reason_row(reason_headers))
    lines.append(
        format_reason_row(["-" * width for width in reason_widths])
    )
    for row in reason_rows:
        lines.append(format_reason_row(row))
    lines.append("")
    lines.append("Strip comparison (HeliBoard-scored commits):")
    strip_headers = [
        "Group",
        "Words",
        "HeliBoard strip right",
        "Model strip right",
        "Model adds right word",
        "Model loses right word",
    ]
    strip_rows = []
    for name, group in (
        (GROUP_RIGHT, tally.groups[GROUP_RIGHT]),
        (GROUP_DIFFERS, tally.groups[GROUP_DIFFERS]),
        ("all", tally.total),
    ):
        strip_words = group.heliboard_words
        strip_rows.append(
            [
                name,
                str(strip_words),
                _fraction(group.heliboard_strip_right, strip_words),
                _fraction(group.model_strip_right, strip_words),
                _fraction(group.model_adds_right, strip_words),
                _fraction(group.model_loses_right, strip_words),
            ]
        )
    strip_widths = [
        max(len(row[column]) for row in [strip_headers, *strip_rows])
        for column in range(len(strip_headers))
    ]

    def format_strip_row(row: Sequence[str]) -> str:
        cells = []
        for index, cell in enumerate(row):
            if index == 0:
                cells.append(cell.ljust(strip_widths[index]))
            else:
                cells.append(cell.rjust(strip_widths[index]))
        return "  ".join(cells)

    lines.append(format_strip_row(strip_headers))
    lines.append(
        format_strip_row(["-" * width for width in strip_widths])
    )
    for row in strip_rows:
        lines.append(format_strip_row(row))
    lines.append("")
    lines.append(
        "Next words (English commits with a word as the right word, "
        "20-character context, no taps):"
    )
    lines.append(
        "Right word in model top 3: "
        + _fraction(
            tally.next_words.top3,
            tally.next_words.commits,
        )
    )
    lines.append(
        "Left out (right word is not a word): "
        f"{tally.next_words.left_out}"
    )
    if not result.has_predicted_column:
        lines.append("HeliBoard predicted column is missing from this log.")
    else:
        lines.append(
            "English commits with non-empty predicted: "
            f"{tally.next_words.predicted_commits}"
        )
        if tally.next_words.predicted_commits:
            lines.append(
                "Next-word comparison (English commits with a non-empty "
                "predicted strip and a word as the right word, "
                "20-character context, no taps):"
            )
            lines.append(
                f"Commits: {tally.next_words.comparison_commits}"
            )
            lines.append(
                "HeliBoard top-3 right: "
                + _fraction(
                    tally.next_words.heliboard_top3,
                    tally.next_words.comparison_commits,
                )
            )
            lines.append(
                "Model top-3 right: "
                + _fraction(
                    tally.next_words.comparison_top3,
                    tally.next_words.comparison_commits,
                )
            )
            lines.append(
                "Model adds: "
                + _fraction(
                    tally.next_words.model_adds,
                    tally.next_words.comparison_commits,
                )
            )
            lines.append(
                "Model loses: "
                + _fraction(
                    tally.next_words.model_loses,
                    tally.next_words.comparison_commits,
                )
            )
    lines.append("")
    if result.searches:
        ms_per_word = 1000.0 * result.elapsed_seconds / result.searches
        lines.append(
            f"Model search: {ms_per_word:.2f} ms/word on this PC "
            f"({result.searches} searches, {result.elapsed_seconds:.2f} s total)"
        )
    else:
        lines.append("Model search: 0.00 ms/word (no searches)")
    lines.append(
        "Model words apply ModelDictionary's casing rule and Suggest's "
        "case-insensitive deduplication; HeliBoard's known-word dictionary "
        "filter is not applied. When the first model word is the typed word "
        "(ignoring case), it counts as keeping the typed word."
    )
    lines.append("Notes:")
    lines.append(
        "- The log keeps 20 characters of context before each word while the "
        "phone feeds up to 32 tokens, so the model's numbers here are a little "
        "pessimistic for that reason."
    )
    if result.has_deletes_table:
        lines.append(
            "- Letter rows in each commit's run are replayed with composing "
            "deletes in time order: each delete drops that many of the last "
            "letter rows before matching the typed word, and recovered words "
            "count as ordinary cases. A run with a committed, selection or "
            "word delete is still skipped because those can reach text from "
            "an earlier word. Each recovered word's deleted attempt (the taps "
            "just before its first composing delete) is scored separately "
            "against the right word; HeliBoard's space there counts only "
            "when a matching autocorrection was logged at that point, "
            "otherwise it is n/a."
        )
    else:
        lines.append(
            "- Backspaced-and-retyped words are skipped rather than reconstructed, "
            "because the log has no delete rows. Logging backspaces in HeliBoard "
            "would fix that later."
        )
    lines.append(
        "- A break's right word can't be produced when it is over 12 model "
        "pieces, uses a piece the search cannot start or continue with, or "
        "needs a byte-fallback piece (a word the general vocabulary did not "
        "include). A longer completion extends the typed word; otherwise one "
        "letter away counts an insertion, deletion, substitution or adjacent "
        "swap."
    )
    lines.append(
        "- The strip comparison counts only HeliBoard-scored commits. "
        "HeliBoard's strip is the three visible logged offered entries, "
        "offered[1:4] (offered[0] is the typed-word slot). The strip with the "
        "model follows HeliBoard's merge order: offered[1] first, then all new "
        "model words in model order, then the remaining offered[2:], ignoring "
        "case duplicates and cut to 3. A user-history word that matches the "
        "typed word stays ahead of the model on the phone, but the log can't "
        "tell which offered words came from history, so the model strip here "
        "can't move one ahead. Model adds right word means the right word is "
        "on the model strip but not HeliBoard's; model loses right word is "
        "the reverse."
    )
    if result.has_predicted_column:
        lines.append(
            "- Next-word counts use English commits whose right word (after "
            "undos) contains a letter, with no taps and the 20 logged context "
            "characters, matching the right word against the model's top 3 "
            "ignoring case. The model-only line counts every such commit, "
            "and commits with an empty or emoji right word are left out "
            "rather than counted as misses. The comparison counts only "
            "English commits with a non-empty predicted strip (their count is "
            "printed above), so commits with an empty predicted strip are "
            "left out of the comparison. HeliBoard's top 3 is the first 3 "
            "words of the logged predicted list: with nothing typed, "
            "SuggestedWords.wordCountToShow keeps the whole prediction list "
            "(there is no typed-word slot to subtract) and SuggestionStripView "
            "lays out three strip entries, so predicted[:3] are the first "
            "three words. When the first prediction is too wide, "
            "SuggestionStripLayoutHelper shows only that word, so "
            "predicted[:3] can include words that were not shown; the log "
            "can't tell. Model adds means the right word is in the model's "
            "top 3 but not HeliBoard's; model loses is the reverse. The "
            "predicted column is HeliBoard's own list only in builds with "
            "HeliBoard #118; commits logged by a build with only #116 and the "
            "model on are not a clean HeliBoard-vs-model baseline because "
            "Suggest merges model words into predicted first."
        )
    else:
        lines.append(
            "- Next-word hits count English commits whose right word (after "
            "undos) contains a letter, with no taps and the 20 logged context "
            "characters, matching the right word against the model's top 3 "
            "ignoring case. Commits with an empty or emoji right word are left "
            "out rather than counted as misses."
        )
    if tally.agreement is not None:
        lines.append(
            "- The agreement table counts only HeliBoard-scored words. Veto "
            "keeps a HeliBoard autocorrection only when the model's top word "
            "equals it (ignoring case), and otherwise keeps the typed word; "
            "veto + typed close also keeps the typed word when its "
            "probability is at least 1/2.5 of the top word's (using its beam "
            "score when it is in the top 3, otherwise scoring the best of its "
            "lowercase and as-typed forms and the search's tokenisations, "
            "with the exact-tap bonus when it is the tapped word). Commits "
            "without an autocorrection are unchanged. Vetoed autocorrections "
            "right/wrong say whether the HeliBoard correction matched the "
            "right word."
        )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("database", type=Path, help="exported HeliBoard typing log SQLite file")
    parser.add_argument("--model", required=True, type=Path, help="Q6_K GGUF model file")
    parser.add_argument(
        "--heliboard-before",
        type=parse_time,
        default=None,
        metavar="TIME",
        help=(
            "only count HeliBoard's space from commits before this time "
            "(ISO 8601 date/time, or epoch milliseconds; default: all commits)"
        ),
    )
    parser.add_argument(
        "--examples",
        type=Path,
        default=None,
        metavar="FILE",
        help="write per-word examples there (keep it in ~/keyboard-model-private/)",
    )
    parser.add_argument(
        "--dictionary",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "HeliBoard main binary dictionary (for example main_en-US.dict) to "
            "mark known typed words and add the gated-model table"
        ),
    )
    parser.add_argument(
        "--agreement",
        action="store_true",
        help=(
            "compare HeliBoard's space with vetoed versions that defer to the "
            "model on HeliBoard-scored words"
        ),
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="llama.cpp CPU threads (default: llama_backend's default)",
    )
    parser.add_argument(
        "--exact-tap-bonus",
        type=float,
        default=0.0,
        metavar="LOGPROB",
        help="log-probability bonus for a finished word equal to the taps' nearest letters",
    )
    parser.add_argument(
        "--tap-temperature",
        type=float,
        default=None,
        metavar="T",
        help="override the tap blend temperature for this run (config default: 1.0)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = run_bench(
        args.database,
        args.model,
        heliboard_before=args.heliboard_before,
        examples_path=args.examples,
        threads=args.threads,
        exact_tap_bonus=args.exact_tap_bonus,
        tap_temperature=args.tap_temperature,
        dictionary_path=args.dictionary,
        agreement=args.agreement,
    )
    print(format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
