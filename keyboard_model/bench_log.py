"""Compare HeliBoard's suggestions with the English model on a typing log.

The input is the SQLite database exported by HeliBoard's opt-in typing log.
The log interface lives in `helium314.keyboard.latin.typinglog` (`TypingLog.kt`
and `SqliteTypingLog.kt`); its commits, letters, autocorrections and undos are
linked only by time.  A commit's taps are the letter rows since the previous
commit, and a commit's right word is its committed word unless an undo
restored the word that was typed.

This script reads the log only and prints counts and percentages.  Nothing
from the log is printed or quoted: the real log and any `--examples FILE`
belong in ~/keyboard-model-private/.

    python -m keyboard_model.bench_log typing_log.db \\
        --model runs/full-6h/gguf/model-q6_k.gguf \\
        --heliboard-before 2026-12-16

HeliBoard's offered[1] counts only use commits before `--heliboard-before`
(an ISO 8601 date/time, or epoch milliseconds), because builds from
2026-12-16 put model words in the strip too.  The model is scored on every
record, through the GGUF's own vocabulary and `llama_backend`; its prompt uses
the logged 20 characters of context and the taps mapped onto
`configs/layouts/qwerty.toml`, the same way the app's EnglishTapMapper and
QwertyTapBlend do.  Word matches ignore case, as in evaluate.py and because
taps carry none.
"""

from __future__ import annotations

import argparse
import bisect
import json
import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from .data import blend_tap_tokens
from .evaluate import make_prompt
from .llama_backend import (
    LETTERS_INFO_NAME,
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
GROUP_RIGHT = "typed word already right"
GROUP_DIFFERS = "typed word differs"


@dataclass(frozen=True)
class LogLetter:
    id: int
    time_ms: int
    letter: str
    x_offset: float
    y_offset: float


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


@dataclass(frozen=True)
class LogUndo:
    id: int
    time_ms: int
    corrected_text: str
    restored_text: str


@dataclass(frozen=True)
class LogData:
    commits: tuple[LogCommit, ...]
    letters: tuple[LogLetter, ...]
    undos: tuple[LogUndo, ...]


@dataclass(frozen=True)
class SkipCounts:
    non_english_commits: int = 0
    english_no_taps: int = 0
    trailing_letter_rows: int = 0


@dataclass(frozen=True)
class Case:
    """One English commit with taps, ready to score."""

    commit: LogCommit
    right: str
    taps: tuple[Tap, ...]
    offered_second: str | None


def is_english(language: str) -> bool:
    """Whether HeliBoard's language tag is an English locale (en, en-US, ...)."""
    return language.lower().replace("_", "-").split("-")[0] == "en"


def load_log(path: str | Path) -> LogData:
    """Read the exported SQLite typing log without modifying the file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no typing log database at {path}")
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        commits = []
        for row in connection.execute(
            "SELECT id, time_ms, language, typed_text, committed_text, "
            "context_before, offered, used_index FROM commits "
            "ORDER BY time_ms, id"
        ):
            commit_id, time_ms, language, typed, committed, context, raw, used = row
            try:
                offered = json.loads(raw)
            except (TypeError, ValueError) as error:
                raise ValueError(f"commit {commit_id} has unreadable offered JSON") from error
            if not isinstance(offered, list) or not all(
                isinstance(word, str) for word in offered
            ):
                raise ValueError(f"commit {commit_id} offered is not a list of words")
            commits.append(
                LogCommit(
                    id=int(commit_id),
                    time_ms=int(time_ms),
                    language=str(language),
                    typed_text=str(typed),
                    committed_text=str(committed),
                    context_before=str(context),
                    offered=tuple(offered),
                    used_index=int(used),
                )
            )
        letters = tuple(
            LogLetter(
                id=int(row[0]),
                time_ms=int(row[1]),
                letter=str(row[2]),
                x_offset=float(row[3]),
                y_offset=float(row[4]),
            )
            for row in connection.execute(
                "SELECT id, time_ms, letter, x_offset, y_offset FROM letters "
                "ORDER BY time_ms, id"
            )
        )
        undos = tuple(
            LogUndo(
                id=int(row[0]),
                time_ms=int(row[1]),
                corrected_text=str(row[2]),
                restored_text=str(row[3]),
            )
            for row in connection.execute(
                "SELECT id, time_ms, corrected_text, restored_text FROM undos "
                "ORDER BY time_ms, id"
            )
        )
    finally:
        connection.close()
    return LogData(tuple(commits), letters, undos)


def assign_letters(
    commits: Sequence[LogCommit], letters: Sequence[LogLetter]
) -> tuple[dict[int, tuple[LogLetter, ...]], int]:
    """Give each commit the letter rows since the previous commit.

    A trailing run of letters with no commit (e.g. a search box left without a
    commit) is returned as its row count and never becomes a commit's taps.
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
        raise ValueError(f"not a layout letter: {letter!r}")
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


def build_cases(
    data: LogData, layout: Layout
) -> tuple[list[Case], SkipCounts]:
    """English commits with taps, with right words and mapped taps."""
    assigned, trailing = assign_letters(data.commits, data.letters)
    rights = right_words(data.commits, data.undos)
    ordered = sorted(data.commits, key=lambda item: (item.time_ms, item.id))
    cases = []
    non_english = 0
    no_taps = 0
    for commit in ordered:
        if not is_english(commit.language):
            non_english += 1
            continue
        taps = map_letters(assigned[commit.id], layout)
        if not taps:
            no_taps += 1
            continue
        offered_second = commit.offered[1] if len(commit.offered) > 1 else None
        cases.append(
            Case(
                commit=commit,
                right=rights[commit.id],
                taps=taps,
                offered_second=offered_second,
            )
        )
    return cases, SkipCounts(
        non_english_commits=non_english,
        english_no_taps=no_taps,
        trailing_letter_rows=trailing,
    )


@dataclass
class GroupTally:
    words: int = 0
    heliboard_words: int = 0
    heliboard_right: int = 0
    model_top1: int = 0
    model_top3: int = 0
    fixes: int = 0
    breaks: int = 0

    def add(self, case: Case, guesses: Sequence[str], heliboard_scored: bool) -> None:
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
        offered = case.offered_second
        heliboard_right = offered is not None and offered.lower() == right
        self.heliboard_right += int(heliboard_right)
        if model_top1 and not heliboard_right:
            self.fixes += 1
        elif not model_top1 and heliboard_right:
            self.breaks += 1


class Tally:
    """Counts split by whether the typed word was already the right word."""

    def __init__(self, heliboard_before: int | None = None) -> None:
        self.heliboard_before = heliboard_before
        self.groups = {
            GROUP_RIGHT: GroupTally(),
            GROUP_DIFFERS: GroupTally(),
        }
        self.total = GroupTally()

    def add(self, case: Case, guesses: Sequence[str]) -> None:
        typed_right = case.commit.typed_text.lower() == case.right.lower()
        group = self.groups[GROUP_RIGHT if typed_right else GROUP_DIFFERS]
        heliboard_scored = (
            self.heliboard_before is None
            or case.commit.time_ms < self.heliboard_before
        )
        group.add(case, guesses, heliboard_scored)
        self.total.add(case, guesses, heliboard_scored)


class ModelScorer:
    """Scores a word's context and taps through a GGUF and llama_backend."""

    def __init__(
        self,
        model_path: str | Path,
        layout: Layout,
        tap_config: TapConfig,
        threads: int | None = None,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"no model at {model_path}")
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

    def guesses(
        self, context_before: str, taps: Sequence[Tap]
    ) -> list[str]:
        # ModelDictionary trims trailing spaces before tokenizing and keeps
        # its last 32 context tokens, then feeds the first 24 taps.
        context_ids = self.runner.tokenize(context_before.rstrip(" "))
        if len(context_ids) > MAX_CONTEXT_TOKENS:
            context_ids = context_ids[-MAX_CONTEXT_TOKENS:]
        tap_ids, tap_weights = blend_tap_tokens(
            taps[:MAX_TAPS], self.layout, self.tap_config, self.tokenizer
        )
        prompt = make_prompt(self.tokenizer, context_ids, tap_ids, tap_weights)
        return self.search.words([prompt], top=3)[0]


@dataclass(frozen=True)
class BenchResult:
    tally: Tally
    skipped: SkipCounts
    heliboard_before: int | None
    elapsed_seconds: float
    searches: int


def _example_line(case: Case, guesses: Sequence[str]) -> dict[str, Any]:
    right = case.right.lower()
    top = tuple(guesses[:3])
    offered = case.offered_second
    return {
        "time_ms": case.commit.time_ms,
        "language": case.commit.language,
        "context": case.commit.context_before,
        "typed": case.commit.typed_text,
        "right": case.right,
        "heliboard_offered_1": offered,
        "heliboard_used_index": case.commit.used_index,
        "model_top3": list(top),
        "heliboard_right": offered is not None and offered.lower() == right,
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
) -> BenchResult:
    layout = layout or load_layout(DEFAULT_LAYOUT)
    tap_config = tap_config or load_tap_config(DEFAULT_CONFIG)
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"no model at {model_path}")
    if not (model_path.parent / LETTERS_INFO_NAME).is_file():
        raise FileNotFoundError(f"no {LETTERS_INFO_NAME} next to {model_path}")
    cases, skipped = build_cases(load_log(db_path), layout)
    tally = Tally(heliboard_before)
    elapsed = 0.0
    examples = None
    if examples_path is not None:
        examples = Path(examples_path).open("w", encoding="utf-8")
    try:
        scorer = (
            ModelScorer(model_path, layout, tap_config, threads=threads)
            if cases
            else None
        )
        try:
            for case in cases:
                started = time.perf_counter()
                guesses = (
                    scorer.guesses(case.commit.context_before, case.taps)
                    if scorer is not None
                    else []
                )
                elapsed += time.perf_counter() - started
                tally.add(case, guesses)
                if examples is not None:
                    examples.write(
                        json.dumps(
                            _example_line(case, guesses),
                            ensure_ascii=False,
                        )
                        + "\n"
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
        searches=len(cases),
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
        f"{skipped.trailing_letter_rows} trailing letter rows with no commit, "
        f"{skipped.non_english_commits} non-English commits",
        "HeliBoard offered[1] counted on "
        f"{tally.total.heliboard_words} of {total_words} words "
        f"({_cutoff_text(result.heliboard_before)}); "
        f"model counted on all {total_words}",
        "",
    ]
    headers = [
        "Group",
        "Words",
        "HeliBoard offered[1] right",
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
                _fraction(group.model_top3, group.words),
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
    lines.append(
        "Fixes/Breaks compare the model's top word with HeliBoard offered[1] "
        "on the HeliBoard-scored words only."
    )
    if result.searches:
        ms_per_word = 1000.0 * result.elapsed_seconds / result.searches
        lines.append(
            f"Model search: {ms_per_word:.2f} ms/word on this PC "
            f"({result.searches} searches, {result.elapsed_seconds:.2f} s total)"
        )
    else:
        lines.append("Model search: 0.00 ms/word (no searches)")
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
            "only count HeliBoard offered[1] from commits before this time "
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
        "--threads",
        type=int,
        default=None,
        help="llama.cpp CPU threads (default: llama_backend's default)",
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
    )
    print(format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
