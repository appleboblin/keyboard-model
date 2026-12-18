"""Fit the tap simulator's levels to HeliBoard's typing log.

This reads the SQLite database exported by HeliBoard's opt-in typing log and
prints aggregate numbers only, plus a suggested ``[levels.*]`` block in
``configs/taps.toml`` format.  It never prints a word, letter sequence or
context, and it writes no files.  The real log belongs in
``~/keyboard-model-private/``.

    python -m keyboard_model.fit_taps typing_log.db \\
        --heliboard-before 2026-12-16

Log loading and tap matching reuse :mod:`keyboard_model.bench_log`: English
commits whose last letter rows spell the typed word's letters, with each tap
mapped onto ``configs/layouts/qwerty.toml``.  The intended word is the
committed word when it has the same letter count as the taps and no
autocorrection or strip pick changed it, otherwise the corrected or picked
word.  Taps are aligned to the intended letters with an edit alignment that
allows insertion, deletion, substitution and adjacent swap.  Scatter uses
taps aligned to the same letter as the intended one; error rates use the
opportunities defined in ``configs/taps.toml``.

The suggested levels come from a three-component EM mixture over per-word
scatter (Gaussian x/y residuals) and neighbour/drop/double/swap counts
(binomial with those opportunities).  Components are named clean, normal and
sloppy from lowest to highest overall sloppiness.  Fewer than 300 qualifying
words is an error.
"""

from __future__ import annotations

import argparse
import math
import string
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from . import bench_log
from .taps import DEFAULT_LAYOUT, Layout, Tap, load_layout

MIN_WORDS = 300
LEVEL_NAMES = ("clean", "normal", "sloppy")
RATE_KINDS = ("neighbour", "drop", "double", "swap")


@dataclass(frozen=True)
class WordStats:
    """Aggregate measurements for one qualifying word; no text is kept."""

    letters: int
    taps: int
    matched: int
    sum_x2: float
    sum_y2: float
    neighbour: int
    drop: int
    double: int
    swap: int
    swap_opportunities: int


@dataclass(frozen=True)
class LevelFit:
    name: str
    weight: float
    scatter_x: float
    scatter_y: float
    neighbour: float
    drop: float
    double: float
    swap: float


@dataclass(frozen=True)
class FitResult:
    levels: tuple[LevelFit, ...]
    words: int
    taps: int
    letters: int
    matched: int
    scatter_x: float
    scatter_y: float
    neighbour: int
    drop: int
    double: int
    swap: int
    neighbour_opportunities: int
    drop_opportunities: int
    double_opportunities: int
    swap_opportunities: int
    height_width_ratio: float
    skipped: bench_log.SkipCounts
    heliboard_before: int | None


def layout_height_width_ratio(layout: Layout) -> float:
    """The layout's key height-to-width ratio, averaged over its keys."""
    ratios = [key.height / key.width for key in layout.keys]
    return sum(ratios) / len(ratios)


def offset_from_intended_key(
    tap: Tap,
    intended_letter: str,
    layout: Layout,
    height_width_ratio: float | None = None,
) -> tuple[float, float]:
    """Offset of a logged tap from the intended key's centre, in key widths.

    ``bench_log.map_tap`` stores a tap at its registered key's centre plus the
    log's raw offsets.  The x offset is in key widths and the y offset is in
    key heights; converting y to key widths uses the layout's key
    height-to-width ratio.
    """
    registered = layout.by_label[tap.aim.lower()]
    intended = layout.by_label[intended_letter.lower()]
    ratio = (
        layout_height_width_ratio(layout)
        if height_width_ratio is None
        else height_width_ratio
    )
    raw_x = tap.x - registered.x
    raw_y = tap.y - registered.y
    x = registered.x + raw_x * registered.width - intended.x
    y = registered.y + raw_y * registered.width * ratio - intended.y
    return x, y


def _letter_sequence(text: str) -> str:
    """The ASCII letters of a word, lowercased."""
    return "".join(
        character.lower()
        for character in text
        if character in string.ascii_letters
    )


def align_letters(
    intended: str, tapped: str
) -> list[tuple[str, int | None, int | None]]:
    """Minimum-edit alignment of intended letters to tapped registered letters.

    Operations are ``match``/``sub`` (one of each), ``drop`` (intended letter
    with no tap), ``insert`` (extra tap / double) and ``swap`` (adjacent
    transposition of two different intended letters).  Returned tuples are
    ``(operation, intended_index, tap_index)``; a swap's indices point at the
    first of its two letters/taps.
    """
    n = len(intended)
    m = len(tapped)
    costs = [[0] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple[str, int | None, int | None] | None]] = [
        [None] * (m + 1) for _ in range(n + 1)
    ]
    for i in range(1, n + 1):
        costs[i][0] = i
        back[i][0] = ("drop", i - 1, None)
    for j in range(1, m + 1):
        costs[0][j] = j
        back[0][j] = ("insert", None, j - 1)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            same = intended[i - 1] == tapped[j - 1]
            cost = costs[i - 1][j - 1] + (0 if same else 1)
            operation: tuple[str, int | None, int | None] = (
                "match" if same else "sub",
                i - 1,
                j - 1,
            )
            candidate = costs[i - 1][j] + 1
            if candidate < cost:
                cost = candidate
                operation = ("drop", i - 1, None)
            candidate = costs[i][j - 1] + 1
            if candidate < cost:
                cost = candidate
                operation = ("insert", None, j - 1)
            if (
                i >= 2
                and j >= 2
                and intended[i - 2] == tapped[j - 1]
                and intended[i - 1] == tapped[j - 2]
                and intended[i - 2] != intended[i - 1]
            ):
                candidate = costs[i - 2][j - 2] + 1
                if candidate < cost:
                    cost = candidate
                    operation = ("swap", i - 2, j - 2)
            costs[i][j] = cost
            back[i][j] = operation

    operations: list[tuple[str, int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        operation = back[i][j]
        assert operation is not None
        operations.append(operation)
        kind = operation[0]
        if kind in ("match", "sub"):
            i -= 1
            j -= 1
        elif kind == "drop":
            i -= 1
        elif kind == "insert":
            j -= 1
        else:
            i -= 2
            j -= 2
    operations.reverse()
    return operations


def _intended_word(
    case: bench_log.Case, autocorrection: bench_log.LogAutocorrect | None
) -> str | None:
    """The word the taps were meant to spell, or None if it can't be chosen."""
    commit = case.commit
    tapped_count = len(case.taps)
    if autocorrection is not None and _letter_sequence(
        autocorrection.corrected_text
    ):
        return autocorrection.corrected_text
    if case.picked_from_strip and _letter_sequence(commit.committed_text):
        return commit.committed_text
    committed = _letter_sequence(commit.committed_text)
    if committed and len(committed) == tapped_count:
        return commit.committed_text
    return None


def measure_word(
    intended: str,
    taps: Sequence[Tap],
    layout: Layout,
    height_width_ratio: float,
) -> WordStats:
    """Count aligned scatter residuals and typing errors for one word."""
    intended_letters = _letter_sequence(intended)
    tapped_letters = "".join(tap.aim.lower() for tap in taps)
    operations = align_letters(intended_letters, tapped_letters)
    neighbour_labels = {
        letter: frozenset(key.label for key in keys)
        for letter, keys in layout.neighbours.items()
    }

    matched = 0
    sum_x2 = 0.0
    sum_y2 = 0.0
    neighbour = 0
    drop = 0
    double = 0
    swap = 0

    def add_residual(tap: Tap, intended_index: int) -> None:
        nonlocal matched, sum_x2, sum_y2
        x, y = offset_from_intended_key(
            tap,
            intended_letters[intended_index],
            layout,
            height_width_ratio,
        )
        matched += 1
        sum_x2 += x * x
        sum_y2 += y * y

    previous_intended: int | None = None
    for index, (kind, intended_index, tap_index) in enumerate(operations):
        if kind == "match" and intended_index is not None and tap_index is not None:
            add_residual(taps[tap_index], intended_index)
            previous_intended = intended_index
            continue
        if kind == "sub" and intended_index is not None and tap_index is not None:
            intended_letter = intended_letters[intended_index]
            registered = taps[tap_index].aim.lower()
            if registered in neighbour_labels[intended_letter]:
                neighbour += 1
            previous_intended = intended_index
            continue
        if kind == "drop":
            drop += 1
            continue
        if kind == "insert" and tap_index is not None:
            double += 1
            # A doubled tap can also be a neighbour error on its intended
            # letter.  Attribute it to the nearest aligned intended letter.
            attributed = previous_intended
            if attributed is None:
                for later in operations[index + 1 :]:
                    if later[1] is not None:
                        attributed = later[1]
                        break
            if attributed is not None:
                intended_letter = intended_letters[attributed]
                registered = taps[tap_index].aim.lower()
                if registered in neighbour_labels[intended_letter]:
                    neighbour += 1
            continue
        if kind == "swap" and intended_index is not None and tap_index is not None:
            swap += 1
            # In a transposition each tap has the same letter as the intended
            # letter it belongs to, just at the other index.
            if intended_index + 1 < len(intended_letters):
                add_residual(taps[tap_index], intended_index + 1)
            if tap_index + 1 < len(taps):
                add_residual(taps[tap_index + 1], intended_index)

    swap_opportunities = sum(
        1
        for first, second in zip(intended_letters, intended_letters[1:])
        if first != second
    )
    return WordStats(
        letters=len(intended_letters),
        taps=len(taps),
        matched=matched,
        sum_x2=sum_x2,
        sum_y2=sum_y2,
        neighbour=neighbour,
        drop=drop,
        double=double,
        swap=swap,
        swap_opportunities=max(swap_opportunities, swap),
    )


def _opposites(stats: WordStats, kind: str) -> tuple[int, int]:
    """Numerator and opportunities for one error kind."""
    if kind == "neighbour":
        return min(stats.neighbour, stats.taps), stats.taps
    if kind == "drop":
        return min(stats.drop, stats.letters), stats.letters
    if kind == "double":
        opportunities = max(0, stats.letters - stats.drop)
        return min(stats.double, opportunities), opportunities
    return min(stats.swap, stats.swap_opportunities), stats.swap_opportunities


def fit_levels(words: Sequence[WordStats]) -> tuple[LevelFit, ...]:
    """Fit a three-component mixture over word scatter and error counts.

    Returns the levels ordered clean, normal, sloppy.
    """
    total_words = len(words)
    matched = sum(word.matched for word in words)
    total_x2 = sum(word.sum_x2 for word in words)
    total_y2 = sum(word.sum_y2 for word in words)
    global_x = math.sqrt(max(total_x2 / max(matched, 1), 1e-10))
    global_y = math.sqrt(max(total_y2 / max(matched, 1), 1e-10))

    global_rates = []
    for kind in RATE_KINDS:
        count = sum(_opposites(word, kind)[0] for word in words)
        opportunities = sum(_opposites(word, kind)[1] for word in words)
        global_rates.append(count / max(opportunities, 1))

    # Break symmetry with components spread from clean to sloppy around the
    # observed overall values; EM then assigns words to the three levels.
    sigmas_x = [global_x * factor for factor in (0.5, 1.0, 1.8)]
    sigmas_y = [global_y * factor for factor in (0.5, 1.0, 1.8)]
    rate_factors = (0.25, 1.0, 2.5)
    rates = [
        [max(global_rates[index] * factor, 1e-4) for index in range(4)]
        for factor in rate_factors
    ]
    weights = [1.0 / 3.0] * 3

    # Precompute per-word numerators/opportunities for the four rates.
    observations = [
        [
            (
                _opposites(word, kind)[0],
                _opposites(word, kind)[1],
            )
            for kind in RATE_KINDS
        ]
        for word in words
    ]

    for _ in range(300):
        responsibilities: list[list[float]] = []
        for word, obs in zip(words, observations):
            log_likelihoods = []
            for component in range(3):
                sx = sigmas_x[component]
                sy = sigmas_y[component]
                log_likelihood = math.log(max(weights[component], 1e-300))
                if word.matched:
                    log_likelihood += -word.matched * math.log(sx)
                    log_likelihood += -word.sum_x2 / (2.0 * sx * sx)
                    log_likelihood += -word.matched * math.log(sy)
                    log_likelihood += -word.sum_y2 / (2.0 * sy * sy)
                for rate_index, (count, opportunities) in enumerate(obs):
                    if not opportunities:
                        continue
                    rate = min(
                        max(rates[component][rate_index], 1e-12),
                        1.0 - 1e-12,
                    )
                    log_likelihood += count * math.log(rate)
                    log_likelihood += (opportunities - count) * math.log(1.0 - rate)
                log_likelihoods.append(log_likelihood)
            highest = max(log_likelihoods)
            unnormalized = [math.exp(value - highest) for value in log_likelihoods]
            total = sum(unnormalized)
            responsibilities.append([value / total for value in unnormalized])

        weight_sums = [
            sum(responsibility[component] for responsibility in responsibilities)
            for component in range(3)
        ]
        new_weights = [
            (value + 1e-6) / (total_words + 3e-6) for value in weight_sums
        ]

        new_sigmas_x = list(sigmas_x)
        new_sigmas_y = list(sigmas_y)
        new_rates = [list(component_rates) for component_rates in rates]
        for component in range(3):
            weighted_matched = sum(
                responsibilities[word_index][component] * word.matched
                for word_index, word in enumerate(words)
            )
            if weighted_matched > 1e-9:
                weighted_x2 = sum(
                    responsibilities[word_index][component] * word.sum_x2
                    for word_index, word in enumerate(words)
                )
                weighted_y2 = sum(
                    responsibilities[word_index][component] * word.sum_y2
                    for word_index, word in enumerate(words)
                )
                new_sigmas_x[component] = math.sqrt(
                    max(weighted_x2 / weighted_matched, 1e-10)
                )
                new_sigmas_y[component] = math.sqrt(
                    max(weighted_y2 / weighted_matched, 1e-10)
                )
            for rate_index in range(4):
                weighted_count = sum(
                    responsibilities[word_index][component] * obs[rate_index][0]
                    for word_index, obs in enumerate(observations)
                )
                weighted_opportunities = sum(
                    responsibilities[word_index][component] * obs[rate_index][1]
                    for word_index, obs in enumerate(observations)
                )
                new_rates[component][rate_index] = (
                    weighted_count + 1e-3
                ) / (weighted_opportunities + 2e-3)

        change = max(
            [abs(new_weights[c] - weights[c]) for c in range(3)]
            + [abs(new_sigmas_x[c] - sigmas_x[c]) for c in range(3)]
            + [abs(new_sigmas_y[c] - sigmas_y[c]) for c in range(3)]
            + [
                abs(new_rates[c][r] - rates[c][r])
                for c in range(3)
                for r in range(4)
            ]
        )
        weights = new_weights
        sigmas_x = new_sigmas_x
        sigmas_y = new_sigmas_y
        rates = new_rates
        if change < 1e-9:
            break

    order = sorted(
        range(3),
        key=lambda component: (
            sigmas_x[component]
            + sigmas_y[component]
            + sum(rates[component])
        ),
    )
    return tuple(
        LevelFit(
            name=LEVEL_NAMES[rank],
            weight=weights[component],
            scatter_x=sigmas_x[component],
            scatter_y=sigmas_y[component],
            neighbour=rates[component][0],
            drop=rates[component][1],
            double=rates[component][2],
            swap=rates[component][3],
        )
        for rank, component in enumerate(order)
    )


def run_fit(
    db_path: str | Path,
    heliboard_before: int | str | None = None,
    layout: Layout | None = None,
) -> FitResult:
    """Load a typing log, measure its taps and fit the sloppiness levels."""
    layout = layout or load_layout(DEFAULT_LAYOUT)
    if isinstance(heliboard_before, str):
        heliboard_before = bench_log.parse_time(heliboard_before)
    data = bench_log.load_log(db_path)
    cases, skipped = bench_log.build_cases(data, layout)
    autocorrections = bench_log.commit_autocorrections(
        data.commits, data.autocorrections
    )
    if heliboard_before is not None:
        cases = [
            case for case in cases if case.commit.time_ms < heliboard_before
        ]

    ratio = layout_height_width_ratio(layout)
    measured: list[WordStats] = []
    for case in cases:
        intended = _intended_word(case, autocorrections.get(case.commit.id))
        if intended is None:
            continue
        if not _letter_sequence(intended):
            continue
        measured.append(measure_word(intended, case.taps, layout, ratio))

    if len(measured) < MIN_WORDS:
        raise ValueError(
            f"only {len(measured)} words qualify; need at least {MIN_WORDS}"
        )

    levels = fit_levels(measured)
    total_matched = sum(word.matched for word in measured)
    total_x2 = sum(word.sum_x2 for word in measured)
    total_y2 = sum(word.sum_y2 for word in measured)
    return FitResult(
        levels=levels,
        words=len(measured),
        taps=sum(word.taps for word in measured),
        letters=sum(word.letters for word in measured),
        matched=total_matched,
        scatter_x=math.sqrt(total_x2 / max(total_matched, 1)),
        scatter_y=math.sqrt(total_y2 / max(total_matched, 1)),
        neighbour=sum(_opposites(word, "neighbour")[0] for word in measured),
        drop=sum(_opposites(word, "drop")[0] for word in measured),
        double=sum(_opposites(word, "double")[0] for word in measured),
        swap=sum(_opposites(word, "swap")[0] for word in measured),
        neighbour_opportunities=sum(word.taps for word in measured),
        drop_opportunities=sum(word.letters for word in measured),
        double_opportunities=sum(
            _opposites(word, "double")[1] for word in measured
        ),
        swap_opportunities=sum(
            word.swap_opportunities for word in measured
        ),
        height_width_ratio=ratio,
        skipped=skipped,
        heliboard_before=heliboard_before,
    )


def _weights_in_millionths(levels: Sequence[LevelFit]) -> list[int]:
    """Whole millionths summing exactly to 1,000,000 for the printed block."""
    units = [round(level.weight * 1_000_000) for level in levels]
    difference = 1_000_000 - sum(units)
    if difference:
        largest = max(range(len(units)), key=lambda index: units[index])
        units[largest] = max(0, units[largest] + difference)
    return units


def format_report(result: FitResult) -> str:
    """Format aggregate numbers and the suggested levels; no log text."""
    lines = [
        f"Words used: {result.words}",
        f"Taps used: {result.taps}",
        f"Letters aligned: {result.letters}",
        (
            "Layout y conversion: key height-to-width ratio = "
            f"{result.height_width_ratio:.6f} key widths per key height"
        ),
        f"Scatter taps aligned to the same letter: {result.matched}",
        f"Measured scatter_x: {result.scatter_x:.6f} key widths",
        f"Measured scatter_y: {result.scatter_y:.6f} key widths",
        (
            f"Neighbour: {result.neighbour}/{result.neighbour_opportunities} "
            f"= {result.neighbour / max(result.neighbour_opportunities, 1):.6f}"
        ),
        (
            f"Drop: {result.drop}/{result.drop_opportunities} "
            f"= {result.drop / max(result.drop_opportunities, 1):.6f}"
        ),
        (
            f"Double: {result.double}/{result.double_opportunities} "
            f"= {result.double / max(result.double_opportunities, 1):.6f}"
        ),
        (
            f"Swap: {result.swap}/{result.swap_opportunities} "
            f"= {result.swap / max(result.swap_opportunities, 1):.6f}"
        ),
        "",
        "# Suggested [levels.*] block fitted to this typing log.",
        (
            "# Method: three-component EM mixture over per-word Gaussian "
            "scatter of"
        ),
        (
            "# taps aligned to the same letter and binomial neighbour, drop, "
            "double"
        ),
        (
            "# and swap counts with the opportunities defined in taps.toml; "
            "components"
        ),
        "# are ordered clean, normal, sloppy from least to most sloppy.",
    ]
    units = _weights_in_millionths(result.levels)
    for level, unit in zip(result.levels, units):
        lines.extend(
            [
                f"[levels.{level.name}]",
                f"weight = {unit / 1_000_000:.6f}",
                f"scatter_x = {level.scatter_x:.6f}",
                f"scatter_y = {level.scatter_y:.6f}",
                f"neighbour = {min(max(level.neighbour, 0.0), 1.0):.6f}",
                f"drop = {min(max(level.drop, 0.0), 1.0):.6f}",
                f"double = {min(max(level.double, 0.0), 1.0):.6f}",
                f"swap = {min(max(level.swap, 0.0), 1.0):.6f}",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "database",
        type=Path,
        help="exported HeliBoard typing log SQLite file",
    )
    parser.add_argument(
        "--heliboard-before",
        type=bench_log.parse_time,
        default=None,
        metavar="TIME",
        help=(
            "only use commits before this time (ISO 8601 date/time, or epoch "
            "milliseconds; default: all commits)"
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = run_fit(args.database, heliboard_before=args.heliboard_before)
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    sys.stdout.write(format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
