"""Simulate typing on a phone QWERTY keyboard: taps, typos and key blends.

Clean text is split into runs of ASCII letters, one run per target word.  Each
letter becomes a tap position around its key centre, with Gaussian scatter in
key widths.  A sloppiness level, chosen per word from a weighted mix, sets the
scatter and the rates for four typing errors: a tap aimed at a neighbouring
key, a dropped letter, a doubled letter, and two neighbouring letters swapped.
Digits, punctuation and spaces pass through unchanged and are not simulated.

The blend function reads a tap back as a weighted mix of the nearest keys.
The tokenizer has every letter as its own piece (bare and word-initial), so
those weights map straight onto letter pieces.

    python -m keyboard_model.taps sample
    python -m keyboard_model.taps benchmark --words 200000
"""

from __future__ import annotations

import argparse
import math
import os
import random
import re
import string
import time
import tomllib
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

LETTERS = string.ascii_lowercase
# An apostrophe between letters belongs to the word, so "I'm" is one target.
# The taps still cover only the letters; the apostrophe is the one key the
# simulator deliberately drops.
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
DEFAULT_LAYOUT = (
    Path(__file__).resolve().parents[1] / "configs" / "layouts" / "qwerty.toml"
)
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "taps.toml"

SAMPLE_WORDS = (
    "The",
    "quick",
    "brown",
    "fox",
    "jumps",
    "over",
    "lazy",
    "dog",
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
    "English",
    "phone",
)


@dataclass(frozen=True)
class Key:
    """One letter key, with its centre and size in key-width units."""

    label: str
    x: float
    y: float
    width: float = 1.0
    height: float = 1.0

    @property
    def left(self) -> float:
        return self.x - self.width / 2

    @property
    def right(self) -> float:
        return self.x + self.width / 2

    @property
    def top(self) -> float:
        return self.y - self.height / 2

    @property
    def bottom(self) -> float:
        return self.y + self.height / 2


def _touching(first: Key, second: Key, tolerance: float = 1e-9) -> bool:
    """Whether two key rectangles touch or overlap."""
    gap_x = max(first.left - second.right, second.left - first.right, 0.0)
    gap_y = max(first.top - second.bottom, second.top - first.bottom, 0.0)
    return gap_x <= tolerance and gap_y <= tolerance


@dataclass(frozen=True)
class Layout:
    """Letter keys in key-width units, loaded from one data file."""

    name: str
    keys: tuple[Key, ...]

    def __post_init__(self) -> None:
        if not self.keys:
            raise ValueError("layout has no keys")
        labels = [key.label for key in self.keys]
        if len(set(labels)) != len(labels):
            raise ValueError("layout has duplicate key labels")

    @cached_property
    def by_label(self) -> dict[str, Key]:
        return {key.label: key for key in self.keys}

    @cached_property
    def neighbours(self) -> dict[str, tuple[Key, ...]]:
        return {
            key.label: tuple(
                other
                for other in self.keys
                if other.label != key.label and _touching(key, other)
            )
            for key in self.keys
        }


@dataclass(frozen=True)
class Level:
    """Scatter widths and error rates for one sloppiness level."""

    name: str
    weight: float
    scatter_x: float
    scatter_y: float
    neighbour: float
    drop: float
    double: float
    swap: float


@dataclass(frozen=True)
class TapConfig:
    """The sloppiness levels, the level mix, and the blend settings."""

    seed: int
    blend_k: int
    blend_temperature: float
    levels: tuple[Level, ...]

    def level(self, name: str) -> Level:
        for level in self.levels:
            if level.name == name:
                return level
        known = ", ".join(level.name for level in self.levels)
        raise KeyError(f"unknown sloppiness level {name!r}; known: {known}")

    def blend(self, x: float, y: float, layout: Layout) -> tuple[BlendEntry, ...]:
        """Read a tap with the configured k and temperature."""
        return blend(x, y, layout, k=self.blend_k, temperature=self.blend_temperature)


@dataclass(frozen=True)
class BlendEntry:
    """One key's share of a tap."""

    letter: str
    weight: float


@dataclass(frozen=True)
class Tap:
    """A tap position, and the key it was aimed at before scatter."""

    x: float
    y: float
    aim: str


@dataclass(frozen=True)
class TypingError:
    """A typing error applied to a word, for evaluation only."""

    kind: str
    at: int
    detail: str

    def __str__(self) -> str:
        return f"{self.kind} {self.detail} at {self.at}"


@dataclass(frozen=True)
class WordTaps:
    """The original word, its taps, the level used and the errors applied.

    ``letter_offsets`` has one entry per letter plus the end, so the taps a
    typed prefix covers can be sliced without re-simulating the word.
    """

    target: str
    level: str
    taps: tuple[Tap, ...]
    errors: tuple[TypingError, ...]
    letter_offsets: tuple[int, ...] = ()

    def reading(self, layout: Layout) -> str:
        """The nearest key to each tap, in order."""
        return "".join(nearest_key(tap.x, tap.y, layout).label for tap in self.taps)


@dataclass(frozen=True)
class Passthrough:
    """Text that is copied exactly, without taps."""

    text: str


@dataclass(frozen=True)
class SimulatedText:
    """A typed text as word and pass-through segments, in order."""

    segments: tuple[WordTaps | Passthrough, ...]

    def original_text(self) -> str:
        return "".join(
            segment.text if isinstance(segment, Passthrough) else segment.target
            for segment in self.segments
        )

    @property
    def words(self) -> tuple[WordTaps, ...]:
        return tuple(
            segment for segment in self.segments if isinstance(segment, WordTaps)
        )


def _number(
    item: dict[str, object], key: str, where: str, default: float | None = None
) -> float:
    if key in item:
        return float(item[key])  # type: ignore[arg-type]
    if default is None:
        raise ValueError(f"{where}: missing {key!r}")
    return default


def load_layout(path: str | Path) -> Layout:
    """Read a layout data file and check it has exactly the 26 letter keys."""
    path = Path(path)
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    keys = []
    for index, item in enumerate(raw.get("keys", [])):
        where = f"{path}: key {index}"
        label = str(item.get("label", ""))
        key = Key(
            label=label,
            x=_number(item, "x", where),
            y=_number(item, "y", where),
            width=_number(item, "width", where, 1.0),
            height=_number(item, "height", where, 1.0),
        )
        if len(key.label) != 1 or not key.label.isascii() or not key.label.isalpha():
            raise ValueError(f"{where}: label must be one ASCII letter")
        if key.label != key.label.lower():
            raise ValueError(f"{where}: label must be lowercase")
        if key.width <= 0 or key.height <= 0:
            raise ValueError(f"{where}: width and height must be positive")
        if not all(
            math.isfinite(value) for value in (key.x, key.y, key.width, key.height)
        ):
            raise ValueError(f"{where}: coordinates and sizes must be finite")
        keys.append(key)

    labels = {key.label for key in keys}
    if labels != set(LETTERS):
        missing = "".join(sorted(set(LETTERS) - labels))
        extra = "".join(sorted(labels - set(LETTERS)))
        raise ValueError(
            f"{path}: layout must have exactly a-z "
            f"(missing {missing!r}, extra {extra!r})"
        )

    layout = Layout(name=str(raw.get("name", path.stem)), keys=tuple(keys))
    for key in layout.keys:
        if not layout.neighbours[key.label]:
            raise ValueError(f"{path}: key {key.label!r} has no neighbours")
    return layout


def load_tap_config(path: str | Path) -> TapConfig:
    """Read the sloppiness levels, level mix and blend settings."""
    path = Path(path)
    raw = tomllib.loads(path.read_text(encoding="utf-8"))

    blend = raw.get("blend", {})
    blend_k = int(blend.get("k", 4))
    blend_temperature = float(blend.get("temperature", 1.0))
    if blend_k < 1:
        raise ValueError(f"{path}: blend.k must be at least 1")
    if blend_temperature <= 0:
        raise ValueError(f"{path}: blend.temperature must be positive")

    levels = []
    for name, item in raw.get("levels", {}).items():
        where = f"{path}: level {name!r}"
        level = Level(
            name=name,
            weight=_number(item, "weight", where),
            scatter_x=_number(item, "scatter_x", where),
            scatter_y=_number(item, "scatter_y", where),
            neighbour=_number(item, "neighbour", where),
            drop=_number(item, "drop", where),
            double=_number(item, "double", where),
            swap=_number(item, "swap", where),
        )
        if level.weight < 0:
            raise ValueError(f"{where}: weight must not be negative")
        if level.scatter_x <= 0 or level.scatter_y <= 0:
            raise ValueError(f"{where}: scatter widths must be positive")
        for rate_name in ("neighbour", "drop", "double", "swap"):
            rate = getattr(level, rate_name)
            if not 0.0 <= rate <= 1.0:
                raise ValueError(f"{where}: {rate_name} must be between 0 and 1")
        levels.append(level)

    if not levels:
        raise ValueError(f"{path}: no [levels.<name>] sections")
    total_weight = sum(level.weight for level in levels)
    if not math.isclose(total_weight, 1.0, abs_tol=1e-9):
        raise ValueError(f"{path}: level weights must sum to 1, not {total_weight:g}")

    return TapConfig(
        seed=int(raw.get("seed", 0)),
        blend_k=blend_k,
        blend_temperature=blend_temperature,
        levels=tuple(levels),
    )


def nearest_key(x: float, y: float, layout: Layout) -> Key:
    """The key whose centre is closest to a tap; ties break by label."""
    return min(
        layout.keys,
        key=lambda key: ((key.x - x) ** 2 + (key.y - y) ** 2, key.label),
    )


def blend(
    x: float,
    y: float,
    layout: Layout,
    k: int = 4,
    temperature: float = 1.0,
) -> tuple[BlendEntry, ...]:
    """Read a tap as the nearest k keys, weighted by distance.

    Weights come from a softmax over ``-distance^2 / temperature``, with
    distances in key widths.  They sum to 1, and the nearest key comes first
    with the highest weight.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    ranked = sorted(
        ((key.x - x) ** 2 + (key.y - y) ** 2, key.label) for key in layout.keys
    )[:k]
    # Subtract the nearest squared distance before exponentiating so a tiny
    # temperature cannot underflow every weight.  The shift cancels in the
    # softmax, so the weights are unchanged.
    nearest_distance = ranked[0][0]
    weights = [
        math.exp(-(distance - nearest_distance) / temperature)
        for distance, _ in ranked
    ]
    total = sum(weights)
    return tuple(
        BlendEntry(letter=letter, weight=weight / total)
        for (_, letter), weight in zip(ranked, weights)
    )


def blend_pieces(
    entries: Sequence[BlendEntry], word_initial: bool = False
) -> tuple[tuple[str, float], ...]:
    """Name each blended letter as its tokenizer piece.

    The tokenizer has a bare piece for every letter and a ``▁`` word-initial
    piece, so a blend maps onto those pieces without splitting anything.
    """
    prefix = "▁" if word_initial else ""
    return tuple((prefix + entry.letter, entry.weight) for entry in entries)


def choose_level(levels: Sequence[Level], rng: random.Random) -> Level:
    """Pick a level by weight; the rng fixes the choice."""
    roll = rng.random()
    cumulative = 0.0
    for level in levels:
        cumulative += level.weight
        if roll < cumulative:
            return level
    return levels[-1]


def simulate_word(
    word: str,
    layout: Layout,
    level: Level,
    rng: random.Random,
) -> WordTaps:
    """Turn one word into taps, applying the level's errors.

    A word may contain apostrophes between letters (``I'm``, ``don't``).  They
    are part of the target but are not tapped, which is the dropped-apostrophe
    typo the keyboard has to correct.
    """
    if not word or not word.isascii() or not all(
        char.isalpha() or char == "'" for char in word
    ):
        raise ValueError("a word must be ASCII letters, with apostrophes between")
    if word.startswith("'") or word.endswith("'") or "''" in word:
        raise ValueError("apostrophes must sit between letters")
    if not any(char.isalpha() for char in word):
        raise ValueError("a word must contain a letter")

    target = word
    letters = [char for char in word.lower() if char.isalpha()]
    errors: list[TypingError] = []

    if level.swap > 0:
        for index in range(len(letters) - 1):
            if rng.random() < level.swap and letters[index] != letters[index + 1]:
                first, second = letters[index], letters[index + 1]
                letters[index], letters[index + 1] = second, first
                errors.append(TypingError("swap", index, f"{first}/{second}"))

    taps: list[Tap] = []
    letter_offsets = [0]
    for index, letter in enumerate(letters):
        if level.drop > 0 and rng.random() < level.drop:
            errors.append(TypingError("drop", index, letter))
            letter_offsets.append(len(taps))
            continue

        doubled = level.double > 0 and rng.random() < level.double
        if doubled:
            errors.append(TypingError("double", index, letter))

        for _ in range(2 if doubled else 1):
            aim = letter
            if level.neighbour > 0 and rng.random() < level.neighbour:
                aim = rng.choice(layout.neighbours[letter]).label
                errors.append(TypingError("neighbour", index, f"{letter}->{aim}"))
            key = layout.by_label[aim]
            taps.append(
                Tap(
                    x=key.x + rng.gauss(0.0, level.scatter_x),
                    y=key.y + rng.gauss(0.0, level.scatter_y),
                    aim=aim,
                )
            )
        letter_offsets.append(len(taps))

    return WordTaps(
        target=target,
        level=level.name,
        taps=tuple(taps),
        errors=tuple(errors),
        letter_offsets=tuple(letter_offsets),
    )


def simulate_text(
    text: str,
    layout: Layout,
    config: TapConfig,
    seed: int | None = None,
    level: str | None = None,
) -> SimulatedText:
    """Turn text into word taps, passing non-letters through unchanged.

    The same seed and text always give the same taps.  Passing ``level`` forces
    one level instead of the configured weighted mix.
    """
    rng = random.Random(config.seed if seed is None else seed)
    forced = config.level(level) if level is not None else None
    segments: list[WordTaps | Passthrough] = []
    position = 0
    for match in WORD_RE.finditer(text):
        if match.start() > position:
            segments.append(Passthrough(text[position : match.start()]))
        word_level = forced or choose_level(config.levels, rng)
        segments.append(simulate_word(match.group(), layout, word_level, rng))
        position = match.end()
    if position < len(text):
        segments.append(Passthrough(text[position:]))
    return SimulatedText(tuple(segments))


def _simulate_chunk(chunk: tuple[str, Layout, TapConfig, int]) -> int:
    text, layout, config, seed = chunk
    simulate_text(text, layout, config, seed=seed)
    return len(text)


def benchmark(
    layout: Layout,
    config: TapConfig,
    words: int,
    jobs: int = 0,
    seed: int | None = None,
) -> float:
    """Simulate ``words`` words and return the words-per-second rate.

    ``jobs`` worker processes run in parallel; 0 uses every core.
    """
    if words <= 0:
        raise ValueError("words must be positive")
    seed = config.seed if seed is None else seed
    jobs = jobs if jobs > 0 else (os.cpu_count() or 1)

    word_list = [SAMPLE_WORDS[index % len(SAMPLE_WORDS)] for index in range(words)]
    chunk_size = max(1, math.ceil(words / max(1, jobs * 4)))
    texts = [
        " ".join(word_list[index : index + chunk_size])
        for index in range(0, words, chunk_size)
    ]
    chunks = [(text, layout, config, seed + index) for index, text in enumerate(texts)]

    started = time.perf_counter()
    if jobs == 1 or len(chunks) == 1:
        for chunk in chunks:
            _simulate_chunk(chunk)
    else:
        with ProcessPoolExecutor(max_workers=min(jobs, len(chunks))) as pool:
            list(pool.map(_simulate_chunk, chunks))
    elapsed = time.perf_counter() - started
    return words / elapsed


def _print_samples(layout: Layout, config: TapConfig, count: int, seed: int) -> None:
    rng = random.Random(seed)
    for level in config.levels:
        print(
            f"{level.name}: {count} words, seed {seed} "
            f"(scatter {level.scatter_x:g}/{level.scatter_y:g}, "
            f"rates {level.neighbour:g}/{level.drop:g}/"
            f"{level.double:g}/{level.swap:g})"
        )
        print(f"  {'target':<14} {'reading':<14} errors")
        for index in range(count):
            word = SAMPLE_WORDS[index % len(SAMPLE_WORDS)]
            result = simulate_word(word, layout, level, rng)
            errors = ", ".join(str(error) for error in result.errors) or "-"
            print(f"  {result.target:<14} {result.reading(layout):<14} {errors}")
        print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT)
    common.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    common.add_argument("--seed", type=int, default=None)

    sample = subparsers.add_parser(
        "sample", parents=[common], help="print sample words at each level"
    )
    sample.add_argument("--count", type=int, default=20, help="words per level")

    measure = subparsers.add_parser(
        "benchmark", parents=[common], help="measure simulator throughput"
    )
    measure.add_argument("--words", type=int, default=200_000)
    measure.add_argument(
        "--jobs", type=int, default=0, help="worker processes; 0 uses every core"
    )

    args = parser.parse_args(argv)
    layout = load_layout(args.layout)
    config = load_tap_config(args.config)
    seed = config.seed if args.seed is None else args.seed

    if args.command == "sample":
        _print_samples(layout, config, args.count, seed)
        return 0

    rate = benchmark(layout, config, args.words, jobs=args.jobs, seed=seed)
    print(
        f"{args.words:,} words in {args.words / rate:.2f}s: "
        f"{rate:,.0f} words/s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
