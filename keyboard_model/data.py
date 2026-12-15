"""Turn a built mix into keyboard training examples, without copying the text.

Option 4 from issue #20: a build stores every document's token ids once, in one
flat stream.  Each word gets a small record: where its context ends in the
stream, how long its target is, how many letters it has and whether it is
held out.  The context is a slice of the stream, and the taps are simulated
when a batch is built (in the prefetch thread), seeded per word and epoch, so
a run is reproducible and gets fresh typos on each pass.  Held-out words use a
seed that depends only on the word, so validation and evaluation do not move
between epochs.

Every word gives one next-word example and, for each prefix of the word's
letters, one typed-word example::

    <bos> context <typed_start> tap tap ... <typed_end> word

The taps are blends of the bare letter pieces, so ``<typed_end>`` may follow
any number of taps.  The model learns completion and correction together, and a
batch mixes both kinds of example at the share set in the training config.

    python -m keyboard_model.data --help
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from .manifest import read_manifest, sha256_file
from .sample import text_hash
from .taps import (
    Layout,
    TapConfig,
    WORD_RE,
    WordTaps,
    choose_level,
    load_layout,
    load_tap_config,
    simulate_word,
)

IGNORE_INDEX = -100
SPLIT_RULE = "text-hash"
# ``text-hash`` is the rule training uses now; ``doc-index`` is the older one,
# kept so a run trained before the change can be scored on its own split.
SPLIT_RULES = (SPLIT_RULE, "doc-index")
# A cache built for another example format would hold contexts and teacher
# rows that no longer line up with the ones training builds.  Bump this when
# ``build_examples`` changes the arrays it stores or what they mean.
EXAMPLES_FORMAT = "stream-v1"
# The typed pools are far too large to keep a cumulative offset per word on a
# full build.  A block index gives the same lookup with one entry per block.
TYPED_BLOCK = 512
# Built examples live next to the data build, so every run on that build and
# the same settings reuses them.  A cache written by another layout of this
# file is refused rather than half-read.
EXAMPLES_CACHE_DIR = "examples"
EXAMPLES_CACHE_FILE = "cache.json"
EXAMPLES_CACHE_SCHEMA = 1
EXAMPLES_ARRAYS = (
    "tokens",
    "doc_offsets",
    "word_starts",
    "target_lengths",
    "typed_counts",
    "is_val",
    "val_next_pool",
    "val_typed_pool",
    "exception_words",
    "exception_offsets",
    "exception_targets",
    "typed_block_ends",
)


@dataclass(frozen=True)
class TokenizerInfo:
    """A SentencePiece tokenizer and the pieces the training format needs."""

    processor: Any
    path: Path
    vocab_size: int
    bos_id: int
    eos_id: int
    unk_id: int
    pad_id: int
    typed_start_id: int
    typed_end_id: int
    letter_token_ids: tuple[int, ...]
    word_initial_ids: frozenset[int]
    model_sha256: str

    def encode(self, text: str) -> list[int]:
        return list(self.processor.encode(text))

    def decode(self, ids: Sequence[int]) -> str:
        return self.processor.decode([int(value) for value in ids])

    def pieces(self, text: str) -> tuple[list[int], list[int], list[int]]:
        """Token ids and the character range each piece covers.

        The offsets come from SentencePiece's own proto, so a word's piece
        range is exact even when a piece carries the space before the word.
        """
        proto = self.processor.encode_as_immutable_proto(text)
        pieces = list(proto.pieces)
        return (
            [piece.id for piece in pieces],
            [piece.begin for piece in pieces],
            [piece.end for piece in pieces],
        )

    def letter_ids(self) -> dict[str, int]:
        return {
            chr(ord("a") + index): token_id
            for index, token_id in enumerate(self.letter_token_ids)
        }


def load_tokenizer(path: str | Path) -> TokenizerInfo:
    """Load the tokenizer and check the pieces the tap input uses."""
    import sentencepiece as spm

    path = Path(path)
    model_path = path / "tokenizer.model" if path.is_dir() else path
    if not model_path.is_file():
        raise FileNotFoundError(f"no tokenizer model at {model_path}")
    processor = spm.SentencePieceProcessor(model_file=str(model_path))

    def required(piece: str) -> int:
        token_id = processor.piece_to_id(piece)
        if token_id == processor.unk_id():
            raise ValueError(f"tokenizer has no single piece for {piece!r}")
        return token_id

    letters = tuple(required(chr(ord("a") + index)) for index in range(26))
    word_initial = frozenset(
        token_id
        for token_id in range(processor.get_piece_size())
        if processor.id_to_piece(token_id).startswith("▁")
    )
    pad_id = processor.pad_id()
    if pad_id < 0:
        pad_id = processor.unk_id()
    return TokenizerInfo(
        processor=processor,
        path=model_path,
        vocab_size=processor.get_piece_size(),
        bos_id=processor.bos_id(),
        eos_id=processor.eos_id(),
        unk_id=processor.unk_id(),
        pad_id=pad_id,
        typed_start_id=required("<typed_start>"),
        typed_end_id=required("<typed_end>"),
        letter_token_ids=letters,
        word_initial_ids=word_initial,
        model_sha256=sha256_file(model_path),
    )


@dataclass(frozen=True)
class TrainingExample:
    """One model input: token ids, labels, and the taps to blend in."""

    input_ids: tuple[int, ...]
    labels: tuple[int, ...]
    tap_ids: tuple[tuple[int, ...], ...]
    tap_weights: tuple[tuple[float, ...], ...]
    tap_positions: tuple[int, ...]

    def __len__(self) -> int:
        return len(self.input_ids)


@dataclass
class Examples:
    """A build as one token stream plus compact per-word records.

    ``tokens`` holds every document's token ids once, one document after the
    next; ``doc_offsets`` says where each document starts, so a context slice
    never runs into the previous document.  A word is a ``word_starts`` entry
    (the token its context stops at) plus ``target_lengths`` (the tokens it
    itself covers).  A word whose target shares a piece with the text around
    it cannot be cut from the stream; its own pieces live in the
    ``exception_*`` arrays.
    """

    tokens: np.ndarray  # uint16, every document's token ids once
    doc_offsets: np.ndarray  # int64, one per document plus the end
    word_starts: np.ndarray  # int32, the token the word's context stops at
    target_lengths: np.ndarray  # uint8, tokens the stream target covers (0 = exception)
    typed_counts: np.ndarray  # uint8, letter prefixes for training words
    is_val: np.ndarray  # bool, one per word
    val_next_pool: np.ndarray
    val_typed_pool: np.ndarray  # int32 [n, 2]: word index and letter prefix
    exception_words: np.ndarray  # int32, sorted
    exception_offsets: np.ndarray  # int64, one per exception plus the end
    exception_targets: np.ndarray  # int32, the exception words' own pieces
    typed_block_ends: np.ndarray  # int64, cumulative typed prefixes per block
    layout: Layout
    tap_config: TapConfig
    seed: int
    max_context_tokens: int
    max_taps: int
    stats: dict[str, Any]

    @property
    def blend_k(self) -> int:
        return self.tap_config.blend_k

    @property
    def word_count(self) -> int:
        return int(self.word_starts.size)

    @property
    def typed_examples(self) -> int:
        """Typed prefixes available for training."""
        return int(self.typed_block_ends[-1]) if self.typed_block_ends.size else 0

    @property
    def training_word_count(self) -> int:
        return int(self.is_val.size - int(self.is_val.sum()))

    @property
    def next_pool(self) -> np.ndarray:
        """Every training word index; training samples without this array.

        Tests and tools that need the whole pool can ask for it; the sampler
        and the teacher cache draw from the words and skip the held-out ones,
        so a full build does not keep a second copy of the indices.
        """
        return np.flatnonzero(~self.is_val).astype(np.int32)

    def _exception_range(self, word: int) -> tuple[int, int] | None:
        # The key must have the array's dtype: a mismatched key makes NumPy
        # convert the whole array on every call, 28 ms on a full build (#30).
        key = np.asarray(word, dtype=self.exception_words.dtype)
        position = int(np.searchsorted(self.exception_words, key))
        if position >= self.exception_words.size:
            return None
        if int(self.exception_words[position]) != word:
            return None
        return (
            int(self.exception_offsets[position]),
            int(self.exception_offsets[position + 1]),
        )

    def context(self, word: int) -> np.ndarray:
        start = int(self.word_starts[word])
        document = int(np.searchsorted(self.doc_offsets, start, side="right") - 1)
        first = max(int(self.doc_offsets[document]), start - self.max_context_tokens)
        return self.tokens[first:start]

    def target(self, word: int) -> np.ndarray:
        start = int(self.word_starts[word])
        length = int(self.target_lengths[word])
        if length:
            return self.tokens[start : start + length]
        exception = self._exception_range(word)
        if exception is None:
            raise ValueError(f"word {word} has no target")
        first, stop = exception
        return self.exception_targets[first:stop]

    def context_ranges(self, words: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Context start and length for many words, without copying the text."""
        words = np.asarray(words, dtype=np.int64)
        starts = self.word_starts[words].astype(np.int64)
        documents = np.searchsorted(self.doc_offsets, starts, side="right") - 1
        first = np.maximum(
            self.doc_offsets[documents], starts - self.max_context_tokens
        )
        return first, starts - first

    def target_ranges(
        self, words: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Stream target starts and lengths, plus which words are exceptions."""
        words = np.asarray(words, dtype=np.int64)
        starts = self.word_starts[words].astype(np.int64)
        lengths = self.target_lengths[words].astype(np.int64)
        positions = np.searchsorted(
            self.exception_words, words.astype(self.exception_words.dtype)
        )
        exceptions = np.zeros(words.size, dtype=bool)
        inside = positions < self.exception_words.size
        exceptions[inside] = self.exception_words[positions[inside]] == words[inside]
        return starts, lengths, exceptions

    def word_text(self, tokenizer: TokenizerInfo, word: int) -> str:
        return tokenizer.decode(self.target(word).tolist())

    def _taps(
        self,
        tokenizer: TokenizerInfo,
        word: int,
        prefix: int,
        epoch: int | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        text = self.word_text(tokenizer, word)
        # A held-out word must not move between epochs: validation and
        # evaluation compare runs on the same taps.  A training word gets a
        # seed per (word, epoch), so every pass has fresh typos.
        fixed = epoch is None or bool(self.is_val[word])
        seed = tap_seed(self.seed, int(word), None if fixed else epoch)
        rng = random.Random(seed)
        simulation = simulate_word(
            text, self.layout, choose_level(self.tap_config.levels, rng), rng
        )
        return self._blend(tokenizer, simulation, prefix)

    def _blend(
        self, tokenizer: TokenizerInfo, simulation: WordTaps, prefix: int
    ) -> tuple[np.ndarray, np.ndarray]:
        if prefix < 0:
            raise ValueError("a typed prefix must not be negative")
        letters = len(simulation.letter_offsets) - 1
        typed = min(int(prefix), letters)
        stop = min(simulation.letter_offsets[typed], self.max_taps)
        return blend_tap_tokens(
            simulation.taps[:stop], self.layout, self.tap_config, tokenizer
        )

    def taps(
        self, tokenizer: TokenizerInfo, word: int, prefix: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """The taps for a word with the seed held-out and evaluation use, as
        letter token ids and their weights."""
        return self._taps(tokenizer, word, prefix, epoch=None)

    def example(
        self,
        tokenizer: TokenizerInfo,
        word: int,
        prefix: int | None = None,
        epoch: int | None = None,
    ) -> TrainingExample:
        context = self.context(word)
        # The word ends with the end token, so the model learns where a word
        # stops and prediction knows when to stop generating.
        target = np.append(self.target(word), tokenizer.eos_id)
        if prefix is None:
            # A next-word example is a typed word with no taps yet. Without the
            # markers nothing shows where the context stops, and the end token
            # would be a fair guess after any word.
            input_ids = (
                tokenizer.bos_id,
                *context.tolist(),
                tokenizer.typed_start_id,
                tokenizer.typed_end_id,
                *target.tolist(),
            )
            labels = (IGNORE_INDEX,) * (len(input_ids) - len(target)) + tuple(
                target.tolist()
            )
            return TrainingExample(
                input_ids=tuple(input_ids),
                labels=labels,
                tap_ids=(),
                tap_weights=(),
                tap_positions=(),
            )

        tap_ids, tap_weights = self._taps(tokenizer, word, prefix, epoch)
        taps = len(tap_ids)
        start = 1 + len(context) + 1
        input_ids = (
            tokenizer.bos_id,
            *context.tolist(),
            tokenizer.typed_start_id,
            *(0 for _ in range(taps)),
            tokenizer.typed_end_id,
            *target.tolist(),
        )
        labels = (IGNORE_INDEX,) * (len(input_ids) - len(target)) + tuple(
            target.tolist()
        )
        return TrainingExample(
            input_ids=tuple(input_ids),
            labels=labels,
            tap_ids=tuple(tuple(int(value) for value in row) for row in tap_ids),
            tap_weights=tuple(
                tuple(float(value) for value in row) for row in tap_weights
            ),
            tap_positions=tuple(range(start, start + taps)),
        )

    def locate_typed(self, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Word and letter prefix for a typed-pool index.

        The index is uniform over every training word's prefixes.  A per-word
        cumulative array would be 8 GB on a full build, so each block of
        ``TYPED_BLOCK`` words carries one cumulative start and the word is
        found inside its block.
        """
        indices = np.asarray(indices, dtype=np.int64)
        blocks = np.searchsorted(self.typed_block_ends, indices, side="right") - 1
        local = indices - self.typed_block_ends[blocks]
        words = np.empty(indices.size, dtype=np.int32)
        prefixes = np.empty(indices.size, dtype=np.int32)
        for position in range(indices.size):
            first = int(blocks[position]) * TYPED_BLOCK
            counts = self.typed_counts[first : first + TYPED_BLOCK]
            running = np.cumsum(counts, dtype=np.int64)
            inside = int(np.searchsorted(running, int(local[position]), side="right"))
            words[position] = first + inside
            before = int(running[inside - 1]) if inside else 0
            prefixes[position] = int(local[position]) - before + 1
        return words, prefixes

    def memory_estimate(self) -> dict[str, int]:
        """Bytes each stored array occupies, for a manifest or a report."""
        arrays = {
            "tokens": self.tokens,
            "doc_offsets": self.doc_offsets,
            "word_starts": self.word_starts,
            "target_lengths": self.target_lengths,
            "typed_counts": self.typed_counts,
            "is_val": self.is_val,
            "val_next_pool": self.val_next_pool,
            "val_typed_pool": self.val_typed_pool,
            "exception_words": self.exception_words,
            "exception_offsets": self.exception_offsets,
            "exception_targets": self.exception_targets,
            "typed_block_ends": self.typed_block_ends,
        }
        return {name: int(value.nbytes) for name, value in arrays.items()}


def tap_seed(seed: int, word: int, epoch: int | None) -> int:
    """A stable 64-bit seed for a word's taps; ``None`` fixes them for scoring."""
    value = (int(seed) ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    values = (int(word), 0 if epoch is None else int(epoch) + 1)
    for item in values:
        value = (value ^ (item & 0xFFFFFFFFFFFFFFFF)) * 0xBF58476D1CE4E5B9
        value &= 0xFFFFFFFFFFFFFFFF
        value ^= value >> 29
    value = (value * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return value ^ (value >> 31)


def blend_taps(
    taps: Sequence[Any],
    layout: Layout,
    k: int,
    temperature: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend many taps at once; the same weights as ``taps.blend``.

    The layout keys are put in ``a``-to-``z`` order, so the returned letter
    indices map straight onto ``TokenizerInfo.letter_token_ids``.
    """
    if not taps:
        return np.zeros((0, k), dtype=np.int64), np.zeros((0, k), dtype=np.float32)

    keys = sorted(layout.keys, key=lambda key: key.label)
    centres = np.array([[key.x, key.y] for key in keys], dtype=np.float32)
    xs = np.array([tap.x for tap in taps], dtype=np.float32)
    ys = np.array([tap.y for tap in taps], dtype=np.float32)
    distances = (xs[:, None] - centres[None, :, 0]) ** 2 + (
        ys[:, None] - centres[None, :, 1]
    ) ** 2

    nearest = np.argsort(distances, axis=1, kind="stable")[:, :k]
    nearest_distances = np.take_along_axis(distances, nearest, axis=1)
    weights = np.exp(
        -(nearest_distances - nearest_distances[:, :1]) / float(temperature)
    )
    weights /= weights.sum(axis=1, keepdims=True)
    return nearest.astype(np.int64), weights.astype(np.float32)


def blend_tap_tokens(
    taps: Sequence[Any],
    layout: Layout,
    tap_config: TapConfig,
    tokenizer: TokenizerInfo,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend taps into the letter token ids the model embeds, and their weights.

    ``blend_taps`` gives letter indices 0-25; the model embeds token ids.
    Training, evaluation and prediction all build their tap input here, so they
    cannot disagree: #26 dropped this mapping from training only, and a full
    run learned taps through the embeddings of token ids 0-25 (#31).
    """
    letters, weights = blend_taps(
        taps, layout, tap_config.blend_k, tap_config.blend_temperature
    )
    letter_ids = np.asarray(tokenizer.letter_token_ids, dtype=np.int64)
    return letter_ids[letters], weights


def _read_documents(data_dir: Path) -> Iterator[tuple[int, dict[str, Any], str]]:
    manifest = read_manifest(data_dir / "manifest.json")
    index = 0
    for source in manifest["sources"]:
        for shard in source["shards"]:
            shard_path = data_dir / shard["path"]
            with shard_path.open(encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    text = record.get("text", "")
                    if not isinstance(text, str):
                        raise ValueError(f"{shard_path}: text is not a string")
                    yield index, record, text
                    index += 1


def _is_validation(
    text: str, doc_index: int, val_every: int, split_rule: str
) -> bool:
    """Whether a document is held out, chosen by its content or its position.

    With ``text-hash`` the position in the build would not do: a source with
    ``repeat > 1`` writes each copy as its own record, so some copies of one
    document would land in validation and the rest in training (issue #17).
    Identical text always gives the same hash, so every copy lands on the same
    side.

    ``doc-index`` is the rule runs trained before #17 used: every
    ``val_every``-th document by position.  It is kept so those runs can be
    scored on the split they actually trained with, and it splits copies of a
    repeated document across both sides.
    """
    if not val_every:
        return False
    if split_rule == "doc-index":
        return doc_index % val_every == 0
    digest = text_hash(text)
    return int.from_bytes(digest[:8], "big") % val_every == 0


def build_examples(
    data_dir: str | Path,
    tokenizer: TokenizerInfo,
    layout: Layout,
    tap_config: TapConfig,
    seed: int,
    max_context_tokens: int = 32,
    max_taps: int = 24,
    max_target_tokens: int = 12,
    val_fraction: float = 0.05,
    split_rule: str = SPLIT_RULE,
    log: Any = print,
) -> Examples:
    """Read every word of a build and store the stream and its word records.

    ``split_rule`` chooses the held-out documents: ``text-hash`` by content,
    the rule training uses, or ``doc-index`` by position, the rule runs
    trained before #17 used, so their evaluation rebuilds their own split.
    No taps are simulated here; a batch makes them when it needs them.
    """
    if max_context_tokens < 0 or max_taps < 1 or max_target_tokens < 1:
        raise ValueError("context, tap and target limits must be positive")
    if max_taps > 255 or max_target_tokens > 255:
        raise ValueError("max_taps and max_target_tokens must fit in one byte")
    if tokenizer.vocab_size > 0xFFFF:
        raise ValueError(
            "the token stream stores ids in 16 bits, so the tokenizer must "
            f"have at most 65,535 pieces, not {tokenizer.vocab_size}"
        )
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0, 1)")
    if split_rule not in SPLIT_RULES:
        raise ValueError(
            f"split_rule must be one of {', '.join(SPLIT_RULES)}, not {split_rule!r}"
        )

    data_dir = Path(data_dir)
    manifest = read_manifest(data_dir / "manifest.json")
    manifest_sha256 = sha256_file(data_dir / "manifest.json")
    started = time.monotonic()

    val_every = round(1.0 / val_fraction) if val_fraction > 0 else 0
    token_limit = np.iinfo(np.int32).max

    tokens = array("H")
    doc_offsets = array("q", [0])
    word_starts = array("i")
    target_lengths = array("B")
    typed_counts = array("B")
    is_val = array("b")
    exception_words = array("i")
    exception_offsets = array("q", [0])
    exception_targets = array("i")

    documents = 0
    skipped = 0
    words = 0
    stream_targets = 0
    last_report = time.monotonic()

    for doc_index, _record, text in _read_documents(data_dir):
        documents += 1
        validation = _is_validation(text, doc_index, val_every, split_rule)
        ids, begins, ends = tokenizer.pieces(text)
        if len(tokens) + len(ids) > token_limit:
            raise RuntimeError(
                "the token stream no longer fits in int32; this format needs "
                "a wider position type before a build this large can train"
            )
        document_start = len(tokens)
        tokens.extend(ids)
        doc_offsets.append(len(tokens))

        for match in WORD_RE.finditer(text):
            word = match.group()
            first, last = match.span()
            # The first piece at or after the word's first letter; a piece
            # carrying the space (or a quote) before it belongs to the word.
            start = bisect.bisect_right(ends, first)
            if start >= len(ids):
                break
            stop = bisect.bisect_left(begins, last, lo=start)
            target = ids[start:stop]
            # A piece carrying the space before the word marks a word start.
            # A bare piece after a quote or digit would train the model to
            # start a word without the marker the search and the format use,
            # so those words keep their own pieces instead.
            word_initial = bool(target) and target[0] in tokenizer.word_initial_ids
            if (
                word_initial
                and tokenizer.decode(target) == word
                and len(target) <= max_target_tokens
            ):
                length = len(target)
                stream_targets += 1
            else:
                target = tokenizer.encode(word)
                if (
                    not target
                    or len(target) > max_target_tokens
                    or tokenizer.decode(target) != word
                ):
                    skipped += 1
                    continue
                length = 0  # the exception table holds this word's pieces
                exception_words.append(words)
                exception_offsets.append(exception_offsets[-1] + len(target))
                exception_targets.extend(target)

            word_starts.append(document_start + start)
            target_lengths.append(length)
            typed_counts.append(min(sum(char.isalpha() for char in word), max_taps))
            is_val.append(1 if validation else 0)
            words += 1
        if time.monotonic() - last_report > 10.0:
            print(
                f"  {documents:,} documents, {words:,} words, "
                f"{len(tokens):,} tokens",
                file=sys.stderr,
                flush=True,
            )
            last_report = time.monotonic()

    tokens_array = np.frombuffer(tokens, dtype=np.uint16)
    word_starts_array = np.frombuffer(word_starts, dtype=np.int32)
    target_lengths_array = np.frombuffer(target_lengths, dtype=np.uint8)
    typed_counts_array = np.frombuffer(typed_counts, dtype=np.uint8)
    is_val_array = np.frombuffer(is_val, dtype=np.bool_)
    doc_offsets_array = np.frombuffer(doc_offsets, dtype=np.int64)

    all_words = np.arange(words, dtype=np.int32)
    val_next_pool = all_words[is_val_array]
    training_words = int(words - val_next_pool.size)

    # The typed pools are the letter prefixes of each word.  The held-out side
    # is still written out because validation and evaluation read it directly;
    # the training side is only an index over the counts.
    held_out = np.flatnonzero(is_val_array).astype(np.int32)
    held_counts = typed_counts_array[held_out].astype(np.int64)
    held_total = int(held_counts.sum())
    if held_total:
        held_prefix = (
            np.arange(held_total, dtype=np.int64)
            - np.repeat(np.cumsum(held_counts) - held_counts, held_counts)
            + 1
        )
        val_typed_pool = np.stack(
            (np.repeat(held_out, held_counts), held_prefix), axis=1
        ).astype(np.int32)
    else:
        val_typed_pool = np.zeros((0, 2), dtype=np.int32)
    typed_counts_array[is_val_array] = 0

    # A block index over the training prefixes: one cumulative offset per
    # block instead of one per word (which would not fit for a full build).
    full_blocks = words // TYPED_BLOCK
    block_sums = (
        typed_counts_array[: full_blocks * TYPED_BLOCK]
        .reshape(full_blocks, TYPED_BLOCK)
        .sum(axis=1, dtype=np.int64)
    )
    rests = int(typed_counts_array[full_blocks * TYPED_BLOCK :].sum())
    typed_block_ends = np.concatenate(
        (
            np.zeros(1, dtype=np.int64),
            np.cumsum(np.append(block_sums, rests), dtype=np.int64),
        )
    )

    typed_total = int(typed_block_ends[-1])
    stats = {
        "data": {
            "path": str(data_dir.resolve()),
            "name": manifest.get("name"),
            "scale": manifest.get("scale"),
            "manifest_sha256": manifest_sha256,
            "estimated_tokens": manifest.get("total", {}).get("estimated_tokens"),
            "documents": documents,
        },
        "examples_format": EXAMPLES_FORMAT,
        "max_context_tokens": max_context_tokens,
        "max_taps": max_taps,
        "max_target_tokens": max_target_tokens,
        "val_fraction": val_fraction,
        "split_rule": split_rule,
        "words": words,
        "tokens": int(tokens_array.size),
        "stream_targets": stream_targets,
        "exception_targets": len(exception_words),
        "skipped_words": skipped,
        "next_examples": training_words,
        "typed_examples": typed_total,
        "val_next_examples": int(val_next_pool.size),
        "val_typed_examples": int(val_typed_pool.shape[0]),
        "seconds": round(time.monotonic() - started, 2),
    }
    log(
        f"{documents:,} documents, {words:,} words, "
        f"{typed_total:,} typed prefixes, {skipped:,} skipped words, "
        f"{tokens_array.size:,} tokens in {stats['seconds']:.1f}s"
    )
    log(
        f"  train: {training_words:,} next-word, {typed_total:,} typed; "
        f"val: {len(val_next_pool):,} next-word, "
        f"{val_typed_pool.shape[0]:,} typed"
    )
    return Examples(
        tokens=tokens_array,
        doc_offsets=doc_offsets_array,
        word_starts=word_starts_array,
        target_lengths=target_lengths_array,
        typed_counts=typed_counts_array,
        is_val=is_val_array,
        val_next_pool=val_next_pool,
        val_typed_pool=val_typed_pool,
        exception_words=np.frombuffer(exception_words, dtype=np.int32),
        exception_offsets=np.frombuffer(exception_offsets, dtype=np.int64),
        exception_targets=np.frombuffer(exception_targets, dtype=np.int32),
        typed_block_ends=typed_block_ends,
        layout=layout,
        tap_config=tap_config,
        seed=seed,
        max_context_tokens=max_context_tokens,
        max_taps=max_taps,
        stats=stats,
    )


def examples_cache_key(
    data_dir: str | Path,
    tokenizer: TokenizerInfo,
    *,
    seed: int,
    max_taps: int,
    max_target_tokens: int,
    val_fraction: float,
    split_rule: str = SPLIT_RULE,
) -> str:
    """The key a built array set is cached under.

    Everything in here changes the arrays themselves: the documents, the
    tokenizer's pieces, the split, and the limits the build applies.  Settings
    that only matter when an example is read stay out: ``max_context_tokens``
    slices the stored stream at read time, and the layout and tap config seed
    the simulated taps rather than the stored text.  The seed only feeds the
    taps, not the stored text, but #28's design keeps it in the key.
    """
    settings = {
        "schema": EXAMPLES_CACHE_SCHEMA,
        "examples_format": EXAMPLES_FORMAT,
        "data_manifest_sha256": sha256_file(Path(data_dir) / "manifest.json"),
        "tokenizer_sha256": tokenizer.model_sha256,
        "split_rule": split_rule,
        "seed": int(seed),
        "max_taps": int(max_taps),
        "max_target_tokens": int(max_target_tokens),
        "val_fraction": float(val_fraction),
        # The typed block index stores this many words per entry.
        "typed_block": TYPED_BLOCK,
    }
    payload = json.dumps(settings, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_examples_cache(
    directory: str | Path,
    *,
    key: str,
    layout: Layout,
    tap_config: TapConfig,
    seed: int,
    max_context_tokens: int,
    max_taps: int,
) -> Examples | None:
    """Load a cache, or return None if it is missing or does not match.

    The arrays are memory-mapped: the training process only reads the pages
    its batches touch, and a forked batch builder shares them copy-on-write.
    """
    directory = Path(directory)
    try:
        meta = json.loads(
            (directory / EXAMPLES_CACHE_FILE).read_text(encoding="utf-8")
        )
        if not isinstance(meta, dict):
            return None
        if meta.get("key") != key or meta.get("examples_format") != EXAMPLES_FORMAT:
            return None
        if int(meta.get("schema", 0)) != EXAMPLES_CACHE_SCHEMA:
            return None
        recorded = meta.get("arrays")
        stats = meta.get("stats")
        if not isinstance(recorded, dict) or not isinstance(stats, dict):
            return None
        arrays: dict[str, Any] = {}
        for name in EXAMPLES_ARRAYS:
            value = np.load(
                directory / f"{name}.npy", mmap_mode="r", allow_pickle=False
            )
            expected = recorded.get(name) or {}
            if (
                str(value.dtype) != expected.get("dtype")
                or list(value.shape) != expected.get("shape")
            ):
                return None
            arrays[name] = value
    except (OSError, ValueError, TypeError, KeyError):
        return None
    # ``max_context_tokens`` is not part of the key, so the cached stats may
    # name the length another run used.  The arrays are the same either way.
    stats = dict(stats)
    stats["max_context_tokens"] = int(max_context_tokens)
    return Examples(
        tokens=arrays["tokens"],
        doc_offsets=arrays["doc_offsets"],
        word_starts=arrays["word_starts"],
        target_lengths=arrays["target_lengths"],
        typed_counts=arrays["typed_counts"],
        is_val=arrays["is_val"],
        val_next_pool=arrays["val_next_pool"],
        val_typed_pool=arrays["val_typed_pool"],
        exception_words=arrays["exception_words"],
        exception_offsets=arrays["exception_offsets"],
        exception_targets=arrays["exception_targets"],
        typed_block_ends=arrays["typed_block_ends"],
        layout=layout,
        tap_config=tap_config,
        seed=int(seed),
        max_context_tokens=int(max_context_tokens),
        max_taps=int(max_taps),
        stats=stats,
    )


def save_examples_cache(
    examples: Examples,
    directory: str | Path,
    key: str,
    *,
    log: Any = print,
) -> bool:
    """Write the arrays and their metadata atomically.

    A temporary directory renamed into place means a run killed mid-write
    leaves only ``.tmp-...`` behind, which no loader looks at.  Returns False,
    with a warning, when there is no room or the directory cannot be written:
    a cache is an optimisation, so training carries on without it.
    """
    directory = Path(directory)
    try:
        directory.parent.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(directory.parent).free
    except OSError as error:
        log(f"not caching examples at {directory}: {error}")
        return False
    needed = sum(int(getattr(examples, name).nbytes) for name in EXAMPLES_ARRAYS)
    if free < needed + (1 << 20):
        log(
            f"not caching examples at {directory}: needs {needed / 1e9:.1f} GB, "
            f"{free / 1e9:.1f} GB free"
        )
        return False

    temporary = directory.parent / f".tmp-{key}-{os.getpid()}"
    shutil.rmtree(temporary, ignore_errors=True)
    arrays = {}
    started = time.monotonic()
    try:
        temporary.mkdir(parents=True)
        for name in EXAMPLES_ARRAYS:
            value = getattr(examples, name)
            np.save(temporary / f"{name}.npy", value, allow_pickle=False)
            arrays[name] = {
                "dtype": str(value.dtype),
                "shape": list(value.shape),
            }
        meta = {
            "schema": EXAMPLES_CACHE_SCHEMA,
            "key": key,
            "examples_format": EXAMPLES_FORMAT,
            "arrays": arrays,
            "stats": examples.stats,
        }
        (temporary / EXAMPLES_CACHE_FILE).write_text(
            json.dumps(meta, sort_keys=True) + "\n", encoding="utf-8"
        )
        try:
            os.replace(temporary, directory)
        except OSError:
            # Another run may have completed the same cache first, or an old
            # broken one is in the way; either way, replace what is there.
            shutil.rmtree(directory, ignore_errors=True)
            os.replace(temporary, directory)
    except OSError as error:
        shutil.rmtree(temporary, ignore_errors=True)
        log(f"not caching examples at {directory}: {error}")
        return False
    log(f"saved examples to {directory} in {time.monotonic() - started:.2f}s")
    return True


def load_or_build_examples(
    data_dir: str | Path,
    tokenizer: TokenizerInfo,
    layout: Layout,
    tap_config: TapConfig,
    *,
    seed: int,
    max_context_tokens: int = 32,
    max_taps: int = 24,
    max_target_tokens: int = 12,
    val_fraction: float = 0.05,
    split_rule: str = SPLIT_RULE,
    cache: bool = True,
    log: Any = print,
) -> Examples:
    """Build the examples, or load them from the build's cache.

    ``cache=False`` builds every time, as training did before the cache
    existed; a cache miss builds as before and then saves the result.
    """
    data_dir = Path(data_dir)
    key = examples_cache_key(
        data_dir,
        tokenizer,
        seed=seed,
        max_taps=max_taps,
        max_target_tokens=max_target_tokens,
        val_fraction=val_fraction,
        split_rule=split_rule,
    )
    directory = data_dir / EXAMPLES_CACHE_DIR / key
    if cache:
        started = time.monotonic()
        loaded = load_examples_cache(
            directory,
            key=key,
            layout=layout,
            tap_config=tap_config,
            seed=seed,
            max_context_tokens=max_context_tokens,
            max_taps=max_taps,
        )
        if loaded is not None:
            took = time.monotonic() - started
            loaded.stats["examples_cache"] = {
                "hit": True,
                "path": str(directory),
                "load_seconds": round(took, 3),
            }
            log(f"loaded examples from {directory} in {took:.3f}s")
            return loaded
    examples = build_examples(
        data_dir,
        tokenizer,
        layout,
        tap_config,
        seed=seed,
        max_context_tokens=max_context_tokens,
        max_taps=max_taps,
        max_target_tokens=max_target_tokens,
        val_fraction=val_fraction,
        split_rule=split_rule,
        log=log,
    )
    if cache and save_examples_cache(examples, directory, key, log=log):
        examples.stats["examples_cache"] = {
            "hit": False,
            "path": str(directory),
        }
    return examples


class _AffineCycle:
    """A permutation of ``range(size)`` without storing one.

    Consecutive positions step by ``a`` modulo ``size``; ``a`` is coprime to
    ``size``, so one cycle visits every index exactly once.  A full build's
    typed pool is billions of entries, and a shuffled copy would not fit in
    memory.  Each new cycle picks a fresh step and start.
    """

    def __init__(self, size: int, rng: np.random.Generator) -> None:
        self.size = int(size)
        self.rng = rng
        self.cycle = 0
        self.position = 0
        self._choose()

    def _choose(self) -> None:
        size = self.size
        if size <= 1:
            self.step, self.start = 1, 0
            return
        limit = min(size, 1 << 30)
        while True:
            step = int(self.rng.integers(1, limit))
            if math.gcd(step, size) == 1:
                break
        self.step = step
        self.start = int(self.rng.integers(0, size))

    def state_dict(self) -> dict[str, Any]:
        """Where the walk is, enough to carry on from the same place."""
        return {
            "size": self.size,
            "cycle": self.cycle,
            "position": self.position,
            "step": self.step,
            "start": self.start,
            "rng": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if int(state["size"]) != self.size:
            raise ValueError(
                f"the checkpoint's pool holds {state['size']} examples but this "
                f"build holds {self.size}; resume on the build it trained on"
            )
        self.cycle = int(state["cycle"])
        self.position = int(state["position"])
        self.step = int(state["step"])
        self.start = int(state["start"])
        self.rng.bit_generator.state = state["rng"]

    def take(self, count: int) -> tuple[np.ndarray, np.ndarray]:
        if self.size < 1:
            raise IndexError("the pool is empty")
        if count < 1:
            raise ValueError("count must be positive")
        values: list[np.ndarray] = []
        cycles: list[np.ndarray] = []
        left = int(count)
        while left:
            room = self.size - self.position
            step = min(left, room)
            local = np.arange(self.position, self.position + step, dtype=np.uint64)
            values.append((int(self.step) * local + int(self.start)) % int(self.size))
            cycles.append(np.full(step, self.cycle, dtype=np.int64))
            self.position += step
            left -= step
            if self.position == self.size:
                self.position = 0
                self.cycle += 1
                self._choose()
        return np.concatenate(values), np.concatenate(cycles)


class ExampleSampler:
    """Draw mixed batches from the next-word and typed pools.

    Each pool is a cycle over every example, so a run sees every training
    word before repeating one; the typed cycle is a walk over the per-word
    prefix counts, not a materialised list of pairs.  A new cycle changes the
    order and starts the next epoch, which gives every training word fresh
    taps.
    """

    def __init__(
        self,
        examples: Examples,
        typed_share: float,
        seed: int,
        validation: bool = False,
    ) -> None:
        if not 0.0 <= typed_share <= 1.0:
            raise ValueError("typed_share must be in [0, 1]")
        self.examples = examples
        self.typed_share = typed_share
        self.validation = validation
        self.next_pool = examples.val_next_pool if validation else None
        self.training_words = (
            len(examples.val_next_pool)
            if validation
            else examples.training_word_count
        )
        self.typed_pool_size = (
            len(examples.val_typed_pool) if validation else examples.typed_examples
        )
        if self.training_words == 0 and self.typed_pool_size == 0:
            raise ValueError("the build has no examples to sample")
        self.rng = np.random.default_rng(seed)
        # A training cycle walks every word and drops the held-out ones; a
        # validation cycle walks the small held-out pool directly.
        self.next_cycle = _AffineCycle(
            self.training_words if validation else examples.word_count,
            np.random.default_rng(seed + 1),
        )
        self.typed_cycle = _AffineCycle(
            self.typed_pool_size, np.random.default_rng(seed + 2)
        )

    def _next_items(self, count: int) -> list[int]:
        if count == 0:
            return []
        if self.validation:
            positions, _cycles = self.next_cycle.take(count)
            return [
                int(word)
                for word in self.next_pool[positions.astype(np.int64)].tolist()
            ]
        items: list[int] = []
        while len(items) < count:
            # Draw only what the batch still needs.  Held-out words are
            # dropped and another position drawn, so the cycle advances over
            # every word exactly once and still yields every training word.
            need = count - len(items)
            positions, _cycles = self.next_cycle.take(need)
            words = positions.astype(np.int64)
            keep = words[~self.examples.is_val[words]]
            items.extend(int(word) for word in keep.tolist())
        return items

    def _typed_items(self, count: int) -> list[tuple[int, int, int | None]]:
        if count == 0:
            return []
        if self.validation:
            if len(self.examples.val_typed_pool) == 0:
                return []
            rows, _cycles = self.typed_cycle.take(count)
            return [
                (int(row[0]), int(row[1]), None)
                for row in self.examples.val_typed_pool[rows.astype(np.int64)]
            ]
        values, cycles = self.typed_cycle.take(count)
        words, prefixes = self.examples.locate_typed(values)
        return [
            (int(word), int(prefix), int(cycle))
            for word, prefix, cycle in zip(
                words.tolist(), prefixes.tolist(), cycles.tolist()
            )
        ]

    def state_dict(self) -> dict[str, Any]:
        """The position and random state a resumed run must carry on from.

        Both cycles and the shuffle have their own generators; saving only
        the sampler's ``rng`` would restart the walks from nowhere near the
        examples the stopped run had reached.
        """
        return {
            "training_words": self.training_words,
            "typed_pool_size": self.typed_pool_size,
            "rng": self.rng.bit_generator.state,
            "next_cycle": self.next_cycle.state_dict(),
            "typed_cycle": self.typed_cycle.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if int(state["training_words"]) != self.training_words:
            raise ValueError(
                "the checkpoint's next-word pool does not match this build"
            )
        if int(state["typed_pool_size"]) != self.typed_pool_size:
            raise ValueError("the checkpoint's typed pool does not match this build")
        self.rng.bit_generator.state = state["rng"]
        self.next_cycle.load_state_dict(state["next_cycle"])
        self.typed_cycle.load_state_dict(state["typed_cycle"])

    def batch(self, size: int) -> list[tuple[int, int | None, int | None]]:
        """Return ``(word, prefix, epoch)`` triples.

        ``prefix`` and ``epoch`` are None for a next-word example.
        """
        if size < 1:
            raise ValueError("batch size must be positive")
        typed = int(round(size * self.typed_share))
        if self.typed_pool_size == 0:
            typed = 0
        if self.training_words == 0:
            typed = size
        typed = min(typed, size)
        items = self._typed_items(typed)
        remaining = size - len(items)
        if remaining:
            items.extend(
                (word, None, None) for word in self._next_items(remaining)
            )
        order = self.rng.permutation(len(items))
        return [items[int(index)] for index in order]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--layout", type=Path, default=None)
    parser.add_argument("--tap-config", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--context-tokens", type=int, default=32)
    parser.add_argument("--max-taps", type=int, default=24)
    parser.add_argument("--max-target-tokens", type=int, default=12)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[1]
    layout = load_layout(args.layout or root / "configs" / "layouts" / "qwerty.toml")
    tap_config = load_tap_config(args.tap_config or root / "configs" / "taps.toml")
    tokenizer = load_tokenizer(args.tokenizer)
    examples = build_examples(
        args.data,
        tokenizer,
        layout,
        tap_config,
        seed=args.seed,
        max_context_tokens=args.context_tokens,
        max_taps=args.max_taps,
        max_target_tokens=args.max_target_tokens,
        val_fraction=args.val_fraction,
    )
    print(json.dumps(examples.stats, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
