"""Score a trained checkpoint on held-out text.

Three measures, all on validation documents the model never trained on:

- next word: with no taps, is the right word the first suggestion, or in the
  first three?
- typo fix: the whole word tapped at each sloppiness level; is the right word
  first, or in the first three?
- completion: only the first half of the word tapped, cleanly; is the word in
  the first three?

Words come out of a small beam search that runs each candidate until the end
token, so a suggestion is a whole word, not its first piece. Matching ignores
case, because taps carry none.

``--unseen-only`` drops a held-out example when a training word has the same
context token ids and the same target token ids, because a repeated source can
put one copy of a document in each half of the split (#17).  Taps are random,
so typed examples are compared by context and target only.  The report always
says whether the filter ran and how many examples it dropped from each pool.

A pool of up to ``FULL_SHUFFLE_LIMIT`` held-out words (a 1% build's) is
shuffled whole, as it always was.  A bigger one (a full build holds out about
50M) is drawn from lazily, and ``--unseen-only`` then checks only the drawn
words against the training-word hashes, which the first such run saves next to
the build's examples cache (#35).  ``draw`` in the report says which, and on
the lazy path ``dropped`` counts drawn words only (the typed count is null);
``drawn`` is how many next words that count is out of.
Typed prompts carry at most ``max_taps`` taps, as training and the app do.

    python -m keyboard_model.evaluate --run runs/smoke --words 1000
    python -m keyboard_model.evaluate --run runs/smoke --words 1000 --unseen-only
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .data import (
    EXAMPLES_CACHE_DIR,
    IGNORE_INDEX,
    TokenizerInfo,
    TrainingExample,
    blend_tap_tokens,
    examples_cache_key,
    load_or_build_examples,
    load_tokenizer,
)
from .manifest import sha256_file
from .model import KeyboardModel
from .predict import load_model
from .taps import Layout, TapConfig, load_layout, load_tap_config, simulate_word
from .tokenizer import SPECIAL_TOKENS
from .train import collate, to_device


@dataclass(frozen=True)
class Prompt:
    """Everything before the word: context, the typed frame and its taps."""

    input_ids: tuple[int, ...]
    tap_ids: tuple[tuple[int, ...], ...] = ()
    tap_weights: tuple[tuple[float, ...], ...] = ()
    tap_positions: tuple[int, ...] = ()


def make_prompt(
    tokenizer: TokenizerInfo,
    context: Sequence[int],
    tap_ids: np.ndarray | None = None,
    tap_weights: np.ndarray | None = None,
) -> Prompt:
    """The training frame up to ``<typed_end>``; no taps for a next word."""
    ids = [tokenizer.bos_id, *[int(value) for value in context], tokenizer.typed_start_id]
    start = len(ids)
    count = 0 if tap_ids is None else len(tap_ids)
    ids.extend([0] * count)
    ids.append(tokenizer.typed_end_id)
    if not count:
        return Prompt(tuple(ids))
    return Prompt(
        input_ids=tuple(ids),
        tap_ids=tuple(tuple(int(v) for v in row) for row in tap_ids),
        tap_weights=tuple(tuple(float(v) for v in row) for row in tap_weights),
        tap_positions=tuple(range(start, start + count)),
    )


class WordSearch:
    """Beam search over whole words: one word-start piece, then pieces that
    continue it, then the end token."""

    def __init__(
        self,
        model: KeyboardModel,
        tokenizer: TokenizerInfo,
        device: torch.device,
        beam: int = 4,
        max_word_tokens: int = 12,
        bfloat16: bool | None = None,
        exact_tap_bonus: float = 0.0,
    ) -> None:
        self.model = model
        self._init_search(
            tokenizer,
            model.config.vocab_size,
            device,
            beam,
            max_word_tokens,
            bfloat16,
            exact_tap_bonus=exact_tap_bonus,
        )

    def _init_search(
        self,
        tokenizer: TokenizerInfo,
        vocab: int,
        device: torch.device,
        beam: int,
        max_word_tokens: int,
        bfloat16: bool | None,
        exact_tap_bonus: float = 0.0,
    ) -> None:
        """Everything but the model: shared with the llama.cpp search."""
        self.tokenizer = tokenizer
        self.device = device
        self.beam = beam
        if not math.isfinite(exact_tap_bonus) or exact_tap_bonus < 0.0:
            raise ValueError("exact_tap_bonus must be finite and not negative")
        self.exact_tap_bonus = float(exact_tap_bonus)
        self.max_word_tokens = int(max_word_tokens)
        self._vocab_size = int(vocab)
        self._piece_surface_maps: tuple[
            dict[str, list[int]], dict[str, list[int]]
        ] | None = None
        self._letter_by_token = {
            int(token): chr(ord("a") + index)
            for index, token in enumerate(tokenizer.letter_token_ids)
        }
        # One more step than the longest word, for the end token.
        self.max_tokens = max_word_tokens + 1
        # Score in the precision the run trained in: bf16 on the GPU unless
        # the run asked for float32.
        self.bfloat16 = device.type == "cuda" if bfloat16 is None else bfloat16 and device.type == "cuda"
        processor = tokenizer.processor
        special = {
            tokenizer.pad_id,
            tokenizer.bos_id,
            tokenizer.eos_id,
            tokenizer.typed_start_id,
            tokenizer.typed_end_id,
        }
        starts = torch.zeros(vocab, dtype=torch.bool)
        continues = torch.zeros(vocab, dtype=torch.bool)
        for token_id in range(min(vocab, processor.get_piece_size())):
            if token_id in special or processor.is_control(token_id) or processor.is_unknown(token_id):
                continue
            piece = processor.id_to_piece(token_id)
            if piece in SPECIAL_TOKENS:
                continue  # reserved pieces such as <swipe> are never part of a word
            if piece.startswith("▁"):
                if len(piece) > 1:
                    starts[token_id] = True
            else:
                continues[token_id] = True
        continues[tokenizer.eos_id] = True
        self.start_mask = starts.to(device)
        self.continue_mask = continues.to(device)

    @torch.no_grad()
    def _last_logprobs(self, prompts: Sequence[Prompt], words: Sequence[Sequence[int]]) -> torch.Tensor:
        items = [
            TrainingExample(
                input_ids=prompt.input_ids + tuple(word),
                labels=(IGNORE_INDEX,) * (len(prompt.input_ids) + len(word)),
                tap_ids=prompt.tap_ids,
                tap_weights=prompt.tap_weights,
                tap_positions=prompt.tap_positions,
            )
            for prompt, word in zip(prompts, words)
        ]
        batch = to_device(collate(items, self.tokenizer.pad_id), self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bfloat16):
            logits, _ = self.model(
                batch["input_ids"],
                tap_ids=batch["tap_ids"],
                tap_weights=batch["tap_weights"],
                tap_positions=batch["tap_positions"],
                tap_mask=batch["tap_mask"],
            )
        last = batch["lengths"] - 1
        rows = torch.arange(len(items), device=self.device)
        return logits[rows, last].float().log_softmax(-1)

    def _scored(self, prompts: Sequence[Prompt], top: int = 3) -> list[list[tuple[str, float]]]:
        """The ``top`` most likely whole words after each prompt, with scores."""
        # Live hypotheses: (example index, pieces so far, log probability).
        live: list[tuple[int, list[int], float]] = [(i, [], 0.0) for i in range(len(prompts))]
        # Finished words by their text, keeping the best score: two spellings
        # of one word (▁the, or ▁t h e) are one suggestion.
        finished: list[dict[str, float]] = [{} for _ in prompts]
        for step in range(self.max_tokens):
            if not live:
                break
            logprobs = self._last_logprobs([prompts[i] for i, _, _ in live], [w for _, w, _ in live])
            mask = self.start_mask if step == 0 else self.continue_mask
            logprobs = logprobs.masked_fill(~mask, float("-inf"))
            values, indices = logprobs.topk(self.beam, dim=-1)
            grown: dict[int, list[tuple[float, list[int]]]] = {}
            for row, (example, word, score) in enumerate(live):
                for value, token_id in zip(values[row].tolist(), indices[row].tolist()):
                    if value == float("-inf"):
                        continue
                    if token_id == self.tokenizer.eos_id:
                        text = self.tokenizer.decode(word).strip()
                        if text:
                            done = finished[example]
                            done[text] = max(done.get(text, float("-inf")), score + value)
                    else:
                        grown.setdefault(example, []).append((score + value, word + [token_id]))
            live = []
            for example, options in grown.items():
                options.sort(key=lambda option: option[0], reverse=True)
                scores = sorted(finished[example].values(), reverse=True)
                best_done = scores[0] if scores else float("-inf")
                for score, word in options[: self.beam]:
                    # A live word can only lose probability, so once enough
                    # distinct words are finished and better, stop growing it.
                    if len(scores) >= top and score < scores[top - 1]:
                        continue
                    if score < best_done - 20:
                        continue
                    live.append((example, word, score))
        return [
            self._ranked_finished(prompt, done, top)
            for prompt, done in zip(prompts, finished)
        ]

    def _exact_tap_word(self, prompt: Prompt) -> str | None:
        """The word spelled by the nearest letter of each tap, if any."""
        if not prompt.tap_ids:
            return None
        letters: list[str] = []
        for tap_index, row in enumerate(prompt.tap_ids):
            if not row:
                return None
            weights = (
                prompt.tap_weights[tap_index]
                if tap_index < len(prompt.tap_weights)
                and len(prompt.tap_weights[tap_index]) == len(row)
                else ()
            )
            nearest = (
                max(range(len(row)), key=lambda index: weights[index])
                if weights
                else 0
            )
            letter = self._letter_by_token.get(int(row[nearest]))
            if letter is None:
                return None
            letters.append(letter)
        return "".join(letters)

    def _ranked_finished(
        self, prompt: Prompt, done: dict[str, float], top: int
    ) -> list[tuple[str, float]]:
        """The best finished words, with the exact-tap bonus added before ranking."""
        exact = self._exact_tap_word(prompt) if self.exact_tap_bonus else None
        if exact is not None and not any(
            word.lower() == exact for word in done
        ):
            ids = self._exact_word_ids(exact)
            if ids is not None:
                text = self.tokenizer.decode(ids).strip()
                if text.lower() == exact:
                    done[text] = max(
                        done.get(text, float("-inf")),
                        self._word_logprob(prompt, ids),
                    )

        def score(word: str) -> float:
            value = done[word]
            if exact is not None and word.lower() == exact:
                value += self.exact_tap_bonus
            return value

        words = sorted(done, key=score, reverse=True)[:top]
        return [(word, float(score(word))) for word in words]

    def _word_ids(self, word: str) -> list[int] | None:
        """The word's token ids when the search could generate it as a word."""
        ids = [int(value) for value in self.tokenizer.encode(word)]
        if not ids or len(ids) > self.max_word_tokens:
            return None
        if not bool(self.start_mask[ids[0]]):
            return None
        if not all(bool(self.continue_mask[token]) for token in ids[1:]):
            return None
        return ids

    def _exact_word_ids(self, exact: str) -> list[int] | None:
        """The exact-tap word's token ids when the search could generate it."""
        return self._word_ids(exact)

    def _piece_surfaces(
        self,
    ) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
        """Allowed pieces by the text they add to a word.

        Start pieces have their ``▁`` marker removed, and continue pieces keep
        their own text.  Built once on first use because most searches do not
        score a word outside the beam.
        """
        if self._piece_surface_maps is not None:
            return self._piece_surface_maps
        processor = self.tokenizer.processor
        starts: dict[str, list[int]] = {}
        continues: dict[str, list[int]] = {}
        limit = min(self._vocab_size, processor.get_piece_size())
        start_mask = self.start_mask.detach().cpu().tolist()
        continue_mask = self.continue_mask.detach().cpu().tolist()
        for token_id in range(limit):
            if token_id == self.tokenizer.eos_id:
                continue
            if not start_mask[token_id] and not continue_mask[token_id]:
                continue
            surface = self.tokenizer.decode([token_id]).strip()
            if not surface or " " in surface:
                continue
            if start_mask[token_id]:
                starts.setdefault(surface, []).append(token_id)
            else:
                continues.setdefault(surface, []).append(token_id)
        self._piece_surface_maps = (starts, continues)
        return self._piece_surface_maps

    def _best_spelling_ids(
        self, prompt: Prompt, target: str
    ) -> list[int] | None:
        """The highest-scoring allowed pieces that spell ``target`` exactly.

        A beam over only the tokenisations that spell the target, at the
        caller's beam width, so a word the search finds gets the same score
        whether it was finished by the beam or scored through here.
        """
        if not target:
            return None
        starts, continues = self._piece_surfaces()
        # (pieces, target position reached, cumulative log-probability)
        live: list[tuple[list[int], int, float]] = [([], 0, 0.0)]
        finished: tuple[float, list[int]] | None = None
        for _step in range(self.max_tokens):
            if not live:
                break
            logprobs = self._last_logprobs(
                [prompt] * len(live), [pieces for pieces, _, _ in live]
            )
            grown: list[tuple[float, list[int], int]] = []
            for row, (pieces, position, score) in enumerate(live):
                if position == len(target):
                    if self.tokenizer.decode(pieces).strip() != target:
                        continue
                    value = float(logprobs[row, self.tokenizer.eos_id])
                    if math.isfinite(value):
                        candidate = (score + value, pieces)
                        if finished is None or candidate[0] > finished[0]:
                            finished = candidate
                    continue
                if len(pieces) >= self.max_word_tokens:
                    continue
                remaining = target[position:]
                table = starts if position == 0 else continues
                for length in range(1, len(remaining) + 1):
                    token_ids = table.get(remaining[:length])
                    if not token_ids:
                        continue
                    for token_id in token_ids:
                        value = float(logprobs[row, token_id])
                        if math.isfinite(value):
                            grown.append(
                                (
                                    score + value,
                                    pieces + [token_id],
                                    position + length,
                                )
                            )
            grown.sort(key=lambda option: option[0], reverse=True)
            live = [
                (pieces, position, score)
                for score, pieces, position in grown[: self.beam]
            ]
        return None if finished is None else finished[1]

    def score_word(self, prompt: Prompt, word: str) -> float | None:
        """The model's log-probability of ``word`` as a whole word.

        Scores the typed word the way the beam would find it: the best of its
        lowercase and as-typed forms, and the best tokenisation of each the
        search can produce within the piece cap, matching the beam's scale.
        Returns None when neither form can be spelled (over the piece cap, or
        a piece the start/continue masks reject).  The exact-tap bonus applies
        when ``word`` is the word spelled by the taps, matching the search's
        ranking.
        """
        spellings = [word]
        if word.lower() != word:
            spellings.append(word.lower())
        best: float | None = None
        for spelling in spellings:
            ids = self._best_spelling_ids(prompt, spelling)
            if ids is None:
                continue
            score = float(self._word_logprob(prompt, ids))
            if best is None or score > best:
                best = score
        if best is None:
            return None
        if self.exact_tap_bonus:
            exact = self._exact_tap_word(prompt)
            if exact is not None and word.lower() == exact:
                best += self.exact_tap_bonus
        return best

    @torch.no_grad()
    def _word_logprob(self, prompt: Prompt, word: Sequence[int]) -> float:
        """The model's log-probability of ``word`` and the end token after it."""
        tokens = tuple(int(value) for value in word)
        input_ids = prompt.input_ids + tokens
        example = TrainingExample(
            input_ids=input_ids,
            labels=(IGNORE_INDEX,) * len(input_ids),
            tap_ids=prompt.tap_ids,
            tap_weights=prompt.tap_weights,
            tap_positions=prompt.tap_positions,
        )
        batch = to_device(collate([example], self.tokenizer.pad_id), self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bfloat16):
            logits, _ = self.model(
                batch["input_ids"],
                tap_ids=batch["tap_ids"],
                tap_weights=batch["tap_weights"],
                tap_positions=batch["tap_positions"],
                tap_mask=batch["tap_mask"],
            )
        start = len(prompt.input_ids) - 1
        rows = logits[0, start : start + len(tokens) + 1].float().log_softmax(-1)
        targets = (*tokens, self.tokenizer.eos_id)
        return float(sum(float(rows[index, target]) for index, target in enumerate(targets)))

    def words(self, prompts: Sequence[Prompt], top: int = 3) -> list[list[str]]:
        """The ``top`` most likely whole words after each prompt."""
        return [
            [word for word, _ in entries]
            for entries in self.words_with_scores(prompts, top)
        ]

    def words_with_scores(
        self, prompts: Sequence[Prompt], top: int = 3
    ) -> list[list[tuple[str, float]]]:
        """Like ``words``, keeping each word's beam log-score."""
        return self._scored(prompts, top)


def _rates(guesses: Sequence[Sequence[str]], targets: Sequence[str]) -> dict[str, float]:
    first = sum(1 for g, t in zip(guesses, targets) if g and g[0].lower() == t.lower())
    three = sum(1 for g, t in zip(guesses, targets) if t.lower() in (w.lower() for w in g[:3]))
    count = max(1, len(targets))
    return {"top1": round(first / count, 4), "top3": round(three / count, 4), "words": len(targets)}


# A polynomial hash over token ids, modulo 2**64; numpy wraps unsigned arrays
# silently.  Across a 1% build's 10M training words and 500k held-out words,
# two different (context, target) pairs collide about once in 4 million runs,
# so the filter does not drop words it shouldn't.
_WORD_HASH_BASE = 0x9E3779B97F4A7C15
_WORD_HASH_CONTEXT = 0x2545F4914F6CDD1D
_WORD_HASH_TARGET = 0xD6E8FEB86659FD93
_WORD_HASH_CONTEXT_LENGTH = 0xA5A3564E27F8862F
_WORD_HASH_TARGET_LENGTH = 0x4F1BBCDCBFA54001
# Bounds the padded array a chunk needs; 10M words is about 50 chunks.
_WORD_HASH_CHUNK = 200_000


def _range_hashes(
    flat: np.ndarray, starts: np.ndarray, lengths: np.ndarray
) -> np.ndarray:
    """A polynomial hash of ``lengths[i]`` values of ``flat`` from ``starts[i]``."""
    starts = np.asarray(starts, dtype=np.int64)
    lengths = np.asarray(lengths, dtype=np.int64)
    width = int(lengths.max()) if lengths.size else 0
    if width == 0:
        return np.zeros(len(starts), dtype=np.uint64)
    powers = np.array(
        [pow(_WORD_HASH_BASE, position, 1 << 64) for position in range(width)],
        dtype=np.uint64,
    )
    positions = np.arange(width)
    index = starts[:, None] + positions[None, :]
    inside = positions[None, :] < lengths[:, None]
    # Clamped reads only land outside the array where ``inside`` is false.
    values = flat[np.minimum(index, flat.size - 1)].astype(np.uint64)
    # Padding is left as zero and out of the sum, so a word's hash does not
    # depend on the longest word in its chunk (which differs between the
    # training and held-out sides, and would stop identical pairs matching).
    padded = np.zeros((len(starts), width), dtype=np.uint64)
    padded[inside] = values[inside] + 1
    return (padded * powers).sum(axis=1, dtype=np.uint64)


def _word_hashes(examples: Any, words: np.ndarray) -> np.ndarray:
    """A 64-bit hash of each word's context ids and target ids.

    The two lengths are mixed in, so a context that is a prefix of another
    does not match it.  Chunked, so a 1% build's 10M words take a few seconds
    and only a chunk's worth of extra memory.
    """
    words = np.asarray(words, dtype=np.int64)
    hashes = np.empty(words.size, dtype=np.uint64)
    for start in range(0, words.size, _WORD_HASH_CHUNK):
        chunk = words[start : start + _WORD_HASH_CHUNK]
        context_starts, context_lengths = examples.context_ranges(chunk)
        target_starts, target_lengths, exceptions = examples.target_ranges(chunk)
        context_hashes = _range_hashes(examples.tokens, context_starts, context_lengths)
        target_hashes = _range_hashes(examples.tokens, target_starts, target_lengths)
        if exceptions.any():
            # A word sharing a piece with the text around it keeps its own
            # pieces; hash those, and use their real length.  All of a chunk's
            # exceptions at once: a full build has about 57M of them (#35).
            rows = np.flatnonzero(exceptions)
            found = np.searchsorted(
                examples.exception_words,
                chunk[rows].astype(examples.exception_words.dtype),
            )
            first = np.asarray(examples.exception_offsets[found], dtype=np.int64)
            stop = np.asarray(examples.exception_offsets[found + 1], dtype=np.int64)
            target_lengths = target_lengths.copy()
            target_hashes[rows] = _range_hashes(
                examples.exception_targets, first, stop - first
            )
            target_lengths[rows] = stop - first
        hashes[start : start + len(chunk)] = (
            context_hashes * _WORD_HASH_CONTEXT
            ^ target_hashes * _WORD_HASH_TARGET
            ^ context_lengths.astype(np.uint64) * _WORD_HASH_CONTEXT_LENGTH
            ^ target_lengths.astype(np.uint64) * _WORD_HASH_TARGET_LENGTH
        )
    return hashes


def unseen_pools(examples: Any) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """The held-out pools with words trained on under the same context removed.

    A held-out word is trained on when a training word has the same context
    ids and the same target ids.  Typed examples are compared the same way:
    their taps are simulated fresh at scoring time, so they never match.
    Returns the two filtered pools and how many examples each pool lost.
    """
    trained = np.flatnonzero(~examples.is_val)
    seen = np.sort(_word_hashes(examples, trained))
    held_out = np.flatnonzero(examples.is_val)
    kept = held_out[~np.isin(_word_hashes(examples, held_out), seen)]

    next_pool = np.asarray(examples.val_next_pool)
    next_keep = np.isin(next_pool, kept.astype(next_pool.dtype))
    typed_pool = np.asarray(examples.val_typed_pool)
    if typed_pool.size:
        typed_keep = np.isin(typed_pool[:, 0], kept.astype(typed_pool.dtype))
    else:
        typed_keep = np.zeros(0, dtype=bool)
    dropped = {
        "next_word": int(next_keep.size - next_keep.sum()),
        "typed": int(typed_keep.size - typed_keep.sum()),
    }
    return next_pool[next_keep], typed_pool[typed_keep], dropped


# Up to this many held-out next words, the pool is listed and shuffled whole,
# as before #35, so the 1% builds' scores stay reproducible.  A bigger pool
# (a full build holds out about 50M words) is drawn from lazily instead.
FULL_SHUFFLE_LIMIT = 4_000_000
# Bump when ``_word_hashes`` changes, so an old saved file is not reused.
TRAINING_HASHES_VERSION = 1
# Training words hashed per block while the sorted file is built.
_TRAINING_HASH_BLOCK = 4_000_000
# Held-out candidates drawn and checked at once on the lazy path.
_DRAW_BLOCK = 4096
# The lazy path stops drawing after this many candidates per word asked for,
# so a pool that --unseen-only or the plain-word check almost empties is not
# scanned whole; it then scores the words it found.
_DRAW_LIMIT_PER_WORD = 100


def training_hashes(
    examples: Any, directory: Path | None = None, log: Any = print
) -> np.ndarray:
    """The sorted hashes of every training word, for ``--unseen-only``.

    With ``directory`` (the run's examples cache), they are computed once,
    saved there and memory-mapped after that; a full build's file is about
    7.6 GB.  The name records the context length, because the hashes depend
    on it and the cache key does not.  Without a directory they are computed
    in memory, which suits small builds.
    """
    name = (
        f"training-hashes-c{int(examples.max_context_tokens)}"
        f"-v{TRAINING_HASHES_VERSION}.npy"
    )
    if directory is not None and (directory / name).is_file():
        return np.load(directory / name, mmap_mode="r")
    count = int(examples.training_word_count)
    temporary = None
    if directory is not None:
        _remove_dead_temporaries(directory, name)
        needed = count * np.dtype(np.uint64).itemsize + (64 << 20)
        free = shutil.disk_usage(directory).free
        if free < needed:
            # A memory-mapped write past a full disk is a SIGBUS that no
            # cleanup can catch, so check first.
            raise OSError(
                f"training-word hashes need {needed / 1e9:.1f} GB in {directory}, "
                f"{free / 1e9:.1f} GB free"
            )
        temporary = directory / f"{name}.tmp-{os.getpid()}"
    started = time.monotonic()
    try:
        if temporary is None:
            out = np.empty(count, dtype=np.uint64)
        else:
            out = np.lib.format.open_memmap(
                temporary, mode="w+", dtype=np.uint64, shape=(count,)
            )
        position = 0
        for start in range(0, int(examples.word_count), _TRAINING_HASH_BLOCK):
            is_val = np.asarray(examples.is_val[start : start + _TRAINING_HASH_BLOCK])
            words = start + np.flatnonzero(~is_val)
            out[position : position + words.size] = _word_hashes(examples, words)
            position += words.size
        if position != count:
            raise RuntimeError(f"hashed {position} training words, expected {count}")
        out.sort()
        if temporary is None:
            return out
        out.flush()
        del out
        os.replace(temporary, directory / name)
    except BaseException:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise
    log(f"saved {count:,} training-word hashes to {directory / name} in {time.monotonic() - started:.0f}s")
    return np.load(directory / name, mmap_mode="r")


def _remove_dead_temporaries(directory: Path, name: str) -> None:
    """Delete half-written hash files whose writer is gone (killed, or out of
    memory), so they don't pile up at 7.6 GB each on a full build."""
    for path in directory.glob(f"{name}.tmp-*"):
        match = re.fullmatch(re.escape(name) + r"\.tmp-(\d+)", path.name)
        if match is None:
            continue
        try:
            os.kill(int(match.group(1)), 0)
        except ProcessLookupError:
            path.unlink(missing_ok=True)
        except PermissionError:
            pass  # another user's live process


def _lazy_order(size: int, rng: random.Random, limit: int):
    """Up to ``limit`` pool positions in random order, without listing the pool."""
    drawn: set[int] = set()
    while len(drawn) < min(size, limit):
        position = rng.randrange(size)
        if position not in drawn:
            drawn.add(position)
            yield position


def evaluate_checkpoint(
    model: KeyboardModel,
    tokenizer: TokenizerInfo,
    examples: Any,
    layout: Layout,
    tap_config: TapConfig,
    device: torch.device,
    words: int = 1000,
    seed: int = 0,
    batch: int = 64,
    show: int = 5,
    max_word_tokens: int = 12,
    bfloat16: bool | None = None,
    unseen_only: bool = False,
    hash_dir: Path | None = None,
    search: WordSearch | None = None,
    progress: bool = False,
) -> dict[str, Any]:
    """Score next word, typo fix per level and half-word completion.

    ``hash_dir`` is where ``--unseen-only`` keeps the training-word hashes on
    a big pool (see ``training_hashes``).  ``search`` replaces the PyTorch
    search, e.g. with ``llama_backend.LlamaWordSearch`` to score a GGUF file;
    the words, prompts and taps are the same either way.  ``progress`` prints
    a line to stderr after each batch with the words done and the time left.
    """
    next_pool = examples.val_next_pool
    if next_pool.size == 0:
        raise ValueError("the run has no held-out words to score (val_fraction is 0?)")
    rng = random.Random(seed)

    def eligible(word: int) -> str | None:
        text = tokenizer.decode(examples.target(word).tolist()).strip()
        letters = sum(1 for char in text if char.isalpha())
        if letters >= 2 and text.isascii() and all(c.isalpha() or c == "'" for c in text):
            return text
        return None

    chosen: list[tuple[int, str]] = []
    if next_pool.size <= FULL_SHUFFLE_LIMIT:
        draw = "full-shuffle"
        dropped: dict[str, int | None] = {"next_word": 0, "typed": 0}
        pool_array = np.asarray(next_pool)
        drawn = int(pool_array.size)
        if unseen_only:
            pool_array, _typed_pool, dropped = unseen_pools(examples)
            if pool_array.size == 0:
                raise ValueError("the run has no held-out words to score (val_fraction is 0?)")
        pool = [int(w) for w in pool_array]
        rng.shuffle(pool)
        for word in pool:
            text = eligible(word)
            if text is not None:
                chosen.append((word, text))
            if len(chosen) >= words:
                break
    else:
        # Draw positions one block at a time and check only those, so the
        # cost follows the words scored, not the size of the build (#35).
        # Only drawn next words are checked against training, so the typed
        # pool's count is not known here.
        draw = "lazy"
        dropped = {"next_word": 0, "typed": None}
        drawn = 0
        seen = training_hashes(examples, hash_dir) if unseen_only else None
        order = _lazy_order(
            int(next_pool.size), rng, limit=max(_DRAW_BLOCK, words * _DRAW_LIMIT_PER_WORD)
        )
        while len(chosen) < words:
            positions = [position for _, position in zip(range(_DRAW_BLOCK), order)]
            if not positions:
                break
            block = np.asarray(next_pool[np.asarray(positions, dtype=np.int64)], dtype=np.int64)
            drawn += block.size
            if seen is not None:
                hashes = _word_hashes(examples, block)
                found = np.searchsorted(seen, hashes)
                inside = found < seen.size
                trained = np.zeros(block.size, dtype=bool)
                trained[inside] = np.asarray(seen[found[inside]]) == hashes[inside]
                dropped["next_word"] += int(trained.sum())
                block = block[~trained]
            for word in block.tolist():
                text = eligible(word)
                if text is not None:
                    chosen.append((word, text))
                if len(chosen) >= words:
                    break
        if not chosen:
            raise ValueError(
                f"the run has no held-out words to score: none of {drawn:,} drawn "
                f"was a plain word{' never trained on' if unseen_only else ''}"
            )
    if search is None:
        search = WordSearch(model, tokenizer, device, max_word_tokens=max_word_tokens, bfloat16=bfloat16)
    targets = [text for _, text in chosen]

    # Next word, one typo pass per level, and the half-word pass.
    total = len(chosen) * (len(tap_config.levels) + 2)
    done = 0
    started = time.monotonic()

    def run(prompts: list[Prompt]) -> list[list[str]]:
        nonlocal done
        out: list[list[str]] = []
        for start in range(0, len(prompts), batch):
            out.extend(search.words(prompts[start : start + batch]))
            done += len(prompts[start : start + batch])
            if progress:
                elapsed = time.monotonic() - started
                left = elapsed / done * (total - done)
                print(
                    f"{done}/{total} searches, {elapsed / 60:.1f} min in, about {left / 60:.0f} min left",
                    file=sys.stderr, flush=True,
                )
        return out

    max_taps = getattr(examples, "max_taps", None)

    def tapped(text: str, level_name: str, half: bool, stream: random.Random) -> tuple[np.ndarray, np.ndarray]:
        taps = simulate_word(text, layout, tap_config.level(level_name), stream).taps
        if half:
            taps = taps[: max(1, len(taps) // 2)]
        if max_taps is not None:
            # Training examples and the app send at most max_taps taps (#33).
            taps = taps[:max_taps]
        return blend_tap_tokens(taps, layout, tap_config, tokenizer)

    report: dict[str, Any] = {
        "words": len(chosen),
        "seed": seed,
        "unseen_only": unseen_only,
        "draw": draw,
        # Held-out next words the dropped count is out of: the whole pool on
        # the full shuffle, the drawn blocks on the lazy path.
        "drawn": drawn,
        "dropped": dropped,
    }
    examples_out: dict[str, list[dict[str, Any]]] = {}

    prompts = [make_prompt(tokenizer, examples.context(word)) for word, _ in chosen]
    guesses = run(prompts)
    report["next_word"] = _rates(guesses, targets)
    examples_out["next_word"] = [
        {"context": tokenizer.decode(examples.context(w).tolist())[-60:], "target": t, "guesses": g}
        for (w, t), g in list(zip(chosen, guesses))[:show]
    ]

    report["typo"] = {}
    for level in tap_config.levels:
        stream = random.Random(f"{seed}-{level.name}")
        prompts = []
        for word, text in chosen:
            rows, weights = tapped(text, level.name, False, stream)
            prompts.append(make_prompt(tokenizer, examples.context(word), rows, weights))
        guesses = run(prompts)
        report["typo"][level.name] = _rates(guesses, targets)
        examples_out[f"typo_{level.name}"] = [
            {"target": t, "guesses": g} for t, g in list(zip(targets, guesses))[:show]
        ]

    stream = random.Random(f"{seed}-half")
    clean = min(tap_config.levels, key=lambda level: level.scatter_x).name
    prompts = []
    for word, text in chosen:
        rows, weights = tapped(text, clean, True, stream)
        prompts.append(make_prompt(tokenizer, examples.context(word), rows, weights))
    guesses = run(prompts)
    report["completion_half"] = _rates(guesses, targets)
    report["completion_half"]["level"] = clean
    examples_out["completion_half"] = [
        {"target": t, "guesses": g} for t, g in list(zip(targets, guesses))[:show]
    ]
    report["examples"] = examples_out
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--words", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--gguf", type=Path, default=None, help="the GGUF to time with llama-bench, and to score with --backend llama (default: the run's own)")
    parser.add_argument(
        "--backend",
        choices=("torch", "llama"),
        default="torch",
        help="score the checkpoint in PyTorch, or the GGUF file through llama.cpp with taps as blended letter embeddings",
    )
    parser.add_argument("--threads", type=int, default=None, help="llama.cpp threads for --backend llama")
    parser.add_argument(
        "--unseen-only",
        action="store_true",
        help="drop held-out words whose context and target ids also appeared in training",
    )
    return parser.parse_args(argv)


@dataclass
class LoadedRun:
    model: KeyboardModel
    tokenizer: TokenizerInfo
    examples: Any
    layout: Layout
    tap_config: TapConfig
    checkpoint: Path
    max_word_tokens: int = 12
    bfloat16: bool = True
    # The examples cache this run's build loads from, if any; --unseen-only
    # keeps its training-word hashes there.
    hash_dir: Path | None = None


def _check_files_unchanged(manifest: dict[str, Any]) -> None:
    """The split and the taps are rebuilt from files on disk; if any changed
    since training, the held-out words or the taps would silently differ."""
    resolved = manifest["config"]["resolved"]
    recorded = {
        "tokenizer": (Path(resolved["tokenizer_path"]) / "tokenizer.model", manifest["tokenizer"]["model_sha256"]),
        "tap config": (Path(resolved["tap_config_path"]), manifest["taps"]["config_sha256"]),
        "layout": (Path(resolved["layout_path"]), manifest["taps"]["layout_sha256"]),
        "data": (Path(resolved["data_path"]) / "manifest.json", manifest["data"]["data"]["manifest_sha256"]),
    }
    changed = [name for name, (path, sha) in recorded.items() if sha256_file(path) != sha]
    if changed:
        raise RuntimeError(f"changed since the run trained: {', '.join(changed)}")


def load_run(run: Path, checkpoint: Path | None = None, device: str = "cpu") -> LoadedRun:
    """A checkpoint with the tokenizer, taps and held-out split it trained with."""
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    _check_files_unchanged(manifest)
    checkpoint = checkpoint or run / "final.pt"
    model, _ = load_model(checkpoint, device)
    resolved = manifest["config"]["resolved"]
    tokenizer = load_tokenizer(resolved["tokenizer_path"])
    layout = load_layout(resolved["layout_path"])
    tap_config = load_tap_config(resolved["tap_config_path"])
    # Rebuilding with the run's own settings and seed gives the same split, so
    # the validation words are ones the model never trained on.  Runs trained
    # before the split moved to text hashes have no ``split_rule``; they held
    # out every val_every-th document by position, so score them on that split
    # rather than the new one, which would hold out documents they trained on.
    split_rule = manifest["data"].get("split_rule", "doc-index")
    cache_settings = dict(
        seed=int(manifest["config"]["raw"]["seed"]),
        max_taps=int(resolved["max_taps"]),
        max_target_tokens=int(resolved["max_target_tokens"]),
        val_fraction=float(resolved["val_fraction"]),
        split_rule=split_rule,
    )
    hash_dir = (
        Path(resolved["data_path"])
        / EXAMPLES_CACHE_DIR
        / examples_cache_key(Path(resolved["data_path"]), tokenizer, **cache_settings)
    )
    examples = load_or_build_examples(
        Path(resolved["data_path"]),
        tokenizer,
        layout,
        tap_config,
        max_context_tokens=int(resolved["context_tokens"]),
        **cache_settings,
    )
    return LoadedRun(
        model, tokenizer, examples, layout, tap_config, checkpoint,
        max_word_tokens=int(resolved["max_target_tokens"]),
        bfloat16=resolved.get("dtype", "bfloat16") == "bfloat16",
        hash_dir=hash_dir if hash_dir.is_dir() else None,
    )


def llama_speed(gguf: Path, threads: int = 4) -> dict[str, Any]:
    """llama.cpp's speed on this machine's CPU for a keyboard-sized request:
    a 40-token prompt, then 4 generated tokens. A phone is slower; this is
    for comparing models, not a phone measurement.

    Batches of 16 tokens keep prompt sizes small; the dev shell's llama.cpp
    is CPU-only, matching the phone.
    """
    tool = shutil.which("llama-bench")
    if tool is None:
        raise RuntimeError("llama-bench is not on PATH; run inside `nix develop`")
    result = subprocess.run(
        [tool, "-m", str(gguf), "-p", "40", "-n", "4", "-t", str(threads), "-r", "10", "-ub", "16", "-o", "json"],
        capture_output=True, text=True, check=True,
    )
    rows = json.loads(result.stdout)
    speed = {"threads": threads}
    for row in rows:
        kind = "prompt" if row.get("n_prompt") else "generate"
        speed[f"{kind}_tokens_per_second"] = round(float(row["avg_ts"]), 1)
        speed[f"{kind}_spread"] = round(float(row.get("stddev_ts", 0.0)), 1)
    if "prompt_tokens_per_second" in speed and "generate_tokens_per_second" in speed:
        speed["ms_per_word"] = round(
            1000 * (40 / speed["prompt_tokens_per_second"] + 3 / speed["generate_tokens_per_second"]), 1
        )
    return speed


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    loaded = load_run(args.run, args.checkpoint, args.device)
    gguf = args.gguf or next(iter(sorted((args.run / "gguf").glob("model-q*.gguf"))), None)
    search = None
    if args.backend == "llama":
        from .llama_backend import LlamaRunner, LlamaWordSearch, load_letter_embeddings

        if gguf is None or not gguf.is_file():
            raise FileNotFoundError("--backend llama needs a GGUF file: pass --gguf or export the run")
        letters = load_letter_embeddings(gguf.parent, loaded.tokenizer.letter_token_ids)
        # The search's own PyTorch work is tiny; its default thread pool only
        # fights llama.cpp (and any other scoring run) for the cores.
        torch.set_num_threads(args.threads or 1)
        search = LlamaWordSearch(
            LlamaRunner(gguf, threads=args.threads), loaded.tokenizer, letters,
            max_word_tokens=loaded.max_word_tokens,
        )
    started = time.monotonic()
    report = evaluate_checkpoint(
        loaded.model, loaded.tokenizer, loaded.examples, loaded.layout, loaded.tap_config,
        torch.device(args.device), args.words, args.seed,
        max_word_tokens=loaded.max_word_tokens, bfloat16=loaded.bfloat16,
        unseen_only=args.unseen_only, hash_dir=loaded.hash_dir, search=search, progress=True,
    )
    report["checkpoint"] = str(loaded.checkpoint)
    report["backend"] = args.backend
    report["seconds"] = round(time.monotonic() - started, 1)
    if args.backend == "llama":
        report["scored_gguf"] = str(gguf)
    if gguf is not None and gguf.is_file() and shutil.which("llama-bench"):
        report["llama_cpp_speed"] = llama_speed(gguf)
        report["llama_cpp_speed"]["gguf"] = str(gguf)
    output = args.output or args.run / "evaluation.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = {key: value for key, value in report.items() if key != "examples"}
    json.dump(summary, sys.stdout, indent=2)
    print(f"\nwritten: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
