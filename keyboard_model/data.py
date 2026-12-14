"""Turn a built mix into keyboard training examples.

Option 2 from issue #8: every word gives one next-word example and, for each
prefix of its simulated taps, one typed-word example.  A typed example is::

    <bos> context <typed_start> tap tap ... <typed_end> word

The taps are blends of the bare letter pieces, so ``<typed_end>`` may follow
any number of taps.  The model learns completion and correction together, and a
batch mixes both kinds of example at the share set in the training config.

    python -m keyboard_model.data --help
"""

from __future__ import annotations

import argparse
import json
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
    load_layout,
    load_tap_config,
    simulate_text,
)

IGNORE_INDEX = -100
SPLIT_RULE = "text-hash"
# ``text-hash`` is the rule training uses now; ``doc-index`` is the older one,
# kept so a run trained before the change can be scored on its own split.
SPLIT_RULES = (SPLIT_RULE, "doc-index")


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
    model_sha256: str

    def encode(self, text: str) -> list[int]:
        return list(self.processor.encode(text))

    def decode(self, ids: Sequence[int]) -> str:
        return self.processor.decode([int(value) for value in ids])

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
    """All words in a build, stored flat to keep a smoke build small."""

    contexts: np.ndarray  # int32, concatenated
    context_offsets: np.ndarray  # int64, one per word plus the end
    targets: np.ndarray  # int32, concatenated
    target_offsets: np.ndarray  # int64, one per word plus the end
    tap_ids: np.ndarray  # int32, [total_taps, blend_k] flattened
    tap_weights: np.ndarray  # float32, same shape as tap_ids
    tap_offsets: np.ndarray  # int64, one per word plus the end (in taps)
    is_val: np.ndarray  # bool, one per word
    next_pool: np.ndarray  # int32 word indices for training
    typed_pool: np.ndarray  # int32 [n, 2]: word index and tap prefix
    val_next_pool: np.ndarray
    val_typed_pool: np.ndarray
    stats: dict[str, Any]

    @property
    def blend_k(self) -> int:
        if self.tap_ids.size == 0:
            return 0
        return int(self.tap_ids.shape[-1])

    @property
    def word_count(self) -> int:
        return int(self.context_offsets.size - 1)

    def context(self, word: int) -> np.ndarray:
        return self.contexts[
            self.context_offsets[word] : self.context_offsets[word + 1]
        ]

    def target(self, word: int) -> np.ndarray:
        return self.targets[self.target_offsets[word] : self.target_offsets[word + 1]]

    def tap_count(self, word: int) -> int:
        return int(self.tap_offsets[word + 1] - self.tap_offsets[word])

    def taps(self, word: int, prefix: int) -> tuple[np.ndarray, np.ndarray]:
        start = int(self.tap_offsets[word])
        stop = start + prefix
        return self.tap_ids[start:stop], self.tap_weights[start:stop]

    def example(
        self,
        tokenizer: TokenizerInfo,
        word: int,
        prefix: int | None = None,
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

        if prefix < 0 or prefix > self.tap_count(word):
            raise ValueError(f"word {word} has no tap prefix {prefix}")
        tap_ids, tap_weights = self.taps(word, prefix)
        start = 1 + len(context) + 1
        input_ids = (
            tokenizer.bos_id,
            *context.tolist(),
            tokenizer.typed_start_id,
            *(0 for _ in range(prefix)),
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
            tap_positions=tuple(range(start, start + prefix)),
        )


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


def _trim_context(text: str, max_chars: int) -> str:
    """Keep the end of the context, starting at a word boundary."""
    if len(text) <= max_chars:
        return text
    window = text[-max_chars:]
    boundary = window.find(" ")
    return window[boundary + 1 :] if boundary >= 0 else window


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
    """Read every word of a build and make its next-word and typed examples.

    ``split_rule`` chooses the held-out documents: ``text-hash`` by content,
    the rule training uses, or ``doc-index`` by position, the rule runs
    trained before #17 used, so their evaluation rebuilds their own split.
    """
    if max_context_tokens < 0 or max_taps < 1 or max_target_tokens < 1:
        raise ValueError("context, tap and target limits must be positive")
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

    context_chars = max(64, max_context_tokens * 8)
    val_every = round(1.0 / val_fraction) if val_fraction > 0 else 0

    context_flat = array("i")
    context_offsets = array("q", [0])
    target_flat = array("i")
    target_offsets = array("q", [0])
    tap_ids_flat = array("i")
    tap_weights_flat = array("f")
    tap_offsets = array("q", [0])
    is_val = array("b")

    documents = 0
    skipped = 0
    llm_words = 0
    total_taps = 0
    last_report = time.monotonic()

    documents_iter = _read_documents(data_dir)
    for doc_index, _record, text in documents_iter:
        documents += 1
        validation = _is_validation(text, doc_index, val_every, split_rule)
        simulation = simulate_text(
            text, layout, tap_config, seed=seed + doc_index
        )
        matches = list(WORD_RE.finditer(text))
        if len(matches) != len(simulation.words):
            raise RuntimeError(
                f"document {doc_index}: {len(matches)} words but "
                f"{len(simulation.words)} simulated words"
            )

        for match, word_taps in zip(matches, simulation.words):
            target_ids = tokenizer.encode(word_taps.target)
            if not target_ids or len(target_ids) > max_target_tokens:
                skipped += 1
                continue
            if tokenizer.decode(target_ids) != word_taps.target:
                skipped += 1
                continue

            context_text = text[: match.start()].rstrip()
            context_ids = tokenizer.encode(_trim_context(context_text, context_chars))
            if len(context_ids) > max_context_tokens:
                context_ids = context_ids[-max_context_tokens:]
            context_flat.extend(context_ids)
            context_offsets.append(len(context_flat))

            target_flat.extend(target_ids)
            target_offsets.append(len(target_flat))

            taps = word_taps.taps[:max_taps]
            if taps:
                letters, weights = blend_taps(
                    taps,
                    layout,
                    tap_config.blend_k,
                    tap_config.blend_temperature,
                )
                letter_ids = np.asarray(tokenizer.letter_token_ids, dtype=np.int64)
                tap_ids = letter_ids[letters]
                tap_ids_flat.extend(int(value) for value in tap_ids.ravel())
                tap_weights_flat.extend(float(value) for value in weights.ravel())
                total_taps += len(taps)
            tap_offsets.append(tap_offsets[-1] + len(taps))

            is_val.append(1 if validation else 0)
            llm_words += 1

        if time.monotonic() - last_report > 10.0:
            print(
                f"  {documents:,} documents, {llm_words:,} words, "
                f"{total_taps:,} taps",
                file=sys.stderr,
                flush=True,
            )
            last_report = time.monotonic()

    contexts = np.asarray(context_flat, dtype=np.int32)
    targets = np.asarray(target_flat, dtype=np.int32)
    tap_ids = np.asarray(tap_ids_flat, dtype=np.int32).reshape(-1, tap_config.blend_k)
    tap_weights = np.asarray(tap_weights_flat, dtype=np.float32).reshape(
        -1, tap_config.blend_k
    )
    context_offsets = np.asarray(context_offsets, dtype=np.int64)
    target_offsets = np.asarray(target_offsets, dtype=np.int64)
    tap_offsets = np.asarray(tap_offsets, dtype=np.int64)
    is_val = np.asarray(is_val, dtype=bool)

    words = llm_words
    all_words = np.arange(words, dtype=np.int32)
    counts = np.diff(tap_offsets).astype(np.int64)
    word_ids = np.repeat(all_words, counts)
    prefix = (
        np.arange(int(counts.sum()), dtype=np.int32)
        - np.repeat(tap_offsets[:-1], counts)
        + 1
    )
    typed_all = np.stack((word_ids, prefix), axis=1).astype(np.int32)

    train_mask = ~is_val
    next_pool = all_words[train_mask]
    typed_pool = typed_all[train_mask[typed_all[:, 0]]]
    val_mask = is_val
    val_next_pool = all_words[val_mask]
    val_typed_pool = typed_all[val_mask[typed_all[:, 0]]]

    # The build is ordered by source and document, so a short run would
    # otherwise see only FineWeb-Edu.  Shuffle the training pools once, with
    # the build's seed, so a smoke run covers the whole mix.
    order = np.random.default_rng(seed)
    next_pool = next_pool[order.permutation(len(next_pool))]
    typed_pool = typed_pool[order.permutation(len(typed_pool))]

    stats = {
        "data": {
            "path": str(data_dir.resolve()),
            "name": manifest.get("name"),
            "scale": manifest.get("scale"),
            "manifest_sha256": manifest_sha256,
            "estimated_tokens": manifest.get("total", {}).get("estimated_tokens"),
            "documents": documents,
        },
        "max_context_tokens": max_context_tokens,
        "max_taps": max_taps,
        "max_target_tokens": max_target_tokens,
        "val_fraction": val_fraction,
        "split_rule": split_rule,
        "words": words,
        "skipped_words": skipped,
        "taps": total_taps,
        "next_examples": int(next_pool.size),
        "typed_examples": int(typed_pool.shape[0]),
        "val_next_examples": int(val_next_pool.size),
        "val_typed_examples": int(val_typed_pool.shape[0]),
        "seconds": round(time.monotonic() - started, 2),
    }
    log(
        f"{documents:,} documents, {words:,} words, "
        f"{total_taps:,} taps, {skipped:,} skipped words in "
        f"{stats['seconds']:.1f}s"
    )
    log(
        f"  train: {len(next_pool):,} next-word, {len(typed_pool):,} typed; "
        f"val: {len(val_next_pool):,} next-word, "
        f"{len(val_typed_pool):,} typed"
    )
    return Examples(
        contexts=contexts,
        context_offsets=context_offsets,
        targets=targets,
        target_offsets=target_offsets,
        tap_ids=tap_ids,
        tap_weights=tap_weights,
        tap_offsets=tap_offsets,
        is_val=is_val,
        next_pool=next_pool,
        typed_pool=typed_pool,
        val_next_pool=val_next_pool,
        val_typed_pool=val_typed_pool,
        stats=stats,
    )


class ExampleSampler:
    """Draw mixed batches from separate next-word and typed pools.

    Each pool is shuffled once per cycle, so every example is seen before any
    is repeated.  The next-word pool is usually much smaller than the typed
    one, so it repeats several times per typed cycle; that is what keeps the
    configured share in every batch.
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
        self.next_pool = (
            examples.val_next_pool if validation else examples.next_pool
        )
        self.typed_pool = (
            examples.val_typed_pool if validation else examples.typed_pool
        )
        if len(self.next_pool) == 0 and len(self.typed_pool) == 0:
            raise ValueError("the build has no examples to sample")
        self.rng = np.random.default_rng(seed)
        self.next_order = self.rng.permutation(len(self.next_pool))
        self.typed_order = self.rng.permutation(len(self.typed_pool))
        self.next_position = 0
        self.typed_position = 0
        self.next_cycles = 0
        self.typed_cycles = 0

    def _next_word(self) -> int:
        if len(self.next_pool) == 0:
            raise IndexError("no next-word examples")
        if self.next_position >= self.next_order.size:
            self.next_order = self.rng.permutation(len(self.next_pool))
            self.next_position = 0
            self.next_cycles += 1
        index = int(self.next_pool[self.next_order[self.next_position]])
        self.next_position += 1
        return index

    def _typed_example(self) -> tuple[int, int]:
        if len(self.typed_pool) == 0:
            raise IndexError("no typed examples")
        if self.typed_position >= self.typed_order.size:
            self.typed_order = self.rng.permutation(len(self.typed_pool))
            self.typed_position = 0
            self.typed_cycles += 1
        word, prefix = self.typed_pool[self.typed_order[self.typed_position]]
        self.typed_position += 1
        return int(word), int(prefix)

    def batch(self, size: int) -> list[tuple[int, int | None]]:
        """Return ``(word, prefix)`` pairs; ``prefix`` is None for next-word."""
        if size < 1:
            raise ValueError("batch size must be positive")
        typed = int(round(size * self.typed_share))
        if len(self.typed_pool) == 0:
            typed = 0
        if len(self.next_pool) == 0:
            typed = size
        typed = min(typed, size)
        items = [(self._typed_example()) for _ in range(typed)]
        items.extend((self._next_word(), None) for _ in range(size - typed))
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
