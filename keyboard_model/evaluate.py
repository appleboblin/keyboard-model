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

    python -m keyboard_model.evaluate --run runs/smoke --words 1000
    python -m keyboard_model.evaluate --run runs/smoke --words 1000 --unseen-only
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .data import (
    IGNORE_INDEX,
    TokenizerInfo,
    TrainingExample,
    blend_taps,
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
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.beam = beam
        # One more step than the longest word, for the end token.
        self.max_tokens = max_word_tokens + 1
        # Score in the precision the run trained in: bf16 on the GPU unless
        # the run asked for float32.
        self.bfloat16 = device.type == "cuda" if bfloat16 is None else bfloat16 and device.type == "cuda"
        vocab = model.config.vocab_size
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

    def words(self, prompts: Sequence[Prompt], top: int = 3) -> list[list[str]]:
        """The ``top`` most likely whole words after each prompt."""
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
            sorted(done, key=done.__getitem__, reverse=True)[:top] for done in finished
        ]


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
            # pieces; hash those, and use their real length.
            target_lengths = target_lengths.copy()
            empty = np.zeros(1, dtype=np.int64)
            for position in np.flatnonzero(exceptions):
                target = np.asarray(examples.target(int(chunk[position])), dtype=np.int64)
                target_hashes[position] = _range_hashes(
                    target, empty, np.asarray([target.size], dtype=np.int64)
                )[0]
                target_lengths[position] = target.size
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
    next_keep = np.isin(next_pool, kept)
    typed_pool = np.asarray(examples.val_typed_pool)
    if typed_pool.size:
        typed_keep = np.isin(typed_pool[:, 0], kept)
    else:
        typed_keep = np.zeros(0, dtype=bool)
    dropped = {
        "next_word": int(next_keep.size - next_keep.sum()),
        "typed": int(typed_keep.size - typed_keep.sum()),
    }
    return next_pool[next_keep], typed_pool[typed_keep], dropped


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
) -> dict[str, Any]:
    """Score next word, typo fix per level and half-word completion."""
    next_pool = np.asarray(examples.val_next_pool)
    dropped = {"next_word": 0, "typed": 0}
    if unseen_only:
        next_pool, _typed_pool, dropped = unseen_pools(examples)
    if next_pool.size == 0:
        raise ValueError("the run has no held-out words to score (val_fraction is 0?)")
    search = WordSearch(model, tokenizer, device, max_word_tokens=max_word_tokens, bfloat16=bfloat16)
    rng = random.Random(seed)
    pool = [int(w) for w in next_pool]
    rng.shuffle(pool)
    chosen: list[tuple[int, str]] = []
    for word in pool:
        text = tokenizer.decode(examples.target(word).tolist()).strip()
        letters = sum(1 for char in text if char.isalpha())
        if letters >= 2 and text.isascii() and all(c.isalpha() or c == "'" for c in text):
            chosen.append((word, text))
        if len(chosen) >= words:
            break
    targets = [text for _, text in chosen]

    def run(prompts: list[Prompt]) -> list[list[str]]:
        out: list[list[str]] = []
        for start in range(0, len(prompts), batch):
            out.extend(search.words(prompts[start : start + batch]))
        return out

    def tapped(text: str, level_name: str, half: bool, stream: random.Random) -> tuple[np.ndarray, np.ndarray]:
        taps = simulate_word(text, layout, tap_config.level(level_name), stream).taps
        if half:
            taps = taps[: max(1, len(taps) // 2)]
        return blend_taps(taps, layout, tap_config.blend_k, tap_config.blend_temperature)

    letter_ids = np.asarray(tokenizer.letter_token_ids, dtype=np.int64)
    report: dict[str, Any] = {
        "words": len(chosen),
        "seed": seed,
        "unseen_only": unseen_only,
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
            prompts.append(make_prompt(tokenizer, examples.context(word), letter_ids[rows], weights))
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
        prompts.append(make_prompt(tokenizer, examples.context(word), letter_ids[rows], weights))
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
    parser.add_argument("--gguf", type=Path, default=None, help="time this GGUF with llama-bench (default: the run's own)")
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
    examples = load_or_build_examples(
        Path(resolved["data_path"]),
        tokenizer,
        layout,
        tap_config,
        seed=int(manifest["config"]["raw"]["seed"]),
        max_context_tokens=int(resolved["context_tokens"]),
        max_taps=int(resolved["max_taps"]),
        max_target_tokens=int(resolved["max_target_tokens"]),
        val_fraction=float(resolved["val_fraction"]),
        split_rule=split_rule,
    )
    return LoadedRun(
        model, tokenizer, examples, layout, tap_config, checkpoint,
        max_word_tokens=int(resolved["max_target_tokens"]),
        bfloat16=resolved.get("dtype", "bfloat16") == "bfloat16",
    )


def llama_speed(gguf: Path, threads: int = 4) -> dict[str, Any]:
    """llama.cpp's speed on this machine's CPU for a keyboard-sized request:
    a 40-token prompt, then 4 generated tokens. A phone is slower; this is
    for comparing models, not a phone measurement.

    Batches of 16 tokens keep llama.cpp on its own CPU code: from 32 tokens
    up, this build hands the prompt to BLAS, which is about 80 times slower
    for prompts this short.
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
    report = evaluate_checkpoint(
        loaded.model, loaded.tokenizer, loaded.examples, loaded.layout, loaded.tap_config,
        torch.device(args.device), args.words, args.seed,
        max_word_tokens=loaded.max_word_tokens, bfloat16=loaded.bfloat16,
        unseen_only=args.unseen_only,
    )
    report["checkpoint"] = str(loaded.checkpoint)
    gguf = args.gguf or next(iter(sorted((args.run / "gguf").glob("model-q*.gguf"))), None)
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
