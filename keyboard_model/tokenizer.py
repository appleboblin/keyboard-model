"""Train the SentencePiece tokenizer on a sample of a built mix.

    python -m keyboard_model.tokenizer --data data/open-30

The model and vocabulary are written next to the build (``tokenizer/`` by
default), with a manifest.  The trainer appends a tiny letter drill so that
every lowercase letter exists both as a bare piece and as a word-initial
(``▁a``) piece; taps are fed in as blends of those letter pieces.  Byte
fallback is on by default, so any character outside the vocabulary (a newline
in the context, or an emoji) is spelled as byte pieces instead of crashing
llama.cpp.
"""

from __future__ import annotations

import argparse
import json
import random
import string
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .manifest import read_manifest, sha256_file, write_manifest

SPECIAL_TOKENS = ["<typed_start>", "<typed_end>", "<swipe>"]
DRILL_REPEATS = 100
DRILL_WIDTH = 20

# Characters that must be in the vocabulary as single pieces.
REQUIRED_CHARS = "".join(
    dict.fromkeys(
        string.ascii_lowercase
        + string.ascii_uppercase
        + string.digits
        + ".,!?;:'\"-()[]{}/\\@#$%&*+=<>_^`|~"
    )
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--vocab-size", type=int, default=16000)
    parser.add_argument(
        "--sample-bytes",
        type=int,
        default=None,
        help="bytes of text to train on (default: the config's tokenizer.sample_bytes)",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--model-type",
        choices=("bpe", "unigram"),
        default="bpe",
    )
    parser.add_argument(
        "--byte-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="spell characters outside the vocabulary as byte pieces (default: on)",
    )
    return parser.parse_args(argv)


def _drill_lines() -> list[str]:
    lines = []
    for letter in string.ascii_lowercase + string.ascii_uppercase:
        line = " ".join([letter] * DRILL_WIDTH)
        lines.extend([line] * DRILL_REPEATS)
    # Every required character must occur, or the BPE trainer asserts on a
    # zero-frequency symbol when required_chars adds it to the seed vocab.
    marks = " ".join(REQUIRED_CHARS)
    lines.extend([marks] * DRILL_REPEATS)
    return lines


def sample_corpus(
    manifest: dict[str, Any],
    data_dir: Path,
    output: Path,
    sample_bytes: int,
    seed: int,
) -> tuple[int, int]:
    """Write a deterministic sample of the mix to ``output``.

    Each source contributes in proportion to its share of the built text, so
    the tokenizer sees the same mix as the model.  A small letter drill is
    appended for the required single-letter pieces.
    """
    total_characters = int(manifest["total"]["characters"])
    if total_characters <= 0:
        raise RuntimeError("the build has no characters")
    target = min(sample_bytes, total_characters)

    documents = 0
    written = 0
    with output.open("w", encoding="utf-8") as handle:
        for source in manifest["sources"]:
            source_characters = int(source["characters"])
            if source_characters <= 0:
                continue
            source_target = max(1, int(target * source_characters / total_characters))
            step = max(1, source_characters // source_target)
            offset = seed % step
            source_written = 0
            index = 0
            for shard in source["shards"]:
                shard_path = data_dir / shard["path"]
                with shard_path.open(encoding="utf-8") as shard_handle:
                    for line in shard_handle:
                        if index % step == offset:
                            record = json.loads(line)
                            text = record["text"]
                            handle.write(text + "\n")
                            source_written += len(text) + 1
                            documents += 1
                            if source_written >= source_target:
                                break
                        index += 1
                if source_written >= source_target:
                    break
            written += source_written

        drill = _drill_lines()
        for line in drill:
            handle.write(line + "\n")
        written += sum(len(line) + 1 for line in drill)

    return written, documents


def _piece_counts(processor: Any) -> dict[str, int]:
    """Count the pieces this repo's training format depends on."""
    pieces = [
        processor.id_to_piece(token_id)
        for token_id in range(processor.get_piece_size())
    ]
    letters = set(string.ascii_lowercase + string.ascii_uppercase)
    return {
        "bytes": sum(
            1
            for piece in pieces
            if len(piece) == 6
            and piece.startswith("<0x")
            and piece.endswith(">")
            and all(char in string.hexdigits for char in piece[3:5])
        ),
        "letters_bare": sum(1 for piece in pieces if len(piece) == 1 and piece in letters),
        "letters_word_initial": sum(
            1
            for piece in pieces
            if len(piece) == 2
            and piece[0] == "▁"
            and piece[1] in string.ascii_lowercase
        ),
        "reserved": sum(1 for piece in pieces if piece in SPECIAL_TOKENS),
    }


def _check_pieces(processor: Any, byte_fallback: bool) -> dict[str, list[str]]:
    missing_letters = []
    for letter in string.ascii_lowercase:
        for piece in (letter, "▁" + letter):
            if processor.piece_to_id(piece) == processor.unk_id():
                missing_letters.append(piece)

    missing_chars = [
        char
        for char in string.digits + ".,!?;:'\"-()[]"
        if processor.piece_to_id(char) == processor.unk_id()
    ]

    missing_specials = [
        token
        for token in SPECIAL_TOKENS
        if processor.piece_to_id(token) == processor.unk_id()
    ]

    missing_bytes = []
    if byte_fallback:
        missing_bytes = [
            f"<0x{value:02X}>"
            for value in range(256)
            if processor.piece_to_id(f"<0x{value:02X}>") == processor.unk_id()
        ]

    return {
        "missing_letters": missing_letters,
        "missing_characters": missing_chars,
        "missing_special_tokens": missing_specials,
        "missing_byte_pieces": missing_bytes,
    }


def train(
    data_dir: Path,
    output: Path | None = None,
    vocab_size: int | None = None,
    sample_bytes: int | None = None,
    seed: int | None = None,
    model_type: str = "bpe",
    byte_fallback: bool = True,
) -> dict[str, Any]:
    import sentencepiece as spm

    data_dir = data_dir.resolve()
    manifest_path = data_dir / "manifest.json"
    manifest = read_manifest(manifest_path)
    output = (output or data_dir / "tokenizer").resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty; choose a new output directory")
    output.mkdir(parents=True, exist_ok=True)

    tokenizer_config = manifest["config"]["data"].get("tokenizer", {})
    vocab_size = int(vocab_size or tokenizer_config.get("vocab_size", 16000))
    sample_bytes = int(
        sample_bytes or tokenizer_config.get("sample_bytes", 100_000_000)
    )
    seed = int(seed if seed is not None else manifest.get("seed", 0))

    started = time.monotonic()
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", suffix=".txt", prefix=".tokenizer-corpus-",
        dir=output.parent, delete=False,
    ) as temp:
        corpus_path = Path(temp.name)

    try:
        written, documents = sample_corpus(
            manifest,
            data_dir=data_dir,
            output=corpus_path,
            sample_bytes=sample_bytes,
            seed=seed,
        )
        spm.SentencePieceTrainer.train(
            input=str(corpus_path),
            model_prefix=str(output / "tokenizer"),
            vocab_size=vocab_size,
            model_type=model_type,
            character_coverage=1.0,
            required_chars=REQUIRED_CHARS,
            user_defined_symbols=SPECIAL_TOKENS,
            hard_vocab_limit=True,
            normalization_rule_name="identity",
            remove_extra_whitespaces=False,
            split_digits=False,
            byte_fallback=byte_fallback,
            minloglevel=2,
        )
    finally:
        corpus_path.unlink(missing_ok=True)

    model_path = output / "tokenizer.model"
    vocab_path = output / "tokenizer.vocab"
    processor = spm.SentencePieceProcessor(model_file=str(model_path))
    checks = _check_pieces(processor, byte_fallback)
    if any(checks.values()):
        raise RuntimeError(f"tokenizer is missing required pieces: {checks}")

    sentence = "Hello, world! It's 2026 and I'm testing the tokenizer."
    round_trip = processor.decode(processor.encode(sentence))
    if round_trip != sentence:
        raise RuntimeError(
            f"sample sentence does not round-trip: {round_trip!r} != {sentence!r}"
        )

    fallback = "hello\nworld 🇬🇧"
    fallback_round_trip = processor.decode(processor.encode(fallback))
    if byte_fallback and fallback_round_trip != fallback:
        raise RuntimeError(
            "a character outside the vocabulary does not round-trip through "
            f"byte fallback: {fallback_round_trip!r} != {fallback!r}"
        )

    piece_counts = _piece_counts(processor)
    tokenizer_manifest = {
        "schema": 1,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "duration_seconds": round(time.monotonic() - started, 2),
        "data": {
            "path": str(data_dir),
            "manifest_sha256": sha256_file(manifest_path),
        },
        "seed": seed,
        "model_type": model_type,
        "byte_fallback": byte_fallback,
        "vocab_size_requested": vocab_size,
        "piece_count": processor.get_piece_size(),
        "piece_counts": piece_counts,
        "sample_bytes": written,
        "sample_documents": documents,
        "drill_lines": len(_drill_lines()),
        "special_tokens": SPECIAL_TOKENS,
        "required_chars": REQUIRED_CHARS,
        "checks": {
            "letters_bare_and_word_initial": True,
            "digits_and_punctuation": True,
            "special_tokens_single_piece": True,
            "sample_round_trip": True,
            "byte_fallback_pieces": byte_fallback,
            "fallback_round_trip": byte_fallback,
        },
        "model_sha256": sha256_file(model_path),
        "vocab_sha256": sha256_file(vocab_path),
    }
    write_manifest(output / "manifest.json", tokenizer_manifest)
    return tokenizer_manifest


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = train(
        args.data,
        output=args.output,
        vocab_size=args.vocab_size,
        sample_bytes=args.sample_bytes,
        seed=args.seed,
        model_type=args.model_type,
        byte_fallback=args.byte_fallback,
    )
    print(
        f"{manifest['piece_count']:,} pieces from "
        f"{manifest['sample_bytes'] / 1_000_000:.1f} MB "
        f"({manifest['sample_documents']:,} documents) in "
        f"{manifest['duration_seconds']:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
