"""Read a trained checkpoint and show next words and typo corrections.

This is the PyTorch side of the GGUF check: the same weights, with taps fed as
blended letter embeddings.  llama-cli can check the GGUF's next words, but its
command line cannot inject embeddings, so the typo examples are shown here.

    python -m keyboard_model.predict --run runs/smoke
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .data import TokenizerInfo, blend_taps, load_tokenizer
from .model import KeyboardModel, ModelConfig
from .taps import (
    Layout,
    TapConfig,
    WordTaps,
    load_layout,
    load_tap_config,
    simulate_word,
)

NEXT_WORD_PROMPTS = (
    "I'm going to the",
    "The weather is really",
    "Can you send me the",
    "I think we should",
    "She said she would call me",
)

TYPO_WORDS = (
    ("keyboard", "normal", 20261216),
    ("tomorrow", "sloppy", 20261213),
    ("because", "normal", 20261213),
    ("different", "sloppy", 20261213),
    ("message", "normal", 20261213),
)


def load_model(
    checkpoint: str | Path, device: torch.device | str = "cpu"
) -> tuple[KeyboardModel, dict[str, Any]]:
    """Load a training checkpoint and return the model and its payload."""
    device = torch.device(device)
    payload = torch.load(
        Path(checkpoint), map_location="cpu", weights_only=False
    )
    config = ModelConfig(**payload["model_config"])
    model = KeyboardModel(config)
    model.load_state_dict(payload["model"])
    model.to(device)
    model.eval()
    return model, payload


def _special_ids(tokenizer: TokenizerInfo) -> set[int]:
    return {
        tokenizer.unk_id,
        tokenizer.bos_id,
        tokenizer.eos_id,
        tokenizer.pad_id,
        tokenizer.typed_start_id,
        tokenizer.typed_end_id,
    }


def _build_batch(
    tokenizer: TokenizerInfo,
    context: str,
    taps: WordTaps | None = None,
    tap_config: TapConfig | None = None,
    layout: Layout | None = None,
    context_tokens: int | None = None,
    max_taps: int | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    context_ids = tokenizer.encode(context.strip())
    if context_tokens is not None and len(context_ids) > context_tokens:
        context_ids = context_ids[-context_tokens:]
    input_ids = [tokenizer.bos_id, *context_ids]
    tap_ids: list[list[int]] = []
    tap_weights: list[list[float]] = []
    tap_positions: list[int] = []

    # Every request uses the typed-word frame; a next word just has no taps.
    input_ids.append(tokenizer.typed_start_id)
    if taps is not None:
        if tap_config is None or layout is None:
            raise ValueError("tap input needs the tap config and layout")
        tap_list = taps.taps[:max_taps] if max_taps is not None else taps.taps
        start = len(input_ids)
        letters, weights = blend_taps(
            tap_list, layout, tap_config.blend_k, tap_config.blend_temperature
        )
        letter_ids = np.asarray(tokenizer.letter_token_ids, dtype=np.int64)
        for index, (row, row_weights) in enumerate(zip(letters, weights)):
            tap_positions.append(start + index)
            tap_ids.append([int(value) for value in letter_ids[row]])
            tap_weights.append([float(value) for value in row_weights])
        input_ids.extend([0] * len(letters))
    input_ids.append(tokenizer.typed_end_id)

    blend = len(tap_ids[0]) if tap_ids else 1
    taps_count = max(1, len(tap_ids))
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    positions = torch.zeros((1, taps_count), dtype=torch.long, device=device)
    mask = torch.zeros((1, taps_count), dtype=torch.bool, device=device)
    if tap_ids:
        positions[0, : len(tap_ids)] = torch.tensor(
            tap_positions, dtype=torch.long, device=device
        )
        mask[0, : len(tap_ids)] = True
    tap_tensor = torch.zeros((1, taps_count, blend), dtype=torch.long, device=device)
    weight_tensor = torch.zeros(
        (1, taps_count, blend), dtype=torch.float32, device=device
    )
    for index, (row, row_weights) in enumerate(zip(tap_ids, tap_weights)):
        tap_tensor[0, index] = torch.tensor(row, dtype=torch.long, device=device)
        weight_tensor[0, index] = torch.tensor(
            row_weights, dtype=torch.float32, device=device
        )
    return {
        "input_ids": ids,
        "tap_ids": tap_tensor,
        "tap_weights": weight_tensor,
        "tap_positions": positions,
        "tap_mask": mask,
    }


def _forward_logits(model: KeyboardModel, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    with torch.no_grad():
        logits, _ = model(
            batch["input_ids"],
            tap_ids=batch["tap_ids"],
            tap_weights=batch["tap_weights"],
            tap_positions=batch["tap_positions"],
            tap_mask=batch["tap_mask"],
        )
    return logits[0, -1]


def _allowed(tokenizer: TokenizerInfo, token_id: int) -> bool:
    if token_id in _special_ids(tokenizer):
        return False
    piece = tokenizer.processor.id_to_piece(token_id)
    if piece == "▁":
        return False
    if piece.startswith("<") and piece.endswith(">"):
        return False
    return True


def next_word_candidates(
    model: KeyboardModel,
    tokenizer: TokenizerInfo,
    context: str,
    count: int = 3,
    context_tokens: int = 32,
    device: torch.device | str = "cpu",
) -> list[str]:
    """The most likely first pieces of the next word."""
    batch = _build_batch(
        tokenizer, context, context_tokens=context_tokens, device=device
    )
    logits = _forward_logits(model, batch)
    values, indices = torch.topk(logits, k=min(50, logits.numel()))
    found: list[str] = []
    for value, token_id in zip(values.tolist(), indices.tolist()):
        if not _allowed(tokenizer, token_id):
            continue
        piece = tokenizer.processor.id_to_piece(token_id)
        if not piece.startswith("▁"):
            continue
        word = tokenizer.decode([token_id]).strip()
        if not word:
            continue
        found.append(word)
        if len(found) >= count:
            break
    return found


def greedy_word(
    model: KeyboardModel,
    tokenizer: TokenizerInfo,
    context: str,
    taps: WordTaps | None = None,
    tap_config: TapConfig | None = None,
    layout: Layout | None = None,
    max_tokens: int = 8,
    context_tokens: int = 32,
    max_taps: int = 24,
    device: torch.device | str = "cpu",
) -> str:
    """Generate one word, greedily, stopping at the next word's space."""
    batch = _build_batch(
        tokenizer,
        context,
        taps=taps,
        tap_config=tap_config,
        layout=layout,
        context_tokens=context_tokens,
        max_taps=max_taps,
        device=device,
    )
    generated: list[int] = []
    for index in range(max_tokens):
        logits = _forward_logits(model, batch)
        token_id = int(torch.argmax(logits))
        if token_id == tokenizer.eos_id:
            break
        piece = tokenizer.processor.id_to_piece(token_id)
        if index > 0 and piece.startswith("▁"):
            break
        if not _allowed(tokenizer, token_id):
            break
        generated.append(token_id)
        batch["input_ids"] = torch.cat(
            (
                batch["input_ids"],
                torch.tensor([[token_id]], dtype=torch.long, device=batch["input_ids"].device),
            ),
            dim=1,
        )
    return tokenizer.decode(generated).strip()


def typo_example(
    model: KeyboardModel,
    tokenizer: TokenizerInfo,
    layout: Layout,
    tap_config: TapConfig,
    word: str,
    level_name: str,
    seed: int,
    context_tokens: int = 32,
    max_taps: int = 24,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Simulate one word being typed and let the model read it back."""
    level = tap_config.level(level_name)
    taps = simulate_word(word, layout, level, random.Random(seed))
    reading = taps.reading(layout)
    context = ""
    if word in {"keyboard", "tomorrow", "because", "different", "message"}:
        context = "I really like my"
    prediction = greedy_word(
        model,
        tokenizer,
        context,
        taps=taps,
        tap_config=tap_config,
        layout=layout,
        context_tokens=context_tokens,
        max_taps=max_taps,
        device=device,
    )
    return {
        "target": word,
        "level": level_name,
        "reading": reading,
        "errors": [str(error) for error in taps.errors],
        "context": context,
        "prediction": prediction,
    }


def sample(
    run_dir: str | Path,
    checkpoint: str | Path | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Five next-word and five typo examples from one run."""
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if checkpoint is None:
        checkpoint = (
            run_dir / "final.pt" if (run_dir / "final.pt").is_file() else run_dir / "latest.pt"
        )
    model, _payload = load_model(checkpoint, device=device)
    tokenizer_path = manifest["tokenizer"]["path"]
    tokenizer = load_tokenizer(tokenizer_path)
    tap_config = load_tap_config(manifest["taps"]["config_path"])
    layout = load_layout(manifest["taps"]["layout_path"])
    resolved = manifest["config"]["resolved"]
    context_tokens = int(resolved["context_tokens"])
    max_taps = int(resolved["max_taps"])

    next_words = [
        {
            "context": prompt,
            "prediction": greedy_word(
                model,
                tokenizer,
                prompt,
                context_tokens=context_tokens,
                max_taps=max_taps,
                device=device,
            ),
            "candidates": next_word_candidates(
                model,
                tokenizer,
                prompt,
                count=3,
                context_tokens=context_tokens,
                device=device,
            ),
        }
        for prompt in NEXT_WORD_PROMPTS
    ]
    typos = [
        typo_example(
            model,
            tokenizer,
            layout,
            tap_config,
            word,
            level,
            seed=seed,
            context_tokens=context_tokens,
            max_taps=max_taps,
            device=device,
        )
        for word, level, seed in TYPO_WORDS
    ]
    return {
        "checkpoint": str(checkpoint),
        "tokenizer": str(tokenizer_path),
        "next_word": next_words,
        "typo": typos,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    result = sample(args.run, checkpoint=args.checkpoint, device=args.device)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
