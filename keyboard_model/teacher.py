"""SmolLM2-135M as a teacher for next words, worked out once ahead of time.

For a fixed sample of next-word training contexts, SmolLM2 reads the context
and gives the probability of each whole word that is a single SmolLM2 token
(a space, then letters, as in " the"), times the chance the word ends there
rather than carrying on ("H" in "Harold"). The likeliest ``top`` that our own
tokenizer can spell within the run's word limit are kept, with SmolLM2's
probabilities. Training then pulls our model's spread over those words
towards SmolLM2's (see ``teacher_loss``).

Words SmolLM2 splits into several tokens ("don't", rare words) are left out:
nearly every likely next word is one token, and this needs one SmolLM2 pass
per context instead of a search. The teacher sees only text, never taps, so
it is used for next-word examples only.

    python -m keyboard_model.teacher --data data/open-30-scale-0.01 \\
        --output data/open-30-scale-0.01/teacher
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .data import (
    EXAMPLES_FORMAT,
    IGNORE_INDEX,
    SPLIT_RULE,
    Examples,
    TokenizerInfo,
    TrainingExample,
    load_or_build_examples,
    load_tokenizer,
)
from .manifest import sha256_file, write_manifest
from .taps import WORD_RE, load_layout, load_tap_config

TEACHER = "HuggingFaceTB/SmolLM2-135M"  # Apache-2.0
TEACHER_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
CACHE_FILE = "teacher.npz"


def word_token_ids(hf_tokenizer: Any) -> tuple[np.ndarray, list[str]]:
    """SmolLM2 tokens that are a space followed by one whole word."""
    ids: list[int] = []
    words: list[str] = []
    for token_id in range(len(hf_tokenizer)):
        text = hf_tokenizer.decode([token_id])
        if text.startswith(" ") and WORD_RE.fullmatch(text[1:]):
            ids.append(token_id)
            words.append(text[1:])
    return np.asarray(ids, dtype=np.int64), words


def our_spelling(tokenizer: TokenizerInfo, word: str, max_target_tokens: int) -> list[int] | None:
    """Our pieces for ``word``, or None if training could never target it."""
    ids = tokenizer.encode(word)
    if not ids or len(ids) > max_target_tokens or tokenizer.decode(ids) != word:
        return None
    return ids


def continuation_mask(hf_tokenizer: Any) -> torch.Tensor:
    """SmolLM2 tokens that carry on a word (no space first: "ing", "'t", "2")."""
    mask = torch.zeros(len(hf_tokenizer), dtype=torch.bool)
    for token_id in range(len(hf_tokenizer)):
        text = hf_tokenizer.decode([token_id])
        mask[token_id] = bool(text) and (text[0].isalnum() or text[0] == "'")
    return mask


@torch.no_grad()
def teacher_probabilities(
    model: Any,
    hf_tokenizer: Any,
    contexts: Sequence[str],
    word_ids: torch.Tensor,
    device: torch.device,
    top: int,
    continues: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """For each context: the ``top`` likeliest whole words, as (indices into
    ``word_ids``, probabilities), best first.

    A word's probability is its token's probability times the chance that
    the word ends there: " H" is often only the start of "Harold", so one
    more step from the cached state asks how likely the next token is to
    carry the word on, and that share is taken off.
    """
    encoded = hf_tokenizer(list(contexts), return_tensors="pt", padding=True).to(device)
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    # Left padding: number each row's real tokens from 0, so a context gets
    # the same positions whatever it is batched with.
    prompt_positions = (encoded["attention_mask"].cumsum(-1) - 1).clamp_min(0)
    with autocast:
        out = model(**encoded, position_ids=prompt_positions, use_cache=True)
    probs = out.logits[:, -1].float().softmax(-1)[:, word_ids]
    first, indices = probs.topk(top, dim=-1)
    if continues is None:
        return indices.cpu(), first.cpu()

    cache = out.past_key_values
    cache.batch_repeat_interleave(top)
    mask = encoded["attention_mask"].repeat_interleave(top, dim=0)
    positions = mask.sum(-1, keepdim=True)  # the position after the row's last real token
    mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=-1)
    with autocast:
        step = model(
            input_ids=word_ids[indices].reshape(-1, 1),
            attention_mask=mask,
            position_ids=positions,
            past_key_values=cache,
            use_cache=False,
        )
    carry_on = step.logits[:, -1].float().softmax(-1)[:, continues.to(device)].sum(-1)
    whole = first * (1.0 - carry_on).clamp_min(0.0).view_as(first)
    whole, order = whole.sort(dim=-1, descending=True)
    return indices.gather(1, order).cpu(), whole.cpu()


def build_teacher_cache(
    examples: Examples,
    tokenizer: TokenizerInfo,
    output: Path,
    model: Any,
    hf_tokenizer: Any,
    device: torch.device,
    contexts: int,
    top: int,
    max_target_tokens: int,
    seed: int,
    batch: int = 128,
    record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    rng = np.random.default_rng(seed)
    want = min(contexts, examples.training_word_count)
    if examples.training_word_count <= max(want * 8, 1_000_000):
        # A small build can afford the index array; replace=False keeps the
        # cache to one row per context.
        pool = np.flatnonzero(~examples.is_val)
        chosen = np.sort(rng.choice(pool, size=want, replace=False))
    else:
        # A full build's index array would be gigabytes.  Draw words and drop
        # the held-out ones; duplicates in a sample this large are negligible
        # and np.unique removes them.
        parts: list[np.ndarray] = []
        chosen = np.zeros(0, dtype=np.int64)
        while chosen.size < want:
            need = want - chosen.size
            candidates = rng.integers(0, examples.word_count, size=need * 2 + 16)
            candidates = candidates[~examples.is_val[candidates]]
            parts.append(candidates)
            chosen = np.unique(np.concatenate(parts))[:want]
        chosen = np.sort(chosen)
    texts = [tokenizer.decode(examples.context(int(w)).tolist()) for w in chosen]
    keep = np.asarray([bool(text.strip()) for text in texts])
    chosen = chosen[keep]
    texts = [text for text, ok in zip(texts, keep) if ok]

    ids, words = word_token_ids(hf_tokenizer)
    word_ids = torch.as_tensor(ids, device=device)
    continues = continuation_mask(hf_tokenizer)
    spellings: dict[int, list[int] | None] = {}

    probs = np.zeros((len(chosen), top), dtype=np.float32)
    cand_flat: list[int] = []
    cand_offsets = [0]
    covered = 0.0
    # Ask for more than ``top`` so words our tokenizer can't target can be
    # skipped without leaving gaps.
    ask = min(len(ids), top * 3)
    for start in range(0, len(texts), batch):
        indices, values = teacher_probabilities(
            model, hf_tokenizer, texts[start : start + batch], word_ids, device, ask, continues
        )
        for row in range(indices.shape[0]):
            slot = 0
            for index, value in zip(indices[row].tolist(), values[row].tolist()):
                if slot == top:
                    break
                if index not in spellings:
                    spellings[index] = our_spelling(tokenizer, words[index], max_target_tokens)
                spelled = spellings[index]
                if spelled is None:
                    continue
                cand_flat.extend(spelled)
                cand_offsets.append(len(cand_flat))
                probs[start + row, slot] = value
                slot += 1
            for _ in range(slot, top):  # empty slots: no pieces, probability 0
                cand_offsets.append(len(cand_flat))
            covered += float(probs[start + row].sum())
        if start // batch % 50 == 0:
            print(f"  {start + indices.shape[0]:,} / {len(texts):,} contexts", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    np.savez(
        output / CACHE_FILE,
        words=chosen,
        probs=probs,
        cand_ids=np.asarray(cand_flat, dtype=np.int32),
        cand_offsets=np.asarray(cand_offsets, dtype=np.int64),
    )
    manifest = {
        "schema": 1,
        "teacher": TEACHER,
        "teacher_revision": TEACHER_REVISION,
        "contexts": int(len(chosen)),
        "top": top,
        "seed": seed,
        "single_token_words": int(len(ids)),
        "mean_probability_covered": round(covered / max(1, len(chosen)), 4),
        "seconds": round(time.monotonic() - started, 1),
        "cache_sha256": sha256_file(output / CACHE_FILE),
        **(record or {}),
    }
    write_manifest(output / "manifest.json", manifest)
    return manifest


@dataclass
class TeacherCache:
    """Teacher words for some next-word training examples."""

    rows: dict[int, int]  # word index -> row
    probs: np.ndarray  # float32 [n, top]
    cand_ids: np.ndarray
    cand_offsets: np.ndarray
    top: int
    sha256: str

    def candidates(self, word: int) -> tuple[list[np.ndarray], np.ndarray] | None:
        row = self.rows.get(word)
        if row is None:
            return None
        base = row * self.top
        spelled = [
            self.cand_ids[self.cand_offsets[base + slot] : self.cand_offsets[base + slot + 1]]
            for slot in range(self.top)
        ]
        return spelled, self.probs[row]


def load_teacher_cache(path: Path, examples: Examples, record: dict[str, Any]) -> TeacherCache:
    """Load a cache, checking it was built for this data, tokenizer and split."""
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    for key, value in record.items():
        if manifest.get(key) != value:
            raise RuntimeError(
                f"the teacher cache at {path} was built with {key}={manifest.get(key)!r}, "
                f"this run has {value!r}; rebuild it with keyboard_model.teacher"
            )
    if sha256_file(path / CACHE_FILE) != manifest["cache_sha256"]:
        raise RuntimeError(f"{path / CACHE_FILE} changed since it was built")
    data = np.load(path / CACHE_FILE)
    words = data["words"]
    if len(words) and bool(examples.is_val[words].any()):
        raise RuntimeError("the teacher cache holds held-out words")
    return TeacherCache(
        rows={int(word): row for row, word in enumerate(words.tolist())},
        probs=data["probs"],
        cand_ids=data["cand_ids"],
        cand_offsets=data["cand_offsets"],
        top=int(manifest["top"]),
        sha256=manifest["cache_sha256"],
    )


def cache_record(
    data_path: Path, tokenizer: TokenizerInfo, seed: int, context_tokens: int,
    max_taps: int, max_target_tokens: int, val_fraction: float,
) -> dict[str, Any]:
    """What a cache must match: the same examples, split and tokenizer."""
    return {
        "data_manifest_sha256": sha256_file(data_path / "manifest.json"),
        "tokenizer_sha256": tokenizer.model_sha256,
        "examples_format": EXAMPLES_FORMAT,
        "split_rule": SPLIT_RULE,
        "split_seed": seed,
        "context_tokens": context_tokens,
        "max_taps": max_taps,
        "max_target_tokens": max_target_tokens,
        "val_fraction": val_fraction,
    }


def candidate_rows(
    examples: Examples, tokenizer: TokenizerInfo, word: int, spelled: Sequence[np.ndarray]
) -> list[TrainingExample | None]:
    """One next-word example per teacher word (None for an empty slot)."""
    prompt = (tokenizer.bos_id, *examples.context(word).tolist(), tokenizer.typed_start_id, tokenizer.typed_end_id)
    rows: list[TrainingExample | None] = []
    for ids in spelled:
        if len(ids) == 0:
            rows.append(None)
            continue
        target = (*ids.tolist(), tokenizer.eos_id)
        rows.append(
            TrainingExample(
                input_ids=prompt + target,
                labels=(IGNORE_INDEX,) * len(prompt) + target,
                tap_ids=(), tap_weights=(), tap_positions=(),
            )
        )
    return rows


def teacher_loss(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """KL(teacher || student) over each group's teacher words plus one more
    outcome, "any other word".

    ``student``: [groups, top] log probabilities of each whole word under our
    model, -inf for empty slots. ``teacher``: [groups, top] SmolLM2
    probabilities, 0 for empty slots. Nothing is renormalised, so where
    SmolLM2 is unsure (its words share little probability) the pull is weak,
    and where it is sure the pull is strong.
    """
    present = teacher > 0
    teacher_rest = (1.0 - teacher.sum(-1)).clamp_min(1e-6)
    student_words = student.masked_fill(~present, float("-inf"))
    student_rest = torch.log1p(-student_words.exp().sum(-1).clamp_max(1.0 - 1e-6))
    words = torch.where(
        present,
        teacher * (teacher.clamp_min(1e-12).log() - student_words),
        torch.zeros_like(teacher),
    ).sum(-1)
    rest = teacher_rest * (teacher_rest.log() - student_rest)
    return (words + rest).mean()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None, help="the training config (default: configs/train.toml)")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contexts", type=int, default=2_000_000)
    parser.add_argument("--top", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0, help="which contexts are sampled")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .train import DEFAULT_CONFIG, ROOT, load_run_config

    args = parse_args(argv)
    config = load_run_config(args.config or DEFAULT_CONFIG)
    data_path = config.data_path
    if args.data is not None:
        data_path = args.data if args.data.is_absolute() else (ROOT / args.data).resolve()
    tokenizer = load_tokenizer(config.tokenizer_path)
    examples = load_or_build_examples(
        data_path, tokenizer, load_layout(config.layout_path), load_tap_config(config.tap_config_path),
        seed=config.seed, max_context_tokens=config.context_tokens, max_taps=config.max_taps,
        max_target_tokens=config.max_target_tokens, val_fraction=config.val_fraction,
    )
    device = torch.device(args.device)
    hf_tokenizer = AutoTokenizer.from_pretrained(TEACHER, revision=TEACHER_REVISION)
    hf_tokenizer.padding_side = "left"
    if hf_tokenizer.pad_token is None:
        hf_tokenizer.pad_token = hf_tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(TEACHER, revision=TEACHER_REVISION).to(device).eval()
    record = cache_record(
        data_path, tokenizer, config.seed, config.context_tokens, config.max_taps,
        config.max_target_tokens, config.val_fraction,
    )
    manifest = build_teacher_cache(
        examples, tokenizer, args.output, model, hf_tokenizer, device,
        contexts=args.contexts, top=args.top, max_target_tokens=config.max_target_tokens,
        seed=args.seed, batch=args.batch, record=record,
    )
    json.dump(manifest, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
