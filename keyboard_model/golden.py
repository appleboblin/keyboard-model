"""Export reference cases for the app's own model code.

The app runs the model with its own tokenizer call, prompt builder, tap
blending and word search.  These cases give that code known answers from the
Python pipeline that scored the exported GGUF (appleboblin/keyboard-model#40):

    python -m keyboard_model.golden --run runs/full-6h \
        --output runs/full-6h/golden/golden.json

Each case stores the context text and its last at most 32 token ids, the taps
as layout coordinates plus the blended letter token ids and weights, the full
prompt, and the top three words with their beam log-scores from
``LlamaWordSearch``.  The file also records the model's beam width and word
piece cap, the GGUF's sha256 and the letter file's sha256.

Every case's context text is tokenized with both SentencePiece and llama.cpp's
``llama_tokenize``; generation stops with an error if they disagree on any
piece, so the app can use llama.cpp's tokenizer without SentencePiece.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from .data import (
    Examples,
    TokenizerInfo,
    blend_tap_tokens,
    load_or_build_examples,
    load_tokenizer,
)
from .evaluate import (
    FULL_SHUFFLE_LIMIT,
    Prompt,
    _check_files_unchanged,
    make_prompt,
)
from .llama_backend import (
    LETTERS_NAME,
    LlamaRunner,
    LlamaWordSearch,
    load_letter_embeddings,
)
from .manifest import sha256_file
from .taps import (
    Layout,
    Tap,
    TapConfig,
    load_layout,
    load_tap_config,
    simulate_word,
)

BEAM = 4
NEXT_WORD_CASES = 20
TYPO_FIXES_PER_LEVEL = 10
HALF_TYPED_CASES = 20
TYPO_LEVELS = ("normal", "sloppy")


@dataclass(frozen=True)
class CaseCounts:
    """How many cases to make for each held-out word group."""

    next_word: int = NEXT_WORD_CASES
    typo_normal: int = TYPO_FIXES_PER_LEVEL
    typo_sloppy: int = TYPO_FIXES_PER_LEVEL
    half_typed: int = HALF_TYPED_CASES

    @property
    def total_words(self) -> int:
        return (
            self.next_word
            + self.typo_normal
            + self.typo_sloppy
            + self.half_typed
        )


@dataclass
class _CaseSpec:
    kind: str
    target: str
    word: int
    context_text: str
    taps: tuple[Tap, ...] = ()
    level: str | None = None


def _target_text(tokenizer: TokenizerInfo, examples: Examples, word: int) -> str:
    return tokenizer.decode(examples.target(word).tolist()).strip()


def _is_plain_word(text: str, minimum_letters: int = 2) -> bool:
    if not text or not text.isascii():
        return False
    if not all(char.isalpha() or char == "'" for char in text):
        return False
    return sum(1 for char in text if char.isalpha()) >= minimum_letters


def _context_text(
    tokenizer: TokenizerInfo, examples: Examples, word: int
) -> str:
    context = examples.context(word)
    if context.size == 0:
        return ""
    return tokenizer.decode(context.tolist())


def _select_main_words(
    tokenizer: TokenizerInfo,
    examples: Examples,
    count: int,
    seed: int,
) -> list[tuple[int, str]]:
    """Held-out plain words for the main cases, in the evaluation's seed order."""
    if count <= 0:
        return []
    rng = random.Random(seed)
    pool = examples.val_next_pool
    size = int(pool.size)
    if size == 0:
        raise ValueError("the run has no held-out words for reference cases")

    chosen: list[tuple[int, str]] = []
    seen: set[int] = set()
    if size <= FULL_SHUFFLE_LIMIT:
        order = list(range(size))
        rng.shuffle(order)
        iterator = (int(pool[position]) for position in order)
    else:
        def lazy_words():
            while len(seen) < size:
                position = rng.randrange(size)
                if position in seen:
                    continue
                seen.add(position)
                yield int(pool[position])

        iterator = lazy_words()

    for word in iterator:
        text = _target_text(tokenizer, examples, word)
        if not _is_plain_word(text):
            continue
        context = _context_text(tokenizer, examples, word)
        if context and context[-1].isspace():
            continue
        chosen.append((word, text))
        if len(chosen) >= count:
            break
    if len(chosen) < count:
        raise ValueError(
            f"the run has only {len(chosen)} plain held-out words, "
            f"need {count} for the reference cases"
        )
    return chosen


def _first_held_out_word(
    tokenizer: TokenizerInfo,
    examples: Examples,
    used: set[int],
    predicate: Callable[[int, str], bool],
) -> tuple[int, str] | None:
    pool = examples.val_next_pool
    for index in range(int(pool.size)):
        word = int(pool[index])
        if word in used:
            continue
        text = _target_text(tokenizer, examples, word)
        if predicate(word, text):
            return word, text
    return None


def _typo_taps(
    text: str,
    layout: Layout,
    tap_config: TapConfig,
    level_name: str,
    seed: int,
    label: str,
    max_taps: int,
    *,
    need_taps: bool = True,
    more_than: int | None = None,
) -> tuple[Tap, ...]:
    level = tap_config.level(level_name)
    for attempt in range(20):
        rng = random.Random(f"{seed}-{label}-{attempt}")
        taps = simulate_word(text, layout, level, rng).taps
        if more_than is not None:
            if len(taps) > more_than:
                return taps[:max_taps]
        elif (not need_taps) or taps:
            return taps[:max_taps]
    if more_than is not None:
        raise ValueError(
            f"could not simulate more than {more_than} taps for {text!r}"
        )
    return ()


def _edge_specs(
    tokenizer: TokenizerInfo,
    examples: Examples,
    layout: Layout,
    tap_config: TapConfig,
    seed: int,
    used: set[int],
) -> list[_CaseSpec]:
    max_context = int(examples.max_context_tokens)
    max_taps = int(examples.max_taps)
    clean = min(tap_config.levels, key=lambda level: level.scatter_x)
    specs: list[_CaseSpec] = []

    # Empty context: a held-out word at the start of its document.
    empty = _first_held_out_word(
        tokenizer,
        examples,
        used,
        lambda word, text: len(examples.context(word)) == 0
        and _is_plain_word(text, 1),
    )
    if empty is None:
        empty = _first_held_out_word(
            tokenizer, examples, used, lambda word, text: _is_plain_word(text, 1)
        )
    if empty is None:
        raise ValueError("the run has no held-out word for the empty-context case")
    used.add(empty[0])
    specs.append(
        _CaseSpec(
            kind="edge_empty_context",
            target=empty[1],
            word=empty[0],
            context_text="",
        )
    )

    # A context longer than the model's window.
    long_context = _first_held_out_word(
        tokenizer,
        examples,
        used,
        lambda word, text: _is_plain_word(text, 1)
        and int(examples.word_starts[word])
        - int(
            examples.doc_offsets[
                int(
                    np.searchsorted(
                        examples.doc_offsets,
                        int(examples.word_starts[word]),
                        side="right",
                    )
                )
                - 1
            ]
        )
        > max_context,
    )
    if long_context is not None:
        word, text = long_context
        start = int(examples.word_starts[word])
        document = int(
            np.searchsorted(examples.doc_offsets, start, side="right") - 1
        )
        prefix = examples.tokens[int(examples.doc_offsets[document]) : start]
        context = tokenizer.decode(prefix.tolist())
    else:
        # Small test runs may have no long document: repeat text before a
        # held-out word so the truncation path is still exercised.
        long_context = _first_held_out_word(
            tokenizer, examples, used, lambda word, text: _is_plain_word(text, 1)
        )
        if long_context is None:
            raise ValueError("the run has no held-out word for the long-context case")
        word, text = long_context
        context = _context_text(tokenizer, examples, word)
        while len(tokenizer.encode(context)) <= max_context:
            context = ("The quick brown fox " + context).rstrip()
    used.add(word)
    specs.append(
        _CaseSpec(
            kind="edge_long_context",
            target=text,
            word=word,
            context_text=context,
        )
    )

    # The 24-tap cap: a word that would send more than max_taps taps.
    tap_cap = None
    tap_cap_level = "normal"
    minimum_tokens = max(1, (max_taps + 1) // 4)
    pool = examples.val_next_pool
    for index in range(int(pool.size)):
        word = int(pool[index])
        if word in used:
            continue
        if int(examples.target_lengths[word]) < minimum_tokens:
            continue
        text = _target_text(tokenizer, examples, word)
        if not _is_plain_word(text, max_taps + 1):
            continue
        try:
            taps = _typo_taps(
                text,
                layout,
                tap_config,
                "normal",
                seed,
                "edge-tap-cap",
                max_taps,
                more_than=max_taps,
            )
        except ValueError:
            continue
        tap_cap = (word, text, taps)
        break
    if tap_cap is None:
        # Tiny test runs may have no word longer than the cap: repeat a
        # held-out word's letters to make a full set of taps.
        fallback = _first_held_out_word(
            tokenizer, examples, used, lambda word, text: _is_plain_word(text, 1)
        )
        if fallback is None:
            raise ValueError("the run has no held-out word for the tap-cap case")
        word, base = fallback
        letters = "".join(char for char in base.lower() if char.isalpha()) or "a"
        long_word = (letters * ((max_taps + 1) // len(letters) + 1))[
            : max_taps + 1
        ]
        taps = _typo_taps(
            long_word,
            layout,
            tap_config,
            clean.name,
            seed,
            "edge-tap-cap-fallback",
            max_taps,
            more_than=max_taps,
        )
        tap_cap = (word, long_word, taps)
        tap_cap_level = clean.name
    word, text, taps = tap_cap
    used.add(word)
    specs.append(
        _CaseSpec(
            kind="edge_tap_cap",
            target=text,
            word=word,
            context_text=_context_text(tokenizer, examples, word),
            taps=taps,
            level=tap_cap_level,
        )
    )

    # A word of one letter.
    one_letter = _first_held_out_word(
        tokenizer,
        examples,
        used,
        lambda word, text: len(text) == 1 and text.isalpha(),
    )
    if one_letter is None:
        fallback = _first_held_out_word(
            tokenizer, examples, used, lambda word, text: _is_plain_word(text, 1)
        )
        if fallback is None:
            raise ValueError("the run has no held-out word for the one-letter case")
        one_letter = (fallback[0], "a")
    word, text = one_letter
    used.add(word)
    taps = _typo_taps(
        text,
        layout,
        tap_config,
        clean.name,
        seed,
        "edge-one-letter",
        max_taps,
    )
    specs.append(
        _CaseSpec(
            kind="edge_one_letter",
            target=text,
            word=word,
            context_text=_context_text(tokenizer, examples, word),
            taps=taps,
            level=clean.name,
        )
    )
    return specs


def _build_specs(
    tokenizer: TokenizerInfo,
    examples: Examples,
    layout: Layout,
    tap_config: TapConfig,
    seed: int,
    counts: CaseCounts,
    include_edges: bool,
) -> list[_CaseSpec]:
    chosen = _select_main_words(tokenizer, examples, counts.total_words, seed)
    specs: list[_CaseSpec] = []
    position = 0
    max_taps = int(examples.max_taps)

    for index in range(counts.next_word):
        word, text = chosen[position]
        position += 1
        specs.append(
            _CaseSpec(
                kind="next_word",
                target=text,
                word=word,
                context_text=_context_text(tokenizer, examples, word),
            )
        )

    for level_name, count in (
        ("normal", counts.typo_normal),
        ("sloppy", counts.typo_sloppy),
    ):
        for index in range(count):
            word, text = chosen[position]
            position += 1
            taps = _typo_taps(
                text,
                layout,
                tap_config,
                level_name,
                seed,
                f"typo-{level_name}-{index}",
                max_taps,
            )
            specs.append(
                _CaseSpec(
                    kind="typo_fix",
                    target=text,
                    word=word,
                    context_text=_context_text(tokenizer, examples, word),
                    taps=taps,
                    level=level_name,
                )
            )

    clean = min(tap_config.levels, key=lambda level: level.scatter_x)
    for index in range(counts.half_typed):
        word, text = chosen[position]
        position += 1
        rng = random.Random(f"{seed}-half-{index}")
        simulated = simulate_word(text, layout, clean, rng).taps
        half = max(1, len(simulated) // 2)
        taps = tuple(simulated[:half][:max_taps])
        specs.append(
            _CaseSpec(
                kind="half_typed",
                target=text,
                word=word,
                context_text=_context_text(tokenizer, examples, word),
                taps=taps,
                level=clean.name,
            )
        )

    if include_edges:
        used = {spec.word for spec in specs}
        specs.extend(
            _edge_specs(tokenizer, examples, layout, tap_config, seed, used)
        )
    return specs


def _checked_context_ids(
    tokenizer: TokenizerInfo,
    runner: LlamaRunner,
    text: str,
    where: str,
) -> list[int]:
    """Tokenize with both SentencePiece and llama.cpp, stopping on any difference."""
    sentencepiece_ids = tokenizer.encode(text)
    llama_ids = runner.tokenize(text)
    if llama_ids != sentencepiece_ids:
        raise RuntimeError(
            f"llama.cpp and SentencePiece tokenize the context of {where} differently: "
            f"llama_tokenize gave {llama_ids[:24]!r}, SentencePiece gave "
            f"{sentencepiece_ids[:24]!r} for {text[:120]!r}"
        )
    return [int(value) for value in sentencepiece_ids]


def _load_golden_run(
    run: Path, log: Callable[[str], None]
) -> tuple[TokenizerInfo, Examples, Layout, TapConfig, int]:
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    _check_files_unchanged(manifest)
    resolved = manifest["config"]["resolved"]
    tokenizer = load_tokenizer(resolved["tokenizer_path"])
    layout = load_layout(resolved["layout_path"])
    tap_config = load_tap_config(resolved["tap_config_path"])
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
        log=log,
    )
    return (
        tokenizer,
        examples,
        layout,
        tap_config,
        int(resolved["max_target_tokens"]),
    )


def _find_gguf(run: Path) -> Path:
    preferred = run / "gguf" / "model-q6_k.gguf"
    if preferred.is_file():
        return preferred
    matches = sorted((run / "gguf").glob("model-q*.gguf"))
    if not matches:
        raise FileNotFoundError(f"no Q6_K GGUF in {run / 'gguf'}; export the run first")
    return matches[0]


def build_golden(
    run: str | Path,
    *,
    seed: int = 0,
    counts: CaseCounts | None = None,
    include_edges: bool = True,
    threads: int = 1,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Build the reference cases and their answers in memory."""
    run = Path(run)
    counts = counts or CaseCounts()
    tokenizer, examples, layout, tap_config, max_word_tokens = _load_golden_run(
        run, log
    )
    gguf = _find_gguf(run)
    letters_path = gguf.parent / LETTERS_NAME
    letters = load_letter_embeddings(gguf.parent, tokenizer.letter_token_ids)
    specs = _build_specs(
        tokenizer,
        examples,
        layout,
        tap_config,
        seed,
        counts,
        include_edges,
    )

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    runner = None
    try:
        runner = LlamaRunner(gguf, n_ctx=256, threads=threads)
        search = LlamaWordSearch(
            runner,
            tokenizer,
            letters,
            beam=BEAM,
            max_word_tokens=max_word_tokens,
        )
        max_context = int(examples.max_context_tokens)
        max_taps = int(examples.max_taps)
        cases: list[dict[str, Any]] = []
        prompts: list[Prompt] = []

        for index, spec in enumerate(specs):
            where = f"case {index} ({spec.kind}, {spec.target!r})"
            ids = _checked_context_ids(
                tokenizer, runner, spec.context_text, where
            )
            context_ids = ids[-max_context:] if max_context > 0 else []
            taps = spec.taps[:max_taps]
            if taps:
                tap_ids, tap_weights = blend_tap_tokens(
                    taps, layout, tap_config, tokenizer
                )
                prompt = make_prompt(
                    tokenizer, context_ids, tap_ids, tap_weights
                )
                taps_json = [
                    {
                        "x": float(tap.x),
                        "y": float(tap.y),
                        "letter_ids": [int(value) for value in row],
                        "weights": [float(value) for value in weights_row],
                    }
                    for tap, row, weights_row in zip(
                        taps, tap_ids, tap_weights
                    )
                ]
            else:
                prompt = make_prompt(tokenizer, context_ids)
                taps_json = []
            prompts.append(prompt)
            entry: dict[str, Any] = {
                "kind": spec.kind,
                "target": spec.target,
                "context_text": spec.context_text,
                "context_ids": context_ids,
                "taps": taps_json,
                "prompt_ids": [int(value) for value in prompt.input_ids],
            }
            if spec.level is not None:
                entry["level"] = spec.level
            cases.append(entry)

        log(
            f"tokenizer: llama_tokenize matched SentencePiece on "
            f"{len(cases)} context texts"
        )
        log(f"searching {len(prompts)} prompts with llama.cpp ({threads} thread)")
        scored = search.words_with_scores(prompts, top=3)
        for case, entries in zip(cases, scored):
            case["top3"] = [
                {"word": word, "log_score": float(score)}
                for word, score in entries
            ]
    finally:
        if runner is not None:
            runner.close()
        torch.set_num_threads(previous_threads)

    return {
        "schema": 1,
        "seed": seed,
        "beam": BEAM,
        "max_word_tokens": max_word_tokens,
        "max_context_tokens": int(examples.max_context_tokens),
        "max_taps": int(examples.max_taps),
        "gguf": gguf.name,
        "gguf_sha256": sha256_file(gguf),
        "letters": LETTERS_NAME,
        "letters_sha256": sha256_file(letters_path),
        "cases": cases,
    }


def write_golden(
    run: str | Path,
    output: str | Path,
    *,
    seed: int = 0,
    counts: CaseCounts | None = None,
    include_edges: bool = True,
    threads: int = 1,
    log: Callable[[str], None] = print,
) -> Path:
    """Write the reference cases to ``output`` as deterministic JSON."""
    payload = build_golden(
        run,
        seed=seed,
        counts=counts,
        include_edges=include_edges,
        threads=threads,
        log=log,
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return output


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="file to write (default: <run>/golden/golden.json)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="llama.cpp threads (default: 1)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output = args.output or args.run / "golden" / "golden.json"
    path = write_golden(
        args.run,
        output,
        seed=args.seed,
        threads=args.threads,
    )
    cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    print(f"written: {path} ({len(cases)} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
