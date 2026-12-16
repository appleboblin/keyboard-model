"""Tests for the reference cases the app's model code is checked against."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from keyboard_model import golden
from keyboard_model.data import blend_tap_tokens
from keyboard_model.evaluate import load_run, make_prompt
from keyboard_model.export import run_export
from keyboard_model.llama_backend import (
    LETTERS_NAME,
    LlamaRunner,
    LlamaWordSearch,
    load_letter_embeddings,
)
from keyboard_model.manifest import sha256_file
from keyboard_model.taps import Tap, blend, load_layout
from test_train import trained  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    not os.environ.get("LLAMA_CPP_SRC") or shutil.which("llama-quantize") is None,
    reason="needs llama.cpp from `nix develop`",
)

COUNTS = golden.CaseCounts(
    next_word=2, typo_normal=1, typo_sloppy=1, half_typed=2
)


@pytest.fixture(scope="module")
def exported(trained, tmp_path_factory):  # noqa: F811
    run = tmp_path_factory.mktemp("golden-export") / "tiny"
    shutil.copytree(trained, run)
    checkpoint = run / "final.pt" if (run / "final.pt").is_file() else run / "latest.pt"
    run_export(run, checkpoint=checkpoint, skip_check=True)
    return run


@pytest.fixture(scope="module")
def golden_file(exported, tmp_path_factory):
    output = tmp_path_factory.mktemp("golden") / "golden.json"
    golden.write_golden(
        exported,
        output,
        counts=COUNTS,
        log=lambda *_: None,
    )
    return output, json.loads(output.read_text(encoding="utf-8"))


def _prompt_from_case(case, loaded, max_taps=None):
    stored = case["taps"][:max_taps] if max_taps is not None else case["taps"]
    taps = [Tap(x=tap["x"], y=tap["y"], aim="") for tap in stored]
    if not taps:
        return make_prompt(loaded.tokenizer, case["context_ids"])
    ids, weights = blend_tap_tokens(
        taps, loaded.layout, loaded.tap_config, loaded.tokenizer
    )
    return make_prompt(loaded.tokenizer, case["context_ids"], ids, weights)


def test_the_golden_file_is_reproducible_and_stored_prompts_reproduce_the_answers(
    exported, golden_file, tmp_path
):
    path, data = golden_file
    second = tmp_path / "golden.json"
    golden.write_golden(exported, second, counts=COUNTS, log=lambda *_: None)
    assert path.read_bytes() == second.read_bytes()

    gguf = exported / "gguf" / "model-q6_k.gguf"
    assert data["schema"] == 1
    assert data["seed"] == 0
    assert data["beam"] == 4
    assert data["max_word_tokens"] == 6
    assert data["gguf_sha256"] == sha256_file(gguf)
    assert data["letters_sha256"] == sha256_file(gguf.parent / LETTERS_NAME)

    cases = data["cases"]
    kinds = [case["kind"] for case in cases]
    assert kinds.count("next_word") == 2
    assert kinds.count("typo_fix") == 2
    assert [case["level"] for case in cases if case["kind"] == "typo_fix"] == [
        "normal",
        "sloppy",
    ]
    assert kinds.count("half_typed") == 2
    assert kinds.count("edge_empty_context") == 1
    assert kinds.count("edge_long_context") == 1
    assert kinds.count("edge_tap_cap") == 1
    assert kinds.count("edge_one_letter") == 1

    loaded = load_run(exported, device="cpu")
    tokenizer = loaded.tokenizer
    runner = LlamaRunner(gguf, n_ctx=256, threads=1)
    try:
        search = LlamaWordSearch(
            runner,
            tokenizer,
            load_letter_embeddings(gguf.parent, tokenizer.letter_token_ids),
            beam=data["beam"],
            max_word_tokens=data["max_word_tokens"],
        )
        prompts = []
        for case in cases:
            if not case["context_text"]:
                assert case["context_ids"] == []
            assert case["context_ids"] == tokenizer.encode(case["context_text"])[
                -loaded.examples.max_context_tokens :
            ]
            assert runner.tokenize(case["context_text"]) == tokenizer.encode(
                case["context_text"]
            )
            prompt = _prompt_from_case(case, loaded, data["max_taps"])
            assert case["prompt_ids"] == list(prompt.input_ids)
            prompts.append(prompt)

            if case["taps"]:
                taps = [Tap(x=tap["x"], y=tap["y"], aim="") for tap in case["taps"]]
                ids, weights = blend_tap_tokens(
                    taps, loaded.layout, loaded.tap_config, tokenizer
                )
                for tap, row, weight_row in zip(case["taps"], ids, weights):
                    assert tap["letter_ids"] == [int(value) for value in row]
                    assert np.allclose(tap["weights"], weight_row, atol=1e-6)
                prompt_taps = case["taps"][: data["max_taps"]]
                start = len(case["prompt_ids"]) - len(prompt_taps) - 1
                assert case["prompt_ids"][start : start + len(prompt_taps)] == [
                    0
                ] * len(prompt_taps)
            else:
                assert case["prompt_ids"][-2:] == [
                    tokenizer.typed_start_id,
                    tokenizer.typed_end_id,
                ]

        got = search.words_with_scores(prompts, top=3)
        for case, entries in zip(cases, got):
            assert [entry["word"] for entry in case["top3"]] == [
                word for word, _ in entries
            ]
            assert [entry["log_score"] for entry in case["top3"]] == pytest.approx(
                [score for _, score in entries], abs=1e-5
            )
    finally:
        runner.close()

    empty = next(case for case in cases if case["kind"] == "edge_empty_context")
    assert empty["context_text"] == ""
    long_context = next(
        case for case in cases if case["kind"] == "edge_long_context"
    )
    assert len(tokenizer.encode(long_context["context_text"])) > data[
        "max_context_tokens"
    ]
    assert len(long_context["context_ids"]) == data["max_context_tokens"]
    tap_cap = next(case for case in cases if case["kind"] == "edge_tap_cap")
    assert len(tap_cap["taps"]) > data["max_taps"]
    one_letter = next(case for case in cases if case["kind"] == "edge_one_letter")
    assert len(one_letter["target"]) == 1
    assert len(one_letter["taps"]) == 1


def test_a_wrong_letter_table_does_not_reproduce_the_reference_answers(
    exported, golden_file
):
    _, data = golden_file
    gguf = exported / "gguf" / "model-q6_k.gguf"
    loaded = load_run(exported, device="cpu")
    letters = load_letter_embeddings(gguf.parent, loaded.tokenizer.letter_token_ids)
    ids = sorted(letters)
    wrong_letters = {
        token: letters[ids[(index + 1) % len(ids)]]
        for index, token in enumerate(ids)
    }
    tapped = [case for case in data["cases"] if case["taps"]]
    assert tapped
    prompts = [
        _prompt_from_case(case, loaded, data["max_taps"]) for case in tapped
    ]
    runner = LlamaRunner(gguf, n_ctx=256, threads=1)
    try:
        wrong_search = LlamaWordSearch(
            runner,
            loaded.tokenizer,
            wrong_letters,
            beam=data["beam"],
            max_word_tokens=data["max_word_tokens"],
        )
        got = wrong_search.words_with_scores(prompts, top=3)
    finally:
        runner.close()
    changed = False
    for case, entries in zip(tapped, got):
        if [word for word, _ in entries] != [
            entry["word"] for entry in case["top3"]
        ]:
            changed = True
            break
        if any(
            abs(score - entry["log_score"]) > 1e-3
            for (_, score), entry in zip(entries, case["top3"])
        ):
            changed = True
            break
    assert changed


def test_main_cases_use_the_real_context_ids(exported, golden_file):
    _, data = golden_file
    loaded = load_run(exported, device="cpu")
    specs = golden._build_specs(
        loaded.tokenizer,
        loaded.examples,
        loaded.layout,
        loaded.tap_config,
        data["seed"],
        COUNTS,
        include_edges=True,
    )
    cases = data["cases"]
    assert len(specs) == len(cases)
    checked = 0
    for spec, case in zip(specs, cases):
        if case["kind"].startswith("edge_"):
            continue
        assert case["kind"] == spec.kind
        assert case["target"] == spec.target
        expected = loaded.examples.context(spec.word)[-32:].tolist()
        assert case["context_ids"] == expected
        checked += 1
    assert checked == COUNTS.total_words


def test_layout_units_and_blend_reproduce_tap_weights(exported, golden_file):
    _, data = golden_file
    layout_info = data["layout"]
    layout_path = ROOT / layout_info["path"]
    assert layout_path.is_file()
    assert layout_info["sha256"] == sha256_file(layout_path)
    assert layout_info["name"] == "qwerty"
    assert data["units"] == (
        "key widths, origin at the top-left of the first letter row"
    )
    assert data["blend"] == {"k": 4, "temperature": 1.0}

    layout = load_layout(layout_path)
    loaded = load_run(exported, device="cpu")
    letter_ids = loaded.tokenizer.letter_ids()
    tapped = [case for case in data["cases"] if case["taps"]]
    assert tapped
    for case in tapped:
        for tap in case["taps"]:
            entries = blend(
                tap["x"],
                tap["y"],
                layout,
                k=data["blend"]["k"],
                temperature=data["blend"]["temperature"],
            )
            assert tap["letter_ids"] == [
                letter_ids[entry.letter] for entry in entries
            ]
            assert tap["weights"] == pytest.approx(
                [entry.weight for entry in entries], abs=1e-6
            )


def test_the_file_describes_scores(exported, golden_file):
    _, data = golden_file
    score = data["score"].lower()
    assert "natural-log" in score
    assert "summed over the word's pieces and the end token" in score
    assert "no length normalisation" in score
    assert "best score" in score and "spelling" in score
    assert "1e-3" in score


def test_the_file_records_the_cpu_only_llama_cpp_backend(exported, golden_file):
    _, data = golden_file
    assert data.get("llama_backend") == "cpu"
    assert golden.llama_backend_name() == "cpu"


def test_tap_cap_case_stores_all_taps_and_prompt_uses_the_cap(
    exported, golden_file
):
    _, data = golden_file
    case = next(
        case for case in data["cases"] if case["kind"] == "edge_tap_cap"
    )
    max_taps = data["max_taps"]
    assert len(case["taps"]) > max_taps
    assert "cap" in case["note"].lower()

    loaded = load_run(exported, device="cpu")

    def prompt_for(taps):
        if not taps:
            return make_prompt(loaded.tokenizer, case["context_ids"])
        ids, weights = blend_tap_tokens(
            [Tap(x=tap["x"], y=tap["y"], aim="") for tap in taps],
            loaded.layout,
            loaded.tap_config,
            loaded.tokenizer,
        )
        return make_prompt(loaded.tokenizer, case["context_ids"], ids, weights)

    capped = prompt_for(case["taps"][:max_taps])
    assert list(capped.input_ids) == case["prompt_ids"]
    uncapped = prompt_for(case["taps"])
    assert list(uncapped.input_ids) != case["prompt_ids"]
    start = len(case["context_ids"]) + 2
    assert case["prompt_ids"][start : start + max_taps] == [0] * max_taps
    assert case["prompt_ids"][start + max_taps] == loaded.tokenizer.typed_end_id


def test_the_file_records_plain_text_tokenize_settings(exported, golden_file):
    _, data = golden_file
    assert data["tokenize"] == {"add_special": False, "parse_special": False}
    docstring = golden.__doc__ or ""
    assert "literal special-token" in docstring.lower()
    assert "<typed_start>" in docstring


def test_a_tokenizer_mismatch_stops_generation(exported, monkeypatch):
    def wrong_tokenize(self, text, **kwargs):
        return [999999]

    monkeypatch.setattr(golden.LlamaRunner, "tokenize", wrong_tokenize)
    with pytest.raises(
        RuntimeError, match="llama.cpp and SentencePiece tokenize"
    ):
        golden.build_golden(
            exported,
            counts=golden.CaseCounts(next_word=1, typo_normal=0, typo_sloppy=0, half_typed=0),
            include_edges=False,
            log=lambda *_: None,
        )
