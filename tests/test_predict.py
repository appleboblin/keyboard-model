"""Prediction tests: the same context and tap limits as training."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from keyboard_model import predict
from keyboard_model.taps import load_layout, load_tap_config

ROOT = Path(__file__).resolve().parents[1]
LAYOUT = ROOT / "configs" / "layouts" / "qwerty.toml"
TAPS = ROOT / "configs" / "taps.toml"


class FakeTokenizer:
    """One token per byte of context, with no processor behind it."""

    bos_id = 1
    eos_id = 2
    unk_id = 0
    pad_id = 0
    typed_start_id = 3
    typed_end_id = 4
    letter_token_ids = tuple(range(100, 126))

    def encode(self, text: str) -> list[int]:
        return [1000 + ord(char) for char in text]

    def decode(self, ids) -> str:
        return "".join(chr(int(value) - 1000) for value in ids)


def _stop_at_eos(seen: dict):
    def forward(_model, batch):
        seen["input_ids"] = batch["input_ids"].tolist()[0]
        seen["taps"] = int(batch["tap_mask"].sum())
        logits = torch.full((64,), -1.0)
        logits[FakeTokenizer.eos_id] = 1.0
        return logits

    return forward


def test_greedy_word_cuts_the_context_to_the_last_tokens(monkeypatch):
    seen: dict = {}
    monkeypatch.setattr(predict, "_forward_logits", _stop_at_eos(seen))

    predict.greedy_word(None, FakeTokenizer(), "abcdefghij", context_tokens=4)

    # <bos>, the last four context tokens, <typed_start>, <typed_end>.
    assert seen["input_ids"] == [
        FakeTokenizer.bos_id,
        *[1000 + ord(char) for char in "ghij"],
        FakeTokenizer.typed_start_id,
        FakeTokenizer.typed_end_id,
    ]


def test_greedy_word_feeds_at_most_the_configured_taps(monkeypatch):
    seen: dict = {}
    monkeypatch.setattr(predict, "_forward_logits", _stop_at_eos(seen))
    taps = SimpleNamespace(
        taps=[SimpleNamespace(x=1.0, y=1.0) for _ in range(30)]
    )

    predict.greedy_word(
        None,
        FakeTokenizer(),
        "",
        taps=taps,
        tap_config=load_tap_config(TAPS),
        layout=load_layout(LAYOUT),
        max_taps=5,
    )

    assert seen["taps"] == 5
    # One zero placeholder for each tap, between the typed markers.
    assert seen["input_ids"] == [
        FakeTokenizer.bos_id,
        FakeTokenizer.typed_start_id,
        0,
        0,
        0,
        0,
        0,
        FakeTokenizer.typed_end_id,
    ]


def test_sample_uses_the_limits_recorded_in_the_run_manifest(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "final.pt").write_bytes(b"")
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "tokenizer": {"path": str(tmp_path / "tokenizer")},
                "taps": {
                    "config_path": str(TAPS),
                    "layout_path": str(LAYOUT),
                },
                "config": {"resolved": {"context_tokens": 7, "max_taps": 9}},
            }
        ),
        encoding="utf-8",
    )
    calls: list[tuple[str, dict]] = []

    monkeypatch.setattr(predict, "load_model", lambda *args, **kwargs: (None, {}))
    monkeypatch.setattr(predict, "load_tokenizer", lambda path: FakeTokenizer())
    monkeypatch.setattr(predict, "load_tap_config", lambda path: object())
    monkeypatch.setattr(predict, "load_layout", lambda path: object())
    for name in ("greedy_word", "next_word_candidates", "typo_example"):
        monkeypatch.setattr(
            predict,
            name,
            lambda *args, _name=name, **kwargs: calls.append((_name, kwargs)),
        )

    predict.sample(run_dir)

    predicted = [kwargs for name, kwargs in calls if name == "greedy_word"]
    assert predicted
    assert all(kwargs["context_tokens"] == 7 for kwargs in predicted)
    assert all(kwargs["max_taps"] == 9 for kwargs in predicted)
    candidates = [kwargs for name, kwargs in calls if name == "next_word_candidates"]
    assert candidates
    assert all(kwargs["context_tokens"] == 7 for kwargs in candidates)
    typos = [kwargs for name, kwargs in calls if name == "typo_example"]
    assert typos
    assert all(kwargs["context_tokens"] == 7 for kwargs in typos)
    assert all(kwargs["max_taps"] == 9 for kwargs in typos)
