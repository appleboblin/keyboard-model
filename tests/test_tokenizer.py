"""Tokenizer tests: required pieces, reserved tokens and round-trip."""

from __future__ import annotations

import string
from pathlib import Path

import pytest
import sentencepiece as spm

from keyboard_model.config import load_config
from keyboard_model.download import build
from keyboard_model.tokenizer import REQUIRED_CHARS, SPECIAL_TOKENS, train

FIXTURES = Path(__file__).parent / "fixtures"
CONFIG = FIXTURES / "mix-test.toml"


@pytest.fixture()
def trained(tmp_path):
    data_dir = tmp_path / "data"
    build(load_config(CONFIG), data_dir, scale=1.0, max_shard_bytes=4096)
    output = data_dir / "tokenizer"
    manifest = train(
        data_dir,
        output,
        vocab_size=256,
        sample_bytes=1_000_000,
        seed=1234,
    )
    processor = spm.SentencePieceProcessor(
        model_file=str(output / "tokenizer.model")
    )
    return manifest, processor


def test_every_lowercase_letter_has_bare_and_word_initial_pieces(trained):
    _, processor = trained
    for letter in string.ascii_lowercase:
        assert processor.piece_to_id(letter) != processor.unk_id(), letter
        assert processor.piece_to_id("▁" + letter) != processor.unk_id(), letter


def test_digits_and_common_punctuation_have_pieces(trained):
    _, processor = trained
    for char in string.digits + ".,!?;:'\"-()[]":
        assert processor.piece_to_id(char) != processor.unk_id(), char
    for char in REQUIRED_CHARS:
        assert processor.piece_to_id(char) != processor.unk_id(), char


def test_reserved_tokens_are_single_pieces(trained):
    _, processor = trained
    for token in SPECIAL_TOKENS:
        assert processor.piece_to_id(token) != processor.unk_id()
        pieces = processor.encode(token, out_type=str)
        assert pieces[-1] == token
        assert pieces.count(token) == 1


def test_sample_sentence_round_trips(trained):
    _, processor = trained
    sentence = "Hello, world! It's 2026 and I'm testing the tokenizer."
    assert processor.decode(processor.encode(sentence)) == sentence


def test_manifest_records_the_checks(trained):
    manifest, processor = trained
    assert manifest["piece_count"] == processor.get_piece_size()
    assert manifest["vocab_size_requested"] == 256
    assert manifest["checks"] == {
        "letters_bare_and_word_initial": True,
        "digits_and_punctuation": True,
        "special_tokens_single_piece": True,
        "sample_round_trip": True,
    }
    assert manifest["model_sha256"]
    assert manifest["vocab_sha256"]
