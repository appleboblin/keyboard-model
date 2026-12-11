"""Source parser tests: original-release formats and the date filter."""

from __future__ import annotations

import json
from pathlib import Path

from keyboard_model.config import Source, load_config
from keyboard_model.download import _iter_filtered
from keyboard_model.sources import _iter_file, _iter_json_records


def test_topical_chat_takes_one_document_per_conversation():
    data = {
        "a": {
            "content": [
                {"message": "Are you a fan of tea?"},
                {"message": "I am, especially in the morning."},
            ]
        }
    }
    documents = list(_iter_json_records(data, "topical-chat"))
    assert [document.text for document in documents] == [
        "Are you a fan of tea?\nI am, especially in the morning."
    ]


def test_taskmaster_and_sgd_use_their_utterance_fields():
    taskmaster = [
        {
            "utterances": [
                {"text": "Book a table for four."},
                {"text": "What time would you like?"},
            ]
        }
    ]
    sgd = [
        {
            "turns": [
                {"utterance": "Find a restaurant."},
                {"utterance": "Which city?"},
            ]
        }
    ]
    assert [item.text for item in _iter_json_records(taskmaster, "taskmaster")] == [
        "Book a table for four.\nWhat time would you like?"
    ]
    assert [item.text for item in _iter_json_records(sgd, "sgd")] == [
        "Find a restaurant.\nWhich city?"
    ]


def test_tsv_and_line_files(tmp_path):
    tsv = tmp_path / "sentences.tsv"
    tsv.write_text("1\teng\tLet's try something.\n2\teng\tI have to go.\n", encoding="utf-8")
    lines = tmp_path / "sentences.txt"
    lines.write_text("One sentence.\n\nAnother sentence.\n", encoding="utf-8")

    tsv_source = Source(
        name="tatoeba",
        kind="url",
        licence="CC BY 2.0 FR",
        attribution="test",
        tokens=1,
        url="https://example.invalid/sentences.tsv",
        format="tsv",
        compression="none",
    )
    line_source = Source(
        name="common-voice",
        kind="url",
        licence="CC0-1.0",
        attribution="test",
        tokens=1,
        url="https://example.invalid/sentences.txt",
        format="lines",
        compression="none",
    )
    assert [item.text for item in _iter_file(tsv, tsv_source)] == [
        "Let's try something.",
        "I have to go.",
    ]
    assert [item.text for item in _iter_file(lines, line_source)] == [
        "One sentence.",
        "Another sentence.",
    ]


def test_open_configs_leave_wikimedia_out_and_filter_stackexchange():
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "open-30.toml")
    names = [source.name for source in config.sources]
    assert "wikimedia" not in names
    stackexchange = next(
        source for source in config.sources if source.name == "stackexchange"
    )
    assert stackexchange.min_date == "2018-05-02"
    assert stackexchange.licence_contains == "by-sa/4.0"
    assert stackexchange.licence_excludes == "by-sa/3.0"
    assert stackexchange.max_records_per_file == 1000
    assert config.sources[0].name == "fineweb-edu"
    assert config.sources[0].tokens == 1_060_000_000


def test_date_and_licence_filters_keep_only_the_allowed_rows(tmp_path):
    path = tmp_path / "rows.jsonl"
    rows = [
        {
            "text": "old text",
            "created": "2018-05-01T23:59:59",
            "license": "by-sa/3.0",
        },
        {
            "text": "new text",
            "created": "2018-05-02T00:00:00",
            "license": "by-sa/4.0",
        },
        {
            "text": "mixed licences",
            "created": "2019-01-01T00:00:00",
            "license": "by-sa/4.0 | by-sa/3.0",
        },
        {"text": "no date", "license": "by-sa/4.0"},
    ]
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    source = Source(
        name="stackexchange",
        kind="jsonl",
        licence="CC BY-SA 4.0",
        attribution="test",
        tokens=1,
        path=str(path),
        min_date="2018-05-02",
        licence_contains="by-sa/4.0",
        licence_excludes="by-sa/3.0",
    )
    assert [document.text for document in _iter_filtered(source, tmp_path)] == [
        "new text"
    ]
