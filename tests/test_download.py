"""Build tests: determinism, shard format and the local fixture path."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from keyboard_model.config import load_config
from keyboard_model.download import build

FIXTURES = Path(__file__).parent / "fixtures"
CONFIG = FIXTURES / "mix-test.toml"


def build_once(tmp_path: Path, name: str) -> dict:
    config = load_config(CONFIG)
    return build(config, tmp_path / name, scale=1.0, max_shard_bytes=4096)


def test_same_config_seed_and_scale_give_same_shards(tmp_path):
    first = build_once(tmp_path, "first")
    second = build_once(tmp_path, "second")

    assert first["name"] == second["name"]
    assert first["config"]["sha256"] == second["config"]["sha256"]
    assert first["total"] == second["total"]
    assert [shard["sha256"] for shard in first["shards"]] == [
        shard["sha256"] for shard in second["shards"]
    ]

    for source_first, source_second in zip(first["sources"], second["sources"]):
        for key in (
            "documents",
            "unique_documents",
            "characters",
            "unique_characters",
            "estimated_tokens",
            "unique_estimated_tokens",
        ):
            assert source_first[key] == source_second[key]
        assert source_first["shards"] == source_second["shards"]

    for shard in first["shards"]:
        one = (tmp_path / "first" / shard["path"]).read_bytes()
        two = (tmp_path / "second" / shard["path"]).read_bytes()
        assert one == two


def test_shards_have_the_chat_data_fields_and_no_duplicate_web_documents(tmp_path):
    manifest = build_once(tmp_path, "build")
    web_texts = []
    for shard in manifest["shards"]:
        path = tmp_path / "build" / shard["path"]
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                assert set(record) == {"text", "source", "licence", "attribution"}
                assert record["text"]
                if record["source"] == "web":
                    web_texts.append(record["text"])

    assert len(web_texts) == len(set(web_texts))
    assert manifest["total"]["documents"] > 0
    assert manifest["total"]["estimated_tokens"] > 0


def test_repeat_writes_each_unique_document_more_than_once(tmp_path):
    manifest = build_once(tmp_path, "build")
    chat = next(item for item in manifest["sources"] if item["name"] == "chat")
    assert chat["repeat"] == 2
    assert chat["documents"] == chat["unique_documents"] * 2
    assert chat["characters"] == chat["unique_characters"] * 2


def test_refuses_to_overwrite_an_existing_output(tmp_path):
    output = tmp_path / "build"
    output.mkdir()
    (output / "keep.txt").write_text("existing", encoding="utf-8")
    with pytest.raises(FileExistsError):
        build(load_config(CONFIG), output, scale=1.0)


def test_parallel_workers_give_the_same_shards_as_one_core(tmp_path):
    config = load_config(CONFIG)
    serial = build(config, tmp_path / "serial", scale=1.0, max_shard_bytes=4096, jobs=1)
    parallel = build(
        config, tmp_path / "parallel", scale=1.0, max_shard_bytes=4096, jobs=4
    )

    assert serial["shards"] == parallel["shards"]
    assert serial["total"] == parallel["total"]
    for source_serial, source_parallel in zip(
        serial["sources"], parallel["sources"]
    ):
        for key in (
            "documents",
            "unique_documents",
            "characters",
            "unique_characters",
            "estimated_tokens",
            "unique_estimated_tokens",
            "shards",
        ):
            assert source_serial[key] == source_parallel[key]
    for shard in serial["shards"]:
        one = (tmp_path / "serial" / shard["path"]).read_bytes()
        two = (tmp_path / "parallel" / shard["path"]).read_bytes()
        assert one == two
