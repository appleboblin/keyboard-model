"""Read and validate a mix configuration (TOML)."""

from __future__ import annotations

import hashlib
import re
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any


SOURCE_KINDS = {"hf", "hf-json-gz", "hf-oasst", "jsonl", "url", "github"}
CLEAN_MODES = {"web", "irc", "transcript", "oasst", "forum"}
SOURCE_FORMATS = {"lines", "tsv", "topical-chat", "taskmaster", "sgd"}
COMPRESSIONS = {"auto", "none", "gzip", "bz2"}


@dataclass(frozen=True)
class Source:
    name: str
    kind: str
    licence: str
    attribution: str
    tokens: int
    repeat: int = 1
    clean: str = "web"
    english: bool = False
    id: str = ""
    revision: str = ""
    config: str = "default"
    split: str = "train"
    text_field: str = "text"
    files: str = ""
    path: str = ""
    url: str = ""
    sha256: str = ""
    format: str = "lines"
    compression: str = "auto"
    min_date: str | None = None
    licence_contains: str = ""
    licence_excludes: str = ""
    max_records_per_file: int | None = None
    min_chars: int | None = None
    max_chars: int | None = None

    @property
    def unique_tokens(self) -> int:
        """Tokens to take before repeats (the config's target includes repeats)."""
        return max(1, self.tokens // self.repeat)


@dataclass(frozen=True)
class TokenizerConfig:
    vocab_size: int = 16000
    sample_bytes: int = 100_000_000


@dataclass(frozen=True)
class Config:
    name: str
    seed: int
    sources: tuple[Source, ...]
    tokenizer: TokenizerConfig
    raw: dict[str, Any]
    path: Path
    sha256: str


def _require(mapping: dict[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise ValueError(f"{where}: missing {key!r}")
    return mapping[key]


def load_config(path: str | Path) -> Config:
    path = Path(path)
    data = path.read_bytes()
    raw = tomllib.loads(data.decode("utf-8"))

    name = str(_require(raw, "name", str(path)))
    seed = int(_require(raw, "seed", str(path)))

    sources = []
    for index, item in enumerate(raw.get("source", [])):
        where = f"{path}: source {index}"
        source = Source(
            name=str(_require(item, "name", where)),
            kind=str(_require(item, "kind", where)),
            licence=str(_require(item, "licence", where)),
            attribution=str(_require(item, "attribution", where)),
            tokens=int(_require(item, "tokens", where)),
            repeat=int(item.get("repeat", 1)),
            clean=str(item.get("clean", "web")),
            english=bool(item.get("english", False)),
            id=str(item.get("id", "")),
            revision=str(item.get("revision", "")),
            config=str(item.get("config", "default")),
            split=str(item.get("split", "train")),
            text_field=str(item.get("text_field", "text")),
            files=str(item.get("files", "")),
            path=str(item.get("path", "")),
            url=str(item.get("url", "")),
            sha256=str(item.get("sha256", "")),
            format=str(item.get("format", "lines")),
            compression=str(item.get("compression", "auto")),
            min_date=(
                str(item["min_date"]) if item.get("min_date") is not None else None
            ),
            licence_contains=str(item.get("licence_contains", "")),
            licence_excludes=str(item.get("licence_excludes", "")),
            max_records_per_file=item.get("max_records_per_file"),
            min_chars=item.get("min_chars"),
            max_chars=item.get("max_chars"),
        )
        if source.kind not in SOURCE_KINDS:
            raise ValueError(f"{where}: unknown kind {source.kind!r}")
        if source.clean not in CLEAN_MODES:
            raise ValueError(f"{where}: unknown clean mode {source.clean!r}")
        if source.format not in SOURCE_FORMATS:
            raise ValueError(f"{where}: unknown format {source.format!r}")
        if source.compression not in COMPRESSIONS:
            raise ValueError(f"{where}: unknown compression {source.compression!r}")
        if source.tokens <= 0:
            raise ValueError(f"{where}: tokens must be positive")
        if source.repeat <= 0:
            raise ValueError(f"{where}: repeat must be positive")
        if source.kind in {"hf", "hf-json-gz", "hf-oasst", "github"}:
            if not source.id or not source.revision:
                raise ValueError(f"{where}: {source.kind} needs id and revision")
        if source.kind == "hf-json-gz" and not source.files:
            raise ValueError(f"{where}: hf-json-gz needs files")
        if source.kind == "github" and not source.files:
            raise ValueError(f"{where}: github needs files")
        if source.kind == "url" and not source.url:
            raise ValueError(f"{where}: url needs url")
        if source.max_records_per_file is not None and source.max_records_per_file <= 0:
            raise ValueError(f"{where}: max_records_per_file must be positive")
        if source.sha256 and not re.fullmatch(r"[0-9a-f]{64}", source.sha256):
            raise ValueError(f"{where}: sha256 must be 64 lowercase hex characters")
        if source.min_date is not None and not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2})?", source.min_date
        ):
            raise ValueError(f"{where}: min_date must look like 2018-05-02")
        if source.kind == "jsonl" and not source.path:
            raise ValueError(f"{where}: jsonl needs path")
        if source.kind == "jsonl" and not Path(source.path).is_absolute():
            source = replace(
                source, path=str((path.parent / source.path).resolve())
            )
        sources.append(source)

    if not sources:
        raise ValueError(f"{path}: no [[source]] sections")

    tokenizer_raw = raw.get("tokenizer", {})
    tokenizer = TokenizerConfig(
        vocab_size=int(tokenizer_raw.get("vocab_size", 16000)),
        sample_bytes=int(tokenizer_raw.get("sample_bytes", 100_000_000)),
    )
    if tokenizer.vocab_size < 100:
        raise ValueError(f"{path}: tokenizer.vocab_size is too small")
    if tokenizer.sample_bytes <= 0:
        raise ValueError(f"{path}: tokenizer.sample_bytes must be positive")

    return Config(
        name=name,
        seed=seed,
        sources=tuple(sources),
        tokenizer=tokenizer,
        raw=raw,
        path=path,
        sha256=hashlib.sha256(data).hexdigest(),
    )
