"""Quota and shard helpers for a build."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def estimated_tokens(text: str) -> int:
    """Characters divided by four, the estimate used in CHAT_DATA.md."""
    return max(1, len(text) // 4)


def text_hash(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


class ShardWriter:
    """Write JSONL shards and keep their checksums for the manifest."""

    def __init__(self, directory: Path, source: str, max_bytes: int = 256 * 1024 * 1024):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.source = source
        self.max_bytes = max_bytes
        self.shards: list[dict[str, Any]] = []
        self._file = None
        self._hash = None
        self._bytes = 0
        self._documents = 0
        self._index = 0
        self._path: Path | None = None

    def _open(self) -> None:
        self._path = self.directory / f"{self.source}-{self._index:05d}.jsonl"
        self._file = self._path.open("xb")
        self._hash = hashlib.sha256()
        self._bytes = 0
        self._documents = 0

    def _close(self) -> None:
        if self._file is None or self._path is None:
            return
        self._file.close()
        self.shards.append(
            {
                "path": str(self._path.relative_to(self.directory.parent)),
                "bytes": self._bytes,
                "sha256": self._hash.hexdigest(),
                "documents": self._documents,
            }
        )
        self._file = None
        self._path = None
        self._index += 1

    def write(self, record: dict[str, Any]) -> None:
        if self._file is None:
            self._open()
        line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        data = line.encode("utf-8")
        self._file.write(data)
        self._hash.update(data)
        self._bytes += len(data)
        self._documents += 1
        if self._bytes >= self.max_bytes:
            self._close()

    def close(self) -> list[dict[str, Any]]:
        self._close()
        return self.shards
