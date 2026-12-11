"""Stream documents from the sources named in a mix config.

Nothing here downloads a whole dataset: the Hugging Face adapters stream
parquet files, and the Common Pile JSON adapters stream the gzip members over
HTTP and stop when the caller stops iterating.
"""

from __future__ import annotations

import fnmatch
import gzip
import json
import time
from dataclasses import dataclass
from typing import Iterator

from .config import Source


@dataclass(frozen=True)
class RawDocument:
    text: str
    attribution: str | None = None


def iter_source(source: Source) -> Iterator[RawDocument]:
    if source.kind == "hf":
        yield from _iter_hf(source)
    elif source.kind == "hf-json-gz":
        yield from _iter_hf_json_gz(source)
    elif source.kind == "hf-oasst":
        yield from _iter_oasst(source)
    elif source.kind == "jsonl":
        yield from _iter_jsonl(source)
    else:  # pragma: no cover - config validation catches this
        raise ValueError(f"unknown source kind {source.kind!r}")


def _iter_hf(source: Source) -> Iterator[RawDocument]:
    from datasets import load_dataset

    dataset = load_dataset(
        source.id,
        source.config,
        split=source.split,
        streaming=True,
        revision=source.revision,
    )
    for row in dataset:
        text = row.get(source.text_field)
        if not text:
            continue
        yield RawDocument(str(text), row.get("url"))


def _iter_jsonl(source: Source) -> Iterator[RawDocument]:
    with open(source.path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = row.get(source.text_field, "")
            if text:
                yield RawDocument(str(text), row.get("attribution"))


def _iter_hf_json_gz(source: Source) -> Iterator[RawDocument]:
    from huggingface_hub import HfApi

    api = HfApi()
    files = sorted(
        path for path in api.list_repo_files(
            source.id, repo_type="dataset", revision=source.revision
        )
        if fnmatch.fnmatch(path, source.files)
    )
    if not files:
        raise RuntimeError(f"{source.id}: no files match {source.files!r}")

    for path in files:
        url = (
            f"https://huggingface.co/datasets/{source.id}/resolve/"
            f"{source.revision}/{path}"
        )
        yield from _iter_remote_gzip(url)


def _iter_remote_gzip(url: str) -> Iterator[RawDocument]:
    import requests

    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            with requests.get(
                url,
                stream=True,
                timeout=(30, 300),
                headers={"User-Agent": "keyboard-model/0.1"},
            ) as response:
                response.raise_for_status()
                response.raw.decode_content = False
                with gzip.GzipFile(fileobj=response.raw) as handle:
                    for line in handle:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        text = row.get("text", "")
                        if not text:
                            continue
                        metadata = row.get("metadata") or {}
                        yield RawDocument(
                            str(text),
                            metadata.get("url"),
                        )
            return
        except (OSError, ValueError, requests.RequestException) as error:
            last_error = error
            if attempt == 3:
                break
            time.sleep(2 * attempt)
    raise RuntimeError(f"could not stream {url}: {last_error}")


def _iter_oasst(source: Source) -> Iterator[RawDocument]:
    from datasets import load_dataset

    dataset = load_dataset(
        source.id,
        source.config,
        split=source.split,
        streaming=True,
        revision=source.revision,
    )

    trees: dict[str, list[dict]] = {}
    for row in dataset:
        tree_id = row.get("message_tree_id") or row.get("message_id")
        if not tree_id:
            continue
        trees.setdefault(str(tree_id), []).append(dict(row))

    page = f"https://huggingface.co/datasets/{source.id}"
    for tree_id in sorted(trees):
        messages = {}
        for row in trees[tree_id]:
            message_id = str(row.get("message_id") or "")
            text = str(row.get("text") or "").strip()
            if not message_id or not text:
                continue
            if row.get("deleted") or row.get("synthetic"):
                continue
            if str(row.get("lang") or "").lower() != "en":
                continue
            messages[message_id] = row
        if not messages:
            continue

        children: dict[str, list[str]] = {message_id: [] for message_id in messages}
        roots = []
        for message_id, row in messages.items():
            parent_id = str(row.get("parent_id") or "")
            if parent_id in messages:
                children[parent_id].append(message_id)
            else:
                roots.append(message_id)
        for message_id in children:
            children[message_id].sort(
                key=lambda child: (
                    messages[child].get("rank")
                    if messages[child].get("rank") is not None
                    else 10**6,
                    child,
                )
            )

        # One document per root-to-leaf conversation.  Rank orders siblings
        # best first, which keeps the preferred replies in the mix.  A tree
        # with heavy branching is capped so it cannot explode.
        for root in sorted(roots):
            emitted = 0
            stack: list[tuple[str, list[str]]] = [(root, [root])]
            while stack and emitted < 500:
                message_id, path = stack.pop()
                next_ids = children.get(message_id, [])
                if not next_ids:
                    turns = [str(messages[item]["text"]).strip() for item in path]
                    if len(turns) >= 2:
                        yield RawDocument("\n".join(turns), page)
                        emitted += 1
                    continue
                for child in reversed(next_ids):
                    stack.append((child, path + [child]))
