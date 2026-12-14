"""Stream documents from the sources named in a mix config.

Nothing here downloads a whole dataset: the Hugging Face adapters stream
parquet files, and the Common Pile JSON adapters stream the gzip members over
HTTP and stop when the caller stops iterating.
"""

from __future__ import annotations

import bz2
import fnmatch
import gzip
import hashlib
import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from .config import Source


@dataclass(frozen=True)
class RawDocument:
    text: str
    attribution: str | None = None
    created: str | None = None
    licence: str | None = None


def iter_source(source: Source, cache_dir: Path | None = None) -> Iterator[RawDocument]:
    if cache_dir is None:
        cache_dir = Path(tempfile.mkdtemp(prefix="keyboard-model-sources-"))
    if source.kind == "hf":
        yield from _iter_hf(source)
    elif source.kind == "hf-json-gz":
        yield from _iter_hf_json_gz(source)
    elif source.kind == "hf-oasst":
        yield from _iter_oasst(source)
    elif source.kind == "jsonl":
        yield from _iter_jsonl(source)
    elif source.kind == "url":
        yield from _iter_url(source, cache_dir)
    elif source.kind == "github":
        yield from _iter_github(source, cache_dir)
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
    # Hold the row iterator and close it in the generator's finally below;
    # datasets only releases its parquet reader when the iterator is closed.
    rows = iter(dataset)
    try:
        for row in rows:
            text = row.get(source.text_field)
            if not text:
                continue
            yield RawDocument(str(text), row.get("url"))
    finally:
        rows.close()


def _iter_jsonl(source: Source) -> Iterator[RawDocument]:
    with open(source.path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = row.get(source.text_field, "")
            if text:
                yield RawDocument(
                    str(text),
                    row.get("attribution"),
                    row.get("created") or row.get("date"),
                    row.get("licence") or row.get("license"),
                )


def document_allowed(source: Source, document: RawDocument) -> bool:
    """Apply a source's date and licence filters to one raw document."""
    if source.min_date is not None:
        created = document.created or ""
        if created[: len(source.min_date)] < source.min_date:
            return False
    if source.licence_contains:
        if source.licence_contains.lower() not in (document.licence or "").lower():
            return False
    if source.licence_excludes:
        if source.licence_excludes.lower() in (document.licence or "").lower():
            return False
    return True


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
        count = 0
        for document in _iter_remote_gzip(url):
            if not document_allowed(source, document):
                continue
            yield document
            count += 1
            if (
                source.max_records_per_file is not None
                and count >= source.max_records_per_file
            ):
                break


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
                        licences = metadata.get("all_licenses")
                        if licences:
                            licence = " | ".join(str(item) for item in licences)
                        else:
                            licence = metadata.get("license")
                        yield RawDocument(
                            str(text),
                            metadata.get("url"),
                            row.get("created"),
                            licence,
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
    rows = iter(dataset)
    try:
        for row in rows:
            tree_id = row.get("message_tree_id") or row.get("message_id")
            if not tree_id:
                continue
            trees.setdefault(str(tree_id), []).append(dict(row))
    finally:
        rows.close()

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


def _iter_url(source: Source, cache_dir: Path) -> Iterator[RawDocument]:
    path = _download(
        source.url,
        cache_dir=cache_dir,
        name=source.name,
        sha256=source.sha256,
    )
    yield from _iter_file(path, source)


def _iter_github(source: Source, cache_dir: Path) -> Iterator[RawDocument]:
    for path in _github_files(source.id, source.revision, source.files):
        url = f"https://raw.githubusercontent.com/{source.id}/{source.revision}/{path}"
        local = _download(
            url,
            cache_dir=cache_dir,
            name=f"{source.name}-{path.replace('/', '-')}",
        )
        yield from _iter_file(local, source)


def _github_files(repository: str, revision: str, pattern: str) -> list[str]:
    import requests

    url = (
        f"https://api.github.com/repos/{repository}/git/trees/"
        f"{revision}?recursive=1"
    )
    response = requests.get(
        url,
        timeout=(30, 120),
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "keyboard-model/0.1",
        },
    )
    if response.status_code == 403:
        raise RuntimeError(
            f"GitHub API refused the file listing for {repository}: "
            "rate limit; set GITHUB_TOKEN or retry later"
        )
    response.raise_for_status()
    payload = response.json()
    if payload.get("truncated"):
        raise RuntimeError(
            f"GitHub API truncated the file listing for {repository}; "
            "pin a narrower files pattern"
        )
    files = sorted(
        entry["path"]
        for entry in payload.get("tree", [])
        if entry.get("type") == "blob"
        and fnmatch.fnmatch(entry["path"], pattern)
    )
    if not files:
        raise RuntimeError(
            f"{repository}@{revision}: no files match {pattern!r}"
        )
    return files


def _download(
    url: str,
    *,
    cache_dir: Path,
    name: str,
    sha256: str = "",
) -> Path:
    import requests

    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = name.replace("/", "-")
    if sha256:
        stem = f"{stem}-{sha256[:12]}"
    suffix = Path(url.split("?", 1)[0]).suffix
    path = cache_dir / f"{stem}{suffix}"
    if path.exists():
        if not sha256 or _sha256_file(path) == sha256:
            return path

    part = path.with_suffix(path.suffix + ".part")
    digest = hashlib.sha256()
    try:
        with requests.get(
            url,
            stream=True,
            timeout=(30, 600),
            headers={"User-Agent": "keyboard-model/0.1"},
        ) as response:
            response.raise_for_status()
            with part.open("wb") as handle:
                for chunk in response.iter_content(1024 * 1024):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    digest.update(chunk)
        if sha256 and digest.hexdigest() != sha256:
            raise RuntimeError(
                f"{url}: sha256 mismatch (got {digest.hexdigest()}, "
                f"expected {sha256})"
            )
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)
    return path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iter_file(path: Path, source: Source) -> Iterator[RawDocument]:
    compression = source.compression
    if compression == "auto":
        if path.suffix == ".gz":
            compression = "gzip"
        elif path.suffix == ".bz2":
            compression = "bz2"
        else:
            compression = "none"

    if compression == "gzip":
        handle = gzip.open(path, "rt", encoding="utf-8")
    elif compression == "bz2":
        handle = bz2.open(path, "rt", encoding="utf-8")
    else:
        handle = path.open(encoding="utf-8")

    with handle:
        if source.format == "lines":
            for line in handle:
                text = line.strip()
                if text:
                    yield RawDocument(text)
        elif source.format == "tsv":
            for line in handle:
                fields = line.rstrip("\n").split("\t")
                text = fields[-1].strip()
                if text:
                    yield RawDocument(text)
        else:
            yield from _iter_json_records(json.load(handle), source.format)


def _iter_json_records(data, format: str) -> Iterator[RawDocument]:
    if format == "topical-chat":
        conversations = data.values() if isinstance(data, dict) else data
        for conversation in conversations:
            if not isinstance(conversation, dict):
                continue
            turns = [
                str(message.get("message", "")).strip()
                for message in conversation.get("content", [])
                if isinstance(message, dict)
            ]
            text = "\n".join(turn for turn in turns if turn)
            if text:
                yield RawDocument(text)
    elif format == "taskmaster":
        for conversation in data:
            turns = [
                str(utterance.get("text", "")).strip()
                for utterance in conversation.get("utterances", [])
                if isinstance(utterance, dict)
            ]
            text = "\n".join(turn for turn in turns if turn)
            if text:
                yield RawDocument(text)
    elif format == "sgd":
        for dialogue in data:
            turns = [
                str(turn.get("utterance", "")).strip()
                for turn in dialogue.get("turns", [])
                if isinstance(turn, dict)
            ]
            text = "\n".join(turn for turn in turns if turn)
            if text:
                yield RawDocument(text)
    else:  # pragma: no cover - config validation catches this
        raise ValueError(f"unknown JSON format {format!r}")
