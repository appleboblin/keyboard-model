"""Build the training shards for a mix config.

Usage:
    python -m keyboard_model.download --config configs/open-30.toml
    python -m keyboard_model.download --config configs/open-30.toml \
        --output data/open-30-scale-0.001 --scale 0.001
    python -m keyboard_model.download --config configs/open-30.toml \
        --output data/open-30-one-core --jobs 1
"""

from __future__ import annotations

import argparse
import gc
import multiprocessing
import os
import sys
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Iterator

from .clean import clean_document
from .config import Config, Source, load_config
from .manifest import write_manifest
from .sample import ShardWriter, estimated_tokens, text_hash
from .sources import RawDocument, document_allowed, iter_source


def _human_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TiB"


def _prepare_output(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(
            f"{path} already has files; choose a new output directory"
        )
    path.mkdir(parents=True, exist_ok=True)


def _clean_one(text: str, source: Source) -> tuple[str | None, bytes | None]:
    cleaned = clean_document(text, source)
    if cleaned is None:
        return None, None
    return cleaned, text_hash(cleaned)


def _iter_filtered(
    source: Source, cache_dir: Path
) -> Iterator[RawDocument]:
    # Keep the source's stream and close it as soon as the token target is
    # reached.  Streaming datasets hold parquet readers open until the
    # iterator is closed, not when it is merely dropped.
    documents = iter_source(source, cache_dir)
    try:
        for raw in documents:
            if document_allowed(source, raw):
                yield raw
    finally:
        documents.close()


def _iter_cleaned(
    source: Source,
    cache_dir: Path,
    jobs: int,
    batch_size: int = 128,
) -> Iterator[tuple[RawDocument, str | None, bytes | None]]:
    raws = _iter_filtered(source, cache_dir)
    if jobs <= 1:
        for raw in raws:
            cleaned, digest = _clean_one(raw.text, source)
            yield raw, cleaned, digest
        return

    worker = partial(_clean_one, source=source)
    pool = multiprocessing.get_context("fork").Pool(processes=jobs)
    try:
        batch: list[RawDocument] = []
        for raw in raws:
            batch.append(raw)
            if len(batch) < batch_size:
                continue
            results = pool.map(worker, [item.text for item in batch], chunksize=8)
            for item, (cleaned, digest) in zip(batch, results):
                yield item, cleaned, digest
            batch = []
        if batch:
            results = pool.map(worker, [item.text for item in batch], chunksize=8)
            for item, (cleaned, digest) in zip(batch, results):
                yield item, cleaned, digest
    finally:
        pool.close()
        pool.join()


def build(
    config: Config,
    output_dir: Path,
    *,
    scale: float = 1.0,
    max_shard_bytes: int = 256 * 1024 * 1024,
    jobs: int | None = None,
) -> dict:
    if scale <= 0:
        raise ValueError("--scale must be positive")
    jobs = (os.cpu_count() or 1) if jobs is None else jobs
    if jobs <= 0:
        raise ValueError("--jobs must be positive")
    _prepare_output(output_dir)
    shards_dir = output_dir / "shards"
    # Keep every download inside the data directory.
    cache_dir = output_dir / ".cache" / "huggingface"
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_HUB_CACHE"] = str(cache_dir / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(cache_dir / "datasets")
    source_cache = output_dir / ".cache" / "sources"

    started = time.monotonic()
    sources_manifest = []
    all_shards = []
    total_documents = 0
    total_characters = 0
    total_tokens = 0
    total_unique_documents = 0

    for source in config.sources:
        source_started = time.monotonic()
        writer = ShardWriter(shards_dir, source.name, max_bytes=max_shard_bytes)
        seen: set[bytes] = set()
        target_output = max(source.repeat, int(round(source.tokens * scale)))
        target_unique = max(1, target_output // source.repeat)

        unique_documents = 0
        unique_characters = 0
        unique_tokens = 0
        target_met = False

        print(
            f"{source.name}: target {target_output:,} tokens "
            f"(repeat {source.repeat}, scale {scale:g})",
            flush=True,
        )

        cleaner = _iter_cleaned(source, source_cache, jobs)
        try:
            for raw, text, digest in cleaner:
                if unique_tokens >= target_unique:
                    target_met = True
                    break
                if text is None or digest is None:
                    continue
                if digest in seen:
                    continue
                seen.add(digest)
                tokens = estimated_tokens(text)
                record = {
                    "text": text,
                    "source": source.name,
                    "licence": source.licence,
                    "attribution": raw.attribution or source.attribution,
                }
                for _ in range(source.repeat):
                    writer.write(record)
                unique_documents += 1
                unique_characters += len(text)
                unique_tokens += tokens
        finally:
            cleaner.close()
            # Release the closed stream while the interpreter is still here:
            # datasets and pyarrow keep cycles around their parquet readers
            # that otherwise only get collected during shutdown.
            gc.collect()

        shards = writer.close()
        target_met = target_met or unique_tokens >= target_unique
        elapsed = time.monotonic() - source_started
        documents = unique_documents * source.repeat
        characters = unique_characters * source.repeat
        tokens = unique_tokens * source.repeat
        source_manifest = {
            "name": source.name,
            "kind": source.kind,
            "id": source.id,
            "revision": source.revision,
            "url": source.url,
            "sha256": source.sha256,
            "format": source.format,
            "min_date": source.min_date,
            "licence_contains": source.licence_contains,
            "licence_excludes": source.licence_excludes,
            "max_records_per_file": source.max_records_per_file,
            "licence": source.licence,
            "attribution": source.attribution,
            "clean": source.clean,
            "english": source.english,
            "tokens_requested": int(round(source.tokens * scale)),
            "repeat": source.repeat,
            "scale": scale,
            "target_met": target_met,
            "documents": documents,
            "unique_documents": unique_documents,
            "characters": characters,
            "unique_characters": unique_characters,
            "estimated_tokens": tokens,
            "unique_estimated_tokens": unique_tokens,
            "shards": shards,
            "seconds": round(elapsed, 1),
        }
        sources_manifest.append(source_manifest)
        all_shards.extend(shards)
        total_documents += documents
        total_characters += characters
        total_tokens += tokens
        total_unique_documents += unique_documents

        status = "" if target_met else " (source exhausted first)"
        print(
            f"  {documents:,} documents, {characters:,} characters, "
            f"~{tokens:,} tokens, {_human_bytes(characters)} in {elapsed:.0f}s{status}",
            flush=True,
        )

    elapsed = time.monotonic() - started
    manifest = {
        "name": config.name,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "build_seconds": round(elapsed, 1),
        "scale": scale,
        "seed": config.seed,
        "jobs": jobs,
        "token_estimate": "characters / 4",
        "config": {
            "path": str(config.path),
            "sha256": config.sha256,
            "data": config.raw,
        },
        "sources": sources_manifest,
        "shards": all_shards,
        "total": {
            "documents": total_documents,
            "unique_documents": total_unique_documents,
            "characters": total_characters,
            "estimated_tokens": total_tokens,
            "shards": len(all_shards),
        },
        "notes": [
            "Estimated tokens are characters divided by four, as in "
            "docs/ml/CHAT_DATA.md section 1.3.",
            "Documents in a source with repeat > 1 are written once per repeat; "
            "the token target includes repeats.",
            "Held-out documents are chosen by their text hash, not their "
            "position, so every copy of a repeated document lands on the same "
            "side of the split (keyboard_model.data).",
        ],
    }
    write_manifest(output_dir / "manifest.json", manifest)

    print(
        f"total: {total_documents:,} documents, {total_characters:,} characters, "
        f"~{total_tokens:,} tokens, {_human_bytes(total_characters)} in {elapsed:.0f}s",
        flush=True,
    )
    print(f"manifest: {output_dir / 'manifest.json'}", flush=True)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="TOML mix config")
    parser.add_argument(
        "--output",
        help="output directory (default: data/<config name>)",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="multiply every source's token target, e.g. 0.001",
    )
    parser.add_argument(
        "--max-shard-mib",
        type=int,
        default=256,
        help="rotate JSONL shards at this size (default: 256)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=os.cpu_count() or 1,
        help="worker processes for cleaning (default: every CPU)",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    output = Path(args.output) if args.output else Path("data") / config.name
    try:
        build(
            config,
            output,
            scale=args.scale,
            max_shard_bytes=args.max_shard_mib * 1024 * 1024,
            jobs=args.jobs,
        )
    except FileExistsError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    status = main()
    # A finished streamed dataset can still leave a pyarrow scan thread
    # behind; letting the interpreter tear it down made the command hang
    # after the manifest was written (issue #15).  Every shard, the manifest
    # and the log lines are closed or flushed by now, so exit directly.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)
