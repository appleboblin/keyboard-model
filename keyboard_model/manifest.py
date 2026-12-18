"""Manifest and checksum helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_show(manifest: dict[str, Any], kind: str) -> str:
    """The git command that prints a run's configured tap file."""
    taps = manifest.get("taps", {})
    source = taps.get(f"{kind}_source_path") or taps.get(f"{kind}_path")
    relative: str | None = None
    if source:
        path = Path(source)
        if path.is_absolute():
            try:
                relative = path.resolve().relative_to(REPO_ROOT).as_posix()
            except ValueError:
                relative = None
        else:
            relative = path.as_posix()
    if relative is None:
        raw_taps = manifest.get("config", {}).get("raw", {}).get("taps", {})
        value = raw_taps.get(kind) if isinstance(raw_taps, dict) else None
        if isinstance(value, str) and value:
            path = Path(value)
            if path.is_absolute():
                try:
                    relative = path.resolve().relative_to(REPO_ROOT).as_posix()
                except ValueError:
                    relative = path.as_posix()
            else:
                relative = path.as_posix()
    if relative is None:
        relative = source or f"configs/{kind}.toml"
    commit = str(manifest.get("git", {}).get("commit", "") or "<commit>")
    return f"git show {commit}:{relative}"


def run_tap_paths(manifest: dict[str, Any]) -> tuple[Path, Path]:
    """A run's tap config and layout paths, checked against its recorded hashes.

    New runs store copies in their own directory, so their paths keep working
    after the shipped files change.  Older runs point at the repository files;
    if one changed, the error gives the git command that recovers the version
    the run trained with.
    """
    taps = manifest["taps"]
    paths: list[Path] = []
    changed: list[tuple[str, str]] = []
    for kind, label in (("config", "tap config"), ("layout", "layout")):
        path = Path(taps[f"{kind}_path"])
        expected = taps.get(f"{kind}_sha256")
        try:
            actual = sha256_file(path)
        except OSError:
            actual = ""
        if expected is not None and actual != expected:
            changed.append((label, kind))
        paths.append(path)
    if changed:
        labels = ", ".join(label for label, _ in changed)
        hints = "; ".join(
            f"{label} (`{_git_show(manifest, kind)}`)"
            for label, kind in changed
        )
        raise RuntimeError(
            f"changed since the run trained: {labels}; recover the version it "
            f"trained with using {hints}"
        )
    return paths[0], paths[1]


def write_manifest(path: str | Path, manifest: dict[str, Any]) -> None:
    path = Path(path)
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def read_manifest(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
