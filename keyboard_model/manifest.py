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


def _recorded_source(manifest: dict[str, Any], kind: str) -> str | None:
    """The source path the run recorded for its tap config or layout."""
    taps = manifest.get("taps", {})
    source = taps.get(f"{kind}_source_path") or taps.get(f"{kind}_path")
    return str(source) if source else None


def _git_show(manifest: dict[str, Any], kind: str) -> str | None:
    """The git command that prints a recorded source file inside the repo."""
    source = _recorded_source(manifest, kind)
    if source is None:
        return None
    path = Path(source)
    if not path.is_absolute():
        path = REPO_ROOT / path
    try:
        relative = path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return None
    commit = str(manifest.get("git", {}).get("commit", "") or "<commit>")
    return f"git show {commit}:{relative}"


def _recovery_hint(manifest: dict[str, Any], kind: str) -> str:
    source = _recorded_source(manifest, kind)
    parts = [f"recorded source {source}"] if source else ["no recorded source"]
    git_show = _git_show(manifest, kind)
    if git_show:
        parts.append(f"`{git_show}`")
    return "; ".join(parts)


def run_tap_paths(
    manifest: dict[str, Any], run_dir: str | Path
) -> tuple[Path, Path]:
    """A run's tap config and layout paths, checked against its recorded hashes.

    New runs store copies in their own directory, recorded relative to that
    directory, so the copies keep working after the run directory is moved or
    copied.  Older runs point at absolute paths; if one is missing or changed,
    the error names the recorded source and, when it is inside the repo, the
    git command that recovers the version the run trained with.
    """
    taps = manifest["taps"]
    run_dir = Path(run_dir)
    paths: list[Path] = []
    changed: list[tuple[str, str]] = []
    for kind, label in (("config", "tap config"), ("layout", "layout")):
        recorded = Path(taps[f"{kind}_path"])
        path = recorded if recorded.is_absolute() else run_dir / recorded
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
            f"{label} ({_recovery_hint(manifest, kind)})"
            for label, kind in changed
        )
        raise RuntimeError(
            f"changed since the run trained: {labels}; recover the version it "
            f"trained with: {hints}"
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
