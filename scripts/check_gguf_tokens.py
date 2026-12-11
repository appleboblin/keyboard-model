"""Check that a GGUF tokenizer can spell text outside its vocabulary.

The tokenizer from #3 had no byte fallback, so llama-tokenize aborted (exit
134) on a newline or an emoji.  This runs llama.cpp's own tokenizer on those
inputs against an exported GGUF and prints the token ids it produced.

    python scripts/check_gguf_tokens.py --gguf runs/smoke-bytes/gguf/model-q6_k.gguf

Run it inside `nix develop`, where llama-tokenize is on PATH.
"""

from __future__ import annotations

import argparse
import ast
import shutil
import subprocess
import sys
from pathlib import Path

INPUTS = (
    ("newline", "hello\nworld"),
    ("flag emoji", "🇬🇧"),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", required=True, type=Path)
    return parser.parse_args(argv)


def tokenize(tool: str, gguf: Path, text: str) -> tuple[int, list[int], str]:
    completed = subprocess.run(
        [tool, "-m", str(gguf), "-p", text, "--ids", "--log-disable"],
        check=False,
        capture_output=True,
        text=True,
    )
    ids: list[int] = []
    if completed.returncode == 0:
        try:
            parsed = ast.literal_eval(completed.stdout.strip())
        except (SyntaxError, ValueError):
            parsed = None
        if isinstance(parsed, list) and all(
            isinstance(value, int) for value in parsed
        ):
            ids = parsed
    return completed.returncode, ids, completed.stderr[-2000:]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.gguf.is_file():
        print(f"no GGUF at {args.gguf}", file=sys.stderr)
        return 1
    tool = shutil.which("llama-tokenize")
    if tool is None:
        print("llama-tokenize is not on PATH; run inside `nix develop`", file=sys.stderr)
        return 1

    failed = 0
    for name, text in INPUTS:
        returncode, ids, stderr = tokenize(tool, args.gguf, text)
        if returncode != 0 or not ids:
            failed += 1
            print(f"{name}: FAILED (exit {returncode}, {len(ids)} tokens)")
            if stderr:
                print(stderr, file=sys.stderr)
            continue
        shown = ", ".join(str(value) for value in ids[:16])
        more = "" if len(ids) <= 16 else f", ... ({len(ids)} total)"
        print(f"{name}: {text!r} -> [{shown}{more}]")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
