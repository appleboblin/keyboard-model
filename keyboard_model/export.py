"""Export a trained run to a Hugging Face directory and a Q6_K GGUF file.

llama.cpp's own ``convert_hf_to_gguf.py`` reads the Hugging Face layout and
``llama-quantize`` makes the Q6_K file.  Both come from the llama.cpp pinned in
the dev shell.  The final check loads the GGUF with ``llama-cli`` and prints a
next word for five prompts.

    python -m keyboard_model.export --run runs/smoke
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import sentencepiece as spm
import torch
from safetensors.torch import save_file

from .data import load_tokenizer
from .llama_backend import (
    LETTERS_INFO_NAME,
    LETTERS_NAME,
    check_letters_match_gguf,
    write_letter_embeddings,
)
from .manifest import run_tap_paths, sha256_file, write_manifest
from .model import ModelConfig
from .predict import NEXT_WORD_PROMPTS, sample
from .tokenizer import SPECIAL_TOKENS


def _write_json(path: Path, data: Any) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_hf_directory(
    run_dir: Path,
    payload: dict[str, Any],
    tokenizer_path: Path,
    taps_settings: dict[str, Any],
) -> Path:
    """Write the Hugging Face files llama.cpp's converter expects."""
    hf_dir = run_dir / "hf"
    if hf_dir.exists() and any(hf_dir.iterdir()):
        raise FileExistsError(f"{hf_dir} is not empty")
    hf_dir.mkdir(parents=True, exist_ok=True)

    config = ModelConfig(**payload["model_config"])
    hf_config = config.to_hf_dict()
    hf_config["torch_dtype"] = "float16"
    _write_json(hf_dir / "config.json", hf_config)

    state = {
        name: tensor.to(torch.float16)
        for name, tensor in payload["model"].items()
    }
    save_file(state, str(hf_dir / "model.safetensors"), metadata={"format": "pt"})

    model_path = tokenizer_path / "tokenizer.model"
    if not model_path.is_file():
        model_path = tokenizer_path
    shutil.copyfile(model_path, hf_dir / "tokenizer.model")
    # The reserved pieces are listed as special so llama.cpp's converter marks
    # them as control tokens. Otherwise llama.cpp splits "<typed_start>" in a
    # prompt into ordinary text pieces and the model never sees the marker.
    pieces = spm.SentencePieceProcessor(model_file=str(model_path))
    added_tokens = {
        str(pieces.piece_to_id(piece)): {
            "content": piece,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "single_word": False,
            "special": True,
        }
        for piece in SPECIAL_TOKENS
    }
    _write_json(
        hf_dir / "tokenizer_config.json",
        {
            "tokenizer_class": "LlamaTokenizer",
            "add_bos_token": True,
            "add_eos_token": False,
            "model_max_length": config.max_position_embeddings,
            "bos_token": "<s>",
            "eos_token": "</s>",
            "pad_token": "<unk>",
            "added_tokens_decoder": added_tokens,
        },
    )
    _write_json(
        hf_dir / "special_tokens_map.json",
        {
            "bos_token": "<s>",
            "eos_token": "</s>",
            "pad_token": "<unk>",
        },
    )
    _write_json(
        hf_dir / "taps.json",
        {
            "schema": 1,
            "typed_start_id": payload["tokenizer"]["typed_start_id"],
            "typed_end_id": payload["tokenizer"]["typed_end_id"],
            "letter_token_ids": payload["tokenizer"]["letter_token_ids"],
            "blend_k": taps_settings.get("blend_k"),
            "blend_temperature": taps_settings.get("blend_temperature"),
            "note": (
                "A tap is the weighted sum of the embedding rows for its "
                "nearest k letters, using the bare (not word-initial) pieces."
            ),
        },
    )
    return hf_dir


def _run(command: list[str], env: dict[str, str] | None = None) -> dict[str, Any]:
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    return {
        "command": " ".join(command),
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def convert_gguf(
    hf_dir: Path,
    output_dir: Path,
    quantization: str = "Q6_K",
    llama_cpp_src: Path | None = None,
) -> dict[str, Any]:
    """Convert to f16 GGUF and quantise it with llama.cpp's own tools."""
    source = llama_cpp_src or (
        Path(os.environ["LLAMA_CPP_SRC"]) if os.environ.get("LLAMA_CPP_SRC") else None
    )
    if source is None or not (source / "convert_hf_to_gguf.py").is_file():
        raise RuntimeError(
            "LLAMA_CPP_SRC is not set to a llama.cpp source tree; run inside "
            "`nix develop` or pass --llama-cpp-src"
        )
    quantize = shutil.which("llama-quantize")
    if quantize is None:
        raise RuntimeError("llama-quantize is not on PATH; run inside `nix develop`")

    output_dir.mkdir(parents=True, exist_ok=True)
    f16_path = output_dir / "model-f16.gguf"
    target = output_dir / f"model-{quantization.lower()}.gguf"
    converter = _run(
        [
            sys.executable,
            str(source / "convert_hf_to_gguf.py"),
            str(hf_dir),
            "--outfile",
            str(f16_path),
            "--outtype",
            "f16",
        ]
    )
    if converter["returncode"] != 0:
        raise RuntimeError(
            "convert_hf_to_gguf.py failed:\n" + converter["stderr"][-4000:]
        )
    quantized = _run([quantize, str(f16_path), str(target), quantization])
    if quantized["returncode"] != 0:
        raise RuntimeError(
            "llama-quantize failed:\n" + quantized["stderr"][-4000:]
        )
    return {
        "converter": converter,
        "quantizer": quantized,
        "f16": {
            "path": str(f16_path),
            "bytes": f16_path.stat().st_size,
            "sha256": sha256_file(f16_path),
        },
        "gguf": {
            "path": str(target),
            "bytes": target.stat().st_size,
            "sha256": sha256_file(target),
            "quantization": quantization,
        },
    }


def check_with_llama_cli(path: Path, prompts: tuple[str, ...]) -> list[dict[str, Any]]:
    """Run llama.cpp's completion tool for each prompt and keep the text.

    In this llama.cpp build ``llama-cli`` is the chat tool and needs a chat
    template, which a base model does not have; ``llama-completion`` is the
    same build's plain completion tool.  If only ``llama-cli`` is installed,
    use it with a plain Llama 2 template so the load check still runs.
    """
    completion = shutil.which("llama-completion")
    chat = shutil.which("llama-cli")
    tool = completion or chat
    if tool is None:
        raise RuntimeError("llama.cpp tools are not on PATH; run inside `nix develop`")
    results = []
    for prompt in prompts:
        # The same frame the model was trained on: a next word is a typed
        # word with no taps. llama.cpp reads the markers as special tokens.
        framed = prompt.strip() + "<typed_start><typed_end>"
        command = [
            tool,
            "-m",
            str(path),
            "-p",
            framed,
            "-n",
            "8",
            "--temp",
            "0",
            "--top-k",
            "1",
            "--no-display-prompt",
        ]
        if completion is None:
            command.extend(["--chat-template", "llama2", "-st"])
        result = _run(command)
        if result["returncode"] != 0:
            raise RuntimeError(
                f"{Path(tool).name} failed for {prompt!r}:\n{result['stderr'][-4000:]}"
            )
        text = result["stdout"].strip()
        results.append(
            {
                "prompt": prompt,
                "tool": Path(tool).name,
                "output": text,
                "returncode": result["returncode"],
            }
        )
    return results


def check_chat_load(path: Path, prompt: str) -> dict[str, Any] | None:
    """Also load the GGUF with llama-cli, the chat tool in this build.

    ``llama-cli`` needs a chat template even for a base model; the Llama 2
    template is the simplest one this build accepts.  This is a load check,
    not the next-word check (that is ``llama-completion`` above).
    """
    cli = shutil.which("llama-cli")
    if cli is None:
        return None
    result = _run(
        [
            cli,
            "-m",
            str(path),
            "-p",
            prompt,
            "-n",
            "4",
            "--temp",
            "0",
            "--top-k",
            "1",
            "--no-display-prompt",
            "--chat-template",
            "llama2",
            "-st",
        ]
    )
    return {
        "tool": "llama-cli",
        "chat_template": "llama2",
        "command": result["command"],
        "returncode": result["returncode"],
        "stdout": result["stdout"],
        "stderr_tail": result["stderr"][-1000:],
    }


def run_export(
    run_dir: Path,
    checkpoint: Path | None = None,
    quantization: str = "Q6_K",
    llama_cpp_src: Path | None = None,
    skip_check: bool = False,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    output_dir = (output_dir or run_dir).resolve()
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    run_tap_paths(manifest, run_dir)
    if checkpoint is None:
        checkpoint = (
            run_dir / "final.pt" if (run_dir / "final.pt").is_file() else run_dir / "latest.pt"
        )
    if not checkpoint.is_file():
        raise FileNotFoundError(f"no checkpoint at {checkpoint}")

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    tokenizer = load_tokenizer(manifest["tokenizer"]["path"])
    if payload["tokenizer"]["model_sha256"] != tokenizer.model_sha256:
        raise RuntimeError("the checkpoint and the tokenizer do not match")

    hf_dir = write_hf_directory(
        output_dir,
        payload,
        Path(manifest["tokenizer"]["path"]),
        manifest["taps"]["settings"],
    )
    conversion = convert_gguf(
        hf_dir, output_dir / "gguf", quantization, llama_cpp_src
    )
    letters = write_letter_embeddings(
        payload["model"], payload["tokenizer"]["letter_token_ids"], output_dir / "gguf"
    )
    check_letters_match_gguf(output_dir / "gguf")
    checks: list[dict[str, Any]] = []
    chat_load: dict[str, Any] | None = None
    if not skip_check:
        checks = check_with_llama_cli(
            Path(conversion["gguf"]["path"]), NEXT_WORD_PROMPTS
        )
        chat_load = check_chat_load(
            Path(conversion["gguf"]["path"]), "The weather is really"
        )

    samples = sample(run_dir, checkpoint=checkpoint, device="cpu")
    samples_path = output_dir / "samples.json"
    samples_path.write_text(
        json.dumps(samples, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    manifest["export"] = {
        "checkpoint": str(checkpoint.resolve()),
        "hf_dir": str(hf_dir),
        "output_dir": str(output_dir),
        "quantization": quantization,
        "conversion": conversion,
        "letter_embeddings": str(letters),
        "llama_cli_checks": checks,
        "llama_cli_load": chat_load,
        "samples": str(samples_path),
    }
    write_manifest(manifest_path, manifest)
    return manifest["export"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--quantization", default="Q6_K")
    parser.add_argument("--llama-cpp-src", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="directory for hf/, gguf/ and samples.json (default: the run)",
    )
    parser.add_argument("--skip-check", action="store_true")
    parser.add_argument(
        "--letters-only",
        action="store_true",
        help=(
            "only write gguf/letter-embeddings.f32 for a run exported before it "
            "existed, from the checkpoint the run's GGUF was made from"
        ),
    )
    return parser.parse_args(argv)


def write_letters_only(run_dir: Path, checkpoint: Path | None, output_dir: Path | None) -> Path:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    exported = manifest.get("export") or {}
    checkpoint = checkpoint or (Path(exported["checkpoint"]) if exported.get("checkpoint") else None)
    if checkpoint is None or not checkpoint.is_file():
        raise FileNotFoundError(
            "no checkpoint: pass --checkpoint, the one the run's GGUF was made from"
        )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    directory = (output_dir or Path(exported.get("output_dir", run_dir))) / "gguf"
    if not (directory / "model-f16.gguf").is_file():
        raise FileNotFoundError(f"no {directory / 'model-f16.gguf'}: export the run first")
    # Written aside first: a checkpoint changed since the export (a resumed
    # run's best.pt, say) must not replace good rows with wrong ones.
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        staged = Path(scratch)
        write_letter_embeddings(payload["model"], payload["tokenizer"]["letter_token_ids"], staged)
        (staged / "model-f16.gguf").symlink_to((directory / "model-f16.gguf").resolve())
        check_letters_match_gguf(staged)
        for name in (LETTERS_NAME, LETTERS_INFO_NAME):
            os.replace(staged / name, directory / name)
    return directory / LETTERS_NAME


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.letters_only:
        print(f"letters: {write_letters_only(args.run, args.checkpoint, args.output)}")
        return 0
    export = run_export(
        args.run,
        checkpoint=args.checkpoint,
        quantization=args.quantization,
        llama_cpp_src=args.llama_cpp_src,
        skip_check=args.skip_check,
        output_dir=args.output,
    )
    print(f"letters: {export['letter_embeddings']}")
    print(
        f"GGUF {export['conversion']['gguf']['path']} "
        f"({export['conversion']['gguf']['bytes'] / 1_000_000:.2f} MB, "
        f"{export['conversion']['gguf']['quantization']})"
    )
    for check in export["llama_cli_checks"]:
        print(f"  {check['prompt']!r} -> {check['output']!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
