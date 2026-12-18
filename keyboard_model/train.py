"""Train the small keyboard model and save a run manifest and checkpoints.

The model is the ~30 MB-class Llama described in ``keyboard_model.model``.  It
reads the context before the cursor and, for a half-typed word, a sequence of
taps read as blends of the letter pieces.  A batch mixes next-word examples
with typed-word examples at the share in ``configs/train.toml``.

    python -m keyboard_model.train --config configs/train.toml --run runs/smoke

The smoke run uses ``--scale 0.001`` data and stops after about ten minutes.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import queue
import random
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .data import (
    IGNORE_INDEX,
    ExampleSampler,
    Examples,
    TokenizerInfo,
    TrainingExample,
    load_or_build_examples,
    load_tokenizer,
)
from .manifest import read_manifest, run_tap_paths, sha256_file, write_manifest
from .model import KeyboardModel, ModelConfig
from .teacher import cache_record, candidate_rows, load_teacher_cache, teacher_loss
from .taps import load_layout, load_tap_config

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "train.toml"
TAP_CONFIG_COPY = "taps.toml"
LAYOUT_COPY = "layout.toml"


def _write_run_copies(pairs: Sequence[tuple[Path, Path]]) -> None:
    """Copy startup files into a new run directory, all or nothing.

    Each copy lands through a temporary file and a rename, so a failed start
    leaves neither a partial copy nor a run directory that blocks a retry.
    """
    prepared: list[tuple[Path, Path]] = []
    placed: list[Path] = []
    try:
        for source, destination in pairs:
            temporary = destination.with_name(f".{destination.name}.tmp")
            prepared.append((temporary, destination))
            shutil.copyfile(source, temporary)
        for temporary, destination in prepared:
            os.replace(temporary, destination)
            placed.append(destination)
    except BaseException:
        for temporary, _destination in prepared:
            temporary.unlink(missing_ok=True)
        for destination in placed:
            destination.unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class RunConfig:
    name: str
    seed: int
    data_path: Path
    tokenizer_path: Path
    tap_config_path: Path
    layout_path: Path
    model: ModelConfig
    typed_share: float
    context_tokens: int
    max_taps: int
    max_target_tokens: int
    val_fraction: float
    batch_size: int
    learning_rate: float
    min_learning_rate: float
    weight_decay: float
    warmup_steps: int
    grad_clip: float
    minutes: float | None
    max_steps: int | None
    log_every: int
    eval_every: int
    eval_batches: int
    eval_batch_size: int
    checkpoint_every: int
    checkpoint_minutes: float
    checkpoint_keep: int
    device: str
    dtype: str
    raw: dict[str, Any]
    path: Path
    sha256: str
    teacher_path: Path | None = None
    teacher_weight: float = 1.0
    teacher_share: float = 0.25


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    section = raw.get(name, {})
    if not isinstance(section, dict):
        raise ValueError(f"config section [{name}] must be a table")
    return section


def load_run_config(path: str | Path) -> RunConfig:
    import tomllib

    path = Path(path)
    raw = tomllib.loads(path.read_bytes().decode("utf-8"))

    model_raw = dict(_section(raw, "model"))
    allowed = set(ModelConfig.__dataclass_fields__)
    unknown = sorted(set(model_raw) - allowed)
    if unknown:
        raise ValueError(f"{path}: unknown [model] keys: {', '.join(unknown)}")
    model = ModelConfig(**model_raw)

    data_cfg = _section(raw, "data")
    taps_cfg = _section(raw, "taps")
    train = _section(raw, "training")
    teacher_cfg = _section(raw, "teacher")

    def resolved(value: str) -> Path:
        candidate = Path(value)
        return candidate if candidate.is_absolute() else ROOT / candidate

    name = str(raw.get("name", "run"))
    seed = int(raw.get("seed", 20261211))
    minutes_value = train.get("minutes", 10)
    max_steps_value = train.get("max_steps")
    return RunConfig(
        name=name,
        seed=seed,
        data_path=resolved(str(data_cfg.get("path", "data/mix-a-30-scale-0.001"))),
        tokenizer_path=resolved(
            str(data_cfg.get("tokenizer", "data/open-30/tokenizer"))
        ),
        tap_config_path=resolved(str(taps_cfg.get("config", "configs/taps.toml"))),
        layout_path=resolved(
            str(taps_cfg.get("layout", "configs/layouts/qwerty.toml"))
        ),
        model=model,
        typed_share=float(data_cfg.get("typed_share", 0.8)),
        context_tokens=int(data_cfg.get("context_tokens", 32)),
        max_taps=int(data_cfg.get("max_taps", 24)),
        max_target_tokens=int(data_cfg.get("max_target_tokens", 12)),
        val_fraction=float(data_cfg.get("val_fraction", 0.05)),
        batch_size=int(train.get("batch_size", 64)),
        learning_rate=float(train.get("learning_rate", 3e-3)),
        min_learning_rate=float(train.get("min_learning_rate", 3e-4)),
        weight_decay=float(train.get("weight_decay", 0.1)),
        warmup_steps=int(train.get("warmup_steps", 100)),
        grad_clip=float(train.get("grad_clip", 1.0)),
        minutes=float(minutes_value) if minutes_value is not None else None,
        max_steps=int(max_steps_value) if max_steps_value is not None else None,
        log_every=int(train.get("log_every", 20)),
        eval_every=int(train.get("eval_every", 500)),
        eval_batches=int(train.get("eval_batches", 8)),
        eval_batch_size=int(train.get("eval_batch_size", 32)),
        checkpoint_every=int(train.get("checkpoint_every", 1000)),
        checkpoint_minutes=float(train.get("checkpoint_minutes", 30.0)),
        checkpoint_keep=int(train.get("checkpoint_keep", 3)),
        device=str(train.get("device", "auto")),
        dtype=str(train.get("dtype", "bfloat16")),
        raw=raw,
        path=path,
        sha256=sha256_file(path),
        teacher_path=resolved(str(teacher_cfg["path"])) if teacher_cfg.get("path") else None,
        teacher_weight=float(teacher_cfg.get("weight", 1.0)),
        teacher_share=float(teacher_cfg.get("share", 0.25)),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--run", type=Path, default=None)
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="append the run's console output to this file",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="carry on from the run directory's latest checkpoint",
    )
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--tap-config", type=Path, default=None)
    parser.add_argument("--layout", type=Path, default=None)
    parser.add_argument("--minutes", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--typed-share", type=float, default=None)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None)
    parser.add_argument(
        "--teacher", type=Path, default=None,
        help="a teacher cache from keyboard_model.teacher, for next-word examples",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="build the examples and print their counts, then stop",
    )
    parser.add_argument(
        "--no-examples-cache",
        action="store_true",
        help="rebuild the examples every start instead of reusing the data "
        "build's cached arrays",
    )
    return parser.parse_args(argv)


def apply_overrides(config: RunConfig, args: argparse.Namespace) -> RunConfig:
    def resolved(value: Path) -> Path:
        return value if value.is_absolute() else (ROOT / value).resolve()

    values = {field: getattr(config, field) for field in config.__dataclass_fields__}
    if args.data is not None:
        values["data_path"] = resolved(args.data)
    if args.tokenizer is not None:
        values["tokenizer_path"] = resolved(args.tokenizer)
    if args.tap_config is not None:
        values["tap_config_path"] = resolved(args.tap_config)
    if args.layout is not None:
        values["layout_path"] = resolved(args.layout)
    if args.minutes is not None:
        values["minutes"] = args.minutes
    if args.max_steps is not None:
        values["max_steps"] = args.max_steps
    if args.batch_size is not None:
        values["batch_size"] = args.batch_size
    if args.seed is not None:
        values["seed"] = args.seed
    if args.typed_share is not None:
        values["typed_share"] = args.typed_share
    if args.device is not None:
        values["device"] = args.device
    if args.log_every is not None:
        values["log_every"] = args.log_every
    if args.eval_every is not None:
        values["eval_every"] = args.eval_every
    if args.checkpoint_every is not None:
        values["checkpoint_every"] = args.checkpoint_every
    if getattr(args, "teacher", None) is not None:
        values["teacher_path"] = resolved(args.teacher)
    return RunConfig(**values)


def choose_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "PyTorch cannot see a GPU. This training run must not fall back to "
            "the CPU; check the ROCm device with "
            "`python -c 'import torch; print(torch.cuda.is_available())'`."
        )
    return torch.device("cuda")


def git_info() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(
            args,
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    try:
        return {
            "commit": run("git", "rev-parse", "HEAD"),
            "branch": run("git", "rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(run("git", "status", "--porcelain")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "", "branch": "", "dirty": True}


def tap_settings(config: Any) -> dict[str, Any]:
    return {
        "seed": config.seed,
        "blend_k": config.blend_k,
        "blend_temperature": config.blend_temperature,
        "levels": [
            {
                "name": level.name,
                "weight": level.weight,
                "scatter_x": level.scatter_x,
                "scatter_y": level.scatter_y,
                "neighbour": level.neighbour,
                "drop": level.drop,
                "double": level.double,
                "swap": level.swap,
            }
            for level in config.levels
        ],
    }


class BatchPrefetcher:
    """Builds the next batches on a CPU thread while the GPU trains on the
    current one. Batches come out in the order ``make`` builds them, so a
    seeded sampler gives the same batches as building them inline."""

    def __init__(self, make: Any, depth: int = 2) -> None:
        self._queue: queue.Queue = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, args=(make,), daemon=True)
        self._thread.start()

    def _put(self, item: Any) -> None:
        # Never block for good: give up once the training loop has closed us.
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def _run(self, make: Any) -> None:
        try:
            while not self._stop.is_set():
                self._put(make())
        except BaseException as error:  # handed to the training thread
            self._error = error
            self._put(None)

    def next(self) -> Any:
        item = self._queue.get()
        if item is None:
            assert self._error is not None
            raise self._error  # the builder's own error, so the manifest names it
        return item

    def close(self, check: bool = True) -> None:
        """Stop the thread. With ``check``, raise the builder's error even if
        the loop ended before reaching the failed batch: a failed build is a
        data bug, not something to hide behind a finished run."""
        self._stop.set()
        self._thread.join(timeout=5)
        if check and self._error is not None:
            raise self._error


PREFETCH_ERROR = "__prefetch_error__"


def fork_available() -> bool:
    """Whether this platform can fork a batch builder that shares the arrays."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        multiprocessing.get_context("fork")
    except ValueError:
        return False
    return True


def _die_with_parent(parent_pid: int) -> None:
    """Ask the kernel to terminate this process when its parent dies.

    The worker's ``os.getppid()`` checks cover the same case; this also closes
    the window while the worker is inside one build.
    """
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        # PR_SET_PDEATHSIG: send this signal when the parent thread dies.
        if libc.prctl(1, signal.SIGTERM) != 0:
            return
    except (AttributeError, OSError):
        return
    if os.getppid() != parent_pid:
        # The parent died between the fork and the prctl call.
        os._exit(1)


def _prefetch_worker(
    make: Any,
    batches: Any,
    errors: Any,
    stop: Any,
    parent_pid: int,
) -> None:
    """Build batches in a child process, one ahead of the training loop.

    The child is forked before the GPU is initialized, so it inherits the
    examples arrays copy-on-write and never touches CUDA.  Running the Python
    tap simulation here keeps its GIL out of the parent's GPU launches.  The
    items are the raw examples; the parent collates them, which is a few
    milliseconds of tensor work rather than pickling whole batches through
    the queue.

    The child must not outlive its parent: ``kill`` (SIGTERM) kills the parent
    without running its cleanup, so the checks below stop the builder even
    when ``close`` never runs.
    """
    # The parent's SIGTERM handler would raise here instead of letting the
    # kernel's parent-death signal end this process.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    _die_with_parent(parent_pid)
    try:
        while not stop.is_set() and os.getppid() == parent_pid:
            item = make()
            while not stop.is_set() and os.getppid() == parent_pid:
                try:
                    batches.put(item, timeout=0.1)
                    break
                except queue.Full:
                    continue
    except BaseException as error:  # handed to the training process
        errors.put(f"{type(error).__name__}: {error}\n{traceback.format_exc()}")
        while not stop.is_set() and os.getppid() == parent_pid:
            try:
                batches.put(PREFETCH_ERROR, timeout=0.1)
                break
            except queue.Full:
                continue


class ProcessPrefetcher:
    """Builds batches in a separate process, so the main process keeps the GIL.

    A thread that spends most of each step in Python (the tap simulation and
    example construction) competes with the GPU launches for the GIL; on the
    1% build that cost about a fifth of the training rate.  A forked child
    shares the build's arrays without copying them and fills the queue while
    the parent runs the model.
    """

    def __init__(self, make: Any, depth: int = 2) -> None:
        context = multiprocessing.get_context("fork")
        self._batches = context.Queue(maxsize=depth)
        self._errors = context.Queue(maxsize=1)
        self._stop = context.Event()
        self._error: str | None = None
        self._process = context.Process(
            target=_prefetch_worker,
            args=(
                make,
                self._batches,
                self._errors,
                self._stop,
                os.getpid(),
            ),
            daemon=True,
        )
        self._process.start()

    def next(self) -> Any:
        item = self._batches.get()
        if item == PREFETCH_ERROR:
            self._error = self._errors.get(timeout=5)
            raise RuntimeError(self._error)
        return item

    def close(self, check: bool = True) -> None:
        """Stop the child.  With ``check``, surface an error it hit even if the
        loop ended before reaching the failed batch."""
        self._stop.set()
        self._process.join(timeout=5)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=5)
        if self._error is None:
            try:
                self._error = self._errors.get(timeout=0.2)
            except queue.Empty:
                pass
        if check and self._error is not None:
            raise RuntimeError(self._error)


def make_prefetcher(make: Any, depth: int = 2) -> Any:
    """A process prefetcher where fork works, a thread otherwise."""
    if fork_available():
        return ProcessPrefetcher(make, depth)
    return BatchPrefetcher(make, depth)


def collate(
    examples: Sequence[TrainingExample], pad_id: int
) -> dict[str, torch.Tensor]:
    """Pad a list of examples into tensors for one step.

    Build the arrays with numpy and wrap them once; creating a tensor per
    example and per tap was several milliseconds of the step.
    """
    batch = len(examples)
    length = max(len(example) for example in examples)
    taps = max((len(example.tap_positions) for example in examples), default=0)
    taps = max(1, taps)
    blend = 1
    for example in examples:
        if example.tap_ids:
            blend = max(blend, len(example.tap_ids[0]))

    input_ids = np.full((batch, length), pad_id, dtype=np.int64)
    labels = np.full((batch, length), IGNORE_INDEX, dtype=np.int64)
    tap_positions = np.zeros((batch, taps), dtype=np.int64)
    tap_mask = np.zeros((batch, taps), dtype=bool)
    tap_ids = np.zeros((batch, taps, blend), dtype=np.int64)
    tap_weights = np.zeros((batch, taps, blend), dtype=np.float32)
    lengths = np.zeros(batch, dtype=np.int64)

    for row, example in enumerate(examples):
        length_here = len(example)
        input_ids[row, :length_here] = example.input_ids
        labels[row, :length_here] = example.labels
        lengths[row] = length_here
        count = len(example.tap_positions)
        if count:
            tap_positions[row, :count] = example.tap_positions
            tap_mask[row, :count] = True
            tap_ids[row, :count] = example.tap_ids
            tap_weights[row, :count] = example.tap_weights
    return {
        "input_ids": torch.from_numpy(input_ids),
        "labels": torch.from_numpy(labels),
        "tap_positions": torch.from_numpy(tap_positions),
        "tap_mask": torch.from_numpy(tap_mask),
        "tap_ids": torch.from_numpy(tap_ids),
        "tap_weights": torch.from_numpy(tap_weights),
        "lengths": torch.from_numpy(lengths),
    }


def to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def target_tokens(labels: torch.Tensor) -> int:
    return int((labels != IGNORE_INDEX).sum())


def learning_rate(
    step: int,
    elapsed: float,
    total_seconds: float | None,
    max_steps: int | None,
    base: float,
    minimum: float,
    warmup: int,
) -> float:
    if warmup > 0 and step < warmup:
        return base * (step + 1) / warmup
    if max_steps:
        progress = min(1.0, step / max_steps)
    elif total_seconds:
        progress = min(1.0, elapsed / total_seconds)
    else:
        progress = 0.0
    return minimum + 0.5 * (base - minimum) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(
    model: KeyboardModel,
    examples: Examples,
    tokenizer: TokenizerInfo,
    device: torch.device,
    batch_size: int,
    count: int,
    typed_share: float,
    autocast: dict[str, Any] | None = None,
) -> dict[str, float | None]:
    """Token-weighted loss on evenly spaced held-out examples.

    Pass the training run's autocast settings, so the loss measures the
    model the way it was trained.
    """
    model.eval()
    result: dict[str, float | None] = {"next": None, "typed": None}
    pools = {
        "next": (examples.val_next_pool, None),
        "typed": (examples.val_typed_pool, typed_share),
    }
    for kind, (pool, _) in pools.items():
        if len(pool) == 0:
            continue
        total = min(count, len(pool))
        indices = np.linspace(0, len(pool) - 1, total).round().astype(np.int64)
        specs = [pool[index] for index in indices]
        chunks = [
            specs[start : start + batch_size]
            for start in range(0, len(specs), batch_size)
        ]
        loss_sum = 0.0
        token_count = 0
        for chunk in chunks:
            if kind == "next":
                items = [examples.example(tokenizer, int(word)) for word in chunk]
            else:
                items = [
                    examples.example(tokenizer, int(pair[0]), int(pair[1]))
                    for pair in chunk
                ]
            batch = to_device(collate(items, tokenizer.pad_id), device)
            no_autocast = {"device_type": device.type, "enabled": False}
            with torch.no_grad(), torch.autocast(**(autocast or no_autocast)):
                _, loss = model(
                    batch["input_ids"],
                    tap_ids=batch["tap_ids"],
                    tap_weights=batch["tap_weights"],
                    tap_positions=batch["tap_positions"],
                    tap_mask=batch["tap_mask"],
                    labels=batch["labels"],
                    return_logits=False,
                )
            assert loss is not None
            tokens = target_tokens(batch["labels"])
            loss_sum += float(loss) * tokens
            token_count += tokens
        result[kind] = loss_sum / token_count if token_count else None
    model.train()
    return result


CHECKPOINT_SCHEMA = 2


def resume_key(config: RunConfig) -> dict[str, Any]:
    """The settings a resumed run must share with the checkpoint it starts from.

    A run's data, taps, model shape, schedule and seed all decide the batches
    and the learning rate; changing any of them would make the next step
    different from the one an uninterrupted run would have taken.
    """
    teacher = config.teacher_path is not None
    return {
        "seed": config.seed,
        "model": asdict(config.model),
        "data_path": str(config.data_path),
        "tokenizer_path": str(config.tokenizer_path),
        "tap_config_path": str(config.tap_config_path),
        "tap_config_sha256": sha256_file(config.tap_config_path),
        "layout_path": str(config.layout_path),
        "layout_sha256": sha256_file(config.layout_path),
        "typed_share": config.typed_share,
        "context_tokens": config.context_tokens,
        "max_taps": config.max_taps,
        "max_target_tokens": config.max_target_tokens,
        "val_fraction": config.val_fraction,
        "batch_size": config.batch_size,
        "learning_rate": config.learning_rate,
        "min_learning_rate": config.min_learning_rate,
        "weight_decay": config.weight_decay,
        "warmup_steps": config.warmup_steps,
        "grad_clip": config.grad_clip,
        "minutes": config.minutes,
        "max_steps": config.max_steps,
        "dtype": config.dtype,
        "teacher_path": str(config.teacher_path) if teacher else None,
        "teacher_weight": config.teacher_weight if teacher else None,
        "teacher_share": config.teacher_share if teacher else None,
    }


def _existing_checkpoints(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The checkpoint list without duplicates or files that were pruned."""
    seen: set[str] = set()
    result: list[dict[str, Any]] = []
    for entry in entries:
        path = str(entry.get("path", ""))
        if not path or path in seen or not Path(path).is_file():
            continue
        seen.add(path)
        result.append(entry)
    return result


def latest_checkpoint(run_dir: Path) -> Path | None:
    """The checkpoint with the most steps, preferring a later named one."""
    candidates: list[tuple[int, int, Path]] = []
    for path in run_dir.glob("step-*.pt"):
        try:
            step = int(path.stem.split("-")[1])
        except (IndexError, ValueError):
            continue
        candidates.append((step, 0, path))
    for rank, name in ((1, "best.pt"), (2, "final.pt")):
        path = run_dir / name
        if not path.is_file():
            continue
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            step = int(payload["step"])
        except (OSError, KeyError, ValueError, RuntimeError):
            continue
        candidates.append((step, rank, path))
    return max(candidates)[2] if candidates else None


def check_can_resume(
    payload: dict[str, Any], config: RunConfig, tokenizer: TokenizerInfo
) -> None:
    """Refuse a checkpoint written for other data, taps, model or schedule."""
    if int(payload.get("schema", 1)) < CHECKPOINT_SCHEMA:
        raise RuntimeError(
            "this checkpoint was written before --resume existed; it has no "
            "sampler state or cumulative training time, so start a new run"
        )
    saved = payload.get("resume_key") or {}
    current = resume_key(config)
    differing = sorted(
        key
        for key in set(current) | set(saved)
        if saved.get(key) != current.get(key)
    )
    # A moved or copied run has the same tap copies under a new directory;
    # their hashes, not their directory, are what decide the training data.
    for path_key in ("tap_config_path", "layout_path"):
        if path_key not in differing:
            continue
        sha_key = path_key.replace("_path", "_sha256")
        if (
            saved.get(path_key)
            and current.get(path_key)
            and saved.get(sha_key) is not None
            and saved.get(sha_key) == current.get(sha_key)
        ):
            differing.remove(path_key)
    if differing:
        raise ValueError(
            "the checkpoint was trained with different settings: "
            + ", ".join(differing)
        )
    if payload["tokenizer"]["model_sha256"] != tokenizer.model_sha256:
        raise ValueError("the checkpoint and the tokenizer do not match")
    manifest_path = config.data_path / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"no data build manifest at {manifest_path}")
    if sha256_file(manifest_path) != payload["data"]["data"]["manifest_sha256"]:
        raise ValueError(
            f"the data build at {config.data_path} changed since the run trained"
        )


def validation_score(validation: dict[str, float | None] | None) -> float | None:
    """The one number that picks the best checkpoint: next-word loss first."""
    if not validation:
        return None
    if validation.get("next") is not None:
        return float(validation["next"])
    if validation.get("typed") is not None:
        return float(validation["typed"])
    return None


def _write_training(
    manifest: dict[str, Any],
    *,
    step: int,
    examples_seen: int,
    input_tokens: int,
    target_token_count: int,
    elapsed: float,
    history: list[dict[str, Any]],
) -> None:
    manifest["training"].update(
        {
            "steps": step,
            "examples": examples_seen,
            "input_tokens": input_tokens,
            "target_tokens": target_token_count,
            "seconds": round(elapsed, 2),
            "tokens_per_second": round(
                input_tokens / max(1e-9, elapsed), 1
            ),
            "history": history,
        }
    )


def save_checkpoint(
    path: Path,
    model: KeyboardModel,
    optimizer: torch.optim.Optimizer,
    step: int,
    input_tokens: int,
    target_token_count: int,
    examples_seen: int,
    config: RunConfig,
    examples: Examples,
    tokenizer: TokenizerInfo,
    history: list[dict[str, Any]],
    *,
    seconds: float,
    sampler_state: dict[str, Any],
    teacher_state: dict[str, Any] | None,
    validation: dict[str, float | None] | None = None,
) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "schema": CHECKPOINT_SCHEMA,
        "model_config": asdict(model.config),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "input_tokens": input_tokens,
        "target_tokens": target_token_count,
        "examples_seen": examples_seen,
        "seconds": round(seconds, 3),
        "total_seconds": config.minutes * 60.0 if config.minutes else None,
        "resume_key": resume_key(config),
        "config": config.raw,
        "config_sha256": config.sha256,
        "data": examples.stats,
        "tokenizer": {
            "path": str(tokenizer.path),
            "model_sha256": tokenizer.model_sha256,
            "vocab_size": tokenizer.vocab_size,
            "bos_id": tokenizer.bos_id,
            "eos_id": tokenizer.eos_id,
            "pad_id": tokenizer.pad_id,
            "typed_start_id": tokenizer.typed_start_id,
            "typed_end_id": tokenizer.typed_end_id,
            "letter_token_ids": list(tokenizer.letter_token_ids),
        },
        "sampler": sampler_state,
        "teacher_rng": teacher_state,
        "validation": validation,
        "history": history,
    }
    torch.save(payload, temporary)
    os.replace(temporary, path)
    return {
        "path": str(path),
        "step": step,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def run(
    config: RunConfig,
    args: argparse.Namespace,
    stop: threading.Event | None = None,
) -> int:
    if config.minutes is None and config.max_steps is None:
        raise ValueError("set training.minutes or training.max_steps")
    if config.minutes is not None and config.minutes <= 0:
        raise ValueError("training.minutes must be positive")
    if config.max_steps is not None and config.max_steps < 0:
        raise ValueError("training.max_steps must not be negative")
    if config.log_every < 1:
        raise ValueError("training.log_every must be positive")
    if config.typed_share < 0 or config.typed_share > 1:
        raise ValueError("data.typed_share must be in [0, 1]")
    if config.batch_size < 1:
        raise ValueError("training.batch_size must be positive")
    if config.dtype not in {"bfloat16", "float32"}:
        raise ValueError("training.dtype must be bfloat16 or float32")
    if config.checkpoint_keep < 1:
        raise ValueError("training.checkpoint_keep must be at least 1")
    if config.checkpoint_minutes < 0:
        raise ValueError("training.checkpoint_minutes must not be negative")
    if not config.checkpoint_every and not config.checkpoint_minutes:
        raise ValueError(
            "set training.checkpoint_every or training.checkpoint_minutes"
        )

    stop = _STOP if stop is None else stop
    dry_run = bool(getattr(args, "dry_run", False))
    resume = bool(getattr(args, "resume", False)) and not dry_run
    run_dir = (args.run or (ROOT / "runs" / config.name)).resolve()
    final_path = run_dir / "final.pt"
    manifest_path = run_dir / "manifest.json"
    checkpoint_path: Path | None = None
    payload: dict[str, Any] | None = None
    old_manifest: dict[str, Any] | None = None

    if resume:
        if not run_dir.is_dir():
            raise FileNotFoundError(f"{run_dir} does not exist; nothing to resume")
        if not manifest_path.is_file():
            raise FileNotFoundError(f"{run_dir} has no manifest.json")
        old_manifest = read_manifest(manifest_path)
        if old_manifest.get("status") == "finished":
            print(
                f"{run_dir} already finished at step "
                f"{old_manifest.get('training', {}).get('steps', '?')}; "
                "nothing to resume"
            )
            return 0
        checkpoint_path = latest_checkpoint(run_dir)
        if checkpoint_path is None:
            raise FileNotFoundError(f"{run_dir} has no checkpoint to resume from")
        payload = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        assert payload is not None
    else:
        if run_dir.exists() and any(run_dir.iterdir()):
            raise FileExistsError(
                f"{run_dir} is not empty; choose a new --run directory"
            )
        run_dir.mkdir(parents=True, exist_ok=True)

    source_tap_config_path = Path(config.tap_config_path).resolve()
    source_layout_path = Path(config.layout_path).resolve()
    if resume:
        assert old_manifest is not None
        tap_config_path, layout_path = run_tap_paths(old_manifest, run_dir)
        config = replace(
            config, tap_config_path=tap_config_path, layout_path=layout_path
        )

    tokenizer = load_tokenizer(config.tokenizer_path)
    if tokenizer.vocab_size != config.model.vocab_size:
        raise ValueError(
            f"tokenizer has {tokenizer.vocab_size} pieces but the model has "
            f"{config.model.vocab_size}"
        )
    if tokenizer.bos_id != config.model.bos_token_id:
        raise ValueError("tokenizer BOS id and model bos_token_id disagree")
    if tokenizer.eos_id != config.model.eos_token_id:
        raise ValueError("tokenizer EOS id and model eos_token_id disagree")
    if resume:
        assert payload is not None
        check_can_resume(payload, config, tokenizer)

    layout = load_layout(config.layout_path)
    tap_config = load_tap_config(config.tap_config_path)
    examples = load_or_build_examples(
        config.data_path,
        tokenizer,
        layout,
        tap_config,
        seed=config.seed,
        max_context_tokens=config.context_tokens,
        max_taps=config.max_taps,
        max_target_tokens=config.max_target_tokens,
        val_fraction=config.val_fraction,
        cache=not bool(getattr(args, "no_examples_cache", False)),
    )
    if dry_run:
        print(json.dumps(examples.stats, indent=2, sort_keys=True))
        return 0
    teacher = None
    if config.teacher_path is not None:
        if not 0 < config.teacher_share <= 1 or config.teacher_weight < 0:
            raise ValueError("teacher.share must be in (0, 1] and teacher.weight not negative")
        teacher = load_teacher_cache(
            config.teacher_path,
            examples,
            cache_record(
                config.data_path, tokenizer, config.seed, config.context_tokens,
                config.max_taps, config.max_target_tokens, config.val_fraction,
            ),
        )
        if resume:
            assert old_manifest is not None
            saved_teacher = (
                old_manifest.get("config", {})
                .get("resolved", {})
                .get("teacher")
            )
            if (
                not saved_teacher
                or saved_teacher.get("cache_sha256") != teacher.sha256
            ):
                raise ValueError("the teacher cache changed since the run trained")
    if examples.training_word_count == 0 or examples.typed_examples == 0:
        raise RuntimeError("the build produced no training examples")

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    sampler = ExampleSampler(
        examples, typed_share=config.typed_share, seed=config.seed
    )
    # Only the prefetch process draws from these, so batches stay reproducible.
    teacher_rng = np.random.default_rng(config.seed + 1)
    if resume:
        assert payload is not None
        sampler.load_state_dict(payload["sampler"])
        if teacher is not None:
            teacher_state = payload.get("teacher_rng")
            if not isinstance(teacher_state, dict):
                raise ValueError("the checkpoint has no teacher random state")
            teacher_rng.bit_generator.state = teacher_state

    def make_examples() -> tuple[
        list[TrainingExample], dict[str, Any] | None, dict[str, Any]
    ]:
        specs = sampler.batch(config.batch_size)
        items = [
            examples.example(tokenizer, word, prefix, epoch=epoch)
            for word, prefix, epoch in specs
        ]
        extra = None
        if teacher is not None:
            rows: list[TrainingExample] = []
            slots: list[int] = []
            probs: list[np.ndarray] = []
            for word, prefix, _epoch in specs:
                if prefix is not None or teacher_rng.random() >= config.teacher_share:
                    continue
                found = teacher.candidates(word)
                if found is None:
                    continue
                spelled, word_probs = found
                for slot, row in enumerate(candidate_rows(examples, tokenizer, word, spelled)):
                    if row is not None:
                        rows.append(row)
                        slots.append(len(probs) * teacher.top + slot)
                probs.append(word_probs)
            if rows:
                extra = {
                    "rows": rows,
                    "slots": slots,
                    "probs": np.stack(probs),
                }
        # The sampler lives here, in the prefetch process, so it has to send
        # back where it got to; the parent's copy never advances.
        state = {
            "sampler": sampler.state_dict(),
            "teacher_rng": (
                teacher_rng.bit_generator.state if teacher is not None else None
            ),
        }
        return items, extra, state

    def collate_examples(
        raw: tuple[list[TrainingExample], dict[str, Any] | None, dict[str, Any]],
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor] | None]:
        items, extra, _state = raw
        cpu_batch = collate(items, tokenizer.pad_id)
        cpu_extra = None
        if extra is not None:
            cpu_extra = collate(extra["rows"], tokenizer.pad_id)
            cpu_extra["slots"] = torch.tensor(extra["slots"], dtype=torch.long)
            cpu_extra["probs"] = torch.tensor(extra["probs"], dtype=torch.float32)
        return cpu_batch, cpu_extra

    sampler_state = sampler.state_dict()
    teacher_state = (
        teacher_rng.bit_generator.state if teacher is not None else None
    )

    # Start the builder before the GPU is initialized: a forked child inherits
    # the examples arrays copy-on-write and its Python work stays out of the
    # parent's GIL, so the batch build overlaps the GPU step instead of
    # serialising with it.
    prefetcher = make_prefetcher(make_examples)
    try:
        device = choose_device(config.device)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(config.seed)
            torch.cuda.reset_peak_memory_stats()
        torch.set_float32_matmul_precision("high")
        # CPU autocast is disabled below, so a CPU run trains in float32 whatever
        # the config asks for; the manifest records the dtype actually used.
        effective_dtype = (
            "bfloat16"
            if device.type == "cuda" and config.dtype == "bfloat16"
            else "float32"
        )

        model = KeyboardModel(config.model).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            betas=(0.9, 0.95),
            weight_decay=config.weight_decay,
        )
        if resume:
            assert payload is not None
            model.load_state_dict(payload["model"])
            optimizer.load_state_dict(payload["optimizer"])
        model.train()
        if not resume:
            tap_config_copy = run_dir / TAP_CONFIG_COPY
            layout_copy = run_dir / LAYOUT_COPY
            _write_run_copies(
                (
                    (source_tap_config_path, tap_config_copy),
                    (source_layout_path, layout_copy),
                )
            )
            config = replace(
                config, tap_config_path=tap_config_copy, layout_path=layout_copy
            )
    except BaseException:
        prefetcher.close(check=False)
        raise
    autocast_kwargs = {
        "device_type": device.type,
        "dtype": torch.bfloat16,
        "enabled": device.type == "cuda" and config.dtype == "bfloat16",
    }

    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    total_seconds = config.minutes * 60.0 if config.minutes else None
    if resume:
        assert old_manifest is not None and payload is not None
        manifest = old_manifest
        manifest["status"] = "running"
        manifest["command"] = " ".join(sys.argv)
        manifest["git"] = git_info()
        manifest.setdefault("resumes", []).append(
            {
                "at": started_at,
                "checkpoint": str(checkpoint_path),
                "step": int(payload["step"]),
                "command": " ".join(sys.argv),
                "git": git_info(),
            }
        )
        step = int(payload["step"])
        input_tokens = int(payload["input_tokens"])
        target_token_count = int(payload["target_tokens"])
        examples_seen = int(payload.get("examples_seen", 0))
        prior_seconds = float(payload.get("seconds", 0.0))
        history = [
            entry
            for entry in payload.get("history", [])
            if int(entry.get("step", 0)) <= step
        ]
        best = manifest.get("best")
        if best is not None and (
            int(best.get("step", -1)) > step
            or not Path(best.get("path", "")).is_file()
        ):
            best = None
        previous_peak = manifest["training"].get("peak_memory_bytes")
        previous_peak_reserved = manifest["training"].get(
            "peak_memory_reserved_bytes"
        )
        manifest["checkpoints"] = _existing_checkpoints(
            manifest.get("checkpoints", [])
        )
        manifest["best"] = best
        manifest["training"]["history"] = history
        last_step_checkpoint: int | None = (
            step if checkpoint_path.name.startswith("step-") else None
        )
        print(
            f"{config.name}: resuming {checkpoint_path.name} at step {step:,} "
            f"after {prior_seconds:,.0f}s of training"
        )
    else:
        manifest = {
            "schema": 1,
            "name": config.name,
            "status": "running",
            "started_at": started_at,
            "run_dir": str(run_dir),
            "command": " ".join(sys.argv),
            "git": git_info(),
            "config": {
                "path": str(config.path),
                "sha256": config.sha256,
                "raw": config.raw,
                "resolved": {
                    "data_path": str(config.data_path),
                    "tokenizer_path": str(config.tokenizer_path),
                    "tap_config_path": TAP_CONFIG_COPY,
                    "layout_path": LAYOUT_COPY,
                    "typed_share": config.typed_share,
                    "context_tokens": config.context_tokens,
                    "max_taps": config.max_taps,
                    "max_target_tokens": config.max_target_tokens,
                    "val_fraction": config.val_fraction,
                    "batch_size": config.batch_size,
                    "learning_rate": config.learning_rate,
                    "min_learning_rate": config.min_learning_rate,
                    "warmup_steps": config.warmup_steps,
                    "minutes": config.minutes,
                    "max_steps": config.max_steps,
                    "dtype": effective_dtype,
                    "dtype_requested": config.dtype,
                    "teacher": None if teacher is None else {
                        "path": str(config.teacher_path),
                        "cache_sha256": teacher.sha256,
                        "contexts": len(teacher.rows),
                        "top": teacher.top,
                        "weight": config.teacher_weight,
                        "share": config.teacher_share,
                    },
                },
            },
            "data": examples.stats,
            "tokenizer": {
                "path": str(tokenizer.path),
                "model_sha256": tokenizer.model_sha256,
                "vocab_size": tokenizer.vocab_size,
                "bos_id": tokenizer.bos_id,
                "eos_id": tokenizer.eos_id,
                "pad_id": tokenizer.pad_id,
                "typed_start_id": tokenizer.typed_start_id,
                "typed_end_id": tokenizer.typed_end_id,
                "letter_token_ids": list(tokenizer.letter_token_ids),
            },
            "taps": {
                "config_path": TAP_CONFIG_COPY,
                "config_source_path": str(source_tap_config_path),
                "config_sha256": sha256_file(config.tap_config_path),
                "layout_path": LAYOUT_COPY,
                "layout_source_path": str(source_layout_path),
                "layout_sha256": sha256_file(config.layout_path),
                "settings": tap_settings(tap_config),
            },
            "model": {
                "parameters": model.parameter_count(),
                "config": asdict(config.model),
            },
            "device": {
                "type": device.type,
                "name": (
                    torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
                ),
                "torch": torch.__version__,
                "hip": torch.version.hip,
                "total_memory_bytes": (
                    torch.cuda.get_device_properties(0).total_memory
                    if device.type == "cuda"
                    else None
                ),
            },
            "training": {
                "steps": 0,
                "examples": 0,
                "input_tokens": 0,
                "target_tokens": 0,
                "seconds": 0.0,
                "tokens_per_second": 0.0,
                "peak_memory_bytes": None,
                "peak_memory_reserved_bytes": None,
                "final_train_loss": None,
                "final_validation": None,
                "history": [],
            },
            "checkpoints": [],
            "best": None,
            "resumes": [],
            "export": None,
        }
        step = 0
        input_tokens = 0
        target_token_count = 0
        examples_seen = 0
        prior_seconds = 0.0
        history = []
        best = None
        previous_peak = None
        previous_peak_reserved = None
        last_step_checkpoint = None

    train_started = time.monotonic()
    last_log = train_started
    last_checkpoint_elapsed = prior_seconds
    elapsed = prior_seconds
    recent: list[float] = []
    window_loss = 0.0
    window_steps = 0
    window_tokens = 0
    window_distill = 0.0
    window_distill_steps = 0
    stopped = False

    def elapsed_now() -> float:
        return prior_seconds + time.monotonic() - train_started

    def write_checkpoint(
        path: Path,
        validation: dict[str, float | None] | None = None,
        seconds: float | None = None,
    ) -> dict[str, Any]:
        saved = save_checkpoint(
            path,
            model,
            optimizer,
            step,
            input_tokens,
            target_token_count,
            examples_seen,
            config,
            examples,
            tokenizer,
            history,
            seconds=elapsed_now() if seconds is None else seconds,
            sampler_state=sampler_state,
            teacher_state=teacher_state,
            validation=validation,
        )
        return saved

    def record_step_checkpoint(seconds: float | None = None) -> None:
        nonlocal last_checkpoint_elapsed, last_step_checkpoint
        elapsed_here = elapsed_now() if seconds is None else seconds
        saved = write_checkpoint(
            run_dir / f"step-{step:06d}.pt", seconds=elapsed_here
        )
        manifest["checkpoints"].append(saved)
        files = sorted(
            run_dir.glob("step-*.pt"),
            key=lambda path: int(path.stem.split("-")[1]),
        )
        for old in files[: -config.checkpoint_keep]:
            old.unlink(missing_ok=True)
        manifest["checkpoints"] = _existing_checkpoints(manifest["checkpoints"])
        last_checkpoint_elapsed = elapsed_here
        last_step_checkpoint = step
        _write_training(
            manifest,
            step=step,
            examples_seen=examples_seen,
            input_tokens=input_tokens,
            target_token_count=target_token_count,
            elapsed=elapsed_here,
            history=history,
        )
        write_manifest(manifest_path, manifest)

    print(
        f"{config.name}: {model.parameter_count():,} parameters on {manifest['device']['name']}"
    )
    print(
        f"  {examples.training_word_count:,} next-word and "
        f"{examples.typed_examples:,} typed examples; "
        f"batch {config.batch_size}, typed share {config.typed_share:.2f}"
    )

    try:
        while True:
            elapsed = elapsed_now()
            if stop.is_set():
                stopped = True
                break
            if total_seconds is not None and elapsed >= total_seconds:
                break
            if config.max_steps is not None and step >= config.max_steps:
                break

            rate = learning_rate(
                step,
                elapsed,
                total_seconds,
                config.max_steps,
                config.learning_rate,
                config.min_learning_rate,
                config.warmup_steps,
            )
            for group in optimizer.param_groups:
                group["lr"] = rate

            raw = prefetcher.next()
            cpu_batch, cpu_extra = collate_examples(raw)
            batch = to_device(cpu_batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(**autocast_kwargs):
                _, loss = model(
                    batch["input_ids"],
                    tap_ids=batch["tap_ids"],
                    tap_weights=batch["tap_weights"],
                    tap_positions=batch["tap_positions"],
                    tap_mask=batch["tap_mask"],
                    labels=batch["labels"],
                    return_logits=False,
                )
                assert loss is not None
                total = loss
                distill = None
                if cpu_extra is not None:
                    extra = to_device(cpu_extra, device)
                    word_logprobs = model.labelled_logprobs(
                        extra["input_ids"], extra["labels"],
                    )
                    groups = extra["probs"].shape[0]
                    student = torch.full(
                        (groups * extra["probs"].shape[1],), float("-inf"), device=device
                    ).index_copy(0, extra["slots"], word_logprobs).view(groups, -1)
                    distill = teacher_loss(student, extra["probs"])
                    # The normal loss is a mean over every labelled token, so an
                    # average example carries 1/rows of it. Each teacher context
                    # is weighted like one average example, not the whole batch.
                    rows = batch["labels"].shape[0]
                    total = loss + config.teacher_weight * distill * groups / rows
            if not torch.isfinite(total):
                raise RuntimeError(f"non-finite loss at step {step}: {total.item()}")
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()

            step += 1
            value = float(loss.detach())
            recent.append(value)
            if len(recent) > 100:
                recent.pop(0)
            tokens_here = int(cpu_batch["lengths"].sum())
            input_tokens += tokens_here
            target_token_count += target_tokens(cpu_batch["labels"])
            examples_seen += len(cpu_batch["lengths"])
            window_loss += value
            window_steps += 1
            if distill is not None:
                window_distill += float(distill.detach())
                window_distill_steps += 1
            window_tokens += tokens_here
            sampler_state = raw[2]["sampler"]
            teacher_state = raw[2]["teacher_rng"]

            now = time.monotonic()
            elapsed = elapsed_now()
            if step % config.log_every == 0 or now - last_log > 5.0:
                mean_loss = window_loss / max(1, window_steps)
                rate_now = window_tokens / max(1e-9, now - last_log)
                mean_distill = (
                    window_distill / window_distill_steps if window_distill_steps else None
                )
                print(
                    f"  step {step:,}  loss {mean_loss:.4f}  lr {rate:.2e}  "
                    + (f"teacher {mean_distill:.4f}  " if mean_distill is not None else "")
                    + f"{rate_now:,.0f} tok/s  {elapsed:,.0f}s",
                    flush=True,
                )
                history.append(
                    {
                        "step": step,
                        "seconds": round(elapsed, 2),
                        "train_loss": mean_loss,
                        "teacher_loss": mean_distill,
                        "learning_rate": rate,
                        "tokens_per_second": round(rate_now, 1),
                    }
                )
                window_loss = 0.0
                window_steps = 0
                window_tokens = 0
                window_distill = 0.0
                window_distill_steps = 0
                last_log = now

            if config.eval_every and step % config.eval_every == 0:
                validation = evaluate(
                    model,
                    examples,
                    tokenizer,
                    device,
                    config.eval_batch_size,
                    config.eval_batches * config.eval_batch_size,
                    config.typed_share,
                    autocast_kwargs,
                )
                history.append(
                    {
                        "step": step,
                        "seconds": round(elapsed_now(), 2),
                        "validation": validation,
                    }
                )
                print(
                    f"  validation at {step:,}: "
                    f"next {validation['next'] if validation['next'] is not None else 'n/a'}  "
                    f"typed {validation['typed'] if validation['typed'] is not None else 'n/a'}",
                    flush=True,
                )
                score = validation_score(validation)
                if score is not None and (best is None or score < best["score"]):
                    saved = write_checkpoint(
                        run_dir / "best.pt", validation=validation
                    )
                    best = {
                        "path": saved["path"],
                        "step": step,
                        "score": score,
                        "bytes": saved["bytes"],
                        "sha256": saved["sha256"],
                        "validation": validation,
                    }
                    manifest["best"] = best
                _write_training(
                    manifest,
                    step=step,
                    examples_seen=examples_seen,
                    input_tokens=input_tokens,
                    target_token_count=target_token_count,
                    elapsed=elapsed_now(),
                    history=history,
                )
                write_manifest(manifest_path, manifest)

            elapsed = elapsed_now()
            if step != last_step_checkpoint and (
                (config.checkpoint_every and step % config.checkpoint_every == 0)
                or (
                    config.checkpoint_minutes > 0
                    and elapsed - last_checkpoint_elapsed
                    >= config.checkpoint_minutes * 60.0
                )
            ):
                record_step_checkpoint()

        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = elapsed_now()
        prefetcher.close()
    except BaseException as error:
        prefetcher.close(check=False)
        elapsed = elapsed_now()
        manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        _write_training(
            manifest,
            step=step,
            examples_seen=examples_seen,
            input_tokens=input_tokens,
            target_token_count=target_token_count,
            elapsed=elapsed,
            history=history,
        )
        write_manifest(manifest_path, manifest)
        raise

    if stopped:
        if step != last_step_checkpoint:
            record_step_checkpoint(seconds=elapsed)
        manifest["status"] = "stopped"
        manifest["stopped_at"] = datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        )
        _write_training(
            manifest,
            step=step,
            examples_seen=examples_seen,
            input_tokens=input_tokens,
            target_token_count=target_token_count,
            elapsed=elapsed,
            history=history,
        )
        write_manifest(manifest_path, manifest)
        print(
            f"stopped at step {step:,} after {elapsed:,.0f}s; "
            f"resume with --resume --run {run_dir}"
        )
        return 0

    validation = evaluate(
        model,
        examples,
        tokenizer,
        device,
        config.eval_batch_size,
        config.eval_batches * config.eval_batch_size,
        config.typed_share,
        autocast_kwargs,
    )
    history.append(
        {
            "step": step,
            "seconds": round(elapsed, 2),
            "validation": validation,
        }
    )
    score = validation_score(validation)
    if score is not None and (best is None or score < best["score"]):
        saved = write_checkpoint(final_path.with_name("best.pt"), validation=validation)
        best = {
            "path": saved["path"],
            "step": step,
            "score": score,
            "bytes": saved["bytes"],
            "sha256": saved["sha256"],
            "validation": validation,
        }
        manifest["best"] = best
    final = save_checkpoint(
        final_path,
        model,
        optimizer,
        step,
        input_tokens,
        target_token_count,
        examples_seen,
        config,
        examples,
        tokenizer,
        history,
        seconds=elapsed,
        sampler_state=sampler_state,
        teacher_state=teacher_state,
        validation=validation,
    )
    manifest["checkpoints"].append(final)
    peak_memory = (
        torch.cuda.max_memory_allocated() if device.type == "cuda" else None
    )
    peak_reserved = (
        torch.cuda.max_memory_reserved() if device.type == "cuda" else None
    )
    if peak_memory is not None and previous_peak is not None:
        peak_memory = max(peak_memory, previous_peak)
    if peak_reserved is not None and previous_peak_reserved is not None:
        peak_reserved = max(peak_reserved, previous_peak_reserved)
    manifest["status"] = "finished"
    manifest["finished_at"] = datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    )
    _write_training(
        manifest,
        step=step,
        examples_seen=examples_seen,
        input_tokens=input_tokens,
        target_token_count=target_token_count,
        elapsed=elapsed,
        history=history,
    )
    manifest["training"].update(
        {
            "peak_memory_bytes": peak_memory,
            "peak_memory_reserved_bytes": peak_reserved,
            "final_train_loss": (
                sum(recent) / len(recent) if recent else None
            ),
            "final_validation": validation,
        }
    )
    write_manifest(manifest_path, manifest)

    print(
        f"finished {step:,} steps, {input_tokens:,} input tokens, "
        f"{target_token_count:,} target tokens in {elapsed:,.0f}s"
    )
    print(
        f"  {input_tokens / max(1e-9, elapsed):,.0f} tokens/s; "
        f"final train loss {sum(recent) / len(recent) if recent else float('nan'):.4f}; "
        f"validation next {validation['next']}"
    )
    print(f"  checkpoints: {final['path']}")
    print(f"  manifest: {manifest_path}")
    return 0


_STOP = threading.Event()


def _terminate(signum: int, _frame: Any) -> None:
    """Ask the training loop to stop at its next safe point.

    The loop then closes the forked builder and writes a checkpoint, so a
    stop loses at most the step in progress.  A second signal still ends the
    process at once, for when something is stuck.
    """
    if _STOP.is_set():
        raise SystemExit(128 + signum)
    _STOP.set()


class _Tee:
    """Console output that also goes to a log file, opened on first write.

    The file is not opened until something is printed.  That matters for a
    new run: the log lives in the run directory, and training refuses a run
    directory that already holds files, so log creation must come after that
    check.  The file's parent directory must exist; nothing here creates it,
    so a mistyped log path cannot quietly create a run directory either.
    """

    def __init__(self, stream: Any, path: Path) -> None:
        self._stream = stream
        self._path = path
        self._handle: Any = None

    def _file(self) -> Any:
        if self._handle is None:
            self._handle = self._path.open("a", encoding="utf-8", buffering=1)
        return self._handle

    def write(self, text: str) -> int:
        try:
            self._file().write(text)
        except OSError:
            pass  # a lost log must not stop training
        return self._stream.write(text)

    def flush(self) -> None:
        if self._handle is not None:
            self._handle.flush()
        self._stream.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


def main(argv: list[str] | None = None) -> int:
    # Without this, SIGTERM kills the process before ``run`` can close the
    # forked prefetcher, and the child is left holding the build's memory.
    signal.signal(signal.SIGTERM, _terminate)
    args = parse_args(argv)
    config = apply_overrides(load_run_config(args.config), args)
    if args.log is not None:
        sys.stdout = _Tee(sys.stdout, args.log)
        sys.stderr = _Tee(sys.stderr, args.log)
    return run(config, args)


if __name__ == "__main__":
    raise SystemExit(main())
