"""Run a GGUF file through llama.cpp with taps fed as blended letter embeddings.

This is how the phone will run the model, so scoring through it checks the
exported file rather than the PyTorch weights (appleboblin/keyboard-model#38).
Text goes in as token ids.  Each tap goes in as an input embedding: the
weighted sum of its nearest letters' rows from the letter file the export
writes next to the GGUF (``letter-embeddings.f32``), because llama.cpp has no
supported way to read rows out of a model's embedding table.

``keyboard_model/llama_taps.c`` is a thin C layer over ``libllama`` and is
compiled on first use, inside ``nix develop`` (which provides gcc and the
llama.cpp headers through ``LLAMA_CPP_SRC``).
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import string
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Hashable, Sequence

import numpy as np
import torch

from .data import TokenizerInfo
from .evaluate import Prompt, WordSearch

LETTERS_NAME = "letter-embeddings.f32"
LETTERS_INFO_NAME = "letter-embeddings.json"
_SOURCE = Path(__file__).with_name("llama_taps.c")
TOKEN_ATTR_UNKNOWN = 1 << 0
TOKEN_ATTR_CONTROL = 1 << 3
TOKEN_ATTR_BYTE = 1 << 5


def write_letter_embeddings(state: dict[str, torch.Tensor], letter_token_ids: Sequence[int], directory: Path) -> Path:
    """Write the input-embedding rows of the 26 letter pieces, a to z, as
    little-endian float32, with a small JSON file saying what they are."""
    table = state["model.embed_tokens.weight"].detach().float().cpu().numpy()
    ids = [int(value) for value in letter_token_ids]
    rows = np.ascontiguousarray(table[ids], dtype="<f4")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / LETTERS_NAME
    path.write_bytes(rows.tobytes())
    info = {
        "schema": 1,
        "letters": "abcdefghijklmnopqrstuvwxyz",
        "token_ids": ids,
        "rows": int(rows.shape[0]),
        "n_embd": int(rows.shape[1]),
        "dtype": "float32",
        "byte_order": "little",
        "sha256": hashlib.sha256(rows.tobytes()).hexdigest(),
        "note": (
            "Row i is the input embedding of the bare piece for letters[i]. "
            "A tap is the weighted sum of its nearest letters' rows, fed to "
            "llama.cpp through llama_batch.embd."
        ),
    }
    (directory / LETTERS_INFO_NAME).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return path


def load_letter_embeddings(
    directory: Path, letter_token_ids: Sequence[int] | None = None
) -> dict[int, np.ndarray]:
    """Token id -> embedding row, from the files ``write_letter_embeddings`` wrote.

    The checksum covers the rows only, so the JSON's description of them is
    checked too, and against the tokenizer's letter ids a to z when given:
    rows mapped to the wrong letters would blend wrong taps without an error.
    """
    info = json.loads((directory / LETTERS_INFO_NAME).read_text(encoding="utf-8"))
    raw = (directory / LETTERS_NAME).read_bytes()
    if hashlib.sha256(raw).hexdigest() != info["sha256"]:
        raise ValueError(f"{directory / LETTERS_NAME} does not match its checksum")
    token_ids = [int(value) for value in info["token_ids"]]
    if (
        info.get("schema") != 1
        or info.get("letters") != "abcdefghijklmnopqrstuvwxyz"
        or info.get("dtype") != "float32"
        or info.get("byte_order") != "little"
        or info.get("rows") != 26
        or len(token_ids) != 26
        or len(set(token_ids)) != 26
        or len(raw) != 26 * int(info.get("n_embd", 0)) * 4
    ):
        raise ValueError(f"{directory / LETTERS_INFO_NAME} does not describe 26 float32 letter rows")
    if letter_token_ids is not None and token_ids != [int(value) for value in letter_token_ids]:
        raise ValueError(f"{directory / LETTERS_INFO_NAME} maps the letters to other pieces than the tokenizer")
    rows = np.frombuffer(raw, dtype="<f4").reshape(26, info["n_embd"])
    return {token: rows[i] for i, token in enumerate(token_ids)}


def check_letters_match_gguf(directory: Path) -> None:
    """Refuse a letter file whose rows are not the f16 GGUF's own embedding
    rows, e.g. written from a checkpoint other than the one exported.

    The conversion stores the embedding table in f16, so the rows must equal
    it exactly once rounded the same way.
    """
    gguf_path = directory / "model-f16.gguf"
    source_tree = os.environ.get("LLAMA_CPP_SRC")
    if not source_tree:
        raise RuntimeError("LLAMA_CPP_SRC is not set; run inside `nix develop`")
    if not gguf_path.is_file():
        raise FileNotFoundError(f"no {gguf_path} to check the letter rows against")
    import sys

    if f"{source_tree}/gguf-py" not in sys.path:
        sys.path.insert(0, f"{source_tree}/gguf-py")
    import gguf

    reader = gguf.GGUFReader(gguf_path)
    table = next(t for t in reader.tensors if t.name == "token_embd.weight").data
    for token_id, row in load_letter_embeddings(directory).items():
        if not np.array_equal(row.astype(np.float16), np.asarray(table[token_id], dtype=np.float16)):
            raise ValueError(
                f"{directory / LETTERS_NAME} does not hold {gguf_path.name}'s embedding rows: "
                "it was written from another checkpoint than the one exported"
            )


def _library_dir() -> Path:
    tool = shutil.which("llama-cli") or shutil.which("llama-bench")
    if tool is None:
        raise RuntimeError("llama.cpp is not on PATH; run inside `nix develop`")
    return Path(tool).resolve().parent.parent / "lib"


def build_library(cache_dir: Path | None = None) -> Path:
    """Compile llama_taps.c against the llama.cpp on PATH, once per version."""
    source_tree = os.environ.get("LLAMA_CPP_SRC")
    if not source_tree:
        raise RuntimeError("LLAMA_CPP_SRC is not set; run inside `nix develop`")
    lib_dir = _library_dir()
    key = hashlib.sha256(
        _SOURCE.read_bytes() + str(lib_dir).encode() + source_tree.encode()
    ).hexdigest()[:16]
    cache_dir = cache_dir or Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "keyboard-model"
    target = cache_dir / f"llama_taps-{key}.so"
    if target.is_file():
        return target
    cache_dir.mkdir(parents=True, exist_ok=True)
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        raise RuntimeError("no C compiler on PATH; run inside `nix develop`")
    with tempfile.TemporaryDirectory(dir=cache_dir) as scratch:
        built = Path(scratch) / target.name
        subprocess.run(
            [
                compiler, "-O2", "-shared", "-fPIC", str(_SOURCE), "-o", str(built),
                f"-I{source_tree}/include", f"-I{source_tree}/ggml/include",
                f"-L{lib_dir}", "-lllama", "-lggml", f"-Wl,-rpath,{lib_dir}",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        os.replace(built, target)
    return target


def llama_backend_name() -> str:
    """Which llama.cpp backend this build uses: ``"cpu"`` or ``"blas"``.

    Read from the llama.cpp build's registered backends, not configured in
    Python, so a reference file made by a BLAS build can be told apart.
    """
    lib = ctypes.CDLL(str(build_library()))
    lib.kb_backend_name.restype = ctypes.c_char_p
    return lib.kb_backend_name().decode("ascii")


class LlamaRunner:
    """One llama.cpp sequence that keeps what it was last fed, so a request
    sharing a prefix with the previous one only feeds the rest.

    A request is a list of items: an ``int`` is a token id, and a float32
    array is an input embedding.  Embeddings are matched by their bytes, so
    a different letter table can never reuse a cached position.
    """

    def __init__(self, gguf: Path, n_ctx: int = 256, threads: int | None = None) -> None:
        self._handle = None  # close() runs from __del__ even if loading fails
        lib = ctypes.CDLL(str(build_library()))
        lib.kb_open.restype = ctypes.c_void_p
        lib.kb_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        for name in ("kb_n_embd", "kb_n_vocab"):
            getattr(lib, name).argtypes = [ctypes.c_void_p]
            getattr(lib, name).restype = ctypes.c_int
        lib.kb_truncate.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.kb_truncate.restype = ctypes.c_int
        lib.kb_decode_tokens.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.kb_decode_tokens.restype = ctypes.c_int
        lib.kb_decode_embeds.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.kb_decode_embeds.restype = ctypes.c_int
        lib.kb_last_logits.argtypes = [ctypes.c_void_p]
        lib.kb_last_logits.restype = ctypes.POINTER(ctypes.c_float)
        lib.kb_tokenize.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
        ]
        lib.kb_tokenize.restype = ctypes.c_int
        for name in ("kb_bos_token", "kb_eos_token", "kb_pad_token"):
            getattr(lib, name).argtypes = [ctypes.c_void_p]
            getattr(lib, name).restype = ctypes.c_int
        lib.kb_token_attr.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.kb_token_attr.restype = ctypes.c_int
        lib.kb_token_text.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.kb_token_text.restype = ctypes.c_char_p
        lib.kb_token_to_piece.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        lib.kb_token_to_piece.restype = ctypes.c_int
        lib.kb_close.argtypes = [ctypes.c_void_p]
        self._lib = lib
        threads = threads or min(8, os.cpu_count() or 1)
        handle = lib.kb_open(str(gguf).encode(), n_ctx, threads)
        if not handle:
            raise RuntimeError(f"llama.cpp could not load {gguf}")
        self._handle = handle
        self.n_ctx = n_ctx
        self.n_embd = lib.kb_n_embd(handle)
        self.n_vocab = lib.kb_n_vocab(handle)
        self._fed: list[Hashable] = []
        self.fed_positions = 0  # positions actually decoded, for tests and timing

    def close(self) -> None:
        if self._handle:
            self._lib.kb_close(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    @staticmethod
    def _key(item: Any) -> Hashable:
        return item if isinstance(item, int) else ("embed", np.asarray(item, dtype=np.float32).tobytes())

    def logits(self, items: Sequence[Any]) -> np.ndarray:
        """Next-piece logits after ``items``."""
        if not items:
            raise ValueError("nothing to feed")
        if len(items) > self.n_ctx:
            raise ValueError(f"{len(items)} positions do not fit a context of {self.n_ctx}")
        self._check_open()
        keys = [self._key(item) for item in items]
        common = 0
        for old, new in zip(self._fed, keys):
            if old != new:
                break
            common += 1
        # The last position is always fed again: its logits are the answer.
        common = min(common, len(items) - 1)
        if self._lib.kb_truncate(self._handle, common) != 0:
            raise RuntimeError("llama.cpp could not trim its cache")
        self._fed = self._fed[:common]
        position = common
        while position < len(items):
            is_token = isinstance(items[position], int)
            end = position
            while end < len(items) and isinstance(items[end], int) == is_token:
                end += 1
            last = end == len(items)
            run = items[position:end]
            if is_token:
                ids = (ctypes.c_int * len(run))(*run)
                status = self._lib.kb_decode_tokens(self._handle, ids, len(run), position, int(last))
            else:
                rows = np.ascontiguousarray(np.stack(run), dtype=np.float32)
                if rows.shape[1] != self.n_embd:
                    raise ValueError(f"tap rows are {rows.shape[1]} wide; the model takes {self.n_embd}")
                pointer = rows.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                status = self._lib.kb_decode_embeds(self._handle, pointer, len(run), position, int(last))
            if status != 0:
                # Whatever was cached is no longer known to match.
                self._lib.kb_truncate(self._handle, 0)
                self._fed = []
                raise RuntimeError(f"llama_decode failed with status {status}")
            self._fed.extend(keys[position:end])
            self.fed_positions += end - position
            position = end
        pointer = self._lib.kb_last_logits(self._handle)
        return np.ctypeslib.as_array(pointer, shape=(self.n_vocab,)).copy()

    def _check_open(self) -> None:
        if not self._handle:
            raise RuntimeError("the runner is closed")

    def tokenize(
        self,
        text: str,
        *,
        add_special: bool = False,
        parse_special: bool = False,
    ) -> list[int]:
        """Token ids for ``text`` from llama.cpp's own tokenizer.

        By default no BOS/EOS is added and special token text is tokenized
        as plain text, matching SentencePiece's ``encode`` for context text.
        """
        self._check_open()
        data = text.encode("utf-8")
        capacity = max(1, len(data) + 16)
        while True:
            buffer = (ctypes.c_int * capacity)()
            count = self._lib.kb_tokenize(
                self._handle,
                data,
                len(data),
                int(add_special),
                int(parse_special),
                buffer,
                capacity,
            )
            if count >= 0:
                return [int(buffer[index]) for index in range(count)]
            needed = -count
            if needed <= capacity:
                raise RuntimeError(f"llama.cpp could not tokenize text: status {count}")
            capacity = needed + 16

    def bos_token(self) -> int:
        self._check_open()
        return int(self._lib.kb_bos_token(self._handle))

    def eos_token(self) -> int:
        self._check_open()
        return int(self._lib.kb_eos_token(self._handle))

    def pad_token(self) -> int:
        self._check_open()
        return int(self._lib.kb_pad_token(self._handle))

    def token_attr(self, token: int) -> int:
        self._check_open()
        return int(self._lib.kb_token_attr(self._handle, int(token)))

    def token_text(self, token: int) -> str:
        self._check_open()
        raw = self._lib.kb_token_text(self._handle, int(token))
        return raw.decode("utf-8", errors="replace") if raw else ""

    def token_piece(self, token: int) -> bytes:
        """The bytes ``llama_token_to_piece`` gives one token, as the app decodes."""
        self._check_open()
        capacity = 64
        while True:
            buffer = ctypes.create_string_buffer(capacity)
            count = self._lib.kb_token_to_piece(
                self._handle, int(token), buffer, capacity
            )
            if count >= 0:
                return buffer.raw[:count]
            capacity = -count + 16


class _GgufVocabProcessor:
    """The piece/control methods ``WordSearch._init_search`` asks a processor for."""

    def __init__(self, texts: Sequence[str], attrs: Sequence[int]) -> None:
        self._texts = texts
        self._attrs = attrs

    def get_piece_size(self) -> int:
        return len(self._texts)

    def id_to_piece(self, token_id: int) -> str:
        return self._texts[int(token_id)]

    def is_control(self, token_id: int) -> bool:
        return bool(self._attrs[int(token_id)] & TOKEN_ATTR_CONTROL)

    def is_unknown(self, token_id: int) -> bool:
        return bool(self._attrs[int(token_id)] & TOKEN_ATTR_UNKNOWN)


class GgufTokenizer:
    """A ``TokenizerInfo``-shaped view of the vocabulary stored in a GGUF.

    ``bench_log`` gets only an exported SQLite log and a GGUF path, so it
    reads the pieces, special tokens and tokenization through llama.cpp
    instead of a SentencePiece file next to the run.  ``decode`` concatenates
    the same ``llama_token_to_piece`` bytes the app's word search uses.
    """

    def __init__(
        self,
        runner: LlamaRunner,
        letter_token_ids: Sequence[int] | None = None,
    ) -> None:
        self.runner = runner
        self.vocab_size = runner.n_vocab
        texts = tuple(runner.token_text(index) for index in range(self.vocab_size))
        attrs = tuple(runner.token_attr(index) for index in range(self.vocab_size))
        self._texts = texts
        self.processor = _GgufVocabProcessor(texts, attrs)
        self.bos_id = runner.bos_token()
        self.eos_id = runner.eos_token()
        self.unk_id = next(
            (
                index
                for index, attr in enumerate(attrs)
                if attr & TOKEN_ATTR_UNKNOWN
            ),
            -1,
        )
        pad = runner.pad_token()
        self.pad_id = (
            pad
            if 0 <= pad < self.vocab_size
            else (self.unk_id if self.unk_id >= 0 else 0)
        )
        self.typed_start_id = self._find("<typed_start>")
        self.typed_end_id = self._find("<typed_end>")
        if (
            not 0 <= self.bos_id < self.vocab_size
            or not 0 <= self.eos_id < self.vocab_size
        ):
            raise ValueError("GGUF vocabulary has no BOS or EOS token")
        if self.typed_start_id < 0 or self.typed_end_id < 0:
            raise ValueError("GGUF vocabulary has no <typed_start> or <typed_end>")
        if letter_token_ids is None:
            found: dict[str, int] = {}
            for index, text in enumerate(texts):
                if len(text) == 1 and "a" <= text <= "z":
                    found.setdefault(text, index)
            missing = "".join(char for char in string.ascii_lowercase if char not in found)
            if missing:
                raise ValueError(f"GGUF vocabulary has no bare letter pieces for {missing!r}")
            letter_token_ids = tuple(found[char] for char in string.ascii_lowercase)
        self.letter_token_ids = tuple(int(value) for value in letter_token_ids)
        if len(self.letter_token_ids) != 26 or len(set(self.letter_token_ids)) != 26:
            raise ValueError("expected 26 distinct letter token ids")
        for index, token_id in enumerate(self.letter_token_ids):
            expected = chr(ord("a") + index)
            if not 0 <= token_id < self.vocab_size:
                raise ValueError(f"letter token id {token_id} is outside the vocabulary")
            if texts[token_id] != expected:
                raise ValueError(
                    f"letter token id {token_id} is {texts[token_id]!r}, not {expected!r}"
                )
        self.word_initial_ids = frozenset(
            index for index, text in enumerate(texts) if text.startswith("▁")
        )

    def _find(self, piece: str) -> int:
        for index, text in enumerate(self._texts):
            if text == piece:
                return index
        return -1

    def encode(self, text: str) -> list[int]:
        return self.runner.tokenize(text)

    def decode(self, ids: Sequence[int]) -> str:
        return b"".join(
            self.runner.token_piece(int(value)) for value in ids
        ).decode("utf-8", errors="replace")


class LlamaWordSearch(WordSearch):
    """``WordSearch`` with every forward pass run by llama.cpp on a GGUF file.

    The beam search, the masks and the scoring are the PyTorch search's own,
    so the two backends differ only in the model they run.
    """

    def __init__(
        self,
        runner: LlamaRunner,
        tokenizer: TokenizerInfo,
        letters: dict[int, np.ndarray],
        beam: int = 4,
        max_word_tokens: int = 12,
        exact_tap_bonus: float = 0.0,
    ) -> None:
        self.runner = runner
        self.letters = letters
        self._init_search(
            tokenizer,
            runner.n_vocab,
            torch.device("cpu"),
            beam,
            max_word_tokens,
            bfloat16=False,
            exact_tap_bonus=exact_tap_bonus,
        )

    def _tap_item(self, ids: Sequence[int], weights: Sequence[float]) -> np.ndarray:
        row = np.zeros(self.runner.n_embd, dtype=np.float32)
        for token_id, weight in zip(ids, weights):
            if weight:
                row += np.float32(weight) * self.letters[int(token_id)]
        return row

    def _items(self, prompt: Prompt, word: Sequence[int]) -> list[Any]:
        items: list[Any] = [int(value) for value in prompt.input_ids]
        if prompt.tap_positions:
            for position, ids, weights in zip(prompt.tap_positions, prompt.tap_ids, prompt.tap_weights):
                items[position] = self._tap_item(ids, weights)
        items.extend(int(value) for value in word)
        return items

    def _scored(self, prompts: Sequence[Prompt], top: int = 3) -> list[list[tuple[str, float]]]:
        # One prompt at a time: the base search steps every prompt of a batch
        # in turn, which would make the runner re-feed a whole prompt on
        # almost every call instead of only the word's newest piece.
        return [
            entries
            for prompt in prompts
            for entries in super()._scored([prompt], top)
        ]

    def _last_logprobs(self, prompts: Sequence[Prompt], words: Sequence[Sequence[int]]) -> torch.Tensor:
        rows = [self.runner.logits(self._items(prompt, word)) for prompt, word in zip(prompts, words)]
        return torch.from_numpy(np.stack(rows)).float().log_softmax(-1)

    def _word_logprob(self, prompt: Prompt, word: Sequence[int]) -> float:
        tokens = [int(value) for value in word]
        targets = (*tokens, self.tokenizer.eos_id)
        total = 0.0
        for index, target in enumerate(targets):
            prefix = tuple(tokens[:index])
            logprobs = self._last_logprobs([prompt], [prefix])[0]
            total += float(logprobs[target])
        return total
