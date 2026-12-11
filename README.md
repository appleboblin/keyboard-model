# keyboard-model

A small English language model for on-device keyboard prediction and typo correction, trained from openly licensed text. It's built for a personal fork of HeliBoard ([appleboblin/HeliBoard](https://github.com/appleboblin/HeliBoard)) that adds Zhuyin input, and aims for about 30 MB, small enough to ship inside the app and run on the phone with [llama.cpp](https://github.com/ggml-org/llama.cpp).

Nothing is trained yet. The plan and the research behind it are in [appleboblin/zhuyin-keyboard#5](https://github.com/appleboblin/zhuyin-keyboard/issues/5).

This is a personal project. You're welcome to use it, fork it, and open issues or pull requests, but there's no promise they'll be looked at.

## Licence

The training code is under the Apache License 2.0 ([LICENSE](LICENSE)). The
trained model weights are under GPL-3.0 ([LICENSE-WEIGHTS](LICENSE-WEIGHTS)),
matching HeliBoard. The open mix uses CC BY-SA 4.0 text, and GPL-3.0 is the
licence it can be shared under. Training data keeps its own licence, listed in
`NOTICE`.

## Building the training text

The data pipeline reads a mix config, streams each source from Hugging Face at a pinned revision or from the project's own release, cleans the text, stops at the source's token target, and writes JSONL shards plus a manifest. Cleaning runs in parallel worker processes by default; `--jobs 1` uses one core. The output is the same either way for a given config, seed and `--scale`. The tokenizer is trained on a sample of the same mix.

The `open-30` and `open-10` configs follow the open mix in
[`LICENSING_OPEN.md`](https://github.com/appleboblin/zhuyin-keyboard/blob/main/docs/ml/LICENSING_OPEN.md):
about 30% and 10% informal text, with the rest FineWeb-Edu. The `mix-a-30` and
`mix-a-10` configs keep mix A as the permissive-only fallback.

```sh
nix develop
python -m pytest

# A tiny build for checking the path end to end.
python -m keyboard_model.download \
  --config configs/open-30.toml \
  --output data/open-30-smoke \
  --scale 0.001

# The full build (about 1.5 billion estimated tokens).
python -m keyboard_model.download \
  --config configs/open-30.toml \
  --output data/open-30

# The same build on one core, for a checksum comparison.
python -m keyboard_model.download \
  --config configs/open-30.toml \
  --output data/open-30-one-core \
  --jobs 1

# Train a 16,000-piece SentencePiece tokenizer on a sample of the build.
python -m keyboard_model.tokenizer --data data/open-30
```

Each build writes `manifest.json` with every source, its revision, document and character counts, estimated tokens, and the SHA-256 of each shard. The tokenizer writes `tokenizer/tokenizer.model`, `tokenizer/tokenizer.vocab` and `tokenizer/manifest.json`. Everything under `data/` is ignored by git.

A source may be left out when its licence or availability does not match the data note. `configs/open-30.toml` explains why Wikimedia talk pages are left out, and `configs/mix-a-30.toml` explains which mix-A sources the current builds use.

## Simulated taps

The tap simulator turns clean text into phone typing: each letter is scattered around its QWERTY key, and the sloppiness levels add near-miss keys and dropped, doubled or swapped letters. Digits, punctuation and spaces pass through unchanged, and only the 26 letters are tapped. The layout is one data file, `configs/layouts/qwerty.toml`, so a measured layout from the phone can replace it; the levels, their weighted mix and the blend settings are in `configs/taps.toml`. A tap reads back as a blend of the nearest keys, which maps onto the tokenizer's letter pieces.

```sh
# Twenty sample words at each sloppiness level.
python -m keyboard_model.taps sample

# Throughput over simulated words, on every core by default.
python -m keyboard_model.taps benchmark --words 200000

```