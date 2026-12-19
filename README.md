# keyboard-model

A small English language model for on-device keyboard prediction and typo correction, trained from openly licensed text. It's built for a personal fork of HeliBoard ([appleboblin/HeliBoard](https://github.com/appleboblin/HeliBoard)) that adds Zhuyin input, and aims for about 30 MB, small enough to ship inside the app and run on the phone with [llama.cpp](https://github.com/ggml-org/llama.cpp).

Only a short test model is trained so far. The plan and the research behind it are in [appleboblin/zhuyin-keyboard#5](https://github.com/appleboblin/zhuyin-keyboard/issues/5).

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
## Training and export

The model is a small Llama (8 layers, width 512, about 30M parameters) that reads the context, then the word being typed as blended taps between `<typed_start>` and `<typed_end>`, then writes the word and an end token. A next-word suggestion uses the same frame with no taps. Each tap enters the model as the weighted sum of the embeddings of its nearest letters. A build keeps each document's tokens once and makes the context and taps for each batch, so a full build fits in RAM and every pass gets fresh typos.

```sh
# Train for the minutes set in configs/train.toml (10 by default).
python -m keyboard_model.train --run runs/smoke

# Carry on from a run's latest checkpoint. The schedule still plans for the
# whole --minutes budget, not for each piece.
python -m keyboard_model.train --run runs/smoke --resume

# The full 24-hour run in configs/full.toml, then export and score its best
# checkpoint on 5,000 held-out words. Starting it needs the owner's go.
nix develop --command bash scripts/full_run.sh

# Write next-word and typo examples from the checkpoint.
python -m keyboard_model.predict --run runs/smoke --device cuda

# Convert to a Q6_K GGUF with llama.cpp's own tools, and check it in llama.cpp.
python -m keyboard_model.export --run runs/smoke

# Score it on held-out words, and time the GGUF in llama.cpp.
python -m keyboard_model.evaluate --run runs/smoke --words 1000
```

PyTorch runs on AMD GPUs through ROCm. The flake pins a nixpkgs release whose ROCm PyTorch is in the NixOS binary cache, so `nix develop` downloads it (about 6.6 GB) instead of compiling it for hours. Before moving that pin, run `nix build --dry-run .#devShells.x86_64-linux.default` and check that only small wrappers are listed under "will be built".

Training uses bfloat16. On the RX 7900 XTX with PyTorch 2.14, ROCm's memory-efficient attention kernel gives wrong results in float32, so the model leaves that kernel out for float32 on the GPU; `tests/test_model.py` checks this when a GPU is present.

The evaluation scores a run on 1,000 words from its own held-out documents (default). It reports how often the right word is the first suggestion or in the first three, for the next word with no taps; for the whole word tapped at each sloppiness level; and for only the first half of the word tapped. Suggestions are whole words from a small beam search, and matching ignores case because taps carry none. It also times the run's GGUF with `llama-bench` on this machine's CPU, as a 40-token prompt plus a 3-piece word; that compares models, it isn't a phone measurement. llama.cpp is timed with batches of 16 tokens.

### Comparing with HeliBoard on a typing log

`bench_log` reads the SQLite file exported from HeliBoard's opt-in typing log and prints totals comparing the model's top words with HeliBoard's space (the autocorrection logged just after the commit, or the typed word when committed as typed; a word picked from the strip counts as a miss), split by whether the typed word was already right. It also prints a breakdown of breaks by reason (right word can't be produced by the model, one letter away from the model's first word, a longer completion of the typed word, or other), and prints `n/a` for the top-3 column on already-right words because the typed word is removed from places 2-3. It compares suggestion strips on HeliBoard-scored commits (HeliBoard's three visible `offered[1:4]` entries against `offered[1]` followed by all new model words in model order and then `offered[2:]`, deduplicated ignoring case and cut to 3, counting when the model adds or loses the right word; the log cannot tell which words came from user history, which on the phone stays ahead of the model when it matches the typed word), and scores next words for every English commit whose right word (after undos) is a word from its 20-character context with no taps, printing how often the right word is in the model's top 3 and how many commits were left out because their right word is not a word. It always prints the model-only next-word line for all such English commits. When the log has HeliBoard's `predicted` next-word column, it also prints how many English commits have a non-empty `predicted` list; when any do, it adds a comparison on those commits, using HeliBoard's first three `predicted` entries as its top 3 (a prediction list has no typed-word slot, and the strip shows its first three entries), and prints commits, HeliBoard top-3 right, model top-3 right, and how often the model adds or loses the right word. `predicted` is HeliBoard's own list only in builds with HeliBoard PR #118; commits logged by a build with only #116 and the model on are not a clean baseline because Suggest merges model words into `predicted` first. When the first prediction is too wide, `SuggestionStripLayoutHelper` shows only that word, so `predicted[:3]` can count words that weren't shown; the log can't tell. A log without the column prints a line saying the column is missing, and a migrated log whose rows all have an empty `predicted` keeps the model-only line without a comparison. A commit's taps are the last letter rows before it that spell the typed word. By default it prints only counts and percentages; the log and any `--examples FILE` stay in `~/keyboard-model-private/`. HeliBoard's counts can be limited to commits before a time with `--heliboard-before` (the first model build was installed on 2026-12-16); the model is scored on every record through the GGUF and `llama_backend`, with ModelDictionary's sentence-case lowercasing and Suggest's case-insensitive deduplication. HeliBoard's dictionary-based known-word filter is not applied to the main table. `--dictionary PATH` reads a HeliBoard main binary dictionary (such as `main_en-US.dict`, kept outside this repo and passed as a path) and adds a gated-model table split into known and unknown typed words plus a total row. A typed word is known if, ignoring case, it is in the dictionary, was restored from the same corrected word by 3 undos at or before the commit (from the 3rd undo onward), or was kept as typed in an earlier English commit (`used_index` -1 with the committed word equal to the typed word); the gated model keeps known typed words and otherwise uses the model's top word. A word known only from undos blocks just that correction: the gated model keeps the typed word only when its top word equals the undone correction, and otherwise uses the model's top word. While a correction is blocked for a typed word, 3 English hand picks of that correction for that typed word from the strip (`used_index` >= 0, no autocorrection row, with the committed word equal to the correction, ignoring case) lift the block from the 3rd pick's `time_ms` onward and reset that pair's undo count to 0, so 3 new undos block it again. The table shows HeliBoard's space, the gated top 1, the gated top 3 (the gated top word followed by the model's guesses, without duplicates, cut to 3), and fixes/breaks against HeliBoard. `--agreement` adds a table on HeliBoard-scored words comparing HeliBoard's space with two vetoed versions: veto keeps a HeliBoard autocorrection only when the model's top word equals it (ignoring case) and otherwise keeps the typed word, while veto + typed close also keeps the typed word when the model scores it at least 1/2.5 of its top word's probability (using its beam score when it is in the top 3, otherwise scoring the best of its lowercase and as-typed forms and the search's tokenisations); commits without an autocorrection are unchanged. It also counts HeliBoard autocorrections vetoed and how many were right or wrong. `--exact-tap-bonus LOGPROB` adds a log-probability bonus at search time to the word spelled by each tap's nearest letter (scoring that word if beam search did not finish it), and `--tap-temperature T` overrides the tap blend temperature for a run. The report also notes that the log keeps 20 context characters while the phone feeds up to 32 tokens. When the log has HeliBoard's `deletes` table, letter rows in each commit's run are replayed with `composing` deletes in time order (each delete drops up to that many of the last letter rows) before matching the typed word, so backspaced-and-retyped words count as ordinary cases and the report says how many were recovered. A composing delete's count is how much HeliBoard's word composer shrank, so it can include word connectors such as `'` and `-` that are not logged as letter rows; when the replayed rows don't match the typed word, the rows without composing deletes are tried instead and the word is not counted as recovered. A run with a `committed`, `selection` or `word` delete is still skipped under its own count because those can reach text from an earlier word. The report also scores the taps just before each recovered word's first `composing` delete on a separate deleted-attempt line against the right word (model top 1 and top 3; HeliBoard's space is not scored there because a deleted attempt is never committed and so has no autocorrection row). Older logs without the table work as before and say backspaced words are skipped because the log has no delete rows.

```sh
python -m keyboard_model.bench_log typing_log.db \
  --model runs/full-6h/gguf/model-q6_k.gguf \
  --heliboard-before 2026-12-16 \
  --exact-tap-bonus 2
```

The dev shell builds llama.cpp CPU-only (`blasSupport = false`), the path the phone runs, so the evaluation and reference-case scores come from a CPU-only build. The golden reference file records which build scored it in `llama_backend` (`cpu`, or `blas` for a BLAS build).

### Learning from a bigger model

A run can also learn next words from SmolLM2-135M (Apache-2.0), a model about four times larger. Its guesses are worked out once for a data build and saved next to it, so training doesn't run SmolLM2:

```sh
# About 45 minutes on the GPU for 2 million contexts.
python -m keyboard_model.teacher --data data/open-10 --output data/open-10/teacher

python -m keyboard_model.train --run runs/with-teacher --data data/open-10 --teacher data/open-10/teacher
```

For a sample of next-word contexts from the training documents, the cache holds SmolLM2's 8 likeliest whole words and how likely each is. A word counts only if it is one SmolLM2 piece that our tokenizer can spell and that SmolLM2 thinks ends there; that check costs one extra step per guess. In training, a quarter of next-word examples (`[teacher] share`) also score those 8 words with our model, and the loss gains a KL term between the two models' probabilities for them, plus "any other word", with each context weighted like one average training example. Nothing is stretched to sum to 1, so where SmolLM2 is unsure it pulls only a little. The cache records the data, tokenizer, split and example format it was built for, and training refuses one that doesn't match, or one that holds held-out words.
