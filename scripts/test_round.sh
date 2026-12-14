#!/usr/bin/env bash
# Finish the step 4 test round from appleboblin/keyboard-model#19.
#
# Four 1-hour runs on the 1% samples: 10% or 30% informal text, each with or
# without SmolLM2-135M as a teacher. The two plain runs were trained on
# 2026-12-12. This script builds the two teacher caches, trains the two
# teacher runs, exports each run's GGUF, evaluates all four runs, and writes
# runs/test-round.md.
#
# Only one GPU job runs at a time: two jobs on the RX 7900 XTX slow each other
# down and spoil the timing. Every step is skipped when its output exists, so
# the script can be rerun after an interruption. An unfinished run directory
# is not removed automatically; the script stops and says which one.
#
# Run it from the main checkout inside the dev shell, keeping its own output
# short; the training tools print their own logs:
#
#   nix develop --command bash scripts/test_round.sh
#
set -euo pipefail
cd "$(dirname "$0")/.."

DATA10=data/open-10-scale-0.01
DATA30=data/open-30-scale-0.01

if ! command -v python >/dev/null 2>&1; then
  echo "python is not on PATH; run this inside 'nix develop'" >&2
  exit 1
fi
for data in "$DATA10" "$DATA30"; do
  if [ ! -f "$data/manifest.json" ]; then
    echo "missing the 1% data build at $data; run this from the main checkout" >&2
    exit 1
  fi
done

log() {
  printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

# Wait until no other training or teacher job owns the GPU. This script's own
# command line is just "bash scripts/test_round.sh", so pgrep -f cannot match
# the shell that is waiting (the trap noted in #19).
wait_for_gpu() {
  while pgrep -f 'python -m keyboard_model\.(train|teacher)' >/dev/null 2>&1; do
    log "another training or teacher job is running; waiting"
    sleep 60
  done
}

# A run is done when its manifest says so; a missing or partial manifest is
# not done.
run_finished() {
  python - "$1" <<'PY'
import json
import sys

try:
    with open(sys.argv[1], encoding="utf-8") as handle:
        manifest = json.load(handle)
except (OSError, ValueError):
    raise SystemExit(1)
raise SystemExit(0 if manifest.get("status") == "finished" else 1)
PY
}

teacher_cache_ready() {
  [ -f "$1/manifest.json" ] && [ -f "$1/teacher.npz" ] || return 1
  # The examples format is part of the cache key now: an old cache holds
  # contexts that training no longer builds, so rebuild it instead of failing
  # inside the run.
  python - "$1/manifest.json" <<'PY'
import json
import sys

from keyboard_model.data import EXAMPLES_FORMAT

try:
    with open(sys.argv[1], encoding="utf-8") as handle:
        manifest = json.load(handle)
except (OSError, ValueError):
    raise SystemExit(1)
raise SystemExit(0 if manifest.get("examples_format") == EXAMPLES_FORMAT else 1)
PY
}

build_teacher() {
  local data=$1
  local cache="$data/teacher"
  if teacher_cache_ready "$cache"; then
    log "teacher cache already built: $cache"
    return
  fi
  wait_for_gpu
  log "building the teacher cache at $cache (about 45 minutes)"
  python -m keyboard_model.teacher --data "$data" --output "$cache"
  log "teacher cache built: $cache"
}

train_run() {
  local run=$1
  local data=$2
  local cache=$3
  if run_finished "$run/manifest.json"; then
    log "training already finished: $run"
    return
  fi
  if [ -d "$run" ] && [ -n "$(ls -A "$run")" ]; then
    log "ERROR: $run holds an unfinished run; remove it by hand, then rerun"
    exit 1
  fi
  wait_for_gpu
  log "training $run for 60 minutes"
  python -m keyboard_model.train --run "$run" --data "$data" --teacher "$cache" --minutes 60
  log "training finished: $run"
}

evaluate_run() {
  local run=$1
  if ! compgen -G "$run/gguf/model-q*.gguf" >/dev/null; then
    log "exporting $run"
    python -m keyboard_model.export --run "$run"
  fi
  if [ ! -f "$run/evaluation.json" ]; then
    log "evaluating $run"
    python -m keyboard_model.evaluate --run "$run" --words 1000 --output "$run/evaluation.json"
  fi
  if [ "$UNSEEN_ONLY" = 1 ] && [ ! -f "$run/evaluation-unseen.json" ]; then
    log "evaluating $run on unseen words only"
    python -m keyboard_model.evaluate --run "$run" --words 1000 \
      --output "$run/evaluation-unseen.json" --unseen-only
  fi
}

write_table() {
  log "writing runs/test-round.md"
  python - <<'PY'
import json
from pathlib import Path

RUNS = [
    ("test-open10-plain", "10%", "no"),
    ("test-open10-teacher", "10%", "yes"),
    ("test-open30-plain", "30%", "no"),
    ("test-open30-teacher", "30%", "yes"),
]
REPORTS = Path("runs")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pct(value):
    return f"{100 * value:.1f}%"


def rates(block):
    return pct(block["top1"]), pct(block["top3"])


unseen = all((REPORTS / name / "evaluation-unseen.json").is_file() for name, _, _ in RUNS)
rows = []
for name, mix, teacher in RUNS:
    run = REPORTS / name
    manifest = load(run / "manifest.json")
    report = load(run / ("evaluation-unseen.json" if unseen else "evaluation.json"))
    next1, next3 = rates(report["next_word"])
    clean1, clean3 = rates(report["typo"]["clean"])
    sloppy1, sloppy3 = rates(report["typo"]["sloppy"])
    half1, half3 = rates(report["completion_half"])
    speed = report.get("llama_cpp_speed", {}).get("ms_per_word")
    rows.append(
        [
            f"`{name}`",
            mix,
            teacher,
            f"{manifest['training']['final_train_loss']:.3f}",
            f"{manifest['training']['final_validation']['next']:.3f}",
            next1,
            next3,
            clean1,
            clean3,
            sloppy1,
            sloppy3,
            half1,
            half3,
            "—" if speed is None else f"{speed:.1f}",
        ]
    )

lines = [
    "# Step 4 test round",
    "",
    "Four 60-minute runs on the 1% samples, trained 2026-12-12. The two plain",
    "runs and the two teacher runs were each trained on the same settings; the",
    "teacher runs also learn next words from SmolLM2-135M.",
    "",
    "| run | mix | teacher | train loss | val next loss | next top-1 | next top-3 | clean top-1 | clean top-3 | sloppy top-1 | sloppy top-3 | half top-1 | half top-3 | ms/word |",
    "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
]
lines.extend("| " + " | ".join(row) + " |" for row in rows)
lines.append("")
if unseen:
    lines.append("Scores are for held-out words the model never saw in training (`evaluation-unseen.json`, #18).")
else:
    lines.append(
        "Scores come from held-out documents. #18's `--unseen-only` flag was not in this "
        "checkout when the script ran, so words the model saw in training may be included."
    )
(REPORTS / "test-round.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("wrote runs/test-round.md")
PY
}

if python -m keyboard_model.evaluate --help 2>/dev/null | grep -q -- '--unseen-only'; then
  UNSEEN_ONLY=1
else
  UNSEEN_ONLY=0
  log "evaluate has no --unseen-only yet (#18); the main table will use held-out documents"
fi

build_teacher "$DATA10"
build_teacher "$DATA30"

train_run runs/test-open10-teacher "$DATA10" "$DATA10/teacher"
train_run runs/test-open30-teacher "$DATA30" "$DATA30/teacher"

for run in test-open10-plain test-open10-teacher test-open30-plain test-open30-teacher; do
  evaluate_run "runs/$run"
done

write_table
log "test round finished"
