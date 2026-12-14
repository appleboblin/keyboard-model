#!/usr/bin/env bash
# Run the full open-30 training job from configs/full.toml, then export the
# best checkpoint to a GGUF and score it on 5,000 held-out words.  Every step
# is skipped when its output exists, so rerunning after an interruption
# continues where it stopped.  Starting this job needs the owner's go.
#
# Run it inside the dev shell, with its output on the terminal; training also
# appends to the run's own full-run.log:
#
#   nix develop --command bash scripts/full_run.sh
#
# CONFIG and RUN may be set in the environment to try the job elsewhere.
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG=${CONFIG:-configs/full.toml}
RUN=${RUN:-runs/full}
LOG="$RUN/full-run.log"

if ! command -v python >/dev/null 2>&1; then
  echo "python is not on PATH; run this inside 'nix develop'" >&2
  exit 1
fi

log() {
  local line
  line="[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"
  printf '%s\n' "$line"
  if [ -f "$LOG" ]; then
    printf '%s\n' "$line" >>"$LOG"
  fi
}

# Forward a stop to the running step.  Training turns SIGTERM into a
# checkpoint and a clean exit; without this the shell would die and leave
# training running on the GPU.
child=""
child_status=""
forward_stop() {
  local code=$1
  if [ -z "$child" ]; then
    exit "$code"
  fi
  kill -TERM "$child" 2>/dev/null || true
  if wait "$child"; then
    child_status=0
  else
    child_status=$?
  fi
  child=""
}
trap 'forward_stop 130' INT
trap 'forward_stop 143' TERM

# Run one step, optionally appending its output to the run log.  Training is
# not redirected: it opens its own log after the run-directory check, because
# a new run directory must be empty when training starts.
run_child() {
  local write_log=$1
  shift
  if [ "$write_log" = 1 ]; then
    "$@" >>"$LOG" 2>&1 &
  else
    "$@" &
  fi
  child=$!
  child_status=""
  local status=0
  if wait "$child"; then
    status=0
  else
    status=$?
  fi
  if [ -z "$child" ] && [ -n "$child_status" ]; then
    status=$child_status
  fi
  child=""
  return "$status"
}

manifest_status() {
  python - "$RUN/manifest.json" <<'PY'
import json
import sys

try:
    with open(sys.argv[1], encoding="utf-8") as handle:
        print(json.load(handle).get("status", "unknown"))
except (OSError, ValueError):
    print("missing")
PY
}

# Two jobs on the RX 7900 XTX slow each other down and spoil the timing.
# This script's own command line is "bash scripts/full_run.sh", so this
# pattern cannot match the shell that is waiting (#19's trap).
wait_for_gpu() {
  while pgrep -f 'python -m keyboard_model\.(train|teacher|evaluate)' >/dev/null 2>&1; do
    log "another training, teacher or evaluation job is running; waiting"
    sleep 60
  done
}

status=$(manifest_status)
if [ "$status" = "finished" ]; then
  log "training already finished: $RUN"
else
  if [ -d "$RUN" ] && [ -n "$(ls -A "$RUN")" ] && [ ! -f "$RUN/manifest.json" ]; then
    log "ERROR: $RUN holds files but no manifest; look at it, then rerun"
    exit 1
  fi
  resume=0
  if [ -f "$RUN/manifest.json" ]; then
    if ls -- "$RUN"/*.pt >/dev/null 2>&1; then
      resume=1
    else
      log "ERROR: $RUN has a manifest but no checkpoint; cannot resume"
      exit 1
    fi
  fi
  wait_for_gpu
  if [ "$resume" = 1 ]; then
    log "resuming training in $RUN from its latest checkpoint"
    training=(
      python -m keyboard_model.train
      --config "$CONFIG" --run "$RUN" --log "$LOG" --resume
    )
  else
    log "training in $RUN (about 24 hours)"
    training=(
      python -m keyboard_model.train
      --config "$CONFIG" --run "$RUN" --log "$LOG"
    )
  fi
  if ! run_child 0 "${training[@]}"; then
    log "training failed; see $LOG"
    exit 1
  fi
  status=$(manifest_status)
  if [ "$status" != "finished" ]; then
    log "training stopped with status '$status'; run this script again to resume"
    exit 1
  fi
fi

# The run directory exists now, so the log can live in it.
if [ ! -f "$LOG" ]; then
  mkdir -p "$RUN"
  : >"$LOG"
fi

BEST="$RUN/best.pt"
if [ ! -f "$BEST" ]; then
  BEST="$RUN/final.pt"
fi
if [ ! -f "$BEST" ]; then
  log "ERROR: neither best.pt nor final.pt is in $RUN"
  exit 1
fi

if ! ls -- "$RUN"/gguf/model-q*.gguf >/dev/null 2>&1; then
  wait_for_gpu
  log "exporting the best checkpoint to a GGUF: $BEST"
  if ! run_child 1 python -m keyboard_model.export --run "$RUN" --checkpoint "$BEST"; then
    log "export failed; see $LOG"
    exit 1
  fi
fi

if [ ! -f "$RUN/evaluation.json" ]; then
  wait_for_gpu
  log "scoring the best checkpoint on 5,000 held-out words: $BEST"
  if ! run_child 1 python -m keyboard_model.evaluate \
      --run "$RUN" --checkpoint "$BEST" --words 5000 \
      --output "$RUN/evaluation.json"; then
    log "evaluation failed; see $LOG"
    exit 1
  fi
fi

log "done: $RUN"
