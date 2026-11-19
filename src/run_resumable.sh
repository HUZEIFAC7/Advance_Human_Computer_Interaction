#!/usr/bin/env bash
# Run train_deberta.py and restart it from the last checkpoint if it stops making progress
# (log unchanged for ~5 min) or exits without results.
# Usage: ./run_resumable.sh style|text [run_name] [extra train_deberta.py args...]
MODE=$1
RUN=${2:-$([ "$MODE" = style ] && echo sa_deberta || echo deberta_text)}
shift; shift
EXTRA="$* --run $RUN"
cd "$(dirname "$0")" || exit 1
LOG=../results/$RUN.log
export PYTORCH_JIT=0 TOKENIZERS_PARALLELISM=false
RESUME="${RESUME:-}"
until [ -f "../results/$RUN.json" ]; do
  ../.venv/bin/python -u train_deberta.py --mode "$MODE" $EXTRA $RESUME >> "$LOG" 2>&1 &
  PID=$!
  idle=0
  while kill -0 "$PID" 2>/dev/null; do
    sleep 30
    age=$(( $(date +%s) - $(stat -c %Y "$LOG") ))
    if [ "$age" -gt 240 ]; then idle=$((idle + 1)); else idle=0; fi
    if [ "$idle" -ge 2 ]; then
      echo "[watchdog] stall detected, restarting from checkpoint" >> "$LOG"
      pkill -P "$PID"; kill -9 "$PID"; sleep 5
    fi
  done
  wait "$PID" 2>/dev/null
  RESUME="--resume"
  [ -f "../results/$RUN.json" ] || { echo "[watchdog] run ended without results, resuming" >> "$LOG"; sleep 5; }
done
