#!/usr/bin/env bash
# Start or stop the server.
#   scripts/serve.sh start [--loop [--loop-depth N]] [extra tensorfold-native serve flags]
#   scripts/serve.sh stop
# Serves with the checkpoint's MTP head as the draft source, 65,536-token context, port 8056 on 127.0.0.1, prompt
# cache off (the configuration that was measured).
# --loop runs the model's middle layers N times (default 3; 2 is the other trained depth) with the Looped-Qwen4
# adapter that ./oneshot.sh --loop downloads. It is off by default and costs speed and memory; see the README.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
MODELS="${MODELS:-$HERE/models}"
PORT="${PORT:-8056}"
CONTEXT="${CONTEXT:-65536}"
MIN_FREE_GB="${MIN_FREE_GB:-70}"
PIDFILE="$HERE/serve.pid"
LOG="$HERE/serve.log"
BIN="$HERE/bin/tensorfold-native"
if [ "${1:-}" = stop ]; then
  if [ -f "$PIDFILE" ]; then
    p=$(cat "$PIDFILE"); kill "$p" 2>/dev/null || true
    while kill -0 "$p" 2>/dev/null; do sleep 0.5; done
    rm -f "$PIDFILE"
  fi
  echo stopped; exit 0
fi
[ "${1:-}" = start ] || { sed -n 2,8p "$0"; exit 1; }
shift
LOOP=0; DEPTH=3; EXTRA=()
while [ $# -gt 0 ]; do case "$1" in
  --loop) LOOP=1 ;;
  --loop-depth) DEPTH="${2:-}"; LOOP=1; shift ;;
  *) EXTRA+=("$1") ;; esac; shift; done
[ -x "$BIN" ] || { echo "no $BIN: run ./oneshot.sh (prebuilt) or scripts/build.sh"; exit 1; }
[ -f "$MODELS/serve/config.json" ] || { echo "no $MODELS/serve: run ./oneshot.sh first"; exit 1; }
# memory that can be had without swapping: free, inactive, purgeable and speculative pages
avail=$(vm_stat | awk '/page size of/{ps=$8} /Pages free|Pages inactive|Pages purgeable|Pages speculative/{gsub("\\.","",$NF); n+=$NF} END{print int(n*ps/1073741824)}')
[ "$avail" -ge "$MIN_FREE_GB" ] || { echo "only $avail GB of memory available; the loaded model holds about 55 GB. Not loading (MIN_FREE_GB=$MIN_FREE_GB)."; exit 1; }
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN > /dev/null 2>&1; then echo "port $PORT is in use"; exit 1; fi
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then echo "already running"; exit 1; fi
ARGS=(serve "$MODELS/serve" --host 127.0.0.1 --port "$PORT" --context "$CONTEXT" --prompt-cache-gib 0)
MODE="MTP head"
if [ "$LOOP" = 1 ]; then
  case "$DEPTH" in 2|3) ;; *) echo "--loop-depth is 2 or 3 (the depths the adapter was trained at)"; exit 1 ;; esac
  # each depth has its own bundle: the pass gates are folded for the number of passes that follow
  A="$MODELS/Looped-Qwen4-35B-A3B/mlx/default_t$DEPTH"
  [ -f "$A/loop_adapter_mlx.safetensors" ] || { echo "no adapter at $A: run ./oneshot.sh --loop"; exit 1; }
  ARGS+=(--loop "$A" --loop-depth "$DEPTH")
  MODE="MTP head, looped depth $DEPTH"
fi
nohup "$BIN" "${ARGS[@]}" ${EXTRA[@]+"${EXTRA[@]}"} > "$LOG" 2>&1 < /dev/null &
echo $! > "$PIDFILE"
p=$(cat "$PIDFILE")
for _ in $(seq 1 300); do
  if curl -fsS "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1; then
    echo "serving ($MODE) on http://127.0.0.1:$PORT/v1  (log: $LOG)"; exit 0
  fi
  kill -0 "$p" 2>/dev/null || { echo "server exited:"; tail -15 "$LOG"; rm -f "$PIDFILE"; exit 1; }
  sleep 1
done
echo "server did not come up in 300 s; see $LOG"; exit 1
