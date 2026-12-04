#!/usr/bin/env bash
# Start or stop the server.
#   scripts/serve.sh start [--mtp | --dflash2 | --plain] [extra tensorfold-native serve flags]
#   scripts/serve.sh stop
# Defaults: the checkpoint's MTP head as the draft source, 65,536-token context, port 8056 on 127.0.0.1, prompt
# cache off (the configuration that was measured). One draft source at a time.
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
[ "${1:-}" = start ] || { sed -n 2,6p "$0"; exit 1; }
shift
MODE=mtp
case "${1:-}" in --mtp) MODE=mtp; shift ;; --dflash2) MODE=dflash2; shift ;; --plain) MODE=plain; shift ;; esac
[ -x "$BIN" ] || { echo "no $BIN: run ./oneshot.sh (prebuilt) or scripts/build.sh"; exit 1; }
[ -f "$MODELS/serve/config.json" ] || { echo "no $MODELS/serve: run ./oneshot.sh first"; exit 1; }
if [ "$MODE" = dflash2 ] && [ ! -f "$MODELS/Qwen4-35B-A3B-Dflash2/config.json" ]; then
  echo "no $MODELS/Qwen4-35B-A3B-Dflash2: run ./oneshot.sh --dflash2 first"; exit 1
fi
# memory that can be had without swapping: free, inactive, purgeable and speculative pages
avail=$(vm_stat | awk '/page size of/{ps=$8} /Pages free|Pages inactive|Pages purgeable|Pages speculative/{gsub("\\.","",$NF); n+=$NF} END{print int(n*ps/1073741824)}')
[ "$avail" -ge "$MIN_FREE_GB" ] || { echo "only $avail GB of memory available; the loaded model holds about 55 GB. Not loading (MIN_FREE_GB=$MIN_FREE_GB)."; exit 1; }
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN > /dev/null 2>&1; then echo "port $PORT is in use"; exit 1; fi
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then echo "already running"; exit 1; fi
ARGS=(serve "$MODELS/serve" --host 127.0.0.1 --port "$PORT" --context "$CONTEXT" --prompt-cache-gib 0)
case "$MODE" in
  dflash2) ARGS+=(--drafter "$MODELS/Qwen4-35B-A3B-Dflash2") ;;
  plain)   ARGS+=(--no-drafts) ;;
esac
nohup "$BIN" "${ARGS[@]}" "$@" > "$LOG" 2>&1 < /dev/null &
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
