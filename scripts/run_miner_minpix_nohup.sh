#!/usr/bin/env bash
# nohup launcher for the min-pix miner — alternative to PM2.
# Survives shell exit; logs to logs/miner.log; pid in logs/miner.pid.
#
# Usage:
#   bash ./scripts/run_miner_minpix_nohup.sh          # start
#   bash ./scripts/run_miner_minpix_nohup.sh stop     # stop
#   bash ./scripts/run_miner_minpix_nohup.sh status   # check
#   tail -f logs/miner.log                            # follow logs

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
SCRIPT_DIR="$ROOT_DIR/scripts"
ENV_FILE="$SCRIPT_DIR/miner.env"
PID_FILE="$ROOT_DIR/logs/miner.pid"
LOG_FILE="$ROOT_DIR/logs/miner.log"

CMD="${1:-start}"

mkdir -p "$ROOT_DIR/logs"

case "$CMD" in
  stop)
    if [[ -f "$PID_FILE" ]]; then
      PID=$(cat "$PID_FILE")
      if kill -0 "$PID" 2>/dev/null; then
        echo "stopping miner pid=$PID"
        kill "$PID"
        for _ in $(seq 1 10); do
          kill -0 "$PID" 2>/dev/null || break
          sleep 1
        done
        if kill -0 "$PID" 2>/dev/null; then
          echo "force-killing pid=$PID"
          kill -9 "$PID"
        fi
      else
        echo "pid $PID not running"
      fi
      rm -f "$PID_FILE"
    else
      echo "no pid file at $PID_FILE"
    fi
    exit 0
    ;;
  status)
    if [[ -f "$PID_FILE" ]]; then
      PID=$(cat "$PID_FILE")
      if kill -0 "$PID" 2>/dev/null; then
        echo "miner running pid=$PID"
        ps -o pid,etime,cmd -p "$PID" 2>/dev/null
      else
        echo "miner NOT running (stale pid file: $PID_FILE)"
      fi
    else
      echo "miner NOT running (no pid file)"
    fi
    exit 0
    ;;
  start) ;;
  *) echo "usage: $0 [start|stop|status]"; exit 1 ;;
esac

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "miner already running pid=$(cat "$PID_FILE"). Stop it first:"
  echo "  bash $0 stop"
  exit 1
fi

if [[ ! -f "$ENV_FILE" ]]; then
  echo "Missing $ENV_FILE — create it from scripts/miner.env.example"
  exit 1
fi
# shellcheck disable=SC1090
source "$ENV_FILE"

WALLET_NAME="${WALLET_NAME:-}"
WALLET_HOTKEY="${WALLET_HOTKEY:-}"
NETUID="${NETUID:-1}"
NETWORK="${NETWORK:-finney}"
MINER_EXTRA_ARGS="${MINER_EXTRA_ARGS:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
LOG_LEVEL="${LOG_LEVEL:-INFO}"
MINER_PORT="${MINER_PORT:-9000}"
AXON_EXTERNAL_IP="${AXON_EXTERNAL_IP:-}"
AXON_EXTERNAL_PORT="${AXON_EXTERNAL_PORT:-0}"

export MINER_ATTACK_ALGO="${MINER_ATTACK_ALGO:-guarantee}"
export MINER_ATTACK_OBJECTIVE="${MINER_ATTACK_OBJECTIVE:-margin}"
export MINER_ATTACK_MARGIN="${MINER_ATTACK_MARGIN:-0.2}"
export MINER_MINIMIZE_MARGIN="${MINER_MINIMIZE_MARGIN:-0.2}"
export MINER_GREEDY_INITIAL_STEP="${MINER_GREEDY_INITIAL_STEP:-16}"
export MINER_GREEDY_STEP_GROWTH="${MINER_GREEDY_STEP_GROWTH:-1.7}"
export MINER_GREEDY_MAX_ITERS="${MINER_GREEDY_MAX_ITERS:-16}"
export MINER_GUARANTEE_N_ALTS="${MINER_GUARANTEE_N_ALTS:-8}"
export MINER_GUARANTEE_BUDGET_MS="${MINER_GUARANTEE_BUDGET_MS:-9000}"
export MINER_ATTACK_MAX_ITERS="${MINER_ATTACK_MAX_ITERS:-5}"
export MINER_ATTACK_BISECT="${MINER_ATTACK_BISECT:-1}"
# Per-challenge eval-case capture (off unless MINER_EVAL_DUMP_DIR is set).
# Default 0 = unlimited. The continuous-solver pipeline reads this dir as its
# work queue, so we want steady-state dumping; the old 72h cap was effectively
# unlimited anyway (timer resets on every miner restart). See scripts/miner.env.
export MINER_EVAL_DUMP_DIR="${MINER_EVAL_DUMP_DIR:-}"
export MINER_EVAL_DUMP_HOURS="${MINER_EVAL_DUMP_HOURS:-0}"
# Tier-1 score safeguards (both default ON).
export MINER_ROUNDTRIP_VERIFY="${MINER_ROUNDTRIP_VERIFY:-1}"
export MINER_FAST_CACHE_VERIFY="${MINER_FAST_CACHE_VERIFY:-1}"
export MINER_FAST_CACHE_K_THRESHOLD="${MINER_FAST_CACHE_K_THRESHOLD:-100000}"

if [[ -z "$WALLET_NAME" || -z "$WALLET_HOTKEY" ]]; then
  echo "WALLET_NAME and WALLET_HOTKEY must be set in $ENV_FILE"
  exit 1
fi

if [[ ! -d ".venv" ]]; then
  "$PYTHON_BIN" -m venv .venv
fi
source .venv/bin/activate

EXT_ARGS=()
if [[ -n "$AXON_EXTERNAL_IP" ]]; then
  EXT_ARGS+=(--axon.external_ip "$AXON_EXTERNAL_IP")
fi
if [[ "$AXON_EXTERNAL_PORT" != "0" && -n "$AXON_EXTERNAL_PORT" ]]; then
  EXT_ARGS+=(--axon.external_port "$AXON_EXTERNAL_PORT")
fi

echo "starting min-pix miner via nohup (internal=$MINER_PORT external=${AXON_EXTERNAL_IP:-auto}:${AXON_EXTERNAL_PORT:-auto})"
echo "logs: $LOG_FILE"

nohup .venv/bin/python neurons/miner_minpix.py \
  $MINER_EXTRA_ARGS \
  --netuid "$NETUID" \
  --network "$NETWORK" \
  --wallet.name "$WALLET_NAME" \
  --wallet.hotkey "$WALLET_HOTKEY" \
  --axon.port "$MINER_PORT" \
  "${EXT_ARGS[@]}" \
  --log-level "$LOG_LEVEL" \
  >>"$LOG_FILE" 2>&1 &

PID=$!
echo "$PID" > "$PID_FILE"
disown "$PID" 2>/dev/null || true

sleep 2
if kill -0 "$PID" 2>/dev/null; then
  echo "✓ miner started pid=$PID"
  echo "tail logs with: tail -f $LOG_FILE"
else
  echo "✗ miner failed to start — check $LOG_FILE"
  tail -20 "$LOG_FILE" 2>/dev/null
  exit 1
fi
