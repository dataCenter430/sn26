#!/usr/bin/env bash
# Run the min-pixel attack miner under PM2, using scripts/miner.env for wallet/network
# and (optionally) NAT-mapped external IP/port.
#
#   bash ./scripts/run_miner_minpix.sh              # PM2-managed background
#   bash ./scripts/run_miner_minpix.sh --foreground # blocks, prints logs
#
# NAT / port-forwarding setup (for pods where internal port != external port):
#   In scripts/miner.env, set:
#     MINER_PORT=8099                # internal port your axon binds to
#     AXON_EXTERNAL_IP=95.216.248.172   # public IP validators will dial
#     AXON_EXTERNAL_PORT=8099        # public port validators will dial (post-NAT)
#
#   When internal == external (e.g. ports 21357 or 8099 in the 1:1 mapping),
#   AXON_EXTERNAL_PORT can be omitted — bittensor will publish MINER_PORT itself.
#
# Attack tuning (optional, set in scripts/miner.env):
#   MINER_ATTACK_OBJECTIVE="margin"  # or "ce"
#   MINER_ATTACK_MAX_ITERS="3"
#   MINER_ATTACK_BISECT="1"          # "0" disables bisect (faster, larger K)

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
SCRIPT_DIR="$ROOT_DIR/scripts"
ENV_FILE="$SCRIPT_DIR/miner.env"
EXAMPLE_ENV_FILE="$SCRIPT_DIR/miner.env.example"

if [[ ! -f "$ENV_FILE" ]]; then
  if [[ -f "$EXAMPLE_ENV_FILE" ]]; then
    echo "Missing $ENV_FILE"
    echo "Create it from template:"
    echo "  cp \"$EXAMPLE_ENV_FILE\" \"$ENV_FILE\""
    echo "Then edit wallet/network values and run this command again."
    exit 1
  fi
fi

if [[ -f "$ENV_FILE" ]]; then
  # shellcheck disable=SC1090
  source "$ENV_FILE"
fi

WALLET_NAME="${WALLET_NAME:-}"
WALLET_HOTKEY="${WALLET_HOTKEY:-}"
NETUID="${NETUID:-1}"
NETWORK="${NETWORK:-local}"
MINER_EXTRA_ARGS="${MINER_EXTRA_ARGS:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
LOG_LEVEL="${LOG_LEVEL:-INFO}"
MINER_PORT="${MINER_PORT:-9000}"
AXON_EXTERNAL_IP="${AXON_EXTERNAL_IP:-}"
AXON_EXTERNAL_PORT="${AXON_EXTERNAL_PORT:-0}"

# Export ALL MINER_* env vars so PM2's child process inherits them.
# (Without this, only the 3 below would propagate and the new attack-tuning
# vars set in miner.env would be silently ignored.)
export MINER_ATTACK_ALGO="${MINER_ATTACK_ALGO:-guarantee}"
export MINER_ATTACK_OBJECTIVE="${MINER_ATTACK_OBJECTIVE:-margin}"
export MINER_ATTACK_MARGIN="${MINER_ATTACK_MARGIN:-0.2}"
export MINER_MINIMIZE_MARGIN="${MINER_MINIMIZE_MARGIN:-0.2}"
export MINER_ATTACK_MAX_ITERS="${MINER_ATTACK_MAX_ITERS:-5}"
export MINER_ATTACK_BISECT="${MINER_ATTACK_BISECT:-1}"
export MINER_GREEDY_INITIAL_STEP="${MINER_GREEDY_INITIAL_STEP:-8}"
export MINER_GREEDY_STEP_GROWTH="${MINER_GREEDY_STEP_GROWTH:-1.7}"
export MINER_GREEDY_MAX_ITERS="${MINER_GREEDY_MAX_ITERS:-18}"
export MINER_GUARANTEE_N_ALTS="${MINER_GUARANTEE_N_ALTS:-8}"
export MINER_GUARANTEE_BUDGET_MS="${MINER_GUARANTEE_BUDGET_MS:-9000}"
export MINER_USE_AMP="${MINER_USE_AMP:-1}"
export MINER_CACHE_ENABLED="${MINER_CACHE_ENABLED:-1}"
export MINER_CACHE_MAX_ENTRIES="${MINER_CACHE_MAX_ENTRIES:-5000}"
export MINER_CACHE_STATS_EVERY="${MINER_CACHE_STATS_EVERY:-20}"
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

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python interpreter not found: $PYTHON_BIN"
  exit 1
fi

if [[ ! -d ".venv" ]]; then
  "$PYTHON_BIN" -m venv .venv
fi

source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .

EXT_ARGS=()
if [[ -n "$AXON_EXTERNAL_IP" ]]; then
  EXT_ARGS+=(--axon.external_ip "$AXON_EXTERNAL_IP")
fi
if [[ "$AXON_EXTERNAL_PORT" != "0" && -n "$AXON_EXTERNAL_PORT" ]]; then
  EXT_ARGS+=(--axon.external_port "$AXON_EXTERNAL_PORT")
fi

if [[ "${1:-}" == "--foreground" ]]; then
  echo "Starting min-pix miner foreground (internal=$MINER_PORT external=${AXON_EXTERNAL_IP:-auto}:${AXON_EXTERNAL_PORT:-auto})..."
  python neurons/miner_minpix.py \
    $MINER_EXTRA_ARGS \
    --netuid "$NETUID" \
    --network "$NETWORK" \
    --wallet.name "$WALLET_NAME" \
    --wallet.hotkey "$WALLET_HOTKEY" \
    --axon.port "$MINER_PORT" \
    "${EXT_ARGS[@]}" \
    --log-level "$LOG_LEVEL"
  exit 0
fi

# Locate pm2: prefer system PATH, fall back to NVM install path
if ! command -v pm2 >/dev/null 2>&1; then
  if [[ -d /opt/nvm/versions/node ]]; then
    export PATH="$(ls -d /opt/nvm/versions/node/*/bin 2>/dev/null | head -1):$PATH"
  fi
  if [[ -d $HOME/.nvm/versions/node ]]; then
    export PATH="$(ls -d $HOME/.nvm/versions/node/*/bin 2>/dev/null | head -1):$PATH"
  fi
fi
if ! command -v pm2 >/dev/null 2>&1; then
  echo "ERROR: pm2 not found in PATH. Install with: npm install -g pm2"
  echo "       OR use scripts/run_miner_minpix_nohup.sh instead"
  exit 1
fi

echo "Starting min-pix miner under PM2 (internal=$MINER_PORT external=${AXON_EXTERNAL_IP:-auto}:${AXON_EXTERNAL_PORT:-auto})..."
if pm2 describe perturb-miner-minpix >/dev/null 2>&1; then
  pm2 delete perturb-miner-minpix
fi
pm2 start ".venv/bin/python" --name perturb-miner-minpix -- \
  neurons/miner_minpix.py \
  $MINER_EXTRA_ARGS \
  --netuid "$NETUID" \
  --network "$NETWORK" \
  --wallet.name "$WALLET_NAME" \
  --wallet.hotkey "$WALLET_HOTKEY" \
  --axon.port "$MINER_PORT" \
  "${EXT_ARGS[@]}" \
  --log-level "$LOG_LEVEL"
pm2 save
pm2 status perturb-miner-minpix
