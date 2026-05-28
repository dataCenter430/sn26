#!/usr/bin/env bash
# Run the SN26 Perturb dashboard under PM2.
#
# Defaults assume the 1:1 NAT mapping internal=18000 → external=20488 on the
# Japan pod. Reachable at http://95.216.248.172:20488 once running.
#
# Usage:
#   bash ./scripts/run_dashboard.sh            # PM2-managed background
#   bash ./scripts/run_dashboard.sh stop       # stop and remove from PM2
#   bash ./scripts/run_dashboard.sh logs       # tail PM2 logs
#   bash ./scripts/run_dashboard.sh restart    # restart in place
#
# Override defaults via env vars:
#   DASHBOARD_PORT=18000  DASHBOARD_USER_UID=240  bash ./scripts/run_dashboard.sh

set -euo pipefail
cd "$(dirname "$0")/.."

APP_NAME="perturb-dashboard"
PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
DASHBOARD_PORT="${DASHBOARD_PORT:-18000}"
DASHBOARD_HOST="${DASHBOARD_HOST:-0.0.0.0}"
DASHBOARD_USER_UID="${DASHBOARD_USER_UID:-240}"
DASHBOARD_WINDOW="${DASHBOARD_WINDOW:-50}"
DASHBOARD_REFRESH="${DASHBOARD_REFRESH:-30}"
WANDB_ENTITY="${WANDB_ENTITY:-perturb-ai}"
WANDB_PROJECT="${WANDB_PROJECT:-perturb-validator}"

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
  exit 1
fi

ACTION="${1:-start}"

case "$ACTION" in
  stop)
    pm2 delete "$APP_NAME" 2>/dev/null || echo "$APP_NAME not running"
    pm2 save
    exit 0
    ;;
  logs)
    exec pm2 logs "$APP_NAME"
    ;;
  restart)
    pm2 restart "$APP_NAME"
    pm2 status "$APP_NAME"
    exit 0
    ;;
  start)
    ;;
  *)
    echo "Unknown action: $ACTION (use: start | stop | restart | logs)"
    exit 1
    ;;
esac

echo "Starting $APP_NAME under PM2 (port=$DASHBOARD_PORT user_uid=$DASHBOARD_USER_UID)..."
if pm2 describe "$APP_NAME" >/dev/null 2>&1; then
  pm2 delete "$APP_NAME"
fi

pm2 start "$PYTHON_BIN" --name "$APP_NAME" -- \
  dashboard/app.py \
  --port "$DASHBOARD_PORT" \
  --host "$DASHBOARD_HOST" \
  --user-uid "$DASHBOARD_USER_UID" \
  --window "$DASHBOARD_WINDOW" \
  --refresh "$DASHBOARD_REFRESH" \
  --wandb-entity "$WANDB_ENTITY" \
  --wandb-project "$WANDB_PROJECT"

pm2 save
pm2 status "$APP_NAME"

echo
echo "Dashboard reachable at:"
echo "  http://localhost:$DASHBOARD_PORT      (on the pod)"
echo "  http://95.216.248.172:20488          (external, if DASHBOARD_PORT=18000)"
echo
echo "Tail logs with:  bash scripts/run_dashboard.sh logs"
