#!/usr/bin/env bash
# Continuously offline-solve weak eval_dump cases and feed the result into the
# live miner's cache (via attack_cache_prebuilt_continuous.pkl shard +
# AttackCache.reload_prebuilt every 5 min). Managed under PM2.
#
# This is the always-on "personalized Total Coverage" — it learns the validator's
# image distribution from your actual traffic, no Pexels API key required.
#
# Usage:
#   bash ./scripts/run_continuous_solver.sh            # start (default 6 threads)
#   bash ./scripts/run_continuous_solver.sh --threads 4
#   bash ./scripts/run_continuous_solver.sh --stop
#   bash ./scripts/run_continuous_solver.sh --status
#   bash ./scripts/run_continuous_solver.sh --logs
#
# CPU footprint: --threads × 1 process. Default 6 of 16 cores. Adjust based on
# how heavily the live miner is using CPU (refine uses up to 8/core under load).

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

THREADS="2"   # was 6 — caused live miner timeouts (~5 × 408 on 2026-05-25). The solver
              # is continuous so even 6 cores at 50-100% steals from miner's grad passes,
              # pushing attack_ms from ~7s → ~9.5s and breaching the 10s validator deadline.
              # At 2 threads, solver is ~3× slower (cache fills ~10 entries/h vs 30) but
              # miner stays safe at total_ms ~7.5s. Override per-launch: --threads 4.
NAME="perturb-continuous-solver"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --threads) THREADS="$2"; shift 2 ;;
    --stop)
      pm2 describe "$NAME" >/dev/null 2>&1 && pm2 delete "$NAME" && pm2 save
      echo "stopped $NAME"; exit 0 ;;
    --status)
      pm2 status "$NAME" 2>/dev/null || echo "$NAME is not running"
      exit 0 ;;
    --logs)
      pm2 logs "$NAME" --lines 50 --nostream; exit 0 ;;
    -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if ! command -v pm2 >/dev/null 2>&1; then
  echo "ERROR: pm2 not found. Install: npm i -g pm2" >&2
  exit 1
fi

if pm2 describe "$NAME" >/dev/null 2>&1; then
  echo "$NAME already exists — restarting cleanly"
  pm2 delete "$NAME"
fi

echo "starting $NAME with $THREADS CPU threads (of $(nproc) total), nice=19 (lowest priority)"
# nice -n 19 ensures the kernel ALWAYS prefers the live miner under contention.
# The solver becomes a true background tenant — it only gets CPU cycles the
# miner doesn't want. Combined with the THREADS cap, this is two independent
# safeguards against starving the miner's grad passes near the 10s deadline.
OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" \
pm2 start /usr/bin/nice --name "$NAME" \
  --interpreter none \
  --max-memory-restart 6G \
  -- -n 19 .venv/bin/python scripts/continuous_solver.py
# max-memory-restart: 6G (was 4G). EfficientNet + autograd activations alone
# hold ~2 GB resident; with PyTorch's CPU allocator caching across solves,
# 4 GB was triggering periodic mid-batch restarts. The solver's per-solve
# release (gc.collect + malloc_trim) keeps the trend flat, but 6 GB gives
# margin for transient spikes on larger Pexels-medium images. Host has 16 GB
# total; live miner uses ~3.5 GB, leaves ~6 GB free.
pm2 save
pm2 status "$NAME"
echo
echo "watch progress:   bash $0 --logs   (or: pm2 logs $NAME)"
echo "stop:             bash $0 --stop"
echo
echo "shards written:   logs/attack_cache_prebuilt_continuous.pkl"
echo "meta:             logs/continuous_solver_meta.json"
