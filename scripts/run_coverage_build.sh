#!/usr/bin/env bash
# Launch the "Total Coverage" build for sn26 — crawl the validator's reachable
# Pexels image space, then solve each to minimum-K in the background under PM2.
# Shards land in logs/attack_cache_prebuilt_w*.pkl and the live miner hot-merges
# them every 5 min (AttackCache.reload_prebuilt) — no miner restart needed.
#
# Requirements:
#   - PEXELS_API_KEY in scripts/miner.env (or current shell). Free key:
#     https://www.pexels.com/api/
#   - PM2 installed (already used for the miner)
#
# Usage:
#   bash ./scripts/run_coverage_build.sh                 # full pipeline (crawl + solve deep)
#   bash ./scripts/run_coverage_build.sh --crawl-only    # just refresh the registry
#   bash ./scripts/run_coverage_build.sh --solve-only    # skip crawl, just (re)solve
#   bash ./scripts/run_coverage_build.sh --tier quick    # quick coverage pass (8s/image)
#   bash ./scripts/run_coverage_build.sh --workers 4 --threads 2
#
# Tuning notes for this host (16-CPU, CPU-only, alongside the live miner):
#   default --workers=4 --threads=2  → 8 CPUs for the solver, 8 for miner+system.
#   bumping workers risks slowing miner responses past the 10s validator deadline.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# ---- args ----
MODE="full"
TIER="deep"
WORKERS="4"
THREADS="2"
QUICK_BUDGET_MS="8000"
DEEP_BUDGET_MS="60000"
COVERAGE_DIR="coverage"
OUT_DIR="logs"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --crawl-only) MODE="crawl"; shift ;;
    --solve-only) MODE="solve"; shift ;;
    --tier)       TIER="$2"; shift 2 ;;
    --workers)    WORKERS="$2"; shift 2 ;;
    --threads)    THREADS="$2"; shift 2 ;;
    --quick-budget-ms) QUICK_BUDGET_MS="$2"; shift 2 ;;
    --deep-budget-ms)  DEEP_BUDGET_MS="$2"; shift 2 ;;
    --coverage-dir)    COVERAGE_DIR="$2"; shift 2 ;;
    --out-dir)         OUT_DIR="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,25p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

# ---- pick up miner.env (gives us PEXELS_API_KEY if you put it there) ----
ENV_FILE="$ROOT_DIR/scripts/miner.env"
if [[ -f "$ENV_FILE" ]]; then
  # shellcheck disable=SC1090
  set -a; source "$ENV_FILE"; set +a
fi

if [[ "$MODE" != "solve" && -z "${PEXELS_API_KEY:-}" ]]; then
  echo "ERROR: PEXELS_API_KEY not set in env or $ENV_FILE."
  echo "       Get a free key at https://www.pexels.com/api/ and add:"
  echo "         PEXELS_API_KEY=\"your-key\""
  echo "       to scripts/miner.env, then re-run."
  exit 1
fi

mkdir -p "$COVERAGE_DIR" "$OUT_DIR"

# ---- 1. crawl (skipped in --solve-only) ----
if [[ "$MODE" != "solve" ]]; then
  echo "[1/2] crawling validator image space -> $COVERAGE_DIR/registry.json (nice=19, lowest priority)"
  echo "      (resumable — already-downloaded photos are skipped)"
  # nice -n 19 = the kernel always prefers the live miner under contention.
  # Matches the coverage_solver and continuous_solver settings.
  /usr/bin/nice -n 19 .venv/bin/python scripts/coverage_crawler.py \
    --pexels-api-key "$PEXELS_API_KEY" \
    --out-dir "$COVERAGE_DIR"
  if [[ ! -f "$COVERAGE_DIR/registry.json" ]]; then
    echo "ERROR: crawl finished but $COVERAGE_DIR/registry.json missing." >&2
    exit 1
  fi
  registry_count=$(.venv/bin/python -c "import json; print(len(json.load(open('$COVERAGE_DIR/registry.json')).get('photos', {})))")
  echo "      registry now has $registry_count photos"
fi

if [[ "$MODE" == "crawl" ]]; then
  echo "crawl-only mode — done."
  exit 0
fi

# ---- 2. launch solver under PM2 (background, managed, logged) ----
if ! command -v pm2 >/dev/null 2>&1; then
  echo "ERROR: pm2 not found. Either install (npm i -g pm2) or run the solver" >&2
  echo "       directly: .venv/bin/python scripts/coverage_solver.py --tier $TIER \\" >&2
  echo "                 --workers $WORKERS --threads-per-worker $THREADS \\" >&2
  echo "                 --deep-budget-ms $DEEP_BUDGET_MS --coverage-dir $COVERAGE_DIR" >&2
  exit 1
fi

NAME="perturb-coverage-solver-$TIER"
echo "[2/2] launching $NAME under PM2"
echo "      workers=$WORKERS threads-per-worker=$THREADS tier=$TIER"
echo "      deep-budget-ms=$DEEP_BUDGET_MS quick-budget-ms=$QUICK_BUDGET_MS"
echo "      CPU footprint: $((WORKERS * THREADS)) of $(nproc) cores"

if pm2 describe "$NAME" >/dev/null 2>&1; then
  pm2 delete "$NAME"
fi

# nice -n 19 = lowest scheduling priority. Matches continuous_solver. Ensures the
# live miner always gets CPU first under contention — the solver is genuinely
# background work that should never delay a validator response.
pm2 start /usr/bin/nice --name "$NAME" \
  --interpreter none \
  --max-memory-restart 8G \
  -- -n 19 .venv/bin/python scripts/coverage_solver.py \
     --tier "$TIER" \
     --workers "$WORKERS" \
     --threads-per-worker "$THREADS" \
     --coverage-dir "$COVERAGE_DIR" \
     --out-dir "$OUT_DIR" \
     --quick-budget-ms "$QUICK_BUDGET_MS" \
     --deep-budget-ms "$DEEP_BUDGET_MS"
pm2 save
pm2 status "$NAME"

echo
echo "Solver running in background. To watch progress:"
echo "  pm2 logs $NAME"
echo
echo "Shards land in $OUT_DIR/attack_cache_prebuilt_w*.pkl;"
echo "the live miner hot-merges them every 5 min (no restart)."
echo
echo "Re-run cross-UID report after a few hours:"
echo "  ./scripts/cross_uid_gap_report.py"
