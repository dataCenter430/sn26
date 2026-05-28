# SN26 Perturb Dashboard

Real-time leaderboard for monitoring the Perturb (sn26) validator. By default it pulls **live wandb logs** (no API key needed — the `perturb-ai/perturb-validator` project is public) and auto-discovers the currently-running validator run. Refreshes every 30s on the backend, 20s in the browser.

![dashboard preview](./preview.png)

## Quick start

```bash
# 1. Install dependencies
pip install flask requests

# 2. Run (defaults: live wandb + auto-discover active run + highlight uid=240)
python dashboard/app.py

# 3. Open in browser
#    http://localhost:5000
#    (or http://<your-pod-ip>:5000 from your laptop)
```

That's it. No `--log` file, no API key, no wandb SDK required.

## What it shows

- **KPIs**: top-1 / top-3 boundary score / your rank / total miners
- **Leaderboard table**: sortable by any column
  - `uid` (your UID highlighted blue, top-3 medal-colored)
  - `rolling_avg` (mean over last 50 responses — matches validator's window)
  - `succ%`, `n` (window size used)
  - `succ_mean` (success-only mean)
  - `rmse`, `rt_ms` (mean over success responses)
  - `last_sc`, `last_ts` (most recent response)
- **All Responses Feed** (full-width): every parsed `uid=... status=...` line, filterable by UID / reason / score range. Click any leaderboard row to auto-filter the feed to that UID.
- **Last 15 rounds** from validator's `loop_summary` lines
- **Last 10 challenges** with prompts and true_labels
- **Wandb status bar** (top of page): which run is being tailed, how many new lines pulled on the last refresh

## CLI options

```
--user-uid N            Your UID to highlight in the table. Default: 240
--window N              Rolling window size (validator uses 50). Default: 50
--min-responses N       Min responses required to include a UID. Default: 10
--port N                HTTP port. Default: 5000
--host HOST             Bind host. Default: 0.0.0.0
--refresh SECS          Backend cache refresh interval. Default: 30
--wandb-entity ENT      Wandb entity. Default: perturb-ai
--wandb-project PROJ    Wandb project. Default: perturb-validator
--log PATH              Override: tail a local validator log file instead of wandb.
```

## How live wandb data works

On each refresh the dashboard:
1. Hits wandb's public GraphQL endpoint (`https://api.wandb.ai/graphql`) — no auth needed.
2. Lists runs in `perturb-ai/perturb-validator`, prefers `state == "running"`, falls back to the most-recently-updated run.
3. Pulls `output.log` line-by-line via cursor-based pagination, appending new lines to a local cache (`./dashboard/.wandb_cache/wandb_<entity>_<project>_<run>.log`).
4. Re-parses the cached log into leaderboard / rounds / challenges / feed.

If the active run flips to a new validator restart, the dashboard auto-switches on the next refresh.

## Parser format support

The parser handles both validator log formats:
- **Wandb raw `output.log`**: one timestamp per block header (`miner_response_evaluations block=X count=Y`), followed by untimestamped `uid=N status=... score=...` rows. The parser tracks the most recent timestamp and applies it to subsequent rows.
- **Legacy `export.txt`**: every line carries its own `YYYY-MM-DD HH:MM:SS` prefix.

## Running on a remote pod

```bash
# On the pod (bind to a NAT-mapped public port if reachable, else use SSH tunnel):
python dashboard/app.py --port 5000

# From laptop, tunnel:
ssh -L 5000:localhost:5000 user@your-pod-host
# Then open http://localhost:5000 in your laptop browser.
```

Or bind directly to a publicly-mapped port:
```bash
python dashboard/app.py --port 22104
```

## Fallback: tail a local log file

Useful when you've snapshotted logs to disk or wandb is unreachable:
```bash
python dashboard/app.py --log /workspace/bt/26/Perturb/export.txt
```

## How the rolling avg is computed

Matches the validator's [`_set_weights`](../neurons/validator.py) logic:

- Window = last 50 responses per UID
- Failures (timeouts, label-match, etc.) count as `score = 0` in the average
- A UID needs ≥ `--min-responses` responses to appear in the leaderboard

## Browser features

- **Click column headers** to sort ascending/descending
- **Click any leaderboard row** to filter the All Responses feed to that UID
- **Type UIDs** in "Filter UID" (comma-separated, e.g. `240,1,248`) to see specific miners
- **Manual refresh** button forces an immediate wandb pull
- Auto-refresh every 20 seconds
- Top-3 rows highlighted with medal colors; your UID row in blue

## Architecture

```
   wandb GraphQL API (public, no auth)
            │
            ▼
    WandbFetcher — discovers active run + paginates output.log
            │ (writes to ./dashboard/.wandb_cache/wandb_*.log)
            ▼
    parse_log_file() — regex parses
       ◇ per-miner responses (timestamp-tracked across blocks)
       ◇ per-round summaries
       ◇ challenge metadata
            │
            ▼
    Background thread → cache (refreshes every 30s)
            │
            ▼
    GET /api/data → JSON
            │
            ▼
    Browser (auto-refreshes every 20s, sortable, filterable)
```

## Troubleshooting

**`wandb: no run` in status bar**: the entity/project has no runs yet, or wandb is down. Check `https://wandb.ai/perturb-ai/perturb-validator` in a browser.

**Blank table**: no UID has hit `--min-responses` yet. Try `--min-responses 1`.

**Score doesn't match `btcli`**: dashboard shows the validator's *current* rolling-50 avg. On-chain weights only update at tempo (~70 min on sn26), so chain incentive can lag by up to a full tempo.

**Stale data**: hit the manual refresh button, or check the status bar — `+0 new` lines means wandb hasn't logged new evaluations since the last poll.

**Local fallback works but wandb mode doesn't**: confirm outbound HTTPS to `api.wandb.ai` is allowed from the host.

## Files

- `app.py` — single-file Flask app with embedded HTML/CSS/JS + WandbFetcher
- `README.md` — this file
