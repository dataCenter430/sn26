"""
Perturb sn26 Dashboard — real-time leaderboard from validator logs.

Default mode: tails a local validator log file (e.g. ./export.txt) and shows
per-UID leaderboard with rolling-window stats.

Optional mode: pulls directly from a wandb run if WANDB_API_KEY is set.

Run:
    pip install flask wandb       # wandb only needed for the optional --wandb mode
    python dashboard/app.py                              # uses ./export.txt
    python dashboard/app.py --log /path/to/export.txt   # custom log file
    python dashboard/app.py --user-uid 240 --window 50   # highlight your UID
    python dashboard/app.py --port 5000

Optional: pull from wandb directly:
    export WANDB_API_KEY=...
    python dashboard/app.py --wandb perturb-ai/perturb-validator/zivt8uh7

Open http://localhost:5000 (or the host:port if remote).
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import threading
import time
from typing import Any

try:
    from flask import Flask, jsonify, request
except ImportError:
    print("ERROR: Flask not installed. Run: pip install flask", file=sys.stderr)
    sys.exit(1)

try:
    import requests
except ImportError:
    print("ERROR: requests not installed. Run: pip install requests", file=sys.stderr)
    sys.exit(1)


# ============================================================================
# CONFIG (overridable via CLI args)
# ============================================================================
CONFIG = {
    "log_path": "",              # if set, use local file instead of wandb
    "user_uid": int(os.getenv("SN26_USER_UID", "240")),
    "window_size": 50,           # rolling window size (validator default is 50)
    "min_processed": 10,         # minimum responses required to show a UID in leaderboard
    "wandb_entity": "perturb-ai",
    "wandb_project": "perturb-validator",
    "refresh_interval_s": 30,    # backend cache refresh
    "frontend_refresh_s": 20,    # frontend auto-refresh
    "recent_cap": 500,           # max all_responses to send to frontend
    "port": 5000,
    "host": "0.0.0.0",
}


# ============================================================================
# LOG PARSING
# ============================================================================

# Matches an optional leading timestamp (some log sources prepend it per-line,
# others only have one timestamp on the block header).
LEADING_TS_RE = re.compile(r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})(?:[.,]\d+)? ")

# Matches a per-miner-response line. Timestamp is OPTIONAL — when missing (wandb
# raw output.log format), we use the most-recent preceding timestamp.
# Example matches:
#   "uid=240 status=200 score=0.92 response_time_ms=1387 processed=141 reason=success ..."
#   "2026-05-19 12:32:05 uid=240 status=200 score=0.92 ..."  (export.txt format)
RESPONSE_RE = re.compile(
    r"uid=(?P<uid>\d+) status=(?P<status>\d+) score=(?P<score>\S+) "
    r"response_time_ms=(?P<rt>\d+) processed=(?P<processed>\d+) "
    r"reason=(?P<reason>\S+) norm=(?P<norm>\S+) rmse=(?P<rmse>\S+) "
    r"epsilon=(?P<eps>\S+) ssim=(?P<ssim>\S+) psnr_db=(?P<psnr>\S+)"
)

# Matches a per-round summary line (timestamp optional)
ROUND_RE = re.compile(
    r"loop_summary .*?avg_score=(?P<avg_score>\S+) block=(?P<block>\d+) "
    r"max_score=(?P<max_score>\S+) min_score=(?P<min_score>\S+) "
    r"reasons=(?P<reasons>\S+) selected=(?P<selected>\d+) "
    r"success=(?P<n_succ>\d+)/(?P<n_total>\d+)"
)

# Matches a challenge summary (timestamp optional)
CHALLENGE_RE = re.compile(
    r"challenge_summary .*?epsilon=(?P<eps>\S+).*?prompt=(?P<prompt>\S+) "
    r"task_id=(?P<task_id>\S+) true_label=(?P<true_label>.+?)$"
)


def parse_log_file(path: str) -> dict[str, Any]:
    """Read entire log file and return structured aggregates.

    Returns dict with:
      - 'leaderboard': list of per-UID stats, sorted by rolling_avg desc
      - 'rounds':      list of per-round summary dicts
      - 'challenges':  list of recent challenge metadata
      - 'all_responses': chronological list of every miner response (capped to recent N)
      - 'stats':       overall stats (total responses, last update, etc.)
    """
    if not os.path.exists(path):
        return {"leaderboard": [], "rounds": [], "challenges": [], "all_responses": [],
                "stats": {"error": f"log not found: {path}"}}

    by_uid: dict[int, list[dict]] = collections.defaultdict(list)
    fail_by_uid: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    rounds: list[dict] = []
    challenges: list[dict] = []
    all_responses: list[dict] = []  # every parsed response (in file order)
    total_lines = 0
    last_ts = ""
    seen_round_blocks: set[int] = set()       # dedup rounds by block
    seen_challenge_ids: set[str] = set()      # dedup challenges by task_id

    current_ts = ""  # tracks most-recent timestamp seen (used for untimestamped lines)
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for ln in f:
                total_lines += 1
                # If this line starts with a timestamp, capture it
                ts_m = LEADING_TS_RE.match(ln)
                if ts_m:
                    current_ts = ts_m.group("ts")

                m = RESPONSE_RE.search(ln)
                if m:
                    d = m.groupdict()
                    uid = int(d["uid"])
                    last_ts = current_ts or ""
                    reason = d["reason"]
                    d["ts"] = last_ts
                    response = {
                        "ts": d["ts"],
                        "uid": uid,
                        "status": int(d["status"]),
                        "score": float(d["score"]),
                        "rt": int(d["rt"]),
                        "rmse": float(d["rmse"]),
                        "norm": float(d["norm"]),
                        "eps": float(d["eps"]),
                        "ssim": float(d["ssim"]),
                        "psnr": float(d["psnr"]),
                        "processed": int(d["processed"]),
                        "reason": reason,
                    }
                    all_responses.append(response)
                    if reason == "success":
                        by_uid[uid].append(response)
                    else:
                        fail_by_uid[uid][reason] += 1
                        # Track all responses (incl failures) for rolling-50 calc
                        # (clone, override score=0 for the rolling-50 average)
                        rw = dict(response)
                        rw["score"] = 0.0
                        rw["fail_reason"] = reason
                        by_uid[uid].append(rw)
                    continue

                m2 = ROUND_RE.search(ln)
                if m2:
                    d = m2.groupdict()
                    block = int(d["block"])
                    if block not in seen_round_blocks:
                        seen_round_blocks.add(block)
                        rounds.append({
                            "ts": current_ts,
                            "block": block,
                            "avg_score": float(d["avg_score"]),
                            "max_score": float(d["max_score"]),
                            "min_score": float(d["min_score"]),
                            "selected": int(d["selected"]),
                            "n_succ": int(d["n_succ"]),
                            "n_total": int(d["n_total"]),
                            "reasons": d["reasons"],
                        })
                    continue

                m3 = CHALLENGE_RE.search(ln)
                if m3:
                    cd = m3.groupdict()
                    task_id = cd.get("task_id", "")
                    if task_id not in seen_challenge_ids:
                        seen_challenge_ids.add(task_id)
                        cd["ts"] = current_ts
                        challenges.append(cd)
    except Exception as e:
        return {"leaderboard": [], "rounds": [], "challenges": [], "stats": {"error": str(e)}}

    # Build leaderboard with rolling window of last N responses per UID.
    window = CONFIG["window_size"]
    min_p = CONFIG["min_processed"]
    leaderboard = []
    for uid, lst in by_uid.items():
        if len(lst) < min_p:
            continue
        recent = lst[-window:]
        n_succ_recent = sum(1 for x in recent if x.get("fail_reason") is None)
        n_recent = len(recent)
        rolling_avg = sum(x["score"] for x in recent) / n_recent
        succ_only = [x for x in recent if x.get("fail_reason") is None]
        mean_score_succ = sum(x["score"] for x in succ_only) / max(1, len(succ_only))
        mean_rt = sum(x["rt"] for x in succ_only) / max(1, len(succ_only))
        mean_rmse = sum(x["rmse"] for x in succ_only) / max(1, len(succ_only))
        last = lst[-1]
        first_ts = lst[0]["ts"]
        # Last 12 scores (failures already stored as 0) — drives the trend sparkline.
        recent_scores = [round(x["score"], 4) for x in recent[-12:]]
        leaderboard.append({
            "uid": uid,
            "n_total": len(lst),
            "n_window": n_recent,
            "n_succ_window": n_succ_recent,
            "success_rate": 100 * n_succ_recent / n_recent if n_recent else 0,
            "rolling_avg": rolling_avg,
            "recent_scores": recent_scores,
            "mean_score_succ": mean_score_succ,
            "mean_rt": mean_rt,
            "mean_rmse": mean_rmse,
            "last_score": last["score"],
            "last_ts": last["ts"],
            "last_rmse": last.get("rmse", 0.0),
            "last_reason": last.get("fail_reason", "success"),
            "fail_reasons": dict(fail_by_uid[uid]),
            "processed_count": last.get("processed", 0),
            "first_ts": first_ts,
        })
    # Validator's tie-break: equal rolling_avg → lower UID wins
    # (matches validator.py:_set_weights sort `key=(score, -uid), reverse=True`).
    leaderboard.sort(key=lambda x: (-x["rolling_avg"], x["uid"]))

    # Predict next-tempo WTA emission. Validator requires a UID to have:
    #   processed_count >= 50 lifetime AND len(history) >= 50  (perturbnet/constants.py)
    # Only ranks 1/2/3 get emission (0.70 / 0.29 / 0.01); rank 4+ → 0.
    # Validator also gates on rolling_avg > 0 ("positive_uids" check).
    WTA_SHARES = (70.0, 29.0, 1.0)
    validator_window = 50
    emission_eligible = [
        r for r in leaderboard
        if r["n_window"] >= validator_window and r["rolling_avg"] > 0.0
    ]
    emission_by_uid: dict[int, float] = {}
    for rank0, r in enumerate(emission_eligible[:3]):
        emission_by_uid[r["uid"]] = WTA_SHARES[rank0]
    for r in leaderboard:
        r["emission_pct"] = emission_by_uid.get(r["uid"], 0.0)

    # Cap all_responses to most recent N to avoid bloating the API response
    recent_responses_cap = CONFIG.get("recent_cap", 500)
    return {
        "leaderboard": leaderboard,
        "rounds": rounds[-30:],
        "challenges": challenges[-20:],
        "all_responses": all_responses[-recent_responses_cap:],
        "stats": {
            "total_lines": total_lines,
            "n_uids": len(by_uid),
            "n_rounds": len(rounds),
            "n_responses_total": len(all_responses),
            "n_responses_shown": min(len(all_responses), recent_responses_cap),
            "last_ts": last_ts,
            "log_path": path,
            "file_size": os.path.getsize(path) if os.path.exists(path) else 0,
            "window_size": window,
            "user_uid": CONFIG["user_uid"],
        },
    }


# ============================================================================
# WANDB LIVE FETCHER (anonymous GraphQL — no API key needed for public project)
# ============================================================================

GRAPHQL_URL = "https://api.wandb.ai/graphql"
WANDB_CACHE_DIR = "/tmp/sn26_dashboard"


def _gql(query: str, variables: dict, timeout: int = 20) -> dict:
    r = requests.post(GRAPHQL_URL, json={"query": query, "variables": variables}, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    if "errors" in data:
        raise RuntimeError(f"GraphQL errors: {data['errors']}")
    return data["data"]


def discover_active_validator_run(entity: str, project: str) -> str | None:
    """Find the active validator run. Prefers state='running', falls back to most recent."""
    q = """query DiscoverRuns($entity: String!, $name: String!) {
        project(entityName: $entity, name: $name) {
            runs(first: 20, order: "-createdAt") {
                edges { node { name state createdAt } }
            }
        }
    }"""
    try:
        data = _gql(q, {"entity": entity, "name": project})
        edges = data["project"]["runs"]["edges"]
        runs = [e["node"] for e in edges]
        if not runs:
            return None
        # Prefer running state
        running = [r for r in runs if r["state"] == "running"]
        if running:
            return running[0]["name"]  # newest running
        # Else most recent
        return runs[0]["name"]
    except Exception as e:
        print(f"[wandb] discover_active_validator_run failed: {e}", file=sys.stderr)
        return None


# wandb's logLines `after` cursor is broken for forward pagination — every page
# returns the SAME most-recent 500 lines, so cursor-based tailing just appends
# duplicates forever. Instead we request the tail directly with `last: N`
# (wandb caps this at 10000) and overwrite the local cache each refresh.
# 10000 lines ≈ 100 validator rounds — well beyond the rolling-50 window.
WANDB_TAIL_LINES = 10000


def fetch_run_log_tail(entity: str, project: str, run_name: str,
                       n_lines: int = WANDB_TAIL_LINES) -> list[str]:
    """Fetch the most recent `n_lines` log lines for a run, chronological order."""
    q = """query RunLogTail($entity: String!, $project: String!, $name: String!, $n: Int!) {
        project(entityName: $entity, name: $project) {
            run(name: $name) {
                logLines(last: $n) {
                    edges { node { line } }
                }
            }
        }
    }"""
    data = _gql(q, {"entity": entity, "project": project, "name": run_name, "n": n_lines}, timeout=60)
    edges = data["project"]["run"]["logLines"]["edges"]
    return [e["node"]["line"] for e in edges]


class WandbFetcher:
    """Stateless wandb log fetcher.

    On each .refresh(), discovers the active run, fetches the most-recent
    `WANDB_TAIL_LINES` log lines, and overwrites the local cache file. No
    accumulation and no cursor — so no risk of duplicated content.
    """

    def __init__(self, entity: str, project: str, cache_dir: str = WANDB_CACHE_DIR):
        self.entity = entity
        self.project = project
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)
        self.current_run: str | None = None
        self.last_discover_ts: float = 0.0
        self.discover_interval_s: float = 300.0  # re-check active run every 5 min

    @property
    def log_path(self) -> str:
        run = self.current_run or "unknown"
        return os.path.join(self.cache_dir, f"wandb_{self.entity}_{self.project}_{run}.log")

    def refresh(self) -> dict:
        """Discover active run + fetch the latest log tail. Returns status dict."""
        now = time.time()
        if not self.current_run or now - self.last_discover_ts > self.discover_interval_s:
            discovered = discover_active_validator_run(self.entity, self.project)
            self.last_discover_ts = now
            if discovered and discovered != self.current_run:
                print(f"[wandb] active run: {self.current_run} → {discovered}")
                self.current_run = discovered
        if not self.current_run:
            return {"ok": False, "error": "no active run discovered"}

        try:
            lines = fetch_run_log_tail(self.entity, self.project, self.current_run)
        except Exception as e:
            print(f"[wandb] log fetch failed: {e}", file=sys.stderr)
            return {"ok": False, "error": f"fetch failed: {e}", "run": self.current_run}

        # Overwrite the cache file with the fresh tail — no append, no duplication.
        with open(self.log_path, "w", encoding="utf-8") as f:
            for ln in lines:
                f.write(ln if ln.endswith("\n") else ln + "\n")

        return {
            "ok": True,
            "run": self.current_run,
            "n_lines": len(lines),
            "log_path": self.log_path,
        }


# ============================================================================
# BACKGROUND CACHE
# ============================================================================

_cache: dict[str, Any] = {"data": None, "ts": 0, "wandb_status": None}
_cache_lock = threading.Lock()
_wandb_fetcher: WandbFetcher | None = None


def refresh_cache():
    """Pull latest logs (wandb or local) and re-parse."""
    log_path = CONFIG["log_path"]
    wandb_status = None
    if not log_path:
        # Default mode: pull from wandb
        if _wandb_fetcher is not None:
            wandb_status = _wandb_fetcher.refresh()
            if wandb_status.get("ok"):
                log_path = wandb_status["log_path"]
    if not log_path or not os.path.exists(log_path):
        with _cache_lock:
            _cache["wandb_status"] = wandb_status
        return
    data = parse_log_file(log_path)
    with _cache_lock:
        _cache["data"] = data
        _cache["ts"] = time.time()
        _cache["wandb_status"] = wandb_status


def background_refresher():
    """Background thread that refreshes the cache every refresh_interval_s."""
    while True:
        try:
            refresh_cache()
        except Exception as e:
            print(f"[refresh] error: {e}", file=sys.stderr)
        time.sleep(CONFIG["refresh_interval_s"])


# ============================================================================
# FLASK APP
# ============================================================================

app = Flask(__name__)


@app.route("/")
def index():
    return HTML_PAGE


@app.route("/api/data")
def api_data():
    with _cache_lock:
        if _cache["data"] is None:
            return jsonify({"error": "cache not yet warmed up",
                            "wandb_status": _cache.get("wandb_status")}), 503
        data = dict(_cache["data"])
        data["cache_ts"] = _cache["ts"]
        data["age_s"] = round(time.time() - _cache["ts"], 1)
        data["frontend_refresh_s"] = CONFIG["frontend_refresh_s"]
        data["wandb_status"] = _cache.get("wandb_status")
        return jsonify(data)


@app.route("/api/refresh", methods=["POST"])
def api_refresh():
    refresh_cache()
    return jsonify({"ok": True, "ts": _cache["ts"]})


# ============================================================================
# EMBEDDED HTML/CSS/JS
# ============================================================================

HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>SN26 Perturb Dashboard</title>
<style>
* { box-sizing: border-box; }
body { font-family: -apple-system, system-ui, "Segoe UI", monospace; background: #0d1117; color: #c9d1d9; margin: 0; padding: 12px; font-size: 13px; }
h1 { font-size: 20px; margin: 0 0 8px 0; color: #58a6ff; }
.subtitle { color: #8b949e; font-size: 11px; margin-bottom: 12px; }
.toolbar { display: flex; gap: 12px; align-items: center; margin-bottom: 12px; flex-wrap: wrap; }
.toolbar label { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: #8b949e; }
.toolbar input, .toolbar select { background: #0d1117; color: #c9d1d9; border: 1px solid #30363d; padding: 7px 10px; font-size: 13px; font-family: inherit; border-radius: 6px; }
.toolbar input:focus, .toolbar select:focus, .responses-toolbar input:focus, .responses-toolbar select:focus { outline: none; border-color: #58a6ff; box-shadow: 0 0 0 2px rgba(56,139,253,0.25); }
/* Buttons */
button.btn { background: #21262d; color: #c9d1d9; border: 1px solid #3d444d; padding: 7px 14px; font-size: 13px; font-family: inherit; border-radius: 6px; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; transition: background .15s, border-color .15s, transform .05s; }
button.btn:hover { background: #30363d; border-color: #58a6ff; }
button.btn:active { transform: translateY(1px); }
button.btn:disabled { opacity: .6; cursor: default; }
button.btn-primary { background: #1f6feb; border-color: #1f6feb; color: #fff; font-weight: 600; }
button.btn-primary:hover { background: #388bfd; border-color: #388bfd; }
.refresh-icon { display: inline-block; font-size: 15px; line-height: 1; }
.refresh-icon.spinning { animation: spin .7s linear infinite; }
@keyframes spin { to { transform: rotate(360deg); } }
.toolbar .status { margin-left: auto; color: #8b949e; font-size: 11px; }
.grid { display: grid; grid-template-columns: 1fr 360px; gap: 12px; }
.panel { background: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 10px; }
.panel h2 { font-size: 13px; margin: 0 0 8px 0; color: #79c0ff; text-transform: uppercase; letter-spacing: 0.5px; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { padding: 5px 8px; text-align: right; border-bottom: 1px solid #21262d; }
th { background: #1c2230; color: #adbac7; font-weight: 700; font-size: 12px; text-transform: uppercase; letter-spacing: 0.4px; cursor: pointer; user-select: none; position: sticky; top: 0; padding: 11px 8px; border-bottom: 2px solid #30363d; }
th:hover { color: #58a6ff; }
th.sorted-asc::after { content: " ▲"; }
th.sorted-desc::after { content: " ▼"; }
td.left, th.left { text-align: left; }
tbody tr:nth-child(even) { background: #0f141b; }
tbody tr:hover { background: #21262d; }
.rank-1 td { background: linear-gradient(90deg, rgba(255,215,0,0.15), transparent); border-left: 3px solid #ffd700; }
.rank-2 td { background: linear-gradient(90deg, rgba(192,192,192,0.12), transparent); border-left: 3px solid #c0c0c0; }
.rank-3 td { background: linear-gradient(90deg, rgba(205,127,50,0.12), transparent); border-left: 3px solid #cd7f32; }
tr.you td { background: linear-gradient(90deg, rgba(56,139,253,0.20), transparent) !important; border-left: 3px solid #58a6ff !important; font-weight: 600; }
/* Trend sparkline */
.spark-cell { white-space: nowrap; }
svg.spark { vertical-align: middle; }
.spark-arrow { font-size: 9px; margin-left: 3px; vertical-align: middle; }
.uid-cell { font-weight: 600; }
.score-good { color: #56d364; }
.score-ok { color: #d29922; }
.score-bad { color: #f85149; }
.you-badge { background: #58a6ff; color: #0d1117; font-size: 9px; padding: 1px 5px; border-radius: 3px; margin-left: 4px; font-weight: 700; }
.kpi-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 12px; }
.kpi { background: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 10px; text-align: center; }
.kpi .label { color: #8b949e; font-size: 10px; text-transform: uppercase; letter-spacing: 0.5px; }
.kpi .value { font-size: 20px; font-weight: 700; color: #58a6ff; margin-top: 4px; }
.kpi .sublabel { color: #8b949e; font-size: 10px; margin-top: 2px; }
.kpi.gold .value { color: #ffd700; }
.kpi.your .value { color: #58a6ff; }
/* WTA podium (top-3 earners) */
.podium-caption { font-size: 10px; color: #8b949e; margin-bottom: 5px; }
.podium-caption strong { color: #d29922; }
.podium { display: grid; grid-template-columns: 1fr 1.3fr 1fr; gap: 8px; margin-bottom: 12px; align-items: end; }
.podium-card { background: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 9px 12px; text-align: center; position: relative; display: flex; align-items: baseline; justify-content: center; gap: 10px; flex-wrap: wrap; }
.podium-card.p1 { border-color: #ffd700; box-shadow: 0 0 0 1px #ffd70033, 0 4px 16px rgba(255,215,0,0.10); padding: 13px 12px; }
.podium-card.p2 { border-color: #c0c0c0; }
.podium-card.p3 { border-color: #cd7f32; }
.podium-card.you { outline: 2px solid #58a6ff; outline-offset: -2px; }
.podium-medal { font-size: 14px; }
.podium-uid { font-size: 17px; font-weight: 700; color: #c9d1d9; letter-spacing: 0.5px; }
.podium-card.p1 .podium-uid { font-size: 21px; color: #ffd700; }
.podium-card.p2 .podium-uid { color: #c0c0c0; }
.podium-card.p3 .podium-uid { color: #cd7f32; }
.podium-share { font-size: 19px; font-weight: 700; color: #56d364; }
.podium-card.p1 .podium-share { font-size: 24px; }
.podium-meta { color: #8b949e; font-size: 10px; flex-basis: 100%; margin-top: 1px; }
.podium-empty { color: #6e7681; font-style: italic; padding: 20px 0; }
.emission-cell { font-weight: 700; }
.emission-cell.e-70 { color: #ffd700; }
.emission-cell.e-29 { color: #c0c0c0; }
.emission-cell.e-1  { color: #cd7f32; }
.emission-cell.e-0  { color: #484f58; }
.round-row { font-size: 11px; padding: 3px 6px; border-bottom: 1px solid #21262d; display: flex; justify-content: space-between; }
.dim { color: #8b949e; }
.fail-tag { background: #5d1f1f; color: #f85149; padding: 1px 4px; border-radius: 3px; font-size: 9px; margin-right: 2px; }
.last-update { color: #8b949e; font-size: 11px; }
.stale { color: #f85149; }
.responses-panel { margin-top: 12px; }
.responses-toolbar { display: flex; gap: 8px; margin-bottom: 8px; align-items: center; font-size: 11px; }
.responses-toolbar input, .responses-toolbar select { background: #0d1117; color: #c9d1d9; border: 1px solid #30363d; padding: 6px 9px; font-size: 12px; border-radius: 5px; }
.feed-table { font-size: 11px; }
.feed-table th, .feed-table td { padding: 2px 5px; }
.feed-table .uid-col { color: #d2a8ff; font-weight: 600; }
.feed-table tr.you-row td { background: rgba(56,139,253,0.12) !important; }
.feed-table tr.fail-row { background: rgba(248,81,73,0.06); }
.feed-table tr.fail-row .reason-col { color: #f85149; }
.feed-table tr.cache-hit-row { background: rgba(86,211,100,0.05); }
.reason-col { font-size: 10px; color: #8b949e; }
.feed-controls { margin-left: auto; color: #8b949e; }
.tab-bar { display: flex; gap: 4px; margin-bottom: 8px; }
.tab { background: #0d1117; color: #8b949e; padding: 4px 12px; border: 1px solid #30363d; border-radius: 4px 4px 0 0; cursor: pointer; border-bottom: none; font-size: 11px; }
.tab.active { background: #161b22; color: #58a6ff; border-color: #58a6ff; }
@media (max-width: 1100px) { .grid { grid-template-columns: 1fr; } .kpi-row { grid-template-columns: repeat(2, 1fr); } }
</style>
</head>
<body>

<h1>🎯 SN26 Perturb Dashboard</h1>
<div class="subtitle">Live leaderboard from validator logs. Auto-refreshes every <span id="refresh-int">20</span>s.</div>

<div class="toolbar">
  <label>Highlight UID: <input type="number" id="user-uid" value="240" style="width: 96px;"></label>
  <label>Min responses: <input type="number" id="min-resp" value="10" min="1" style="width: 80px;"></label>
  <label>Filter UID: <input type="text" id="filter" placeholder="e.g. 240,1,248" style="width: 190px;"></label>
  <button class="btn btn-primary" id="refresh-btn" onclick="manualRefresh()"><span class="refresh-icon" id="refresh-icon">⟳</span> Refresh now</button>
  <span class="status">
    <span id="run-info" class="dim">run: ?</span>
    &nbsp;|&nbsp;
    <span id="last-update" class="last-update">never</span>
    &nbsp;|&nbsp;
    <span id="cache-age" class="dim">—</span>
  </span>
</div>

<div class="kpi-row">
  <div class="kpi"><div class="label">Top-1 score</div><div class="value" id="kpi-top1">—</div><div class="sublabel" id="kpi-top1-uid">uid?</div></div>
  <div class="kpi"><div class="label">Top-3 boundary</div><div class="value" id="kpi-top3">—</div><div class="sublabel" id="kpi-top3-uid">uid?</div></div>
  <div class="kpi your"><div class="label">Your rank</div><div class="value" id="kpi-rank">—</div><div class="sublabel" id="kpi-rank-detail">uid?</div></div>
  <div class="kpi"><div class="label">Total miners</div><div class="value" id="kpi-total">—</div><div class="sublabel" id="kpi-rounds">rounds</div></div>
</div>

<!-- WTA podium: who will earn at the next set_weights (every ~72 min on sn26) -->
<div class="podium-caption">
  Predicted next-tempo emission &mdash; live rolling-50 forecast, <strong>not yet on-chain</strong>.
  Validator commits weights every ~72&nbsp;min; taostats may lag this view by up to one tempo.
</div>
<div class="podium" id="podium">
  <div class="podium-card p2"><div class="podium-medal">🥈</div><div class="podium-uid" id="podium-2-uid">—</div><div class="podium-share" id="podium-2-share">29%</div><div class="podium-meta" id="podium-2-meta">avg=—</div></div>
  <div class="podium-card p1"><div class="podium-medal">🥇</div><div class="podium-uid" id="podium-1-uid">—</div><div class="podium-share" id="podium-1-share">70%</div><div class="podium-meta" id="podium-1-meta">avg=—</div></div>
  <div class="podium-card p3"><div class="podium-medal">🥉</div><div class="podium-uid" id="podium-3-uid">—</div><div class="podium-share" id="podium-3-share">1%</div><div class="podium-meta" id="podium-3-meta">avg=—</div></div>
</div>

<div class="grid">

  <!-- LEFT: leaderboard -->
  <div class="panel" style="overflow:auto; max-height: 75vh;">
    <h2>Leaderboard (rolling window of last <span id="window-n">50</span>)</h2>
    <table id="leaderboard">
      <thead>
        <tr>
          <th class="left">#</th>
          <th class="left">uid</th>
          <th data-sort="emission_pct" title="Predicted next-tempo WTA share (70/29/1/0%)">emit %</th>
          <th data-sort="rolling_avg" data-dir="desc">rolling_avg</th>
          <th data-sort="success_rate">succ%</th>
          <th data-sort="n_window">n</th>
          <th data-sort="mean_score_succ">succ_mean</th>
          <th data-sort="mean_rmse">rmse</th>
          <th data-sort="mean_rt">rt_ms</th>
          <th data-sort="last_score">last_sc</th>
          <th class="left" title="Score trend over the last 12 responses">trend</th>
          <th class="left" data-sort="last_ts">last updated</th>
        </tr>
      </thead>
      <tbody></tbody>
    </table>
    <div class="dim" style="margin-top:6px;font-size:10px;">Click a UID to filter the All Responses panel below to just that miner.</div>
  </div>

  <!-- RIGHT: recent rounds + challenges -->
  <div>
    <div class="panel" style="margin-bottom: 12px;">
      <h2>Last 15 Rounds (validator's per-round summary)</h2>
      <div id="rounds"></div>
    </div>
    <div class="panel">
      <h2>Last 10 Challenges</h2>
      <div id="challenges"></div>
    </div>
  </div>

</div>

<!-- FULL-WIDTH: All Responses feed -->
<div class="panel responses-panel">
  <h2>All Responses Feed
    <span class="dim" style="font-size:11px;font-weight:normal;">(every miner, every challenge — newest first)</span>
  </h2>
  <div class="responses-toolbar">
    <label>Filter UID(s): <input type="text" id="feed-uid-filter" placeholder="e.g. 240,1,248" style="width:120px;"></label>
    <label>Reason:
      <select id="feed-reason-filter">
        <option value="">all</option>
        <option value="success">success only</option>
        <option value="!success">failures only</option>
        <option value="label_match_with_original">label_match_with_original</option>
        <option value="response_missing_or_status_error">timeouts (status 408/503)</option>
        <option value="below_min_ssim">below_min_ssim</option>
        <option value="above_max_delta">above_max_delta</option>
        <option value="below_min_delta">below_min_delta</option>
      </select>
    </label>
    <label>Min score: <input type="number" id="feed-min-score" step="0.01" min="0" max="1" placeholder="0.00" style="width:60px;"></label>
    <label>Max score: <input type="number" id="feed-max-score" step="0.01" min="0" max="1" placeholder="1.00" style="width:60px;"></label>
    <label>Show:
      <select id="feed-limit">
        <option value="50">50 rows</option>
        <option value="100" selected>100 rows</option>
        <option value="250">250 rows</option>
        <option value="500">500 rows (max)</option>
      </select>
    </label>
    <button class="btn" onclick="document.getElementById('feed-uid-filter').value=''; document.getElementById('feed-reason-filter').value=''; document.getElementById('feed-min-score').value=''; document.getElementById('feed-max-score').value=''; fetchData();">clear filters</button>
    <span class="feed-controls">
      <span id="feed-count">0 rows</span>
    </span>
  </div>
  <div style="overflow:auto; max-height:55vh;">
  <table class="feed-table" id="feed">
    <thead>
      <tr>
        <th class="left">ts</th>
        <th class="left">uid</th>
        <th>status</th>
        <th>score</th>
        <th>rt_ms</th>
        <th>norm</th>
        <th>rmse</th>
        <th>ssim</th>
        <th>psnr</th>
        <th>ε</th>
        <th>proc</th>
        <th class="left">reason</th>
      </tr>
    </thead>
    <tbody></tbody>
  </table>
  </div>
</div>

<script>
let sortField = 'rolling_avg';
let sortDir = 'desc';
let userUid = 240;
let minResp = 10;
let filter = '';
let refreshTimer = null;

function fmt(v, d = 4) {
  if (v === null || v === undefined) return '—';
  if (typeof v !== 'number') return v;
  return v.toFixed(d);
}

function scoreClass(s) {
  if (s >= 0.94) return 'score-good';
  if (s >= 0.90) return 'score-ok';
  return 'score-bad';
}

function tsShort(ts) {
  if (!ts) return '—';
  return ts.slice(11, 19);  // HH:MM:SS
}

// Heat-map a value: lower rmse = better = green, higher = red.
function rmseColor(v, lo, hi) {
  if (v == null || !(hi > lo)) return '';
  const t = Math.max(0, Math.min(1, (v - lo) / (hi - lo)));
  const hue = 130 * (1 - t);  // 130=green → 0=red
  return `background: hsla(${hue.toFixed(0)}, 70%, 42%, 0.30);`;
}

// Tiny inline-SVG sparkline of recent scores + a trend arrow vs the series start.
function sparkline(scores) {
  if (!scores || scores.length < 2) return '<span class="dim">—</span>';
  const w = 66, h = 16, pad = 2, n = scores.length;
  const lo = Math.min(...scores), hi = Math.max(...scores), span = (hi - lo) || 1;
  const pts = scores.map((s, i) => {
    const x = pad + i * (w - 2 * pad) / (n - 1);
    const y = pad + (1 - (s - lo) / span) * (h - 2 * pad);
    return x.toFixed(1) + ',' + y.toFixed(1);
  }).join(' ');
  const first = scores[0], last = scores[n - 1];
  const up = last > first + 0.0005, down = last < first - 0.0005;
  const arrow = up ? '▲' : down ? '▼' : '▬';
  const aCol = up ? '#56d364' : down ? '#f85149' : '#8b949e';
  const lineCol = scores.some(s => s < 0.5) ? '#f85149' : '#58a6ff';
  return `<svg width="${w}" height="${h}" class="spark">`
    + `<polyline points="${pts}" fill="none" stroke="${lineCol}" stroke-width="1.3"`
    + ` stroke-linejoin="round" stroke-linecap="round"/></svg>`
    + `<span class="spark-arrow" style="color:${aCol}">${arrow}</span>`;
}

function leaderRowCells(r, globalRank, rmseLo, rmseHi) {
  const youBadge = r.uid === userUid ? '<span class="you-badge">YOU</span>' : '';
  const emit = r.emission_pct || 0;
  const emitBucket = emit >= 70 ? 'e-70' : emit >= 29 ? 'e-29' : emit >= 1 ? 'e-1' : 'e-0';
  const emitTxt = emit > 0 ? emit.toFixed(0) + '%' : '—';
  return `
    <td class="left">#${globalRank}</td>
    <td class="left uid-cell">${r.uid}${youBadge}</td>
    <td class="emission-cell ${emitBucket}">${emitTxt}</td>
    <td class="${scoreClass(r.rolling_avg)}">${fmt(r.rolling_avg)}</td>
    <td>${r.success_rate.toFixed(0)}%</td>
    <td>${r.n_window}</td>
    <td class="${scoreClass(r.mean_score_succ)}">${fmt(r.mean_score_succ)}</td>
    <td style="${rmseColor(r.mean_rmse, rmseLo, rmseHi)}">${fmt(r.mean_rmse, 6)}</td>
    <td>${r.mean_rt.toFixed(0)}</td>
    <td class="${scoreClass(r.last_score)}">${fmt(r.last_score)}</td>
    <td class="left spark-cell">${sparkline(r.recent_scores)}</td>
    <td class="left dim">${tsShort(r.last_ts)}</td>
  `;
}

async function fetchData() {
  try {
    const r = await fetch('/api/data');
    if (!r.ok) {
      document.getElementById('last-update').textContent = 'API error: ' + r.status;
      document.getElementById('last-update').className = 'stale';
      return;
    }
    const d = await r.json();
    render(d);
  } catch (e) {
    document.getElementById('last-update').textContent = 'fetch failed: ' + e.message;
    document.getElementById('last-update').className = 'stale';
  }
}

function render(d) {
  if (d.error) {
    document.getElementById('last-update').textContent = 'Error: ' + d.error;
    return;
  }
  // KPIs
  const lb = d.leaderboard || [];
  // Apply filter+min_responses for display
  const userFilter = filter.split(',').map(s => s.trim()).filter(Boolean).map(Number);
  let display = lb.filter(r => r.n_total >= minResp);
  if (userFilter.length) display = display.filter(r => userFilter.includes(r.uid));

  if (lb.length >= 1) {
    document.getElementById('kpi-top1').textContent = fmt(lb[0].rolling_avg);
    document.getElementById('kpi-top1-uid').textContent = 'uid=' + lb[0].uid;
  }
  if (lb.length >= 3) {
    document.getElementById('kpi-top3').textContent = fmt(lb[2].rolling_avg);
    document.getElementById('kpi-top3-uid').textContent = 'uid=' + lb[2].uid + ' (boundary)';
  }
  const youRow = lb.find(r => r.uid === userUid);
  if (youRow) {
    const yourRank = lb.indexOf(youRow) + 1;
    document.getElementById('kpi-rank').textContent = '#' + yourRank;
    const emit = youRow.emission_pct || 0;
    const earning = emit > 0 ? '🏆 earning ' + emit.toFixed(0) + '%' : '0% — need top-3';
    const gap = lb.length >= 3 ? (lb[2].rolling_avg - youRow.rolling_avg) : 0;
    const gapStr = emit > 0 ? '' : ' • +' + fmt(gap, 4) + ' to top-3';
    document.getElementById('kpi-rank-detail').textContent = 'uid=' + userUid + ' • ' + earning + gapStr;
  } else {
    document.getElementById('kpi-rank').textContent = '—';
    document.getElementById('kpi-rank-detail').textContent = 'uid=' + userUid + ' not in log';
  }
  document.getElementById('kpi-total').textContent = lb.length;
  document.getElementById('kpi-rounds').textContent = (d.stats?.n_rounds || 0) + ' rounds in log';
  document.getElementById('window-n').textContent = d.stats?.window_size || '50';

  // WTA podium — predicted next-tempo emission winners (matches validator logic).
  // Validator only awards emission to UIDs with n_window >= 50 AND rolling_avg > 0.
  const podiumPool = lb.filter(r => r.n_window >= 50 && r.rolling_avg > 0);
  const shares = [70, 29, 1];
  ['1', '2', '3'].forEach((pos, i) => {
    const card = document.querySelector('.podium-card.p' + pos);
    const winner = podiumPool[i];
    card.classList.remove('you');
    if (winner) {
      document.getElementById('podium-' + pos + '-uid').textContent = 'uid=' + winner.uid;
      document.getElementById('podium-' + pos + '-share').textContent = shares[i] + '%';
      document.getElementById('podium-' + pos + '-meta').textContent =
        'avg=' + fmt(winner.rolling_avg) + ' • succ ' + winner.success_rate.toFixed(0) + '% • n=' + winner.n_window;
      if (winner.uid === userUid) card.classList.add('you');
    } else {
      document.getElementById('podium-' + pos + '-uid').textContent = '—';
      document.getElementById('podium-' + pos + '-share').textContent = shares[i] + '%';
      document.getElementById('podium-' + pos + '-meta').textContent = 'no eligible miner';
    }
  });

  // Sort leaderboard
  display.sort((a, b) => {
    const av = a[sortField];
    const bv = b[sortField];
    if (av === bv) return 0;
    return (av < bv ? -1 : 1) * (sortDir === 'asc' ? 1 : -1);
  });

  // rmse heat-scale bounds, computed across the rows actually shown
  const rmseVals = display.map(r => r.mean_rmse).filter(v => v > 0);
  const rmseLo = rmseVals.length ? Math.min(...rmseVals) : 0;
  const rmseHi = rmseVals.length ? Math.max(...rmseVals) : 1;

  const jumpToFeed = (uid) => {
    document.getElementById('feed-uid-filter').value = uid;
    fetchData();
    document.querySelector('.responses-panel').scrollIntoView({behavior: 'smooth'});
  };

  // Render table
  const tbody = document.querySelector('#leaderboard tbody');
  tbody.innerHTML = '';
  display.forEach((r) => {
    const tr = document.createElement('tr');
    const globalRank = lb.indexOf(r) + 1;  // rank in full leaderboard, not filtered
    if (globalRank === 1) tr.classList.add('rank-1');
    else if (globalRank === 2) tr.classList.add('rank-2');
    else if (globalRank === 3) tr.classList.add('rank-3');
    if (r.uid === userUid) tr.classList.add('you');
    tr.style.cursor = 'pointer';
    tr.title = 'Click to filter the feed below by this UID';
    tr.addEventListener('click', () => jumpToFeed(r.uid));
    tr.innerHTML = leaderRowCells(r, globalRank, rmseLo, rmseHi);
    tbody.appendChild(tr);
  });

  // Update sort indicators
  document.querySelectorAll('#leaderboard th').forEach(th => {
    th.classList.remove('sorted-asc', 'sorted-desc');
    if (th.dataset.sort === sortField) {
      th.classList.add(sortDir === 'asc' ? 'sorted-asc' : 'sorted-desc');
    }
  });

  // All Responses Feed
  const feedTbody = document.querySelector('#feed tbody');
  feedTbody.innerHTML = '';
  const feedUidFilter = document.getElementById('feed-uid-filter').value.split(',').map(s=>s.trim()).filter(Boolean).map(Number);
  const feedReasonFilter = document.getElementById('feed-reason-filter').value;
  const feedMinScore = parseFloat(document.getElementById('feed-min-score').value) || 0;
  const feedMaxScoreRaw = document.getElementById('feed-max-score').value;
  const feedMaxScore = feedMaxScoreRaw === '' ? 1.0 : parseFloat(feedMaxScoreRaw);
  const feedLimit = parseInt(document.getElementById('feed-limit').value, 10) || 100;
  let allResp = (d.all_responses || []).slice().reverse();  // newest first
  if (feedUidFilter.length) allResp = allResp.filter(r => feedUidFilter.includes(r.uid));
  if (feedReasonFilter === 'success') allResp = allResp.filter(r => r.reason === 'success');
  else if (feedReasonFilter === '!success') allResp = allResp.filter(r => r.reason !== 'success');
  else if (feedReasonFilter) allResp = allResp.filter(r => r.reason === feedReasonFilter);
  allResp = allResp.filter(r => r.score >= feedMinScore && r.score <= feedMaxScore);
  const feedDisplay = allResp.slice(0, feedLimit);
  document.getElementById('feed-count').textContent = `${feedDisplay.length} of ${allResp.length} matching (cap ${feedLimit})`;
  feedDisplay.forEach(r => {
    const tr = document.createElement('tr');
    if (r.uid === userUid) tr.classList.add('you-row');
    if (r.reason !== 'success') tr.classList.add('fail-row');
    tr.innerHTML = `
      <td class="left dim">${r.ts}</td>
      <td class="left uid-col">${r.uid}</td>
      <td>${r.status}</td>
      <td class="${scoreClass(r.score)}">${fmt(r.score, 4)}</td>
      <td>${r.rt}</td>
      <td>${fmt(r.norm, 6)}</td>
      <td>${fmt(r.rmse, 6)}</td>
      <td>${fmt(r.ssim, 4)}</td>
      <td>${fmt(r.psnr, 2)}</td>
      <td>${fmt(r.eps, 3)}</td>
      <td>${r.processed}</td>
      <td class="left reason-col">${r.reason}</td>
    `;
    feedTbody.appendChild(tr);
  });

  // Rounds
  const roundsEl = document.getElementById('rounds');
  roundsEl.innerHTML = '';
  (d.rounds || []).slice(-15).reverse().forEach(r => {
    const div = document.createElement('div');
    div.className = 'round-row';
    div.innerHTML = `
      <span>${tsShort(r.ts)} <span class="dim">blk ${r.block}</span></span>
      <span>avg=<b class="${scoreClass(r.avg_score)}">${fmt(r.avg_score, 4)}</b>
        max=${fmt(r.max_score, 3)} sel=${r.selected} <span class="dim">succ=${r.n_succ}/${r.n_total}</span></span>
    `;
    roundsEl.appendChild(div);
  });

  // Challenges
  const challEl = document.getElementById('challenges');
  challEl.innerHTML = '';
  (d.challenges || []).slice(-10).reverse().forEach(c => {
    const div = document.createElement('div');
    div.className = 'round-row';
    div.innerHTML = `
      <span>${tsShort(c.ts)} <span class="dim">${c.prompt}</span></span>
      <span>${c.true_label} <span class="dim">ε=${parseFloat(c.eps).toFixed(3)}</span></span>
    `;
    challEl.appendChild(div);
  });

  // Status
  const age = d.age_s !== undefined ? d.age_s.toFixed(0) + 's old' : '?';
  document.getElementById('last-update').textContent = 'log: ' + (d.stats?.last_ts || '?');
  document.getElementById('last-update').className = 'last-update';
  document.getElementById('cache-age').textContent = 'cache: ' + age;
  document.getElementById('refresh-int').textContent = d.frontend_refresh_s || 20;
  if (d.wandb_status) {
    const ws = d.wandb_status;
    const runInfo = ws.run
      ? (ws.ok ? `wandb: ${ws.run} · ${ws.n_lines || 0} lines` : `wandb: ${ws.run} · ${ws.error || 'error'}`)
      : `wandb: ${ws.error || 'no run'}`;
    document.getElementById('run-info').textContent = runInfo;
  } else if (d.stats?.log_path) {
    document.getElementById('run-info').textContent = 'local: ' + d.stats.log_path;
  }
}

function manualRefresh() {
  const btn = document.getElementById('refresh-btn');
  const icon = document.getElementById('refresh-icon');
  icon.classList.add('spinning');
  btn.disabled = true;
  const started = Date.now();
  fetch('/api/refresh', {method: 'POST'})
    .then(() => fetchData())
    .catch(() => {})
    .finally(() => {
      // keep the spin visible at least 500ms so a fast refresh still reads as action
      const wait = Math.max(0, 500 - (Date.now() - started));
      setTimeout(() => { icon.classList.remove('spinning'); btn.disabled = false; }, wait);
    });
}

document.querySelectorAll('#leaderboard th[data-sort]').forEach(th => {
  th.addEventListener('click', () => {
    const f = th.dataset.sort;
    if (sortField === f) {
      sortDir = sortDir === 'asc' ? 'desc' : 'asc';
    } else {
      sortField = f;
      sortDir = 'desc';
    }
    fetchData();
  });
});

document.getElementById('user-uid').addEventListener('change', e => { userUid = parseInt(e.target.value) || 0; fetchData(); });
document.getElementById('min-resp').addEventListener('change', e => { minResp = parseInt(e.target.value) || 1; fetchData(); });
document.getElementById('filter').addEventListener('input', e => { filter = e.target.value; fetchData(); });
// Feed filter listeners
['feed-uid-filter', 'feed-reason-filter', 'feed-min-score', 'feed-max-score', 'feed-limit'].forEach(id => {
  document.getElementById(id).addEventListener('input', () => fetchData());
  document.getElementById(id).addEventListener('change', () => fetchData());
});

// Init
fetchData();
setInterval(fetchData, 5000);  // poll API every 5s
</script>

</body>
</html>
"""


# ============================================================================
# CLI / MAIN
# ============================================================================

def main():
    global _wandb_fetcher
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", default="", help="Local validator log file (overrides wandb). Default: '' (use wandb)")
    parser.add_argument("--user-uid", type=int, default=240, help="Your UID to highlight (default: 240)")
    parser.add_argument("--window", type=int, default=50, help="Rolling window size (default: 50)")
    parser.add_argument("--min-responses", type=int, default=10, help="Min responses to include UID in leaderboard")
    parser.add_argument("--wandb-entity", default="perturb-ai", help="Wandb entity (default: perturb-ai)")
    parser.add_argument("--wandb-project", default="perturb-validator", help="Wandb project (default: perturb-validator)")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default 0.0.0.0)")
    parser.add_argument("--refresh", type=int, default=30, help="Backend refresh interval seconds (default 30)")
    args = parser.parse_args()

    CONFIG["log_path"] = args.log
    CONFIG["user_uid"] = args.user_uid
    CONFIG["window_size"] = args.window
    CONFIG["min_processed"] = args.min_responses
    CONFIG["wandb_entity"] = args.wandb_entity
    CONFIG["wandb_project"] = args.wandb_project
    CONFIG["refresh_interval_s"] = args.refresh
    CONFIG["port"] = args.port
    CONFIG["host"] = args.host

    if args.log:
        print(f"[dashboard] mode: LOCAL FILE  log_path={args.log}")
    else:
        print(f"[dashboard] mode: WANDB LIVE  entity={args.wandb_entity}  project={args.wandb_project}")
        print(f"[dashboard] auto-discovers most-recently-active validator run")
        _wandb_fetcher = WandbFetcher(entity=args.wandb_entity, project=args.wandb_project)
    print(f"[dashboard] user_uid={CONFIG['user_uid']}  window={CONFIG['window_size']}  refresh={CONFIG['refresh_interval_s']}s")

    # Warm cache (may take a few seconds for initial wandb fetch)
    print("[dashboard] warming cache (initial wandb pull can take 5-10s)...")
    refresh_cache()
    t = threading.Thread(target=background_refresher, daemon=True)
    t.start()

    print(f"[dashboard] serving http://{CONFIG['host']}:{CONFIG['port']}")
    app.run(host=CONFIG["host"], port=CONFIG["port"], debug=False, threaded=True)


if __name__ == "__main__":
    main()
