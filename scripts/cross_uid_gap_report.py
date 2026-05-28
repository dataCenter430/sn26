#!/usr/bin/env python3
"""
Cross-UID gap report for sn26 perturb miner.

Joins:
  - The validator's public wandb log (per-round per-UID scores) — cached by
    the dashboard at /tmp/sn26_dashboard/wandb_*.log
  - Your miner's eval_dump (per-challenge images + your own response) at
    logs/eval_dump/eval_*.json

For each round both sources cover, reports:
  - which UID won the round and your gap to them
  - per-class average gaps (what to focus on)
  - which competitor UIDs beat you most often (your real rivals)
  - drill-down by task_id with image export

Usage:
  scripts/cross_uid_gap_report.py                       # summary (default)
  scripts/cross_uid_gap_report.py --gaps 30             # top-30 biggest gaps (fix list)
  scripts/cross_uid_gap_report.py --rivals 10           # who beats you most
  scripts/cross_uid_gap_report.py --by-class            # per-class gap rollup
  scripts/cross_uid_gap_report.py --case 8245858 \\
        --export-images /tmp/case_8245858               # all UIDs on one image
  scripts/cross_uid_gap_report.py --uid 1               # one competitor's profile

Options:
  --my-uid     your miner's UID (default 240)
  --wandb-cache  dir of wandb cache logs (default /tmp/sn26_dashboard)
  --dump-dir   eval_dump dir (default logs/eval_dump)
"""

from __future__ import annotations

import argparse
import base64
import glob
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

CHALLENGE_RE = re.compile(
    r"challenge_summary epsilon=(\S+) fallback_used=\S+ llm_verified=\S+ "
    r"prompt=(\S+) task_id=(\S+) true_label=(.+)$"
)
UID_RE = re.compile(
    r"^uid=(\d+) status=(\d+) score=(\S+) response_time_ms=(\d+) processed=\d+ "
    r"reason=(\S+) norm=(\S+) rmse=(\S+) epsilon=(\S+) ssim=(\S+) psnr_db=(\S+)"
)


@dataclass
class MinerResult:
    uid: int
    score: float
    status: int
    ms: int
    reason: str
    rmse: float
    ssim: float
    epsilon: float


@dataclass
class Round:
    task_id: str
    block: str
    prompt: str
    label: str
    eps: float
    uids: dict[int, MinerResult] = field(default_factory=dict)

    def winner(self) -> MinerResult | None:
        items = [m for m in self.uids.values() if m.score > 0]
        return max(items, key=lambda m: m.score) if items else None

    def rank_of(self, uid: int) -> int | None:
        items = sorted(self.uids.values(), key=lambda m: -m.score)
        for i, m in enumerate(items, start=1):
            if m.uid == uid:
                return i
        return None


def parse_wandb_cache(cache_dir: str) -> dict[str, Round]:
    rounds: dict[str, Round] = {}
    current_task: str | None = None
    for path in sorted(glob.glob(os.path.join(cache_dir, "wandb_*.log"))):
        try:
            for line in open(path, errors="ignore"):
                m = CHALLENGE_RE.search(line)
                if m:
                    eps, prompt, task_id, label = m.group(1), m.group(2), m.group(3), m.group(4).strip()
                    rounds.setdefault(task_id, Round(
                        task_id=task_id, block=task_id.split("-")[0],
                        prompt=prompt, label=label, eps=float(eps),
                    ))
                    current_task = task_id
                    continue
                m = UID_RE.match(line.strip())
                if m and current_task:
                    rounds[current_task].uids[int(m.group(1))] = MinerResult(
                        uid=int(m.group(1)), status=int(m.group(2)),
                        score=float(m.group(3)), ms=int(m.group(4)),
                        reason=m.group(5), rmse=float(m.group(7)),
                        epsilon=float(m.group(8)), ssim=float(m.group(9)),
                    )
        except Exception as exc:  # noqa: BLE001
            print(f"  warning: failed to parse {path}: {exc}", file=sys.stderr)
    return {k: v for k, v in rounds.items() if v.uids}


def load_local_dump(dump_dir: str) -> dict[str, dict[str, Any]]:
    local: dict[str, dict[str, Any]] = {}
    for f in glob.glob(os.path.join(dump_dir, "eval_*.json")):
        try:
            r = json.load(open(f))
            local[r["challenge"]["task_id"]] = {
                "file": f,
                "clean_b64": r["challenge"].get("clean_image_b64"),
                "perturbed_b64": r["response"].get("perturbed_image_b64"),
                "est_score": r["response"].get("est_score"),
                "K": r["response"].get("K"),
            }
        except Exception:
            continue
    return local


def _short(s: str, n: int) -> str:
    s = (s or "").replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def _fmt(x, p=4):
    return "    -   " if x is None else f"{x:.{p}f}"


def cmd_summary(rounds: dict[str, Round], local: dict[str, dict[str, Any]], my_uid: int) -> None:
    """Default summary: uid=240 vs uid=1 (champion) head-to-head only.
    For broader leaderboard, use --rivals N explicitly."""
    BENCH_UID = 1  # the champion on sn26
    co = [r for r in rounds.values()
          if my_uid in r.uids and BENCH_UID in r.uids
          and r.uids[my_uid].status == 200 and r.uids[BENCH_UID].status == 200]
    if not co:
        sys.exit(f"No co-queried successful rounds between uid={my_uid} and uid={BENCH_UID}.")

    me_scores = [r.uids[my_uid].score for r in co]
    u1_scores = [r.uids[BENCH_UID].score for r in co]
    gaps = [r.uids[BENCH_UID].score - r.uids[my_uid].score for r in co]
    me_rmse = [r.uids[my_uid].rmse for r in co]
    u1_rmse = [r.uids[BENCH_UID].rmse for r in co]
    rmse_rat = [r.uids[my_uid].rmse / max(r.uids[BENCH_UID].rmse, 1e-9)
                for r in co if r.uids[BENCH_UID].rmse > 0]
    me_ms = [r.uids[my_uid].ms for r in co]
    u1_ms = [r.uids[BENCH_UID].ms for r in co]

    def pct(xs, p):
        xs = sorted(xs); return xs[max(0, int(len(xs) * p / 100) - 1)]

    ties = sum(1 for g in gaps if abs(g) < 0.001)
    wins = sum(1 for g in gaps if g < -0.001)
    near = sum(1 for g in gaps if -0.001 <= g <= 0.005)

    print(f"=== uid={my_uid} vs uid={BENCH_UID} (champion) head-to-head ===")
    print(f"  co-queried successful rounds : {len(co)}")
    print()
    print(f"  score   uid={my_uid:<3}: avg={statistics.fmean(me_scores):.5f}  "
          f"median={statistics.median(me_scores):.5f}  p95={pct(me_scores, 95):.5f}")
    print(f"          uid={BENCH_UID:<3}: avg={statistics.fmean(u1_scores):.5f}  "
          f"median={statistics.median(u1_scores):.5f}  p95={pct(u1_scores, 95):.5f}")
    print(f"  GAP (u{BENCH_UID} - u{my_uid}): avg={statistics.fmean(gaps):.5f}  "
          f"median={statistics.median(gaps):.5f}  p05={pct(gaps, 5):.5f}  p95={pct(gaps, 95):.5f}")
    print()
    print(f"  RMSE  uid={my_uid:<3}: median={statistics.median(me_rmse):.5f}  "
          f"(K proxy — smaller = better score)")
    print(f"        uid={BENCH_UID:<3}: median={statistics.median(u1_rmse):.5f}")
    print(f"  RMSE ratio (yours / champion's): "
          f"median={statistics.median(rmse_rat):.2f}×   p95={pct(rmse_rat, 95):.2f}×")
    print()
    print(f"  response_ms  uid={my_uid:<3}: median={statistics.median(me_ms):.0f}  "
          f"(live attack)")
    print(f"               uid={BENCH_UID:<3}: median={statistics.median(u1_ms):.0f}  "
          f"(cache-hit fingerprint)")
    print()
    print(f"  effectively tied (|gap| < 0.001)         : {ties:>4}")
    print(f"  near-parity (within 0.005 of uid={BENCH_UID})       : {near:>4}")
    print(f"  rounds where uid={my_uid} beat uid={BENCH_UID}        : {wins:>4}")
    print()
    print("Drill-down:")
    print("  --gaps 20         → biggest losses to uid=1 (your fix list)")
    print("  --by-class        → per-class gap to uid=1")
    print("  --case <task_id>  → one image, all UIDs")
    print("  --rivals N        → broader rival leaderboard (opt-in; default is uid=1-only)")


def cmd_gaps(rounds: dict[str, Round], local: dict[str, dict[str, Any]],
             my_uid: int, limit: int) -> None:
    rows = []
    for r in rounds.values():
        me = r.uids.get(my_uid)
        win = r.winner()
        if me is None or win is None or win.uid == my_uid:
            continue
        gap = win.score - me.score
        rows.append((gap, r, me, win))
    rows.sort(reverse=True)
    print(f"Top {min(limit, len(rows))} of {len(rows)} losing rounds (biggest gap first)\n")
    header = (f"{'gap':>7} {'my_score':>9} {'rank':>5} {'win_uid':>7} {'win_score':>9} "
              f"{'eps':>6} {'reason':<22} {'label':<22} task_id")
    print(header)
    print("-" * len(header))
    for gap, r, me, win in rows[:limit]:
        rk = r.rank_of(my_uid)
        has_img = "★" if r.task_id in local else " "
        print(f"{gap:>7.4f} {me.score:>9.4f} {str(rk):>5} {win.uid:>7} {win.score:>9.4f} "
              f"{r.eps:>6.3f} {_short(me.reason, 22):<22} {_short(r.label, 22):<22} "
              f"{r.task_id[:24]} {has_img}")
    print("\n★ = has local image in eval_dump — use --case <task_id> --export-images DIR to inspect.")


def cmd_rivals(rounds: dict[str, Round], my_uid: int, limit: int) -> None:
    # For each rival uid, when both queried, how often did they beat me + avg gap.
    rival: dict[int, dict[str, Any]] = defaultdict(lambda: {"co": 0, "wins": 0, "gap_sum": 0.0})
    for r in rounds.values():
        me = r.uids.get(my_uid)
        if me is None:
            continue
        for uid, m in r.uids.items():
            if uid == my_uid:
                continue
            rival[uid]["co"] += 1
            if m.score > me.score:
                rival[uid]["wins"] += 1
                rival[uid]["gap_sum"] += m.score - me.score
    rows = [(uid, d["co"], d["wins"], d["gap_sum"]) for uid, d in rival.items() if d["co"] >= 5]
    rows.sort(key=lambda r: -r[2])
    print(f"Rivals (queried alongside you ≥5 times), ranked by rounds-they-beat-you\n")
    header = f"{'uid':>5} {'co_rounds':>10} {'beat_me':>8} {'beat%':>7} {'avg_gap_when_winning':>22}"
    print(header)
    print("-" * len(header))
    for uid, co, wins, gs in rows[:limit]:
        avg = gs / wins if wins else 0.0
        print(f"{uid:>5} {co:>10} {wins:>8} {100*wins/co:>6.1f}% {avg:>22.4f}")


def cmd_by_class(rounds: dict[str, Round], my_uid: int) -> None:
    by_lbl: dict[str, list[tuple[float, float]]] = defaultdict(list)  # label -> [(my, gap)]
    for r in rounds.values():
        me = r.uids.get(my_uid)
        win = r.winner()
        if me is None or win is None:
            continue
        by_lbl[r.label].append((me.score, max(0.0, win.score - me.score)))
    rows = []
    for lbl, items in by_lbl.items():
        if len(items) < 2:
            continue
        my_avg = statistics.fmean(s for s, _ in items)
        gap_avg = statistics.fmean(g for _, g in items)
        rows.append((lbl, len(items), my_avg, gap_avg))
    rows.sort(key=lambda x: -x[3])
    print(f"Per-class gap rollup (labels with ≥2 rounds), worst gap first\n")
    header = f"{'label':<30} {'n':>4} {'my_avg':>9} {'avg_gap':>9}"
    print(header)
    print("-" * len(header))
    for lbl, n, my_avg, gap_avg in rows[:30]:
        print(f"{lbl:<30} {n:>4} {my_avg:>9.4f} {gap_avg:>9.4f}")


def cmd_uid(rounds: dict[str, Round], my_uid: int, rival_uid: int) -> None:
    co = beat = beaten = 0
    gaps: list[float] = []
    for r in rounds.values():
        me = r.uids.get(my_uid)
        rv = r.uids.get(rival_uid)
        if me is None or rv is None:
            continue
        co += 1
        if rv.score > me.score:
            beat += 1
            gaps.append(rv.score - me.score)
        elif me.score > rv.score:
            beaten += 1
    if co == 0:
        sys.exit(f"uid={rival_uid} never queried alongside uid={my_uid}.")
    print(f"=== uid={rival_uid} profile vs uid={my_uid} ===")
    print(f"  co-queried rounds : {co}")
    print(f"  they beat you     : {beat}  ({100*beat/co:.1f}%)")
    print(f"  you beat them     : {beaten}  ({100*beaten/co:.1f}%)")
    if gaps:
        print(f"  avg gap when they win : {statistics.fmean(gaps):.4f}  "
              f"max {max(gaps):.4f}  min {min(gaps):.4f}")


def cmd_case(rounds: dict[str, Round], local: dict[str, dict[str, Any]],
             my_uid: int, key: str, export_dir: str | None) -> None:
    matches = [r for r in rounds.values() if r.task_id.startswith(key)]
    if not matches:
        sys.exit(f"No round with task_id starting '{key}'.")
    for r in matches:
        win = r.winner()
        print(f"\n=== task_id={r.task_id} block={r.block} ===")
        print(f"  label : {r.label}    prompt : {r.prompt}    eps : {r.eps}")
        if win:
            me = r.uids.get(my_uid)
            print(f"  winner: uid={win.uid} score={win.score:.4f}    "
                  f"you(uid={my_uid}): {('score=%.4f rank=%s' % (me.score, r.rank_of(my_uid))) if me else 'NOT QUERIED'}    "
                  f"gap: {(win.score - me.score) if me else 'n/a'}")
        ranked = sorted(r.uids.values(), key=lambda m: -m.score)
        print(f"\n  {'rank':>4} {'uid':>5} {'score':>9} {'rmse':>8} {'ssim':>8} {'ms':>6}  reason")
        for i, m in enumerate(ranked, start=1):
            mark = "  ← YOU" if m.uid == my_uid else ""
            print(f"  {i:>4} {m.uid:>5} {m.score:>9.4f} {m.rmse:>8.5f} {m.ssim:>8.4f} {m.ms:>6}  {m.reason}{mark}")
        if export_dir:
            entry = local.get(r.task_id)
            if not entry:
                print("  (no local image for this task_id — wandb-only round)")
                continue
            os.makedirs(export_dir, exist_ok=True)
            for b64, fn in [(entry["clean_b64"], "clean"), (entry["perturbed_b64"], f"uid{my_uid}_perturbed")]:
                if not b64:
                    continue
                raw = base64.b64decode(b64)
                ext = "png" if raw[:8] == b"\x89PNG\r\n\x1a\n" else ("jpg" if raw[:3] == b"\xff\xd8\xff" else "bin")
                p = os.path.join(export_dir, f"{r.task_id}_{fn}.{ext}")
                with open(p, "wb") as fh:
                    fh.write(raw)
                print(f"  exported {p}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Cross-UID gap report for sn26 perturb miner.")
    ap.add_argument("--my-uid", type=int, default=240)
    ap.add_argument("--wandb-cache", default="/tmp/sn26_dashboard")
    ap.add_argument("--dump-dir", default="/root/workspaces/pug-workspace/sn26/logs/eval_dump")
    ap.add_argument("--gaps", type=int, metavar="N", help="show top-N biggest gaps")
    ap.add_argument("--rivals", type=int, metavar="N", help="show top-N rival UIDs")
    ap.add_argument("--by-class", action="store_true", help="per-class gap rollup")
    ap.add_argument("--uid", type=int, metavar="UID", help="profile one rival UID")
    ap.add_argument("--case", metavar="TASK_ID", help="drill into one round by task_id (prefix ok)")
    ap.add_argument("--export-images", metavar="DIR", help="with --case: export clean + your perturbed")
    args = ap.parse_args()

    rounds = parse_wandb_cache(args.wandb_cache)
    if not rounds:
        sys.exit(f"No wandb rounds parsed from {args.wandb_cache}. Is the dashboard running?")
    local = load_local_dump(args.dump_dir)

    if args.case is not None:
        cmd_case(rounds, local, args.my_uid, args.case, args.export_images)
    elif args.uid is not None:
        cmd_uid(rounds, args.my_uid, args.uid)
    elif args.by_class:
        cmd_by_class(rounds, args.my_uid)
    elif args.rivals is not None:
        cmd_rivals(rounds, args.my_uid, args.rivals)
    elif args.gaps is not None:
        cmd_gaps(rounds, local, args.my_uid, args.gaps)
    else:
        cmd_summary(rounds, local, args.my_uid)


if __name__ == "__main__":
    main()
