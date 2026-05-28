"""Cross-miner gap analysis for UID 240.

Joins the validator wandb logs (which contain per-UID per-round scores for ~97
miners) with the local eval_dumps (which contain the challenge image + this
miner's response) to answer:

  1. Where does UID 240 rank per round?
  2. Which UIDs consistently score highest, and how big is the gap?
  3. Which images are hard for everyone vs. specifically hard for us?
  4. For the snail/sea-lion/sorrel class where we struggle — what do the
     top miners' metrics look like (rmse / response_time) that ours don't?

The wandb log structure (verified):
  - timestamped "challenge_summary ... task_id=BLOCK-SEED true_label=X" line
  - then "miner_response_evaluations block=BLOCK count=N" line
  - then N "uid=X status=Y score=Z ... reason=R rmse=..." rows for that round
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Iterator

REPO = Path(__file__).resolve().parent.parent
WANDB_LOGS = sorted(Path("/tmp/sn26_dashboard").glob("wandb_perturb-ai_perturb-validator_*.log"))
EVAL_DUMP_DIR = REPO / "logs" / "eval_dump"
MY_UID = 240


CS_RE = re.compile(
    r"challenge_summary\s+epsilon=(?P<eps>\S+)\s+fallback_used=\S+\s+llm_verified=\S+\s+"
    r"prompt=(?P<prompt>.+?)\s+task_id=(?P<task_id>\S+)\s+true_label=(?P<true_label>.+)$"
)
EVAL_BLOCK_RE = re.compile(r"miner_response_evaluations\s+block=(?P<block>\d+)\s+count=(?P<count>\d+)")
UID_RE = re.compile(
    r"^uid=(?P<uid>\d+)\s+status=(?P<status>\d+)\s+score=(?P<score>[-\d.]+)\s+"
    r"response_time_ms=(?P<rt>\d+)\s+processed=\d+\s+reason=(?P<reason>\S+)\s+"
    r"norm=(?P<norm>[-\d.]+)\s+rmse=(?P<rmse>[-\d.]+)\s+epsilon=(?P<eps>[-\d.]+)\s+"
    r"ssim=(?P<ssim>[-\d.]+)\s+psnr_db=(?P<psnr>[-\d.]+)\s*$"
)


def parse_wandb(path: Path) -> dict[str, dict]:
    rounds: dict[str, dict] = {}
    cur: dict | None = None
    with path.open() as fh:
        for line in fh:
            m = CS_RE.search(line)
            if m:
                tid = m.group("task_id")
                cur = {
                    "task_id": tid,
                    "true_label": m.group("true_label").strip(),
                    "prompt": m.group("prompt").strip(),
                    "epsilon": float(m.group("eps")),
                    "uids": {},
                }
                rounds[tid] = cur
                continue
            if "miner_response_evaluations" in line:
                continue  # handled implicitly — uid rows follow until next challenge_summary
            m = UID_RE.match(line)
            if m and cur is not None:
                uid = int(m.group("uid"))
                cur["uids"][uid] = {
                    "uid": uid,
                    "status": int(m.group("status")),
                    "score": float(m.group("score")),
                    "rt_ms": int(m.group("rt")),
                    "reason": m.group("reason"),
                    "norm": float(m.group("norm")),
                    "rmse": float(m.group("rmse")),
                    "ssim": float(m.group("ssim")),
                    "psnr": float(m.group("psnr")),
                }
    return rounds


def load_eval_dumps() -> dict[str, dict]:
    out = {}
    for f in EVAL_DUMP_DIR.glob("eval_*.json"):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        tid = (d.get("challenge") or {}).get("task_id")
        if tid:
            r = d.get("response") or {}
            out[tid] = {
                "true_label": (d.get("challenge") or {}).get("true_label"),
                "prompt": (d.get("challenge") or {}).get("prompt"),
                "flipped": r.get("flipped"),
                "K": r.get("K"),
                "norm255": r.get("norm255"),
                "est_score": r.get("est_score"),
                "path_taken": d.get("path_taken"),
            }
    return out


# ------- analysis -------

def main():
    print(f"Parsing {len(WANDB_LOGS)} wandb log file(s)...")
    rounds: dict[str, dict] = {}
    for p in WANDB_LOGS:
        these = parse_wandb(p)
        rounds.update(these)
        print(f"  {p.name}: {len(these)} rounds")
    print(f"Total rounds: {len(rounds)}")

    print("Loading eval_dump files...")
    dumps = load_eval_dumps()
    print(f"  loaded {len(dumps)} dumps")

    joined_tids = sorted(set(rounds.keys()) & set(dumps.keys()))
    print(f"Rounds with BOTH wandb data AND eval_dump: {len(joined_tids)}")

    # ---- Report 1: per-round leaderboards focused on UID 240 ----
    print("\n" + "=" * 78)
    print("REPORT 1: UID 240's per-round position (top-3 vs me, by round)")
    print("=" * 78)
    print(f"{'round_idx':>4} {'task_id':<20} {'true_label':<22} {'eps':<6} "
          f"{'top_uid':>7} {'top_score':>9} {'my_score':>9} {'gap':>7} {'my_reason':<28}")
    rows_for_csv = []
    for i, tid in enumerate(joined_tids, 1):
        r = rounds[tid]
        uids = r["uids"]
        if not uids:
            continue
        sorted_uids = sorted(uids.values(), key=lambda u: u["score"], reverse=True)
        top = sorted_uids[0]
        mine = uids.get(MY_UID)
        my_score = mine["score"] if mine else None
        my_reason = mine["reason"] if mine else "<NOT QUERIED>"
        my_rt = mine["rt_ms"] if mine else 0
        my_rmse = mine["rmse"] if mine else 0
        gap = (top["score"] - my_score) if my_score is not None else None
        if mine:
            print(f"{i:>4} {tid[:20]:<20} {r['true_label'][:22]:<22} "
                  f"{r['epsilon']:<6.4f} {top['uid']:>7} {top['score']:>9.4f} "
                  f"{my_score:>9.4f} {gap:>+7.4f} {my_reason[:28]:<28}")
            rows_for_csv.append((tid, r["true_label"], r["epsilon"], top["uid"], top["score"],
                                  my_score, gap, my_reason, my_rt, my_rmse, top["rmse"], top["rt_ms"]))

    if not rows_for_csv:
        print("UID 240 has no scored rounds in the joined data — nothing more to analyze.")
        return

    # ---- Report 2: my-only summary stats ----
    print("\n" + "=" * 78)
    print(f"REPORT 2: UID 240 summary across {len(rows_for_csv)} joined rounds")
    print("=" * 78)
    my_scores = [r[5] for r in rows_for_csv]
    my_zeros = sum(1 for s in my_scores if s == 0.0)
    my_reasons = Counter(r[7] for r in rows_for_csv)
    print(f"  total rounds where I was queried & dumped: {len(my_scores)}")
    print(f"  my score >0  count:  {sum(1 for s in my_scores if s>0)}  "
          f"my score =0  count:  {my_zeros}")
    print(f"  my score  mean / median / min / max:  "
          f"{mean(my_scores):.4f} / {median(my_scores):.4f} / {min(my_scores):.4f} / {max(my_scores):.4f}")
    print(f"  reason breakdown:")
    for reason, c in my_reasons.most_common():
        print(f"    {c:>4}  {reason}")
    gaps = [r[6] for r in rows_for_csv if r[6] is not None]
    print(f"  gap-to-top  mean / median / max:  {mean(gaps):+.4f} / {median(gaps):+.4f} / {max(gaps):+.4f}")
    pos_gaps = [g for g in gaps if g > 0]
    print(f"  rounds where someone scored higher than me: {len(pos_gaps)} of {len(gaps)} ({100*len(pos_gaps)/len(gaps):.0f}%)")

    # ---- Report 3: top-scoring UIDs across these rounds (consistency leaderboard) ----
    print("\n" + "=" * 78)
    print("REPORT 3: who consistently tops the leaderboard?")
    print("=" * 78)
    top_appearances = Counter()
    top3_appearances = Counter()
    mean_score_by_uid = defaultdict(list)
    for tid in joined_tids:
        r = rounds[tid]
        sorted_uids = sorted(r["uids"].values(), key=lambda u: u["score"], reverse=True)
        if not sorted_uids:
            continue
        top_appearances[sorted_uids[0]["uid"]] += 1
        for u in sorted_uids[:3]:
            top3_appearances[u["uid"]] += 1
        for u in sorted_uids:
            if u["score"] > 0:
                mean_score_by_uid[u["uid"]].append(u["score"])
    n_rounds = len(joined_tids)
    print(f"{'uid':>4} {'#wins':>6} {'#top3':>6} {'win%':>6} "
          f"{'avg_score>0':>11} {'n_success':>9}")
    for uid, wins in top_appearances.most_common(15):
        avg = mean(mean_score_by_uid[uid]) if mean_score_by_uid[uid] else 0
        ns = len(mean_score_by_uid[uid])
        print(f"{uid:>4} {wins:>6} {top3_appearances[uid]:>6} {100*wins/n_rounds:>5.1f}% "
              f"{avg:>11.4f} {ns:>9}")
    # mine
    me_avg = mean(mean_score_by_uid[MY_UID]) if mean_score_by_uid[MY_UID] else 0
    me_ns = len(mean_score_by_uid[MY_UID])
    print(f"  --- UID {MY_UID} (you) ---")
    print(f"{MY_UID:>4} {top_appearances[MY_UID]:>6} {top3_appearances[MY_UID]:>6} "
          f"{100*top_appearances[MY_UID]/n_rounds:>5.1f}% {me_avg:>11.4f} {me_ns:>9}")

    # ---- Report 4: hard rounds — where even the top is < 0.92 ----
    print("\n" + "=" * 78)
    print("REPORT 4: hard rounds (top score < 0.92) — are these the snail-class?")
    print("=" * 78)
    print(f"{'task_id':<20} {'true_label':<25} {'#queried':>8} "
          f"{'#success':>8} {'top_score':>9} {'top_uid':>7} {'my_score':>9} {'my_reason':<24}")
    hard_rounds = []
    for tid in joined_tids:
        r = rounds[tid]
        succ = [u for u in r["uids"].values() if u["score"] > 0]
        if not succ:
            continue
        top = max(succ, key=lambda u: u["score"])
        if top["score"] >= 0.92:
            continue
        hard_rounds.append((tid, r, top, succ))
    for tid, r, top, succ in sorted(hard_rounds, key=lambda x: x[2]["score"]):
        mine = r["uids"].get(MY_UID)
        ms = f"{mine['score']:.4f}" if mine else " <NA>"
        mr = mine["reason"] if mine else "<not queried>"
        print(f"{tid[:20]:<20} {r['true_label'][:25]:<25} {len(r['uids']):>8} "
              f"{len(succ):>8} {top['score']:>9.4f} {top['uid']:>7} {ms:>9} {mr[:24]:<24}")

    # ---- Report 5: per-class gap analysis ----
    print("\n" + "=" * 78)
    print("REPORT 5: per-class — where are we furthest behind the top miner?")
    print("=" * 78)
    by_class = defaultdict(list)
    for tid, r, top, succ in [(t, rounds[t], None, None) for t in joined_tids]:
        succ = [u for u in r["uids"].values() if u["score"] > 0]
        if not succ:
            continue
        top = max(succ, key=lambda u: u["score"])
        mine = r["uids"].get(MY_UID)
        gap = (top["score"] - (mine["score"] if mine else 0.0)) if mine else None
        by_class[r["true_label"]].append({
            "tid": tid, "top_score": top["score"], "top_uid": top["uid"],
            "my_score": mine["score"] if mine else None, "gap": gap,
            "my_reason": mine["reason"] if mine else "<not queried>",
            "top_rmse": top["rmse"], "my_rmse": mine["rmse"] if mine else None,
            "top_rt": top["rt_ms"], "my_rt": mine["rt_ms"] if mine else None,
        })

    class_stats = []
    for cls, rows_ in by_class.items():
        my_rows = [r for r in rows_ if r["my_score"] is not None]
        if not my_rows:
            continue
        avg_top = mean(r["top_score"] for r in my_rows)
        avg_my = mean(r["my_score"] for r in my_rows)
        avg_gap = avg_top - avg_my
        zeros = sum(1 for r in my_rows if r["my_score"] == 0.0)
        class_stats.append((cls, len(my_rows), avg_top, avg_my, avg_gap, zeros))
    print(f"{'true_label':<30} {'rounds':>6} {'top_avg':>8} {'my_avg':>8} {'gap':>7} {'my_zeros':>8}")
    for cls, n, atop, amy, agap, zeros in sorted(class_stats, key=lambda x: -x[4])[:20]:
        print(f"{cls[:30]:<30} {n:>6} {atop:>8.4f} {amy:>8.4f} {agap:>+7.4f} {zeros:>8}")

    # ---- Report 6: top miner's metric profile vs ours on shared rounds ----
    print("\n" + "=" * 78)
    print("REPORT 6: how do top miners differ from us in measured metrics?")
    print("(Same rounds, both scored success — what do they do differently?)")
    print("=" * 78)
    top_uids = [u for u, _ in top_appearances.most_common(3)]
    print(f"Comparing UID {MY_UID} against top-3 winners: {top_uids}")
    for cmp_uid in top_uids:
        rt_them, rt_me = [], []
        rmse_them, rmse_me = [], []
        score_them, score_me = [], []
        for tid in joined_tids:
            r = rounds[tid]
            them = r["uids"].get(cmp_uid)
            me = r["uids"].get(MY_UID)
            if not (them and me) or them["score"] == 0 or me["score"] == 0:
                continue
            rt_them.append(them["rt_ms"]); rt_me.append(me["rt_ms"])
            rmse_them.append(them["rmse"]); rmse_me.append(me["rmse"])
            score_them.append(them["score"]); score_me.append(me["score"])
        n = len(score_them)
        if n == 0:
            continue
        print(f"  uid={cmp_uid}  vs  uid={MY_UID}   (shared success rounds: {n})")
        print(f"    score:   them mean {mean(score_them):.4f}   me mean {mean(score_me):.4f}   "
              f"gap {mean(score_them) - mean(score_me):+.4f}")
        print(f"    rmse :   them mean {mean(rmse_them):.6f}   me mean {mean(rmse_me):.6f}   "
              f"  ratio me/them: {mean(rmse_me) / max(1e-12, mean(rmse_them)):.1f}x")
        print(f"    rt_ms:   them mean {mean(rt_them):>5.0f}     me mean {mean(rt_me):>5.0f}     "
              f"  (lower = faster, but speed_weight=0 so this is overhead-only)")

    # ---- Report 7: snail / hard-class deep-dive ----
    print("\n" + "=" * 78)
    print("REPORT 7: hard-class deep-dive — snail, sea lion, sorrel, snail-like")
    print("=" * 78)
    target_classes = {"snail", "sea lion", "sorrel"}
    rows_target = []
    for tid in joined_tids:
        r = rounds[tid]
        if r["true_label"] not in target_classes:
            continue
        succ = [u for u in r["uids"].values() if u["score"] > 0]
        if not succ:
            continue
        top = max(succ, key=lambda u: u["score"])
        mine = r["uids"].get(MY_UID)
        rows_target.append((tid, r, top, mine, succ))
    print(f"Found {len(rows_target)} rounds for target classes.")
    for tid, r, top, mine, succ in rows_target[:25]:
        ms = mine["score"] if mine else None
        mr = mine["reason"] if mine else "<NA>"
        # top-5 scores for context
        top5 = sorted(succ, key=lambda u: u["score"], reverse=True)[:5]
        top5_str = " | ".join(f"u{u['uid']}={u['score']:.3f}" for u in top5)
        print(f"  {tid[:20]} {r['true_label']:<12} eps={r['epsilon']:.3f}  "
              f"n_succ={len(succ)}/{len(r['uids'])}  top5: {top5_str}")
        print(f"    {'me=':>20} {ms if ms is not None else '<not queried>'}  reason={mr}")
    # aggregate: snail-class success rate per UID
    print(f"\n  Snail-class success-rate leaderboard (UIDs that succeed on snail-class):")
    succ_by_uid = Counter()
    for _, r, _, _, _ in rows_target:
        for u in r["uids"].values():
            if u["score"] > 0:
                succ_by_uid[u["uid"]] += 1
    total_target = len(rows_target)
    print(f"  (total snail-class rounds: {total_target})")
    print(f"  {'uid':>4} {'succ_count':>10} {'succ_rate':>9}")
    for uid, c in succ_by_uid.most_common(12):
        print(f"  {uid:>4} {c:>10} {100*c/total_target:>8.1f}%")
    my_succ = succ_by_uid.get(MY_UID, 0)
    print(f"  --- UID {MY_UID} (you): {my_succ}/{total_target} = {100*my_succ/max(1,total_target):.1f}% ---")


if __name__ == "__main__":
    main()
