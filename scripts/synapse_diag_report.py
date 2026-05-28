#!/usr/bin/env python3
"""
Diagnostic report over the validator's per-round synapse dumps.

Reads the `round_*.json` files written by `neurons/validator.py` when
`VALIDATOR_SYNAPSE_DUMP_DIR` is set (schema `perturb-synapse-dump-v1`) and
turns the raw pile of JSON into tables that answer:

  - which UID runs hot / cold overall?
  - on a specific image (eval case), who won and by how much?
  - which images is a given UID losing, and to whom?

Usage:
    # Per-UID summary across the whole dump dir
    .venv/bin/python scripts/synapse_diag_report.py --dump-dir /path/to/synapse_diag

    # Trace one UID across every round it appeared in
    .venv/bin/python scripts/synapse_diag_report.py --dump-dir DIR --uid 240

    # Rounds where UID 240 was beaten, worst gaps first (your "fix list")
    .venv/bin/python scripts/synapse_diag_report.py --dump-dir DIR --losses 240

    # Drill into one eval case (by task_id prefix or block number)
    .venv/bin/python scripts/synapse_diag_report.py --dump-dir DIR --case 1a2b3c
    .venv/bin/python scripts/synapse_diag_report.py --dump-dir DIR --block 5123456

    # Export the clean + perturbed images of a case to inspect them
    .venv/bin/python scripts/synapse_diag_report.py --dump-dir DIR --block 5123456 \\
        --export-images logs/case_5123456
"""

from __future__ import annotations

import argparse
import base64
import glob
import json
import os
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Round:
    path: str
    step: int
    block: int
    timestamp: float
    task_id: str
    prompt: str
    true_label: str
    epsilon: float
    challenge: dict[str, Any]
    miners: list[dict[str, Any]] = field(default_factory=list)

    @property
    def winner(self) -> dict[str, Any] | None:
        if not self.miners:
            return None
        return max(self.miners, key=lambda m: float(m.get("score", 0.0)))


def _load_rounds(dump_dir: str) -> list[Round]:
    paths = sorted(glob.glob(os.path.join(dump_dir, "round_*.json")))
    if not paths:
        sys.exit(f"No round_*.json files found in {dump_dir}")
    rounds: list[Round] = []
    skipped = 0
    for path in paths:
        try:
            with open(path, encoding="utf-8") as fh:
                rec = json.load(fh)
            ch = rec.get("challenge", {})
            rounds.append(
                Round(
                    path=path,
                    step=int(rec.get("step", 0)),
                    block=int(rec.get("block", 0)),
                    timestamp=float(rec.get("timestamp", 0.0)),
                    task_id=str(ch.get("task_id", "")),
                    prompt=str(ch.get("prompt", "")),
                    true_label=str(ch.get("true_label", "")),
                    epsilon=float(ch.get("epsilon", 0.0)),
                    challenge=ch,
                    miners=list(rec.get("miners", [])),
                )
            )
        except Exception as exc:  # noqa: BLE001 - report and continue
            skipped += 1
            print(f"  warning: skipped {path}: {exc}", file=sys.stderr)
    if skipped:
        print(f"  ({skipped} file(s) skipped)", file=sys.stderr)
    return rounds


def _short(text: str, width: int) -> str:
    text = (text or "").replace("\n", " ")
    return text if len(text) <= width else text[: width - 1] + "…"


def _fmt(value: float, places: int = 4) -> str:
    return f"{value:.{places}f}"


def cmd_summary(rounds: list[Round]) -> None:
    print(f"Loaded {len(rounds)} round(s) from {rounds[0].step}..{rounds[-1].step} (step)\n")

    per_uid_scores: dict[int, list[float]] = {}
    per_uid_rmse: dict[int, list[float]] = {}
    per_uid_ssim: dict[int, list[float]] = {}
    per_uid_wins: Counter[int] = Counter()
    per_uid_reasons: dict[int, Counter[str]] = {}
    per_uid_hotkey: dict[int, str] = {}

    for rnd in rounds:
        win = rnd.winner
        if win is not None:
            per_uid_wins[int(win["uid"])] += 1
        for m in rnd.miners:
            uid = int(m["uid"])
            per_uid_scores.setdefault(uid, []).append(float(m.get("score", 0.0)))
            per_uid_rmse.setdefault(uid, []).append(float(m.get("rmse", 0.0)))
            per_uid_ssim.setdefault(uid, []).append(float(m.get("ssim", 0.0)))
            per_uid_reasons.setdefault(uid, Counter())[str(m.get("reason", "?"))] += 1
            per_uid_hotkey[uid] = str(m.get("hotkey", ""))

    header = (
        f"{'uid':>5} {'hotkey':<10} {'rounds':>6} {'wins':>5} "
        f"{'avg':>8} {'min':>8} {'max':>8} {'avg_rmse':>9} {'avg_ssim':>9}  top_reason"
    )
    print(header)
    print("-" * len(header))
    rows = sorted(per_uid_scores.items(), key=lambda kv: statistics.fmean(kv[1]), reverse=True)
    for uid, scores in rows:
        reasons = per_uid_reasons[uid]
        top_reason = reasons.most_common(1)[0] if reasons else ("?", 0)
        print(
            f"{uid:>5} {_short(per_uid_hotkey.get(uid, ''), 10):<10} {len(scores):>6} "
            f"{per_uid_wins[uid]:>5} {_fmt(statistics.fmean(scores)):>8} "
            f"{_fmt(min(scores)):>8} {_fmt(max(scores)):>8} "
            f"{_fmt(statistics.fmean(per_uid_rmse[uid])):>9} "
            f"{_fmt(statistics.fmean(per_uid_ssim[uid])):>9}  "
            f"{top_reason[0]}:{top_reason[1]}"
        )
    print(f"\n{len(rows)} distinct UID(s). Use --uid N to trace one, --losses N for its fix list.")


def cmd_trace_uid(rounds: list[Round], uid: int) -> None:
    appeared = [r for r in rounds if any(int(m["uid"]) == uid for m in r.miners)]
    if not appeared:
        sys.exit(f"UID {uid} did not appear in any round.")
    print(f"UID {uid} appeared in {len(appeared)}/{len(rounds)} round(s)\n")
    header = (
        f"{'block':>9} {'score':>8} {'rank':>4} {'rmse':>8} {'ssim':>8} "
        f"{'gap_to_win':>10}  {'reason':<14} label / prompt"
    )
    print(header)
    print("-" * len(header))
    scores: list[float] = []
    for rnd in appeared:
        mine = next(m for m in rnd.miners if int(m["uid"]) == uid)
        win = rnd.winner
        gap = float(win["score"]) - float(mine["score"]) if win else 0.0
        scores.append(float(mine["score"]))
        print(
            f"{rnd.block:>9} {_fmt(float(mine['score'])):>8} "
            f"{int(mine.get('rank', 0)):>4} {_fmt(float(mine.get('rmse', 0.0))):>8} "
            f"{_fmt(float(mine.get('ssim', 0.0))):>8} {_fmt(gap):>10}  "
            f"{_short(str(mine.get('reason', '?')), 14):<14} "
            f"{_short(rnd.true_label + ' / ' + rnd.prompt, 40)}"
        )
    print(
        f"\navg={_fmt(statistics.fmean(scores))} min={_fmt(min(scores))} "
        f"max={_fmt(max(scores))} wins={sum(1 for r in appeared if r.winner and int(r.winner['uid']) == uid)}"
    )


def cmd_losses(rounds: list[Round], uid: int) -> None:
    losses: list[tuple[Round, dict[str, Any], dict[str, Any], float]] = []
    for rnd in rounds:
        mine = next((m for m in rnd.miners if int(m["uid"]) == uid), None)
        if mine is None:
            continue
        win = rnd.winner
        if win is None or int(win["uid"]) == uid:
            continue
        gap = float(win["score"]) - float(mine["score"])
        if gap > 0:
            losses.append((rnd, mine, win, gap))
    if not losses:
        print(f"UID {uid} was not beaten in any round it appeared in. \U0001f389")
        return
    losses.sort(key=lambda x: x[3], reverse=True)
    print(f"UID {uid} lost {len(losses)} round(s) — worst gaps first (your fix list)\n")
    header = (
        f"{'block':>9} {'task_id':<14} {'my_score':>9} {'win_uid':>8} "
        f"{'win_score':>9} {'gap':>8}  label / prompt"
    )
    print(header)
    print("-" * len(header))
    for rnd, mine, win, gap in losses:
        print(
            f"{rnd.block:>9} {_short(rnd.task_id, 14):<14} "
            f"{_fmt(float(mine['score'])):>9} {int(win['uid']):>8} "
            f"{_fmt(float(win['score'])):>9} {_fmt(gap):>8}  "
            f"{_short(rnd.true_label + ' / ' + rnd.prompt, 38)}"
        )
    gaps = [x[3] for x in losses]
    print(f"\navg_gap={_fmt(statistics.fmean(gaps))} worst_gap={_fmt(max(gaps))}")
    print("Inspect a row with --block <block> --export-images <dir>.")


def cmd_case(rounds: list[Round], case: str | None, block: int | None, export_dir: str | None) -> None:
    if block is not None:
        matches = [r for r in rounds if r.block == block]
    else:
        matches = [r for r in rounds if r.task_id.startswith(case or "")]
    if not matches:
        sys.exit("No round matched that --case / --block.")
    for rnd in matches:
        print(f"\n=== round step={rnd.step} block={rnd.block} task_id={rnd.task_id} ===")
        print(f"prompt     : {rnd.prompt}")
        print(f"true_label : {rnd.true_label}")
        print(f"epsilon    : {rnd.epsilon}  min_delta: {rnd.challenge.get('min_delta')}")
        header = (
            f"{'rank':>4} {'uid':>5} {'score':>8} {'rmse':>8} {'ssim':>8} "
            f"{'psnr_db':>8} {'ms':>6}  {'reason':<16} prediction"
        )
        print(header)
        print("-" * len(header))
        for m in sorted(rnd.miners, key=lambda x: float(x.get("score", 0.0)), reverse=True):
            print(
                f"{int(m.get('rank', 0)):>4} {int(m['uid']):>5} "
                f"{_fmt(float(m.get('score', 0.0))):>8} {_fmt(float(m.get('rmse', 0.0))):>8} "
                f"{_fmt(float(m.get('ssim', 0.0))):>8} {_fmt(float(m.get('psnr_db', 0.0)), 2):>8} "
                f"{int(m.get('response_time_ms', 0)):>6}  "
                f"{_short(str(m.get('reason', '?')), 16):<16} {m.get('model_prediction', '')}"
            )
        if export_dir:
            _export_images(rnd, export_dir)


def _img_ext(raw: bytes) -> str:
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if raw[:3] == b"\xff\xd8\xff":
        return "jpg"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "webp"
    return "bin"


def _write_b64_image(b64: str | None, out_path_noext: str) -> str | None:
    if not b64:
        return None
    try:
        raw = base64.b64decode(b64)
    except Exception as exc:  # noqa: BLE001
        print(f"  warning: could not decode image for {out_path_noext}: {exc}", file=sys.stderr)
        return None
    path = f"{out_path_noext}.{_img_ext(raw)}"
    with open(path, "wb") as fh:
        fh.write(raw)
    return path


def _export_images(rnd: Round, export_dir: str) -> None:
    os.makedirs(export_dir, exist_ok=True)
    clean = _write_b64_image(rnd.challenge.get("clean_image_b64"), os.path.join(export_dir, "clean"))
    if clean:
        print(f"  exported {clean}")
    for m in rnd.miners:
        out = os.path.join(export_dir, f"uid{int(m['uid'])}_rank{int(m.get('rank', 0))}")
        path = _write_b64_image(m.get("perturbed_image_b64"), out)
        if path:
            print(f"  exported {path}  (score={_fmt(float(m.get('score', 0.0)))})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Report over validator synapse dumps.")
    parser.add_argument("--dump-dir", required=True, help="Directory of round_*.json files.")
    parser.add_argument("--uid", type=int, help="Trace one UID across all rounds it appeared in.")
    parser.add_argument("--losses", type=int, metavar="UID", help="List rounds where UID was beaten.")
    parser.add_argument("--case", help="Drill into eval case(s) by task_id prefix.")
    parser.add_argument("--block", type=int, help="Drill into the eval case at this block.")
    parser.add_argument("--export-images", metavar="DIR", help="With --case/--block: write clean+perturbed images here.")
    args = parser.parse_args()

    rounds = _load_rounds(args.dump_dir)
    rounds.sort(key=lambda r: (r.step, r.block))

    if args.case is not None or args.block is not None:
        cmd_case(rounds, args.case, args.block, args.export_images)
    elif args.losses is not None:
        cmd_losses(rounds, args.losses)
    elif args.uid is not None:
        cmd_trace_uid(rounds, args.uid)
    else:
        cmd_summary(rounds)


if __name__ == "__main__":
    main()
