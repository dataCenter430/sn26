#!/usr/bin/env python3
"""
Diagnostic report over the miner's per-challenge eval-case dumps.

Reads the `eval_*.json` files written by `neurons/miner_minpix.py` when
`MINER_EVAL_DUMP_DIR` is set (schema `perturb-miner-eval-v1`). Each file is
one challenge this miner received from a validator + this miner's own
response and local metrics.

NOTE: a miner only sees challenges addressed to itself and its OWN response.
It cannot observe other UIDs' scores — for cross-miner comparison you need
the validator-side dump (scripts/synapse_diag_report.py).

Usage:
    # Summary across all collected eval cases
    .venv/bin/python scripts/miner_eval_report.py --dump-dir /path/to/eval_dump

    # Your worst cases, lowest local score first (your fix list)
    .venv/bin/python scripts/miner_eval_report.py --dump-dir DIR --worst 30

    # Only challenges sent by a specific validator UID
    .venv/bin/python scripts/miner_eval_report.py --dump-dir DIR --validator 12

    # Drill into one case + export the clean / perturbed images
    .venv/bin/python scripts/miner_eval_report.py --dump-dir DIR --case 1a2b3c \\
        --export-images logs/case_1a2b3c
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
class Case:
    path: str
    challenge_count: int
    ts: float
    path_taken: str
    validator_uid: Any
    validator_hotkey: str
    challenge: dict[str, Any]
    response: dict[str, Any] = field(default_factory=dict)

    @property
    def task_id(self) -> str:
        return str(self.challenge.get("task_id", ""))

    @property
    def score(self) -> float | None:
        s = self.response.get("est_score")
        return None if s is None else float(s)


def _load_cases(dump_dir: str) -> list[Case]:
    paths = sorted(glob.glob(os.path.join(dump_dir, "eval_*.json")))
    if not paths:
        sys.exit(f"No eval_*.json files found in {dump_dir}")
    cases: list[Case] = []
    skipped = 0
    for path in paths:
        try:
            with open(path, encoding="utf-8") as fh:
                rec = json.load(fh)
            cases.append(
                Case(
                    path=path,
                    challenge_count=int(rec.get("challenge_count", 0)),
                    ts=float(rec.get("ts", 0.0)),
                    path_taken=str(rec.get("path_taken", "?")),
                    validator_uid=rec.get("validator_uid"),
                    validator_hotkey=str(rec.get("validator_hotkey") or ""),
                    challenge=dict(rec.get("challenge", {})),
                    response=dict(rec.get("response", {})),
                )
            )
        except Exception as exc:  # noqa: BLE001
            skipped += 1
            print(f"  warning: skipped {path}: {exc}", file=sys.stderr)
    if skipped:
        print(f"  ({skipped} file(s) skipped)", file=sys.stderr)
    return cases


def _short(text: str, width: int) -> str:
    text = (text or "").replace("\n", " ")
    return text if len(text) <= width else text[: width - 1] + "…"


def _fmt(value: float | None, places: int = 4) -> str:
    return "    -   " if value is None else f"{value:.{places}f}"


def cmd_summary(cases: list[Case]) -> None:
    print(f"Loaded {len(cases)} eval case(s)\n")

    paths = Counter(c.path_taken for c in cases)
    print("by path_taken:")
    for name, n in paths.most_common():
        print(f"  {name:<20} {n:>6}")

    by_val: dict[Any, list[Case]] = {}
    for c in cases:
        by_val.setdefault(c.validator_uid, []).append(c)
    print("\nby validator_uid:")
    for uid, group in sorted(by_val.items(), key=lambda kv: -len(kv[1])):
        scored = [g.score for g in group if g.score is not None]
        avg = f"avg_score={statistics.fmean(scored):.4f}" if scored else "avg_score=  -"
        print(f"  uid={str(uid):<6} {len(group):>6} challenge(s)   {avg}")

    scored = [c.score for c in cases if c.score is not None]
    flips = [c for c in cases if c.response.get("flipped") is True]
    fails = [c for c in cases if c.response.get("flipped") is False]
    ks = [int(c.response["K"]) for c in cases if c.response.get("K") is not None]
    print("\noverall:")
    print(f"  flipped     : {len(flips)}/{len(cases)}  failed: {len(fails)}")
    if scored:
        print(
            f"  est_score   : avg={statistics.fmean(scored):.4f} "
            f"min={min(scored):.4f} max={max(scored):.4f}"
        )
    if ks:
        print(f"  K (pixels)  : avg={statistics.fmean(ks):.1f} min={min(ks)} max={max(ks)}")
    print("\nUse --worst N for the low-score fix list, --case <task_id> to drill in.")


def cmd_worst(cases: list[Case], limit: int) -> None:
    # Lowest local score first; un-scored (failed-to-flip) cases rank worst.
    ranked = sorted(cases, key=lambda c: (c.score is not None, c.score if c.score is not None else -1.0))
    header = (
        f"{'count':>7} {'task_id':<16} {'score':>8} {'K':>6} {'norm255':>8} "
        f"{'flip':>5} {'path':<14} {'val':>4}  label / prompt"
    )
    print(f"Worst {min(limit, len(ranked))} of {len(cases)} eval case(s) — fix list\n")
    print(header)
    print("-" * len(header))
    for c in ranked[:limit]:
        r = c.response
        print(
            f"{c.challenge_count:>7} {_short(c.task_id, 16):<16} "
            f"{_fmt(c.score):>8} {str(r.get('K', '-')):>6} {_fmt(r.get('norm255'), 2):>8} "
            f"{str(r.get('flipped', '-')):>5} {_short(c.path_taken, 14):<14} "
            f"{str(c.validator_uid):>4}  "
            f"{_short(str(c.challenge.get('true_label', '')) + ' / ' + str(c.challenge.get('prompt', '')), 36)}"
        )


def cmd_case(cases: list[Case], case: str, export_dir: str | None) -> None:
    matches = [c for c in cases if c.task_id.startswith(case)]
    if not matches:
        sys.exit(f"No eval case with task_id starting '{case}'.")
    for c in matches:
        ch, r = c.challenge, c.response
        print(f"\n=== eval case #{c.challenge_count}  task_id={c.task_id} ===")
        print(f"path_taken    : {c.path_taken}")
        print(f"validator     : uid={c.validator_uid} hotkey={c.validator_hotkey}")
        print(f"prompt        : {ch.get('prompt')}")
        print(f"true_label    : {ch.get('true_label')}")
        print(f"epsilon       : {ch.get('epsilon')}  min_delta: {ch.get('min_delta')}")
        print(f"timeout_s     : {ch.get('timeout_seconds')}")
        print(
            f"response      : flipped={r.get('flipped')} K={r.get('K')} "
            f"norm255={_fmt(r.get('norm255'), 3)} est_score={_fmt(r.get('est_score'))} "
            f"est_rmse={_fmt(r.get('est_rmse'), 6)}"
        )
        print(
            f"timing        : attack_ms={r.get('attack_ms')} total_ms={r.get('total_ms')} "
            f"fallback_target={r.get('fallback_target')}"
        )
        if export_dir:
            os.makedirs(export_dir, exist_ok=True)
            clean = _write_b64_image(ch.get("clean_image_b64"), os.path.join(export_dir, f"{c.task_id}_clean"))
            pert = _write_b64_image(r.get("perturbed_image_b64"), os.path.join(export_dir, f"{c.task_id}_perturbed"))
            for p in (clean, pert):
                if p:
                    print(f"  exported {p}")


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Report over miner eval-case dumps.")
    parser.add_argument("--dump-dir", required=True, help="Directory of eval_*.json files.")
    parser.add_argument("--worst", type=int, metavar="N", help="Show the N lowest-score cases.")
    parser.add_argument("--validator", type=int, metavar="UID", help="Only cases from this validator UID.")
    parser.add_argument("--case", help="Drill into eval case(s) by task_id prefix.")
    parser.add_argument("--export-images", metavar="DIR", help="With --case: write clean+perturbed images here.")
    args = parser.parse_args()

    cases = _load_cases(args.dump_dir)
    cases.sort(key=lambda c: c.challenge_count)
    if args.validator is not None:
        cases = [c for c in cases if c.validator_uid == args.validator]
        if not cases:
            sys.exit(f"No eval cases from validator UID {args.validator}.")

    if args.case is not None:
        cmd_case(cases, args.case, args.export_images)
    elif args.worst is not None:
        cmd_worst(cases, args.worst)
    else:
        cmd_summary(cases)


if __name__ == "__main__":
    main()
