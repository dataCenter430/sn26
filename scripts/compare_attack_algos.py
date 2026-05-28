#!/usr/bin/env python3
"""
Head-to-head A/B benchmark of the miner's available attack algorithms on the
SAME set of eval_dump near-miss images, at the SAME wall-clock budget. Use this
to decide whether to switch MINER_ATTACK_ALGO (and at what margin) before
making a live change.

Picks the N lowest-score eval_dump entries (or specified task_ids), runs each
configured (algo, margin) combo once per image, records K + flipped + ms.
Reports per-(algo, margin) summary so you can see which configuration produces
the smallest K within the deadline-safe budget — the same budget the live
miner has (~7s).

Usage:
    .venv/bin/python scripts/compare_attack_algos.py                   # default: 5 images
    .venv/bin/python scripts/compare_attack_algos.py --n 10 --budget-ms 7000
    .venv/bin/python scripts/compare_attack_algos.py --algos refine,minimal,sparse_cw
    .venv/bin/python scripts/compare_attack_algos.py --margins 0.2,0.3,0.5

Run with nice=19 to avoid impacting the live miner:
    OMP_NUM_THREADS=2 nice -n 19 .venv/bin/python scripts/compare_attack_algos.py
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from perturbnet.image_io import decode_image_b64
from perturbnet.model import load_efficientnet_v2_m
from neurons.miner_minpix import (
    compute_min_pixel_adv_refine,
    compute_min_pixel_adv_minimal,
    compute_min_pixel_adv_guarantee,
    compute_min_pixel_adv_with_restarts,
    compute_min_pixel_adv_iht,
    predict_index,
    resolve_target_index,
    _ssim_local,
)
from neurons.attack_sparse_cw import compute_min_pixel_adv_sparse_cw

_STEP = 1.0 / 255.0


def run_algo(algo: str, margin: float, model, device, clean, target_index, budget_ms: float):
    """Run one (algo, margin) combo. Returns dict of metrics."""
    t0 = time.time()
    try:
        if algo == "refine":
            res = compute_min_pixel_adv_refine(
                model=model, clean=clean, target_index=target_index, device=device,
                objective="margin",
                margin_threshold=margin, minimize_margin=margin,
                budget_ms=budget_ms,
            )
        elif algo == "minimal":
            res = compute_min_pixel_adv_minimal(
                model=model, clean=clean, target_index=target_index, device=device,
                objective="margin",
                margin_threshold=margin, minimize_margin=margin,
                n_alt_classes=8, budget_ms=budget_ms,
            )
        elif algo == "guarantee":
            res = compute_min_pixel_adv_guarantee(
                model=model, clean=clean, target_index=target_index, device=device,
                objective="margin",
                initial_step=16, step_growth=1.7, max_iters=16,
                margin_threshold=margin, n_alt_classes=8,
                budget_ms=budget_ms,
            )
        elif algo == "sparse_cw":
            res = compute_min_pixel_adv_sparse_cw(
                model=model, clean=clean, target_index=target_index, device=device,
                objective="margin",
                margin_threshold=margin,
                budget_ms=budget_ms,
            )
        elif algo == "iht":
            res = compute_min_pixel_adv_iht(
                model=model, clean=clean, target_index=target_index, device=device,
                objective="margin",
                margin_threshold=margin, minimize_margin=margin,
                budget_ms=budget_ms,
            )
        else:
            return {"err": f"unknown algo: {algo}"}
    except Exception as exc:
        return {"err": f"{type(exc).__name__}: {exc}"}
    elapsed_ms = (time.time() - t0) * 1000.0

    # Validate: must flip, must be L∞ ≤ 1/255, must be SSIM ≥ 0.98
    if not res.flipped:
        return {"flipped": False, "K": int(res.K) if hasattr(res, "K") else 0,
                "elapsed_ms": elapsed_ms, "valid": False, "fail_reason": "no_flip"}
    adv = res.adv
    norm = float((adv - clean).abs().max().item())
    if norm > 1.5 * _STEP:
        return {"flipped": True, "K": int(res.K), "elapsed_ms": elapsed_ms,
                "valid": False, "fail_reason": f"norm>1/255 ({norm*255:.2f}/255)"}
    if _ssim_local(clean, adv) < 0.98:
        return {"flipped": True, "K": int(res.K), "elapsed_ms": elapsed_ms,
                "valid": False, "fail_reason": "ssim<0.98"}
    # Compute the validator-faithful score estimate
    rmse = float(torch.sqrt(torch.mean((adv - clean) ** 2)).item())
    return {"flipped": True, "K": int(res.K), "rmse": rmse,
            "elapsed_ms": elapsed_ms, "valid": True}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump-dir", default="/root/workspaces/pug-workspace/sn26/logs/eval_dump")
    ap.add_argument("--n", type=int, default=5, help="number of near-miss images to test")
    ap.add_argument("--budget-ms", type=float, default=7000.0)
    ap.add_argument("--algos", default="refine,minimal,sparse_cw",
                    help="comma-separated, from {refine,minimal,guarantee,sparse_cw,iht}")
    ap.add_argument("--margins", default="0.2",
                    help="comma-separated margin_thresholds to sweep")
    ap.add_argument("--task-ids", default="",
                    help="comma-separated task_id prefixes (overrides --n picking)")
    args = ap.parse_args()

    algos = [a.strip() for a in args.algos.split(",") if a.strip()]
    margins = [float(m.strip()) for m in args.margins.split(",") if m.strip()]
    print(f"benchmarking algos={algos} × margins={margins}  budget={args.budget_ms/1000:.1f}s")

    # Load eval_dump candidates
    cases = []
    for f in glob.glob(os.path.join(args.dump_dir, "eval_*.json")):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        ch, rsp = r["challenge"], r["response"]
        if r["path_taken"] == "cache_hit":
            continue  # not useful for benchmarking
        cases.append({
            "task_id": ch["task_id"], "true_label": ch["true_label"],
            "clean_b64": ch["clean_image_b64"], "epsilon": ch["epsilon"],
            "flipped": rsp.get("flipped"), "est_score": rsp.get("est_score"),
            "K": rsp.get("K"),
        })

    if args.task_ids:
        prefixes = [t.strip() for t in args.task_ids.split(",")]
        selected = [c for c in cases if any(c["task_id"].startswith(p) for p in prefixes)]
    else:
        # Lowest-score successes first, then failures interleaved
        succ = sorted([c for c in cases if c["flipped"] is True and c["est_score"] is not None],
                       key=lambda c: c["est_score"])
        fail = [c for c in cases if c["flipped"] is False]
        selected = (fail + succ)[: args.n]

    if not selected:
        sys.exit("no candidates selected")
    print(f"selected {len(selected)} images:")
    for c in selected:
        print(f"  task={c['task_id'][:24]:<24} label={c['true_label']:<22} prev_K={c['K']} prev_score={c['est_score']}")
    print()

    device = torch.device("cpu")
    print(f"loading EfficientNet-V2-M on {device} (threads={torch.get_num_threads()})…")
    model = load_efficientnet_v2_m(device)

    # Run all (algo, margin) combos per image
    results: dict[tuple[str, float], list[dict]] = {(a, m): [] for a in algos for m in margins}
    print(f"\nrunning {len(algos)*len(margins)*len(selected)} attacks…\n")
    for idx, c in enumerate(selected, 1):
        target_index = resolve_target_index(c["true_label"])
        if target_index is None:
            print(f"[{idx}/{len(selected)}] {c['task_id'][:24]} label={c['true_label']} -- no target_index, SKIP")
            continue
        clean = decode_image_b64(c["clean_b64"]).to(device)
        N = int(clean.numel())
        print(f"[{idx}/{len(selected)}] task={c['task_id'][:24]}  label={c['true_label']:<22}  eps={c['epsilon']:.3f}  N={N}  prev_K={c['K']}")
        for algo in algos:
            for margin in margins:
                t0 = time.time()
                m = run_algo(algo, margin, model, device, clean, target_index, args.budget_ms)
                m["task_id"] = c["task_id"]; m["N"] = N
                results[(algo, margin)].append(m)
                if m.get("valid"):
                    kpct = 100.0 * m["K"] / N
                    print(f"    {algo:<10} m={margin:<4}  K={m['K']:>7} ({kpct:>5.2f}%)  rmse={m['rmse']:.6f}  in {m['elapsed_ms']:>5.0f}ms  ✓")
                else:
                    err = m.get("err") or m.get("fail_reason") or "?"
                    print(f"    {algo:<10} m={margin:<4}  K={m.get('K','?'):>7}  in {m.get('elapsed_ms', 0):>5.0f}ms  ✗ {err}")
        print()

    # Summary
    print("=" * 100)
    print(f"=== summary (n={len(selected)} images, budget={args.budget_ms/1000:.1f}s) ===")
    print(f"  {'config':<22} {'flip_rate':>10} {'avg_K':>8} {'median_K':>10} {'p95_K':>8} {'avg_ms':>8}")
    print("  " + "-" * 80)
    rows = []
    for (algo, margin), runs in results.items():
        valid = [r for r in runs if r.get("valid")]
        flips = [r for r in runs if r.get("flipped") is True]
        ks = sorted(r["K"] for r in valid)
        rows.append((algo, margin, len(valid), len(runs), ks, valid))
    # Rank by avg K (lower is better) among configurations with full flip rate
    def sort_key(r):
        algo, margin, n_valid, n_total, ks, valid = r
        if not valid:
            return (1e9, 0)
        return (statistics.fmean(ks), -n_valid / n_total)
    for algo, margin, n_valid, n_total, ks, valid in sorted(rows, key=sort_key):
        if not valid:
            print(f"  {algo:<10} m={margin:<4}  {n_valid}/{n_total} valid (no flips to summarize)")
            continue
        avg_ms = statistics.fmean(r["elapsed_ms"] for r in valid)
        p95_K = ks[max(0, int(len(ks) * 0.95) - 1)] if ks else 0
        print(f"  {algo:<10} m={margin:<4}  {n_valid}/{n_total:<3} ({100*n_valid/n_total:>3.0f}%)  "
              f"{statistics.fmean(ks):>8.0f}  {statistics.median(ks):>10.0f}  {p95_K:>8}  {avg_ms:>7.0f}")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
