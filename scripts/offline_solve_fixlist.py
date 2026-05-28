#!/usr/bin/env python3
"""
Targeted offline solver for the miner's known-failing + near-miss eval cases.

Consumes the local eval_dump JSONs (no Pexels API needed), runs the deep
offline attack ensemble on each with an extended budget, verifies the round-
tripped adv is still a flip + within 1/255 + SSIM ≥ 0.98, and writes a
prebuilt cache shard the live miner hot-reloads (AttackCache.reload_prebuilt
every 5 min).

What it picks:
  - every flipped=False case in eval_dump (the actual failures)
  - the lowest-est_score successes (closest-to-failure rounds)

Usage:
    .venv/bin/python scripts/offline_solve_fixlist.py             # default top-20
    .venv/bin/python scripts/offline_solve_fixlist.py --top 50
    .venv/bin/python scripts/offline_solve_fixlist.py --budget-ms 120000
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from perturbnet.image_io import decode_image_b64
from perturbnet.model import (
    load_efficientnet_v2_m,
    normalize_prediction_label,
    predict_label,
)
# Reuse the same routines the live miner and the coverage_solver use, so a
# success here is byte-equivalent to a real miner cache hit.
from neurons.miner_minpix import (
    AttackCache,
    _ssim_local,
    _dense_step1_flip,
    encode_png_fast,
    predict_index,
    resolve_target_index,
)
from neurons.attack_offline import compute_min_pixel_adv_offline

_STEP = 1.0 / 255.0


def gather_fixlist(dump_dir: str, top_n: int) -> list[dict]:
    """Failures first, then lowest-est_score successes up to top_n total."""
    cases = []
    for f in glob.glob(os.path.join(dump_dir, "eval_*.json")):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        ch, rsp = r["challenge"], r["response"]
        cases.append({
            "file": f,
            "task_id": ch["task_id"],
            "true_label": ch["true_label"],
            "clean_b64": ch["clean_image_b64"],
            "epsilon": ch["epsilon"],
            "flipped": rsp.get("flipped"),
            "est_score": rsp.get("est_score"),
            "K_prev": rsp.get("K"),
        })
    fails = [c for c in cases if c["flipped"] is False]
    succ = [c for c in cases if c["flipped"] is True and c["est_score"] is not None]
    succ.sort(key=lambda c: c["est_score"])
    return (fails + succ)[: max(top_n, len(fails))]


def solve_one(model, device, clean_b64: str, true_label: str, budget_ms: float):
    """Returns (adv_b64, K, reason) — reason in {'ok', 'no_flip', 'norm', 'ssim', 'roundtrip', 'no_target'}."""
    target_index = resolve_target_index(true_label)
    if target_index is None:
        try:
            with torch.no_grad():
                clean_chk = decode_image_b64(clean_b64).to(device)
                target_index = int(predict_index(model, clean_chk))
        except Exception:
            return None, 0, "no_target"
    clean = decode_image_b64(clean_b64).to(device)
    res = compute_min_pixel_adv_offline(
        model=model, clean=clean, target_index=int(target_index),
        device=device, margin_threshold=0.2, budget_ms=budget_ms,
    )
    if not res.flipped:
        return None, 0, "no_flip"
    adv, K = res.adv, int(res.K)
    norm = float((adv - clean).abs().max().item())
    if norm > 1.5 * _STEP:
        ds_adv, ds_flipped, ds_K = _dense_step1_flip(model, clean, int(target_index), device)
        if not ds_flipped:
            return None, 0, "norm"
        adv, K = ds_adv, int(ds_K)
    if _ssim_local(clean, adv) < 0.98:
        return None, 0, "ssim"
    adv_b64 = encode_png_fast(adv)
    try:
        adv_rt = decode_image_b64(adv_b64).to(device)
        if int(predict_index(model, adv_rt)) == int(target_index):
            return None, 0, "roundtrip"
    except Exception:
        return None, 0, "roundtrip"
    return adv_b64, K, "ok"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dump-dir", default="/root/workspaces/pug-workspace/sn26/logs/eval_dump")
    ap.add_argument("--out-shard", default="/root/workspaces/pug-workspace/sn26/logs/attack_cache_prebuilt_fixlist.pkl")
    ap.add_argument("--top", type=int, default=20, help="failures + N lowest-score successes")
    ap.add_argument("--budget-ms", type=float, default=60_000.0, help="per-image attack budget")
    args = ap.parse_args()

    candidates = gather_fixlist(args.dump_dir, args.top)
    if not candidates:
        sys.exit("no eval_dump cases found")
    n_fail = sum(1 for c in candidates if c["flipped"] is False)
    print(f"loaded {len(candidates)} candidates ({n_fail} previously failed, {len(candidates)-n_fail} near-miss successes)")
    print(f"per-image budget: {args.budget_ms/1000:.0f}s   out-shard: {args.out_shard}\n")

    device = torch.device("cpu")
    print("loading EfficientNet-V2-M on CPU…")
    model = load_efficientnet_v2_m(device)
    print(f"  threads={torch.get_num_threads()}\n")

    shard: dict[str, tuple] = {}
    if os.path.exists(args.out_shard):
        try:
            with open(args.out_shard, "rb") as f:
                shard = pickle.load(f)
            print(f"existing shard has {len(shard)} entries (will merge smaller K)\n")
        except Exception:
            shard = {}

    reasons = {"ok": 0, "no_flip": 0, "norm": 0, "ssim": 0, "roundtrip": 0, "no_target": 0}
    t0 = time.time()
    for i, c in enumerate(candidates, 1):
        prev = "FAIL" if c["flipped"] is False else f"{c['est_score']:.4f}"
        print(f"[{i:>2}/{len(candidates)}] task={c['task_id'][:24]} label={c['true_label']:<22} "
              f"eps={c['epsilon']:.3f}  prev={prev:>6}  K_prev={c['K_prev']} ... ", end="", flush=True)
        t = time.time()
        adv_b64, K, reason = solve_one(model, device, c["clean_b64"], c["true_label"], args.budget_ms)
        elapsed = time.time() - t
        reasons[reason] += 1
        if reason == "ok":
            key = AttackCache._key(c["clean_b64"], c["true_label"])
            existing = shard.get(key)
            tag = "NEW"
            if existing is not None:
                if K >= int(existing[2]):
                    tag = f"skip (existing K={existing[2]} ≤ {K})"
                else:
                    tag = f"IMPROVE (K {existing[2]}->{K})"
                    shard[key] = (adv_b64, c["true_label"], K, 0)
            if existing is None:
                shard[key] = (adv_b64, c["true_label"], K, 0)
            print(f"OK K={K} in {elapsed:.1f}s  [{tag}]")
        else:
            print(f"{reason} after {elapsed:.1f}s")
        # incremental save so a kill doesn't lose progress
        if i % 5 == 0 or i == len(candidates):
            tmp = args.out_shard + ".tmp"
            with open(tmp, "wb") as f:
                pickle.dump(shard, f)
            os.replace(tmp, args.out_shard)

    print(f"\n=== done in {(time.time()-t0)/60:.1f} min ===")
    print(f"outcomes: {reasons}")
    print(f"shard now has {len(shard)} entries -> {args.out_shard}")
    print("\nThe live miner's AttackCache.reload_prebuilt() polls every 5 min;")
    print("entries will hot-merge with NO miner restart.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
