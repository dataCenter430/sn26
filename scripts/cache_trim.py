"""
Targeted cache refinement: trim the WORST cached entries using offline pixel pruning.

For each image in your local corpus dirs:
  1. Read clean image directly from disk
  2. Compute true_label (validator's method)
  3. Look up cached adv in the prebuilt cache
  4. If cached K is above threshold:
     - Compute gradient at the cached adv
     - Rank perturbed pixels by importance (low |grad| = expendable)
     - Binary search: find smallest subset that still flips (margin > threshold)
     - If smaller K found, update cache entry

Writes refinements to ./logs/attack_cache_prebuilt_trim.pkl (separate file —
miner auto-merges and prefers smaller-K entries).

Runs in ~1-5 minutes — much faster than full cache rebuild.

Usage:
    .venv/bin/python scripts/cache_trim.py \\
        --k-threshold 10000 --out ./logs/attack_cache_prebuilt_trim.pkl
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import pickle
import sys
import time

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from perturbnet.image_io import decode_image_b64
from perturbnet.model import (
    load_efficientnet_v2_m,
    normalize_prediction_label,
    predict_label,
    resolve_target_index,
)
from neurons.miner_minpix import (
    AttackCache,
    _grad_and_margin,
    _logit_margin,
    encode_png_fast,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus-dir", action="append", default=[],
                        help="Corpus dir(s). Default: corpus/, corpus_large/, corpus_xl/")
    parser.add_argument("--reference-caches", action="append", default=[
        "./logs/attack_cache.pkl",
        "./logs/attack_cache_prebuilt.pkl",
        "./logs/attack_cache_prebuilt_v2.pkl",
    ], help="Cache files to look up current adv from")
    parser.add_argument("--out", default="./logs/attack_cache_prebuilt_trim.pkl",
                        help="Where to write refinements")
    parser.add_argument("--k-threshold", type=int, default=5000,
                        help="Only refine entries with K above this (default: 5000)")
    parser.add_argument("--margin-threshold", type=float, default=0.2,
                        help="Required logit margin for flip to count")
    parser.add_argument("--max-images", type=int, default=0)
    args = parser.parse_args()

    if not args.corpus_dir:
        for d in ("corpus", "corpus_large", "corpus_xl"):
            if os.path.isdir(d):
                args.corpus_dir.append(d)
    if not args.corpus_dir:
        print("ERROR: no corpus dirs found", file=sys.stderr)
        return 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    print(f"[setup] device={device}", flush=True)
    print(f"[setup] loading EfficientNetV2-M...", flush=True)
    model = load_efficientnet_v2_m(device)
    # warmup
    with torch.no_grad():
        _ = model(torch.zeros(1, 3, 480, 480, device=device))

    # Load all reference caches into a unified lookup dict (key → (adv_b64, K))
    lookup: dict[str, tuple[str, int]] = {}
    for refp in args.reference_caches:
        if not os.path.exists(refp):
            continue
        try:
            with open(refp, "rb") as f:
                refc = pickle.load(f)
            for k, v in refc.items():
                if len(v) >= 3:
                    if k not in lookup or v[2] < lookup[k][1]:
                        lookup[k] = (v[0], v[2])  # adv_b64, K
            print(f"[ref] {os.path.basename(refp)}: {len(refc)} entries", flush=True)
        except Exception as e:
            print(f"[ref] failed {refp}: {e}", flush=True)
    print(f"[ref] total unique entries: {len(lookup)} (preferring smallest K on collision)", flush=True)

    # Output cache (only contains refinements)
    out_cache: dict = {}
    if os.path.exists(args.out):
        try:
            with open(args.out, "rb") as f:
                out_cache = pickle.load(f)
            print(f"[out] resumed with {len(out_cache)} existing entries from {args.out}", flush=True)
        except Exception:
            out_cache = {}

    # Discover images
    items = []
    for cdir in args.corpus_dir:
        manifest = os.path.join(cdir, "manifest.json")
        if not os.path.exists(manifest):
            continue
        with open(manifest) as f:
            mani = json.load(f)
        for item in mani.get("items", []):
            img_path = os.path.join(cdir, item["filename"])
            if os.path.exists(img_path):
                items.append((cdir, item, img_path))
    if args.max_images > 0:
        items = items[:args.max_images]
    print(f"[plan] {len(items)} images to consider", flush=True)
    print("-" * 80)

    t_start = time.time()
    n_eligible = 0
    n_attempted = 0
    n_improved = 0
    total_K_saved = 0
    total_K_old = 0
    total_K_new = 0

    for idx, (cdir, manifest_item, img_path) in enumerate(items):
        with open(img_path, "rb") as f:
            img_bytes = f.read()
        image_b64 = base64.b64encode(img_bytes).decode("utf-8")

        try:
            clean = decode_image_b64(image_b64).to(device)
        except Exception:
            continue
        with torch.no_grad():
            true_label = normalize_prediction_label(predict_label(model, clean))
        target_idx = resolve_target_index(true_label)
        if target_idx is None:
            continue

        key = AttackCache._key(image_b64, true_label)
        cached = lookup.get(key)
        if cached is None:
            continue  # not in any cache — nothing to refine
        cached_adv_b64, cached_K = cached
        if cached_K <= args.k_threshold:
            continue  # already good enough

        n_eligible += 1

        try:
            adv = decode_image_b64(cached_adv_b64).to(device)
        except Exception:
            continue
        # Verify cached adv still flips (model might have drifted)
        with torch.no_grad():
            cur_margin = _logit_margin(model, adv, target_idx)
        if cur_margin <= args.margin_threshold:
            print(f"  [{idx+1}/{len(items)}] {manifest_item['filename'][:30]}: cache STALE (margin={cur_margin:.2f}) — skip", flush=True)
            continue

        # Compute gradient at adv to rank committed pixels
        try:
            grad, _ = _grad_and_margin(model, adv, target_idx, "margin", device)
        except Exception as e:
            print(f"  [{idx+1}/{len(items)}] grad error: {e}", flush=True)
            continue

        # Find committed pixels: where adv differs from clean
        flat_clean = clean.flatten()
        flat_adv = adv.flatten()
        delta = (flat_adv - flat_clean)
        committed_mask = (delta.abs() > 1e-9)
        committed_idx = committed_mask.nonzero(as_tuple=True)[0]
        K_count = int(committed_idx.numel())

        if K_count <= args.k_threshold:
            continue  # cache says K but actual is smaller (decode/encode noise)

        n_attempted += 1
        # Rank by importance: |grad| at committed positions. Low = expendable.
        importance = grad.flatten().abs()[committed_idx]
        # Sort descending — keep high-importance pixels first
        order = importance.argsort(descending=True)
        sorted_committed = committed_idx[order]

        # Binary search: smallest prefix (in importance-sorted order) that still flips
        lo, hi = 1, K_count
        best_K = K_count
        best_adv = adv
        sorted_deltas = delta[sorted_committed]

        # Pre-warm with full set sanity check
        while lo < hi:
            mid = (lo + hi) // 2
            keep_idx = sorted_committed[:mid]
            keep_deltas = sorted_deltas[:mid]
            flat_try = flat_clean.clone()
            flat_try[keep_idx] = (flat_clean[keep_idx] + keep_deltas).clamp(0.0, 1.0)
            flat_try = torch.round(flat_try * 255.0) / 255.0
            adv_try = flat_try.view_as(clean)
            with torch.no_grad():
                m_try = _logit_margin(model, adv_try, target_idx)
            if m_try > args.margin_threshold:
                best_K = mid
                best_adv = adv_try
                hi = mid
            else:
                lo = mid + 1

        if best_K < K_count:
            n_improved += 1
            total_K_old += K_count
            total_K_new += best_K
            total_K_saved += (K_count - best_K)
            # Store improved adv in output cache
            new_adv_b64 = encode_png_fast(best_adv)
            out_cache[key] = (new_adv_b64, true_label, best_K, 0)
            elapsed = time.time() - t_start
            print(
                f"  [{idx+1:>3d}/{len(items)}] {manifest_item['filename'][:40]:<40s} "
                f"K: {K_count:>5d} → {best_K:>5d}  (-{100*(K_count-best_K)/K_count:.0f}%)  "
                f"label={true_label[:20]:<20s}  elapsed={elapsed:.0f}s",
                flush=True,
            )

    # Save output cache
    if out_cache:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        tmp = args.out + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(out_cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, args.out)

    elapsed = time.time() - t_start
    print()
    print("=" * 80)
    print(f"DONE in {elapsed:.0f}s")
    print(f"  eligible (K > {args.k_threshold}): {n_eligible}")
    print(f"  attempted:                          {n_attempted}")
    print(f"  improved:                           {n_improved}")
    if n_improved > 0:
        print(f"  K reduction: {total_K_old} → {total_K_new}  (avg {(total_K_old-total_K_new)/n_improved:.0f}/entry, -{100*total_K_saved/total_K_old:.0f}%)")
    print(f"  output cache: {os.path.abspath(args.out)} ({len(out_cache)} entries)")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
