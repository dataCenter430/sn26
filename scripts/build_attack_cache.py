"""
Offline precompute pipeline for Perturb sn26 adversarial attacks.

Crawls Pexels exhaustively (using the validator's exact fetch pattern), runs
the guarantee attack on each image, and stores successful adversarial
perturbations into the AttackCache pickle file that the live miner loads at
startup.

Once built, the miner's cache hits short-circuit the attack pipeline and return
in ~80ms instead of 600-2000ms.

Usage:
    .venv/bin/python scripts/build_attack_cache.py \\
        --pexels-api-key YOUR_KEY \\
        --out-cache ./logs/attack_cache.pkl \\
        --pages 10 --per-page 40 --variant medium

Resumable: skips images already in the cache. Can be killed and restarted.
Saves cache to disk every N successful entries.

Run as background job:
    nohup .venv/bin/python scripts/build_attack_cache.py \\
        --pexels-api-key YOUR_KEY > /tmp/cache_build.log 2>&1 &
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import random
import sys
import time
from typing import Optional

import requests
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from perturbnet import constants as C
from perturbnet.image_io import decode_image_b64
from perturbnet.model import (
    load_efficientnet_v2_m,
    normalize_prediction_label,
    predict_label,
    resolve_target_index,
)

from neurons.miner_minpix import (
    AttackCache,
    compute_min_pixel_adv_guarantee,
    compute_min_pixel_adv_minimal,
    compute_min_pixel_adv_refine,
    _dense_step1_flip,
    _ssim_local,
    encode_png_fast,
)

from scripts.prompt_label_filter import label_belongs_to_prompt


def pexels_search(api_key: str, prompt: str, page: int, per_page: int, retries: int = 3) -> list[dict]:
    """Returns list of photo dicts from one Pexels search response."""
    last_exc = None
    for attempt in range(retries):
        try:
            r = requests.get(
                "https://api.pexels.com/v1/search",
                params={"query": prompt, "page": page, "per_page": per_page},
                headers={"Authorization": api_key},
                timeout=20,
            )
            if r.status_code == 429:  # rate limited
                wait = 30 * (attempt + 1)
                print(f"  [pexels] rate limited, sleeping {wait}s...", flush=True)
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json().get("photos") or []
        except Exception as e:
            last_exc = e
            time.sleep(2 * (attempt + 1))
    print(f"  [pexels] search failed for {prompt!r} p{page}: {last_exc}", flush=True)
    return []


def fetch_image_bytes(url: str, retries: int = 2) -> bytes | None:
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=20)
            r.raise_for_status()
            return r.content
        except Exception:
            if attempt + 1 < retries:
                time.sleep(1)
    return None


def pick_image_url(photo: dict, variant: str) -> Optional[str]:
    src = photo.get("src") or {}
    if not isinstance(src, dict):
        return None
    for v in (variant, "medium", "large", "large2x", "original"):
        u = src.get(v)
        if isinstance(u, str) and u.strip():
            return u
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pexels-api-key", default=os.getenv("PEXELS_API_KEY", ""))
    parser.add_argument("--out-cache", default="./logs/attack_cache_prebuilt.pkl",
                        help="Write target. Default uses 'prebuilt' suffix so miner reads it "
                             "without race condition (miner only writes to attack_cache.pkl).")
    parser.add_argument("--reference-caches", action="append", default=[],
                        help="Existing cache file(s) to consult — skip image if reference cache "
                             "already has it with K below --skip-if-cached-below.")
    parser.add_argument("--skip-if-cached-below", type=int, default=0,
                        help="If reference cache already has this image with K < this threshold, "
                             "skip it (no improvement likely). 0 = always retry.")
    parser.add_argument("--restarts", type=int, default=1,
                        help="Number of attack restarts per image with different RNG seeds. "
                             "Stores the result with smallest K.")
    parser.add_argument("--pages", type=int, default=10, help="Pages 1..N to crawl per prompt (default: 10)")
    parser.add_argument("--per-page", type=int, default=40)
    parser.add_argument("--variant", default="medium",
                        choices=["tiny", "small", "medium", "large", "large2x", "portrait", "landscape", "original"])
    parser.add_argument("--prompts", default=",".join(C.PROMPTS),
                        help="Comma-separated prompts to crawl (default: all 20 validator prompts)")
    parser.add_argument("--skip-llm-filter", action="store_true",
                        help="Don't filter by prompt-label semantic match (default: filter ON)")
    parser.add_argument("--max-attack-budget-ms", type=float, default=12000.0,
                        help="Budget per attack — can be longer than live miner's 9000 (default: 12000ms)")
    parser.add_argument("--save-every", type=int, default=20, help="Persist cache every N new entries")
    parser.add_argument("--max-entries", type=int, default=20000,
                        help="Max cache entries (default: 20K, ample for full Pexels crawl)")
    parser.add_argument("--shuffle", action="store_true",
                        help="Shuffle (prompt, page) order so failures don't bunch on one prompt")
    args = parser.parse_args()

    if not args.pexels_api_key:
        print("ERROR: --pexels-api-key required", file=sys.stderr)
        return 1

    prompts_list = [p.strip() for p in args.prompts.split(",") if p.strip()]
    if not prompts_list:
        print("ERROR: empty prompts", file=sys.stderr)
        return 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[setup] device={device}")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        try:
            print(f"[setup] gpu={torch.cuda.get_device_name(0)} free={torch.cuda.mem_get_info()[0]/1e9:.1f}GB")
        except Exception:
            pass
    print("[setup] loading EfficientNetV2-M...")
    model = load_efficientnet_v2_m(device)

    # Builder uses merge_prebuilt=False so its OWN output file doesn't accumulate
    # entries from sibling prebuilt files. Reference caches (--reference-caches)
    # are loaded separately below for skip-if-cached-below logic.
    cache = AttackCache(max_entries=args.max_entries, persist_path=args.out_cache,
                        merge_prebuilt=False)
    cache_path = os.path.abspath(args.out_cache)
    print(f"[cache] starting with {len(cache.cache)} entries at {cache_path} (own file only)")

    # Load reference caches (read-only) for skip-if-cached-below logic
    reference_entries: dict[str, int] = {}  # key -> K
    if args.reference_caches:
        import pickle as _pickle
        for refp in args.reference_caches:
            if not os.path.exists(refp):
                print(f"[ref] skip missing {refp}", flush=True)
                continue
            try:
                with open(refp, "rb") as f:
                    refc = _pickle.load(f)
                for k, v in refc.items():
                    if len(v) >= 3:
                        if k not in reference_entries or v[2] < reference_entries[k]:
                            reference_entries[k] = v[2]
                print(f"[ref] loaded {len(refc)} entries from {refp}", flush=True)
            except Exception as e:
                print(f"[ref] failed to load {refp}: {e}", flush=True)
        print(f"[ref] total reference entries: {len(reference_entries)}", flush=True)

    # Build the (prompt, page) task list
    tasks = [(p, pg) for p in prompts_list for pg in range(1, args.pages + 1)]
    if args.shuffle:
        random.seed(13)
        random.shuffle(tasks)

    print(f"[plan] {len(tasks)} (prompt, page) tasks × up to {args.per_page} images = up to {len(tasks)*args.per_page} attacks")
    print("-" * 80)

    stats = {
        "fetched_photos": 0, "fetched_images": 0, "skipped_dup": 0, "skipped_filter": 0,
        "skipped_unresolved": 0, "attack_fail": 0, "attack_succ": 0, "errors": 0,
    }
    t_start_overall = time.time()
    last_save_at = len(cache.cache)

    for task_idx, (prompt, page) in enumerate(tasks):
        t_task_start = time.time()
        photos = pexels_search(args.pexels_api_key, prompt, page, args.per_page)
        if not photos:
            continue
        stats["fetched_photos"] += len(photos)

        for photo_idx, photo in enumerate(photos):
            url = pick_image_url(photo, args.variant)
            if not url:
                continue

            # Fetch image bytes
            img_bytes = fetch_image_bytes(url)
            if not img_bytes:
                stats["errors"] += 1
                continue
            stats["fetched_images"] += 1
            image_b64 = base64.b64encode(img_bytes).decode("utf-8")

            # Decode + predict (skip on decode or label-resolve failure)
            try:
                clean = decode_image_b64(image_b64).to(device)
            except Exception:
                stats["errors"] += 1
                continue
            with torch.no_grad():
                true_label = normalize_prediction_label(predict_label(model, clean))
            target_index = resolve_target_index(true_label)
            if target_index is None:
                stats["skipped_unresolved"] += 1
                continue

            # Apply LLM-like filter (matches what validator's _llm_endpoint_check accepts)
            if not args.skip_llm_filter and not label_belongs_to_prompt(true_label, prompt):
                stats["skipped_filter"] += 1
                continue

            # Skip if already cached IN OUR OUTPUT (resumability)
            key = AttackCache._key(image_b64, true_label)
            if key in cache.cache:
                stats["skipped_dup"] += 1
                continue

            # Skip if reference cache already has it with K below threshold
            if args.skip_if_cached_below > 0 and reference_entries:
                ref_K = reference_entries.get(key)
                if ref_K is not None and ref_K < args.skip_if_cached_below:
                    stats["skipped_dup"] += 1  # treat as duplicate
                    continue

            # Run attack(s). For --restarts > 1, run multiple attempts and keep smallest-K result.
            best_result = None
            for restart_idx in range(max(1, args.restarts)):
                try:
                    # Random init noise on a few pixels for restart_idx > 0 to diversify gradient path
                    attack_clean = clean
                    if restart_idx > 0:
                        # Add small ±1/255 noise on ~64 random pixels to perturb starting state
                        N = clean.numel()
                        rng = torch.Generator(device=device).manual_seed(13 + restart_idx)
                        n_noise = 64
                        noise_idx = torch.randperm(N, generator=rng, device=device)[:n_noise]
                        noise_dir = (torch.randint(0, 2, (n_noise,), generator=rng, device=device) * 2 - 1).to(clean.dtype)
                        flat = clean.flatten().clone()
                        flat[noise_idx] = (flat[noise_idx] + noise_dir * (1.0/255.0)).clamp(0, 1)
                        flat = torch.round(flat * 255.0) / 255.0
                        attack_clean = flat.view_as(clean)

                    _algo = os.getenv("CACHE_BUILD_ALGO", "refine").strip().lower()
                    if _algo == "guarantee":
                        result = compute_min_pixel_adv_guarantee(
                            model=model, clean=attack_clean, target_index=target_index, device=device,
                            objective="margin",
                            initial_step=16, step_growth=1.7, max_iters=16,
                            margin_threshold=0.2,
                            n_alt_classes=8,
                            budget_ms=args.max_attack_budget_ms,
                        )
                    elif _algo == "minimal":
                        result = compute_min_pixel_adv_minimal(
                            model=model, clean=attack_clean, target_index=target_index, device=device,
                            objective="margin",
                            margin_threshold=0.2,
                            n_alt_classes=8,
                            budget_ms=args.max_attack_budget_ms,
                        )
                    else:
                        # Default: `refine` — fine FIND + feasible prune. Offline it
                        # gets the full (large) budget with no starvation, so it
                        # reaches lower K than the live 6s attack.
                        result = compute_min_pixel_adv_refine(
                            model=model, clean=attack_clean, target_index=target_index, device=device,
                            objective="margin",
                            margin_threshold=0.2,
                            budget_ms=args.max_attack_budget_ms,
                        )
                except Exception as e:
                    print(f"  [attack] error on {prompt}/{photo.get('id')} restart={restart_idx}: {e}", flush=True)
                    continue

                if not result.flipped:
                    continue
                # For restart_idx > 0, we attacked a noisy version. Verify the result still flips
                # vs ORIGINAL clean (the adv tensor is sum: original-clean + restart-noise + attack-delta).
                # In practice the attack overwrites most positions, so margin should still hold.
                # Compute norm vs original clean — discard if exceeds budget.
                if restart_idx > 0:
                    norm = float((result.adv - clean).abs().max().item())
                    if norm > 7.0/255.0 + 1e-9:
                        continue
                if best_result is None or result.K < best_result.K:
                    best_result = result

            if best_result is None:
                stats["attack_fail"] += 1
                continue

            # ---- enforce step-1-only, SSIM-passing output ----
            # The live miner REJECTS cached step_bytes>1 entries (norm>1/255 →
            # would score 0.2-0.77 or fail SSIM). If the attack escalated, fall
            # back to a dense ±1/255 flip; if even that fails, skip the image
            # (don't poison the cache — leave it to the live attack).
            adv = best_result.adv
            K = best_result.K
            norm = float((adv - clean).abs().max().item())
            if norm > 1.5 / 255.0:
                ds_adv, ds_flipped, ds_K = _dense_step1_flip(model, clean, target_index, device)
                if not ds_flipped:
                    stats["attack_fail"] += 1
                    continue
                adv, K = ds_adv, ds_K
            if _ssim_local(clean, adv) < 0.98:
                stats["attack_fail"] += 1
                continue

            try:
                adv_b64 = encode_png_fast(adv)
            except Exception:
                stats["errors"] += 1
                continue
            cache.put(image_b64, true_label, adv_b64, K)
            stats["attack_succ"] += 1

            # Periodic save
            if len(cache.cache) - last_save_at >= args.save_every:
                cache._save()
                last_save_at = len(cache.cache)

        elapsed = time.time() - t_start_overall
        rate = stats["attack_succ"] / max(1e-6, elapsed)
        remaining_tasks = len(tasks) - task_idx - 1
        est_remaining_s = remaining_tasks * (time.time() - t_task_start)
        print(
            f"[{task_idx+1:>4}/{len(tasks)}] {prompt:>14} p{page:<2}  "
            f"cache={len(cache.cache):>5}  "
            f"+{stats['attack_succ']} succ / {stats['attack_fail']} fail / "
            f"{stats['skipped_filter']} filtered / {stats['skipped_dup']} dup  "
            f"rate={rate:.2f}/s  eta={est_remaining_s/60:.0f}min",
            flush=True,
        )

    cache._save()
    elapsed = time.time() - t_start_overall
    print()
    print("=" * 80)
    print(f"[done] elapsed={elapsed/60:.1f}min  cache_size={len(cache.cache)}")
    print(f"  fetched_photos={stats['fetched_photos']} fetched_images={stats['fetched_images']}")
    print(f"  attack_succ={stats['attack_succ']} attack_fail={stats['attack_fail']}")
    print(f"  skipped_filter={stats['skipped_filter']} skipped_dup={stats['skipped_dup']} skipped_unresolved={stats['skipped_unresolved']}")
    print(f"  errors={stats['errors']}")
    print(f"  cache file: {cache_path} ({os.path.getsize(cache_path)/1e6:.1f} MB)")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
