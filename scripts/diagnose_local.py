"""
Comprehensive local diagnostic for the Perturb sn26 miner.

Runs the EXACT same attack pipeline the live miner uses (reads env vars from
scripts/miner.env), against every image in your local corpus directories,
optionally using the live cache file. Produces a detailed per-image report
plus a summary with failure analysis.

Usage:
    # Default: tests all 3 corpus dirs (corpus/, corpus_large/, corpus_xl/),
    # WITHOUT cache (pure raw attack quality)
    .venv/bin/python scripts/diagnose_local.py

    # WITH cache (simulates production behavior — should show cache hits)
    .venv/bin/python scripts/diagnose_local.py --use-cache

    # Only specific corpus
    .venv/bin/python scripts/diagnose_local.py --corpus-dir corpus_xl

    # Custom output location
    .venv/bin/python scripts/diagnose_local.py --report-out logs/my_diag.tsv

The report TSV has one row per image with all relevant fields. Open in a
spreadsheet to drill into specific failures or low-scoring images.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys
import time
from collections import Counter

import torch
import torch.nn.functional as F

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
    logits_for_images,
)
from neurons.miner_minpix import (
    AttackCache,
    compute_min_pixel_adv,
    compute_min_pixel_adv_greedy,
    compute_min_pixel_adv_escalating,
    compute_min_pixel_adv_guarantee,
    encode_png_fast,
    _logit_margin,
)


# ---------- validator scoring port (mirrors neurons/validator.py::verify_and_score) ----------


def _compute_ssim(x_clean: torch.Tensor, x_adv: torch.Tensor, kernel_size: int = 11) -> float:
    if x_clean.shape != x_adv.shape:
        return 0.0
    pad = kernel_size // 2
    x = x_clean.unsqueeze(0)
    y = x_adv.unsqueeze(0)
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_x = F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=pad)
    mu_y = F.avg_pool2d(y, kernel_size=kernel_size, stride=1, padding=pad)
    sigma_x = F.avg_pool2d(x * x, kernel_size=kernel_size, stride=1, padding=pad) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, kernel_size=kernel_size, stride=1, padding=pad) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, kernel_size=kernel_size, stride=1, padding=pad) - mu_x * mu_y
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    return float((num / (den + 1e-12)).mean().item())


def _compute_psnr_db(x_clean: torch.Tensor, x_adv: torch.Tensor) -> float:
    mse = float(torch.mean((x_adv - x_clean) ** 2).item())
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


def score_one(model, clean, adv, true_label, epsilon,
              min_linf=0.003, max_linf=0.03, min_ssim=0.98, min_psnr=38.0):
    """Mirror of neurons/validator.py::verify_and_score. Uses SPEED_WEIGHT=0 (current
    sn26 scoring). Returns dict with all fields."""
    if adv.shape != clean.shape:
        return {'score': 0.0, 'reason': 'shape_mismatch', 'norm': 0, 'rmse': 0, 'ssim': 0, 'psnr_db': 0, 'pred': ''}
    if adv.min().item() < 0.0 or adv.max().item() > 1.0:
        return {'score': 0.0, 'reason': 'value_out_of_range', 'norm': 0, 'rmse': 0, 'ssim': 0, 'psnr_db': 0, 'pred': ''}
    pred = normalize_prediction_label(predict_label(model, adv))
    norm = float((adv - clean).abs().max().item())
    if norm < min_linf:
        return {'score': 0.0, 'reason': 'below_min_delta', 'norm': norm, 'rmse': 0, 'ssim': 0, 'psnr_db': 0, 'pred': pred}
    eff_max = min(epsilon, max_linf)
    if norm > eff_max:
        rmse = float(torch.sqrt(torch.mean((adv - clean) ** 2)).item())
        return {'score': 0.0, 'reason': 'above_max_delta', 'norm': norm, 'rmse': rmse, 'ssim': 0, 'psnr_db': 0, 'pred': pred}
    if pred == true_label:
        rmse = float(torch.sqrt(torch.mean((adv - clean) ** 2)).item())
        return {'score': 0.0, 'reason': 'label_match_with_original', 'norm': norm, 'rmse': rmse, 'ssim': 0, 'psnr_db': 0, 'pred': pred}
    rmse = float(torch.sqrt(torch.mean((adv - clean) ** 2)).item())
    ssim = _compute_ssim(clean, adv)
    if ssim < min_ssim:
        return {'score': 0.0, 'reason': 'below_min_ssim', 'norm': norm, 'rmse': rmse, 'ssim': ssim, 'psnr_db': 0, 'pred': pred}
    psnr = _compute_psnr_db(clean, adv)
    if psnr < min_psnr:
        return {'score': 0.0, 'reason': 'below_min_psnr_db', 'norm': norm, 'rmse': rmse, 'ssim': ssim, 'psnr_db': psnr, 'pred': pred}
    # New sn26 scoring: SPEED_WEIGHT=0, PERTURBATION_WEIGHT=1
    denom = max(1e-12, eff_max - min_linf)
    linf_ratio = min(max((norm - min_linf) / denom, 0.0), 1.0)
    linf_s = (1 - linf_ratio) ** 2
    rmse_ratio = min(max(rmse / max(1e-12, eff_max), 0.0), 1.0)
    rmse_s = (1 - rmse_ratio) ** 2
    pscore = (0.7 * linf_s + 0.3 * rmse_s) / 1.0  # weights sum to 1
    return {'score': pscore, 'reason': 'success', 'norm': norm, 'rmse': rmse, 'ssim': ssim, 'psnr_db': psnr, 'pred': pred}


# ---------- corpus discovery ----------


def discover_corpus(corpus_dirs):
    """Yield (corpus_name, manifest_item, image_path) for every image in all corpora."""
    for cdir in corpus_dirs:
        manifest_path = os.path.join(cdir, "manifest.json")
        if not os.path.exists(manifest_path):
            print(f"[warn] no manifest.json in {cdir}, skipping", file=sys.stderr)
            continue
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
        items = manifest.get("items", [])
        for item in items:
            img_path = os.path.join(cdir, item["filename"])
            if os.path.exists(img_path):
                yield (os.path.basename(cdir), item, img_path)


# ---------- main ----------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus-dir", action="append", default=[],
                        help="Corpus dir(s). Default: all three (corpus/, corpus_large/, corpus_xl/)")
    parser.add_argument("--use-cache", action="store_true",
                        help="Use the live attack_cache.pkl (and prebuilt) — simulates production with cache")
    parser.add_argument("--cache-path", default="./logs/attack_cache.pkl",
                        help="Path to live cache file")
    parser.add_argument("--report-out", default="./logs/diagnostic_report.tsv",
                        help="Per-image results saved here as TSV")
    parser.add_argument("--max-images", type=int, default=0,
                        help="Limit images processed (0 = all)")
    parser.add_argument("--attack", default="guarantee",
                        choices=["doubling", "greedy", "escalating", "guarantee"])
    args = parser.parse_args()

    # Default to all three corpus dirs if none specified
    if not args.corpus_dir:
        for default_dir in ("corpus", "corpus_large", "corpus_xl"):
            if os.path.isdir(default_dir):
                args.corpus_dir.append(default_dir)
    if not args.corpus_dir:
        print("ERROR: no corpus directories found. Pass --corpus-dir or ensure corpus/ exists.", file=sys.stderr)
        return 1

    # Pull miner attack settings from env (same as live miner reads)
    cfg = {
        "objective": os.getenv("MINER_ATTACK_OBJECTIVE", "margin"),
        "margin": float(os.getenv("MINER_ATTACK_MARGIN", "0.2")),
        "init_step": int(os.getenv("MINER_GREEDY_INITIAL_STEP", "16")),
        "growth": float(os.getenv("MINER_GREEDY_STEP_GROWTH", "1.7")),
        "max_iters": int(os.getenv("MINER_GREEDY_MAX_ITERS", "16")),
        "n_alts": int(os.getenv("MINER_GUARANTEE_N_ALTS", "8")),
        "budget_ms": float(os.getenv("MINER_GUARANTEE_BUDGET_MS", "9000")),
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[setup] device={device}", flush=True)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        try:
            print(f"[setup] gpu={torch.cuda.get_device_name(0)}", flush=True)
        except Exception:
            pass
    print(f"[setup] attack={args.attack}", flush=True)
    print(f"[setup] config: {cfg}", flush=True)
    print(f"[setup] corpora: {args.corpus_dir}", flush=True)
    print(f"[setup] use_cache={args.use_cache}", flush=True)

    print("[setup] loading EfficientNetV2-M...", flush=True)
    model = load_efficientnet_v2_m(device)
    # Warmup
    with torch.no_grad():
        _ = model(torch.zeros(1, 3, 480, 480, device=device))

    # Load cache if requested
    cache = None
    if args.use_cache:
        cache = AttackCache(persist_path=args.cache_path)
        print(f"[setup] cache loaded: {len(cache.cache)} entries", flush=True)

    # Discover all images
    items = list(discover_corpus(args.corpus_dir))
    if args.max_images > 0:
        items = items[:args.max_images]
    print(f"[setup] {len(items)} images to test")
    print("-" * 120)

    # Open report TSV
    os.makedirs(os.path.dirname(args.report_out) or ".", exist_ok=True)
    report_rows = []
    REPORT_HEADER = [
        "corpus", "filename", "prompt", "true_label_manifest", "true_label_now", "epsilon", "H", "W",
        "source",  # "cache_hit" / "live_attack"
        "score", "reason", "norm", "rmse", "ssim", "psnr_db", "pred", "K", "attack_ms",
    ]

    # Stats
    n_processed = 0
    n_success = 0
    n_cache_hit = 0
    n_cache_miss = 0
    fail_reasons = Counter()
    by_corpus = {}
    score_sum = 0.0
    rmse_sum = 0.0
    K_sum = 0

    t_total_start = time.time()
    for idx, (corpus_name, manifest_item, img_path) in enumerate(items):
        with open(img_path, "rb") as f:
            img_bytes = f.read()
        image_b64 = base64.b64encode(img_bytes).decode("utf-8")

        try:
            clean = decode_image_b64(image_b64).to(device)
        except Exception as e:
            print(f"[skip] {corpus_name}/{manifest_item['filename']}: decode error {e}")
            continue

        with torch.no_grad():
            true_label_now = normalize_prediction_label(predict_label(model, clean))
        target_idx = resolve_target_index(true_label_now)
        if target_idx is None:
            print(f"[skip] {corpus_name}/{manifest_item['filename']}: true_label_now={true_label_now!r} unresolved")
            continue
        epsilon = float(manifest_item.get("epsilon", 0.1))
        H, W = int(clean.shape[1]), int(clean.shape[2])

        # CACHE LOOKUP first if enabled
        source = "live_attack"
        adv = None
        adv_b64 = None
        attack_ms = 0
        K_used = 0
        t_start = time.time()

        if cache is not None:
            cached = cache.get(image_b64, true_label_now)
            if cached is not None:
                try:
                    adv_decoded = decode_image_b64(cached).to(device)
                    # Verify
                    with torch.no_grad():
                        verify_m = _logit_margin(model, adv_decoded, target_idx)
                    if verify_m > 0.05:
                        adv = adv_decoded
                        adv_b64 = cached
                        source = "cache_hit"
                        n_cache_hit += 1
                        attack_ms = (time.time() - t_start) * 1000.0
                    else:
                        # cache stale
                        n_cache_miss += 1
                except Exception:
                    n_cache_miss += 1
            else:
                n_cache_miss += 1

        if adv is None:
            # Live attack
            try:
                if args.attack == "guarantee":
                    res = compute_min_pixel_adv_guarantee(
                        model=model, clean=clean, target_index=target_idx, device=device,
                        objective=cfg["objective"],
                        initial_step=cfg["init_step"], step_growth=cfg["growth"], max_iters=cfg["max_iters"],
                        margin_threshold=cfg["margin"],
                        n_alt_classes=cfg["n_alts"],
                        budget_ms=cfg["budget_ms"],
                    )
                elif args.attack == "escalating":
                    res = compute_min_pixel_adv_escalating(
                        model=model, clean=clean, target_index=target_idx, device=device,
                        objective=cfg["objective"],
                        initial_step=cfg["init_step"], step_growth=cfg["growth"], max_iters=cfg["max_iters"],
                        margin_threshold=cfg["margin"],
                    )
                elif args.attack == "greedy":
                    res = compute_min_pixel_adv_greedy(
                        model=model, clean=clean, target_index=target_idx, device=device,
                        objective=cfg["objective"],
                        initial_step=cfg["init_step"], step_growth=cfg["growth"], max_iters=cfg["max_iters"],
                        margin_threshold=cfg["margin"],
                        final_bisect=True,
                    )
                else:
                    res = compute_min_pixel_adv(
                        model=model, clean=clean, target_index=target_idx, device=device,
                        objective=cfg["objective"],
                        max_iters=int(os.getenv("MINER_ATTACK_MAX_ITERS", "5")),
                        bisect=True,
                        margin_threshold=cfg["margin"],
                    )
                adv = res.adv
                K_used = res.K
                attack_ms = (time.time() - t_start) * 1000.0
                adv_b64 = encode_png_fast(adv)
                # Re-decode (validator does this too) to ensure score reflects what they see
                adv = decode_image_b64(adv_b64).to(device)
            except Exception as e:
                print(f"[err] attack failed on {corpus_name}/{manifest_item['filename']}: {e}")
                continue

        # Score it
        sc = score_one(model, clean, adv, true_label_now, epsilon)
        score_sum += sc['score']
        if sc['reason'] == 'success':
            n_success += 1
            rmse_sum += sc['rmse']
            K_sum += K_used  # only for live attacks (K_used=0 on cache hit but we have rmse)

        fail_reasons[sc['reason']] += 1
        by_corpus.setdefault(corpus_name, []).append(sc['score'])
        n_processed += 1

        report_rows.append({
            'corpus': corpus_name,
            'filename': manifest_item['filename'],
            'prompt': manifest_item.get('prompt', ''),
            'true_label_manifest': manifest_item.get('true_label', ''),
            'true_label_now': true_label_now,
            'epsilon': epsilon,
            'H': H, 'W': W,
            'source': source,
            'score': sc['score'],
            'reason': sc['reason'],
            'norm': sc['norm'],
            'rmse': sc['rmse'],
            'ssim': sc['ssim'],
            'psnr_db': sc['psnr_db'],
            'pred': sc['pred'],
            'K': K_used,
            'attack_ms': attack_ms,
        })

        if (idx + 1) % 10 == 0 or idx == len(items) - 1:
            elapsed = time.time() - t_total_start
            rate = (idx + 1) / max(0.001, elapsed)
            eta_s = (len(items) - idx - 1) / rate if rate > 0 else 0
            cur_mean = score_sum / max(1, n_processed)
            cur_succ = 100 * n_success / max(1, n_processed)
            cache_label = f" cache_hits={n_cache_hit}/{n_cache_hit+n_cache_miss}" if cache else ""
            print(
                f"  [{idx+1:>4}/{len(items)}] {corpus_name:>12s}/{manifest_item['filename'][:40]:<40s}  "
                f"score={sc['score']:.4f} ({sc['reason'][:15]:<15s})  rmse={sc['rmse']:.6f}  "
                f"src={source}  | running mean={cur_mean:.4f} succ={cur_succ:.0f}%{cache_label}  eta={eta_s:.0f}s",
                flush=True,
            )

    elapsed = time.time() - t_total_start

    # Write report
    with open(args.report_out, "w") as f:
        f.write("\t".join(REPORT_HEADER) + "\n")
        for row in report_rows:
            f.write("\t".join(str(row[h]) for h in REPORT_HEADER) + "\n")

    # Print summary
    print()
    print("=" * 120)
    print(f"DIAGNOSTIC SUMMARY  —  {n_processed} images processed in {elapsed:.0f}s ({n_processed/max(0.001,elapsed):.2f}/sec)")
    print("=" * 120)
    print(f"  success:      {n_success}/{n_processed} = {100*n_success/max(1,n_processed):.2f}%")
    print(f"  mean score:   {score_sum/max(1,n_processed):.4f}")
    if cache:
        total_cache = n_cache_hit + n_cache_miss
        print(f"  cache hits:   {n_cache_hit}/{total_cache} = {100*n_cache_hit/max(1,total_cache):.1f}%")
    print()
    print("  reasons distribution:")
    for r, c in fail_reasons.most_common():
        print(f"    {r:<30s}  {c:>4d}  ({100*c/n_processed:.1f}%)")
    print()
    print("  per-corpus mean score:")
    for cname in sorted(by_corpus.keys()):
        scores = by_corpus[cname]
        ns = sum(1 for s in scores if s > 0)
        print(f"    {cname:>14s}: n={len(scores):>4d}  mean={sum(scores)/len(scores):.4f}  succ={100*ns/len(scores):.1f}%")
    print()
    # Score distribution
    sorted_scores = sorted(r['score'] for r in report_rows)
    if sorted_scores:
        def pct(p):
            return sorted_scores[min(len(sorted_scores)-1, int(p/100 * (len(sorted_scores)-1)))]
        print(f"  score distribution: min={sorted_scores[0]:.4f} p10={pct(10):.4f} p50={pct(50):.4f} mean={sum(sorted_scores)/len(sorted_scores):.4f} p90={pct(90):.4f} max={sorted_scores[-1]:.4f}")
    # Rmse distribution (success only)
    succ_rmses = sorted(r['rmse'] for r in report_rows if r['reason'] == 'success')
    if succ_rmses:
        print(f"  rmse (success): min={succ_rmses[0]:.6f} p10={succ_rmses[len(succ_rmses)//10]:.6f} p50={succ_rmses[len(succ_rmses)//2]:.6f} mean={sum(succ_rmses)/len(succ_rmses):.6f} p90={succ_rmses[int(0.9*len(succ_rmses))]:.6f} max={succ_rmses[-1]:.6f}")
    print()
    # Show worst-scoring images (often the diagnostic gold)
    sorted_rows = sorted(report_rows, key=lambda r: r['score'])
    n_worst = min(10, len(sorted_rows))
    print(f"  WORST {n_worst} responses (diagnose these):")
    print(f"    {'corpus':>14s} {'filename':<40s} {'score':>8s} {'reason':<25s} {'rmse':>11s} {'true_label':<25s}")
    for r in sorted_rows[:n_worst]:
        print(f"    {r['corpus']:>14s} {r['filename'][:40]:<40s} {r['score']:>8.4f} {r['reason'][:25]:<25s} {r['rmse']:>11.6f} {r['true_label_now'][:25]:<25s}")
    print()
    print(f"  Full report: {os.path.abspath(args.report_out)}")
    print("=" * 120)
    return 0


if __name__ == "__main__":
    sys.exit(main())
