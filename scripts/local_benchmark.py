"""
Local benchmark for Perturb sn26 miner attacks.

Fetches real challenge images from Pexels using the same flow as the mainnet
validator (`validator.py::_fetch_image_for_prompt`), runs your miner's attack
locally, and scores using a faithful port of `verify_and_score`. Reports
per-challenge and aggregate stats so you can predict mainnet performance
before deploying.

The validator-observed `response_time_ms` will be ~50-150ms HIGHER than
attack_ms here because of network round-trip + dendrite serialization.

Usage:
    .venv/bin/python scripts/local_benchmark.py \\
        --pexels-api-key YOUR_KEY \\
        --n-challenges 30 \\
        --strategy minpix

    # Side-by-side comparison vs baseline PGD:
    .venv/bin/python scripts/local_benchmark.py \\
        --pexels-api-key YOUR_KEY \\
        --n-challenges 20 \\
        --strategy compare

    # Try CE objective instead of margin:
    .venv/bin/python scripts/local_benchmark.py \\
        --pexels-api-key YOUR_KEY --n-challenges 20 --objective ce
"""

from __future__ import annotations

import argparse
import base64
import math
import os
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass
from typing import Optional

import numpy as np
import json

import requests
import torch
import torch.nn.functional as F

# Make repo root importable when running from anywhere.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from perturbnet import constants as C
from perturbnet.image_io import decode_image_b64, encode_image_b64
from perturbnet.model import (
    logits_for_images,
    load_efficientnet_v2_m,
    normalize_prediction_label,
    predict_index,
    predict_label,
    resolve_target_index,
)

from neurons.miner_minpix import (
    compute_min_pixel_adv,
    compute_min_pixel_adv_greedy,
    compute_min_pixel_adv_escalating,
    compute_min_pixel_adv_with_restarts,
    compute_min_pixel_adv_guarantee,
    compute_min_pixel_adv_minimal,
    compute_min_pixel_adv_iht,
    compute_min_pixel_adv_refine,
    encode_png_fast,
)
from neurons.attack_sparsefool import (
    compute_min_pixel_adv_sparsefool,
)
from neurons.attack_sparse_cw import (
    compute_min_pixel_adv_sparse_cw,
)
from neurons.attack_offline import (
    compute_min_pixel_adv_offline,
)


# ---------- validator scoring (faithful port of validator.py::verify_and_score) ----------


def _compute_ssim(x_clean: torch.Tensor, x_adv: torch.Tensor, kernel_size: int = 11) -> float:
    if x_clean.shape != x_adv.shape:
        return 0.0
    padding = kernel_size // 2
    x = x_clean.unsqueeze(0)
    y = x_adv.unsqueeze(0)
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_x = F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=padding)
    mu_y = F.avg_pool2d(y, kernel_size=kernel_size, stride=1, padding=padding)
    sigma_x = F.avg_pool2d(x * x, kernel_size=kernel_size, stride=1, padding=padding) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, kernel_size=kernel_size, stride=1, padding=padding) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, kernel_size=kernel_size, stride=1, padding=padding) - mu_x * mu_y
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    return float((num / (den + 1e-12)).mean().item())


def _compute_psnr_db(x_clean: torch.Tensor, x_adv: torch.Tensor) -> float:
    mse = float(torch.mean((x_adv - x_clean) ** 2).item())
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


@dataclass
class ScoreReport:
    score: float
    reason: str
    norm: float
    rmse: float
    ssim: float
    psnr_db: float
    prediction: str
    response_time_ms: int


def validator_score(
    model: torch.nn.Module,
    clean: torch.Tensor,
    adv: torch.Tensor,
    true_label: str,
    epsilon: float,
    response_time_ms: int,
    *,
    min_linf_delta: float = 0.003,
    max_linf_delta: float = 0.03,
    min_ssim: float = 0.98,
    min_psnr_db: float = 38.0,
    linf_w: float = 0.7,
    rmse_w: float = 0.3,
    perturbation_w: float = 1.0,
    speed_w: float = 0.0,
    timeout_seconds: int = 10,
) -> ScoreReport:
    if adv.shape != clean.shape:
        return ScoreReport(0.0, "shape_mismatch", 0, 0, 0, 0, "", response_time_ms)
    if adv.min().item() < 0.0 or adv.max().item() > 1.0:
        return ScoreReport(0.0, "value_out_of_range", 0, 0, 0, 0, "", response_time_ms)
    try:
        prediction = normalize_prediction_label(predict_label(model, adv))
    except Exception as exc:
        return ScoreReport(0.0, f"infer_failed:{exc}", 0, 0, 0, 0, "", response_time_ms)

    norm = float((adv - clean).abs().max().item())
    if norm < min_linf_delta:
        return ScoreReport(0.0, "below_min_delta", norm, 0, 0, 0, prediction, response_time_ms)
    effective_max = min(epsilon, max_linf_delta)
    if norm > effective_max:
        rmse = float(torch.sqrt(torch.mean((adv - clean) ** 2)).item())
        return ScoreReport(0.0, "above_max_delta", norm, rmse, 0, 0, prediction, response_time_ms)
    if prediction == true_label:
        rmse = float(torch.sqrt(torch.mean((adv - clean) ** 2)).item())
        return ScoreReport(0.0, "label_match_with_original", norm, rmse, 0, 0, prediction, response_time_ms)

    rmse = float(torch.sqrt(torch.mean((adv - clean) ** 2)).item())
    ssim = _compute_ssim(clean, adv)
    if ssim < min_ssim:
        return ScoreReport(0.0, "below_min_ssim", norm, rmse, ssim, 0, prediction, response_time_ms)
    psnr_db = _compute_psnr_db(clean, adv)
    if min_psnr_db > 0.0 and psnr_db < min_psnr_db:
        return ScoreReport(0.0, "below_min_psnr_db", norm, rmse, ssim, psnr_db, prediction, response_time_ms)

    denom = max(1e-12, effective_max - min_linf_delta)
    linf_ratio = min(max((norm - min_linf_delta) / denom, 0.0), 1.0)
    linf_score = (1.0 - linf_ratio) ** 2
    rmse_ratio = min(max(rmse / max(1e-12, effective_max), 0.0), 1.0)
    rmse_score = (1.0 - rmse_ratio) ** 2
    total_w = linf_w + rmse_w
    pscore = (linf_w * linf_score + rmse_w * rmse_score) / total_w
    sscore = 1.0 - min(response_time_ms / (timeout_seconds * 1000.0), 1.0)
    score = perturbation_w * pscore + speed_w * sscore
    return ScoreReport(score, "success", norm, rmse, ssim, psnr_db, prediction, response_time_ms)


# ---------- Pexels (mirrors validator.py::_fetch_image_for_prompt) ----------


def fetch_pexels_image(
    api_key: str,
    prompt: str,
    *,
    variant: str,
    per_page: int,
    page_span: int,
    rng: random.Random,
) -> bytes:
    params = {
        "query": prompt,
        "page": rng.randint(1, page_span),
        "per_page": per_page,
    }
    response = requests.get(
        "https://api.pexels.com/v1/search",
        params=params,
        headers={"Authorization": api_key},
        timeout=15,
    )
    response.raise_for_status()
    data = response.json()
    photos = data.get("photos") if isinstance(data, dict) else None
    if not isinstance(photos, list) or not photos:
        raise ValueError(f"no photos for prompt={prompt!r}")
    photo = photos[rng.randrange(len(photos))]
    src = photo.get("src", {}) if isinstance(photo, dict) else {}
    if not isinstance(src, dict):
        src = {}
    url = (
        src.get(variant)
        or src.get("medium")
        or src.get("large")
        or src.get("large2x")
        or src.get("original")
    )
    if not isinstance(url, str) or not url.strip():
        raise ValueError(f"no usable image URL for variant={variant!r}")
    img_response = requests.get(url, timeout=20)
    img_response.raise_for_status()
    img_bytes = img_response.content
    if not img_bytes:
        raise ValueError("empty image bytes")
    return img_bytes


# ---------- baseline PGD attack (mirror of neurons/miner.py::forward for comparison) ----------


def baseline_pgd_attack(
    model: torch.nn.Module,
    clean: torch.Tensor,
    target_index: int,
    device: torch.device,
    epsilon: float,
    min_delta: float = 0.002,
) -> torch.Tensor:
    steps = 10
    step_size = max(epsilon / 4.0, 1.0 / 255.0)
    adv = clean.clone().detach()
    best = adv.clone()
    best_delta = 0.0
    for _ in range(steps):
        adv.requires_grad_(True)
        logits = logits_for_images(model=model, image_bchw=adv.unsqueeze(0))
        loss = F.cross_entropy(logits, torch.tensor([target_index], device=device))
        grad = torch.autograd.grad(loss, adv)[0]
        adv = adv.detach() + step_size * grad.sign()
        adv = torch.max(torch.min(adv, clean + epsilon), clean - epsilon).clamp(0.0, 1.0)
        pred = predict_index(model=model, image_chw=adv)
        delta = float((adv - clean).abs().max().item())
        if delta > best_delta:
            best = adv.clone()
            best_delta = delta
        if pred != target_index and delta >= min_delta:
            best = adv.clone()
            break
    return best


# ---------- per-challenge runner ----------


def sample_epsilon(rng: random.Random) -> float:
    # Mirrors validator._sample_epsilon: 0.06 + (seed % 1400) / 10000
    return 0.06 + rng.randint(0, 1399) / 10000.0


def _challenge_from_image_bytes(
    img_bytes: bytes,
    model: torch.nn.Module,
    device: torch.device,
) -> tuple[torch.Tensor, str, int] | None:
    """Decode bytes → clean tensor + model's own true_label (mirrors validator)."""
    image_b64 = base64.b64encode(img_bytes).decode("utf-8")
    try:
        clean = decode_image_b64(image_b64).to(device)
    except Exception:
        return None
    with torch.no_grad():
        true_label = normalize_prediction_label(predict_label(model, clean))
    target_index = resolve_target_index(true_label)
    if target_index is None:
        return None
    return clean, true_label, int(target_index)


def _run_attack_on_challenge(
    *,
    strat: str,
    attack_algo: str,
    model: torch.nn.Module,
    clean: torch.Tensor,
    target_index: int,
    true_label: str,
    epsilon: float,
    device: torch.device,
    objective: str,
    max_iters: int,
    bisect: bool,
    margin_threshold: float,
    greedy_initial_step: int,
    greedy_step_growth: float,
    greedy_max_iters: int,
    network_latency_ms: int = 0,
) -> dict:
    t_attack = time.perf_counter()
    if strat == "minpix":
        if attack_algo == "greedy":
            res = compute_min_pixel_adv_greedy(
                model=model, clean=clean, target_index=target_index, device=device,
                objective=objective,
                initial_step=greedy_initial_step,
                step_growth=greedy_step_growth,
                max_iters=greedy_max_iters,
                margin_threshold=margin_threshold,
                final_bisect=bisect,
            )
        elif attack_algo == "escalating":
            res = compute_min_pixel_adv_escalating(
                model=model, clean=clean, target_index=target_index, device=device,
                objective=objective,
                initial_step=greedy_initial_step,
                step_growth=greedy_step_growth,
                max_iters=greedy_max_iters,
                margin_threshold=margin_threshold,
            )
        elif attack_algo == "escalating_restart":
            res = compute_min_pixel_adv_with_restarts(
                model=model, clean=clean, target_index=target_index, device=device,
                objective=objective,
                initial_step=greedy_initial_step,
                step_growth=greedy_step_growth,
                max_iters=greedy_max_iters,
                margin_threshold=margin_threshold,
                n_restarts=3,
                restart_init_K=8,
                seed=42,
            )
        elif attack_algo == "guarantee":
            res = compute_min_pixel_adv_guarantee(
                model=model, clean=clean, target_index=target_index, device=device,
                objective=objective,
                initial_step=greedy_initial_step,
                step_growth=greedy_step_growth,
                max_iters=greedy_max_iters,
                margin_threshold=margin_threshold,
                n_alt_classes=8,
                budget_ms=8000.0,
            )
        elif attack_algo == "minimal":
            res = compute_min_pixel_adv_minimal(
                model=model, clean=clean, target_index=target_index, device=device,
                objective=objective,
                margin_threshold=margin_threshold,
                n_alt_classes=8,
                budget_ms=6000.0,  # match deployed MINER_GUARANTEE_BUDGET_MS
            )
        elif attack_algo == "iht":
            res = compute_min_pixel_adv_iht(
                model=model, clean=clean, target_index=target_index, device=device,
                objective=objective,
                margin_threshold=margin_threshold,
                budget_ms=6000.0,  # match deployed MINER_GUARANTEE_BUDGET_MS
            )
        elif attack_algo == "refine":
            res = compute_min_pixel_adv_refine(
                model=model, clean=clean, target_index=target_index, device=device,
                objective=objective,
                margin_threshold=margin_threshold,
                budget_ms=6000.0,  # match deployed MINER_GUARANTEE_BUDGET_MS
            )
        elif attack_algo == "sparsefool":
            res = compute_min_pixel_adv_sparsefool(
                model=model, clean=clean, target_index=target_index, device=device,
                margin_threshold=margin_threshold,
                budget_ms=6000.0,
            )
        elif attack_algo == "sparse_cw":
            res = compute_min_pixel_adv_sparse_cw(
                model=model, clean=clean, target_index=target_index, device=device,
                margin_threshold=margin_threshold,
                budget_ms=6000.0,
            )
        elif attack_algo == "offline":
            res = compute_min_pixel_adv_offline(
                model=model, clean=clean, target_index=target_index, device=device,
                margin_threshold=margin_threshold,
                budget_ms=float(os.getenv("OFFLINE_BUDGET_MS", "60000")),
            )
        else:  # doubling
            res = compute_min_pixel_adv(
                model=model, clean=clean, target_index=target_index, device=device,
                objective=objective, max_iters=max_iters, bisect=bisect,
                margin_threshold=margin_threshold,
            )
        encode_t0 = time.perf_counter()
        b64 = encode_png_fast(res.adv)
        encode_ms = (time.perf_counter() - encode_t0) * 1000.0
        adv_roundtrip = decode_image_b64(b64).to(device)
        t_attack_ms = (time.perf_counter() - t_attack) * 1000.0
        score = validator_score(
            model=model, clean=clean, adv=adv_roundtrip,
            true_label=true_label, epsilon=epsilon,
            response_time_ms=int(t_attack_ms) + int(network_latency_ms),
        )
        return {
            "K": res.K, "max_K": res.max_K, "iter": res.iter_used,
            "fwd_calls": res.forward_calls, "grad_calls": res.grad_calls,
            "attack_ms": t_attack_ms, "encode_ms": encode_ms,
            "score": score, "flipped_local": res.flipped,
        }
    elif strat == "baseline":
        adv = baseline_pgd_attack(model, clean, target_index, device, epsilon)
        encode_t0 = time.perf_counter()
        b64 = encode_image_b64(adv)
        encode_ms = (time.perf_counter() - encode_t0) * 1000.0
        adv_roundtrip = decode_image_b64(b64).to(device)
        t_attack_ms = (time.perf_counter() - t_attack) * 1000.0
        score = validator_score(
            model=model, clean=clean, adv=adv_roundtrip,
            true_label=true_label, epsilon=epsilon,
            response_time_ms=int(t_attack_ms) + int(network_latency_ms),
        )
        return {"attack_ms": t_attack_ms, "encode_ms": encode_ms, "score": score}
    return {}


def run_one_challenge(
    api_key: str,
    prompt: str,
    model: torch.nn.Module,
    device: torch.device,
    *,
    epsilon: float,
    variant: str,
    per_page: int,
    page_span: int,
    rng: random.Random,
    strategies: list[str],
    objective: str,
    max_iters: int,
    bisect: bool,
    margin_threshold: float,
    attack_algo: str = "doubling",
    greedy_initial_step: int = 16,
    greedy_step_growth: float = 2.0,
    greedy_max_iters: int = 14,
    network_latency_ms: int = 0,
) -> dict:
    t_fetch = time.perf_counter()
    try:
        img_bytes = fetch_pexels_image(
            api_key, prompt,
            variant=variant, per_page=per_page, page_span=page_span, rng=rng,
        )
    except Exception as exc:
        return {"error": f"fetch_failed: {exc}", "prompt": prompt}
    t_fetch_ms = (time.perf_counter() - t_fetch) * 1000.0

    parsed = _challenge_from_image_bytes(img_bytes, model, device)
    if parsed is None:
        return {"error": "decode_or_label_unresolved", "prompt": prompt}
    clean, true_label, target_index = parsed

    H, W = int(clean.shape[1]), int(clean.shape[2])
    result = {
        "prompt": prompt, "true_label": true_label, "epsilon": epsilon,
        "H": H, "W": W, "N": int(clean.numel()),
        "fetch_ms": t_fetch_ms, "strategies": {},
    }
    for strat in strategies:
        result["strategies"][strat] = _run_attack_on_challenge(
            strat=strat, attack_algo=attack_algo,
            model=model, clean=clean, target_index=target_index, true_label=true_label,
            epsilon=epsilon, device=device,
            objective=objective, max_iters=max_iters, bisect=bisect,
            margin_threshold=margin_threshold,
            greedy_initial_step=greedy_initial_step, greedy_step_growth=greedy_step_growth,
            greedy_max_iters=greedy_max_iters,
            network_latency_ms=network_latency_ms,
        )
    return result


def run_one_challenge_from_corpus(
    manifest_item: dict,
    corpus_dir: str,
    model: torch.nn.Module,
    device: torch.device,
    *,
    strategies: list[str],
    objective: str,
    max_iters: int,
    bisect: bool,
    margin_threshold: float,
    attack_algo: str,
    greedy_initial_step: int,
    greedy_step_growth: float,
    greedy_max_iters: int,
    network_latency_ms: int = 0,
) -> dict:
    img_path = os.path.join(corpus_dir, manifest_item["filename"])
    with open(img_path, "rb") as f:
        img_bytes = f.read()
    parsed = _challenge_from_image_bytes(img_bytes, model, device)
    if parsed is None:
        return {"error": "decode_or_label_unresolved", "prompt": manifest_item["prompt"]}
    clean, true_label, target_index = parsed
    epsilon = float(manifest_item["epsilon"])

    H, W = int(clean.shape[1]), int(clean.shape[2])
    result = {
        "prompt": manifest_item["prompt"], "true_label": true_label, "epsilon": epsilon,
        "H": H, "W": W, "N": int(clean.numel()),
        "fetch_ms": 0.0, "strategies": {},
    }
    for strat in strategies:
        result["strategies"][strat] = _run_attack_on_challenge(
            strat=strat, attack_algo=attack_algo,
            model=model, clean=clean, target_index=target_index, true_label=true_label,
            epsilon=epsilon, device=device,
            objective=objective, max_iters=max_iters, bisect=bisect,
            margin_threshold=margin_threshold,
            greedy_initial_step=greedy_initial_step, greedy_step_growth=greedy_step_growth,
            greedy_max_iters=greedy_max_iters,
        )
    return result


# ---------- main ----------


def _percentiles(values: list[float], pcts: list[int]) -> dict[int, float]:
    if not values:
        return {p: 0.0 for p in pcts}
    s = sorted(values)
    out = {}
    for p in pcts:
        idx = min(len(s) - 1, max(0, int(round(p / 100.0 * (len(s) - 1)))))
        out[p] = s[idx]
    return out


def print_strategy_summary(name: str, items: list[dict]) -> None:
    scores = [r["score"].score for r in items]
    reasons = [r["score"].reason for r in items]
    attack_ms = [r["attack_ms"] for r in items]
    encode_ms = [r["encode_ms"] for r in items]
    success = sum(1 for r in reasons if r == "success")
    pcts = _percentiles(scores, [10, 50, 90])
    ms_pcts = _percentiles(attack_ms, [50, 90])

    print(f"=== {name.upper()} ===")
    print(f"  success_rate:    {success}/{len(scores)}  ({100*success/max(1,len(scores)):.1f}%)")
    print(f"  score mean:      {sum(scores)/max(1,len(scores)):.4f}")
    print(f"  score p10/p50/p90: {pcts[10]:.4f} / {pcts[50]:.4f} / {pcts[90]:.4f}")
    if scores:
        print(f"  score min/max:   {min(scores):.4f} / {max(scores):.4f}")
    print(f"  attack_ms mean:  {sum(attack_ms)/max(1,len(attack_ms)):.0f}ms  (p50={ms_pcts[50]:.0f} p90={ms_pcts[90]:.0f})")
    print(f"  encode_ms mean:  {sum(encode_ms)/max(1,len(encode_ms)):.0f}ms")
    if any("K" in r for r in items):
        K_vals = [r["K"] for r in items if "K" in r and r["score"].reason == "success"]
        if K_vals:
            K_pcts = _percentiles([float(k) for k in K_vals], [50, 90])
            print(f"  K (success only): mean={sum(K_vals)/len(K_vals):.1f}  min={min(K_vals)}  p50={K_pcts[50]:.0f}  p90={K_pcts[90]:.0f}  max={max(K_vals)}")
        iter_vals = [r["iter"] for r in items]
        if iter_vals:
            iter_count = Counter(iter_vals)
            print(f"  iterations used: {dict(sorted(iter_count.items()))}")
    print(f"  reasons:         {dict(Counter(reasons).most_common())}")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--pexels-api-key",
        default=os.getenv("PEXELS_API_KEY", ""),
        help="Pexels API key (or set PEXELS_API_KEY env)",
    )
    parser.add_argument("--n-challenges", type=int, default=20)
    parser.add_argument(
        "--strategy",
        choices=["minpix", "baseline", "compare"],
        default="minpix",
    )
    parser.add_argument("--objective", choices=["margin", "ce"], default="margin")
    parser.add_argument("--max-iters", type=int, default=3)
    parser.add_argument("--no-bisect", action="store_true")
    parser.add_argument(
        "--margin-threshold", type=float, default=0.3,
        help="Required logit margin (runner_up - target) for flip to count as robust (default: 0.3)",
    )
    parser.add_argument(
        "--attack", choices=["doubling", "greedy", "escalating", "escalating_restart", "guarantee", "minimal", "iht", "refine", "sparsefool", "sparse_cw", "offline"], default="doubling",
        help="Attack algorithm. "
             "doubling = original baseline. "
             "greedy = iterative re-grad per commit. "
             "escalating = greedy with step_bytes=1→2→4→7. "
             "escalating_restart = escalating + random-init retries. "
             "guarantee = escalating + multi-alt-class targeted exhaustion (highest success).",
    )
    parser.add_argument("--n-restarts", type=int, default=3, help="Random restarts for escalating_restart")
    parser.add_argument("--restart-init-K", type=int, default=8, help="Random pixels to perturb per restart")
    parser.add_argument("--guarantee-n-alts", type=int, default=8, help="Top-N alt classes to try in guarantee attack")
    parser.add_argument("--guarantee-budget-ms", type=float, default=8000.0, help="Wall-time budget for guarantee attack (ms)")
    parser.add_argument(
        "--greedy-initial-step", type=int, default=16,
        help="Greedy attack: pixels committed in iter 0 (default: 16)",
    )
    parser.add_argument(
        "--greedy-step-growth", type=float, default=2.0,
        help="Greedy attack: multiplier for step size each iter (default: 2.0)",
    )
    parser.add_argument(
        "--greedy-max-iters", type=int, default=14,
        help="Greedy attack: max iterations (default: 14)",
    )
    parser.add_argument(
        "--corpus-dir", default="",
        help="Path to corpus dir created by scripts/download_corpus.py. "
             "If set, skips Pexels fetches and uses the cached images.",
    )
    parser.add_argument(
        "--network-latency-ms", type=int, default=100,
        help="Estimated network+serialization overhead between miner and validator "
             "(default: 100). Added to local attack_ms before scoring to predict mainnet rt.",
    )
    parser.add_argument(
        "--apply-llm-filter", action="store_true",
        help="Drop corpus items whose true_label doesn't pass scripts/prompt_label_filter.label_belongs_to_prompt "
             "(approximates validator's LLM rejection of off-category predictions).",
    )
    parser.add_argument(
        "--variant",
        default="medium",
        choices=["tiny", "small", "medium", "large", "large2x", "portrait", "landscape", "original"],
    )
    parser.add_argument("--per-page", type=int, default=40)
    parser.add_argument("--page-span", type=int, default=10)
    parser.add_argument(
        "--prompts",
        default=",".join(C.PROMPTS),
        help="Comma-separated prompts to sample from (default: all 20 validator prompts)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    using_corpus = bool(args.corpus_dir)
    if not using_corpus and not args.pexels_api_key:
        print("ERROR: --pexels-api-key required (or set PEXELS_API_KEY env, or use --corpus-dir)", file=sys.stderr)
        return 1

    prompts_list = [p.strip() for p in args.prompts.split(",") if p.strip()]
    if not prompts_list:
        print("ERROR: empty prompts list", file=sys.stderr)
        return 1

    manifest_items: list[dict] = []
    if using_corpus:
        manifest_path = os.path.join(args.corpus_dir, "manifest.json")
        if not os.path.exists(manifest_path):
            print(f"ERROR: manifest.json not found in {args.corpus_dir}", file=sys.stderr)
            return 1
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
        manifest_items = manifest.get("items", [])
        if not manifest_items:
            print(f"ERROR: empty manifest at {manifest_path}", file=sys.stderr)
            return 1
        if args.apply_llm_filter:
            from scripts.prompt_label_filter import label_belongs_to_prompt
            before = len(manifest_items)
            manifest_items = [it for it in manifest_items
                              if label_belongs_to_prompt(it.get("true_label", ""), it.get("prompt", ""))]
            print(f"[corpus] llm-filter dropped {before - len(manifest_items)} items "
                  f"({before} → {len(manifest_items)})")
        print(f"[corpus] loaded {len(manifest_items)} items from {args.corpus_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[setup] device={device}")
    if device.type == "cuda":
        try:
            print(f"[setup] gpu={torch.cuda.get_device_name(0)}")
        except Exception:
            pass
    print("[setup] loading EfficientNetV2-M...")
    model = load_efficientnet_v2_m(device)

    print("[setup] warming up CUDA...")
    with torch.no_grad():
        _ = model(torch.zeros(1, 3, 480, 480, device=device))
    dummy = torch.rand(3, 480, 480, device=device, requires_grad=True)
    logits = logits_for_images(model, dummy.unsqueeze(0))
    torch.autograd.grad(logits.sum(), dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    print("[setup] ready.\n")

    strategies = ["minpix", "baseline"] if args.strategy == "compare" else [args.strategy]
    rng = random.Random(args.seed)

    print(
        f"[bench] strategies={strategies} attack={args.attack} objective={args.objective} "
        f"max_iters={args.max_iters} bisect={not args.no_bisect} margin={args.margin_threshold} "
        f"corpus={'yes' if using_corpus else 'no'} variant={args.variant} n={args.n_challenges} seed={args.seed}"
    )
    if args.attack == "greedy":
        print(
            f"[bench] greedy params: initial_step={args.greedy_initial_step} "
            f"step_growth={args.greedy_step_growth} max_iters={args.greedy_max_iters}"
        )
    print("-" * 120)

    all_results: list[dict] = []
    skipped = 0
    done = 0
    skip_budget = max(10, args.n_challenges * 3)
    corpus_iter = iter(manifest_items) if using_corpus else None
    while done < args.n_challenges:
        if using_corpus:
            try:
                item = next(corpus_iter)
            except StopIteration:
                if done < args.n_challenges:
                    print(f"[bench] corpus exhausted at {done}/{args.n_challenges}; stopping")
                break
            prompt = item["prompt"]
            result = run_one_challenge_from_corpus(
                manifest_item=item,
                corpus_dir=args.corpus_dir,
                model=model,
                device=device,
                strategies=strategies,
                objective=args.objective,
                max_iters=args.max_iters,
                bisect=not args.no_bisect,
                margin_threshold=args.margin_threshold,
                attack_algo=args.attack,
                greedy_initial_step=args.greedy_initial_step,
                greedy_step_growth=args.greedy_step_growth,
                greedy_max_iters=args.greedy_max_iters,
                network_latency_ms=args.network_latency_ms,
            )
        else:
            prompt = rng.choice(prompts_list)
            epsilon = sample_epsilon(rng)
            result = run_one_challenge(
                api_key=args.pexels_api_key,
                prompt=prompt,
                model=model,
                device=device,
                epsilon=epsilon,
                variant=args.variant,
                per_page=args.per_page,
                page_span=args.page_span,
                rng=rng,
                strategies=strategies,
                objective=args.objective,
                max_iters=args.max_iters,
                bisect=not args.no_bisect,
                margin_threshold=args.margin_threshold,
                attack_algo=args.attack,
                greedy_initial_step=args.greedy_initial_step,
                greedy_step_growth=args.greedy_step_growth,
                greedy_max_iters=args.greedy_max_iters,
                network_latency_ms=args.network_latency_ms,
            )
        if "error" in result:
            skipped += 1
            print(f"  [{done+1}/{args.n_challenges}] {prompt:>16s}  SKIP: {result['error'][:80]}")
            if skipped >= skip_budget:
                print(f"[abort] too many skips ({skipped}). Check API key / network.")
                return 1
            continue
        done += 1
        all_results.append(result)

        line = (
            f"  [{done:>3d}/{args.n_challenges}] {result['prompt']:>14s}  "
            f"true={result['true_label']:<26.26s} eps={result['epsilon']:.4f} "
            f"{result['H']}x{result['W']}  "
        )
        for strat in strategies:
            s = result["strategies"][strat]
            sc = s["score"]
            line += f" {strat}={sc.score:.4f}({sc.reason[:18]} {int(s['attack_ms'])}ms)"
            if "K" in s:
                line += f" K={s['K']}"
        print(line)
        if args.verbose:
            for strat in strategies:
                s = result["strategies"][strat]
                sc = s["score"]
                print(
                    f"      {strat}: norm={sc.norm:.6f} rmse={sc.rmse:.6f} "
                    f"ssim={sc.ssim:.6f} psnr={sc.psnr_db:.2f} pred={sc.prediction!r}"
                )

    print("-" * 120)
    print(f"\n[summary] {len(all_results)} challenges processed, {skipped} skipped\n")
    for strat in strategies:
        items = [r["strategies"][strat] for r in all_results]
        print_strategy_summary(strat, items)

    # Verdict — only meaningful for minpix
    if "minpix" in strategies:
        items = [r["strategies"]["minpix"] for r in all_results]
        scores = [r["score"].score for r in items]
        if scores:
            mean_s = sum(scores) / len(scores)
            success_rate = sum(1 for r in items if r["score"].reason == "success") / len(items)
            p10 = _percentiles(scores, [10])[10]
            print("=" * 120)
            print(f"Local mean: {mean_s:.4f}   p10: {p10:.4f}   success: {success_rate*100:.0f}%")
            print(
                "Add ~50-150ms network latency to attack_ms for validator-observed rt; that drops "
                f"per-response score by ~{0.25 * 0.01:.3f}–{0.25 * 0.015:.3f}."
            )
            est_mainnet = mean_s - 0.25 * 0.012  # rough discount for 120ms network
            print(f"Rough mainnet-score forecast: ~{est_mainnet:.4f}")
            print()
            if est_mainnet >= 0.955 and success_rate >= 0.98:
                print("VERDICT: STRONG — you should beat the current champion (best observed: 0.9595).")
            elif est_mainnet >= 0.94 and success_rate >= 0.95:
                print("VERDICT: COMPETITIVE — likely top-3 on most cycles, not guaranteed #1.")
                print("  Try: --max-iters 5  (more re-grad retries help stubborn images)")
            else:
                print("VERDICT: NEEDS TUNING.")
                print("  - If K is large (>200) on many: --max-iters 5 or --objective ce")
                print("  - If reasons show 'above_max_delta': bug in attack quantization (please share log)")
                print("  - If attack_ms > 400: check that GPU is actually being used")
            print("=" * 120)

    return 0


if __name__ == "__main__":
    sys.exit(main())
