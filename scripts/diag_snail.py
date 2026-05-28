"""Reproduce the failed snail attack offline + try alternative strategies.

Loads the captured eval_dump for task 8243598 and runs several attack variants
on the SAME image with the SAME model the validator uses, to find one that
flips it at step-1 (the score class other miners are hitting).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perturbnet.model import (  # noqa: E402
    LABELS,
    LABEL_TO_INDEX,
    load_efficientnet_v2_m,
    _preprocess_for_efficientnet_v2_m,
    predict_index,
)
from neurons.miner_minpix import (  # noqa: E402
    AttackResult,
    _grad_and_margin,
    _logit_margin,
    _ssim_local,
    _strong_step1_find,
    compute_min_pixel_adv_refine,
    compute_min_pixel_adv_guarantee,
    compute_min_pixel_adv_greedy,
    decode_image_b64,
)


DUMP = REPO / "logs" / "eval_dump" / "eval_0000006_8243598-15708333984784827439.json"


def score_estimate(clean: torch.Tensor, adv: torch.Tensor) -> float:
    """Same math as the validator: 0.7*(1-linf_ratio)^2 + 0.3*(1-rmse_ratio)^2,
    with min_delta = 1/255 and max_delta = effective epsilon."""
    delta = (adv - clean).abs()
    norm = float(delta.max().item())
    rmse = float(torch.sqrt(torch.mean((adv - clean) ** 2)).item())
    min_d = 1.0 / 255.0
    max_d = 8.0 / 255.0  # validator's max_linf_delta default
    eff = max_d
    linf_r = max(0.0, min(1.0, (norm - min_d) / max(1e-12, eff - min_d)))
    rmse_r = max(0.0, min(1.0, rmse / max(1e-12, eff)))
    return 0.7 * (1.0 - linf_r) ** 2 + 0.3 * (1.0 - rmse_r) ** 2


def run_attack(name, fn, clean, target_index, device):
    t0 = time.perf_counter()
    try:
        result = fn(clean=clean, target_index=target_index, device=device)
    except Exception as exc:
        print(f"  {name:<42} EXC: {exc}")
        return
    elapsed = (time.perf_counter() - t0) * 1000.0
    adv = result if isinstance(result, torch.Tensor) else result.adv
    margin = _logit_margin(model, adv, target_index)
    flipped = margin > 0.0
    K = int(((adv - clean).flatten().abs() > 0.5 / 255.0).sum().item())
    norm = float((adv - clean).abs().max().item())
    rmse = float(torch.sqrt(torch.mean((adv - clean) ** 2)).item())
    ssim = _ssim_local(clean, adv)
    score = score_estimate(clean, adv) if flipped and ssim >= 0.98 and norm <= 8/255 else 0.0
    pred = predict_index(model, adv)
    pred_label = LABELS[pred] if 0 <= pred < len(LABELS) else "?"
    print(f"  {name:<42} flipped={str(flipped):5s} K={K:>7d}  norm={norm*255:.2f}/255  "
          f"rmse={rmse*255:.3f}/255  ssim={ssim:.3f}  pred={pred_label!r:<18}  "
          f"est_score={score:.4f}  ms={elapsed:.0f}")


if not DUMP.exists():
    sys.exit(f"missing dump: {DUMP}")

dump = json.loads(DUMP.read_text())
challenge = dump["challenge"]
true_label = challenge["true_label"]
print(f"task={challenge['task_id'][:18]}  true_label={true_label!r}  "
      f"epsilon={challenge['epsilon']:.5f}  timeout={challenge['timeout_seconds']}s")

device = torch.device("cpu")
model = load_efficientnet_v2_m(device)
clean = decode_image_b64(challenge["clean_image_b64"]).to(device)
target_index = LABEL_TO_INDEX.get(true_label.strip().lower())
print(f"clean.shape={tuple(clean.shape)}  N={clean.numel()}  target_index={target_index}")

# Confirm clean classifies as snail
with torch.no_grad():
    pred = predict_index(model, clean)
print(f"clean prediction = {LABELS[pred]!r}  (target was {true_label!r})")
print()

# Show top-5 alt classes by clean logits — these are the most likely flip targets
from neurons.miner_minpix import _amp_ctx
with torch.no_grad(), _amp_ctx(device):
    logits_clean = model(_preprocess_for_efficientnet_v2_m(clean.unsqueeze(0)))[0].float()
masked = logits_clean.clone()
masked[target_index] = float("-inf")
top5_alts = masked.topk(5).indices.tolist()
print(f"top-5 alt classes (most likely flip targets):")
for ai in top5_alts:
    print(f"  idx={ai:4d} {LABELS[ai]!r}  margin_vs_true={float(logits_clean[ai]-logits_clean[target_index]):.3f}")
print()

print("=== A. baseline: refine (the failing algo) ===")
run_attack("refine, budget=6000ms",
           lambda **kw: compute_min_pixel_adv_refine(model=model, budget_ms=6000.0, **kw),
           clean, target_index, device)

print()
print("=== B. raw strong step-1 PGD with more budget (just gradient power) ===")
def attack_strong_pgd(budget_ms):
    def go(*, clean, target_index, device):
        adv, flipped, fwd, gc = _strong_step1_find(model, clean, target_index, device, budget_ms=budget_ms)
        return AttackResult(adv=adv, K=0, max_K=clean.numel(), forward_calls=fwd, grad_calls=gc,
                            flipped=flipped, t_grad_ms=0.0, t_total_ms=0.0, iter_used=0)
    return go
for bm in (3000.0, 6000.0, 12000.0):
    run_attack(f"strong_pgd budget={int(bm)}ms", attack_strong_pgd(bm), clean, target_index, device)

print()
print("=== C. greedy step-1, but TARGETED at each top-5 alt class (not 'maximize margin') ===")
def attack_targeted(alt_idx):
    def go(*, clean, target_index, device):
        return compute_min_pixel_adv_greedy(
            model=model, clean=clean, target_index=target_index, device=device,
            objective="targeted", initial_step=16, step_growth=1.7, max_iters=16,
            margin_threshold=0.2, final_bisect=False, step_bytes=1,
            pinned_alt_index=alt_idx,
        )
    return go
for ai in top5_alts:
    run_attack(f"targeted step-1 alt={ai}({LABELS[ai][:14]!r})",
               attack_targeted(ai), clean, target_index, device)

print()
print("=== D. greedy step-1 with TRANSFERRED gradient (ResNet50 surrogate) ===")
def attack_transfer():
    def go(*, clean, target_index, device):
        return compute_min_pixel_adv_greedy(
            model=model, clean=clean, target_index=target_index, device=device,
            objective="margin", initial_step=16, step_growth=1.7, max_iters=16,
            margin_threshold=0.2, final_bisect=False, step_bytes=1,
            transfer_weight=1.0,
        )
    return go
run_attack("margin step-1 + transfer (ResNet50)",
           attack_transfer(), clean, target_index, device)

print()
print("=== E. guarantee (the full escalation plan) — at step-1 only, then step-2 escalation ===")
run_attack("guarantee, budget=12000ms",
           lambda **kw: compute_min_pixel_adv_guarantee(model=model, budget_ms=12000.0, **kw),
           clean, target_index, device)
