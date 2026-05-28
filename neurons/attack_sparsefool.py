"""SparseFool-style minimum-pixel attack — OFFLINE R&D module.

NOT imported by the live miner (`miner_minpix.py`). Used only for benchmarking
via `scripts/local_benchmark.py --attack sparsefool`. It is wired into the live
dispatch ONLY if it provably beats `refine` on the offline benchmark.

Idea (Modas et al. 2019, SparseFool / DeepFool): the greedy `refine` attack
always targets the runner-up *logit* class. SparseFool instead picks the
boundary class by the DeepFool *distance* metric — geometrically nearest —

    dist_k = (f_true - f_k) / || grad(f_k - f_true) ||

— a class with a slightly larger logit gap but a much steeper gradient is
actually *closer*. We rank the top alt classes by this distance and run a fine
targeted FIND + feasible prune toward the nearest few, keeping the best
validator score. Everything stays feasible (single-byte, flipped-region) — the
IHT failure mode is structurally avoided.
"""
from __future__ import annotations

import time

import torch

from perturbnet.model import _preprocess_for_efficientnet_v2_m  # type: ignore
from neurons.miner_minpix import (
    AttackResult,
    _grad_and_margin,
    _logit_margin,
    _ssim_local,
    _validator_score_estimate,
    _dense_step1_flip,
    minimize_K_iterative,
    compute_min_pixel_adv_refine,
)


def _deepfool_rank_classes(
    model: torch.nn.Module,
    clean: torch.Tensor,
    true_index: int,
    device: torch.device,
    n_candidates: int = 10,
) -> list[int]:
    """Rank the top non-true classes by DeepFool distance (nearest first).

    One forward + N backward passes at the clean point."""
    x = clean.clone().detach().requires_grad_(True)
    logits = model(_preprocess_for_efficientnet_v2_m(x.unsqueeze(0)))[0]
    f = logits.detach()
    masked = f.clone()
    masked[true_index] = float("-inf")
    n = max(1, min(n_candidates, int(masked.numel()) - 1))
    cands = masked.topk(n).indices.tolist()
    ranked: list[tuple[float, int]] = []
    for k in cands:
        (g,) = torch.autograd.grad(logits[k] - logits[true_index], x, retain_graph=True)
        wnorm = float(g.norm().item()) + 1e-12
        dist = float((f[true_index] - f[k]).item()) / wnorm
        ranked.append((dist, k))
    ranked.sort(key=lambda t: t[0])
    return [k for _, k in ranked]


def _fine_targeted_find(
    model: torch.nn.Module,
    clean: torch.Tensor,
    true_index: int,
    alt_index: int,
    device: torch.device,
    *,
    margin_threshold: float,
    budget_ms: float,
    batch_ratio: float = 0.18,
    min_batch: int = 8,
) -> tuple[torch.Tensor, bool, int, int]:
    """Fine greedy-increasing FIND toward a specific alt class — re-gradient
    every ~18% of K (same structure as `refine`'s FIND, targeted objective)."""
    t0 = time.perf_counter()
    flat_clean = clean.flatten()
    step = 1.0 / 255.0
    cb = (flat_clean * 255.0).round()
    can_up = cb < 255.0
    can_down = cb > 0.0
    adv = clean.clone()
    used = torch.zeros(flat_clean.numel(), dtype=torch.bool, device=device)
    fwd = 0
    grad_calls = 0
    flipped = False
    while (time.perf_counter() - t0) * 1000.0 < budget_ms:
        grad, margin = _grad_and_margin(
            model, adv, true_index, "targeted", device, pinned_alt_index=alt_index
        )
        grad_calls += 1
        fwd += 1
        if margin > margin_threshold:
            flipped = True
            break
        gf = grad.flatten()
        dir_pos = gf > 0
        viable = ((dir_pos & can_up) | ((~dir_pos) & can_down)) & (~used)
        n_avail = int(viable.sum().item())
        if n_avail == 0:
            break
        score = gf.abs() * viable.to(gf.dtype)
        K_now = int(used.sum().item())
        n = min(n_avail, max(min_batch, int(round(K_now * batch_ratio))))
        topk = torch.topk(score, n).indices
        af = adv.flatten().clone()
        af[topk] = (af[topk] + torch.sign(gf[topk]) * step).clamp(0.0, 1.0)
        adv = (torch.round(af * 255.0) / 255.0).view_as(clean)
        used[topk] = True
    if not flipped:
        flipped = _logit_margin(model, adv, true_index) > margin_threshold
        fwd += 1
    return adv, flipped, fwd, grad_calls


def compute_min_pixel_adv_sparsefool(
    model: torch.nn.Module,
    clean: torch.Tensor,
    target_index: int,
    device: torch.device,
    *,
    objective: str = "margin",  # accepted for signature parity; unused
    margin_threshold: float = 0.2,
    minimize_margin: float = 0.15,
    min_ssim: float = 0.98,
    budget_ms: float = 6000.0,
    n_classes: int = 2,
) -> AttackResult:
    """SparseFool-style minimum-K attack. See module docstring.

    100%-success by construction: it runs `refine` as a guaranteed-flip baseline
    candidate (inheriting refine's ~100% flip rate), THEN spends the remaining
    budget on DeepFool-distance-targeted attempts, and returns whichever has the
    best validator score. So it is always >= `refine` per image."""
    t_start = time.perf_counter()

    def remaining_ms() -> float:
        return budget_ms - (time.perf_counter() - t_start) * 1000.0

    total_fwd = 0
    total_grad = 0

    def _score(adv: torch.Tensor, flipped: bool) -> float:
        if not flipped:
            return 0.0
        if _ssim_local(clean, adv) < min_ssim:
            return 0.0
        return _validator_score_estimate(clean, adv)

    # (score, K, adv, flipped)
    candidates: list[tuple[float, int, torch.Tensor, bool]] = []

    # ---- baseline: refine (reliable ~100% flip) — the budget majority ----
    rb = compute_min_pixel_adv_refine(
        model, clean, target_index, device,
        margin_threshold=margin_threshold, minimize_margin=minimize_margin,
        budget_ms=budget_ms * 0.62,
    )
    total_fwd += rb.forward_calls
    total_grad += rb.grad_calls
    candidates.append((_score(rb.adv, rb.flipped), rb.K, rb.adv, rb.flipped))

    # ---- DeepFool-distance-targeted attempts with the remaining budget ----
    if remaining_ms() > 1500.0:
        ranked = _deepfool_rank_classes(model, clean, target_index, device, n_candidates=8)
        total_fwd += 1
        total_grad += len(ranked)
        for k in ranked[:n_classes]:
            if remaining_ms() < 1100.0:
                break
            adv, flipped, fwd, gc = _fine_targeted_find(
                model, clean, target_index, k, device,
                margin_threshold=margin_threshold,
                budget_ms=max(500.0, remaining_ms() * 0.5),
            )
            total_fwd += fwd
            total_grad += gc
            if not flipped:
                continue
            mini, fwd, gc = minimize_K_iterative(
                model, clean, adv, target_index, device,
                margin_threshold=minimize_margin,
                budget_ms=max(300.0, remaining_ms() * 0.6),
            )
            total_fwd += fwd + 1
            total_grad += gc
            K = int(((mini - clean).flatten().abs() > 0.5 / 255.0).sum().item())
            candidates.append((_score(mini, True), K, mini, True))

    # ---- best validator score wins; guaranteed >= refine ----
    candidates.sort(key=lambda c: c[0], reverse=True)
    best_score, best_K, best_adv, best_flipped = candidates[0]
    if not best_flipped:
        # refine itself failed (genuinely unflippable) — SSIM-safe last resort.
        ds_adv, ds_flipped, ds_K = _dense_step1_flip(model, clean, target_index, device)
        if ds_flipped:
            best_adv, best_K, best_flipped = ds_adv, ds_K, True
    return AttackResult(
        adv=best_adv, K=best_K, max_K=int(clean.numel()),
        forward_calls=total_fwd, grad_calls=total_grad,
        flipped=best_flipped, t_grad_ms=0.0,
        t_total_ms=(time.perf_counter() - t_start) * 1000.0,
        iter_used=len(candidates),
    )
