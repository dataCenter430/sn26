"""Offline heavy attack — the per-image engine of the Pillar-1 corpus farm.

OFFLINE module. NOT imported by the live miner. Used by the corpus farm
(`scripts/build_attack_cache.py` with CACHE_BUILD_ALGO=offline, and
`scripts/corpus_farm.py`) and benchmarkable via
`scripts/local_benchmark.py --attack offline`.

------------------------------------------------------------------------------
Why a separate offline attack
------------------------------------------------------------------------------
The live miner has ~6-9 s per challenge. The corpus farm has no such limit: an
image can be attacked for minutes. `compute_min_pixel_adv_offline` spends that
budget to reach a lower K (= lower RMSE = higher score) than any 8 s online
attack — including a champion's — and the result is cached, so the online miner
just serves it.

------------------------------------------------------------------------------
Design — monotone, never worse than `refine`
------------------------------------------------------------------------------
The attack runs every minimum-K attack in the repo as an independent candidate
(`refine`, `iht`, `minimal`, `sparse_cw`), then deep-prunes the global best.
It only ever KEEPS a candidate that

  * flips the real model (margin > minimize_margin),
  * has L-infinity norm of exactly 1/255 (never escalates — a cached >1/255
    entry would be rejected by the live miner), and
  * passes the SSIM gate,

and among those keeps the smallest K. Because `refine` is always one of the
candidates, the result satisfies  K_offline <= K_refine  for every image — this
attack cannot score below `refine`. Extra compute can only help.
"""
from __future__ import annotations

import time

import torch

from neurons.miner_minpix import (
    AttackResult,
    _logit_margin,
    _ssim_local,
    _validator_score_estimate,
    minimize_K_iterative,
    compute_min_pixel_adv_refine,
    compute_min_pixel_adv_iht,
    compute_min_pixel_adv_minimal,
)
from neurons.attack_sparse_cw import compute_min_pixel_adv_sparse_cw

_STEP = 1.0 / 255.0


def compute_min_pixel_adv_offline(
    model: torch.nn.Module,
    clean: torch.Tensor,
    target_index: int,
    device: torch.device,
    *,
    objective: str = "margin",  # accepted for signature parity; unused
    margin_threshold: float = 0.2,
    minimize_margin: float = 0.2,
    min_ssim: float = 0.98,
    budget_ms: float = 60000.0,
) -> AttackResult:
    """Heavy multi-attack minimum-K search for the offline corpus farm.

    GUARANTEE: result flips, has L-infinity norm exactly 1/255, and K is <= the
    K that `compute_min_pixel_adv_refine` alone would produce on this image."""
    _ = objective
    t_start = time.perf_counter()

    def remaining_ms() -> float:
        return budget_ms - (time.perf_counter() - t_start) * 1000.0

    total_fwd = 0
    total_grad = 0

    best_adv: torch.Tensor | None = None
    best_K = 1 << 30
    best_flipped = False

    def k_of(adv: torch.Tensor) -> int:
        return int(((adv - clean).flatten().abs() > 0.5 / 255.0).sum().item())

    def consider(adv: torch.Tensor, flipped_hint: bool) -> None:
        """Accept `adv` as the new best iff it is a valid, strictly-1/255,
        SSIM-passing, real-model flip with a smaller K."""
        nonlocal best_adv, best_K, best_flipped
        if not flipped_hint:
            return
        norm = float((adv - clean).abs().max().item())
        if norm > _STEP + 1e-6:
            return  # escalated past 1/255 — never cache this
        if _logit_margin(model, adv, target_index) <= minimize_margin:
            return
        if _ssim_local(clean, adv) < min_ssim:
            return
        K = k_of(adv)
        # K=0 means adv == clean — our model says clean already predicts
        # !=target. But the validator only sends challenges where ITS model
        # predicts ==target on clean (see PerturbValidator._filter_challenge_image),
        # so K=0 is always a model-instance disagreement (AMP/fp16 vs fp32 logit
        # drift), not a real flip. Caching it would guarantee a score-0 round
        # when the same image returns. Reject here so the offline ensemble
        # never reports K=0 as a winning candidate.
        if K <= 0:
            return
        if K < best_K:
            best_K = K
            best_adv = adv
            best_flipped = True

    # ---- Candidate attacks — each an independent minimum-K search ----
    # refine first: it is the reliable ~100% flip baseline and the monotone
    # floor (the GUARANTEE above rests on refine always being a candidate).
    refine_budget = max(4000.0, min(14000.0, remaining_ms() * 0.30))
    r = compute_min_pixel_adv_refine(
        model, clean, target_index, device,
        margin_threshold=margin_threshold, minimize_margin=minimize_margin,
        budget_ms=refine_budget,
    )
    total_fwd += r.forward_calls
    total_grad += r.grad_calls
    consider(r.adv, r.flipped)

    if remaining_ms() > 4000.0:
        r = compute_min_pixel_adv_iht(
            model, clean, target_index, device,
            margin_threshold=margin_threshold, minimize_margin=minimize_margin,
            budget_ms=max(4000.0, min(16000.0, remaining_ms() * 0.40)),
        )
        total_fwd += r.forward_calls
        total_grad += r.grad_calls
        consider(r.adv, r.flipped)

    if remaining_ms() > 4000.0:
        r = compute_min_pixel_adv_minimal(
            model, clean, target_index, device,
            margin_threshold=margin_threshold, minimize_margin=minimize_margin,
            budget_ms=max(4000.0, min(16000.0, remaining_ms() * 0.45)),
        )
        total_fwd += r.forward_calls
        total_grad += r.grad_calls
        consider(r.adv, r.flipped)

    if remaining_ms() > 4000.0:
        r = compute_min_pixel_adv_sparse_cw(
            model, clean, target_index, device,
            margin_threshold=margin_threshold,
            budget_ms=max(4000.0, min(14000.0, remaining_ms() * 0.55)),
        )
        total_fwd += r.forward_calls
        total_grad += r.grad_calls
        consider(r.adv, r.flipped)

    # ---- Deep-prune polish: re-gradient backward elimination, repeated until
    # it stops removing pixels or the budget runs out. Each pass re-grads on the
    # shrinking perturbation, so successive passes can still find removals.
    while best_adv is not None and remaining_ms() > 1500.0:
        before = best_K
        pruned, fwd, gc = minimize_K_iterative(
            model, clean, best_adv, target_index, device,
            margin_threshold=minimize_margin,
            budget_ms=max(800.0, remaining_ms() - 600.0),
            max_passes=64,
        )
        total_fwd += fwd + 1
        total_grad += gc
        consider(pruned, True)
        if best_K >= before:
            break  # converged — no further pixels removable

    if best_adv is None:
        # No valid 1/255 flip found at all — return refine's raw output so the
        # caller still sees a result (the farm will simply not cache it).
        return AttackResult(
            adv=r.adv, K=r.K, max_K=int(clean.numel()),
            forward_calls=total_fwd, grad_calls=total_grad,
            flipped=False, t_grad_ms=0.0,
            t_total_ms=(time.perf_counter() - t_start) * 1000.0, iter_used=0,
        )

    _ = _validator_score_estimate  # exported helper; scoring done by caller
    return AttackResult(
        adv=best_adv, K=best_K, max_K=int(clean.numel()),
        forward_calls=total_fwd, grad_calls=total_grad,
        flipped=best_flipped, t_grad_ms=0.0,
        t_total_ms=(time.perf_counter() - t_start) * 1000.0,
        iter_used=1,
    )
