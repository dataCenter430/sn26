"""Sparse-CW — continuous proximal Carlini-Wagner minimum-pixel attack.

Wired into the live miner via `MINER_ATTACK_ALGO=sparse_cw` (lazy-imported by
`miner_minpix.py`, so there is no import cycle). Benchmark it against `refine`
with `scripts/local_benchmark.py --attack sparse_cw` and verify the 1/255
guarantee end-to-end with `scripts/verify_sparse_cw.py` BEFORE pointing real
validator weight at it.

------------------------------------------------------------------------------
Why this is a different approach
------------------------------------------------------------------------------
Every attack in `miner_minpix.py` works in *committed ternary space*: the greedy
FIND attacks add ±1/255 pixels batch-by-batch, `minimize_K_iterative` subtracts
them, and `_iht_run` relocates a fixed-size support. All of them select pixels
from a *single gradient* evaluated at one point, then commit.

Sparse-CW instead solves a *continuous joint optimisation* of (flip, sparsity):

    minimise   relu(kappa - margin(clean + step * v))         over v in [-1,1]^d
    subject to a proximal L1 shrinkage that drives non-essential v_i -> 0

run with Adam for many steps. Because every coordinate relaxes *simultaneously*
across a full optimisation trajectory (not a one-shot gradient), the resulting
per-coordinate magnitude |v_i| is a ranking of "how essential is this pixel to a
sparse flip". The ternary perturbation is then read off that ranking.

------------------------------------------------------------------------------
L-infinity guarantee
------------------------------------------------------------------------------
EVERY phase here only ever adds ±1/255 to a pixel (the continuous phase is just
a search; nothing it produces is submitted directly). The ternary readout, the
`minimize_K_iterative` prune, and BOTH fallbacks (`_strong_step1_find`,
`_dense_step1_flip`) operate strictly on the 1/255 grid. No phase escalates to
2/255+. Therefore the returned perturbation has L-infinity norm of exactly
1/255 whenever it changes >=1 pixel (i.e. whenever it flips), and 0 otherwise —
it can never be rejected by the validator's `above_max_delta` gate, and
`linf_score` is always pinned at its 0.9329 maximum. This is verified
end-to-end by `scripts/verify_sparse_cw.py`.

Pipeline (`compute_min_pixel_adv_sparse_cw`):

  Phase OPT     : Adam on v. Stage FIND (no shrinkage) maximises the margin
                  until the soft perturbation flips; stage SPARSIFY adds a
                  proximal soft-threshold each step, stripping magnitude from
                  pixels the margin does not need. The v with the smallest
                  support that still robustly flips is snapshotted. On a CPU
                  host (or any budget too tight for a real trajectory) this
                  collapses to ONE gradient — the descent direction -grad is
                  used directly as the saliency ranking.
  Phase QUANTISE: rank coordinates by |v| descending, sign = sign(v); a
                  doubling + bisection search finds the minimum prefix length K
                  whose ternary ±1/255 perturbation flips the real model.
  Phase PRUNE   : `minimize_K_iterative` (re-gradient backward elimination)
                  polishes the support further.
  Phase GUARD   : if no ternary flip was found, fall back to the strongest
                  1/255 attacks — momentum PGD (`_strong_step1_find`) then dense
                  sign-flip (`_dense_step1_flip`). Both stay on the 1/255 grid.
  Phase SELECT  : every candidate is scored with `_validator_score_estimate`
                  (SSIM-gated); the highest validator score wins.
"""
from __future__ import annotations

import os
import time
from contextlib import nullcontext

import torch

# Gated diagnostics — `SPARSE_CW_DEBUG=1` prints per-phase internals.
_DEBUG = os.getenv("SPARSE_CW_DEBUG", "").strip() not in {"", "0", "false", "no"}


def _dbg(msg: str) -> None:
    if _DEBUG:
        print(f"[sparse_cw] {msg}", flush=True)

from perturbnet.model import logits_for_images
from neurons.miner_minpix import (
    AttackResult,
    _logit_margin,
    _ssim_local,
    _validator_score_estimate,
    _dense_step1_flip,
    _strong_step1_find,
    minimize_K_iterative,
)

_STEP = 1.0 / 255.0

# The OPT phase needs at least this many Adam steps for the SPARSIFY stage to
# meaningfully shrink the support. Below it (CPU host, or a tiny budget) the
# trajectory is too short: post-Adam |v| is ~uniform, giving QUANTISE an
# arbitrary pixel ranking (K blows up to ~1e5). Use the short multi-point
# saliency path instead — see `_optimize_soft`.
_MIN_TRAJECTORY_STEPS = 16

# Short-budget (CPU) path: gradient evaluations PAST the first. A single
# gradient flips most images but not stubborn ones; visiting a handful of
# points along an Adam FIND, and accumulating the signed descent direction,
# both flips them and yields an informative saliency ranking for QUANTISE.
_CPU_OPT_EXTRA_STEPS = 4

# QUANTISE doubling search start. No image flips a robust margin below a few
# hundred pixels (the margin at k<=64 is always deeply negative), so probing
# k=1,2,...,64 is ~7 wasted forwards. Start at 128; PRUNE recovers any K that
# was genuinely smaller. Saves ~1.2s of CPU budget for the PRUNE phase.
_QUANTISE_K0 = 128

# QUANTISE bisect tolerance. Bisecting to the exact pixel costs ~12 forwards;
# PRUNE then re-cuts K by re-gradient anyway, so pixel precision here is
# wasted. Stop once the bracket is within this relative width — ~5 forwards —
# and hand the ~1.2s saved to PRUNE, which removes pixels far more effectively.
_QUANTISE_BISECT_TOL = 0.03

# CPU-host wall-time cap for the attack. The validator deadline is 10s; the
# live miner already derives a deadline-safe budget (deadline - 900ms transit
# - 2000ms SSIM-net reserve = ~7100ms) and passes it in, so this only needs to
# match that ceiling — not undercut it. 5000ms was over-conservative: it left
# ~2s of usable budget on the table on every cache-miss fallback, raising K.
_CPU_BUDGET_MS = 7000.0


def _opt_amp_ctx(device: torch.device):
    """Autocast for the continuous OPT phase — forces bf16, never fp16.

    The proximal L1 shrinkage competes directly against gradient magnitude, and
    Adam runs on the *magnitude* of `v`. fp16 autocast without a GradScaler
    underflows small-but-meaningful coordinates to exactly 0, non-uniformly
    corrupting the |v| ranking that QUANTISE reads off. bf16 keeps fp32-range
    exponents so it does not underflow; falls back to fp32 if the GPU lacks
    bf16 support."""
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _soft_margin(model: torch.nn.Module, x_adv: torch.Tensor, target_index: int) -> torch.Tensor:
    """Differentiable margin = max_{k != target} logit_k - logit_target.

    Positive => prediction has flipped off `target_index`. Returns a scalar
    tensor that carries gradient back to `x_adv`."""
    logits = logits_for_images(model, x_adv.unsqueeze(0))[0].float()
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask[target_index] = True
    runner_up = logits.masked_fill(mask, float("-inf")).max()
    return runner_up - logits[target_index]


def _optimize_soft(
    model: torch.nn.Module,
    clean: torch.Tensor,
    target_index: int,
    device: torch.device,
    *,
    budget_ms: float,
    lr: float,
    kappa: float,
    shrink: float,
    find_frac: float,
    flip_margin: float,
    max_steps: int,
) -> tuple[torch.Tensor, int]:
    """Phase OPT — returns (best_v, n_steps_used).

    `best_v` is the continuous perturbation coefficient tensor (same shape as
    `clean`, values in [-1,1]) with the SMALLEST support among the iterates that
    kept a positive soft margin. The caller reads the ternary attack off it.

    If the measured per-step cost leaves room for fewer than
    `_MIN_TRAJECTORY_STEPS` Adam steps (typical on a CPU host), the proximal
    SPARSIFY trajectory is skipped: a brief `1 + _CPU_OPT_EXTRA_STEPS`-step
    Adam FIND is run and the signed descent direction `-grad` is accumulated
    over every point visited. The max-normalised accumulator is returned as a
    multi-point saliency ranking."""
    t0 = time.perf_counter()
    v = torch.zeros_like(clean, requires_grad=True)
    opt = torch.optim.Adam([v], lr=lr)

    best_v = v.detach().clone()
    best_support = float("inf")
    best_margin = float("-inf")
    best_margin_v = v.detach().clone()

    step_ms = 0.0
    n_steps = max_steps
    find_steps = max(1, int(round(max_steps * find_frac)))

    for step in range(max_steps):
        s_t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        x_adv = (clean + _STEP * v).clamp(0.0, 1.0)
        with _opt_amp_ctx(device):
            margin = _soft_margin(model, x_adv, target_index)
        loss = torch.relu(kappa - margin)
        (grad,) = torch.autograd.grad(loss, v)

        # Budget probe (step 0): a fwd+bwd dominates the per-step cost. Fit the
        # step count to the budget; if too few steps fit for the SPARSIFY stage
        # to run, take the short multi-point saliency path instead.
        if step == 0:
            step_ms = (time.perf_counter() - s_t0) * 1000.0
            if step_ms > 0:
                n_steps = int(min(max_steps, max(8, budget_ms / step_ms)))
                find_steps = max(1, int(round(n_steps * find_frac)))
            if n_steps < _MIN_TRAJECTORY_STEPS:
                # Short-budget path: accumulate the signed descent direction
                # over a brief Adam FIND. |g_acc| is a multi-point saliency
                # ranking — informative (unlike a 1-2 step Adam |v|, which is
                # ~uniform and gave QUANTISE an arbitrary pixel order), and the
                # several points visited flip images one gradient cannot.
                g_acc = (-grad).detach().clone()
                extra = min(max_steps - 1, _CPU_OPT_EXTRA_STEPS)
                for _ in range(extra):
                    v.grad = grad
                    opt.step()
                    with torch.no_grad():
                        v.data.clamp_(-1.0, 1.0)
                    opt.zero_grad(set_to_none=True)
                    x_adv = (clean + _STEP * v).clamp(0.0, 1.0)
                    with _opt_amp_ctx(device):
                        margin = _soft_margin(model, x_adv, target_index)
                    loss = torch.relu(kappa - margin)
                    (grad,) = torch.autograd.grad(loss, v)
                    g_acc += (-grad).detach()
                    if (time.perf_counter() - t0) * 1000.0 > budget_ms:
                        break
                return g_acc / (g_acc.abs().max() + 1e-12), 1 + extra

        v.grad = grad
        opt.step()

        sparsify = step >= find_steps
        with torch.no_grad():
            if sparsify and shrink > 0.0:
                # Proximal L1 (ISTA): soft-threshold pulls non-essential
                # coordinates to exactly 0; the margin gradient holds the
                # essential ones up against the shrinkage.
                v.data = torch.sign(v.data) * torch.relu(v.data.abs() - shrink)
            v.data.clamp_(-1.0, 1.0)

            m = float(margin.detach().item())
            support = int((v.data.abs() > 0.5).sum().item())
            if m > best_margin:
                best_margin = m
                best_margin_v = v.detach().clone()
            # Snapshot the sparsest iterate that still robustly flips.
            if m > flip_margin and support < best_support:
                best_support = support
                best_v = v.detach().clone()

        if step + 1 >= n_steps or (time.perf_counter() - t0) * 1000.0 > budget_ms:
            n_steps = step + 1
            break

    # If nothing ever cleared margin>1, fall back to the highest-margin iterate.
    if best_support == float("inf"):
        best_v = best_margin_v
    return best_v, n_steps


def _ternary_prefix_search(
    model: torch.nn.Module,
    clean: torch.Tensor,
    v: torch.Tensor,
    target_index: int,
    device: torch.device,
    *,
    flip_margin: float,
    deadline: float | None = None,
) -> tuple[torch.Tensor, bool, int, int]:
    """Phase QUANTISE — ternary attack read off the |v| ranking.

    Coordinates are ranked by |v| (descending); each gets sign(v) * 1/255. A
    doubling search then a bisection finds the minimum prefix length K whose
    realised (clamped, 1/255-quantised) perturbation flips the real model.

    Returns (adv, flipped, K, forward_calls). The realised perturbation only
    ever adds +/-1/255, so its L-infinity norm is exactly 1/255 when K>=1.

    `deadline` (a `time.perf_counter()` timestamp) caps the search: if it is
    passed before a flip is found, the search returns not-flipped so the
    caller's GUARD phase still has wall-time to run — important on CPU, where
    walking the doubling search to `cap` would otherwise blow the budget."""
    flat_clean = clean.flatten()
    flat_v = v.flatten()
    sign = torch.sign(flat_v)
    order = torch.argsort(flat_v.abs(), descending=True)

    # Only coordinates with non-negligible |v| carry a trustworthy sign.
    n_meaningful = int((flat_v.abs() > 1e-3).sum().item())
    cap = max(1, min(int(flat_v.numel()), n_meaningful))

    def apply_top_k(k: int) -> torch.Tensor:
        idx = order[:k]
        adv_flat = flat_clean.clone()
        adv_flat[idx] = (flat_clean[idx] + sign[idx] * _STEP).clamp(0.0, 1.0)
        adv_flat = torch.round(adv_flat * 255.0) / 255.0
        return adv_flat.view_as(clean)

    _dbg(f"QUANTISE numel={flat_v.numel()} n_meaningful={n_meaningful} cap={cap}")

    fwd = 0
    flipped_k: int | None = None
    last_margin = float("-inf")

    # ---- doubling search for any flipping prefix ----
    k = _QUANTISE_K0
    while True:
        if deadline is not None and time.perf_counter() > deadline:
            _dbg(f"  doubling hit deadline at k={min(k, cap)}")
            break
        k_try = min(k, cap)
        adv = apply_top_k(k_try)
        fwd += 1
        last_margin = _logit_margin(model, adv, target_index)
        _dbg(f"  doubling k={k_try} margin={last_margin:.3f}")
        if last_margin > flip_margin:
            flipped_k = k_try
            break
        if k_try >= cap:
            break
        k *= 2

    if flipped_k is None:
        _dbg(f"QUANTISE NO-FLIP: best margin={last_margin:.3f} at cap={cap} "
             f"(flip_margin={flip_margin:.2f}), fwd={fwd}")
        return clean.clone(), False, 0, fwd

    # ---- bisect (flipped_k/2, flipped_k] for the minimum flipping prefix ----
    lo, hi = flipped_k // 2 + 1, flipped_k
    best_k = flipped_k
    best_adv = apply_top_k(flipped_k)
    while lo < hi:
        if deadline is not None and time.perf_counter() > deadline:
            break
        # Coarse stop: bracket within tolerance — PRUNE refines K from here.
        if hi - lo <= max(16, int(_QUANTISE_BISECT_TOL * hi)):
            break
        mid = (lo + hi) // 2
        adv = apply_top_k(mid)
        fwd += 1
        if _logit_margin(model, adv, target_index) > flip_margin:
            best_k = mid
            best_adv = adv
            hi = mid
        else:
            lo = mid + 1

    K = int(((best_adv - clean).flatten().abs() > 0.5 / 255.0).sum().item())
    _dbg(f"QUANTISE flipped K={K} fwd={fwd}")
    return best_adv, True, K, fwd


def compute_min_pixel_adv_sparse_cw(
    model: torch.nn.Module,
    clean: torch.Tensor,
    target_index: int,
    device: torch.device,
    *,
    objective: str = "margin",  # accepted for signature parity; unused
    margin_threshold: float = 1.0,  # robust flip buffer — EVERY accepted
                                    # candidate (QUANTISE result, pruned
                                    # result, OPT snapshot) must clear this
                                    # logit margin, absorbing PNG round-trip
                                    # drift so a flip survives the validator.
    min_ssim: float = 0.98,
    budget_ms: float = 6000.0,
    lr: float = 0.08,
    kappa: float = 6.0,
    shrink: float = 0.03,
    find_frac: float = 0.4,
    max_opt_steps: int = 240,
) -> AttackResult:
    """Sparse-CW minimum-K attack. See module docstring.

    GUARANTEE: the returned perturbation only ever adds +/-1/255 per pixel, so
    its L-infinity norm is exactly 1/255 when it flips (>=1 pixel changed) and 0
    otherwise. No phase escalates to 2/255+. `flipped` reflects whether the
    chosen candidate actually flips the real model."""
    _ = objective
    t_start = time.perf_counter()

    # CPU host: cap the wall-time budget so the response clears the validator's
    # 10s timeout once network + encode overhead is added. The OPT phase
    # detects the tight budget and switches to its one-shot saliency path.
    if device.type == "cpu":
        budget_ms = min(budget_ms, _CPU_BUDGET_MS)

    def remaining_ms() -> float:
        return budget_ms - (time.perf_counter() - t_start) * 1000.0

    total_fwd = 0
    total_grad = 0
    # (validator_score, K, adv, flipped)
    candidates: list[tuple[float, int, torch.Tensor, bool]] = []

    def score_of(adv: torch.Tensor, flipped: bool) -> float:
        if not flipped:
            return 0.0
        if _ssim_local(clean, adv) < min_ssim:
            return 0.0
        return _validator_score_estimate(clean, adv)

    def record(adv: torch.Tensor, flipped: bool) -> None:
        K = int(((adv - clean).flatten().abs() > 0.5 / 255.0).sum().item())
        candidates.append((score_of(adv, flipped), K, adv, flipped))

    # ---- Phase OPT: continuous proximal CW optimisation ----
    opt_budget = max(800.0, remaining_ms() * 0.62)
    best_v, n_steps = _optimize_soft(
        model, clean, target_index, device,
        budget_ms=opt_budget, lr=lr, kappa=kappa, shrink=shrink,
        find_frac=find_frac, flip_margin=margin_threshold, max_steps=max_opt_steps,
    )
    total_fwd += n_steps
    total_grad += n_steps
    _dbg(f"OPT done: n_steps={n_steps} budget_ms={budget_ms:.0f} "
         f"|v|max={float(best_v.abs().max()):.3f} "
         f"support(|v|>0.1)={int((best_v.abs() > 0.1).sum())}")

    # ---- Phase QUANTISE: ternary attack from the |v| ranking ----
    # Leave ~1.4s for GUARD + PRUNE + select so QUANTISE cannot eat the whole
    # budget on a stubborn image (it would otherwise walk the doubling search
    # to `cap` — ~30 forwards, several seconds on CPU).
    q_deadline = t_start + max(0.0, budget_ms - 1400.0) / 1000.0
    sc_adv, sc_flipped, sc_K, q_fwd = _ternary_prefix_search(
        model, clean, best_v, target_index, device,
        flip_margin=margin_threshold, deadline=q_deadline,
    )
    total_fwd += q_fwd

    # QUANTISE result becomes the first candidate; PRUNE is deferred to after
    # SELECT so it polishes whichever candidate actually wins.
    record(sc_adv, sc_flipped)

    # ---- Phase GUARD: no ternary flip → strongest 1/255 attacks (no escalation) ----
    if not any(flipped for _, _, _, flipped in candidates):
        s_adv, s_flipped, s_fwd, s_gc = _strong_step1_find(
            model, clean, target_index, device,
            budget_ms=max(800.0, remaining_ms() - 300.0),
        )
        total_fwd += s_fwd
        total_grad += s_gc
        record(s_adv, s_flipped)
        if not any(flipped for _, _, _, flipped in candidates):
            # SSIM-safe last resort — dense +/-1/255 along the gradient sign.
            ds_adv, ds_flipped, _ds_K = _dense_step1_flip(
                model, clean, target_index, device
            )
            total_fwd += 6
            record(ds_adv, ds_flipped)

    # ---- Phase SELECT: highest validator score wins ----
    candidates.sort(key=lambda c: c[0], reverse=True)
    best_score, best_K, best_adv, best_flipped = candidates[0]
    _dbg(f"SELECT best_K={best_K} score={best_score:.4f} flipped={best_flipped} "
         f"candidates={len(candidates)} ({'GUARD' if len(candidates) > 1 else 'QUANTISE'})")

    # ---- Phase PRUNE: backward-elimination polish of the WINNING candidate ----
    # Runs after SELECT so it also polishes a dense GUARD flip — re-gradient
    # elimination is the only way to bring a ~3e5-pixel dense fallback down
    # toward a competitive K. Held to `margin_threshold`: a pruned support is
    # accepted only if it still clears the robust buffer.
    if best_flipped and remaining_ms() > 500.0:
        pruned, p_fwd, p_gc = minimize_K_iterative(
            model, clean, best_adv, target_index, device,
            margin_threshold=margin_threshold,
            budget_ms=max(300.0, remaining_ms() - 300.0),
        )
        total_fwd += p_fwd + 1
        total_grad += p_gc
        if (_logit_margin(model, pruned, target_index) > margin_threshold
                and _ssim_local(clean, pruned) >= min_ssim):
            p_K = int(((pruned - clean).flatten().abs() > 0.5 / 255.0).sum().item())
            if p_K < best_K:
                _dbg(f"PRUNE: K {best_K} -> {p_K}")
                best_adv, best_K, best_score = pruned, p_K, score_of(pruned, True)

    # Defensive invariant: nothing this attack does may exceed the 1/255 grid.
    realised_norm = float((best_adv - clean).abs().max().item())
    if realised_norm > _STEP + 1e-6:
        raise AssertionError(
            f"sparse_cw produced L-inf {realised_norm:.6f} (> 1/255) — escalation bug"
        )

    return AttackResult(
        adv=best_adv, K=best_K, max_K=int(clean.numel()),
        forward_calls=total_fwd, grad_calls=total_grad,
        flipped=best_flipped, t_grad_ms=0.0,
        t_total_ms=(time.perf_counter() - t_start) * 1000.0,
        iter_used=len(candidates),
    )
