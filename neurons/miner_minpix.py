"""
Perturb sn26 competitive miner — minimum-pixel ±1/255 adversarial attack.

Strategy (see Perturb validator scoring in neurons/validator.py::verify_and_score):

  Every valid response sits on the L∞ floor norm = 1/255 ≈ 0.003922 because
  the validator decodes the PNG to uint8, so the smallest non-zero pixel
  difference is exactly 1/255. That fixes linf_score = (1-0.0341)^2 ≈ 0.9329.

  The remaining knobs are:
    • rmse_score = (1 - rmse/0.03)^2  → minimized by perturbing as FEW pixels
      as possible (rmse = (1/255) * sqrt(K/N) for K modified pixels out of N).
    • speed_score = 1 - rt/10s         → minimized by single fwd+bwd + tight
      bisect (~6–10 fwd passes on GPU).

  Theoretical ceiling (rmse→0, rt→0):
      0.75 * (0.7*0.9329 + 0.3*1.0) + 0.25 * 1.0 ≈ 0.9648.

Algorithm (`compute_min_pixel_adv`):

  1. Compute gradient of the chosen objective w.r.t. the (current) input.
     - "margin" (default): minimize  logit[true] - max(logit[others])
        Sharper than CE; targets the easiest-to-flip alternative class.
     - "ce": maximize  cross_entropy(logits, true_label).
  2. Mask out positions whose desired ±1-byte step is blocked by [0,1].
  3. Rank viable positions by |grad| descending.
  4. Doubling search on K (1, 2, 4, 8, …) until the prediction flips.
  5. Bisect (K/2+1 … K] for the minimum K that still flips.
  6. Quantize through 1/255 grid (exact match to validator PNG decode)
     before each prediction check, so what we measure is what the
     validator will score.
  7. Iterative fallback: if even all-viable-pixels doesn't flip in the
     first iteration, take a partial step (half the viable pixels along
     this gradient) and re-grad up to `max_iters` times.

Run:
  bash ./scripts/run_miner_minpix.sh

Or directly:
  .venv/bin/python neurons/miner_minpix.py \
      --netuid 26 --network finney \
      --wallet.name <name> --wallet.hotkey <hotkey> \
      --axon.port <internal-port> \
      --axon.external_ip <public-ip> \
      --axon.external_port <published-port>

Tuning via env vars:
  MINER_ATTACK_OBJECTIVE = "margin" (default) | "ce"
  MINER_ATTACK_MAX_ITERS = "3"    iterative re-grad budget (1 = single-shot)
  MINER_ATTACK_BISECT    = "1"    "0" disables bisect (fastest, larger K)
"""

import argparse
import base64
import hashlib
import io
import logging as pylogging
import os
import pickle
import time
import typing
from dataclasses import dataclass

import bittensor as bt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from perturbnet.image_io import decode_image_b64
from perturbnet.model import (
    DEFAULT_MODEL_NAME,
    MODEL_NAME_L,
    MODEL_NAME_M,
    load_efficientnet_v2_l,
    load_efficientnet_v2_m,
    logits_for_images,
    predict_index,
    resolve_target_index,
)
from perturbnet.protocol import AttackChallenge

logger = pylogging.getLogger(__name__)


# ---------- core attack (importable; no bittensor deps) ----------


@dataclass
class AttackResult:
    adv: torch.Tensor          # quantized perturbed image, same shape as clean
    K: int                     # number of perturbed pixels
    max_K: int                 # number of viable pixels (upper bound for K)
    forward_calls: int         # prediction forwards used in search
    grad_calls: int            # gradient evaluations used (>=1, more if iterative)
    flipped: bool              # True if adv prediction != target_index
    t_grad_ms: float           # time for first gradient pass (warm)
    t_total_ms: float          # total attack time
    iter_used: int             # iterations executed (1 if single-shot)


_USE_AMP = os.getenv("MINER_USE_AMP", "1").strip() not in {"0", "false", "no"}
_AMP_DTYPE = torch.bfloat16 if os.getenv("MINER_AMP_DTYPE", "fp16").lower() in {"bf16", "bfloat16"} else torch.float16


def _amp_ctx(device: torch.device):
    """Autocast context — uses fp16 (or bf16) when on CUDA and not disabled."""
    if _USE_AMP and device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=_AMP_DTYPE)
    from contextlib import nullcontext
    return nullcontext()


def _grad_for_objective(
    model: torch.nn.Module,
    x: torch.Tensor,
    target_index: int,
    objective: str,
    device: torch.device,
    pinned_alt_index: int | None = None,
) -> torch.Tensor:
    """One fwd+bwd pass; returns gradient that, taken with +sign step, moves
    the prediction AWAY from target_index (toward pinned_alt_index if given).
    Uses AMP (fp16/bf16) when on CUDA — ~2x faster on L40S vs pure fp32."""
    target = torch.tensor([target_index], device=device, dtype=torch.long)
    x_var = x.clone().detach().requires_grad_(True)
    with _amp_ctx(device):
        logits = logits_for_images(model, x_var.unsqueeze(0))

        if objective == "ce":
            loss = F.cross_entropy(logits, target)
        elif objective == "targeted" and pinned_alt_index is not None:
            loss = logits[0, pinned_alt_index] - logits[0, target_index]
        else:  # "margin" — default
            true_logit = logits[0, target_index]
            mask = torch.zeros_like(logits[0], dtype=torch.bool)
            mask[target_index] = True
            other_max = logits[0].masked_fill(mask, float("-inf")).max()
            loss = other_max - true_logit
    (grad,) = torch.autograd.grad(loss, x_var)
    return grad.to(x.dtype)


def _ssim_local(x_clean: torch.Tensor, x_adv: torch.Tensor, kernel_size: int = 11) -> float:
    """Light copy of validator._compute_ssim — used for in-attack safety check."""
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


def _logit_margin(model: torch.nn.Module, adv: torch.Tensor, target_index: int) -> float:
    """Returns runner_up_logit - target_logit. Positive = flipped, negative = not flipped.
    Used INSTEAD of argmax-equality to make the flip check robust against float32
    jitter (e.g. ~6e-8 noise introduced by PNG encode/decode roundtrip).

    `model._preprocess` is attached by perturbnet.model loaders so the same helper
    works against both EfficientNetV2-M and -L (each variant ships its own
    transforms() pipeline)."""
    with torch.no_grad(), _amp_ctx(adv.device):
        logits = model(model._preprocess(adv.unsqueeze(0)))[0].float()
        masked = logits.clone()
        masked[target_index] = float("-inf")
        runner_up = masked.max()
        return float((runner_up - logits[target_index]).item())


_TRANSFER_MODEL = None  # lazy-loaded ResNet50 for transferred gradient
_SURROGATE_MODEL = None  # lazy-loaded fast surrogate for gradient computation


def _get_transfer_model(device: torch.device):
    """Lazy-load a second pretrained ImageNet model (ResNet50) for transferred
    gradient. Gradient direction from a different architecture often crosses
    decision boundaries that EfficientNet's own gradient gets stuck on.
    Returns (model, preprocess_fn) or (None, None) on failure."""
    global _TRANSFER_MODEL
    if _TRANSFER_MODEL is not None:
        return _TRANSFER_MODEL
    if os.getenv("MINER_USE_TRANSFER_GRAD", "1").strip() in {"0", "false", "no"}:
        _TRANSFER_MODEL = (None, None)
        return _TRANSFER_MODEL
    try:
        from torchvision.models import resnet50, ResNet50_Weights
        weights = ResNet50_Weights.IMAGENET1K_V2
        m = resnet50(weights=weights).to(device).eval()
        preprocess = weights.transforms()
        _TRANSFER_MODEL = (m, preprocess)
        logger.info("[MINER] transferred-gradient model (ResNet50) loaded")
    except Exception as exc:
        logger.warning(f"[MINER] failed to load ResNet50 for transferred grad: {exc}")
        _TRANSFER_MODEL = (None, None)
    return _TRANSFER_MODEL


def _get_surrogate_model(device: torch.device):
    """Lazy-load MobileNetV3-small as a FAST gradient surrogate.

    EfficientNetV2-M forward+backward takes ~30-50ms per iter; MobileNetV3-small
    takes ~5-8ms. Using it as the gradient source cuts attack time substantially.
    We still verify flips against EfficientNet (the model the validator uses).

    Returns (model, preprocess_fn) or (None, None) if disabled/failed."""
    global _SURROGATE_MODEL
    if _SURROGATE_MODEL is not None:
        return _SURROGATE_MODEL
    if os.getenv("MINER_USE_SURROGATE_GRAD", "0").strip() in {"0", "false", "no"}:
        _SURROGATE_MODEL = (None, None)
        return _SURROGATE_MODEL
    try:
        from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
        m = mobilenet_v3_small(weights=weights).to(device).eval()
        preprocess = weights.transforms()
        _SURROGATE_MODEL = (m, preprocess)
        logger.info("[MINER] surrogate-gradient model (MobileNetV3-small) loaded — gradients ~5x faster")
    except Exception as exc:
        logger.warning(f"[MINER] failed to load MobileNetV3 for surrogate grad: {exc}")
        _SURROGATE_MODEL = (None, None)
    return _SURROGATE_MODEL


# NOTE: Surrogate model gradient was attempted (MobileNetV3-small) but failed —
# its gradient direction didn't transfer to EfficientNet's decision boundary
# (~80% success rate drop). Kept the loader functions in case future research
# finds a better surrogate, but disabled by default.
_USE_SURROGATE = os.getenv("MINER_USE_SURROGATE_GRAD", "0").strip() not in {"0", "false", "no"}


def _grad_and_margin(
    model: torch.nn.Module,
    x: torch.Tensor,
    target_index: int,
    objective: str,
    device: torch.device,
    pinned_alt_index: int | None = None,
    transfer_weight: float = 0.0,
    use_surrogate: bool = False,
) -> tuple[torch.Tensor, float]:
    """Combined grad+margin in a single forward pass.

    If `use_surrogate=True` AND surrogate model loaded, gradient is computed on
    MobileNetV3-small (5-10x faster) but the MARGIN (flip check) is still
    computed on the primary EfficientNet model — so we only accept flips that
    actually flip the validator's model.

    If transfer_weight > 0, also adds ResNet50 gradient (for stuck images).
    """
    target = torch.tensor([target_index], device=device, dtype=torch.long)

    # FAST PATH: when not using surrogate, compute grad+margin in ONE forward pass
    # (margin is derived from the same logits that produce the loss).
    if not use_surrogate:
        x_var = x.clone().detach().requires_grad_(True)
        with _amp_ctx(device):
            logits = logits_for_images(model, x_var.unsqueeze(0))
            if objective == "ce":
                loss = F.cross_entropy(logits, target)
            elif objective == "targeted" and pinned_alt_index is not None:
                loss = logits[0, pinned_alt_index] - logits[0, target_index]
            else:
                true_logit = logits[0, target_index]
                mask = torch.zeros_like(logits[0], dtype=torch.bool)
                mask[target_index] = True
                other_max = logits[0].masked_fill(mask, float("-inf")).max()
                loss = other_max - true_logit
        (grad,) = torch.autograd.grad(loss, x_var)
        with torch.no_grad():
            logits_f = logits[0].detach().float()
            masked = logits_f.clone()
            masked[target_index] = float("-inf")
            margin = float((masked.max() - logits_f[target_index]).item())
        return grad.to(x.dtype), margin

    # SLOW PATH (surrogate enabled): primary model for margin, surrogate for grad
    with torch.no_grad(), _amp_ctx(device):
        primary_logits = logits_for_images(model, x.unsqueeze(0))[0].float()
        masked = primary_logits.clone()
        masked[target_index] = float("-inf")
        margin = float((masked.max() - primary_logits[target_index]).item())

    grad_source_model = model
    grad_source_preprocess = None
    sur_model, sur_preprocess = _get_surrogate_model(device)
    if sur_model is not None:
        grad_source_model = sur_model
        grad_source_preprocess = sur_preprocess

    x_var = x.clone().detach().requires_grad_(True)
    with _amp_ctx(device):
        if grad_source_preprocess is not None:
            s_logits = grad_source_model(grad_source_preprocess(x_var.unsqueeze(0)))[0]
            logits = s_logits.unsqueeze(0)
        else:
            logits = logits_for_images(grad_source_model, x_var.unsqueeze(0))
        if objective == "ce":
            loss = F.cross_entropy(logits, target)
        elif objective == "targeted" and pinned_alt_index is not None:
            loss = logits[0, pinned_alt_index] - logits[0, target_index]
        else:
            true_logit = logits[0, target_index]
            mask = torch.zeros_like(logits[0], dtype=torch.bool)
            mask[target_index] = True
            other_max = logits[0].masked_fill(mask, float("-inf")).max()
            loss = other_max - true_logit
    (grad,) = torch.autograd.grad(loss, x_var)

    # Optional: add transferred gradient from ResNet50 for stuck cases.
    if transfer_weight > 0:
        t_model, t_preprocess = _get_transfer_model(device)
        if t_model is not None:
            try:
                x_var2 = x.clone().detach().requires_grad_(True)
                with _amp_ctx(device):
                    t_logits = t_model(t_preprocess(x_var2.unsqueeze(0)))[0]
                    # Use same objective on transfer model.
                    if objective == "ce":
                        t_loss = F.cross_entropy(t_logits.unsqueeze(0), target)
                    elif objective == "targeted" and pinned_alt_index is not None:
                        t_loss = t_logits[pinned_alt_index] - t_logits[target_index]
                    else:
                        t_true = t_logits[target_index]
                        t_mask = torch.zeros_like(t_logits, dtype=torch.bool)
                        t_mask[target_index] = True
                        t_other_max = t_logits.masked_fill(t_mask, float("-inf")).max()
                        t_loss = t_other_max - t_true
                (t_grad,) = torch.autograd.grad(t_loss, x_var2)
                # Normalize each gradient to unit L∞ then add weighted
                g_norm = grad.abs().max().clamp(min=1e-12)
                t_norm = t_grad.abs().max().clamp(min=1e-12)
                grad = grad / g_norm + transfer_weight * (t_grad.to(x.dtype) / t_norm)
            except Exception as exc:
                logger.debug(f"[MINER] transfer grad failed (using primary only): {exc}")

    return grad.to(x.dtype), margin


def compute_min_pixel_adv(
    model: torch.nn.Module,
    clean: torch.Tensor,
    target_index: int,
    device: torch.device,
    objective: str = "margin",
    max_iters: int = 3,
    bisect: bool = True,
    margin_threshold: float = 1.0,
) -> AttackResult:
    """Find the minimum set of ±1/255 pixel perturbations that flips the model's
    prediction off of target_index. See module docstring for algorithm.

    `margin_threshold` is the required logit gap (runner_up - target) for a flip
    to count as 'robust'. Higher = more reliable in the face of PNG-roundtrip
    float32 noise, but uses more pixels (slightly larger K, slightly worse rmse).
    Empirically 1.0 catches 100% of borderline cases on EfficientNetV2-M."""
    t0 = time.perf_counter()
    step = 1.0 / 255.0
    grad_calls = 0
    forward_calls = 0
    t_grad_ms = 0.0

    current_adv = clean.clone()
    used_mask = torch.zeros(clean.numel(), dtype=torch.bool, device=device)

    best_result: AttackResult | None = None

    for iter_idx in range(max(1, max_iters)):
        # ---- (1) gradient at current point ----
        g_t0 = time.perf_counter()
        grad = _grad_for_objective(model, current_adv, target_index, objective, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if iter_idx == 0:
            t_grad_ms = (time.perf_counter() - g_t0) * 1000.0
        grad_calls += 1

        # ---- (2) viable mask (direction × boundary × not-already-used) ----
        current_byte = (current_adv * 255.0).round()
        direction = torch.sign(grad)
        can_up = current_byte < 255.0
        can_down = current_byte > 0.0
        viable = ((direction > 0) & can_up) | ((direction < 0) & can_down)
        viable_flat = viable.flatten() & (~used_mask)
        saliency = grad.abs().flatten() * viable_flat.to(grad.dtype)

        max_K = int(viable_flat.sum().item())
        if max_K == 0:
            break

        sorted_idx = torch.argsort(saliency, descending=True)
        flat_dir = direction.flatten()
        flat_curr = current_adv.flatten()

        def apply_top_K(K: int) -> torch.Tensor:
            adv_flat = flat_curr.clone()
            topk = sorted_idx[:K]
            adv_flat[topk] = (flat_curr[topk] + flat_dir[topk] * step).clamp(0.0, 1.0)
            adv_flat = torch.round(adv_flat * 255.0) / 255.0
            return adv_flat.view_as(clean)

        def margin_at_K(adv: torch.Tensor) -> float:
            return _logit_margin(model, adv, target_index)

        # ---- (3) doubling search — accept K only if logit margin > threshold ----
        flipped_K: int | None = None
        flipped_adv: torch.Tensor | None = None
        K = 1
        while True:
            K_try = min(K, max_K)
            adv = apply_top_K(K_try)
            m = margin_at_K(adv)
            forward_calls += 1
            if m > margin_threshold:
                flipped_K = K_try
                flipped_adv = adv
                break
            if K_try >= max_K:
                break
            K *= 2

        if flipped_K is not None:
            # ---- (4) bisect for minimum K (still requiring robust margin) ----
            best_K = flipped_K
            best_adv = flipped_adv
            if bisect:
                lo = flipped_K // 2 + 1
                hi = flipped_K
                while lo < hi:
                    mid = (lo + hi) // 2
                    adv = apply_top_K(mid)
                    m = margin_at_K(adv)
                    forward_calls += 1
                    if m > margin_threshold:
                        best_K = mid
                        best_adv = adv
                        hi = mid
                    else:
                        lo = mid + 1

            t_total_ms = (time.perf_counter() - t0) * 1000.0
            # If this is iter > 0, K refers only to this iter's pixels — total
            # perturbed-pixel count is used_mask.sum() + best_K.
            total_K = int(used_mask.sum().item()) + best_K
            return AttackResult(
                adv=best_adv,
                K=total_K,
                max_K=int(viable_flat.sum().item()),
                forward_calls=forward_calls,
                grad_calls=grad_calls,
                flipped=True,
                t_grad_ms=t_grad_ms,
                t_total_ms=t_total_ms,
                iter_used=iter_idx + 1,
            )

        # ---- iterative fallback: apply HALF of viable in this direction, re-grad ----
        if iter_idx == max_iters - 1:
            # Last iter and still no flip — give up; return the all-viable
            # attempt (will score 0 as label_match_with_original).
            adv_all = apply_top_K(max_K)
            t_total_ms = (time.perf_counter() - t0) * 1000.0
            best_result = AttackResult(
                adv=adv_all,
                K=int(used_mask.sum().item()) + max_K,
                max_K=max_K,
                forward_calls=forward_calls,
                grad_calls=grad_calls,
                flipped=False,
                t_grad_ms=t_grad_ms,
                t_total_ms=t_total_ms,
                iter_used=iter_idx + 1,
            )
            break

        # Otherwise: commit ~half the viable budget along this gradient and
        # iterate. Half is a heuristic — large enough to actually move the
        # point, small enough to leave the next iter useful pixels.
        n_commit = max(1, max_K // 2)
        adv_commit = apply_top_K(n_commit)
        # Update used_mask: mark the committed positions.
        committed_idx = sorted_idx[:n_commit]
        used_mask[committed_idx] = True
        current_adv = adv_commit

    # Should be unreachable except via the "give up" branch above.
    if best_result is None:
        best_result = AttackResult(
            adv=current_adv,
            K=int(used_mask.sum().item()),
            max_K=0,
            forward_calls=forward_calls,
            grad_calls=grad_calls,
            flipped=False,
            t_grad_ms=t_grad_ms,
            t_total_ms=(time.perf_counter() - t0) * 1000.0,
            iter_used=max_iters,
        )
    return best_result


def _pick_pinned_alt(model: torch.nn.Module, x: torch.Tensor, target_index: int) -> int:
    """Pick the runner-up class (most-likely non-target) at point x.
    Used to pin a target class for targeted attacks."""
    with torch.no_grad():
        logits = model(model._preprocess(x.unsqueeze(0)))[0]
        masked = logits.clone()
        masked[target_index] = float("-inf")
        return int(masked.argmax().item())


def compute_min_pixel_adv_greedy(
    model: torch.nn.Module,
    clean: torch.Tensor,
    target_index: int,
    device: torch.device,
    objective: str = "margin",
    initial_step: int = 16,
    step_growth: float = 2.0,
    max_iters: int = 14,
    margin_threshold: float = 0.3,
    final_bisect: bool = True,
    step_bytes: int = 1,
    pinned_alt_index: int | None = None,
    transfer_weight: float = 0.0,
    global_prune: bool = False,
) -> AttackResult:
    """Iterative greedy attack: re-grad after each batch commit.

    Each iteration:
      1. Compute gradient at the CURRENT adv (not just clean).
      2. Pick top `step_now` viable+unused pixels by |grad|.
      3. Commit them (apply ±1/255 in grad direction, quantize).
      4. Check margin. If > threshold, we have a flip.

    Step size grows geometrically: initial_step, initial_step * step_growth, ...
    This gives few-pixel commits for easy images and large commits for hard ones,
    while the gradient adapts to the moving adversarial point each iter.

    After the first flipping iteration, optionally bisect WITHIN that last
    iter's commit to find the minimum K (rolls back the most-marginal pixels
    in that batch).
    """
    t0 = time.perf_counter()
    step = float(step_bytes) / 255.0
    step_bytes_f = float(step_bytes)
    used_mask = torch.zeros(clean.numel(), dtype=torch.bool, device=device)
    current_adv = clean.clone()
    grad_calls = 0
    forward_calls = 0
    t_grad_ms = 0.0
    flipped_iter = -1
    last_commit_idx: torch.Tensor | None = None
    pre_commit_adv: torch.Tensor | None = None

    # If objective='targeted' and no pinned class given, pick the clean's runner-up now.
    if objective == "targeted" and pinned_alt_index is None:
        pinned_alt_index = _pick_pinned_alt(model, clean, target_index)

    step_now = float(initial_step)
    for iter_idx in range(max_iters):
        g_t0 = time.perf_counter()
        # Combined: 1 forward + 1 backward gives BOTH gradient AND margin at current_adv.
        grad, margin_at_current = _grad_and_margin(
            model, current_adv, target_index, objective, device, pinned_alt_index,
            transfer_weight=transfer_weight, use_surrogate=_USE_SURROGATE,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        if iter_idx == 0:
            t_grad_ms = (time.perf_counter() - g_t0) * 1000.0
        grad_calls += 1
        forward_calls += 1

        # Short-circuit: if current_adv already flips with margin, we're done
        # (this triggers on iter≥1; iter 0 starts at clean which has negative margin).
        if margin_at_current > margin_threshold:
            flipped_iter = iter_idx - 1 if iter_idx > 0 else 0
            # ---- In-loop bisect: trim the LAST commit (iter_idx-1's batch) to
            # the smallest subset that still keeps margin > threshold. This is
            # where the real K reduction happens for the normal short-circuit
            # path (which previously skipped the post-loop bisect entirely).
            if final_bisect and last_commit_idx is not None and pre_commit_adv is not None:
                K_in_last = int(last_commit_idx.numel())
                if K_in_last >= 4:
                    lo, hi = 1, K_in_last
                    best_subset_K = K_in_last
                    best_adv_after = current_adv
                    while lo < hi:
                        mid = (lo + hi) // 2
                        subset = last_commit_idx[:mid]
                        flat_try = pre_commit_adv.flatten().clone()
                        flat_try[subset] = (
                            flat_try[subset] + last_commit_dirs[:mid] * step
                        ).clamp(0.0, 1.0)
                        flat_try = torch.round(flat_try * 255.0) / 255.0
                        adv_try = flat_try.view_as(clean)
                        m_try = _logit_margin(model, adv_try, target_index)
                        forward_calls += 1
                        if m_try > margin_threshold:
                            best_subset_K = mid
                            best_adv_after = adv_try
                            hi = mid
                        else:
                            lo = mid + 1
                    used_mask[last_commit_idx] = False
                    used_mask[last_commit_idx[:best_subset_K]] = True
                    current_adv = best_adv_after

            # ---- Optional global prune: try removing pixels from EARLIER iters too.
            # Sorted by current |grad|, prune the lowest-saliency K_remove pixels
            # and verify margin still holds. Done via binary search on prune count.
            if global_prune:
                committed_idx_now = used_mask.nonzero(as_tuple=True)[0]
                K_total = int(committed_idx_now.numel())
                if K_total >= 8:
                    # Compute gradient at current adv to rank committed pixels by importance
                    try:
                        cur_grad, _ = _grad_and_margin(
                            model, current_adv, target_index, objective, device, pinned_alt_index
                        )
                        forward_calls += 1
                        grad_calls += 1
                        # Saliency for each committed pixel: |grad at that position|
                        sal = cur_grad.flatten().abs()[committed_idx_now]
                        # Sort committed pixels by saliency descending (keep high-sal first)
                        _, order = sal.sort(descending=True)
                        sorted_committed = committed_idx_now[order]
                        # Build prune state: pre-commit was clean; we re-construct adv from clean + signs * step on top-N
                        # Use direction stored implicitly: adv_at_committed = clean + delta * step
                        # Just re-derive from current_adv - clean (sign per pixel)
                        flat_clean_full = clean.flatten()
                        flat_current = current_adv.flatten()
                        # Binary search: keep top K_keep pixels, find smallest K_keep that maintains margin
                        lo, hi = 1, K_total
                        best_keep = K_total
                        best_adv_global = current_adv
                        while lo < hi:
                            mid = (lo + hi) // 2
                            keep_idx = sorted_committed[:mid]
                            flat_try = flat_clean_full.clone()
                            # Apply each kept pixel's perturbation (sign comes from current vs clean)
                            delta_kept = flat_current[keep_idx] - flat_clean_full[keep_idx]
                            flat_try[keep_idx] = (flat_clean_full[keep_idx] + delta_kept).clamp(0.0, 1.0)
                            flat_try = torch.round(flat_try * 255.0) / 255.0
                            adv_try = flat_try.view_as(clean)
                            m_try = _logit_margin(model, adv_try, target_index)
                            forward_calls += 1
                            if m_try > margin_threshold:
                                best_keep = mid
                                best_adv_global = adv_try
                                hi = mid
                            else:
                                lo = mid + 1
                        if best_keep < K_total:
                            # Update used_mask to reflect kept pixels only
                            new_mask = torch.zeros_like(used_mask)
                            new_mask[sorted_committed[:best_keep]] = True
                            used_mask = new_mask
                            current_adv = best_adv_global
                    except Exception:
                        pass
            t_total_ms = (time.perf_counter() - t0) * 1000.0
            return AttackResult(
                adv=current_adv,
                K=int(used_mask.sum().item()),
                max_K=int(used_mask.numel()),
                forward_calls=forward_calls,
                grad_calls=grad_calls,
                flipped=True,
                t_grad_ms=t_grad_ms,
                t_total_ms=t_total_ms,
                iter_used=max(1, iter_idx),
            )

        current_byte = (current_adv * 255.0).round()
        direction = torch.sign(grad)
        # Boundary check: a position is "up-viable" if +step_bytes keeps it ≤ 255,
        # "down-viable" if -step_bytes keeps it ≥ 0.
        can_up = current_byte <= (255.0 - step_bytes_f)
        can_down = current_byte >= step_bytes_f
        viable = ((direction > 0) & can_up) | ((direction < 0) & can_down)
        viable_flat = viable.flatten() & (~used_mask)
        n_available = int(viable_flat.sum().item())
        if n_available == 0:
            break

        saliency = grad.abs().flatten() * viable_flat.to(grad.dtype)
        n_commit = min(int(round(step_now)), n_available)
        if n_commit <= 0:
            n_commit = 1
        _, top_idx = saliency.topk(n_commit)

        # Save state in case we want to bisect within this commit.
        pre_commit_adv = current_adv.clone()
        last_commit_idx = top_idx.clone()
        last_commit_dirs = direction.flatten()[top_idx].clone()

        # Commit pixels into current_adv (quantized to 1/255 grid).
        flat_curr = current_adv.flatten().clone()
        flat_dir = direction.flatten()
        flat_curr[top_idx] = (flat_curr[top_idx] + flat_dir[top_idx] * step).clamp(0.0, 1.0)
        flat_curr = torch.round(flat_curr * 255.0) / 255.0
        current_adv = flat_curr.view_as(clean)
        used_mask[top_idx] = True

        # Note: margin at NEW current_adv is checked at the START of the NEXT iter
        # (saves one forward pass per iter vs checking right here).
        step_now *= step_growth

    flipped = flipped_iter >= 0
    if not flipped:
        # Loop exhausted max_iters with no flip detected at the START of any iter.
        # The last current_adv was committed but not margin-checked. Do a final
        # check to either detect a flip we missed or accept defeat.
        final_margin = _logit_margin(model, current_adv, target_index)
        forward_calls += 1
        if final_margin > margin_threshold:
            flipped = True
            flipped_iter = max_iters - 1

    # Optional bisect within the last commit: roll back the least-salient pixels
    # in last_commit_idx and keep the smallest subset that still flips.
    if flipped and final_bisect and last_commit_idx is not None and pre_commit_adv is not None:
        K_in_last = int(last_commit_idx.numel())
        # last_commit_idx is in "topk" order (highest saliency first) per topk's
        # default. Bisect on prefix length.
        lo, hi = 1, K_in_last
        best_subset_K = K_in_last
        best_adv_after = current_adv
        while lo < hi:
            mid = (lo + hi) // 2
            subset = last_commit_idx[:mid]
            flat_try = pre_commit_adv.flatten().clone()
            flat_try[subset] = (flat_try[subset] + last_commit_dirs[:mid] * step).clamp(0.0, 1.0)
            flat_try = torch.round(flat_try * 255.0) / 255.0
            adv_try = flat_try.view_as(clean)
            m = _logit_margin(model, adv_try, target_index)
            forward_calls += 1
            if m > margin_threshold:
                best_subset_K = mid
                best_adv_after = adv_try
                hi = mid
            else:
                lo = mid + 1
        # Reconstruct used_mask to reflect only the kept subset of the last commit.
        used_mask[last_commit_idx] = False
        used_mask[last_commit_idx[:best_subset_K]] = True
        current_adv = best_adv_after

    t_total_ms = (time.perf_counter() - t0) * 1000.0
    return AttackResult(
        adv=current_adv,
        K=int(used_mask.sum().item()),
        max_K=int(viable_flat.sum().item()) if 'viable_flat' in locals() else 0,
        forward_calls=forward_calls,
        grad_calls=grad_calls,
        flipped=flipped,
        t_grad_ms=t_grad_ms,
        t_total_ms=t_total_ms,
        iter_used=grad_calls,
    )


def compute_min_pixel_adv_escalating(
    model: torch.nn.Module,
    clean: torch.Tensor,
    target_index: int,
    device: torch.device,
    *,
    objective: str = "margin",
    initial_step: int = 64,
    step_growth: float = 2.0,
    max_iters: int = 10,
    margin_threshold: float = 0.3,
    step_bytes_schedule: tuple[int, ...] = (1, 2, 4, 7),
    min_ssim: float = 0.98,
    try_targeted_fallback: bool = True,
) -> AttackResult:
    """Escalating L∞ budget: try greedy at step_bytes=1 first. If that fails,
    retry at step_bytes=2, then 4, then 7. Stop at the first step_bytes that
    flips AND passes the SSIM gate.

    The validator's max_linf_delta=0.03 = 7.65/255, so step_bytes up to 7 is
    legal. Larger step tanks linf_score (step=2 → linf_score=0.67 vs 0.93 at
    step=1), but flipping at score=0.5 beats 0 on a hard image.

    `try_targeted_fallback`: if all step_bytes failed with margin objective,
    retry the whole schedule once with targeted (pinned-runner-up) attack.
    Sometimes finds a flip the moving-runner-up gradient can't."""
    final_result: AttackResult | None = None
    total_grad = 0
    total_fwd = 0
    t_start = time.perf_counter()
    last_result: AttackResult | None = None
    objectives_to_try = ["margin"] + (["targeted"] if try_targeted_fallback else [])

    for obj in objectives_to_try:
        for sb in step_bytes_schedule:
            result = compute_min_pixel_adv_greedy(
                model=model, clean=clean, target_index=target_index, device=device,
                objective=obj,
                initial_step=initial_step, step_growth=step_growth, max_iters=max_iters,
                margin_threshold=margin_threshold,
                final_bisect=False,
                step_bytes=sb,
            )
            total_grad += result.grad_calls
            total_fwd += result.forward_calls
            last_result = result
            if not result.flipped:
                continue
            # Safety gate: also check SSIM ≥ 0.98 (validator's threshold). For
            # step_bytes ≥ 2, dense perturbations can violate SSIM even with
            # the label flipped — skip those levels.
            ssim = _ssim_local(clean, result.adv)
            if ssim < min_ssim:
                continue
            final_result = AttackResult(
                adv=result.adv, K=result.K, max_K=result.max_K,
                forward_calls=total_fwd, grad_calls=total_grad,
                flipped=True, t_grad_ms=result.t_grad_ms,
                t_total_ms=(time.perf_counter() - t_start) * 1000.0,
                iter_used=result.iter_used,
            )
            break
        if final_result is not None:
            break

    if final_result is None:
        # Everything failed — submit last attempted adv (validator will score 0).
        ref = last_result
        final_result = AttackResult(
            adv=ref.adv if ref else clean,
            K=ref.K if ref else 0,
            max_K=ref.max_K if ref else 0,
            forward_calls=total_fwd,
            grad_calls=total_grad,
            flipped=False,
            t_grad_ms=ref.t_grad_ms if ref else 0.0,
            t_total_ms=(time.perf_counter() - t_start) * 1000.0,
            iter_used=ref.iter_used if ref else 0,
        )
    return final_result


def compute_min_pixel_adv_guarantee(
    model: torch.nn.Module,
    clean: torch.Tensor,
    target_index: int,
    device: torch.device,
    *,
    objective: str = "margin",
    initial_step: int = 16,
    step_growth: float = 1.7,
    max_iters: int = 16,
    margin_threshold: float = 0.2,
    n_alt_classes: int = 8,
    min_ssim: float = 0.98,
    budget_ms: float = 8000.0,
) -> AttackResult:
    """100%-success-targeted attack: exhausts alt-class targeted attacks until
    one flips with SSIM ≥ 0.98.

    Phase plan (ordered cheapest → most expensive):
      1. Standard escalating (step_bytes 1→2→4→7, margin objective) — handles ~95%
      2. Top-1 alt class (runner-up) targeted, step_bytes 1→2→4→7
      3. Top-2 through top-N alt classes targeted, step_bytes 1→2→4
      4. Top-2 through top-N alt classes targeted, step_bytes 7 (last resort)

    Stops at first attempt where:
      - `_logit_margin(adv, target) > margin_threshold` AND
      - `_ssim_local(clean, adv) ≥ min_ssim` AND
      - `norm(adv - clean) ≤ 7/255` (validator's max_linf_delta)

    Bounded by `budget_ms` total wall time — stops trying new attempts once budget
    runs out, returning the last attempt (which the validator scores as 0).
    """
    t_start = time.perf_counter()

    def time_remaining_ms() -> float:
        return budget_ms - (time.perf_counter() - t_start) * 1000.0

    def try_one(obj: str, sb: int, alt: int | None, do_bisect: bool = False, do_global_prune: bool = False) -> AttackResult:
        nonlocal total_fwd, total_grad
        res = compute_min_pixel_adv_greedy(
            model=model, clean=clean, target_index=target_index, device=device,
            objective=obj,
            initial_step=initial_step, step_growth=step_growth, max_iters=max_iters,
            margin_threshold=margin_threshold,
            final_bisect=do_bisect, step_bytes=sb,
            pinned_alt_index=alt,
            global_prune=do_global_prune,
        )
        total_fwd += res.forward_calls
        total_grad += res.grad_calls
        return res

    def accept(res: AttackResult) -> bool:
        if not res.flipped:
            return False
        # SSIM gate
        if _ssim_local(clean, res.adv) < min_ssim:
            return False
        # Norm gate (defensive — should always pass since attack respects step_bytes)
        if float((res.adv - clean).abs().max().item()) > 7.0 / 255.0 + 1e-9:
            return False
        return True

    total_fwd = 0
    total_grad = 0
    last_res: AttackResult | None = None

    # Compute alt-class candidates once from clean logits (top-N most-confident
    # non-target classes — most likely flip targets).
    with torch.no_grad(), _amp_ctx(device):
        logits_clean = model(model._preprocess(clean.unsqueeze(0)))[0].float()
        masked = logits_clean.clone()
        masked[target_index] = float("-inf")
        n_alts_eff = max(1, min(n_alt_classes, int(masked.numel()) - 1))
        alt_class_indices = masked.topk(n_alts_eff).indices.tolist()

    # ----- Phase 1: standard escalating (margin objective, step 1→2→4→7) -----
    # With SPEED_WEIGHT=0 and cudnn deterministic, bisect is safe to enable at every
    # step_bytes — reduces K substantially without introducing false-positive flips.
    for sb in (1, 2, 4, 7):
        if time_remaining_ms() < 500:
            break
        # Bisect at all step_bytes when budget permits — each bisect adds ~log2(K_in_last) fwds.
        do_bisect = time_remaining_ms() > 2500
        res = try_one(obj="margin", sb=sb, alt=None, do_bisect=do_bisect)
        last_res = res
        if accept(res):
            return AttackResult(
                adv=res.adv, K=res.K, max_K=res.max_K,
                forward_calls=total_fwd, grad_calls=total_grad,
                flipped=True, t_grad_ms=res.t_grad_ms,
                t_total_ms=(time.perf_counter() - t_start) * 1000.0,
                iter_used=res.iter_used,
            )

    # ----- Phase 2: targeted with runner-up alt class, step 1→2→4→7 -----
    runner_up = alt_class_indices[0]
    for sb in (1, 2, 4, 7):
        if time_remaining_ms() < 500:
            break
        res = try_one(obj="targeted", sb=sb, alt=runner_up)
        last_res = res
        if accept(res):
            return AttackResult(
                adv=res.adv, K=res.K, max_K=res.max_K,
                forward_calls=total_fwd, grad_calls=total_grad,
                flipped=True, t_grad_ms=res.t_grad_ms,
                t_total_ms=(time.perf_counter() - t_start) * 1000.0,
                iter_used=res.iter_used,
            )

    # ----- Phase 3: top-2..N alt classes, step 1→2→4 (skip 7 to save budget) -----
    for sb in (1, 2, 4):
        if time_remaining_ms() < 500:
            break
        for alt in alt_class_indices[1:]:
            if time_remaining_ms() < 500:
                break
            res = try_one(obj="targeted", sb=sb, alt=alt)
            last_res = res
            if accept(res):
                return AttackResult(
                    adv=res.adv, K=res.K, max_K=res.max_K,
                    forward_calls=total_fwd, grad_calls=total_grad,
                    flipped=True, t_grad_ms=res.t_grad_ms,
                    t_total_ms=(time.perf_counter() - t_start) * 1000.0,
                    iter_used=res.iter_used,
                )

    # ----- Phase 4: top-2..N alt classes at step_bytes=7 (last resort) -----
    for alt in alt_class_indices[1:]:
        if time_remaining_ms() < 500:
            break
        res = try_one(obj="targeted", sb=7, alt=alt)
        last_res = res
        if accept(res):
            return AttackResult(
                adv=res.adv, K=res.K, max_K=res.max_K,
                forward_calls=total_fwd, grad_calls=total_grad,
                flipped=True, t_grad_ms=res.t_grad_ms,
                t_total_ms=(time.perf_counter() - t_start) * 1000.0,
                iter_used=res.iter_used,
            )

    # ----- Phase 4.5: TRANSFERRED gradient (ResNet50) for stuck images -----
    # When EfficientNet's own gradient can't crack an image, ResNet50's gradient
    # often points in a different direction that does flip it.
    for sb in (1, 2, 4):
        if time_remaining_ms() < 600:
            break
        res = compute_min_pixel_adv_greedy(
            model=model, clean=clean, target_index=target_index, device=device,
            objective="margin",
            initial_step=initial_step, step_growth=step_growth, max_iters=max_iters,
            margin_threshold=margin_threshold,
            final_bisect=False, step_bytes=sb,
            transfer_weight=1.0,  # equal weight to primary gradient
        )
        total_fwd += res.forward_calls
        total_grad += res.grad_calls
        last_res = res
        if accept(res):
            return AttackResult(
                adv=res.adv, K=res.K, max_K=res.max_K,
                forward_calls=total_fwd, grad_calls=total_grad,
                flipped=True, t_grad_ms=res.t_grad_ms,
                t_total_ms=(time.perf_counter() - t_start) * 1000.0,
                iter_used=res.iter_used,
            )

    # ----- Phase 5: random-direction brute force at step_bytes=7 (gradient-free) -----
    # For images so model-confident that no gradient direction flips them, try
    # uniform random ±1-byte directions. Sometimes a random perturbation crosses
    # an unexpected decision boundary that the gradient misses.
    rng = torch.Generator(device=device).manual_seed(0)
    for restart_idx in range(10):
        if time_remaining_ms() < 200:
            break
        # Random ±1 direction tensor for ALL pixels
        random_dir = (torch.randint(0, 2, clean.shape, generator=rng, device=device) * 2 - 1).to(clean.dtype)
        # Viable: pixel stays in [0, 255] after ±7/255 step in chosen direction
        clean_byte = (clean * 255.0).round()
        can_up = clean_byte <= 248.0
        can_down = clean_byte >= 7.0
        viable = ((random_dir > 0) & can_up) | ((random_dir < 0) & can_down)
        # Apply step=7/255 perturbation in random direction at viable positions only
        adv = clean + random_dir * (7.0 / 255.0) * viable.to(clean.dtype)
        adv = adv.clamp(0.0, 1.0)
        adv = torch.round(adv * 255.0) / 255.0
        total_fwd += 1
        margin = _logit_margin(model, adv, target_index)
        if margin > margin_threshold:
            ssim = _ssim_local(clean, adv)
            if ssim >= min_ssim:
                K_count = int(viable.sum().item())
                last_res = AttackResult(
                    adv=adv, K=K_count, max_K=K_count,
                    forward_calls=total_fwd, grad_calls=total_grad,
                    flipped=True, t_grad_ms=0.0,
                    t_total_ms=(time.perf_counter() - t_start) * 1000.0,
                    iter_used=1,
                )
                return last_res

    # ----- Phase 6: random-direction brute force at SMALLER step_bytes (for SSIM compliance) -----
    # If step=7 random was too aggressive for SSIM, try smaller steps. Each is a
    # single forward pass so cheap.
    for sb_try in (4, 3, 2):
        for restart_idx in range(5):
            if time_remaining_ms() < 200:
                break
            random_dir = (torch.randint(0, 2, clean.shape, generator=rng, device=device) * 2 - 1).to(clean.dtype)
            clean_byte = (clean * 255.0).round()
            can_up = clean_byte <= (255.0 - sb_try)
            can_down = clean_byte >= sb_try
            viable = ((random_dir > 0) & can_up) | ((random_dir < 0) & can_down)
            adv = clean + random_dir * (float(sb_try) / 255.0) * viable.to(clean.dtype)
            adv = adv.clamp(0.0, 1.0)
            adv = torch.round(adv * 255.0) / 255.0
            total_fwd += 1
            margin = _logit_margin(model, adv, target_index)
            if margin > margin_threshold:
                ssim = _ssim_local(clean, adv)
                if ssim >= min_ssim:
                    K_count = int(viable.sum().item())
                    last_res = AttackResult(
                        adv=adv, K=K_count, max_K=K_count,
                        forward_calls=total_fwd, grad_calls=total_grad,
                        flipped=True, t_grad_ms=0.0,
                        t_total_ms=(time.perf_counter() - t_start) * 1000.0,
                        iter_used=1,
                    )
                    return last_res

    # All phases exhausted — return last attempt (validator will score 0).
    ref = last_res
    return AttackResult(
        adv=ref.adv if ref else clean,
        K=ref.K if ref else 0,
        max_K=ref.max_K if ref else 0,
        forward_calls=total_fwd,
        grad_calls=total_grad,
        flipped=False,
        t_grad_ms=ref.t_grad_ms if ref else 0.0,
        t_total_ms=(time.perf_counter() - t_start) * 1000.0,
        iter_used=ref.iter_used if ref else 0,
    )


def compute_min_pixel_adv_with_restarts(
    model: torch.nn.Module,
    clean: torch.Tensor,
    target_index: int,
    device: torch.device,
    *,
    objective: str = "margin",
    initial_step: int = 16,
    step_growth: float = 1.7,
    max_iters: int = 16,
    margin_threshold: float = 0.2,
    n_restarts: int = 3,
    restart_init_K: int = 8,
    seed: int = 0,
) -> AttackResult:
    """Random-restart wrapper: run escalating attack at clean first.
    If it FAILS to flip, try up to n_restarts more times, each starting from
    `clean + ±1/255` perturbation on `restart_init_K` random viable pixels.

    The different starting point changes the gradient direction (because of
    nonlinearities in the model). Often a hard image that won't flip from the
    clean gradient direction WILL flip from a perturbed starting point.

    No cost on easy images (they flip in the first try, no restarts run).
    Cost on hard images: up to n_restarts × escalating attack time."""
    t_start = time.perf_counter()
    gen = torch.Generator(device=device).manual_seed(seed)
    step = 1.0 / 255.0
    total_grad = 0
    total_fwd = 0
    best_result: AttackResult | None = None

    for attempt_idx in range(n_restarts + 1):
        if attempt_idx == 0:
            seed_adv = clean
        else:
            # Random ±1 byte step on K random pixel positions (flat).
            N = clean.numel()
            flat_clean = clean.flatten()
            # Pick restart_init_K random viable indices (not at boundary on chosen direction)
            random_dir = (torch.randint(0, 2, (N,), generator=gen, device=device) * 2 - 1).to(clean.dtype)
            current_byte = (flat_clean * 255.0).round()
            can_up = current_byte < 255.0
            can_down = current_byte > 0.0
            viable_flat = ((random_dir > 0) & can_up) | ((random_dir < 0) & can_down)
            viable_idx = viable_flat.nonzero(as_tuple=True)[0]
            if viable_idx.numel() == 0:
                continue
            n_pick = min(restart_init_K, int(viable_idx.numel()))
            perm = torch.randperm(int(viable_idx.numel()), generator=gen, device=device)[:n_pick]
            pick = viable_idx[perm]
            seed_flat = flat_clean.clone()
            seed_flat[pick] = (flat_clean[pick] + random_dir[pick] * step).clamp(0.0, 1.0)
            seed_flat = torch.round(seed_flat * 255.0) / 255.0
            seed_adv = seed_flat.view_as(clean)

        result = compute_min_pixel_adv_escalating(
            model=model, clean=seed_adv, target_index=target_index, device=device,
            objective=objective,
            initial_step=initial_step, step_growth=step_growth, max_iters=max_iters,
            margin_threshold=margin_threshold,
        )
        total_grad += result.grad_calls
        total_fwd += result.forward_calls

        if result.flipped:
            # Defensive: if random init noise combined with escalation overcommitted
            # past validator's 0.03 (= 7.65/255) max gate, reject this restart.
            norm_vs_clean = float((result.adv - clean).abs().max().item())
            if norm_vs_clean > 7.0 / 255.0 + 1e-9:
                continue
            if best_result is None or result.K < best_result.K:
                best_result = AttackResult(
                    adv=result.adv,
                    K=result.K,
                    max_K=result.max_K,
                    forward_calls=total_fwd,
                    grad_calls=total_grad,
                    flipped=True,
                    t_grad_ms=result.t_grad_ms,
                    t_total_ms=(time.perf_counter() - t_start) * 1000.0,
                    iter_used=result.iter_used,
                )
            # First successful flip is enough — break on success of the FIRST
            # attempt (cheapest); only retry if initial attempt failed.
            if attempt_idx == 0:
                return best_result
            else:
                # On restart success, return immediately too (smallest K so far).
                return best_result

    if best_result is None:
        # All restarts failed — return the last result we saw.
        return AttackResult(
            adv=result.adv, K=result.K, max_K=result.max_K,
            forward_calls=total_fwd, grad_calls=total_grad,
            flipped=False, t_grad_ms=result.t_grad_ms,
            t_total_ms=(time.perf_counter() - t_start) * 1000.0,
            iter_used=result.iter_used,
        )
    return best_result


def _validator_score_estimate(clean: torch.Tensor, adv: torch.Tensor) -> float:
    """Faithful port of validator.verify_and_score's score under the current
    weighting (SPEED_WEIGHT=0, PERTURBATION_WEIGHT=1). Returns 0.0 if an L∞
    hard gate would fail. Does NOT check SSIM/PSNR/flip — caller verifies those
    separately. Used to rank candidate attacks by what the validator will pay."""
    delta = adv - clean
    norm = float(delta.abs().max().item())
    if norm < 0.003 or norm > 0.03:
        return 0.0
    rmse = float(torch.sqrt(torch.mean(delta ** 2)).item())
    linf_ratio = min(max((norm - 0.003) / (0.03 - 0.003), 0.0), 1.0)
    rmse_ratio = min(max(rmse / 0.03, 0.0), 1.0)
    linf_score = (1.0 - linf_ratio) ** 2
    rmse_score = (1.0 - rmse_ratio) ** 2
    return 0.7 * linf_score + 0.3 * rmse_score


def _dense_step1_flip(
    model: torch.nn.Module,
    clean: torch.Tensor,
    target_index: int,
    device: torch.device,
    n_iters: int = 5,
) -> tuple[torch.Tensor, bool, int]:
    """SSIM-safe last-resort attack — perturb EVERY viable pixel by ±1/255 along
    the gradient sign. The L∞ norm stays exactly 1/255, so it always clears the
    validator's SSIM gate (a uniform ±1/255 shift gives SSIM ≈ 0.99 even fully
    dense — cf. live miners scoring ~0.88 at norm=1/255, ssim=0.989).

    This is what a step_bytes>1 escalation must NEVER beat: a ±7/255 dense flip
    fails SSIM (~0.92) → score 0, whereas this scores ~0.88. A few sign-refine
    iterations. Returns (adv, flipped, K)."""
    flat_clean = clean.flatten()
    step = 1.0 / 255.0
    cb = (flat_clean * 255.0).round()
    can_up = cb < 255.0
    can_down = cb > 0.0
    best = clean.clone()
    best_m = _logit_margin(model, best, target_index)
    cur = clean.clone()
    for _ in range(max(1, n_iters)):
        grad, _m = _grad_and_margin(model, cur, target_index, "margin", device)
        gf = grad.flatten()
        dir_pos = gf > 0
        viable = (dir_pos & can_up) | ((~dir_pos) & can_down)
        delta = torch.where(viable, torch.sign(gf) * step, torch.zeros_like(gf))
        adv_flat = torch.round((flat_clean + delta).clamp(0.0, 1.0) * 255.0) / 255.0
        cur = adv_flat.view_as(clean)
        m = _logit_margin(model, cur, target_index)
        if m > best_m:
            best_m = m
            best = cur
    K = int(((best - clean).flatten().abs() > 0.5 / 255.0).sum().item())
    return best, (best_m > 0.0), K


def minimize_K_iterative(
    model: torch.nn.Module,
    clean: torch.Tensor,
    adv: torch.Tensor,
    target_index: int,
    device: torch.device,
    *,
    margin_threshold: float = 0.2,
    budget_ms: float = 6000.0,
    max_passes: int = 24,
) -> tuple[torch.Tensor, int, int]:
    """Backward elimination ('greedy decreasing', cf. GreedyFool).

    Given an `adv` that already flips the prediction, iteratively revert the
    least-useful perturbed pixels back to `clean` while the flip survives
    (logit margin > threshold). The gradient is RE-COMPUTED after every pass so
    the saliency ranking adapts to the shrinking perturbation — this is what
    turns a crude high-K flip (14-45% of the image) into a near-minimal-K one
    without changing per-pixel magnitude or risking the flip.

    Each pass binary-searches the largest removable PREFIX of the help-sorted
    active pixels. A non-prefix group scan was benchmarked and REJECTED: its
    forward-probe cost stole budget from the re-gradient passes (which drive far
    more K reduction than removal-set shape), making K worse. Spending the whole
    budget on cheap prefix removals + frequent re-gradient wins — hence the high
    `max_passes`.

    Returns (minimized_adv, forward_calls, grad_calls). The result is always a
    verified flip with K <= the input's K (monotone improvement)."""
    t0 = time.perf_counter()
    flat_clean = clean.flatten()
    current = adv.clone()
    fwd = 0
    grad_calls = 0
    thresh_byte = 0.5 / 255.0

    for _pass in range(max_passes):
        if (time.perf_counter() - t0) * 1000.0 > budget_ms:
            break
        flat_cur = current.flatten()
        delta = flat_cur - flat_clean
        active = (delta.abs() > thresh_byte).nonzero(as_tuple=True)[0]
        K = int(active.numel())
        if K <= 1:
            break

        # Gradient of the margin-increasing loss at the CURRENT adv.
        grad, margin_cur = _grad_and_margin(
            model, current, target_index, "margin", device
        )
        grad_calls += 1
        fwd += 1
        if margin_cur <= margin_threshold:
            # Current point no longer robustly flips — keep last good, stop.
            break

        # Per-pixel helpfulness ≈ grad · delta (first-order margin contribution).
        # Least-helpful pixels first — those are the safest to revert.
        gflat = grad.flatten()
        help_score = gflat[active] * delta[active]
        active_sorted = active[torch.argsort(help_score)]

        # Binary search the largest prefix of least-helpful pixels we can revert
        # while the flip survives. Verified by a real forward at every probe.
        lo, hi = 0, K
        best_m = 0
        best_adv_pass = current
        while lo < hi:
            mid = (lo + hi + 1) // 2
            trial = flat_cur.clone()
            trial[active_sorted[:mid]] = flat_clean[active_sorted[:mid]]
            trial_img = (torch.round(trial * 255.0) / 255.0).view_as(clean)
            m = _logit_margin(model, trial_img, target_index)
            fwd += 1
            if m > margin_threshold:
                best_m = mid
                best_adv_pass = trial_img
                lo = mid
            else:
                hi = mid - 1

        if best_m == 0:
            break  # converged — cannot revert even the least-helpful pixel
        current = best_adv_pass

    return current, fwd, grad_calls


def compute_min_pixel_adv_minimal(
    model: torch.nn.Module,
    clean: torch.Tensor,
    target_index: int,
    device: torch.device,
    *,
    objective: str = "margin",
    margin_threshold: float = 0.2,
    minimize_margin: float = 0.15,
    n_alt_classes: int = 3,
    min_ssim: float = 0.98,
    budget_ms: float = 8000.0,
    find_initial_step: int = 64,
    find_step_growth: float = 2.0,
    find_max_iters: int = 18,
) -> AttackResult:
    """Two-phase minimum-K attack — the SPEED_WEIGHT=0 era design.

    Phase FIND: get *any* single-byte flip, fast and reliably. A geometric
      escalation (64·2^k) at step_bytes=1 commits enough pixels to flip even the
      hardest images (which empirically flip with a ±1/255 perturbation on
      <=~45% of pixels). K is irrelevant here — only the flip matters.
    Phase MINIMIZE: `minimize_K_iterative` strips the redundant pixels, spending
      the bulk of the validator budget (there is no speed penalty). It targets a
      lower `minimize_margin` than FIND's `margin_threshold` — the validator only
      needs margin > 0 to count a flip, so the gap between the two thresholds is
      pure slack the minimizer uses to remove more pixels, while the submitted
      adv still keeps a `minimize_margin` safety buffer.

    Unlike `compute_min_pixel_adv_guarantee` (which RETURNS the first flip — on a
    hard image a 14-45%-of-image blob), this treats the crude flip as a mere
    starting point and reduces it. For easy images it also tries targeted flips
    toward the top alt classes and keeps the highest-scoring minimized result."""
    t_start = time.perf_counter()

    def remaining_ms() -> float:
        return budget_ms - (time.perf_counter() - t_start) * 1000.0

    total_fwd = 0
    total_grad = 0

    def find(obj: str, alt: int | None):
        nonlocal total_fwd, total_grad
        r = compute_min_pixel_adv_greedy(
            model, clean, target_index, device,
            objective=obj, initial_step=find_initial_step,
            step_growth=find_step_growth, max_iters=find_max_iters,
            margin_threshold=margin_threshold, final_bisect=False,
            step_bytes=1, pinned_alt_index=alt,
        )
        total_fwd += r.forward_calls
        total_grad += r.grad_calls
        return r

    # ---- Phase FIND: collect single-byte flips from several strategies ----
    flips: list[tuple[int, torch.Tensor]] = []  # (K, adv)
    r = find("margin", None)
    margin_find_ms = (time.perf_counter() - t_start) * 1000.0
    if r.flipped:
        flips.append((r.K, r.adv))

    # Targeted strategies only for "easy" images (margin FIND was fast) — on hard
    # images we'd rather spend that time on MINIMIZE than on extra FINDs.
    if margin_find_ms < 1500.0 and remaining_ms() > 3000.0:
        with torch.no_grad(), _amp_ctx(device):
            logits_clean = model(model._preprocess(clean.unsqueeze(0)))[0].float()
            masked = logits_clean.clone()
            masked[target_index] = float("-inf")
            n_alts = max(1, min(n_alt_classes, int(masked.numel()) - 1))
            alt_indices = masked.topk(n_alts).indices.tolist()
        for alt in alt_indices:
            if remaining_ms() < 2500.0:
                break
            tr = find("targeted", alt)
            if tr.flipped:
                flips.append((tr.K, tr.adv))

    # ---- Phase MINIMIZE: reduce K on the most promising starting point(s) ----
    candidates: list[tuple[float, int, torch.Tensor]] = []  # (score, K, adv)

    def minimize_and_record(adv: torch.Tensor, budget_for_min: float) -> None:
        nonlocal total_fwd, total_grad
        mini, fwd, gc = minimize_K_iterative(
            model, clean, adv, target_index, device,
            margin_threshold=minimize_margin, budget_ms=budget_for_min,
        )
        total_fwd += fwd + 1
        total_grad += gc
        if _logit_margin(model, mini, target_index) <= minimize_margin:
            return
        if _ssim_local(clean, mini) < min_ssim:
            return
        if float((mini - clean).abs().max().item()) > 7.0 / 255.0 + 1e-9:
            return
        K = int(((mini - clean).flatten().abs() > 0.5 / 255.0).sum().item())
        candidates.append((_validator_score_estimate(clean, mini), K, mini))

    if flips:
        flips.sort(key=lambda f: f[0])  # lowest starting K first
        to_minimize = flips[:2]
        for idx, (_, adv0) in enumerate(to_minimize):
            if remaining_ms() < 900.0:
                break
            # First (lowest-K) start gets the lion's share of the budget.
            share = 0.65 if (idx == 0 and len(to_minimize) > 1) else 1.0
            budget_for_min = max(600.0, (remaining_ms() - 800.0) * share)
            minimize_and_record(adv0, budget_for_min)

    if candidates:
        candidates.sort(key=lambda c: c[0], reverse=True)
        _, best_K, best_adv = candidates[0]
        return AttackResult(
            adv=best_adv, K=best_K, max_K=int(clean.numel()),
            forward_calls=total_fwd, grad_calls=total_grad,
            flipped=True, t_grad_ms=margin_find_ms,
            t_total_ms=(time.perf_counter() - t_start) * 1000.0,
            iter_used=len(candidates),
        )

    # No step_bytes=1 flip survived — fall back to the exhaustive guarantee
    # attack (which escalates to step_bytes 2/4/7), then minimize that too.
    fb = compute_min_pixel_adv_guarantee(
        model, clean, target_index, device,
        objective=objective, margin_threshold=margin_threshold,
        budget_ms=max(600.0, remaining_ms() - 200.0),
    )
    total_fwd += fb.forward_calls
    total_grad += fb.grad_calls
    if fb.flipped and remaining_ms() > 900.0:
        minimize_and_record(fb.adv, max(600.0, remaining_ms() - 700.0))
        if candidates:
            _, best_K, best_adv = candidates[0]
            return AttackResult(
                adv=best_adv, K=best_K, max_K=int(clean.numel()),
                forward_calls=total_fwd, grad_calls=total_grad,
                flipped=True, t_grad_ms=margin_find_ms,
                t_total_ms=(time.perf_counter() - t_start) * 1000.0,
                iter_used=1,
            )
    return AttackResult(
        adv=fb.adv, K=fb.K, max_K=fb.max_K,
        forward_calls=total_fwd, grad_calls=total_grad,
        flipped=fb.flipped, t_grad_ms=margin_find_ms,
        t_total_ms=(time.perf_counter() - t_start) * 1000.0,
        iter_used=fb.iter_used,
    )


def _iht_run(
    model: torch.nn.Module,
    clean: torch.Tensor,
    target_index: int,
    device: torch.device,
    *,
    K: int,
    start_adv: torch.Tensor,
    n_iters: int,
    momentum: float = 0.5,
) -> tuple[torch.Tensor, float, int, int]:
    """One iterative-hard-thresholding run at a fixed support size K.

    Each iteration: gradient of the margin loss at the current adv → RE-SELECT
    the top-K pixels by |momentum-smoothed gradient| (viable direction only) →
    set them to ±1/255, everything else to 0. The support is recomputed from
    scratch every step, so pixels relocate toward the globally-best K — the
    thing pure pruning structurally cannot do.

    Returns (highest-margin K-pixel adv seen, that margin, fwd, grad)."""
    flat_clean = clean.flatten()
    step = 1.0 / 255.0
    cb = (flat_clean * 255.0).round()
    can_up = cb < 255.0
    can_down = cb > 0.0
    cur = start_adv
    g_acc: torch.Tensor | None = None
    best_adv = cur
    best_margin = _logit_margin(model, cur, target_index)
    fwd = 1
    grad_calls = 0
    for _ in range(max(1, n_iters)):
        grad, _m = _grad_and_margin(model, cur, target_index, "margin", device)
        grad_calls += 1
        fwd += 1
        g = grad.flatten()
        g_acc = g if g_acc is None else (momentum * g_acc + g)
        dir_pos = g_acc > 0
        viable = (dir_pos & can_up) | ((~dir_pos) & can_down)
        score = g_acc.abs() * viable.to(g_acc.dtype)
        k = min(int(K), int(viable.sum().item()))
        if k <= 0:
            break
        topk = torch.topk(score, k).indices
        delta = torch.zeros_like(flat_clean)
        delta[topk] = torch.sign(g_acc[topk]) * step
        adv_flat = torch.round((flat_clean + delta).clamp(0.0, 1.0) * 255.0) / 255.0
        cur = adv_flat.view_as(clean)
        m = _logit_margin(model, cur, target_index)
        fwd += 1
        if m > best_margin:
            best_margin = m
            best_adv = cur
    return best_adv, best_margin, fwd, grad_calls


def compute_min_pixel_adv_iht(
    model: torch.nn.Module,
    clean: torch.Tensor,
    target_index: int,
    device: torch.device,
    *,
    objective: str = "margin",
    margin_threshold: float = 0.2,
    minimize_margin: float = 0.15,
    min_ssim: float = 0.98,
    budget_ms: float = 6000.0,
    find_initial_step: int = 64,
    find_step_growth: float = 2.0,
    find_max_iters: int = 18,
    iht_iters_first: int = 12,
    iht_iters_warm: int = 6,
    shrink_factor: float = 0.55,
) -> AttackResult:
    """Minimum-K attack via support-reselecting sparse optimization (IHT).

    Phase FIND: any single-byte flip (geometric greedy) — an upper bound on K.
    Phase IHT-SHRINK: geometric descent on K, then bisect the failing bracket;
      every candidate K is solved by `_iht_run`, which RE-SELECTS the support
      each iteration. Unlike `minimal`'s prune (subtractive — permanently locked
      to FIND's committed pixel set), IHT relocates pixels and can reach a
      K-set FIND never committed. That is what closes the gap to champion on
      medium images, where prune plateaus at 5-10x champion's K."""
    t_start = time.perf_counter()

    def remaining_ms() -> float:
        return budget_ms - (time.perf_counter() - t_start) * 1000.0

    def K_of(adv: torch.Tensor) -> int:
        return int(((adv - clean).flatten().abs() > 0.5 / 255.0).sum().item())

    total_fwd = 0
    total_grad = 0

    # ---- Phase FIND ----
    find = compute_min_pixel_adv_greedy(
        model, clean, target_index, device, objective="margin",
        initial_step=find_initial_step, step_growth=find_step_growth,
        max_iters=find_max_iters, margin_threshold=margin_threshold,
        final_bisect=False, step_bytes=1,
    )
    total_fwd += find.forward_calls
    total_grad += find.grad_calls
    if not find.flipped:
        fb = compute_min_pixel_adv_guarantee(
            model, clean, target_index, device, objective=objective,
            margin_threshold=margin_threshold, budget_ms=max(600.0, remaining_ms()),
        )
        return AttackResult(
            adv=fb.adv, K=fb.K, max_K=fb.max_K,
            forward_calls=total_fwd + fb.forward_calls,
            grad_calls=total_grad + fb.grad_calls,
            flipped=fb.flipped, t_grad_ms=0.0,
            t_total_ms=(time.perf_counter() - t_start) * 1000.0, iter_used=0,
        )

    best_adv = find.adv
    best_K = K_of(best_adv)
    n_trials = 0
    est_trial_ms = budget_ms / 10.0

    def try_K(K: int, n_iters: int) -> bool:
        nonlocal total_fwd, total_grad, best_adv, best_K, est_trial_ms, n_trials
        t0 = time.perf_counter()
        cand, cand_m, fwd, gc = _iht_run(
            model, clean, target_index, device,
            K=K, start_adv=best_adv, n_iters=n_iters,
        )
        total_fwd += fwd
        total_grad += gc
        est_trial_ms = (time.perf_counter() - t0) * 1000.0
        n_trials += 1
        if cand_m > minimize_margin and _ssim_local(clean, cand) >= min_ssim:
            ck = K_of(cand)
            if ck <= best_K:
                best_adv = cand
                best_K = ck
            return True
        return False

    # ---- geometric descent on K ----
    last_fail: int | None = None
    K_cur = best_K
    while remaining_ms() > est_trial_ms * 1.4 and K_cur > 8:
        K_try = max(8, int(K_cur * shrink_factor))
        if K_try >= K_cur:
            break
        if try_K(K_try, iht_iters_first if n_trials == 0 else iht_iters_warm):
            K_cur = best_K
        else:
            last_fail = K_try
            break

    # ---- bisect the (last_fail, best_K] bracket ----
    if last_fail is not None:
        lo, hi = last_fail + 1, best_K
        while lo < hi and remaining_ms() > est_trial_ms * 1.4:
            mid = (lo + hi) // 2
            if try_K(mid, iht_iters_warm):
                hi = best_K
            else:
                lo = mid + 1

    # ---- cheap prune polish (IHT gives exactly K; a few may still be redundant) ----
    if remaining_ms() > 900.0:
        mini, fwd, gc = minimize_K_iterative(
            model, clean, best_adv, target_index, device,
            margin_threshold=minimize_margin,
            budget_ms=max(500.0, remaining_ms() - 400.0),
        )
        total_fwd += fwd + 1
        total_grad += gc
        if (_logit_margin(model, mini, target_index) > minimize_margin
                and _ssim_local(clean, mini) >= min_ssim):
            mk = K_of(mini)
            if mk < best_K:
                best_adv = mini
                best_K = mk

    return AttackResult(
        adv=best_adv, K=best_K, max_K=int(clean.numel()),
        forward_calls=total_fwd, grad_calls=total_grad,
        flipped=True, t_grad_ms=0.0,
        t_total_ms=(time.perf_counter() - t_start) * 1000.0,
        iter_used=n_trials,
    )


def _strong_step1_find(
    model: torch.nn.Module,
    clean: torch.Tensor,
    target_index: int,
    device: torch.device,
    *,
    budget_ms: float,
    momentum: float = 0.75,
    flip_margin: float = 1.0,
) -> tuple[torch.Tensor, bool, int, int]:
    """Strong iterative momentum-PGD step-1 FIND — every viable pixel at ±1/255,
    re-gradient + momentum-accumulate each iteration, stop the moment the logit
    margin clears `flip_margin`.

    Root-caused 2026-05-21 from a captured `snail` image: a plain 5-iter
    FGSM-sign is too weak — it leaves snail/sorrel-class images unflipped, so the
    attack escalates to step_bytes>1 and scores ~0.7. Momentum + many iterations
    flips those at step-1 (norm stays 1/255 → SSIM-safe; verified margin 13.4 on
    the captured image). Returns (adv, flipped, forward_calls, grad_calls)."""
    # Track the BEST adv seen during iteration, not just the final state.
    # Root-caused 2026-05-23 from a captured `snail` (task 8243598): the momentum
    # PGD oscillates around the decision boundary on hard images — at budget=6s it
    # ends flipped, at budget=12s it has overshot back to the original class. The
    # original implementation only returned `cur` (final), so larger budgets could
    # flip-then-un-flip and report flipped=False even though a flipped snapshot
    # existed mid-iteration. Saving best_adv when margin improves makes the result
    # monotone in budget AND defends against validator-side numerical jitter (any
    # iter that crossed the boundary on the miner is robust to small logit drift).
    t0 = time.perf_counter()
    flat_clean = clean.flatten()
    step = 1.0 / 255.0
    cb = (flat_clean * 255.0).round()
    can_up = cb < 255.0
    can_down = cb > 0.0
    cur = clean.clone()
    g_acc: torch.Tensor | None = None
    fwd = 0
    grad_calls = 0
    best_adv = clean.clone()
    best_margin = -float("inf")
    while (time.perf_counter() - t0) * 1000.0 < budget_ms:
        grad, margin = _grad_and_margin(model, cur, target_index, "margin", device)
        grad_calls += 1
        fwd += 1
        if margin > best_margin:
            best_margin = margin
            best_adv = cur.clone()
        if margin > flip_margin:
            break  # early-exit on a robustly-flipped snapshot
        gf = grad.flatten()
        g_acc = gf if g_acc is None else (momentum * g_acc + gf)
        dir_pos = g_acc > 0
        viable = (dir_pos & can_up) | ((~dir_pos) & can_down)
        delta = torch.where(viable, torch.sign(g_acc) * step, torch.zeros_like(gf))
        cur = (torch.round((flat_clean + delta).clamp(0.0, 1.0) * 255.0) / 255.0).view_as(clean)
    # The loop checks margin at the TOP, so the very last `cur` after the loop
    # was never scored — score it once so it can also become best_adv.
    final_margin = _logit_margin(model, cur, target_index)
    fwd += 1
    if final_margin > best_margin:
        best_margin = final_margin
        best_adv = cur
    # Any margin > 0 means the prediction != true_label (the validator's flip
    # criterion); the function returns that as flipped=True so upstream knows it
    # found a flip even if not a `flip_margin`-robust one.
    return best_adv, (best_margin > 0.0), fwd, grad_calls


def compute_min_pixel_adv_refine(
    model: torch.nn.Module,
    clean: torch.Tensor,
    target_index: int,
    device: torch.device,
    *,
    objective: str = "margin",
    margin_threshold: float = 0.2,
    minimize_margin: float = 0.15,
    min_ssim: float = 0.98,
    budget_ms: float = 6000.0,
    batch_ratio: float = 0.18,
    min_batch: int = 8,         # tried min_batch=80 on 2026-05-25 — offline test showed K wins (umbrella
                                # -71%), but FIRST live query took 9.1s wall (vs ~8.3s baseline), pushing
                                # into the 408-timeout cliff zone. Each find iter at min_batch=80 commits
                                # ~80 pixels and re-grads, costing more per iter than the K saving was
                                # worth at production scale. Reverted. Real K-fix is offline-pipeline
                                # (see [[offline-solve-pipeline]]).
) -> AttackResult:
    """Minimum-K attack: FINE greedy-increasing FIND + feasible prune.

    The gap-closer over `minimal`. `minimal`'s FIND commits geometric batches
    (64,128,256,512,1024,...) — by the time it flips, its last ~1000-pixel
    batch was selected from ONE stale gradient, so the committed support is
    badly located and the prune (which can only subtract) is stuck above
    champion's K.

    This FIND commits only ~`batch_ratio` (18%) of the current K per gradient —
    re-gradding ~6x more often — so the support is far better located, and the
    feasible prune then reaches a substantially lower K. Every step keeps the
    image either pre-flip (FIND) or flipped (prune); it never leaves the
    feasible region, so the IHT failure mode is structurally impossible.

    Hard images (FIND can't flip within its budget slice) fall back to the
    coarse `guarantee` attack, then prune — i.e. no worse than `minimal`."""
    t_start = time.perf_counter()

    def remaining_ms() -> float:
        return budget_ms - (time.perf_counter() - t_start) * 1000.0

    flat_clean = clean.flatten()
    step = 1.0 / 255.0
    cb = (flat_clean * 255.0).round()
    can_up = cb < 255.0
    can_down = cb > 0.0
    total_fwd = 0
    total_grad = 0

    # ---- Phase FIND: fine greedy-increasing, re-gradient every ~18% of K ----
    # Root-caused 2026-05-23 (task 8243598, snail, miner FAILED while other miners
    # scored ~0.94): with `MINER_GUARANTEE_BUDGET_MS=6000`, the original allocation
    # (find=0.35·budget=2100ms, strong-PGD=max(2000, 0.45·budget)=2700ms) starved
    # strong-PGD. That image needs ~5500ms of momentum-PGD to cross the boundary
    # at step-1 (measured). New allocation: keep FIND as a *fast-path* (up to
    # 1000ms — enough for easy images that flip in 2-3 iters) and hand the entire
    # remainder to strong-PGD. K-quality on easy images is unchanged (find still
    # runs first and on success bypasses PGD); hard images now have a real chance.
    find_budget_ms = min(1000.0, budget_ms * 0.20)
    adv = clean.clone()
    used = torch.zeros(flat_clean.numel(), dtype=torch.bool, device=device)
    flipped = False
    while (time.perf_counter() - t_start) * 1000.0 < find_budget_ms:
        grad, m = _grad_and_margin(model, adv, target_index, "margin", device)
        total_grad += 1
        total_fwd += 1
        if m > margin_threshold:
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

    # ---- fallback: fine FIND didn't flip → STRONG step-1 PGD (NOT escalation) ----
    # Do NOT escalate to step_bytes>1 here — that scores ~0.7 (snail/sorrel bug,
    # root-caused 2026-05-21 from a captured image). The fine greedy FIND simply
    # gives up too early; a strong momentum-PGD flips those images at step-1
    # (norm 1/255), and the prune below then cuts K. Escalation (`guarantee`) is
    # only the last resort, for images genuinely unflippable at step-1.
    if not flipped:
        if _logit_margin(model, adv, target_index) > margin_threshold:
            total_fwd += 1
            flipped = True
        else:
            total_fwd += 1
            # Give strong-PGD ALL the remaining budget (reserve 500ms for the
            # minimize phase on success). The original `max(2000, 0.45·budget)`
            # starved PGD on hard CPU images; PGD needs ~5500ms to flip the
            # captured snail (see find_budget comment above). With find now
            # capped at ≤1000ms, ~remaining-500 ≈ budget-1500ms is available.
            s_adv, s_flipped, s_fwd, s_gc = _strong_step1_find(
                model, clean, target_index, device,
                budget_ms=max(2500.0, remaining_ms() - 500.0),
            )
            total_fwd += s_fwd
            total_grad += s_gc
            if s_flipped:
                adv = s_adv
                flipped = True
            else:
                # The `guarantee` escalation fallback internally calls a 16-iter
                # greedy that is NOT budget-aware — one call runs ~3-4s
                # uninterrupted on CPU. Only invoke it with real headroom: a
                # budget-starved call cannot flip anything yet still overruns the
                # validator's 10s deadline (the root cause of UID 240's timeouts —
                # the 6000ms attack budget was blown to ~9200ms here). When
                # starved, return the strong-PGD attempt as a clean, in-time
                # failure: it scores 0 either way, but does not blow the deadline
                # or starve concurrent validator queries.
                if remaining_ms() > 2500.0:
                    fb = compute_min_pixel_adv_guarantee(
                        model, clean, target_index, device, objective=objective,
                        margin_threshold=margin_threshold,
                        budget_ms=remaining_ms() - 200.0,
                    )
                    total_fwd += fb.forward_calls
                    total_grad += fb.grad_calls
                    if fb.flipped:
                        adv = fb.adv
                        flipped = True
                    else:
                        return AttackResult(
                            adv=fb.adv, K=fb.K, max_K=fb.max_K,
                            forward_calls=total_fwd, grad_calls=total_grad, flipped=False,
                            t_grad_ms=0.0, t_total_ms=(time.perf_counter() - t_start) * 1000.0,
                            iter_used=0,
                        )
                else:
                    s_K = int(((s_adv - clean).flatten().abs() > 0.5 / 255.0).sum().item())
                    return AttackResult(
                        adv=s_adv, K=s_K, max_K=int(clean.numel()),
                        forward_calls=total_fwd, grad_calls=total_grad, flipped=False,
                        t_grad_ms=0.0, t_total_ms=(time.perf_counter() - t_start) * 1000.0,
                        iter_used=0,
                    )

    # ---- Phase MINIMIZE: feasible prune ----
    final = adv
    if remaining_ms() > 500.0:
        mini, fwd, gc = minimize_K_iterative(
            model, clean, adv, target_index, device,
            margin_threshold=minimize_margin,
            budget_ms=max(400.0, remaining_ms() - 300.0),
        )
        total_fwd += fwd + 1
        total_grad += gc
        if (_logit_margin(model, mini, target_index) > minimize_margin
                and _ssim_local(clean, mini) >= min_ssim):
            final = mini

    K = int(((final - clean).flatten().abs() > 0.5 / 255.0).sum().item())
    return AttackResult(
        adv=final, K=K, max_K=int(clean.numel()),
        forward_calls=total_fwd, grad_calls=total_grad,
        flipped=True, t_grad_ms=0.0,
        t_total_ms=(time.perf_counter() - t_start) * 1000.0,
        iter_used=1,
    )


class AttackCache:
    """Per-image cache of successful adversarial perturbations.

    Key: SHA256(clean_image_b64 + '|' + true_label)
    Value: (adv_b64, true_label, K, hit_count)

    On cache hit, the cached adv is briefly verified (1 forward pass, ~30ms)
    to ensure it still flips the prediction. Hits short-circuit the attack
    pipeline and return in ~50-100ms instead of ~600-2000ms.

    Persists to disk so cache survives miner restarts."""

    def __init__(self, max_entries: int = 5000, persist_path: str = "./logs/attack_cache.pkl",
                 merge_prebuilt: bool = True):
        self.cache: dict[str, tuple[str, str, int, int]] = {}
        self.max_entries = max_entries
        self.persist_path = persist_path
        # Read-only "prebuilt" cache files (written by scripts/build_attack_cache.py).
        # These are MERGED on load; we never write back to them. This avoids the
        # race condition where the builder and miner clobber each other.
        # Builder process should pass merge_prebuilt=False to avoid polluting its
        # own output with reference cache entries.
        if merge_prebuilt:
            prebuilt_glob = os.path.join(os.path.dirname(persist_path) or ".", "attack_cache_prebuilt*.pkl")
            import glob
            self.prebuilt_paths = sorted(glob.glob(prebuilt_glob))
        else:
            self.prebuilt_paths = []
        self.hits = 0
        self.misses = 0
        self.verify_failures = 0
        self.stale_upgrades = 0
        # Keys whose cached adv was produced/confirmed by the CURRENT strong attack
        # (`refine`). Entries NOT in this set are stale (built by the older
        # `guarantee` attack — higher K, lower score); a hit on a stale entry
        # triggers a one-time fresh re-attack instead of serving the stale adv.
        # Persisted to a sidecar file so the cache pickle format stays unchanged
        # (rollback-safe — old code simply ignores the sidecar).
        self.refine_keys: set[str] = set()
        self._load()

    @staticmethod
    def _key(image_b64: str, true_label: str, model_name: str = DEFAULT_MODEL_NAME) -> str:
        """Cache key. M-era entries use the LEGACY format (no model suffix), so
        the existing ~3000 cached M entries continue to hit when the validator
        sends model_name='EfficientNetV2-M'. L entries get a '|EfficientNetV2-L'
        suffix, putting them in a disjoint keyspace — flips found against L's
        decision boundary won't be served to M challenges and vice versa.

        Any unknown / non-L model_name falls back to the legacy (M) keyspace."""
        h = hashlib.sha256()
        h.update(image_b64.encode("utf-8"))
        h.update(b"|")
        h.update(true_label.encode("utf-8"))
        if model_name and model_name != DEFAULT_MODEL_NAME:
            h.update(b"|")
            h.update(model_name.encode("utf-8"))
        return h.hexdigest()

    def lookup(self, image_b64: str, true_label: str,
               model_name: str = DEFAULT_MODEL_NAME) -> tuple[str, int, bool] | None:
        """Returns (adv_b64, K, is_refine_quality) or None on miss.

        `is_refine_quality` False means the entry was built by the old
        `guarantee` attack — the caller should re-attack rather than serve it."""
        key = self._key(image_b64, true_label, model_name)
        entry = self.cache.get(key)
        if entry is None:
            self.misses += 1
            return None
        K = int(entry[2]) if len(entry) > 2 else 0
        hit_count = int(entry[3]) if len(entry) > 3 else 0
        self.cache[key] = (entry[0], entry[1], K, hit_count + 1)
        self.hits += 1
        return entry[0], K, (key in self.refine_keys)

    def put(self, image_b64: str, true_label: str, adv_b64: str, K: int,
            refine_quality: bool = True, model_name: str = DEFAULT_MODEL_NAME) -> None:
        """Store a result. Keeps the SMALLER-K adv on collision (never downgrades
        a good entry with a worse re-attack). `refine_quality=True` marks the
        key so future hits serve it fast instead of re-attacking.

        K=0 is rejected: adv==clean means our model thinks clean predicts
        !=target, but the validator only sends challenges where ITS model
        predicts ==target on clean — so a K=0 entry guarantees a score-0 round
        on the next hit (model-instance disagreement, AMP/fp16 vs fp32 logit
        drift). The offline-solver upstream is gated against this too, but the
        cache layer is the last line of defense against poisoning from any
        source (older shards, future code paths)."""
        if int(K) <= 0:
            return
        key = self._key(image_b64, true_label, model_name)
        existing = self.cache.get(key)
        if existing is not None:
            old_K = int(existing[2]) if len(existing) > 2 else (1 << 30)
            old_hits = int(existing[3]) if len(existing) > 3 else 0
            if int(K) < old_K:
                self.cache[key] = (adv_b64, true_label, int(K), old_hits)
            # else: keep the existing (better) adv unchanged.
        else:
            if len(self.cache) >= self.max_entries:
                # Quality-based eviction: drop the worst-K entry rather than the
                # oldest (FIFO). FIFO can knock out the best entries because
                # insertion order is unrelated to K quality. With worst-K
                # eviction the cache monotonically improves: each new entry
                # either lowers the worst K or is itself the new worst K and is
                # rejected. Root-caused 2026-05-26: top miner (uid=1) achieves
                # K~1500; our cache had K-median 7669 with FIFO churn cycling
                # low-K offline-solver shards out before they could be hit.
                # O(N) per full-cache insert; N=5000-8000, runs only when at
                # cap (rare in steady state) — microseconds in pure Python.
                worst_k_key = max(self.cache, key=lambda k: self.cache[k][2])
                worst_k = self.cache[worst_k_key][2]
                if int(K) >= worst_k:
                    # New entry is no improvement on the worst we have — don't
                    # evict anything good for it. Still mark as healed so the
                    # miner doesn't re-attack this image.
                    if refine_quality:
                        self.refine_keys.add(key)
                    return
                self.cache.pop(worst_k_key)
                self.refine_keys.discard(worst_k_key)
            self.cache[key] = (adv_b64, true_label, int(K), 0)
        if refine_quality:
            # Mark healed even if K didn't improve — we've already given this
            # image our best attack, so don't re-attack it again.
            self.refine_keys.add(key)
        if (self.hits + self.misses) % 25 == 0:
            self._save()

    def mark_verify_failure(self, image_b64: str, true_label: str,
                            model_name: str = DEFAULT_MODEL_NAME) -> None:
        """Cached adv failed verification (model output drift?) — evict it."""
        self.verify_failures += 1
        key = self._key(image_b64, true_label, model_name)
        self.cache.pop(key, None)
        self.refine_keys.discard(key)

    def stats(self) -> str:
        total = self.hits + self.misses
        rate = 100.0 * self.hits / total if total else 0.0
        # K distribution makes cache-quality drift visible over time. With
        # worst-K eviction the medians/maxes should trend down as low-K
        # shards from the offline solver replace high-K stale entries.
        ks = sorted(int(v[2]) for v in self.cache.values() if len(v) >= 3)
        if ks:
            p50 = ks[len(ks) // 2]
            p90 = ks[min(len(ks) - 1, int(len(ks) * 0.9))]
            kmax = ks[-1]
            k_str = f" K_p50={p50} K_p90={p90} K_max={kmax}"
        else:
            k_str = ""
        return (
            f"size={len(self.cache)}/{self.max_entries} "
            f"hits={self.hits} misses={self.misses} "
            f"hit_rate={rate:.1f}% verify_failures={self.verify_failures} "
            f"refine_quality={len(self.refine_keys)} stale_upgrades={self.stale_upgrades}"
            f"{k_str}"
        )

    def _refine_keys_path(self) -> str:
        return self.persist_path + ".refine_keys"

    def _load(self) -> None:
        # 1. Load live (writable) cache first
        if os.path.exists(self.persist_path):
            try:
                with open(self.persist_path, "rb") as f:
                    raw = pickle.load(f)
                # Strip K=0 poison at load time too — these are model-jitter
                # artefacts written by an older miner without the put()-side
                # guard. The continuous-shard merge below already filters them,
                # but the live cache file itself was missed in the original
                # patch and accumulated 9 entries during the 2026-05-27
                # transition. Filter here so any K=0 in the on-disk snapshot
                # never reaches the in-memory cache.
                dropped = sum(1 for v in raw.values() if len(v) >= 3 and int(v[2]) <= 0)
                if dropped:
                    raw = {k: v for k, v in raw.items() if not (len(v) >= 3 and int(v[2]) <= 0)}
                    logger.warning(f"[CACHE] dropped {dropped} K=0 poison entries on load")
                self.cache = raw
                logger.info(f"[CACHE] loaded {len(self.cache)} entries from {self.persist_path}")
            except Exception as e:
                logger.warning(f"[CACHE] load failed (starting empty): {e}")
                self.cache = {}
        # 1b. Load the refine-quality key set (sidecar). Missing/old → empty set,
        # so every pre-existing entry is treated as stale and heals on first hit.
        rk_path = self._refine_keys_path()
        if os.path.exists(rk_path):
            try:
                with open(rk_path, "rb") as f:
                    self.refine_keys = set(pickle.load(f))
                logger.info(f"[CACHE] loaded {len(self.refine_keys)} refine-quality keys")
            except Exception as e:
                logger.warning(f"[CACHE] refine-keys load failed (treating all as stale): {e}")
                self.refine_keys = set()
        # 2. MERGE prebuilt caches (read-only) — keep entry with SMALLER K on collision.
        # Entry tuple = (adv_b64, true_label, K, hit_count). Smaller K = better score under SPEED_WEIGHT=0.
        # Skip K=0 entries — these are model-jitter poison from an older offline
        # solver (adv==clean, will score 0 on the validator). See AttackCache.put.
        for p in self.prebuilt_paths:
            try:
                with open(p, "rb") as f:
                    prebuilt = pickle.load(f)
                added = 0
                replaced = 0
                for k, v in prebuilt.items():
                    if len(v) >= 3 and int(v[2]) <= 0:
                        continue
                    existing = self.cache.get(k)
                    if existing is None:
                        self.cache[k] = v
                        added += 1
                    elif len(v) >= 3 and len(existing) >= 3 and v[2] < existing[2]:
                        # New entry has smaller K — keep it, preserve hit_count
                        self.cache[k] = (v[0], v[1], v[2], existing[3] if len(existing) > 3 else 0)
                        replaced += 1
                logger.info(f"[CACHE] merged {added} new + {replaced} smaller-K replacements from {p} (prebuilt total={len(prebuilt)})")
            except Exception as e:
                logger.warning(f"[CACHE] failed to merge prebuilt {p}: {e}")

    def reload_prebuilt(self) -> int:
        """Re-scan + merge prebuilt cache files. Returns count of new+replaced entries.
        Call periodically to pick up new entries from a running background builder.
        Prefers smaller K on collision (better score under SPEED_WEIGHT=0)."""
        import glob
        prebuilt_glob = os.path.join(os.path.dirname(self.persist_path) or ".", "attack_cache_prebuilt*.pkl")
        new_files = sorted(glob.glob(prebuilt_glob))
        added_total = 0
        replaced_total = 0
        skipped_zero = 0
        for p in new_files:
            try:
                with open(p, "rb") as f:
                    prebuilt = pickle.load(f)
                for k, v in prebuilt.items():
                    # K=0 entries are model-jitter poison (see AttackCache.put).
                    if len(v) >= 3 and int(v[2]) <= 0:
                        skipped_zero += 1
                        continue
                    existing = self.cache.get(k)
                    if existing is None:
                        self.cache[k] = v
                        added_total += 1
                    elif len(v) >= 3 and len(existing) >= 3 and v[2] < existing[2]:
                        self.cache[k] = (v[0], v[1], v[2], existing[3] if len(existing) > 3 else 0)
                        replaced_total += 1
            except Exception as e:
                logger.warning(f"[CACHE] reload_prebuilt failed for {p}: {e}")
        if skipped_zero > 0:
            logger.warning(f"[CACHE] reload_prebuilt skipped {skipped_zero} K=0 poison entries")
        if replaced_total > 0:
            logger.info(f"[CACHE] reload_prebuilt: +{added_total} new, {replaced_total} smaller-K replacements")
        return added_total + replaced_total

    def _save(self) -> None:
        try:
            d = os.path.dirname(self.persist_path) or "."
            os.makedirs(d, exist_ok=True)
            tmp = self.persist_path + ".tmp"
            with open(tmp, "wb") as f:
                pickle.dump(self.cache, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, self.persist_path)
            # Sidecar: refine-quality key set (separate file → cache pickle format
            # is unchanged, so a code rollback still reads the cache cleanly).
            rk_path = self._refine_keys_path()
            rk_tmp = rk_path + ".tmp"
            with open(rk_tmp, "wb") as f:
                pickle.dump(self.refine_keys, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(rk_tmp, rk_path)
        except Exception as e:
            logger.warning(f"[CACHE] save failed: {e}")


def encode_png_fast(image_chw: torch.Tensor) -> str:
    """PNG encode with compress_level=1 (~3x faster than default 6)."""
    clipped = image_chw.detach().cpu().clamp(0.0, 1.0)
    arr = (clipped.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    image = Image.fromarray(arr, mode="RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=1)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


# ---------- bittensor miner wrapper ----------


def _make_wallet(config):
    wallet_name = getattr(config.wallet, "name", getattr(config, "wallet_name", "default"))
    wallet_hotkey = getattr(config.wallet, "hotkey", getattr(config, "wallet_hotkey", "default"))
    if hasattr(bt, "wallet"):
        try:
            return bt.wallet(name=wallet_name, hotkey=wallet_hotkey)
        except Exception:
            return bt.wallet(config=config)
    wallet_cls = getattr(bt, "Wallet", None)
    if wallet_cls is None:
        raise RuntimeError("No wallet constructor found in bittensor.")
    try:
        return wallet_cls(name=wallet_name, hotkey=wallet_hotkey)
    except TypeError:
        return wallet_cls(config=config)


def _make_subtensor(config):
    network = getattr(config.subtensor, "network", getattr(config, "network", "finney"))
    chain_endpoint = getattr(config.subtensor, "chain_endpoint", None) or getattr(config, "chain_endpoint", None)
    if hasattr(bt, "subtensor"):
        if chain_endpoint:
            try:
                return bt.subtensor(chain_endpoint=chain_endpoint)
            except Exception:
                pass
        try:
            return bt.subtensor(network=network)
        except Exception:
            return bt.subtensor(config=config)
    subtensor_cls = getattr(bt, "Subtensor", None)
    if subtensor_cls is None:
        raise RuntimeError("No subtensor constructor found in bittensor.")
    if chain_endpoint:
        try:
            return subtensor_cls(chain_endpoint=chain_endpoint)
        except Exception:
            pass
    try:
        return subtensor_cls(network=network)
    except Exception:
        return subtensor_cls(config=config)


def _make_axon(wallet, config):
    """Build a bittensor axon with explicit port + external IP/port.

    Pass ports as explicit kwargs (NOT via config) because our hand-rolled
    config.axon SimpleNamespace isn't a proper bittensor Config object, so
    bt.axon(config=...) often falls back to defaults (port 8091)."""
    resolved_config = config() if callable(config) else config
    port = int(getattr(resolved_config.axon, "port", 0)) if hasattr(resolved_config, "axon") else 0
    ext_ip = getattr(resolved_config.axon, "external_ip", None) if hasattr(resolved_config, "axon") else None
    ext_port = getattr(resolved_config.axon, "external_port", None) if hasattr(resolved_config, "axon") else None

    kwargs = {"wallet": wallet}
    if port > 0:
        kwargs["port"] = port
    if ext_ip:
        kwargs["external_ip"] = ext_ip
    if ext_port and int(ext_port) > 0:
        kwargs["external_port"] = int(ext_port)

    logger.info(f"[MINER] axon kwargs: port={kwargs.get('port')} ext_ip={kwargs.get('external_ip')} ext_port={kwargs.get('external_port')}")

    if hasattr(bt, "axon"):
        return bt.axon(**kwargs)
    axon_cls = getattr(bt, "Axon", None)
    if axon_cls is None:
        raise RuntimeError("No axon constructor found in bittensor.")
    return axon_cls(**kwargs)


def _configure_log_level(level_raw: str) -> None:
    level_name = (level_raw or "INFO").upper()
    requested_level = getattr(pylogging, level_name, pylogging.INFO)
    level = max(int(pylogging.INFO), int(requested_level))
    pylogging.basicConfig(
        level=level,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    )
    pylogging.getLogger().setLevel(level)


class MinPixMiner:
    def __init__(self, config: typing.Any) -> None:
        self.config = config
        _configure_log_level(getattr(self.config, "log_level", "INFO"))
        self.wallet = _make_wallet(config=self.config)
        self.subtensor = self._init_subtensor_with_retry()
        self.metagraph = self._init_metagraph_with_retry()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"[MINER] device={self.device}")
        if self.device.type == "cuda":
            try:
                logger.info(f"[MINER] gpu={torch.cuda.get_device_name(0)}")
            except Exception:
                pass

        # Attack algorithm options:
        #   "guarantee" (default — exhaustive multi-alt-class fallback, ≥99% success target)
        #   "escalating" (faster, ~95-100% success depending on image distribution)
        #   "escalating_restart" (random-init retries — didn't help empirically)
        #   "greedy", "doubling" (kept for A/B testing)
        #   "sparse_cw" (solution #2 — continuous proximal-CW min-pixel attack)
        self.attack_algo = os.getenv("MINER_ATTACK_ALGO", "guarantee").strip().lower()
        self.n_restarts = int(os.getenv("MINER_ATTACK_RESTARTS", "3"))
        self.restart_init_K = int(os.getenv("MINER_ATTACK_RESTART_INIT_K", "8"))
        self.guarantee_n_alts = int(os.getenv("MINER_GUARANTEE_N_ALTS", "8"))
        self.guarantee_budget_ms = float(os.getenv("MINER_GUARANTEE_BUDGET_MS", "8000"))
        # Per-model attack budget. The validator's EfficientNetV2-L migration
        # (upstream PR #21) also raised the per-challenge timeout from 10s to
        # 15s — so L challenges can safely use a much larger attack budget than
        # M's 7000ms. L is also ~2× slower per forward+grad, so the bigger
        # budget largely just keeps grad-iteration count at parity with M.
        # Math: 11000ms attack + ~1400ms (encode+net+safety reserve) = 12.4s
        # total worst case vs 15s deadline → 2.6s margin (similar to M's
        # 7000ms vs 10s = 3s margin).
        self.guarantee_budget_ms_l = float(
            os.getenv("MINER_GUARANTEE_BUDGET_MS_L", "11000")
        )
        # Oversize-image gate: the largest image attackable within the validator's
        # 10s deadline on CPU. Real Pexels-medium challenges are <1.5M pixels
        # (numel <4.5M); 8M numel (~2.7M pixels) keeps ~1.8x headroom over that
        # while rejecting abuse images that cannot be beaten in time (a live
        # 72M-numel image took 27.7s and timed out → 0).
        self._max_image_numel = int(os.getenv("MINER_MAX_IMAGE_NUMEL", "8000000") or "8000000")
        self.objective = os.getenv("MINER_ATTACK_OBJECTIVE", "margin").strip().lower()
        # Doubling-specific
        self.max_iters = max(1, int(os.getenv("MINER_ATTACK_MAX_ITERS", "5")))
        self.bisect = os.getenv("MINER_ATTACK_BISECT", "1").strip() not in {"0", "false", "no"}
        # Greedy / escalating-specific
        self.greedy_initial_step = int(os.getenv("MINER_GREEDY_INITIAL_STEP", "16"))
        self.greedy_step_growth = float(os.getenv("MINER_GREEDY_STEP_GROWTH", "1.7"))
        self.greedy_max_iters = int(os.getenv("MINER_GREEDY_MAX_ITERS", "16"))
        self.margin_threshold = float(os.getenv("MINER_ATTACK_MARGIN", "0.2"))
        # `minimal` algo only: flip margin the K-minimizer trims down to. Default
        # 0.2 == production `guarantee` safety margin (zero added flip risk).
        # Lowering toward ~0.12 squeezes out a bit more K once mainnet-proven.
        self.minimize_margin = float(os.getenv("MINER_MINIMIZE_MARGIN", "0.2"))
        logger.info(
            f"[MINER] attack: algo={self.attack_algo} objective={self.objective} "
            f"margin={self.margin_threshold} minimize_margin={self.minimize_margin} "
            f"greedy(init={self.greedy_initial_step},"
            f"growth={self.greedy_step_growth},max_iters={self.greedy_max_iters}) "
            f"doubling(max_iters={self.max_iters},bisect={self.bisect})"
        )

        # Dual-model loading. The sn26 validator is rolling out a migration
        # from EfficientNetV2-M to -L (upstream PR #21). During the rollout
        # window the live miner sees both — most challenges still carry
        # model_name='EfficientNetV2-M' while a growing minority carry '-L'.
        # We load both eagerly so per-challenge dispatch is constant-time and
        # never risks a first-L-challenge timeout from lazy weight download.
        # Memory cost: M ~225 MB + L ~480 MB = ~700 MB extra; host has 16 GB.
        # Set MINER_LOAD_L=0 to skip L (e.g. memory-constrained host).
        load_l = os.getenv("MINER_LOAD_L", "1").strip() not in {"0", "false", "no"}
        self.models: dict[str, torch.nn.Module] = {
            MODEL_NAME_M: load_efficientnet_v2_m(self.device),
        }
        if load_l:
            t_l = time.perf_counter()
            self.models[MODEL_NAME_L] = load_efficientnet_v2_l(self.device)
            logger.info(
                f"[MINER] EfficientNetV2-L loaded in {(time.perf_counter() - t_l) * 1000:.0f}ms"
            )
        else:
            logger.info("[MINER] EfficientNetV2-L disabled via MINER_LOAD_L=0")
        # Legacy alias — many internal helpers (warmup, _try_serve_axon-adjacent
        # diagnostics) still reference `self.model`. Keeping it pointed at M
        # preserves all of those without changes; forward() always dispatches
        # via self._pick_model(synapse) so the runtime path is fully dual.
        self.model = self.models[MODEL_NAME_M]
        self._warmup_model()

        # Per-image attack cache — keyed by SHA256(image_b64 + true_label).
        # Pexels image stream has substantial repeat rate; cache hits short-circuit
        # the attack and return cached adv in ~50ms instead of ~600-2000ms.
        cache_path = os.path.join(getattr(self.config.logging, "logging_dir", "./logs"), "attack_cache.pkl")
        cache_max = int(os.getenv("MINER_CACHE_MAX_ENTRIES", "5000"))
        cache_enabled = os.getenv("MINER_CACHE_ENABLED", "1").strip() not in {"0", "false", "no"}
        if cache_enabled:
            self._cache = AttackCache(max_entries=cache_max, persist_path=cache_path)
            logger.info(f"[MINER] cache enabled at {cache_path} (max_entries={cache_max})")
        else:
            self._cache = None
            logger.info("[MINER] cache disabled via MINER_CACHE_ENABLED=0")
        self._cache_stats_every = int(os.getenv("MINER_CACHE_STATS_EVERY", "20"))
        # Cache-miss capture for the offline coverage solver. When MINER_MISS_DUMP_DIR
        # is set, every challenge that misses the cache dumps its clean image once
        # so the solver farm can re-solve it to minimum K. Opt-in, append-only.
        self._miss_dump_dir = os.getenv("MINER_MISS_DUMP_DIR", "").strip()
        if self._miss_dump_dir:
            os.makedirs(self._miss_dump_dir, exist_ok=True)
            logger.info(f"[MINER] cache-miss capture -> {self._miss_dump_dir}")
        # Per-challenge eval-case capture. When MINER_EVAL_DUMP_DIR is set,
        # every challenge received from a validator is dumped as one JSON: the
        # full challenge synapse (epsilon, clean image, true_label, prompt,
        # sending validator) plus this miner's own response + local metrics,
        # for offline diagnosis. Auto-stops MINER_EVAL_DUMP_HOURS after the
        # first dump (0 = unlimited). NOTE: a miner cannot observe other UIDs'
        # scores — only its own response is recorded.
        self._eval_dump_dir = os.getenv("MINER_EVAL_DUMP_DIR", "").strip()
        self._eval_dump_hours = float(os.getenv("MINER_EVAL_DUMP_HOURS", "72") or "72")
        self._eval_dump_started_at = None
        if self._eval_dump_dir:
            os.makedirs(self._eval_dump_dir, exist_ok=True)
            logger.info(
                f"[MINER] eval-case capture -> {self._eval_dump_dir} "
                f"(hours={self._eval_dump_hours})"
            )
        # Tier-1 score safeguards. Both default ON; set to "0" to disable.
        # roundtrip_verify: re-decode the PNG we're about to send and confirm it
        #   STILL flips on our model. If it doesn't, refuse to cache the entry
        #   (we still send the response — the validator may accept it via float
        #   determinism — but a brittle entry won't poison future cache hits).
        # fast_cache_verify: when a cache hit is from a small-K (< threshold) entry
        #   with proper 1/255 norm, skip the ~100ms model-forward verify and serve
        #   directly. Saves CPU contention during high-load periods.
        self._roundtrip_verify = os.getenv("MINER_ROUNDTRIP_VERIFY", "1").strip() == "1"
        self._fast_cache_verify = os.getenv("MINER_FAST_CACHE_VERIFY", "1").strip() == "1"
        self._fast_cache_K_threshold = int(os.getenv("MINER_FAST_CACHE_K_THRESHOLD", "100000") or "100000")
        if self._roundtrip_verify:
            logger.info("[MINER] roundtrip verify ENABLED (don't cache adv that fails PNG round-trip)")
        if self._fast_cache_verify:
            logger.info(
                f"[MINER] fast cache verify ENABLED (skip model check for K<{self._fast_cache_K_threshold})"
            )
        self._challenge_count = 0

        self.axon = _make_axon(wallet=self.wallet, config=self.config)
        self.axon.attach(
            forward_fn=self.forward,
            blacklist_fn=self.blacklist,
            priority_fn=self.priority,
        )

    def _init_subtensor_with_retry(self):
        max_attempts = int(os.getenv("SUBTENSOR_CONNECT_RETRIES", "5"))
        retry_delay_seconds = float(os.getenv("SUBTENSOR_CONNECT_RETRY_SECONDS", "4"))
        last_error = None
        for attempt in range(1, max_attempts + 1):
            try:
                logger.info(f"[MINER] Connecting subtensor (attempt {attempt}/{max_attempts})")
                return _make_subtensor(config=self.config)
            except Exception as err:
                last_error = err
                logger.warning(f"[MINER] Subtensor connect failed on attempt {attempt}: {err}")
                if attempt < max_attempts:
                    time.sleep(retry_delay_seconds * attempt)
        raise RuntimeError(f"Failed to connect subtensor after {max_attempts} attempts: {last_error}")

    def _init_metagraph_with_retry(self):
        max_attempts = int(os.getenv("METAGRAPH_SYNC_RETRIES", "5"))
        retry_delay_seconds = float(os.getenv("METAGRAPH_SYNC_RETRY_SECONDS", "4"))
        last_error = None
        for attempt in range(1, max_attempts + 1):
            try:
                logger.info(
                    f"[MINER] Loading metagraph netuid={self.config.netuid} (attempt {attempt}/{max_attempts})"
                )
                return self.subtensor.metagraph(netuid=self.config.netuid)
            except Exception as err:
                last_error = err
                logger.warning(f"[MINER] Metagraph load failed on attempt {attempt}: {err}")
                if attempt < max_attempts:
                    time.sleep(retry_delay_seconds * attempt)
        raise RuntimeError(f"Failed to load metagraph after {max_attempts} attempts: {last_error}")

    def _pick_model(self, synapse: AttackChallenge) -> torch.nn.Module:
        """Route to the validator's requested model. Unknown / missing
        model_name (older validator code, malformed synapse) defaults to M —
        matches the pre-migration behavior and keeps the legacy cache useful."""
        requested = getattr(synapse, "model_name", None) or DEFAULT_MODEL_NAME
        model = self.models.get(requested)
        if model is None:
            # Validator asked for a variant we don't have loaded (e.g. MINER_LOAD_L=0
            # but an L challenge arrived). Fall back to M; the result may score 0
            # (wrong decision boundary) but the response is at least in-time.
            logger.warning(
                f"[MINER] model_name={requested!r} not loaded; falling back to {DEFAULT_MODEL_NAME}"
            )
            return self.models[DEFAULT_MODEL_NAME]
        return model

    def _warmup_model(self) -> None:
        # SPEED_WEIGHT=0 in current sn26 scoring → we don't trade reliability for speed.
        # Use DETERMINISTIC algorithms so our attack's margin check matches the validator's
        # argmax exactly (no per-forward cuDNN algorithm variability that caused borderline
        # flips to occasionally fail the validator's separate forward pass).
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass

        # Optional torch.compile — adds ~30-60s warmup compilation but speeds up
        # subsequent forward passes by ~20-40% on EfficientNetV2-M.
        # Enable with MINER_TORCH_COMPILE=1. Compiles every loaded model.
        if os.getenv("MINER_TORCH_COMPILE", "0").strip() in {"1", "true", "yes"}:
            for name in list(self.models.keys()):
                try:
                    t_comp = time.perf_counter()
                    logger.info(f"[MINER] torch.compile {name} (this may take 30-60s)...")
                    self.models[name] = torch.compile(self.models[name], mode="reduce-overhead", dynamic=True)
                    # Re-attach _preprocess + _model_name (torch.compile wraps, may lose attrs)
                    base = self.models[name]
                    if not hasattr(base, "_preprocess"):
                        from perturbnet.model import _M_WEIGHTS, _L_WEIGHTS  # type: ignore
                        weights = _L_WEIGHTS if name == MODEL_NAME_L else _M_WEIGHTS
                        base._preprocess = weights.transforms()
                        base._model_name = name
                    logger.info(f"[MINER] torch.compile {name} done in {(time.perf_counter()-t_comp)*1000:.0f}ms")
                except Exception as exc:
                    logger.warning(f"[MINER] torch.compile {name} failed (continuing uncompiled): {exc}")
            self.model = self.models[MODEL_NAME_M]  # refresh legacy alias

        # Multi-resolution warmup for each loaded model so cudnn.benchmark picks
        # algorithms for varied sizes. Both M and L are warmed so the first
        # real challenge of either type doesn't pay the per-shape JIT cost.
        for name, model in self.models.items():
            try:
                t0 = time.perf_counter()
                for h, w in [(480, 480), (350, 525), (350, 233), (350, 706)]:
                    dummy = torch.rand(3, h, w, device=self.device)
                    with torch.no_grad():
                        _ = predict_index(model, dummy)
                    dummy_g = torch.rand(3, h, w, device=self.device, requires_grad=True)
                    logits = logits_for_images(model, dummy_g.unsqueeze(0))
                    loss = logits.sum()
                    torch.autograd.grad(loss, dummy_g)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                logger.info(f"[MINER] warmup {name} done in {(time.perf_counter()-t0)*1000:.0f}ms")
            except Exception as exc:
                logger.warning(f"[MINER] warmup {name} failed (non-fatal): {exc}")

    def sync(self) -> None:
        self.metagraph.sync(subtensor=self.subtensor)

    def _dump_eval_case(
        self,
        synapse: AttackChallenge,
        *,
        path_taken: str,
        flipped: typing.Optional[bool] = None,
        K: typing.Optional[int] = None,
        norm255: typing.Optional[float] = None,
        est_rmse: typing.Optional[float] = None,
        est_score: typing.Optional[float] = None,
        attack_ms: typing.Optional[float] = None,
        total_ms: typing.Optional[float] = None,
        fallback_target: typing.Optional[bool] = None,
    ) -> None:
        """Persist one received challenge + this miner's response for offline
        diagnosis. Env-gated via MINER_EVAL_DUMP_DIR; auto-stops after
        MINER_EVAL_DUMP_HOURS (0 = unlimited). Deliberately cheap (no model
        inference, no image decode) so it never delays the validator response.
        A miner cannot see other UIDs' scores — only its own is recorded."""
        if not self._eval_dump_dir:
            return
        now = time.time()
        if self._eval_dump_started_at is None:
            self._eval_dump_started_at = now
        elif self._eval_dump_hours > 0 and (
            now - self._eval_dump_started_at > self._eval_dump_hours * 3600.0
        ):
            return
        try:
            import json as _json
            dendrite = getattr(synapse, "dendrite", None)
            validator_hotkey = getattr(dendrite, "hotkey", None) if dendrite else None
            validator_uid = None
            if validator_hotkey and validator_hotkey in self.metagraph.hotkeys:
                validator_uid = int(self.metagraph.hotkeys.index(validator_hotkey))
            record = {
                "schema": "perturb-miner-eval-v1",
                "ts": now,
                "challenge_count": int(self._challenge_count),
                "path_taken": path_taken,
                "validator_hotkey": str(validator_hotkey) if validator_hotkey else None,
                "validator_uid": validator_uid,
                "challenge": {
                    "task_id": getattr(synapse, "task_id", None),
                    "model_name": getattr(synapse, "model_name", None),
                    "prompt": getattr(synapse, "prompt", None),
                    "true_label": getattr(synapse, "true_label", None),
                    "epsilon": float(getattr(synapse, "epsilon", 0.0) or 0.0),
                    "norm_type": getattr(synapse, "norm_type", None),
                    "min_delta": float(getattr(synapse, "min_delta", 0.0) or 0.0),
                    "timeout_seconds": int(getattr(synapse, "timeout_seconds", 0) or 0),
                    "clean_image_b64": getattr(synapse, "clean_image_b64", None),
                },
                "response": {
                    "flipped": flipped,
                    "K": K,
                    "norm255": norm255,
                    "est_rmse": est_rmse,
                    "est_score": est_score,
                    "attack_ms": attack_ms,
                    "total_ms": total_ms,
                    "fallback_target": fallback_target,
                    "perturbed_image_b64": getattr(synapse, "perturbed_image_b64", None),
                },
            }
            task_id = getattr(synapse, "task_id", "unknown") or "unknown"
            safe_task = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(task_id))[:80]
            path = os.path.join(
                self._eval_dump_dir, f"eval_{int(self._challenge_count):07d}_{safe_task}.json"
            )
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                _json.dump(record, fh)
            os.replace(tmp, path)
        except Exception as exc:
            logger.warning(f"eval-case dump failed: {exc}")

    async def forward(self, synapse: AttackChallenge) -> AttackChallenge:
        task_id = getattr(synapse, "task_id", "unknown")
        t_start = time.perf_counter()
        self._challenge_count += 1

        # ---- Model dispatch (M vs L) ----
        # Validator is rolling out EfficientNetV2-L (upstream PR #21). We
        # ALWAYS attack against the same model variant the validator will use
        # to score — otherwise gradients won't transfer and the cache entry
        # built on the wrong model fails the validator's argmax check.
        # `_pick_model` reads synapse.model_name, falls back to M if unset.
        model = self._pick_model(synapse)
        model_name = getattr(model, "_model_name", DEFAULT_MODEL_NAME)

        # ---- Deadline-aware budgeting ----
        # The validator scores the round 0 if our response does not arrive within
        # synapse.timeout_seconds (10s on mainnet, PERTURB_TIMEOUT_SECONDS). Derive
        # the attack budget from the validator's own deadline, reserving time for
        # the SSIM safety net, PNG encode and network transit, so the response
        # always lands in time. Previously the attack used a fixed 9000ms budget
        # against a 10000ms deadline — hard images overran to ~10.8s and timed out.
        deadline_ms = float(getattr(synapse, "timeout_seconds", 0) or 0) * 1000.0
        if deadline_ms <= 0.0:
            deadline_ms = 10_000.0  # protocol floor when the validator omits it
        RESPONSE_RESERVE_MS = 900.0     # PNG encode + network transit + jitter
        # Was 2000 (worst-case _dense_step1_flip). Lowered to 500 on 2026-05-23 —
        # after the refine rebalance + best-adv tracking, refine no longer produces
        # "flipped but low-score" results (its only safety-net trigger), AND the
        # safety_net_left_ms > 2200 gate in the SSIM block keeps it from firing
        # when there isn't time anyway. So this reserve is effectively unused; we
        # reclaim 1.5s for the attack budget on hard images.
        SAFETY_NET_RESERVE_MS = 500.0
        # Per-model budget cap. L has 15s deadline + ~2× per-forward cost vs M;
        # using M's 7000ms cap on L wastes ~5s of headroom AND yields ~2×
        # bigger K (median K = 18k vs M's 7k, observed 2026-05-27). The L cap
        # is sized so total wall time stays ~2.6s under the 15s deadline.
        model_budget_cap_ms = (
            self.guarantee_budget_ms_l
            if model_name == MODEL_NAME_L
            else self.guarantee_budget_ms
        )
        attack_budget_ms = max(
            2000.0,
            min(
                model_budget_cap_ms,
                deadline_ms - RESPONSE_RESERVE_MS - SAFETY_NET_RESERVE_MS,
            ),
        )

        if synapse.norm_type != "Linf":
            logger.info(f"task={task_id} skipped: unsupported norm_type={synapse.norm_type}")
            synapse.perturbed_image_b64 = synapse.clean_image_b64
            self._dump_eval_case(synapse, path_taken="skipped_norm_type")
            return synapse

        # ---- Abuse protection: reject abnormally large images ----
        # Real Pexels-medium challenges are typically <1.5M pixels (350×~1500 max).
        # 5M is a generous safety margin. Anything bigger is almost certainly a
        # probe/abuse attempt — they monopolize GPU for ~9s each and have been
        # slowing down legitimate validator queries.
        b64_len = len(synapse.clean_image_b64) if synapse.clean_image_b64 else 0
        if b64_len > 6_000_000:  # ~4.5MB base64 → ~3MB binary → typical PNG of >5M pixels
            caller = getattr(getattr(synapse, "dendrite", None), "hotkey", "?")
            logger.warning(
                f"task={task_id} ABUSE_REJECT b64_len={b64_len} (>6MB) caller={caller!s:.20s} "
                f"— returning clean image without attack to free GPU"
            )
            synapse.perturbed_image_b64 = synapse.clean_image_b64
            self._dump_eval_case(synapse, path_taken="abuse_reject")
            return synapse

        # ---- CACHE CHECK: serve a valid, single-byte cached solution ----
        # The cache was built across older eras when the attack escalated to
        # step_bytes>1; such entries have L∞ = 2/255, 4/255, 7/255 and score
        # 0.2-0.77 (or fail SSIM → 0). They MUST NOT be served — they bypass the
        # SSIM safety net entirely. A cache hit on a step>1 entry is evicted and
        # re-attacked fresh (which produces a dense ±1/255 result instead).
        if self._cache is not None:
            hit = self._cache.lookup(synapse.clean_image_b64, synapse.true_label, model_name)
            if hit is not None:
                cached_adv_b64, cached_K, _is_refine = hit
                try:
                    cached_adv = decode_image_b64(cached_adv_b64).to(self.device)
                    clean_chk = decode_image_b64(synapse.clean_image_b64).to(self.device)
                    cached_norm = float((cached_adv - clean_chk).abs().max().item())
                    target_idx_tmp = resolve_target_index(synapse.true_label)
                    if cached_norm > 1.5 / 255.0:
                        # step_bytes>1 entry — evict and fall through to a fresh attack.
                        self._cache.mark_verify_failure(synapse.clean_image_b64, synapse.true_label, model_name)
                        logger.info(
                            f"task={task_id} CACHE_EVICT_STEP_GT1 norm={cached_norm:.6f} "
                            f"(~{cached_norm * 255.0:.0f}/255) K={cached_K} — re-attacking fresh"
                        )
                    elif (
                        self._fast_cache_verify
                        and int(cached_K) < self._fast_cache_K_threshold
                        and cached_norm <= 1.0 / 255.0 + 1e-6
                    ):
                        # FAST PATH: small-K + clean 1/255 norm = trust the entry, skip
                        # the ~100ms model-forward verify. Cuts cache-hit latency from
                        # ~150ms to ~50ms, which materially reduces CPU contention
                        # during high-load windows. The norm check above already
                        # validated this entry is for THIS clean image (cached_norm
                        # measures cached_adv - current_clean L∞).
                        synapse.perturbed_image_b64 = cached_adv_b64
                        t_total_ms = (time.perf_counter() - t_start) * 1000.0
                        logger.info(
                            f"task={task_id} CACHE_HIT_FAST K={cached_K} norm={cached_norm:.6f} "
                            f"total_ms={t_total_ms:.0f} {self._cache.stats()}"
                        )
                        self._dump_eval_case(
                            synapse,
                            path_taken="cache_hit_fast",
                            flipped=True,
                            K=int(cached_K),
                            norm255=float(cached_norm) * 255.0,
                            total_ms=float(t_total_ms),
                        )
                        return synapse
                    elif target_idx_tmp is not None:
                        with torch.no_grad():
                            verify_margin = _logit_margin(model, cached_adv, target_idx_tmp)
                        if verify_margin > 0.05:
                            synapse.perturbed_image_b64 = cached_adv_b64
                            t_total_ms = (time.perf_counter() - t_start) * 1000.0
                            logger.info(
                                f"task={task_id} CACHE_HIT K={cached_K} norm={cached_norm:.6f} "
                                f"margin={verify_margin:.2f} total_ms={t_total_ms:.0f} {self._cache.stats()}"
                            )
                            self._dump_eval_case(
                                synapse,
                                path_taken="cache_hit",
                                flipped=True,
                                K=int(cached_K),
                                norm255=float(cached_norm) * 255.0,
                                total_ms=float(t_total_ms),
                            )
                            return synapse
                        else:
                            self._cache.mark_verify_failure(synapse.clean_image_b64, synapse.true_label, model_name)
                            logger.info(
                                f"task={task_id} CACHE_STALE margin={verify_margin:.2f} evicted, "
                                f"falling through to attack"
                            )
                except Exception as exc:
                    logger.warning(f"task={task_id} cache verify error: {exc}")
                    self._cache.mark_verify_failure(synapse.clean_image_b64, synapse.true_label, model_name)

        try:
            clean = decode_image_b64(synapse.clean_image_b64).to(self.device)
        except Exception as exc:
            logger.error(f"task={task_id} decode failed: {exc}")
            synapse.perturbed_image_b64 = synapse.clean_image_b64
            self._dump_eval_case(synapse, path_taken="decode_failed")
            return synapse

        # ---- Oversize gate (post-decode) ----
        # The b64-length pre-filter above misses highly-compressible giant images:
        # a 72-megapixel image can PNG-compress under 6MB and slip through. Such an
        # image cannot be attacked within the validator's 10s deadline on CPU — a
        # live one took 27.7s and scored 0 (timeout) while monopolising the CPU and
        # starving concurrent queries. Reject it here (return the clean image fast)
        # so the deadline is respected. Scores 0 either way, but in ~1s not ~28s.
        if clean.numel() > self._max_image_numel:
            caller = getattr(getattr(synapse, "dendrite", None), "hotkey", "?")
            logger.warning(
                f"task={task_id} ABUSE_REJECT numel={clean.numel()} "
                f"(>{self._max_image_numel}) caller={caller!s:.20s} "
                f"— returning clean image without attack (cannot beat 10s deadline)"
            )
            synapse.perturbed_image_b64 = synapse.clean_image_b64
            self._dump_eval_case(synapse, path_taken="abuse_reject_oversize")
            return synapse

        # Cache-miss capture: reaching here means the cache had no usable entry
        # (genuine miss, or step>1 / stale eviction). Dump the clean image once
        # so the offline coverage solver can re-solve it to minimum K.
        if self._cache is not None and self._miss_dump_dir:
            try:
                import json as _json
                miss_key = AttackCache._key(synapse.clean_image_b64, synapse.true_label, model_name)
                miss_path = os.path.join(self._miss_dump_dir, f"{miss_key}.json")
                if not os.path.exists(miss_path):
                    tmp = miss_path + ".tmp"
                    with open(tmp, "w") as _mf:
                        _json.dump({"image_b64": synapse.clean_image_b64,
                                    "true_label": synapse.true_label,
                                    "ts": time.time()}, _mf)
                    os.replace(tmp, miss_path)
            except Exception as exc:
                logger.warning(f"task={task_id} miss-dump failed: {exc}")

        target_index = resolve_target_index(synapse.true_label)
        fallback_used = False
        if target_index is None:
            with torch.no_grad():
                target_index = predict_index(model, clean)
            fallback_used = True
            logger.warning(
                f"task={task_id} true_label={synapse.true_label!r} unresolved; "
                f"using model's clean prediction idx={target_index}"
            )

        if self.attack_algo == "refine":
            result = compute_min_pixel_adv_refine(
                model=model, clean=clean, target_index=target_index, device=self.device,
                objective=self.objective,
                margin_threshold=self.margin_threshold,
                minimize_margin=self.minimize_margin,
                budget_ms=attack_budget_ms,
            )
        elif self.attack_algo == "sparse_cw":
            # Solution #2 — continuous proximal-CW min-pixel attack. Lazy import:
            # neurons.attack_sparse_cw imports from this module, so a top-level
            # import here would be a cycle. sys.modules caches it after call 1.
            from neurons.attack_sparse_cw import compute_min_pixel_adv_sparse_cw
            result = compute_min_pixel_adv_sparse_cw(
                model=model, clean=clean, target_index=target_index, device=self.device,
                objective=self.objective,
                budget_ms=attack_budget_ms,
            )
        elif self.attack_algo == "iht":
            result = compute_min_pixel_adv_iht(
                model=model, clean=clean, target_index=target_index, device=self.device,
                objective=self.objective,
                margin_threshold=self.margin_threshold,
                minimize_margin=self.minimize_margin,
                budget_ms=attack_budget_ms,
            )
        elif self.attack_algo == "minimal":
            result = compute_min_pixel_adv_minimal(
                model=model, clean=clean, target_index=target_index, device=self.device,
                objective=self.objective,
                margin_threshold=self.margin_threshold,
                minimize_margin=self.minimize_margin,
                n_alt_classes=self.guarantee_n_alts,
                budget_ms=attack_budget_ms,
            )
        elif self.attack_algo == "guarantee":
            result = compute_min_pixel_adv_guarantee(
                model=model, clean=clean, target_index=target_index, device=self.device,
                objective=self.objective,
                initial_step=self.greedy_initial_step,
                step_growth=self.greedy_step_growth,
                max_iters=self.greedy_max_iters,
                margin_threshold=self.margin_threshold,
                n_alt_classes=self.guarantee_n_alts,
                budget_ms=attack_budget_ms,
            )
        elif self.attack_algo == "escalating_restart":
            import hashlib
            seed = int(hashlib.sha256(str(task_id).encode()).hexdigest()[:8], 16)
            result = compute_min_pixel_adv_with_restarts(
                model=model, clean=clean, target_index=target_index, device=self.device,
                objective=self.objective,
                initial_step=self.greedy_initial_step,
                step_growth=self.greedy_step_growth,
                max_iters=self.greedy_max_iters,
                margin_threshold=self.margin_threshold,
                n_restarts=self.n_restarts,
                restart_init_K=self.restart_init_K,
                seed=seed,
            )
        elif self.attack_algo == "escalating":
            result = compute_min_pixel_adv_escalating(
                model=model, clean=clean, target_index=target_index, device=self.device,
                objective=self.objective,
                initial_step=self.greedy_initial_step,
                step_growth=self.greedy_step_growth,
                max_iters=self.greedy_max_iters,
                margin_threshold=self.margin_threshold,
            )
        elif self.attack_algo == "greedy":
            result = compute_min_pixel_adv_greedy(
                model=model, clean=clean, target_index=target_index, device=self.device,
                objective=self.objective,
                initial_step=self.greedy_initial_step,
                step_growth=self.greedy_step_growth,
                max_iters=self.greedy_max_iters,
                margin_threshold=self.margin_threshold,
                final_bisect=self.bisect,
            )
        else:  # "doubling"
            result = compute_min_pixel_adv(
                model=model, clean=clean, target_index=target_index, device=self.device,
                objective=self.objective,
                max_iters=self.max_iters,
                bisect=self.bisect,
                margin_threshold=self.margin_threshold,
            )

        # ---- SSIM SAFETY NET ----
        # If the attack escalated to step_bytes>1, the perturbation has a large
        # L∞ (e.g. 7/255) and goes dense → SSIM < 0.98 → the validator scores it
        # 0 (below_min_ssim). A dense ±1/255 perturbation is SSIM-safe and beats
        # ANY step>1 result (step>1 tanks the 0.7-weighted linf_score). So
        # whenever the attack's own result would score poorly, fall back to a
        # dense step-1 attempt and send whichever the validator scores higher.
        def _expected_score(a: torch.Tensor, flipped: bool) -> float:
            if not flipped:
                return 0.0
            if _ssim_local(clean, a) < 0.98:
                return 0.0  # validator rejects: below_min_ssim
            return _validator_score_estimate(clean, a)

        adv_out = result.adv
        orig_score = _expected_score(result.adv, result.flipped)
        # Deadline guard for the SSIM safety net: _dense_step1_flip runs a full
        # extra step-1 PGD (~1.8s on CPU). Skip it when the attack already failed
        # to flip (a weaker step-1 retry won't succeed where refine's strong-PGD
        # already didn't) or when too little time is left before the validator's
        # timeout — overrunning the deadline scores the round 0, which is what
        # caused UID 240's zero rounds.
        safety_net_left_ms = (
            deadline_ms - (time.perf_counter() - t_start) * 1000.0 - RESPONSE_RESERVE_MS
        )
        if orig_score < 0.80 and result.flipped and safety_net_left_ms > 2200.0:
            try:
                ds_adv, ds_flipped, ds_K = _dense_step1_flip(
                    model, clean, target_index, self.device
                )
                ds_score = _expected_score(ds_adv, ds_flipped)
                if ds_score > orig_score:
                    logger.info(
                        f"task={task_id} SSIM_SAFETY_NET dense-step1 score={ds_score:.4f} "
                        f"> attack score={orig_score:.4f} (attack norm "
                        f"{float((result.adv - clean).abs().max().item()):.5f}) — using dense step-1"
                    )
                    adv_out = ds_adv
                    result = AttackResult(
                        adv=ds_adv, K=ds_K, max_K=result.max_K,
                        forward_calls=result.forward_calls, grad_calls=result.grad_calls,
                        flipped=ds_flipped, t_grad_ms=result.t_grad_ms,
                        t_total_ms=result.t_total_ms, iter_used=result.iter_used,
                    )
            except Exception as exc:
                logger.warning(f"task={task_id} SSIM safety net error (keeping attack result): {exc}")

        # ---- DIAGNOSTIC: capture step>1 escalations for offline debugging ----
        # When the result is NOT a clean ±1/255 perturbation, the step-1 attack
        # failed on an image champions flip at step-1. Dump the clean image so
        # the failure can be reproduced and root-caused offline. Capped at 25.
        try:
            if float((adv_out - clean).abs().max().item()) > 1.5 / 255.0:
                import glob as _glob
                import json as _json
                _sdir = os.path.join(
                    getattr(self.config.logging, "logging_dir", "./logs"), "escalation_samples"
                )
                os.makedirs(_sdir, exist_ok=True)
                if len(_glob.glob(os.path.join(_sdir, "*.json"))) < 25:
                    with open(os.path.join(_sdir, f"{task_id}.json"), "w") as _fh:
                        _json.dump({
                            "task_id": task_id,
                            "true_label": synapse.true_label,
                            "clean_b64": synapse.clean_image_b64,
                            "K": int(result.K),
                            "norm255": float((adv_out - clean).abs().max().item()) * 255.0,
                        }, _fh)
                    logger.info(f"task={task_id} ESCALATION_CAPTURED (norm>1/255) for offline debug")
        except Exception:
            pass

        # Encode (fast PNG)
        synapse.perturbed_image_b64 = encode_png_fast(adv_out)
        t_total_ms = (time.perf_counter() - t_start) * 1000.0

        # ---- ROUND-TRIP VERIFY ----
        # PNG encoding of an uint8-quantised adv should be lossless on RGB, but
        # a rare edge case (image dims, encoder quirk) could nudge the prediction
        # back to the original label after decode. When that happens the validator
        # measures `label_match_with_original` and scores 0. We still SEND the
        # response (the validator's float-precision may accept it), but we DO NOT
        # cache an entry that doesn't survive its own round-trip — that would
        # poison future hits on the same image.
        roundtrip_ok = True
        if self._roundtrip_verify and result.flipped:
            verify_left_ms = (
                deadline_ms - (time.perf_counter() - t_start) * 1000.0 - RESPONSE_RESERVE_MS
            )
            if verify_left_ms > 400.0:
                try:
                    adv_rt = decode_image_b64(synapse.perturbed_image_b64).to(self.device)
                    with torch.no_grad():
                        rt_pred = int(predict_index(model, adv_rt))
                    roundtrip_ok = (rt_pred != target_index)
                    if not roundtrip_ok:
                        logger.warning(
                            f"task={task_id} ROUNDTRIP_FAIL target={target_index} rt_pred={rt_pred} "
                            f"K={result.K} — flipped on tensor but reverted after PNG; NOT caching"
                        )
                except Exception as exc:
                    logger.warning(f"task={task_id} roundtrip verify error: {exc}")

        # ---- CACHE WRITE: store this solution for future re-occurrences ----
        # Skip caching if round-trip verify failed — don't seed bad entries.
        if self._cache is not None and result.flipped and roundtrip_ok:
            self._cache.put(
                synapse.clean_image_b64,
                synapse.true_label,
                synapse.perturbed_image_b64,
                result.K,
                model_name=model_name,
            )

        # Periodic cache-stats log
        if self._cache is not None and (self._challenge_count % self._cache_stats_every == 0):
            logger.info(f"[CACHE_STATS] {self._cache.stats()}")

        # Local score estimate — measured from the actual adv tensor, faithful to
        # current validator scoring (SPEED_WEIGHT=0, so speed no longer counts).
        N = int(clean.numel())
        if result.flipped:
            est_rmse = float(torch.sqrt(torch.mean((result.adv - clean) ** 2)).item())
            est_score_val = float(_validator_score_estimate(clean, result.adv))
            est_score_str = f"{est_score_val:.4f}"
        else:
            est_rmse = float("nan")
            est_score_val = None
            est_score_str = "FAIL"

        logger.info(
            f"task={task_id} K={result.K}/{result.max_K} N={N} iter={result.iter_used} "
            f"fwd_calls={result.forward_calls} grad_calls={result.grad_calls} "
            f"grad_ms={result.t_grad_ms:.0f} attack_ms={result.t_total_ms:.0f} total_ms={t_total_ms:.0f} "
            f"est_rmse={est_rmse:.6f} est_score_local={est_score_str} flipped={result.flipped} "
            f"true={synapse.true_label!r} fallback_target={fallback_used}"
        )
        self._dump_eval_case(
            synapse,
            path_taken="attacked",
            flipped=bool(result.flipped),
            K=int(result.K),
            norm255=float((adv_out - clean).abs().max().item()) * 255.0,
            est_rmse=None if est_score_val is None else est_rmse,
            est_score=est_score_val,
            attack_ms=float(result.t_total_ms),
            total_ms=float(t_total_ms),
            fallback_target=bool(fallback_used),
        )
        return synapse

    async def blacklist(self, synapse: AttackChallenge) -> typing.Tuple[bool, str]:
        if synapse.dendrite is None or synapse.dendrite.hotkey is None:
            return True, "Missing caller hotkey"
        hotkey = synapse.dendrite.hotkey
        if hotkey not in self.metagraph.hotkeys:
            return True, "Unregistered caller"
        uid = self.metagraph.hotkeys.index(hotkey)
        if not self.metagraph.validator_permit[uid]:
            return True, "Caller is not validator"
        return False, "OK"

    async def priority(self, synapse: AttackChallenge) -> float:
        if synapse.dendrite is None or synapse.dendrite.hotkey is None:
            return 0.0
        if synapse.dendrite.hotkey not in self.metagraph.hotkeys:
            return 0.0
        uid = self.metagraph.hotkeys.index(synapse.dendrite.hotkey)
        return float(self.metagraph.S[uid])

    def _try_serve_axon(self) -> bool:
        """Submit serve_axon extrinsic; return True on success, False on failure
        (e.g., ServingRateLimitExceeded). Never raises — logs and returns."""
        try:
            self.axon.serve(netuid=self.config.netuid, subtensor=self.subtensor)
            logger.info(
                f"[MINER] axon.serve() submitted: "
                f"port={getattr(self.axon, 'port', '?')} "
                f"ext={getattr(self.axon, 'external_ip', '?')}:{getattr(self.axon, 'external_port', '?')}"
            )
            return True
        except Exception as e:
            logger.warning(f"[MINER] axon.serve() failed (will retry periodically): {e}")
            return False

    def _chain_matches_served_axon(self) -> bool:
        """Compare on-chain advertised axon for our hotkey vs what we're serving."""
        try:
            my_hotkey = self.wallet.hotkey.ss58_address
            if my_hotkey not in self.metagraph.hotkeys:
                return False
            uid = self.metagraph.hotkeys.index(my_hotkey)
            chain_axon = self.metagraph.axons[uid]
            expected_port = int(getattr(self.axon, "external_port", 0) or getattr(self.axon, "port", 0))
            expected_ip = str(getattr(self.axon, "external_ip", "") or "")
            ok = (
                (not expected_ip or str(chain_axon.ip) == expected_ip)
                and int(chain_axon.port) == expected_port
            )
            if not ok:
                logger.info(
                    f"[MINER] chain axon {chain_axon.ip}:{chain_axon.port} "
                    f"does NOT match expected {expected_ip}:{expected_port}"
                )
            return ok
        except Exception as e:
            logger.warning(f"[MINER] _chain_matches_served_axon failed: {e}")
            return True  # don't trigger retry on transient error

    def run(self) -> None:
        self.sync()
        if self.wallet.hotkey.ss58_address not in self.metagraph.hotkeys:
            raise RuntimeError("Miner hotkey is not registered on this netuid.")
        logger.info(
            f"Serving min-pix miner axon {self.axon} on network: "
            f"{self.config.subtensor.network} netuid: {self.config.netuid}"
        )
        self._try_serve_axon()
        self.axon.start()
        logger.info("Min-pix miner started. Waiting for validator queries.")
        last_serve_check = time.time()
        last_cache_reload = time.time()
        SERVE_RECHECK_SECONDS = 300  # 5 min — subnet serving_rate_limit is ~50 blocks (~10 min)
        CACHE_RELOAD_SECONDS = 300   # 5 min — pick up new prebuilt cache entries from background builder
        while True:
            time.sleep(12)
            self.sync()
            if time.time() - last_serve_check >= SERVE_RECHECK_SECONDS:
                last_serve_check = time.time()
                if not self._chain_matches_served_axon():
                    self._try_serve_axon()
            if self._cache is not None and time.time() - last_cache_reload >= CACHE_RELOAD_SECONDS:
                last_cache_reload = time.time()
                added = self._cache.reload_prebuilt()
                if added > 0:
                    logger.info(f"[CACHE] hot-merged {added} entries from prebuilt; total={len(self._cache.cache)}")


def build_config() -> typing.Any:
    parser = argparse.ArgumentParser(description="Perturb subnet miner (min-pixel ±1/255 attack)")
    parser.add_argument("--netuid", type=int, required=True)
    parser.add_argument("--network", type=str, default=os.getenv("NETWORK", "finney"))
    parser.add_argument(
        "--subtensor.chain_endpoint",
        dest="chain_endpoint",
        type=str,
        default=os.getenv("SUBTENSOR_CHAIN_ENDPOINT", os.getenv("CHAIN_ENDPOINT", "")),
    )
    parser.add_argument("--wallet.name", dest="wallet_name", type=str, default=os.getenv("WALLET_NAME", "default"))
    parser.add_argument("--wallet.hotkey", dest="wallet_hotkey", type=str, default=os.getenv("HOTKEY_NAME", "default"))
    parser.add_argument("--logging-dir", dest="logging_dir", type=str, default=os.getenv("LOGGING_DIR", "./logs"))
    parser.add_argument("--log-level", dest="log_level", type=str, default=os.getenv("LOG_LEVEL", "INFO"))
    parser.add_argument(
        "--axon.port",
        dest="axon_port",
        type=int,
        default=int(os.getenv("MINER_PORT", os.getenv("AXON_PORT", "9000"))),
    )
    parser.add_argument(
        "--axon.external_ip",
        dest="axon_external_ip",
        type=str,
        default=os.getenv("AXON_EXTERNAL_IP", ""),
    )
    parser.add_argument(
        "--axon.external_port",
        dest="axon_external_port",
        type=int,
        default=int(os.getenv("AXON_EXTERNAL_PORT", "0")),
    )

    if hasattr(bt, "config"):
        config = bt.config(parser)
    else:
        config = parser.parse_args()

    if not hasattr(config, "wallet"):
        config.wallet = type("WalletConfig", (), {})()
    config.wallet.name = getattr(config.wallet, "name", getattr(config, "wallet_name", "default"))
    config.wallet.hotkey = getattr(config.wallet, "hotkey", getattr(config, "wallet_hotkey", "default"))

    if not hasattr(config, "subtensor"):
        config.subtensor = type("SubtensorConfig", (), {})()
    config.subtensor.network = getattr(config.subtensor, "network", getattr(config, "network", "finney"))
    config.subtensor.chain_endpoint = getattr(
        config.subtensor, "chain_endpoint", getattr(config, "chain_endpoint", "")
    )

    if not hasattr(config, "logging"):
        config.logging = type("LoggingConfig", (), {})()
    config.logging.logging_dir = getattr(config.logging, "logging_dir", getattr(config, "logging_dir", "./logs"))

    if not hasattr(config, "axon"):
        config.axon = type("AxonConfig", (), {})()

    # Force-override from env. bt.config(parser) silently re-registers --axon.port
    # via bt.axon.add_args, which clobbers our custom dest='axon_port' and leaves
    # config.axon.port = bittensor's default (8091). Reading from env directly here
    # guarantees our intended port wins.
    env_port = os.getenv("MINER_PORT") or os.getenv("AXON_PORT")
    if env_port:
        config.axon.port = int(env_port)
    else:
        # No env override — fall back to whatever bittensor parsed (e.g. CLI --axon.port)
        config.axon.port = int(getattr(config.axon, "port", getattr(config, "axon_port", 9000)))

    env_ext_ip = os.getenv("AXON_EXTERNAL_IP", "").strip()
    if env_ext_ip:
        config.axon.external_ip = env_ext_ip
    else:
        ext_ip = getattr(config.axon, "external_ip", getattr(config, "axon_external_ip", "")) or ""
        if ext_ip:
            config.axon.external_ip = ext_ip

    env_ext_port = os.getenv("AXON_EXTERNAL_PORT", "").strip()
    if env_ext_port and env_ext_port != "0":
        config.axon.external_port = int(env_ext_port)
    else:
        ext_port = int(getattr(config.axon, "external_port", getattr(config, "axon_external_port", 0)) or 0)
        if ext_port > 0:
            config.axon.external_port = ext_port

    config.log_level = getattr(config, "log_level", os.getenv("LOG_LEVEL", "INFO"))
    return config


if __name__ == "__main__":
    miner = MinPixMiner(config=build_config())
    miner.run()
