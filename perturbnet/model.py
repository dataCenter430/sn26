from __future__ import annotations

import torch
from torchvision.models import (
    EfficientNet_V2_L_Weights,
    EfficientNet_V2_M_Weights,
    efficientnet_v2_l,
    efficientnet_v2_m,
)

# The Perturb sn26 validator is migrating from EfficientNet-V2-M to -V2-L
# (upstream PR #21, 2026-05-27). During the rollout window the live miner
# sees both: most challenges still carry model_name="EfficientNetV2-M" while
# a growing minority carry "EfficientNetV2-L". This module exposes both
# loaders + their preprocess pipelines, so the miner / continuous-solver
# can keep two models in memory and dispatch per challenge.
#
# Backwards compatibility: the original single-model API
# (load_efficientnet_v2_m, predict_index, logits_for_images) stays intact —
# each model carries its own preprocess via `model._preprocess`, so existing
# call sites that pass `model` keep working without knowing which variant
# they hold.

_M_WEIGHTS = EfficientNet_V2_M_Weights.IMAGENET1K_V1
_L_WEIGHTS = EfficientNet_V2_L_Weights.IMAGENET1K_V1

# Both models are trained on ImageNet-1K — same class indices, so labels
# don't need to be model-specific.
WEIGHTS = _M_WEIGHTS  # retained for legacy callers
LABELS = [label.lower() for label in _M_WEIGHTS.meta.get("categories", [])]
LABEL_TO_INDEX = {label: idx for idx, label in enumerate(LABELS)}
PREPROCESS = _M_WEIGHTS.transforms()  # retained for legacy callers

# Canonical synapse model_name strings — match validator AttackChallenge.model_name.
MODEL_NAME_M = "EfficientNetV2-M"
MODEL_NAME_L = "EfficientNetV2-L"
DEFAULT_MODEL_NAME = MODEL_NAME_M  # what to assume when synapse omits the field


def _build_model(factory, weights, model_name: str, device: torch.device) -> torch.nn.Module:
    try:
        model = factory(weights=weights)
    except Exception:
        # Keep model family stable even if pretrained weights are unavailable.
        model = factory(weights=None)
    model = model.to(device).eval()
    # Attach preprocess + name so `predict_index` / `logits_for_images` can
    # route correctly without knowing which variant they got.
    model._preprocess = weights.transforms()
    model._model_name = model_name
    return model


def load_efficientnet_v2_m(device: torch.device) -> torch.nn.Module:
    return _build_model(efficientnet_v2_m, _M_WEIGHTS, MODEL_NAME_M, device)


def load_efficientnet_v2_l(device: torch.device) -> torch.nn.Module:
    return _build_model(efficientnet_v2_l, _L_WEIGHTS, MODEL_NAME_L, device)


def load_by_name(model_name: str | None, device: torch.device) -> torch.nn.Module:
    """Load whichever EfficientNetV2 variant the validator asked for.

    Unknown / missing model_name falls back to M — that matches the validator's
    pre-migration behavior and keeps the legacy cache useful."""
    if model_name == MODEL_NAME_L:
        return load_efficientnet_v2_l(device)
    return load_efficientnet_v2_m(device)


def resolve_target_index(target_label: str) -> int | None:
    return LABEL_TO_INDEX.get(target_label.strip().lower())


def normalize_prediction_label(raw_label: str) -> str:
    return raw_label.strip().lower().replace("_", " ")


def _preprocess_for_efficientnet_v2_m(image_bchw: torch.Tensor) -> torch.Tensor:
    # Legacy direct-import path. New code should use `model._preprocess(x)` so
    # it works for both V2-M and V2-L without knowing the variant.
    return PREPROCESS(image_bchw)


def _preprocess_for_efficientnet_v2_l(image_bchw: torch.Tensor) -> torch.Tensor:
    # Mirrors the M variant above. Provided so upstream scripts that import this
    # symbol (post PR #21 V2-L migration) keep working without modification.
    return _L_WEIGHTS.transforms()(image_bchw)


def predict_index(model: torch.nn.Module, image_chw: torch.Tensor) -> int:
    with torch.no_grad():
        # Use the model-attached preprocess so this works for whichever variant
        # was loaded; falls back to the legacy M preprocess if a bare nn.Module
        # is passed (e.g., older tests).
        preprocess = getattr(model, "_preprocess", PREPROCESS)
        logits = model(preprocess(image_chw.unsqueeze(0)))
        return int(logits.argmax(dim=1).item())


def logits_for_images(model: torch.nn.Module, image_bchw: torch.Tensor) -> torch.Tensor:
    preprocess = getattr(model, "_preprocess", PREPROCESS)
    return model(preprocess(image_bchw))


def predict_label(model: torch.nn.Module, image_chw: torch.Tensor) -> str:
    idx = predict_index(model=model, image_chw=image_chw)
    if 0 <= idx < len(LABELS):
        return LABELS[idx]
    return str(idx)
