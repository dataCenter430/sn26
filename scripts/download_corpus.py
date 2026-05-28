"""
Download a fixed test corpus from Pexels so attack variants can be A/B tested
on identical inputs.

Saves images + a manifest.json with each image's true_label (EfficientNetV2-M
prediction), prompt, dimensions, and source URL. The benchmark can then point
at the corpus dir with --corpus-dir and skip the Pexels API entirely.

Usage:
    .venv/bin/python scripts/download_corpus.py \\
        --pexels-api-key YOUR_KEY \\
        --out-dir corpus \\
        --n 40

    # Later, run benchmarks against the corpus:
    .venv/bin/python scripts/local_benchmark.py --corpus-dir corpus ...
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import random
import sys
import time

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
from scripts.prompt_label_filter import label_belongs_to_prompt


def fetch_image(api_key: str, prompt: str, *, variant: str, per_page: int, page_span: int, rng: random.Random):
    params = {"query": prompt, "page": rng.randint(1, page_span), "per_page": per_page}
    r = requests.get(
        "https://api.pexels.com/v1/search",
        params=params,
        headers={"Authorization": api_key},
        timeout=15,
    )
    r.raise_for_status()
    data = r.json()
    photos = data.get("photos") or []
    if not photos:
        raise ValueError(f"no photos for prompt={prompt!r}")
    photo = photos[rng.randrange(len(photos))]
    src = photo.get("src", {}) or {}
    url = (
        src.get(variant)
        or src.get("medium") or src.get("large") or src.get("large2x") or src.get("original")
    )
    if not url:
        raise ValueError(f"no usable URL for variant={variant!r}")
    img_resp = requests.get(url, timeout=20)
    img_resp.raise_for_status()
    return url, photo.get("id"), img_resp.content


def sample_epsilon(rng: random.Random) -> float:
    # Mirrors validator._sample_epsilon: 0.06 + rng.randint(0, 1399) / 10000
    return 0.06 + rng.randint(0, 1399) / 10000.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pexels-api-key", default=os.getenv("PEXELS_API_KEY", ""))
    parser.add_argument("--out-dir", default="corpus")
    parser.add_argument("--n", type=int, default=40, help="Number of challenges to fetch")
    parser.add_argument("--variant", default="medium",
                        choices=["tiny", "small", "medium", "large", "large2x", "portrait", "landscape", "original"])
    parser.add_argument("--per-page", type=int, default=40)
    parser.add_argument("--page-span", type=int, default=10)
    parser.add_argument("--prompts", default=",".join(C.PROMPTS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-llm-filter", action="store_true",
                        help="Don't apply the prompt/label semantic filter. Default ON (matches validator's LLM check).")
    args = parser.parse_args()

    if not args.pexels_api_key:
        print("ERROR: --pexels-api-key required (or PEXELS_API_KEY env)", file=sys.stderr)
        return 1

    prompts_list = [p.strip() for p in args.prompts.split(",") if p.strip()]
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[setup] device={device}")
    if device.type == "cuda":
        try:
            print(f"[setup] gpu={torch.cuda.get_device_name(0)}")
        except Exception:
            pass
    print("[setup] loading EfficientNetV2-M for label prediction...")
    model = load_efficientnet_v2_m(device)

    rng = random.Random(args.seed)
    manifest = []
    skipped = 0
    skip_budget = max(20, args.n * 3)
    print(f"[fetch] downloading up to {args.n} images to {out_dir}/")
    print("-" * 80)

    while len(manifest) < args.n:
        prompt = rng.choice(prompts_list)
        epsilon = sample_epsilon(rng)
        try:
            url, photo_id, img_bytes = fetch_image(
                args.pexels_api_key, prompt,
                variant=args.variant, per_page=args.per_page, page_span=args.page_span, rng=rng,
            )
        except Exception as exc:
            skipped += 1
            print(f"  SKIP {prompt:>16s}: fetch error: {exc}")
            if skipped > skip_budget:
                print("  too many fetch failures, aborting")
                return 1
            continue

        # Determine true_label = model's prediction on this image (validator does the same).
        image_b64 = base64.b64encode(img_bytes).decode("utf-8")
        try:
            clean = decode_image_b64(image_b64).to(device)
        except Exception as exc:
            skipped += 1
            print(f"  SKIP {prompt:>16s}: decode error: {exc}")
            continue

        with torch.no_grad():
            true_label = normalize_prediction_label(predict_label(model, clean))
        target_index = resolve_target_index(true_label)
        if target_index is None:
            skipped += 1
            print(f"  SKIP {prompt:>16s}: label unresolved: {true_label!r}")
            continue

        # Mirror validator's LLM filter: reject if predicted label isn't semantically
        # in the prompt category (e.g. "butcher shop" for prompt="porcine" gets rejected).
        if not args.skip_llm_filter:
            if not label_belongs_to_prompt(true_label, prompt):
                skipped += 1
                print(f"  LLM-FILTER {prompt:>16s}: drop true_label={true_label!r}")
                continue

        idx = len(manifest)
        img_path = os.path.join(out_dir, f"{idx:04d}_{prompt}_{photo_id}.bin")
        with open(img_path, "wb") as f:
            f.write(img_bytes)

        H, W = int(clean.shape[1]), int(clean.shape[2])
        manifest.append({
            "idx": idx,
            "filename": os.path.basename(img_path),
            "prompt": prompt,
            "true_label": true_label,
            "target_index": int(target_index),
            "epsilon": float(epsilon),
            "H": H,
            "W": W,
            "N": int(clean.numel()),
            "pexels_id": photo_id,
            "source_url": url,
            "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        print(f"  [{idx+1:>3d}/{args.n}] {prompt:>16s}  true={true_label:<28.28s} eps={epsilon:.4f} {H}x{W}")

    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump({
            "n": len(manifest),
            "seed": args.seed,
            "variant": args.variant,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "items": manifest,
        }, f, indent=2)
    print("-" * 80)
    print(f"[done] {len(manifest)} images saved to {out_dir}/, manifest at {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
