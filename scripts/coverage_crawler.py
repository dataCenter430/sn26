"""
Exhaustive coverage crawler for the Perturb sn26 validator image space.

Unlike scripts/download_corpus.py (which RANDOM-samples a small benchmark
corpus), this crawler ENUMERATES the validator's entire reachable image set:
every prompt x every page x every photo, using the validator's exact Pexels
fetch pattern (validator.py::_fetch_image_for_prompt). The result is a complete
"coverage corpus" that the offline solver farm turns into a prebuilt cache.

The validator reachable space is bounded and small enough to fully precompute:

    20 prompts (perturbnet.constants.PROMPTS)
    x  pexels_page_span pages          (validator default 10)
    x  pexels_per_page  photos/page    (validator default 40)
  = ~8,000 images, variant "medium".

Under the current scoring (SPEED_WEIGHT=0 -> score is pure minimum-K), caching
every reachable image at minimum K and serving it from the live miner is the
whole game. This crawler is step 1: know every image the validator can send.

What it does
------------
* Walks every (prompt, page), downloads every photo at the validator's image
  variant, deduplicates by Pexels photo id (and content hash as a safety net).
* Runs EfficientNetV2-M to record each image's true_label (the validator does
  the same: true_label = model's clean prediction) and applies the prompt/label
  filter that approximates the validator's LLM category check.
* Maintains a persistent registry.json keyed by Pexels photo id, with
  first_seen / last_seen timestamps so DRIFT is visible: re-running the crawler
  surfaces newly-appeared photos (need solving) and stale ones (dropped out of
  the validator's reachable pages).
* Fully resumable — already-downloaded photos are skipped unless --recrawl.

Usage
-----
    # First full crawl:
    .venv/bin/python scripts/coverage_crawler.py --pexels-api-key KEY

    # Periodic re-crawl to track Pexels drift (re-fetches every page):
    .venv/bin/python scripts/coverage_crawler.py --pexels-api-key KEY --recrawl

    # Paced incremental crawl (bounded new downloads, gentle on rate limits):
    .venv/bin/python scripts/coverage_crawler.py --pexels-api-key KEY \\
        --max-new 500 --request-delay 2.0

Output (default --out-dir coverage/):
    coverage/images/<pexels_id>.bin   raw image bytes (validator variant)
    coverage/registry.json            per-photo metadata + drift timestamps
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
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

_PEXELS_SEARCH = "https://api.pexels.com/v1/search"
# Validator's image-URL fallback chain (validator.py::_fetch_image_for_prompt).
_VARIANT_FALLBACK = ("medium", "large", "large2x", "original")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _atomic_write_json(path: str, obj: dict) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def search_page(
    api_key: str, prompt: str, page: int, per_page: int, *, max_retries: int = 5
) -> list[dict]:
    """One Pexels search request. Handles 429 (rate limit) with backoff.

    Returns the raw photo dicts (possibly empty if the page is past the end of
    results for this prompt)."""
    params = {"query": prompt, "page": page, "per_page": per_page}
    headers = {"Authorization": api_key}
    for attempt in range(max_retries):
        try:
            r = requests.get(_PEXELS_SEARCH, params=params, headers=headers, timeout=15)
        except requests.RequestException as exc:
            wait = 5.0 * (attempt + 1)
            print(f"    network error ({exc}); retry in {wait:.0f}s")
            time.sleep(wait)
            continue
        if r.status_code == 429:
            wait = float(r.headers.get("Retry-After", 60))
            print(f"    rate-limited (429); sleeping {wait:.0f}s")
            time.sleep(wait)
            continue
        r.raise_for_status()
        remaining = r.headers.get("X-Ratelimit-Remaining")
        if remaining is not None and remaining.isdigit() and int(remaining) < 20:
            print(f"    [rate] only {remaining} API calls left this window")
        data = r.json()
        return data.get("photos") or []
    raise RuntimeError(f"search failed after {max_retries} retries: prompt={prompt!r} page={page}")


def pick_image_url(photo: dict, variant: str) -> str | None:
    """Mirror the validator's URL fallback chain for the chosen variant."""
    src = photo.get("src") or {}
    if not isinstance(src, dict):
        return None
    chain = (variant,) + tuple(v for v in _VARIANT_FALLBACK if v != variant)
    for key in chain:
        url = src.get(key)
        if isinstance(url, str) and url.strip():
            return url
    return None


def download_image(url: str, *, max_retries: int = 4) -> bytes:
    for attempt in range(max_retries):
        try:
            r = requests.get(url, timeout=20)
            r.raise_for_status()
            if not r.content:
                raise ValueError("empty image bytes")
            return r.content
        except requests.RequestException as exc:
            if attempt == max_retries - 1:
                raise
            time.sleep(3.0 * (attempt + 1))
    raise RuntimeError("unreachable")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--pexels-api-key", default=os.getenv("PEXELS_API_KEY", ""))
    ap.add_argument("--out-dir", default="coverage")
    ap.add_argument("--variant", default="medium",
                    choices=["tiny", "small", "medium", "large", "large2x",
                             "portrait", "landscape", "original"],
                    help="Image variant — MUST match the validator (default medium)")
    ap.add_argument("--per-page", type=int, default=40,
                    help="Photos per page — match validator pexels_per_page (default 40)")
    ap.add_argument("--page-span", type=int, default=10,
                    help="Pages per prompt — match validator pexels_page_span (default 10)")
    ap.add_argument("--prompts", default=",".join(C.PROMPTS),
                    help="Comma-separated prompts (default: all 20 validator prompts)")
    ap.add_argument("--request-delay", type=float, default=1.5,
                    help="Seconds between Pexels API search calls (rate-limit courtesy)")
    ap.add_argument("--max-new", type=int, default=0,
                    help="Stop after this many NEW images downloaded (0 = no limit)")
    ap.add_argument("--recrawl", action="store_true",
                    help="Re-fetch every page even for already-seen photos (drift tracking)")
    ap.add_argument("--skip-llm-filter", action="store_true",
                    help="Don't compute the prompt/label semantic filter flag")
    args = ap.parse_args()

    if not args.pexels_api_key:
        print("ERROR: --pexels-api-key required (or set PEXELS_API_KEY env)", file=sys.stderr)
        return 1

    prompts = [p.strip() for p in args.prompts.split(",") if p.strip()]
    out_dir = os.path.abspath(args.out_dir)
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    registry_path = os.path.join(out_dir, "registry.json")

    # ---- load existing registry (resumable / drift tracking) ----
    registry: dict[str, dict] = {}
    if os.path.exists(registry_path):
        try:
            with open(registry_path) as f:
                registry = json.load(f).get("photos", {})
            print(f"[crawler] loaded registry: {len(registry)} known photos")
        except Exception as exc:
            print(f"[crawler] registry load failed ({exc}); starting fresh")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[crawler] device={device}  loading EfficientNetV2-M...")
    model = load_efficientnet_v2_m(device)

    crawl_started = _now()
    seen_this_run: set[str] = set()
    n_new = 0
    n_refreshed = 0
    n_search_calls = 0
    n_errors = 0
    print(f"[crawler] crawl start {crawl_started}  prompts={len(prompts)} "
          f"pages={args.page_span} per_page={args.per_page} variant={args.variant}")
    print("-" * 92)

    def flush() -> None:
        _atomic_write_json(registry_path, {
            "updated_at": _now(),
            "variant": args.variant,
            "page_span": args.page_span,
            "per_page": args.per_page,
            "n_photos": len(registry),
            "photos": registry,
        })

    stop = False
    for prompt in prompts:
        if stop:
            break
        for page in range(1, args.page_span + 1):
            if stop:
                break
            try:
                photos = search_page(args.pexels_api_key, prompt, page, args.per_page)
            except Exception as exc:
                n_errors += 1
                print(f"  [{prompt:>14s} p{page:>2d}] search error: {exc}")
                continue
            n_search_calls += 1
            if not photos:
                print(f"  [{prompt:>14s} p{page:>2d}] (no results — end of pages)")
                continue

            page_new = 0
            for photo in photos:
                pid = str(photo.get("id") or "")
                if not pid:
                    continue
                seen_this_run.add(pid)
                img_path = os.path.join(img_dir, f"{pid}.bin")
                known = registry.get(pid)

                # Resumable skip: known photo with its image still on disk.
                if known and os.path.exists(img_path) and not args.recrawl:
                    known["last_seen"] = crawl_started
                    known["crawl_count"] = int(known.get("crawl_count", 1)) + 1
                    n_refreshed += 1
                    continue

                url = pick_image_url(photo, args.variant)
                if url is None:
                    n_errors += 1
                    continue
                try:
                    img_bytes = download_image(url)
                except Exception as exc:
                    n_errors += 1
                    print(f"  [{prompt:>14s} p{page:>2d}] download error pid={pid}: {exc}")
                    continue

                content_sha = hashlib.sha256(img_bytes).hexdigest()

                # true_label = model's clean prediction (exactly as the validator).
                decode_ok, true_label, target_index = True, "", None
                H = W = N = 0
                try:
                    clean = decode_image_b64(
                        base64.b64encode(img_bytes).decode("utf-8")
                    ).to(device)
                    with torch.no_grad():
                        true_label = normalize_prediction_label(predict_label(model, clean))
                    target_index = resolve_target_index(true_label)
                    H, W, N = int(clean.shape[1]), int(clean.shape[2]), int(clean.numel())
                except Exception as exc:
                    decode_ok = False
                    print(f"  [{prompt:>14s} p{page:>2d}] decode/predict error pid={pid}: {exc}")

                passes_filter = None
                if not args.skip_llm_filter and decode_ok and target_index is not None:
                    passes_filter = bool(label_belongs_to_prompt(true_label, prompt))

                with open(img_path, "wb") as f:
                    f.write(img_bytes)

                first_seen = known["first_seen"] if known else crawl_started
                registry[pid] = {
                    "pexels_id": pid,
                    "content_sha256": content_sha,
                    "filename": f"{pid}.bin",
                    "prompt": (known or {}).get("prompt", prompt),
                    "page": page,
                    "variant": args.variant,
                    "decode_ok": decode_ok,
                    "true_label": true_label,
                    "target_index": (int(target_index) if target_index is not None else None),
                    "label_passes_filter": passes_filter,
                    "H": H, "W": W, "N": N,
                    "source_url": url,
                    "first_seen": first_seen,
                    "last_seen": crawl_started,
                    "crawl_count": int((known or {}).get("crawl_count", 0)) + 1,
                }
                if not known:
                    n_new += 1
                    page_new += 1

                if (n_new + n_refreshed) % 25 == 0:
                    flush()
                if args.max_new and n_new >= args.max_new:
                    print(f"  [stop] reached --max-new={args.max_new}")
                    stop = True
                    break

            print(f"  [{prompt:>14s} p{page:>2d}] {len(photos):>3d} photos  "
                  f"{page_new:>3d} new  (registry={len(registry)})")
            time.sleep(args.request_delay)

    flush()

    # ---- drift report ----
    live = sum(1 for p in registry.values() if p.get("last_seen") == crawl_started)
    stale = len(registry) - live
    decoded = sum(1 for p in registry.values() if p.get("decode_ok"))
    filt_pass = sum(1 for p in registry.values() if p.get("label_passes_filter") is True)
    filt_known = sum(1 for p in registry.values() if p.get("label_passes_filter") is not None)
    print("-" * 92)
    print(f"[crawler] done — {n_search_calls} search calls, {n_errors} errors")
    print(f"  registry total : {len(registry)} photos")
    print(f"  new this crawl : {n_new}")
    print(f"  refreshed      : {n_refreshed}")
    print(f"  live / stale   : {live} seen this crawl / {stale} not seen "
          f"({'drifted out' if stale else 'full coverage'})")
    print(f"  decodable      : {decoded}/{len(registry)}")
    if filt_known:
        print(f"  filter-pass    : {filt_pass}/{filt_known} (validator would challenge these)")
    print(f"  registry file  : {registry_path}")
    print(f"  images dir     : {img_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
