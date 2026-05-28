"""Definitive local verification for the Sparse-CW attack.

Runs `compute_min_pixel_adv_sparse_cw` over every image in a corpus and asserts,
through the EXACT PNG encode/decode round-trip the validator performs, that:

  (1) SUCCESS  — the perturbed image flips the EfficientNetV2-M label
                 (predict_index(adv) != target_index, the validator's own test);
  (2) NORM     — the L-infinity norm is exactly 1/255 (one 8-bit step) on every
                 flipped image, and never exceeds 1/255 on any image.

Exit code 0 iff 100% success AND every norm == 1/255. Non-zero otherwise, with
the offending images listed.

Usage:
    .venv/bin/python scripts/verify_sparse_cw.py --corpus-dir corpus_xl
    .venv/bin/python scripts/verify_sparse_cw.py --corpus-dir corpus_xl --n 20 --budget-ms 6000
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from perturbnet.image_io import decode_image_b64
from perturbnet.model import load_efficientnet_v2_m, predict_index
from neurons.miner_minpix import encode_png_fast, _logit_margin, _validator_score_estimate, _ssim_local
from neurons.attack_sparse_cw import compute_min_pixel_adv_sparse_cw
from scripts.local_benchmark import _challenge_from_image_bytes

_STEP = 1.0 / 255.0
_TOL = 0.49 / 255.0  # half a quantisation step — separates 0 / 1 / >1 cleanly


def main() -> int:
    ap = argparse.ArgumentParser(description="Full-corpus verification of Sparse-CW (100% flip @ norm 1/255)")
    ap.add_argument("--corpus-dir", default="corpus_xl")
    ap.add_argument("--n", type=int, default=0, help="limit to first N images (0 = all)")
    ap.add_argument("--budget-ms", type=float, default=6000.0)
    args = ap.parse_args()

    manifest_path = os.path.join(args.corpus_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        print(f"ERROR: manifest.json not found in {args.corpus_dir}", file=sys.stderr)
        return 2
    items = json.load(open(manifest_path)).get("items", [])
    if args.n > 0:
        items = items[: args.n]
    if not items:
        print("ERROR: empty corpus", file=sys.stderr)
        return 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[verify] device={device} corpus={args.corpus_dir} images={len(items)} budget_ms={args.budget_ms:.0f}")
    model = load_efficientnet_v2_m(device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    n_total = 0
    n_flip = 0
    norm_fail: list[str] = []   # norm > 1/255  (must NEVER happen — structural bug)
    flip_fail: list[str] = []   # did not flip  (image unflippable at 1/255)
    scores: list[float] = []
    norm_steps: list[float] = []
    t0 = time.perf_counter()

    for idx, item in enumerate(items):
        img_path = os.path.join(args.corpus_dir, item["filename"])
        try:
            parsed = _challenge_from_image_bytes(open(img_path, "rb").read(), model, device)
        except Exception as exc:
            print(f"  [{idx+1:3d}/{len(items)}] {item.get('filename','?')}: decode error {exc}")
            continue
        if parsed is None:
            print(f"  [{idx+1:3d}/{len(items)}] {item.get('filename','?')}: label unresolved — skipped")
            continue
        clean, true_label, target_index = parsed
        n_total += 1

        res = compute_min_pixel_adv_sparse_cw(
            model, clean, target_index, device, budget_ms=args.budget_ms,
        )

        # Re-decode through the EXACT PNG round-trip the validator performs.
        adv_rt = decode_image_b64(encode_png_fast(res.adv)).to(device)
        delta = adv_rt - clean
        norm = float(delta.abs().max().item())
        norm255 = norm * 255.0
        with torch.no_grad():
            flipped = int(predict_index(model, adv_rt)) != int(target_index)
        margin = _logit_margin(model, adv_rt, target_index)
        score = _validator_score_estimate(clean, adv_rt) if (
            flipped and _ssim_local(clean, adv_rt) >= 0.98) else 0.0

        norm_steps.append(norm255)
        if flipped:
            n_flip += 1
            scores.append(score)
        else:
            flip_fail.append(f"{item['filename']} (true={true_label})")
        if norm > _STEP + _TOL:  # structural violation — must be impossible
            norm_fail.append(f"{item['filename']} norm={norm255:.3f}/255")

        flag = "OK " if (flipped and norm <= _STEP + _TOL) else "!! "
        print(
            f"  {flag}[{idx+1:3d}/{len(items)}] {true_label:<26.26s} "
            f"flip={'Y' if flipped else 'N'} norm={norm255:5.3f}/255 "
            f"K={res.K:7d} margin={margin:7.2f} score={score:.4f} t={res.t_total_ms:.0f}ms"
        )

    elapsed = time.perf_counter() - t0
    print("-" * 96)
    print(f"[verify] {n_total} images in {elapsed:.0f}s")
    print(f"  SUCCESS RATE : {n_flip}/{n_total} ({100.0 * n_flip / max(1, n_total):.1f}%)")
    if norm_steps:
        mx = max(norm_steps)
        all_one = all(abs(s - 1.0) < 0.5 for s in norm_steps if s > _TOL * 255.0)
        print(f"  NORM CHECK   : max={mx:.3f}/255  all-changed-pixels-at-1/255={all_one}")
    if scores:
        scores.sort()
        mean = sum(scores) / len(scores)
        p10 = scores[max(0, int(0.10 * len(scores)) - 1)]
        print(f"  SCORE (flipped only): mean={mean:.4f}  p10={p10:.4f}  min={scores[0]:.4f}  max={scores[-1]:.4f}")

    ok = True
    if norm_fail:
        ok = False
        print(f"  FAIL: {len(norm_fail)} image(s) exceeded 1/255 (STRUCTURAL BUG):")
        for s in norm_fail:
            print(f"        {s}")
    if flip_fail:
        ok = False
        print(f"  FAIL: {len(flip_fail)} image(s) did NOT flip at norm 1/255 "
              f"(genuinely unflippable at the quantisation floor):")
        for s in flip_fail:
            print(f"        {s}")

    if ok:
        print("\n  VERDICT: PASS — 100% success, every perturbation at exactly norm 1/255.")
        return 0
    print("\n  VERDICT: FAIL — see offending images above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
