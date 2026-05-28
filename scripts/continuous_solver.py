#!/usr/bin/env python3
"""
Continuous auto-solver for the sn26 perturb miner.

Watches logs/eval_dump/ for new validator challenges and offline-solves the ones
your live miner handled poorly (failures, low-score, high-K). Writes successes
into a single cumulative cache shard that the live miner hot-merges every 5 min
(AttackCache.reload_prebuilt). Compounds over time: every weak round becomes a
future cache hit at much higher quality.

Pipeline:
    eval_dump/eval_*.json --> filter (worth solving?) --> offline ensemble
                                                              |
                                                              v
              attack_cache_prebuilt_continuous.pkl  -->  live miner cache

What it solves (default thresholds):
    * flipped=False  (the attack failed entirely)
    * est_score < 0.94  (you scored, but well below the K-optimal floor)
    * K > 50000  (you flipped, but with a much bigger K than uid=1 typically has)

Idempotence:
    A meta file (continuous_solver_meta.json) records every task_id this script
    has attempted, with outcome + K + timestamp. Already-solved cases are
    skipped. Failed flips are not retried for `--retry-fail-after-hours` hours
    (default 168h = 1 week) — gives the model a chance, but doesn't loop on a
    truly model-robust image forever.

Usage:
    .venv/bin/python scripts/continuous_solver.py                 # default loop
    .venv/bin/python scripts/continuous_solver.py --dry-run       # report only
    .venv/bin/python scripts/continuous_solver.py --once          # one pass + exit
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import glob
import json
import os
import pickle
import sys
import time

import torch


# Try to bind glibc's malloc_trim once at import time. On Linux it releases
# freed glibc heap pages back to the OS — PyTorch's CPU allocator caches freed
# tensors, but the underlying glibc arena often retains pages even after gc.
# Without this trim, resident memory creeps up across solves and PM2's
# max_memory_restart eventually kills the process mid-batch. Returns None
# on non-glibc platforms; the per-solve cleanup falls back to gc.collect() only.
try:
    _LIBC = ctypes.CDLL("libc.so.6")
    _MALLOC_TRIM = _LIBC.malloc_trim
    _MALLOC_TRIM.argtypes = [ctypes.c_size_t]
    _MALLOC_TRIM.restype = ctypes.c_int
except Exception:
    _MALLOC_TRIM = None


def _release_memory() -> None:
    """Best-effort memory release between solves. Cheap (~ms)."""
    gc.collect()
    if _MALLOC_TRIM is not None:
        try:
            _MALLOC_TRIM(0)
        except Exception:
            pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from perturbnet.image_io import decode_image_b64
from perturbnet.model import (
    DEFAULT_MODEL_NAME,
    MODEL_NAME_L,
    MODEL_NAME_M,
    load_by_name,
    load_efficientnet_v2_l,
    load_efficientnet_v2_m,
)
from neurons.miner_minpix import (
    AttackCache,
    _ssim_local,
    _dense_step1_flip,
    encode_png_fast,
    predict_index,
    resolve_target_index,
)
from neurons.attack_offline import compute_min_pixel_adv_offline

_STEP = 1.0 / 255.0


def is_worth_solving(case: dict, score_threshold: float, K_threshold: int) -> tuple[bool, str]:
    """Return (yes, reason) — should this eval case be sent to the offline solver?"""
    if case["flipped"] is False:
        return True, "failure"
    if case["est_score"] is not None and case["est_score"] < score_threshold:
        return True, f"low_score<{score_threshold}"
    if case["K"] is not None and case["K"] > K_threshold:
        return True, f"high_K>{K_threshold}"
    return False, ""


def _peek_image_numel(b64: str) -> int | None:
    """Return W*H*3 (RGB numel) by reading only the PNG/JPEG header — no full
    decode. PIL.Image.open is lazy by default: it parses dimensions and returns
    without loading pixel data. Returns None if the header can't be parsed."""
    try:
        import base64 as _b64
        import io as _io
        from PIL import Image as _Image
        data = _b64.b64decode(b64, validate=False)
        with _Image.open(_io.BytesIO(data)) as img:
            w, h = img.size
        return int(w) * int(h) * 3
    except Exception:
        return None


def load_meta(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    try:
        return json.load(open(path))
    except Exception:
        return {}


def save_meta(path: str, meta: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def load_shard(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return {}


def load_all_sibling_shards(out_shard_path: str) -> set:
    """Union of cache_keys across every attack_cache_prebuilt*.pkl in the same
    directory. Used to avoid re-solving cases another shard (e.g. fixlist) has
    already cached. Recomputed each pass so newly-arriving shards are picked up."""
    keys: set = set()
    sib_glob = os.path.join(os.path.dirname(out_shard_path) or ".", "attack_cache_prebuilt*.pkl")
    for p in glob.glob(sib_glob):
        try:
            with open(p, "rb") as f:
                d = pickle.load(f)
            if isinstance(d, dict):
                keys.update(d.keys())
        except Exception:
            continue
    return keys


def save_shard(path: str, shard: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(shard, f)
    os.replace(tmp, path)


def scan_candidates(dump_dir: str, meta: dict, all_cached_keys: set,
                    score_threshold: float, K_threshold: int,
                    retry_fail_after_hours: float,
                    max_image_numel: int) -> tuple[list[dict], int]:
    """Return (candidates, oversize_marked_count). Cases that pass the filter
    and aren't recently-attempted. Mutates `meta` for newly-discovered oversize
    images (status="oversize") so they are O(1)-skipped on subsequent passes."""
    candidates = []
    oversize_marked = 0
    now = time.time()
    retry_cutoff = retry_fail_after_hours * 3600.0
    for f in glob.glob(os.path.join(dump_dir, "eval_*.json")):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        ch, rsp = r["challenge"], r["response"]
        task_id = ch["task_id"]
        if not task_id:
            continue
        # Validator's model_name (M vs L) determines both the attack target
        # and the cache key namespace. Each (image, label) pair gets a
        # separate cache_key per model variant — the same eval_dump file may
        # represent EITHER M or L depending on the validator side.
        model_name = ch.get("model_name") or DEFAULT_MODEL_NAME
        cache_key = AttackCache._key(ch["clean_image_b64"], ch["true_label"], model_name)
        # already cached in ANY sibling prebuilt shard → no further work needed
        if cache_key in all_cached_keys:
            continue
        m = meta.get(task_id)
        if m is not None:
            # "oversize" and "model_jitter" are both permanent: oversize is a
            # function of image dims (won't change), and model_jitter means our
            # AMP'd model disagrees with the validator's fp32 model on the
            # clean prediction — re-solving will keep producing K=0 (which is
            # validator-poison). Skip with no cooldown.
            if m.get("status") in ("ok", "oversize", "model_jitter"):
                continue
            # cooldown for prior failures
            if m.get("status") in ("no_flip", "norm", "ssim", "roundtrip", "no_target", "error"):
                if (now - float(m.get("attempted_at", 0))) < retry_cutoff:
                    continue
        case = {
            "file": f, "task_id": task_id,
            "true_label": ch["true_label"], "clean_b64": ch["clean_image_b64"],
            "epsilon": ch["epsilon"], "flipped": rsp.get("flipped"),
            "est_score": rsp.get("est_score"), "K": rsp.get("K"),
            "cache_key": cache_key, "model_name": model_name,
        }
        ok, reason = is_worth_solving(case, score_threshold, K_threshold)
        if not ok:
            continue
        # Pre-filter giant images: the offline ensemble allocates O(N) tensors
        # per algorithm + autograd state; on a ~4 MP image (numel ≳ 12M) it has
        # blown past PM2's max_memory_restart (4 GB) and crashed mid-batch.
        # Worse, the crash happens BEFORE end-of-batch save, so the preceding
        # successful solves were thrown away — until this fix moved saves
        # inside the per-item loop. We still pre-filter so the loop doesn't
        # waste a 60s budget hitting the OOM wall. 99% of real Pexels-medium
        # challenges are < 700K numel; 3M is a generous safety margin.
        numel = _peek_image_numel(ch["clean_image_b64"])
        if numel is not None and numel > max_image_numel:
            meta[task_id] = {
                "status": "oversize", "K": 0, "attempted_at": now,
                "elapsed_s": 0.0, "true_label": ch["true_label"],
                "prev_flipped": rsp.get("flipped"),
                "prev_score": rsp.get("est_score"), "prev_K": rsp.get("K"),
                "numel": int(numel),
            }
            oversize_marked += 1
            continue
        case["reason"] = reason
        candidates.append(case)
    # Prioritize: (1) outright failures first, (2) low-score successes next,
    # (3) high-K successes last. Within each tier, the most-improvable entries
    # go first. Adding K to the sort catches bloated cache entries — an entry
    # with score=0.93 but K=300k has *more* score headroom from K-minimization
    # than one with score=0.92 + K=80k, so it should be solved first.
    def sort_key(c):
        if c["flipped"] is False:
            return (0, 0.0, 0)
        score = c["est_score"] if c["est_score"] is not None else 1.0
        K = c["K"] if c["K"] is not None else 0
        # Bucket into 0.01-score bands so K acts as the within-band tiebreaker.
        # Lower score band first; within a band, larger K first (more headroom).
        return (1, round(score, 2), -K)
    candidates.sort(key=sort_key)
    return candidates, oversize_marked


def solve_one(model, device, clean_b64: str, true_label: str, budget_ms: float) -> tuple:
    """Returns (adv_b64, K, status). status in {ok, no_flip, norm, ssim, roundtrip,
    no_target, model_jitter, error}.

    `model` must be the same EfficientNet variant the validator will score with
    (M vs L). The caller is responsible for dispatching by `challenge.model_name`
    — otherwise the offline-attacked perturbation may not transfer.

    model_jitter: solver's EfficientNet thinks the clean image already predicts
    !=target (so K=0 satisfies its flip check), but the validator only sends
    challenges where ITS EfficientNet predicts ==target on clean — so a K=0
    "flip" is guaranteed to score 0 on the validator. Caused by AMP/fp16 vs
    fp32 logit drift on borderline images. Reject so the cache isn't poisoned.
    Observed 2026-05-27: 7 K=0 entries reached the continuous shard, 3 reached
    the live cache before this guard."""
    try:
        target_index = resolve_target_index(true_label)
        if target_index is None:
            with torch.no_grad():
                clean_chk = decode_image_b64(clean_b64).to(device)
                target_index = int(predict_index(model, clean_chk))
        clean = decode_image_b64(clean_b64).to(device)
        res = compute_min_pixel_adv_offline(
            model=model, clean=clean, target_index=int(target_index),
            device=device, margin_threshold=0.2, budget_ms=budget_ms,
        )
        if not res.flipped:
            return None, 0, "no_flip"
        adv, K = res.adv, int(res.K)
        if K <= 0:
            return None, 0, "model_jitter"
        norm = float((adv - clean).abs().max().item())
        if norm > 1.5 * _STEP:
            ds_adv, ds_flipped, ds_K = _dense_step1_flip(model, clean, int(target_index), device)
            if not ds_flipped:
                return None, 0, "norm"
            adv, K = ds_adv, int(ds_K)
            if K <= 0:
                return None, 0, "model_jitter"
        if _ssim_local(clean, adv) < 0.98:
            return None, 0, "ssim"
        adv_b64 = encode_png_fast(adv)
        adv_rt = decode_image_b64(adv_b64).to(device)
        if int(predict_index(model, adv_rt)) == int(target_index):
            return None, 0, "roundtrip"
        return adv_b64, K, "ok"
    except Exception as exc:
        return None, 0, f"error:{type(exc).__name__}"


def run_one_pass(args, models: dict, device, shard: dict, meta: dict) -> dict:
    all_cached = load_all_sibling_shards(args.out_shard)
    cands, oversize_marked = scan_candidates(
        args.dump_dir, meta, all_cached,
        args.score_threshold, args.K_threshold,
        args.retry_fail_after_hours,
        args.max_image_numel,
    )
    if oversize_marked > 0:
        # New oversize verdicts are in meta; flush so a crash doesn't lose them.
        save_meta(args.meta_file, meta)
        print(f"[{time.strftime('%H:%M:%S')}] marked {oversize_marked} new image(s) as oversize "
              f"(numel > {args.max_image_numel:,})")
    if not cands:
        print(f"[{time.strftime('%H:%M:%S')}] no candidates")
        return shard
    batch = cands[: args.max_per_cycle]
    print(f"[{time.strftime('%H:%M:%S')}] {len(cands)} candidates, processing {len(batch)} this cycle "
          f"(failures={sum(1 for c in batch if c['flipped'] is False)})")
    for i, c in enumerate(batch, 1):
        # `flipped` can be None (e.g., abuse_reject_oversize path_taken: no
        # attack ran). Original `is False` check missed None and crashed on the
        # est_score format (also None). Use truthiness + explicit None handling.
        if not c["flipped"]:
            prev = "FAIL"
        elif c.get("est_score") is None:
            prev = "?"
        else:
            prev = f"{c['est_score']:.4f}"
        # Pick the model variant the validator will score with for THIS case.
        # If the requested variant isn't loaded (e.g. MINER_LOAD_L=0 on a tight
        # host), fall back to the default — the result still goes in the
        # corresponding cache namespace and may transfer poorly, but is
        # better than skipping the case.
        case_model_name = c.get("model_name", DEFAULT_MODEL_NAME)
        model = models.get(case_model_name) or models[DEFAULT_MODEL_NAME]
        actual_model_name = getattr(model, "_model_name", DEFAULT_MODEL_NAME)
        if actual_model_name != case_model_name:
            print(f"\n    [warn] requested {case_model_name!r} not loaded; using {actual_model_name}")
        model_tag = "L" if actual_model_name == MODEL_NAME_L else "M"
        print(f"  [{i:>2}/{len(batch)}] task={c['task_id'][:24]} m={model_tag} label={c['true_label']:<22} "
              f"prev={prev:>6} K={c['K']} reason={c['reason']} ... ", end="", flush=True)
        if args.dry_run:
            print("DRY-RUN skip"); continue
        t0 = time.time()
        adv_b64, K, status = solve_one(model, device, c["clean_b64"], c["true_label"], args.budget_ms)
        elapsed = time.time() - t0
        meta[c["task_id"]] = {
            "status": status, "K": K, "attempted_at": time.time(),
            "elapsed_s": round(elapsed, 1), "true_label": c["true_label"],
            "prev_flipped": c["flipped"], "prev_score": c["est_score"], "prev_K": c["K"],
            "model_name": actual_model_name,
        }
        shard_changed = False
        if status == "ok":
            existing = shard.get(c["cache_key"])
            # Skip writing if offline didn't beat the live attack's K. Without
            # this guard, ~20% of "ok" solves regressed K (median +10%, worst
            # +243% on the snail test set 2026-05-27). The live cache's
            # smaller-K-wins merge logic neutralizes the regression while the
            # cache has room, but past cap (8000 entries) the worse shard entry
            # would be the only copy — a future hit would serve worse K than
            # the original live attack did. prev_K is the live K from
            # eval_dump; None means the live attack failed (any flip is an
            # improvement).
            prev_K = c.get("K")
            beats_live = (prev_K is None) or (K < int(prev_K))
            beats_shard = (existing is None) or (K < int(existing[2]))
            if beats_live and beats_shard:
                shard[c["cache_key"]] = (adv_b64, c["true_label"], K, 0)
                shard_changed = True
                tag = "NEW" if existing is None else f"IMPROVE {existing[2]}->{K}"
            elif not beats_live:
                tag = f"keep (live K={prev_K} ≤ offline K={K})"
            else:
                tag = f"keep (existing K={existing[2]} ≤ {K})"
            print(f"OK K={K} in {elapsed:.1f}s  [{tag}]")
        else:
            print(f"{status} after {elapsed:.1f}s")
        # Per-item persist: previously these saves were after the full batch of
        # 10 (~10 min), so an OOM-kill on item N>1 (e.g. the oversize image at
        # position 5) discarded items 1..N-1. Now every item's result is durable
        # before we start the next one. Cost: ~1-2 s I/O per solve vs ~60 s of
        # solve compute, negligible. Atomic .tmp + rename keeps each file
        # consistent on crash. Shard write is skipped when unchanged to save I/O
        # (100 MB file, ~1 s) for no_flip/norm/ssim/roundtrip/error/keep paths.
        # Order: shard first, then meta. If we crash between, meta still says
        # the case is unsolved so we retry next pass — wasted compute but no
        # lost data. Reversed order would have meta=ok with no shard entry,
        # making the scan filter permanently skip an un-cached image.
        if shard_changed:
            save_shard(args.out_shard, shard)
        save_meta(args.meta_file, meta)
        # Release tensors + trim glibc heap so RSS stays steady across solves.
        # Without this, resident memory creeps up ~50-200 MB per solve from
        # cached PyTorch CPU allocations and hits PM2's max_memory_restart cap.
        _release_memory()
    print(f"  shard now has {len(shard)} entries  /  meta tracks {len(meta)} task_ids")
    return shard


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump-dir", default="/root/workspaces/pug-workspace/sn26/logs/eval_dump")
    ap.add_argument("--out-shard", default="/root/workspaces/pug-workspace/sn26/logs/attack_cache_prebuilt_continuous.pkl")
    ap.add_argument("--meta-file", default="/root/workspaces/pug-workspace/sn26/logs/continuous_solver_meta.json")
    ap.add_argument("--budget-ms", type=float, default=60_000.0, help="per-image attack budget")
    ap.add_argument("--score-threshold", type=float, default=0.94)
    ap.add_argument("--K-threshold", type=int, default=50_000)
    ap.add_argument("--check-interval-sec", type=float, default=120.0, help="loop sleep between scans")
    ap.add_argument("--max-per-cycle", type=int, default=10,
                    help="cap solves per cycle. CPU footprint is bounded by --threads (1 by default), "
                         "not by this — bigger value just removes the artificial sleep gap and increases "
                         "throughput. 2026-05-26: 5 -> 10 to chew through the ~6000-image backlog faster.")
    ap.add_argument("--retry-fail-after-hours", type=float, default=168.0,
                    help="don't retry a no_flip case until this much time has passed")
    ap.add_argument("--max-image-numel", type=int, default=3_000_000,
                    help="skip eval cases whose clean image has more than this many "
                         "RGB elements (W*H*3). Default 3,000,000 ~= 1 MP. 99%% of "
                         "real Pexels-medium challenges are < 700k numel; this gate "
                         "rejects 24+ MP abuse probes that would OOM the 4 GB PM2 cap. "
                         "Marked oversize entries are recorded in meta and skipped O(1) "
                         "on subsequent passes.")
    ap.add_argument("--once", action="store_true", help="single pass then exit")
    ap.add_argument("--dry-run", action="store_true", help="report candidates without solving")
    ap.add_argument("--load-l", default=os.getenv("CONTINUOUS_SOLVER_LOAD_L", "1"),
                    help="'1' (default) to also load EfficientNetV2-L for the validator "
                         "migration; '0' to keep only M (saves ~480 MB RAM but L challenges "
                         "fall back to M and likely won't transfer).")
    args = ap.parse_args()

    device = torch.device("cpu")
    load_l = str(args.load_l).strip().lower() not in {"0", "false", "no"}
    print(f"loading EfficientNetV2-M on CPU…  (threads={torch.get_num_threads()})")
    models: dict = {MODEL_NAME_M: load_efficientnet_v2_m(device)}
    if load_l:
        print("loading EfficientNetV2-L on CPU…  (one-time download if missing, ~454 MB)")
        models[MODEL_NAME_L] = load_efficientnet_v2_l(device)
    else:
        print("EfficientNetV2-L disabled via --load-l 0 (L challenges will fall back to M)")
    shard = load_shard(args.out_shard)
    meta = load_meta(args.meta_file)
    print(f"shard has {len(shard)} entries, meta tracks {len(meta)} task_ids")
    print(f"models loaded: {sorted(models.keys())}")
    print(f"thresholds: score<{args.score_threshold}, K>{args.K_threshold}, "
          f"budget={args.budget_ms/1000:.0f}s/image, max_numel={args.max_image_numel:,}")
    print(f"loop: every {args.check_interval_sec:.0f}s, up to {args.max_per_cycle} solves/cycle\n")

    if args.once:
        run_one_pass(args, models, device, shard, meta)
        return 0

    try:
        while True:
            run_one_pass(args, models, device, shard, meta)
            time.sleep(args.check_interval_sec)
    except KeyboardInterrupt:
        print("\nstopped by user")
        return 0


if __name__ == "__main__":
    sys.exit(main())
