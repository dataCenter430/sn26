"""
Parallel offline solver farm for the Perturb sn26 "Total Coverage" cache.

Consumes the registry produced by scripts/coverage_crawler.py and solves every
image to a minimum-K adversarial perturbation, writing prebuilt cache shards
that the live miner hot-merges (AttackCache.reload_prebuilt, every 5 min).

Why a farm, not build_attack_cache.py
-------------------------------------
build_attack_cache.py crawls + solves in one single-process loop. This farm:
  * decouples crawl (coverage_crawler.py) from solve — solve can re-run any
    time the registry grows, without re-crawling;
  * runs N PARALLEL workers across CPU cores — the only real throughput lever
    on a CPU host (ONNX/quantised models are autograd-free and cannot drive
    the gradient-based min-K attacks);
  * tiers the solve: a fast `quick` pass gives every image decent coverage in
    ~hours; a `deep` pass then minimises K with the offline attack ensemble.

Score note: under SPEED_WEIGHT=0 the score is pure minimum-K, so the cache
keeps the SMALLER-K adv on every collision (matches AttackCache merge logic).

Tiers
-----
  quick : compute_min_pixel_adv_refine, ~8s budget  -> fast full coverage
  deep  : compute_min_pixel_adv_offline (ensemble),  -> minimum K
          long budget; upgrades entries the quick pass left behind.

Each worker owns one shard file (images are partitioned disjointly), so there
is no inter-process locking. Shards are written atomically — the live miner
never sees a half-written file.

Usage
-----
    # 1. Fast coverage pass (run first):
    .venv/bin/python scripts/coverage_solver.py --tier quick

    # 2. Deep K-minimisation pass (run after, or continuously):
    .venv/bin/python scripts/coverage_solver.py --tier deep --deep-budget-ms 120000

Both are resumable and re-runnable. Output shards land in --out-dir (default
logs/, the live miner's cache directory):
    logs/attack_cache_prebuilt_w<id>.pkl   miner-format cache shard
    logs/solve_meta_w<id>.json             solver bookkeeping (tier/K per key)
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import pickle
import subprocess
import sys
import time

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from perturbnet.image_io import decode_image_b64
from perturbnet.model import load_efficientnet_v2_m, predict_index
from neurons.miner_minpix import (
    AttackCache,
    compute_min_pixel_adv_refine,
    _dense_step1_flip,
    _ssim_local,
    encode_png_fast,
)
from neurons.attack_offline import compute_min_pixel_adv_offline

_STEP = 1.0 / 255.0
_TIER_RANK = {"quick": 1, "deep": 2}


def _atomic_write_pickle(path: str, obj) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def _atomic_write_json(path: str, obj) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def _solve_image(model, device, clean, target_index, *, tier, margin,
                  quick_budget_ms, deep_budget_ms):
    """Run the tier's attack. Returns (adv, K, flipped) — adv guaranteed on the
    1/255 grid (dense fallback if the attack escalated), or flipped=False."""
    if tier == "quick":
        res = compute_min_pixel_adv_refine(
            model=model, clean=clean, target_index=target_index, device=device,
            objective="margin", margin_threshold=margin, minimize_margin=margin,
            budget_ms=quick_budget_ms,
        )
    else:
        res = compute_min_pixel_adv_offline(
            model=model, clean=clean, target_index=target_index, device=device,
            margin_threshold=margin, budget_ms=deep_budget_ms,
        )
    if not res.flipped:
        return None, 0, False

    adv, K = res.adv, int(res.K)
    # The live miner rejects cached entries with norm > 1/255 (step>1 would
    # tank linf_score / fail SSIM). If the attack escalated, fall back to a
    # dense ±1/255 flip; if even that fails, give up on this image.
    norm = float((adv - clean).abs().max().item())
    if norm > 1.5 * _STEP:
        ds_adv, ds_flipped, ds_K = _dense_step1_flip(model, clean, target_index, device)
        if not ds_flipped:
            return None, 0, False
        adv, K = ds_adv, int(ds_K)
    if _ssim_local(clean, adv) < 0.98:
        return None, 0, False
    return adv, K, True


def run_worker(args) -> int:
    wid, nworkers = args.worker_id, args.workers
    if args.threads_per_worker > 0:
        torch.set_num_threads(args.threads_per_worker)
    tier_rank = _TIER_RANK[args.tier]

    reg_path = os.path.join(args.coverage_dir, "registry.json")
    if not os.path.exists(reg_path):
        print(f"[w{wid}] ERROR: registry not found at {reg_path}", file=sys.stderr)
        return 1
    with open(reg_path) as f:
        photos = json.load(f).get("photos", {})

    # Solvable, deterministic order, then this worker's disjoint stride.
    solvable = [
        p for p in photos.values()
        if p.get("decode_ok") and p.get("target_index") is not None
        and not (args.only_filter_pass and p.get("label_passes_filter") is False)
    ]
    solvable.sort(key=lambda p: p["pexels_id"])
    mine = solvable[wid::nworkers]
    if args.limit:
        mine = mine[: args.limit]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_efficientnet_v2_m(device)

    shard_path = os.path.join(args.out_dir, f"attack_cache_prebuilt_w{wid}.pkl")
    meta_path = os.path.join(args.out_dir, f"solve_meta_w{wid}.json")
    shard: dict[str, tuple] = {}
    meta: dict[str, dict] = {}
    if os.path.exists(shard_path):
        try:
            with open(shard_path, "rb") as f:
                shard = pickle.load(f)
        except Exception as exc:
            print(f"[w{wid}] shard load failed ({exc}); fresh")
    if os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                meta = json.load(f)
        except Exception:
            meta = {}

    def flush() -> None:
        _atomic_write_pickle(shard_path, shard)
        _atomic_write_json(meta_path, meta)

    n_solved = n_skip = n_fail = n_err = 0
    t0 = time.time()
    img_dir = os.path.join(args.coverage_dir, "images")

    # Two passes so coverage rises before depth: pass 0 = images with no entry
    # at all, pass 1 = tier upgrades. (Key is per-image; recompute once.)
    def cache_key(entry) -> tuple[str, str] | None:
        path = os.path.join(img_dir, entry["filename"])
        try:
            with open(path, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode("utf-8")
        except Exception:
            return None
        return img_b64, AttackCache._key(img_b64, entry["true_label"])

    keyed = []
    for entry in mine:
        ck = cache_key(entry)
        if ck is not None:
            keyed.append((entry, ck[0], ck[1]))
    keyed.sort(key=lambda t: 0 if t[2] not in meta else 1)  # unsolved first

    total = len(keyed)
    print(f"[w{wid}] tier={args.tier} images={total} "
          f"(threads={torch.get_num_threads()})", flush=True)

    for i, (entry, image_b64, key) in enumerate(keyed):
        prev = meta.get(key)
        if prev is not None and prev.get("tier_rank", 0) >= tier_rank:
            n_skip += 1
            continue
        try:
            clean = decode_image_b64(image_b64).to(device)
            adv, K, flipped = _solve_image(
                model, device, clean, int(entry["target_index"]),
                tier=args.tier, margin=args.margin,
                quick_budget_ms=args.quick_budget_ms,
                deep_budget_ms=args.deep_budget_ms,
            )
        except Exception as exc:
            n_err += 1
            print(f"[w{wid}] solve error {entry['filename']}: {exc}", flush=True)
            continue
        if not flipped:
            n_fail += 1
            continue

        adv_b64 = encode_png_fast(adv)
        # Round-trip verify — a poisoned cache entry scores 0; reject it.
        try:
            adv_rt = decode_image_b64(adv_b64).to(device)
            if int(predict_index(model, adv_rt)) == int(entry["target_index"]):
                n_fail += 1
                continue
        except Exception:
            n_err += 1
            continue

        existing = shard.get(key)
        if existing is None or K < int(existing[2]):
            shard[key] = (adv_b64, entry["true_label"], K, 0)
        meta[key] = {"tier": args.tier, "tier_rank": tier_rank, "K": K,
                     "filename": entry["filename"], "solved_at": time.time()}
        n_solved += 1
        if n_solved % args.flush_every == 0:
            flush()
            rate = n_solved / max(1e-6, time.time() - t0)
            eta = (total - i - 1) / max(1e-6, rate) / 60.0
            print(f"[w{wid}] {i+1}/{total} solved={n_solved} skip={n_skip} "
                  f"fail={n_fail} rate={rate:.2f}/s eta={eta:.0f}min", flush=True)

    flush()
    print(f"[w{wid}] DONE tier={args.tier} solved={n_solved} skip={n_skip} "
          f"fail={n_fail} err={n_err} shard={len(shard)} in "
          f"{(time.time()-t0)/60:.1f}min", flush=True)
    return 0


def run_coordinator(args) -> int:
    reg_path = os.path.join(args.coverage_dir, "registry.json")
    if not os.path.exists(reg_path):
        print(f"ERROR: registry not found at {reg_path} — run coverage_crawler.py first",
              file=sys.stderr)
        return 1
    os.makedirs(args.out_dir, exist_ok=True)

    nworkers = args.workers
    threads = args.threads_per_worker or max(1, (os.cpu_count() or 4) // nworkers)
    print(f"[farm] tier={args.tier} workers={nworkers} threads/worker={threads}")
    print(f"[farm] coverage={args.coverage_dir} out={args.out_dir}")

    procs = []
    for wid in range(nworkers):
        cmd = [
            sys.executable, os.path.abspath(__file__),
            "--worker-id", str(wid), "--workers", str(nworkers),
            "--tier", args.tier, "--coverage-dir", args.coverage_dir,
            "--out-dir", args.out_dir, "--threads-per-worker", str(threads),
            "--quick-budget-ms", str(args.quick_budget_ms),
            "--deep-budget-ms", str(args.deep_budget_ms),
            "--margin", str(args.margin), "--flush-every", str(args.flush_every),
            "--limit", str(args.limit),
        ]
        if args.only_filter_pass:
            cmd.append("--only-filter-pass")
        log = open(os.path.join(args.out_dir, f"solver_w{wid}.log"), "w")
        procs.append((wid, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log))
    print(f"[farm] {nworkers} workers launched; per-worker logs in {args.out_dir}/solver_w*.log")

    t0 = time.time()
    try:
        while any(p.poll() is None for _, p, _ in procs):
            time.sleep(30)
            total = 0
            for wid in range(nworkers):
                mp = os.path.join(args.out_dir, f"solve_meta_w{wid}.json")
                if os.path.exists(mp):
                    try:
                        with open(mp) as f:
                            total += len(json.load(f))
                    except Exception:
                        pass
            mins = (time.time() - t0) / 60.0
            alive = sum(1 for _, p, _ in procs if p.poll() is None)
            print(f"[farm] {mins:.1f}min  solved={total}  workers_alive={alive}", flush=True)
    except KeyboardInterrupt:
        print("[farm] interrupted — terminating workers")
        for _, p, _ in procs:
            p.terminate()

    rc = 0
    for wid, p, log in procs:
        p.wait()
        log.close()
        if p.returncode != 0:
            rc = 1
            print(f"[farm] worker {wid} exited with code {p.returncode}")

    shard_total = 0
    for wid in range(nworkers):
        sp = os.path.join(args.out_dir, f"attack_cache_prebuilt_w{wid}.pkl")
        if os.path.exists(sp):
            try:
                with open(sp, "rb") as f:
                    shard_total += len(pickle.load(f))
            except Exception:
                pass
    print("=" * 72)
    print(f"[farm] done in {(time.time()-t0)/60:.1f}min — {shard_total} entries "
          f"across {nworkers} prebuilt shards in {args.out_dir}/")
    print(f"[farm] the live miner hot-merges these via AttackCache.reload_prebuilt()")
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coverage-dir", default="coverage",
                    help="Dir with registry.json + images/ (from coverage_crawler.py)")
    ap.add_argument("--out-dir", default="logs",
                    help="Where to write prebuilt shards — the live miner's cache dir")
    ap.add_argument("--tier", choices=["quick", "deep"], default="quick",
                    help="quick = fast refine pass (run first); deep = offline ensemble")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2),
                    help="Parallel solver processes (default: cpu_count/2)")
    ap.add_argument("--threads-per-worker", type=int, default=0,
                    help="torch threads per worker (0 = auto: cpu_count/workers)")
    ap.add_argument("--quick-budget-ms", type=float, default=8000.0)
    ap.add_argument("--deep-budget-ms", type=float, default=60000.0,
                    help="Per-image budget for the deep offline attack (raise for lower K)")
    ap.add_argument("--margin", type=float, default=0.2, help="Attack margin_threshold")
    ap.add_argument("--only-filter-pass", action="store_true",
                    help="Skip images whose label fails the prompt filter (saves compute, "
                         "but risks a miss if the filter is wrong)")
    ap.add_argument("--flush-every", type=int, default=10,
                    help="Persist shard + meta every N solved images")
    ap.add_argument("--limit", type=int, default=0, help="Cap images per worker (testing)")
    ap.add_argument("--worker-id", type=int, default=-1,
                    help=argparse.SUPPRESS)  # internal: set by the coordinator
    args = ap.parse_args()

    if args.worker_id >= 0:
        return run_worker(args)
    return run_coordinator(args)


if __name__ == "__main__":
    sys.exit(main())
