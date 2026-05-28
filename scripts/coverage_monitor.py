"""
Coverage monitor + miss-feedback loop for the Perturb sn26 "Total Coverage" cache.

Closes the loop of the cache architecture (crawler -> solver -> live miner):

  * REPORT   — reads the crawler registry, the solver's solve_meta shards, and
               the live miner log; reports crawl coverage, solve depth (quick
               vs deep), the deep-K distribution, and the miner's cache hit
               rate. One-shot, or --watch on an interval.
  * INGEST   — folds the live miner's cache-miss dumps (MINER_MISS_DUMP_DIR)
               back into the crawler registry, so coverage_solver.py re-solves
               exactly the images the validator actually sent. This is what
               drives the hit rate to ~100% despite Pexels drift, and sidesteps
               any crawler/validator byte-mismatch (the dumped image is the
               validator's EXACT bytes).

Usage
-----
    # health report:
    .venv/bin/python scripts/coverage_monitor.py --miner-log /path/to/miner.log

    # fold captured misses back into the registry (then re-run coverage_solver):
    .venv/bin/python scripts/coverage_monitor.py --ingest-misses --miss-dir logs/misses

    # live dashboard (writes coverage/monitor_status.json every interval):
    .venv/bin/python scripts/coverage_monitor.py --watch --miner-log /path/to/miner.log
"""

from __future__ import annotations

import argparse
import base64
import glob
import json
import os
import re
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from perturbnet.image_io import decode_image_b64
from perturbnet.model import resolve_target_index

_STATS_RE = re.compile(r"hits=(\d+)\s+misses=(\d+)\s+hit_rate=([\d.]+)%")


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[min(len(s) - 1, max(0, int(round(p / 100.0 * (len(s) - 1)))))]


def _read_tail(path: str, max_bytes: int) -> str:
    """Read the last max_bytes of a (possibly large) log file."""
    size = os.path.getsize(path)
    with open(path, "r", errors="replace") as f:
        if size > max_bytes:
            f.seek(size - max_bytes)
            f.readline()  # drop the partial first line
        return f.read()


def parse_miner_log(path: str, max_bytes: int = 8_000_000) -> dict | None:
    """Extract cache stats from the live miner log. Returns None if unreadable."""
    if not path or not os.path.exists(path):
        return None
    try:
        text = _read_tail(path, max_bytes)
    except Exception as exc:
        print(f"[monitor] miner-log read failed: {exc}", file=sys.stderr)
        return None
    hits = misses = 0
    hit_rate = 0.0
    last_match = None
    for m in _STATS_RE.finditer(text):
        last_match = m
    if last_match:
        hits, misses = int(last_match.group(1)), int(last_match.group(2))
        hit_rate = float(last_match.group(3))
    return {
        "hits": hits,
        "misses": misses,
        "hit_rate_pct": hit_rate,
        "cache_hit_lines": text.count("CACHE_HIT"),
        "evict_step_gt1": text.count("CACHE_EVICT_STEP_GT1"),
        "cache_stale": text.count("CACHE_STALE"),
    }


def load_solve_meta(shard_dir: str) -> dict:
    """Merge every solver worker's solve_meta_w*.json into one key->meta dict."""
    merged: dict[str, dict] = {}
    for mp in sorted(glob.glob(os.path.join(shard_dir, "solve_meta_w*.json"))):
        try:
            with open(mp) as f:
                merged.update(json.load(f))
        except Exception:
            pass
    return merged


def coverage_stats(coverage_dir: str, shard_dir: str) -> dict:
    reg_path = os.path.join(coverage_dir, "registry.json")
    crawled = decodable = filter_pass = 0
    if os.path.exists(reg_path):
        try:
            with open(reg_path) as f:
                photos = json.load(f).get("photos", {})
            crawled = len(photos)
            decodable = sum(1 for p in photos.values() if p.get("decode_ok"))
            filter_pass = sum(1 for p in photos.values()
                              if p.get("label_passes_filter") is True)
        except Exception as exc:
            print(f"[monitor] registry read failed: {exc}", file=sys.stderr)

    meta = load_solve_meta(shard_dir)
    quick = sum(1 for m in meta.values() if m.get("tier") == "quick")
    deep = sum(1 for m in meta.values() if m.get("tier") == "deep")
    deep_Ks = [float(m["K"]) for m in meta.values()
               if m.get("tier") == "deep" and "K" in m]
    return {
        "crawled": crawled,
        "decodable": decodable,
        "filter_pass": filter_pass,
        "solved": len(meta),
        "solved_quick": quick,
        "solved_deep": deep,
        "deep_K_median": _pct(deep_Ks, 50),
        "deep_K_p90": _pct(deep_Ks, 90),
        "deep_K_max": max(deep_Ks) if deep_Ks else 0.0,
    }


def ingest_misses(miss_dir: str, coverage_dir: str) -> dict:
    """Fold miner cache-miss dumps into the crawler registry as new images."""
    reg_path = os.path.join(coverage_dir, "registry.json")
    img_dir = os.path.join(coverage_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    ingested_dir = os.path.join(miss_dir, "ingested")
    os.makedirs(ingested_dir, exist_ok=True)

    registry: dict = {}
    reg_meta: dict = {}
    if os.path.exists(reg_path):
        with open(reg_path) as f:
            blob = json.load(f)
        registry = blob.get("photos", {})
        reg_meta = {k: v for k, v in blob.items() if k != "photos"}

    miss_files = [p for p in sorted(glob.glob(os.path.join(miss_dir, "*.json")))]
    n_new = n_dup = n_bad = 0
    for mf in miss_files:
        try:
            with open(mf) as f:
                d = json.load(f)
            image_b64 = d["image_b64"]
            true_label = d["true_label"]
        except Exception:
            n_bad += 1
            continue
        key16 = os.path.splitext(os.path.basename(mf))[0][:16]
        pid = f"miss_{key16}"
        if pid in registry:
            n_dup += 1
            os.replace(mf, os.path.join(ingested_dir, os.path.basename(mf)))
            continue

        decode_ok, H, W, N = True, 0, 0, 0
        try:
            clean = decode_image_b64(image_b64)
            H, W, N = int(clean.shape[1]), int(clean.shape[2]), int(clean.numel())
        except Exception:
            decode_ok = False
        target_index = resolve_target_index(true_label)
        filename = f"{pid}.bin"
        try:
            with open(os.path.join(img_dir, filename), "wb") as f:
                f.write(base64.b64decode(image_b64))
        except Exception:
            n_bad += 1
            continue

        registry[pid] = {
            "pexels_id": pid,
            "content_sha256": key16,
            "filename": filename,
            "prompt": "(miss-capture)",
            "page": 0,
            "variant": "medium",
            "decode_ok": decode_ok,
            "true_label": true_label,
            "target_index": (int(target_index) if target_index is not None else None),
            "label_passes_filter": None,
            "H": H, "W": W, "N": N,
            "source_url": "",
            "first_seen": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "last_seen": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "crawl_count": 0,
        }
        n_new += 1
        os.replace(mf, os.path.join(ingested_dir, os.path.basename(mf)))

    if n_new or n_dup:
        reg_meta["photos"] = registry
        reg_meta["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        reg_meta["n_photos"] = len(registry)
        tmp = reg_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(reg_meta, f, indent=1)
        os.replace(tmp, reg_path)
    return {"new": n_new, "dup": n_dup, "bad": n_bad, "registry_total": len(registry)}


def build_report(coverage_dir: str, shard_dir: str, miner_log: str, miss_dir: str) -> dict:
    cov = coverage_stats(coverage_dir, shard_dir)
    miner = parse_miner_log(miner_log) if miner_log else None
    pending = 0
    if miss_dir and os.path.isdir(miss_dir):
        pending = len(glob.glob(os.path.join(miss_dir, "*.json")))

    denom = max(1, cov["decodable"])
    cov_pct = 100.0 * cov["solved"] / denom
    deep_pct = 100.0 * cov["solved_deep"] / denom

    advice = []
    if cov["crawled"] == 0:
        advice.append("no registry — run coverage_crawler.py first")
    elif cov["solved"] < cov["decodable"]:
        advice.append("incomplete coverage — run coverage_solver.py --tier quick")
    if deep_pct < 80.0 and cov["solved"] > 0:
        advice.append("shallow — keep coverage_solver.py --tier deep running")
    if pending > 0:
        advice.append(f"{pending} captured misses — run --ingest-misses, then re-solve")
    if miner and miner["hit_rate_pct"] and miner["hit_rate_pct"] < 95.0:
        advice.append(f"miner hit rate {miner['hit_rate_pct']:.1f}% — close coverage gaps")
    if not advice:
        advice.append("coverage healthy")

    return {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "coverage": cov,
        "coverage_pct": cov_pct,
        "deep_pct": deep_pct,
        "miner": miner,
        "misses_pending_ingest": pending,
        "advice": advice,
    }


def print_report(rep: dict) -> None:
    cov = rep["coverage"]
    print("=" * 72)
    print(f"  Coverage Monitor — {rep['ts']}")
    print("-" * 72)
    print(f"  Crawl   : {cov['crawled']:>7,} crawled  "
          f"({cov['decodable']:,} decodable, {cov['filter_pass']:,} filter-pass)")
    print(f"  Solve   : {cov['solved']:>7,} solved   "
          f"({cov['solved_quick']:,} quick / {cov['solved_deep']:,} deep)")
    print(f"            coverage {rep['coverage_pct']:.1f}%   deep {rep['deep_pct']:.1f}%")
    if cov["solved_deep"]:
        print(f"  Deep K  : median {cov['deep_K_median']:,.0f}   "
              f"p90 {cov['deep_K_p90']:,.0f}   max {cov['deep_K_max']:,.0f}")
    m = rep["miner"]
    if m:
        print(f"  Miner   : hit_rate {m['hit_rate_pct']:.1f}%  "
              f"(hits {m['hits']:,} / misses {m['misses']:,})  "
              f"evict_step>1 {m['evict_step_gt1']}  stale {m['cache_stale']}")
    else:
        print("  Miner   : (no --miner-log given)")
    print(f"  Misses  : {rep['misses_pending_ingest']:,} captured, awaiting ingest")
    print("-" * 72)
    for a in rep["advice"]:
        print(f"  -> {a}")
    print("=" * 72)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coverage-dir", default="coverage",
                    help="Crawler output dir (registry.json + images/)")
    ap.add_argument("--shard-dir", default="logs",
                    help="Solver output dir (solve_meta_w*.json + prebuilt shards)")
    ap.add_argument("--miner-log", default="",
                    help="Live miner log file to parse for cache hit rate")
    ap.add_argument("--miss-dir", default="",
                    help="Miner MINER_MISS_DUMP_DIR (cache-miss dumps)")
    ap.add_argument("--ingest-misses", action="store_true",
                    help="Fold captured misses into the registry, then exit")
    ap.add_argument("--watch", action="store_true",
                    help="Loop: re-report every --interval seconds")
    ap.add_argument("--interval", type=float, default=60.0)
    args = ap.parse_args()

    if args.ingest_misses:
        if not args.miss_dir:
            print("ERROR: --ingest-misses needs --miss-dir", file=sys.stderr)
            return 1
        res = ingest_misses(args.miss_dir, args.coverage_dir)
        print(f"[ingest] new={res['new']} already-known={res['dup']} bad={res['bad']}  "
              f"registry now {res['registry_total']:,} photos")
        if res["new"]:
            print("[ingest] re-run coverage_solver.py to solve the newly added images")
        return 0

    def tick() -> dict:
        rep = build_report(args.coverage_dir, args.shard_dir, args.miner_log, args.miss_dir)
        print_report(rep)
        status_path = os.path.join(args.coverage_dir, "monitor_status.json")
        try:
            os.makedirs(args.coverage_dir, exist_ok=True)
            with open(status_path + ".tmp", "w") as f:
                json.dump(rep, f, indent=1)
            os.replace(status_path + ".tmp", status_path)
        except Exception:
            pass
        return rep

    if not args.watch:
        tick()
        return 0
    print(f"[monitor] watching every {args.interval:.0f}s — Ctrl-C to stop")
    try:
        while True:
            tick()
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n[monitor] stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
