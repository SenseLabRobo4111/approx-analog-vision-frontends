#!/usr/bin/env python3
"""Multi-seed planning benchmark with confidence intervals + significance tests.

Addresses Reviewer 2 (statistical rigor): the original benchmark ran ONE
deterministic (start, goal) per scene with fixed planner seeds -> zero variance.
This re-runs the 5-method BEV planning with:
  - N random (start, goal) pairs sampled ONCE per scene from GT free space and
    HELD FIXED across all variants (enables paired significance testing),
  - K seeds for stochastic planners (RRT / RRT* / PRM),
  - deterministic planners (A*, Dijkstra, Theta*, BFS, D*Lite, potential field)
    run once per pair.

Outputs (under output-root):
  samples.csv          long format, one row per (scene, method, variant, planner, pair, seed)
  ci_by_variant.csv    mean success/collision/path_found + 95% CI per variant
  significance.csv      paired clip-vs-clean tests, broken down

Usage:
  conda run -n approx-nav python rebuttal/run_multiseed_planning.py \
      --n-pairs 20 --n-seeds 5 --output-root outputs/planning_multiseed
"""
from __future__ import annotations
import argparse, csv, json, os, sys
from pathlib import Path
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from run_bev_planning_benchmark import (  # noqa
    ply_to_bev, run_planners_on_bev, AVAILABLE_PLANNERS, MIN_FREE_DIST,
)

METHODS_5 = ["tsdf_fusion", "pointcloud", "surfel", "dense_grid", "bilateral_pcl"]
SCENES = [
    "replica_apt_0", "replica_apt_1", "replica_apt_2", "replica_apt_3",
    "replica_apt_4", "replica_apt_5",
    "replica_v3_sc0_staging_05", "replica_v3_sc1_staging_10",
]
VARIANTS = [
    "clean", "q2", "q3", "q4", "q6",
    "q8_rn0p03", "q8_rn0p05", "q8_rn0p1",
    "q8_g0p8", "q8_g1p2", "q8_g1p5",
    "q8_o0p05", "q8_o0p1", "q8_o0p2",
    "q8_clip0_0p6", "q8_clip0_0p8",
    "q8_fpnc0p02_fpnp0p01",
    "q4_rn0p03", "q4_rn0p03_g1p2",
    "q8_rn0p03_g1p2_fpnc0p02_fpnp0p01",
    "q4_rn0p03_g1p2_o0p05_clip0_0p8_fpnc0p02_fpnp0p01",
]
STOCHASTIC = {"rrt", "rrt_star", "prm"}
PLANNERS = list(AVAILABLE_PLANNERS.keys())
DETERMINISTIC = [p for p in PLANNERS if p not in STOCHASTIC]


def sample_pairs(gt_obstacle, gt_observed, n_pairs, seed, min_path_cells=40):
    """Sample N (start, goal) pairs from GT free space, far from obstacles."""
    rng = np.random.default_rng(seed)
    free = gt_observed & ~gt_obstacle
    dist = ndimage.distance_transform_edt(~gt_obstacle) if gt_obstacle.any() \
        else np.full(gt_obstacle.shape, 999.0)
    for relax in [MIN_FREE_DIST, max(3, MIN_FREE_DIST // 2), 2, 1]:
        cand = free & (dist >= relax)
        if cand.sum() >= 50:
            break
    rows, cols = np.where(cand)
    if len(rows) < 2:
        return []
    pts = np.stack([rows, cols], 1)
    pairs = []
    tries = 0
    while len(pairs) < n_pairs and tries < n_pairs * 50:
        tries += 1
        i, j = rng.integers(0, len(pts), size=2)
        s, g = tuple(pts[i]), tuple(pts[j])
        if np.hypot(s[0] - g[0], s[1] - g[1]) < min_path_cells:
            continue
        pairs.append((s, g))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mapping-root", type=Path, default=ROOT / "outputs/3d_mapping_benchmark")
    ap.add_argument("--output-root", type=Path, default=ROOT / "outputs/planning_multiseed")
    ap.add_argument("--scenes", nargs="*", default=SCENES)
    ap.add_argument("--methods", nargs="*", default=METHODS_5)
    ap.add_argument("--variants", nargs="*", default=VARIANTS)
    ap.add_argument("--n-pairs", type=int, default=20)
    ap.add_argument("--n-seeds", type=int, default=5)
    args = ap.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)
    samples = []

    for scene in args.scenes:
        gt_ply = None
        for m in ["tsdf_fusion"] + args.methods:
            c = args.mapping_root / scene / m / "clean" / "reconstruction.ply"
            if c.exists():
                gt_ply = c; break
        if gt_ply is None:
            print(f"[skip] {scene}: no clean GT"); continue
        gt_obstacle, gt_observed, gt_meta = ply_to_bev(gt_ply)
        pairs = sample_pairs(gt_obstacle, gt_observed, args.n_pairs,
                             seed=abs(hash(scene)) & 0xFFFFFFFF)
        if not pairs:
            print(f"[skip] {scene}: no valid pairs"); continue
        # GT reference path length per pair (for ratio)
        gt_len = []
        for (s, g) in pairs:
            r = run_planners_on_bev(gt_obstacle, s, g, ["astar_uniform"], observed_grid=gt_observed)
            gt_len.append(r["astar_uniform"]["length"] or 0.0)
        print(f"[{scene}] {len(pairs)} pairs, GT BEV {gt_meta['H']}x{gt_meta['W']}")

        for method in args.methods:
            for variant in args.variants:
                ply = args.mapping_root / scene / method / variant / "reconstruction.ply"
                if not ply.exists():
                    continue
                obstacle, observed, _ = ply_to_bev(ply, bounds=gt_meta,
                                                   gt_floor_y=gt_meta.get("floor_y"))
                for pi, (s, g) in enumerate(pairs):
                    gl = gt_len[pi]
                    # deterministic planners: once
                    det = run_planners_on_bev(obstacle, s, g, DETERMINISTIC,
                                              observed_grid=observed, gt_obstacle_grid=gt_obstacle)
                    for pn, res in det.items():
                        samples.append(_row(scene, method, variant, pn, pi, 0, res, gl))
                    # stochastic planners: K seeds
                    for sd in range(args.n_seeds):
                        for pn in STOCHASTIC:
                            if pn in AVAILABLE_PLANNERS:
                                AVAILABLE_PLANNERS[pn].seed = 1000 * (pi + 1) + sd
                        st = run_planners_on_bev(obstacle, s, g, list(STOCHASTIC),
                                                 observed_grid=observed, gt_obstacle_grid=gt_obstacle)
                        for pn, res in st.items():
                            samples.append(_row(scene, method, variant, pn, pi, sd, res, gl))
            print(f"  [{scene}/{method}] done ({len(samples)} rows so far)")

    _write_samples(samples, args.output_root / "samples.csv")
    print(f"wrote {len(samples)} samples -> {args.output_root/'samples.csv'}")


def _row(scene, method, variant, planner, pair, seed, res, gt_len):
    return {
        "scene": scene, "method": method, "variant": variant, "planner": planner,
        "pair": pair, "seed": seed,
        "success": int(res["success"]), "collision": int(res["collision"]),
        "path_found": int(res["path_found"]),
        "path_length": round(res["length"], 3),
        "path_length_ratio": round(res["length"] / gt_len, 4) if gt_len > 0 and res["length"] > 0 else 0.0,
        "time_ms": round(res["time_ms"], 2),
    }


def _write_samples(samples, path):
    if not samples:
        print("no samples!"); return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(samples[0].keys()))
        w.writeheader(); w.writerows(samples)


if __name__ == "__main__":
    main()
