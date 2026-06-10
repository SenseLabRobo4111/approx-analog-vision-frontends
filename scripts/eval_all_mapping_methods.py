#!/usr/bin/env python3
"""Evaluate geometric metrics for all 3D mapping methods (not just poisson_mesh).

Loads each method's clean reconstruction as GT, then compares each degraded
variant's PLY against it using chamfer distance and F-score.

Appends results to the existing all_results.json and regenerates summary.csv.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import open3d as o3d
from scipy.spatial import cKDTree

BENCHMARK_ROOT = REPO_ROOT / "outputs" / "3d_mapping_benchmark"

SCENES = [
    "replica_apt_0", "replica_apt_1", "replica_apt_2", "replica_apt_3",
    "replica_apt_4", "replica_apt_5",
    "replica_v3_sc0_staging_05", "replica_v3_sc1_staging_10",
    "replica_v3_sc2_staging_15", "replica_v3_sc3_staging_20",
]

METHODS = [
    "tsdf_fusion", "pointcloud", "surfel", "voxel_color",
    "elevation", "octomap", "neural_implicit", "neural_pointcloud",
    "gaussian_splatting",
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

MAX_EVAL_POINTS = 100_000  # Downsample for speed


def load_ply_as_pc(path: Path) -> o3d.geometry.PointCloud:
    """Load PLY file, handle both mesh and point cloud."""
    try:
        mesh = o3d.io.read_triangle_mesh(str(path))
        if mesh.has_triangles() and len(mesh.triangles) > 0:
            pc = mesh.sample_points_uniformly(number_of_points=MAX_EVAL_POINTS)
        else:
            pc = o3d.io.read_point_cloud(str(path))
    except Exception:
        pc = o3d.io.read_point_cloud(str(path))

    if len(pc.points) > MAX_EVAL_POINTS:
        indices = np.random.choice(len(pc.points), MAX_EVAL_POINTS, replace=False)
        pc = pc.select_by_index(indices)
    return pc


def evaluate(variant_pc, gt_pc, threshold=0.05, max_dist=0.5):
    pts_a = np.asarray(variant_pc.points)
    pts_b = np.asarray(gt_pc.points)
    if len(pts_a) < 10 or len(pts_b) < 10:
        return {"chamfer_m": 999.0, "accuracy_m": 999.0, "completeness_m": 999.0,
                "f_score": 0.0}
    tree_b = cKDTree(pts_b)
    tree_a = cKDTree(pts_a)
    d_a2b, _ = tree_b.query(pts_a, k=1)
    d_b2a, _ = tree_a.query(pts_b, k=1)
    d_a2b = np.minimum(d_a2b, max_dist)
    d_b2a = np.minimum(d_b2a, max_dist)
    accuracy = float(np.mean(d_a2b))
    completeness = float(np.mean(d_b2a))
    precision = float(np.mean(d_a2b < threshold))
    recall = float(np.mean(d_b2a < threshold))
    fs = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "chamfer_m": (accuracy + completeness) / 2.0,
        "accuracy_m": accuracy,
        "completeness_m": completeness,
        "f_score": fs,
    }


def main():
    # Load existing results
    results_path = BENCHMARK_ROOT / "all_results.json"
    if results_path.exists():
        with results_path.open() as f:
            all_results = json.load(f)
    else:
        all_results = []

    existing_keys = {(r["scene"], r["method"], r["variant"]) for r in all_results}
    new_results = []

    for scene in SCENES:
        print(f"\n{'='*60}")
        print(f"Scene: {scene}")

        for method in METHODS:
            gt_ply = BENCHMARK_ROOT / scene / method / "clean" / "reconstruction.ply"
            if not gt_ply.exists():
                continue

            print(f"  {method}:")
            gt_pc = load_ply_as_pc(gt_ply)
            print(f"    GT: {len(gt_pc.points)} points")

            for variant in VARIANTS:
                key = (scene, method, variant)
                if key in existing_keys:
                    continue

                ply_path = BENCHMARK_ROOT / scene / method / variant / "reconstruction.ply"
                if not ply_path.exists():
                    continue

                t0 = time.time()
                var_pc = load_ply_as_pc(ply_path)

                if variant == "clean":
                    metrics = {}
                else:
                    metrics = evaluate(var_pc, gt_pc)

                elapsed = time.time() - t0
                record = {
                    "scene": scene,
                    "method": method,
                    "variant": variant,
                    "num_points": len(var_pc.points),
                    "num_mesh_triangles": 0,
                    "runtime_s": elapsed,
                    "metrics": metrics,
                }
                new_results.append(record)

                if variant == "clean":
                    print(f"    {variant}: {len(var_pc.points)} pts (reference)")
                else:
                    print(f"    {variant}: f={metrics.get('f_score',0):.3f}, "
                          f"chamfer={metrics.get('chamfer_m',0):.4f}")

    # Merge
    all_results.extend(new_results)

    # Save
    with results_path.open("w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nSaved {len(all_results)} total records ({len(new_results)} new)")

    # Regenerate summary CSV
    csv_path = BENCHMARK_ROOT / "summary.csv"
    with csv_path.open("w") as f:
        f.write("scene,method,variant,num_points,num_tris,"
                "chamfer_m,accuracy_m,completeness_m,f_score,runtime_s\n")
        for r in all_results:
            m = r.get("metrics", {})
            f.write(f"{r['scene']},{r['method']},{r['variant']},"
                    f"{r['num_points']},{r.get('num_mesh_triangles',0)},"
                    f"{m.get('chamfer_m','')},{m.get('accuracy_m','')},{m.get('completeness_m','')},"
                    f"{m.get('f_score','')},{r.get('runtime_s',0):.2f}\n")
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
