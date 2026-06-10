"""Phase 6 — Evaluate 3D mapping algorithms under approximate front-end degradation.

For each mapping algorithm and each degradation variant, this script:
1. Builds a 3D reconstruction from degraded RGB + GT depth + GT poses
2. Evaluates against the "clean" reconstruction from the same algorithm
3. Saves per-scene and aggregated metrics, plus visualisations

Usage:
    python scripts/run_mapping_baseline.py \\
        --algorithm pointcloud --eval-variants clean q4 --limit-scenes 1
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from approx_nav.mapping.algorithms import AVAILABLE_MAP_ALGORITHMS, build_mapper
from approx_nav.mapping.data import (
    MappingSample,
    build_mapping_samples,
    load_frame_data,
    load_intrinsics,
    normalize_variant_name,
    resolve_scene_dirs,
    split_scene_ids,
)
from approx_nav.mapping.metrics import MappingMeter
from approx_nav.mapping.viz import (
    render_pointcloud_bev,
    save_bev_image,
    save_comparison_figure,
)
from approx_nav.utils.io import ensure_dir, write_json

# ---------------------------------------------------------------------------
# 21 degradation variants
# ---------------------------------------------------------------------------

DEGRADATION_EVAL_VARIANTS = [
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


def default_num_workers() -> int:
    return min(8, max(1, os.cpu_count() or 1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 6 — Evaluate 3D mapping under degradation."
    )
    parser.add_argument("--dataset-root", type=Path, default=Path("data/habitat/replica_cad"))
    parser.add_argument("--algorithm", choices=sorted(AVAILABLE_MAP_ALGORITHMS), default="pointcloud")
    parser.add_argument("--scene-ids", nargs="*", default=None)
    parser.add_argument("--limit-scenes", type=int, default=None)
    parser.add_argument("--limit-frames", type=int, default=None)
    parser.add_argument("--eval-variants", nargs="*", default=DEGRADATION_EVAL_VARIANTS)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/phase6"))
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--save-viz", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    # Neural method params
    parser.add_argument("--num-iterations", type=int, default=2000)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    return parser.parse_args()


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def normalize_variant_list(variant_names: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for name in variant_names:
        v = normalize_variant_name(name)
        if v not in seen:
            result.append(v)
            seen.add(v)
    return result


def run_mapping_for_variant(
    mapper_name: str,
    mapper_config: dict[str, Any],
    variant_name: str,
    scene_samples: dict[str, list[MappingSample]],
    intrinsics_cache: dict[str, dict[str, float]],
    output_dir: Path,
    save_viz: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run mapping on all scenes for one variant.

    Returns (aggregated_metrics, {scene_id: per_scene_metrics}).
    """
    import open3d as o3d

    mapper = build_mapper(mapper_name, config=mapper_config)
    meter = MappingMeter()
    per_scene: dict[str, Any] = {}
    point_clouds: dict[str, o3d.geometry.PointCloud] = {}

    is_clean = all(s.variant_name == "clean" for ss in scene_samples.values() for s in ss)

    for scene_id, samples in scene_samples.items():
        intrinsics = intrinsics_cache[scene_id]
        mapper.reset()

        for sample in samples:
            rgb, depth, pose = load_frame_data(sample, degrade_depth_map=not is_clean)
            mapper.integrate_frame(rgb, depth, pose, intrinsics, sample.frame_id)

        pc = mapper.extract_pointcloud()
        stats = mapper.get_stats()
        point_clouds[scene_id] = pc

        per_scene[scene_id] = {
            "num_points": len(pc.points),
            **stats,
        }

    return per_scene, point_clouds


def evaluate_variant(
    variant_name: str,
    variant_pcs: dict[str, Any],
    gt_pcs: dict[str, Any],
    has_color: bool,
    output_dir: Path,
    save_viz: bool,
) -> dict[str, Any]:
    """Evaluate variant point clouds against GT (clean) point clouds."""
    meter = MappingMeter()
    per_scene_dir = ensure_dir(output_dir / "eval" / variant_name / "per_scene")

    for scene_id in variant_pcs:
        if scene_id not in gt_pcs:
            continue

        recon_pc = variant_pcs[scene_id]
        gt_pc = gt_pcs[scene_id]

        # Compute BEV grids for comparison
        recon_bev = None
        gt_bev = None
        try:
            from approx_nav.mapping.base import BaseMapper
            dummy = BaseMapper.__new__(BaseMapper)
            # Use a simple BEV extraction
            pts = np.asarray(recon_pc.points)
            gt_pts = np.asarray(gt_pc.points)
            if len(pts) > 0 and len(gt_pts) > 0:
                all_pts = np.concatenate([pts, gt_pts], axis=0)
                res = 0.05
                h_range = (0.1, 2.0)
                mask_r = (pts[:, 1] >= h_range[0]) & (pts[:, 1] <= h_range[1])
                mask_g = (gt_pts[:, 1] >= h_range[0]) & (gt_pts[:, 1] <= h_range[1])
                pts_r = pts[mask_r]
                pts_g = gt_pts[mask_g]
                if len(pts_r) > 0 and len(pts_g) > 0:
                    all_f = np.concatenate([pts_r, pts_g], axis=0)
                    x_min = all_f[:, 0].min()
                    z_min = all_f[:, 2].min()
                    x_max = all_f[:, 0].max()
                    z_max = all_f[:, 2].max()
                    W = max(1, int(np.ceil((x_max - x_min) / res)))
                    H = max(1, int(np.ceil((z_max - z_min) / res)))

                    recon_bev = np.zeros((H, W), dtype=bool)
                    xi = np.clip(((pts_r[:, 0] - x_min) / res).astype(int), 0, W - 1)
                    zi = np.clip(((pts_r[:, 2] - z_min) / res).astype(int), 0, H - 1)
                    recon_bev[zi, xi] = True

                    gt_bev = np.zeros((H, W), dtype=bool)
                    xi = np.clip(((pts_g[:, 0] - x_min) / res).astype(int), 0, W - 1)
                    zi = np.clip(((pts_g[:, 2] - z_min) / res).astype(int), 0, H - 1)
                    gt_bev[zi, xi] = True
        except Exception:
            pass

        stats = variant_pcs.get(f"_stats_{scene_id}", {})
        record = meter.update(
            scene_id=scene_id,
            reconstructed_pc=recon_pc,
            gt_pc=gt_pc,
            reconstructed_bev=recon_bev,
            gt_bev=gt_bev,
            runtime_s=stats.get("runtime_s", 0.0),
            peak_memory_mb=stats.get("peak_memory_mb", 0.0),
            has_color=has_color,
        )

        write_json(per_scene_dir / f"{scene_id}.json", record)

        # Save visualisation
        if save_viz:
            viz_dir = ensure_dir(output_dir / "viz" / variant_name)
            clean_bev = render_pointcloud_bev(gt_pc)
            degraded_bev = render_pointcloud_bev(recon_pc)
            save_comparison_figure(
                clean_bev, degraded_bev, record,
                viz_dir / f"{scene_id}_comparison.png",
                title=f"{scene_id} — {variant_name}",
            )
            save_bev_image(recon_pc, viz_dir / f"{scene_id}_bev.png",
                           title=f"{scene_id} [{variant_name}]")

    summary = meter.compute()
    summary["variant"] = variant_name
    write_json(output_dir / "eval" / variant_name / "summary.json", summary)
    return summary


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    dataset_root = REPO_ROOT / args.dataset_root
    run_name = args.run_name or f"map_degradation_{args.algorithm}"
    output_dir = REPO_ROOT / args.output_dir / run_name

    if output_dir.exists() and not args.overwrite:
        # Check if already complete
        summary_path = output_dir / "summary.json"
        if summary_path.exists():
            print(f"Run '{run_name}' already exists. Use --overwrite to re-run.")
            return

    ensure_dir(output_dir)

    # Resolve device
    device = args.device
    if device == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

    # Resolve scenes and splits
    all_scene_dirs = resolve_scene_dirs(dataset_root, scene_ids=args.scene_ids)
    all_scene_ids = [d.name for d in all_scene_dirs]
    splits = split_scene_ids(all_scene_ids, train_ratio=args.train_ratio,
                             val_ratio=args.val_ratio, seed=args.seed)
    test_scene_ids = splits["test"]

    if args.limit_scenes:
        test_scene_ids = test_scene_ids[:args.limit_scenes]

    print(f"Algorithm: {args.algorithm}")
    print(f"Test scenes: {len(test_scene_ids)}")
    print(f"Eval variants: {len(args.eval_variants)}")
    print(f"Device: {device}")
    print(f"Output: {output_dir}")
    print()

    # Save config
    config = {
        "algorithm": args.algorithm,
        "dataset_root": str(args.dataset_root),
        "eval_variants": args.eval_variants,
        "test_scenes": test_scene_ids,
        "seed": args.seed,
        "device": device,
        "num_iterations": args.num_iterations,
        "learning_rate": args.learning_rate,
        "limit_frames": args.limit_frames,
        "timestamp": datetime.now().isoformat(),
    }
    write_json(output_dir / "config.json", config)
    write_json(output_dir / "splits.json", splits)

    # Cache intrinsics
    intrinsics_cache: dict[str, dict[str, float]] = {}
    for scene_dir in all_scene_dirs:
        if scene_dir.name in test_scene_ids:
            intrinsics_cache[scene_dir.name] = load_intrinsics(scene_dir)

    # Mapper config
    mapper_config: dict[str, Any] = {}
    if args.algorithm in ("neural_implicit", "gaussian_splatting", "neural_pointcloud"):
        mapper_config["num_iterations"] = args.num_iterations
        mapper_config["lr"] = args.learning_rate

    eval_variants = normalize_variant_list(args.eval_variants)

    # Ensure "clean" is evaluated first (serves as GT reference)
    if "clean" not in eval_variants:
        eval_variants.insert(0, "clean")
    elif eval_variants[0] != "clean":
        eval_variants.remove("clean")
        eval_variants.insert(0, "clean")

    gt_pcs: dict[str, Any] = {}
    all_summaries: dict[str, Any] = {}

    has_color = build_mapper(args.algorithm, config=mapper_config).produces_color

    for vi, variant in enumerate(eval_variants):
        print(f"[{vi + 1}/{len(eval_variants)}] Variant: {variant}")
        t0 = time.time()

        # Build samples for this variant
        scene_samples = build_mapping_samples(
            dataset_root, variant_name=variant,
            scene_ids=test_scene_ids,
            limit_frames_per_scene=args.limit_frames,
        )

        if not scene_samples:
            print(f"  No samples found for variant '{variant}', skipping.")
            continue

        # Run mapping
        per_scene, point_clouds = run_mapping_for_variant(
            mapper_name=args.algorithm,
            mapper_config=mapper_config,
            variant_name=variant,
            scene_samples=scene_samples,
            intrinsics_cache=intrinsics_cache,
            output_dir=output_dir,
            save_viz=args.save_viz,
        )

        if variant == "clean":
            gt_pcs = point_clouds
            # For clean variant, evaluate against itself (should be perfect)
            summary = evaluate_variant(
                variant, point_clouds, point_clouds, has_color,
                output_dir, args.save_viz,
            )
        else:
            summary = evaluate_variant(
                variant, point_clouds, gt_pcs, has_color,
                output_dir, args.save_viz,
            )

        elapsed = time.time() - t0
        summary["wall_time_s"] = round(elapsed, 1)
        all_summaries[variant] = summary

        print(f"  Chamfer: {summary.get('chamfer_cm', 'N/A')} cm  "
              f"F@5cm: {summary.get('f_score_5cm', 'N/A')}  "
              f"PSNR: {summary.get('color_psnr', 'N/A')}  "
              f"({elapsed:.0f}s)")

    # Save overall summary
    overall = {
        "algorithm": args.algorithm,
        "num_test_scenes": len(test_scene_ids),
        "num_variants": len(eval_variants),
        "has_color": has_color,
        "variants": all_summaries,
        "timestamp": datetime.now().isoformat(),
    }
    write_json(output_dir / "summary.json", overall)
    print(f"\nDone. Results saved to {output_dir}")


if __name__ == "__main__":
    main()
