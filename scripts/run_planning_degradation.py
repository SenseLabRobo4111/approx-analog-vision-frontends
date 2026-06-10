"""Phase 7 — Evaluate planning under approximate front-end degradation.

For each segmentation model + degradation variant, this script:
1. Builds a scene-level accumulated BEV from free-space predictions
2. Chooses fixed (start, goal) per scene from the GT accumulated grid
3. Runs 5 representative planners on the predicted grid
4. Evaluates each path for collision on the GT grid
5. Saves per-scene and aggregated metrics, plus professional 6-panel viz

Usage:
    python scripts/run_planning_degradation.py \
        --seg-model enet --eval-variants clean q4 --limit-scenes 1
"""

from __future__ import annotations

import argparse
import json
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

from approx_nav.perception.data import (
    normalize_variant_name,
    resolve_scene_dirs,
    split_scene_ids,
)
from approx_nav.planning.offline import (
    accumulate_scene_bev,
    build_cost_map,
    choose_fixed_start_goal,
    compute_path_length,
    path_has_collision,
    snap_to_nearest_free,
)
from approx_nav.planning.planners import AVAILABLE_PLANNERS, PLANNER_LABELS
from approx_nav.planning.viz import render_scene_planning_figure
from approx_nav.utils.io import ensure_dir, write_json

# ---------------------------------------------------------------------------
# 21 degradation variants (same as other phases)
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

DEFAULT_PLANNERS = ["astar_cost", "theta_star", "potential_field", "rrt_star", "prm"]

SNAP_RADIUS = 15


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 7 — Evaluate planning under degradation."
    )
    parser.add_argument("--dataset-root", type=Path, default=Path("data/habitat/replica_cad"))
    parser.add_argument("--seg-model", type=str, required=True,
                        help="Segmentation model name (e.g. enet, fastscnn)")
    parser.add_argument("--seg-run-dir", type=Path, default=None,
                        help="Override seg run dir (default: outputs/phase5/seg_degradation_{seg_model})")
    parser.add_argument("--scene-ids", nargs="*", default=None)
    parser.add_argument("--limit-scenes", type=int, default=None)
    parser.add_argument("--eval-variants", nargs="*", default=DEGRADATION_EVAL_VARIANTS)
    parser.add_argument("--planners", nargs="*", default=DEFAULT_PLANNERS,
                        choices=sorted(AVAILABLE_PLANNERS.keys()))
    parser.add_argument("--grid-size", type=int, default=200)
    parser.add_argument("--resolution", type=float, default=0.05)
    parser.add_argument("--map-extent", type=float, default=0.0,
                        help="Half-extent of map in metres (0=auto from grid-size*resolution/2)")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/phase7_planning"))
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--save-viz", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def normalize_variant_list(variant_names: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for name in variant_names:
        v = normalize_variant_name(name)
        if v not in seen:
            result.append(v)
            seen.add(v)
    return result


def compute_path_smoothness(path: list[tuple[int, int]]) -> float:
    """Compute smoothness as mean angular change between consecutive segments."""
    if len(path) < 3:
        return 0.0
    angles = []
    for i in range(1, len(path) - 1):
        r0, c0 = path[i - 1]
        r1, c1 = path[i]
        r2, c2 = path[i + 1]
        v1 = (r1 - r0, c1 - c0)
        v2 = (r2 - r1, c2 - c1)
        dot = v1[0] * v2[0] + v1[1] * v2[1]
        m1 = (v1[0] ** 2 + v1[1] ** 2) ** 0.5
        m2 = (v2[0] ** 2 + v2[1] ** 2) ** 0.5
        if m1 > 0 and m2 > 0:
            cos_a = max(-1.0, min(1.0, dot / (m1 * m2)))
            angles.append(abs(np.arccos(cos_a)))
    return float(np.mean(angles)) if angles else 0.0


def run_planners_on_scene_variant(
    pred_occupancy: np.ndarray,
    gt_occupancy: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    planner_names: list[str],
    seed: int = 7,
) -> dict[str, dict[str, Any]]:
    """Run all planners on one scene-variant, return results dict."""
    cost_map = build_cost_map(pred_occupancy)

    # Snap start/goal to free cells on predicted grid
    pred_start = snap_to_nearest_free(pred_occupancy, start, SNAP_RADIUS)
    pred_goal = snap_to_nearest_free(pred_occupancy, goal, SNAP_RADIUS)

    results: dict[str, dict[str, Any]] = {}

    for pname in planner_names:
        planner = AVAILABLE_PLANNERS[pname]
        random.seed(seed)
        np.random.seed(seed)

        record: dict[str, Any] = {
            "planner": pname,
            "path": None,
            "path_found": False,
            "success": False,
            "collision": False,
            "path_length": 0.0,
            "path_length_cells": 0,
            "smoothness": 0.0,
            "planning_time_ms": 0.0,
        }

        if pred_start is None or pred_goal is None:
            record["status"] = "NO_FREE_CELL"
            results[pname] = record
            continue

        t0 = time.perf_counter()
        try:
            path = planner.plan(pred_occupancy, pred_start, pred_goal, cost_map=cost_map)
        except Exception as e:
            path = None
            record["error"] = str(e)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        record["planning_time_ms"] = round(elapsed_ms, 2)

        if path is None or len(path) == 0:
            record["status"] = "NO_PATH"
            results[pname] = record
            continue

        record["path_found"] = True
        record["path"] = path
        record["path_length"] = round(compute_path_length(path), 2)
        record["path_length_cells"] = len(path)
        record["smoothness"] = round(compute_path_smoothness(path), 4)

        # Evaluate on GT grid
        collision = path_has_collision(path, gt_occupancy)
        record["collision"] = collision
        record["success"] = not collision
        record["status"] = "COLLISION" if collision else "SUCCESS"

        results[pname] = record

    return results


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    dataset_root = REPO_ROOT / args.dataset_root
    seg_run_dir = args.seg_run_dir or (REPO_ROOT / "outputs" / "phase5" / f"seg_degradation_{args.seg_model}")
    seg_run_dir = Path(seg_run_dir).resolve()

    if not seg_run_dir.exists():
        print(f"ERROR: Segmentation run dir not found: {seg_run_dir}")
        sys.exit(1)

    run_name = args.run_name or f"plan_degradation_{args.seg_model}"
    output_dir = REPO_ROOT / args.output_dir / run_name

    if output_dir.exists() and not args.overwrite:
        summary_path = output_dir / "summary.json"
        if summary_path.exists():
            print(f"Run '{run_name}' already exists. Use --overwrite to re-run.")
            return

    ensure_dir(output_dir)

    # Resolve scenes and splits
    all_scene_dirs = resolve_scene_dirs(dataset_root)
    all_scene_ids = [d.name for d in all_scene_dirs]
    splits = split_scene_ids(all_scene_ids, train_ratio=args.train_ratio,
                             val_ratio=args.val_ratio, seed=args.seed)
    test_scene_ids = splits["test"]

    if args.scene_ids:
        test_scene_ids = [s for s in test_scene_ids if s in set(args.scene_ids)]

    if args.limit_scenes:
        test_scene_ids = test_scene_ids[:args.limit_scenes]

    eval_variants = normalize_variant_list(args.eval_variants)
    planner_names = list(args.planners)

    # Ensure "clean" is first
    if "clean" not in eval_variants:
        eval_variants.insert(0, "clean")
    elif eval_variants[0] != "clean":
        eval_variants.remove("clean")
        eval_variants.insert(0, "clean")

    print(f"Seg model: {args.seg_model}")
    print(f"Seg run dir: {seg_run_dir}")
    print(f"Test scenes: {len(test_scene_ids)}")
    print(f"Eval variants: {len(eval_variants)}")
    print(f"Planners: {planner_names}")
    print(f"Grid: {args.grid_size}x{args.grid_size} @ {args.resolution}m")
    print(f"Output: {output_dir}")
    print()

    # Save config
    config = {
        "seg_model": args.seg_model,
        "seg_run_dir": str(seg_run_dir),
        "dataset_root": str(args.dataset_root),
        "eval_variants": eval_variants,
        "planners": planner_names,
        "test_scenes": test_scene_ids,
        "grid_size": args.grid_size,
        "resolution_m": args.resolution,
        "map_extent_m": args.map_extent,
        "seed": args.seed,
        "timestamp": datetime.now().isoformat(),
    }
    write_json(output_dir / "config.json", config)
    write_json(output_dir / "splits.json", splits)

    # ── Phase 1: Build GT grids and choose fixed start/goal per scene ──
    print("=== Building GT accumulated BEV grids ===")
    gt_grids: dict[str, dict[str, Any]] = {}  # scene_id -> {occupancy, observed, start, goal}

    for scene_id in test_scene_ids:
        scene_dir = dataset_root / scene_id
        print(f"  GT grid: {scene_id} ... ", end="", flush=True)

        gt_occ, gt_obs, gt_meta = accumulate_scene_bev(
            scene_dir=scene_dir,
            variant_name="clean",
            seg_run_dir=str(seg_run_dir),
            grid_size=args.grid_size,
            resolution_m=args.resolution,
            map_extent_m=args.map_extent,
            use_gt=True,
        )

        start, goal = choose_fixed_start_goal(gt_occ, gt_obs, seed=args.seed)
        if start is None or goal is None:
            print("SKIPPED (no valid start/goal)")
            continue

        gt_grids[scene_id] = {
            "occupancy": gt_occ,
            "observed": gt_obs,
            "start": start,
            "goal": goal,
            "meta": gt_meta,
        }

        # Save GT data
        scene_out = ensure_dir(output_dir / "scenes" / scene_id)
        np.save(scene_out / "gt_grid.npy", gt_occ)
        np.save(scene_out / "gt_observed.npy", gt_obs)
        write_json(scene_out / "start_goal.json", {
            "start": list(start),
            "goal": list(goal),
        })

        # Compute GT reference path (A* cost on GT grid)
        gt_cost = build_cost_map(gt_occ)
        gt_planner = AVAILABLE_PLANNERS["astar_cost"]
        gt_path = gt_planner.plan(gt_occ, start, goal, cost_map=gt_cost)
        gt_grids[scene_id]["gt_path"] = gt_path
        gt_grids[scene_id]["gt_path_length"] = compute_path_length(gt_path) if gt_path else 0.0

        if gt_path:
            write_json(scene_out / "gt_path.json", {
                "path": gt_path,
                "length": compute_path_length(gt_path),
            })

        free_pct = 100.0 * np.sum(gt_obs & ~gt_occ) / max(1, np.sum(gt_obs))
        print(f"OK  free={free_pct:.0f}%  start={start}  goal={goal}  "
              f"gt_path={'found' if gt_path else 'none'}")

    if not gt_grids:
        print("ERROR: No valid scenes with start/goal. Aborting.")
        sys.exit(1)

    valid_scene_ids = sorted(gt_grids.keys())
    print(f"\nValid scenes: {len(valid_scene_ids)}/{len(test_scene_ids)}")

    # ── Phase 2: Run planning for each variant ──
    all_summaries: dict[str, dict[str, Any]] = {}

    for vi, variant in enumerate(eval_variants):
        print(f"\n[{vi + 1}/{len(eval_variants)}] Variant: {variant}")
        t0_var = time.time()

        variant_results: dict[str, dict[str, dict[str, Any]]] = {}  # scene -> planner -> result

        for scene_id in valid_scene_ids:
            scene_dir = dataset_root / scene_id
            gt_data = gt_grids[scene_id]
            start = gt_data["start"]
            goal = gt_data["goal"]
            gt_occ = gt_data["occupancy"]
            gt_path = gt_data["gt_path"]
            gt_path_length = gt_data["gt_path_length"]

            # Build predicted accumulated BEV
            use_gt = (variant == "clean")
            pred_occ, pred_obs, pred_meta = accumulate_scene_bev(
                scene_dir=scene_dir,
                variant_name=variant,
                seg_run_dir=str(seg_run_dir),
                grid_size=args.grid_size,
                resolution_m=args.resolution,
                map_extent_m=args.map_extent,
                use_gt=use_gt,
            )

            # Build cost map
            cost_map = build_cost_map(pred_occ)

            # Run planners
            planner_results = run_planners_on_scene_variant(
                pred_occupancy=pred_occ,
                gt_occupancy=gt_occ,
                start=start,
                goal=goal,
                planner_names=planner_names,
                seed=args.seed,
            )

            # Compute path length ratios against GT path
            for pname, res in planner_results.items():
                if res["path_found"] and gt_path_length > 0:
                    res["path_length_ratio"] = round(res["path_length"] / gt_path_length, 4)
                else:
                    res["path_length_ratio"] = None

            variant_results[scene_id] = planner_results

            # Save per-scene results
            scene_eval_dir = ensure_dir(output_dir / "scenes" / scene_id / "eval" / variant)
            np.save(scene_eval_dir / "pred_grid.npy", pred_occ)
            np.save(scene_eval_dir / "cost_map.npy", cost_map)

            for pname, res in planner_results.items():
                planner_dir = ensure_dir(scene_eval_dir / "planners" / pname)
                save_res = {k: v for k, v in res.items() if k != "path"}
                if res["path"]:
                    save_res["path_waypoints"] = len(res["path"])
                write_json(planner_dir / "result.json", save_res)

            # Save viz
            if args.save_viz:
                viz_dir = ensure_dir(output_dir / "scenes" / scene_id / "viz" / variant)
                gt_obs = gt_data["observed"]
                try:
                    render_scene_planning_figure(
                        gt_occupancy=gt_occ,
                        gt_observed=gt_obs,
                        pred_occupancy=pred_occ,
                        pred_observed=pred_obs,
                        cost_map=cost_map,
                        start=start,
                        goal=goal,
                        gt_path=gt_path,
                        planner_results=planner_results,
                        scene_id=scene_id,
                        variant=variant,
                        output_path=str(viz_dir / "scene_plan.png"),
                        planners_to_show=planner_names[:4],
                    )
                except Exception as e:
                    print(f"    Viz error for {scene_id}/{variant}: {e}")

        # Aggregate per-variant metrics
        per_planner_agg: dict[str, dict[str, Any]] = {}
        for pname in planner_names:
            successes = []
            collisions = []
            path_founds = []
            lengths = []
            ratios = []
            smoothness_vals = []
            times = []

            for scene_id in valid_scene_ids:
                if scene_id not in variant_results:
                    continue
                res = variant_results[scene_id].get(pname, {})
                path_founds.append(res.get("path_found", False))
                successes.append(res.get("success", False))
                collisions.append(res.get("collision", False))
                if res.get("path_found"):
                    lengths.append(res.get("path_length", 0.0))
                    smoothness_vals.append(res.get("smoothness", 0.0))
                    if res.get("path_length_ratio") is not None:
                        ratios.append(res["path_length_ratio"])
                times.append(res.get("planning_time_ms", 0.0))

            n = len(successes)
            per_planner_agg[pname] = {
                "num_scenes": n,
                "success_rate": round(sum(successes) / max(1, n), 4),
                "collision_rate": round(sum(collisions) / max(1, n), 4),
                "path_found_rate": round(sum(path_founds) / max(1, n), 4),
                "mean_path_length": round(float(np.mean(lengths)), 2) if lengths else None,
                "mean_path_length_ratio": round(float(np.mean(ratios)), 4) if ratios else None,
                "mean_smoothness": round(float(np.mean(smoothness_vals)), 4) if smoothness_vals else None,
                "mean_planning_time_ms": round(float(np.mean(times)), 2) if times else None,
            }

        elapsed_var = time.time() - t0_var
        variant_summary = {
            "variant": variant,
            "num_scenes": len(valid_scene_ids),
            "planners": per_planner_agg,
            "wall_time_s": round(elapsed_var, 1),
        }
        all_summaries[variant] = variant_summary

        # Save per-variant summary
        write_json(output_dir / "eval" / variant / "summary.json", variant_summary)

        # Print summary line
        for pname in planner_names:
            agg = per_planner_agg[pname]
            label = PLANNER_LABELS.get(pname, pname)
            print(f"  {label:20s}: success={agg['success_rate']:.2f}  "
                  f"collision={agg['collision_rate']:.2f}  "
                  f"ratio={agg.get('mean_path_length_ratio', 'N/A')}  "
                  f"time={agg.get('mean_planning_time_ms', 'N/A')}ms")

    # ── Save overall summary ──
    overall = {
        "seg_model": args.seg_model,
        "num_test_scenes": len(valid_scene_ids),
        "num_variants": len(eval_variants),
        "planners": planner_names,
        "variants": all_summaries,
        "timestamp": datetime.now().isoformat(),
    }
    write_json(output_dir / "summary.json", overall)
    print(f"\nDone. Results saved to {output_dir}")


if __name__ == "__main__":
    main()
