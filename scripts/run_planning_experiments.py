"""Run episode-level planning experiments.

For each seg model checkpoint × degradation variant × episode:
  1. Accumulate a global occupancy map from perception predictions
  2. Run all 10 planners on the accumulated map
  3. Evaluate against GT
  4. Save professional visualizations and metrics

Usage:
    python scripts/run_planning_experiments.py \
        --seg-model fastscnn \
        --seg-run-dir outputs/phase5/seg_degradation_fastscnn \
        --episodes-root data/habitat_episodes/replica_cad_long_full
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from approx_nav.perception import build_model  # noqa: E402
from approx_nav.perception.data import normalize_variant_name  # noqa: E402
from approx_nav.planning.episode_planning import evaluate_episode  # noqa: E402
from approx_nav.planning.planners import AVAILABLE_PLANNERS, PLANNER_LABELS  # noqa: E402
from approx_nav.planning.viz import render_all_planners_grid, render_planning_figure  # noqa: E402
from approx_nav.utils.io import ensure_dir, write_json, write_jsonl  # noqa: E402

ALL_VARIANTS = [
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Episode-level planning experiments")
    parser.add_argument("--seg-model", type=str, required=True, help="Seg model name")
    parser.add_argument("--seg-run-dir", type=Path, required=True, help="Phase 5 seg run dir with checkpoint")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/habitat/replica_cad"))
    parser.add_argument("--episodes-root", type=Path, default=Path("data/habitat_episodes/replica_cad_long_full"))
    parser.add_argument("--variants", nargs="*", default=ALL_VARIANTS)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/planning"))
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--limit-scenes", type=int, default=None)
    parser.add_argument("--limit-episodes", type=int, default=None)
    parser.add_argument("--save-viz", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-viz-per-variant", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda":
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_seg_model(run_dir: Path, model_name: str, device: torch.device):
    """Load seg model and config from a Phase 5 run."""
    config_path = run_dir / "config.json"
    with open(config_path) as f:
        config = json.load(f)

    checkpoint_path = run_dir / f"{model_name}_best.pt"
    model = build_model(model_name).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    image_size = (config["image_height"], config["image_width"])
    threshold = config["decision_threshold"]
    return model, image_size, threshold


def discover_episodes(episodes_root: Path, limit_scenes: int | None, limit_episodes: int | None):
    """Discover all episodes under the episodes root."""
    episodes = []
    scene_dirs = sorted(d for d in episodes_root.iterdir() if d.is_dir())
    if limit_scenes:
        scene_dirs = scene_dirs[:limit_scenes]

    for scene_dir in scene_dirs:
        jsonl_path = scene_dir / "episodes.jsonl"
        if not jsonl_path.exists():
            continue
        with open(jsonl_path) as f:
            scene_episodes = [json.loads(line) for line in f if line.strip()]
        if limit_episodes:
            scene_episodes = scene_episodes[:limit_episodes]
        for ep in scene_episodes:
            ep_dir = scene_dir / ep["episode_id"]
            if ep_dir.is_dir():
                episodes.append((scene_dir.name, ep["episode_id"], ep_dir))
    return episodes


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)
    print(f"Device: {device}")

    # Load model
    model, image_size, threshold = load_seg_model(args.seg_run_dir, args.seg_model, device)
    print(f"Loaded model: {args.seg_model} from {args.seg_run_dir}")

    # Discover episodes
    episodes = discover_episodes(args.episodes_root, args.limit_scenes, args.limit_episodes)
    print(f"Found {len(episodes)} episodes")

    # Output directory
    run_name = args.run_name or f"planning_{args.seg_model}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = ensure_dir(args.output_dir / run_name)
    if run_dir.exists() and not args.overwrite:
        # Check if it has contents
        pass

    # Save config
    write_json(run_dir / "config.json", {
        "seg_model": args.seg_model,
        "seg_run_dir": str(args.seg_run_dir),
        "dataset_root": str(args.dataset_root),
        "episodes_root": str(args.episodes_root),
        "variants": args.variants,
        "device": str(device),
        "num_episodes": len(episodes),
    })

    variants = [normalize_variant_name(v) for v in args.variants]
    all_records = []

    for vi, variant in enumerate(variants):
        print(f"\n{'='*60}")
        print(f"Variant [{vi+1}/{len(variants)}]: {variant}")
        print(f"{'='*60}")

        variant_dir = ensure_dir(run_dir / variant)
        viz_dir = ensure_dir(variant_dir / "viz") if args.save_viz else None
        variant_records = []
        viz_count = 0

        for ei, (scene_id, episode_id, ep_dir) in enumerate(episodes):
            print(f"  Episode [{ei+1}/{len(episodes)}]: {scene_id}/{episode_id} ...", end=" ", flush=True)
            t0 = time.time()

            result = evaluate_episode(
                episode_dir=ep_dir,
                dataset_root=args.dataset_root,
                seg_model=model,
                seg_model_name=args.seg_model,
                device=device,
                image_size=image_size,
                threshold=threshold,
                variant_name=variant,
                planners=AVAILABLE_PLANNERS,
            )
            elapsed = time.time() - t0

            if result["status"] != "evaluated":
                print(f"SKIP ({result['status']}) [{elapsed:.1f}s]")
                continue

            # Extract metrics for CSV
            for pname, pr in result["planner_results"].items():
                record = {
                    "variant": variant,
                    "scene_id": scene_id,
                    "episode_id": episode_id,
                    "planner": pname,
                    "geodesic_distance_m": result["geodesic_distance_m"],
                    "num_frames": result["num_frames"],
                    "path_found": pr["path_found"],
                    "collision": pr["collision"],
                    "success": pr["success"],
                    "gt_path_length": pr["gt_path_length"],
                    "pred_path_length": pr["pred_path_length"],
                    "path_length_ratio": pr["path_length_ratio"],
                    "smoothness": pr["smoothness"],
                }
                variant_records.append(record)
                all_records.append(record)

            # Visualization
            if viz_dir and viz_count < args.max_viz_per_variant:
                viz_path = viz_dir / f"{scene_id}_{episode_id}_grid.png"
                render_all_planners_grid(
                    gt_occupancy=result["gt_occupancy"],
                    pred_occupancy=result["pred_occupancy"],
                    pred_cost_map=result["pred_cost_map"],
                    gt_observed=result["gt_observed"],
                    pred_observed=result["pred_observed"],
                    start_cell=result["start_cell"],
                    goal_cell=result["goal_cell"],
                    gt_ref_cells=result["gt_ref_cells"],
                    planner_results=result["planner_results"],
                    episode_id=f"{scene_id}/{episode_id}",
                    variant=variant,
                    output_path=str(viz_path),
                )
                viz_count += 1

            n_success = sum(1 for pr in result["planner_results"].values() if pr["success"])
            print(f"OK ({n_success}/10 success) [{elapsed:.1f}s]")

        # Variant summary
        if variant_records:
            write_jsonl(variant_dir / "records.jsonl", variant_records)
            summary = _compute_variant_summary(variant, variant_records)
            write_json(variant_dir / "summary.json", summary)

    # Write combined CSV
    if all_records:
        csv_path = run_dir / "planning_results.csv"
        fields = list(all_records[0].keys())
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(all_records)
        print(f"\nCSV: {csv_path}")

    # Overall summary
    overall = _compute_overall_summary(all_records, variants)
    write_json(run_dir / "summary.json", overall)
    print(f"\nDone! Results in {run_dir}")
    return 0


def _compute_variant_summary(variant: str, records: list[dict]) -> dict:
    summary = {"variant": variant, "planners": {}}
    planner_names = sorted(set(r["planner"] for r in records))
    for pname in planner_names:
        pr = [r for r in records if r["planner"] == pname]
        n = len(pr)
        n_found = sum(1 for r in pr if r["path_found"])
        n_collision = sum(1 for r in pr if r["collision"])
        n_success = sum(1 for r in pr if r["success"])
        ratios = [r["path_length_ratio"] for r in pr if r["path_length_ratio"] is not None]
        smooths = [r["smoothness"] for r in pr if r["smoothness"] is not None]
        summary["planners"][pname] = {
            "num_episodes": n,
            "path_found_rate": n_found / max(n, 1),
            "collision_rate": n_collision / max(n, 1),
            "success_rate": n_success / max(n, 1),
            "mean_path_length_ratio": float(np.mean(ratios)) if ratios else None,
            "mean_smoothness": float(np.mean(smooths)) if smooths else None,
        }
    return summary


def _compute_overall_summary(records: list[dict], variants: list[str]) -> dict:
    summary = {"num_records": len(records), "variants": {}}
    for variant in variants:
        vr = [r for r in records if r["variant"] == variant]
        if vr:
            summary["variants"][variant] = _compute_variant_summary(variant, vr)
    return summary


if __name__ == "__main__":
    raise SystemExit(main())
