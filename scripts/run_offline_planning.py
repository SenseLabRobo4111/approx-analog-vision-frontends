from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from approx_nav.planning import DEFAULT_PHASE7_VARIANTS, evaluate_phase5_run_planning  # noqa: E402
from approx_nav.utils.io import resolve_path  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run deterministic offline occupancy-grid planning over Phase 5 predictions."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/habitat/replica_cad"),
        help="Root directory with scene folders and free-space labels.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Phase 5 run directory containing eval summaries and saved predictions.",
    )
    parser.add_argument(
        "--variants",
        nargs="*",
        default=list(DEFAULT_PHASE7_VARIANTS),
        help="Variants to evaluate. Defaults to the main quantization sweep.",
    )
    parser.add_argument(
        "--scene-ids",
        nargs="*",
        default=None,
        help="Optional subset of scene ids to evaluate.",
    )
    parser.add_argument(
        "--limit-scenes",
        type=int,
        default=None,
        help="Optional cap on the number of scenes evaluated.",
    )
    parser.add_argument(
        "--limit-frames-per-scene",
        type=int,
        default=None,
        help="Optional cap on the number of frames evaluated per scene.",
    )
    parser.add_argument("--grid-height", type=int, default=80, help="Planning grid height.")
    parser.add_argument("--grid-width", type=int, default=80, help="Planning grid width.")
    parser.add_argument(
        "--free-threshold",
        type=float,
        default=0.5,
        help="Minimum free-space fraction required to mark a grid cell traversable.",
    )
    parser.add_argument(
        "--obstacle-inflation-iters",
        type=int,
        default=0,
        help="Binary dilation iterations applied to occupied cells.",
    )
    parser.add_argument(
        "--use-cost-map",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use a simple obstacle-distance cost map instead of uniform-cost free cells.",
    )
    parser.add_argument(
        "--obstacle-cost-weight",
        type=float,
        default=2.0,
        help="Additional penalty applied near obstacles when --use-cost-map is enabled.",
    )
    parser.add_argument(
        "--start-bottom-fraction",
        type=float,
        default=0.25,
        help="Prefer a deterministic bottom-center free start within this fraction of BEV rows.",
    )
    parser.add_argument(
        "--goal-progress-fraction",
        type=float,
        default=0.12,
        help="Goal is chosen this short-horizon fraction ahead of the start when available.",
    )
    parser.add_argument(
        "--min-progress-fraction",
        type=float,
        default=0.05,
        help="Minimum forward progress required before falling back to the furthest reachable goal.",
    )
    parser.add_argument(
        "--endpoint-snap-radius",
        type=int,
        default=8,
        help="Maximum Manhattan radius used to snap blocked start/goal cells to the nearest predicted free cell.",
    )
    parser.add_argument(
        "--output-subdir",
        type=str,
        default="planning",
        help="Subdirectory created inside the run directory.",
    )
    parser.add_argument(
        "--save-visualizations",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save planning panels, occupancy maps, and path overlays.",
    )
    parser.add_argument(
        "--max-visualizations-per-variant",
        type=int,
        default=None,
        help="Optional cap on saved visualization count per variant.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_dir = Path.cwd()
    summary = evaluate_phase5_run_planning(
        dataset_root=resolve_path(args.dataset_root, base_dir),
        run_dir=resolve_path(args.run_dir, base_dir),
        variant_names=args.variants,
        scene_ids=args.scene_ids,
        limit_scenes=args.limit_scenes,
        limit_frames_per_scene=args.limit_frames_per_scene,
        grid_shape=(args.grid_height, args.grid_width),
        free_threshold=args.free_threshold,
        obstacle_inflation_iters=args.obstacle_inflation_iters,
        use_cost_map=args.use_cost_map,
        obstacle_cost_weight=args.obstacle_cost_weight,
        start_bottom_fraction=args.start_bottom_fraction,
        goal_progress_fraction=args.goal_progress_fraction,
        min_progress_fraction=args.min_progress_fraction,
        endpoint_snap_radius=args.endpoint_snap_radius,
        output_subdir=args.output_subdir,
        save_visualizations=args.save_visualizations,
        max_visualizations_per_variant=args.max_visualizations_per_variant,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
