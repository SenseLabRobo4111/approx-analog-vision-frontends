from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from approx_nav.navigation import run_sequential_navigation  # noqa: E402
from approx_nav.planning.offline import DEFAULT_PHASE7_VARIANTS  # noqa: E402
from approx_nav.utils.io import resolve_path  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run continuous sequential navigation episodes in Habitat-Sim."
    )
    parser.add_argument(
        "--episodes-root",
        type=Path,
        default=Path("data/habitat_episodes/replica_cad"),
        help="Root directory containing per-scene continuous episode exports.",
    )
    parser.add_argument(
        "--phase5-run-dir",
        type=Path,
        required=True,
        help="Phase 5 run directory containing a trained checkpoint.",
    )
    parser.add_argument(
        "--variants",
        nargs="*",
        default=["clean", *DEFAULT_PHASE7_VARIANTS, "q4_rn0p01"],
        help="Input front-end variants evaluated during sequential navigation.",
    )
    parser.add_argument(
        "--scene-ids",
        nargs="*",
        default=None,
        help="Optional subset of scene ids to evaluate.",
    )
    parser.add_argument(
        "--episode-ids",
        nargs="*",
        default=None,
        help="Optional explicit episode ids (for example episode_000000).",
    )
    parser.add_argument(
        "--limit-scenes",
        type=int,
        default=None,
        help="Optional cap on the number of scenes evaluated.",
    )
    parser.add_argument(
        "--limit-episodes-per-scene",
        type=int,
        default=None,
        help="Optional cap on the number of episodes evaluated per scene.",
    )
    parser.add_argument(
        "--lookahead-m",
        type=float,
        default=1.0,
        help="Teacher-route lookahead distance used to define the local subgoal.",
    )
    parser.add_argument(
        "--success-radius-m",
        type=float,
        default=0.75,
        help="Goal-distance threshold used to mark an episode successful.",
    )
    parser.add_argument(
        "--max-steps-multiplier",
        type=float,
        default=3.0,
        help="Episode timeout multiplier relative to the reference path length.",
    )
    parser.add_argument(
        "--forward-step-m",
        type=float,
        default=0.25,
        help="Habitat move_forward step length in meters.",
    )
    parser.add_argument(
        "--turn-angle-deg",
        type=float,
        default=10.0,
        help="Habitat turn_left/turn_right angle in degrees.",
    )
    parser.add_argument("--grid-height", type=int, default=80, help="Local planning grid height.")
    parser.add_argument("--grid-width", type=int, default=80, help="Local planning grid width.")
    parser.add_argument(
        "--lateral-extent-m",
        type=float,
        default=4.0,
        help="Half-width of the egocentric local planning window.",
    )
    parser.add_argument(
        "--forward-extent-m",
        type=float,
        default=8.0,
        help="Forward range of the egocentric local planning window.",
    )
    parser.add_argument(
        "--obstacle-inflation-iters",
        type=int,
        default=0,
        help="Binary dilation iterations applied to the predicted occupancy map.",
    )
    parser.add_argument(
        "--use-cost-map",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use a distance-transform cost map instead of uniform A* costs.",
    )
    parser.add_argument(
        "--obstacle-cost-weight",
        type=float,
        default=2.0,
        help="Additional penalty applied near obstacles when --use-cost-map is enabled.",
    )
    parser.add_argument(
        "--endpoint-snap-radius",
        type=int,
        default=8,
        help="Maximum Manhattan radius used to snap blocked local endpoints to free cells.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/sequential_nav"),
        help="Root directory used for sequential navigation results.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional explicit output run directory name.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Execution device. 'auto' prefers CUDA when available.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Base seed used for online front-end noise generation.",
    )
    parser.add_argument(
        "--save-visualizations",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save optional per-step and debug visualizations in addition to the final top-down planning card.",
    )
    parser.add_argument(
        "--max-visualization-steps-per-episode",
        type=int,
        default=32,
        help="Optional cap on saved visualization count per episode.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing sequential navigation run directory.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_dir = Path.cwd()
    summary = run_sequential_navigation(
        episodes_root=resolve_path(args.episodes_root, base_dir),
        phase5_run_dir=resolve_path(args.phase5_run_dir, base_dir),
        variant_names=args.variants,
        scene_ids=args.scene_ids,
        episode_ids=args.episode_ids,
        limit_scenes=args.limit_scenes,
        limit_episodes_per_scene=args.limit_episodes_per_scene,
        lookahead_m=args.lookahead_m,
        success_radius_m=args.success_radius_m,
        max_steps_multiplier=args.max_steps_multiplier,
        forward_step_m=args.forward_step_m,
        turn_angle_deg=args.turn_angle_deg,
        grid_shape=(args.grid_height, args.grid_width),
        lateral_extent_m=args.lateral_extent_m,
        forward_extent_m=args.forward_extent_m,
        obstacle_inflation_iters=args.obstacle_inflation_iters,
        use_cost_map=args.use_cost_map,
        obstacle_cost_weight=args.obstacle_cost_weight,
        endpoint_snap_radius=args.endpoint_snap_radius,
        output_dir=resolve_path(args.output_dir, base_dir),
        run_name=args.run_name,
        device=args.device,
        seed=args.seed,
        save_visualizations=args.save_visualizations,
        max_visualization_steps_per_episode=args.max_visualization_steps_per_episode,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
