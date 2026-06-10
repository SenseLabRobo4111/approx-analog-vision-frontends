from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from approx_nav.navigation import (  # noqa: E402
    ObserverCameraConfig,
    RosBridgeConfig,
    run_ros2_navigation_bridge,
)
from approx_nav.utils.io import resolve_path  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run sequential Habitat navigation while publishing ROS 2 topics for RViz."
    )
    parser.add_argument(
        "--episodes-root",
        type=Path,
        default=Path("data/habitat_episodes/replica_cad"),
        help="Root directory containing continuous navigation episodes.",
    )
    parser.add_argument(
        "--phase5-run-dir",
        type=Path,
        required=True,
        help="Phase 5 run directory containing the trained checkpoint.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="q4",
        help="Front-end variant to run online during navigation.",
    )
    parser.add_argument(
        "--scene-id",
        type=str,
        default=None,
        help="Optional scene id to select a single episode.",
    )
    parser.add_argument(
        "--episode-id",
        type=str,
        default=None,
        help="Optional episode id to select a single episode.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/ros_bridge"),
        help="Root directory for bridge outputs.",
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
    parser.add_argument("--seed", type=int, default=7, help="Base seed for online noise generation.")
    parser.add_argument("--forward-step-m", type=float, default=0.25, help="Forward action step length.")
    parser.add_argument("--turn-angle-deg", type=float, default=10.0, help="Turn action angle.")
    parser.add_argument("--lookahead-m", type=float, default=1.0, help="Teacher lookahead distance.")
    parser.add_argument("--success-radius-m", type=float, default=0.75, help="Success threshold.")
    parser.add_argument(
        "--max-steps-multiplier",
        type=float,
        default=3.0,
        help="Episode timeout multiplier relative to path length.",
    )
    parser.add_argument("--grid-height", type=int, default=80, help="Local planning grid height.")
    parser.add_argument("--grid-width", type=int, default=80, help="Local planning grid width.")
    parser.add_argument("--lateral-extent-m", type=float, default=4.0, help="Local planner half-width.")
    parser.add_argument("--forward-extent-m", type=float, default=8.0, help="Local planner forward range.")
    parser.add_argument(
        "--obstacle-inflation-iters",
        type=int,
        default=0,
        help="Obstacle dilation iterations used by the planner.",
    )
    parser.add_argument(
        "--use-cost-map",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use a distance-transform cost map during A* planning.",
    )
    parser.add_argument(
        "--obstacle-cost-weight",
        type=float,
        default=2.0,
        help="Additional penalty near obstacles when cost map is enabled.",
    )
    parser.add_argument(
        "--endpoint-snap-radius",
        type=int,
        default=8,
        help="Maximum local endpoint snapping radius in cells.",
    )
    parser.add_argument(
        "--topic-prefix",
        type=str,
        default="/approx_nav",
        help="ROS 2 topic prefix used for all published topics.",
    )
    parser.add_argument("--node-name", type=str, default="approx_nav_bridge", help="ROS 2 node name.")
    parser.add_argument("--map-frame", type=str, default="map", help="Global RViz frame id.")
    parser.add_argument("--base-frame", type=str, default="base_link", help="Robot base frame id.")
    parser.add_argument("--camera-frame", type=str, default="camera_link", help="First-person camera frame id.")
    parser.add_argument("--observer-frame", type=str, default="observer_link", help="Observer camera frame id.")
    parser.add_argument(
        "--publish-rate-hz",
        type=float,
        default=4.0,
        help="How quickly bridge messages are published while the episode runs.",
    )
    parser.add_argument(
        "--pointcloud-stride",
        type=int,
        default=4,
        help="Pixel stride used when converting depth into a point cloud.",
    )
    parser.add_argument("--observer-width", type=int, default=640, help="Observer camera width.")
    parser.add_argument("--observer-height", type=int, default=360, help="Observer camera height.")
    parser.add_argument("--observer-hfov-deg", type=float, default=90.0, help="Observer camera HFOV.")
    parser.add_argument(
        "--observer-position",
        nargs=3,
        type=float,
        default=(0.0, 1.15, 1.45),
        metavar=("X", "Y", "Z"),
        help="Observer camera position in the robot local frame.",
    )
    parser.add_argument(
        "--observer-orientation-rpy-deg",
        nargs=3,
        type=float,
        default=(-18.0, 0.0, 0.0),
        metavar=("ROLL", "PITCH", "YAW"),
        help="Observer camera orientation in local-frame degrees.",
    )
    parser.add_argument(
        "--observer-video-fps",
        type=float,
        default=10.0,
        help="FPS used when saving the observer camera mp4.",
    )
    parser.add_argument(
        "--ros-distro",
        type=str,
        default=None,
        help="Optional ROS 2 distro name when auto-detecting /opt/ros/<distro>.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing run directory.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_dir = Path.cwd()
    summary = run_ros2_navigation_bridge(
        episodes_root=resolve_path(args.episodes_root, base_dir),
        phase5_run_dir=resolve_path(args.phase5_run_dir, base_dir),
        variant_name=args.variant,
        output_dir=resolve_path(args.output_dir, base_dir),
        run_name=args.run_name,
        scene_id=args.scene_id,
        episode_id=args.episode_id,
        device=args.device,
        seed=args.seed,
        forward_step_m=args.forward_step_m,
        turn_angle_deg=args.turn_angle_deg,
        lookahead_m=args.lookahead_m,
        success_radius_m=args.success_radius_m,
        max_steps_multiplier=args.max_steps_multiplier,
        grid_shape=(args.grid_height, args.grid_width),
        lateral_extent_m=args.lateral_extent_m,
        forward_extent_m=args.forward_extent_m,
        obstacle_inflation_iters=args.obstacle_inflation_iters,
        use_cost_map=args.use_cost_map,
        obstacle_cost_weight=args.obstacle_cost_weight,
        endpoint_snap_radius=args.endpoint_snap_radius,
        ros_bridge_config=RosBridgeConfig(
            node_name=args.node_name,
            ros_distro=args.ros_distro,
            topic_prefix=args.topic_prefix,
            map_frame=args.map_frame,
            base_frame=args.base_frame,
            camera_frame=args.camera_frame,
            observer_frame=args.observer_frame,
            publish_rate_hz=args.publish_rate_hz,
            pointcloud_stride=args.pointcloud_stride,
            observer_video_fps=args.observer_video_fps,
        ),
        observer_camera=ObserverCameraConfig(
            width=args.observer_width,
            height=args.observer_height,
            hfov_deg=args.observer_hfov_deg,
            position_xyz=tuple(float(value) for value in args.observer_position),
            orientation_rpy_deg=tuple(float(value) for value in args.observer_orientation_rpy_deg),
        ),
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
