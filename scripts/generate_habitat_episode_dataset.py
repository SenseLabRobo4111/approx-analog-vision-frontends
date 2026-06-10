from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from approx_nav.habitat import generate_episode_dataset  # noqa: E402
from approx_nav.utils.io import load_yaml  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate continuous Habitat-Sim navigation episodes with reference trajectories."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/navigation/replica_cad_episode_default.yaml"),
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "--scene-id",
        type=str,
        default=None,
        help="Optional override for dataset.scene_id.",
    )
    parser.add_argument(
        "--scene-ids",
        nargs="*",
        default=None,
        help="Optional explicit list of scene ids. Overrides --scene-id when provided.",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=None,
        help="Optional override for sampling.num_episodes.",
    )
    parser.add_argument(
        "--min-geodesic-distance-m",
        type=float,
        default=None,
        help="Optional override for sampling.min_geodesic_distance_m.",
    )
    parser.add_argument(
        "--max-geodesic-distance-m",
        type=float,
        default=None,
        help="Optional override for sampling.max_geodesic_distance_m.",
    )
    parser.add_argument(
        "--reference-path-step-m",
        type=float,
        default=None,
        help="Optional override for sampling.reference_path_step_m.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional override for output.dataset_root.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional override for sampling.seed.",
    )
    return parser.parse_args()


def apply_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    updated = deepcopy(config)
    if args.num_episodes is not None:
        updated["sampling"]["num_episodes"] = args.num_episodes
    if args.min_geodesic_distance_m is not None:
        updated["sampling"]["min_geodesic_distance_m"] = args.min_geodesic_distance_m
    if args.max_geodesic_distance_m is not None:
        updated["sampling"]["max_geodesic_distance_m"] = args.max_geodesic_distance_m
    if args.reference_path_step_m is not None:
        updated["sampling"]["reference_path_step_m"] = args.reference_path_step_m
    if args.output_dir is not None:
        updated["output"]["dataset_root"] = args.output_dir
    if args.seed is not None:
        updated["sampling"]["seed"] = args.seed
    if args.scene_id is not None:
        updated["dataset"]["scene_id"] = args.scene_id
    return updated


def main() -> int:
    args = parse_args()
    base_config = apply_overrides(load_yaml(args.config), args)
    scene_ids = args.scene_ids or [base_config["dataset"]["scene_id"]]

    summaries: list[dict[str, Any]] = []
    for scene_id in scene_ids:
        scene_config = deepcopy(base_config)
        scene_config["dataset"]["scene_id"] = scene_id
        summaries.append(
            generate_episode_dataset(scene_config, base_dir=Path.cwd(), config_path=args.config)
        )

    payload = {"episodes": summaries}
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
