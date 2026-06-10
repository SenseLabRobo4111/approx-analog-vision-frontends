from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from approx_nav.habitat import generate_dataset
from approx_nav.utils.io import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a simple Habitat-Sim dataset with RGB, depth, semantics, and poses."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data_gen/replica_cad_default.yaml"),
        help="Path to the YAML config file.",
    )
    parser.add_argument("--scene-id", type=str, default=None, help="Optional override for dataset.scene_id.")
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Optional override for sampling.num_samples.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional override for output.dataset_root.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional override for sampling.seed.")
    return parser.parse_args()


def apply_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    if args.scene_id is not None:
        config["dataset"]["scene_id"] = args.scene_id
    if args.num_samples is not None:
        config["sampling"]["num_samples"] = args.num_samples
    if args.output_dir is not None:
        config["output"]["dataset_root"] = args.output_dir
    if args.seed is not None:
        config["sampling"]["seed"] = args.seed
    return config


def main() -> int:
    args = parse_args()
    config = apply_overrides(load_yaml(args.config), args)
    summary = generate_dataset(config, base_dir=Path.cwd(), config_path=args.config)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
