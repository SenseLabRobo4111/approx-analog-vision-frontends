from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from tqdm import tqdm

from approx_nav.habitat import default_batch_scene_ids, generate_dataset
from approx_nav.utils.io import ensure_dir, load_yaml, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch-generate Habitat-Sim datasets for all ReplicaCAD scenes."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data_gen/replica_cad_default.yaml"),
        help="Base YAML config file used for every scene.",
    )
    parser.add_argument(
        "--scene-ids",
        nargs="*",
        default=None,
        help="Optional explicit list of scene ids. Defaults to all ReplicaCAD scenes except empty_stage.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on the number of scenes to process.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip scenes whose output directory already contains frames.jsonl.",
    )
    parser.add_argument(
        "--overwrite-scenes",
        action="store_true",
        help="Overwrite per-scene outputs when they already exist.",
    )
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


def load_base_config(args: argparse.Namespace) -> dict[str, Any]:
    config = load_yaml(args.config)
    if args.num_samples is not None:
        config["sampling"]["num_samples"] = args.num_samples
    if args.output_dir is not None:
        config["output"]["dataset_root"] = args.output_dir
    if args.seed is not None:
        config["sampling"]["seed"] = args.seed
    config["output"]["overwrite"] = bool(args.overwrite_scenes)
    return config


def scene_output_dir(config: dict[str, Any], scene_id: str, base_dir: Path) -> Path:
    dataset_root = resolve_path(config["output"]["dataset_root"], base_dir)
    return dataset_root / scene_id


def resolve_scene_ids(config: dict[str, Any], args: argparse.Namespace, base_dir: Path) -> list[str]:
    if args.scene_ids:
        scene_ids = list(args.scene_ids)
    else:
        scene_dataset_config_file = resolve_path(
            config["dataset"]["scene_dataset_config_file"], base_dir
        )
        scene_ids = default_batch_scene_ids(scene_dataset_config_file)

    if args.limit is not None:
        scene_ids = scene_ids[: args.limit]
    return scene_ids


def main() -> int:
    args = parse_args()
    base_dir = Path.cwd()
    base_config = load_base_config(args)
    scene_ids = resolve_scene_ids(base_config, args, base_dir)

    log_dir = ensure_dir(base_dir / "outputs" / "logs")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = log_dir / f"phase2_batch_{timestamp}.jsonl"

    run_summary = {
        "config": str(args.config),
        "num_scenes_requested": len(scene_ids),
        "num_samples_per_scene": int(base_config["sampling"]["num_samples"]),
        "summary_path": str(summary_path),
    }
    print(json.dumps(run_summary, indent=2))

    counts = {"completed": 0, "skipped": 0, "failed": 0}

    with summary_path.open("w", encoding="utf-8") as summary_file:
        for scene_id in tqdm(scene_ids, desc="Scenes"):
            scene_config = json.loads(json.dumps(base_config))
            scene_config["dataset"]["scene_id"] = scene_id
            output_dir = scene_output_dir(scene_config, scene_id, base_dir)

            if args.skip_existing and (output_dir / "frames.jsonl").exists():
                counts["skipped"] += 1
                summary_file.write(
                    json.dumps(
                        {
                            "scene_id": scene_id,
                            "status": "skipped",
                            "reason": "frames.jsonl already exists",
                            "output_dir": str(output_dir),
                        }
                    )
                )
                summary_file.write("\n")
                summary_file.flush()
                continue

            try:
                result = generate_dataset(scene_config, base_dir=base_dir, config_path=args.config)
                counts["completed"] += 1
                summary_file.write(json.dumps({"scene_id": scene_id, "status": "completed", **result}))
                summary_file.write("\n")
                summary_file.flush()
            except Exception as exc:  # pragma: no cover - long-running batch bookkeeping
                counts["failed"] += 1
                summary_file.write(
                    json.dumps(
                        {
                            "scene_id": scene_id,
                            "status": "failed",
                            "error": repr(exc),
                            "output_dir": str(output_dir),
                        }
                    )
                )
                summary_file.write("\n")
                summary_file.flush()

    print(json.dumps({"counts": counts, "summary_path": str(summary_path)}, indent=2))
    return 0 if counts["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
