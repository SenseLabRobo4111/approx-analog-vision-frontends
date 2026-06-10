from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from approx_nav.frontend import (  # noqa: E402
    SUPPORTED_QUANTIZATION_BITS,
    ApproxFrontEndConfig,
    default_variant_name,
    emulate_scene_dataset,
)
from approx_nav.frontend.emulator import has_existing_scene_outputs, scene_output_dir  # noqa: E402
from approx_nav.utils.io import ensure_dir, resolve_path  # noqa: E402


def default_num_workers() -> int:
    return max(1, os.cpu_count() or 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate degraded RGB datasets with the approximate vision front-end emulator."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/habitat/replica_cad"),
        help="Root directory that contains per-scene Habitat outputs.",
    )
    parser.add_argument(
        "--scene-ids",
        nargs="*",
        default=None,
        help="Optional explicit list of scene ids to process.",
    )
    parser.add_argument(
        "--limit-scenes",
        type=int,
        default=None,
        help="Optional cap on the number of scenes to process.",
    )
    parser.add_argument(
        "--limit-frames",
        type=int,
        default=None,
        help="Optional cap on the number of frames processed per scene.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=None,
        help="Optional separate root for emulated outputs. Defaults to <scene>/approx_frontend/<variant>.",
    )
    parser.add_argument(
        "--output-subdir",
        type=str,
        default="approx_frontend",
        help="Subdirectory name used when output-root is not provided.",
    )
    parser.add_argument(
        "--variant-name",
        type=str,
        default=None,
        help="Optional explicit variant name. Defaults to a name derived from the emulator config.",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=4,
        choices=SUPPORTED_QUANTIZATION_BITS,
        help="Quantization bit-depth for the emulator.",
    )
    parser.add_argument(
        "--read-noise-std",
        type=float,
        default=0.0,
        help="Additive Gaussian read-noise standard deviation in normalized RGB units.",
    )
    parser.add_argument(
        "--gain",
        type=float,
        default=1.0,
        help="Global multiplicative gain applied before clipping and quantization.",
    )
    parser.add_argument(
        "--offset",
        type=float,
        default=0.0,
        help="Global additive offset in normalized RGB units.",
    )
    parser.add_argument(
        "--clip-min",
        type=float,
        default=0.0,
        help="Lower clipping bound in normalized RGB units.",
    )
    parser.add_argument(
        "--clip-max",
        type=float,
        default=1.0,
        help="Upper clipping bound in normalized RGB units.",
    )
    parser.add_argument(
        "--fpn-column-std",
        type=float,
        default=0.0,
        help="Column-level fixed-pattern noise std in normalized RGB units.",
    )
    parser.add_argument(
        "--fpn-pixel-std",
        type=float,
        default=0.0,
        help="Pixel-level fixed-pattern noise std in normalized RGB units.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Base seed used to derive deterministic per-frame noise samples.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip scenes whose emulator outputs already exist.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite emulator outputs for scenes that were already processed.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=default_num_workers(),
        help="Number of worker processes. Defaults to all logical CPU cores.",
    )
    return parser.parse_args()


def resolve_scene_dirs(
    dataset_root: Path,
    scene_ids: list[str] | None,
    limit_scenes: int | None,
) -> list[Path]:
    if scene_ids:
        candidates = [dataset_root / scene_id for scene_id in scene_ids]
    else:
        candidates = [
            path
            for path in sorted(dataset_root.iterdir())
            if path.is_dir() and (path / "frames.jsonl").exists()
        ]

    scene_dirs = [path.resolve() for path in candidates if (path / "frames.jsonl").exists()]
    if limit_scenes is not None:
        scene_dirs = scene_dirs[:limit_scenes]
    return scene_dirs


def resolve_num_workers(requested_workers: int, num_scenes: int) -> int:
    return max(1, min(requested_workers, num_scenes if num_scenes > 0 else 1))


def process_scene(
    scene_dir: str,
    config_dict: dict[str, object],
    output_root: str | None,
    output_subdir: str,
    variant_name: str | None,
    limit_frames: int | None,
) -> dict[str, object]:
    return emulate_scene_dataset(
        scene_dir=scene_dir,
        config=ApproxFrontEndConfig(**config_dict),
        output_root=output_root,
        output_subdir=output_subdir,
        variant_name=variant_name,
        limit_frames=limit_frames,
    )


def main() -> int:
    args = parse_args()
    base_dir = Path.cwd()
    dataset_root = resolve_path(args.dataset_root, base_dir)
    output_root = None if args.output_root is None else resolve_path(args.output_root, base_dir)

    config = ApproxFrontEndConfig(
        quantization_bits=args.bits,
        read_noise_std=args.read_noise_std,
        gain=args.gain,
        offset=args.offset,
        clip_min=args.clip_min,
        clip_max=args.clip_max,
        fpn_column_std=args.fpn_column_std,
        fpn_pixel_std=args.fpn_pixel_std,
        seed=args.seed,
    )
    variant_name = default_variant_name(config) if args.variant_name is None else args.variant_name

    scene_dirs = resolve_scene_dirs(dataset_root, args.scene_ids, args.limit_scenes)
    if not scene_dirs:
        raise FileNotFoundError(f"No scene directories with frames.jsonl were found under {dataset_root}.")
    num_workers = resolve_num_workers(args.num_workers, len(scene_dirs))

    log_dir = ensure_dir(base_dir / "outputs" / "logs")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = log_dir / f"phase4_emulator_{variant_name}_{timestamp}.jsonl"

    run_summary = {
        "dataset_root": str(dataset_root),
        "num_scenes_requested": len(scene_dirs),
        "limit_frames": args.limit_frames,
        "output_root": None if output_root is None else str(output_root),
        "output_subdir": args.output_subdir,
        "variant_name": variant_name,
        "num_workers": num_workers,
        "emulator_config": config.to_dict(),
        "summary_path": str(summary_path),
    }
    print(json.dumps(run_summary, indent=2))

    counts = {"completed": 0, "skipped": 0, "failed": 0}
    pending_scene_dirs: list[Path] = []

    with summary_path.open("w", encoding="utf-8") as summary_file:
        for scene_dir in tqdm(scene_dirs, desc="Scenes"):
            output_dir = scene_output_dir(
                scene_dir=scene_dir,
                variant_name=variant_name,
                output_root=output_root,
                output_subdir=args.output_subdir,
            )
            outputs_exist = has_existing_scene_outputs(output_dir)
            if outputs_exist and args.skip_existing:
                counts["skipped"] += 1
                summary_file.write(
                    json.dumps(
                        {
                            "scene_id": scene_dir.name,
                            "status": "skipped",
                            "reason": "emulator outputs already exist",
                            "output_dir": str(output_dir),
                            "variant_name": variant_name,
                        }
                    )
                )
                summary_file.write("\n")
                summary_file.flush()
                continue

            if outputs_exist and not args.overwrite:
                counts["failed"] += 1
                summary_file.write(
                    json.dumps(
                        {
                            "scene_id": scene_dir.name,
                            "status": "failed",
                            "reason": "emulator outputs already exist; use --skip-existing or --overwrite",
                            "output_dir": str(output_dir),
                            "variant_name": variant_name,
                        }
                    )
                )
                summary_file.write("\n")
                summary_file.flush()
                continue

            pending_scene_dirs.append(scene_dir)

        output_root_str = None if output_root is None else str(output_root)
        config_dict = config.to_dict()

        if num_workers == 1:
            iterator = tqdm(pending_scene_dirs, desc="Emulating scenes", total=len(pending_scene_dirs))
            for scene_dir in iterator:
                output_dir = scene_output_dir(
                    scene_dir=scene_dir,
                    variant_name=variant_name,
                    output_root=output_root,
                    output_subdir=args.output_subdir,
                )
                try:
                    result = process_scene(
                        scene_dir=str(scene_dir),
                        config_dict=config_dict,
                        output_root=output_root_str,
                        output_subdir=args.output_subdir,
                        variant_name=variant_name,
                        limit_frames=args.limit_frames,
                    )
                    counts["completed"] += 1
                    summary_file.write(json.dumps({"scene_id": scene_dir.name, "status": "completed", **result}))
                    summary_file.write("\n")
                    summary_file.flush()
                except Exception as exc:  # pragma: no cover - batch bookkeeping
                    counts["failed"] += 1
                    summary_file.write(
                        json.dumps(
                            {
                                "scene_id": scene_dir.name,
                                "status": "failed",
                                "error": repr(exc),
                                "output_dir": str(output_dir),
                                "variant_name": variant_name,
                            }
                        )
                    )
                    summary_file.write("\n")
                    summary_file.flush()
        else:
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                future_to_scene = {
                    executor.submit(
                        process_scene,
                        scene_dir=str(scene_dir),
                        config_dict=config_dict,
                        output_root=output_root_str,
                        output_subdir=args.output_subdir,
                        variant_name=variant_name,
                        limit_frames=args.limit_frames,
                    ): scene_dir
                    for scene_dir in pending_scene_dirs
                }

                progress = tqdm(
                    as_completed(future_to_scene),
                    desc=f"Emulating scenes ({num_workers} workers)",
                    total=len(future_to_scene),
                )
                for future in progress:
                    scene_dir = future_to_scene[future]
                    output_dir = scene_output_dir(
                        scene_dir=scene_dir,
                        variant_name=variant_name,
                        output_root=output_root,
                        output_subdir=args.output_subdir,
                    )
                    try:
                        result = future.result()
                        counts["completed"] += 1
                        summary_file.write(
                            json.dumps({"scene_id": scene_dir.name, "status": "completed", **result})
                        )
                        summary_file.write("\n")
                        summary_file.flush()
                    except Exception as exc:  # pragma: no cover - batch bookkeeping
                        counts["failed"] += 1
                        summary_file.write(
                            json.dumps(
                                {
                                    "scene_id": scene_dir.name,
                                    "status": "failed",
                                    "error": repr(exc),
                                    "output_dir": str(output_dir),
                                    "variant_name": variant_name,
                                }
                            )
                        )
                        summary_file.write("\n")
                        summary_file.flush()

    print(json.dumps({"counts": counts, "summary_path": str(summary_path)}, indent=2))
    return 0 if counts["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
