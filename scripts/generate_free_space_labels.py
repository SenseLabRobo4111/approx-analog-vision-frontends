from __future__ import annotations
from approx_nav.utils.io import ensure_dir, resolve_path
from approx_nav.labeling.free_space import (
    DEFAULT_GEOMETRY_FILL_CONNECTIVITY_DILATION_ITERS,
    DEFAULT_GEOMETRY_FILL_HEIGHT_TOLERANCE_M,
    DEFAULT_GEOMETRY_FILL_MIN_COMPONENT_SIZE,
    DEFAULT_GEOMETRY_FILL_MIN_ROW_FRACTION,
    has_existing_scene_outputs,
    scene_output_dir,
)
from approx_nav.labeling import DEFAULT_TRAVERSABLE_CLASS_NAMES, label_scene_free_space

import argparse
import os
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def default_num_workers() -> int:
    return max(1, os.cpu_count() or 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate simple free-space masks and overlays from Habitat semantic outputs."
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
        help="Optional separate root for free-space outputs. Defaults to <scene>/free_space.",
    )
    parser.add_argument(
        "--output-subdir",
        type=str,
        default="free_space",
        help="Subdirectory name used when output-root is not provided.",
    )
    parser.add_argument(
        "--traversable-class-names",
        nargs="*",
        default=list(DEFAULT_TRAVERSABLE_CLASS_NAMES),
        help="Semantic class names that should be labeled as free space.",
    )
    parser.add_argument(
        "--include-stairs",
        action="store_true",
        help="Also label the semantic class 'stair' as free space.",
    )
    parser.add_argument(
        "--max-depth-m",
        type=float,
        default=None,
        help="Optional maximum depth threshold for retaining free-space pixels.",
    )
    parser.add_argument(
        "--overlay-alpha",
        type=float,
        default=0.35,
        help="Blend factor used when rendering the free-space overlay.",
    )
    parser.add_argument(
        "--geometry-fill",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Expand semantic free-space labels into background pixels that are depth-consistent with the scene floor.",
    )
    parser.add_argument(
        "--geometry-height-tolerance-m",
        type=float,
        default=DEFAULT_GEOMETRY_FILL_HEIGHT_TOLERANCE_M,
        help="Vertical tolerance used when promoting background pixels onto the estimated floor plane.",
    )
    parser.add_argument(
        "--geometry-min-row-fraction",
        type=float,
        default=DEFAULT_GEOMETRY_FILL_MIN_ROW_FRACTION,
        help="Only expand geometry-based free space below this fraction of image height.",
    )
    parser.add_argument(
        "--geometry-connectivity-dilation-iters",
        type=int,
        default=DEFAULT_GEOMETRY_FILL_CONNECTIVITY_DILATION_ITERS,
        help="Dilation iterations applied to semantic seeds before geometry connectivity filtering.",
    )
    parser.add_argument(
        "--geometry-min-component-size",
        type=int,
        default=DEFAULT_GEOMETRY_FILL_MIN_COMPONENT_SIZE,
        help="Minimum connected-component area retained from geometry-based expansion.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip scenes whose free-space outputs already exist.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite free-space outputs for scenes that were already processed.",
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

    scene_dirs = [path.resolve()
                  for path in candidates if (path / "frames.jsonl").exists()]
    if limit_scenes is not None:
        scene_dirs = scene_dirs[:limit_scenes]
    return scene_dirs


def resolve_num_workers(requested_workers: int, num_scenes: int) -> int:
    return max(1, min(requested_workers, num_scenes if num_scenes > 0 else 1))


def process_scene(
    scene_dir: str,
    output_root: str | None,
    output_subdir: str,
    traversable_class_names: list[str],
    max_depth_m: float | None,
    overlay_alpha: float,
    geometry_fill: bool,
    geometry_height_tolerance_m: float,
    geometry_min_row_fraction: float,
    geometry_connectivity_dilation_iters: int,
    geometry_min_component_size: int,
    limit_frames: int | None,
) -> dict[str, object]:
    return label_scene_free_space(
        scene_dir=scene_dir,
        output_root=output_root,
        output_subdir=output_subdir,
        traversable_class_names=traversable_class_names,
        max_depth_m=max_depth_m,
        overlay_alpha=overlay_alpha,
        enable_geometry_fill=geometry_fill,
        geometry_fill_height_tolerance_m=geometry_height_tolerance_m,
        geometry_fill_min_row_fraction=geometry_min_row_fraction,
        geometry_fill_connectivity_dilation_iters=geometry_connectivity_dilation_iters,
        geometry_fill_min_component_size=geometry_min_component_size,
        limit_frames=limit_frames,
    )


def main() -> int:
    args = parse_args()
    base_dir = Path.cwd()
    dataset_root = resolve_path(args.dataset_root, base_dir)
    output_root = None if args.output_root is None else resolve_path(
        args.output_root, base_dir)

    traversable_class_names = list(args.traversable_class_names)
    if args.include_stairs and "stair" not in traversable_class_names:
        traversable_class_names.append("stair")

    scene_dirs = resolve_scene_dirs(
        dataset_root, args.scene_ids, args.limit_scenes)
    if not scene_dirs:
        raise FileNotFoundError(
            f"No scene directories with frames.jsonl were found under {dataset_root}.")
    num_workers = resolve_num_workers(args.num_workers, len(scene_dirs))

    log_dir = ensure_dir(base_dir / "outputs" / "logs")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = log_dir / f"phase3_free_space_{timestamp}.jsonl"

    run_summary = {
        "dataset_root": str(dataset_root),
        "num_scenes_requested": len(scene_dirs),
        "limit_frames": args.limit_frames,
        "output_root": None if output_root is None else str(output_root),
        "output_subdir": args.output_subdir,
        "traversable_class_names": sorted({name.lower() for name in traversable_class_names}),
        "max_depth_m": args.max_depth_m,
        "overlay_alpha": args.overlay_alpha,
        "geometry_fill": args.geometry_fill,
        "geometry_height_tolerance_m": args.geometry_height_tolerance_m,
        "geometry_min_row_fraction": args.geometry_min_row_fraction,
        "geometry_connectivity_dilation_iters": args.geometry_connectivity_dilation_iters,
        "geometry_min_component_size": args.geometry_min_component_size,
        "num_workers": num_workers,
        "summary_path": str(summary_path),
    }
    print(json.dumps(run_summary, indent=2))

    counts = {"completed": 0, "skipped": 0, "failed": 0}
    pending_scene_dirs: list[Path] = []

    with summary_path.open("w", encoding="utf-8") as summary_file:
        for scene_dir in tqdm(scene_dirs, desc="Scenes"):
            output_dir = scene_output_dir(
                scene_dir=scene_dir,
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
                            "reason": "free-space outputs already exist",
                            "output_dir": str(output_dir),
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
                            "reason": "free-space outputs already exist; use --skip-existing or --overwrite",
                            "output_dir": str(output_dir),
                        }
                    )
                )
                summary_file.write("\n")
                summary_file.flush()
                continue

            pending_scene_dirs.append(scene_dir)

        output_root_str = None if output_root is None else str(output_root)

        if num_workers == 1:
            iterator = tqdm(
                pending_scene_dirs, desc="Labeling scenes", total=len(pending_scene_dirs))
            for scene_dir in iterator:
                output_dir = scene_output_dir(
                    scene_dir=scene_dir,
                    output_root=output_root,
                    output_subdir=args.output_subdir,
                )
                try:
                    result = process_scene(
                        scene_dir=str(scene_dir),
                        output_root=output_root_str,
                        output_subdir=args.output_subdir,
                        traversable_class_names=traversable_class_names,
                        max_depth_m=args.max_depth_m,
                        overlay_alpha=args.overlay_alpha,
                        geometry_fill=args.geometry_fill,
                        geometry_height_tolerance_m=args.geometry_height_tolerance_m,
                        geometry_min_row_fraction=args.geometry_min_row_fraction,
                        geometry_connectivity_dilation_iters=args.geometry_connectivity_dilation_iters,
                        geometry_min_component_size=args.geometry_min_component_size,
                        limit_frames=args.limit_frames,
                    )
                    counts["completed"] += 1
                    summary_file.write(json.dumps(
                        {"scene_id": scene_dir.name, "status": "completed", **result}))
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
                        output_root=output_root_str,
                        output_subdir=args.output_subdir,
                        traversable_class_names=traversable_class_names,
                        max_depth_m=args.max_depth_m,
                        overlay_alpha=args.overlay_alpha,
                        geometry_fill=args.geometry_fill,
                        geometry_height_tolerance_m=args.geometry_height_tolerance_m,
                        geometry_min_row_fraction=args.geometry_min_row_fraction,
                        geometry_connectivity_dilation_iters=args.geometry_connectivity_dilation_iters,
                        geometry_min_component_size=args.geometry_min_component_size,
                        limit_frames=args.limit_frames,
                    ): scene_dir
                    for scene_dir in pending_scene_dirs
                }

                progress = tqdm(
                    as_completed(future_to_scene),
                    desc=f"Labeling scenes ({num_workers} workers)",
                    total=len(future_to_scene),
                )
                for future in progress:
                    scene_dir = future_to_scene[future]
                    output_dir = scene_output_dir(
                        scene_dir=scene_dir,
                        output_root=output_root,
                        output_subdir=args.output_subdir,
                    )
                    try:
                        result = future.result()
                        counts["completed"] += 1
                        summary_file.write(
                            json.dumps({"scene_id": scene_dir.name,
                                       "status": "completed", **result})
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
                                }
                            )
                        )
                        summary_file.write("\n")
                        summary_file.flush()

    print(json.dumps(
        {"counts": counts, "summary_path": str(summary_path)}, indent=2))
    return 0 if counts["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
