from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

if hasattr(Image, "Resampling"):
    BILINEAR_RESAMPLE = Image.Resampling.BILINEAR
    NEAREST_RESAMPLE = Image.Resampling.NEAREST
else:  # Pillow < 9.1 compatibility
    BILINEAR_RESAMPLE = Image.BILINEAR
    NEAREST_RESAMPLE = Image.NEAREST

from approx_nav.perception.data import normalize_variant_name, resolve_variant_frames_path  # noqa: E402
from approx_nav.utils.io import ensure_dir, resolve_path  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export Phase 5 visualization panels with model input and segmentation outputs."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/habitat/replica_cad"),
        help="Root directory with scene folders and Phase 4 outputs.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Phase 5 run directory under outputs/phase5/.",
    )
    parser.add_argument(
        "--variants",
        nargs="*",
        default=None,
        help="Optional subset of evaluated variants to export. Defaults to all variants with predictions.",
    )
    parser.add_argument(
        "--scene-ids",
        nargs="*",
        default=None,
        help="Optional subset of scene ids to export.",
    )
    parser.add_argument(
        "--limit-frames-per-scene",
        type=int,
        default=None,
        help="Optional cap on exported frames per scene.",
    )
    parser.add_argument(
        "--include-clean-reference",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include the original clean RGB next to the model input RGB.",
    )
    parser.add_argument(
        "--output-subdir",
        type=str,
        default="visualizations",
        help="Subdirectory name created inside the run directory.",
    )
    return parser.parse_args()


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def available_variants(run_dir: Path) -> list[str]:
    eval_dir = run_dir / "eval"
    variants = []
    for path in sorted(eval_dir.iterdir()):
        predictions_path = path / "predictions.jsonl"
        if path.is_dir() and predictions_path.exists():
            variants.append(path.name)
    return variants


def frame_record_index(scene_dir: Path, variant_name: str) -> dict[int, dict[str, Any]]:
    frames_path = resolve_variant_frames_path(scene_dir, variant_name=variant_name)
    return {int(item["frame_id"]): item for item in _load_jsonl(frames_path)}


def load_rgb_image(
    dataset_root: Path,
    scene_id: str,
    frame_id: int,
    variant_name: str,
    clean_index_cache: dict[str, dict[int, dict[str, Any]]],
    variant_index_cache: dict[tuple[str, str], dict[int, dict[str, Any]]],
) -> tuple[Image.Image, Image.Image]:
    scene_dir = dataset_root / scene_id

    if scene_id not in clean_index_cache:
        clean_index_cache[scene_id] = frame_record_index(scene_dir, "clean")
    clean_record = clean_index_cache[scene_id][frame_id]
    clean_frames_root = resolve_variant_frames_path(scene_dir, variant_name="clean").parent
    clean_rgb_path = clean_frames_root / clean_record["paths"]["rgb"]
    clean_rgb = Image.open(clean_rgb_path).convert("RGB")

    normalized_variant = normalize_variant_name(variant_name)
    if normalized_variant == "clean":
        return clean_rgb, clean_rgb.copy()

    cache_key = (scene_id, normalized_variant)
    if cache_key not in variant_index_cache:
        variant_index_cache[cache_key] = frame_record_index(scene_dir, normalized_variant)
    variant_record = variant_index_cache[cache_key][frame_id]
    variant_frames_root = resolve_variant_frames_path(scene_dir, variant_name=normalized_variant).parent
    variant_rgb_path = variant_frames_root / variant_record["paths"]["rgb"]
    variant_rgb = Image.open(variant_rgb_path).convert("RGB")
    return clean_rgb, variant_rgb


def load_ground_truth_overlay(dataset_root: Path, scene_id: str, frame_id: int) -> Image.Image:
    overlay_path = dataset_root / scene_id / "free_space" / "overlays" / f"{frame_id:06d}.png"
    return Image.open(overlay_path).convert("RGB")


def load_prediction_assets(run_dir: Path, variant_name: str, record: dict[str, Any]) -> tuple[Image.Image, Image.Image]:
    prediction_root = run_dir / "predictions" / variant_name
    prediction_mask = Image.open(prediction_root / record["prediction_path"]).convert("L")
    prediction_overlay = Image.open(prediction_root / record["overlay_path"]).convert("RGB")
    return prediction_mask, prediction_overlay


def resize_like(image: Image.Image, size: tuple[int, int], is_mask: bool = False) -> Image.Image:
    resample = NEAREST_RESAMPLE if is_mask else BILINEAR_RESAMPLE
    if image.size == size:
        return image
    return image.resize(size, resample=resample)


def draw_panel(images_with_titles: list[tuple[str, Image.Image]]) -> Image.Image:
    font = ImageFont.load_default()
    tile_width, tile_height = images_with_titles[0][1].size
    padding = 12
    title_height = 18
    canvas_width = padding + len(images_with_titles) * (tile_width + padding)
    canvas_height = padding + title_height + tile_height + padding
    canvas = Image.new("RGB", (canvas_width, canvas_height), color=(24, 24, 24))
    draw = ImageDraw.Draw(canvas)

    x = padding
    for title, image in images_with_titles:
        draw.text((x, padding), title, fill=(240, 240, 240), font=font)
        canvas.paste(image, (x, padding + title_height))
        x += tile_width + padding
    return canvas


def main() -> int:
    args = parse_args()
    base_dir = Path.cwd()
    dataset_root = resolve_path(args.dataset_root, base_dir)
    run_dir = resolve_path(args.run_dir, base_dir)
    output_root = ensure_dir(run_dir / args.output_subdir)

    variants = available_variants(run_dir)
    if args.variants is not None:
        requested = {normalize_variant_name(variant_name) for variant_name in args.variants}
        variants = [variant for variant in variants if variant in requested]
    if not variants:
        raise FileNotFoundError(f"No variants with saved prediction manifests were found under {run_dir / 'eval'}.")

    requested_scene_ids = None if args.scene_ids is None else {scene_id.strip() for scene_id in args.scene_ids}
    clean_index_cache: dict[str, dict[int, dict[str, Any]]] = {}
    variant_index_cache: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}

    export_summary: dict[str, Any] = {"run_dir": str(run_dir), "variants": {}}
    for variant_name in variants:
        prediction_records = _load_jsonl(run_dir / "eval" / variant_name / "predictions.jsonl")
        variant_root = ensure_dir(output_root / variant_name)
        per_scene_counts: dict[str, int] = {}

        for record in prediction_records:
            scene_id = str(record["scene_id"])
            frame_id = int(record["frame_id"])
            if requested_scene_ids is not None and scene_id not in requested_scene_ids:
                continue
            if args.limit_frames_per_scene is not None:
                if per_scene_counts.get(scene_id, 0) >= args.limit_frames_per_scene:
                    continue

            clean_rgb, variant_rgb = load_rgb_image(
                dataset_root=dataset_root,
                scene_id=scene_id,
                frame_id=frame_id,
                variant_name=variant_name,
                clean_index_cache=clean_index_cache,
                variant_index_cache=variant_index_cache,
            )
            prediction_mask, prediction_overlay = load_prediction_assets(run_dir, variant_name, record)
            ground_truth_overlay = load_ground_truth_overlay(dataset_root, scene_id, frame_id)

            target_size = prediction_overlay.size
            clean_rgb = resize_like(clean_rgb, target_size)
            variant_rgb = resize_like(variant_rgb, target_size)
            prediction_mask = resize_like(prediction_mask, target_size, is_mask=True)
            ground_truth_overlay = resize_like(ground_truth_overlay, target_size)

            normalized_variant = normalize_variant_name(variant_name)
            tiles: list[tuple[str, Image.Image]] = []
            if args.include_clean_reference and normalized_variant != "clean":
                tiles.append(("clean rgb", clean_rgb))
            input_title = "input rgb" if normalized_variant == "clean" else f"input {variant_name}"
            tiles.extend(
                [
                    (input_title, variant_rgb),
                    ("pred mask", prediction_mask.convert("RGB")),
                    ("pred overlay", prediction_overlay),
                    ("gt overlay", ground_truth_overlay),
                ]
            )
            panel = draw_panel(tiles)

            scene_root = ensure_dir(variant_root / scene_id)
            panel_path = scene_root / f"{frame_id:06d}_panel.png"
            panel.save(panel_path)
            per_scene_counts[scene_id] = per_scene_counts.get(scene_id, 0) + 1

        export_summary["variants"][variant_name] = {
            "num_scenes": len(per_scene_counts),
            "num_panels": int(sum(per_scene_counts.values())),
            "scene_counts": per_scene_counts,
        }

    with (output_root / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(export_summary, handle, indent=2)
    print(json.dumps(export_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
