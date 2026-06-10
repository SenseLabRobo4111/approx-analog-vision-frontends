from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image

from approx_nav.utils.io import ensure_dir, write_json, write_jsonl

DEFAULT_TRAVERSABLE_CLASS_NAMES = ("floor", "ground", "rug", "carpet", "mat")
FREE_SPACE_COLOR = np.array([48.0, 214.0, 108.0], dtype=np.float32)
DEFAULT_BACKGROUND_FILL_IDS = (0,)
DEFAULT_GEOMETRY_FILL_HEIGHT_TOLERANCE_M = 0.15
DEFAULT_GEOMETRY_FILL_MIN_ROW_FRACTION = 0.33
DEFAULT_GEOMETRY_FILL_CONNECTIVITY_DILATION_ITERS = 2
DEFAULT_GEOMETRY_FILL_MIN_COMPONENT_SIZE = 256
DEFAULT_SCENE_FLOOR_HEIGHT_MIN_SEED_PIXELS = 2048
DEFAULT_SCENE_FLOOR_HEIGHT_MIN_FRAMES = 4


def _load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_scene_intrinsics(scene_dir: Path) -> dict[str, float]:
    scene_info = _load_json(scene_dir / "scene_info.json")
    intrinsics = scene_info.get("intrinsics", {})
    if intrinsics:
        return {
            "fx": float(intrinsics["fx"]),
            "fy": float(intrinsics["fy"]),
            "cx": float(intrinsics["cx"]),
            "cy": float(intrinsics["cy"]),
            "width": float(intrinsics["width"]),
            "height": float(intrinsics["height"]),
        }

    camera = scene_info.get("camera", {})
    width = float(camera["width"])
    height = float(camera["height"])
    hfov_deg = float(camera["hfov_deg"])
    hfov = math.radians(hfov_deg)
    vfov = 2.0 * math.atan(math.tan(hfov / 2.0) * (height / width))
    fx = (width / 2.0) / math.tan(hfov / 2.0)
    fy = (height / 2.0) / math.tan(vfov / 2.0)
    return {
        "fx": fx,
        "fy": fy,
        "cx": (width - 1.0) / 2.0,
        "cy": (height - 1.0) / 2.0,
        "width": width,
        "height": height,
    }


def _load_frames(scene_dir: Path) -> list[dict[str, Any]]:
    frames_path = scene_dir / "frames.jsonl"
    with frames_path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _normalize_class_name(name: str) -> str:
    return name.strip().lower()


def resolve_traversable_class_ids(
    semantic_lexicon: Mapping[str, Any],
    traversable_class_names: Sequence[str],
) -> tuple[list[int], list[str]]:
    requested_names = {_normalize_class_name(
        name) for name in traversable_class_names}

    traversable_ids: list[int] = []
    matched_names: list[str] = []
    for item in semantic_lexicon.get("classes", []):
        class_name = _normalize_class_name(str(item["name"]))
        if class_name in requested_names:
            traversable_ids.append(int(item["id"]))
            matched_names.append(class_name)

    traversable_ids = sorted(set(traversable_ids))
    matched_names = sorted(set(matched_names))
    return traversable_ids, matched_names


def build_free_space_mask(
    semantic: np.ndarray,
    traversable_class_ids: Sequence[int],
    depth: np.ndarray | None = None,
    max_depth_m: float | None = None,
) -> np.ndarray:
    if not traversable_class_ids:
        raise ValueError(
            "No traversable semantic classes were resolved for this scene.")

    mask = np.isin(semantic, np.asarray(
        traversable_class_ids, dtype=semantic.dtype))
    if depth is not None and max_depth_m is not None:
        mask &= np.isfinite(depth) & (depth > 0.0) & (depth <= max_depth_m)
    return mask


def _depth_to_floor_height(depth: np.ndarray, intrinsics: Mapping[str, float]) -> np.ndarray:
    height, _ = depth.shape
    cy = float(intrinsics["cy"])
    fy = float(intrinsics["fy"])
    rows = np.arange(height, dtype=np.float32)[:, None]
    vertical = (rows - cy) / fy
    return -vertical * depth


def _estimate_floor_height_from_mask(
    depth: np.ndarray,
    mask: np.ndarray,
    intrinsics: Mapping[str, float],
) -> float | None:
    valid = mask & np.isfinite(depth) & (depth > 0.0)
    if not valid.any():
        return None
    height_map = _depth_to_floor_height(depth, intrinsics)
    return float(np.median(height_map[valid]))


def _estimate_scene_floor_height(
    scene_path: Path,
    frames: Sequence[Mapping[str, Any]],
    traversable_class_ids: Sequence[int],
    intrinsics: Mapping[str, float],
) -> float | None:
    per_frame_heights: list[float] = []
    collected_seed_pixels = 0

    for frame in frames:
        frame_id = int(frame["frame_id"])
        semantic_path = scene_path / frame["paths"]["semantic"]
        depth_path = scene_path / frame["paths"]["depth"]
        semantic = np.load(semantic_path)
        depth = np.load(depth_path)
        seed_mask = build_free_space_mask(
            semantic=semantic, traversable_class_ids=traversable_class_ids)
        floor_height = _estimate_floor_height_from_mask(
            depth=depth, mask=seed_mask, intrinsics=intrinsics)
        if floor_height is None:
            continue
        per_frame_heights.append(floor_height)
        collected_seed_pixels += int(seed_mask.sum())
        if (
            collected_seed_pixels >= DEFAULT_SCENE_FLOOR_HEIGHT_MIN_SEED_PIXELS
            and len(per_frame_heights) >= DEFAULT_SCENE_FLOOR_HEIGHT_MIN_FRAMES
        ):
            break

    if not per_frame_heights:
        return None
    return float(np.median(np.asarray(per_frame_heights, dtype=np.float32)))


def _expand_free_space_with_geometry(
    semantic: np.ndarray,
    depth: np.ndarray,
    base_mask: np.ndarray,
    intrinsics: Mapping[str, float],
    scene_floor_height: float | None,
    max_depth_m: float | None,
    background_fill_ids: Sequence[int] = DEFAULT_BACKGROUND_FILL_IDS,
    height_tolerance_m: float = DEFAULT_GEOMETRY_FILL_HEIGHT_TOLERANCE_M,
    min_row_fraction: float = DEFAULT_GEOMETRY_FILL_MIN_ROW_FRACTION,
    connectivity_dilation_iters: int = DEFAULT_GEOMETRY_FILL_CONNECTIVITY_DILATION_ITERS,
    min_component_size: int = DEFAULT_GEOMETRY_FILL_MIN_COMPONENT_SIZE,
) -> tuple[np.ndarray, int]:
    if scene_floor_height is None:
        return base_mask, 0

    frame_floor_height = _estimate_floor_height_from_mask(
        depth=depth, mask=base_mask, intrinsics=intrinsics)
    target_floor_height = scene_floor_height if frame_floor_height is None else frame_floor_height

    valid_depth = np.isfinite(depth) & (depth > 0.0)
    if max_depth_m is not None:
        valid_depth &= depth <= max_depth_m

    candidate = valid_depth & np.isin(semantic, np.asarray(
        background_fill_ids, dtype=semantic.dtype))
    if not candidate.any():
        return base_mask, 0

    height_map = _depth_to_floor_height(depth, intrinsics)
    candidate &= np.abs(
        height_map - target_floor_height) <= float(height_tolerance_m)
    min_row = int(round(candidate.shape[0] * float(min_row_fraction)))
    candidate[:min_row, :] = False
    if not candidate.any():
        return base_mask, 0

    seed_support = base_mask.copy()
    if connectivity_dilation_iters > 0 and base_mask.any():
        kernel = np.ones((3, 3), dtype=np.uint8)
        seed_support = cv2.dilate(
            base_mask.astype(np.uint8),
            kernel,
            iterations=int(connectivity_dilation_iters),
        ).astype(bool)

    connectivity_source = (candidate | seed_support).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        connectivity_source, connectivity=8)
    if num_labels <= 1:
        return base_mask, 0

    keep_labels = set(int(label) for label in np.unique(labels[seed_support]))
    keep_labels.update(int(label)
                       for label in np.unique(labels[-1, :][candidate[-1, :]]))
    keep_labels.discard(0)
    if not keep_labels:
        return base_mask, 0

    expanded_candidates = np.isin(labels, list(keep_labels)) & candidate
    if min_component_size > 1 and expanded_candidates.any():
        num_expanded, expanded_labels, expanded_stats, _ = cv2.connectedComponentsWithStats(
            expanded_candidates.astype(np.uint8),
            connectivity=8,
        )
        filtered = np.zeros_like(expanded_candidates)
        for label_idx in range(1, num_expanded):
            if int(expanded_stats[label_idx, cv2.CC_STAT_AREA]) >= int(min_component_size):
                filtered[expanded_labels == label_idx] = True
        expanded_candidates = filtered

    geometry_fill = expanded_candidates & ~base_mask
    return base_mask | geometry_fill, int(geometry_fill.sum())


def render_free_space_overlay(
    rgb: np.ndarray,
    free_space_mask: np.ndarray,
    alpha: float = 0.35,
) -> np.ndarray:
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError(
            f"Expected RGB image with shape HxWx3, got {rgb.shape!r}.")

    alpha = float(np.clip(alpha, 0.0, 1.0))
    output = rgb.astype(np.float32).copy()
    output[free_space_mask] = (
        output[free_space_mask] * (1.0 - alpha) + FREE_SPACE_COLOR * alpha
    )
    return np.clip(output, 0.0, 255.0).astype(np.uint8)


def scene_output_dir(
    scene_dir: str | Path,
    output_root: str | Path | None = None,
    output_subdir: str = "free_space",
) -> Path:
    scene_path = Path(scene_dir).resolve()
    if output_root is None:
        return scene_path / output_subdir
    return Path(output_root).resolve() / scene_path.name


def has_existing_scene_outputs(scene_output_root: str | Path) -> bool:
    output_root = Path(scene_output_root)
    return (output_root / "labels.jsonl").exists() and (output_root / "scene_summary.json").exists()


def _relative_to_output(source_path: Path, output_root: Path) -> str:
    return os.path.relpath(source_path, output_root)


def label_scene_free_space(
    scene_dir: str | Path,
    output_root: str | Path | None = None,
    output_subdir: str = "free_space",
    traversable_class_names: Sequence[str] = DEFAULT_TRAVERSABLE_CLASS_NAMES,
    max_depth_m: float | None = None,
    overlay_alpha: float = 0.35,
    enable_geometry_fill: bool = True,
    geometry_fill_height_tolerance_m: float = DEFAULT_GEOMETRY_FILL_HEIGHT_TOLERANCE_M,
    geometry_fill_min_row_fraction: float = DEFAULT_GEOMETRY_FILL_MIN_ROW_FRACTION,
    geometry_fill_connectivity_dilation_iters: int = DEFAULT_GEOMETRY_FILL_CONNECTIVITY_DILATION_ITERS,
    geometry_fill_min_component_size: int = DEFAULT_GEOMETRY_FILL_MIN_COMPONENT_SIZE,
    limit_frames: int | None = None,
) -> dict[str, Any]:
    scene_path = Path(scene_dir).resolve()
    frames = _load_frames(scene_path)
    if limit_frames is not None:
        frames = frames[:limit_frames]

    semantic_lexicon = _load_json(scene_path / "semantic_lexicon.json")
    traversable_class_ids, matched_names = resolve_traversable_class_ids(
        semantic_lexicon=semantic_lexicon,
        traversable_class_names=traversable_class_names,
    )
    if not traversable_class_ids:
        requested = ", ".join(
            sorted({_normalize_class_name(name) for name in traversable_class_names}))
        raise ValueError(
            f"Scene {scene_path.name} did not expose any traversable classes matching: {requested}."
        )

    scene_output_root = scene_output_dir(
        scene_dir=scene_path,
        output_root=output_root,
        output_subdir=output_subdir,
    )
    mask_dir = ensure_dir(scene_output_root / "masks")
    overlay_dir = ensure_dir(scene_output_root / "overlays")
    intrinsics = _load_scene_intrinsics(
        scene_path) if enable_geometry_fill else None
    scene_floor_height = (
        _estimate_scene_floor_height(
            scene_path=scene_path,
            frames=frames,
            traversable_class_ids=traversable_class_ids,
            intrinsics=intrinsics,
        )
        if enable_geometry_fill and intrinsics is not None
        else None
    )

    label_records: list[dict[str, Any]] = []
    total_free_pixels = 0
    total_pixels = 0
    free_ratio_sum = 0.0
    total_semantic_free_pixels = 0
    total_geometry_fill_pixels = 0

    for frame in frames:
        frame_id = int(frame["frame_id"])
        rgb_path = scene_path / frame["paths"]["rgb"]
        semantic_path = scene_path / frame["paths"]["semantic"]
        depth_path = scene_path / frame["paths"]["depth"]

        semantic = np.load(semantic_path)
        depth = np.load(depth_path) if (
            max_depth_m is not None or enable_geometry_fill) else None
        mask = build_free_space_mask(
            semantic=semantic,
            traversable_class_ids=traversable_class_ids,
            depth=depth,
            max_depth_m=max_depth_m,
        )
        semantic_free_pixels = int(mask.sum())
        geometry_fill_pixels = 0
        if enable_geometry_fill and depth is not None and intrinsics is not None:
            mask, geometry_fill_pixels = _expand_free_space_with_geometry(
                semantic=semantic,
                depth=depth,
                base_mask=mask,
                intrinsics=intrinsics,
                scene_floor_height=scene_floor_height,
                max_depth_m=max_depth_m,
                height_tolerance_m=geometry_fill_height_tolerance_m,
                min_row_fraction=geometry_fill_min_row_fraction,
                connectivity_dilation_iters=geometry_fill_connectivity_dilation_iters,
                min_component_size=geometry_fill_min_component_size,
            )

        rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
        overlay = render_free_space_overlay(
            rgb=rgb, free_space_mask=mask, alpha=overlay_alpha)

        mask_path = mask_dir / f"{frame_id:06d}.png"
        overlay_path = overlay_dir / f"{frame_id:06d}.png"
        Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(mask_path)
        Image.fromarray(overlay, mode="RGB").save(overlay_path)

        free_pixels = int(mask.sum())
        pixel_count = int(mask.size)
        free_ratio = float(free_pixels / pixel_count if pixel_count else 0.0)
        total_free_pixels += free_pixels
        total_pixels += pixel_count
        free_ratio_sum += free_ratio
        total_semantic_free_pixels += semantic_free_pixels
        total_geometry_fill_pixels += geometry_fill_pixels

        label_records.append(
            {
                "frame_id": frame_id,
                "source_rgb_path": _relative_to_output(rgb_path, scene_output_root),
                "source_semantic_path": _relative_to_output(semantic_path, scene_output_root),
                "source_depth_path": _relative_to_output(depth_path, scene_output_root),
                "mask_path": _relative_to_output(mask_path, scene_output_root),
                "overlay_path": _relative_to_output(overlay_path, scene_output_root),
                "semantic_free_pixel_count": semantic_free_pixels,
                "geometry_fill_pixel_count": geometry_fill_pixels,
                "free_pixel_count": free_pixels,
                "pixel_count": pixel_count,
                "free_ratio": free_ratio,
            }
        )

    labels_path = scene_output_root / "labels.jsonl"
    summary_path = scene_output_root / "scene_summary.json"
    write_jsonl(labels_path, label_records)

    scene_summary = {
        "scene_id": scene_path.name,
        "source_scene_dir": str(scene_path),
        "output_dir": str(scene_output_root),
        "num_frames": len(label_records),
        "traversable_class_ids": traversable_class_ids,
        "traversable_class_names": matched_names,
        "requested_traversable_class_names": sorted(
            {_normalize_class_name(name) for name in traversable_class_names}
        ),
        "mask_encoding": {
            "format": "png",
            "dtype": "uint8",
            "free_space_value": 255,
            "obstacle_value": 0,
        },
        "overlay_encoding": {
            "format": "png",
            "highlight_color_rgb": [int(value) for value in FREE_SPACE_COLOR.tolist()],
            "alpha": overlay_alpha,
        },
        "geometry_fill": {
            "enabled": enable_geometry_fill,
            "background_fill_ids": list(DEFAULT_BACKGROUND_FILL_IDS) if enable_geometry_fill else [],
            "height_tolerance_m": geometry_fill_height_tolerance_m,
            "min_row_fraction": geometry_fill_min_row_fraction,
            "connectivity_dilation_iters": geometry_fill_connectivity_dilation_iters,
            "min_component_size": geometry_fill_min_component_size,
            "scene_floor_height_camera_y_m": scene_floor_height,
        },
        "depth_filter": {
            "enabled": max_depth_m is not None,
            "max_depth_m": max_depth_m,
        },
        "free_space_stats": {
            "total_semantic_free_pixels": total_semantic_free_pixels,
            "total_geometry_fill_pixels": total_geometry_fill_pixels,
            "total_free_pixels": total_free_pixels,
            "total_pixels": total_pixels,
            "global_free_ratio": float(total_free_pixels / total_pixels if total_pixels else 0.0),
            "mean_frame_free_ratio": float(free_ratio_sum / len(label_records) if label_records else 0.0),
        },
        "assumptions": [
            "Only semantic classes whose normalized names match the traversable class list are labeled free space.",
            "Semantic id 0 and any other unmatched classes are treated as obstacle/background.",
            "Geometry fill can promote semantic background pixels to free space when their depth is consistent with the scene floor plane and the region is connected to free-space seeds or the image bottom.",
            "The mask is image-space only and does not infer hidden floor behind objects.",
            "Depth filtering is optional and disabled unless max_depth_m is provided.",
        ],
    }
    write_json(summary_path, scene_summary)

    return {
        "scene_id": scene_path.name,
        "output_dir": str(scene_output_root),
        "num_frames": len(label_records),
        "traversable_class_ids": traversable_class_ids,
        "traversable_class_names": matched_names,
        "global_free_ratio": scene_summary["free_space_stats"]["global_free_ratio"],
    }
