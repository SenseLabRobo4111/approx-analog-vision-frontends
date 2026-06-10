from __future__ import annotations

import heapq
import json
import math
import os
from collections import deque
from pathlib import Path
from typing import Any, Iterable, Mapping

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from approx_nav.perception.data import normalize_variant_name, resolve_variant_frames_path
from approx_nav.utils.io import ensure_dir, write_json, write_jsonl

if hasattr(Image, "Resampling"):
    BILINEAR_RESAMPLE = Image.Resampling.BILINEAR
    NEAREST_RESAMPLE = Image.Resampling.NEAREST
else:  # Pillow < 9.1 compatibility
    BILINEAR_RESAMPLE = Image.BILINEAR
    NEAREST_RESAMPLE = Image.NEAREST

DEFAULT_PHASE7_VARIANTS = ("q8", "q6", "q4", "q3", "q2")
DEFAULT_LATERAL_EXTENT_M = 4.0
DEFAULT_FORWARD_EXTENT_M = 8.0
DEFAULT_MIN_DEPTH_M = 0.25
DEFAULT_RAY_THICKNESS = 1
DEFAULT_FREE_CLOSE_ITERS = 1
DEFAULT_FREE_DILATION_ITERS = 1
DEFAULT_ORIGIN_RADIUS_CELLS = 2
DEFAULT_GOAL_PROGRESS_FRACTION = 0.12
DEFAULT_MIN_PROGRESS_FRACTION = 0.05
DEFAULT_ENDPOINT_SNAP_RADIUS = 8
DEFAULT_USE_COST_MAP = True


def _load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _load_scene_intrinsics(scene_dir: Path) -> dict[str, float]:
    scene_info = _load_json(scene_dir / "scene_info.json")
    intrinsics = scene_info["intrinsics"]
    return {
        "fx": float(intrinsics["fx"]),
        "fy": float(intrinsics["fy"]),
        "cx": float(intrinsics["cx"]),
        "cy": float(intrinsics["cy"]),
        "width": float(intrinsics["width"]),
        "height": float(intrinsics["height"]),
    }


def _frame_record_index(scene_dir: Path, variant_name: str) -> dict[int, dict[str, Any]]:
    frames_path = resolve_variant_frames_path(scene_dir, variant_name=variant_name)
    return {int(item["frame_id"]): item for item in _load_jsonl(frames_path)}


def _label_record_index(scene_dir: Path) -> dict[int, dict[str, Any]]:
    label_root = scene_dir / "free_space"
    return {int(item["frame_id"]): item for item in _load_jsonl(label_root / "labels.jsonl")}


def _relative_to_output(source_path: Path, output_root: Path) -> str:
    return os.path.relpath(source_path, output_root)


def available_prediction_variants(run_dir: str | Path) -> list[str]:
    run_path = Path(run_dir).resolve()
    eval_root = run_path / "eval"
    if not eval_root.exists():
        return []
    return [
        path.name
        for path in sorted(eval_root.iterdir())
        if path.is_dir() and (path / "predictions.jsonl").exists()
    ]


def _load_binary_mask(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8) >= 128


def resize_like(image: Image.Image, size: tuple[int, int], is_mask: bool = False) -> Image.Image:
    resample = NEAREST_RESAMPLE if is_mask else BILINEAR_RESAMPLE
    if image.size == size:
        return image
    return image.resize(size, resample=resample)


def _resize_mask_to_depth(mask: np.ndarray, depth_shape: tuple[int, int]) -> np.ndarray:
    if mask.shape == depth_shape:
        return mask.astype(bool)
    image = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    resized = image.resize(depth_shape[::-1], resample=NEAREST_RESAMPLE)
    return np.asarray(resized, dtype=np.uint8) >= 128


def build_local_bev_free_grid(
    free_space_mask: np.ndarray,
    depth: np.ndarray,
    intrinsics: Mapping[str, float],
    grid_shape: tuple[int, int],
    lateral_extent_m: float = DEFAULT_LATERAL_EXTENT_M,
    forward_extent_m: float = DEFAULT_FORWARD_EXTENT_M,
    min_depth_m: float = DEFAULT_MIN_DEPTH_M,
    ray_thickness: int = DEFAULT_RAY_THICKNESS,
    free_close_iters: int = DEFAULT_FREE_CLOSE_ITERS,
    free_dilation_iters: int = DEFAULT_FREE_DILATION_ITERS,
    origin_radius_cells: int = DEFAULT_ORIGIN_RADIUS_CELLS,
) -> tuple[np.ndarray, tuple[int, int]]:
    resized_mask = _resize_mask_to_depth(free_space_mask, depth.shape)
    rows, cols = np.nonzero(resized_mask)
    sampled_depth = depth[rows, cols]
    valid = np.isfinite(sampled_depth) & (sampled_depth > float(min_depth_m)) & (
        sampled_depth <= float(forward_extent_m)
    )
    rows = rows[valid]
    cols = cols[valid]
    sampled_depth = sampled_depth[valid]

    x = ((cols - float(intrinsics["cx"])) / float(intrinsics["fx"])) * sampled_depth
    z = sampled_depth
    valid = np.abs(x) <= float(lateral_extent_m)
    x = x[valid]
    z = z[valid]

    grid_height, grid_width = grid_shape
    origin = (grid_height - 1, grid_width // 2)
    free_grid = np.zeros((grid_height, grid_width), dtype=np.uint8)
    cv2.circle(
        free_grid,
        (int(origin[1]), int(origin[0])),
        int(origin_radius_cells),
        color=1,
        thickness=-1,
    )

    if x.size > 0:
        col_indices = np.clip(
            np.round((x + float(lateral_extent_m)) / (2.0 * float(lateral_extent_m)) * (grid_width - 1)),
            0,
            grid_width - 1,
        ).astype(np.int32)
        row_indices = np.clip(
            np.round((float(forward_extent_m) - z) / float(forward_extent_m) * (grid_height - 1)),
            0,
            grid_height - 1,
        ).astype(np.int32)
        unique_cells = np.unique(np.stack([row_indices, col_indices], axis=1), axis=0)
        for row_index, col_index in unique_cells:
            cv2.line(
                free_grid,
                (int(origin[1]), int(origin[0])),
                (int(col_index), int(row_index)),
                color=1,
                thickness=int(ray_thickness),
            )

    kernel = np.ones((3, 3), dtype=np.uint8)
    if free_close_iters > 0:
        free_grid = cv2.morphologyEx(
            free_grid,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=int(free_close_iters),
        )
    if free_dilation_iters > 0:
        free_grid = cv2.dilate(
            free_grid,
            kernel,
            iterations=int(free_dilation_iters),
        )
    return free_grid.astype(bool), origin


def _choose_bev_goal_with_metadata(
    free_grid: np.ndarray,
    start: tuple[int, int],
    goal_progress_fraction: float,
    min_progress_fraction: float,
) -> tuple[tuple[int, int] | None, str | None, int]:
    occupancy = ~free_grid
    reachable = _reachable_component(occupancy, start)
    reachable_coords = np.argwhere(reachable)
    if reachable_coords.size == 0:
        return None, None, 0

    height, width = free_grid.shape
    center_col = (width - 1) / 2.0
    min_vertical_progress = max(1, int(round(height * min_progress_fraction)))
    target_vertical_progress = max(min_vertical_progress, int(round(height * goal_progress_fraction)))

    progress = start[0] - reachable_coords[:, 0]
    candidate_mask = progress >= min_vertical_progress
    if candidate_mask.any():
        candidates = reachable_coords[candidate_mask]
        candidate_progress = progress[candidate_mask]
        scores = np.abs(candidate_progress - target_vertical_progress) * width + np.abs(
            candidates[:, 1] - center_col
        )
        selected_index = int(np.argmin(scores))
        row, col = candidates[selected_index]
        return (int(row), int(col)), "target_progress", int(candidate_progress[selected_index])

    # Some frames only expose a short horizon. Keep those benchmarkable by
    # falling back to the furthest deterministic goal that still moves forward.
    fallback_mask = progress >= 1
    if not fallback_mask.any():
        return None, None, 0

    candidates = reachable_coords[fallback_mask]
    candidate_progress = progress[fallback_mask]
    scores = -candidate_progress.astype(np.float32) * width + np.abs(candidates[:, 1] - center_col)
    selected_index = int(np.argmin(scores))
    row, col = candidates[selected_index]
    return (int(row), int(col)), "fallback_furthest_reachable", int(candidate_progress[selected_index])


def _choose_bev_goal_cell(
    free_grid: np.ndarray,
    start: tuple[int, int],
    goal_progress_fraction: float,
    min_progress_fraction: float,
) -> tuple[int, int] | None:
    goal, _, _ = _choose_bev_goal_with_metadata(
        free_grid=free_grid,
        start=start,
        goal_progress_fraction=goal_progress_fraction,
        min_progress_fraction=min_progress_fraction,
    )
    return goal


def build_occupancy_grid(
    free_space_mask: np.ndarray,
    grid_shape: tuple[int, int],
    free_threshold: float = 0.5,
    obstacle_inflation_iters: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    free_float = free_space_mask.astype(np.float32)
    grid_height, grid_width = grid_shape
    free_ratio = cv2.resize(
        free_float,
        (int(grid_width), int(grid_height)),
        interpolation=cv2.INTER_AREA,
    )
    occupancy = free_ratio < float(free_threshold)
    if obstacle_inflation_iters > 0:
        kernel = np.ones((3, 3), dtype=np.uint8)
        occupancy = cv2.dilate(
            occupancy.astype(np.uint8),
            kernel,
            iterations=int(obstacle_inflation_iters),
        ).astype(bool)
    return occupancy, free_ratio


def build_cost_map(
    occupancy: np.ndarray,
    obstacle_cost_weight: float = 2.0,
) -> np.ndarray:
    free_uint8 = (~occupancy).astype(np.uint8)
    distance = cv2.distanceTransform(free_uint8, cv2.DIST_L2, 3)
    if float(distance.max()) <= 0.0:
        cost_map = np.full_like(distance, fill_value=np.inf, dtype=np.float32)
        cost_map[~occupancy] = 1.0 + float(obstacle_cost_weight)
        return cost_map

    normalized_distance = distance / float(distance.max())
    cost_map = 1.0 + float(obstacle_cost_weight) * (1.0 - normalized_distance)
    cost_map = cost_map.astype(np.float32)
    cost_map[occupancy] = np.inf
    return cost_map


def _choose_start_cell(
    occupancy: np.ndarray,
    start_bottom_fraction: float,
) -> tuple[int, int] | None:
    free_coords = np.argwhere(~occupancy)
    if free_coords.size == 0:
        return None

    height, width = occupancy.shape
    center_col = (width - 1) / 2.0
    min_row = max(0, int(round(height * (1.0 - start_bottom_fraction))))
    candidate_mask = free_coords[:, 0] >= min_row
    candidates = free_coords[candidate_mask] if candidate_mask.any() else free_coords
    scores = (height - 1 - candidates[:, 0]) * width + np.abs(candidates[:, 1] - center_col)
    row, col = candidates[int(np.argmin(scores))]
    return int(row), int(col)


def _choose_bev_start_cell(
    occupancy: np.ndarray,
    origin: tuple[int, int],
    start_bottom_fraction: float,
) -> tuple[tuple[int, int], str]:
    if float(start_bottom_fraction) > 0.0:
        start = _choose_start_cell(occupancy, start_bottom_fraction=start_bottom_fraction)
        if start is not None:
            return start, "bottom_center_free"
    return origin, "bev_origin"


def _reachable_component(occupancy: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    if occupancy[start]:
        return np.zeros_like(occupancy, dtype=bool)

    visited = np.zeros_like(occupancy, dtype=bool)
    queue: deque[tuple[int, int]] = deque([start])
    visited[start] = True
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    while queue:
        row, col = queue.popleft()
        for d_row, d_col in neighbors:
            next_row = row + d_row
            next_col = col + d_col
            if next_row < 0 or next_row >= occupancy.shape[0] or next_col < 0 or next_col >= occupancy.shape[1]:
                continue
            if visited[next_row, next_col] or occupancy[next_row, next_col]:
                continue
            visited[next_row, next_col] = True
            queue.append((next_row, next_col))
    return visited


def _choose_goal_cell(
    occupancy: np.ndarray,
    start: tuple[int, int],
    reachable: np.ndarray,
    goal_progress_fraction: float,
    min_progress_fraction: float,
) -> tuple[int, int] | None:
    reachable_coords = np.argwhere(reachable)
    if reachable_coords.size == 0:
        return None

    height, width = occupancy.shape
    center_col = (width - 1) / 2.0
    min_vertical_progress = max(1, int(round(height * min_progress_fraction)))
    target_vertical_progress = max(min_vertical_progress, int(round(height * goal_progress_fraction)))

    progress = start[0] - reachable_coords[:, 0]
    candidate_mask = progress >= min_vertical_progress
    if not candidate_mask.any():
        return None

    candidates = reachable_coords[candidate_mask]
    candidate_progress = progress[candidate_mask]
    scores = np.abs(candidate_progress - target_vertical_progress) * width + np.abs(
        candidates[:, 1] - center_col
    )
    order = np.argsort(scores)
    row, col = candidates[int(order[0])]
    return int(row), int(col)


def select_start_and_goal(
    occupancy: np.ndarray,
    start_bottom_fraction: float = 0.25,
    goal_progress_fraction: float = 0.18,
    min_progress_fraction: float = 0.08,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    start = _choose_start_cell(occupancy, start_bottom_fraction=start_bottom_fraction)
    if start is None:
        return None

    reachable = _reachable_component(occupancy, start)
    goal = _choose_goal_cell(
        occupancy=occupancy,
        start=start,
        reachable=reachable,
        goal_progress_fraction=goal_progress_fraction,
        min_progress_fraction=min_progress_fraction,
    )
    if goal is None or goal == start:
        return None
    return start, goal


def snap_to_nearest_free_with_distance(
    occupancy: np.ndarray,
    target: tuple[int, int],
    max_radius: int,
) -> tuple[tuple[int, int] | None, int | None]:
    if not occupancy[target]:
        return target, 0

    free_coords = np.argwhere(~occupancy)
    if free_coords.size == 0:
        return None, None

    distances = np.abs(free_coords[:, 0] - target[0]) + np.abs(free_coords[:, 1] - target[1])
    candidate_mask = distances <= int(max_radius)
    if not candidate_mask.any():
        return None, None

    candidates = free_coords[candidate_mask]
    candidate_distances = distances[candidate_mask]
    order = np.lexsort((candidates[:, 1], candidates[:, 0], candidate_distances))
    selected_index = int(order[0])
    row, col = candidates[selected_index]
    return (int(row), int(col)), int(candidate_distances[selected_index])


def snap_to_nearest_free(
    occupancy: np.ndarray,
    target: tuple[int, int],
    max_radius: int,
) -> tuple[int, int] | None:
    snapped, _ = snap_to_nearest_free_with_distance(
        occupancy=occupancy,
        target=target,
        max_radius=max_radius,
    )
    return snapped


def astar_search(
    occupancy: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    cost_map: np.ndarray | None = None,
) -> list[tuple[int, int]] | None:
    if occupancy[start] or occupancy[goal]:
        return None

    neighbors = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (1, 1, math.sqrt(2.0)),
    ]
    height, width = occupancy.shape
    best_cost = np.full((height, width), fill_value=np.inf, dtype=np.float32)
    best_cost[start] = 0.0
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    open_heap: list[tuple[float, float, float, int, int]] = []

    def heuristic(row: int, col: int) -> float:
        return math.hypot(goal[0] - row, goal[1] - col)

    heapq.heappush(open_heap, (heuristic(*start), heuristic(*start), 0.0, start[0], start[1]))
    closed = np.zeros_like(occupancy, dtype=bool)

    while open_heap:
        _, _, current_cost, row, col = heapq.heappop(open_heap)
        if closed[row, col]:
            continue
        closed[row, col] = True

        if (row, col) == goal:
            path = [(row, col)]
            while path[-1] != start:
                path.append(came_from[path[-1]])
            path.reverse()
            return path

        for d_row, d_col, move_cost in neighbors:
            next_row = row + d_row
            next_col = col + d_col
            if next_row < 0 or next_row >= height or next_col < 0 or next_col >= width:
                continue
            if occupancy[next_row, next_col] or closed[next_row, next_col]:
                continue

            cell_cost = 1.0
            if cost_map is not None:
                cell_cost = float(cost_map[next_row, next_col])
                if not math.isfinite(cell_cost):
                    continue
            next_cost = current_cost + move_cost * cell_cost
            if next_cost >= float(best_cost[next_row, next_col]):
                continue

            best_cost[next_row, next_col] = next_cost
            came_from[(next_row, next_col)] = (row, col)
            next_heuristic = heuristic(next_row, next_col)
            heapq.heappush(
                open_heap,
                (next_cost + next_heuristic, next_heuristic, next_cost, next_row, next_col),
            )

    return None


def compute_path_length(path: Iterable[tuple[int, int]]) -> float:
    cells = list(path)
    if len(cells) <= 1:
        return 0.0

    length = 0.0
    for (row_a, col_a), (row_b, col_b) in zip(cells[:-1], cells[1:], strict=True):
        length += math.hypot(row_b - row_a, col_b - col_a)
    return float(length)


def path_has_collision(path: Iterable[tuple[int, int]], occupancy: np.ndarray) -> bool:
    return any(bool(occupancy[row, col]) for row, col in path)


def _grid_cell_to_xy(
    cell: tuple[int, int],
    grid_shape: tuple[int, int],
    image_size: tuple[int, int],
) -> tuple[float, float]:
    row, col = cell
    grid_height, grid_width = grid_shape
    image_width, image_height = image_size
    x = (col + 0.5) * (image_width / grid_width)
    y = (row + 0.5) * (image_height / grid_height)
    return float(x), float(y)


def _draw_path_elements(
    image: Image.Image,
    path: Iterable[tuple[int, int]] | None,
    start: tuple[int, int] | None,
    goal: tuple[int, int] | None,
    grid_shape: tuple[int, int],
) -> Image.Image:
    output = image.copy()
    draw = ImageDraw.Draw(output)
    line_width = max(2, output.width // 96)
    radius = max(3, output.width // 64)

    cells = list(path) if path is not None else []
    if len(cells) >= 2:
        points = [_grid_cell_to_xy(cell, grid_shape=grid_shape, image_size=output.size) for cell in cells]
        draw.line(points, fill=(255, 64, 64), width=line_width)

    if start is not None:
        x, y = _grid_cell_to_xy(start, grid_shape=grid_shape, image_size=output.size)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(64, 220, 96))
    if goal is not None:
        x, y = _grid_cell_to_xy(goal, grid_shape=grid_shape, image_size=output.size)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(255, 220, 64))
    return output


def render_occupancy_map(
    occupancy: np.ndarray,
    grid_shape: tuple[int, int],
    image_size: tuple[int, int],
    path: Iterable[tuple[int, int]] | None = None,
    start: tuple[int, int] | None = None,
    goal: tuple[int, int] | None = None,
) -> np.ndarray:
    free_rgb = np.array([240, 240, 240], dtype=np.uint8)
    obstacle_rgb = np.array([32, 32, 32], dtype=np.uint8)
    grid_rgb = np.where(occupancy[..., None], obstacle_rgb, free_rgb).astype(np.uint8)
    image = Image.fromarray(grid_rgb, mode="RGB")
    image = resize_like(image, image_size, is_mask=True)
    image = _draw_path_elements(image, path=path, start=start, goal=goal, grid_shape=grid_shape)
    return np.asarray(image)


def render_cost_map(
    cost_map: np.ndarray,
    occupancy: np.ndarray,
    grid_shape: tuple[int, int],
    image_size: tuple[int, int],
    path: Iterable[tuple[int, int]] | None = None,
    start: tuple[int, int] | None = None,
    goal: tuple[int, int] | None = None,
) -> np.ndarray:
    finite_mask = np.isfinite(cost_map)
    normalized = np.zeros(cost_map.shape, dtype=np.uint8)
    if finite_mask.any():
        finite_values = cost_map[finite_mask]
        min_cost = float(finite_values.min())
        max_cost = float(finite_values.max())
        if max_cost - min_cost > 1e-6:
            normalized[finite_mask] = np.clip(
                np.round((cost_map[finite_mask] - min_cost) / (max_cost - min_cost) * 255.0),
                0,
                255,
            ).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    heat_bgr[occupancy] = np.array([24, 24, 24], dtype=np.uint8)
    image = Image.fromarray(cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB), mode="RGB")
    image = resize_like(image, image_size)
    image = _draw_path_elements(image, path=path, start=start, goal=goal, grid_shape=grid_shape)
    return np.asarray(image)


def render_path_overlay(
    rgb: np.ndarray,
    grid_shape: tuple[int, int],
    path: Iterable[tuple[int, int]] | None,
    start: tuple[int, int] | None,
    goal: tuple[int, int] | None,
) -> np.ndarray:
    image = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
    image = _draw_path_elements(image, path=path, start=start, goal=goal, grid_shape=grid_shape)
    return np.asarray(image)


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


def _load_rgb_pair(
    dataset_root: Path,
    scene_id: str,
    frame_id: int,
    variant_name: str,
    clean_index_cache: dict[str, dict[int, dict[str, Any]]],
    variant_index_cache: dict[tuple[str, str], dict[int, dict[str, Any]]],
) -> tuple[np.ndarray, np.ndarray]:
    scene_dir = dataset_root / scene_id
    if scene_id not in clean_index_cache:
        clean_index_cache[scene_id] = _frame_record_index(scene_dir, "clean")
    clean_record = clean_index_cache[scene_id][frame_id]
    clean_root = resolve_variant_frames_path(scene_dir, "clean").parent
    clean_rgb = np.asarray(Image.open(clean_root / clean_record["paths"]["rgb"]).convert("RGB"))

    normalized_variant = normalize_variant_name(variant_name)
    if normalized_variant == "clean":
        return clean_rgb, clean_rgb.copy()

    cache_key = (scene_id, normalized_variant)
    if cache_key not in variant_index_cache:
        variant_index_cache[cache_key] = _frame_record_index(scene_dir, normalized_variant)
    variant_record = variant_index_cache[cache_key][frame_id]
    variant_root = resolve_variant_frames_path(scene_dir, normalized_variant).parent
    variant_rgb = np.asarray(Image.open(variant_root / variant_record["paths"]["rgb"]).convert("RGB"))
    return clean_rgb, variant_rgb


def _variant_prediction_records(
    run_dir: Path,
    variant_name: str,
    scene_ids: set[str] | None,
    limit_frames_per_scene: int | None,
) -> list[dict[str, Any]]:
    records = _load_jsonl(run_dir / "eval" / variant_name / "predictions.jsonl")
    if scene_ids is not None:
        records = [record for record in records if str(record["scene_id"]) in scene_ids]
    if limit_frames_per_scene is None:
        return records

    limited: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for record in records:
        scene_id = str(record["scene_id"])
        if counts.get(scene_id, 0) >= limit_frames_per_scene:
            continue
        limited.append(record)
        counts[scene_id] = counts.get(scene_id, 0) + 1
    return limited


def _scene_ids_from_records(records: Iterable[dict[str, Any]]) -> list[str]:
    return sorted({str(record["scene_id"]) for record in records})


def _limit_scene_ids(scene_ids: list[str], limit_scenes: int | None) -> set[str] | None:
    if limit_scenes is None:
        return None
    return set(scene_ids[:limit_scenes])


def _safe_mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _safe_median(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.median(np.asarray(values, dtype=np.float32)))


def evaluate_phase5_run_planning(
    dataset_root: str | Path,
    run_dir: str | Path,
    variant_names: Iterable[str] | None = None,
    scene_ids: Iterable[str] | None = None,
    limit_scenes: int | None = None,
    limit_frames_per_scene: int | None = None,
    grid_shape: tuple[int, int] = (80, 80),
    free_threshold: float = 0.5,
    obstacle_inflation_iters: int = 0,
    use_cost_map: bool = DEFAULT_USE_COST_MAP,
    obstacle_cost_weight: float = 2.0,
    start_bottom_fraction: float = 0.25,
    goal_progress_fraction: float = DEFAULT_GOAL_PROGRESS_FRACTION,
    min_progress_fraction: float = DEFAULT_MIN_PROGRESS_FRACTION,
    endpoint_snap_radius: int = DEFAULT_ENDPOINT_SNAP_RADIUS,
    output_subdir: str = "planning",
    save_visualizations: bool = True,
    max_visualizations_per_variant: int | None = None,
) -> dict[str, Any]:
    dataset_path = Path(dataset_root).resolve()
    run_path = Path(run_dir).resolve()
    planning_root = ensure_dir(run_path / output_subdir)

    requested_variants = (
        [normalize_variant_name(name) for name in variant_names]
        if variant_names is not None
        else available_prediction_variants(run_path)
    )
    variants = [variant for variant in requested_variants if (run_path / "eval" / variant / "predictions.jsonl").exists()]
    if not variants:
        raise FileNotFoundError(f"No variants with predictions.jsonl were found under {run_path / 'eval'}.")

    requested_scene_ids = None if scene_ids is None else {scene_id.strip() for scene_id in scene_ids if scene_id.strip()}
    config = {
        "dataset_root": str(dataset_path),
        "run_dir": str(run_path),
        "variants": variants,
        "scene_ids": None if requested_scene_ids is None else sorted(requested_scene_ids),
        "limit_scenes": limit_scenes,
        "limit_frames_per_scene": limit_frames_per_scene,
        "grid_shape": {"height": int(grid_shape[0]), "width": int(grid_shape[1])},
        "free_threshold": free_threshold,
        "obstacle_inflation_iters": obstacle_inflation_iters,
        "use_cost_map": use_cost_map,
        "obstacle_cost_weight": obstacle_cost_weight,
        "start_bottom_fraction": start_bottom_fraction,
        "goal_progress_fraction": goal_progress_fraction,
        "min_progress_fraction": min_progress_fraction,
        "endpoint_snap_radius": endpoint_snap_radius,
        "bev": {
            "lateral_extent_m": DEFAULT_LATERAL_EXTENT_M,
            "forward_extent_m": DEFAULT_FORWARD_EXTENT_M,
            "min_depth_m": DEFAULT_MIN_DEPTH_M,
            "ray_thickness": DEFAULT_RAY_THICKNESS,
            "free_close_iters": DEFAULT_FREE_CLOSE_ITERS,
            "free_dilation_iters": DEFAULT_FREE_DILATION_ITERS,
            "origin_radius_cells": DEFAULT_ORIGIN_RADIUS_CELLS,
        },
        "save_visualizations": save_visualizations,
        "max_visualizations_per_variant": max_visualizations_per_variant,
        "assumptions": [
            "Planning is performed on a deterministic local bird's-eye occupancy grid built from depth plus binary free-space masks.",
            "The robot start is the bottom-center reachable free cell when available, otherwise the local BEV origin.",
            "Goals use a short deterministic lookahead and fall back to the furthest reachable local cell when the visible horizon is short.",
            "A cost-aware A* planner is used by default to bias paths away from nearby obstacles while remaining deterministic.",
            "The predicted plan is invalid if A* fails after a deterministic snap-to-free correction on the predicted grid.",
            "A collision is counted when a predicted path traverses a cell marked occupied in the ground-truth grid.",
        ],
    }
    write_json(planning_root / "config.json", config)

    clean_index_cache: dict[str, dict[int, dict[str, Any]]] = {}
    variant_index_cache: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}
    label_index_cache: dict[str, dict[int, dict[str, Any]]] = {}
    intrinsics_cache: dict[str, dict[str, float]] = {}

    overall_summary: dict[str, Any] = {"run_dir": str(run_path), "variants": {}}
    for variant_name in variants:
        raw_records = _load_jsonl(run_path / "eval" / variant_name / "predictions.jsonl")
        variant_scene_ids = _scene_ids_from_records(raw_records)
        limited_scene_ids = _limit_scene_ids(variant_scene_ids, limit_scenes)
        active_scene_ids = requested_scene_ids if requested_scene_ids is not None else limited_scene_ids
        prediction_records = _variant_prediction_records(
            run_dir=run_path,
            variant_name=variant_name,
            scene_ids=active_scene_ids,
            limit_frames_per_scene=limit_frames_per_scene,
        )

        variant_root = ensure_dir(planning_root / variant_name)
        panel_root = ensure_dir(variant_root / "panels") if save_visualizations else None
        occupancy_root = ensure_dir(variant_root / "occupancy") if save_visualizations else None
        cost_map_root = ensure_dir(variant_root / "cost_maps") if save_visualizations else None
        astar_root = ensure_dir(variant_root / "astar") if save_visualizations else None
        path_overlay_root = ensure_dir(variant_root / "path_overlays") if save_visualizations else None
        plan_records: list[dict[str, Any]] = []
        saved_visualizations = 0

        benchmark_gt_lengths: list[float] = []
        success_pred_lengths: list[float] = []
        success_path_ratios: list[float] = []
        start_snap_distances: list[float] = []
        goal_snap_distances: list[float] = []
        goal_progress_values: list[float] = []
        benchmark_count = 0
        path_found_count = 0
        success_count = 0
        collision_count = 0
        invalid_count = 0
        blocked_endpoint_count = 0
        start_snapped_count = 0
        goal_snapped_count = 0
        start_origin_fallback_count = 0
        goal_progress_fallback_count = 0
        skipped_unbenchmarkable = 0

        for record in prediction_records:
            scene_id = str(record["scene_id"])
            frame_id = int(record["frame_id"])
            scene_dir = dataset_path / scene_id

            if scene_id not in label_index_cache:
                label_index_cache[scene_id] = _label_record_index(scene_dir)
            if scene_id not in clean_index_cache:
                clean_index_cache[scene_id] = _frame_record_index(scene_dir, "clean")
            if scene_id not in intrinsics_cache:
                intrinsics_cache[scene_id] = _load_scene_intrinsics(scene_dir)
            label_record = label_index_cache[scene_id].get(frame_id)
            if label_record is None:
                raise KeyError(f"Scene {scene_id} is missing a free-space label for frame {frame_id}.")

            clean_frame_record = clean_index_cache[scene_id][frame_id]
            depth = np.load(scene_dir / clean_frame_record["paths"]["depth"])
            intrinsics = intrinsics_cache[scene_id]
            gt_mask = _load_binary_mask(scene_dir / "free_space" / label_record["mask_path"])
            pred_mask = _load_binary_mask(run_path / "predictions" / variant_name / record["prediction_path"])

            gt_free_grid, bev_origin = build_local_bev_free_grid(
                free_space_mask=gt_mask,
                depth=depth,
                intrinsics=intrinsics,
                grid_shape=grid_shape,
            )
            pred_free_grid, _ = build_local_bev_free_grid(
                free_space_mask=pred_mask,
                depth=depth,
                intrinsics=intrinsics,
                grid_shape=grid_shape,
            )

            gt_occupancy = ~gt_free_grid
            pred_occupancy = ~pred_free_grid
            if obstacle_inflation_iters > 0:
                kernel = np.ones((3, 3), dtype=np.uint8)
                gt_occupancy = cv2.dilate(
                    gt_occupancy.astype(np.uint8),
                    kernel,
                    iterations=int(obstacle_inflation_iters),
                ).astype(bool)
                pred_occupancy = cv2.dilate(
                    pred_occupancy.astype(np.uint8),
                    kernel,
                    iterations=int(obstacle_inflation_iters),
                ).astype(bool)
            start, start_selection_mode = _choose_bev_start_cell(
                occupancy=gt_occupancy,
                origin=bev_origin,
                start_bottom_fraction=start_bottom_fraction,
            )
            if start_selection_mode == "bev_origin":
                start_origin_fallback_count += 1
            gt_occupancy[start] = False

            goal, goal_selection_mode, goal_progress_cells = _choose_bev_goal_with_metadata(
                free_grid=~gt_occupancy,
                start=start,
                goal_progress_fraction=goal_progress_fraction,
                min_progress_fraction=min_progress_fraction,
            )
            if goal is None:
                skipped_unbenchmarkable += 1
                plan_records.append(
                    {
                        "scene_id": scene_id,
                        "frame_id": frame_id,
                        "variant_name": variant_name,
                        "benchmarkable": False,
                        "skip_reason": "no_deterministic_start_goal",
                        "start_selection_mode": start_selection_mode,
                        "goal_selection_mode": goal_selection_mode,
                        "goal_progress_cells": int(goal_progress_cells),
                        "ground_truth_free_ratio": float(gt_free_grid.mean()),
                        "predicted_free_ratio": float(pred_free_grid.mean()),
                    }
                )
                continue
            if goal_selection_mode == "fallback_furthest_reachable":
                goal_progress_fallback_count += 1
            goal_progress_values.append(float(goal_progress_cells))

            gt_cost_map = build_cost_map(gt_occupancy, obstacle_cost_weight) if use_cost_map else None
            gt_path = astar_search(gt_occupancy, start=start, goal=goal, cost_map=gt_cost_map)
            if gt_path is None:
                skipped_unbenchmarkable += 1
                plan_records.append(
                    {
                        "scene_id": scene_id,
                        "frame_id": frame_id,
                        "variant_name": variant_name,
                        "benchmarkable": False,
                        "skip_reason": "ground_truth_astar_failed",
                        "start_selection_mode": start_selection_mode,
                        "goal_selection_mode": goal_selection_mode,
                        "goal_progress_cells": int(goal_progress_cells),
                        "start_cell": {"row": int(start[0]), "col": int(start[1])},
                        "goal_cell": {"row": int(goal[0]), "col": int(goal[1])},
                        "ground_truth_free_ratio": float(gt_free_grid.mean()),
                        "predicted_free_ratio": float(pred_free_grid.mean()),
                    }
                )
                continue

            benchmark_count += 1
            gt_path_length = compute_path_length(gt_path)
            benchmark_gt_lengths.append(gt_path_length)

            planned_start, planned_start_snap_distance = snap_to_nearest_free_with_distance(
                pred_occupancy,
                start,
                max_radius=endpoint_snap_radius,
            )
            planned_goal, planned_goal_snap_distance = snap_to_nearest_free_with_distance(
                pred_occupancy,
                goal,
                max_radius=endpoint_snap_radius,
            )
            pred_start_blocked = planned_start is None
            pred_goal_blocked = planned_goal is None
            if planned_start_snap_distance is not None and planned_start_snap_distance > 0:
                start_snapped_count += 1
                start_snap_distances.append(float(planned_start_snap_distance))
            if planned_goal_snap_distance is not None and planned_goal_snap_distance > 0:
                goal_snapped_count += 1
                goal_snap_distances.append(float(planned_goal_snap_distance))
            pred_cost_map = build_cost_map(pred_occupancy, obstacle_cost_weight) if use_cost_map else None
            pred_path = None if (pred_start_blocked or pred_goal_blocked) else astar_search(
                pred_occupancy,
                start=planned_start,
                goal=planned_goal,
                cost_map=pred_cost_map,
            )
            path_found = pred_path is not None
            if path_found:
                path_found_count += 1
            else:
                invalid_count += 1
            if pred_start_blocked or pred_goal_blocked:
                blocked_endpoint_count += 1

            collision = bool(path_found and path_has_collision(pred_path or [], gt_occupancy))
            if collision:
                collision_count += 1

            success = bool(path_found and not collision)
            pred_path_length = compute_path_length(pred_path or []) if path_found else None
            path_length_ratio = (
                float(pred_path_length / gt_path_length)
                if success and pred_path_length is not None and gt_path_length > 0.0
                else None
            )
            if success:
                success_count += 1
                if pred_path_length is not None:
                    success_pred_lengths.append(pred_path_length)
                if path_length_ratio is not None:
                    success_path_ratios.append(path_length_ratio)

            plan_record: dict[str, Any] = {
                "scene_id": scene_id,
                "frame_id": frame_id,
                "variant_name": variant_name,
                "benchmarkable": True,
                "skip_reason": None,
                "planner_mode": "cost_map" if use_cost_map else "occupancy",
                "start_selection_mode": start_selection_mode,
                "goal_selection_mode": goal_selection_mode,
                "goal_progress_cells": int(goal_progress_cells),
                "start_cell": {"row": int(start[0]), "col": int(start[1])},
                "goal_cell": {"row": int(goal[0]), "col": int(goal[1])},
                "planned_start_cell": (
                    None if planned_start is None else {"row": int(planned_start[0]), "col": int(planned_start[1])}
                ),
                "planned_goal_cell": (
                    None if planned_goal is None else {"row": int(planned_goal[0]), "col": int(planned_goal[1])}
                ),
                "planned_start_snap_distance": planned_start_snap_distance,
                "planned_goal_snap_distance": planned_goal_snap_distance,
                "ground_truth_free_ratio": float(gt_free_grid.mean()),
                "predicted_free_ratio": float(pred_free_grid.mean()),
                "ground_truth_path_length": gt_path_length,
                "predicted_path_length": pred_path_length,
                "path_length_ratio": path_length_ratio,
                "path_found": path_found,
                "planning_success": success,
                "invalid_path": not path_found,
                "collision": collision,
                "predicted_start_blocked": pred_start_blocked,
                "predicted_goal_blocked": pred_goal_blocked,
                "predicted_path_cells": (
                    [{"row": int(row), "col": int(col)} for row, col in pred_path]
                    if pred_path is not None
                    else None
                ),
                "panel_path": None,
                "occupancy_path": None,
                "cost_map_path": None,
                "astar_path": None,
                "path_overlay_path": None,
            }

            should_save_visualization = (
                save_visualizations
                and panel_root is not None
                and occupancy_root is not None
                and cost_map_root is not None
                and astar_root is not None
                and path_overlay_root is not None
                and (
                    max_visualizations_per_variant is None
                    or saved_visualizations < max_visualizations_per_variant
                )
            )
            if should_save_visualization:
                clean_rgb, variant_rgb = _load_rgb_pair(
                    dataset_root=dataset_path,
                    scene_id=scene_id,
                    frame_id=frame_id,
                    variant_name=variant_name,
                    clean_index_cache=clean_index_cache,
                    variant_index_cache=variant_index_cache,
                )
                prediction_overlay = np.asarray(
                    Image.open(run_path / "predictions" / variant_name / record["overlay_path"]).convert("RGB")
                )
                clean_image = resize_like(Image.fromarray(clean_rgb), prediction_overlay.shape[1::-1])
                variant_image = resize_like(Image.fromarray(variant_rgb), prediction_overlay.shape[1::-1])
                occupancy_rgb = render_occupancy_map(
                    occupancy=pred_occupancy,
                    grid_shape=grid_shape,
                    image_size=prediction_overlay.shape[1::-1],
                    path=None,
                    start=planned_start,
                    goal=planned_goal,
                )
                visual_cost_map = pred_cost_map
                if visual_cost_map is None:
                    visual_cost_map = build_cost_map(pred_occupancy, obstacle_cost_weight)
                cost_map_rgb = render_cost_map(
                    cost_map=visual_cost_map,
                    occupancy=pred_occupancy,
                    grid_shape=grid_shape,
                    image_size=prediction_overlay.shape[1::-1],
                    path=None,
                    start=planned_start,
                    goal=planned_goal,
                )
                astar_rgb = render_cost_map(
                    cost_map=visual_cost_map,
                    occupancy=pred_occupancy,
                    grid_shape=grid_shape,
                    image_size=prediction_overlay.shape[1::-1],
                    path=pred_path,
                    start=planned_start,
                    goal=planned_goal,
                )
                path_overlay = render_path_overlay(
                    rgb=prediction_overlay,
                    grid_shape=grid_shape,
                    path=pred_path,
                    start=planned_start,
                    goal=planned_goal,
                )

                scene_panel_root = ensure_dir(panel_root / scene_id)
                scene_occ_root = ensure_dir(occupancy_root / scene_id)
                scene_cost_root = ensure_dir(cost_map_root / scene_id)
                scene_astar_root = ensure_dir(astar_root / scene_id)
                scene_path_root = ensure_dir(path_overlay_root / scene_id)
                panel_path = scene_panel_root / f"{frame_id:06d}_planning_panel.png"
                occupancy_path = scene_occ_root / f"{frame_id:06d}_occupancy.png"
                cost_map_path = scene_cost_root / f"{frame_id:06d}_cost_map.png"
                astar_path = scene_astar_root / f"{frame_id:06d}_astar.png"
                path_overlay_path = scene_path_root / f"{frame_id:06d}_path.png"

                panel = draw_panel(
                    [
                        ("clean rgb", clean_image),
                        (f"input {variant_name}", variant_image),
                        ("free-space pred", Image.fromarray(prediction_overlay)),
                        ("occupancy map", Image.fromarray(occupancy_rgb)),
                        ("cost map", Image.fromarray(cost_map_rgb)),
                        ("A* plan", Image.fromarray(astar_rgb)),
                        ("robot-view path", Image.fromarray(path_overlay)),
                    ]
                )
                panel.save(panel_path)
                Image.fromarray(occupancy_rgb).save(occupancy_path)
                Image.fromarray(cost_map_rgb).save(cost_map_path)
                Image.fromarray(astar_rgb).save(astar_path)
                Image.fromarray(path_overlay).save(path_overlay_path)

                plan_record["panel_path"] = _relative_to_output(panel_path, variant_root)
                plan_record["occupancy_path"] = _relative_to_output(occupancy_path, variant_root)
                plan_record["cost_map_path"] = _relative_to_output(cost_map_path, variant_root)
                plan_record["astar_path"] = _relative_to_output(astar_path, variant_root)
                plan_record["path_overlay_path"] = _relative_to_output(path_overlay_path, variant_root)
                saved_visualizations += 1

            plan_records.append(plan_record)

        summary = {
            "variant_name": variant_name,
            "planner_mode": "cost_map" if use_cost_map else "occupancy",
            "num_frames": len(prediction_records),
            "num_scenes": len(_scene_ids_from_records(prediction_records)),
            "num_benchmark_frames": benchmark_count,
            "num_unbenchmarkable_frames": skipped_unbenchmarkable,
            "num_path_found": path_found_count,
            "num_planning_success": success_count,
            "num_invalid_paths": invalid_count,
            "num_collisions": collision_count,
            "num_blocked_endpoints": blocked_endpoint_count,
            "num_start_snapped": start_snapped_count,
            "num_goal_snapped": goal_snapped_count,
            "num_goal_progress_fallback": goal_progress_fallback_count,
            "num_origin_start_fallback": start_origin_fallback_count,
            "planning_success_rate": float(success_count / benchmark_count if benchmark_count else 0.0),
            "path_found_rate": float(path_found_count / benchmark_count if benchmark_count else 0.0),
            "invalid_path_rate": float(invalid_count / benchmark_count if benchmark_count else 0.0),
            "collision_rate": float(collision_count / benchmark_count if benchmark_count else 0.0),
            "collision_given_path_rate": float(collision_count / path_found_count if path_found_count else 0.0),
            "mean_ground_truth_path_length": _safe_mean(benchmark_gt_lengths),
            "mean_predicted_path_length_success_only": _safe_mean(success_pred_lengths),
            "mean_path_length_ratio_success_only": _safe_mean(success_path_ratios),
            "median_path_length_ratio_success_only": _safe_median(success_path_ratios),
            "mean_start_snap_distance_snapped_only": _safe_mean(start_snap_distances),
            "mean_goal_snap_distance_snapped_only": _safe_mean(goal_snap_distances),
            "mean_goal_progress_cells": _safe_mean(goal_progress_values),
            "min_goal_progress_cells": (int(min(goal_progress_values)) if goal_progress_values else None),
            "max_goal_progress_cells": (int(max(goal_progress_values)) if goal_progress_values else None),
            "saved_visualizations": int(saved_visualizations),
        }

        write_jsonl(variant_root / "plans.jsonl", plan_records)
        write_json(variant_root / "summary.json", summary)
        overall_summary["variants"][variant_name] = summary

    write_json(planning_root / "summary.json", overall_summary)
    return overall_summary


def _select_common_frame_for_variants(
    planning_root: Path,
    variant_names: list[str],
) -> tuple[str, int] | None:
    variant_pairs: list[set[tuple[str, int]]] = []
    for variant_name in variant_names:
        plan_records = _load_jsonl(planning_root / variant_name / "plans.jsonl")
        valid_pairs = {
            (str(record["scene_id"]), int(record["frame_id"]))
            for record in plan_records
            if bool(record.get("benchmarkable"))
        }
        if not valid_pairs:
            return None
        variant_pairs.append(valid_pairs)

    common_pairs = set.intersection(*variant_pairs)
    if not common_pairs:
        return None
    return sorted(common_pairs)[0]


def render_qualitative_variant_strip(
    dataset_root: str | Path,
    run_dir: str | Path,
    variant_names: Iterable[str],
    scene_id: str | None = None,
    frame_id: int | None = None,
    planning_subdir: str = "planning",
    output_path: str | Path | None = None,
) -> Path:
    dataset_path = Path(dataset_root).resolve()
    run_path = Path(run_dir).resolve()
    planning_root = run_path / planning_subdir
    planning_config = _load_json(planning_root / "config.json")
    grid_shape = (
        int(planning_config["grid_shape"]["height"]),
        int(planning_config["grid_shape"]["width"]),
    )
    variants = [normalize_variant_name(name) for name in variant_names]
    if not variants:
        raise ValueError("At least one variant is required to render a qualitative strip.")

    if scene_id is None or frame_id is None:
        selected = _select_common_frame_for_variants(planning_root, variants)
        if selected is None:
            raise RuntimeError(f"No common benchmarkable frame was found for variants {variants}.")
        scene_id, frame_id = selected

    clean_index_cache: dict[str, dict[int, dict[str, Any]]] = {}
    variant_index_cache: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}
    scene_dir = dataset_path / scene_id
    gt_overlay = np.asarray(Image.open(scene_dir / "free_space" / "overlays" / f"{frame_id:06d}.png").convert("RGB"))
    clean_rgb, _ = _load_rgb_pair(
        dataset_root=dataset_path,
        scene_id=scene_id,
        frame_id=frame_id,
        variant_name="clean",
        clean_index_cache=clean_index_cache,
        variant_index_cache=variant_index_cache,
    )
    base_size = gt_overlay.shape[1::-1]
    tiles: list[tuple[str, Image.Image]] = [
        ("clean rgb", resize_like(Image.fromarray(clean_rgb), base_size)),
        ("gt free-space", Image.fromarray(gt_overlay)),
    ]

    for variant_name in variants:
        plan_records = _load_jsonl(planning_root / variant_name / "plans.jsonl")
        record = next(
            (
                item
                for item in plan_records
                if str(item["scene_id"]) == scene_id and int(item["frame_id"]) == int(frame_id)
            ),
            None,
        )
        if record is None:
            continue
        if record.get("panel_path"):
            planning_panel = Image.open(planning_root / variant_name / record["panel_path"]).convert("RGB")
            title = variant_name
            if bool(record.get("planning_success")):
                title = f"{variant_name} success"
            elif bool(record.get("collision")):
                title = f"{variant_name} collision"
            else:
                title = f"{variant_name} invalid"
            tiles.append((title, planning_panel))
            continue
        clean_rgb, variant_rgb = _load_rgb_pair(
            dataset_root=dataset_path,
            scene_id=scene_id,
            frame_id=int(frame_id),
            variant_name=variant_name,
            clean_index_cache=clean_index_cache,
            variant_index_cache=variant_index_cache,
        )
        variant_rgb = np.asarray(resize_like(Image.fromarray(variant_rgb), base_size))
        overlay_path = run_path / "predictions" / variant_name / scene_id / "overlays" / f"{int(frame_id):06d}.png"
        prediction_overlay = np.asarray(Image.open(overlay_path).convert("RGB"))
        start = None
        goal = None
        path = None
        if record.get("planned_start_cell") is not None:
            start = (int(record["planned_start_cell"]["row"]), int(record["planned_start_cell"]["col"]))
        elif record.get("start_cell") is not None:
            start = (int(record["start_cell"]["row"]), int(record["start_cell"]["col"]))
        if record.get("planned_goal_cell") is not None:
            goal = (int(record["planned_goal_cell"]["row"]), int(record["planned_goal_cell"]["col"]))
        elif record.get("goal_cell") is not None:
            goal = (int(record["goal_cell"]["row"]), int(record["goal_cell"]["col"]))
        if record.get("predicted_path_cells") is not None:
            path = [
                (int(item["row"]), int(item["col"]))
                for item in record["predicted_path_cells"]
            ]
        if record.get("path_overlay_path"):
            path_overlay = np.asarray(Image.open(planning_root / variant_name / record["path_overlay_path"]).convert("RGB"))
        else:
            path_overlay = render_path_overlay(
                rgb=prediction_overlay,
                grid_shape=grid_shape,
                path=path,
                start=start,
                goal=goal,
            )

        title = variant_name
        if bool(record.get("planning_success")):
            title = f"{variant_name} success"
        elif bool(record.get("collision")):
            title = f"{variant_name} collision"
        else:
            title = f"{variant_name} invalid"
        tiles.append((title, Image.fromarray(path_overlay)))

    panel = draw_panel(tiles)
    if output_path is None:
        output_file = planning_root / f"qualitative_{scene_id}_{int(frame_id):06d}.png"
    else:
        output_file = Path(output_path).resolve()
        ensure_dir(output_file.parent)
    panel.save(output_file)
    return output_file


# ── Scene-level BEV accumulation ──────────────────────────────────────────


def accumulate_scene_bev(
    scene_dir: str | Path,
    variant_name: str,
    seg_run_dir: str | Path,
    grid_size: int = 200,
    resolution_m: float = 0.05,
    map_extent_m: float = 0.0,
    use_gt: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Accumulate per-frame BEV observations into a scene-level occupancy grid.

    Uses vectorised log-odds fusion across all frames for a scene.

    Parameters
    ----------
    scene_dir : path to scene (e.g. data/habitat/replica_cad/apt_0)
    variant_name : degradation variant (e.g. "clean", "q4")
    seg_run_dir : path to segmentation run output (has eval/{variant}/predictions.jsonl)
    grid_size : cells per side of the accumulated grid
    resolution_m : metres per cell
    map_extent_m : half-extent of the map in metres
    use_gt : if True use GT free-space labels instead of predictions

    Returns
    -------
    occupancy : (grid_size, grid_size) bool — True = occupied
    observed : (grid_size, grid_size) bool — True = has been observed
    meta : dict with map bounds, resolution, etc.
    """
    scene_path = Path(scene_dir).resolve()
    run_path = Path(seg_run_dir).resolve()
    norm_variant = normalize_variant_name(variant_name)

    # Auto-compute map extent from grid size and resolution
    if map_extent_m <= 0:
        map_extent_m = grid_size * resolution_m / 2.0

    # Load frame metadata for poses
    base_frames = _load_jsonl(scene_path / "frames.jsonl")
    intrinsics = _load_scene_intrinsics(scene_path)

    # Load prediction index
    pred_index: dict[int, dict[str, Any]] = {}
    if not use_gt:
        pred_jsonl = run_path / "eval" / norm_variant / "predictions.jsonl"
        if pred_jsonl.exists():
            for rec in _load_jsonl(pred_jsonl):
                if str(rec["scene_id"]) == scene_path.name:
                    pred_index[int(rec["frame_id"])] = rec

    # Load label index for GT
    label_index = _label_record_index(scene_path)

    # Log-odds grid
    log_odds = np.zeros((grid_size, grid_size), dtype=np.float32)
    LOG_FREE = -0.65
    LOG_OCC = 1.35
    LOG_CLAMP = 5.0

    for frame_rec in base_frames:
        fid = int(frame_rec["frame_id"])

        # Get free-space mask
        if use_gt:
            label_rec = label_index.get(fid)
            if label_rec is None:
                continue
            mask = _load_binary_mask(scene_path / "free_space" / label_rec["mask_path"])
        else:
            pred_rec = pred_index.get(fid)
            if pred_rec is None:
                continue
            mask_path = run_path / "predictions" / norm_variant / pred_rec["prediction_path"]
            if not mask_path.exists():
                continue
            mask = _load_binary_mask(mask_path)

        # Load depth
        depth_path = scene_path / "depth" / f"{fid:06d}.npy"
        if not depth_path.exists():
            continue
        depth = np.load(depth_path).astype(np.float32)

        # Build local BEV for free-space (80×80)
        local_free, _ = build_local_bev_free_grid(
            free_space_mask=mask,
            depth=depth,
            intrinsics=intrinsics,
            grid_shape=(80, 80),
        )

        # Build "observed" local BEV using ALL valid depth pixels
        # This tells us which cells in the local BEV actually have observations
        all_mask = np.ones_like(mask, dtype=bool)
        local_observed, _ = build_local_bev_free_grid(
            free_space_mask=all_mask,
            depth=depth,
            intrinsics=intrinsics,
            grid_shape=(80, 80),
        )

        # Get agent pose
        agent_pos = frame_rec["agent_position_xyz"]
        yaw_deg = frame_rec.get("yaw_deg", 0.0)
        yaw_rad = math.radians(float(yaw_deg))
        agent_x = float(agent_pos[0])
        agent_z = float(agent_pos[2])

        # Vectorised transform: local BEV cells → world → global grid
        H_local, W_local = local_free.shape
        lr_arr, lc_arr = np.meshgrid(np.arange(H_local), np.arange(W_local), indexing="ij")
        lr_flat = lr_arr.ravel()
        lc_flat = lc_arr.ravel()

        lateral_ext = 4.0
        forward_ext = 8.0
        local_x = (lc_flat / max(W_local - 1, 1) * 2 - 1) * lateral_ext
        local_z = (1 - lr_flat / max(H_local - 1, 1)) * forward_ext

        cos_y = math.cos(yaw_rad)
        sin_y = math.sin(yaw_rad)
        wx = agent_x + local_x * cos_y - local_z * sin_y
        wz = agent_z + local_x * sin_y + local_z * cos_y

        # World → global grid
        gc = np.round((wx + map_extent_m) / resolution_m).astype(int)
        gr = np.round((-wz + map_extent_m) / resolution_m).astype(int)

        valid = (gc >= 0) & (gc < grid_size) & (gr >= 0) & (gr < grid_size)
        gc_v = gc[valid]
        gr_v = gr[valid]
        is_free = local_free.ravel()[valid]
        is_observed = local_observed.ravel()[valid]

        # Only update log-odds for cells that have actual observations
        free_mask = is_free & is_observed
        occ_mask = ~is_free & is_observed
        # Use np.add.at for correct accumulation
        np.add.at(log_odds, (gr_v[free_mask], gc_v[free_mask]), LOG_FREE)
        np.add.at(log_odds, (gr_v[occ_mask], gc_v[occ_mask]), LOG_OCC)

    # Clamp
    np.clip(log_odds, -LOG_CLAMP, LOG_CLAMP, out=log_odds)

    occupancy = log_odds > 0.25
    observed = np.abs(log_odds) > 0.01

    meta = {
        "grid_size": grid_size,
        "resolution_m": resolution_m,
        "map_extent_m": map_extent_m,
        "num_frames": len(base_frames),
        "scene_id": scene_path.name,
    }
    return occupancy, observed, meta


def choose_fixed_start_goal(
    gt_occupancy: np.ndarray,
    gt_observed: np.ndarray,
    seed: int = 7,
) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
    """Choose deterministic fixed start and goal on the GT accumulated grid.

    Start: centroid of the bottom-25% observed free cells.
    Goal: furthest reachable free cell from start (BFS).
    """
    free = gt_observed & ~gt_occupancy
    free_coords = np.argwhere(free)
    if len(free_coords) < 10:
        return None, None

    # Start: centroid of bottom-25% free cells (highest row indices)
    row_max = free_coords[:, 0].max()
    row_threshold = row_max - int(0.25 * (row_max - free_coords[:, 0].min()))
    bottom_cells = free_coords[free_coords[:, 0] >= row_threshold]
    if len(bottom_cells) == 0:
        bottom_cells = free_coords
    start_r = int(np.median(bottom_cells[:, 0]))
    start_c = int(np.median(bottom_cells[:, 1]))

    # Snap to nearest free cell
    if not free[start_r, start_c]:
        dists = np.abs(free_coords[:, 0] - start_r) + np.abs(free_coords[:, 1] - start_c)
        nearest = free_coords[np.argmin(dists)]
        start_r, start_c = int(nearest[0]), int(nearest[1])

    start = (start_r, start_c)

    # Goal: BFS from start, find furthest reachable free cell
    H, W = gt_occupancy.shape
    visited = np.zeros((H, W), dtype=bool)
    visited[start] = True
    queue = [start]
    furthest = start
    max_dist = 0

    head = 0
    while head < len(queue):
        r, c = queue[head]
        head += 1
        dist = abs(r - start[0]) + abs(c - start[1])
        if dist > max_dist:
            max_dist = dist
            furthest = (r, c)
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and not visited[nr, nc] and free[nr, nc]:
                visited[nr, nc] = True
                queue.append((nr, nc))

    if max_dist < 10:
        return None, None

    return start, furthest
