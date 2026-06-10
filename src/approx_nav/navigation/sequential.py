from __future__ import annotations

import hashlib
import json
import math
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import cv2
import habitat_sim
import numpy as np
import torch
from habitat_sim.utils.common import quat_from_angle_axis
from habitat_sim.utils.settings import default_sim_settings, make_cfg
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from approx_nav.frontend import ApproxFrontEndEmulator, config_from_variant_name
from approx_nav.labeling.free_space import render_free_space_overlay
from approx_nav.perception import build_model, normalize_variant_name
from approx_nav.planning.offline import (
    DEFAULT_FORWARD_EXTENT_M,
    DEFAULT_LATERAL_EXTENT_M,
    DEFAULT_MIN_DEPTH_M,
    DEFAULT_ORIGIN_RADIUS_CELLS,
    DEFAULT_RAY_THICKNESS,
    astar_search,
    build_cost_map,
    build_local_bev_free_grid,
    draw_panel,
    render_cost_map,
    render_occupancy_map,
    render_path_overlay,
    snap_to_nearest_free_with_distance,
)
from approx_nav.utils.io import ensure_dir, resolve_path, write_json, write_jsonl

if hasattr(Image, "Resampling"):
    BILINEAR_RESAMPLE = Image.Resampling.BILINEAR
    NEAREST_RESAMPLE = Image.Resampling.NEAREST
else:  # Pillow < 9.1 compatibility
    BILINEAR_RESAMPLE = Image.BILINEAR
    NEAREST_RESAMPLE = Image.NEAREST

GLOBAL_MAP_FREE_LOG_ODDS_UPDATE = -0.65
GLOBAL_MAP_OCCUPIED_LOG_ODDS_UPDATE = 1.35
GLOBAL_MAP_FREE_THRESHOLD = -0.25
GLOBAL_MAP_OCCUPIED_THRESHOLD = 0.25
GLOBAL_MAP_LOG_ODDS_CLAMP = 5.0
GLOBAL_PLANNER_RESOLUTION_M = 0.10
GLOBAL_PLANNER_UNKNOWN_COST_PENALTY = 2.0
CONTROLLER_SAFETY_DILATION_ITERS = 0
CONTROLLER_FORWARD_BLOCK_CELLS = 2
CONTROLLER_FORWARD_BLOCK_HALF_WIDTH = 1
CONTROLLER_SIDE_CLEARANCE_CELLS = 4


@dataclass(frozen=True)
class Phase5ModelBundle:
    model: torch.nn.Module
    model_name: str
    image_size: tuple[int, int]
    decision_threshold: float
    checkpoint_path: Path
    device: torch.device


@dataclass(frozen=True)
class PlanningStepSnapshot:
    position_xyz: np.ndarray
    yaw_deg: float
    occupancy: np.ndarray
    cost_map: np.ndarray
    path: tuple[tuple[int, int], ...] | None
    observed_free: np.ndarray
    observed_occupied: np.ndarray


@dataclass(frozen=True)
class TopdownTransform:
    min_x: float
    min_z: float
    max_x: float
    max_z: float
    resolution_m_per_px: float
    width: int
    height: int

    def world_to_canvas_point(self, point: np.ndarray) -> tuple[int, int]:
        x = int(
            np.clip(
                np.round((float(point[0]) - self.min_x) / self.resolution_m_per_px),
                0,
                self.width - 1,
            )
        )
        y = int(
            np.clip(
                np.round((self.max_z - float(point[2])) / self.resolution_m_per_px),
                0,
                self.height - 1,
            )
        )
        return x, y


@dataclass(frozen=True)
class GroundTruthTopdownMap:
    navigable_mask: np.ndarray
    transform: TopdownTransform


def _load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _normalize_episode_id(episode_id: str) -> str:
    cleaned = episode_id.strip()
    if not cleaned:
        raise ValueError("Episode ids must be non-empty.")
    return cleaned if cleaned.startswith("episode_") else f"episode_{int(cleaned):06d}"


def normalize_variant_list(variant_names: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    normalized: list[str] = []
    for variant_name in variant_names:
        variant = normalize_variant_name(variant_name)
        if variant not in seen:
            normalized.append(variant)
            seen.add(variant)
    return normalized


def resolve_device(requested_device: str) -> torch.device:
    if requested_device == "cpu":
        return torch.device("cpu")
    if requested_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available in the current environment.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_phase5_model_bundle(run_dir: str | Path, device: torch.device) -> Phase5ModelBundle:
    run_path = Path(run_dir).resolve()
    config = _load_json(run_path / "config.json")
    summary = _load_json(run_path / "summary.json")

    learning_baseline = summary.get("learning_baseline")
    if learning_baseline is None:
        raise ValueError(f"{run_path} does not contain a learning_baseline summary.")

    checkpoint_path = Path(learning_baseline.get("checkpoint_path", ""))
    if not checkpoint_path.is_absolute():
        checkpoint_path = (run_path / checkpoint_path).resolve()
    if not checkpoint_path.exists():
        checkpoint_path = run_path / f"{config['model']}_best.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Could not locate a Phase 5 checkpoint under {run_path}.")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_name = str(checkpoint.get("model_name", config["model"])).strip().lower()
    image_size = tuple(int(value) for value in checkpoint.get("image_size", [config["image_height"], config["image_width"]]))
    threshold = float(checkpoint.get("decision_threshold", config.get("decision_threshold", 0.5)))

    model = build_model(model_name).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return Phase5ModelBundle(
        model=model,
        model_name=model_name,
        image_size=(int(image_size[0]), int(image_size[1])),
        decision_threshold=threshold,
        checkpoint_path=checkpoint_path.resolve(),
        device=device,
    )


def _build_navigation_simulator_config(
    episode_info: dict[str, Any],
    *,
    forward_step_m: float,
    turn_angle_deg: float,
) -> habitat_sim.Configuration:
    camera_cfg = episode_info["camera"]

    sim_settings = default_sim_settings.copy()
    sim_settings.update(
        {
            "scene_dataset_config_file": str(episode_info["scene_dataset_config_file"]),
            "scene": str(episode_info["scene_id"]),
            "width": int(camera_cfg["width"]),
            "height": int(camera_cfg["height"]),
            "hfov": float(camera_cfg["hfov_deg"]),
            "sensor_height": float(camera_cfg["sensor_height_m"]),
            "seed": int(episode_info["sampling"]["seed"]),
            "default_agent": 0,
            "default_agent_navmesh": True,
            "color_sensor": True,
            "depth_sensor": True,
            "semantic_sensor": True,
            "enable_physics": False,
        }
    )

    habitat_config = make_cfg(sim_settings)
    habitat_config.sim_cfg.load_semantic_mesh = True
    habitat_config.sim_cfg.enable_physics = False
    habitat_config.sim_cfg.random_seed = int(episode_info["sampling"]["seed"])
    agent_config = habitat_config.agents[0]
    agent_config.action_space = {
        "move_forward": habitat_sim.agent.ActionSpec(
            "move_forward",
            habitat_sim.agent.ActuationSpec(amount=float(forward_step_m)),
        ),
        "turn_left": habitat_sim.agent.ActionSpec(
            "turn_left",
            habitat_sim.agent.ActuationSpec(amount=float(turn_angle_deg)),
        ),
        "turn_right": habitat_sim.agent.ActionSpec(
            "turn_right",
            habitat_sim.agent.ActuationSpec(amount=float(turn_angle_deg)),
        ),
    }
    return habitat_config


def _set_agent_pose(agent: habitat_sim.agent.Agent, position_xyz: np.ndarray, yaw_deg: float) -> None:
    agent_state = habitat_sim.AgentState()
    agent_state.position = np.asarray(position_xyz, dtype=np.float32)
    agent_state.rotation = quat_from_angle_axis(
        math.radians(float(yaw_deg)),
        np.array([0.0, 1.0, 0.0], dtype=np.float32),
    )
    agent.set_state(
        agent_state,
        reset_sensors=True,
        infer_sensor_states=True,
        is_initial=False,
    )


def _resize_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    image = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    resized = image.resize(size, resample=NEAREST_RESAMPLE)
    return np.asarray(resized, dtype=np.uint8) >= 128


@torch.inference_mode()
def predict_free_space_mask(bundle: Phase5ModelBundle, rgb: np.ndarray) -> np.ndarray:
    image = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
    target_size = (int(bundle.image_size[1]), int(bundle.image_size[0]))
    if image.size != target_size:
        image = image.resize(target_size, resample=BILINEAR_RESAMPLE)
    image_np = np.asarray(image, dtype=np.float32) / 255.0
    image_tensor = torch.from_numpy(np.transpose(image_np, (2, 0, 1))[None, ...]).to(bundle.device)
    logits = bundle.model(image_tensor)
    probabilities = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()
    small_mask = probabilities >= float(bundle.decision_threshold)
    return _resize_mask(small_mask.astype(np.uint8), size=rgb.shape[1::-1])


def _seeded_rng(seed: int, scene_id: str, episode_id: str, step_index: int) -> np.random.Generator:
    payload = f"{seed}:{scene_id}:{episode_id}:{step_index}".encode("utf-8")
    hashed_seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], byteorder="little", signed=False)
    return np.random.default_rng(hashed_seed)


def _horizontal_distance(point_a: np.ndarray, point_b: np.ndarray) -> float:
    delta = np.asarray(point_b, dtype=np.float32) - np.asarray(point_a, dtype=np.float32)
    return float(np.linalg.norm(delta[[0, 2]]))


def _find_nearest_route_index(
    current_position: np.ndarray,
    route_points: list[np.ndarray],
    start_index: int,
) -> int:
    best_index = start_index
    best_distance = float("inf")
    for index in range(max(0, start_index), len(route_points)):
        distance = _horizontal_distance(current_position, route_points[index])
        if distance <= best_distance + 1e-6:
            best_distance = distance
            best_index = index
            continue
        if index > best_index + 8:
            break
    return best_index


def _choose_route_subgoal(
    route_points: list[np.ndarray],
    cumulative_distances: list[float],
    current_index: int,
    lookahead_m: float,
) -> tuple[np.ndarray, int]:
    current_distance = float(cumulative_distances[current_index])
    target_distance = current_distance + float(lookahead_m)
    target_index = current_index
    while target_index + 1 < len(route_points) and cumulative_distances[target_index] < target_distance:
        target_index += 1
    return route_points[target_index], target_index


def _world_delta_to_local(
    target_position: np.ndarray,
    current_position: np.ndarray,
    current_yaw_deg: float,
) -> tuple[float, float]:
    delta = np.asarray(target_position, dtype=np.float32) - np.asarray(current_position, dtype=np.float32)
    dx = float(delta[0])
    dz = float(delta[2])
    yaw_rad = math.radians(float(current_yaw_deg))
    right_x = math.cos(yaw_rad)
    right_z = math.sin(yaw_rad)
    forward_x = math.sin(yaw_rad)
    forward_z = -math.cos(yaw_rad)
    local_x = dx * right_x + dz * right_z
    local_z = dx * forward_x + dz * forward_z
    return float(local_x), float(local_z)


def _clamp_local_goal(
    local_x: float,
    local_z: float,
    *,
    lateral_extent_m: float,
    forward_extent_m: float,
) -> tuple[float, float] | None:
    if local_z <= 0.10:
        return None

    scale = 1.0
    if abs(local_x) > float(lateral_extent_m):
        scale = min(scale, float(lateral_extent_m) / abs(local_x))
    if local_z > float(forward_extent_m):
        scale = min(scale, float(forward_extent_m) / local_z)
    if scale < 1.0:
        local_x *= scale
        local_z *= scale
    return float(local_x), float(max(local_z, 0.10))


def _local_goal_to_grid_cell(
    local_goal: tuple[float, float],
    *,
    grid_shape: tuple[int, int],
    lateral_extent_m: float,
    forward_extent_m: float,
) -> tuple[int, int]:
    local_x, local_z = local_goal
    grid_height, grid_width = grid_shape
    col = int(
        np.clip(
            np.round((local_x + float(lateral_extent_m)) / (2.0 * float(lateral_extent_m)) * (grid_width - 1)),
            0,
            grid_width - 1,
        )
    )
    row = int(
        np.clip(
            np.round((float(forward_extent_m) - local_z) / float(forward_extent_m) * (grid_height - 1)),
            0,
            grid_height - 1,
        )
    )
    return row, col


def _grid_cell_to_local_point(
    cell: tuple[int, int],
    *,
    grid_shape: tuple[int, int],
    lateral_extent_m: float,
    forward_extent_m: float,
) -> tuple[float, float]:
    row, col = cell
    grid_height, grid_width = grid_shape
    local_x = (float(col) / max(grid_width - 1, 1)) * (2.0 * float(lateral_extent_m)) - float(lateral_extent_m)
    local_z = float(forward_extent_m) - (float(row) / max(grid_height - 1, 1)) * float(forward_extent_m)
    return float(local_x), float(local_z)


def _normalize_angle_deg(angle_deg: float) -> float:
    return float((angle_deg + 180.0) % 360.0 - 180.0)


def _forward_motion_is_blocked(
    *,
    occupancy: np.ndarray | None,
    start_cell: tuple[int, int] | None,
    forward_cells: int = CONTROLLER_FORWARD_BLOCK_CELLS,
    lateral_half_width: int = CONTROLLER_FORWARD_BLOCK_HALF_WIDTH,
) -> bool:
    if occupancy is None or start_cell is None:
        return False
    row, col = int(start_cell[0]), int(start_cell[1])
    row_start = max(0, row - int(forward_cells))
    col_start = max(0, col - int(lateral_half_width))
    col_end = min(int(occupancy.shape[1]), col + int(lateral_half_width) + 1)
    if row_start >= row or col_start >= col_end:
        return False
    return bool(np.any(occupancy[row_start:row, col_start:col_end]))


def _choose_turn_action(
    *,
    heading_error_deg: float,
    lateral_hint_m: float,
    occupancy: np.ndarray | None,
    start_cell: tuple[int, int] | None,
) -> str:
    if heading_error_deg > 1.0:
        return "turn_right"
    if heading_error_deg < -1.0:
        return "turn_left"
    if occupancy is not None and start_cell is not None:
        row, col = int(start_cell[0]), int(start_cell[1])
        row_start = max(0, row - int(CONTROLLER_FORWARD_BLOCK_CELLS))
        left_slice = occupancy[
            row_start:row,
            max(0, col - int(CONTROLLER_SIDE_CLEARANCE_CELLS)):col,
        ]
        right_slice = occupancy[
            row_start:row,
            col + 1:min(int(occupancy.shape[1]), col + 1 + int(CONTROLLER_SIDE_CLEARANCE_CELLS)),
        ]
        left_free = int(np.count_nonzero(~left_slice)) if left_slice.size else 0
        right_free = int(np.count_nonzero(~right_slice)) if right_slice.size else 0
        if left_free != right_free:
            return "turn_left" if left_free > right_free else "turn_right"
    return "turn_right" if lateral_hint_m >= 0.0 else "turn_left"


def _choose_action(
    *,
    path: list[tuple[int, int]] | None,
    local_goal_vector: tuple[float, float],
    goal_snap_distance: int | None,
    occupancy: np.ndarray | None,
    start_cell: tuple[int, int] | None,
    previous_action: str | None,
    previous_collision: bool,
    grid_shape: tuple[int, int],
    lateral_extent_m: float,
    forward_extent_m: float,
    turn_angle_deg: float,
) -> str:
    raw_heading_error_deg = math.degrees(
        math.atan2(float(local_goal_vector[0]), max(float(local_goal_vector[1]), 1e-3))
    )
    local_goal_distance_m = math.hypot(float(local_goal_vector[0]), float(local_goal_vector[1]))
    turn_threshold = max(5.0, float(turn_angle_deg) * 0.5)
    straight_ahead_threshold = max(4.0, float(turn_angle_deg) * 0.6)
    target_local = local_goal_vector
    heading_error_deg = raw_heading_error_deg
    path_available = path is not None and len(path) >= 2
    if path_available:
        lookahead_index = min(2, len(path) - 1)
        target_local = _grid_cell_to_local_point(
            path[lookahead_index],
            grid_shape=grid_shape,
            lateral_extent_m=lateral_extent_m,
            forward_extent_m=forward_extent_m,
        )
        heading_error_deg = math.degrees(
            math.atan2(float(target_local[0]), max(float(target_local[1]), 1e-3))
        )
        if raw_heading_error_deg * heading_error_deg < 0.0 and abs(raw_heading_error_deg) > turn_threshold:
            heading_error_deg = raw_heading_error_deg

    forward_blocked = _forward_motion_is_blocked(occupancy=occupancy, start_cell=start_cell)
    lateral_hint_m = float(target_local[0]) if path_available else float(local_goal_vector[0])
    if previous_collision and previous_action == "move_forward":
        return _choose_turn_action(
            heading_error_deg=heading_error_deg,
            lateral_hint_m=lateral_hint_m,
            occupancy=occupancy,
            start_cell=start_cell,
        )
    if forward_blocked and not path_available and local_goal_distance_m > 0.35:
        return _choose_turn_action(
            heading_error_deg=heading_error_deg,
            lateral_hint_m=lateral_hint_m,
            occupancy=occupancy,
            start_cell=start_cell,
        )
    if (
        path_available
        and goal_snap_distance is not None
        and (
            goal_snap_distance <= 2
            or (goal_snap_distance <= 3 and local_goal_distance_m <= 1.0)
        )
        and abs(raw_heading_error_deg) <= straight_ahead_threshold
    ):
        return "move_forward"
    if (
        local_goal_distance_m <= 1.0
        and abs(heading_error_deg) <= max(straight_ahead_threshold, float(turn_angle_deg) * 0.9)
    ):
        return "move_forward"
    if heading_error_deg > turn_threshold:
        return "turn_right"
    if heading_error_deg < -turn_threshold:
        return "turn_left"
    return "move_forward"


def _dilate_occupancy(occupancy: np.ndarray, iterations: int) -> np.ndarray:
    if iterations <= 0:
        return occupancy
    kernel = np.ones((3, 3), dtype=np.uint8)
    return cv2.dilate(occupancy.astype(np.uint8), kernel, iterations=int(iterations)).astype(bool)


def _local_point_to_world(
    local_x: float,
    local_z: float,
    *,
    position_xyz: np.ndarray,
    yaw_deg: float,
) -> tuple[float, float]:
    yaw_rad = math.radians(float(yaw_deg))
    right_x = math.cos(yaw_rad)
    right_z = math.sin(yaw_rad)
    forward_x = math.sin(yaw_rad)
    forward_z = -math.cos(yaw_rad)
    world_x = float(position_xyz[0]) + float(local_x) * right_x + float(local_z) * forward_x
    world_z = float(position_xyz[2]) + float(local_x) * right_z + float(local_z) * forward_z
    return world_x, world_z


def _build_local_grid_coordinates(
    grid_shape: tuple[int, int],
    *,
    lateral_extent_m: float,
    forward_extent_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    grid_height, grid_width = grid_shape
    local_x = np.linspace(
        -float(lateral_extent_m),
        float(lateral_extent_m),
        grid_width,
        dtype=np.float32,
    )
    local_z = np.linspace(
        float(forward_extent_m),
        0.0,
        grid_height,
        dtype=np.float32,
    )
    return np.meshgrid(local_x, local_z)


def _local_grid_to_world(
    local_x_grid: np.ndarray,
    local_z_grid: np.ndarray,
    *,
    position_xyz: np.ndarray,
    yaw_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    yaw_rad = math.radians(float(yaw_deg))
    right_x = math.cos(yaw_rad)
    right_z = math.sin(yaw_rad)
    forward_x = math.sin(yaw_rad)
    forward_z = -math.cos(yaw_rad)
    world_x = (
        float(position_xyz[0]) + local_x_grid * right_x + local_z_grid * forward_x
    ).astype(np.float32)
    world_z = (
        float(position_xyz[2]) + local_x_grid * right_z + local_z_grid * forward_z
    ).astype(np.float32)
    return world_x, world_z


def _build_topdown_transform(
    *,
    reference_points: list[np.ndarray],
    actual_positions: list[np.ndarray],
    planning_snapshots: list[PlanningStepSnapshot],
    lateral_extent_m: float,
    forward_extent_m: float,
    grid_shape: tuple[int, int],
) -> TopdownTransform:
    xz_points: list[tuple[float, float]] = [
        (float(point[0]), float(point[2])) for point in reference_points + actual_positions
    ]
    for snapshot in planning_snapshots:
        for local_x, local_z in (
            (-float(lateral_extent_m), 0.0),
            (float(lateral_extent_m), 0.0),
            (-float(lateral_extent_m), float(forward_extent_m)),
            (float(lateral_extent_m), float(forward_extent_m)),
        ):
            xz_points.append(
                _local_point_to_world(
                    local_x,
                    local_z,
                    position_xyz=snapshot.position_xyz,
                    yaw_deg=snapshot.yaw_deg,
                )
            )

    points = np.asarray(xz_points, dtype=np.float32)
    min_x, min_z = np.min(points, axis=0)
    max_x, max_z = np.max(points, axis=0)
    grid_height, grid_width = grid_shape
    base_resolution_candidates = [0.1]
    if grid_width > 1:
        base_resolution_candidates.append((2.0 * float(lateral_extent_m)) / float(grid_width - 1))
    if grid_height > 1:
        base_resolution_candidates.append(float(forward_extent_m) / float(grid_height - 1))
    base_resolution_m_per_px = min(base_resolution_candidates)
    raw_max_extent_m = max(float(max_x - min_x), float(max_z - min_z))
    target_resolution_m_per_px = max(raw_max_extent_m / 640.0, 1e-3)
    resolution_m_per_px = min(base_resolution_m_per_px, target_resolution_m_per_px)
    padding_m = max(0.75, resolution_m_per_px * 8.0)
    min_x -= padding_m
    max_x += padding_m
    min_z -= padding_m
    max_z += padding_m
    width = int(math.ceil((max_x - min_x) / resolution_m_per_px)) + 1
    height = int(math.ceil((max_z - min_z) / resolution_m_per_px)) + 1
    return TopdownTransform(
        min_x=float(min_x),
        min_z=float(min_z),
        max_x=float(max_x),
        max_z=float(max_z),
        resolution_m_per_px=float(resolution_m_per_px),
        width=int(width),
        height=int(height),
    )


def _build_ground_truth_topdown_map(
    *,
    pathfinder: habitat_sim.nav.PathFinder,
    floor_height: float,
    reference_position_xyz: np.ndarray,
    resolution_m_per_px: float = GLOBAL_PLANNER_RESOLUTION_M,
) -> GroundTruthTopdownMap:
    bounds_min, bounds_max = pathfinder.get_bounds()
    bounds_min = np.asarray(bounds_min, dtype=np.float32)
    bounds_max = np.asarray(bounds_max, dtype=np.float32)
    island_view = pathfinder.get_topdown_island_view(
        float(resolution_m_per_px),
        float(floor_height),
    )
    selected_island = int(pathfinder.get_island(np.asarray(reference_position_xyz, dtype=np.float32)))
    navigable_mask = island_view >= 0
    if selected_island >= 0:
        selected_mask = island_view == selected_island
        if np.any(selected_mask):
            navigable_mask = selected_mask
    height, width = navigable_mask.shape
    transform = TopdownTransform(
        min_x=float(bounds_min[0]),
        min_z=float(bounds_min[2]),
        max_x=float(bounds_max[0]),
        max_z=float(bounds_max[2]),
        resolution_m_per_px=float(resolution_m_per_px),
        width=int(width),
        height=int(height),
    )
    return GroundTruthTopdownMap(
        navigable_mask=navigable_mask.astype(bool),
        transform=transform,
    )


def _sample_ground_truth_topdown_to_transform(
    *,
    ground_truth_map: GroundTruthTopdownMap,
    transform: TopdownTransform,
) -> tuple[np.ndarray, np.ndarray]:
    x_coords = (
        float(transform.min_x)
        + np.arange(int(transform.width), dtype=np.float32) * float(transform.resolution_m_per_px)
    )
    z_coords = (
        float(transform.max_z)
        - np.arange(int(transform.height), dtype=np.float32) * float(transform.resolution_m_per_px)
    )
    world_x, world_z = np.meshgrid(x_coords, z_coords)
    gt_x = np.round(
        (world_x - float(ground_truth_map.transform.min_x))
        / float(ground_truth_map.transform.resolution_m_per_px)
    ).astype(np.int32)
    gt_y = np.round(
        (float(ground_truth_map.transform.max_z) - world_z)
        / float(ground_truth_map.transform.resolution_m_per_px)
    ).astype(np.int32)
    valid_mask = (
        (gt_x >= 0)
        & (gt_x < int(ground_truth_map.transform.width))
        & (gt_y >= 0)
        & (gt_y < int(ground_truth_map.transform.height))
    )
    navigable_mask = np.zeros((int(transform.height), int(transform.width)), dtype=bool)
    if np.any(valid_mask):
        navigable_mask[valid_mask] = ground_truth_map.navigable_mask[gt_y[valid_mask], gt_x[valid_mask]]
    return valid_mask, navigable_mask


def _world_xz_to_canvas(
    world_x: np.ndarray,
    world_z: np.ndarray,
    *,
    transform: TopdownTransform,
) -> tuple[np.ndarray, np.ndarray]:
    canvas_x = np.clip(
        np.round((world_x - float(transform.min_x)) / float(transform.resolution_m_per_px)).astype(np.int32),
        0,
        transform.width - 1,
    )
    canvas_y = np.clip(
        np.round((float(transform.max_z) - world_z) / float(transform.resolution_m_per_px)).astype(np.int32),
        0,
        transform.height - 1,
    )
    return canvas_x, canvas_y


def _project_local_obstacle_cells(
    *,
    free_space_mask: np.ndarray,
    depth: np.ndarray,
    intrinsics: dict[str, Any],
    grid_shape: tuple[int, int],
    lateral_extent_m: float,
    forward_extent_m: float,
    min_depth_m: float = DEFAULT_MIN_DEPTH_M,
) -> np.ndarray:
    resized_free_mask = _resize_mask(free_space_mask, size=depth.shape[1::-1])
    obstacle_pixel_mask = (
        np.isfinite(depth)
        & (depth > float(min_depth_m))
        & (depth <= float(forward_extent_m))
        & ~resized_free_mask
    )
    rows, cols = np.nonzero(obstacle_pixel_mask)
    if rows.size == 0:
        return np.zeros(grid_shape, dtype=bool)

    sampled_depth = depth[rows, cols]
    local_x = ((cols - float(intrinsics["cx"])) / float(intrinsics["fx"])) * sampled_depth
    local_z = sampled_depth
    valid = np.abs(local_x) <= float(lateral_extent_m)
    if not np.any(valid):
        return np.zeros(grid_shape, dtype=bool)

    local_x = local_x[valid]
    local_z = local_z[valid]
    grid_height, grid_width = grid_shape
    col_indices = np.clip(
        np.round((local_x + float(lateral_extent_m)) / (2.0 * float(lateral_extent_m)) * (grid_width - 1)),
        0,
        grid_width - 1,
    ).astype(np.int32)
    row_indices = np.clip(
        np.round((float(forward_extent_m) - local_z) / float(forward_extent_m) * (grid_height - 1)),
        0,
        grid_height - 1,
    ).astype(np.int32)
    occupied_grid = np.zeros(grid_shape, dtype=bool)
    occupied_grid[row_indices, col_indices] = True
    return occupied_grid


def _build_local_observation_grids(
    *,
    free_space_mask: np.ndarray,
    depth: np.ndarray,
    intrinsics: dict[str, Any],
    grid_shape: tuple[int, int],
    lateral_extent_m: float,
    forward_extent_m: float,
    min_depth_m: float = DEFAULT_MIN_DEPTH_M,
    ray_thickness: int = DEFAULT_RAY_THICKNESS,
    origin_radius_cells: int = DEFAULT_ORIGIN_RADIUS_CELLS,
) -> tuple[np.ndarray, np.ndarray]:
    valid_depth_mask = (
        np.isfinite(depth)
        & (depth > float(min_depth_m))
        & (depth <= float(forward_extent_m))
    )
    observed_free, _ = build_local_bev_free_grid(
        free_space_mask=valid_depth_mask,
        depth=depth,
        intrinsics=intrinsics,
        grid_shape=grid_shape,
        lateral_extent_m=lateral_extent_m,
        forward_extent_m=forward_extent_m,
        min_depth_m=min_depth_m,
        ray_thickness=ray_thickness,
        free_close_iters=0,
        free_dilation_iters=0,
        origin_radius_cells=origin_radius_cells,
    )
    observed_occupied = _project_local_obstacle_cells(
        free_space_mask=free_space_mask,
        depth=depth,
        intrinsics=intrinsics,
        grid_shape=grid_shape,
        lateral_extent_m=lateral_extent_m,
        forward_extent_m=forward_extent_m,
        min_depth_m=min_depth_m,
    )
    observed_free = observed_free.astype(bool)
    observed_free[observed_occupied] = False
    return observed_free, observed_occupied


def _world_position_to_grid_cell(
    position_xyz: np.ndarray,
    *,
    transform: TopdownTransform,
) -> tuple[int, int]:
    canvas_x, canvas_y = transform.world_to_canvas_point(np.asarray(position_xyz, dtype=np.float32))
    return int(canvas_y), int(canvas_x)


def _grid_cell_to_world_position(
    cell: tuple[int, int],
    *,
    transform: TopdownTransform,
    y: float,
) -> np.ndarray:
    row, col = cell
    world_x = float(transform.min_x) + float(col) * float(transform.resolution_m_per_px)
    world_z = float(transform.max_z) - float(row) * float(transform.resolution_m_per_px)
    return np.array([world_x, float(y), world_z], dtype=np.float32)


def _build_global_planner_transform(
    *,
    reference_points: list[np.ndarray],
    start_position: np.ndarray,
    goal_position: np.ndarray,
    lateral_extent_m: float,
    forward_extent_m: float,
    resolution_m_per_px: float = GLOBAL_PLANNER_RESOLUTION_M,
) -> TopdownTransform:
    xz_points = [(float(point[0]), float(point[2])) for point in reference_points]
    xz_points.extend(
        [
            (float(start_position[0]), float(start_position[2])),
            (float(goal_position[0]), float(goal_position[2])),
        ]
    )
    points = np.asarray(xz_points, dtype=np.float32)
    min_x, min_z = np.min(points, axis=0)
    max_x, max_z = np.max(points, axis=0)
    padding_m = max(2.0, float(lateral_extent_m) + 1.0, float(forward_extent_m) * 0.5)
    min_x -= padding_m
    max_x += padding_m
    min_z -= padding_m
    max_z += padding_m
    width = int(math.ceil((max_x - min_x) / float(resolution_m_per_px))) + 1
    height = int(math.ceil((max_z - min_z) / float(resolution_m_per_px))) + 1
    return TopdownTransform(
        min_x=float(min_x),
        min_z=float(min_z),
        max_x=float(max_x),
        max_z=float(max_z),
        resolution_m_per_px=float(resolution_m_per_px),
        width=int(width),
        height=int(height),
    )


def _apply_local_observation_to_global_map(
    *,
    observed_free: np.ndarray,
    observed_occupied: np.ndarray,
    position_xyz: np.ndarray,
    yaw_deg: float,
    transform: TopdownTransform,
    local_x_grid: np.ndarray,
    local_z_grid: np.ndarray,
    log_odds: np.ndarray,
    observations: np.ndarray,
) -> None:
    world_x, world_z = _local_grid_to_world(
        local_x_grid,
        local_z_grid,
        position_xyz=position_xyz,
        yaw_deg=yaw_deg,
    )
    canvas_x, canvas_y = _world_xz_to_canvas(world_x, world_z, transform=transform)
    linear_indices = canvas_y.astype(np.int64) * int(transform.width) + canvas_x.astype(np.int64)
    free_mask = observed_free.astype(bool)
    occupied_mask = observed_occupied.astype(bool)
    if free_mask.any():
        np.add.at(log_odds.ravel(), linear_indices[free_mask].ravel(), GLOBAL_MAP_FREE_LOG_ODDS_UPDATE)
        np.add.at(observations.ravel(), linear_indices[free_mask].ravel(), 1)
    if occupied_mask.any():
        np.add.at(
            log_odds.ravel(),
            linear_indices[occupied_mask].ravel(),
            GLOBAL_MAP_OCCUPIED_LOG_ODDS_UPDATE,
        )
        np.add.at(observations.ravel(), linear_indices[occupied_mask].ravel(), 1)
    np.clip(log_odds, -GLOBAL_MAP_LOG_ODDS_CLAMP, GLOBAL_MAP_LOG_ODDS_CLAMP, out=log_odds)


def _global_log_odds_to_masks(
    *,
    log_odds: np.ndarray,
    observations: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    observed_mask = observations > 0
    occupied_mask = observed_mask & (log_odds >= GLOBAL_MAP_OCCUPIED_THRESHOLD)
    free_mask = observed_mask & (log_odds <= GLOBAL_MAP_FREE_THRESHOLD)
    return observed_mask, free_mask, occupied_mask


def _build_global_planner_cost_map(
    *,
    observed_mask: np.ndarray,
    occupied_mask: np.ndarray,
    use_cost_map: bool,
    obstacle_cost_weight: float,
    unknown_cost_penalty: float = GLOBAL_PLANNER_UNKNOWN_COST_PENALTY,
) -> np.ndarray | None:
    if not use_cost_map:
        return None
    cost_map = build_cost_map(occupied_mask, obstacle_cost_weight)
    unknown_mask = ~observed_mask & ~occupied_mask
    if unknown_mask.any():
        cost_map = cost_map.copy()
        cost_map[unknown_mask] += float(unknown_cost_penalty)
    return cost_map


def _choose_global_waypoint_cell(
    path: list[tuple[int, int]],
    *,
    resolution_m_per_px: float,
    lookahead_m: float,
) -> tuple[int, int]:
    if len(path) <= 1:
        return path[0]
    target_distance_m = max(float(lookahead_m), float(resolution_m_per_px) * 2.0)
    travelled_m = 0.0
    previous = path[0]
    selected = path[-1]
    for cell in path[1:]:
        travelled_m += math.hypot(cell[0] - previous[0], cell[1] - previous[1]) * float(
            resolution_m_per_px
        )
        selected = cell
        if travelled_m >= target_distance_m:
            break
        previous = cell
    return selected


def _fuse_global_occupancy_map(
    *,
    planning_snapshots: list[PlanningStepSnapshot],
    transform: TopdownTransform,
    grid_shape: tuple[int, int],
    lateral_extent_m: float,
    forward_extent_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height = int(transform.height)
    width = int(transform.width)
    if not planning_snapshots:
        empty = np.zeros((height, width), dtype=bool)
        return empty, empty, empty

    local_x_grid, local_z_grid = _build_local_grid_coordinates(
        grid_shape,
        lateral_extent_m=lateral_extent_m,
        forward_extent_m=forward_extent_m,
    )
    log_odds = np.zeros((height, width), dtype=np.float32)
    observations = np.zeros((height, width), dtype=np.uint16)

    for snapshot in planning_snapshots:
        _apply_local_observation_to_global_map(
            observed_free=snapshot.observed_free,
            observed_occupied=snapshot.observed_occupied,
            position_xyz=snapshot.position_xyz,
            yaw_deg=snapshot.yaw_deg,
            transform=transform,
            local_x_grid=local_x_grid,
            local_z_grid=local_z_grid,
            log_odds=log_odds,
            observations=observations,
        )

    return _global_log_odds_to_masks(log_odds=log_odds, observations=observations)


def _blend_mask(
    canvas_rgb: np.ndarray,
    mask: np.ndarray,
    *,
    color_rgb: tuple[int, int, int],
    alpha: float,
) -> None:
    if not mask.any():
        return
    color = np.asarray(color_rgb, dtype=np.float32)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    canvas_rgb[mask] = np.clip(
        np.round(canvas_rgb[mask].astype(np.float32) * (1.0 - alpha) + color * alpha),
        0.0,
        255.0,
    ).astype(np.uint8)


def _load_font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def _draw_star(
    draw: ImageDraw.ImageDraw,
    *,
    center: tuple[float, float],
    radius: float,
    fill: tuple[int, int, int],
) -> None:
    cx, cy = center
    points: list[tuple[float, float]] = []
    for index in range(10):
        angle = -math.pi / 2.0 + index * math.pi / 5.0
        current_radius = radius if index % 2 == 0 else radius * 0.42
        points.append(
            (
                cx + math.cos(angle) * current_radius,
                cy + math.sin(angle) * current_radius,
            )
        )
    draw.polygon(points, fill=fill)


def _draw_robot_marker(
    draw: ImageDraw.ImageDraw,
    *,
    center: tuple[float, float],
    scale: float = 1.0,
    fill: tuple[int, int, int] = (88, 88, 88),
    stroke: tuple[int, int, int] = (255, 255, 255),
) -> None:
    cx, cy = center
    body_half_w = 7.0 * scale
    body_half_h = 6.0 * scale
    track_half_w = 10.0 * scale
    track_half_h = 4.0 * scale
    draw.rounded_rectangle(
        (cx - body_half_w, cy - body_half_h, cx + body_half_w, cy + body_half_h),
        radius=3.0 * scale,
        fill=fill,
        outline=stroke,
        width=max(1, int(round(scale))),
    )
    draw.rounded_rectangle(
        (cx - track_half_w, cy - track_half_h, cx - body_half_w - 1.0 * scale, cy + track_half_h),
        radius=2.0 * scale,
        fill=fill,
        outline=stroke,
        width=max(1, int(round(scale))),
    )
    draw.rounded_rectangle(
        (cx + body_half_w + 1.0 * scale, cy - track_half_h, cx + track_half_w, cy + track_half_h),
        radius=2.0 * scale,
        fill=fill,
        outline=stroke,
        width=max(1, int(round(scale))),
    )
    head_radius = 4.0 * scale
    draw.ellipse(
        (cx - head_radius, cy - 15.0 * scale, cx + head_radius, cy - 7.0 * scale),
        fill=fill,
        outline=stroke,
        width=max(1, int(round(scale))),
    )
    draw.line(
        [(cx, cy - 7.0 * scale), (cx, cy - 1.0 * scale)],
        fill=stroke,
        width=max(1, int(round(scale))),
    )
    eye_radius = max(1.0, 1.2 * scale)
    for eye_offset in (-1.8 * scale, 1.8 * scale):
        draw.ellipse(
            (
                cx + eye_offset - eye_radius,
                cy - 12.5 * scale - eye_radius,
                cx + eye_offset + eye_radius,
                cy - 12.5 * scale + eye_radius,
            ),
            fill=stroke,
        )
    draw.line(
        [(cx, cy - 19.0 * scale), (cx, cy - 15.0 * scale)],
        fill=stroke,
        width=max(1, int(round(scale))),
    )
    draw.ellipse(
        (cx - 1.4 * scale, cy - 21.8 * scale, cx + 1.4 * scale, cy - 19.0 * scale),
        fill=stroke,
    )


def _draw_grid_overlay(
    draw: ImageDraw.ImageDraw,
    *,
    image_size: tuple[int, int],
    step_px: int,
    color: tuple[int, int, int],
) -> None:
    width, height = image_size
    for x in range(0, width, max(step_px, 8)):
        draw.line([(x, 0), (x, height)], fill=color, width=1)
    for y in range(0, height, max(step_px, 8)):
        draw.line([(0, y), (width, y)], fill=color, width=1)


def _scale_canvas_point(
    point: tuple[int, int],
    *,
    src_size: tuple[int, int],
    dst_size: tuple[int, int],
) -> tuple[int, int]:
    src_width, src_height = src_size
    dst_width, dst_height = dst_size
    x = int(np.clip(np.round(point[0] / max(src_width - 1, 1) * max(dst_width - 1, 1)), 0, dst_width - 1))
    y = int(np.clip(np.round(point[1] / max(src_height - 1, 1) * max(dst_height - 1, 1)), 0, dst_height - 1))
    return x, y


def _ellipse_kernel(radius_px: int) -> np.ndarray:
    radius = max(1, int(radius_px))
    size = radius * 2 + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _stylize_topdown_wall_mask(
    *,
    observed_mask: np.ndarray,
    free_mask: np.ndarray,
    obstacle_mask: np.ndarray,
    grid_shape: tuple[int, int],
    lateral_extent_m: float,
    forward_extent_m: float,
    resolution_m_per_px: float,
) -> tuple[np.ndarray, np.ndarray]:
    if not obstacle_mask.any():
        empty = np.zeros_like(obstacle_mask, dtype=bool)
        return empty, empty

    local_cell_size_m = min(
        (2.0 * float(lateral_extent_m)) / max(int(grid_shape[1]) - 1, 1),
        float(forward_extent_m) / max(int(grid_shape[0]) - 1, 1),
    )
    resolution_m_per_px = max(float(resolution_m_per_px), 1e-6)
    sample_gap_px = max(1, int(round(local_cell_size_m / resolution_m_per_px)))
    wall_radius_px = max(1, int(round(max(local_cell_size_m * 0.28, 0.04) / resolution_m_per_px)))
    connect_radius_px = max(1, int(round(max(local_cell_size_m * 0.35, 0.05) / resolution_m_per_px)))
    free_core_radius_px = max(1, int(round(max(local_cell_size_m * 0.35, 0.05) / resolution_m_per_px)))

    obstacle_u8 = obstacle_mask.astype(np.uint8)
    observed_u8 = observed_mask.astype(np.uint8)
    free_u8 = free_mask.astype(np.uint8)

    wall_seed = cv2.dilate(obstacle_u8, _ellipse_kernel(wall_radius_px), iterations=1)
    free_frontier = cv2.dilate(
        free_u8,
        _ellipse_kernel(max(1, sample_gap_px // 2 + wall_radius_px)),
        iterations=1,
    )
    wall_connected = cv2.morphologyEx(
        (wall_seed > 0).astype(np.uint8) & (free_frontier > 0).astype(np.uint8),
        cv2.MORPH_CLOSE,
        _ellipse_kernel(connect_radius_px),
        iterations=1,
    )
    support_mask = cv2.dilate(
        observed_u8,
        _ellipse_kernel(max(connect_radius_px, wall_radius_px)),
        iterations=1,
    )
    free_core_mask = cv2.erode(
        free_u8,
        _ellipse_kernel(free_core_radius_px),
        iterations=1,
    )

    wall_mask = (wall_connected > 0) & (support_mask > 0) & ~(free_core_mask > 0)
    wall_outline_mask = (
        cv2.morphologyEx(
            wall_mask.astype(np.uint8),
            cv2.MORPH_GRADIENT,
            _ellipse_kernel(1),
            iterations=1,
        ).astype(bool)
    )
    return wall_mask, wall_outline_mask


def _draw_scale_bar(
    draw: ImageDraw.ImageDraw,
    *,
    origin: tuple[int, int],
    length_m: float,
    resolution_m_per_px: float,
    color: tuple[int, int, int],
    text_color: tuple[int, int, int],
    font: ImageFont.ImageFont,
) -> None:
    x0, y0 = origin
    length_px = max(16, int(round(float(length_m) / max(float(resolution_m_per_px), 1e-6))))
    draw.line([(x0, y0), (x0 + length_px, y0)], fill=color, width=3)
    draw.line([(x0, y0 - 4), (x0, y0 + 4)], fill=color, width=2)
    draw.line([(x0 + length_px, y0 - 4), (x0 + length_px, y0 + 4)], fill=color, width=2)
    draw.text((x0 + length_px + 8, y0 - 10), f"{length_m:.0f} m", fill=text_color, font=font)


def _draw_topdown_legend(draw: ImageDraw.ImageDraw, *, title: str) -> None:
    draw.rectangle((10, 10, 250, 88), fill=(18, 18, 18))
    draw.text((18, 16), title, fill=(240, 240, 240))
    legend_items = [
        ("teacher", (170, 170, 170)),
        ("executed", (255, 96, 96)),
        ("A* union", (96, 240, 255)),
    ]
    legend_y = 38
    for label, color in legend_items:
        draw.line([(18, legend_y + 5), (38, legend_y + 5)], fill=color, width=4)
        draw.text((46, legend_y - 2), label, fill=(240, 240, 240))
        legend_y += 16


def _render_topdown_planning_debug(
    *,
    reference_points: list[np.ndarray],
    actual_positions: list[np.ndarray],
    planning_snapshots: list[PlanningStepSnapshot],
    title: str,
    grid_shape: tuple[int, int],
    lateral_extent_m: float,
    forward_extent_m: float,
) -> Image.Image:
    transform = _build_topdown_transform(
        reference_points=reference_points,
        actual_positions=actual_positions,
        planning_snapshots=planning_snapshots,
        lateral_extent_m=lateral_extent_m,
        forward_extent_m=forward_extent_m,
        grid_shape=grid_shape,
    )
    height = int(transform.height)
    width = int(transform.width)
    route_canvas = np.full((height, width, 3), fill_value=18, dtype=np.uint8)
    cost_canvas = np.full((height, width, 3), fill_value=18, dtype=np.uint8)
    astar_canvas = np.full((height, width, 3), fill_value=18, dtype=np.uint8)

    free_hits = np.zeros((height, width), dtype=np.float32)
    obstacle_hits = np.zeros((height, width), dtype=np.float32)
    cost_sum = np.zeros((height, width), dtype=np.float32)
    cost_count = np.zeros((height, width), dtype=np.float32)
    path_polylines: list[list[tuple[int, int]]] = []
    if planning_snapshots:
        local_x_grid, local_z_grid = _build_local_grid_coordinates(
            grid_shape,
            lateral_extent_m=lateral_extent_m,
            forward_extent_m=forward_extent_m,
        )
        for snapshot in planning_snapshots:
            world_x, world_z = _local_grid_to_world(
                local_x_grid,
                local_z_grid,
                position_xyz=snapshot.position_xyz,
                yaw_deg=snapshot.yaw_deg,
            )
            canvas_x, canvas_y = _world_xz_to_canvas(world_x, world_z, transform=transform)
            linear_indices = (
                canvas_y.astype(np.int64) * int(transform.width) + canvas_x.astype(np.int64)
            )
            occupancy = snapshot.occupancy.astype(bool)
            free_mask = ~occupancy

            if free_mask.any():
                np.add.at(
                    free_hits.ravel(),
                    linear_indices[free_mask].ravel(),
                    1.0,
                )
                np.add.at(
                    cost_sum.ravel(),
                    linear_indices[free_mask].ravel(),
                    snapshot.cost_map[free_mask].astype(np.float32).ravel(),
                )
                np.add.at(
                    cost_count.ravel(),
                    linear_indices[free_mask].ravel(),
                    1.0,
                )
            if occupancy.any():
                np.add.at(
                    obstacle_hits.ravel(),
                    linear_indices[occupancy].ravel(),
                    1.0,
                )

            if snapshot.path is not None and len(snapshot.path) >= 2:
                polyline: list[tuple[int, int]] = []
                for cell in snapshot.path:
                    local_x, local_z = _grid_cell_to_local_point(
                        cell,
                        grid_shape=grid_shape,
                        lateral_extent_m=lateral_extent_m,
                        forward_extent_m=forward_extent_m,
                    )
                    world_x_point, world_z_point = _local_point_to_world(
                        local_x,
                        local_z,
                        position_xyz=snapshot.position_xyz,
                        yaw_deg=snapshot.yaw_deg,
                    )
                    polyline.append(
                        transform.world_to_canvas_point(
                            np.array([world_x_point, 0.0, world_z_point], dtype=np.float32)
                        )
                    )
                path_polylines.append(polyline)

        free_hits = cv2.GaussianBlur(free_hits, ksize=(0, 0), sigmaX=1.1, sigmaY=1.1)
        obstacle_hits = cv2.GaussianBlur(obstacle_hits, ksize=(0, 0), sigmaX=1.1, sigmaY=1.1)
        cost_sum = cv2.GaussianBlur(cost_sum, ksize=(0, 0), sigmaX=1.1, sigmaY=1.1)
        cost_count = cv2.GaussianBlur(cost_count, ksize=(0, 0), sigmaX=1.1, sigmaY=1.1)

        observed_mask = (free_hits + obstacle_hits) > 0.05
        obstacle_mask = obstacle_hits > free_hits
        free_mask = observed_mask & ~obstacle_mask

        route_canvas[observed_mask] = np.array([28, 28, 28], dtype=np.uint8)
        cost_canvas[free_mask] = np.array([56, 56, 56], dtype=np.uint8)
        astar_canvas[free_mask] = np.array([210, 210, 210], dtype=np.uint8)

        if free_mask.any():
            mean_cost = np.zeros_like(cost_sum)
            mean_cost[free_mask] = cost_sum[free_mask] / np.maximum(cost_count[free_mask], 1e-6)
            normalized = np.zeros((height, width), dtype=np.uint8)
            finite_values = mean_cost[free_mask]
            min_cost = float(finite_values.min())
            max_cost = float(finite_values.max())
            if max_cost - min_cost > 1e-6:
                normalized[free_mask] = np.clip(
                    np.round(
                        (mean_cost[free_mask] - min_cost) / (max_cost - min_cost) * 255.0
                    ),
                    0,
                    255,
                ).astype(np.uint8)
            else:
                normalized[free_mask] = 128
            heat_rgb = cv2.cvtColor(
                cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO),
                cv2.COLOR_BGR2RGB,
            )
            _blend_mask(
                cost_canvas,
                free_mask,
                color_rgb=(72, 72, 72),
                alpha=0.0,
            )
            cost_canvas[free_mask] = np.clip(
                np.round(
                    cost_canvas[free_mask].astype(np.float32) * 0.18
                    + heat_rgb[free_mask].astype(np.float32) * 0.82
                ),
                0.0,
                255.0,
            ).astype(np.uint8)

        route_canvas[obstacle_mask] = np.array([20, 20, 20], dtype=np.uint8)
        cost_canvas[obstacle_mask] = np.array([26, 26, 26], dtype=np.uint8)
        astar_canvas[obstacle_mask] = np.array([30, 30, 30], dtype=np.uint8)

    route_image = Image.fromarray(route_canvas, mode="RGB")
    cost_image = Image.fromarray(cost_canvas, mode="RGB")
    astar_image = Image.fromarray(astar_canvas, mode="RGB")
    route_draw = ImageDraw.Draw(route_image)
    cost_draw = ImageDraw.Draw(cost_image)
    astar_draw = ImageDraw.Draw(astar_image)
    _draw_topdown_legend(route_draw, title=title)

    reference_canvas = [transform.world_to_canvas_point(point) for point in reference_points]
    actual_canvas = [transform.world_to_canvas_point(point) for point in actual_positions]
    for draw in (route_draw, cost_draw, astar_draw):
        if len(reference_canvas) >= 2:
            draw.line(reference_canvas, fill=(170, 170, 170), width=4)
        if len(actual_canvas) >= 2:
            draw.line(actual_canvas, fill=(255, 96, 96), width=4)

    for polyline in path_polylines:
        astar_draw.line(polyline, fill=(96, 240, 255), width=2)

    for draw in (route_draw, cost_draw, astar_draw):
        for point, color in (
            (reference_points[0], (80, 220, 96)),
            (reference_points[-1], (255, 220, 64)),
        ):
            x, y = transform.world_to_canvas_point(point)
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=color)

    return draw_panel(
        [
            ("route", route_image),
            ("cost map", cost_image),
            ("A* union", astar_image),
        ]
    )


def _render_topdown_planning(
    *,
    reference_points: list[np.ndarray],
    actual_positions: list[np.ndarray],
    planning_snapshots: list[PlanningStepSnapshot],
    ground_truth_map: GroundTruthTopdownMap | None,
    title: str,
    grid_shape: tuple[int, int],
    lateral_extent_m: float,
    forward_extent_m: float,
) -> Image.Image:
    transform = _build_topdown_transform(
        reference_points=reference_points,
        actual_positions=actual_positions,
        planning_snapshots=planning_snapshots,
        lateral_extent_m=lateral_extent_m,
        forward_extent_m=forward_extent_m,
        grid_shape=grid_shape,
    )
    height = int(transform.height)
    width = int(transform.width)
    if ground_truth_map is None:
        observed_mask, free_mask, obstacle_mask = _fuse_global_occupancy_map(
            planning_snapshots=planning_snapshots,
            transform=transform,
            grid_shape=grid_shape,
            lateral_extent_m=lateral_extent_m,
            forward_extent_m=forward_extent_m,
        )
        wall_mask, wall_outline_mask = _stylize_topdown_wall_mask(
            observed_mask=observed_mask,
            free_mask=free_mask,
            obstacle_mask=obstacle_mask,
            grid_shape=grid_shape,
            lateral_extent_m=lateral_extent_m,
            forward_extent_m=forward_extent_m,
            resolution_m_per_px=transform.resolution_m_per_px,
        )
        uncertain_mask = observed_mask & ~free_mask & ~obstacle_mask
        map_canvas = np.full((height, width, 3), fill_value=255, dtype=np.uint8)
        map_canvas[uncertain_mask] = np.array([247, 248, 250], dtype=np.uint8)
        map_canvas[wall_mask] = np.array([219, 223, 227], dtype=np.uint8)
        map_canvas[wall_outline_mask] = np.array([96, 102, 110], dtype=np.uint8)
        legend_walls_label = "Walls"
    else:
        gt_valid_mask, gt_navigable_mask = _sample_ground_truth_topdown_to_transform(
            ground_truth_map=ground_truth_map,
            transform=transform,
        )
        gt_obstacle_mask = gt_valid_mask & ~gt_navigable_mask
        gt_outline_mask = cv2.morphologyEx(
            gt_obstacle_mask.astype(np.uint8),
            cv2.MORPH_GRADIENT,
            _ellipse_kernel(1),
            iterations=1,
        ).astype(bool)
        gt_fill_mask = gt_obstacle_mask & ~gt_outline_mask
        map_canvas = np.full((height, width, 3), fill_value=255, dtype=np.uint8)
        map_canvas[gt_fill_mask] = np.array([228, 232, 236], dtype=np.uint8)
        map_canvas[gt_outline_mask] = np.array([92, 98, 106], dtype=np.uint8)
        legend_walls_label = "GT walls"
    map_image = Image.fromarray(map_canvas, mode="RGB")

    map_max_width = 520
    map_max_height = 520
    map_scale = min(map_max_width / max(width, 1), map_max_height / max(height, 1))
    map_size = (
        max(1, int(round(width * map_scale))),
        max(1, int(round(height * map_scale))),
    )
    map_image = map_image.resize(map_size, resample=NEAREST_RESAMPLE)
    map_draw = ImageDraw.Draw(map_image)
    resized_resolution_m_per_px = float(transform.resolution_m_per_px) / max(map_scale, 1e-6)

    src_size = (width, height)
    reference_scaled = [
        _scale_canvas_point(point, src_size=src_size, dst_size=map_size) for point in
        [transform.world_to_canvas_point(point) for point in reference_points]
    ]
    actual_scaled = [
        _scale_canvas_point(point, src_size=src_size, dst_size=map_size) for point in
        [transform.world_to_canvas_point(point) for point in actual_positions]
    ]

    if len(actual_scaled) >= 2:
        map_draw.line(actual_scaled, fill=(52, 111, 164), width=4)

    start_point = actual_scaled[0] if actual_scaled else None
    goal_point = reference_scaled[-1] if reference_scaled else None
    if start_point is not None:
        sx, sy = start_point
        start_radius = 7
        map_draw.ellipse(
            (sx - start_radius, sy - start_radius, sx + start_radius, sy + start_radius),
            fill=(46, 160, 67),
            outline=(28, 84, 43),
            width=2,
        )
        start_font = _load_font(16)
        map_draw.text((sx + 10, sy - 12), "S", fill=(28, 84, 43), font=start_font)
    if goal_point is not None:
        gx, gy = goal_point
        _draw_star(
            map_draw,
            center=(gx, gy),
            radius=11.0,
            fill=(209, 54, 57),
        )
        goal_font = _load_font(16)
        map_draw.text((gx + 10, gy - 12), "G", fill=(209, 54, 57), font=goal_font)

    scale_font = _load_font(14)
    _draw_scale_bar(
        map_draw,
        origin=(18, max(18, map_size[1] - 20)),
        length_m=1.0,
        resolution_m_per_px=resized_resolution_m_per_px,
        color=(48, 48, 48),
        text_color=(48, 48, 48),
        font=scale_font,
    )

    figure_padding = 18
    footer_height = 52
    figure_size = (
        map_size[0] + figure_padding * 2,
        map_size[1] + figure_padding * 2 + footer_height,
    )
    figure = Image.new("RGB", figure_size, color=(255, 255, 255))
    figure_draw = ImageDraw.Draw(figure)
    map_origin = (figure_padding, figure_padding)
    figure.paste(map_image, map_origin)
    figure_draw.rectangle(
        (
            map_origin[0],
            map_origin[1],
            map_origin[0] + map_size[0] - 1,
            map_origin[1] + map_size[1] - 1,
        ),
        outline=(58, 58, 58),
        width=2,
    )

    legend_font = _load_font(17)
    legend_y = map_origin[1] + map_size[1] + 18
    figure_draw.line(
        [(map_origin[0], legend_y + 8), (map_origin[0] + 34, legend_y + 8)],
        fill=(52, 111, 164),
        width=4,
    )
    figure_draw.text((map_origin[0] + 46, legend_y - 4), "Trajectory", fill=(32, 32, 32), font=legend_font)
    wall_legend_x = map_origin[0] + 170
    figure_draw.rectangle(
        (wall_legend_x, legend_y - 2, wall_legend_x + 24, legend_y + 22),
        fill=(228, 232, 236),
        outline=(92, 98, 106),
        width=1,
    )
    figure_draw.text((wall_legend_x + 36, legend_y - 4), legend_walls_label, fill=(32, 32, 32), font=legend_font)
    return figure


def _render_topdown_route(
    reference_points: list[np.ndarray],
    actual_positions: list[np.ndarray],
    *,
    title: str,
    canvas_size: tuple[int, int] = (640, 640),
) -> Image.Image:
    width, height = canvas_size
    xz_points = np.asarray([[point[0], point[2]] for point in reference_points + actual_positions], dtype=np.float32)
    min_x, min_z = np.min(xz_points, axis=0)
    max_x, max_z = np.max(xz_points, axis=0)
    pad_x = max(1.0, float((max_x - min_x) * 0.1))
    pad_z = max(1.0, float((max_z - min_z) * 0.1))
    min_x -= pad_x
    max_x += pad_x
    min_z -= pad_z
    max_z += pad_z

    def to_canvas(point: np.ndarray) -> tuple[float, float]:
        x = float((point[0] - min_x) / max(max_x - min_x, 1e-6) * (width - 40) + 20)
        y = float((1.0 - (point[2] - min_z) / max(max_z - min_z, 1e-6)) * (height - 60) + 40)
        return x, y

    image = Image.new("RGB", canvas_size, color=(20, 20, 20))
    draw = ImageDraw.Draw(image)
    draw.text((20, 12), title, fill=(240, 240, 240))

    reference_canvas = [to_canvas(point) for point in reference_points]
    if len(reference_canvas) >= 2:
        draw.line(reference_canvas, fill=(170, 170, 170), width=4)

    actual_canvas = [to_canvas(point) for point in actual_positions]
    if len(actual_canvas) >= 2:
        draw.line(actual_canvas, fill=(255, 96, 96), width=4)

    for point, color in (
        (reference_points[0], (80, 220, 96)),
        (reference_points[-1], (255, 220, 64)),
    ):
        x, y = to_canvas(point)
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=color)
    return image


def _resolve_episode_dirs(
    episodes_root: str | Path,
    *,
    scene_ids: Iterable[str] | None = None,
    episode_ids: Iterable[str] | None = None,
    limit_scenes: int | None = None,
    limit_episodes_per_scene: int | None = None,
) -> list[Path]:
    root = Path(episodes_root).resolve()
    scene_dirs = [
        path
        for path in sorted(root.iterdir())
        if path.is_dir() and (path / "scene_summary.json").exists()
    ]
    if scene_ids is not None:
        requested_scene_ids = {scene_id.strip() for scene_id in scene_ids if scene_id.strip()}
        scene_dirs = [path for path in scene_dirs if path.name in requested_scene_ids]
    if limit_scenes is not None:
        scene_dirs = scene_dirs[:limit_scenes]

    requested_episode_ids = None
    if episode_ids is not None:
        requested_episode_ids = {_normalize_episode_id(episode_id) for episode_id in episode_ids if episode_id.strip()}

    episode_dirs: list[Path] = []
    for scene_dir in scene_dirs:
        candidates = [
            path
            for path in sorted(scene_dir.iterdir())
            if path.is_dir() and (path / "episode_info.json").exists()
        ]
        if requested_episode_ids is not None:
            candidates = [path for path in candidates if path.name in requested_episode_ids]
        if limit_episodes_per_scene is not None:
            candidates = candidates[:limit_episodes_per_scene]
        episode_dirs.extend(candidates)
    return episode_dirs


def _run_single_episode(
    *,
    episode_dir: Path,
    variant_name: str,
    emulator_seed: int,
    model_bundle: Phase5ModelBundle,
    output_root: Path,
    forward_step_m: float,
    turn_angle_deg: float,
    lookahead_m: float,
    success_radius_m: float,
    max_steps_multiplier: float,
    grid_shape: tuple[int, int],
    lateral_extent_m: float,
    forward_extent_m: float,
    obstacle_inflation_iters: int,
    use_cost_map: bool,
    obstacle_cost_weight: float,
    endpoint_snap_radius: int,
    save_visualizations: bool,
    max_visualization_steps: int | None,
) -> dict[str, Any]:
    episode_info = _load_json(episode_dir / "episode_info.json")
    scene_id = str(episode_info["scene_id"])
    episode_id = str(episode_info["episode_id"])
    reference_points = [
        np.asarray(point, dtype=np.float32) for point in episode_info["reference_path_points_xyz"]
    ]
    route_cumulative_distances = [
        float(value) for value in episode_info["reference_path_cumulative_distance_m"]
    ]
    intrinsics = episode_info["intrinsics"]
    goal_position = np.asarray(episode_info["goal_position_xyz"], dtype=np.float32)
    start_position = np.asarray(episode_info["start_position_xyz"], dtype=np.float32)
    current_yaw_deg = float(episode_info["start_yaw_deg"])
    geodesic_distance_m = float(episode_info["geodesic_distance_m"])
    max_steps = max(
        len(reference_points),
        int(math.ceil(max(1.0, geodesic_distance_m / max(forward_step_m, 1e-6)) * max_steps_multiplier)),
    )

    episode_output_root = ensure_dir(output_root / scene_id / episode_id)
    if save_visualizations:
        panel_root = ensure_dir(episode_output_root / "panels")
        occupancy_root = ensure_dir(episode_output_root / "occupancy")
        cost_map_root = ensure_dir(episode_output_root / "cost_maps")
        astar_root = ensure_dir(episode_output_root / "astar")
        path_overlay_root = ensure_dir(episode_output_root / "path_overlays")
    else:
        panel_root = occupancy_root = cost_map_root = astar_root = path_overlay_root = None

    simulator = habitat_sim.Simulator(
        _build_navigation_simulator_config(
            episode_info,
            forward_step_m=forward_step_m,
            turn_angle_deg=turn_angle_deg,
        )
    )
    ground_truth_map: GroundTruthTopdownMap | None = None
    try:
        agent = simulator.initialize_agent(0)
        _set_agent_pose(agent, start_position, current_yaw_deg)

        emulator_config = config_from_variant_name(variant_name, seed=emulator_seed)
        emulator = None if emulator_config is None else ApproxFrontEndEmulator(emulator_config)
        global_planner_transform = _build_global_planner_transform(
            reference_points=reference_points,
            start_position=start_position,
            goal_position=goal_position,
            lateral_extent_m=lateral_extent_m,
            forward_extent_m=forward_extent_m,
        )
        global_map_log_odds = np.zeros(
            (int(global_planner_transform.height), int(global_planner_transform.width)),
            dtype=np.float32,
        )
        global_map_observations = np.zeros_like(global_map_log_odds, dtype=np.uint16)
        local_x_grid, local_z_grid = _build_local_grid_coordinates(
            grid_shape,
            lateral_extent_m=lateral_extent_m,
            forward_extent_m=forward_extent_m,
        )
        global_waypoint_lookahead_m = min(
            max(float(lookahead_m), float(forward_step_m) * 2.0),
            max(float(forward_step_m) * 2.0, float(forward_extent_m) * 0.75),
        )

        step_records: list[dict[str, Any]] = []
        planning_snapshots: list[PlanningStepSnapshot] = []
        actual_positions: list[np.ndarray] = [start_position.astype(np.float32)]
        travel_distance_m = 0.0
        min_goal_distance_m = float("inf")
        route_index = 0
        num_collisions = 0
        saved_visualizations = 0
        success = False
        global_path_found_steps = 0
        global_planner_used_steps = 0
        previous_action: str | None = None
        previous_collision = False

        for step_index in range(max_steps):
            current_state = agent.get_state()
            current_position = np.asarray(current_state.position, dtype=np.float32)
            distance_to_goal_before = _horizontal_distance(current_position, goal_position)
            min_goal_distance_m = min(min_goal_distance_m, distance_to_goal_before)
            if distance_to_goal_before <= success_radius_m:
                success = True
                break

            observations = simulator.get_sensor_observations()
            clean_rgb = np.asarray(observations["color_sensor"], dtype=np.uint8)[..., :3]
            depth = np.asarray(observations["depth_sensor"], dtype=np.float32)
            if emulator is None:
                input_rgb = clean_rgb.copy()
            else:
                input_rgb = emulator.emulate(
                    clean_rgb,
                    rng=_seeded_rng(
                        emulator_seed,
                        scene_id=scene_id,
                        episode_id=episode_id,
                        step_index=step_index,
                    ),
                )

            prediction_mask = predict_free_space_mask(model_bundle, input_rgb)
            prediction_overlay = render_free_space_overlay(
                rgb=input_rgb,
                free_space_mask=prediction_mask,
                alpha=0.35,
            )

            route_index = _find_nearest_route_index(current_position, reference_points, start_index=route_index)
            subgoal_world, subgoal_index = _choose_route_subgoal(
                reference_points,
                route_cumulative_distances,
                current_index=route_index,
                lookahead_m=lookahead_m,
            )
            teacher_local_goal_vector = _world_delta_to_local(
                target_position=subgoal_world,
                current_position=current_position,
                current_yaw_deg=current_yaw_deg,
            )

            predicted_free_grid, start_cell = build_local_bev_free_grid(
                free_space_mask=prediction_mask,
                depth=depth,
                intrinsics=intrinsics,
                grid_shape=grid_shape,
                lateral_extent_m=lateral_extent_m,
                forward_extent_m=forward_extent_m,
            )
            observed_free_grid, observed_occupied_grid = _build_local_observation_grids(
                free_space_mask=prediction_mask,
                depth=depth,
                intrinsics=intrinsics,
                grid_shape=grid_shape,
                lateral_extent_m=lateral_extent_m,
                forward_extent_m=forward_extent_m,
            )
            _apply_local_observation_to_global_map(
                observed_free=observed_free_grid,
                observed_occupied=observed_occupied_grid,
                position_xyz=current_position,
                yaw_deg=current_yaw_deg,
                transform=global_planner_transform,
                local_x_grid=local_x_grid,
                local_z_grid=local_z_grid,
                log_odds=global_map_log_odds,
                observations=global_map_observations,
            )

            global_observed_mask, _, global_occupied_mask = _global_log_odds_to_masks(
                log_odds=global_map_log_odds,
                observations=global_map_observations,
            )
            global_planning_occupancy = _dilate_occupancy(
                global_occupied_mask,
                iterations=obstacle_inflation_iters,
            )
            global_start_cell = _world_position_to_grid_cell(
                current_position,
                transform=global_planner_transform,
            )
            global_goal_cell = _world_position_to_grid_cell(
                goal_position,
                transform=global_planner_transform,
            )
            global_start_snap_radius = max(2, int(endpoint_snap_radius))
            global_goal_snap_radius = max(
                int(endpoint_snap_radius),
                int(
                    math.ceil(
                        max(float(success_radius_m), float(forward_step_m))
                        / max(float(global_planner_transform.resolution_m_per_px), 1e-6)
                    )
                ),
            )
            global_planned_start, global_start_snap_distance = snap_to_nearest_free_with_distance(
                global_planning_occupancy,
                global_start_cell,
                max_radius=global_start_snap_radius,
            )
            global_planned_goal, global_goal_snap_distance = snap_to_nearest_free_with_distance(
                global_planning_occupancy,
                global_goal_cell,
                max_radius=global_goal_snap_radius,
            )
            global_cost_map = _build_global_planner_cost_map(
                observed_mask=global_observed_mask,
                occupied_mask=global_planning_occupancy,
                use_cost_map=use_cost_map,
                obstacle_cost_weight=obstacle_cost_weight,
            )
            global_path = None
            global_waypoint_world = None
            planner_source = "teacher_fallback"
            if global_planned_start is not None and global_planned_goal is not None:
                global_path = astar_search(
                    global_planning_occupancy,
                    start=global_planned_start,
                    goal=global_planned_goal,
                    cost_map=global_cost_map,
                )
            if global_path is not None:
                global_path_found_steps += 1
                global_waypoint_cell = _choose_global_waypoint_cell(
                    global_path,
                    resolution_m_per_px=global_planner_transform.resolution_m_per_px,
                    lookahead_m=global_waypoint_lookahead_m,
                )
                global_waypoint_world = _grid_cell_to_world_position(
                    global_waypoint_cell,
                    transform=global_planner_transform,
                    y=float(current_position[1]),
                )
                planner_source = "global_map"
                global_planner_used_steps += 1

            local_goal_vector = (
                teacher_local_goal_vector
                if global_waypoint_world is None
                else _world_delta_to_local(
                    target_position=global_waypoint_world,
                    current_position=current_position,
                    current_yaw_deg=current_yaw_deg,
                )
            )
            clamped_local_goal = _clamp_local_goal(
                local_goal_vector[0],
                local_goal_vector[1],
                lateral_extent_m=lateral_extent_m,
                forward_extent_m=forward_extent_m,
            )
            predicted_occupancy = _dilate_occupancy(
                ~predicted_free_grid,
                iterations=obstacle_inflation_iters,
            )
            controller_occupancy = _dilate_occupancy(
                predicted_occupancy,
                iterations=CONTROLLER_SAFETY_DILATION_ITERS,
            )
            planned_start, start_snap_distance = snap_to_nearest_free_with_distance(
                predicted_occupancy,
                start_cell,
                max_radius=endpoint_snap_radius,
            )

            goal_cell = None if clamped_local_goal is None else _local_goal_to_grid_cell(
                clamped_local_goal,
                grid_shape=grid_shape,
                lateral_extent_m=lateral_extent_m,
                forward_extent_m=forward_extent_m,
            )
            planned_goal = None
            goal_snap_distance = None
            if goal_cell is not None:
                planned_goal, goal_snap_distance = snap_to_nearest_free_with_distance(
                    predicted_occupancy,
                    goal_cell,
                    max_radius=endpoint_snap_radius,
                )

            cost_map = build_cost_map(predicted_occupancy, obstacle_cost_weight) if use_cost_map else None
            predicted_path = None
            if planned_start is not None and planned_goal is not None:
                predicted_path = astar_search(
                    predicted_occupancy,
                    start=planned_start,
                    goal=planned_goal,
                    cost_map=cost_map,
                )
            visual_cost_map = cost_map if cost_map is not None else build_cost_map(
                predicted_occupancy,
                obstacle_cost_weight,
            )
            planning_yaw_deg = float(current_yaw_deg)
            planning_snapshots.append(
                PlanningStepSnapshot(
                    position_xyz=current_position.copy(),
                    yaw_deg=planning_yaw_deg,
                    occupancy=predicted_occupancy.copy(),
                    cost_map=visual_cost_map.copy(),
                    path=None if predicted_path is None else tuple(predicted_path),
                    observed_free=observed_free_grid.copy(),
                    observed_occupied=observed_occupied_grid.copy(),
                )
            )

            action = _choose_action(
                path=predicted_path,
                local_goal_vector=local_goal_vector,
                goal_snap_distance=goal_snap_distance,
                occupancy=controller_occupancy,
                start_cell=start_cell,
                previous_action=previous_action,
                previous_collision=previous_collision,
                grid_shape=grid_shape,
                lateral_extent_m=lateral_extent_m,
                forward_extent_m=forward_extent_m,
                turn_angle_deg=turn_angle_deg,
            )
            should_save_visualization = (
                save_visualizations
                and panel_root is not None
                and occupancy_root is not None
                and cost_map_root is not None
                and astar_root is not None
                and path_overlay_root is not None
                and (
                    max_visualization_steps is None
                    or saved_visualizations < max_visualization_steps
                )
            )

            panel_path = None
            occupancy_path = None
            cost_map_path = None
            astar_path = None
            path_overlay_path = None
            if should_save_visualization:
                image_size = prediction_overlay.shape[1::-1]
                occupancy_rgb = render_occupancy_map(
                    occupancy=predicted_occupancy,
                    grid_shape=grid_shape,
                    image_size=image_size,
                    path=None,
                    start=planned_start,
                    goal=planned_goal,
                )
                cost_map_rgb = render_cost_map(
                    cost_map=visual_cost_map,
                    occupancy=predicted_occupancy,
                    grid_shape=grid_shape,
                    image_size=image_size,
                    path=None,
                    start=planned_start,
                    goal=planned_goal,
                )
                astar_rgb = render_cost_map(
                    cost_map=visual_cost_map,
                    occupancy=predicted_occupancy,
                    grid_shape=grid_shape,
                    image_size=image_size,
                    path=predicted_path,
                    start=planned_start,
                    goal=planned_goal,
                )
                path_overlay = render_path_overlay(
                    rgb=prediction_overlay,
                    grid_shape=grid_shape,
                    path=predicted_path,
                    start=planned_start,
                    goal=planned_goal,
                )
                panel = draw_panel(
                    [
                        ("clean rgb", Image.fromarray(clean_rgb)),
                        (f"input {variant_name}", Image.fromarray(input_rgb)),
                        ("free-space pred", Image.fromarray(prediction_overlay)),
                        ("occupancy map", Image.fromarray(occupancy_rgb)),
                        ("cost map", Image.fromarray(cost_map_rgb)),
                        ("A* plan", Image.fromarray(astar_rgb)),
                        ("robot-view path", Image.fromarray(path_overlay)),
                    ]
                )
                panel_path = panel_root / f"{step_index:06d}_panel.png"
                occupancy_path = occupancy_root / f"{step_index:06d}_occupancy.png"
                cost_map_path = cost_map_root / f"{step_index:06d}_cost_map.png"
                astar_path = astar_root / f"{step_index:06d}_astar.png"
                path_overlay_path = path_overlay_root / f"{step_index:06d}_path.png"
                panel.save(panel_path)
                Image.fromarray(occupancy_rgb).save(occupancy_path)
                Image.fromarray(cost_map_rgb).save(cost_map_path)
                Image.fromarray(astar_rgb).save(astar_path)
                Image.fromarray(path_overlay).save(path_overlay_path)
                saved_visualizations += 1

            collided = bool(agent.act(action))
            if action == "turn_left":
                current_yaw_deg = _normalize_angle_deg(current_yaw_deg - turn_angle_deg)
            elif action == "turn_right":
                current_yaw_deg = _normalize_angle_deg(current_yaw_deg + turn_angle_deg)
            if collided:
                num_collisions += 1
            previous_action = action
            previous_collision = collided

            next_position = np.asarray(agent.get_state().position, dtype=np.float32)
            step_distance = _horizontal_distance(current_position, next_position)
            travel_distance_m += step_distance
            actual_positions.append(next_position.copy())

            distance_to_goal_after = _horizontal_distance(next_position, goal_position)
            min_goal_distance_m = min(min_goal_distance_m, distance_to_goal_after)
            step_records.append(
                {
                    "step_index": int(step_index),
                    "action": action,
                    "collided": collided,
                    "path_found": predicted_path is not None,
                    "path_length_cells": None if predicted_path is None else int(len(predicted_path)),
                    "distance_to_goal_before_m": float(distance_to_goal_before),
                    "distance_to_goal_after_m": float(distance_to_goal_after),
                    "current_position_xyz": [float(value) for value in current_position.tolist()],
                    "next_position_xyz": [float(value) for value in next_position.tolist()],
                    "current_yaw_deg": planning_yaw_deg,
                    "next_yaw_deg": float(current_yaw_deg),
                    "planner_source": planner_source,
                    "global_path_found": global_path is not None,
                    "global_path_length_cells": None if global_path is None else int(len(global_path)),
                    "global_start_snap_distance": global_start_snap_distance,
                    "global_goal_snap_distance": global_goal_snap_distance,
                    "global_waypoint_position_xyz": None
                    if global_waypoint_world is None
                    else [float(value) for value in global_waypoint_world.tolist()],
                    "teacher_route_index": int(route_index),
                    "teacher_subgoal_index": int(subgoal_index),
                    "teacher_subgoal_position_xyz": [float(value) for value in subgoal_world.tolist()],
                    "teacher_local_goal_x_m": float(teacher_local_goal_vector[0]),
                    "teacher_local_goal_z_m": float(teacher_local_goal_vector[1]),
                    "planner_local_goal_x_m": float(local_goal_vector[0]),
                    "planner_local_goal_z_m": float(local_goal_vector[1]),
                    "clamped_local_goal": None
                    if clamped_local_goal is None
                    else {
                        "x_m": float(clamped_local_goal[0]),
                        "z_m": float(clamped_local_goal[1]),
                    },
                    "start_snap_distance": start_snap_distance,
                    "goal_snap_distance": goal_snap_distance,
                    "predicted_free_ratio": float(prediction_mask.mean()),
                    "step_distance_m": float(step_distance),
                    "panel_path": None if panel_path is None else str(panel_path.relative_to(episode_output_root)),
                    "occupancy_path": None if occupancy_path is None else str(occupancy_path.relative_to(episode_output_root)),
                    "cost_map_path": None if cost_map_path is None else str(cost_map_path.relative_to(episode_output_root)),
                    "astar_path": None if astar_path is None else str(astar_path.relative_to(episode_output_root)),
                    "path_overlay_path": None
                    if path_overlay_path is None
                    else str(path_overlay_path.relative_to(episode_output_root)),
                }
            )

        final_position = np.asarray(agent.get_state().position, dtype=np.float32)
        final_goal_distance_m = _horizontal_distance(final_position, goal_position)
        min_goal_distance_m = min(min_goal_distance_m, final_goal_distance_m)
        success = success or final_goal_distance_m <= success_radius_m
        ground_truth_map = _build_ground_truth_topdown_map(
            pathfinder=simulator.pathfinder,
            floor_height=float(start_position[1]),
            reference_position_xyz=start_position,
        )
        spl = float(
            geodesic_distance_m / max(travel_distance_m, geodesic_distance_m)
            if success and geodesic_distance_m > 0.0
            else 0.0
        )
    finally:
        simulator.close()

    write_jsonl(episode_output_root / "steps.jsonl", step_records)
    topdown_planning_image = _render_topdown_planning(
        reference_points=reference_points,
        actual_positions=actual_positions,
        planning_snapshots=planning_snapshots,
        ground_truth_map=ground_truth_map,
        title=f"{scene_id} {episode_id} {variant_name}",
        grid_shape=grid_shape,
        lateral_extent_m=lateral_extent_m,
        forward_extent_m=forward_extent_m,
    )
    topdown_planning_path = episode_output_root / "topdown_planning.png"
    topdown_planning_image.save(topdown_planning_path)
    topdown_path = None
    topdown_planning_debug_path = None
    if save_visualizations:
        topdown_image = _render_topdown_route(
            reference_points=reference_points,
            actual_positions=actual_positions,
            title=f"{scene_id} {episode_id} {variant_name}",
        )
        topdown_path = episode_output_root / "topdown_route.png"
        topdown_image.save(topdown_path)
        topdown_planning_debug_image = _render_topdown_planning_debug(
            reference_points=reference_points,
            actual_positions=actual_positions,
            planning_snapshots=planning_snapshots,
            title=f"{scene_id} {episode_id} {variant_name}",
            grid_shape=grid_shape,
            lateral_extent_m=lateral_extent_m,
            forward_extent_m=forward_extent_m,
        )
        topdown_planning_debug_path = episode_output_root / "topdown_planning_debug.png"
        topdown_planning_debug_image.save(topdown_planning_debug_path)

    summary = {
        "scene_id": scene_id,
        "episode_id": episode_id,
        "variant_name": variant_name,
        "model_name": model_bundle.model_name,
        "num_reference_frames": int(len(reference_points)),
        "num_steps": int(len(step_records)),
        "geodesic_distance_m": float(geodesic_distance_m),
        "travel_distance_m": float(travel_distance_m),
        "distance_to_goal_final_m": float(final_goal_distance_m),
        "distance_to_goal_min_m": float(min_goal_distance_m),
        "success_radius_m": float(success_radius_m),
        "success": bool(success),
        "num_collisions": int(num_collisions),
        "collision_rate_per_step": float(num_collisions / len(step_records) if step_records else 0.0),
        "spl": spl,
        "path_length_ratio": float(travel_distance_m / geodesic_distance_m if geodesic_distance_m > 0.0 else 0.0),
        "global_path_found_rate": float(global_path_found_steps / len(step_records) if step_records else 0.0),
        "global_planner_usage_rate": float(global_planner_used_steps / len(step_records) if step_records else 0.0),
        "topdown_route_path": None
        if topdown_path is None
        else str(topdown_path.relative_to(episode_output_root)),
        "topdown_planning_path": str(topdown_planning_path.relative_to(episode_output_root)),
        "topdown_planning_debug_path": None
        if topdown_planning_debug_path is None
        else str(topdown_planning_debug_path.relative_to(episode_output_root)),
        "saved_visualizations": int(saved_visualizations),
    }
    write_json(episode_output_root / "summary.json", summary)
    return summary


def run_sequential_navigation(
    *,
    episodes_root: str | Path,
    phase5_run_dir: str | Path,
    variant_names: Iterable[str],
    scene_ids: Iterable[str] | None = None,
    episode_ids: Iterable[str] | None = None,
    limit_scenes: int | None = None,
    limit_episodes_per_scene: int | None = None,
    lookahead_m: float = 1.0,
    success_radius_m: float = 0.75,
    max_steps_multiplier: float = 3.0,
    forward_step_m: float = 0.25,
    turn_angle_deg: float = 10.0,
    grid_shape: tuple[int, int] = (80, 80),
    lateral_extent_m: float = DEFAULT_LATERAL_EXTENT_M,
    forward_extent_m: float = DEFAULT_FORWARD_EXTENT_M,
    obstacle_inflation_iters: int = 0,
    use_cost_map: bool = True,
    obstacle_cost_weight: float = 2.0,
    endpoint_snap_radius: int = 8,
    output_dir: str | Path = "outputs/sequential_nav",
    run_name: str | None = None,
    device: str = "auto",
    seed: int = 7,
    save_visualizations: bool = False,
    max_visualization_steps_per_episode: int | None = 32,
    overwrite: bool = False,
) -> dict[str, Any]:
    episodes_path = Path(episodes_root).resolve()
    phase5_path = Path(phase5_run_dir).resolve()
    output_root = resolve_path(output_dir)
    selected_device = resolve_device(device)
    model_bundle = load_phase5_model_bundle(phase5_path, selected_device)
    variants = normalize_variant_list(variant_names)
    if not variants:
        raise ValueError("At least one navigation variant is required.")

    episode_dirs = _resolve_episode_dirs(
        episodes_path,
        scene_ids=scene_ids,
        episode_ids=episode_ids,
        limit_scenes=limit_scenes,
        limit_episodes_per_scene=limit_episodes_per_scene,
    )
    if not episode_dirs:
        raise FileNotFoundError(f"No episode directories were found under {episodes_path}.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    resolved_run_name = run_name or f"seqnav_{phase5_path.name}_{timestamp}"
    run_root = output_root / resolved_run_name
    if run_root.exists():
        if not overwrite:
            raise FileExistsError(f"Run directory already exists: {run_root}")
        shutil.rmtree(run_root)
    ensure_dir(run_root)

    config_payload = {
        "episodes_root": str(episodes_path),
        "phase5_run_dir": str(phase5_path),
        "variants": variants,
        "planner_mode": "global_map_hierarchical",
        "scene_ids": None if scene_ids is None else [scene_id for scene_id in scene_ids],
        "episode_ids": None if episode_ids is None else [_normalize_episode_id(episode_id) for episode_id in episode_ids],
        "limit_scenes": limit_scenes,
        "limit_episodes_per_scene": limit_episodes_per_scene,
        "lookahead_m": lookahead_m,
        "success_radius_m": success_radius_m,
        "max_steps_multiplier": max_steps_multiplier,
        "forward_step_m": forward_step_m,
        "turn_angle_deg": turn_angle_deg,
        "grid_shape": {"height": int(grid_shape[0]), "width": int(grid_shape[1])},
        "lateral_extent_m": lateral_extent_m,
        "forward_extent_m": forward_extent_m,
        "obstacle_inflation_iters": obstacle_inflation_iters,
        "use_cost_map": use_cost_map,
        "obstacle_cost_weight": obstacle_cost_weight,
        "endpoint_snap_radius": endpoint_snap_radius,
        "device": str(selected_device),
        "seed": int(seed),
        "save_visualizations": save_visualizations,
        "max_visualization_steps_per_episode": max_visualization_steps_per_episode,
        "model_bundle": {
            "model_name": model_bundle.model_name,
            "image_size": list(model_bundle.image_size),
            "decision_threshold": model_bundle.decision_threshold,
            "checkpoint_path": str(model_bundle.checkpoint_path),
        },
    }
    write_json(run_root / "config.json", config_payload)

    overall_summary: dict[str, Any] = {
        "run_dir": str(run_root),
        "num_episode_dirs": len(episode_dirs),
        "variants": {},
    }
    for variant_name in variants:
        variant_root = ensure_dir(run_root / variant_name)
        episode_summaries: list[dict[str, Any]] = []
        progress = tqdm(episode_dirs, desc=f"Sequential nav {variant_name}")
        for episode_dir in progress:
            episode_summary = _run_single_episode(
                episode_dir=episode_dir,
                variant_name=variant_name,
                emulator_seed=seed,
                model_bundle=model_bundle,
                output_root=variant_root,
                forward_step_m=forward_step_m,
                turn_angle_deg=turn_angle_deg,
                lookahead_m=lookahead_m,
                success_radius_m=success_radius_m,
                max_steps_multiplier=max_steps_multiplier,
                grid_shape=grid_shape,
                lateral_extent_m=lateral_extent_m,
                forward_extent_m=forward_extent_m,
                obstacle_inflation_iters=obstacle_inflation_iters,
                use_cost_map=use_cost_map,
                obstacle_cost_weight=obstacle_cost_weight,
                endpoint_snap_radius=endpoint_snap_radius,
                save_visualizations=save_visualizations,
                max_visualization_steps=max_visualization_steps_per_episode,
            )
            episode_summaries.append(episode_summary)
            progress.set_postfix(
                success=f"{sum(1 for item in episode_summaries if item['success'])}/{len(episode_summaries)}"
            )

        write_jsonl(variant_root / "episodes.jsonl", episode_summaries)
        num_episodes = len(episode_summaries)
        num_success = sum(1 for item in episode_summaries if item["success"])
        total_collisions = sum(int(item["num_collisions"]) for item in episode_summaries)
        total_steps = sum(int(item["num_steps"]) for item in episode_summaries)
        variant_summary = {
            "variant_name": variant_name,
            "num_episodes": int(num_episodes),
            "num_success": int(num_success),
            "success_rate": float(num_success / num_episodes if num_episodes else 0.0),
            "mean_spl": float(np.mean([item["spl"] for item in episode_summaries]) if episode_summaries else 0.0),
            "mean_final_distance_m": float(
                np.mean([item["distance_to_goal_final_m"] for item in episode_summaries])
                if episode_summaries
                else 0.0
            ),
            "mean_path_length_ratio": float(
                np.mean([item["path_length_ratio"] for item in episode_summaries])
                if episode_summaries
                else 0.0
            ),
            "mean_steps": float(
                np.mean([item["num_steps"] for item in episode_summaries]) if episode_summaries else 0.0
            ),
            "mean_global_path_found_rate": float(
                np.mean([item["global_path_found_rate"] for item in episode_summaries])
                if episode_summaries
                else 0.0
            ),
            "mean_global_planner_usage_rate": float(
                np.mean([item["global_planner_usage_rate"] for item in episode_summaries])
                if episode_summaries
                else 0.0
            ),
            "total_collisions": int(total_collisions),
            "collision_rate_per_step": float(total_collisions / total_steps if total_steps else 0.0),
        }
        write_json(variant_root / "summary.json", variant_summary)
        overall_summary["variants"][variant_name] = variant_summary

    write_json(run_root / "summary.json", overall_summary)
    return overall_summary
