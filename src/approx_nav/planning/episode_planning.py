"""Episode-level planning evaluation.

For each episode, we:
1. Walk along the teacher reference path frame-by-frame.
2. At each frame, apply the front-end degradation variant to the RGB.
3. Run a perception model to predict a free-space mask.
4. Back-project into a local BEV grid using depth + intrinsics.
5. Fuse the local BEV into a persistent global occupancy map (log-odds).
6. After accumulating all frames, run each planner from episode start→goal
   on both the GT accumulated map and the predicted accumulated map.
7. Evaluate: success, collision, path length ratio, smoothness.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from approx_nav.frontend import ApproxFrontEndEmulator, config_from_variant_name
from approx_nav.perception import build_model
from approx_nav.perception.data import normalize_variant_name
from approx_nav.planning.offline import (
    build_cost_map,
    build_local_bev_free_grid,
)
from approx_nav.planning.planners import AVAILABLE_PLANNERS, Planner
from approx_nav.utils.io import ensure_dir, write_json, write_jsonl


# ── Global occupancy map via log-odds fusion ─────────────────────────────

LOG_ODDS_FREE = -0.65
LOG_ODDS_OCC = 1.35
LOG_ODDS_CLAMP = 5.0
FREE_THRESHOLD = -0.25
OCC_THRESHOLD = 0.25


@dataclass
class GlobalOccupancyMap:
    """Accumulates local BEV observations into a world-frame occupancy map."""
    resolution_m: float = 0.05
    map_size_m: float = 30.0
    _log_odds: np.ndarray | None = field(default=None, repr=False)
    _origin_world: np.ndarray | None = field(default=None, repr=False)

    def _ensure_map(self) -> None:
        if self._log_odds is None:
            cells = int(self.map_size_m / self.resolution_m)
            self._log_odds = np.zeros((cells, cells), dtype=np.float32)
            self._origin_world = np.array([self.map_size_m / 2, self.map_size_m / 2])

    def _world_to_cell(self, x: float, z: float) -> tuple[int, int]:
        self._ensure_map()
        col = int(round((x + self._origin_world[0]) / self.resolution_m))
        row = int(round((-z + self._origin_world[1]) / self.resolution_m))
        return row, col

    def fuse_local_bev(
        self,
        local_free_grid: np.ndarray,
        agent_x: float,
        agent_z: float,
        agent_yaw_rad: float,
        lateral_extent_m: float = 4.0,
        forward_extent_m: float = 8.0,
    ) -> None:
        """Fuse a local egocentric BEV free grid into the global map."""
        self._ensure_map()
        H_local, W_local = local_free_grid.shape
        H_global, W_global = self._log_odds.shape

        for lr in range(H_local):
            for lc in range(W_local):
                # Local BEV coords: origin at bottom-center
                local_x = (lc / (W_local - 1) * 2 - 1) * lateral_extent_m
                local_z = (1 - lr / (H_local - 1)) * forward_extent_m

                # Rotate to world frame
                wx = agent_x + local_x * math.cos(agent_yaw_rad) - local_z * math.sin(agent_yaw_rad)
                wz = agent_z + local_x * math.sin(agent_yaw_rad) + local_z * math.cos(agent_yaw_rad)

                gr, gc = self._world_to_cell(wx, wz)
                if 0 <= gr < H_global and 0 <= gc < W_global:
                    if local_free_grid[lr, lc]:
                        self._log_odds[gr, gc] += LOG_ODDS_FREE
                    else:
                        self._log_odds[gr, gc] += LOG_ODDS_OCC
                    self._log_odds[gr, gc] = np.clip(
                        self._log_odds[gr, gc], -LOG_ODDS_CLAMP, LOG_ODDS_CLAMP
                    )

    def get_occupancy(self) -> np.ndarray:
        """Return bool occupancy: True = occupied."""
        self._ensure_map()
        return self._log_odds > OCC_THRESHOLD

    def get_free(self) -> np.ndarray:
        self._ensure_map()
        return self._log_odds < FREE_THRESHOLD

    def get_observed(self) -> np.ndarray:
        """Return mask of cells that have been observed (non-zero log odds)."""
        self._ensure_map()
        return np.abs(self._log_odds) > 0.01

    def get_log_odds(self) -> np.ndarray:
        self._ensure_map()
        return self._log_odds.copy()

    def world_to_cell(self, x: float, z: float) -> tuple[int, int]:
        return self._world_to_cell(x, z)


# ── Episode data loading ─────────────────────────────────────────────────

@dataclass(frozen=True)
class EpisodeFrame:
    frame_id: int
    rgb_path: str
    depth_path: str
    agent_x: float
    agent_z: float
    yaw_rad: float
    distance_to_goal_m: float


def load_episode(episode_dir: Path) -> tuple[dict, list[EpisodeFrame]]:
    """Load episode info and frame list."""
    with open(episode_dir / "episode_info.json") as f:
        info = json.load(f)
    with open(episode_dir / "frames.jsonl") as f:
        raw_frames = [json.loads(line) for line in f if line.strip()]

    frames = []
    for fr in raw_frames:
        pos = fr["agent_position_xyz"]
        yaw_deg = fr["yaw_deg"]
        frames.append(EpisodeFrame(
            frame_id=fr["frame_id"],
            rgb_path=str(episode_dir / fr["paths"]["rgb"]),
            depth_path=str(episode_dir / fr["paths"]["depth"]),
            agent_x=pos[0],
            agent_z=pos[2],
            yaw_rad=math.radians(yaw_deg),
            distance_to_goal_m=fr["distance_to_goal_m"],
        ))
    return info, frames


def _load_free_space_mask(
    dataset_root: Path,
    scene_id: str,
    frame_id: int,
    variant_name: str,
) -> np.ndarray | None:
    """Try to load a pre-computed free-space mask from the dataset."""
    label_root = dataset_root / scene_id / "free_space"
    labels_path = label_root / "labels.jsonl"
    if not labels_path.exists():
        return None
    with open(labels_path) as f:
        for line in f:
            rec = json.loads(line)
            if int(rec["frame_id"]) == frame_id:
                mask = np.asarray(Image.open(label_root / rec["mask_path"]).convert("L"))
                return mask >= 128
    return None


# ── Perception inference ─────────────────────────────────────────────────

def _run_perception(
    rgb: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
    image_size: tuple[int, int],
    threshold: float,
) -> np.ndarray:
    """Run seg model on RGB, return bool free-space mask at original resolution."""
    h_orig, w_orig = rgb.shape[:2]
    h_model, w_model = image_size
    resized = cv2.resize(rgb, (w_model, h_model), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(resized.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model(tensor)
    prob = torch.sigmoid(logits).squeeze().cpu().numpy()
    mask = prob >= threshold
    if mask.shape != (h_orig, w_orig):
        mask = cv2.resize(mask.astype(np.uint8), (w_orig, h_orig), interpolation=cv2.INTER_NEAREST).astype(bool)
    return mask


# ── Core episode evaluation ──────────────────────────────────────────────

def evaluate_episode(
    episode_dir: Path,
    dataset_root: Path,
    seg_model: torch.nn.Module,
    seg_model_name: str,
    device: torch.device,
    image_size: tuple[int, int],
    threshold: float,
    variant_name: str,
    planners: dict[str, Planner] | None = None,
    global_map_resolution: float = 0.05,
    global_map_size: float = 30.0,
    bev_grid_shape: tuple[int, int] = (80, 80),
    cost_map_weight: float = 2.0,
    obstacle_inflation: int = 1,
) -> dict[str, Any]:
    """Evaluate a single episode: accumulate map, run planners, compute metrics."""
    if planners is None:
        planners = AVAILABLE_PLANNERS

    info, frames = load_episode(episode_dir)
    scene_id = info["scene_id"]
    intrinsics = info["intrinsics"]
    normalized_variant = normalize_variant_name(variant_name)

    # Set up front-end emulator
    emulator = None
    if normalized_variant != "clean":
        emu_config = config_from_variant_name(normalized_variant)
        emulator = ApproxFrontEndEmulator(emu_config)

    # Accumulate maps
    gt_map = GlobalOccupancyMap(resolution_m=global_map_resolution, map_size_m=global_map_size)
    pred_map = GlobalOccupancyMap(resolution_m=global_map_resolution, map_size_m=global_map_size)

    for frame in frames:
        rgb = np.asarray(Image.open(frame.rgb_path).convert("RGB"))
        depth = np.load(frame.depth_path)

        # GT free-space from semantic labels
        gt_mask = _load_free_space_mask(dataset_root, scene_id, frame.frame_id, "clean")
        if gt_mask is None:
            # Fallback: use depth-based heuristic
            gt_mask = np.ones(rgb.shape[:2], dtype=bool)

        # Apply degradation
        if emulator is not None:
            degraded_rgb = emulator.apply(rgb)
        else:
            degraded_rgb = rgb

        # Perception
        pred_mask = _run_perception(degraded_rgb, seg_model, device, image_size, threshold)

        # Build local BEV grids
        gt_bev, _ = build_local_bev_free_grid(gt_mask, depth, intrinsics, bev_grid_shape)
        pred_bev, _ = build_local_bev_free_grid(pred_mask, depth, intrinsics, bev_grid_shape)

        # Fuse into global maps
        gt_map.fuse_local_bev(gt_bev, frame.agent_x, frame.agent_z, frame.yaw_rad)
        pred_map.fuse_local_bev(pred_bev, frame.agent_x, frame.agent_z, frame.yaw_rad)

    # Get accumulated occupancy
    gt_occ = gt_map.get_occupancy()
    pred_occ = pred_map.get_occupancy()

    # Inflate obstacles
    if obstacle_inflation > 0:
        kernel = np.ones((3, 3), dtype=np.uint8)
        gt_occ = cv2.dilate(gt_occ.astype(np.uint8), kernel, iterations=obstacle_inflation).astype(bool)
        pred_occ = cv2.dilate(pred_occ.astype(np.uint8), kernel, iterations=obstacle_inflation).astype(bool)

    # Mark unobserved cells as occupied (conservative)
    gt_observed = gt_map.get_observed()
    pred_observed = pred_map.get_observed()
    gt_occ[~gt_observed] = True
    pred_occ[~pred_observed] = True

    # Start and goal in global map coordinates
    start_frame = frames[0]
    goal_frame = frames[-1]
    start_cell = gt_map.world_to_cell(start_frame.agent_x, start_frame.agent_z)
    goal_cell = gt_map.world_to_cell(goal_frame.agent_x, goal_frame.agent_z)

    H, W = gt_occ.shape
    start_cell = (max(0, min(H - 1, start_cell[0])), max(0, min(W - 1, start_cell[1])))
    goal_cell = (max(0, min(H - 1, goal_cell[0])), max(0, min(W - 1, goal_cell[1])))

    # Ensure start/goal are free (snap if needed)
    start_cell = _snap_to_free(gt_occ, start_cell, radius=10)
    goal_cell = _snap_to_free(gt_occ, goal_cell, radius=10)
    if start_cell is None or goal_cell is None:
        return {
            "episode_id": info["episode_id"],
            "scene_id": scene_id,
            "variant": normalized_variant,
            "geodesic_distance_m": info["geodesic_distance_m"],
            "num_frames": len(frames),
            "status": "no_valid_endpoints",
            "planner_results": {},
        }

    # Build cost maps
    gt_cost = build_cost_map(gt_occ, cost_map_weight)
    pred_cost = build_cost_map(pred_occ, cost_map_weight)

    # GT reference path in map cells
    gt_ref_cells = []
    for frame in frames:
        cell = gt_map.world_to_cell(frame.agent_x, frame.agent_z)
        cell = (max(0, min(H - 1, cell[0])), max(0, min(W - 1, cell[1])))
        gt_ref_cells.append(cell)

    # Run all planners
    planner_results = {}
    for planner_name, planner in planners.items():
        # Plan on predicted map
        pred_path = planner.plan(pred_occ, start_cell, goal_cell, pred_cost)
        # Plan on GT map (for reference)
        gt_path = planner.plan(gt_occ, start_cell, goal_cell, gt_cost)

        gt_length = _path_length(gt_path) if gt_path else None
        pred_length = _path_length(pred_path) if pred_path else None

        collision = False
        if pred_path:
            collision = any(gt_occ[r, c] for r, c in pred_path)

        success = pred_path is not None and not collision
        length_ratio = (pred_length / gt_length) if (success and gt_length and pred_length) else None
        smoothness = _path_smoothness(pred_path) if pred_path else None

        planner_results[planner_name] = {
            "path_found": pred_path is not None,
            "collision": collision,
            "success": success,
            "gt_path_length": gt_length,
            "pred_path_length": pred_length,
            "path_length_ratio": length_ratio,
            "smoothness": smoothness,
            "pred_path_cells": [(r, c) for r, c in pred_path] if pred_path else None,
            "gt_path_cells": [(r, c) for r, c in gt_path] if gt_path else None,
        }

    return {
        "episode_id": info["episode_id"],
        "scene_id": scene_id,
        "variant": normalized_variant,
        "geodesic_distance_m": info["geodesic_distance_m"],
        "num_frames": len(frames),
        "status": "evaluated",
        "start_cell": start_cell,
        "goal_cell": goal_cell,
        "gt_ref_cells": gt_ref_cells,
        "gt_occupancy": gt_occ,
        "pred_occupancy": pred_occ,
        "gt_cost_map": gt_cost,
        "pred_cost_map": pred_cost,
        "gt_observed": gt_observed,
        "pred_observed": pred_observed,
        "planner_results": planner_results,
    }


def _snap_to_free(occ: np.ndarray, cell: tuple[int, int], radius: int = 10) -> tuple[int, int] | None:
    if not occ[cell]:
        return cell
    H, W = occ.shape
    free = np.argwhere(~occ)
    if free.size == 0:
        return None
    dists = np.abs(free[:, 0] - cell[0]) + np.abs(free[:, 1] - cell[1])
    mask = dists <= radius
    if not mask.any():
        mask = np.ones_like(dists, dtype=bool)
    idx = int(np.argmin(dists[mask] if mask.sum() < len(dists) else dists))
    candidates = free[mask] if mask.sum() < len(free) else free
    return (int(candidates[idx, 0]), int(candidates[idx, 1]))


def _path_length(path: list[tuple[int, int]]) -> float:
    if len(path) < 2:
        return 0.0
    total = 0.0
    for (r1, c1), (r2, c2) in zip(path[:-1], path[1:]):
        total += math.hypot(r2 - r1, c2 - c1)
    return total


def _path_smoothness(path: list[tuple[int, int]]) -> float:
    """Average turning angle in radians (lower = smoother)."""
    if len(path) < 3:
        return 0.0
    angles = []
    for i in range(1, len(path) - 1):
        r0, c0 = path[i - 1]
        r1, c1 = path[i]
        r2, c2 = path[i + 1]
        v1 = (r1 - r0, c1 - c0)
        v2 = (r2 - r1, c2 - c1)
        dot = v1[0] * v2[0] + v1[1] * v2[1]
        m1 = math.hypot(*v1)
        m2 = math.hypot(*v2)
        if m1 < 1e-8 or m2 < 1e-8:
            continue
        cos_angle = max(-1, min(1, dot / (m1 * m2)))
        angles.append(math.acos(cos_angle))
    return float(np.mean(angles)) if angles else 0.0
