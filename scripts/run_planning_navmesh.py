"""Phase 7b — Planning on navmesh-derived occupancy grids.

Instead of BEV-accumulated maps, this script:
1. Loads the Habitat navmesh → rasterises a GT occupancy grid via PathFinder.get_topdown_view
2. Builds degraded occupancy grids from seg-model predictions (BEV accumulation)
3. Uses navmesh-sampled start/goal pairs (deterministic, well-separated)
4. Runs planners on both GT and degraded grids
5. Evaluates paths for collision on the GT grid
6. Saves CSV metrics + professional visualisation with GT map as clear background

Usage:
    python scripts/run_planning_navmesh.py \
        --seg-model enet --eval-variants clean q4 q2 --num-episodes 5
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from approx_nav.perception.data import (
    normalize_variant_name,
    resolve_scene_dirs,
    split_scene_ids,
)
from approx_nav.planning.planners import AVAILABLE_PLANNERS, PLANNER_LABELS
from approx_nav.utils.io import ensure_dir, write_json

# ---------------------------------------------------------------------------
# Degradation variants (same as other phases)
# ---------------------------------------------------------------------------

DEGRADATION_EVAL_VARIANTS = [
    "clean", "q2", "q3", "q4", "q6",
    "q8_rn0p03", "q8_rn0p05", "q8_rn0p1",
    "q8_g0p8", "q8_g1p2", "q8_g1p5",
    "q8_o0p05", "q8_o0p1", "q8_o0p2",
    "q8_clip0_0p6", "q8_clip0_0p8",
    "q8_fpnc0p02_fpnp0p01",
    "q4_rn0p03", "q4_rn0p03_g1p2",
    "q8_rn0p03_g1p2_fpnc0p02_fpnp0p01",
    "q4_rn0p03_g1p2_o0p05_clip0_0p8_fpnc0p02_fpnp0p01",
]

DEFAULT_PLANNERS = ["astar_cost", "theta_star", "potential_field", "rrt_star", "prm"]

SNAP_RADIUS = 15


# ── Navmesh utilities ────────────────────────────────────────────────────

def load_navmesh_occupancy(
    navmesh_path: str | Path,
    resolution_m: float = 0.05,
    agent_height: float = 0.1,
    island_index: int = -1,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load navmesh and rasterise a GT occupancy grid.

    Returns
    -------
    occupancy : (H, W) bool — True = obstacle
    observed  : (H, W) bool — all True (full observability)
    meta : dict with bounds, resolution, grid_size, etc.
    """
    import habitat_sim

    pf = habitat_sim.nav.PathFinder()
    pf.load_nav_mesh(str(navmesh_path))
    if not pf.is_loaded:
        raise RuntimeError(f"Failed to load navmesh: {navmesh_path}")

    # Use largest island if not specified
    if island_index < 0:
        areas = [pf.island_area(i) for i in range(pf.num_islands)]
        island_index = int(np.argmax(areas))

    # get_topdown_view returns True=navigable
    navigable = pf.get_topdown_view(resolution_m, agent_height)
    occupancy = ~navigable  # True=obstacle

    bounds = pf.get_bounds()
    meta = {
        "resolution_m": resolution_m,
        "agent_height": agent_height,
        "bounds_min": [float(bounds[0][i]) for i in range(3)],
        "bounds_max": [float(bounds[1][i]) for i in range(3)],
        "grid_shape": list(occupancy.shape),
        "island_index": island_index,
        "num_islands": pf.num_islands,
    }

    observed = np.ones_like(occupancy)
    return occupancy, observed, meta


def sample_navmesh_episodes(
    navmesh_path: str | Path,
    num_episodes: int = 5,
    min_geodesic_m: float = 3.0,
    max_geodesic_m: float = 20.0,
    seed: int = 7,
) -> list[dict[str, Any]]:
    """Sample start/goal pairs from navmesh with geodesic path."""
    import habitat_sim

    pf = habitat_sim.nav.PathFinder()
    pf.load_nav_mesh(str(navmesh_path))
    pf.seed(seed)

    areas = [pf.island_area(i) for i in range(pf.num_islands)]
    island_idx = int(np.argmax(areas))

    rng = random.Random(seed)
    episodes = []
    attempts = 0
    max_attempts = num_episodes * 200

    while len(episodes) < num_episodes and attempts < max_attempts:
        attempts += 1
        start = np.asarray(pf.get_random_navigable_point(
            max_tries=50, island_index=island_idx), dtype=np.float32)
        goal = np.asarray(pf.get_random_navigable_point(
            max_tries=50, island_index=island_idx), dtype=np.float32)

        if not (np.all(np.isfinite(start)) and np.all(np.isfinite(goal))):
            continue

        path = habitat_sim.ShortestPath()
        path.requested_start = start
        path.requested_end = goal
        if not pf.find_path(path):
            continue

        geo_dist = path.geodesic_distance
        if not (min_geodesic_m <= geo_dist <= max_geodesic_m):
            continue

        # Ensure minimum Euclidean separation
        euclidean = float(np.linalg.norm(goal - start))
        if euclidean < 2.0:
            continue

        episodes.append({
            "episode_id": f"ep_{len(episodes):03d}",
            "start_xyz": start.tolist(),
            "goal_xyz": goal.tolist(),
            "geodesic_distance_m": float(geo_dist),
            "reference_path_xyz": [list(map(float, p)) for p in path.points],
        })

    return episodes


def world_to_grid(
    x: float, z: float, meta: dict[str, Any],
) -> tuple[int, int]:
    """Convert world XZ coordinates to grid (row, col)."""
    res = meta["resolution_m"]
    x_min = meta["bounds_min"][0]
    z_min = meta["bounds_min"][2]
    col = int(round((x - x_min) / res))
    row = int(round((z - z_min) / res))
    # Flip row so that +Z goes up in the image
    H = meta["grid_shape"][0]
    row = H - 1 - row
    return (row, col)


def world_path_to_grid(
    path_xyz: list[list[float]], meta: dict[str, Any],
) -> list[tuple[int, int]]:
    """Convert a list of world XYZ points to grid cells."""
    return [world_to_grid(p[0], p[2], meta) for p in path_xyz]


# ── BEV accumulation for degraded maps ────────────────────────────────────

def build_degraded_occupancy(
    scene_dir: Path,
    variant_name: str,
    seg_run_dir: Path,
    gt_meta: dict[str, Any],
) -> np.ndarray:
    """Build degraded occupancy grid from seg predictions, aligned to GT grid.

    Directly rasterises per-frame BEV predictions into the navmesh-aligned
    grid using log-odds fusion, matching the GT grid bounds exactly.
    """
    import cv2
    from approx_nav.planning.offline import (
        build_local_bev_free_grid,
        _load_binary_mask,
        _load_jsonl,
        _load_scene_intrinsics,
    )
    from approx_nav.perception.data import (
        normalize_variant_name as _norm,
        resolve_variant_frames_path,
    )

    H, W = gt_meta["grid_shape"]
    res = gt_meta["resolution_m"]
    x_min = gt_meta["bounds_min"][0]
    z_min = gt_meta["bounds_min"][2]

    norm_variant = _norm(variant_name)
    scene_path = scene_dir.resolve()
    run_path = seg_run_dir.resolve()

    # Load frame metadata
    base_frames = _load_jsonl(scene_path / "frames.jsonl")
    intrinsics = _load_scene_intrinsics(scene_path)

    # Load prediction index
    pred_index: dict[int, dict[str, Any]] = {}
    pred_jsonl = run_path / "eval" / norm_variant / "predictions.jsonl"
    if pred_jsonl.exists():
        for rec in _load_jsonl(pred_jsonl):
            if str(rec["scene_id"]) == scene_path.name:
                pred_index[int(rec["frame_id"])] = rec

    # Load GT label index (for fallback)
    label_index: dict[int, dict[str, Any]] = {}
    labels_path = scene_path / "free_space" / "labels.jsonl"
    if labels_path.exists():
        for rec in _load_jsonl(labels_path):
            label_index[int(rec["frame_id"])] = rec

    # Log-odds grid
    log_odds = np.zeros((H, W), dtype=np.float32)
    LOG_FREE = -0.65
    LOG_OCC = 1.35
    LOG_CLAMP = 5.0

    for frame_rec in base_frames:
        fid = int(frame_rec["frame_id"])

        # Get free-space mask from predictions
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

        # Build local BEV
        local_free, _ = build_local_bev_free_grid(
            free_space_mask=mask, depth=depth, intrinsics=intrinsics,
            grid_shape=(80, 80))

        # Build observed BEV
        all_mask = np.ones_like(mask, dtype=bool)
        local_observed, _ = build_local_bev_free_grid(
            free_space_mask=all_mask, depth=depth, intrinsics=intrinsics,
            grid_shape=(80, 80))

        # Agent pose
        agent_pos = frame_rec["agent_position_xyz"]
        yaw_rad = math.radians(float(frame_rec.get("yaw_deg", 0.0)))
        agent_x = float(agent_pos[0])
        agent_z = float(agent_pos[2])

        # Local BEV → world → navmesh-aligned grid
        H_local, W_local = local_free.shape
        lr_arr, lc_arr = np.meshgrid(
            np.arange(H_local), np.arange(W_local), indexing="ij")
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

        # World → navmesh grid (matching GT grid exactly)
        gc = np.round((wx - x_min) / res).astype(int)
        # Flip Z axis: higher Z → lower row index
        gr = H - 1 - np.round((wz - z_min) / res).astype(int)

        valid = (gc >= 0) & (gc < W) & (gr >= 0) & (gr < H)
        gc_v = gc[valid]
        gr_v = gr[valid]
        is_free = local_free.ravel()[valid]
        is_observed = local_observed.ravel()[valid]

        free_mask = is_free & is_observed
        occ_mask = ~is_free & is_observed
        np.add.at(log_odds, (gr_v[free_mask], gc_v[free_mask]), LOG_FREE)
        np.add.at(log_odds, (gr_v[occ_mask], gc_v[occ_mask]), LOG_OCC)

    np.clip(log_odds, -LOG_CLAMP, LOG_CLAMP, out=log_odds)
    occupancy = log_odds > 0.25
    return occupancy


# ── Planning helpers ──────────────────────────────────────────────────────

def build_cost_map(occupancy: np.ndarray) -> np.ndarray:
    """Build distance-transform cost map."""
    import cv2
    free = (~occupancy).astype(np.uint8)
    dist = cv2.distanceTransform(free, cv2.DIST_L2, 3).astype(np.float32)
    # Invert: close to obstacle = high cost
    max_dist = max(float(dist.max()), 1.0)
    cost = max_dist - dist
    cost[occupancy] = np.inf
    return cost


def snap_to_nearest_free(
    occupancy: np.ndarray, target: tuple[int, int], radius: int,
) -> tuple[int, int] | None:
    H, W = occupancy.shape
    r, c = target
    if 0 <= r < H and 0 <= c < W and not occupancy[r, c]:
        return target
    free_coords = np.argwhere(~occupancy)
    if free_coords.size == 0:
        return None
    dists = np.abs(free_coords[:, 0] - r) + np.abs(free_coords[:, 1] - c)
    mask = dists <= radius
    if not mask.any():
        return None
    candidates = free_coords[mask]
    candidate_dists = dists[mask]
    idx = int(np.argmin(candidate_dists))
    return (int(candidates[idx, 0]), int(candidates[idx, 1]))


def compute_path_length(path: list[tuple[int, int]]) -> float:
    if len(path) <= 1:
        return 0.0
    length = 0.0
    for (r0, c0), (r1, c1) in zip(path[:-1], path[1:]):
        length += math.hypot(r1 - r0, c1 - c0)
    return length


def path_has_collision(path: list[tuple[int, int]], occupancy: np.ndarray) -> bool:
    H, W = occupancy.shape
    for r, c in path:
        if r < 0 or r >= H or c < 0 or c >= W or occupancy[r, c]:
            return True
    return False


def compute_path_smoothness(path: list[tuple[int, int]]) -> float:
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
        m1 = (v1[0] ** 2 + v1[1] ** 2) ** 0.5
        m2 = (v2[0] ** 2 + v2[1] ** 2) ** 0.5
        if m1 > 0 and m2 > 0:
            cos_a = max(-1.0, min(1.0, dot / (m1 * m2)))
            angles.append(abs(np.arccos(cos_a)))
    return float(np.mean(angles)) if angles else 0.0


def run_planners(
    pred_occupancy: np.ndarray,
    gt_occupancy: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    planner_names: list[str],
    seed: int = 7,
) -> dict[str, dict[str, Any]]:
    """Run all planners on one episode-variant, return results dict."""
    cost_map = build_cost_map(pred_occupancy)
    pred_start = snap_to_nearest_free(pred_occupancy, start, SNAP_RADIUS)
    pred_goal = snap_to_nearest_free(pred_occupancy, goal, SNAP_RADIUS)

    results: dict[str, dict[str, Any]] = {}
    for pname in planner_names:
        planner = AVAILABLE_PLANNERS[pname]
        random.seed(seed)
        np.random.seed(seed)

        record: dict[str, Any] = {
            "planner": pname,
            "path": None,
            "path_found": False,
            "success": False,
            "collision": False,
            "path_length": 0.0,
            "path_length_cells": 0,
            "smoothness": 0.0,
            "planning_time_ms": 0.0,
        }

        if pred_start is None or pred_goal is None:
            record["status"] = "NO_FREE_CELL"
            results[pname] = record
            continue

        t0 = time.perf_counter()
        try:
            path = planner.plan(pred_occupancy, pred_start, pred_goal, cost_map=cost_map)
        except Exception as e:
            path = None
            record["error"] = str(e)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        record["planning_time_ms"] = round(elapsed_ms, 2)

        if path is None or len(path) == 0:
            record["status"] = "NO_PATH"
            results[pname] = record
            continue

        record["path_found"] = True
        record["path"] = path
        record["path_length"] = round(compute_path_length(path), 2)
        record["path_length_cells"] = len(path)
        record["smoothness"] = round(compute_path_smoothness(path), 4)

        collision = path_has_collision(path, gt_occupancy)
        record["collision"] = collision
        record["success"] = not collision
        record["status"] = "COLLISION" if collision else "SUCCESS"
        results[pname] = record

    return results


# ── Visualisation ─────────────────────────────────────────────────────────

def render_navmesh_planning_figure(
    gt_occupancy: np.ndarray,
    pred_occupancy: np.ndarray | None,
    start: tuple[int, int],
    goal: tuple[int, int],
    gt_ref_path: list[tuple[int, int]] | None,
    gt_planned_path: list[tuple[int, int]] | None,
    planner_results: dict[str, dict[str, Any]],
    scene_id: str,
    episode_id: str,
    variant: str,
    output_path: str,
    planners_to_show: list[str] | None = None,
) -> None:
    """Render planning viz with GT navmesh map as clear background.

    Layout (2×3):
    ┌──────────────────┬──────────────────┬──────────────────┐
    │ GT Navmesh Map   │ Degraded Map     │ Planner 1        │
    │ + Reference Path │ (overlay on GT)  │ on GT background │
    ├──────────────────┼──────────────────┼──────────────────┤
    │ Planner 2        │ Planner 3        │ Planner 4        │
    │ on GT background │ on GT background │ on GT background │
    └──────────────────┴──────────────────┴──────────────────┘
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe

    if planners_to_show is None:
        planners_to_show = list(planner_results.keys())[:4]

    fig, axes = plt.subplots(2, 3, figsize=(18, 12), dpi=150)

    # Colour palette
    FREE_COLOR = np.array([245, 245, 240], dtype=np.uint8)      # warm white
    OCC_COLOR = np.array([40, 40, 45], dtype=np.uint8)           # near-black
    DEGRADED_FREE = np.array([200, 225, 255], dtype=np.uint8)    # light blue
    DEGRADED_OCC = np.array([255, 180, 180], dtype=np.uint8)     # light red

    def gt_bg_image(occ):
        bg = np.full((*occ.shape, 3), OCC_COLOR, dtype=np.uint8)
        bg[~occ] = FREE_COLOR
        return bg

    def overlay_degraded_on_gt(gt_occ, pred_occ):
        """Show GT map with degraded differences highlighted."""
        bg = gt_bg_image(gt_occ)
        # False positive obstacle (pred says obstacle, GT says free)
        fp_mask = pred_occ & ~gt_occ
        bg[fp_mask] = DEGRADED_OCC
        # False negative (pred says free, GT says obstacle)
        fn_mask = ~pred_occ & gt_occ
        bg[fn_mask] = DEGRADED_FREE
        return bg

    def draw_path(ax, cells, color, ls, lw, label="", alpha=1.0, glow=False):
        if not cells or len(cells) < 2:
            return
        rows = [c[0] for c in cells]
        cols = [c[1] for c in cells]
        effects = []
        if glow:
            effects = [pe.withStroke(linewidth=lw + 3, foreground="white", alpha=0.4)]
        ax.plot(cols, rows, color=color, ls=ls, lw=lw, alpha=alpha, label=label,
                path_effects=effects, solid_capstyle="round")

    def draw_start_goal(ax, s, g):
        ax.plot(s[1], s[0], "o", color="#2ecc71", markersize=12,
                markeredgecolor="white", markeredgewidth=2, zorder=10, label="Start")
        ax.plot(g[1], g[0], "*", color="#e74c3c", markersize=16,
                markeredgecolor="white", markeredgewidth=1.5, zorder=10, label="Goal")

    def style(ax):
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    def draw_badge(ax, result):
        success = result.get("success", False)
        collision = result.get("collision", False)
        path_found = result.get("path_found", False)
        if success:
            badge, bc = "SUCCESS", "#2ecc71"
        elif collision:
            badge, bc = "COLLISION", "#e74c3c"
        elif not path_found:
            badge, bc = "NO PATH", "#95a5a6"
        else:
            badge, bc = "FAIL", "#e74c3c"
        ax.text(0.02, 0.98, badge, transform=ax.transAxes, fontsize=9,
                fontweight="bold", color="white", va="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=bc, alpha=0.9))

    def draw_metrics(ax, result):
        lines = []
        if result.get("path_length") is not None:
            lines.append(f"Len: {result['path_length']:.0f}")
        if result.get("path_length_ratio") is not None:
            lines.append(f"Ratio: {result['path_length_ratio']:.2f}")
        if result.get("planning_time_ms") is not None:
            lines.append(f"Time: {result['planning_time_ms']:.0f}ms")
        if lines:
            ax.text(0.98, 0.02, "\n".join(lines), transform=ax.transAxes,
                    fontsize=7, ha="right", va="bottom", color="#2c3e50",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85))

    planner_colors = {
        "astar_cost": "#3498db",
        "theta_star": "#e74c3c",
        "potential_field": "#9b59b6",
        "rrt_star": "#e67e22",
        "prm": "#1abc9c",
    }

    # ── Panel (0,0): GT navmesh map + reference path ──
    ax_gt = axes[0, 0]
    ax_gt.imshow(gt_bg_image(gt_occupancy), interpolation="nearest")
    if gt_ref_path:
        draw_path(ax_gt, gt_ref_path, color="#ff6600", ls="-", lw=2.0,
                  label="Navmesh Ref", alpha=0.8, glow=True)
    if gt_planned_path:
        draw_path(ax_gt, gt_planned_path, color="#2ecc71", ls="--", lw=1.8,
                  label="A* on GT Grid", alpha=0.7)
    draw_start_goal(ax_gt, start, goal)
    ax_gt.set_title("GT Navmesh Occupancy Grid", fontsize=11, fontweight="bold", pad=8)
    ax_gt.legend(loc="upper right", fontsize=7, framealpha=0.8)
    style(ax_gt)

    # ── Panel (0,1): Degraded map overlay on GT ──
    ax_deg = axes[0, 1]
    if pred_occupancy is not None:
        ax_deg.imshow(overlay_degraded_on_gt(gt_occupancy, pred_occupancy), interpolation="nearest")
        ax_deg.set_title(f"Degraded Map ({variant})\nRed=FP obstacle, Blue=FN free",
                         fontsize=10, fontweight="bold", pad=8)
    else:
        ax_deg.imshow(gt_bg_image(gt_occupancy), interpolation="nearest")
        ax_deg.set_title("GT Map (clean variant)", fontsize=10, fontweight="bold", pad=8)
    draw_start_goal(ax_deg, start, goal)
    style(ax_deg)

    # ── Planner panels: always show GT map as background ──
    panel_positions = [(0, 2), (1, 0), (1, 1), (1, 2)]
    for idx, pname in enumerate(planners_to_show[:4]):
        if idx >= len(panel_positions):
            break
        r, c = panel_positions[idx]
        ax = axes[r, c]
        result = planner_results.get(pname, {})
        color = planner_colors.get(pname, "#3498db")
        nice_name = PLANNER_LABELS.get(pname, pname)

        # GT map as background — always visible
        ax.imshow(gt_bg_image(gt_occupancy), interpolation="nearest")

        # GT reference path (faint)
        if gt_ref_path:
            draw_path(ax, gt_ref_path, color="#ff6600", ls="--", lw=1.0,
                      label="Navmesh Ref", alpha=0.3)

        # Planned path
        path_cells = result.get("path")
        if path_cells:
            draw_path(ax, path_cells, color=color, ls="-", lw=2.8,
                      label=nice_name, alpha=0.95, glow=True)

        draw_start_goal(ax, start, goal)
        draw_badge(ax, result)
        draw_metrics(ax, result)

        ax.set_title(nice_name, fontsize=11, fontweight="bold", pad=8)
        ax.legend(loc="upper right", fontsize=6, framealpha=0.7)
        style(ax)

    # Hide unused panels
    used = 2 + len(planners_to_show[:4])
    for j in range(used, 6):
        axes.flatten()[j].set_visible(False)

    fig.suptitle(f"Scene: {scene_id}  |  Episode: {episode_id}  |  Variant: {variant}",
                 fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)


# ── CLI & main ────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 7b — Planning on navmesh grids.")
    p.add_argument("--dataset-root", type=Path, default=Path("data/habitat/replica_cad"))
    p.add_argument("--navmesh-dir", type=Path,
                   default=Path("data/scenes/versioned_data/replica_cad_dataset/navmeshes_default"))
    p.add_argument("--seg-model", type=str, required=True)
    p.add_argument("--seg-run-dir", type=Path, default=None)
    p.add_argument("--scene-ids", nargs="*", default=None)
    p.add_argument("--limit-scenes", type=int, default=None)
    p.add_argument("--num-episodes", type=int, default=5,
                   help="Number of start/goal pairs per scene")
    p.add_argument("--min-geodesic-m", type=float, default=3.0)
    p.add_argument("--max-geodesic-m", type=float, default=20.0)
    p.add_argument("--eval-variants", nargs="*", default=DEGRADATION_EVAL_VARIANTS)
    p.add_argument("--planners", nargs="*", default=DEFAULT_PLANNERS,
                   choices=sorted(AVAILABLE_PLANNERS.keys()))
    p.add_argument("--resolution", type=float, default=0.05)
    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/phase7b_navmesh"))
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--save-viz", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    dataset_root = REPO_ROOT / args.dataset_root
    navmesh_dir = REPO_ROOT / args.navmesh_dir
    seg_run_dir = args.seg_run_dir or (
        REPO_ROOT / "outputs" / "phase5" / f"seg_degradation_{args.seg_model}")
    seg_run_dir = Path(seg_run_dir).resolve()

    if not seg_run_dir.exists():
        print(f"ERROR: Seg run dir not found: {seg_run_dir}")
        sys.exit(1)

    run_name = args.run_name or f"plan_navmesh_{args.seg_model}"
    output_dir = REPO_ROOT / args.output_dir / run_name

    if output_dir.exists() and not args.overwrite:
        summary = output_dir / "summary.json"
        if summary.exists():
            print(f"Run '{run_name}' already exists. Use --overwrite to re-run.")
            return

    ensure_dir(output_dir)

    # Resolve scenes (test split)
    all_scene_dirs = resolve_scene_dirs(dataset_root)
    all_scene_ids = [d.name for d in all_scene_dirs]
    splits = split_scene_ids(all_scene_ids, train_ratio=args.train_ratio,
                             val_ratio=args.val_ratio, seed=args.seed)
    test_scene_ids = splits["test"]

    if args.scene_ids:
        test_scene_ids = [s for s in test_scene_ids if s in set(args.scene_ids)]
    if args.limit_scenes:
        test_scene_ids = test_scene_ids[:args.limit_scenes]

    eval_variants = []
    seen = set()
    for v in args.eval_variants:
        nv = normalize_variant_name(v)
        if nv not in seen:
            eval_variants.append(nv)
            seen.add(nv)
    if "clean" not in eval_variants:
        eval_variants.insert(0, "clean")
    elif eval_variants[0] != "clean":
        eval_variants.remove("clean")
        eval_variants.insert(0, "clean")

    planner_names = list(args.planners)

    print(f"Seg model: {args.seg_model}")
    print(f"Seg run dir: {seg_run_dir}")
    print(f"Test scenes: {len(test_scene_ids)}")
    print(f"Episodes per scene: {args.num_episodes}")
    print(f"Eval variants: {len(eval_variants)}")
    print(f"Planners: {planner_names}")
    print(f"Resolution: {args.resolution}m")
    print(f"Output: {output_dir}")
    print()

    # Save config
    config = {
        "seg_model": args.seg_model,
        "seg_run_dir": str(seg_run_dir),
        "dataset_root": str(args.dataset_root),
        "navmesh_dir": str(args.navmesh_dir),
        "eval_variants": eval_variants,
        "planners": planner_names,
        "test_scenes": test_scene_ids,
        "num_episodes": args.num_episodes,
        "resolution_m": args.resolution,
        "seed": args.seed,
        "timestamp": datetime.now().isoformat(),
    }
    write_json(output_dir / "config.json", config)
    write_json(output_dir / "splits.json", splits)

    # ── CSV setup ──
    csv_path = output_dir / "results.csv"
    csv_fields = [
        "scene_id", "episode_id", "variant", "planner",
        "geodesic_distance_m", "start_r", "start_c", "goal_r", "goal_c",
        "path_found", "success", "collision", "status",
        "path_length", "path_length_cells", "path_length_ratio",
        "smoothness", "planning_time_ms",
    ]
    csv_file = open(csv_path, "w", newline="")
    csv_writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
    csv_writer.writeheader()

    # ── Phase 1: Build GT grids and sample episodes per scene ──
    print("=" * 60)
    print("Phase 1: Loading navmesh GT grids + sampling episodes")
    print("=" * 60)

    scene_data: dict[str, dict[str, Any]] = {}

    for scene_id in test_scene_ids:
        navmesh_path = navmesh_dir / f"{scene_id}.navmesh"
        if not navmesh_path.exists():
            print(f"  SKIP {scene_id}: no navmesh file")
            continue

        print(f"  {scene_id}: loading navmesh ... ", end="", flush=True)
        gt_occ, gt_obs, meta = load_navmesh_occupancy(
            navmesh_path, resolution_m=args.resolution)
        H, W = gt_occ.shape
        free_pct = 100.0 * np.sum(~gt_occ) / (H * W)
        print(f"grid={H}x{W}  free={free_pct:.0f}%  ", end="", flush=True)

        # Sample episodes
        episodes = sample_navmesh_episodes(
            navmesh_path,
            num_episodes=args.num_episodes,
            min_geodesic_m=args.min_geodesic_m,
            max_geodesic_m=args.max_geodesic_m,
            seed=args.seed + hash(scene_id) % 10000,
        )
        print(f"episodes={len(episodes)}")

        if not episodes:
            print(f"    WARNING: no valid episodes for {scene_id}")
            continue

        # Convert episode positions to grid cells
        for ep in episodes:
            ep["start_cell"] = world_to_grid(
                ep["start_xyz"][0], ep["start_xyz"][2], meta)
            ep["goal_cell"] = world_to_grid(
                ep["goal_xyz"][0], ep["goal_xyz"][2], meta)
            ep["ref_path_cells"] = world_path_to_grid(
                ep["reference_path_xyz"], meta)

        # Compute GT A* path for each episode
        gt_planner = AVAILABLE_PLANNERS["astar_cost"]
        for ep in episodes:
            s = snap_to_nearest_free(gt_occ, ep["start_cell"], SNAP_RADIUS)
            g = snap_to_nearest_free(gt_occ, ep["goal_cell"], SNAP_RADIUS)
            if s is not None and g is not None:
                cost = build_cost_map(gt_occ)
                gt_path = gt_planner.plan(gt_occ, s, g, cost_map=cost)
                ep["gt_planned_path"] = gt_path
                ep["gt_planned_length"] = compute_path_length(gt_path) if gt_path else 0.0
                # Update start/goal to snapped positions
                ep["start_cell"] = s
                ep["goal_cell"] = g
            else:
                ep["gt_planned_path"] = None
                ep["gt_planned_length"] = 0.0

        scene_data[scene_id] = {
            "gt_occupancy": gt_occ,
            "gt_observed": gt_obs,
            "meta": meta,
            "episodes": episodes,
        }

        # Save GT data
        scene_out = ensure_dir(output_dir / "scenes" / scene_id)
        np.save(scene_out / "gt_occupancy.npy", gt_occ)
        write_json(scene_out / "meta.json", meta)
        write_json(scene_out / "episodes.json", [
            {k: v for k, v in ep.items()
             if k not in ("gt_planned_path", "ref_path_cells")}
            for ep in episodes
        ])

    valid_scene_ids = sorted(scene_data.keys())
    total_episodes = sum(len(sd["episodes"]) for sd in scene_data.values())
    print(f"\nValid scenes: {len(valid_scene_ids)}/{len(test_scene_ids)}")
    print(f"Total episodes: {total_episodes}")

    if not valid_scene_ids:
        print("ERROR: No valid scenes. Aborting.")
        sys.exit(1)

    # ── Phase 2: Run planning for each variant ──
    print("\n" + "=" * 60)
    print("Phase 2: Running planners across variants")
    print("=" * 60)

    all_summaries: dict[str, dict[str, Any]] = {}

    for vi, variant in enumerate(eval_variants):
        print(f"\n[{vi + 1}/{len(eval_variants)}] Variant: {variant}")
        t0_var = time.time()

        variant_records: list[dict[str, Any]] = []

        for scene_id in valid_scene_ids:
            sd = scene_data[scene_id]
            gt_occ = sd["gt_occupancy"]
            meta = sd["meta"]
            scene_dir = dataset_root / scene_id

            # Build degraded occupancy grid
            is_clean = (variant == "clean")
            if is_clean:
                pred_occ = gt_occ.copy()
            else:
                try:
                    pred_occ = build_degraded_occupancy(
                        scene_dir, variant, seg_run_dir, meta)
                except Exception as e:
                    print(f"    ERROR building degraded map for {scene_id}/{variant}: {e}")
                    pred_occ = gt_occ.copy()

            for ep in sd["episodes"]:
                start = ep["start_cell"]
                goal = ep["goal_cell"]
                gt_planned_length = ep["gt_planned_length"]

                planner_results = run_planners(
                    pred_occupancy=pred_occ,
                    gt_occupancy=gt_occ,
                    start=start,
                    goal=goal,
                    planner_names=planner_names,
                    seed=args.seed,
                )

                # Compute path length ratios
                for pname, res in planner_results.items():
                    if res["path_found"] and gt_planned_length > 0:
                        res["path_length_ratio"] = round(
                            res["path_length"] / gt_planned_length, 4)
                    else:
                        res["path_length_ratio"] = None

                # Write CSV rows
                for pname, res in planner_results.items():
                    csv_writer.writerow({
                        "scene_id": scene_id,
                        "episode_id": ep["episode_id"],
                        "variant": variant,
                        "planner": pname,
                        "geodesic_distance_m": round(ep["geodesic_distance_m"], 2),
                        "start_r": start[0],
                        "start_c": start[1],
                        "goal_r": goal[0],
                        "goal_c": goal[1],
                        "path_found": res["path_found"],
                        "success": res["success"],
                        "collision": res["collision"],
                        "status": res.get("status", ""),
                        "path_length": res["path_length"],
                        "path_length_cells": res["path_length_cells"],
                        "path_length_ratio": res.get("path_length_ratio", ""),
                        "smoothness": res["smoothness"],
                        "planning_time_ms": res["planning_time_ms"],
                    })

                variant_records.append({
                    "scene_id": scene_id,
                    "episode_id": ep["episode_id"],
                    "planner_results": planner_results,
                })

                # Save viz
                if args.save_viz:
                    viz_path = (output_dir / "viz" / scene_id /
                                ep["episode_id"] / f"{variant}.png")
                    try:
                        render_navmesh_planning_figure(
                            gt_occupancy=gt_occ,
                            pred_occupancy=pred_occ if not is_clean else None,
                            start=start,
                            goal=goal,
                            gt_ref_path=ep.get("ref_path_cells"),
                            gt_planned_path=ep.get("gt_planned_path"),
                            planner_results=planner_results,
                            scene_id=scene_id,
                            episode_id=ep["episode_id"],
                            variant=variant,
                            output_path=str(viz_path),
                            planners_to_show=planner_names[:4],
                        )
                    except Exception as e:
                        print(f"    Viz error {scene_id}/{ep['episode_id']}/{variant}: {e}")

        # Aggregate per-variant metrics
        per_planner_agg: dict[str, dict[str, Any]] = {}
        for pname in planner_names:
            successes, collisions, path_founds = [], [], []
            lengths, ratios, times = [], [], []

            for rec in variant_records:
                res = rec["planner_results"].get(pname, {})
                path_founds.append(res.get("path_found", False))
                successes.append(res.get("success", False))
                collisions.append(res.get("collision", False))
                if res.get("path_found"):
                    lengths.append(res.get("path_length", 0.0))
                    if res.get("path_length_ratio") is not None:
                        ratios.append(res["path_length_ratio"])
                times.append(res.get("planning_time_ms", 0.0))

            n = len(successes)
            per_planner_agg[pname] = {
                "num_episodes": n,
                "success_rate": round(sum(successes) / max(1, n), 4),
                "collision_rate": round(sum(collisions) / max(1, n), 4),
                "path_found_rate": round(sum(path_founds) / max(1, n), 4),
                "mean_path_length": round(float(np.mean(lengths)), 2) if lengths else None,
                "mean_path_length_ratio": round(float(np.mean(ratios)), 4) if ratios else None,
                "mean_planning_time_ms": round(float(np.mean(times)), 2) if times else None,
            }

        elapsed_var = time.time() - t0_var
        variant_summary = {
            "variant": variant,
            "num_episodes": len(variant_records),
            "planners": per_planner_agg,
            "wall_time_s": round(elapsed_var, 1),
        }
        all_summaries[variant] = variant_summary

        # Save per-variant summary
        ensure_dir(output_dir / "eval" / variant)
        write_json(output_dir / "eval" / variant / "summary.json", variant_summary)

        # Print summary
        for pname in planner_names:
            agg = per_planner_agg[pname]
            label = PLANNER_LABELS.get(pname, pname)
            print(f"  {label:20s}: success={agg['success_rate']:.2f}  "
                  f"collision={agg['collision_rate']:.2f}  "
                  f"ratio={agg.get('mean_path_length_ratio', 'N/A')}  "
                  f"time={agg.get('mean_planning_time_ms', 'N/A')}ms")

    csv_file.close()
    print(f"\nCSV saved: {csv_path}")

    # ── Save overall summary ──
    overall = {
        "seg_model": args.seg_model,
        "num_test_scenes": len(valid_scene_ids),
        "total_episodes": total_episodes,
        "num_variants": len(eval_variants),
        "planners": planner_names,
        "variants": all_summaries,
        "timestamp": datetime.now().isoformat(),
    }
    write_json(output_dir / "summary.json", overall)
    print(f"Done. Results saved to {output_dir}")


if __name__ == "__main__":
    main()
