#!/usr/bin/env python3
"""BEV Planning Benchmark: 3D reconstruction → BEV occupancy → path planning.

Pipeline:
  1. Load PLY from 3D mapping benchmark (clean = GT, degraded = variants)
  2. Extract BEV occupancy grid from point cloud
  3. Pick consistent start/goal per scene (in free areas of GT BEV)
  4. Run 10 planners on each (scene, method, variant) BEV
  5. Visualize trajectories on GT BEV background

Usage:
    conda run -n approx-nav python scripts/run_bev_planning_benchmark.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import open3d as o3d

from approx_nav.planning.planners import AVAILABLE_PLANNERS, PLANNER_LABELS

# ── Configuration ───────────────────────────────────────────────────────

MAPPING_BENCHMARK_ROOT = REPO_ROOT / "outputs" / "3d_mapping_benchmark"
OUTPUT_ROOT = REPO_ROOT / "outputs" / "bev_planning_benchmark"

SCENES = [
    "replica_apt_0", "replica_apt_1", "replica_apt_2", "replica_apt_3",
    "replica_apt_4", "replica_apt_5",
    "replica_v3_sc0_staging_05", "replica_v3_sc1_staging_10",
    "replica_v3_sc2_staging_15", "replica_v3_sc3_staging_20",
]

MAPPING_METHODS = [
    "tsdf_fusion", "poisson_mesh", "pointcloud", "surfel", "voxel_color",
    "elevation", "octomap", "neural_implicit", "neural_pointcloud", "gaussian_splatting",
]

DEGRADATION_VARIANTS = [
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

PLANNER_NAMES = list(AVAILABLE_PLANNERS.keys())

BEV_RESOLUTION = 0.05  # metres per cell
OBSTACLE_HEIGHT_RANGE = (0.15, 1.8)  # filter points in this Y range as obstacles
FLOOR_HEIGHT_RANGE = (-0.05, 0.15)   # floor points = observed free space
MIN_FREE_DIST = 10  # min distance (cells) from obstacles for start/goal

# ── Visual style: high-contrast discrete palette ────────────────────────
# Core / best-performing planners → vivid, warm, high saturation
# Baseline planners → cooler, lower saturation
PLANNER_COLORS = {
    "astar_cost":       "#E63E31",  # vivid red — highlight
    "theta_star":       "#FF8C00",  # dark orange — highlight
    "rrt_star":         "#D62DCA",  # magenta — highlight
    "astar_uniform":    "#4878CF",  # steel blue — baseline
    "dijkstra":         "#6CA854",  # muted green — baseline
    "bfs_wavefront":    "#8C7EB5",  # muted purple — baseline
    "potential_field":  "#B07C3E",  # brown — baseline
    "rrt":              "#C97B84",  # dusty rose — baseline
    "prm":              "#5BA4B5",  # teal — baseline
    "dstar_lite":       "#7F7F7F",  # grey — baseline
}

# Visual hierarchy: planners drawn later (higher zorder) appear on top
PLANNER_ZORDER = {
    "astar_cost":       10,   # top layer — core algorithm
    "theta_star":       9,
    "rrt_star":         8,
    "astar_uniform":    4,
    "dijkstra":         3,
    "bfs_wavefront":    3,
    "potential_field":  2,
    "rrt":              2,
    "prm":              2,
    "dstar_lite":       1,
}

# Alpha: core algorithms opaque, baselines semi-transparent
PLANNER_ALPHA = {
    "astar_cost": 0.95, "theta_star": 0.95, "rrt_star": 0.90,
    "astar_uniform": 0.70, "dijkstra": 0.70, "bfs_wavefront": 0.65,
    "potential_field": 0.65, "rrt": 0.65, "prm": 0.65, "dstar_lite": 0.60,
}

# BEV color palette (softer obstacle tone)
CLR_FREE = np.array([255, 255, 255], dtype=np.uint8)       # white
CLR_OBSTACLE = np.array([80, 94, 114], dtype=np.uint8)     # muted blue-grey (#505E72)
CLR_UNOBSERVED = np.array([220, 222, 226], dtype=np.uint8) # warm light grey


# ── BEV extraction from PLY ────────────────────────────────────────────

def ply_to_bev(
    ply_path: Path,
    resolution: float = BEV_RESOLUTION,
    obstacle_height: tuple[float, float] = OBSTACLE_HEIGHT_RANGE,
    floor_height: tuple[float, float] = FLOOR_HEIGHT_RANGE,
    bounds: dict | None = None,
    min_points_per_cell: int = 3,
    gt_floor_y: float | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Extract BEV grids from a PLY point cloud.

    Uses point-density thresholding and adaptive floor detection to handle
    noisy reconstructions from degraded inputs.

    Parameters
    ----------
    min_points_per_cell : int
        Minimum number of points in obstacle height range to mark a cell
        as occupied. Filters sparse noise from degraded reconstructions.
    gt_floor_y : float | None
        If provided, use this as the ground-truth floor Y coordinate
        for adaptive height range adjustment. When the reconstruction's
        floor is shifted (e.g., by gain degradation), the height ranges
        are re-centred around the actual floor level.

    Returns
    -------
    obstacle_grid : (H, W) bool — True = obstacle
    observed_grid : (H, W) bool — True = observed (has floor or obstacle points)
    meta : dict with x_min, z_min, resolution, H, W
    """
    pc = o3d.io.read_point_cloud(str(ply_path))
    pts = np.asarray(pc.points)
    if len(pts) == 0:
        grid = np.zeros((1, 1), dtype=bool)
        meta = {"x_min": 0.0, "z_min": 0.0, "resolution": resolution, "H": 1, "W": 1}
        return grid, grid.copy(), meta

    # ── Adaptive floor detection ──
    # Find actual floor level from Y histogram (peak near bottom)
    y_vals = pts[:, 1]
    if gt_floor_y is not None:
        floor_y = gt_floor_y
    else:
        # Use histogram to find the floor peak
        y_hist, y_edges = np.histogram(y_vals, bins=100)
        y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
        # Floor is typically the lowest significant peak
        threshold = y_hist.max() * 0.1
        significant = y_hist > threshold
        if significant.any():
            floor_y = y_centers[significant][0]
        else:
            floor_y = np.median(y_vals)

    # Adaptive height ranges relative to detected floor
    adj_floor_lo = floor_y - 0.05
    adj_floor_hi = floor_y + 0.15
    adj_obs_lo = floor_y + obstacle_height[0]
    adj_obs_hi = floor_y + obstacle_height[1]

    # Use provided bounds or compute from all points
    if bounds:
        x_min, z_min = bounds["x_min"], bounds["z_min"]
        W, H = bounds["W"], bounds["H"]
    else:
        x_min, z_min = pts[:, 0].min() - 0.1, pts[:, 2].min() - 0.1
        x_max, z_max = pts[:, 0].max() + 0.1, pts[:, 2].max() + 0.1
        W = max(1, int(np.ceil((x_max - x_min) / resolution)))
        H = max(1, int(np.ceil((z_max - z_min) / resolution)))

    meta = {"x_min": float(x_min), "z_min": float(z_min),
            "resolution": resolution, "H": H, "W": W,
            "floor_y": float(floor_y)}

    # ── Obstacle grid with density thresholding ──
    obs_mask = (y_vals >= adj_obs_lo) & (y_vals <= adj_obs_hi)
    obs_pts = pts[obs_mask]
    obstacle_count = np.zeros((H, W), dtype=np.int32)
    if len(obs_pts) > 0:
        xi = np.clip(((obs_pts[:, 0] - x_min) / resolution).astype(int), 0, W - 1)
        zi = np.clip(((obs_pts[:, 2] - z_min) / resolution).astype(int), 0, H - 1)
        np.add.at(obstacle_count, (zi, xi), 1)
    obstacle_grid = obstacle_count >= min_points_per_cell

    # Morphological opening to remove isolated noise pixels
    obstacle_grid = ndimage.binary_opening(obstacle_grid, structure=np.ones((2, 2)))

    # ── Floor/observed grid ──
    floor_mask = (y_vals >= adj_floor_lo) & (y_vals <= adj_floor_hi)
    floor_pts = pts[floor_mask]
    observed_grid = np.zeros((H, W), dtype=bool)
    if len(floor_pts) > 0:
        xi = np.clip(((floor_pts[:, 0] - x_min) / resolution).astype(int), 0, W - 1)
        zi = np.clip(((floor_pts[:, 2] - z_min) / resolution).astype(int), 0, H - 1)
        observed_grid[zi, xi] = True

    # Also mark obstacle cells as observed
    observed_grid |= obstacle_grid

    return obstacle_grid, observed_grid, meta


def pick_start_goal(
    obstacle_grid: np.ndarray,
    observed_grid: np.ndarray,
    min_dist_from_obs: int = MIN_FREE_DIST,
    min_path_cells: int = 40,
    seed: int = 42,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Pick start near top-left and goal near bottom-right, in free observed space.

    Returns (start_rc, goal_rc) as (row, col) tuples.
    """
    H, W = obstacle_grid.shape

    # Free = observed AND not obstacle
    free = observed_grid & ~obstacle_grid

    # Distance transform from obstacles (in cells)
    if obstacle_grid.any():
        dist = ndimage.distance_transform_edt(~obstacle_grid)
    else:
        dist = np.ones_like(obstacle_grid, dtype=float) * 999

    # Find candidates with relaxation
    for relax in [min_dist_from_obs, max(3, min_dist_from_obs // 2), 2, 1]:
        candidates = free & (dist >= relax)
        if candidates.sum() >= 20:
            break
    if candidates.sum() < 2:
        candidates = free
    if candidates.sum() < 2:
        candidates = ~obstacle_grid

    rows, cols = np.where(candidates)

    # Score each candidate by proximity to top-left corner (low row + low col)
    top_left_score = rows + cols  # smaller = closer to top-left
    # Score each candidate by proximity to bottom-right corner (high row + high col)
    bot_right_score = (H - 1 - rows) + (W - 1 - cols)  # smaller = closer to bottom-right

    # Pick start: closest to top-left among candidates
    # Pick goal: closest to bottom-right among candidates
    # But also ensure they are far from obstacles (prefer higher dist values)
    # Weighted score: corner_proximity - dist_bonus
    start_scores = top_left_score.astype(float) - dist[rows, cols] * 0.5
    goal_scores = bot_right_score.astype(float) - dist[rows, cols] * 0.5

    start_idx = np.argmin(start_scores)
    goal_idx = np.argmin(goal_scores)

    # If they ended up at the same point, pick second-best for goal
    if start_idx == goal_idx:
        goal_scores[goal_idx] = np.inf
        goal_idx = np.argmin(goal_scores)

    start = (int(rows[start_idx]), int(cols[start_idx]))
    goal = (int(rows[goal_idx]), int(cols[goal_idx]))

    return start, goal


# ── Visualization ───────────────────────────────────────────────────────

def render_gt_bev_image(
    obstacle_grid: np.ndarray,
    observed_grid: np.ndarray,
) -> np.ndarray:
    """Render GT BEV as an RGB image with soft, professional tones.

    Uses the same dilated observed region as the planner so that
    the visual background matches the navigable area exactly.
    """
    H, W = obstacle_grid.shape

    # Dilate observed region to match planner's effective occupancy
    dilated_observed = ndimage.binary_dilation(
        observed_grid, iterations=5, structure=np.ones((3, 3)))

    img = np.full((H, W, 3), 0, dtype=np.uint8)
    img[:] = CLR_UNOBSERVED  # unobserved = warm light grey

    # Dilated observed free = white
    free = dilated_observed & ~obstacle_grid
    img[free] = CLR_FREE

    # Obstacle = blue-grey
    img[obstacle_grid] = CLR_OBSTACLE

    return img


def render_bev_overlay(
    gt_obstacle: np.ndarray,
    gt_observed: np.ndarray,
    pred_obstacle: np.ndarray,
    pred_observed: np.ndarray,
) -> np.ndarray:
    """Render GT BEV with predicted (degraded) BEV overlaid in color.

    Color scheme:
      - White:        GT free & Pred free (agreement)
      - Dark grey:    GT obstacle & Pred obstacle (agreement)
      - Light grey:   Unobserved in both
      - Blue:         GT obstacle, Pred free (false negative — missed obstacle)
      - Red:          GT free, Pred obstacle (false positive — hallucinated obstacle)
      - Light blue:   GT observed, Pred unobserved (missing coverage)
      - Light yellow: GT unobserved, Pred observed (extra coverage)
    """
    H, W = gt_obstacle.shape
    img = np.full((H, W, 3), 0, dtype=np.uint8)
    img[:] = CLR_UNOBSERVED  # default: unobserved

    gt_free = gt_observed & ~gt_obstacle
    pred_free = pred_observed & ~pred_obstacle

    # Agreement: both free → white
    both_free = gt_free & pred_free
    img[both_free] = CLR_FREE

    # Agreement: both obstacle → blue-grey
    both_obs = gt_obstacle & pred_obstacle
    img[both_obs] = CLR_OBSTACLE  # #505E72

    # False negative: GT obstacle but pred free → royal blue
    fn = gt_obstacle & pred_free
    img[fn] = [70, 110, 220]

    # False positive: GT free but pred obstacle → coral red
    fp = gt_free & pred_obstacle
    img[fp] = [210, 65, 65]

    # Missing coverage: GT observed but pred unobserved → light steel blue
    miss = gt_observed & ~pred_observed
    img[miss] = [175, 210, 235]

    # Extra coverage: GT unobserved but pred observed
    extra_free = ~gt_observed & pred_free
    img[extra_free] = [250, 248, 210]  # cream
    extra_obs = ~gt_observed & pred_obstacle
    img[extra_obs] = [170, 130, 80]    # warm brown

    return img


def _draw_start_goal(ax, start, goal, upscale, label_fontsize=11):
    """Draw start/goal markers and labels with professional styling."""
    sr, sc = start[0] * upscale + upscale // 2, start[1] * upscale + upscale // 2
    gr, gc = goal[0] * upscale + upscale // 2, goal[1] * upscale + upscale // 2

    # Start: large green circle
    ax.plot(sc, sr, "o", color="#27AE60", markersize=12, markeredgecolor="white",
            markeredgewidth=2.5, zorder=50)
    ax.text(sc + 12, sr - 12, "Start", color="#1E8449", fontsize=label_fontsize,
            fontweight="bold", zorder=51,
            path_effects=[pe.withStroke(linewidth=3, foreground="white")])

    # Goal: large red star
    ax.plot(gc, gr, "*", color="#E74C3C", markersize=16, markeredgecolor="white",
            markeredgewidth=2, zorder=50)
    ax.text(gc + 12, gr - 12, "Goal", color="#C0392B", fontsize=label_fontsize,
            fontweight="bold", zorder=51,
            path_effects=[pe.withStroke(linewidth=3, foreground="white")])


def render_planning_result(
    gt_bev_img: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    gt_path: list[tuple[int, int]] | None,
    variant_paths: dict[str, list[tuple[int, int]] | None],
    title: str,
    output_path: Path,
    upscale: int = 3,
) -> None:
    """Render GT BEV with all planner trajectories — publication quality."""
    H, W, _ = gt_bev_img.shape
    img = np.repeat(np.repeat(gt_bev_img, upscale, axis=0), upscale, axis=1)

    fig, ax = plt.subplots(1, 1, figsize=(10, 10 * H / max(W, 1)))
    ax.imshow(img, origin="upper", zorder=0)

    # Draw GT reference path first (bottom layer, thick dashed)
    if gt_path and len(gt_path) >= 2:
        rows = [c[0] * upscale + upscale // 2 for c in gt_path]
        cols = [c[1] * upscale + upscale // 2 for c in gt_path]
        ax.plot(cols, rows, color="#2C3E50", ls="--", lw=2.8, alpha=0.6,
                label="GT (clean A*)", zorder=2,
                path_effects=[pe.withStroke(linewidth=4.5, foreground="white", alpha=0.25)])

    # Draw planner trajectories sorted by zorder (baselines first, core on top)
    sorted_planners = sorted(variant_paths.keys(),
                             key=lambda p: PLANNER_ZORDER.get(p, 1))
    for pname in sorted_planners:
        path = variant_paths[pname]
        if path is None or len(path) < 2:
            continue
        rows = [c[0] * upscale + upscale // 2 for c in path]
        cols = [c[1] * upscale + upscale // 2 for c in path]
        color = PLANNER_COLORS.get(pname, "#888888")
        alpha = PLANNER_ALPHA.get(pname, 0.7)
        zo = PLANNER_ZORDER.get(pname, 1)
        lw = 2.5 if zo >= 8 else 2.0  # thicker for core algorithms
        label = PLANNER_LABELS.get(pname, pname)
        ax.plot(cols, rows, color=color, lw=lw, alpha=alpha, label=label,
                zorder=zo, solid_capstyle="round",
                path_effects=[pe.withStroke(linewidth=lw + 1.5, foreground="white", alpha=0.2)])

    # Start & goal markers
    _draw_start_goal(ax, start, goal, upscale, label_fontsize=11)

    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)

    # Legend: outside the plot, clean style
    leg = ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9,
                    frameon=False, borderaxespad=0, handlelength=2.5)
    for text in leg.get_texts():
        text.set_fontsize(9)

    ax.axis("off")
    fig.tight_layout()
    fig.savefig(str(output_path), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_variant_comparison(
    gt_bev_img: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    variant_results: dict[str, dict[str, list[tuple[int, int]] | None]],
    planner_name: str,
    scene: str,
    method: str,
    output_path: Path,
    upscale: int = 3,
) -> None:
    """Grid of variants for one planner: shows how degradation affects the path."""
    variants_to_show = [v for v in DEGRADATION_VARIANTS if v in variant_results]
    n = len(variants_to_show)
    if n == 0:
        return

    ncols = min(7, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.2, nrows * 3.5))
    if nrows == 1 and ncols == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = axes[np.newaxis, :]
    elif ncols == 1:
        axes = axes[:, np.newaxis]

    H, W, _ = gt_bev_img.shape
    img = np.repeat(np.repeat(gt_bev_img, upscale, axis=0), upscale, axis=1)

    planner_color = PLANNER_COLORS.get(planner_name, "#E63E31")

    for idx, variant in enumerate(variants_to_show):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        ax.imshow(img, origin="upper", zorder=0)

        path = variant_results[variant].get(planner_name)
        if path and len(path) >= 2:
            rows = [p[0] * upscale + upscale // 2 for p in path]
            cols = [p[1] * upscale + upscale // 2 for p in path]
            color = "#27AE60" if variant == "clean" else planner_color
            ax.plot(cols, rows, color=color, lw=2.2, alpha=0.9, zorder=5,
                    path_effects=[pe.withStroke(linewidth=3.5, foreground="white", alpha=0.25)])
            status_color = "#27AE60"
            status_text = "OK"
        else:
            status_color = "#E74C3C"
            status_text = "NO PATH"

        _draw_start_goal(ax, start, goal, upscale, label_fontsize=7)

        # Status badge
        ax.text(0.97, 0.97, status_text, transform=ax.transAxes, fontsize=7,
                fontweight="bold", color="white", ha="right", va="top", zorder=20,
                bbox=dict(boxstyle="round,pad=0.2", facecolor=status_color, alpha=0.85, edgecolor="none"))

        ax.set_title(variant, fontsize=8, fontweight="bold")
        ax.axis("off")

    for idx in range(n, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r, c].set_visible(False)

    plabel = PLANNER_LABELS.get(planner_name, planner_name)
    fig.suptitle(f"{scene} / {method} — {plabel}: degradation variants",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(str(output_path), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_all_planners_single(
    gt_bev_img: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    planner_paths: dict[str, list[tuple[int, int]] | None],
    title: str,
    output_path: Path,
    gt_path: list[tuple[int, int]] | None = None,
    upscale: int = 3,
) -> None:
    """2x5 grid showing all 10 planners on one variant — publication quality."""
    import matplotlib.lines as mlines

    planners = list(AVAILABLE_PLANNERS.keys())
    nrows, ncols = 2, 5
    # Extra bottom margin for shared legend
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.5, nrows * 4.0 + 0.6))

    H, W, _ = gt_bev_img.shape
    img = np.repeat(np.repeat(gt_bev_img, upscale, axis=0), upscale, axis=1)

    # Pre-compute GT path pixels
    gt_rows_px, gt_cols_px = None, None
    if gt_path and len(gt_path) >= 2:
        gt_rows_px = [p[0] * upscale + upscale // 2 for p in gt_path]
        gt_cols_px = [p[1] * upscale + upscale // 2 for p in gt_path]

    for idx, pname in enumerate(planners):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        ax.imshow(img, origin="upper", zorder=0)

        # GT reference path — thick dark-grey dashed line (bottom layer)
        if gt_rows_px is not None:
            ax.plot(gt_cols_px, gt_rows_px, color="#2C3E50", ls="--", lw=2.0,
                    alpha=0.55, zorder=2,
                    path_effects=[pe.withStroke(linewidth=3.5, foreground="white", alpha=0.15)])

        # Planner path — coloured solid line (on top of GT)
        path = planner_paths.get(pname)
        color = PLANNER_COLORS.get(pname, "#888888")

        if path and len(path) >= 2:
            rows = [p[0] * upscale + upscale // 2 for p in path]
            cols = [p[1] * upscale + upscale // 2 for p in path]
            ax.plot(cols, rows, color=color, lw=2.5, alpha=0.92, zorder=3,
                    path_effects=[pe.withStroke(linewidth=4, foreground="white", alpha=0.2)])
            status = "OK"
            badge_color = "#27AE60"
        else:
            status = "NO PATH"
            badge_color = "#E74C3C"

        _draw_start_goal(ax, start, goal, upscale, label_fontsize=7)

        # Status badge — enlarged with white stroke
        ax.text(0.97, 0.97, status, transform=ax.transAxes, fontsize=9,
                fontweight="bold", color="white", ha="right", va="top", zorder=20,
                path_effects=[pe.withStroke(linewidth=3, foreground="white")],
                bbox=dict(boxstyle="round,pad=0.25", facecolor=badge_color,
                          alpha=0.88, edgecolor="none"))

        plabel = PLANNER_LABELS.get(pname, pname)
        ax.set_title(plabel, fontsize=9, fontweight="bold", color=color)
        ax.axis("off")

    # ── Simplified title ────────────────────────────────────────────
    # Extract scene name for a clean title
    scene_label = title.split("/")[0].strip() if "/" in title else title
    scene_label = scene_label.replace("replica_", "Replica ").replace("_", " ").title()
    fig.suptitle(f"Path Planning Comparison for Robot Navigation ({scene_label})",
                 fontsize=13, fontweight="bold", y=0.99)

    # ── Bottom legend: all 10 planners + GT baseline ────────────────
    legend_handles = []
    # GT reference
    legend_handles.append(mlines.Line2D([], [], color="#2C3E50", ls="--", lw=2.0,
                                         alpha=0.6, label="GT Reference"))
    # Each planner
    for pname in planners:
        color = PLANNER_COLORS.get(pname, "#888888")
        plabel = PLANNER_LABELS.get(pname, pname)
        legend_handles.append(mlines.Line2D([], [], color=color, lw=2.5, label=plabel))

    fig.legend(handles=legend_handles, loc="lower center", ncol=6, fontsize=8.5,
               frameon=False, borderaxespad=0.3, handlelength=2.5,
               columnspacing=1.5)

    fig.tight_layout(rect=[0, 0.06, 1, 0.96])
    fig.savefig(str(output_path), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ── Path bundle color palette: one hue per algorithm ───────────────────
# 8 selected planners for 2×4 layout (drop potential_field & dstar_lite)
BUNDLE_PLANNERS = [
    "astar_uniform", "astar_cost", "dijkstra", "bfs_wavefront",
    "theta_star", "rrt", "rrt_star", "prm",
]

BUNDLE_COLORS = {
    "astar_uniform":  "#1565C0",  # blue
    "astar_cost":     "#C62828",  # red
    "dijkstra":       "#2E7D32",  # green
    "bfs_wavefront":  "#6A1B9A",  # purple
    "theta_star":     "#E65100",  # deep orange
    "rrt":            "#00838F",  # teal
    "rrt_star":       "#AD1457",  # pink
    "prm":            "#4527A0",  # indigo
}


def render_path_bundle(
    gt_bev_img: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    gt_path: list[tuple[int, int]] | None,
    variant_results: dict[str, dict[str, list[tuple[int, int]] | None]],
    variant_metrics: dict[str, dict[str, dict[str, Any]]] | None,
    scene: str,
    method: str,
    output_path: Path,
    upscale: int = 3,
) -> None:
    """Render 2×4 path-bundle plot with success/failure layer separation.

    Layer stack (bottom → top):
      [0] BEV map background
     [10] Success path bundle (ultra-thin, transparent, single colour)
     [11] GT reference (thick dark-grey dashed)
     [12] Failure markers (red stars at start position)

    Parameters
    ----------
    variant_results : {variant_name: {planner_name: path_or_None}}
    variant_metrics : {variant_name: {planner_name: {"success": bool, "length": float, ...}}}
    """
    import matplotlib.lines as mlines

    import matplotlib.lines as mlines
    from matplotlib.patches import FancyBboxPatch

    planners = [p for p in BUNDLE_PLANNERS if p in AVAILABLE_PLANNERS]
    nrows, ncols = 2, 4

    H, W, _ = gt_bev_img.shape
    img = np.repeat(np.repeat(gt_bev_img, upscale, axis=0), upscale, axis=1)
    img_h, img_w = img.shape[:2]

    # ── Adaptive figsize: match map aspect ratio exactly ──
    # The key insight: matplotlib adds white space to maintain aspect ratio
    # if figsize doesn't match. We compute the exact proportional figsize
    # so that hspace=0 truly produces zero vertical gap.
    #
    # Grid content area: 4 cells wide × 2 cells tall
    # Each cell shows img_h × img_w pixels with aspect="auto"
    # → content aspect = (2 * img_h) / (4 * img_w)
    #
    # Reserve extra inches for title (top) and legend (bottom).
    title_inches = 0.65
    legend_inches = 0.85
    hspace_frac = 0.04  # minimal vertical breathing room between rows
    w_base = 16.0
    content_aspect = (nrows * img_h) / (ncols * img_w)
    content_h = w_base * content_aspect
    # hspace is relative to subplot height; add the extra space it introduces
    gap_inches = content_h / nrows * hspace_frac * (nrows - 1)
    fig_w = w_base
    fig_h = content_h + gap_inches + title_inches + legend_inches

    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h))

    # Pre-compute GT path pixels
    gt_rows_px, gt_cols_px = None, None
    if gt_path and len(gt_path) >= 2:
        gt_rows_px = [p[0] * upscale + upscale // 2 for p in gt_path]
        gt_cols_px = [p[1] * upscale + upscale // 2 for p in gt_path]

    # Start/goal pixel coords
    s_px = (start[1] * upscale + upscale // 2, start[0] * upscale + upscale // 2)

    # Start position in axes-relative coords (for placing metrics panel)
    start_ax_x = start[1] / max(W, 1)
    start_ax_y = start[0] / max(H, 1)

    variants = list(variant_results.keys())
    n_variants = len(variants)

    for idx, pname in enumerate(planners):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]

        # ═══ Layer 0: BEV background ═══
        ax.imshow(img, origin="upper", zorder=0, aspect="auto")

        bundle_color = BUNDLE_COLORS.get(pname, "#333333")

        # ── Classify paths: all drawn, but track collision vs safe ──
        all_paths: list[list[tuple[int, int]]] = []
        collision_paths: list[list[tuple[int, int]]] = []
        no_path_variants: list[str] = []
        n_collision = 0

        for variant in variants:
            path = variant_results[variant].get(pname)
            vm = (variant_metrics or {}).get(variant, {}).get(pname, {})
            if path is not None and len(path) >= 2:
                all_paths.append(path)
                if vm.get("collision", False):
                    collision_paths.append(path)
                    n_collision += 1
            else:
                no_path_variants.append(variant)

        # ═══ Layer 10: All paths as thin bundle (collision paths in red) ═══
        for path in all_paths:
            rows = [p[0] * upscale + upscale // 2 for p in path]
            cols = [p[1] * upscale + upscale // 2 for p in path]
            is_collision = path in collision_paths
            color = "#D32F2F" if is_collision else bundle_color
            ax.plot(cols, rows, color=color, lw=0.8, alpha=0.12,
                    zorder=10, solid_capstyle="round")

        # Clean path slightly more visible within bundle
        clean_path = variant_results.get("clean", {}).get(pname)
        if clean_path and len(clean_path) >= 2:
            rows = [p[0] * upscale + upscale // 2 for p in clean_path]
            cols = [p[1] * upscale + upscale // 2 for p in clean_path]
            ax.plot(cols, rows, color=bundle_color, lw=1.5, alpha=0.45,
                    zorder=10, solid_capstyle="round")

        # ═══ Layer 11: GT reference — thick dark-grey dashed ═══
        if gt_rows_px is not None:
            ax.plot(gt_cols_px, gt_rows_px, color="#2C3E50", ls="--", lw=2.0,
                    alpha=0.75, zorder=11)

        # ═══ Layer 12: No-path markers — red stars at start ═══
        n_no_path = len(no_path_variants)
        if n_no_path > 0:
            rng = np.random.default_rng(hash(pname) & 0xFFFFFFFF)
            jitter_r = rng.uniform(-8, 8, size=n_no_path)
            jitter_c = rng.uniform(-8, 8, size=n_no_path)
            fail_x = [s_px[0] + jitter_c[i] for i in range(n_no_path)]
            fail_y = [s_px[1] + jitter_r[i] for i in range(n_no_path)]
            ax.scatter(fail_x, fail_y, marker="*", s=120, c="#D32F2F",
                       edgecolors="white", linewidths=0.5, zorder=12, alpha=0.85)

        # ── Start / goal markers ──
        _draw_start_goal(ax, start, goal, upscale, label_fontsize=7)

        # ── Subplot title ──
        plabel = PLANNER_LABELS.get(pname, pname)
        ax.set_title(plabel, fontsize=10, fontweight="bold",
                     color=bundle_color, pad=4)

        # Hide ticks, add thin black border
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("black")
            spine.set_linewidth(0.8)

    # ── Layout: zero vertical gap, slight horizontal breathing room ──
    top_frac = 1.0 - title_inches / fig_h      # e.g. ~0.93
    bot_frac = legend_inches / fig_h            # e.g. ~0.07
    fig.subplots_adjust(wspace=0.03, hspace=hspace_frac,
                        left=0.005, right=0.995,
                        top=top_frac, bottom=bot_frac)

    # ── Suptitle (placed in the reserved top band) ──
    scene_label = scene.replace("replica_", "Replica ").replace("_", " ").title()
    fig.suptitle(
        f"Path Bundle under {n_variants} Degradation Variants — {scene_label} / {method}",
        fontsize=13, fontweight="bold",
        y=top_frac + title_inches / (2 * fig_h),  # vertically centre in top band
    )

    # ── Bottom legend (placed in the reserved bottom band) ──
    legend_handles = [
        mlines.Line2D([], [], color="#2C3E50", ls="--", lw=2.0, label="GT Reference"),
        mlines.Line2D([], [], color="#D32F2F", marker="*", markersize=10,
                      linestyle="None", label="Planning Failure"),
    ]
    for pname in planners:
        color = BUNDLE_COLORS.get(pname, "#888")
        plabel = PLANNER_LABELS.get(pname, pname)
        legend_handles.append(
            mlines.Line2D([], [], color=color, lw=2.5, alpha=0.7, label=plabel))

    fig.legend(handles=legend_handles, loc="lower center", ncol=5,
               fontsize=8.5, frameon=False, handlelength=2.5,
               columnspacing=1.5,
               bbox_to_anchor=(0.5, bot_frac * 0.3))  # centre in bottom band

    # Save without bbox_inches="tight" to preserve exact layout
    fig.savefig(str(output_path), dpi=200, facecolor="white")
    plt.close(fig)


# ── Planning logic ──────────────────────────────────────────────────────

def run_planners_on_bev(
    obstacle_grid: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    planner_names: list[str] | None = None,
    observed_grid: np.ndarray | None = None,
    gt_obstacle_grid: np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    """Run all planners on a BEV occupancy grid.

    Unobserved cells (not in observed_grid) are treated as obstacles,
    so planners can only route through observed free space.

    Parameters
    ----------
    gt_obstacle_grid : optional
        Ground-truth obstacle grid for collision checking.  When provided,
        a path is marked as collision/failure if it passes through any GT
        obstacle cell, even if that cell is free in the variant's own grid.

    Returns {planner_name: {"path": [...], "length": float, "time_ms": float, "success": bool}}
    """
    if planner_names is None:
        planner_names = PLANNER_NAMES

    # Merge: obstacle OR far-from-observed → blocked
    # Allow cells within a few pixels of observed area (dilate observed region)
    # so that small gaps in coverage don't block planning
    if observed_grid is not None:
        dilated_observed = ndimage.binary_dilation(
            observed_grid, iterations=5, structure=np.ones((3, 3)))
        effective_occupancy = obstacle_grid | ~dilated_observed
    else:
        effective_occupancy = obstacle_grid

    # Use GT obstacles for collision checking if provided, else fall back to variant
    collision_grid = gt_obstacle_grid if gt_obstacle_grid is not None else obstacle_grid

    # Snap start/goal to nearest free cell if blocked in this variant's grid
    snap_radius = 15
    actual_start, actual_goal = start, goal
    for label, pt in [("start", start), ("goal", goal)]:
        if effective_occupancy[pt[0], pt[1]]:
            # BFS to find nearest free cell
            best, best_dist = None, float("inf")
            H, W = effective_occupancy.shape
            for dr in range(-snap_radius, snap_radius + 1):
                for dc in range(-snap_radius, snap_radius + 1):
                    nr, nc = pt[0] + dr, pt[1] + dc
                    if 0 <= nr < H and 0 <= nc < W and not effective_occupancy[nr, nc]:
                        d = dr * dr + dc * dc
                        if d < best_dist:
                            best, best_dist = (nr, nc), d
            if best is not None:
                if label == "start":
                    actual_start = best
                else:
                    actual_goal = best

    results = {}
    for pname in planner_names:
        planner = AVAILABLE_PLANNERS[pname]
        t0 = time.time()
        try:
            path = planner.plan(effective_occupancy, actual_start, actual_goal)
        except Exception as e:
            print(f"        {pname}: FAILED — {e}")
            path = None
        elapsed_ms = (time.time() - t0) * 1000

        if path and len(path) >= 2:
            # Compute path length in cells
            length = sum(
                np.hypot(path[i+1][0] - path[i][0], path[i+1][1] - path[i][1])
                for i in range(len(path) - 1)
            )
            # Check for collisions against GT obstacles
            collision = any(collision_grid[r, c] for r, c in path
                           if 0 <= r < collision_grid.shape[0] and 0 <= c < collision_grid.shape[1])
            success = not collision
        else:
            length = 0.0
            collision = False
            success = False

        results[pname] = {
            "path": path,
            "length": float(length),
            "time_ms": float(elapsed_ms),
            "success": success,
            "collision": collision,
            "path_found": path is not None,
        }

    return results


# ── Aggregated statistics ──────────────────────────────────────────────


def _agg_group(records: list[dict]) -> dict[str, Any]:
    """Compute aggregate metrics for a group of experiment records."""
    n = len(records)
    if n == 0:
        return {}
    n_path_found = sum(1 for r in records if r.get("path_found"))
    n_collision = sum(1 for r in records if r.get("collision"))
    n_success = sum(1 for r in records if r.get("success"))
    n_no_path = n - n_path_found

    lengths = [r["path_length"] for r in records if r.get("path_found") and r["path_length"] > 0]
    ratios = [r["path_length_ratio"] for r in records if r.get("path_found") and r["path_length_ratio"] > 0]
    times = [r["time_ms"] for r in records]

    return {
        "n_experiments": n,
        "path_found_rate": n_path_found / n,
        "collision_rate": n_collision / max(n_path_found, 1),
        "success_rate": n_success / n,
        "no_path_rate": n_no_path / n,
        "n_collision": n_collision,
        "n_path_found": n_path_found,
        "n_success": n_success,
        "avg_path_length": float(np.mean(lengths)) if lengths else 0.0,
        "std_path_length": float(np.std(lengths)) if lengths else 0.0,
        "avg_path_length_ratio": float(np.mean(ratios)) if ratios else 0.0,
        "std_path_length_ratio": float(np.std(ratios)) if ratios else 0.0,
        "avg_time_ms": float(np.mean(times)) if times else 0.0,
    }


def _write_aggregated_stats(all_results: list[dict], output_root: Path) -> None:
    """Write multiple aggregated CSV files with different groupings."""
    from collections import defaultdict

    # Helper: group records by key tuple
    def group_by(records, key_fn):
        groups = defaultdict(list)
        for r in records:
            groups[key_fn(r)].append(r)
        return groups

    agg_header = ("n_experiments,path_found_rate,collision_rate,success_rate,no_path_rate,"
                  "n_collision,n_path_found,n_success,"
                  "avg_path_length,std_path_length,"
                  "avg_path_length_ratio,std_path_length_ratio,avg_time_ms")

    def write_agg_csv(path, key_names, groups):
        with path.open("w") as f:
            f.write(",".join(key_names) + "," + agg_header + "\n")
            for key in sorted(groups.keys()):
                agg = _agg_group(groups[key])
                if not agg:
                    continue
                key_str = ",".join(str(k) for k in (key if isinstance(key, tuple) else (key,)))
                f.write(f"{key_str},"
                        f"{agg['n_experiments']},"
                        f"{agg['path_found_rate']:.4f},{agg['collision_rate']:.4f},"
                        f"{agg['success_rate']:.4f},{agg['no_path_rate']:.4f},"
                        f"{agg['n_collision']},{agg['n_path_found']},{agg['n_success']},"
                        f"{agg['avg_path_length']:.2f},{agg['std_path_length']:.2f},"
                        f"{agg['avg_path_length_ratio']:.4f},{agg['std_path_length_ratio']:.4f},"
                        f"{agg['avg_time_ms']:.2f}\n")

    # 1. Per variant × method × planner (finest grain aggregate across scenes)
    groups = group_by(all_results, lambda r: (r["variant"], r["method"], r["planner"]))
    write_agg_csv(output_root / "stats_variant_method_planner.csv",
                  ["variant", "method", "planner"], groups)

    # 2. Per variant × method (aggregate across scenes + planners)
    groups = group_by(all_results, lambda r: (r["variant"], r["method"]))
    write_agg_csv(output_root / "stats_variant_method.csv",
                  ["variant", "method"], groups)

    # 3. Per variant (aggregate across everything — headline collision rate per degradation)
    groups = group_by(all_results, lambda r: r["variant"])
    write_agg_csv(output_root / "stats_by_variant.csv", ["variant"], groups)

    # 4. Per planner (aggregate across everything — which planner is most collision-prone)
    groups = group_by(all_results, lambda r: r["planner"])
    write_agg_csv(output_root / "stats_by_planner.csv", ["planner"], groups)

    # 5. Per method (aggregate across everything — which BEV method is safest)
    groups = group_by(all_results, lambda r: r["method"])
    write_agg_csv(output_root / "stats_by_method.csv", ["method"], groups)

    # 6. Per scene (aggregate across everything — which scene is hardest)
    groups = group_by(all_results, lambda r: r["scene"])
    write_agg_csv(output_root / "stats_by_scene.csv", ["scene"], groups)

    # 7. Per scene × variant (collision rate heatmap data)
    groups = group_by(all_results, lambda r: (r["scene"], r["variant"]))
    write_agg_csv(output_root / "stats_scene_variant.csv",
                  ["scene", "variant"], groups)

    # 8. Per scene × planner
    groups = group_by(all_results, lambda r: (r["scene"], r["planner"]))
    write_agg_csv(output_root / "stats_scene_planner.csv",
                  ["scene", "planner"], groups)

    print(f"  Wrote 8 aggregated stats CSVs to {output_root}/stats_*.csv")


# ── Main ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="BEV Planning Benchmark")
    parser.add_argument("--mapping-root", type=Path, default=MAPPING_BENCHMARK_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--scenes", nargs="*", default=SCENES)
    parser.add_argument("--methods", nargs="*", default=MAPPING_METHODS)
    parser.add_argument("--variants", nargs="*", default=DEGRADATION_VARIANTS)
    parser.add_argument("--planners", nargs="*", default=PLANNER_NAMES)
    parser.add_argument("--resolution", type=float, default=BEV_RESOLUTION)
    parser.add_argument("--no-viz", action="store_true", help="Skip all visualizations, only save data")
    parser.add_argument("--append", action="store_true", help="Merge with existing results instead of overwriting")
    args = parser.parse_args()

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    all_results: list[dict] = []

    for scene in args.scenes:
        print(f"\n{'='*60}")
        print(f"Scene: {scene}")
        print(f"{'='*60}")

        # ── Step 1: Build GT BEV from clean TSDF ────────────────────
        # Use the first available mapping method's clean reconstruction
        gt_ply = None
        for m in ["tsdf_fusion", "pointcloud", "poisson_mesh"] + args.methods:
            candidate = args.mapping_root / scene / m / "clean" / "reconstruction.ply"
            if candidate.exists():
                gt_ply = candidate
                break

        if gt_ply is None:
            print(f"  No clean reconstruction found for {scene}, skipping")
            continue

        print(f"  GT PLY: {gt_ply}")
        gt_obstacle, gt_observed, gt_meta = ply_to_bev(
            gt_ply, resolution=args.resolution,
        )
        print(f"  GT BEV: {gt_meta['H']}×{gt_meta['W']}, "
              f"obstacle={gt_obstacle.sum()}, observed={gt_observed.sum()}")

        # ── Step 2: Pick start/goal in free space ───────────────────
        start, goal = pick_start_goal(
            gt_obstacle, gt_observed,
            seed=hash(scene) & 0xFFFFFFFF,
        )
        print(f"  Start: {start}, Goal: {goal}")

        # Render GT BEV image (used as background for all plots)
        scene_out = output_root / scene
        scene_out.mkdir(parents=True, exist_ok=True)

        if not args.no_viz:
            gt_bev_img = render_gt_bev_image(gt_obstacle, gt_observed)
            plt.imsave(str(scene_out / "gt_bev.png"), gt_bev_img)

            # Save color legend for BEV overlay
            legend_path = scene_out / "bev_legend.png"
            if not legend_path.exists():
                fig_l, ax_l = plt.subplots(figsize=(4, 3))
                legend_items = [
                    ([255, 255, 255], "Free (agree)"),
                    ([50, 50, 50], "Obstacle (agree)"),
                    ([210, 210, 210], "Unobserved"),
                    ([220, 60, 60], "False positive (hallucinated obstacle)"),
                    ([65, 105, 225], "False negative (missed obstacle)"),
                    ([173, 216, 230], "Missing coverage"),
                    ([255, 255, 200], "Extra coverage"),
                ]
                for i, (color, label) in enumerate(legend_items):
                    c = np.array(color) / 255.0
                    ax_l.barh(len(legend_items) - i, 1, color=c, edgecolor="black", linewidth=0.5)
                    ax_l.text(1.15, len(legend_items) - i, label, va="center", fontsize=9)
                ax_l.set_xlim(0, 4)
                ax_l.set_ylim(0.3, len(legend_items) + 0.7)
                ax_l.axis("off")
                ax_l.set_title("BEV Overlay Legend", fontsize=10, fontweight="bold")
                fig_l.tight_layout()
                fig_l.savefig(str(legend_path), dpi=150, bbox_inches="tight", facecolor="white")
                plt.close(fig_l)
        else:
            gt_bev_img = None

        # Run GT planner for reference path (A* on clean BEV)
        gt_planner_results = run_planners_on_bev(gt_obstacle, start, goal, ["astar_uniform"], observed_grid=gt_observed)
        gt_path = gt_planner_results.get("astar_uniform", {}).get("path")
        if gt_path:
            print(f"  GT reference path: {len(gt_path)} waypoints")
        else:
            print(f"  WARNING: No GT reference path found!")

        # ── Step 3: Run planners on each method × variant ───────────
        for method in args.methods:
            print(f"\n  Method: {method}")

            # Collect all variant results for this method
            method_variant_results: dict[str, dict[str, Any]] = {}
            method_variant_metrics: dict[str, dict[str, dict[str, Any]]] = {}

            for variant in args.variants:
                ply_path = args.mapping_root / scene / method / variant / "reconstruction.ply"
                if not ply_path.exists():
                    continue

                # Extract BEV with same bounds and floor level as GT
                obstacle, observed, meta = ply_to_bev(
                    ply_path, resolution=args.resolution, bounds=gt_meta,
                    gt_floor_y=gt_meta.get("floor_y"),
                )

                # Run all planners (collision checked against GT obstacles)
                planner_results = run_planners_on_bev(obstacle, start, goal, args.planners,
                                                      observed_grid=observed, gt_obstacle_grid=gt_obstacle)

                # Save BEV overlay image (GT vs predicted)
                if not args.no_viz:
                    overlay_img = render_bev_overlay(gt_obstacle, gt_observed, obstacle, observed)
                    overlay_dir = scene_out / method
                    overlay_dir.mkdir(parents=True, exist_ok=True)
                    plt.imsave(str(overlay_dir / f"bev_overlay_{variant}.png"), overlay_img)

                # Collect paths
                variant_paths = {}
                for pname, res in planner_results.items():
                    variant_paths[pname] = res["path"]

                    # Save result record
                    record = {
                        "scene": scene,
                        "method": method,
                        "variant": variant,
                        "planner": pname,
                        "success": res["success"],
                        "path_found": res["path_found"],
                        "collision": res["collision"],
                        "path_length": res["length"],
                        "path_length_ratio": res["length"] / gt_planner_results["astar_uniform"]["length"]
                            if gt_path and res["length"] > 0 else 0.0,
                        "time_ms": res["time_ms"],
                        "start": list(start),
                        "goal": list(goal),
                    }
                    all_results.append(record)

                method_variant_results[variant] = variant_paths

                # Collect per-planner metrics for path bundle
                if variant not in method_variant_metrics:
                    method_variant_metrics[variant] = {}
                for pname, res in planner_results.items():
                    method_variant_metrics[variant][pname] = {
                        "success": res["success"],
                        "length": res["length"],
                        "time_ms": res["time_ms"],
                    }

                success_count = sum(1 for r in planner_results.values() if r["success"])
                print(f"    {variant}: {success_count}/{len(planner_results)} planners succeeded")

            if not method_variant_results:
                continue

            # ── Step 4: Visualizations ────────────────────────────
            if not args.no_viz:
                viz_dir = scene_out / method
                viz_dir.mkdir(parents=True, exist_ok=True)

                # 4a: All planners on clean variant
                if "clean" in method_variant_results:
                    render_all_planners_single(
                        gt_bev_img, start, goal,
                        method_variant_results["clean"],
                        f"{scene} / {method} — clean (all planners)",
                        viz_dir / "all_planners_clean.png",
                        gt_path=gt_path,
                    )

                # 4b: All planners overlay on each variant (with BEV overlay background)
                for variant, vpaths in method_variant_results.items():
                    overlay_path = viz_dir / f"bev_overlay_{variant}.png"
                    if overlay_path.exists() and variant != "clean":
                        bg_img = (plt.imread(str(overlay_path))[:, :, :3] * 255).astype(np.uint8)
                    else:
                        bg_img = gt_bev_img
                    render_planning_result(
                        bg_img, start, goal,
                        gt_path, vpaths,
                        f"{scene} / {method} / {variant}",
                        viz_dir / f"plan_{variant}.png",
                    )

                # 4c: Variant comparison per planner
                for pname in args.planners[:3]:
                    render_variant_comparison(
                        gt_bev_img, start, goal,
                        method_variant_results, pname,
                        scene, method,
                        viz_dir / f"variants_{pname}.png",
                    )

                # 4d: Path bundle — 21 degradation paths per planner (2×4 grid)
                if len(method_variant_results) >= 3:
                    render_path_bundle(
                        gt_bev_img, start, goal, gt_path,
                        method_variant_results, method_variant_metrics,
                        scene, method,
                        viz_dir / "path_bundle.png",
                    )

    # ── Save results ────────────────────────────────────────────────
    results_path = output_root / "all_results.json"
    if args.append and results_path.exists():
        with results_path.open() as f:
            existing = json.load(f)
        # Remove existing entries for methods we just ran (to avoid duplicates)
        new_methods = {r["method"] for r in all_results}
        existing = [r for r in existing if r["method"] not in new_methods]
        all_results = existing + all_results
    with results_path.open("w") as f:
        json.dump(all_results, f, indent=2, default=str)

    # ── Per-experiment CSV ──
    csv_path = output_root / "summary.csv"
    with csv_path.open("w") as f:
        f.write("scene,method,variant,planner,success,path_found,collision,"
                "path_length,path_length_ratio,time_ms\n")
        for r in all_results:
            f.write(f"{r['scene']},{r['method']},{r['variant']},{r['planner']},"
                    f"{r['success']},{r['path_found']},{r['collision']},"
                    f"{r['path_length']:.2f},{r['path_length_ratio']:.4f},{r['time_ms']:.2f}\n")

    # ── Aggregated statistics CSV ──
    _write_aggregated_stats(all_results, output_root)

    print(f"\n{'='*60}")
    print(f"BEV Planning Benchmark complete!")
    print(f"  Results: {results_path}")
    print(f"  CSV: {csv_path}")
    print(f"  Aggregated stats: {output_root / 'stats_*.csv'}")
    print(f"  Visualizations: {output_root}")
    print(f"  Total experiments: {len(all_results)}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
