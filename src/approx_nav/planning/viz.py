"""Professional planning visualization.

Produces a single figure with:
- GT occupancy map as background (light grey = free, dark = obstacle)
- Cost map overlaid with semi-transparent heatmap
- GT reference trajectory (green dashed)
- Predicted trajectory (blue solid with glow)
- Start marker (green circle) and Goal marker (red star)
- Legend and metric annotations
"""

from __future__ import annotations

from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.patches import FancyArrowPatch
from PIL import Image


# Colour palette — high contrast for small grids
_BG_FREE = np.array([255, 255, 255], dtype=np.uint8)       # white
_BG_OCC = np.array([30, 30, 30], dtype=np.uint8)           # near-black
_BG_UNOBS = np.array([210, 215, 220], dtype=np.uint8)      # light steel

# Upscale factor: 200×200 grid → 800×800 pixels for sharp rendering
_UPSCALE = 4


def render_planning_figure(
    gt_occupancy: np.ndarray,
    pred_occupancy: np.ndarray,
    pred_cost_map: np.ndarray,
    gt_observed: np.ndarray,
    pred_observed: np.ndarray,
    start_cell: tuple[int, int],
    goal_cell: tuple[int, int],
    gt_ref_cells: list[tuple[int, int]],
    planner_results: dict[str, dict[str, Any]],
    episode_id: str,
    variant: str,
    output_path: str,
    selected_planners: list[str] | None = None,
    figsize: tuple[float, float] = (18, 8),
) -> None:
    """Render a professional planning visualization figure."""
    if selected_planners is None:
        selected_planners = list(planner_results.keys())[:4]

    n_panels = min(len(selected_planners), 4) + 1  # GT map + up to 4 planners
    fig, axes = plt.subplots(1, n_panels, figsize=figsize, dpi=150)
    if n_panels == 1:
        axes = [axes]

    # ── Panel 0: GT map + reference trajectory ──
    gt_bg = _build_bg_image(gt_occupancy, gt_observed)
    ax0 = axes[0]
    ax0.imshow(gt_bg, interpolation="nearest")
    _draw_trajectory(ax0, gt_ref_cells, color="#2ecc71", ls="--", lw=2.0, label="GT Reference", alpha=0.9)
    _draw_start_goal(ax0, start_cell, goal_cell)
    ax0.set_title("GT Occupancy + Reference Path", fontsize=10, fontweight="bold", pad=8)
    ax0.legend(loc="upper right", fontsize=7, framealpha=0.8)
    _style_axis(ax0)

    # ── Planner panels ──
    planner_colors = ["#3498db", "#e74c3c", "#9b59b6", "#e67e22"]
    for i, pname in enumerate(selected_planners[:4]):
        ax = axes[i + 1]
        result = planner_results.get(pname, {})

        # Background: predicted occupancy + cost map overlay
        pred_bg = _build_bg_image(pred_occupancy, pred_observed)
        ax.imshow(pred_bg, interpolation="nearest")

        # Semi-transparent cost map overlay
        _overlay_cost_map(ax, pred_cost_map, pred_occupancy, alpha=0.35)

        # GT reference (faint)
        _draw_trajectory(ax, gt_ref_cells, color="#2ecc71", ls="--", lw=1.0, label="GT Ref", alpha=0.4)

        # Predicted trajectory
        pred_cells = result.get("pred_path_cells")
        color = planner_colors[i % len(planner_colors)]
        if pred_cells:
            _draw_trajectory(ax, pred_cells, color=color, ls="-", lw=2.5,
                           label=f"{pname}", alpha=0.95, glow=True)

        _draw_start_goal(ax, start_cell, goal_cell)

        # Status badge
        success = result.get("success", False)
        collision = result.get("collision", False)
        path_found = result.get("path_found", False)
        if success:
            badge = "SUCCESS"
            badge_color = "#2ecc71"
        elif collision:
            badge = "COLLISION"
            badge_color = "#e74c3c"
        elif not path_found:
            badge = "NO PATH"
            badge_color = "#95a5a6"
        else:
            badge = "FAIL"
            badge_color = "#e74c3c"

        ax.text(0.02, 0.98, badge, transform=ax.transAxes, fontsize=8,
                fontweight="bold", color="white", va="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=badge_color, alpha=0.9))

        # Metrics text
        metrics_text = []
        if result.get("pred_path_length") is not None:
            metrics_text.append(f"Len: {result['pred_path_length']:.1f}")
        if result.get("path_length_ratio") is not None:
            metrics_text.append(f"Ratio: {result['path_length_ratio']:.2f}")
        if result.get("smoothness") is not None:
            metrics_text.append(f"Smooth: {result['smoothness']:.2f}")
        if metrics_text:
            ax.text(0.98, 0.02, "\n".join(metrics_text), transform=ax.transAxes,
                    fontsize=7, ha="right", va="bottom", color="#2c3e50",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

        from approx_nav.planning.planners import PLANNER_LABELS
        title = PLANNER_LABELS.get(pname, pname)
        ax.set_title(title, fontsize=10, fontweight="bold", pad=8)
        ax.legend(loc="upper right", fontsize=6, framealpha=0.7)
        _style_axis(ax)

    fig.suptitle(f"Episode: {episode_id}  |  Variant: {variant}", fontsize=12,
                 fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)


def render_all_planners_grid(
    gt_occupancy: np.ndarray,
    pred_occupancy: np.ndarray,
    pred_cost_map: np.ndarray,
    gt_observed: np.ndarray,
    pred_observed: np.ndarray,
    start_cell: tuple[int, int],
    goal_cell: tuple[int, int],
    gt_ref_cells: list[tuple[int, int]],
    planner_results: dict[str, dict[str, Any]],
    episode_id: str,
    variant: str,
    output_path: str,
) -> None:
    """Render a 2×5 grid of all 10 planners."""
    from approx_nav.planning.planners import PLANNER_LABELS

    planner_names = list(planner_results.keys())
    n = len(planner_names)
    cols = 5
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(25, rows * 5), dpi=150)
    axes = axes.flatten() if n > 1 else [axes]

    planner_colors = [
        "#3498db", "#e74c3c", "#9b59b6", "#e67e22", "#1abc9c",
        "#f1c40f", "#34495e", "#e91e63", "#00bcd4", "#ff5722",
    ]

    for i, pname in enumerate(planner_names):
        ax = axes[i]
        result = planner_results.get(pname, {})
        pred_bg = _build_bg_image(pred_occupancy, pred_observed)
        ax.imshow(pred_bg, interpolation="nearest")
        _overlay_cost_map(ax, pred_cost_map, pred_occupancy, alpha=0.3)
        _draw_trajectory(ax, gt_ref_cells, color="#2ecc71", ls="--", lw=1.0, alpha=0.4)

        pred_cells = result.get("pred_path_cells")
        if pred_cells:
            _draw_trajectory(ax, pred_cells, color=planner_colors[i % len(planner_colors)],
                           ls="-", lw=2.5, glow=True)

        _draw_start_goal(ax, start_cell, goal_cell)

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

        ax.text(0.02, 0.98, badge, transform=ax.transAxes, fontsize=8,
                fontweight="bold", color="white", va="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=bc, alpha=0.9))

        title = PLANNER_LABELS.get(pname, pname)
        ratio = result.get("path_length_ratio")
        ratio_str = f" (r={ratio:.2f})" if ratio else ""
        ax.set_title(f"{title}{ratio_str}", fontsize=9, fontweight="bold", pad=6)
        _style_axis(ax)

    for j in range(len(planner_names), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(f"Episode: {episode_id}  |  Variant: {variant}  |  All 10 Planners",
                 fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)


# ── Drawing helpers ──────────────────────────────────────────────────────

def _build_bg_image(occupancy: np.ndarray, observed: np.ndarray) -> np.ndarray:
    H, W = occupancy.shape
    bg = np.full((H, W, 3), _BG_UNOBS, dtype=np.uint8)
    bg[observed & ~occupancy] = _BG_FREE
    bg[observed & occupancy] = _BG_OCC
    return bg


def _overlay_cost_map(ax, cost_map: np.ndarray, occupancy: np.ndarray, alpha: float = 0.4) -> None:
    finite = np.isfinite(cost_map)
    if not finite.any():
        return
    norm = np.zeros_like(cost_map)
    fv = cost_map[finite]
    mn, mx = fv.min(), fv.max()
    if mx - mn > 1e-6:
        norm[finite] = (cost_map[finite] - mn) / (mx - mn)
    # Use a nice colormap
    cmap = plt.cm.YlOrRd
    rgba = cmap(norm)
    rgba[..., 3] = alpha
    rgba[occupancy, 3] = 0  # transparent for obstacles
    rgba[~finite, 3] = 0
    ax.imshow(rgba, interpolation="nearest")


def _draw_trajectory(
    ax, cells: list[tuple[int, int]], color: str, ls: str, lw: float,
    label: str = "", alpha: float = 1.0, glow: bool = False,
) -> None:
    if not cells or len(cells) < 2:
        return
    rows = [c[0] for c in cells]
    cols = [c[1] for c in cells]
    effects = []
    if glow:
        effects = [pe.withStroke(linewidth=lw + 3, foreground="white", alpha=0.4)]
    ax.plot(cols, rows, color=color, ls=ls, lw=lw, alpha=alpha, label=label,
            path_effects=effects, solid_capstyle="round")


def _draw_start_goal(ax, start: tuple[int, int], goal: tuple[int, int]) -> None:
    ax.plot(start[1], start[0], "o", color="#2ecc71", markersize=10,
            markeredgecolor="white", markeredgewidth=1.5, zorder=10)
    ax.plot(goal[1], goal[0], "*", color="#e74c3c", markersize=14,
            markeredgecolor="white", markeredgewidth=1.0, zorder=10)


def _style_axis(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


# ── Scene-level professional planning figure ─────────────────────────────

_PLANNER_COLORS_5 = {
    "astar_cost": "#3498db",
    "theta_star": "#e74c3c",
    "potential_field": "#9b59b6",
    "rrt_star": "#e67e22",
    "prm": "#1abc9c",
}

_PLANNER_NICE_NAMES = {
    "astar_cost": "A* Cost-Aware",
    "theta_star": "Theta*",
    "potential_field": "Potential Field",
    "rrt_star": "RRT*",
    "prm": "PRM",
}


def render_scene_planning_figure(
    gt_occupancy: np.ndarray,
    gt_observed: np.ndarray,
    pred_occupancy: np.ndarray,
    pred_observed: np.ndarray,
    cost_map: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    gt_path: list[tuple[int, int]] | None,
    planner_results: dict[str, dict[str, Any]],
    scene_id: str,
    variant: str,
    output_path: str,
    planners_to_show: list[str] | None = None,
) -> None:
    """Render a professional 2×3 scene-level planning figure.

    Layout:
    ┌──────────────┬──────────────┬──────────────┐
    │ GT Occupancy  │  Cost Map    │  Planner 1   │
    │ + GT path     │  (heatmap)   │  (trajectory) │
    ├──────────────┼──────────────┼──────────────┤
    │ Planner 2    │  Planner 3   │  Planner 4   │
    │ (trajectory)  │  (trajectory) │  (trajectory) │
    └──────────────┴──────────────┴──────────────┘
    """
    if planners_to_show is None:
        planners_to_show = list(planner_results.keys())[:4]

    fig, axes = plt.subplots(2, 3, figsize=(18, 12), dpi=150)

    # ── Panel (0,0): GT Occupancy + GT reference path ──
    ax_gt = axes[0, 0]
    gt_bg = _build_bg_image(gt_occupancy, gt_observed)
    ax_gt.imshow(gt_bg, interpolation="nearest")
    if gt_path:
        _draw_trajectory(ax_gt, gt_path, color="#2ecc71", ls="-", lw=2.5,
                         label="GT Path", alpha=0.9, glow=True)
    _draw_start_goal(ax_gt, start, goal)
    ax_gt.set_title("GT Occupancy Map", fontsize=11, fontweight="bold", pad=8)
    ax_gt.legend(loc="upper right", fontsize=7, framealpha=0.8)
    _style_axis(ax_gt)

    # ── Panel (0,1): Cost Map heatmap ──
    ax_cost = axes[0, 1]
    pred_bg = _build_bg_image(pred_occupancy, pred_observed)
    ax_cost.imshow(pred_bg, interpolation="nearest")
    _overlay_cost_map(ax_cost, cost_map, pred_occupancy, alpha=0.5)
    _draw_start_goal(ax_cost, start, goal)
    ax_cost.set_title("Predicted Occupancy + Cost Map", fontsize=11, fontweight="bold", pad=8)
    _style_axis(ax_cost)

    # ── Panels for planners ──
    panel_positions = [(0, 2), (1, 0), (1, 1), (1, 2)]
    for idx, pname in enumerate(planners_to_show[:4]):
        if idx >= len(panel_positions):
            break
        r, c = panel_positions[idx]
        ax = axes[r, c]

        result = planner_results.get(pname, {})
        color = _PLANNER_COLORS_5.get(pname, "#3498db")
        nice_name = _PLANNER_NICE_NAMES.get(pname, pname)

        # Background: predicted occupancy
        ax.imshow(pred_bg, interpolation="nearest")
        _overlay_cost_map(ax, cost_map, pred_occupancy, alpha=0.25)

        # GT path (faint)
        if gt_path:
            _draw_trajectory(ax, gt_path, color="#2ecc71", ls="--", lw=1.2,
                             label="GT Ref", alpha=0.35)

        # Predicted path
        pred_cells = result.get("path")
        if pred_cells:
            _draw_trajectory(ax, pred_cells, color=color, ls="-", lw=2.8,
                             label=nice_name, alpha=0.95, glow=True)

        _draw_start_goal(ax, start, goal)

        # Status badge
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

        # Metrics annotation
        metrics_lines = []
        if result.get("path_length_ratio") is not None:
            metrics_lines.append(f"Ratio: {result['path_length_ratio']:.2f}")
        if result.get("path_length") is not None:
            metrics_lines.append(f"Len: {result['path_length']:.0f}")
        if result.get("planning_time_ms") is not None:
            metrics_lines.append(f"Time: {result['planning_time_ms']:.0f}ms")
        if metrics_lines:
            ax.text(0.98, 0.02, "\n".join(metrics_lines), transform=ax.transAxes,
                    fontsize=7, ha="right", va="bottom", color="#2c3e50",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85))

        ax.set_title(nice_name, fontsize=11, fontweight="bold", pad=8)
        ax.legend(loc="upper right", fontsize=6, framealpha=0.7)
        _style_axis(ax)

    # Hide unused panels
    used = 2 + len(planners_to_show[:4])  # GT + cost + planners
    all_axes = axes.flatten()
    for j in range(used, len(all_axes)):
        all_axes[j].set_visible(False)

    fig.suptitle(f"Scene: {scene_id}  |  Variant: {variant}",
                 fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    from pathlib import Path as _Path
    _Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
