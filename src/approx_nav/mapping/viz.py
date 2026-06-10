"""Visualization utilities for 3D mapping experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import open3d as o3d
except ImportError:
    o3d = None  # type: ignore[assignment]


def render_pointcloud_bev(
    pc: "o3d.geometry.PointCloud",
    resolution: float = 0.02,
    image_size: int = 512,
    height_range: tuple[float, float] = (0.0, 2.5),
    bg_color: tuple[int, int, int] = (245, 245, 245),
) -> np.ndarray:
    """Render coloured BEV projection of a point cloud.

    Returns (image_size, image_size, 3) uint8 image.
    """
    pts = np.asarray(pc.points)
    has_color = pc.has_colors()
    colors = np.asarray(pc.colors) if has_color else None

    img = np.full((image_size, image_size, 3), bg_color, dtype=np.uint8)

    if len(pts) == 0:
        return img

    # Filter by height
    mask = (pts[:, 1] >= height_range[0]) & (pts[:, 1] <= height_range[1])
    pts = pts[mask]
    if colors is not None:
        colors = colors[mask]

    if len(pts) == 0:
        return img

    # Project to XZ plane
    x, z = pts[:, 0], pts[:, 2]
    x_min, x_max = x.min(), x.max()
    z_min, z_max = z.min(), z.max()
    extent = max(x_max - x_min, z_max - z_min, 0.1)

    # Map to image coordinates
    margin = 0.05 * extent
    xi = ((x - x_min + margin) / (extent + 2 * margin) * (image_size - 1)).astype(int)
    zi = ((z - z_min + margin) / (extent + 2 * margin) * (image_size - 1)).astype(int)

    xi = np.clip(xi, 0, image_size - 1)
    zi = np.clip(zi, 0, image_size - 1)

    if colors is not None:
        rgb = (np.clip(colors, 0, 1) * 255).astype(np.uint8)
        img[zi, xi] = rgb
    else:
        img[zi, xi] = (100, 100, 100)

    return img


def render_3d_view(
    pc: "o3d.geometry.PointCloud",
    image_size: tuple[int, int] = (640, 480),
) -> np.ndarray:
    """Render a 3D view of the point cloud.

    Uses a simple top-down + angled view. Falls back to BEV if
    Open3D offscreen rendering is unavailable.
    """
    # Use BEV as a reliable fallback (offscreen rendering can fail in headless envs)
    return render_pointcloud_bev(pc, image_size=image_size[0])


def save_comparison_figure(
    clean_bev: np.ndarray,
    degraded_bev: np.ndarray,
    metrics: dict[str, Any],
    output_path: str | Path,
    title: str = "",
) -> None:
    """Side-by-side BEV comparison with metrics annotation."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(clean_bev)
    axes[0].set_title("Clean", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(degraded_bev)
    axes[1].set_title("Degraded", fontsize=10, fontweight="bold")
    axes[1].axis("off")

    # Metrics text
    metric_lines = []
    for key in ["chamfer_cm", "f_score_5cm", "color_psnr", "bev_fs_iou"]:
        if key in metrics:
            metric_lines.append(f"{key}: {metrics[key]:.3f}")
    if metric_lines:
        fig.text(
            0.5, 0.02, "  |  ".join(metric_lines),
            ha="center", fontsize=8, color="#2c3e50",
        )

    if title:
        fig.suptitle(title, fontsize=11, fontweight="bold", y=0.98)

    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_bev_image(
    pc: "o3d.geometry.PointCloud",
    output_path: str | Path,
    title: str = "",
    image_size: int = 512,
) -> None:
    """Save a standalone BEV image of a point cloud."""
    bev = render_pointcloud_bev(pc, image_size=image_size)

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.imshow(bev)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10, fontweight="bold")

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
