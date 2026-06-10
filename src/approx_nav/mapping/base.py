"""Abstract base class for all 3D mapping algorithms."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

try:
    import open3d as o3d
except ImportError:
    o3d = None  # type: ignore[assignment]


class BaseMapper(ABC):
    """Base interface for 3D mapping algorithms.

    Every mapper receives RGBD frames with known camera pose and builds
    an internal 3D representation that can be extracted as a point cloud,
    optional mesh, or BEV occupancy grid.
    """

    name: str = "base"
    requires_gpu: bool = False
    produces_color: bool = True

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self._start_time: float = 0.0
        self._total_time: float = 0.0
        self._peak_memory_mb: float = 0.0
        self._frame_count: int = 0

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def reset(self) -> None:
        """Clear internal state for a new scene."""

    @abstractmethod
    def integrate_frame(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        pose: np.ndarray,
        intrinsics: dict[str, float],
        frame_id: int,
    ) -> None:
        """Integrate one RGBD frame.

        Parameters
        ----------
        rgb : (H, W, 3) uint8
        depth : (H, W) float32, metres
        pose : (4, 4) float64, camera-to-world
        intrinsics : dict with fx, fy, cx, cy, width, height
        frame_id : int
        """

    @abstractmethod
    def extract_pointcloud(self) -> "o3d.geometry.PointCloud":
        """Return the reconstruction as a coloured point cloud."""

    # ------------------------------------------------------------------
    # Optional overrides
    # ------------------------------------------------------------------

    def extract_mesh(self) -> "o3d.geometry.TriangleMesh | None":
        """Return a triangle mesh if the algorithm supports it."""
        return None

    def extract_bev(
        self,
        resolution: float = 0.05,
        height_range: tuple[float, float] = (0.1, 2.0),
    ) -> tuple[np.ndarray, dict[str, float]]:
        """BEV occupancy grid from the point cloud.

        Returns
        -------
        grid : (H, W) bool — True = occupied
        meta : dict with x_min, z_min, resolution, height, width
        """
        pc = self.extract_pointcloud()
        pts = np.asarray(pc.points)
        if len(pts) == 0:
            grid = np.zeros((1, 1), dtype=bool)
            return grid, {"x_min": 0, "z_min": 0, "resolution": resolution, "height": 1, "width": 1}

        mask = (pts[:, 1] >= height_range[0]) & (pts[:, 1] <= height_range[1])
        pts = pts[mask]
        if len(pts) == 0:
            grid = np.zeros((1, 1), dtype=bool)
            return grid, {"x_min": 0, "z_min": 0, "resolution": resolution, "height": 1, "width": 1}

        x_min, z_min = pts[:, 0].min(), pts[:, 2].min()
        x_max, z_max = pts[:, 0].max(), pts[:, 2].max()
        W = max(1, int(np.ceil((x_max - x_min) / resolution)))
        H = max(1, int(np.ceil((z_max - z_min) / resolution)))
        grid = np.zeros((H, W), dtype=bool)

        xi = np.clip(((pts[:, 0] - x_min) / resolution).astype(int), 0, W - 1)
        zi = np.clip(((pts[:, 2] - z_min) / resolution).astype(int), 0, H - 1)
        grid[zi, xi] = True

        meta = {"x_min": float(x_min), "z_min": float(z_min),
                "resolution": resolution, "height": H, "width": W}
        return grid, meta

    # ------------------------------------------------------------------
    # Timing helpers
    # ------------------------------------------------------------------

    def _tick(self) -> None:
        self._start_time = time.perf_counter()

    def _tock(self) -> None:
        self._total_time += time.perf_counter() - self._start_time
        self._frame_count += 1

    def _track_gpu_memory(self) -> None:
        try:
            import torch
            if torch.cuda.is_available():
                mem = torch.cuda.max_memory_allocated() / (1024 ** 2)
                self._peak_memory_mb = max(self._peak_memory_mb, mem)
        except ImportError:
            pass

    def get_stats(self) -> dict[str, float]:
        return {
            "runtime_s": round(self._total_time, 3),
            "peak_memory_mb": round(self._peak_memory_mb, 1),
            "frame_count": self._frame_count,
        }
