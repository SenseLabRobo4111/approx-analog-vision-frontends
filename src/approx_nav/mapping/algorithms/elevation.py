"""Elevation Map — 2.5D height grid for navigation."""

from __future__ import annotations

from typing import Any

import numpy as np
import open3d as o3d

from approx_nav.mapping.base import BaseMapper


class ElevationMapper(BaseMapper):
    name = "elevation"
    requires_gpu = False
    produces_color = True

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.cell_size: float = self.config.get("cell_size", 0.05)
        self.max_depth: float = self.config.get("max_depth", 5.0)
        self.min_depth: float = self.config.get("min_depth", 0.1)
        # Sparse grid: (ix, iz) -> (sum_y, count, sum_color_r, sum_color_g, sum_color_b, max_y, min_y)
        self._cells: dict[tuple[int, int], list[float]] = {}

    def reset(self) -> None:
        self._cells = {}
        self._total_time = 0.0
        self._peak_memory_mb = 0.0
        self._frame_count = 0

    def integrate_frame(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        pose: np.ndarray,
        intrinsics: dict[str, float],
        frame_id: int,
    ) -> None:
        self._tick()

        H, W = depth.shape
        fx, fy = intrinsics["fx"], intrinsics["fy"]
        cx, cy = intrinsics["cx"], intrinsics["cy"]

        # Subsample for speed
        step = 2
        u = np.arange(0, W, step, dtype=np.float32)
        v = np.arange(0, H, step, dtype=np.float32)
        uu, vv = np.meshgrid(u, v)
        d = depth[::step, ::step]
        rgb_sub = rgb[::step, ::step]

        valid = (d > self.min_depth) & (d < self.max_depth) & np.isfinite(d)
        d_v = d[valid]
        uu_v = uu[valid]
        vv_v = vv[valid]

        x_cam = (uu_v - cx) / fx * d_v
        y_cam = (vv_v - cy) / fy * d_v
        z_cam = d_v
        pts_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)

        R = pose[:3, :3]
        t = pose[:3, 3]
        pts_world = (R @ pts_cam.T).T + t

        colors = rgb_sub.astype(np.float64)[valid] / 255.0

        # Update cells
        ix = np.floor(pts_world[:, 0] / self.cell_size).astype(int)
        iz = np.floor(pts_world[:, 2] / self.cell_size).astype(int)

        for i in range(len(pts_world)):
            key = (int(ix[i]), int(iz[i]))
            y_val = pts_world[i, 1]
            c = colors[i]
            if key not in self._cells:
                self._cells[key] = [y_val, 1.0, c[0], c[1], c[2], y_val, y_val]
            else:
                cell = self._cells[key]
                cell[0] += y_val
                cell[1] += 1.0
                cell[2] += c[0]
                cell[3] += c[1]
                cell[4] += c[2]
                cell[5] = max(cell[5], y_val)
                cell[6] = min(cell[6], y_val)

        self._tock()

    def extract_pointcloud(self) -> o3d.geometry.PointCloud:
        if not self._cells:
            return o3d.geometry.PointCloud()

        points = []
        colors = []
        for (ix, iz), cell in self._cells.items():
            count = cell[1]
            x = (ix + 0.5) * self.cell_size
            y = cell[0] / count  # mean height
            z = (iz + 0.5) * self.cell_size
            points.append([x, y, z])
            colors.append([cell[2] / count, cell[3] / count, cell[4] / count])

        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(np.array(points))
        pc.colors = o3d.utility.Vector3dVector(np.clip(np.array(colors), 0, 1))
        return pc

    def extract_bev(
        self,
        resolution: float = 0.05,
        height_range: tuple[float, float] = (0.1, 2.0),
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Elevation-aware BEV: cells with height variance > threshold are occupied."""
        if not self._cells:
            grid = np.zeros((1, 1), dtype=bool)
            return grid, {"x_min": 0, "z_min": 0, "resolution": resolution, "height": 1, "width": 1}

        keys = list(self._cells.keys())
        ix_arr = np.array([k[0] for k in keys])
        iz_arr = np.array([k[1] for k in keys])

        x_min_i, x_max_i = ix_arr.min(), ix_arr.max()
        z_min_i, z_max_i = iz_arr.min(), iz_arr.max()

        W = x_max_i - x_min_i + 1
        H = z_max_i - z_min_i + 1
        grid = np.zeros((H, W), dtype=bool)

        for (ix, iz), cell in self._cells.items():
            height_range_cell = cell[5] - cell[6]
            if height_range_cell > 0.3:  # cells with significant height variation = obstacle
                grid[iz - z_min_i, ix - x_min_i] = True

        meta = {
            "x_min": float(x_min_i * self.cell_size),
            "z_min": float(z_min_i * self.cell_size),
            "resolution": self.cell_size,
            "height": H,
            "width": W,
        }
        return grid, meta
