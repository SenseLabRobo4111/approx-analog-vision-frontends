"""Voxel Color Grid — dense voxel grid with running-average colour."""

from __future__ import annotations

from typing import Any

import numpy as np
import open3d as o3d

from approx_nav.mapping.base import BaseMapper


class VoxelColorGridMapper(BaseMapper):
    name = "voxel_color"
    requires_gpu = False
    produces_color = True

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.voxel_size: float = self.config.get("voxel_size", 0.05)
        self.max_depth: float = self.config.get("max_depth", 5.0)
        self.min_depth: float = self.config.get("min_depth", 0.1)
        # Sparse voxel map: (ix, iy, iz) -> (color_sum_rgb, count)
        self._voxels: dict[tuple[int, int, int], tuple[np.ndarray, int]] = {}

    def reset(self) -> None:
        self._voxels = {}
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

        # Voxelize
        vox_idx = np.floor(pts_world / self.voxel_size).astype(int)

        for i in range(len(vox_idx)):
            key = tuple(vox_idx[i].tolist())
            if key in self._voxels:
                cs, cnt = self._voxels[key]
                cs += colors[i]
                self._voxels[key] = (cs, cnt + 1)
            else:
                self._voxels[key] = (colors[i].copy(), 1)

        self._tock()

    def extract_pointcloud(self) -> o3d.geometry.PointCloud:
        if not self._voxels:
            return o3d.geometry.PointCloud()

        points = []
        colors_out = []
        for (ix, iy, iz), (cs, cnt) in self._voxels.items():
            center = np.array([ix + 0.5, iy + 0.5, iz + 0.5]) * self.voxel_size
            points.append(center)
            colors_out.append(np.clip(cs / cnt, 0.0, 1.0))

        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(np.array(points))
        pc.colors = o3d.utility.Vector3dVector(np.array(colors_out))
        return pc
