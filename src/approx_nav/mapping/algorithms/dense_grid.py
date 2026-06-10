"""Dense Voxel Grid — fine-resolution hash-based voxel map with sub-voxel averaging."""

from __future__ import annotations

from typing import Any

import numpy as np
import open3d as o3d

from approx_nav.mapping.base import BaseMapper


class DenseGridMapper(BaseMapper):
    """Hash-based 3D voxel grid at fine resolution (default 2 cm).

    Each occupied voxel accumulates the mean world-space position
    (sub-voxel accuracy) and running-average colour.  Compared to
    ``VoxelColorGridMapper`` this uses 2.5× finer resolution and
    samples every pixel (step=1), producing ~15× more occupied
    voxels and significantly denser obstacle-height coverage for
    downstream BEV planning.
    """

    name = "dense_grid"
    requires_gpu = False
    produces_color = True

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.voxel_size: float = self.config.get("voxel_size", 0.02)
        self.max_depth: float = self.config.get("max_depth", 5.0)
        self.min_depth: float = self.config.get("min_depth", 0.1)
        # Sparse voxel map: (ix, iy, iz) -> [sum_x, sum_y, sum_z, sum_r, sum_g, sum_b, count]
        self._voxels: dict[tuple[int, int, int], np.ndarray] = {}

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

        # Full-resolution pixel grid (step=1)
        u = np.arange(W, dtype=np.float32)
        v = np.arange(H, dtype=np.float32)
        uu, vv = np.meshgrid(u, v)

        valid = (depth > self.min_depth) & (depth < self.max_depth) & np.isfinite(depth)
        d = depth[valid]
        uu_v = uu[valid]
        vv_v = vv[valid]

        x_cam = (uu_v - cx) / fx * d
        y_cam = (vv_v - cy) / fy * d
        z_cam = d
        pts_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)

        R = pose[:3, :3]
        t = pose[:3, 3]
        pts_world = (R @ pts_cam.T).T + t
        colors = rgb.astype(np.float64)[valid] / 255.0

        # Vectorised voxel index computation
        vox_idx = np.floor(pts_world / self.voxel_size).astype(np.int64)

        # Pack position + colour into a single array for efficient accumulation
        data = np.concatenate([pts_world, colors], axis=1)  # (N, 6)

        # Group by voxel key and accumulate
        # Use a structured approach: sort by voxel index, then accumulate runs
        keys = (vox_idx[:, 0].astype(np.int64) * 73856093
                ^ vox_idx[:, 1].astype(np.int64) * 19349669
                ^ vox_idx[:, 2].astype(np.int64) * 83492791)
        order = np.argsort(keys)
        sorted_keys = keys[order]
        sorted_idx = vox_idx[order]
        sorted_data = data[order]

        # Find group boundaries
        changes = np.where(sorted_keys[1:] != sorted_keys[:-1])[0] + 1
        starts = np.concatenate([[0], changes])
        ends = np.concatenate([changes, [len(sorted_keys)]])

        for s, e in zip(starts, ends):
            key = tuple(sorted_idx[s].tolist())
            group_sum = sorted_data[s:e].sum(axis=0)
            count = e - s
            if key in self._voxels:
                self._voxels[key][:6] += group_sum
                self._voxels[key][6] += count
            else:
                acc = np.empty(7, dtype=np.float64)
                acc[:6] = group_sum
                acc[6] = count
                self._voxels[key] = acc

        self._tock()

    def extract_pointcloud(self) -> o3d.geometry.PointCloud:
        if not self._voxels:
            return o3d.geometry.PointCloud()

        points = np.empty((len(self._voxels), 3), dtype=np.float64)
        colors_out = np.empty((len(self._voxels), 3), dtype=np.float64)
        for i, acc in enumerate(self._voxels.values()):
            cnt = acc[6]
            points[i] = acc[:3] / cnt          # sub-voxel mean position
            colors_out[i] = np.clip(acc[3:6] / cnt, 0.0, 1.0)

        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(points)
        pc.colors = o3d.utility.Vector3dVector(colors_out)
        return pc
