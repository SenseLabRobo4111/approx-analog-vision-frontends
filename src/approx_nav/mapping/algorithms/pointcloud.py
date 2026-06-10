"""Point Cloud Accumulation mapper — accumulate + voxel downsample."""

from __future__ import annotations

from typing import Any

import numpy as np
import open3d as o3d

from approx_nav.mapping.base import BaseMapper


class PointCloudMapper(BaseMapper):
    name = "pointcloud"
    requires_gpu = False
    produces_color = True

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.voxel_size: float = self.config.get("voxel_size", 0.02)
        self.max_depth: float = self.config.get("max_depth", 5.0)
        self.min_depth: float = self.config.get("min_depth", 0.1)
        self.statistical_nb: int = self.config.get("statistical_nb", 20)
        self.statistical_std: float = self.config.get("statistical_std", 2.0)
        self._accumulated = o3d.geometry.PointCloud()

    def reset(self) -> None:
        self._accumulated = o3d.geometry.PointCloud()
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

        # Create pixel grid
        u = np.arange(W, dtype=np.float32)
        v = np.arange(H, dtype=np.float32)
        uu, vv = np.meshgrid(u, v)

        # Mask valid depth
        valid = (depth > self.min_depth) & (depth < self.max_depth) & np.isfinite(depth)
        d = depth[valid]
        uu_v = uu[valid]
        vv_v = vv[valid]

        # Back-project to camera coordinates
        x_cam = (uu_v - cx) / fx * d
        y_cam = (vv_v - cy) / fy * d
        z_cam = d
        pts_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)

        # Transform to world
        R = pose[:3, :3]
        t = pose[:3, 3]
        pts_world = (R @ pts_cam.T).T + t

        # Colors
        rgb_float = rgb.astype(np.float64) / 255.0
        colors = rgb_float[valid]

        # Accumulate
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(pts_world)
        pc.colors = o3d.utility.Vector3dVector(colors)
        self._accumulated += pc

        self._tock()

    def extract_pointcloud(self) -> o3d.geometry.PointCloud:
        # Voxel downsample
        if len(self._accumulated.points) == 0:
            return self._accumulated
        pc = self._accumulated.voxel_down_sample(voxel_size=self.voxel_size)
        # Statistical outlier removal
        if len(pc.points) > self.statistical_nb:
            pc, _ = pc.remove_statistical_outlier(
                nb_neighbors=self.statistical_nb,
                std_ratio=self.statistical_std,
            )
        return pc
