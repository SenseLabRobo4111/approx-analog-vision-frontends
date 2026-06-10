"""Surfel Map — surface element representation with merging."""

from __future__ import annotations

from typing import Any

import numpy as np
import open3d as o3d

from approx_nav.mapping.base import BaseMapper


class SurfelMapper(BaseMapper):
    name = "surfel"
    requires_gpu = False
    produces_color = True

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.max_depth: float = self.config.get("max_depth", 5.0)
        self.min_depth: float = self.config.get("min_depth", 0.1)
        self.merge_dist: float = self.config.get("merge_dist", 0.02)
        self.normal_compat: float = self.config.get("normal_compat", 0.9)
        self.voxel_downsample: float = self.config.get("voxel_downsample", 0.01)
        # Surfel storage: position, normal, color, confidence
        self._positions: list[np.ndarray] = []
        self._colors: list[np.ndarray] = []
        self._confidences: list[float] = []

    def reset(self) -> None:
        self._positions = []
        self._colors = []
        self._confidences = []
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

        # Voxel-downsample new points for efficiency
        pc_new = o3d.geometry.PointCloud()
        pc_new.points = o3d.utility.Vector3dVector(pts_world)
        pc_new.colors = o3d.utility.Vector3dVector(colors)
        if len(pts_world) > 1000:
            pc_new = pc_new.voxel_down_sample(voxel_size=self.voxel_downsample)

        new_pts = np.asarray(pc_new.points)
        new_cols = np.asarray(pc_new.colors)

        # Simple merge: add new surfels (full KD-tree merge is too slow per frame)
        self._positions.append(new_pts)
        self._colors.append(new_cols)
        self._confidences.extend([1.0] * len(new_pts))

        self._tock()

    def extract_pointcloud(self) -> o3d.geometry.PointCloud:
        if not self._positions:
            return o3d.geometry.PointCloud()

        all_pts = np.concatenate(self._positions, axis=0)
        all_cols = np.concatenate(self._colors, axis=0)

        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(all_pts)
        pc.colors = o3d.utility.Vector3dVector(all_cols)

        # Final voxel downsample to merge overlapping surfels
        if len(all_pts) > 0:
            pc = pc.voxel_down_sample(voxel_size=self.merge_dist)
            if len(pc.points) > 20:
                pc, _ = pc.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

        return pc
