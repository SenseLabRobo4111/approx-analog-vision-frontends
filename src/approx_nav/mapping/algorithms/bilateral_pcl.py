"""Bilateral-Filtered Point Cloud — depth smoothing before accumulation."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import open3d as o3d

from approx_nav.mapping.base import BaseMapper


class BilateralPointCloudMapper(BaseMapper):
    """Point cloud accumulation with per-frame bilateral depth filtering.

    Before back-projecting each depth map, a joint bilateral filter is
    applied.  This smooths depth noise while preserving edges at object
    boundaries, producing cleaner obstacle surfaces than raw
    accumulation.  The result is a dense, low-noise point cloud well
    suited for BEV occupancy extraction.

    Compared to the plain ``PointCloudMapper``:
    * Depth is bilateral-filtered per frame → fewer noisy outlier points
    * No statistical outlier removal needed at extraction time
    * Slightly slower per frame due to the filter pass
    """

    name = "bilateral_pcl"
    requires_gpu = False
    produces_color = True

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.voxel_size: float = self.config.get("voxel_size", 0.02)
        self.max_depth: float = self.config.get("max_depth", 5.0)
        self.min_depth: float = self.config.get("min_depth", 0.1)
        # Bilateral filter parameters
        self.bf_diameter: int = self.config.get("bf_diameter", 7)
        self.bf_sigma_color: float = self.config.get("bf_sigma_color", 0.05)
        self.bf_sigma_space: float = self.config.get("bf_sigma_space", 5.0)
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

        # ── Bilateral filter on depth ──
        # Convert to float32 for cv2; replace invalid with 0
        depth_f32 = depth.astype(np.float32).copy()
        invalid = ~np.isfinite(depth_f32) | (depth_f32 <= self.min_depth) | (depth_f32 >= self.max_depth)
        depth_f32[invalid] = 0.0

        filtered = cv2.bilateralFilter(
            depth_f32,
            d=self.bf_diameter,
            sigmaColor=self.bf_sigma_color,
            sigmaSpace=self.bf_sigma_space,
        )

        # Restore invalid mask (bilateral may smear zeros)
        filtered[invalid] = 0.0

        # ── Back-project ──
        u = np.arange(W, dtype=np.float32)
        v = np.arange(H, dtype=np.float32)
        uu, vv = np.meshgrid(u, v)

        valid = (filtered > self.min_depth) & (filtered < self.max_depth)
        d = filtered[valid]
        uu_v = uu[valid]
        vv_v = vv[valid]

        x_cam = (uu_v - cx) / fx * d
        y_cam = (vv_v - cy) / fy * d
        z_cam = d
        pts_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)

        R = pose[:3, :3]
        t = pose[:3, 3]
        pts_world = (R @ pts_cam.T).T + t

        colors = rgb.astype(np.float64) / 255.0
        colors_valid = colors[valid]

        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(pts_world)
        pc.colors = o3d.utility.Vector3dVector(colors_valid)
        self._accumulated += pc

        self._tock()

    def extract_pointcloud(self) -> o3d.geometry.PointCloud:
        if len(self._accumulated.points) == 0:
            return self._accumulated
        # Voxel downsample (bilateral filter already removed most noise)
        pc = self._accumulated.voxel_down_sample(voxel_size=self.voxel_size)
        return pc
