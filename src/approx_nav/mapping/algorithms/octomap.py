"""OctoMap-style probabilistic octree occupancy mapper (pure numpy).

Depth-only control — produces_color = False.  Should show zero sensitivity
to RGB degradation, validating the experimental setup.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import open3d as o3d

from approx_nav.mapping.base import BaseMapper


class OctoMapMapper(BaseMapper):
    name = "octomap"
    requires_gpu = False
    produces_color = False

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.resolution: float = self.config.get("resolution", 0.05)
        self.max_depth: float = self.config.get("max_depth", 5.0)
        self.min_depth: float = self.config.get("min_depth", 0.1)
        self.prob_hit: float = self.config.get("prob_hit", 0.7)
        self.prob_miss: float = self.config.get("prob_miss", 0.4)
        self.clamping_min: float = self.config.get("clamping_min", -2.0)
        self.clamping_max: float = self.config.get("clamping_max", 3.5)
        self._log_hit = np.log(self.prob_hit / (1.0 - self.prob_hit))
        self._log_miss = np.log(self.prob_miss / (1.0 - self.prob_miss))
        # Sparse voxel map: (ix, iy, iz) -> log_odds
        self._voxels: dict[tuple[int, int, int], float] = {}

    def reset(self) -> None:
        self._voxels = {}
        self._total_time = 0.0
        self._peak_memory_mb = 0.0
        self._frame_count = 0

    def _to_voxel(self, pts: np.ndarray) -> np.ndarray:
        return np.floor(pts / self.resolution).astype(np.int32)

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

        # Subsample for efficiency (every 4th pixel)
        step = 4
        u = np.arange(0, W, step, dtype=np.float32)
        v = np.arange(0, H, step, dtype=np.float32)
        uu, vv = np.meshgrid(u, v)
        d = depth[::step, ::step]

        valid = (d > self.min_depth) & (d < self.max_depth) & np.isfinite(d)
        d_v = d[valid]
        uu_v = uu[valid]
        vv_v = vv[valid]

        # Back-project
        x_cam = (uu_v - cx) / fx * d_v
        y_cam = (vv_v - cy) / fy * d_v
        z_cam = d_v
        pts_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)

        R = pose[:3, :3]
        t = pose[:3, 3]
        pts_world = (R @ pts_cam.T).T + t
        origin = t

        # Mark hit voxels
        hit_voxels = self._to_voxel(pts_world)
        for vi in range(len(hit_voxels)):
            key = tuple(hit_voxels[vi].tolist())
            old = self._voxels.get(key, 0.0)
            self._voxels[key] = np.clip(
                old + self._log_hit, self.clamping_min, self.clamping_max
            )

        # Ray-march a subset for miss updates (subsample further for speed)
        ray_step = max(1, len(pts_world) // 200)
        for i in range(0, len(pts_world), ray_step):
            direction = pts_world[i] - origin
            dist = np.linalg.norm(direction)
            if dist < 1e-6:
                continue
            direction /= dist
            num_steps = int(dist / self.resolution)
            for s in range(0, num_steps, 2):  # skip every other for speed
                p = origin + direction * (s * self.resolution)
                key = tuple(np.floor(p / self.resolution).astype(int).tolist())
                old = self._voxels.get(key, 0.0)
                self._voxels[key] = np.clip(
                    old + self._log_miss, self.clamping_min, self.clamping_max
                )

        self._tock()

    def extract_pointcloud(self) -> o3d.geometry.PointCloud:
        occupied = []
        for (ix, iy, iz), logodds in self._voxels.items():
            if logodds > 0:
                center = np.array([ix + 0.5, iy + 0.5, iz + 0.5]) * self.resolution
                occupied.append(center)

        pc = o3d.geometry.PointCloud()
        if occupied:
            pc.points = o3d.utility.Vector3dVector(np.array(occupied))
        return pc
