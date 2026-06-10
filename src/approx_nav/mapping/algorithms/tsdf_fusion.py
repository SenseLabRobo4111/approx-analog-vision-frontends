"""TSDF Fusion mapper — classic volumetric signed distance field."""

from __future__ import annotations

from typing import Any

import numpy as np
import open3d as o3d

from approx_nav.mapping.base import BaseMapper


class TSDFFusionMapper(BaseMapper):
    name = "tsdf_fusion"
    requires_gpu = False
    produces_color = True

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.voxel_length: float = self.config.get("voxel_length", 0.02)
        self.sdf_trunc: float = self.config.get("sdf_trunc", 0.06)
        self.max_depth: float = self.config.get("max_depth", 5.0)
        self._volume: o3d.pipelines.integration.ScalableTSDFVolume | None = None

    def _create_volume(self) -> o3d.pipelines.integration.ScalableTSDFVolume:
        return o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=self.voxel_length,
            sdf_trunc=self.sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        )

    def reset(self) -> None:
        self._volume = self._create_volume()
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
        if self._volume is None:
            self._volume = self._create_volume()

        self._tick()

        H, W = depth.shape
        intr = o3d.camera.PinholeCameraIntrinsic(
            width=int(intrinsics["width"]),
            height=int(intrinsics["height"]),
            fx=intrinsics["fx"],
            fy=intrinsics["fy"],
            cx=intrinsics["cx"],
            cy=intrinsics["cy"],
        )

        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb.copy()),
            o3d.geometry.Image(depth.copy()),
            depth_scale=1.0,
            depth_trunc=self.max_depth,
            convert_rgb_to_intensity=False,
        )

        # Open3D expects world-to-camera (extrinsic), so invert pose
        extrinsic = np.linalg.inv(pose)
        self._volume.integrate(rgbd, intr, extrinsic)

        self._tock()

    def extract_pointcloud(self) -> o3d.geometry.PointCloud:
        if self._volume is None:
            return o3d.geometry.PointCloud()
        return self._volume.extract_point_cloud()

    def extract_mesh(self) -> o3d.geometry.TriangleMesh | None:
        if self._volume is None:
            return None
        return self._volume.extract_triangle_mesh()
