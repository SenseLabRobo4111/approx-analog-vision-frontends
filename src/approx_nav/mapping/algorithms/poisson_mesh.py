"""Poisson Surface Reconstruction — mesh from accumulated oriented point cloud."""

from __future__ import annotations

from typing import Any

import numpy as np
import open3d as o3d

from approx_nav.mapping.base import BaseMapper


class PoissonMeshMapper(BaseMapper):
    name = "poisson_mesh"
    requires_gpu = False
    produces_color = True

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.voxel_size: float = self.config.get("voxel_size", 0.02)
        self.max_depth: float = self.config.get("max_depth", 5.0)
        self.min_depth: float = self.config.get("min_depth", 0.1)
        self.poisson_depth: int = self.config.get("poisson_depth", 8)
        self.statistical_nb: int = self.config.get("statistical_nb", 20)
        self.statistical_std: float = self.config.get("statistical_std", 2.0)
        self._accumulated = o3d.geometry.PointCloud()
        self._mesh: o3d.geometry.TriangleMesh | None = None

    def reset(self) -> None:
        self._accumulated = o3d.geometry.PointCloud()
        self._mesh = None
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

        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(pts_world)
        pc.colors = o3d.utility.Vector3dVector(colors)
        self._accumulated += pc

        self._tock()

    def _build_mesh(self) -> None:
        if len(self._accumulated.points) < 100:
            self._mesh = o3d.geometry.TriangleMesh()
            return

        # Downsample
        pc = self._accumulated.voxel_down_sample(voxel_size=self.voxel_size)
        if len(pc.points) > self.statistical_nb:
            pc, _ = pc.remove_statistical_outlier(
                nb_neighbors=self.statistical_nb, std_ratio=self.statistical_std
            )

        # Estimate normals
        pc.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=self.voxel_size * 4, max_nn=30
        ))
        pc.orient_normals_consistent_tangent_plane(k=15)

        # Poisson reconstruction
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pc, depth=self.poisson_depth
        )

        # Remove low-density vertices (cleanup)
        densities = np.asarray(densities)
        if len(densities) > 0:
            threshold = np.quantile(densities, 0.05)
            vertices_to_remove = densities < threshold
            mesh.remove_vertices_by_mask(vertices_to_remove)

        self._mesh = mesh

    def extract_pointcloud(self) -> o3d.geometry.PointCloud:
        if self._mesh is None:
            self._build_mesh()
        if self._mesh is not None and len(self._mesh.vertices) > 0:
            return self._mesh.sample_points_uniformly(
                number_of_points=min(500000, max(10000, len(self._mesh.vertices)))
            )
        # Fallback to raw point cloud
        if len(self._accumulated.points) > 0:
            return self._accumulated.voxel_down_sample(voxel_size=self.voxel_size)
        return o3d.geometry.PointCloud()

    def extract_mesh(self) -> o3d.geometry.TriangleMesh | None:
        if self._mesh is None:
            self._build_mesh()
        return self._mesh
