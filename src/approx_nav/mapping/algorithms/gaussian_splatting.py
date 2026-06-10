"""Simplified 3D Gaussian Splatting mapper.

Initialises Gaussians from depth back-projection, then optimises
colour and opacity against input RGB frames. Pure PyTorch.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

try:
    import open3d as o3d
except ImportError:
    o3d = None  # type: ignore[assignment]

from approx_nav.mapping.base import BaseMapper


class GaussianSplattingMapper(BaseMapper):
    name = "gaussian_splatting"
    requires_gpu = True
    produces_color = True

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.num_iterations: int = self.config.get("num_iterations", 1000)
        self.lr_color: float = self.config.get("lr_color", 0.01)
        self.lr_opacity: float = self.config.get("lr_opacity", 0.05)
        self.max_depth: float = self.config.get("max_depth", 5.0)
        self.min_depth: float = self.config.get("min_depth", 0.1)
        self.voxel_init: float = self.config.get("voxel_init", 0.03)
        self.max_gaussians: int = self.config.get("max_gaussians", 200000)

        self._points: list[np.ndarray] = []
        self._colors: list[np.ndarray] = []
        self._frames: list[dict] = []
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Optimised parameters
        self._positions: torch.Tensor | None = None
        self._opt_colors: torch.Tensor | None = None
        self._opacities: torch.Tensor | None = None

    def reset(self) -> None:
        self._points = []
        self._colors = []
        self._frames = []
        self._positions = None
        self._opt_colors = None
        self._opacities = None
        self._total_time = 0.0
        self._peak_memory_mb = 0.0
        self._frame_count = 0
        torch.cuda.empty_cache()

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

        # Subsample
        step = 4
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
        colors = rgb_sub.astype(np.float32)[valid] / 255.0

        self._points.append(pts_world.astype(np.float32))
        self._colors.append(colors)

        # Store frame for optimisation
        self._frames.append({
            "rgb": rgb.astype(np.float32) / 255.0,
            "depth": depth.copy(),
            "pose": pose.copy(),
            "intrinsics": dict(intrinsics),
        })

        self._tock()

    def _initialise_gaussians(self) -> None:
        """Initialise Gaussian positions and colours from accumulated points."""
        all_pts = np.concatenate(self._points, axis=0)
        all_cols = np.concatenate(self._colors, axis=0)

        # Voxel downsample to limit count
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(all_pts.astype(np.float64))
        pc.colors = o3d.utility.Vector3dVector(np.clip(all_cols.astype(np.float64), 0, 1))
        pc = pc.voxel_down_sample(voxel_size=self.voxel_init)

        pts = np.asarray(pc.points).astype(np.float32)
        cols = np.asarray(pc.colors).astype(np.float32)

        if len(pts) > self.max_gaussians:
            idx = np.random.choice(len(pts), self.max_gaussians, replace=False)
            pts = pts[idx]
            cols = cols[idx]

        self._positions = torch.from_numpy(pts).to(self._device)
        self._opt_colors = torch.from_numpy(cols).to(self._device).requires_grad_(True)
        self._opacities = torch.ones(len(pts), device=self._device).requires_grad_(True)

    def _optimise(self) -> None:
        """Optimise Gaussian colours and opacities via differentiable rendering."""
        if self._positions is None:
            self._initialise_gaussians()
        if self._positions is None or len(self._positions) == 0:
            return

        optimizer = torch.optim.Adam([
            {"params": [self._opt_colors], "lr": self.lr_color},
            {"params": [self._opacities], "lr": self.lr_opacity},
        ])

        num_frames = len(self._frames)
        for iteration in range(self.num_iterations):
            # Pick a random frame
            fi = iteration % num_frames
            frame = self._frames[fi]
            gt_rgb = torch.from_numpy(frame["rgb"]).to(self._device)
            pose = frame["pose"]
            intr = frame["intrinsics"]

            H, W = int(intr["height"]), int(intr["width"])
            fx, fy = intr["fx"], intr["fy"]
            cx, cy = intr["cx"], intr["cy"]

            # Project Gaussians to image plane
            extrinsic = np.linalg.inv(pose)
            R_cw = torch.from_numpy(extrinsic[:3, :3].astype(np.float32)).to(self._device)
            t_cw = torch.from_numpy(extrinsic[:3, 3].astype(np.float32)).to(self._device)

            pts_cam = (R_cw @ self._positions.T).T + t_cw
            z = pts_cam[:, 2]
            valid_mask = z > 0.1

            u_proj = (pts_cam[:, 0] / z * fx + cx)
            v_proj = (pts_cam[:, 1] / z * fy + cy)

            in_bounds = valid_mask & (u_proj >= 0) & (u_proj < W) & (v_proj >= 0) & (v_proj < H)
            if in_bounds.sum() < 10:
                continue

            u_int = u_proj[in_bounds].long()
            v_int = v_proj[in_bounds].long()

            # Simple rendering: compare projected Gaussian colours with GT
            colors = torch.sigmoid(self._opt_colors[in_bounds])
            opacities = torch.sigmoid(self._opacities[in_bounds])

            gt_pixels = gt_rgb[v_int, u_int]
            weighted_colors = colors * opacities.unsqueeze(-1)

            loss = F.mse_loss(weighted_colors, gt_pixels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        self._track_gpu_memory()

    def extract_pointcloud(self) -> "o3d.geometry.PointCloud":
        if self._opt_colors is None:
            self._optimise()
        if self._positions is None:
            return o3d.geometry.PointCloud()

        return self._extract_pc_no_grad()

    @torch.no_grad()
    def _extract_pc_no_grad(self) -> "o3d.geometry.PointCloud":
        pts = self._positions.cpu().numpy().astype(np.float64)
        colors = torch.sigmoid(self._opt_colors).cpu().numpy().astype(np.float64)
        colors = np.clip(colors, 0, 1)

        # Filter by opacity
        opacities = torch.sigmoid(self._opacities).cpu().numpy()
        mask = opacities > 0.3
        pts = pts[mask]
        colors = colors[mask]

        pc = o3d.geometry.PointCloud()
        if len(pts) > 0:
            pc.points = o3d.utility.Vector3dVector(pts)
            pc.colors = o3d.utility.Vector3dVector(colors)
        return pc
