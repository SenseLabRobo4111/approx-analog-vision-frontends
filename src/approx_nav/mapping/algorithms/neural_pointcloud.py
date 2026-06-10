"""Neural Point Cloud mapper — per-point learned features + colour MLP.

Accumulates a point cloud from depth, attaches per-point learnable features,
then optimises a small MLP that predicts colour from (position, feature, view_dir).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import open3d as o3d
except ImportError:
    o3d = None  # type: ignore[assignment]

from approx_nav.mapping.base import BaseMapper


class PointColorMLP(nn.Module):
    """Small MLP: (position_embed + feature + view_dir) -> RGB."""

    def __init__(self, feature_dim: int = 32, hidden_dim: int = 64):
        super().__init__()
        # positional encoding: 3 * 2 * 4 frequencies + 3 = 27 for position
        self.pos_freq = 4
        pos_dim = 3 + 3 * 2 * self.pos_freq  # 27
        view_dim = 3
        input_dim = pos_dim + feature_dim + view_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 3),
            nn.Sigmoid(),
        )

    def positional_encode(self, x: torch.Tensor) -> torch.Tensor:
        encoded = [x]
        for freq in range(self.pos_freq):
            encoded.append(torch.sin(2.0 ** freq * torch.pi * x))
            encoded.append(torch.cos(2.0 ** freq * torch.pi * x))
        return torch.cat(encoded, dim=-1)

    def forward(self, position: torch.Tensor, feature: torch.Tensor, view_dir: torch.Tensor) -> torch.Tensor:
        pos_enc = self.positional_encode(position)
        inp = torch.cat([pos_enc, feature, view_dir], dim=-1)
        return self.net(inp)


class NeuralPointCloudMapper(BaseMapper):
    name = "neural_pointcloud"
    requires_gpu = True
    produces_color = True

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.feature_dim: int = self.config.get("feature_dim", 32)
        self.hidden_dim: int = self.config.get("hidden_dim", 64)
        self.num_iterations: int = self.config.get("num_iterations", 1000)
        self.lr: float = self.config.get("lr", 5e-4)
        self.batch_size: int = self.config.get("batch_size", 4096)
        self.max_depth: float = self.config.get("max_depth", 5.0)
        self.min_depth: float = self.config.get("min_depth", 0.1)
        self.max_points: int = self.config.get("max_points", 200000)
        self.voxel_size: float = self.config.get("voxel_size", 0.02)

        self._raw_points: list[np.ndarray] = []
        self._raw_colors: list[np.ndarray] = []
        self._frames: list[dict] = []
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._point_positions: torch.Tensor | None = None
        self._point_features: torch.Tensor | None = None
        self._mlp: PointColorMLP | None = None

    def reset(self) -> None:
        self._raw_points = []
        self._raw_colors = []
        self._frames = []
        self._point_positions = None
        self._point_features = None
        self._mlp = None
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

        self._raw_points.append(pts_world.astype(np.float32))
        self._raw_colors.append(colors)

        # Store frame for training
        self._frames.append({
            "rgb": rgb.astype(np.float32) / 255.0,
            "pose": pose.copy(),
            "intrinsics": dict(intrinsics),
        })

        self._tock()

    def _initialise_and_train(self) -> None:
        """Create point cloud, initialise features, train colour MLP."""
        if not self._raw_points:
            return

        # Merge and downsample
        all_pts = np.concatenate(self._raw_points, axis=0)
        all_cols = np.concatenate(self._raw_colors, axis=0)

        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(all_pts.astype(np.float64))
        pc.colors = o3d.utility.Vector3dVector(np.clip(all_cols.astype(np.float64), 0, 1))
        pc = pc.voxel_down_sample(voxel_size=self.voxel_size)

        pts = np.asarray(pc.points).astype(np.float32)
        init_cols = np.asarray(pc.colors).astype(np.float32)

        if len(pts) > self.max_points:
            idx = np.random.choice(len(pts), self.max_points, replace=False)
            pts = pts[idx]
            init_cols = init_cols[idx]

        # Normalise positions for network input
        pts_min = pts.min(axis=0)
        pts_max = pts.max(axis=0)
        extent = np.maximum(pts_max - pts_min, 1e-3)
        pts_norm = (pts - pts_min) / extent

        self._point_positions = torch.from_numpy(pts).to(self._device)
        pts_norm_t = torch.from_numpy(pts_norm).to(self._device)

        # Learnable per-point features
        self._point_features = torch.randn(
            len(pts), self.feature_dim, device=self._device
        ).requires_grad_(True)

        self._mlp = PointColorMLP(
            feature_dim=self.feature_dim, hidden_dim=self.hidden_dim
        ).to(self._device)

        optimizer = torch.optim.Adam(
            [self._point_features] + list(self._mlp.parameters()),
            lr=self.lr,
        )

        # Build training data: for each frame, find visible points and their GT colours
        # Precompute visibility
        training_data: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for frame in self._frames:
            pose = frame["pose"]
            intr = frame["intrinsics"]
            gt_rgb = torch.from_numpy(frame["rgb"]).to(self._device)
            H, W = int(intr["height"]), int(intr["width"])
            fx, fy = intr["fx"], intr["fy"]
            cx, cy = intr["cx"], intr["cy"]

            extrinsic = np.linalg.inv(pose)
            R_cw = torch.from_numpy(extrinsic[:3, :3].astype(np.float32)).to(self._device)
            t_cw = torch.from_numpy(extrinsic[:3, 3].astype(np.float32)).to(self._device)

            pts_cam = (R_cw @ self._point_positions.T).T + t_cw
            z = pts_cam[:, 2]
            u_proj = (pts_cam[:, 0] / z * fx + cx).long()
            v_proj = (pts_cam[:, 1] / z * fy + cy).long()

            visible = (z > 0.1) & (u_proj >= 0) & (u_proj < W) & (v_proj >= 0) & (v_proj < H)
            if visible.sum() < 10:
                continue

            vis_idx = torch.where(visible)[0]
            gt_colors = gt_rgb[v_proj[vis_idx], u_proj[vis_idx]]

            # View direction (camera origin in world coords)
            cam_pos = torch.from_numpy(pose[:3, 3].astype(np.float32)).to(self._device)
            view_dirs = cam_pos.unsqueeze(0) - self._point_positions[vis_idx]
            view_dirs = F.normalize(view_dirs, dim=-1)

            training_data.append((vis_idx, gt_colors, view_dirs))

        if not training_data:
            return

        # Training loop
        for iteration in range(self.num_iterations):
            fi = iteration % len(training_data)
            vis_idx, gt_colors, view_dirs = training_data[fi]

            # Subsample if too many
            if len(vis_idx) > self.batch_size:
                sel = torch.randint(0, len(vis_idx), (self.batch_size,))
                vis_idx_b = vis_idx[sel]
                gt_b = gt_colors[sel]
                vd_b = view_dirs[sel]
            else:
                vis_idx_b = vis_idx
                gt_b = gt_colors
                vd_b = view_dirs

            positions = pts_norm_t[vis_idx_b]
            features = self._point_features[vis_idx_b]

            pred_colors = self._mlp(positions, features, vd_b)
            loss = F.mse_loss(pred_colors, gt_b)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        self._track_gpu_memory()

    def extract_pointcloud(self) -> "o3d.geometry.PointCloud":
        if self._mlp is None:
            self._initialise_and_train()
        if self._point_positions is None:
            return o3d.geometry.PointCloud()

        return self._extract_pc_no_grad()

    @torch.no_grad()
    def _extract_pc_no_grad(self) -> "o3d.geometry.PointCloud":
        pts = self._point_positions.cpu().numpy().astype(np.float64)

        # Predict colours for a canonical view direction (camera at centroid)
        centroid = self._point_positions.mean(dim=0)
        view_dirs = F.normalize(centroid.unsqueeze(0) - self._point_positions, dim=-1)

        pts_min = self._point_positions.min(dim=0).values
        pts_max = self._point_positions.max(dim=0).values
        extent = torch.clamp(pts_max - pts_min, min=1e-3)
        pts_norm = (self._point_positions - pts_min) / extent

        # Predict in chunks
        colors_list = []
        chunk_size = 65536
        for i in range(0, len(pts_norm), chunk_size):
            p = pts_norm[i:i + chunk_size]
            f = self._point_features[i:i + chunk_size]
            vd = view_dirs[i:i + chunk_size]
            c = self._mlp(p, f, vd)
            colors_list.append(c.cpu().numpy())

        colors = np.clip(np.concatenate(colors_list, axis=0).astype(np.float64), 0, 1)

        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(pts)
        pc.colors = o3d.utility.Vector3dVector(colors)
        return pc
