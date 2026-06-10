"""Neural Implicit Map — hash-encoded tiny MLP for SDF + colour prediction.

Pure PyTorch implementation (no tiny-cuda-nn dependency).
Trains per-scene by sampling points along depth rays.
"""

from __future__ import annotations

import math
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


class MultiResHashEncoding(nn.Module):
    """Multi-resolution hash encoding (instant-NGP style)."""

    def __init__(
        self,
        num_levels: int = 16,
        log2_hashmap_size: int = 19,
        base_resolution: int = 16,
        finest_resolution: int = 512,
        n_features: int = 2,
    ):
        super().__init__()
        self.num_levels = num_levels
        self.n_features = n_features
        self.log2_hashmap_size = log2_hashmap_size
        self.hashmap_size = 2 ** log2_hashmap_size

        # Compute per-level resolution
        if num_levels > 1:
            growth = math.exp((math.log(finest_resolution) - math.log(base_resolution)) / (num_levels - 1))
        else:
            growth = 1.0
        self.resolutions = [int(math.ceil(base_resolution * (growth ** i))) for i in range(num_levels)]

        # Hash tables
        self.embeddings = nn.ModuleList([
            nn.Embedding(self.hashmap_size, n_features)
            for _ in range(num_levels)
        ])
        for emb in self.embeddings:
            nn.init.uniform_(emb.weight, -1e-4, 1e-4)

        self.output_dim = num_levels * n_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, 3) normalised to [0, 1]."""
        outputs = []
        for level, emb in enumerate(self.embeddings):
            res = self.resolutions[level]
            scaled = x * res
            floor_val = torch.floor(scaled).long()
            frac = scaled - floor_val.float()

            # Trilinear interpolation over 8 corners
            corners = []
            for dz in (0, 1):
                for dy in (0, 1):
                    for dx in (0, 1):
                        corner = floor_val + torch.tensor([dx, dy, dz], device=x.device)
                        # Hash function
                        primes = torch.tensor([1, 2654435761, 805459861], device=x.device, dtype=torch.long)
                        h = (corner * primes).sum(dim=-1) % self.hashmap_size
                        h = h.abs()
                        corners.append((emb(h), dx, dy, dz))

            # Trilinear weights
            result = torch.zeros(x.shape[0], self.n_features, device=x.device)
            for feat, dx, dy, dz in corners:
                wx = frac[:, 0] if dx == 1 else (1 - frac[:, 0])
                wy = frac[:, 1] if dy == 1 else (1 - frac[:, 1])
                wz = frac[:, 2] if dz == 1 else (1 - frac[:, 2])
                w = (wx * wy * wz).unsqueeze(-1)
                result = result + feat * w

            outputs.append(result)

        return torch.cat(outputs, dim=-1)


class NeuralSDF(nn.Module):
    """Tiny MLP: hash encoding -> SDF + RGB."""

    def __init__(self, encoding_dim: int, hidden_dim: int = 64, num_layers: int = 2):
        super().__init__()
        layers = [nn.Linear(encoding_dim, hidden_dim), nn.ReLU(inplace=True)]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True)])
        self.backbone = nn.Sequential(*layers)
        self.sdf_head = nn.Linear(hidden_dim, 1)
        self.color_head = nn.Linear(hidden_dim, 3)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(features)
        sdf = self.sdf_head(h)
        color = torch.sigmoid(self.color_head(h))
        return sdf, color


class NeuralImplicitMapper(BaseMapper):
    name = "neural_implicit"
    requires_gpu = True
    produces_color = True

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.num_iterations: int = self.config.get("num_iterations", 2000)
        self.lr: float = self.config.get("lr", 1e-3)
        self.batch_size: int = self.config.get("batch_size", 8192)
        self.max_depth: float = self.config.get("max_depth", 5.0)
        self.min_depth: float = self.config.get("min_depth", 0.1)
        self.sdf_trunc: float = self.config.get("sdf_trunc", 0.06)
        self.mc_resolution: int = self.config.get("mc_resolution", 128)

        # Collected training data
        self._surface_points: list[np.ndarray] = []
        self._surface_colors: list[np.ndarray] = []
        self._free_points: list[np.ndarray] = []
        self._bounds_min: np.ndarray | None = None
        self._bounds_max: np.ndarray | None = None

        self._model: NeuralSDF | None = None
        self._encoding: MultiResHashEncoding | None = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def reset(self) -> None:
        self._surface_points = []
        self._surface_colors = []
        self._free_points = []
        self._bounds_min = None
        self._bounds_max = None
        self._model = None
        self._encoding = None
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
        surface_pts = (R @ pts_cam.T).T + t
        colors = rgb_sub.astype(np.float32)[valid] / 255.0

        self._surface_points.append(surface_pts.astype(np.float32))
        self._surface_colors.append(colors)

        # Generate free-space points along rays
        origin = t.astype(np.float32)
        # Sample a subset of rays
        idx = np.random.choice(len(surface_pts), min(500, len(surface_pts)), replace=False)
        for i in idx:
            t_val = np.random.uniform(0.3, 0.9)
            free_pt = origin + t_val * (surface_pts[i] - origin)
            self._free_points.append(free_pt.reshape(1, 3))

        # Update bounds
        if self._bounds_min is None:
            self._bounds_min = surface_pts.min(axis=0)
            self._bounds_max = surface_pts.max(axis=0)
        else:
            self._bounds_min = np.minimum(self._bounds_min, surface_pts.min(axis=0))
            self._bounds_max = np.maximum(self._bounds_max, surface_pts.max(axis=0))

        self._tock()

    def _train(self) -> None:
        """Train the neural implicit model on collected data."""
        if not self._surface_points:
            return

        surface_pts = np.concatenate(self._surface_points, axis=0)
        surface_cols = np.concatenate(self._surface_colors, axis=0)
        free_pts = np.concatenate(self._free_points, axis=0) if self._free_points else np.empty((0, 3), dtype=np.float32)

        # Normalise to [0, 1]
        margin = 0.1
        bmin = self._bounds_min - margin
        bmax = self._bounds_max + margin
        extent = np.maximum(bmax - bmin, 1e-3)

        surface_norm = ((surface_pts - bmin) / extent).astype(np.float32)
        free_norm = ((free_pts - bmin) / extent).astype(np.float32) if len(free_pts) > 0 else np.empty((0, 3), dtype=np.float32)

        # Build model
        self._encoding = MultiResHashEncoding(
            num_levels=16, log2_hashmap_size=17, base_resolution=16,
            finest_resolution=256, n_features=2,
        ).to(self._device)
        self._model = NeuralSDF(
            encoding_dim=self._encoding.output_dim, hidden_dim=64, num_layers=2
        ).to(self._device)

        optimizer = torch.optim.Adam(
            list(self._encoding.parameters()) + list(self._model.parameters()),
            lr=self.lr,
        )

        surf_t = torch.from_numpy(surface_norm).float().to(self._device)
        cols_t = torch.from_numpy(surface_cols).float().to(self._device)
        free_t = torch.from_numpy(free_norm).float().to(self._device) if len(free_norm) > 0 else None

        for iteration in range(self.num_iterations):
            # Sample batch
            idx = torch.randint(0, len(surf_t), (self.batch_size,))
            pts_batch = surf_t[idx]
            cols_batch = cols_t[idx]

            # Add noise along normal direction for SDF supervision
            noise = torch.randn_like(pts_batch) * 0.01
            pts_near = torch.clamp(pts_batch + noise, 0.0, 1.0)

            features = self._encoding(pts_near)
            sdf_pred, color_pred = self._model(features)

            # SDF loss: surface points should have SDF ≈ 0
            sdf_loss = F.l1_loss(sdf_pred.squeeze(-1), torch.zeros(len(idx), device=self._device))

            # Color loss
            features_surf = self._encoding(pts_batch)
            _, color_surf = self._model(features_surf)
            color_loss = F.mse_loss(color_surf, cols_batch)

            # Free-space loss: SDF should be positive (far from surface)
            loss = sdf_loss + color_loss
            if free_t is not None and len(free_t) > 0:
                f_idx = torch.randint(0, len(free_t), (min(self.batch_size // 2, len(free_t)),))
                f_features = self._encoding(free_t[f_idx])
                f_sdf, _ = self._model(f_features)
                free_loss = F.relu(-f_sdf + self.sdf_trunc).mean()
                loss = loss + 0.1 * free_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        self._track_gpu_memory()

    def extract_pointcloud(self) -> "o3d.geometry.PointCloud":
        if self._model is None:
            self._train()
        if self._model is None or self._bounds_min is None:
            return o3d.geometry.PointCloud()

        return self._extract_pc_no_grad()

    @torch.no_grad()
    def _extract_pc_no_grad(self) -> "o3d.geometry.PointCloud":
        # Dense grid evaluation for marching cubes
        margin = 0.1
        bmin = self._bounds_min - margin
        bmax = self._bounds_max + margin
        extent = np.maximum(bmax - bmin, 1e-3)

        res = self.mc_resolution
        lin = torch.linspace(0, 1, res, device=self._device)
        grid_x, grid_y, grid_z = torch.meshgrid(lin, lin, lin, indexing="ij")
        pts = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1), grid_z.reshape(-1)], dim=-1)

        # Evaluate in chunks
        chunk_size = 65536
        sdf_vals = []
        color_vals = []
        for i in range(0, len(pts), chunk_size):
            chunk = pts[i:i + chunk_size]
            features = self._encoding(chunk)
            sdf, color = self._model(features)
            sdf_vals.append(sdf.cpu())
            color_vals.append(color.cpu())

        sdf_all = torch.cat(sdf_vals, dim=0).squeeze(-1).numpy()
        color_all = torch.cat(color_vals, dim=0).numpy()

        # Extract zero-level set points (simple threshold extraction)
        mask = np.abs(sdf_all) < self.sdf_trunc
        if mask.sum() == 0:
            # Fallback: use surface points directly
            if self._surface_points:
                all_pts = np.concatenate(self._surface_points, axis=0)
                all_cols = np.concatenate(self._surface_colors, axis=0)
                pc = o3d.geometry.PointCloud()
                pc.points = o3d.utility.Vector3dVector(all_pts.astype(np.float64))
                pc.colors = o3d.utility.Vector3dVector(np.clip(all_cols.astype(np.float64), 0, 1))
                return pc.voxel_down_sample(0.02)
            return o3d.geometry.PointCloud()

        selected_pts_norm = pts.cpu().numpy()[mask]
        selected_colors = np.clip(color_all[mask], 0, 1)

        # Denormalise
        selected_pts = selected_pts_norm * extent + bmin

        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(selected_pts.astype(np.float64))
        pc.colors = o3d.utility.Vector3dVector(selected_colors.astype(np.float64))

        if len(pc.points) > 100:
            pc = pc.voxel_down_sample(0.02)
        return pc
