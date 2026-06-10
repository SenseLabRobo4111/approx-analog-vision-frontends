"""Registry of 3D mapping algorithms."""

from __future__ import annotations

import importlib
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from approx_nav.mapping.base import BaseMapper

AVAILABLE_MAP_ALGORITHMS: dict[str, tuple[str, str]] = {
    "tsdf_fusion": ("approx_nav.mapping.algorithms.tsdf_fusion", "TSDFFusionMapper"),
    "octomap": ("approx_nav.mapping.algorithms.octomap", "OctoMapMapper"),
    "pointcloud": ("approx_nav.mapping.algorithms.pointcloud", "PointCloudMapper"),
    "surfel": ("approx_nav.mapping.algorithms.surfel", "SurfelMapper"),
    "elevation": ("approx_nav.mapping.algorithms.elevation", "ElevationMapper"),
    "voxel_color": ("approx_nav.mapping.algorithms.voxel_color", "VoxelColorGridMapper"),
    "neural_implicit": ("approx_nav.mapping.algorithms.neural_implicit", "NeuralImplicitMapper"),
    "gaussian_splatting": ("approx_nav.mapping.algorithms.gaussian_splatting", "GaussianSplattingMapper"),
    "poisson_mesh": ("approx_nav.mapping.algorithms.poisson_mesh", "PoissonMeshMapper"),
    "neural_pointcloud": ("approx_nav.mapping.algorithms.neural_pointcloud", "NeuralPointCloudMapper"),
    "dense_grid": ("approx_nav.mapping.algorithms.dense_grid", "DenseGridMapper"),
    "bilateral_pcl": ("approx_nav.mapping.algorithms.bilateral_pcl", "BilateralPointCloudMapper"),
}


def build_mapper(name: str, config: dict[str, Any] | None = None) -> "BaseMapper":
    """Lazily import and instantiate a mapper by name."""
    if name not in AVAILABLE_MAP_ALGORITHMS:
        raise ValueError(
            f"Unknown mapping algorithm '{name}'. "
            f"Available: {sorted(AVAILABLE_MAP_ALGORITHMS)}"
        )
    module_path, class_name = AVAILABLE_MAP_ALGORITHMS[name]
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    return cls(config=config)
