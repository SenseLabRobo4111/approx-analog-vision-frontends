from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import habitat_sim


@dataclass(frozen=True)
class SampledPose:
    position: np.ndarray
    yaw_deg: float
    island_index: int


def largest_island_index(pathfinder: habitat_sim.nav.PathFinder) -> int:
    if not pathfinder.is_loaded:
        raise RuntimeError("PathFinder has no loaded navmesh.")
    if pathfinder.num_islands <= 0:
        raise RuntimeError("Navmesh contains no navigable islands.")

    island_areas = [pathfinder.island_area(index) for index in range(pathfinder.num_islands)]
    return int(np.argmax(island_areas))


def sample_navigation_poses(
    pathfinder: habitat_sim.nav.PathFinder,
    *,
    num_samples: int,
    min_separation_m: float,
    max_sampling_attempts: int,
    island_index: int = -1,
    seed: int = 0,
) -> list[SampledPose]:
    pathfinder.seed(seed)
    rng = np.random.default_rng(seed)

    sampled_poses: list[SampledPose] = []
    accepted_xz: list[np.ndarray] = []

    attempts = 0
    while len(sampled_poses) < num_samples and attempts < max_sampling_attempts:
        attempts += 1
        point = np.asarray(
            pathfinder.get_random_navigable_point(max_tries=50, island_index=island_index),
            dtype=np.float32,
        )

        if point.shape != (3,) or not np.all(np.isfinite(point)):
            continue

        point_xz = point[[0, 2]]
        if accepted_xz:
            distances = np.linalg.norm(np.stack(accepted_xz) - point_xz[None, :], axis=1)
            if float(np.min(distances)) < min_separation_m:
                continue

        sampled_poses.append(
            SampledPose(
                position=point,
                yaw_deg=float(rng.uniform(-180.0, 180.0)),
                island_index=int(pathfinder.get_island(point)),
            )
        )
        accepted_xz.append(point_xz)

    return sampled_poses
