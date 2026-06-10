from __future__ import annotations

import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import habitat_sim
import numpy as np
from habitat_sim.utils.common import quat_from_angle_axis
from habitat_sim.utils.settings import default_sim_settings, make_cfg
from PIL import Image
from tqdm import tqdm

from approx_nav.habitat.sampling import largest_island_index
from approx_nav.utils.io import ensure_dir, resolve_path, write_json, write_jsonl


@dataclass(frozen=True)
class SampledEpisode:
    start_position: np.ndarray
    goal_position: np.ndarray
    geodesic_distance_m: float
    island_index: int
    reference_positions: tuple[np.ndarray, ...]
    reference_yaws_deg: tuple[float, ...]


def _vector_to_list(vector: Any) -> list[float]:
    return [float(value) for value in np.asarray(vector).tolist()]


def _quat_to_wxyz(quaternion: Any) -> list[float]:
    return [
        float(quaternion.real),
        float(quaternion.imag[0]),
        float(quaternion.imag[1]),
        float(quaternion.imag[2]),
    ]


def _compute_intrinsics(width: int, height: int, hfov_deg: float) -> dict[str, float]:
    hfov_rad = math.radians(hfov_deg)
    vfov_rad = 2.0 * math.atan((height / width) * math.tan(hfov_rad / 2.0))
    fx = 0.5 * width / math.tan(hfov_rad / 2.0)
    fy = 0.5 * height / math.tan(vfov_rad / 2.0)
    return {
        "fx": float(fx),
        "fy": float(fy),
        "cx": float((width - 1) / 2.0),
        "cy": float((height - 1) / 2.0),
        "hfov_deg": float(hfov_deg),
        "vfov_deg": float(math.degrees(vfov_rad)),
        "width": int(width),
        "height": int(height),
    }


def _build_simulator_config(config: Mapping[str, Any]) -> habitat_sim.Configuration:
    dataset_cfg = config["dataset"]
    camera_cfg = config["camera"]
    sampling_cfg = config["sampling"]

    sim_settings = default_sim_settings.copy()
    sim_settings.update(
        {
            "scene_dataset_config_file": str(dataset_cfg["scene_dataset_config_file"]),
            "scene": dataset_cfg["scene_id"],
            "width": int(camera_cfg["width"]),
            "height": int(camera_cfg["height"]),
            "hfov": float(camera_cfg["hfov_deg"]),
            "sensor_height": float(camera_cfg["sensor_height_m"]),
            "seed": int(sampling_cfg["seed"]),
            "default_agent": 0,
            "default_agent_navmesh": True,
            "color_sensor": True,
            "depth_sensor": True,
            "semantic_sensor": True,
            "enable_physics": False,
        }
    )

    habitat_config = make_cfg(sim_settings)
    habitat_config.sim_cfg.load_semantic_mesh = True
    habitat_config.sim_cfg.enable_physics = False
    habitat_config.sim_cfg.random_seed = int(sampling_cfg["seed"])
    return habitat_config


def _prepare_scene_output_root(scene_output_root: Path, overwrite: bool) -> None:
    if scene_output_root.exists() and overwrite:
        shutil.rmtree(scene_output_root)
    if scene_output_root.exists() and any(scene_output_root.iterdir()):
        raise FileExistsError(
            f"Output directory already exists and is not empty: {scene_output_root}. "
            "Set output.overwrite=true to regenerate it."
        )
    ensure_dir(scene_output_root)


def _sample_path_endpoints(
    pathfinder: habitat_sim.nav.PathFinder,
    *,
    island_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    start = np.asarray(
        pathfinder.get_random_navigable_point(max_tries=50, island_index=island_index),
        dtype=np.float32,
    )
    goal = np.asarray(
        pathfinder.get_random_navigable_point(max_tries=50, island_index=island_index),
        dtype=np.float32,
    )
    return start, goal


def _densify_polyline(points: Sequence[Any], step_size_m: float) -> tuple[np.ndarray, ...]:
    waypoints = [np.asarray(point, dtype=np.float32) for point in points]
    if not waypoints:
        return tuple()
    if len(waypoints) == 1:
        return (waypoints[0],)
    if step_size_m <= 0.0:
        raise ValueError("step_size_m must be strictly positive.")

    segment_lengths = [float(np.linalg.norm(point_b - point_a)) for point_a, point_b in zip(waypoints[:-1], waypoints[1:], strict=True)]
    total_length = float(sum(segment_lengths))
    if total_length <= 1e-6:
        return (waypoints[0], waypoints[-1])

    sample_distances = list(np.arange(0.0, total_length, step_size_m, dtype=np.float32))
    if not sample_distances or sample_distances[-1] < total_length:
        sample_distances.append(total_length)

    dense_points: list[np.ndarray] = []
    segment_index = 0
    segment_start_distance = 0.0
    for target_distance in sample_distances:
        while (
            segment_index < len(segment_lengths) - 1
            and target_distance > segment_start_distance + segment_lengths[segment_index] + 1e-6
        ):
            segment_start_distance += segment_lengths[segment_index]
            segment_index += 1

        segment_length = segment_lengths[segment_index]
        point_a = waypoints[segment_index]
        point_b = waypoints[segment_index + 1]
        if segment_length <= 1e-6:
            dense_points.append(point_b.astype(np.float32))
            continue
        interpolation = float((target_distance - segment_start_distance) / segment_length)
        interpolation = float(np.clip(interpolation, 0.0, 1.0))
        dense_points.append((point_a + (point_b - point_a) * interpolation).astype(np.float32))

    dense_points[-1] = waypoints[-1].astype(np.float32)
    deduplicated: list[np.ndarray] = [dense_points[0]]
    for point in dense_points[1:]:
        if float(np.linalg.norm(point - deduplicated[-1])) > 1e-4:
            deduplicated.append(point)
    if len(deduplicated) == 1:
        deduplicated.append(waypoints[-1].astype(np.float32))
    return tuple(deduplicated)


def _yaw_from_forward_delta(delta: np.ndarray) -> float:
    delta = np.asarray(delta, dtype=np.float32)
    horizontal = np.array([float(delta[0]), float(delta[2])], dtype=np.float32)
    if float(np.linalg.norm(horizontal)) <= 1e-6:
        return 0.0
    return float(math.degrees(math.atan2(float(horizontal[0]), float(-horizontal[1]))))


def _compute_reference_yaws(reference_positions: Sequence[np.ndarray]) -> tuple[float, ...]:
    if len(reference_positions) < 2:
        return (0.0,)

    yaws: list[float] = []
    for index, position in enumerate(reference_positions):
        if index + 1 < len(reference_positions):
            delta = np.asarray(reference_positions[index + 1]) - np.asarray(position)
        else:
            delta = np.asarray(position) - np.asarray(reference_positions[index - 1])
        yaws.append(_yaw_from_forward_delta(delta))
    return tuple(yaws)


def _path_cumulative_distances(reference_positions: Sequence[np.ndarray]) -> list[float]:
    distances = [0.0]
    for point_a, point_b in zip(reference_positions[:-1], reference_positions[1:], strict=True):
        distances.append(distances[-1] + float(np.linalg.norm(np.asarray(point_b) - np.asarray(point_a))))
    return distances


def sample_navigation_episodes(
    pathfinder: habitat_sim.nav.PathFinder,
    *,
    num_episodes: int,
    min_geodesic_distance_m: float,
    max_geodesic_distance_m: float,
    reference_path_step_m: float,
    max_sampling_attempts: int,
    island_index: int = -1,
    seed: int = 0,
) -> list[SampledEpisode]:
    if num_episodes <= 0:
        raise ValueError("num_episodes must be positive.")
    if min_geodesic_distance_m <= 0.0:
        raise ValueError("min_geodesic_distance_m must be positive.")
    if max_geodesic_distance_m < min_geodesic_distance_m:
        raise ValueError("max_geodesic_distance_m must be >= min_geodesic_distance_m.")

    pathfinder.seed(seed)
    sampled_episodes: list[SampledEpisode] = []
    attempts = 0

    while len(sampled_episodes) < num_episodes and attempts < max_sampling_attempts:
        attempts += 1
        start, goal = _sample_path_endpoints(pathfinder, island_index=island_index)
        if start.shape != (3,) or goal.shape != (3,):
            continue
        if not np.all(np.isfinite(start)) or not np.all(np.isfinite(goal)):
            continue

        shortest_path = habitat_sim.ShortestPath()
        shortest_path.requested_start = start
        shortest_path.requested_end = goal
        if not pathfinder.find_path(shortest_path):
            continue

        geodesic_distance = float(shortest_path.geodesic_distance)
        if not np.isfinite(geodesic_distance):
            continue
        if geodesic_distance < float(min_geodesic_distance_m) or geodesic_distance > float(max_geodesic_distance_m):
            continue

        reference_positions = _densify_polyline(shortest_path.points, step_size_m=reference_path_step_m)
        if len(reference_positions) < 2:
            continue
        reference_yaws = _compute_reference_yaws(reference_positions)
        sampled_episodes.append(
            SampledEpisode(
                start_position=start.astype(np.float32),
                goal_position=goal.astype(np.float32),
                geodesic_distance_m=geodesic_distance,
                island_index=int(pathfinder.get_island(start)),
                reference_positions=reference_positions,
                reference_yaws_deg=reference_yaws,
            )
        )

    return sampled_episodes


def generate_episode_dataset(
    config: Mapping[str, Any],
    *,
    base_dir: str | Path | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    dataset_cfg = dict(config["dataset"])
    sampling_cfg = dict(config["sampling"])
    output_cfg = dict(config["output"])
    camera_cfg = dict(config["camera"])

    dataset_cfg["scene_dataset_config_file"] = str(
        resolve_path(dataset_cfg["scene_dataset_config_file"], base_dir)
    )
    scene_output_root = resolve_path(output_cfg["dataset_root"], base_dir) / dataset_cfg["scene_id"]
    _prepare_scene_output_root(scene_output_root, overwrite=bool(output_cfg.get("overwrite", False)))

    run_config = {
        "dataset": dataset_cfg,
        "camera": camera_cfg,
        "sampling": sampling_cfg,
        "output": output_cfg,
    }
    intrinsics = _compute_intrinsics(
        width=int(camera_cfg["width"]),
        height=int(camera_cfg["height"]),
        hfov_deg=float(camera_cfg["hfov_deg"]),
    )

    simulator = habitat_sim.Simulator(_build_simulator_config(run_config))
    try:
        if not simulator.pathfinder.is_loaded:
            raise RuntimeError(
                "Habitat loaded the scene, but no navmesh was available. "
                "ReplicaCAD scenes should include navmesh support."
            )

        island_index = -1
        if bool(sampling_cfg.get("largest_island_only", True)):
            island_index = largest_island_index(simulator.pathfinder)

        sampled_episodes = sample_navigation_episodes(
            simulator.pathfinder,
            num_episodes=int(sampling_cfg["num_episodes"]),
            min_geodesic_distance_m=float(sampling_cfg["min_geodesic_distance_m"]),
            max_geodesic_distance_m=float(sampling_cfg["max_geodesic_distance_m"]),
            reference_path_step_m=float(sampling_cfg["reference_path_step_m"]),
            max_sampling_attempts=int(sampling_cfg["max_sampling_attempts"]),
            island_index=island_index,
            seed=int(sampling_cfg["seed"]),
        )
        if not sampled_episodes:
            raise RuntimeError("Failed to sample any valid continuous navigation episodes.")

        agent = simulator.initialize_agent(0)
        episodes_manifest: list[dict[str, Any]] = []
        total_reference_frames = 0

        for episode_index, episode in enumerate(tqdm(sampled_episodes, desc="Exporting episodes")):
            episode_id = f"episode_{episode_index:06d}"
            episode_root = ensure_dir(scene_output_root / episode_id)
            rgb_dir = ensure_dir(episode_root / "rgb")
            depth_dir = ensure_dir(episode_root / "depth")
            semantic_dir = ensure_dir(episode_root / "semantic")

            cumulative_distances = _path_cumulative_distances(episode.reference_positions)
            total_reference_frames += len(episode.reference_positions)

            frame_records: list[dict[str, Any]] = []
            for frame_index, (position, yaw_deg) in enumerate(
                zip(episode.reference_positions, episode.reference_yaws_deg, strict=True)
            ):
                agent_state = habitat_sim.AgentState()
                agent_state.position = position
                agent_state.rotation = quat_from_angle_axis(
                    math.radians(float(yaw_deg)),
                    np.array([0.0, 1.0, 0.0], dtype=np.float32),
                )
                agent.set_state(
                    agent_state,
                    reset_sensors=True,
                    infer_sensor_states=True,
                    is_initial=False,
                )

                observations = simulator.get_sensor_observations()
                rgb = np.asarray(observations["color_sensor"], dtype=np.uint8)[..., :3]
                depth = np.asarray(observations["depth_sensor"], dtype=np.float32)
                semantic = np.asarray(observations["semantic_sensor"], dtype=np.int32)

                rgb_relpath = Path("rgb") / f"{frame_index:06d}.png"
                depth_relpath = Path("depth") / f"{frame_index:06d}.npy"
                semantic_relpath = Path("semantic") / f"{frame_index:06d}.npy"
                Image.fromarray(rgb).save(episode_root / rgb_relpath)
                np.save(episode_root / depth_relpath, depth)
                np.save(episode_root / semantic_relpath, semantic)

                current_state = agent.get_state()
                camera_state = current_state.sensor_states["color_sensor"]
                remaining_distance_m = float(cumulative_distances[-1] - cumulative_distances[frame_index])
                frame_records.append(
                    {
                        "episode_id": episode_id,
                        "frame_id": frame_index,
                        "scene_id": dataset_cfg["scene_id"],
                        "island_index": int(episode.island_index),
                        "yaw_deg": float(yaw_deg),
                        "teacher_progress_m": float(cumulative_distances[frame_index]),
                        "distance_to_goal_m": remaining_distance_m,
                        "paths": {
                            "rgb": str(rgb_relpath),
                            "depth": str(depth_relpath),
                            "semantic": str(semantic_relpath),
                        },
                        "agent_position_xyz": _vector_to_list(current_state.position),
                        "agent_rotation_wxyz": _quat_to_wxyz(current_state.rotation),
                        "camera_position_xyz": _vector_to_list(camera_state.position),
                        "camera_rotation_wxyz": _quat_to_wxyz(camera_state.rotation),
                    }
                )

            episode_info = {
                "episode_id": episode_id,
                "episode_index": int(episode_index),
                "scene_id": dataset_cfg["scene_id"],
                "scene_dataset_config_file": dataset_cfg["scene_dataset_config_file"],
                "dataset_name": dataset_cfg.get("dataset_name", "unknown"),
                "camera": camera_cfg,
                "intrinsics": intrinsics,
                "sampling": {
                    **sampling_cfg,
                    "largest_island_index": island_index,
                },
                "start_position_xyz": _vector_to_list(episode.start_position),
                "goal_position_xyz": _vector_to_list(episode.goal_position),
                "start_yaw_deg": float(episode.reference_yaws_deg[0]),
                "goal_yaw_deg": float(episode.reference_yaws_deg[-1]),
                "geodesic_distance_m": float(episode.geodesic_distance_m),
                "reference_path_step_m": float(sampling_cfg["reference_path_step_m"]),
                "num_reference_frames": int(len(frame_records)),
                "reference_path_points_xyz": [_vector_to_list(position) for position in episode.reference_positions],
                "reference_path_yaws_deg": [float(yaw_deg) for yaw_deg in episode.reference_yaws_deg],
                "reference_path_cumulative_distance_m": [float(value) for value in cumulative_distances],
            }
            write_json(episode_root / "episode_info.json", episode_info)
            write_jsonl(episode_root / "frames.jsonl", frame_records)

            episodes_manifest.append(
                {
                    "episode_id": episode_id,
                    "scene_id": dataset_cfg["scene_id"],
                    "island_index": int(episode.island_index),
                    "geodesic_distance_m": float(episode.geodesic_distance_m),
                    "num_reference_frames": int(len(frame_records)),
                    "episode_info_path": str((Path(episode_id) / "episode_info.json").as_posix()),
                    "frames_path": str((Path(episode_id) / "frames.jsonl").as_posix()),
                }
            )

        write_jsonl(scene_output_root / "episodes.jsonl", episodes_manifest)
        scene_summary = {
            "config_path": None if config_path is None else str(Path(config_path)),
            "scene_dataset_config_file": dataset_cfg["scene_dataset_config_file"],
            "scene_id": dataset_cfg["scene_id"],
            "dataset_name": dataset_cfg.get("dataset_name", "unknown"),
            "camera": camera_cfg,
            "sampling": {
                **sampling_cfg,
                "largest_island_index": island_index,
                "num_generated": len(sampled_episodes),
                "num_reference_frames": int(total_reference_frames),
            },
            "intrinsics": intrinsics,
            "output_dir": str(scene_output_root),
            "assumptions": [
                "Each episode stores a continuous shortest-path teacher trajectory sampled on the navmesh.",
                "Reference frames are generated by replaying the teacher trajectory inside Habitat-Sim.",
                "The exported trajectory is continuous in pose order and can be used for sequential navigation experiments.",
            ],
        }
        write_json(scene_output_root / "scene_summary.json", scene_summary)
        write_json(scene_output_root / "run_config.json", run_config)
    finally:
        simulator.close()

    return {
        "output_dir": str(scene_output_root),
        "scene_id": dataset_cfg["scene_id"],
        "num_episodes_requested": int(sampling_cfg["num_episodes"]),
        "num_episodes_generated": len(sampled_episodes),
        "num_reference_frames": int(total_reference_frames),
    }
