from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any, Mapping

import habitat_sim
import numpy as np
from habitat_sim.utils.common import quat_from_angle_axis
from habitat_sim.utils.settings import default_sim_settings, make_cfg
from PIL import Image
from tqdm import tqdm

from approx_nav.habitat.sampling import largest_island_index, sample_navigation_poses
from approx_nav.utils.io import ensure_dir, resolve_path, write_json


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


def _safe_category_name(category: Any) -> str | None:
    if category is None:
        return None
    try:
        return str(category.name())
    except TypeError:
        return str(category.name(""))
    except Exception:
        return None


def _safe_category_index(category: Any) -> int | None:
    if category is None:
        return None
    try:
        return int(category.index())
    except Exception:
        return None


def _extract_semantic_metadata(sim: habitat_sim.Simulator) -> dict[str, Any]:
    semantic_scene = getattr(sim, "semantic_scene", None)
    if semantic_scene is None:
        return {"available": False, "objects": []}

    objects: list[dict[str, Any]] = []
    for object_index, semantic_object in enumerate(semantic_scene.objects):
        if semantic_object is None:
            continue

        category = getattr(semantic_object, "category", None)
        region = getattr(semantic_object, "region", None)
        objects.append(
            {
                "object_index": int(object_index),
                "semantic_id": int(getattr(semantic_object, "semantic_id", -1)),
                "object_id": str(getattr(semantic_object, "id", object_index)),
                "category_name": _safe_category_name(category),
                "category_index": _safe_category_index(category),
                "region_id": None if region is None else str(getattr(region, "id", "")),
            }
        )

    semantic_index_map: dict[str, int] | None = None
    raw_index_map = getattr(semantic_scene, "semantic_index_map", None)
    if raw_index_map is not None:
        try:
            semantic_index_map = {
                str(int(index)): int(object_index)
                for index, object_index in enumerate(raw_index_map)
            }
        except Exception:
            semantic_index_map = None

    return {
        "available": True,
        "num_levels": int(len(getattr(semantic_scene, "levels", []))),
        "num_regions": int(len(getattr(semantic_scene, "regions", []))),
        "num_objects": int(len(objects)),
        "objects": objects,
        "semantic_index_to_object_index": semantic_index_map,
    }


def _load_semantic_lexicon(scene_dataset_config_file: str | Path) -> dict[str, Any] | None:
    dataset_root = Path(scene_dataset_config_file).resolve().parent
    candidates = [
        dataset_root / "configs" / "ssd" / "replicaCAD_semantic_lexicon.json",
        *dataset_root.rglob("*semantic*lexicon*.json"),
    ]

    for candidate in candidates:
        if candidate.exists():
            return json.loads(candidate.read_text(encoding="utf-8"))
    return None


def _prepare_output_dirs(output_root: Path, overwrite: bool) -> dict[str, Path]:
    if output_root.exists() and overwrite:
        shutil.rmtree(output_root)

    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(
            f"Output directory already exists and is not empty: {output_root}. "
            "Set output.overwrite=true to regenerate it."
        )

    rgb_dir = ensure_dir(output_root / "rgb")
    depth_dir = ensure_dir(output_root / "depth")
    semantic_dir = ensure_dir(output_root / "semantic")
    return {"root": output_root, "rgb": rgb_dir, "depth": depth_dir, "semantic": semantic_dir}


def generate_dataset(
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
    output_root = resolve_path(output_cfg["dataset_root"], base_dir) / dataset_cfg["scene_id"]

    run_config = {
        "dataset": dataset_cfg,
        "camera": camera_cfg,
        "sampling": sampling_cfg,
        "output": output_cfg,
    }

    output_dirs = _prepare_output_dirs(output_root, overwrite=bool(output_cfg.get("overwrite", False)))
    intrinsics = _compute_intrinsics(
        width=int(camera_cfg["width"]),
        height=int(camera_cfg["height"]),
        hfov_deg=float(camera_cfg["hfov_deg"]),
    )
    semantic_lexicon = _load_semantic_lexicon(dataset_cfg["scene_dataset_config_file"])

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

        sampled_poses = sample_navigation_poses(
            simulator.pathfinder,
            num_samples=int(sampling_cfg["num_samples"]),
            min_separation_m=float(sampling_cfg["min_separation_m"]),
            max_sampling_attempts=int(sampling_cfg["max_sampling_attempts"]),
            island_index=island_index,
            seed=int(sampling_cfg["seed"]),
        )

        if not sampled_poses:
            raise RuntimeError("Failed to sample any valid navigable viewpoints.")

        agent = simulator.initialize_agent(0)

        scene_info = {
            "config_path": None if config_path is None else str(Path(config_path)),
            "scene_dataset_config_file": dataset_cfg["scene_dataset_config_file"],
            "scene_id": dataset_cfg["scene_id"],
            "dataset_name": dataset_cfg.get("dataset_name", "unknown"),
            "camera": camera_cfg,
            "sampling": {
                **sampling_cfg,
                "largest_island_index": island_index,
                "num_generated": len(sampled_poses),
            },
            "intrinsics": intrinsics,
            "semantic_metadata": _extract_semantic_metadata(simulator),
            "semantic_lexicon_num_classes": 0
            if semantic_lexicon is None
            else int(len(semantic_lexicon.get("classes", []))),
        }
        write_json(output_dirs["root"] / "scene_info.json", scene_info)
        write_json(output_dirs["root"] / "run_config.json", run_config)
        if semantic_lexicon is not None:
            write_json(output_dirs["root"] / "semantic_lexicon.json", semantic_lexicon)

        frames_path = output_dirs["root"] / "frames.jsonl"
        with frames_path.open("w", encoding="utf-8") as frames_file:
            for frame_index, sampled_pose in enumerate(tqdm(sampled_poses, desc="Exporting frames")):
                agent_state = habitat_sim.AgentState()
                agent_state.position = sampled_pose.position
                agent_state.rotation = quat_from_angle_axis(
                    math.radians(sampled_pose.yaw_deg),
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

                Image.fromarray(rgb).save(output_dirs["root"] / rgb_relpath)
                np.save(output_dirs["root"] / depth_relpath, depth)
                np.save(output_dirs["root"] / semantic_relpath, semantic)

                current_state = agent.get_state()
                camera_state = current_state.sensor_states["color_sensor"]
                frame_record = {
                    "frame_id": frame_index,
                    "scene_id": dataset_cfg["scene_id"],
                    "island_index": int(sampled_pose.island_index),
                    "yaw_deg": float(sampled_pose.yaw_deg),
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
                frames_file.write(json.dumps(frame_record))
                frames_file.write("\n")
    finally:
        simulator.close()

    return {
        "output_dir": str(output_dirs["root"]),
        "scene_id": dataset_cfg["scene_id"],
        "num_requested": int(sampling_cfg["num_samples"]),
        "num_generated": len(sampled_poses),
    }
