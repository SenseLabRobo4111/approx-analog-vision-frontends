from __future__ import annotations

import json
from pathlib import Path


def discover_scene_ids(scene_dataset_config_file: str | Path) -> list[str]:
    dataset_config_path = Path(scene_dataset_config_file).resolve()
    dataset_root = dataset_config_path.parent
    config = json.loads(dataset_config_path.read_text(encoding="utf-8"))

    scene_instances = config.get("scene_instances", {})
    scene_paths = scene_instances.get("paths", {})
    discovered: set[str] = set()

    for extension, relative_dirs in scene_paths.items():
        if extension != ".json":
            continue
        for relative_dir in relative_dirs:
            scene_dir = dataset_root / relative_dir
            for scene_file in scene_dir.glob("*.scene_instance.json"):
                scene_id = scene_file.stem.replace(".scene_instance", "")
                discovered.add(scene_id)

    return sorted(discovered)


def default_batch_scene_ids(scene_dataset_config_file: str | Path) -> list[str]:
    scene_ids = discover_scene_ids(scene_dataset_config_file)
    return [scene_id for scene_id in scene_ids if scene_id != "empty_stage"]
