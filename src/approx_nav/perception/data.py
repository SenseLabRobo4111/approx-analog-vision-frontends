from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def normalize_variant_name(variant_name: str | None) -> str:
    if variant_name is None:
        return "clean"
    normalized = variant_name.strip().lower()
    if normalized in {"", "clean", "rgb", "source", "original"}:
        return "clean"
    return normalized


def resolve_scene_dirs(
    dataset_root: str | Path,
    scene_ids: Iterable[str] | None = None,
) -> list[Path]:
    root = Path(dataset_root).resolve()
    candidates = [
        path
        for path in sorted(root.iterdir())
        if path.is_dir() and (path / "frames.jsonl").exists() and (path / "free_space" / "labels.jsonl").exists()
    ]
    if scene_ids is None:
        return candidates

    requested = {scene_id.strip() for scene_id in scene_ids if scene_id.strip()}
    return [path for path in candidates if path.name in requested]


def resolve_variant_frames_path(scene_dir: str | Path, variant_name: str | None = None) -> Path:
    scene_path = Path(scene_dir).resolve()
    normalized_variant = normalize_variant_name(variant_name)
    if normalized_variant == "clean":
        return scene_path / "frames.jsonl"
    return scene_path / "approx_frontend" / normalized_variant / "frames.jsonl"


@dataclass(frozen=True)
class FreeSpaceSample:
    scene_id: str
    frame_id: int
    variant_name: str
    rgb_path: str
    mask_path: str
    free_pixel_count: int
    pixel_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "frame_id": self.frame_id,
            "variant_name": self.variant_name,
            "rgb_path": self.rgb_path,
            "mask_path": self.mask_path,
            "free_pixel_count": self.free_pixel_count,
            "pixel_count": self.pixel_count,
        }


def build_samples(
    dataset_root: str | Path,
    variant_name: str | None = None,
    scene_ids: Iterable[str] | None = None,
    limit_frames_per_scene: int | None = None,
) -> list[FreeSpaceSample]:
    root = Path(dataset_root).resolve()
    normalized_variant = normalize_variant_name(variant_name)
    samples: list[FreeSpaceSample] = []

    for scene_dir in resolve_scene_dirs(root, scene_ids=scene_ids):
        frame_records = _load_jsonl(resolve_variant_frames_path(scene_dir, variant_name=normalized_variant))
        label_root = scene_dir / "free_space"
        label_records = {
            int(item["frame_id"]): item for item in _load_jsonl(label_root / "labels.jsonl")
        }
        if limit_frames_per_scene is not None:
            frame_records = frame_records[:limit_frames_per_scene]

        frame_root = resolve_variant_frames_path(scene_dir, variant_name=normalized_variant).parent
        for frame_record in frame_records:
            frame_id = int(frame_record["frame_id"])
            label_record = label_records.get(frame_id)
            if label_record is None:
                raise KeyError(f"Scene {scene_dir.name} is missing a free-space label for frame {frame_id}.")

            rgb_path = (frame_root / frame_record["paths"]["rgb"]).resolve()
            mask_path = (label_root / label_record["mask_path"]).resolve()
            samples.append(
                FreeSpaceSample(
                    scene_id=scene_dir.name,
                    frame_id=frame_id,
                    variant_name=normalized_variant,
                    rgb_path=str(rgb_path),
                    mask_path=str(mask_path),
                    free_pixel_count=int(label_record["free_pixel_count"]),
                    pixel_count=int(label_record["pixel_count"]),
                )
            )

    return samples


def summarize_sample_balance(samples: Iterable[FreeSpaceSample]) -> dict[str, float]:
    total_pixels = 0
    total_positive = 0
    num_samples = 0

    for sample in samples:
        total_pixels += sample.pixel_count
        total_positive += sample.free_pixel_count
        num_samples += 1

    positive_ratio = float(total_positive / total_pixels if total_pixels else 0.0)
    negative_ratio = float(1.0 - positive_ratio)
    pos_weight = float((total_pixels - total_positive) / max(total_positive, 1))
    return {
        "num_samples": float(num_samples),
        "total_pixels": float(total_pixels),
        "positive_pixels": float(total_positive),
        "positive_ratio": positive_ratio,
        "negative_ratio": negative_ratio,
        "recommended_pos_weight": pos_weight,
    }


def split_scene_ids(
    scene_ids: Iterable[str],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 7,
) -> dict[str, list[str]]:
    scene_list = sorted({scene_id.strip() for scene_id in scene_ids if scene_id.strip()})
    if not scene_list:
        raise ValueError("At least one scene id is required to build a split.")
    if not (0.0 < train_ratio < 1.0):
        raise ValueError("train_ratio must be in (0, 1).")
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError("val_ratio must be in [0, 1).")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be < 1.0.")

    ordered = sorted(
        scene_list,
        key=lambda scene_id: hashlib.sha256(f"{seed}:{scene_id}".encode("utf-8")).hexdigest(),
    )
    total = len(ordered)
    if total == 1:
        return {"train": ordered, "val": [], "test": []}
    if total == 2:
        return {"train": ordered[:1], "val": [], "test": ordered[1:]}

    num_val = max(1, int(round(total * val_ratio)))
    num_test = max(1, int(round(total * (1.0 - train_ratio - val_ratio))))
    num_train = total - num_val - num_test
    if num_train < 1:
        deficit = 1 - num_train
        trim_from_val = min(deficit, max(0, num_val - 1))
        num_val -= trim_from_val
        deficit -= trim_from_val
        trim_from_test = min(deficit, max(0, num_test - 1))
        num_test -= trim_from_test
        num_train = total - num_val - num_test

    train_scene_ids = ordered[:num_train]
    val_scene_ids = ordered[num_train : num_train + num_val]
    test_scene_ids = ordered[num_train + num_val :]
    return {
        "train": train_scene_ids,
        "val": val_scene_ids,
        "test": test_scene_ids,
    }


class FreeSpaceSegmentationDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        samples: list[FreeSpaceSample],
        image_size: tuple[int, int],
        augment: bool = False,
    ) -> None:
        if not samples:
            raise ValueError("The dataset requires at least one sample.")
        self.samples = samples
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        image = Image.open(sample.rgb_path).convert("RGB")
        mask = Image.open(sample.mask_path).convert("L")

        width = int(self.image_size[1])
        height = int(self.image_size[0])
        if image.size != (width, height):
            image = image.resize((width, height), resample=Image.Resampling.BILINEAR)
            mask = mask.resize((width, height), resample=Image.Resampling.NEAREST)

        if self.augment and random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        image_np = np.asarray(image, dtype=np.float32) / 255.0
        mask_np = (np.asarray(mask, dtype=np.uint8) >= 128).astype(np.float32)

        image_tensor = torch.from_numpy(np.transpose(image_np, (2, 0, 1)))
        mask_tensor = torch.from_numpy(mask_np[None, ...])
        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "scene_id": sample.scene_id,
            "frame_id": sample.frame_id,
            "variant_name": sample.variant_name,
        }


def estimate_epoch_steps(num_samples: int, batch_size: int) -> int:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    return int(math.ceil(num_samples / batch_size))
