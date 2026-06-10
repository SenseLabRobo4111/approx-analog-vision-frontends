"""Depth estimation dataset: load RGB images with ground-truth depth maps."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from approx_nav.perception.data import (
    normalize_variant_name,
    resolve_scene_dirs,
    resolve_variant_frames_path,
)


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


@dataclass(frozen=True)
class DepthSample:
    scene_id: str
    frame_id: int
    variant_name: str
    rgb_path: str
    depth_path: str


def build_depth_samples(
    dataset_root: str | Path,
    variant_name: str | None = None,
    scene_ids: Iterable[str] | None = None,
    limit_frames_per_scene: int | None = None,
) -> list[DepthSample]:
    root = Path(dataset_root).resolve()
    normalized_variant = normalize_variant_name(variant_name)
    samples: list[DepthSample] = []

    for scene_dir in resolve_scene_dirs(root, scene_ids=scene_ids):
        frame_records = _load_jsonl(
            resolve_variant_frames_path(scene_dir, variant_name=normalized_variant)
        )
        if limit_frames_per_scene is not None:
            frame_records = frame_records[:limit_frames_per_scene]

        frame_root = resolve_variant_frames_path(
            scene_dir, variant_name=normalized_variant
        ).parent
        depth_dir = scene_dir / "depth"

        for frame_record in frame_records:
            frame_id = int(frame_record["frame_id"])
            rgb_path = (frame_root / frame_record["paths"]["rgb"]).resolve()
            depth_path = depth_dir / f"{frame_id:06d}.npy"
            if not depth_path.exists():
                continue
            samples.append(
                DepthSample(
                    scene_id=scene_dir.name,
                    frame_id=frame_id,
                    variant_name=normalized_variant,
                    rgb_path=str(rgb_path),
                    depth_path=str(depth_path),
                )
            )

    return samples


class DepthEstimationDataset(Dataset[dict[str, Any]]):
    """Dataset returning RGB images with ground-truth depth maps."""

    def __init__(
        self,
        samples: list[DepthSample],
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
        depth = np.load(sample.depth_path).astype(np.float32)

        width = int(self.image_size[1])
        height = int(self.image_size[0])

        if image.size != (width, height):
            image = image.resize((width, height), resample=Image.Resampling.BILINEAR)
        if depth.shape[:2] != (height, width):
            depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)

        do_flip = self.augment and random.random() < 0.5
        if do_flip:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            depth = np.flip(depth, axis=1).copy()

        image_np = np.asarray(image, dtype=np.float32) / 255.0
        valid_mask = (depth > 0.0).astype(np.float32)

        image_tensor = torch.from_numpy(np.transpose(image_np, (2, 0, 1)))
        depth_tensor = torch.from_numpy(depth[None, ...])
        valid_tensor = torch.from_numpy(valid_mask[None, ...])

        return {
            "image": image_tensor,
            "depth": depth_tensor,
            "valid_mask": valid_tensor,
            "scene_id": sample.scene_id,
            "frame_id": sample.frame_id,
            "variant_name": sample.variant_name,
        }
