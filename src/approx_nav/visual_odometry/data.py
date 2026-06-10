"""Visual odometry dataset: frame pairs with relative pose ground truth."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from approx_nav.perception.data import (
    normalize_variant_name,
    resolve_scene_dirs,
    resolve_variant_frames_path,
)


# ---------------------------------------------------------------------------
# Quaternion / rotation helpers (pure numpy)
# ---------------------------------------------------------------------------

def quat_to_rotmat(q_wxyz: np.ndarray) -> np.ndarray:
    """Convert quaternion (w,x,y,z) to 3x3 rotation matrix."""
    w, x, y, z = q_wxyz
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def quat_inverse(q_wxyz: np.ndarray) -> np.ndarray:
    """Inverse of unit quaternion = conjugate."""
    w, x, y, z = q_wxyz
    return np.array([w, -x, -y, -z], dtype=np.float64)


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 * q2, both (w,x,y,z)."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=np.float64)


def rotmat_to_axis_angle(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to axis-angle (3,) vector."""
    angle = np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    if angle < 1e-6:
        return np.zeros(3, dtype=np.float64)
    axis = np.array([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1],
    ], dtype=np.float64)
    axis = axis / (2.0 * np.sin(angle) + 1e-12)
    return axis * angle


def _angular_distance(q1: np.ndarray, q2: np.ndarray) -> float:
    """Geodesic angle (radians) between two quaternions."""
    dot = np.abs(np.dot(q1, q2))
    dot = min(dot, 1.0)
    return 2.0 * np.arccos(dot)


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


# ---------------------------------------------------------------------------
# Sample and dataset
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VOPairSample:
    scene_id: str
    frame_id_a: int
    frame_id_b: int
    variant_name: str
    rgb_path_a: str
    rgb_path_b: str
    rel_translation: tuple[float, float, float]
    rel_rotation_aa: tuple[float, float, float]
    distance_m: float


def build_vo_pair_samples(
    dataset_root: str | Path,
    variant_name: str | None = None,
    scene_ids: Iterable[str] | None = None,
    limit_frames_per_scene: int | None = None,
    max_pair_distance: float = 2.0,
    max_pair_angle_deg: float = 90.0,
    max_pairs_per_frame: int = 3,
) -> list[VOPairSample]:
    root = Path(dataset_root).resolve()
    normalized_variant = normalize_variant_name(variant_name)
    max_angle_rad = np.deg2rad(max_pair_angle_deg)
    samples: list[VOPairSample] = []

    for scene_dir in resolve_scene_dirs(root, scene_ids=scene_ids):
        frame_records = _load_jsonl(
            resolve_variant_frames_path(scene_dir, variant_name=normalized_variant)
        )
        if limit_frames_per_scene is not None:
            frame_records = frame_records[:limit_frames_per_scene]

        frame_root = resolve_variant_frames_path(
            scene_dir, variant_name=normalized_variant
        ).parent

        # Collect per-frame data
        frames_data: list[dict[str, Any]] = []
        for rec in frame_records:
            fid = int(rec["frame_id"])
            pos = np.array(rec["camera_position_xyz"], dtype=np.float64)
            quat = np.array(rec["camera_rotation_wxyz"], dtype=np.float64)
            rgb = str((frame_root / rec["paths"]["rgb"]).resolve())
            frames_data.append({"fid": fid, "pos": pos, "quat": quat, "rgb": rgb})

        n = len(frames_data)
        for i in range(n):
            fi = frames_data[i]
            candidates: list[tuple[float, int]] = []
            for j in range(n):
                if i == j:
                    continue
                fj = frames_data[j]
                dist = float(np.linalg.norm(fi["pos"] - fj["pos"]))
                if dist > max_pair_distance or dist < 0.05:
                    continue
                ang = _angular_distance(fi["quat"], fj["quat"])
                if ang > max_angle_rad:
                    continue
                candidates.append((dist, j))

            # Take closest pairs
            candidates.sort(key=lambda t: t[0])
            for _, j in candidates[:max_pairs_per_frame]:
                fj = frames_data[j]
                R_i = quat_to_rotmat(fi["quat"])
                t_rel = R_i.T @ (fj["pos"] - fi["pos"])
                q_rel = quat_multiply(quat_inverse(fi["quat"]), fj["quat"])
                R_rel = quat_to_rotmat(q_rel)
                aa = rotmat_to_axis_angle(R_rel)
                dist = float(np.linalg.norm(fi["pos"] - fj["pos"]))

                samples.append(VOPairSample(
                    scene_id=scene_dir.name,
                    frame_id_a=fi["fid"],
                    frame_id_b=fj["fid"],
                    variant_name=normalized_variant,
                    rgb_path_a=fi["rgb"],
                    rgb_path_b=fj["rgb"],
                    rel_translation=tuple(t_rel.astype(np.float32).tolist()),
                    rel_rotation_aa=tuple(aa.astype(np.float32).tolist()),
                    distance_m=dist,
                ))

    return samples


class VODataset(Dataset[dict[str, Any]]):
    """Dataset returning image pairs with relative pose targets."""

    def __init__(
        self,
        samples: list[VOPairSample],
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
        img_a = Image.open(sample.rgb_path_a).convert("RGB")
        img_b = Image.open(sample.rgb_path_b).convert("RGB")

        width = int(self.image_size[1])
        height = int(self.image_size[0])
        if img_a.size != (width, height):
            img_a = img_a.resize((width, height), resample=Image.Resampling.BILINEAR)
            img_b = img_b.resize((width, height), resample=Image.Resampling.BILINEAR)

        t = np.array(sample.rel_translation, dtype=np.float32)
        r = np.array(sample.rel_rotation_aa, dtype=np.float32)

        if self.augment and random.random() < 0.5:
            img_a = img_a.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            img_b = img_b.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            t[0] = -t[0]  # negate x translation
            r[1] = -r[1]  # negate y component of axis-angle
            r[2] = -r[2]  # negate z component of axis-angle

        a_np = np.asarray(img_a, dtype=np.float32) / 255.0
        b_np = np.asarray(img_b, dtype=np.float32) / 255.0

        return {
            "image_a": torch.from_numpy(np.transpose(a_np, (2, 0, 1))),
            "image_b": torch.from_numpy(np.transpose(b_np, (2, 0, 1))),
            "rel_translation": torch.from_numpy(t),
            "rel_rotation": torch.from_numpy(r),
            "scene_id": sample.scene_id,
            "frame_id_a": sample.frame_id_a,
            "frame_id_b": sample.frame_id_b,
            "variant_name": sample.variant_name,
        }
