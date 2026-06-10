"""Data loading utilities for 3D mapping experiments."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from approx_nav.perception.data import (
    normalize_variant_name,
    resolve_scene_dirs,
    resolve_variant_frames_path,
    split_scene_ids,
)

__all__ = [
    "MappingSample",
    "build_mapping_samples",
    "build_camera_extrinsic",
    "load_intrinsics",
    "quaternion_to_rotation_matrix",
    "normalize_variant_name",
    "resolve_scene_dirs",
    "split_scene_ids",
]


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


@dataclass(frozen=True)
class MappingSample:
    scene_id: str
    frame_id: int
    variant_name: str
    rgb_path: str
    depth_path: str
    camera_position_xyz: tuple[float, float, float]
    camera_rotation_wxyz: tuple[float, float, float, float]


def load_intrinsics(scene_dir: str | Path) -> dict[str, float]:
    """Load camera intrinsics from scene_info.json."""
    scene_path = Path(scene_dir).resolve()
    info_path = scene_path / "scene_info.json"
    with info_path.open("r", encoding="utf-8") as f:
        scene_info = json.load(f)
    intr = scene_info["intrinsics"]
    return {
        "fx": float(intr["fx"]),
        "fy": float(intr["fy"]),
        "cx": float(intr["cx"]),
        "cy": float(intr["cy"]),
        "width": float(intr["width"]),
        "height": float(intr["height"]),
    }


def quaternion_to_rotation_matrix(wxyz: tuple[float, float, float, float]) -> np.ndarray:
    """Convert quaternion (w, x, y, z) to 3x3 rotation matrix."""
    w, x, y, z = wxyz
    return np.array([
        [1 - 2*(y*y + z*z),   2*(x*y - w*z),       2*(x*z + w*y)],
        [2*(x*y + w*z),       1 - 2*(x*x + z*z),   2*(y*z - w*x)],
        [2*(x*z - w*y),       2*(y*z + w*x),       1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def build_camera_extrinsic(
    position_xyz: tuple[float, float, float],
    rotation_wxyz: tuple[float, float, float, float],
    opengl: bool = False,
) -> np.ndarray:
    """Build 4x4 camera-to-world transform from position + quaternion.

    Parameters
    ----------
    opengl : bool
        If True, the quaternion describes a camera in OpenGL / Habitat
        convention (Y-up, -Z forward).  A flip is applied so that the
        returned matrix works with standard OpenCV back-projection
        (+Z forward, Y down) used by Open3D and our mapping code.
        If False (default), the quaternion already uses OpenCV convention
        (e.g. TUM / ICL-NUIM ground-truth poses).
    """
    R = quaternion_to_rotation_matrix(rotation_wxyz)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = position_xyz
    if opengl:
        # Bake in OpenCV-to-OpenGL flip: negate Y and Z columns of R
        # Equivalent to T @ diag(1, -1, -1, 1)
        T[:3, 1] *= -1
        T[:3, 2] *= -1
    return T


def build_mapping_samples(
    dataset_root: str | Path,
    variant_name: str | None = None,
    scene_ids: Iterable[str] | None = None,
    limit_frames_per_scene: int | None = None,
) -> dict[str, list[MappingSample]]:
    """Return {scene_id: [samples...]} grouped by scene.

    For mapping we need all frames from a scene together (not shuffled).
    """
    root = Path(dataset_root).resolve()
    normalized_variant = normalize_variant_name(variant_name)
    result: dict[str, list[MappingSample]] = {}

    for scene_dir in resolve_scene_dirs(root, scene_ids=scene_ids):
        # Load frame metadata (always from the base frames.jsonl for poses)
        base_frames = _load_jsonl(scene_dir / "frames.jsonl")

        # Determine RGB path root based on variant
        if normalized_variant == "clean":
            rgb_root = scene_dir
        else:
            variant_frames_path = resolve_variant_frames_path(scene_dir, normalized_variant)
            rgb_root = variant_frames_path.parent

        if limit_frames_per_scene is not None:
            base_frames = base_frames[:limit_frames_per_scene]

        samples: list[MappingSample] = []
        for frame_record in base_frames:
            fid = int(frame_record["frame_id"])

            # RGB: from variant directory or clean
            if normalized_variant == "clean":
                rgb_path = scene_dir / "rgb" / f"{fid:06d}.png"
            else:
                rgb_path = rgb_root / "rgb" / f"{fid:06d}.png"

            depth_path = scene_dir / "depth" / f"{fid:06d}.npy"

            pos = tuple(frame_record["camera_position_xyz"])
            rot = tuple(frame_record["camera_rotation_wxyz"])

            samples.append(MappingSample(
                scene_id=scene_dir.name,
                frame_id=fid,
                variant_name=normalized_variant,
                rgb_path=str(rgb_path.resolve()),
                depth_path=str(depth_path.resolve()),
                camera_position_xyz=pos,  # type: ignore[arg-type]
                camera_rotation_wxyz=rot,  # type: ignore[arg-type]
            ))

        if samples:
            result[scene_dir.name] = samples

    return result


def degrade_depth(
    depth: np.ndarray,
    variant_name: str,
    scene_id: str = "",
    frame_id: int = 0,
    max_depth: float = 10.0,
) -> np.ndarray:
    """Apply approximate front-end degradation to a depth map.

    Normalises depth to [0, 1] (using max_depth), applies the same
    degradation pipeline as the RGB emulator (quantisation, read noise,
    gain, offset, clipping, FPN), then scales back to metres.

    This simulates an approximate depth sensor with the same impairments
    as the RGB front-end.
    """
    from approx_nav.frontend.emulator import (
        ApproxFrontEndEmulator,
        _frame_seed,
        config_from_variant_name,
    )

    config = config_from_variant_name(variant_name)
    if config is None:
        return depth  # clean — no degradation

    # Normalise to [0, 1]
    d = depth.astype(np.float32).copy()
    valid = np.isfinite(d) & (d > 0)
    d_norm = np.zeros_like(d)
    d_norm[valid] = np.clip(d[valid] / max_depth, 0.0, 1.0)

    # Apply gain + offset
    d_norm = d_norm * config.gain + config.offset

    # Add read noise (depth-specific seed to avoid correlation with RGB noise)
    if config.read_noise_std > 0.0:
        seed = _frame_seed(config.seed + 1000, scene_id, frame_id)
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, config.read_noise_std, size=d_norm.shape).astype(np.float32)
        d_norm = d_norm + noise

    # FPN: apply 1D column + pixel noise (depth is single-channel, so broadcast)
    if config.fpn_column_std > 0.0 or config.fpn_pixel_std > 0.0:
        from approx_nav.frontend.emulator import _fpn_scene_seed
        fpn_seed = _fpn_scene_seed(config.seed + 2000, scene_id)
        fpn_rng = np.random.default_rng(fpn_seed)
        H, W = d_norm.shape
        if config.fpn_column_std > 0.0:
            col_offsets = fpn_rng.normal(0.0, config.fpn_column_std, size=(1, W)).astype(np.float32)
            d_norm = d_norm + col_offsets
        if config.fpn_pixel_std > 0.0:
            pix_offsets = fpn_rng.normal(0.0, config.fpn_pixel_std, size=(H, W)).astype(np.float32)
            d_norm = d_norm + pix_offsets

    # Clip
    d_norm = np.clip(d_norm, config.clip_min, config.clip_max)

    # Quantise
    levels = (1 << config.quantization_bits) - 1
    d_norm = np.round(np.clip(d_norm, 0.0, 1.0) * levels) / levels

    # Scale back to metres
    d_out = d_norm * max_depth
    d_out[~valid] = 0.0
    return d_out


def load_frame_data(
    sample: MappingSample,
    degrade_depth_map: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load RGB, depth, and camera extrinsic for a single frame.

    Parameters
    ----------
    sample : MappingSample
    degrade_depth_map : bool
        If True (default), apply the same variant degradation to the depth map.
        This simulates an approximate depth sensor with matching impairments.

    Returns (rgb, depth, pose_4x4).
    """
    from PIL import Image

    rgb = np.asarray(Image.open(sample.rgb_path).convert("RGB"))
    depth = np.load(sample.depth_path).astype(np.float32)
    pose = build_camera_extrinsic(sample.camera_position_xyz, sample.camera_rotation_wxyz,
                                   opengl=True)

    if degrade_depth_map and sample.variant_name != "clean":
        depth = degrade_depth(
            depth,
            variant_name=sample.variant_name,
            scene_id=sample.scene_id,
            frame_id=sample.frame_id,
        )

    return rgb, depth, pose
