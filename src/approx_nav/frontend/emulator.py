from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from approx_nav.utils.io import ensure_dir, write_json, write_jsonl

SUPPORTED_QUANTIZATION_BITS = (8, 6, 4, 3, 2)


@dataclass(frozen=True)
class ApproxFrontEndConfig:
    quantization_bits: int = 4
    read_noise_std: float = 0.0
    gain: float = 1.0
    offset: float = 0.0
    clip_min: float = 0.0
    clip_max: float = 1.0
    fpn_column_std: float = 0.0
    fpn_pixel_std: float = 0.0
    seed: int = 7

    def __post_init__(self) -> None:
        if self.quantization_bits not in SUPPORTED_QUANTIZATION_BITS:
            raise ValueError(
                f"quantization_bits must be one of {SUPPORTED_QUANTIZATION_BITS}, "
                f"got {self.quantization_bits}."
            )
        if self.read_noise_std < 0.0:
            raise ValueError("read_noise_std must be non-negative.")
        if self.gain <= 0.0:
            raise ValueError("gain must be strictly positive.")
        if not (0.0 <= self.clip_min < self.clip_max <= 1.0):
            raise ValueError("clip_min and clip_max must satisfy 0 <= clip_min < clip_max <= 1.")
        if self.fpn_column_std < 0.0:
            raise ValueError("fpn_column_std must be non-negative.")
        if self.fpn_pixel_std < 0.0:
            raise ValueError("fpn_pixel_std must be non-negative.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _slug_float(value: float) -> str:
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    if not text:
        text = "0"
    return text.replace("-", "m").replace(".", "p")


def _parse_slug_float(text: str) -> float:
    normalized = text.strip().lower()
    if not normalized:
        raise ValueError("Expected a compact float slug, got an empty string.")
    return float(normalized.replace("m", "-").replace("p", "."))


def default_variant_name(config: ApproxFrontEndConfig) -> str:
    parts = [f"q{config.quantization_bits}"]
    if config.read_noise_std > 0.0:
        parts.append(f"rn{_slug_float(config.read_noise_std)}")
    if config.gain != 1.0:
        parts.append(f"g{_slug_float(config.gain)}")
    if config.offset != 0.0:
        parts.append(f"o{_slug_float(config.offset)}")
    if config.clip_min != 0.0 or config.clip_max != 1.0:
        parts.append(f"clip{_slug_float(config.clip_min)}_{_slug_float(config.clip_max)}")
    if config.fpn_column_std > 0.0:
        parts.append(f"fpnc{_slug_float(config.fpn_column_std)}")
    if config.fpn_pixel_std > 0.0:
        parts.append(f"fpnp{_slug_float(config.fpn_pixel_std)}")
    return "_".join(parts)


def config_from_variant_name(
    variant_name: str | None,
    *,
    seed: int = 7,
) -> ApproxFrontEndConfig | None:
    if variant_name is None:
        return None

    normalized = variant_name.strip().lower()
    if normalized in {"", "clean", "rgb", "source", "original"}:
        return None

    match = re.fullmatch(
        r"q(?P<bits>\d+)"
        r"(?:_rn(?P<rn>[a-z0-9mp]+))?"
        r"(?:_g(?P<gain>[a-z0-9mp]+))?"
        r"(?:_o(?P<offset>[a-z0-9mp]+))?"
        r"(?:_clip(?P<clip_min>[a-z0-9mp]+)_(?P<clip_max>[a-z0-9mp]+))?"
        r"(?:_fpnc(?P<fpnc>[a-z0-9mp]+))?"
        r"(?:_fpnp(?P<fpnp>[a-z0-9mp]+))?",
        normalized,
    )
    if match is None:
        raise ValueError(
            f"Unsupported variant name '{variant_name}'. "
            "Expected 'clean' or a compact emulator variant like 'q4' or 'q4_rn0p01'."
        )

    return ApproxFrontEndConfig(
        quantization_bits=int(match.group("bits")),
        read_noise_std=0.0 if match.group("rn") is None else _parse_slug_float(match.group("rn")),
        gain=1.0 if match.group("gain") is None else _parse_slug_float(match.group("gain")),
        offset=0.0 if match.group("offset") is None else _parse_slug_float(match.group("offset")),
        clip_min=0.0 if match.group("clip_min") is None else _parse_slug_float(match.group("clip_min")),
        clip_max=1.0 if match.group("clip_max") is None else _parse_slug_float(match.group("clip_max")),
        fpn_column_std=0.0 if match.group("fpnc") is None else _parse_slug_float(match.group("fpnc")),
        fpn_pixel_std=0.0 if match.group("fpnp") is None else _parse_slug_float(match.group("fpnp")),
        seed=seed,
    )


def _to_float01(rgb: np.ndarray) -> np.ndarray:
    rgb_array = np.asarray(rgb)
    if rgb_array.ndim != 3 or rgb_array.shape[-1] != 3:
        raise ValueError(f"Expected HxWx3 RGB array, got {rgb_array.shape!r}.")

    if rgb_array.dtype == np.uint8:
        return rgb_array.astype(np.float32) / 255.0

    if np.issubdtype(rgb_array.dtype, np.floating):
        return np.clip(rgb_array.astype(np.float32), 0.0, 1.0)

    raise ValueError(f"Unsupported RGB dtype {rgb_array.dtype!r}; expected uint8 or float.")


def _from_float01(rgb: np.ndarray, like: np.ndarray) -> np.ndarray:
    if like.dtype == np.uint8:
        return np.clip(np.round(rgb * 255.0), 0.0, 255.0).astype(np.uint8)
    return rgb.astype(np.float32)


def quantize_normalized(rgb: np.ndarray, bits: int) -> np.ndarray:
    levels = (1 << bits) - 1
    return np.round(np.clip(rgb, 0.0, 1.0) * levels) / levels


def _frame_seed(base_seed: int, scene_id: str, frame_id: int) -> int:
    payload = f"{base_seed}:{scene_id}:{frame_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], byteorder="little", signed=False)


def _generate_fpn_pattern(
    height: int,
    width: int,
    column_std: float,
    pixel_std: float,
    scene_seed: int,
) -> np.ndarray:
    """Generate a deterministic fixed-pattern noise map for a scene.

    The FPN pattern stays constant across all frames in a scene, matching
    real sensor behaviour where column-level and pixel-level mismatches are
    fabrication artefacts that do not change over time.
    """
    rng = np.random.default_rng(scene_seed)
    pattern = np.zeros((height, width, 3), dtype=np.float32)
    if column_std > 0.0:
        col_offsets = rng.normal(0.0, column_std, size=(1, width, 3)).astype(np.float32)
        pattern += col_offsets
    if pixel_std > 0.0:
        pix_offsets = rng.normal(0.0, pixel_std, size=(height, width, 3)).astype(np.float32)
        pattern += pix_offsets
    return pattern


def _fpn_scene_seed(base_seed: int, scene_id: str) -> int:
    payload = f"fpn:{base_seed}:{scene_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], byteorder="little", signed=False)


class ApproxFrontEndEmulator:
    def __init__(self, config: ApproxFrontEndConfig) -> None:
        self.config = config
        self._fpn_cache: dict[tuple[int, int, str], np.ndarray] = {}

    @property
    def has_fpn(self) -> bool:
        return self.config.fpn_column_std > 0.0 or self.config.fpn_pixel_std > 0.0

    def _get_fpn_pattern(self, height: int, width: int, scene_id: str) -> np.ndarray:
        key = (height, width, scene_id)
        if key not in self._fpn_cache:
            seed = _fpn_scene_seed(self.config.seed, scene_id)
            self._fpn_cache[key] = _generate_fpn_pattern(
                height, width,
                self.config.fpn_column_std,
                self.config.fpn_pixel_std,
                seed,
            )
        return self._fpn_cache[key]

    def emulate(
        self,
        rgb: np.ndarray,
        rng: np.random.Generator | None = None,
        scene_id: str = "",
    ) -> np.ndarray:
        rgb_array = np.asarray(rgb)
        degraded = _to_float01(rgb_array)
        degraded = degraded * self.config.gain + self.config.offset

        if self.config.read_noise_std > 0.0:
            if rng is None:
                rng = np.random.default_rng(self.config.seed)
            degraded = degraded + rng.normal(
                loc=0.0,
                scale=self.config.read_noise_std,
                size=degraded.shape,
            ).astype(np.float32)

        if self.has_fpn:
            h, w = degraded.shape[:2]
            fpn_pattern = self._get_fpn_pattern(h, w, scene_id)
            degraded = degraded + fpn_pattern

        degraded = np.clip(degraded, self.config.clip_min, self.config.clip_max)
        degraded = quantize_normalized(degraded, bits=self.config.quantization_bits)
        return _from_float01(degraded, like=rgb_array)


def _load_frames(scene_dir: Path) -> list[dict[str, Any]]:
    frames_path = scene_dir / "frames.jsonl"
    with frames_path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def scene_output_dir(
    scene_dir: str | Path,
    variant_name: str,
    output_root: str | Path | None = None,
    output_subdir: str = "approx_frontend",
) -> Path:
    scene_path = Path(scene_dir).resolve()
    if output_root is None:
        return scene_path / output_subdir / variant_name
    return Path(output_root).resolve() / scene_path.name / variant_name


def has_existing_scene_outputs(scene_output_root: str | Path) -> bool:
    output_root = Path(scene_output_root)
    return (output_root / "frames.jsonl").exists() and (output_root / "scene_summary.json").exists()


def _relative_to_output(source_path: Path, output_root: Path) -> str:
    return os.path.relpath(source_path, output_root)


def emulate_scene_dataset(
    scene_dir: str | Path,
    config: ApproxFrontEndConfig,
    output_root: str | Path | None = None,
    output_subdir: str = "approx_frontend",
    variant_name: str | None = None,
    limit_frames: int | None = None,
) -> dict[str, Any]:
    scene_path = Path(scene_dir).resolve()
    frames = _load_frames(scene_path)
    if limit_frames is not None:
        frames = frames[:limit_frames]

    variant = default_variant_name(config) if variant_name is None else variant_name
    scene_output_root = scene_output_dir(
        scene_dir=scene_path,
        variant_name=variant,
        output_root=output_root,
        output_subdir=output_subdir,
    )
    rgb_output_dir = ensure_dir(scene_output_root / "rgb")
    emulator = ApproxFrontEndEmulator(config)

    frame_records: list[dict[str, Any]] = []
    total_mae = 0.0
    total_rmse = 0.0

    for frame in frames:
        frame_id = int(frame["frame_id"])
        rgb_source_path = scene_path / frame["paths"]["rgb"]
        depth_source_path = scene_path / frame["paths"]["depth"]
        semantic_source_path = scene_path / frame["paths"]["semantic"]

        rgb = np.asarray(Image.open(rgb_source_path).convert("RGB"))
        frame_rng = np.random.default_rng(
            _frame_seed(config.seed, str(frame.get("scene_id", scene_path.name)), frame_id)
        )
        degraded_rgb = emulator.emulate(rgb, rng=frame_rng, scene_id=str(frame.get("scene_id", scene_path.name)))

        degraded_rgb_path = rgb_output_dir / f"{frame_id:06d}.png"
        Image.fromarray(degraded_rgb, mode="RGB").save(degraded_rgb_path)

        source_float = rgb.astype(np.float32) / 255.0
        degraded_float = degraded_rgb.astype(np.float32) / 255.0
        diff = degraded_float - source_float
        mae = float(np.mean(np.abs(diff)))
        rmse = float(np.sqrt(np.mean(np.square(diff))))
        total_mae += mae
        total_rmse += rmse

        frame_record = dict(frame)
        frame_record["source_paths"] = {
            "rgb": _relative_to_output(rgb_source_path, scene_output_root),
            "depth": _relative_to_output(depth_source_path, scene_output_root),
            "semantic": _relative_to_output(semantic_source_path, scene_output_root),
        }
        frame_record["paths"] = {
            "rgb": _relative_to_output(degraded_rgb_path, scene_output_root),
            "depth": _relative_to_output(depth_source_path, scene_output_root),
            "semantic": _relative_to_output(semantic_source_path, scene_output_root),
        }
        frame_record["emulator"] = {
            "variant_name": variant,
            "quantization_bits": config.quantization_bits,
            "read_noise_std": config.read_noise_std,
            "gain": config.gain,
            "offset": config.offset,
            "clip_min": config.clip_min,
            "clip_max": config.clip_max,
            "fpn_column_std": config.fpn_column_std,
            "fpn_pixel_std": config.fpn_pixel_std,
        }
        frame_record["metrics"] = {
            "mean_abs_error": mae,
            "rmse": rmse,
        }
        frame_records.append(frame_record)

    write_jsonl(scene_output_root / "frames.jsonl", frame_records)

    scene_summary = {
        "scene_id": scene_path.name,
        "source_scene_dir": str(scene_path),
        "output_dir": str(scene_output_root),
        "variant_name": variant,
        "num_frames": len(frame_records),
        "emulator_config": config.to_dict(),
        "stats": {
            "mean_frame_mae": float(total_mae / len(frame_records) if frame_records else 0.0),
            "mean_frame_rmse": float(total_rmse / len(frame_records) if frame_records else 0.0),
        },
        "assumptions": [
            "The emulator operates on normalized RGB and saves degraded outputs back to 8-bit PNG.",
            "Read noise is additive zero-mean Gaussian noise applied independently per pixel/channel.",
            "Gain and offset are global image transforms applied before clipping and quantization.",
            "Clipping truncates values outside [clip_min, clip_max] without re-normalizing the range.",
            "Column FPN applies a per-column offset constant across all frames in a scene.",
            "Pixel FPN applies a per-pixel offset constant across all frames in a scene.",
            "FPN patterns are deterministic per scene, derived from SHA256(seed:scene_id).",
        ],
    }
    write_json(scene_output_root / "scene_summary.json", scene_summary)

    return {
        "scene_id": scene_path.name,
        "output_dir": str(scene_output_root),
        "variant_name": variant,
        "num_frames": len(frame_records),
        "mean_frame_mae": scene_summary["stats"]["mean_frame_mae"],
        "mean_frame_rmse": scene_summary["stats"]["mean_frame_rmse"],
    }
