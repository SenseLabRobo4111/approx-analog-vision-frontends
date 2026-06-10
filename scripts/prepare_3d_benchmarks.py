#!/usr/bin/env python3
"""Convert TUM RGB-D, ICL-NUIM, and Replica datasets into the common format
expected by the mapping pipeline (frames.jsonl + rgb/ + depth/ + scene_info.json).

Also generates all 21 degraded RGB variants via the approximate front-end emulator.

Usage:
    conda run -n approx-nav python scripts/prepare_3d_benchmarks.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from approx_nav.frontend.emulator import (
    ApproxFrontEndEmulator,
    ApproxFrontEndConfig,
    _frame_seed,
    config_from_variant_name,
    default_variant_name,
)

DATA_ROOT = REPO_ROOT / "data" / "3d_benchmarks"
OUTPUT_ROOT = REPO_ROOT / "data" / "3d_bench_prepared"

DEGRADATION_VARIANTS = [
    "clean", "q2", "q3", "q4", "q6",
    "q8_rn0p03", "q8_rn0p05", "q8_rn0p1",
    "q8_g0p8", "q8_g1p2", "q8_g1p5",
    "q8_o0p05", "q8_o0p1", "q8_o0p2",
    "q8_clip0_0p6", "q8_clip0_0p8",
    "q8_fpnc0p02_fpnp0p01",
    "q4_rn0p03", "q4_rn0p03_g1p2",
    "q8_rn0p03_g1p2_fpnc0p02_fpnp0p01",
    "q4_rn0p03_g1p2_o0p05_clip0_0p8_fpnc0p02_fpnp0p01",
]


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(data, f, indent=2)


def generate_degraded_variants(scene_dir: Path, frames: list[dict], limit: int | None = None) -> None:
    """Generate all degraded RGB variants for a prepared scene."""
    rgb_dir = scene_dir / "rgb"
    if not rgb_dir.exists():
        return

    # Load all RGB images
    frame_list = frames[:limit] if limit else frames
    for variant_name in DEGRADATION_VARIANTS:
        if variant_name == "clean":
            continue

        config = config_from_variant_name(variant_name)
        if config is None:
            continue

        variant_dir = scene_dir / "approx_frontend" / variant_name / "rgb"
        variant_dir.mkdir(parents=True, exist_ok=True)

        # Check if already done
        expected = len(frame_list)
        existing = len(list(variant_dir.glob("*.png")))
        if existing >= expected:
            continue

        emulator = ApproxFrontEndEmulator(config)
        scene_id = scene_dir.name

        for frame in frame_list:
            fid = frame["frame_id"]
            rgb_path = rgb_dir / f"{fid:06d}.png"
            if not rgb_path.exists():
                continue

            out_path = variant_dir / f"{fid:06d}.png"
            if out_path.exists():
                continue

            rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
            rng = np.random.default_rng(_frame_seed(config.seed, scene_id, fid))
            degraded = emulator.emulate(rgb, rng=rng, scene_id=scene_id)
            Image.fromarray(degraded, "RGB").save(out_path)

        # Write variant frames.jsonl
        variant_frames_dir = scene_dir / "approx_frontend" / variant_name
        write_jsonl(variant_frames_dir / "frames.jsonl", frame_list)

    print(f"    Generated {len(DEGRADATION_VARIANTS) - 1} degraded variants.")


# ============================================================
# TUM RGB-D converter
# ============================================================
def convert_tum_rgbd(max_frames: int = 200) -> Path | None:
    """Convert TUM fr1/desk to our format."""
    tum_dir = DATA_ROOT / "tum_rgbd" / "rgbd_dataset_freiburg1_desk"
    if not tum_dir.exists():
        print("[TUM] Dataset not found, skipping.")
        return None

    out_dir = OUTPUT_ROOT / "tum_fr1_desk"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[TUM] Converting fr1/desk...")

    # Parse associations
    # TUM uses separate timestamp files; we need to associate rgb, depth, and groundtruth
    rgb_dir = tum_dir / "rgb"
    depth_dir = tum_dir / "depth"

    # Read groundtruth poses
    gt_path = tum_dir / "groundtruth.txt"
    poses: dict[float, tuple] = {}
    if gt_path.exists():
        with gt_path.open() as f:
            for line in f:
                if line.startswith("#"):
                    continue
                parts = line.strip().split()
                if len(parts) == 8:
                    ts = float(parts[0])
                    tx, ty, tz = float(parts[1]), float(parts[2]), float(parts[3])
                    qx, qy, qz, qw = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])
                    poses[ts] = (tx, ty, tz, qw, qx, qy, qz)

    # Get RGB and depth files
    rgb_files = sorted(rgb_dir.glob("*.png"))
    depth_files = sorted(depth_dir.glob("*.png"))

    # Build timestamp → file maps
    rgb_ts = {float(f.stem): f for f in rgb_files}
    depth_ts = {float(f.stem): f for f in depth_files}
    pose_ts_list = sorted(poses.keys())

    def find_nearest(ts: float, ts_list: list[float], max_diff: float = 0.02) -> float | None:
        best = None
        best_diff = max_diff
        for t in ts_list:
            d = abs(t - ts)
            if d < best_diff:
                best = t
                best_diff = d
        return best

    # Associate frames
    out_rgb_dir = out_dir / "rgb"
    out_depth_dir = out_dir / "depth"
    out_rgb_dir.mkdir(parents=True, exist_ok=True)
    out_depth_dir.mkdir(parents=True, exist_ok=True)

    frames: list[dict] = []
    fid = 0

    for rgb_t in sorted(rgb_ts.keys()):
        if fid >= max_frames:
            break

        depth_t = find_nearest(rgb_t, list(depth_ts.keys()))
        pose_t = find_nearest(rgb_t, pose_ts_list)

        if depth_t is None or pose_t is None:
            continue

        # Copy RGB
        rgb_img = Image.open(rgb_ts[rgb_t]).convert("RGB")
        rgb_img.save(out_rgb_dir / f"{fid:06d}.png")

        # Convert depth: TUM depth is uint16, factor 5000 (depth in mm / 5000 = metres)
        depth_raw = np.asarray(Image.open(depth_ts[depth_t]))
        depth_m = depth_raw.astype(np.float32) / 5000.0
        depth_m[depth_raw == 0] = 0.0
        np.save(out_depth_dir / f"{fid:06d}.npy", depth_m)

        tx, ty, tz, qw, qx, qy, qz = poses[pose_t]

        frames.append({
            "frame_id": fid,
            "scene_id": "tum_fr1_desk",
            "camera_position_xyz": [tx, ty, tz],
            "camera_rotation_wxyz": [qw, qx, qy, qz],
            "paths": {
                "rgb": f"rgb/{fid:06d}.png",
                "depth": f"depth/{fid:06d}.npy",
            },
        })
        fid += 1

    write_jsonl(out_dir / "frames.jsonl", frames)

    # TUM fr1 intrinsics (from calibration)
    write_json(out_dir / "scene_info.json", {
        "scene_id": "tum_fr1_desk",
        "dataset": "TUM RGB-D",
        "intrinsics": {
            "fx": 517.3, "fy": 516.5,
            "cx": 318.6, "cy": 255.3,
            "width": 640, "height": 480,
        },
    })

    print(f"  Converted {len(frames)} frames.")
    generate_degraded_variants(out_dir, frames)
    return out_dir


# ============================================================
# ICL-NUIM converter
# ============================================================
def convert_icl_nuim(max_frames: int = 200) -> Path | None:
    """Convert ICL-NUIM living room to our format."""
    icl_base = DATA_ROOT / "icl_nuim"
    # ICL-NUIM extracts to a flat directory with rgb/depth PNGs and a .gt.freiburg file
    # Find the extracted directory
    icl_dir = None
    # Check if icl_base itself has rgb/ and depth/ subdirs (frei_png layout)
    if (icl_base / "rgb").is_dir() and (icl_base / "depth").is_dir():
        icl_dir = icl_base
    else:
        # Look for an extracted subdirectory that contains rgb/ and depth/
        for candidate in sorted(icl_base.iterdir()):
            if candidate.is_dir() and (candidate / "rgb").is_dir():
                icl_dir = candidate
                break

    if icl_dir is None:
        # Might be flat structure with scene_00_XXXX.png files
        if list(icl_base.glob("*.png")):
            icl_dir = icl_base
        else:
            print("[ICL-NUIM] Dataset not found, skipping.")
            return None

    out_dir = OUTPUT_ROOT / "icl_living_room"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("[ICL-NUIM] Converting living room...")

    # ICL-NUIM structure: scene_00_XXXX.png (rgb), scene_00_XXXX.depth (depth as EXR or PNG)
    # The frei_png version has: rgb/ and depth/ subdirs, plus livingRoom0.gt.freiburg
    rgb_files = sorted(icl_dir.glob("rgb/*.png")) or sorted(icl_dir.glob("*.png"))
    depth_files = sorted(icl_dir.glob("depth/*.png")) or sorted(icl_dir.glob("*.depth"))

    # Load groundtruth poses
    gt_file = None
    for name in ["livingRoom0.gt.freiburg", "livingRoom0n.gt.freiburg",
                 "traj0.gt.freiburg", "groundtruth.txt"]:
        p = icl_dir / name
        if p.exists():
            gt_file = p
            break
    if gt_file is None:
        for p in icl_dir.glob("*.gt.freiburg"):
            gt_file = p
            break

    poses: list[tuple] = []
    if gt_file:
        with gt_file.open() as f:
            for line in f:
                if line.startswith("#"):
                    continue
                parts = line.strip().split()
                if len(parts) >= 7:
                    tx, ty, tz = float(parts[1]), float(parts[2]), float(parts[3])
                    qx, qy, qz, qw = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7]) if len(parts) > 7 else 1.0
                    poses.append((tx, ty, tz, qw, qx, qy, qz))

    out_rgb_dir = out_dir / "rgb"
    out_depth_dir = out_dir / "depth"
    out_rgb_dir.mkdir(parents=True, exist_ok=True)
    out_depth_dir.mkdir(parents=True, exist_ok=True)

    frames: list[dict] = []
    n_frames = min(len(rgb_files), len(depth_files), len(poses) if poses else len(rgb_files), max_frames)

    for i in range(n_frames):
        rgb_img = Image.open(rgb_files[i]).convert("RGB")
        rgb_img.save(out_rgb_dir / f"{i:06d}.png")

        # ICL-NUIM depth: uint16 PNG, factor 5000 (same as TUM convention for frei_png)
        depth_raw = np.asarray(Image.open(depth_files[i]))
        if depth_raw.dtype == np.uint16:
            depth_m = depth_raw.astype(np.float32) / 5000.0
        else:
            depth_m = depth_raw.astype(np.float32) / 1000.0
        depth_m[depth_raw == 0] = 0.0
        np.save(out_depth_dir / f"{i:06d}.npy", depth_m)

        if poses:
            tx, ty, tz, qw, qx, qy, qz = poses[i]
        else:
            # Identity pose fallback
            tx, ty, tz = 0.0, 0.0, 0.0
            qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0

        frames.append({
            "frame_id": i,
            "scene_id": "icl_living_room",
            "camera_position_xyz": [tx, ty, tz],
            "camera_rotation_wxyz": [qw, qx, qy, qz],
            "paths": {
                "rgb": f"rgb/{i:06d}.png",
                "depth": f"depth/{i:06d}.npy",
            },
        })

    write_jsonl(out_dir / "frames.jsonl", frames)

    # ICL-NUIM intrinsics (from their paper)
    write_json(out_dir / "scene_info.json", {
        "scene_id": "icl_living_room",
        "dataset": "ICL-NUIM",
        "intrinsics": {
            "fx": 481.2, "fy": 480.0,
            "cx": 319.5, "cy": 239.5,
            "width": 640, "height": 480,
        },
    })

    print(f"  Converted {len(frames)} frames.")
    generate_degraded_variants(out_dir, frames)
    return out_dir


# ============================================================
# Replica (from Habitat-Sim rendering) converter
# ============================================================
def convert_replica_from_habitat(max_frames: int = 200) -> Path | None:
    """Use existing ReplicaCAD data rendered via Habitat as a Replica-style benchmark.

    Since original Replica download may not be available, we reuse the
    already-rendered ReplicaCAD scenes from data/habitat/replica_cad.
    We pick 2 representative scenes for the mapping benchmark.
    """
    habitat_root = REPO_ROOT / "data" / "habitat" / "replica_cad"
    if not habitat_root.exists():
        print("[Replica] Habitat ReplicaCAD data not found, skipping.")
        return None

    # Pick 2 scenes
    scene_candidates = ["apt_0", "apt_1", "apt_2", "apt_3"]
    selected = []
    for sc in scene_candidates:
        sc_dir = habitat_root / sc
        if sc_dir.exists() and (sc_dir / "frames.jsonl").exists():
            selected.append(sc)
        if len(selected) >= 2:
            break

    if not selected:
        print("[Replica] No usable scenes found in ReplicaCAD.")
        return None

    for scene_id in selected:
        src_dir = habitat_root / scene_id
        out_dir = OUTPUT_ROOT / f"replica_{scene_id}"

        if (out_dir / "frames.jsonl").exists():
            print(f"[Replica] {scene_id} already prepared, skipping base conversion.")
        else:
            print(f"[Replica] Preparing {scene_id} from Habitat render...")
            out_dir.mkdir(parents=True, exist_ok=True)

            # Load source frames
            with (src_dir / "frames.jsonl").open() as f:
                src_frames = [json.loads(line) for line in f if line.strip()]

            src_frames = src_frames[:max_frames]

            out_rgb_dir = out_dir / "rgb"
            out_depth_dir = out_dir / "depth"
            out_rgb_dir.mkdir(parents=True, exist_ok=True)
            out_depth_dir.mkdir(parents=True, exist_ok=True)

            frames: list[dict] = []
            for i, fr in enumerate(src_frames):
                fid = int(fr["frame_id"])
                # Copy/symlink RGB
                src_rgb = src_dir / fr["paths"]["rgb"]
                dst_rgb = out_rgb_dir / f"{i:06d}.png"
                if not dst_rgb.exists() and src_rgb.exists():
                    rgb = Image.open(src_rgb).convert("RGB")
                    rgb.save(dst_rgb)

                # Copy depth
                src_depth = src_dir / fr["paths"]["depth"]
                dst_depth = out_depth_dir / f"{i:06d}.npy"
                if not dst_depth.exists() and src_depth.exists():
                    d = np.load(src_depth).astype(np.float32)
                    np.save(dst_depth, d)

                frames.append({
                    "frame_id": i,
                    "scene_id": f"replica_{scene_id}",
                    "camera_position_xyz": fr["camera_position_xyz"],
                    "camera_rotation_wxyz": fr["camera_rotation_wxyz"],
                    "paths": {
                        "rgb": f"rgb/{i:06d}.png",
                        "depth": f"depth/{i:06d}.npy",
                    },
                })

            write_jsonl(out_dir / "frames.jsonl", frames)

            # Copy intrinsics
            with (src_dir / "scene_info.json").open() as f:
                src_info = json.load(f)
            write_json(out_dir / "scene_info.json", {
                "scene_id": f"replica_{scene_id}",
                "dataset": "ReplicaCAD (Habitat-Sim)",
                "intrinsics": src_info["intrinsics"],
            })
            print(f"  Converted {len(frames)} frames.")

        # Generate degraded variants
        with (out_dir / "frames.jsonl").open() as f:
            frames = [json.loads(line) for line in f if line.strip()]
        generate_degraded_variants(out_dir, frames)

    return OUTPUT_ROOT


# ============================================================
# Main
# ============================================================
def main() -> None:
    print("=" * 60)
    print("Preparing 3D benchmark datasets")
    print("=" * 60)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    results = {}
    results["tum"] = convert_tum_rgbd()
    results["icl"] = convert_icl_nuim()
    results["replica"] = convert_replica_from_habitat()

    print("\n" + "=" * 60)
    print("Summary:")
    for name, path in results.items():
        status = f"OK -> {path}" if path else "SKIPPED"
        print(f"  {name}: {status}")

    # List prepared scenes
    if OUTPUT_ROOT.exists():
        print(f"\nPrepared scenes in {OUTPUT_ROOT}:")
        for d in sorted(OUTPUT_ROOT.iterdir()):
            if d.is_dir() and (d / "frames.jsonl").exists():
                with (d / "frames.jsonl").open() as f:
                    n = sum(1 for _ in f)
                print(f"  {d.name}: {n} frames")


if __name__ == "__main__":
    main()
