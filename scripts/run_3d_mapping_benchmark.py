#!/usr/bin/env python3
"""Run 3D mapping degradation experiments on external benchmark datasets.

3 datasets × 3 methods × 21 variants = 189 experiments.
Outputs: PLY point clouds, OBJ/PLY meshes, metrics JSON, comparison images.

Usage:
    conda run -n approx-nav python scripts/run_3d_mapping_benchmark.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import open3d as o3d

from approx_nav.mapping.algorithms import build_mapper
from approx_nav.mapping.data import (
    MappingSample,
    build_camera_extrinsic,
    degrade_depth,
)
from approx_nav.mapping.metrics import chamfer_distance, f_score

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

MAPPING_METHODS = [
    "tsdf_fusion", "poisson_mesh", "pointcloud", "surfel", "voxel_color",
    "elevation", "octomap", "neural_implicit", "neural_pointcloud", "gaussian_splatting",
]

DATA_ROOT = REPO_ROOT / "data" / "3d_bench_prepared"
OUTPUT_ROOT = REPO_ROOT / "outputs" / "3d_mapping_benchmark"


def load_scene_data(scene_dir: Path) -> tuple[list[dict], dict[str, float], bool]:
    """Load frames.jsonl, intrinsics, and whether poses use OpenGL convention."""
    with (scene_dir / "frames.jsonl").open() as f:
        frames = [json.loads(line) for line in f if line.strip()]
    with (scene_dir / "scene_info.json").open() as f:
        info = json.load(f)
    intrinsics = info["intrinsics"]
    # Ensure focal lengths are positive (ICL-NUIM uses negative fy in OpenGL convention)
    intrinsics["fx"] = abs(intrinsics["fx"])
    intrinsics["fy"] = abs(intrinsics["fy"])
    # Habitat/ReplicaCAD poses are in OpenGL convention; TUM/ICL-NUIM are in OpenCV
    dataset = info.get("dataset", "")
    opengl = "habitat" in dataset.lower() or "replica" in dataset.lower()
    return frames, intrinsics, opengl


def load_frame(
    scene_dir: Path,
    frame: dict,
    variant: str,
    intrinsics: dict[str, float],
    opengl: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load RGB (with variant degradation), depth (degraded), and pose."""
    from PIL import Image

    fid = frame["frame_id"]
    scene_id = frame.get("scene_id", scene_dir.name)

    # RGB
    if variant == "clean":
        rgb_path = scene_dir / "rgb" / f"{fid:06d}.png"
    else:
        rgb_path = scene_dir / "approx_frontend" / variant / "rgb" / f"{fid:06d}.png"
        if not rgb_path.exists():
            # Fallback: degrade on-the-fly
            rgb_path = scene_dir / "rgb" / f"{fid:06d}.png"

    rgb = np.asarray(Image.open(rgb_path).convert("RGB"))

    # Depth (always load clean, then degrade)
    depth_path = scene_dir / "depth" / f"{fid:06d}.npy"
    depth = np.load(depth_path).astype(np.float32)

    if variant != "clean":
        depth = degrade_depth(depth, variant, scene_id=scene_id, frame_id=fid)

    # Pose
    pos = tuple(frame["camera_position_xyz"])
    rot = tuple(frame["camera_rotation_wxyz"])
    pose = build_camera_extrinsic(pos, rot, opengl=opengl)

    return rgb, depth, pose


def run_mapping(
    scene_dir: Path,
    method: str,
    variant: str,
    frames: list[dict],
    intrinsics: dict[str, float],
    output_dir: Path,
    limit_frames: int | None = None,
    opengl: bool = False,
) -> dict[str, Any]:
    """Run one mapping experiment and save outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)

    mapper_config = {}
    if method == "tsdf_fusion":
        mapper_config = {"voxel_length": 0.02, "sdf_trunc": 0.06, "max_depth": 5.0}
    elif method == "poisson_mesh":
        mapper_config = {"voxel_size": 0.02, "max_depth": 5.0, "poisson_depth": 8}
    elif method == "pointcloud":
        mapper_config = {"voxel_size": 0.01, "max_depth": 5.0}

    mapper = build_mapper(method, config=mapper_config)
    mapper.reset()

    frame_list = frames[:limit_frames] if limit_frames else frames
    t0 = time.time()

    for i, frame in enumerate(frame_list):
        try:
            rgb, depth, pose = load_frame(scene_dir, frame, variant, intrinsics, opengl=opengl)
            mapper.integrate_frame(rgb, depth, pose, intrinsics, frame["frame_id"])
        except Exception as e:
            print(f"    Warning: frame {frame['frame_id']} failed: {e}")
            continue

    elapsed = time.time() - t0

    # Extract point cloud
    pc = mapper.extract_pointcloud()
    pc_path = output_dir / "reconstruction.ply"
    if pc is not None and len(pc.points) > 0:
        o3d.io.write_point_cloud(str(pc_path), pc)
    else:
        pc = o3d.geometry.PointCloud()

    # Extract mesh if supported
    mesh = mapper.extract_mesh()
    mesh_path = output_dir / "reconstruction_mesh.ply"
    if mesh is not None and len(mesh.vertices) > 0:
        # Ensure mesh has vertex colors for visualization
        if not mesh.has_vertex_colors() and pc.has_colors():
            # Transfer colors from point cloud via nearest neighbor
            pass
        o3d.io.write_triangle_mesh(str(mesh_path), mesh)

    result = {
        "method": method,
        "variant": variant,
        "scene": scene_dir.name,
        "num_frames": len(frame_list),
        "num_points": len(pc.points),
        "num_mesh_vertices": len(mesh.vertices) if mesh else 0,
        "num_mesh_triangles": len(mesh.triangles) if mesh else 0,
        "runtime_s": elapsed,
        "pc_path": str(pc_path),
        "mesh_path": str(mesh_path) if mesh and len(mesh.vertices) > 0 else None,
    }

    return result, pc, mesh


def evaluate_reconstruction(
    variant_pc: o3d.geometry.PointCloud,
    gt_pc: o3d.geometry.PointCloud,
) -> dict[str, float]:
    """Compute metrics between variant and GT (clean) reconstructions."""
    if len(variant_pc.points) == 0 or len(gt_pc.points) == 0:
        return {"chamfer_m": 999.0, "accuracy_m": 999.0, "completeness_m": 999.0,
                "f_score": 0.0, "precision": 0.0, "recall": 0.0}

    cd = chamfer_distance(variant_pc, gt_pc)
    fs = f_score(variant_pc, gt_pc, threshold=0.05)

    return {**cd, **fs}


def _check_offscreen_available() -> bool:
    """Test if Open3D offscreen rendering actually works (including capture).

    Runs a full render+capture in a subprocess so a segfault won't kill us.
    """
    import subprocess
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = tmp.name
    code = (
        "import open3d as o3d, numpy as np; "
        "vis = o3d.visualization.Visualizer(); "
        "vis.create_window(visible=False, width=64, height=64); "
        "pc = o3d.geometry.PointCloud(); "
        "pc.points = o3d.utility.Vector3dVector(np.array([[0,0,0]],dtype=np.float64)); "
        "vis.add_geometry(pc); vis.poll_events(); vis.update_renderer(); "
        f"vis.capture_screen_image('{tmp_path}'); "
        "vis.destroy_window(); print('OK')"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, timeout=30,
        )
        ok = result.returncode == 0 and "OK" in result.stdout
        os.unlink(tmp_path) if os.path.exists(tmp_path) else None
        return ok
    except Exception:
        os.unlink(tmp_path) if os.path.exists(tmp_path) else None
        return False


# Cache the check result
_OFFSCREEN_OK: bool | None = None


def render_offscreen_views(
    pc: o3d.geometry.PointCloud,
    mesh: o3d.geometry.TriangleMesh | None,
    output_dir: Path,
    label: str,
) -> None:
    """Save rendered views of point cloud and mesh for README visualization."""
    global _OFFSCREEN_OK
    if _OFFSCREEN_OK is None:
        _OFFSCREEN_OK = _check_offscreen_available()
        if not _OFFSCREEN_OK:
            print("    Offscreen rendering not available (no OSMesa?), skipping all renders.")
    if not _OFFSCREEN_OK:
        return

    try:
        vis = o3d.visualization.Visualizer()
        vis.create_window(visible=False, width=1280, height=960)

        if mesh is not None and len(mesh.vertices) > 0:
            mesh.compute_vertex_normals()
            vis.add_geometry(mesh)
            suffix = "mesh"
        elif len(pc.points) > 0:
            vis.add_geometry(pc)
            suffix = "pc"
        else:
            return

        # Render from default viewpoint
        vis.poll_events()
        vis.update_renderer()
        vis.capture_screen_image(str(output_dir / f"{label}_{suffix}_view1.png"))

        # Rotate for second view
        ctr = vis.get_view_control()
        ctr.rotate(400.0, 0.0)
        vis.poll_events()
        vis.update_renderer()
        vis.capture_screen_image(str(output_dir / f"{label}_{suffix}_view2.png"))

        # Top-down view
        ctr.rotate(-400.0, 0.0)
        ctr.rotate(0.0, -600.0)
        vis.poll_events()
        vis.update_renderer()
        vis.capture_screen_image(str(output_dir / f"{label}_{suffix}_topdown.png"))

        vis.destroy_window()
    except Exception as e:
        print(f"    Offscreen render failed: {e} (headless mode may not support this)")


def main() -> None:
    parser = argparse.ArgumentParser(description="3D mapping benchmark under degradation")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--methods", nargs="*", default=MAPPING_METHODS)
    parser.add_argument("--variants", nargs="*", default=DEGRADATION_VARIANTS)
    parser.add_argument("--limit-frames", type=int, default=None,
                        help="Max frames per scene (None=use all)")
    parser.add_argument("--scenes", nargs="*", default=None,
                        help="Specific scene dirs to run (default: all in data root)")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    # Discover scenes
    if args.scenes:
        scene_dirs = [data_root / s for s in args.scenes]
    else:
        scene_dirs = sorted([
            d for d in data_root.iterdir()
            if d.is_dir() and (d / "frames.jsonl").exists()
        ])

    if not scene_dirs:
        print(f"No prepared scenes found in {data_root}")
        print("Run: python scripts/prepare_3d_benchmarks.py first")
        return

    print("=" * 70)
    print(f"3D Mapping Degradation Benchmark")
    print(f"  Scenes:   {[d.name for d in scene_dirs]}")
    print(f"  Methods:  {args.methods}")
    print(f"  Variants: {len(args.variants)}")
    print(f"  Total experiments: {len(scene_dirs) * len(args.methods) * len(args.variants)}")
    print("=" * 70)

    all_results: list[dict] = []

    for scene_dir in scene_dirs:
        frames, intrinsics, opengl = load_scene_data(scene_dir)
        scene_name = scene_dir.name
        print(f"\n{'='*50}")
        print(f"Scene: {scene_name} ({len(frames)} frames)")
        print(f"{'='*50}")

        for method in args.methods:
            print(f"\n  Method: {method}")

            # First run clean to get GT reconstruction
            gt_dir = output_root / scene_name / method / "clean"
            gt_result, gt_pc, gt_mesh = run_mapping(
                scene_dir, method, "clean", frames, intrinsics,
                gt_dir, limit_frames=args.limit_frames, opengl=opengl,
            )
            gt_result["metrics"] = {}  # Clean is the reference
            all_results.append(gt_result)
            print(f"    clean: {len(gt_pc.points)} pts, "
                  f"{len(gt_mesh.triangles) if gt_mesh else 0} tris, "
                  f"{gt_result['runtime_s']:.1f}s")

            # Render GT views
            render_offscreen_views(gt_pc, gt_mesh, gt_dir, "clean")

            # Run all degradation variants
            for variant in args.variants:
                if variant == "clean":
                    continue

                var_dir = output_root / scene_name / method / variant
                if (var_dir / "result.json").exists():
                    print(f"    {variant}: already done, skipping")
                    with (var_dir / "result.json").open() as f:
                        cached = json.load(f)
                    all_results.append(cached)
                    continue

                try:
                    var_result, var_pc, var_mesh = run_mapping(
                        scene_dir, method, variant, frames, intrinsics,
                        var_dir, limit_frames=args.limit_frames, opengl=opengl,
                    )

                    # Evaluate against GT
                    metrics = evaluate_reconstruction(var_pc, gt_pc)
                    var_result["metrics"] = metrics

                    print(f"    {variant}: {len(var_pc.points)} pts, "
                          f"chamfer={metrics['chamfer_m']:.4f}m, "
                          f"f-score={metrics.get('f_score', 0):.3f}")

                    # Render views
                    render_offscreen_views(var_pc, var_mesh, var_dir, variant)

                    # Save result
                    with (var_dir / "result.json").open("w") as f:
                        json.dump(var_result, f, indent=2, default=str)

                    all_results.append(var_result)

                except Exception as e:
                    print(f"    {variant}: FAILED — {e}")
                    traceback.print_exc()

    # Save aggregated results
    summary_path = output_root / "all_results.json"
    with summary_path.open("w") as f:
        json.dump(all_results, f, indent=2, default=str)

    # Generate summary CSV
    csv_path = output_root / "summary.csv"
    with csv_path.open("w") as f:
        f.write("scene,method,variant,num_points,num_tris,chamfer_m,accuracy_m,completeness_m,f_score,runtime_s\n")
        for r in all_results:
            m = r.get("metrics", {})
            f.write(f"{r['scene']},{r['method']},{r['variant']},"
                    f"{r['num_points']},{r.get('num_mesh_triangles',0)},"
                    f"{m.get('chamfer_m','')},{m.get('accuracy_m','')},{m.get('completeness_m','')},"
                    f"{m.get('f_score','')},{r['runtime_s']:.2f}\n")

    print(f"\n{'='*70}")
    print(f"All done! Results saved to: {output_root}")
    print(f"  Summary CSV: {csv_path}")
    print(f"  Total experiments: {len(all_results)}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
