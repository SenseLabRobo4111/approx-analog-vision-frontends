#!/usr/bin/env python3
"""Generate analysis plots and summary for 3D mapping degradation benchmark.

Reads result.json files from outputs/3d_mapping_benchmark/ and produces:
  - summary.csv and all_results.json (aggregated)
  - Per-scene, per-method line plots (chamfer distance, f-score vs variant)
  - Heatmaps of chamfer distance and f-score
  - Grouped bar charts comparing methods
  - Radar plot of degradation impact

Usage:
    conda run -n approx-nav python scripts/generate_3d_mapping_report.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = REPO_ROOT / "outputs" / "3d_mapping_benchmark"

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

VARIANT_SHORT = {
    "clean": "Clean",
    "q2": "Q2", "q3": "Q3", "q4": "Q4", "q6": "Q6",
    "q8_rn0p03": "RN.03", "q8_rn0p05": "RN.05", "q8_rn0p1": "RN.1",
    "q8_g0p8": "G0.8", "q8_g1p2": "G1.2", "q8_g1p5": "G1.5",
    "q8_o0p05": "O.05", "q8_o0p1": "O.1", "q8_o0p2": "O.2",
    "q8_clip0_0p6": "Clip.6", "q8_clip0_0p8": "Clip.8",
    "q8_fpnc0p02_fpnp0p01": "FPN",
    "q4_rn0p03": "Q4+RN",
    "q4_rn0p03_g1p2": "Q4+RN+G",
    "q8_rn0p03_g1p2_fpnc0p02_fpnp0p01": "RN+G+FPN",
    "q4_rn0p03_g1p2_o0p05_clip0_0p8_fpnc0p02_fpnp0p01": "All",
}

METHODS = [
    "tsdf_fusion", "poisson_mesh", "pointcloud", "surfel", "voxel_color",
    "elevation", "octomap", "neural_implicit", "neural_pointcloud", "gaussian_splatting",
]
METHOD_LABELS = {
    "tsdf_fusion": "TSDF Fusion",
    "poisson_mesh": "Poisson Mesh",
    "pointcloud": "Point Cloud",
    "surfel": "Surfel",
    "voxel_color": "Voxel Color",
    "elevation": "Elevation",
    "octomap": "Octomap",
    "neural_implicit": "Neural Implicit",
    "neural_pointcloud": "Neural PC",
    "gaussian_splatting": "3D Gaussian",
}

# Scenes excluded from aggregate analysis because they lack complete method×variant
# coverage. summary.csv still records everything that was run.
INCOMPLETE_SCENES = {
    "icl_living_room",
    "replica_v3_sc2_staging_15",
    "replica_v3_sc3_staging_20",
}


def collect_results(output_root: Path) -> list[dict]:
    """Scan output dirs and collect all result.json files."""
    results = []
    for scene_dir in sorted(output_root.iterdir()):
        if not scene_dir.is_dir():
            continue
        for method_dir in sorted(scene_dir.iterdir()):
            if not method_dir.is_dir():
                continue
            for variant_dir in sorted(method_dir.iterdir()):
                rj = variant_dir / "result.json"
                if rj.exists():
                    with rj.open() as f:
                        results.append(json.load(f))
    return results


def write_summary_csv(results: list[dict], output_path: Path) -> None:
    """Write aggregated CSV."""
    with output_path.open("w") as f:
        f.write("scene,method,variant,num_points,num_tris,"
                "chamfer_m,accuracy_m,completeness_m,f_score,precision,recall,runtime_s\n")
        for r in results:
            m = r.get("metrics", {})
            f.write(f"{r['scene']},{r['method']},{r['variant']},"
                    f"{r['num_points']},{r.get('num_mesh_triangles', 0)},"
                    f"{m.get('chamfer_m', '')},{m.get('accuracy_m', '')},"
                    f"{m.get('completeness_m', '')},"
                    f"{m.get('f_score', '')},{m.get('precision', '')},"
                    f"{m.get('recall', '')},{r['runtime_s']:.2f}\n")


def _get_metric(results: list[dict], scene: str, method: str, variant: str,
                metric: str) -> float | None:
    for r in results:
        if r["scene"] == scene and r["method"] == method and r["variant"] == variant:
            return r.get("metrics", {}).get(metric)
    return None


# ---------------------------------------------------------------------------
# Plot functions
# ---------------------------------------------------------------------------

def plot_lines_per_scene_method(results: list[dict], plots_dir: Path,
                                 scenes: list[str], variants: list[str]) -> None:
    """Line plots: metric vs variant for each method, one figure per scene."""
    for metric, ylabel, title_suffix in [
        ("chamfer_m", "Chamfer Distance (m)", "Chamfer Distance"),
        ("f_score", "F-Score", "F-Score"),
    ]:
        for scene in scenes:
            fig, ax = plt.subplots(figsize=(14, 5))
            x = np.arange(len(variants))
            x_labels = [VARIANT_SHORT.get(v, v) for v in variants]

            for method in METHODS:
                vals = []
                for v in variants:
                    val = _get_metric(results, scene, method, v, metric)
                    vals.append(val if val is not None else np.nan)
                ax.plot(x, vals, "o-", linewidth=2, markersize=5,
                        label=METHOD_LABELS.get(method, method))

            ax.set_xticks(x)
            ax.set_xticklabels(x_labels, rotation=55, ha="right", fontsize=8)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{scene} — {title_suffix} across Degradation Variants")
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(plots_dir / f"{scene}_{metric}_lines.png", dpi=160)
            plt.close()


def plot_heatmap(results: list[dict], plots_dir: Path,
                 scenes: list[str], variants: list[str]) -> None:
    """One heatmap per scene: rows = variant, cols = method, value = metric."""
    for metric, cmap, title_suffix, vmin, vmax in [
        ("chamfer_m", "YlOrRd", "Chamfer Distance (m)", 0, None),
        ("f_score", "YlGn", "F-Score", 0, 1),
    ]:
        for scene in scenes:
            data = np.full((len(variants), len(METHODS)), np.nan)
            for i, v in enumerate(variants):
                for j, method in enumerate(METHODS):
                    val = _get_metric(results, scene, method, v, metric)
                    if val is not None:
                        data[i, j] = val

            fig, ax = plt.subplots(
                figsize=(max(6, len(METHODS) * 1.0),
                         max(6, len(variants) * 0.38)))
            kwargs = {"cmap": cmap, "aspect": "auto"}
            if vmin is not None:
                kwargs["vmin"] = vmin
            if vmax is not None:
                kwargs["vmax"] = vmax
            im = ax.imshow(data, **kwargs)

            ax.set_xticks(np.arange(len(METHODS)))
            ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in METHODS],
                               rotation=35, ha="right", fontsize=9)
            ax.set_yticks(np.arange(len(variants)))
            ax.set_yticklabels([VARIANT_SHORT.get(v, v) for v in variants],
                               fontsize=8)
            ax.set_title(f"{scene} — {title_suffix}")
            fig.colorbar(im, ax=ax, shrink=0.8)

            max_val = np.nanmax(data) if np.isfinite(data).any() else 1.0
            for i in range(len(variants)):
                for j in range(len(METHODS)):
                    val = data[i, j]
                    if np.isnan(val):
                        continue
                    color = "black" if val < max_val * 0.7 else "white"
                    ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                            fontsize=7, color=color)

            plt.tight_layout()
            plt.savefig(plots_dir / f"{scene}_{metric}_heatmap.png", dpi=160)
            plt.close()


def plot_method_comparison_bar(results: list[dict], plots_dir: Path,
                                scenes: list[str]) -> None:
    """Bar chart: average metric per method across all scenes (degraded variants only)."""
    degraded = [v for v in DEGRADATION_VARIANTS if v != "clean"]

    for metric, ylabel, title in [
        ("chamfer_m", "Mean Chamfer (m)", "Average Chamfer Distance by Method (degraded only)"),
        ("f_score", "Mean F-Score", "Average F-Score by Method (degraded only)"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        method_means = []
        method_stds = []
        for method in METHODS:
            vals = []
            for scene in scenes:
                for v in degraded:
                    val = _get_metric(results, scene, method, v, metric)
                    if val is not None:
                        vals.append(val)
            method_means.append(np.mean(vals) if vals else 0)
            method_stds.append(np.std(vals) if vals else 0)

        x = np.arange(len(METHODS))
        cmap = plt.cm.tab10
        bar_colors = [cmap(i) for i in range(len(METHODS))]
        bars = ax.bar(x, method_means, yerr=method_stds, capsize=5, color=bar_colors[:len(METHODS)])
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in METHODS])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)

        for bar, mean in zip(bars, method_means):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{mean:.4f}", ha="center", va="bottom", fontsize=10)

        plt.tight_layout()
        plt.savefig(plots_dir / f"method_comparison_{metric}.png", dpi=160)
        plt.close()


def plot_degradation_radar(results: list[dict], plots_dir: Path,
                           scenes: list[str]) -> None:
    """Radar plot: average f-score per degradation type, one line per method."""
    # Use a subset of representative variants for readability
    representative = [
        "clean", "q4", "q8_rn0p03", "q8_g1p2", "q8_o0p05",
        "q8_clip0_0p8", "q8_fpnc0p02_fpnp0p01",
        "q4_rn0p03_g1p2", "q4_rn0p03_g1p2_o0p05_clip0_0p8_fpnc0p02_fpnp0p01",
    ]
    labels = [VARIANT_SHORT.get(v, v) for v in representative]
    N = len(labels)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    cmap = plt.cm.tab10
    colors = [cmap(i) for i in range(len(METHODS))]

    for method, color in zip(METHODS, colors):
        values = []
        for v in representative:
            vals = []
            for scene in scenes:
                val = _get_metric(results, scene, method, v, "f_score")
                if val is not None:
                    vals.append(val)
            values.append(np.mean(vals) if vals else 0)
        values += values[:1]
        ax.plot(angles, values, "o-", linewidth=2, label=METHOD_LABELS.get(method, method),
                color=color)
        ax.fill(angles, values, alpha=0.1, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    ax.set_title("3D Mapping — F-Score across Degradation Types", pad=20, fontsize=13)
    plt.tight_layout()
    plt.savefig(plots_dir / "degradation_radar_fscore.png", dpi=160)
    plt.close()


def plot_scene_comparison(results: list[dict], plots_dir: Path,
                          scenes: list[str]) -> None:
    """Grouped bar: per-scene average chamfer and f-score for each method."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    degraded = [v for v in DEGRADATION_VARIANTS if v != "clean"]

    for ax, metric, ylabel, title in [
        (axes[0], "chamfer_m", "Chamfer (m)", "Chamfer Distance"),
        (axes[1], "f_score", "F-Score", "F-Score"),
    ]:
        x = np.arange(len(scenes))
        width = 0.8 / max(len(METHODS), 1)
        for i, method in enumerate(METHODS):
            means = []
            for scene in scenes:
                vals = [_get_metric(results, scene, method, v, metric)
                        for v in degraded]
                vals = [v for v in vals if v is not None]
                means.append(np.mean(vals) if vals else 0)
            offset = (i - len(METHODS) / 2 + 0.5) * width
            ax.bar(x + offset, means, width,
                   label=METHOD_LABELS.get(method, method))
        ax.set_xticks(x)
        ax.set_xticklabels(scenes, rotation=20, ha="right", fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    plt.suptitle("Per-Scene Average Metrics (degraded variants)", fontsize=13)
    plt.tight_layout()
    plt.savefig(plots_dir / "scene_comparison.png", dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 3D mapping benchmark report")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()

    output_root = Path(args.output_root)
    plots_dir = output_root / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Collect all results
    print("Collecting results...")
    results = collect_results(output_root)
    print(f"  Found {len(results)} experiment results")

    if not results:
        print("No results found!")
        return

    # Determine scenes and filter to available variants
    scenes = sorted({r["scene"] for r in results})
    analysis_scenes = [s for s in scenes if s not in INCOMPLETE_SCENES]
    available_variants = sorted(
        {r["variant"] for r in results},
        key=lambda v: DEGRADATION_VARIANTS.index(v) if v in DEGRADATION_VARIANTS else 999,
    )
    print(f"  Scenes (all): {scenes}")
    print(f"  Scenes (analysis): {analysis_scenes}")
    print(f"  Excluded: {sorted(set(scenes) - set(analysis_scenes))}")
    print(f"  Variants: {len(available_variants)}")

    # Write summary files (includes all scenes — raw coverage record)
    print("Writing summary CSV and JSON...")
    write_summary_csv(results, output_root / "summary.csv")
    with (output_root / "all_results.json").open("w") as f:
        json.dump(results, f, indent=2, default=str)

    # Generate plots (analysis scope only — complete scenes)
    print("Generating plots...")
    plot_lines_per_scene_method(results, plots_dir, analysis_scenes, available_variants)
    print("  - Line plots done")

    plot_heatmap(results, plots_dir, analysis_scenes, available_variants)
    print("  - Heatmaps done")

    plot_method_comparison_bar(results, plots_dir, analysis_scenes)
    print("  - Method comparison bars done")

    plot_degradation_radar(results, plots_dir, analysis_scenes)
    print("  - Radar plot done")

    plot_scene_comparison(results, plots_dir, analysis_scenes)
    print("  - Scene comparison done")

    # Print summary stats
    print(f"\n{'='*60}")
    print(f"Report generated in: {output_root}")
    print(f"  summary.csv: {output_root / 'summary.csv'}")
    print(f"  all_results.json: {output_root / 'all_results.json'}")
    print(f"  plots/: {len(list(plots_dir.glob('*.png')))} PNG files")
    print(f"{'='*60}")

    # Quick stats (analysis scope only)
    for scene in analysis_scenes:
        print(f"\n  {scene}:")
        for method in METHODS:
            scene_method = [r for r in results
                           if r["scene"] == scene and r["method"] == method
                           and r["variant"] != "clean" and r.get("metrics", {}).get("chamfer_m") is not None]
            if scene_method:
                chamfers = [r["metrics"]["chamfer_m"] for r in scene_method]
                fscores = [r["metrics"].get("f_score", 0) for r in scene_method]
                print(f"    {METHOD_LABELS.get(method, method):15s}: "
                      f"chamfer={np.mean(chamfers):.4f}m (±{np.std(chamfers):.4f}), "
                      f"f-score={np.mean(fscores):.3f} (±{np.std(fscores):.3f})")


if __name__ == "__main__":
    main()
