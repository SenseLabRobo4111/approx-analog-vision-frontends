"""Generate comprehensive 3D mapping degradation report with CSV and plots."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

ALGORITHMS = [
    "pointcloud", "tsdf_fusion", "octomap", "surfel", "elevation",
    "voxel_color", "poisson_mesh", "neural_implicit", "gaussian_splatting",
    "neural_pointcloud",
]
ALGO_LABELS = {
    "pointcloud": "PointCloud",
    "tsdf_fusion": "TSDF",
    "octomap": "OctoMap",
    "surfel": "Surfel",
    "elevation": "ElevMap",
    "voxel_color": "VoxelColor",
    "poisson_mesh": "Poisson",
    "neural_implicit": "NeuralSDF",
    "gaussian_splatting": "3DGS",
    "neural_pointcloud": "NeuralPC",
}
COLORS = {
    "pointcloud": "#e74c3c",
    "tsdf_fusion": "#3498db",
    "octomap": "#2ecc71",
    "surfel": "#9b59b6",
    "elevation": "#e67e22",
    "voxel_color": "#1abc9c",
    "poisson_mesh": "#34495e",
    "neural_implicit": "#f1c40f",
    "gaussian_splatting": "#e91e63",
    "neural_pointcloud": "#00bcd4",
}

GROUPS = {
    "Quantization Sweep": ["clean", "q2", "q3", "q4", "q6"],
    "Read Noise Sweep": ["q8_rn0p03", "q8_rn0p05", "q8_rn0p1"],
    "Gain Sweep": ["q8_g0p8", "q8_g1p2", "q8_g1p5"],
    "Offset Sweep": ["q8_o0p05", "q8_o0p1", "q8_o0p2"],
    "Clipping Sweep": ["q8_clip0_0p6", "q8_clip0_0p8"],
    "Fixed Pattern Noise": ["q8_fpnc0p02_fpnp0p01"],
    "Multi-Effect": [
        "q4_rn0p03", "q4_rn0p03_g1p2",
        "q8_rn0p03_g1p2_fpnc0p02_fpnp0p01",
        "q4_rn0p03_g1p2_o0p05_clip0_0p8_fpnc0p02_fpnp0p01",
    ],
}

ALL_ORDERED: list[str] = []
for variants in GROUPS.values():
    ALL_ORDERED.extend(variants)

QUANT_BITS = {"clean": 8, "q2": 2, "q3": 3, "q4": 4, "q6": 6}
READ_NOISE_SIGMA = {"q8_rn0p03": 0.03, "q8_rn0p05": 0.05, "q8_rn0p1": 0.1}
GAIN_VALUES = {"q8_g0p8": 0.8, "q8_g1p2": 1.2, "q8_g1p5": 1.5}
OFFSET_VALUES = {"q8_o0p05": 0.05, "q8_o0p1": 0.1, "q8_o0p2": 0.2}
CLIP_VALUES = {"q8_clip0_0p6": 0.6, "q8_clip0_0p8": 0.8}


def load_data() -> tuple[dict, set]:
    """Load all mapping evaluation results."""
    data: dict[str, dict] = {}
    all_variants: set[str] = set()
    for algo in ALGORITHMS:
        run_dir = REPO_ROOT / f"outputs/phase6/map_degradation_{algo}"
        algo_data: dict[str, dict] = {}
        eval_dir = run_dir / "eval"
        if eval_dir.exists():
            for vdir in sorted(eval_dir.iterdir()):
                sf = vdir / "summary.json"
                if sf.exists():
                    with open(sf) as f:
                        algo_data[vdir.name] = json.load(f)
                    all_variants.add(vdir.name)
        data[algo] = algo_data
    return data, all_variants


def write_csv(data: dict, output_path: Path) -> None:
    """Write all results to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "group", "variant", "algorithm",
        "accuracy_cm", "completeness_cm", "chamfer_cm",
        "f_score_5cm", "f_score_10cm", "color_psnr",
        "bev_occ_acc", "bev_fs_iou",
        "runtime_s", "peak_memory_mb",
    ]
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for group_name, variants in GROUPS.items():
            for variant in variants:
                for algo in ALGORITHMS:
                    metrics = data.get(algo, {}).get(variant, {})
                    if not metrics:
                        continue
                    row = {
                        "group": group_name,
                        "variant": variant,
                        "algorithm": ALGO_LABELS.get(algo, algo),
                    }
                    for key in fieldnames[3:]:
                        row[key] = f"{metrics.get(key, 0.0):.4f}"
                    writer.writerow(row)
    print(f"  CSV: {output_path}")


def _get_metric(data: dict, algo: str, variant: str, metric: str) -> float | None:
    v = data.get(algo, {}).get(variant, {})
    if not v:
        return None
    return v.get(metric)


def plot_quantization_sweep(data: dict, plot_dir: Path) -> None:
    """Chamfer distance and F-score vs quantization bits."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    variants = GROUPS["Quantization Sweep"]
    x_vals = [QUANT_BITS[v] for v in variants]

    for algo in ALGORITHMS:
        chamfer = [_get_metric(data, algo, v, "chamfer_cm") for v in variants]
        fscore = [_get_metric(data, algo, v, "f_score_5cm") for v in variants]
        if any(v is not None for v in chamfer):
            ax1.plot(x_vals, chamfer, "o-", label=ALGO_LABELS[algo],
                     color=COLORS[algo], linewidth=2, markersize=5)
        if any(v is not None for v in fscore):
            ax2.plot(x_vals, fscore, "o-", label=ALGO_LABELS[algo],
                     color=COLORS[algo], linewidth=2, markersize=5)

    ax1.set_xlabel("Quantization Bits", fontsize=9)
    ax1.set_ylabel("Chamfer Distance (cm)", fontsize=9)
    ax1.set_title("Chamfer Distance vs Quantization", fontweight="bold", pad=8)
    ax1.legend(fontsize=7, ncol=2, framealpha=0.8)
    ax1.grid(True, alpha=0.3)
    ax1.invert_xaxis()

    ax2.set_xlabel("Quantization Bits", fontsize=9)
    ax2.set_ylabel("F-Score @5cm", fontsize=9)
    ax2.set_title("F-Score vs Quantization", fontweight="bold", pad=8)
    ax2.legend(fontsize=7, ncol=2, framealpha=0.8)
    ax2.grid(True, alpha=0.3)
    ax2.invert_xaxis()

    plt.tight_layout()
    plt.savefig(plot_dir / "quantization_sweep.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_param_sweep(data: dict, plot_dir: Path, group_name: str,
                     variants: list[str], x_map: dict, x_label: str,
                     filename: str) -> None:
    """Generic parameter sweep plot."""
    fig, ax = plt.subplots(figsize=(8, 5))
    x_vals = [x_map[v] for v in variants]

    for algo in ALGORITHMS:
        chamfer = [_get_metric(data, algo, v, "chamfer_cm") for v in variants]
        if any(v is not None for v in chamfer):
            ax.plot(x_vals, chamfer, "o-", label=ALGO_LABELS[algo],
                    color=COLORS[algo], linewidth=2, markersize=5)

    ax.set_xlabel(x_label, fontsize=9)
    ax.set_ylabel("Chamfer Distance (cm)", fontsize=9)
    ax.set_title(f"Chamfer Distance — {group_name}", fontweight="bold", pad=8)
    ax.legend(fontsize=7, ncol=2, framealpha=0.8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_multi_effect(data: dict, plot_dir: Path) -> None:
    """Grouped bar chart for multi-effect variants."""
    variants = ["clean"] + GROUPS["Multi-Effect"]
    n_algos = len(ALGORITHMS)
    n_variants = len(variants)
    x = np.arange(n_variants)
    width = 0.8 / n_algos

    fig, ax = plt.subplots(figsize=(18, 7))
    for i, algo in enumerate(ALGORITHMS):
        vals = []
        for v in variants:
            m = _get_metric(data, algo, v, "chamfer_cm")
            vals.append(m if m is not None else 0)
        bars = ax.bar(x + i * width - 0.4 + width / 2, vals, width,
                       label=ALGO_LABELS[algo], color=COLORS[algo], alpha=0.85)
        for bar, val in zip(bars, vals):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                        f"{val:.2f}", ha="center", va="bottom", fontsize=5, rotation=45)

    ax.set_xticks(x)
    ax.set_xticklabels([v.replace("_", "\n") for v in variants], fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("Chamfer Distance (cm)", fontsize=9)
    ax.set_title("Multi-Effect Degradation Comparison", fontweight="bold", pad=8)
    ax.legend(fontsize=7, ncol=5, framealpha=0.8)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(plot_dir / "multi_effect_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap(data: dict, plot_dir: Path, metric: str, title: str,
                 filename: str, fmt: str = ".3f", invert: bool = False) -> None:
    """Variant x Algorithm heatmap."""
    present = [v for v in ALL_ORDERED if any(_get_metric(data, a, v, metric) is not None for a in ALGORITHMS)]
    if not present:
        return

    matrix = []
    for v in present:
        row = []
        for algo in ALGORITHMS:
            m = _get_metric(data, algo, v, metric)
            row.append(m if m is not None else np.nan)
        matrix.append(row)

    matrix = np.array(matrix)
    fig, ax = plt.subplots(figsize=(14, max(6, len(present) * 0.4)))
    cmap = "RdYlGn" if not invert else "RdYlGn_r"
    im = ax.imshow(matrix, aspect="auto", cmap=cmap)
    plt.colorbar(im, ax=ax, shrink=0.8)

    ax.set_xticks(range(len(ALGORITHMS)))
    ax.set_xticklabels([ALGO_LABELS[a] for a in ALGORITHMS], fontsize=8, rotation=45, ha="right")
    ax.set_yticks(range(len(present)))
    ax.set_yticklabels(present, fontsize=7)

    for i in range(len(present)):
        for j in range(len(ALGORITHMS)):
            if not np.isnan(matrix[i, j]):
                ax.text(j, i, f"{matrix[i, j]:{fmt}}", ha="center", va="center",
                        fontsize=6, color="#2c3e50")

    ax.set_title(title, fontweight="bold", pad=8)
    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_sensitivity_ranking(data: dict, plot_dir: Path) -> None:
    """Horizontal bars ranking degradation severity (chamfer increase from clean)."""
    variant_drops: dict[str, float] = {}
    for v in ALL_ORDERED:
        if v == "clean":
            continue
        drops = []
        for algo in ALGORITHMS:
            clean_val = _get_metric(data, algo, "clean", "chamfer_cm")
            deg_val = _get_metric(data, algo, v, "chamfer_cm")
            if clean_val is not None and deg_val is not None:
                drops.append(deg_val - clean_val)
        if drops:
            variant_drops[v] = np.mean(drops)

    if not variant_drops:
        return

    sorted_items = sorted(variant_drops.items(), key=lambda x: x[1], reverse=True)
    labels = [x[0] for x in sorted_items]
    values = [x[1] for x in sorted_items]

    fig, ax = plt.subplots(figsize=(10, max(4, len(labels) * 0.35)))
    bars = ax.barh(range(len(labels)), values, color="#e74c3c", alpha=0.7)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Mean Chamfer Increase from Clean (cm)", fontsize=9)
    ax.set_title("Degradation Sensitivity Ranking", fontweight="bold", pad=8)
    ax.grid(True, alpha=0.3, axis="x")

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=7)

    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(plot_dir / "sensitivity_ranking.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_paradigm_comparison(data: dict, plot_dir: Path) -> None:
    """Classical vs Neural methods comparison."""
    classical = ["pointcloud", "tsdf_fusion", "octomap", "surfel", "elevation",
                 "voxel_color", "poisson_mesh"]
    neural = ["neural_implicit", "gaussian_splatting", "neural_pointcloud"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Chamfer across all variants
    for algo_group, label, color, ax in [
        (classical, "Classical", "#3498db", ax1),
        (neural, "Neural", "#e74c3c", ax1),
    ]:
        all_chamfer = []
        for algo in algo_group:
            for v in ALL_ORDERED:
                m = _get_metric(data, algo, v, "chamfer_cm")
                if m is not None:
                    all_chamfer.append(m)
        if all_chamfer:
            ax.hist(all_chamfer, bins=20, alpha=0.6, label=f"{label} (n={len(all_chamfer)})",
                    color=color)

    ax1.set_xlabel("Chamfer Distance (cm)", fontsize=9)
    ax1.set_ylabel("Count", fontsize=9)
    ax1.set_title("Chamfer Distribution: Classical vs Neural", fontweight="bold", pad=8)
    ax1.legend(fontsize=8, framealpha=0.8)
    ax1.grid(True, alpha=0.3)

    # Color PSNR across all variants
    for algo_group, label, color in [
        (classical, "Classical", "#3498db"),
        (neural, "Neural", "#e74c3c"),
    ]:
        all_psnr = []
        for algo in algo_group:
            for v in ALL_ORDERED:
                m = _get_metric(data, algo, v, "color_psnr")
                if m is not None and m > 0:
                    all_psnr.append(m)
        if all_psnr:
            ax2.hist(all_psnr, bins=20, alpha=0.6, label=f"{label} (n={len(all_psnr)})",
                     color=color)

    ax2.set_xlabel("Color PSNR (dB)", fontsize=9)
    ax2.set_ylabel("Count", fontsize=9)
    ax2.set_title("Color PSNR Distribution: Classical vs Neural", fontweight="bold", pad=8)
    ax2.legend(fontsize=8, framealpha=0.8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(plot_dir / "paradigm_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print("Loading mapping experiment results...")
    data, all_variants = load_data()

    if not any(data.values()):
        print("No results found in outputs/phase6/. Run experiments first.")
        return

    report_dir = REPO_ROOT / "outputs" / "reports" / "map_full_degradation"
    plot_dir = report_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    # CSV
    write_csv(data, report_dir / "map_all_variants.csv")

    # Plots
    print("  Generating plots...")

    plot_quantization_sweep(data, plot_dir)
    print("    quantization_sweep.png")

    plot_param_sweep(data, plot_dir, "Read Noise Sweep",
                     GROUPS["Read Noise Sweep"], READ_NOISE_SIGMA,
                     "Read Noise σ", "read_noise_sweep.png")
    print("    read_noise_sweep.png")

    plot_param_sweep(data, plot_dir, "Gain Sweep",
                     GROUPS["Gain Sweep"], GAIN_VALUES,
                     "Gain Factor", "gain_sweep.png")
    print("    gain_sweep.png")

    plot_param_sweep(data, plot_dir, "Offset Sweep",
                     GROUPS["Offset Sweep"], OFFSET_VALUES,
                     "Offset Value", "offset_sweep.png")
    print("    offset_sweep.png")

    plot_param_sweep(data, plot_dir, "Clipping Sweep",
                     GROUPS["Clipping Sweep"], CLIP_VALUES,
                     "Clip Max", "clipping_sweep.png")
    print("    clipping_sweep.png")

    plot_multi_effect(data, plot_dir)
    print("    multi_effect_comparison.png")

    plot_heatmap(data, plot_dir, "chamfer_cm",
                 "Chamfer Distance (cm) — Variant × Algorithm",
                 "chamfer_heatmap.png", fmt=".2f", invert=True)
    print("    chamfer_heatmap.png")

    plot_heatmap(data, plot_dir, "color_psnr",
                 "Color PSNR (dB) — Variant × Algorithm",
                 "color_psnr_heatmap.png", fmt=".1f")
    print("    color_psnr_heatmap.png")

    plot_sensitivity_ranking(data, plot_dir)
    print("    sensitivity_ranking.png")

    plot_paradigm_comparison(data, plot_dir)
    print("    paradigm_comparison.png")

    print(f"\nReport saved to {report_dir}")
    found = sum(1 for a in ALGORITHMS if data.get(a))
    print(f"  Algorithms with data: {found}/{len(ALGORITHMS)}")
    print(f"  Variants found: {len(all_variants)}")


if __name__ == "__main__":
    main()
