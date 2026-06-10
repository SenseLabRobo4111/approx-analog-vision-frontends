"""Generate comprehensive planning degradation report with CSV and plots."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

SEG_MODELS = [
    "enet", "fastscnn", "bisenetv2_small", "deeplabv3_lite",
    "icnet", "mobilenetv3_seg", "seaformer", "segnet",
    "tinyunet", "topformer",
]
MODEL_LABELS = {
    "enet": "ENet",
    "fastscnn": "FastSCNN",
    "bisenetv2_small": "BiSeNetV2",
    "deeplabv3_lite": "DLabV3Lite",
    "icnet": "ICNet",
    "mobilenetv3_seg": "MobV3Seg",
    "seaformer": "SeaFormer",
    "segnet": "SegNet",
    "tinyunet": "TinyUNet",
    "topformer": "TopFormer",
}
PLANNERS = ["astar_cost", "theta_star", "potential_field", "rrt_star", "prm"]
PLANNER_LABELS = {
    "astar_cost": "A* Cost",
    "theta_star": "Theta*",
    "potential_field": "Potential Field",
    "rrt_star": "RRT*",
    "prm": "PRM",
}
PLANNER_COLORS = {
    "astar_cost": "#e74c3c",
    "theta_star": "#3498db",
    "potential_field": "#2ecc71",
    "rrt_star": "#9b59b6",
    "prm": "#e67e22",
}
MODEL_COLORS = {
    "enet": "#e74c3c",
    "fastscnn": "#3498db",
    "bisenetv2_small": "#2ecc71",
    "deeplabv3_lite": "#9b59b6",
    "icnet": "#e67e22",
    "mobilenetv3_seg": "#1abc9c",
    "seaformer": "#34495e",
    "segnet": "#f1c40f",
    "tinyunet": "#e91e63",
    "topformer": "#00bcd4",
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


def load_data() -> tuple[dict, list[str]]:
    """Load all planning results. Returns {model: {variant: {planner: metrics}}}."""
    data: dict[str, dict] = {}
    available_models: list[str] = []
    for model in SEG_MODELS:
        run_dir = REPO_ROOT / f"outputs/phase7_planning/plan_degradation_{model}"
        summary_path = run_dir / "summary.json"
        if not summary_path.exists():
            continue
        with open(summary_path) as f:
            summary = json.load(f)
        model_data: dict[str, dict] = {}
        for variant, vsummary in summary.get("variants", {}).items():
            model_data[variant] = vsummary.get("planners", {})
        data[model] = model_data
        available_models.append(model)
    return data, available_models


def _get(data: dict, model: str, variant: str, planner: str, metric: str):
    return data.get(model, {}).get(variant, {}).get(planner, {}).get(metric)


def write_csv(data: dict, models: list[str], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "group", "variant", "seg_model", "planner",
        "success_rate", "collision_rate", "path_found_rate",
        "mean_path_length_ratio", "mean_smoothness", "mean_planning_time_ms",
    ]
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for group_name, variants in GROUPS.items():
            for variant in variants:
                for model in models:
                    for planner in PLANNERS:
                        pdata = data.get(model, {}).get(variant, {}).get(planner, {})
                        if not pdata:
                            continue
                        row = {
                            "group": group_name,
                            "variant": variant,
                            "seg_model": MODEL_LABELS.get(model, model),
                            "planner": PLANNER_LABELS.get(planner, planner),
                        }
                        for key in fieldnames[4:]:
                            val = pdata.get(key)
                            row[key] = f"{val:.4f}" if val is not None else ""
                        writer.writerow(row)
    print(f"  CSV: {output_path}")


def plot_quant_sweep(data: dict, models: list[str], plot_dir: Path) -> None:
    """Success rate vs quantization bits (one line per planner, averaged across models)."""
    variants = GROUPS["Quantization Sweep"]
    x_vals = [QUANT_BITS[v] for v in variants]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for planner in PLANNERS:
        success = []
        ratios = []
        for v in variants:
            vals = [_get(data, m, v, planner, "success_rate") for m in models]
            vals = [x for x in vals if x is not None]
            success.append(np.mean(vals) if vals else np.nan)
            rvals = [_get(data, m, v, planner, "mean_path_length_ratio") for m in models]
            rvals = [x for x in rvals if x is not None]
            ratios.append(np.mean(rvals) if rvals else np.nan)

        ax1.plot(x_vals, success, "o-", label=PLANNER_LABELS[planner],
                 color=PLANNER_COLORS[planner], linewidth=2, markersize=6)
        ax2.plot(x_vals, ratios, "o-", label=PLANNER_LABELS[planner],
                 color=PLANNER_COLORS[planner], linewidth=2, markersize=6)

    ax1.set_xlabel("Quantization Bits", fontsize=9)
    ax1.set_ylabel("Success Rate", fontsize=9)
    ax1.set_title("Planning Success vs Quantization", fontweight="bold", pad=8)
    ax1.legend(fontsize=8, framealpha=0.8)
    ax1.grid(True, alpha=0.3)
    ax1.invert_xaxis()
    ax1.set_ylim(-0.05, 1.05)

    ax2.set_xlabel("Quantization Bits", fontsize=9)
    ax2.set_ylabel("Path Length Ratio (vs GT)", fontsize=9)
    ax2.set_title("Path Efficiency vs Quantization", fontweight="bold", pad=8)
    ax2.legend(fontsize=8, framealpha=0.8)
    ax2.grid(True, alpha=0.3)
    ax2.invert_xaxis()

    plt.tight_layout()
    plt.savefig(plot_dir / "quantization_sweep.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_param_sweep(data: dict, models: list[str], plot_dir: Path,
                     group_name: str, variants: list[str],
                     x_map: dict, x_label: str, filename: str) -> None:
    """Generic parameter sweep: success rate vs parameter."""
    x_vals = [x_map[v] for v in variants]
    fig, ax = plt.subplots(figsize=(8, 5))

    for planner in PLANNERS:
        success = []
        for v in variants:
            vals = [_get(data, m, v, planner, "success_rate") for m in models]
            vals = [x for x in vals if x is not None]
            success.append(np.mean(vals) if vals else np.nan)
        ax.plot(x_vals, success, "o-", label=PLANNER_LABELS[planner],
                color=PLANNER_COLORS[planner], linewidth=2, markersize=6)

    ax.set_xlabel(x_label, fontsize=9)
    ax.set_ylabel("Success Rate", fontsize=9)
    ax.set_title(f"Planning Success — {group_name}", fontweight="bold", pad=8)
    ax.legend(fontsize=8, framealpha=0.8)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.05)
    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_multi_effect(data: dict, models: list[str], plot_dir: Path) -> None:
    """Grouped bar chart for multi-effect variants (averaged across models)."""
    variants = ["clean"] + GROUPS["Multi-Effect"]
    n_planners = len(PLANNERS)
    n_variants = len(variants)
    x = np.arange(n_variants)
    width = 0.8 / n_planners

    fig, ax = plt.subplots(figsize=(16, 6))
    for i, planner in enumerate(PLANNERS):
        vals = []
        for v in variants:
            svals = [_get(data, m, v, planner, "success_rate") for m in models]
            svals = [sv for sv in svals if sv is not None]
            vals.append(np.mean(svals) if svals else 0)
        ax.bar(x + i * width - 0.4 + width / 2, vals, width,
               label=PLANNER_LABELS[planner], color=PLANNER_COLORS[planner], alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([v.replace("_", "\n") for v in variants], fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("Success Rate", fontsize=9)
    ax.set_title("Multi-Effect Degradation — Planning Success", fontweight="bold", pad=8)
    ax.legend(fontsize=8, ncol=5, framealpha=0.8)
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(plot_dir / "multi_effect_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_success_heatmap(data: dict, models: list[str], plot_dir: Path) -> None:
    """Variant x Planner heatmap (averaged across seg models)."""
    present = [v for v in ALL_ORDERED
               if any(_get(data, m, v, p, "success_rate") is not None
                      for m in models for p in PLANNERS)]
    if not present:
        return

    matrix = []
    for v in present:
        row = []
        for planner in PLANNERS:
            vals = [_get(data, m, v, planner, "success_rate") for m in models]
            vals = [x for x in vals if x is not None]
            row.append(np.mean(vals) if vals else np.nan)
        matrix.append(row)

    matrix = np.array(matrix)
    fig, ax = plt.subplots(figsize=(8, max(6, len(present) * 0.4)))
    im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, shrink=0.8)

    ax.set_xticks(range(len(PLANNERS)))
    ax.set_xticklabels([PLANNER_LABELS[p] for p in PLANNERS], fontsize=8, rotation=45, ha="right")
    ax.set_yticks(range(len(present)))
    ax.set_yticklabels(present, fontsize=7)

    for i in range(len(present)):
        for j in range(len(PLANNERS)):
            if not np.isnan(matrix[i, j]):
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                        fontsize=7, color="#2c3e50")

    ax.set_title("Planning Success Rate: Variant x Planner", fontweight="bold", pad=8)
    plt.tight_layout()
    plt.savefig(plot_dir / "success_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_path_ratio_heatmap(data: dict, models: list[str], plot_dir: Path) -> None:
    """Variant x Planner heatmap for path length ratio."""
    present = [v for v in ALL_ORDERED
               if any(_get(data, m, v, p, "mean_path_length_ratio") is not None
                      for m in models for p in PLANNERS)]
    if not present:
        return

    matrix = []
    for v in present:
        row = []
        for planner in PLANNERS:
            vals = [_get(data, m, v, planner, "mean_path_length_ratio") for m in models]
            vals = [x for x in vals if x is not None]
            row.append(np.mean(vals) if vals else np.nan)
        matrix.append(row)

    matrix = np.array(matrix)
    fig, ax = plt.subplots(figsize=(8, max(6, len(present) * 0.4)))
    im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn_r")
    plt.colorbar(im, ax=ax, shrink=0.8)

    ax.set_xticks(range(len(PLANNERS)))
    ax.set_xticklabels([PLANNER_LABELS[p] for p in PLANNERS], fontsize=8, rotation=45, ha="right")
    ax.set_yticks(range(len(present)))
    ax.set_yticklabels(present, fontsize=7)

    for i in range(len(present)):
        for j in range(len(PLANNERS)):
            if not np.isnan(matrix[i, j]):
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                        fontsize=7, color="#2c3e50")

    ax.set_title("Path Length Ratio: Variant x Planner", fontweight="bold", pad=8)
    plt.tight_layout()
    plt.savefig(plot_dir / "path_ratio_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_sensitivity_ranking(data: dict, models: list[str], plot_dir: Path) -> None:
    """Horizontal bars ranking degradation severity (success drop from clean)."""
    variant_drops: dict[str, float] = {}
    for v in ALL_ORDERED:
        if v == "clean":
            continue
        drops = []
        for m in models:
            for p in PLANNERS:
                clean_sr = _get(data, m, "clean", p, "success_rate")
                deg_sr = _get(data, m, v, p, "success_rate")
                if clean_sr is not None and deg_sr is not None:
                    drops.append(clean_sr - deg_sr)
        if drops:
            variant_drops[v] = float(np.mean(drops))

    if not variant_drops:
        return

    sorted_items = sorted(variant_drops.items(), key=lambda x: x[1], reverse=True)
    labels = [x[0] for x in sorted_items]
    values = [x[1] for x in sorted_items]

    fig, ax = plt.subplots(figsize=(10, max(4, len(labels) * 0.35)))
    colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in values]
    bars = ax.barh(range(len(labels)), values, color=colors, alpha=0.7)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Mean Success Rate Drop from Clean", fontsize=9)
    ax.set_title("Degradation Sensitivity Ranking (Planning)", fontweight="bold", pad=8)
    ax.grid(True, alpha=0.3, axis="x")

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=7)

    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(plot_dir / "sensitivity_ranking.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_planner_comparison(data: dict, models: list[str], plot_dir: Path) -> None:
    """Radar chart comparing planners across metrics (averaged over variants + models)."""
    metrics = ["success_rate", "path_found_rate", "mean_planning_time_ms"]
    metric_labels = ["Success Rate", "Path Found Rate", "Speed (inv time)"]

    planner_avgs: dict[str, list[float]] = {}
    for planner in PLANNERS:
        avgs = []
        for metric in metrics:
            vals = []
            for m in models:
                for v in ALL_ORDERED:
                    val = _get(data, m, v, planner, metric)
                    if val is not None:
                        vals.append(val)
            if metric == "mean_planning_time_ms":
                avg = 1.0 / (1.0 + np.mean(vals)) if vals else 0
            else:
                avg = np.mean(vals) if vals else 0
            avgs.append(avg)
        # Path efficiency from ratio
        ratio_vals = []
        for m in models:
            for v in ALL_ORDERED:
                val = _get(data, m, v, planner, "mean_path_length_ratio")
                if val is not None:
                    ratio_vals.append(val)
        avgs.append(1.0 / max(1e-6, np.mean(ratio_vals)) if ratio_vals else 0)
        planner_avgs[planner] = avgs

    metric_labels.append("Path Efficiency")
    n_metrics = len(metric_labels)

    all_vals = np.array(list(planner_avgs.values()))
    if all_vals.shape[0] == 0:
        return
    maxes = all_vals.max(axis=0)
    maxes[maxes == 0] = 1

    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    for planner in PLANNERS:
        vals = [v / m for v, m in zip(planner_avgs[planner], maxes)]
        vals += vals[:1]
        ax.plot(angles, vals, "o-", label=PLANNER_LABELS[planner],
                color=PLANNER_COLORS[planner], linewidth=2, markersize=5)
        ax.fill(angles, vals, color=PLANNER_COLORS[planner], alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_labels, fontsize=9)
    ax.set_title("Planner Comparison (Radar)", fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=8)
    plt.tight_layout()
    plt.savefig(plot_dir / "planner_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_model_sensitivity(data: dict, models: list[str], plot_dir: Path) -> None:
    """Per seg-model success rate across all variants (A* only)."""
    present = [v for v in ALL_ORDERED
               if any(_get(data, m, v, "astar_cost", "success_rate") is not None for m in models)]
    if not present:
        return

    fig, ax = plt.subplots(figsize=(16, 5))
    for model in models:
        success = []
        for v in present:
            val = _get(data, model, v, "astar_cost", "success_rate")
            success.append(val if val is not None else np.nan)
        ax.plot(range(len(present)), success, "o-", label=MODEL_LABELS.get(model, model),
                color=MODEL_COLORS.get(model, "#888888"), linewidth=1.5, markersize=4, alpha=0.8)

    ax.set_xticks(range(len(present)))
    ax.set_xticklabels(present, fontsize=6, rotation=60, ha="right")
    ax.set_ylabel("Success Rate (A* Cost)", fontsize=9)
    ax.set_title("Per-Model Planning Success Across Variants", fontweight="bold", pad=8)
    ax.legend(fontsize=7, ncol=5, framealpha=0.8)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.05)
    plt.tight_layout()
    plt.savefig(plot_dir / "model_sensitivity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print("Loading planning experiment results...")
    data, available_models = load_data()

    if not available_models:
        print("No results found in outputs/phase7_planning/. Run experiments first.")
        return

    print(f"  Found {len(available_models)} seg models: {available_models}")

    report_dir = REPO_ROOT / "outputs" / "reports" / "planning_full_degradation"
    plot_dir = report_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    write_csv(data, available_models, report_dir / "planning_all_variants.csv")

    print("  Generating plots...")

    plot_quant_sweep(data, available_models, plot_dir)
    print("    quantization_sweep.png")

    plot_param_sweep(data, available_models, plot_dir, "Read Noise Sweep",
                     GROUPS["Read Noise Sweep"], READ_NOISE_SIGMA,
                     "Read Noise sigma", "read_noise_sweep.png")
    print("    read_noise_sweep.png")

    plot_param_sweep(data, available_models, plot_dir, "Gain Sweep",
                     GROUPS["Gain Sweep"], GAIN_VALUES,
                     "Gain Factor", "gain_sweep.png")
    print("    gain_sweep.png")

    plot_param_sweep(data, available_models, plot_dir, "Offset Sweep",
                     GROUPS["Offset Sweep"], OFFSET_VALUES,
                     "Offset Value", "offset_sweep.png")
    print("    offset_sweep.png")

    plot_param_sweep(data, available_models, plot_dir, "Clipping Sweep",
                     GROUPS["Clipping Sweep"], CLIP_VALUES,
                     "Clip Max", "clipping_sweep.png")
    print("    clipping_sweep.png")

    plot_multi_effect(data, available_models, plot_dir)
    print("    multi_effect_comparison.png")

    plot_success_heatmap(data, available_models, plot_dir)
    print("    success_heatmap.png")

    plot_path_ratio_heatmap(data, available_models, plot_dir)
    print("    path_ratio_heatmap.png")

    plot_sensitivity_ranking(data, available_models, plot_dir)
    print("    sensitivity_ranking.png")

    plot_planner_comparison(data, available_models, plot_dir)
    print("    planner_comparison.png")

    plot_model_sensitivity(data, available_models, plot_dir)
    print("    model_sensitivity.png")

    print(f"\nDone. Report saved to {report_dir}")


if __name__ == "__main__":
    main()
