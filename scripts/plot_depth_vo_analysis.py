"""Generate analysis plots for Phase 5b depth estimation and visual odometry.

Reads summary.json from all model runs and produces:
1. Bar chart: clean baseline comparison across models
2. Heatmap: degradation sensitivity (model x variant)
3. Line plot: graceful degradation curves (quantization sweep)
4. Radar chart: multi-metric comparison for top models
5. Scatter: robustness vs accuracy trade-off
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPTH_DIR = REPO_ROOT / "outputs" / "phase5b_depth"
VO_DIR = REPO_ROOT / "outputs" / "phase5b_vo"
OUT_DIR = REPO_ROOT / "outputs" / "phase5b_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Nice display names ──────────────────────────────────────────────
MODEL_DISPLAY = {
    "depth_unet": "U-Net",
    "depth_dwsnet": "DWSNet",
    "depth_resnet": "ResNet-FPN",
    "depth_transformer": "Transformer",
    "depth_hrnet": "HRNet",
    "vo_direct": "Direct",
    "vo_siamese": "Siamese",
    "vo_recurrent": "Recurrent",
    "vo_flownet": "FlowNet",
    "vo_crossattn": "CrossAttn",
}

# Ordered quantization-only variants for sweep curves
QUANT_VARIANTS = ["clean", "q8_clip0_0p8", "q6", "q4", "q3", "q2"]
QUANT_LABELS = ["clean", "q8+clip", "q6", "q4", "q3", "q2"]

# Single-distortion variants for heatmap
SINGLE_VARIANTS = [
    "clean", "q6", "q4", "q3", "q2",
    "q8_rn0p03", "q8_rn0p05", "q8_rn0p1",
    "q8_g0p8", "q8_g1p2", "q8_g1p5",
    "q8_o0p05", "q8_o0p1", "q8_o0p2",
    "q8_clip0_0p6", "q8_clip0_0p8",
    "q8_fpnc0p02_fpnp0p01",
]
SINGLE_LABELS = [
    "clean", "q6", "q4", "q3", "q2",
    "rn.03", "rn.05", "rn.1",
    "g0.8", "g1.2", "g1.5",
    "o.05", "o.1", "o.2",
    "clip.6", "clip.8",
    "fpn",
]


def load_summaries(base_dir: Path) -> dict[str, dict]:
    """Load summary.json for each model, keyed by model_name."""
    results = {}
    for run in sorted(base_dir.iterdir()):
        path = run / "summary.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        name = data["model_name"]
        # Keep latest run if duplicates
        results[name] = data
    return results


def get_metric(evaluation: dict, variant: str, metric: str) -> float | None:
    if variant in evaluation and metric in evaluation[variant]["metrics"]:
        return evaluation[variant]["metrics"][metric]
    return None


# ═══════════════════════════════════════════════════════════════════════
# PLOT 1: Clean baseline bar chart
# ═══════════════════════════════════════════════════════════════════════
def plot_clean_baseline(depth_data, vo_data):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Depth
    ax = axes[0]
    models = sorted(depth_data.keys())
    names = [MODEL_DISPLAY.get(m, m) for m in models]
    abs_rels = [get_metric(depth_data[m]["evaluation"], "clean", "abs_rel") for m in models]
    delta1s = [get_metric(depth_data[m]["evaluation"], "clean", "delta_1") for m in models]

    x = np.arange(len(models))
    w = 0.35
    bars1 = ax.bar(x - w/2, abs_rels, w, label="abs_rel ↓", color="#e74c3c", alpha=0.85)
    ax2 = ax.twinx()
    bars2 = ax2.bar(x + w/2, delta1s, w, label="δ1 ↑", color="#2ecc71", alpha=0.85)
    ax.set_ylabel("abs_rel (lower is better)")
    ax2.set_ylabel("δ1 (higher is better)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15)
    ax.set_title("Depth — Clean Baseline")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    # VO
    ax = axes[1]
    models = sorted(vo_data.keys())
    names = [MODEL_DISPLAY.get(m, m) for m in models]
    ates = [get_metric(vo_data[m]["evaluation"], "clean", "ate") for m in models]
    rots = [get_metric(vo_data[m]["evaluation"], "clean", "rot_error_deg") for m in models]

    x = np.arange(len(models))
    bars1 = ax.bar(x - w/2, ates, w, label="ATE ↓", color="#3498db", alpha=0.85)
    ax2 = ax.twinx()
    bars2 = ax2.bar(x + w/2, rots, w, label="Rot err (°) ↓", color="#e67e22", alpha=0.85)
    ax.set_ylabel("ATE (lower is better)")
    ax2.set_ylabel("Rotation error ° (lower is better)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15)
    ax.set_title("VO — Clean Baseline")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    fig.suptitle("Phase 5b: Clean Baseline Performance", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "1_clean_baseline.png", dpi=150)
    plt.close(fig)
    print(f"  Saved 1_clean_baseline.png")


# ═══════════════════════════════════════════════════════════════════════
# PLOT 2: Degradation heatmap
# ═══════════════════════════════════════════════════════════════════════
def plot_degradation_heatmap(depth_data, vo_data):
    fig, axes = plt.subplots(2, 1, figsize=(16, 10))

    for ax, data, task, metric, cmap in [
        (axes[0], depth_data, "Depth", "abs_rel", "Reds"),
        (axes[1], vo_data, "VO", "ate", "Blues"),
    ]:
        models = sorted(data.keys())
        matrix = []
        for m in models:
            row = []
            ev = data[m]["evaluation"]
            clean_val = get_metric(ev, "clean", metric)
            for v in SINGLE_VARIANTS:
                val = get_metric(ev, v, metric)
                if val is not None and clean_val is not None and clean_val > 0:
                    row.append(val / clean_val)  # ratio to clean
                else:
                    row.append(np.nan)
            matrix.append(row)

        matrix = np.array(matrix)
        im = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=0.8, vmax=max(10, np.nanmax(matrix) * 0.8))
        ax.set_xticks(range(len(SINGLE_LABELS)))
        ax.set_xticklabels(SINGLE_LABELS, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([MODEL_DISPLAY.get(m, m) for m in models])
        ax.set_title(f"{task} — {metric} ratio to clean (1.0 = no degradation)")
        plt.colorbar(im, ax=ax, shrink=0.8, label=f"{metric} / clean")

        # Annotate cells
        for i in range(len(models)):
            for j in range(len(SINGLE_VARIANTS)):
                val = matrix[i, j]
                if not np.isnan(val):
                    color = "white" if val > 5 else "black"
                    ax.text(j, i, f"{val:.1f}x", ha="center", va="center", fontsize=6, color=color)

    fig.suptitle("Degradation Sensitivity Heatmap (ratio to clean baseline)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "2_degradation_heatmap.png", dpi=150)
    plt.close(fig)
    print(f"  Saved 2_degradation_heatmap.png")


# ═══════════════════════════════════════════════════════════════════════
# PLOT 3: Quantization sweep curves
# ═══════════════════════════════════════════════════════════════════════
def plot_quant_sweep(depth_data, vo_data):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Depth abs_rel
    ax = axes[0, 0]
    for m in sorted(depth_data.keys()):
        ev = depth_data[m]["evaluation"]
        vals = [get_metric(ev, v, "abs_rel") for v in QUANT_VARIANTS]
        ax.plot(range(len(QUANT_VARIANTS)), vals, "o-", label=MODEL_DISPLAY.get(m, m), markersize=5)
    ax.set_xticks(range(len(QUANT_LABELS)))
    ax.set_xticklabels(QUANT_LABELS)
    ax.set_ylabel("abs_rel ↓")
    ax.set_title("Depth: Quantization → abs_rel")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Depth delta1
    ax = axes[0, 1]
    for m in sorted(depth_data.keys()):
        ev = depth_data[m]["evaluation"]
        vals = [get_metric(ev, v, "delta_1") for v in QUANT_VARIANTS]
        ax.plot(range(len(QUANT_VARIANTS)), vals, "o-", label=MODEL_DISPLAY.get(m, m), markersize=5)
    ax.set_xticks(range(len(QUANT_LABELS)))
    ax.set_xticklabels(QUANT_LABELS)
    ax.set_ylabel("δ1 ↑")
    ax.set_title("Depth: Quantization → δ1")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # VO ATE
    ax = axes[1, 0]
    for m in sorted(vo_data.keys()):
        ev = vo_data[m]["evaluation"]
        vals = [get_metric(ev, v, "ate") for v in QUANT_VARIANTS]
        ax.plot(range(len(QUANT_VARIANTS)), vals, "o-", label=MODEL_DISPLAY.get(m, m), markersize=5)
    ax.set_xticks(range(len(QUANT_LABELS)))
    ax.set_xticklabels(QUANT_LABELS)
    ax.set_ylabel("ATE ↓")
    ax.set_title("VO: Quantization → ATE")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # VO rotation error
    ax = axes[1, 1]
    for m in sorted(vo_data.keys()):
        ev = vo_data[m]["evaluation"]
        vals = [get_metric(ev, v, "rot_error_deg") for v in QUANT_VARIANTS]
        ax.plot(range(len(QUANT_VARIANTS)), vals, "o-", label=MODEL_DISPLAY.get(m, m), markersize=5)
    ax.set_xticks(range(len(QUANT_LABELS)))
    ax.set_xticklabels(QUANT_LABELS)
    ax.set_ylabel("Rotation error (°) ↓")
    ax.set_title("VO: Quantization → Rotation Error")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.suptitle("Graceful Degradation: Quantization Sweep", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "3_quantization_sweep.png", dpi=150)
    plt.close(fig)
    print(f"  Saved 3_quantization_sweep.png")


# ═══════════════════════════════════════════════════════════════════════
# PLOT 4: Noise sweep curves
# ═══════════════════════════════════════════════════════════════════════
def plot_noise_sweep(depth_data, vo_data):
    noise_variants = ["clean", "q8_rn0p03", "q8_rn0p05", "q8_rn0p1"]
    noise_labels = ["clean", "σ=0.03", "σ=0.05", "σ=0.1"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    for m in sorted(depth_data.keys()):
        ev = depth_data[m]["evaluation"]
        vals = [get_metric(ev, v, "abs_rel") for v in noise_variants]
        ax.plot(range(len(noise_variants)), vals, "o-", label=MODEL_DISPLAY.get(m, m), markersize=6)
    ax.set_xticks(range(len(noise_labels)))
    ax.set_xticklabels(noise_labels)
    ax.set_ylabel("abs_rel ↓")
    ax.set_title("Depth: Additive Noise Sensitivity")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    for m in sorted(vo_data.keys()):
        ev = vo_data[m]["evaluation"]
        vals = [get_metric(ev, v, "ate") for v in noise_variants]
        ax.plot(range(len(noise_variants)), vals, "o-", label=MODEL_DISPLAY.get(m, m), markersize=6)
    ax.set_xticks(range(len(noise_labels)))
    ax.set_xticklabels(noise_labels)
    ax.set_ylabel("ATE ↓")
    ax.set_title("VO: Additive Noise Sensitivity")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.suptitle("Noise Robustness: q8 + Increasing Noise", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "4_noise_sweep.png", dpi=150)
    plt.close(fig)
    print(f"  Saved 4_noise_sweep.png")


# ═══════════════════════════════════════════════════════════════════════
# PLOT 5: Accuracy vs Robustness scatter
# ═══════════════════════════════════════════════════════════════════════
def plot_accuracy_vs_robustness(depth_data, vo_data):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Robustness = mean metric across all non-clean variants
    # Accuracy = clean metric

    ax = axes[0]
    for m in sorted(depth_data.keys()):
        ev = depth_data[m]["evaluation"]
        clean = get_metric(ev, "clean", "abs_rel")
        non_clean = [get_metric(ev, v, "abs_rel") for v in ev if v != "clean"]
        non_clean = [x for x in non_clean if x is not None]
        mean_deg = np.mean(non_clean) if non_clean else 0
        ax.scatter(clean, mean_deg, s=120, zorder=5)
        ax.annotate(MODEL_DISPLAY.get(m, m), (clean, mean_deg),
                    textcoords="offset points", xytext=(8, 5), fontsize=9)
    ax.set_xlabel("Clean abs_rel (accuracy) →")
    ax.set_ylabel("Mean degraded abs_rel (robustness) →")
    ax.set_title("Depth: Accuracy vs Robustness")
    ax.grid(alpha=0.3)
    # Ideal is bottom-left
    ax.annotate("← better", xy=(0.05, 0.05), xycoords="axes fraction",
                fontsize=8, color="green", fontstyle="italic")

    ax = axes[1]
    for m in sorted(vo_data.keys()):
        ev = vo_data[m]["evaluation"]
        clean = get_metric(ev, "clean", "ate")
        non_clean = [get_metric(ev, v, "ate") for v in ev if v != "clean"]
        non_clean = [x for x in non_clean if x is not None]
        mean_deg = np.mean(non_clean) if non_clean else 0
        ax.scatter(clean, mean_deg, s=120, zorder=5)
        ax.annotate(MODEL_DISPLAY.get(m, m), (clean, mean_deg),
                    textcoords="offset points", xytext=(8, 5), fontsize=9)
    ax.set_xlabel("Clean ATE (accuracy) →")
    ax.set_ylabel("Mean degraded ATE (robustness) →")
    ax.set_title("VO: Accuracy vs Robustness")
    ax.grid(alpha=0.3)
    ax.annotate("← better", xy=(0.05, 0.05), xycoords="axes fraction",
                fontsize=8, color="green", fontstyle="italic")

    fig.suptitle("Accuracy vs Robustness Trade-off", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "5_accuracy_vs_robustness.png", dpi=150)
    plt.close(fig)
    print(f"  Saved 5_accuracy_vs_robustness.png")


# ═══════════════════════════════════════════════════════════════════════
# PLOT 6: Distortion-type grouped bar chart
# ═══════════════════════════════════════════════════════════════════════
def plot_distortion_groups(depth_data, vo_data):
    """Show mean metric per distortion category (quantization, noise, gamma, occlusion, clip, fpn)."""
    groups = {
        "Quantization": ["q6", "q4", "q3", "q2"],
        "Noise": ["q8_rn0p03", "q8_rn0p05", "q8_rn0p1"],
        "Gamma": ["q8_g0p8", "q8_g1p2", "q8_g1p5"],
        "Occlusion": ["q8_o0p05", "q8_o0p1", "q8_o0p2"],
        "Clipping": ["q8_clip0_0p6", "q8_clip0_0p8"],
        "FPN noise": ["q8_fpnc0p02_fpnp0p01"],
        "Combined": ["q4_rn0p03", "q4_rn0p03_g1p2",
                      "q8_rn0p03_g1p2_fpnc0p02_fpnp0p01",
                      "q4_rn0p03_g1p2_o0p05_clip0_0p8_fpnc0p02_fpnp0p01"],
    }

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for ax, data, task, metric in [
        (axes[0], depth_data, "Depth", "abs_rel"),
        (axes[1], vo_data, "VO", "ate"),
    ]:
        models = sorted(data.keys())
        x = np.arange(len(groups))
        width = 0.8 / len(models)

        for i, m in enumerate(models):
            ev = data[m]["evaluation"]
            clean_val = get_metric(ev, "clean", metric)
            means = []
            for gname, gvars in groups.items():
                vals = [get_metric(ev, v, metric) for v in gvars]
                vals = [v for v in vals if v is not None]
                if vals and clean_val and clean_val > 0:
                    means.append(np.mean(vals) / clean_val)
                else:
                    means.append(0)
            ax.bar(x + i * width - 0.4 + width/2, means, width,
                   label=MODEL_DISPLAY.get(m, m), alpha=0.85)

        ax.set_xticks(x)
        ax.set_xticklabels(list(groups.keys()), rotation=25, ha="right")
        ax.set_ylabel(f"{metric} ratio to clean")
        ax.axhline(y=1, color="gray", linestyle="--", alpha=0.5)
        ax.set_title(f"{task}: Mean Degradation by Distortion Type")
        ax.legend(fontsize=7, ncol=2)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Impact by Distortion Category (ratio to clean)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "6_distortion_groups.png", dpi=150)
    plt.close(fig)
    print(f"  Saved 6_distortion_groups.png")


# ═══════════════════════════════════════════════════════════════════════
# PLOT 7: Training curves
# ═══════════════════════════════════════════════════════════════════════
def plot_training_curves(depth_data, vo_data):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, base_dir, data, task, val_key in [
        (axes[0], DEPTH_DIR, depth_data, "Depth", "abs_rel"),
        (axes[1], VO_DIR, vo_data, "VO", "ate"),
    ]:
        for m in sorted(data.keys()):
            run_dir = Path(data[m]["run_dir"])
            history_path = run_dir / "history.jsonl"
            if not history_path.exists():
                continue
            epochs, vals = [], []
            with open(history_path) as f:
                for line in f:
                    rec = json.loads(line)
                    epochs.append(rec.get("epoch", len(epochs)+1))
                    val_dict = rec.get("val", {})
                    vals.append(val_dict.get(val_key))
            vals_clean = [(e, v) for e, v in zip(epochs, vals) if v is not None]
            if vals_clean:
                es, vs = zip(*vals_clean)
                ax.plot(es, vs, label=MODEL_DISPLAY.get(m, m), alpha=0.8)

        ax.set_xlabel("Epoch")
        ax.set_ylabel(f"val_{val_key}")
        ax.set_title(f"{task}: Validation {val_key} over Epochs")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle("Training Convergence", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "7_training_curves.png", dpi=150)
    plt.close(fig)
    print(f"  Saved 7_training_curves.png")


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════
def main():
    print("Loading summaries...")
    depth_data = load_summaries(DEPTH_DIR)
    vo_data = load_summaries(VO_DIR)
    print(f"  Depth models: {list(depth_data.keys())}")
    print(f"  VO models: {list(vo_data.keys())}")

    if not depth_data or not vo_data:
        print("ERROR: No data found!")
        return 1

    print("\nGenerating plots...")
    plot_clean_baseline(depth_data, vo_data)
    plot_degradation_heatmap(depth_data, vo_data)
    plot_quant_sweep(depth_data, vo_data)
    plot_noise_sweep(depth_data, vo_data)
    plot_accuracy_vs_robustness(depth_data, vo_data)
    plot_distortion_groups(depth_data, vo_data)
    plot_training_curves(depth_data, vo_data)

    print(f"\nAll plots saved to {OUT_DIR}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
