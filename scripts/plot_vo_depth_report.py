#!/usr/bin/env python3
"""Generate comprehensive VO and Depth visualization plots for the README."""

import json
import os
import sys
from pathlib import Path
from collections import OrderedDict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# ── Config ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
VO_DIR = ROOT / "outputs" / "phase5b_vo"
DEPTH_DIR = ROOT / "outputs" / "phase5b_depth"
OUT_DIR = ROOT / "outputs" / "reports" / "vo_depth_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VARIANT_ORDER = [
    "clean", "q6", "q4", "q3", "q2",
    "q8_rn0p03", "q8_rn0p05", "q8_rn0p1",
    "q8_g0p8", "q8_g1p2", "q8_g1p5",
    "q8_o0p05", "q8_o0p1", "q8_o0p2",
    "q8_clip0_0p8", "q8_clip0_0p6",
    "q8_fpnc0p02_fpnp0p01",
    "q4_rn0p03", "q4_rn0p03_g1p2",
    "q8_rn0p03_g1p2_fpnc0p02_fpnp0p01",
    "q4_rn0p03_g1p2_o0p05_clip0_0p8_fpnc0p02_fpnp0p01",
]

VARIANT_SHORT = {
    "clean": "clean",
    "q6": "q6", "q4": "q4", "q3": "q3", "q2": "q2",
    "q8_rn0p03": "rn0.03", "q8_rn0p05": "rn0.05", "q8_rn0p1": "rn0.1",
    "q8_g0p8": "g0.8", "q8_g1p2": "g1.2", "q8_g1p5": "g1.5",
    "q8_o0p05": "o0.05", "q8_o0p1": "o0.1", "q8_o0p2": "o0.2",
    "q8_clip0_0p8": "clip0.8", "q8_clip0_0p6": "clip0.6",
    "q8_fpnc0p02_fpnp0p01": "FPN",
    "q4_rn0p03": "q4+rn", "q4_rn0p03_g1p2": "q4+rn+g",
    "q8_rn0p03_g1p2_fpnc0p02_fpnp0p01": "8b-triple",
    "q4_rn0p03_g1p2_o0p05_clip0_0p8_fpnc0p02_fpnp0p01": "worst",
}

VARIANT_GROUPS = {
    "Quantization": ["clean", "q6", "q4", "q3", "q2"],
    "Read Noise": ["clean", "q8_rn0p03", "q8_rn0p05", "q8_rn0p1"],
    "Gain": ["clean", "q8_g0p8", "q8_g1p2", "q8_g1p5"],
    "Offset": ["clean", "q8_o0p05", "q8_o0p1", "q8_o0p2"],
    "Clipping": ["clean", "q8_clip0_0p8", "q8_clip0_0p6"],
    "FPN": ["clean", "q8_fpnc0p02_fpnp0p01"],
    "Multi-Effect": ["clean", "q4_rn0p03", "q4_rn0p03_g1p2",
                      "q8_rn0p03_g1p2_fpnc0p02_fpnp0p01",
                      "q4_rn0p03_g1p2_o0p05_clip0_0p8_fpnc0p02_fpnp0p01"],
}

# Energy model (from existing README)
ENERGY_MAP = {
    "clean": 1.926, "q6": 1.705, "q4": 1.649, "q3": 1.640, "q2": 1.636,
    "q8_rn0p03": 1.649, "q8_rn0p05": 1.465, "q8_rn0p1": 1.281,
    "q8_g0p8": 4.919, "q8_g1p2": 4.919, "q8_g1p5": 5.418,
    "q8_o0p05": 1.964, "q8_o0p1": 1.964, "q8_o0p2": 1.964,
    "q8_clip0_0p8": 1.820, "q8_clip0_0p6": 1.737,
    "q8_fpnc0p02_fpnp0p01": 1.941,
    "q4_rn0p03": 1.373, "q4_rn0p03_g1p2": 4.366,
    "q8_rn0p03_g1p2_fpnc0p02_fpnp0p01": 4.658,
    "q4_rn0p03_g1p2_o0p05_clip0_0p8_fpnc0p02_fpnp0p01": 4.413,
}

# ── Data loading ────────────────────────────────────────────────────────────
def load_results(base_dir, prefix):
    """Load all summary.json from model run directories."""
    results = {}
    for d in sorted(base_dir.iterdir()):
        if not d.is_dir() or not d.name.startswith(prefix):
            continue
        summary = d / "summary.json"
        if not summary.exists():
            continue
        with open(summary) as f:
            data = json.load(f)
        model = data["model_name"]
        # Use the latest run for each model
        results[model] = data["evaluation"]
    return results

def load_vo():
    return load_results(VO_DIR, "vo_")

def load_depth():
    return load_results(DEPTH_DIR, "depth_")

# ── Plot helpers ────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10,
    "figure.dpi": 150, "savefig.dpi": 150,
})

MODEL_DISPLAY_VO = {
    "vo_direct": "VO-Direct", "vo_siamese": "VO-Siamese",
    "vo_flownet": "VO-FlowNet", "vo_recurrent": "VO-Recurrent",
    "vo_crossattn": "VO-CrossAttn",
}
MODEL_DISPLAY_DEPTH = {
    "depth_resnet": "ResNet", "depth_unet": "U-Net",
    "depth_dwsnet": "DWSNet", "depth_hrnet": "HRNet",
    "depth_transformer": "Transformer",
}


def plot_heatmap(data, models, metric, title, cmap, out_name, vmin=None, vmax=None,
                 invert=False, display_map=None):
    """Plot a heatmap: rows = variants, cols = models."""
    n_var = len(VARIANT_ORDER)
    n_mod = len(models)
    mat = np.full((n_var, n_mod), np.nan)
    for j, m in enumerate(models):
        if m not in data:
            continue
        for i, v in enumerate(VARIANT_ORDER):
            if v in data[m] and metric in data[m][v]["metrics"]:
                mat[i, j] = data[m][v]["metrics"][metric]

    fig, ax = plt.subplots(figsize=(max(6, n_mod * 1.2), max(8, n_var * 0.42)))
    if invert:
        cmap_obj = plt.cm.get_cmap(cmap).reversed()
    else:
        cmap_obj = plt.cm.get_cmap(cmap)

    im = ax.imshow(mat, aspect="auto", cmap=cmap_obj, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(n_mod))
    xlabels = [display_map.get(m, m) if display_map else m for m in models]
    ax.set_xticklabels(xlabels, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(n_var))
    ax.set_yticklabels([VARIANT_SHORT.get(v, v) for v in VARIANT_ORDER], fontsize=8)
    ax.set_title(title, fontsize=13, fontweight="bold")

    # Annotate cells
    for i in range(n_var):
        for j in range(n_mod):
            val = mat[i, j]
            if np.isnan(val):
                continue
            txt = f"{val:.3f}" if val < 10 else f"{val:.1f}"
            color = "white" if (val > (vmax or mat[~np.isnan(mat)].max()) * 0.6) else "black"
            if invert:
                color = "white" if (val < (vmin or 0) + (((vmax or 1) - (vmin or 0)) * 0.4)) else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7, color=color)

    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
    fig.savefig(OUT_DIR / out_name)
    plt.close(fig)
    print(f"  Saved {out_name}")


def plot_sweep(data, models, metric, title, ylabel, out_name, display_map=None,
               higher_better=True):
    """Plot per-effect sweep lines for each group."""
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    axes = axes.flatten()
    groups = list(VARIANT_GROUPS.items())
    colors = plt.cm.tab10(np.linspace(0, 1, len(models)))

    for idx, (group_name, variants) in enumerate(groups):
        ax = axes[idx]
        for mi, m in enumerate(models):
            if m not in data:
                continue
            vals = []
            for v in variants:
                if v in data[m] and metric in data[m][v]["metrics"]:
                    vals.append(data[m][v]["metrics"][metric])
                else:
                    vals.append(np.nan)
            label = display_map.get(m, m) if display_map else m
            ax.plot(range(len(variants)), vals, "o-", color=colors[mi],
                    label=label, markersize=4, linewidth=1.5)
        ax.set_xticks(range(len(variants)))
        ax.set_xticklabels([VARIANT_SHORT.get(v, v) for v in variants],
                           rotation=45, ha="right", fontsize=8)
        ax.set_title(group_name, fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(alpha=0.3)

    # Last subplot: legend
    ax = axes[-1]
    ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    ax.legend(handles, labels, loc="center", fontsize=10, ncol=1)

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / out_name)
    plt.close(fig)
    print(f"  Saved {out_name}")


def plot_sensitivity_ranking(data, models, metric, title, out_name,
                             display_map=None, higher_better=False):
    """Bar chart ranking variants by average metric change from clean."""
    drops = {}
    for v in VARIANT_ORDER[1:]:  # skip clean
        vals = []
        for m in models:
            if m not in data:
                continue
            clean_val = data[m].get("clean", {}).get("metrics", {}).get(metric, np.nan)
            var_val = data[m].get(v, {}).get("metrics", {}).get(metric, np.nan)
            if not np.isnan(clean_val) and not np.isnan(var_val):
                if higher_better:
                    vals.append(clean_val - var_val)  # positive = worse
                else:
                    vals.append(var_val - clean_val)  # positive = worse
        if vals:
            drops[v] = np.mean(vals)

    sorted_items = sorted(drops.items(), key=lambda x: x[1], reverse=True)
    labels = [VARIANT_SHORT.get(v, v) for v, _ in sorted_items]
    values = [d for _, d in sorted_items]

    fig, ax = plt.subplots(figsize=(8, 9))
    colors = ["#d32f2f" if v > 0 else "#2e7d32" for v in values]
    ax.barh(range(len(labels)), values, color=colors, edgecolor="gray", linewidth=0.5)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel(f"Average {metric} change from clean", fontsize=10)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.axvline(0, color="black", linewidth=0.5)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / out_name)
    plt.close(fig)
    print(f"  Saved {out_name}")


def plot_cross_task_radar(vo_data, depth_data, seg_iou_by_group, mapping_fscore_by_group):
    """Radar chart: VO ATE, Depth abs_rel, Seg IoU, Mapping F-score across degradation groups."""
    categories = ["Quant", "ReadNoise", "Gain", "Offset", "Clipping", "FPN", "Multi"]
    group_keys = list(VARIANT_GROUPS.keys())

    # Compute averages per group for VO (ATE, lower=better → invert for radar)
    vo_models = list(vo_data.keys())
    vo_group_avg = []
    for gk in group_keys:
        variants = VARIANT_GROUPS[gk]
        vals = []
        for m in vo_models:
            for v in variants:
                if v in vo_data[m] and v != "clean":
                    vals.append(vo_data[m][v]["metrics"]["ate"])
        vo_group_avg.append(1.0 / (1.0 + np.mean(vals)) if vals else 0)

    # Depth (abs_rel, lower=better → invert)
    depth_models = list(depth_data.keys())
    depth_group_avg = []
    for gk in group_keys:
        variants = VARIANT_GROUPS[gk]
        vals = []
        for m in depth_models:
            for v in variants:
                if v in depth_data[m] and v != "clean":
                    vals.append(depth_data[m][v]["metrics"]["abs_rel"])
        depth_group_avg.append(1.0 / (1.0 + np.mean(vals)) if vals else 0)

    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]  # close polygon

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    for vals, label, color in [
        (vo_group_avg, "VO (1/(1+ATE))", "#1565C0"),
        (depth_group_avg, "Depth (1/(1+abs_rel))", "#E65100"),
        (seg_iou_by_group, "Seg IoU", "#2E7D32"),
        (mapping_fscore_by_group, "3D Map F-Score", "#6A1B9A"),
    ]:
        if vals is None:
            continue
        v = list(vals) + [vals[0]]
        ax.plot(angles, v, "o-", linewidth=2, label=label, color=color, markersize=4)
        ax.fill(angles, v, alpha=0.1, color=color)

    ax.set_thetagrids([a * 180 / np.pi for a in angles[:-1]], categories, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_title("Cross-Task Robustness Radar\n(higher = more robust)", fontsize=13,
                 fontweight="bold", pad=20)
    ax.legend(loc="lower right", bbox_to_anchor=(1.3, 0), fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "cross_task_radar.png")
    plt.close(fig)
    print("  Saved cross_task_radar.png")


def plot_energy_pareto(vo_data, depth_data):
    """Energy vs task quality Pareto plot."""
    vo_models = list(vo_data.keys())
    depth_models = list(depth_data.keys())

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Panel 1: Energy vs VO ATE
    ax = axes[0]
    for v in VARIANT_ORDER:
        if v not in ENERGY_MAP:
            continue
        energy = ENERGY_MAP[v]
        ates = [vo_data[m][v]["metrics"]["ate"] for m in vo_models
                if v in vo_data[m]]
        if not ates:
            continue
        ate = np.mean(ates)
        color = "#2E7D32" if v.startswith("q8_clip") else (
            "#d32f2f" if "g0p8" in v or "g1p2" in v or "g1p5" in v else "#1565C0"
        )
        ax.scatter(energy, ate, color=color, s=60, zorder=5, edgecolors="black", linewidth=0.5)
        ax.annotate(VARIANT_SHORT.get(v, v), (energy, ate), fontsize=7,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Energy (μJ/frame)", fontsize=11)
    ax.set_ylabel("VO ATE (m) ↓", fontsize=11)
    ax.set_title("Energy vs VO Accuracy", fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)

    # Panel 2: Energy vs Depth abs_rel
    ax = axes[1]
    for v in VARIANT_ORDER:
        if v not in ENERGY_MAP:
            continue
        energy = ENERGY_MAP[v]
        rels = [depth_data[m][v]["metrics"]["abs_rel"] for m in depth_models
                if v in depth_data[m]]
        if not rels:
            continue
        rel = np.mean(rels)
        color = "#2E7D32" if v.startswith("q8_clip") else (
            "#d32f2f" if "g0p8" in v or "g1p2" in v or "g1p5" in v else "#1565C0"
        )
        ax.scatter(energy, rel, color=color, s=60, zorder=5, edgecolors="black", linewidth=0.5)
        ax.annotate(VARIANT_SHORT.get(v, v), (energy, rel), fontsize=7,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Energy (μJ/frame)", fontsize=11)
    ax.set_ylabel("Depth abs_rel ↓", fontsize=11)
    ax.set_title("Energy vs Depth Accuracy", fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)

    # Panel 3: Energy vs Depth δ₁
    ax = axes[2]
    for v in VARIANT_ORDER:
        if v not in ENERGY_MAP:
            continue
        energy = ENERGY_MAP[v]
        d1s = [depth_data[m][v]["metrics"]["delta_1"] for m in depth_models
               if v in depth_data[m]]
        if not d1s:
            continue
        d1 = np.mean(d1s)
        color = "#2E7D32" if v.startswith("q8_clip") else (
            "#d32f2f" if "g0p8" in v or "g1p2" in v or "g1p5" in v else "#1565C0"
        )
        ax.scatter(energy, d1, color=color, s=60, zorder=5, edgecolors="black", linewidth=0.5)
        ax.annotate(VARIANT_SHORT.get(v, v), (energy, d1), fontsize=7,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Energy (μJ/frame)", fontsize=11)
    ax.set_ylabel("Depth δ₁ ↑", fontsize=11)
    ax.set_title("Energy vs Depth δ₁", fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#2E7D32', markersize=8, label='Clipping (energy-saving)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#d32f2f', markersize=8, label='Gain (energy-costly)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#1565C0', markersize=8, label='Other variants'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=3, fontsize=10,
               bbox_to_anchor=(0.5, -0.05))

    fig.suptitle("Circuit Energy vs Downstream Task Quality — Pareto Analysis",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "energy_pareto_vo_depth.png")
    plt.close(fig)
    print("  Saved energy_pareto_vo_depth.png")


def plot_robot_task_analysis(vo_data, depth_data):
    """Robot-specific task analysis: navigation safety thresholds."""
    vo_models = list(vo_data.keys())
    depth_models = list(depth_data.keys())

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Panel 1: VO — which variants are safe for navigation?
    ax = axes[0]
    # Navigation safety: ATE < 0.5m (safe), 0.5-1.0 (risky), >1.0 (unsafe)
    variant_ate = {}
    for v in VARIANT_ORDER:
        ates = [vo_data[m][v]["metrics"]["ate"] for m in vo_models if v in vo_data[m]]
        if ates:
            variant_ate[v] = (np.mean(ates), np.std(ates))

    labels = [VARIANT_SHORT.get(v, v) for v in variant_ate]
    means = [variant_ate[v][0] for v in variant_ate]
    stds = [variant_ate[v][1] for v in variant_ate]
    colors = ["#2E7D32" if m < 0.5 else "#FF8F00" if m < 1.0 else "#d32f2f"
              for m in means]

    y_pos = range(len(labels))
    ax.barh(y_pos, means, xerr=stds, color=colors, edgecolor="gray",
            linewidth=0.5, capsize=3)
    ax.axvline(0.5, color="orange", linestyle="--", linewidth=1.5, label="Risky threshold (0.5m)")
    ax.axvline(1.0, color="red", linestyle="--", linewidth=1.5, label="Unsafe threshold (1.0m)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Mean ATE (m)", fontsize=11)
    ax.set_title("VO: Navigation Safety by Variant\n(Green=Safe, Yellow=Risky, Red=Unsafe)",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.3)

    # Panel 2: Depth — which variants maintain usable depth?
    ax = axes[1]
    # Depth safety: δ₁ > 0.8 (good), 0.5-0.8 (degraded), <0.5 (unusable)
    variant_d1 = {}
    for v in VARIANT_ORDER:
        d1s = [depth_data[m][v]["metrics"]["delta_1"] for m in depth_models
               if v in depth_data[m]]
        if d1s:
            variant_d1[v] = (np.mean(d1s), np.std(d1s))

    labels2 = [VARIANT_SHORT.get(v, v) for v in variant_d1]
    means2 = [variant_d1[v][0] for v in variant_d1]
    stds2 = [variant_d1[v][1] for v in variant_d1]
    colors2 = ["#2E7D32" if m > 0.8 else "#FF8F00" if m > 0.5 else "#d32f2f"
               for m in means2]

    y_pos2 = range(len(labels2))
    ax.barh(y_pos2, means2, xerr=stds2, color=colors2, edgecolor="gray",
            linewidth=0.5, capsize=3)
    ax.axvline(0.8, color="orange", linestyle="--", linewidth=1.5, label="Degraded threshold (δ₁=0.8)")
    ax.axvline(0.5, color="red", linestyle="--", linewidth=1.5, label="Unusable threshold (δ₁=0.5)")
    ax.set_yticks(y_pos2)
    ax.set_yticklabels(labels2, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Mean δ₁ (higher = better)", fontsize=11)
    ax.set_title("Depth: Estimation Quality by Variant\n(Green=Good, Yellow=Degraded, Red=Unusable)",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle("Robot Task Safety Analysis Under Circuit Degradation",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "robot_task_safety.png")
    plt.close(fig)
    print("  Saved robot_task_safety.png")


def plot_circuit_cascade(vo_data, depth_data):
    """Circuit-level degradation cascade: show how each circuit block maps to task degradation."""
    # Circuit blocks: ADC, SF (noise), PGA (gain), Offset, Clipping, FPN
    circuit_blocks = OrderedDict([
        ("ADC\n(Quantization)", {"variants": ["q6", "q4", "q3", "q2"],
                                  "energy_range": "1.64–1.71 μJ"}),
        ("Source Follower\n(Read Noise)", {"variants": ["q8_rn0p03", "q8_rn0p05", "q8_rn0p1"],
                                            "energy_range": "1.28–1.65 μJ"}),
        ("PGA\n(Gain)", {"variants": ["q8_g0p8", "q8_g1p2", "q8_g1p5"],
                          "energy_range": "4.92–5.42 μJ"}),
        ("Dark Level\n(Offset)", {"variants": ["q8_o0p05", "q8_o0p1", "q8_o0p2"],
                                   "energy_range": "1.96 μJ"}),
        ("ADC Swing\n(Clipping)", {"variants": ["q8_clip0_0p8", "q8_clip0_0p6"],
                                    "energy_range": "1.74–1.82 μJ"}),
        ("FPN Correction\n(Fixed-Pattern)", {"variants": ["q8_fpnc0p02_fpnp0p01"],
                                              "energy_range": "1.94 μJ"}),
    ])

    vo_models = list(vo_data.keys())
    depth_models = list(depth_data.keys())

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # Get clean baselines
    vo_clean = np.mean([vo_data[m]["clean"]["metrics"]["ate"] for m in vo_models])
    depth_clean = np.mean([depth_data[m]["clean"]["metrics"]["delta_1"] for m in depth_models])

    block_names = list(circuit_blocks.keys())
    x = np.arange(len(block_names))
    width = 0.35

    # VO: max ATE degradation per circuit block
    ax = axes[0]
    vo_max_degrad = []
    vo_min_degrad = []
    for block, info in circuit_blocks.items():
        block_ates = []
        for v in info["variants"]:
            ates = [vo_data[m][v]["metrics"]["ate"] for m in vo_models if v in vo_data[m]]
            if ates:
                block_ates.append(np.mean(ates))
        if block_ates:
            vo_max_degrad.append(max(block_ates) - vo_clean)
            vo_min_degrad.append(min(block_ates) - vo_clean)
        else:
            vo_max_degrad.append(0)
            vo_min_degrad.append(0)

    bars = ax.bar(x, vo_max_degrad, width, label="Worst variant", color="#d32f2f", alpha=0.8)
    ax.bar(x, vo_min_degrad, width, label="Best variant", color="#FF8F00", alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(block_names, fontsize=8, rotation=30, ha="right")
    ax.set_ylabel("ΔATE from clean (m)", fontsize=11)
    ax.set_title("VO: Per-Circuit-Block Max Degradation", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    # Depth: max δ₁ drop per circuit block
    ax = axes[1]
    depth_max_drop = []
    depth_min_drop = []
    for block, info in circuit_blocks.items():
        block_d1s = []
        for v in info["variants"]:
            d1s = [depth_data[m][v]["metrics"]["delta_1"] for m in depth_models
                   if v in depth_data[m]]
            if d1s:
                block_d1s.append(np.mean(d1s))
        if block_d1s:
            depth_max_drop.append(depth_clean - min(block_d1s))
            depth_min_drop.append(depth_clean - max(block_d1s))
        else:
            depth_max_drop.append(0)
            depth_min_drop.append(0)

    ax.bar(x, depth_max_drop, width, label="Worst variant", color="#d32f2f", alpha=0.8)
    ax.bar(x, depth_min_drop, width, label="Best variant", color="#FF8F00", alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(block_names, fontsize=8, rotation=30, ha="right")
    ax.set_ylabel("Δδ₁ drop from clean", fontsize=11)
    ax.set_title("Depth: Per-Circuit-Block Max Degradation", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Circuit Block → Task Degradation Mapping", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "circuit_block_degradation.png")
    plt.close(fig)
    print("  Saved circuit_block_degradation.png")


def plot_model_comparison_bar(data, models, metric, title, ylabel, out_name,
                              display_map=None, higher_better=True):
    """Grouped bar chart: clean vs key variants for each model."""
    key_variants = ["clean", "q8_clip0_0p8", "q6", "q4", "q8_rn0p03", "q4_rn0p03",
                    "q4_rn0p03_g1p2_o0p05_clip0_0p8_fpnc0p02_fpnp0p01"]
    key_short = [VARIANT_SHORT.get(v, v) for v in key_variants]

    n_models = len(models)
    n_vars = len(key_variants)
    x = np.arange(n_models)
    width = 0.12
    colors_v = plt.cm.Set2(np.linspace(0, 1, n_vars))

    fig, ax = plt.subplots(figsize=(max(10, n_models * 2.5), 6))
    for vi, v in enumerate(key_variants):
        vals = []
        for m in models:
            if m in data and v in data[m] and metric in data[m][v]["metrics"]:
                vals.append(data[m][v]["metrics"][metric])
            else:
                vals.append(0)
        offset = (vi - n_vars / 2 + 0.5) * width
        ax.bar(x + offset, vals, width, label=key_short[vi], color=colors_v[vi],
               edgecolor="gray", linewidth=0.5)

    xlabels = [display_map.get(m, m) if display_map else m for m in models]
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=8, ncol=4, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / out_name)
    plt.close(fig)
    print(f"  Saved {out_name}")


# ── Main ────────────────────────────────────────────────────────────────────
def main():
    print("Loading VO data...")
    vo_data = load_vo()
    print(f"  Found {len(vo_data)} VO models: {list(vo_data.keys())}")

    print("Loading Depth data...")
    depth_data = load_depth()
    print(f"  Found {len(depth_data)} Depth models: {list(depth_data.keys())}")

    vo_models = sorted(vo_data.keys())
    depth_models = sorted(depth_data.keys())

    # ── VO Plots ──
    print("\n=== VO Plots ===")
    plot_heatmap(vo_data, vo_models, "ate",
                 "VO: ATE Heatmap (5 models × 21 variants)", "YlOrRd",
                 "vo_ate_heatmap.png", vmin=0, vmax=1.2,
                 display_map=MODEL_DISPLAY_VO)

    plot_heatmap(vo_data, vo_models, "rot_error_deg",
                 "VO: Rotation Error Heatmap (degrees)", "YlOrRd",
                 "vo_rot_error_heatmap.png", vmin=0, vmax=45,
                 display_map=MODEL_DISPLAY_VO)

    plot_sweep(vo_data, vo_models, "ate",
               "VO: Per-Effect ATE Sweep (5 models)", "ATE (m) ↓",
               "vo_ate_sweep.png", display_map=MODEL_DISPLAY_VO, higher_better=False)

    plot_sweep(vo_data, vo_models, "rot_error_deg",
               "VO: Per-Effect Rotation Error Sweep", "Rot Error (°) ↓",
               "vo_rot_sweep.png", display_map=MODEL_DISPLAY_VO, higher_better=False)

    plot_sensitivity_ranking(vo_data, vo_models, "ate",
                             "VO: Degradation Severity Ranking (by ATE)",
                             "vo_sensitivity_ranking.png",
                             display_map=MODEL_DISPLAY_VO, higher_better=False)

    plot_model_comparison_bar(vo_data, vo_models, "ate",
                              "VO: Model ATE Under Key Variants", "ATE (m) ↓",
                              "vo_model_comparison.png", display_map=MODEL_DISPLAY_VO)

    # ── Depth Plots ──
    print("\n=== Depth Plots ===")
    plot_heatmap(depth_data, depth_models, "abs_rel",
                 "Depth: abs_rel Heatmap (5 models × 21 variants)", "YlOrRd",
                 "depth_absrel_heatmap.png", vmin=0, vmax=2.0,
                 display_map=MODEL_DISPLAY_DEPTH)

    plot_heatmap(depth_data, depth_models, "delta_1",
                 "Depth: δ₁ Heatmap (5 models × 21 variants)", "RdYlGn",
                 "depth_delta1_heatmap.png", vmin=0, vmax=1.0,
                 display_map=MODEL_DISPLAY_DEPTH)

    plot_sweep(depth_data, depth_models, "abs_rel",
               "Depth: Per-Effect abs_rel Sweep (5 models)", "abs_rel ↓",
               "depth_absrel_sweep.png", display_map=MODEL_DISPLAY_DEPTH, higher_better=False)

    plot_sweep(depth_data, depth_models, "delta_1",
               "Depth: Per-Effect δ₁ Sweep (5 models)", "δ₁ ↑",
               "depth_delta1_sweep.png", display_map=MODEL_DISPLAY_DEPTH, higher_better=True)

    plot_sensitivity_ranking(depth_data, depth_models, "abs_rel",
                             "Depth: Degradation Severity Ranking (by abs_rel)",
                             "depth_sensitivity_ranking.png",
                             display_map=MODEL_DISPLAY_DEPTH, higher_better=False)

    plot_model_comparison_bar(depth_data, depth_models, "delta_1",
                              "Depth: Model δ₁ Under Key Variants", "δ₁ ↑",
                              "depth_model_comparison.png", display_map=MODEL_DISPLAY_DEPTH)

    # ── Cross-task & Circuit Analysis ──
    print("\n=== Cross-Task & Circuit Analysis ===")

    # Approximate seg IoU and mapping F-score by group (from README data)
    seg_iou_by_group = [0.66, 0.81, 0.79, 0.69, 0.85, 0.84, 0.81]  # Q, RN, G, O, Clip, FPN, Multi
    mapping_f_by_group = [0.26, 0.14, 0.05, 0.03, 0.84, 0.26, 0.11]

    plot_cross_task_radar(vo_data, depth_data, seg_iou_by_group, mapping_f_by_group)
    plot_energy_pareto(vo_data, depth_data)
    plot_robot_task_analysis(vo_data, depth_data)
    plot_circuit_cascade(vo_data, depth_data)

    print(f"\nAll plots saved to {OUT_DIR}")
    print(f"Total files: {len(list(OUT_DIR.glob('*.png')))}")


if __name__ == "__main__":
    main()
