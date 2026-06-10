"""Generate comprehensive segmentation degradation report with CSV and plots."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS = [
    "enet", "fastscnn", "bisenetv2_small", "topformer", "seaformer",
    "tinyunet", "segnet", "deeplabv3_lite", "mobilenetv3_seg", "icnet",
]
MODEL_LABELS = {
    "enet": "ENet",
    "fastscnn": "FastSCNN",
    "bisenetv2_small": "BiSENetV2-S",
    "topformer": "TopFormer",
    "seaformer": "SeaFormer",
    "tinyunet": "TinyUNet",
    "segnet": "SegNet",
    "deeplabv3_lite": "DeepLabV3-L",
    "mobilenetv3_seg": "MobNetV3",
    "icnet": "ICNet",
}
COLORS = {
    "enet": "#e74c3c",
    "fastscnn": "#3498db",
    "bisenetv2_small": "#2ecc71",
    "topformer": "#9b59b6",
    "seaformer": "#e67e22",
    "tinyunet": "#1abc9c",
    "segnet": "#34495e",
    "deeplabv3_lite": "#f1c40f",
    "mobilenetv3_seg": "#e91e63",
    "icnet": "#00bcd4",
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

ALL_ORDERED = []
for variants in GROUPS.values():
    ALL_ORDERED.extend(variants)


def load_data() -> tuple[dict, set]:
    data = {}
    all_variants = set()
    for model in MODELS:
        run_dir = REPO_ROOT / f"outputs/phase5/seg_degradation_{model}"
        model_data = {}
        eval_dir = run_dir / "eval"
        if eval_dir.exists():
            for vdir in sorted(eval_dir.iterdir()):
                sf = vdir / "summary.json"
                if sf.exists():
                    with open(sf) as f:
                        model_data[vdir.name] = json.load(f)
                    all_variants.add(vdir.name)
        data[model] = model_data
    return data, all_variants


def get_iou(data: dict, model: str, variant: str) -> float:
    return data[model].get(variant, {}).get("metrics", {}).get("iou", 0)


def get_dice(data: dict, model: str, variant: str) -> float:
    return data[model].get(variant, {}).get("metrics", {}).get("dice", 0)


def write_csv(data: dict, all_variants: set, out_dir: Path) -> None:
    csv_path = out_dir / "seg_all_variants.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "variant", "model", "iou", "dice", "precision", "recall", "accuracy", "mean_loss"])
        for group_name, variants in GROUPS.items():
            for variant in variants:
                for model in MODELS:
                    if variant in data[model]:
                        m = data[model][variant]["metrics"]
                        w.writerow([
                            group_name, variant, MODEL_LABELS[model],
                            f"{m.get('iou',0):.4f}", f"{m.get('dice',0):.4f}",
                            f"{m.get('precision',0):.4f}", f"{m.get('recall',0):.4f}",
                            f"{m.get('accuracy',0):.4f}", f"{m.get('mean_loss',0):.4f}",
                        ])
    print(f"CSV: {csv_path}")


def plot_quantization_sweep(data: dict, plot_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    bits = [2, 3, 4, 6, 8]
    bit_variants = ["q2", "q3", "q4", "q6", "clean"]
    for model in MODELS:
        ious = [get_iou(data, model, v) for v in bit_variants]
        dices = [get_dice(data, model, v) for v in bit_variants]
        axes[0].plot(bits, ious, "o-", label=MODEL_LABELS[model], color=COLORS[model], linewidth=2)
        axes[1].plot(bits, dices, "o-", label=MODEL_LABELS[model], color=COLORS[model], linewidth=2)
    axes[0].set_xlabel("Quantization Bits"); axes[0].set_ylabel("IoU"); axes[0].set_title("IoU vs Quantization Bits")
    axes[1].set_xlabel("Quantization Bits"); axes[1].set_ylabel("Dice"); axes[1].set_title("Dice vs Quantization Bits")
    for ax in axes:
        ax.legend(); ax.grid(True, alpha=0.3); ax.set_xticks(bits)
    plt.tight_layout(); plt.savefig(plot_dir / "quantization_sweep.png", dpi=150); plt.close()


def plot_read_noise_sweep(data: dict, plot_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    stds = [0, 0.03, 0.05, 0.1]
    variants = ["clean", "q8_rn0p03", "q8_rn0p05", "q8_rn0p1"]
    for model in MODELS:
        ious = [get_iou(data, model, v) for v in variants]
        ax.plot(stds, ious, "o-", label=MODEL_LABELS[model], color=COLORS[model], linewidth=2)
    ax.set_xlabel("Read Noise σ"); ax.set_ylabel("IoU"); ax.set_title("IoU vs Read Noise")
    ax.legend(); ax.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(plot_dir / "read_noise_sweep.png", dpi=150); plt.close()


def plot_gain_sweep(data: dict, plot_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    gains = [0.8, 1.0, 1.2, 1.5]
    variants = ["q8_g0p8", "clean", "q8_g1p2", "q8_g1p5"]
    for model in MODELS:
        ious = [get_iou(data, model, v) for v in variants]
        ax.plot(gains, ious, "o-", label=MODEL_LABELS[model], color=COLORS[model], linewidth=2)
    ax.set_xlabel("Gain"); ax.set_ylabel("IoU"); ax.set_title("IoU vs Gain Error")
    ax.legend(); ax.grid(True, alpha=0.3)
    ax.axvline(x=1.0, color="gray", linestyle="--", alpha=0.5, label="Ideal")
    plt.tight_layout(); plt.savefig(plot_dir / "gain_sweep.png", dpi=150); plt.close()


def plot_offset_sweep(data: dict, plot_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    offsets = [0, 0.05, 0.1, 0.2]
    variants = ["clean", "q8_o0p05", "q8_o0p1", "q8_o0p2"]
    for model in MODELS:
        ious = [get_iou(data, model, v) for v in variants]
        ax.plot(offsets, ious, "o-", label=MODEL_LABELS[model], color=COLORS[model], linewidth=2)
    ax.set_xlabel("Offset"); ax.set_ylabel("IoU"); ax.set_title("IoU vs Offset Error")
    ax.legend(); ax.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(plot_dir / "offset_sweep.png", dpi=150); plt.close()


def plot_clipping_sweep(data: dict, plot_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    clip_maxes = [0.6, 0.8, 1.0]
    variants = ["q8_clip0_0p6", "q8_clip0_0p8", "clean"]
    for model in MODELS:
        ious = [get_iou(data, model, v) for v in variants]
        ax.plot(clip_maxes, ious, "o-", label=MODEL_LABELS[model], color=COLORS[model], linewidth=2)
    ax.set_xlabel("Clip Max"); ax.set_ylabel("IoU"); ax.set_title("IoU vs Dynamic Range Clipping")
    ax.legend(); ax.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(plot_dir / "clipping_sweep.png", dpi=150); plt.close()


def plot_multi_effect(data: dict, plot_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(18, 7))
    variants = [
        "clean", "q4_rn0p03", "q4_rn0p03_g1p2",
        "q8_rn0p03_g1p2_fpnc0p02_fpnp0p01",
        "q4_rn0p03_g1p2_o0p05_clip0_0p8_fpnc0p02_fpnp0p01",
    ]
    labels = ["Clean", "4-bit\n+Noise", "4-bit\n+Noise+Gain", "8-bit Triple\n(Noise+Gain+FPN)", "Worst Case\n(All effects)"]
    x = np.arange(len(variants))
    width = 0.08
    for i, model in enumerate(MODELS):
        ious = [get_iou(data, model, v) for v in variants]
        bars = ax.bar(x + i * width, ious, width, label=MODEL_LABELS[model], color=COLORS[model])
        for bar, iou in zip(bars, ious):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{iou:.3f}", ha="center", va="bottom", fontsize=6)
    ax.set_ylabel("IoU"); ax.set_title("Multi-Effect Degradation Impact on Segmentation")
    ax.set_xticks(x + width * (len(MODELS) - 1) / 2); ax.set_xticklabels(labels, fontsize=9)
    ax.legend(); ax.grid(True, alpha=0.3, axis="y"); ax.set_ylim(0, 1)
    plt.tight_layout(); plt.savefig(plot_dir / "multi_effect_comparison.png", dpi=150); plt.close()


def plot_heatmap(data: dict, all_variants: set, plot_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 12))
    variant_labels = [v for v in ALL_ORDERED if v in all_variants]
    iou_matrix = []
    for variant in variant_labels:
        iou_matrix.append([get_iou(data, model, variant) for model in MODELS])
    iou_arr = np.array(iou_matrix)
    im = ax.imshow(iou_arr, cmap="RdYlGn", aspect="auto", vmin=0.2, vmax=0.9)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS])
    ax.set_yticks(range(len(variant_labels)))
    ax.set_yticklabels(variant_labels, fontsize=8)
    for i in range(len(variant_labels)):
        for j in range(len(MODELS)):
            ax.text(j, i, f"{iou_arr[i, j]:.3f}", ha="center", va="center", fontsize=7)
    plt.colorbar(im, ax=ax, label="IoU")
    ax.set_title("Segmentation IoU Heatmap: All Variants x Models")
    plt.tight_layout(); plt.savefig(plot_dir / "iou_heatmap.png", dpi=150); plt.close()


def plot_sensitivity_ranking(data: dict, all_variants: set, plot_dir: Path) -> None:
    """Bar chart: IoU drop from clean for each degradation, averaged across models."""
    fig, ax = plt.subplots(figsize=(14, 6))
    clean_ious = {model: get_iou(data, model, "clean") for model in MODELS}
    variants = [v for v in ALL_ORDERED if v in all_variants and v != "clean"]

    avg_drops = []
    for v in variants:
        drops = []
        for model in MODELS:
            drop = clean_ious[model] - get_iou(data, model, v)
            drops.append(drop)
        avg_drops.append(np.mean(drops))

    # Sort by severity
    sorted_idx = np.argsort(avg_drops)[::-1]
    sorted_variants = [variants[i] for i in sorted_idx]
    sorted_drops = [avg_drops[i] for i in sorted_idx]

    bars = ax.barh(range(len(sorted_variants)), sorted_drops, color="#e74c3c", alpha=0.7)
    ax.set_yticks(range(len(sorted_variants)))
    ax.set_yticklabels(sorted_variants, fontsize=8)
    ax.set_xlabel("Average IoU Drop from Clean")
    ax.set_title(f"Degradation Severity Ranking (avg across {len(MODELS)} models)")
    ax.invert_yaxis(); ax.grid(True, alpha=0.3, axis="x")
    for bar, drop in zip(bars, sorted_drops):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{drop:.3f}", va="center", fontsize=7)
    plt.tight_layout(); plt.savefig(plot_dir / "sensitivity_ranking.png", dpi=150); plt.close()


def main() -> None:
    data, all_variants = load_data()
    out_dir = REPO_ROOT / "outputs" / "reports" / "seg_full_degradation"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(exist_ok=True)

    write_csv(data, all_variants, out_dir)
    plot_quantization_sweep(data, plot_dir)
    plot_read_noise_sweep(data, plot_dir)
    plot_gain_sweep(data, plot_dir)
    plot_offset_sweep(data, plot_dir)
    plot_clipping_sweep(data, plot_dir)
    plot_multi_effect(data, plot_dir)
    plot_heatmap(data, all_variants, plot_dir)
    plot_sensitivity_ranking(data, all_variants, plot_dir)

    print(f"Plots: {plot_dir}")
    print(f"Total plots: {len(list(plot_dir.glob('*.png')))}")
    print("Done!")


if __name__ == "__main__":
    main()
