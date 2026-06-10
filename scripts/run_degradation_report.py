"""Generate a combined segmentation + detection report across all 6 degradation types.

Reads Phase 5 (segmentation) and Phase 5b (detection) run directories and
produces CSV tables, comparison plots, and a JSON summary.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from approx_nav.utils.io import ensure_dir, resolve_path, write_json  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEGRADATION_VARIANTS = [
    "clean",
    "q4",
    "q8_rn0p03",
    "q8_g1p2",
    "q8_o0p05",
    "q8_clip0_0p8",
    "q8_fpnc0p02_fpnp0p01",
]

DEGRADATION_LABELS = {
    "clean": "Clean (baseline)",
    "q4": "Quantization (4-bit)",
    "q8_rn0p03": "Read noise (σ=0.03)",
    "q8_g1p2": "Gain error (g=1.2)",
    "q8_o0p05": "Offset error (o=0.05)",
    "q8_clip0_0p8": "DR clipping [0, 0.8]",
    "q8_fpnc0p02_fpnp0p01": "FPN (col=0.02, pix=0.01)",
}

DEGRADATION_SHORT = {
    "clean": "Clean",
    "q4": "Quant",
    "q8_rn0p03": "ReadN",
    "q8_g1p2": "Gain",
    "q8_o0p05": "Offset",
    "q8_clip0_0p8": "Clip",
    "q8_fpnc0p02_fpnp0p01": "FPN",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Combined seg+det degradation report.")
    parser.add_argument(
        "--seg-run-dirs", nargs="*", type=Path, default=[],
        help="Phase 5 segmentation run directories.",
    )
    parser.add_argument(
        "--det-run-dirs", nargs="*", type=Path, default=[],
        help="Phase 5b detection run directories.",
    )
    parser.add_argument(
        "--variants", nargs="*", default=DEGRADATION_VARIANTS,
        help="Degradation variants to include.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/reports/degradation_combined"),
        help="Output directory for CSVs and plots.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------
# Collect segmentation metrics
# ---------------------------------------------------------------------------

def collect_seg_metrics(
    run_dirs: list[Path],
    variants: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        summary_path = run_dir / "summary.json"
        if not summary_path.exists():
            continue
        summary = _load_json(summary_path)
        model_name = summary.get("learning_baseline", {}).get("model_name", run_dir.name)

        for variant in variants:
            eval_path = run_dir / "eval" / variant / "summary.json"
            if not eval_path.exists():
                continue
            eval_data = _load_json(eval_path)
            metrics = eval_data.get("metrics", {})
            rows.append({
                "task": "segmentation",
                "model_name": model_name,
                "variant_name": variant,
                "variant_label": DEGRADATION_LABELS.get(variant, variant),
                "num_samples": eval_data.get("num_samples", 0),
                "iou": _safe_float(metrics.get("iou")),
                "dice": _safe_float(metrics.get("dice")),
                "precision": _safe_float(metrics.get("precision")),
                "recall": _safe_float(metrics.get("recall")),
                "pixel_accuracy": _safe_float(metrics.get("pixel_accuracy")),
                "mean_loss": _safe_float(metrics.get("mean_loss")),
                "run_dir": str(run_dir),
            })
    return rows


# ---------------------------------------------------------------------------
# Collect detection metrics
# ---------------------------------------------------------------------------

def collect_det_metrics(
    run_dirs: list[Path],
    variants: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        summary_path = run_dir / "summary.json"
        if not summary_path.exists():
            continue
        summary = _load_json(summary_path)
        model_name = summary.get("model_name", run_dir.name)

        for variant in variants:
            eval_path = run_dir / "eval" / variant / "summary.json"
            if not eval_path.exists():
                continue
            eval_data = _load_json(eval_path)
            metrics = eval_data.get("metrics", {})
            rows.append({
                "task": "detection",
                "model_name": model_name,
                "variant_name": variant,
                "variant_label": DEGRADATION_LABELS.get(variant, variant),
                "num_samples": eval_data.get("num_samples", 0),
                "map": _safe_float(metrics.get("map")),
                "ap_50": _safe_float(metrics.get("ap_50")),
                "ap_75": _safe_float(metrics.get("ap_75")),
                "precision": _safe_float(metrics.get("precision")),
                "recall": _safe_float(metrics.get("recall")),
                "mean_loss": _safe_float(metrics.get("mean_loss")),
                "num_gt": _safe_float(metrics.get("num_gt")),
                "num_pred": _safe_float(metrics.get("num_pred")),
                "num_tp": _safe_float(metrics.get("num_tp")),
                "run_dir": str(run_dir),
            })
    return rows


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_grouped_bar(
    seg_rows: list[dict[str, Any]],
    det_rows: list[dict[str, Any]],
    seg_metric: str,
    det_metric: str,
    ylabel: str,
    title: str,
    output_path: Path,
    variants: list[str],
) -> None:
    """Grouped bar chart: seg vs det for each model across variants."""
    # Collect all models
    seg_models = sorted({r["model_name"] for r in seg_rows})
    det_models = sorted({r["model_name"] for r in det_rows})

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)

    # Segmentation subplot
    ax = axes[0]
    ax.set_title("Segmentation")
    x_labels = [DEGRADATION_SHORT.get(v, v) for v in variants]
    x = np.arange(len(variants))
    width = 0.8 / max(len(seg_models), 1)
    for idx, model_name in enumerate(seg_models):
        model_rows = {r["variant_name"]: r for r in seg_rows if r["model_name"] == model_name}
        values = [float(model_rows[v][seg_metric] or 0) if v in model_rows else 0 for v in variants]
        ax.bar(x + idx * width - 0.4 + width / 2, values, width, label=model_name)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Detection subplot
    ax = axes[1]
    ax.set_title("Detection")
    width = 0.8 / max(len(det_models), 1)
    for idx, model_name in enumerate(det_models):
        model_rows = {r["variant_name"]: r for r in det_rows if r["model_name"] == model_name}
        values = [float(model_rows[v][det_metric] or 0) if v in model_rows else 0 for v in variants]
        ax.bar(x + idx * width - 0.4 + width / 2, values, width, label=model_name)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def _plot_degradation_radar(
    seg_rows: list[dict[str, Any]],
    det_rows: list[dict[str, Any]],
    output_path: Path,
    variants: list[str],
) -> None:
    """Radar plot showing degradation impact on seg IoU and det AP@50."""
    labels = [DEGRADATION_SHORT.get(v, v) for v in variants]
    N = len(labels)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    # Average across models
    for task_name, rows, metric_key in [("Seg IoU", seg_rows, "iou"), ("Det AP@50", det_rows, "ap_50")]:
        values = []
        for v in variants:
            variant_rows = [r for r in rows if r["variant_name"] == v]
            vals = [float(r[metric_key] or 0) for r in variant_rows if r.get(metric_key) is not None]
            values.append(np.mean(vals) if vals else 0)
        values += values[:1]
        ax.plot(angles, values, "o-", linewidth=2, label=task_name)
        ax.fill(angles, values, alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", bbox_to_anchor=(1.2, 1.0))
    ax.set_title("Degradation Impact Overview", pad=20, fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def _plot_per_model_lines(
    rows: list[dict[str, Any]],
    metric_key: str,
    ylabel: str,
    title: str,
    output_path: Path,
    variants: list[str],
) -> None:
    """Line plot: metric vs degradation variant for each model."""
    models = sorted({r["model_name"] for r in rows})
    x = np.arange(len(variants))
    x_labels = [DEGRADATION_SHORT.get(v, v) for v in variants]

    plt.figure(figsize=(10, 5))
    for model_name in models:
        model_rows = {r["variant_name"]: r for r in rows if r["model_name"] == model_name}
        values = [float(model_rows[v][metric_key] or 0) if v in model_rows else 0 for v in variants]
        plt.plot(x, values, "o-", linewidth=2, markersize=6, label=model_name)

    plt.xticks(x, x_labels, rotation=45, ha="right")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    args = parse_args()
    base_dir = Path.cwd()
    seg_run_dirs = [resolve_path(d, base_dir) for d in args.seg_run_dirs]
    det_run_dirs = [resolve_path(d, base_dir) for d in args.det_run_dirs]
    output_dir = ensure_dir(resolve_path(args.output_dir, base_dir))
    plots_dir = ensure_dir(output_dir / "plots")
    variants = args.variants

    # Collect metrics
    seg_rows = collect_seg_metrics(seg_run_dirs, variants)
    det_rows = collect_det_metrics(det_run_dirs, variants)

    # Write CSVs
    _write_csv(output_dir / "segmentation_metrics.csv", seg_rows)
    _write_csv(output_dir / "detection_metrics.csv", det_rows)

    # Combined CSV
    combined_rows: list[dict[str, Any]] = []
    for r in seg_rows:
        combined_rows.append({
            "task": "segmentation",
            "model_name": r["model_name"],
            "variant_name": r["variant_name"],
            "variant_label": r["variant_label"],
            "primary_metric": r.get("iou"),
            "precision": r.get("precision"),
            "recall": r.get("recall"),
            "secondary_metric": r.get("dice"),
            "mean_loss": r.get("mean_loss"),
        })
    for r in det_rows:
        combined_rows.append({
            "task": "detection",
            "model_name": r["model_name"],
            "variant_name": r["variant_name"],
            "variant_label": r["variant_label"],
            "primary_metric": r.get("ap_50"),
            "precision": r.get("precision"),
            "recall": r.get("recall"),
            "secondary_metric": r.get("map"),
            "mean_loss": r.get("mean_loss"),
        })
    _write_csv(output_dir / "combined_metrics.csv", combined_rows)

    # Plots
    if seg_rows and det_rows:
        _plot_grouped_bar(
            seg_rows, det_rows,
            "iou", "ap_50",
            "Score", "Segmentation IoU vs Detection AP@50 across Degradation Types",
            plots_dir / "seg_vs_det_grouped_bar.png",
            variants,
        )
        _plot_degradation_radar(seg_rows, det_rows, plots_dir / "degradation_radar.png", variants)

    if seg_rows:
        _plot_per_model_lines(seg_rows, "iou", "IoU", "Segmentation IoU across Degradation Types", plots_dir / "seg_iou_per_model.png", variants)
        _plot_per_model_lines(seg_rows, "dice", "Dice", "Segmentation Dice across Degradation Types", plots_dir / "seg_dice_per_model.png", variants)

    if det_rows:
        _plot_per_model_lines(det_rows, "ap_50", "AP@50", "Detection AP@50 across Degradation Types", plots_dir / "det_ap50_per_model.png", variants)
        _plot_per_model_lines(det_rows, "map", "mAP", "Detection mAP across Degradation Types", plots_dir / "det_map_per_model.png", variants)

    # Summary
    write_json(output_dir / "summary.json", {
        "seg_run_dirs": [str(d) for d in seg_run_dirs],
        "det_run_dirs": [str(d) for d in det_run_dirs],
        "variants": variants,
        "num_seg_rows": len(seg_rows),
        "num_det_rows": len(det_rows),
        "csv_files": {
            "segmentation": str(output_dir / "segmentation_metrics.csv"),
            "detection": str(output_dir / "detection_metrics.csv"),
            "combined": str(output_dir / "combined_metrics.csv"),
        },
        "plot_files": [str(p) for p in sorted(plots_dir.glob("*.png"))],
    })

    print(json.dumps({
        "output_dir": str(output_dir),
        "num_seg_rows": len(seg_rows),
        "num_det_rows": len(det_rows),
        "seg_models": sorted({r["model_name"] for r in seg_rows}),
        "det_models": sorted({r["model_name"] for r in det_rows}),
        "variants": variants,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
