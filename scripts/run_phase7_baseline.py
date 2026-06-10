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

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from approx_nav.planning import (  # noqa: E402
    DEFAULT_PHASE7_VARIANTS,
    evaluate_phase5_run_planning,
    render_qualitative_variant_strip,
)
from approx_nav.utils.io import ensure_dir, resolve_path, write_json  # noqa: E402


def default_run_dirs() -> list[Path]:
    return [
        Path("outputs/phase5/phase5_full_clean"),
        Path("outputs/phase5/phase5_full_fastscnn"),
        Path("outputs/phase5/phase5_full_bisenetv2_small"),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Phase 7 baseline over existing Phase 5 predictions."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/habitat/replica_cad"),
        help="Root directory with scene folders and free-space labels.",
    )
    parser.add_argument(
        "--run-dirs",
        nargs="*",
        type=Path,
        default=default_run_dirs(),
        help="Phase 5 run directories to include in the baseline.",
    )
    parser.add_argument(
        "--variants",
        nargs="*",
        default=list(DEFAULT_PHASE7_VARIANTS),
        help="Quantization variants to include in the baseline.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/reports/phase7_baseline"),
        help="Directory used for CSV tables, plots, and qualitative figures.",
    )
    parser.add_argument(
        "--planning-output-subdir",
        type=str,
        default="planning_phase7",
        help="Subdirectory created inside each run directory for Phase 6 planning outputs.",
    )
    parser.add_argument(
        "--scene-ids",
        nargs="*",
        default=None,
        help="Optional subset of scene ids to evaluate.",
    )
    parser.add_argument(
        "--limit-scenes",
        type=int,
        default=None,
        help="Optional cap on the number of scenes evaluated.",
    )
    parser.add_argument(
        "--limit-frames-per-scene",
        type=int,
        default=None,
        help="Optional cap on the number of frames evaluated per scene.",
    )
    parser.add_argument("--grid-height", type=int, default=80, help="Planning grid height.")
    parser.add_argument("--grid-width", type=int, default=80, help="Planning grid width.")
    parser.add_argument(
        "--free-threshold",
        type=float,
        default=0.5,
        help="Minimum free-space fraction required to mark a grid cell traversable.",
    )
    parser.add_argument(
        "--obstacle-inflation-iters",
        type=int,
        default=0,
        help="Binary dilation iterations applied to occupied cells.",
    )
    parser.add_argument(
        "--use-cost-map",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use a simple obstacle-distance cost map instead of uniform-cost free cells.",
    )
    parser.add_argument(
        "--obstacle-cost-weight",
        type=float,
        default=2.0,
        help="Additional penalty applied near obstacles when --use-cost-map is enabled.",
    )
    parser.add_argument(
        "--start-bottom-fraction",
        type=float,
        default=0.25,
        help="Start is chosen near the bottom-center within this fraction of image rows.",
    )
    parser.add_argument(
        "--goal-progress-fraction",
        type=float,
        default=0.35,
        help="Goal is chosen roughly this fraction of image height ahead of the start.",
    )
    parser.add_argument(
        "--min-progress-fraction",
        type=float,
        default=0.15,
        help="Minimum vertical progress required between start and goal in grid rows.",
    )
    parser.add_argument(
        "--endpoint-snap-radius",
        type=int,
        default=4,
        help="Maximum Manhattan radius used to snap blocked start/goal cells to the nearest predicted free cell.",
    )
    parser.add_argument(
        "--save-planning-visualizations",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save all Phase 6 planning panels while running the baseline.",
    )
    parser.add_argument(
        "--max-planning-visualizations-per-variant",
        type=int,
        default=None,
        help="Optional cap on saved planning visualization count per variant.",
    )
    return parser.parse_args()


def _load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _variant_bits(variant_name: str) -> int:
    normalized = variant_name.strip().lower()
    if not normalized.startswith("q"):
        raise ValueError(f"Unsupported baseline variant '{variant_name}'. Expected q8/q6/q4/q3/q2.")
    digits = []
    for character in normalized[1:]:
        if character.isdigit():
            digits.append(character)
        else:
            break
    if not digits:
        raise ValueError(f"Could not parse quantization bits from variant '{variant_name}'.")
    return int("".join(digits))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _plot_metric_vs_bits(
    rows: list[dict[str, Any]],
    metric_key: str,
    ylabel: str,
    output_path: Path,
) -> None:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["model_name"]), []).append(row)

    plt.figure(figsize=(7, 5))
    plotted_any = False
    for model_name, model_rows in sorted(grouped.items()):
        ordered = [
            item for item in sorted(model_rows, key=lambda item: int(item["bits"]), reverse=True)
            if item[metric_key] is not None
        ]
        if not ordered:
            continue
        bits = [int(item["bits"]) for item in ordered]
        metric_values = [float(item[metric_key]) for item in ordered]
        plt.plot(bits, metric_values, marker="o", linewidth=2, label=model_name)
        plotted_any = True

    plt.xlabel("Quantization bits")
    plt.ylabel(ylabel)
    plt.xticks([8, 6, 4, 3, 2])
    plt.grid(True, alpha=0.3)
    if plotted_any:
        plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def _plot_efficiency_tradeoff(
    rows: list[dict[str, Any]],
    x_key: str,
    y_key: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
) -> None:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["model_name"]), []).append(row)

    plt.figure(figsize=(7, 5))
    plotted_any = False
    for model_name, model_rows in sorted(grouped.items()):
        ordered = sorted(model_rows, key=lambda item: float(item[x_key]), reverse=True)
        x_values = [float(item[x_key]) for item in ordered]
        y_values = [float(item[y_key]) for item in ordered]
        plt.plot(x_values, y_values, marker="o", linewidth=2, label=model_name)
        plotted_any = True
        for row in ordered:
            plt.annotate(
                str(row["variant_name"]),
                (float(row[x_key]), float(row[y_key])),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=8,
            )

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    if plotted_any:
        plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def main() -> int:
    args = parse_args()
    base_dir = Path.cwd()
    dataset_root = resolve_path(args.dataset_root, base_dir)
    run_dirs = [resolve_path(run_dir, base_dir) for run_dir in args.run_dirs]
    output_dir = ensure_dir(resolve_path(args.output_dir, base_dir))
    plots_dir = ensure_dir(output_dir / "plots")
    qualitative_dir = ensure_dir(output_dir / "qualitative")

    perception_rows: list[dict[str, Any]] = []
    planning_rows: list[dict[str, Any]] = []
    combined_rows: list[dict[str, Any]] = []
    frame_rows: list[dict[str, Any]] = []
    run_summaries: list[dict[str, Any]] = []

    for run_dir in run_dirs:
        run_summary = _load_json(run_dir / "summary.json")
        model_name = str(run_summary["learning_baseline"]["model_name"])
        planning_summary = evaluate_phase5_run_planning(
            dataset_root=dataset_root,
            run_dir=run_dir,
            variant_names=args.variants,
            scene_ids=args.scene_ids,
            limit_scenes=args.limit_scenes,
            limit_frames_per_scene=args.limit_frames_per_scene,
            grid_shape=(args.grid_height, args.grid_width),
            free_threshold=args.free_threshold,
            obstacle_inflation_iters=args.obstacle_inflation_iters,
            use_cost_map=args.use_cost_map,
            obstacle_cost_weight=args.obstacle_cost_weight,
            start_bottom_fraction=args.start_bottom_fraction,
            goal_progress_fraction=args.goal_progress_fraction,
            min_progress_fraction=args.min_progress_fraction,
            endpoint_snap_radius=args.endpoint_snap_radius,
            output_subdir=args.planning_output_subdir,
            save_visualizations=args.save_planning_visualizations,
            max_visualizations_per_variant=args.max_planning_visualizations_per_variant,
        )
        run_summaries.append(
            {
                "model_name": model_name,
                "run_dir": str(run_dir),
                "planning_summary_path": str(run_dir / args.planning_output_subdir / "summary.json"),
            }
        )

        for variant_name in args.variants:
            eval_summary_path = run_dir / "eval" / variant_name / "summary.json"
            if not eval_summary_path.exists():
                continue

            bits = _variant_bits(variant_name)
            eval_summary = _load_json(eval_summary_path)
            planning_variant_summary = planning_summary["variants"].get(variant_name)
            if planning_variant_summary is None:
                continue

            perception_metrics = dict(eval_summary["metrics"])
            planning_metrics = dict(planning_variant_summary)
            efficiency_metrics = {
                "normalized_adc_energy": float((2**bits) / (2**8)),
                "normalized_bandwidth": float(bits / 8.0),
            }

            perception_row = {
                "model_name": model_name,
                "variant_name": variant_name,
                "bits": bits,
                "num_samples": int(eval_summary["num_samples"]),
                "iou": float(perception_metrics["iou"]),
                "precision": float(perception_metrics["precision"]),
                "recall": float(perception_metrics["recall"]),
                "dice": float(perception_metrics["dice"]),
                "pixel_accuracy": float(perception_metrics["pixel_accuracy"]),
                "mean_loss": float(perception_metrics["mean_loss"]),
                "run_dir": str(run_dir),
                "eval_summary_path": str(eval_summary_path),
            }
            planning_row = {
                "model_name": model_name,
                "variant_name": variant_name,
                "bits": bits,
                "num_frames": int(planning_metrics["num_frames"]),
                "num_benchmark_frames": int(planning_metrics["num_benchmark_frames"]),
                "planning_success_rate": float(planning_metrics["planning_success_rate"]),
                "path_found_rate": float(planning_metrics["path_found_rate"]),
                "invalid_path_rate": float(planning_metrics["invalid_path_rate"]),
                "collision_rate": float(planning_metrics["collision_rate"]),
                "collision_given_path_rate": float(planning_metrics["collision_given_path_rate"]),
                "mean_path_length_ratio_success_only": (
                    None
                    if planning_metrics["mean_path_length_ratio_success_only"] is None
                    else float(planning_metrics["mean_path_length_ratio_success_only"])
                ),
                "median_path_length_ratio_success_only": (
                    None
                    if planning_metrics["median_path_length_ratio_success_only"] is None
                    else float(planning_metrics["median_path_length_ratio_success_only"])
                ),
                "run_dir": str(run_dir),
                "planning_summary_path": str(run_dir / args.planning_output_subdir / variant_name / "summary.json"),
            }
            combined_rows.append(
                {
                    **perception_row,
                    **planning_row,
                    **efficiency_metrics,
                }
            )
            perception_rows.append(perception_row)
            planning_rows.append({**planning_row, **efficiency_metrics})

            plan_records = _load_jsonl(run_dir / args.planning_output_subdir / variant_name / "plans.jsonl")
            for record in plan_records:
                frame_rows.append(
                    {
                        "model_name": model_name,
                        "variant_name": variant_name,
                        "bits": bits,
                        "run_dir": str(run_dir),
                        "scene_id": str(record["scene_id"]),
                        "frame_id": int(record["frame_id"]),
                        "benchmarkable": bool(record.get("benchmarkable", False)),
                        "planning_success": bool(record.get("planning_success", False)),
                        "invalid_path": bool(record.get("invalid_path", False)),
                        "collision": bool(record.get("collision", False)),
                        "path_found": bool(record.get("path_found", False)),
                        "path_length_ratio": record.get("path_length_ratio"),
                        "ground_truth_path_length": record.get("ground_truth_path_length"),
                        "predicted_path_length": record.get("predicted_path_length"),
                    }
                )

        qualitative_path = qualitative_dir / f"{model_name}_quantization_strip.png"
        render_qualitative_variant_strip(
            dataset_root=dataset_root,
            run_dir=run_dir,
            variant_names=args.variants,
            planning_subdir=args.planning_output_subdir,
            output_path=qualitative_path,
        )

    combined_rows = sorted(combined_rows, key=lambda row: (str(row["model_name"]), -int(row["bits"])))
    perception_rows = sorted(perception_rows, key=lambda row: (str(row["model_name"]), -int(row["bits"])))
    planning_rows = sorted(planning_rows, key=lambda row: (str(row["model_name"]), -int(row["bits"])))
    frame_rows = sorted(
        frame_rows,
        key=lambda row: (
            str(row["model_name"]),
            -int(row["bits"]),
            str(row["scene_id"]),
            int(row["frame_id"]),
        ),
    )

    _write_csv(output_dir / "phase7_perception_metrics.csv", perception_rows)
    _write_csv(output_dir / "phase7_planning_metrics.csv", planning_rows)
    _write_csv(output_dir / "phase7_baseline_summary.csv", combined_rows)
    _write_csv(output_dir / "phase7_planning_frame_records.csv", frame_rows)

    _plot_metric_vs_bits(
        combined_rows,
        metric_key="iou",
        ylabel="Free-space IoU",
        output_path=plots_dir / "perception_iou_vs_bits.png",
    )
    _plot_metric_vs_bits(
        combined_rows,
        metric_key="planning_success_rate",
        ylabel="Planning success rate",
        output_path=plots_dir / "planning_success_vs_bits.png",
    )
    _plot_metric_vs_bits(
        combined_rows,
        metric_key="mean_path_length_ratio_success_only",
        ylabel="Path length ratio",
        output_path=plots_dir / "path_length_ratio_vs_bits.png",
    )
    _plot_efficiency_tradeoff(
        combined_rows,
        x_key="normalized_adc_energy",
        y_key="iou",
        xlabel="Normalized ADC energy",
        ylabel="Free-space IoU",
        output_path=plots_dir / "adc_energy_vs_iou.png",
    )
    _plot_efficiency_tradeoff(
        combined_rows,
        x_key="normalized_bandwidth",
        y_key="planning_success_rate",
        xlabel="Normalized bandwidth",
        ylabel="Planning success rate",
        output_path=plots_dir / "bandwidth_vs_planning_success.png",
    )

    write_json(
        output_dir / "summary.json",
        {
            "dataset_root": str(dataset_root),
            "run_dirs": [str(run_dir) for run_dir in run_dirs],
            "variants": list(args.variants),
            "num_rows": len(combined_rows),
            "csv_files": {
                "perception": str(output_dir / "phase7_perception_metrics.csv"),
                "planning": str(output_dir / "phase7_planning_metrics.csv"),
                "combined": str(output_dir / "phase7_baseline_summary.csv"),
                "per_frame": str(output_dir / "phase7_planning_frame_records.csv"),
            },
            "plot_files": {
                "iou_vs_bits": str(plots_dir / "perception_iou_vs_bits.png"),
                "planning_success_vs_bits": str(plots_dir / "planning_success_vs_bits.png"),
                "path_length_ratio_vs_bits": str(plots_dir / "path_length_ratio_vs_bits.png"),
                "adc_energy_vs_iou": str(plots_dir / "adc_energy_vs_iou.png"),
                "bandwidth_vs_planning_success": str(plots_dir / "bandwidth_vs_planning_success.png"),
            },
            "qualitative_dir": str(qualitative_dir),
            "runs": run_summaries,
        },
    )

    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "num_rows": len(combined_rows),
                "models": sorted({str(row["model_name"]) for row in combined_rows}),
                "variants": list(args.variants),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
