"""Eval-only script: load existing seg checkpoint and evaluate on new variants.

Reuses all infrastructure from run_free_space_baseline.py but skips training.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from approx_nav.perception import build_model  # noqa: E402
from approx_nav.perception.data import (  # noqa: E402
    normalize_variant_name,
    split_scene_ids,
    resolve_scene_dirs,
)
from approx_nav.utils.io import ensure_dir, resolve_path, write_json, write_jsonl  # noqa: E402

# Reuse helpers from the main script
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from run_free_space_baseline import (  # noqa: E402
    build_loader,
    build_samples,
    evaluate_model,
    normalize_variant_list,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Eval-only: evaluate seg checkpoint on new variants.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Existing run dir with checkpoint")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/habitat/replica_cad"))
    parser.add_argument("--eval-variants", nargs="+", required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--save-predictions", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_dir = Path.cwd()
    run_dir = resolve_path(args.run_dir, base_dir)
    dataset_root = resolve_path(args.dataset_root, base_dir)

    # Load config from existing run
    config_path = run_dir / "config.json"
    with open(config_path) as f:
        config = json.load(f)

    model_name = config["model"]
    image_size = (config["image_height"], config["image_width"])
    batch_size = config["batch_size"]
    threshold = config["decision_threshold"]
    seed = config["seed"]

    # Load splits
    splits_path = run_dir / "splits.json"
    with open(splits_path) as f:
        splits = json.load(f)

    # Device
    if args.device == "cuda":
        device = torch.device("cuda")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    checkpoint_path = run_dir / f"{model_name}_best.pt"
    model = build_model(model_name).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded checkpoint from {checkpoint_path} (epoch {checkpoint.get('epoch', '?')})")

    # Loss function (needed for eval metrics)
    pos_weight = checkpoint.get("pos_weight", config.get("pos_weight", 5.0))
    pos_weight_tensor = torch.tensor([pos_weight], dtype=torch.float32, device=device)
    bce_loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    dice_loss_weight = config.get("dice_loss_weight", 0.5)

    pin_memory = device.type == "cuda"
    eval_variants = normalize_variant_list(args.eval_variants)

    # Load existing summary if present
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)
        evaluation_results = summary.get("evaluation", {})
    else:
        evaluation_results = {}

    for variant in eval_variants:
        print(f"\nEvaluating variant: {variant}")
        variant_samples = build_samples(
            dataset_root=dataset_root,
            variant_name=variant,
            scene_ids=splits["test"],
            limit_frames_per_scene=None,
        )
        if not variant_samples:
            print(f"  [SKIP] No samples for variant '{variant}'")
            continue

        loader = build_loader(
            samples=variant_samples,
            image_size=image_size,
            batch_size=batch_size,
            num_workers=args.num_workers,
            seed=seed + 2,
            shuffle=False,
            augment=False,
            pin_memory=pin_memory,
        )
        prediction_root = None
        if args.save_predictions:
            prediction_root = ensure_dir(run_dir / "predictions" / variant)

        metrics, prediction_records = evaluate_model(
            model=model,
            loader=loader,
            device=device,
            bce_loss_fn=bce_loss_fn,
            dice_loss_weight=dice_loss_weight,
            threshold=threshold,
            description=f"Eval {model_name} {variant}",
            prediction_root=prediction_root,
        )
        payload = {
            "variant_name": variant,
            "num_scenes": len(splits["test"]),
            "num_samples": len(variant_samples),
            "metrics": metrics,
        }
        variant_root = ensure_dir(run_dir / "eval" / variant)
        write_json(variant_root / "summary.json", payload)
        if prediction_root is not None and prediction_records:
            write_jsonl(variant_root / "predictions.jsonl", prediction_records)
        evaluation_results[variant] = payload
        print(f"  IoU={metrics.get('iou', 0):.4f}  Dice={metrics.get('dice', 0):.4f}")

    # Update summary with new variants
    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)
    else:
        summary = {}
    summary["evaluation"] = evaluation_results
    write_json(summary_path, summary)
    print(f"\nUpdated summary at {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
