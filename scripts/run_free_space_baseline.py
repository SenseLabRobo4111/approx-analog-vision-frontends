from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from approx_nav.labeling.free_space import render_free_space_overlay  # noqa: E402
from approx_nav.perception import (  # noqa: E402
    AVAILABLE_MODELS,
    BinarySegmentationMeter,
    FreeSpaceSegmentationDataset,
    binary_dice_loss,
    build_model,
    build_samples,
    normalize_variant_name,
    resolve_scene_dirs,
    split_scene_ids,
    summarize_sample_balance,
)
from approx_nav.perception.metrics import perfect_oracle_metrics  # noqa: E402
from approx_nav.utils.io import ensure_dir, resolve_path, write_json, write_jsonl  # noqa: E402


def default_num_workers() -> int:
    return min(8, max(1, os.cpu_count() or 1))


def default_eval_variants() -> list[str]:
    return ["clean", "q8", "q6", "q4", "q3", "q2", "q4_rn0p01"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the Phase 5 free-space perception baseline."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/habitat/replica_cad"),
        help="Root directory that contains scene folders with Phase 2-4 outputs.",
    )
    parser.add_argument(
        "--mode",
        choices=("oracle", "train", "all"),
        default="all",
        help="Run oracle only, learned model only, or both.",
    )
    parser.add_argument(
        "--model",
        choices=sorted(AVAILABLE_MODELS),
        default="enet",
        help="Learning-based model to train for the first baseline.",
    )
    parser.add_argument(
        "--scene-ids",
        nargs="*",
        default=None,
        help="Optional explicit subset of scene ids to use.",
    )
    parser.add_argument(
        "--limit-scenes",
        type=int,
        default=None,
        help="Optional cap on the number of scenes used for the split.",
    )
    parser.add_argument(
        "--limit-frames-per-scene",
        type=int,
        default=None,
        help="Optional cap on the number of frames loaded from each scene.",
    )
    parser.add_argument(
        "--train-variant",
        type=str,
        default="clean",
        help="Input RGB variant used during training. Use 'clean' for the original Habitat RGB.",
    )
    parser.add_argument(
        "--eval-variants",
        nargs="*",
        default=default_eval_variants(),
        help="Variants evaluated on the held-out split.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Scene split train ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Scene split val ratio.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for splits and training.")
    parser.add_argument(
        "--image-height",
        type=int,
        default=120,
        help="Training and evaluation image height after resize.",
    )
    parser.add_argument(
        "--image-width",
        type=int,
        default=160,
        help="Training and evaluation image width after resize.",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="AdamW learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument(
        "--dice-loss-weight",
        type=float,
        default=0.25,
        help="Additional weight applied to Dice loss on top of BCE.",
    )
    parser.add_argument(
        "--max-pos-weight",
        type=float,
        default=10.0,
        help="Upper cap for BCE positive-class weighting.",
    )
    parser.add_argument(
        "--decision-threshold",
        type=float,
        default=0.5,
        help="Probability threshold used to binarize predictions.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=default_num_workers(),
        help="DataLoader worker count.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Execution device. 'auto' prefers CUDA when available.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/phase5"),
        help="Directory that stores checkpoints, summaries, and predictions.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional explicit run directory name.",
    )
    parser.add_argument(
        "--save-predictions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save predicted masks and overlays for evaluated variants.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow reusing an existing output directory.",
    )
    return parser.parse_args()


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested_device: str) -> torch.device:
    if requested_device == "cpu":
        return torch.device("cpu")
    if requested_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available in the current environment.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def normalize_variant_list(variant_names: list[str]) -> list[str]:
    seen: set[str] = set()
    normalized: list[str] = []
    for variant_name in variant_names:
        variant = normalize_variant_name(variant_name)
        if variant not in seen:
            normalized.append(variant)
            seen.add(variant)
    return normalized


def build_loader(
    samples: list[Any],
    image_size: tuple[int, int],
    batch_size: int,
    num_workers: int,
    seed: int,
    shuffle: bool,
    augment: bool,
    pin_memory: bool,
) -> DataLoader:
    dataset = FreeSpaceSegmentationDataset(samples=samples, image_size=image_size, augment=augment)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        generator=generator,
    )


def compute_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    bce_loss_fn: torch.nn.Module,
    dice_loss_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    bce_loss = bce_loss_fn(logits, targets)
    dice_loss = binary_dice_loss(logits, targets)
    total_loss = bce_loss + dice_loss_weight * dice_loss
    return total_loss, {
        "bce_loss": float(bce_loss.detach().item()),
        "dice_loss": float(dice_loss.detach().item()),
        "total_loss": float(total_loss.detach().item()),
    }


def tensor_to_frame_ids(frame_ids: Any) -> list[int]:
    if isinstance(frame_ids, torch.Tensor):
        return [int(value) for value in frame_ids.tolist()]
    return [int(value) for value in frame_ids]


def save_prediction_batch(
    prediction_root: Path,
    batch: dict[str, Any],
    logits: torch.Tensor,
    threshold: float,
) -> list[dict[str, Any]]:
    probabilities = torch.sigmoid(logits).detach().cpu()
    predictions = (probabilities >= threshold).numpy().astype(np.uint8)
    images = np.clip(
        np.round(batch["image"].detach().cpu().numpy().transpose(0, 2, 3, 1) * 255.0),
        0.0,
        255.0,
    ).astype(np.uint8)

    scene_ids = list(batch["scene_id"])
    frame_ids = tensor_to_frame_ids(batch["frame_id"])
    records: list[dict[str, Any]] = []

    for batch_index, (scene_id, frame_id) in enumerate(zip(scene_ids, frame_ids, strict=True)):
        scene_root = ensure_dir(prediction_root / scene_id)
        mask_root = ensure_dir(scene_root / "masks")
        overlay_root = ensure_dir(scene_root / "overlays")

        prediction_mask = predictions[batch_index, 0] * 255
        prediction_path = mask_root / f"{frame_id:06d}.png"
        overlay_path = overlay_root / f"{frame_id:06d}.png"

        Image.fromarray(prediction_mask.astype(np.uint8), mode="L").save(prediction_path)
        overlay = render_free_space_overlay(
            rgb=images[batch_index],
            free_space_mask=prediction_mask.astype(bool),
            alpha=0.35,
        )
        Image.fromarray(overlay, mode="RGB").save(overlay_path)

        predicted_free_ratio = float(prediction_mask.astype(np.float32).mean() / 255.0)
        records.append(
            {
                "scene_id": scene_id,
                "frame_id": frame_id,
                "prediction_path": str(prediction_path.relative_to(prediction_root)),
                "overlay_path": str(overlay_path.relative_to(prediction_root)),
                "predicted_free_ratio": predicted_free_ratio,
            }
        )

    return records


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    bce_loss_fn: torch.nn.Module,
    dice_loss_weight: float,
    threshold: float,
    epoch_idx: int,
    total_epochs: int,
) -> dict[str, float]:
    model.train()
    meter = BinarySegmentationMeter()
    progress = tqdm(loader, desc=f"Train epoch {epoch_idx}/{total_epochs}", leave=False)
    for batch in progress:
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss, loss_breakdown = compute_loss(logits, targets, bce_loss_fn, dice_loss_weight)
        loss.backward()
        optimizer.step()

        meter.update(logits.detach(), targets.detach(), threshold=threshold, loss=loss.item())
        progress.set_postfix(loss=f"{loss_breakdown['total_loss']:.4f}")

    return meter.to_metrics()


@torch.inference_mode()
def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    bce_loss_fn: torch.nn.Module,
    dice_loss_weight: float,
    threshold: float,
    description: str,
    prediction_root: Path | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    model.eval()
    meter = BinarySegmentationMeter()
    prediction_records: list[dict[str, Any]] = []

    progress = tqdm(loader, desc=description, leave=False)
    for batch in progress:
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["mask"].to(device, non_blocking=True)
        logits = model(images)
        loss, loss_breakdown = compute_loss(logits, targets, bce_loss_fn, dice_loss_weight)
        meter.update(logits, targets, threshold=threshold, loss=loss.item())
        progress.set_postfix(loss=f"{loss_breakdown['total_loss']:.4f}")

        if prediction_root is not None:
            prediction_records.extend(
                save_prediction_batch(
                    prediction_root=prediction_root,
                    batch=batch,
                    logits=logits,
                    threshold=threshold,
                )
            )

    return meter.to_metrics(), prediction_records


def select_scene_ids(args: argparse.Namespace, dataset_root: Path) -> list[str]:
    scene_dirs = resolve_scene_dirs(dataset_root, scene_ids=args.scene_ids)
    if args.limit_scenes is not None:
        scene_dirs = scene_dirs[: args.limit_scenes]
    scene_ids = [scene_dir.name for scene_dir in scene_dirs]
    if not scene_ids:
        raise FileNotFoundError(
            f"No scenes with both frames and free-space labels were found under {dataset_root}."
        )
    return scene_ids


def run_oracle_eval(
    run_dir: Path,
    dataset_root: Path,
    split_scene_ids: list[str],
    eval_variants: list[str],
    limit_frames_per_scene: int | None,
) -> dict[str, dict[str, Any]]:
    oracle_root = ensure_dir(run_dir / "oracle")
    results: dict[str, dict[str, Any]] = {}

    for variant in eval_variants:
        samples = build_samples(
            dataset_root=dataset_root,
            variant_name=variant,
            scene_ids=split_scene_ids,
            limit_frames_per_scene=limit_frames_per_scene,
        )
        total_positive = sum(sample.free_pixel_count for sample in samples)
        total_pixels = sum(sample.pixel_count for sample in samples)
        metrics = perfect_oracle_metrics(total_positive=total_positive, total_pixels=total_pixels)
        payload = {
            "variant_name": variant,
            "num_scenes": len(split_scene_ids),
            "num_samples": len(samples),
            "metrics": metrics,
        }
        variant_root = ensure_dir(oracle_root / variant)
        write_json(variant_root / "summary.json", payload)
        results[variant] = payload

    return results


def train_and_evaluate_model(
    args: argparse.Namespace,
    run_dir: Path,
    dataset_root: Path,
    splits: dict[str, list[str]],
    device: torch.device,
) -> dict[str, Any]:
    train_variant = normalize_variant_name(args.train_variant)
    eval_variants = normalize_variant_list(args.eval_variants)
    image_size = (args.image_height, args.image_width)

    train_samples = build_samples(
        dataset_root=dataset_root,
        variant_name=train_variant,
        scene_ids=splits["train"],
        limit_frames_per_scene=args.limit_frames_per_scene,
    )
    val_samples = build_samples(
        dataset_root=dataset_root,
        variant_name=train_variant,
        scene_ids=splits["val"],
        limit_frames_per_scene=args.limit_frames_per_scene,
    )
    test_samples = build_samples(
        dataset_root=dataset_root,
        variant_name=train_variant,
        scene_ids=splits["test"],
        limit_frames_per_scene=args.limit_frames_per_scene,
    )

    class_balance = summarize_sample_balance(train_samples)
    uncapped_pos_weight = class_balance["recommended_pos_weight"]
    pos_weight = max(1.0, min(uncapped_pos_weight, float(args.max_pos_weight)))

    model = build_model(args.model).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    pos_weight_tensor = torch.tensor([pos_weight], dtype=torch.float32, device=device)
    bce_loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

    pin_memory = device.type == "cuda"
    train_loader = build_loader(
        samples=train_samples,
        image_size=image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        shuffle=True,
        augment=True,
        pin_memory=pin_memory,
    )
    val_loader = build_loader(
        samples=val_samples,
        image_size=image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed + 1,
        shuffle=False,
        augment=False,
        pin_memory=pin_memory,
    )

    checkpoint_path = run_dir / f"{args.model}_best.pt"
    history_records: list[dict[str, Any]] = []
    best_val_iou = -1.0
    best_epoch = -1

    for epoch_idx in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            bce_loss_fn=bce_loss_fn,
            dice_loss_weight=args.dice_loss_weight,
            threshold=args.decision_threshold,
            epoch_idx=epoch_idx,
            total_epochs=args.epochs,
        )
        val_metrics, _ = evaluate_model(
            model=model,
            loader=val_loader,
            device=device,
            bce_loss_fn=bce_loss_fn,
            dice_loss_weight=args.dice_loss_weight,
            threshold=args.decision_threshold,
            description=f"Validate epoch {epoch_idx}/{args.epochs}",
            prediction_root=None,
        )

        epoch_record = {
            "epoch": epoch_idx,
            "train": train_metrics,
            "val": val_metrics,
        }
        history_records.append(epoch_record)

        if val_metrics["iou"] > best_val_iou:
            best_val_iou = float(val_metrics["iou"])
            best_epoch = epoch_idx
            torch.save(
                {
                    "model_name": args.model,
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch_idx,
                    "train_variant": train_variant,
                    "image_size": list(image_size),
                    "decision_threshold": args.decision_threshold,
                    "pos_weight": pos_weight,
                    "val_metrics": val_metrics,
                },
                checkpoint_path,
            )

    write_jsonl(run_dir / "history.jsonl", history_records)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    evaluation_results: dict[str, Any] = {}
    for variant in eval_variants:
        variant_samples = build_samples(
            dataset_root=dataset_root,
            variant_name=variant,
            scene_ids=splits["test"],
            limit_frames_per_scene=args.limit_frames_per_scene,
        )
        loader = build_loader(
            samples=variant_samples,
            image_size=image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            seed=args.seed + 2,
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
            dice_loss_weight=args.dice_loss_weight,
            threshold=args.decision_threshold,
            description=f"Evaluate {variant}",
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
        if prediction_root is not None:
            write_jsonl(variant_root / "predictions.jsonl", prediction_records)
        evaluation_results[variant] = payload

    return {
        "model_name": args.model,
        "train_variant": train_variant,
        "image_size": list(image_size),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "optimizer": {
            "name": "AdamW",
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
        },
        "loss": {
            "bce_pos_weight": pos_weight,
            "uncapped_pos_weight": uncapped_pos_weight,
            "dice_loss_weight": args.dice_loss_weight,
        },
        "class_balance": class_balance,
        "num_train_samples": len(train_samples),
        "num_val_samples": len(val_samples),
        "num_test_samples": len(test_samples),
        "best_epoch": best_epoch,
        "best_val_iou": best_val_iou,
        "checkpoint_path": str(checkpoint_path),
        "evaluation": evaluation_results,
    }


def main() -> int:
    args = parse_args()
    set_global_seed(args.seed)

    base_dir = Path.cwd()
    dataset_root = resolve_path(args.dataset_root, base_dir)
    output_dir = ensure_dir(resolve_path(args.output_dir, base_dir))
    device = resolve_device(args.device)

    scene_ids = select_scene_ids(args, dataset_root)
    splits = split_scene_ids(
        scene_ids=scene_ids,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    if not splits["test"]:
        raise ValueError("The selected split did not reserve any test scenes.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"phase5_{args.model}_{normalize_variant_name(args.train_variant)}_{timestamp}"
    run_dir = output_dir / run_name
    if run_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Run directory already exists: {run_dir}")
    ensure_dir(run_dir)

    config_payload = {
        "dataset_root": str(dataset_root),
        "mode": args.mode,
        "model": args.model,
        "scene_ids": scene_ids,
        "limit_scenes": args.limit_scenes,
        "limit_frames_per_scene": args.limit_frames_per_scene,
        "train_variant": normalize_variant_name(args.train_variant),
        "eval_variants": normalize_variant_list(args.eval_variants),
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "image_height": args.image_height,
        "image_width": args.image_width,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "dice_loss_weight": args.dice_loss_weight,
        "max_pos_weight": args.max_pos_weight,
        "decision_threshold": args.decision_threshold,
        "num_workers": args.num_workers,
        "device": str(device),
        "save_predictions": args.save_predictions,
    }
    write_json(run_dir / "config.json", config_payload)
    write_json(
        run_dir / "splits.json",
        {
            "train": splits["train"],
            "val": splits["val"],
            "test": splits["test"],
            "counts": {split_name: len(scene_ids_) for split_name, scene_ids_ in splits.items()},
        },
    )

    summary: dict[str, Any] = {
        "run_dir": str(run_dir),
        "device": str(device),
        "splits": {split_name: len(scene_ids_) for split_name, scene_ids_ in splits.items()},
    }

    if args.mode in {"oracle", "all"}:
        summary["oracle"] = run_oracle_eval(
            run_dir=run_dir,
            dataset_root=dataset_root,
            split_scene_ids=splits["test"],
            eval_variants=normalize_variant_list(args.eval_variants),
            limit_frames_per_scene=args.limit_frames_per_scene,
        )

    if args.mode in {"train", "all"}:
        summary["learning_baseline"] = train_and_evaluate_model(
            args=args,
            run_dir=run_dir,
            dataset_root=dataset_root,
            splits=splits,
            device=device,
        )

    write_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
