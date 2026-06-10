"""Train and evaluate monocular depth estimation baselines.

Mirrors the Phase 5b detection pipeline but predicts per-pixel depth
from RGB images using ground-truth depth from Habitat.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from approx_nav.depth_estimation import (  # noqa: E402
    AVAILABLE_DEPTH_MODELS,
    DepthEstimationDataset,
    DepthMeter,
    build_depth_model,
    build_depth_samples,
    depth_loss,
)
from approx_nav.perception.data import (  # noqa: E402
    normalize_variant_name,
    resolve_scene_dirs,
    split_scene_ids,
)

# ---------------------------------------------------------------------------
# Degradation variants
# ---------------------------------------------------------------------------

DEGRADATION_EVAL_VARIANTS = [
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


def default_num_workers() -> int:
    return min(8, max(1, os.cpu_count() or 1))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train and evaluate depth estimation baselines.")
    p.add_argument("--dataset-root", type=Path, default=Path("data/habitat/replica_cad"))
    p.add_argument("--model", choices=sorted(AVAILABLE_DEPTH_MODELS), default="depth_unet")
    p.add_argument("--scene-ids", nargs="*", default=None)
    p.add_argument("--limit-scenes", type=int, default=None)
    p.add_argument("--limit-frames-per-scene", type=int, default=None)
    p.add_argument("--train-variant", type=str, default="clean")
    p.add_argument("--eval-variants", nargs="*", default=DEGRADATION_EVAL_VARIANTS)
    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--image-height", type=int, default=240)
    p.add_argument("--image-width", type=int, default=320)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=default_num_workers())
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/phase5b_depth"))
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--save-predictions", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_path(p: Path, base: Path) -> Path:
    return p if p.is_absolute() else (base / p).resolve()


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path: Path, data: Any) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, default=str) + "\n")


def normalize_variant_list(names: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for name in names:
        v = normalize_variant_name(name)
        if v not in seen:
            result.append(v)
            seen.add(v)
    return result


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
    dataset = DepthEstimationDataset(samples=samples, image_size=image_size, augment=augment)
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=num_workers > 0, generator=gen,
    )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    total_epochs: int,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0
    progress = tqdm(loader, desc=f"Train depth epoch {epoch}/{total_epochs}", leave=False)
    for batch in progress:
        images = batch["image"].to(device, non_blocking=True)
        gt_depth = batch["depth"].to(device, non_blocking=True)
        valid = batch["valid_mask"].to(device, non_blocking=True)

        outputs = model(images)
        pred_depth = outputs["depth"]
        loss = depth_loss(pred_depth, gt_depth, valid)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1
        progress.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(n_batches, 1)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.inference_mode()
def evaluate_depth(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    description: str,
    prediction_root: Path | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    model.eval()
    meter = DepthMeter()
    records: list[dict[str, Any]] = []

    progress = tqdm(loader, desc=description, leave=False)
    for batch in progress:
        images = batch["image"].to(device, non_blocking=True)
        gt_depth = batch["depth"].to(device, non_blocking=True)
        valid = batch["valid_mask"].to(device, non_blocking=True)

        outputs = model(images)
        pred_depth = outputs["depth"]
        loss = depth_loss(pred_depth, gt_depth, valid)

        pred_np = pred_depth.cpu().numpy()
        gt_np = gt_depth.cpu().numpy()
        valid_np = valid.cpu().numpy()
        meter.update(pred_np, gt_np, valid_np, loss=loss.item())

        if prediction_root is not None:
            images_np = np.clip(
                np.round(batch["image"].numpy().transpose(0, 2, 3, 1) * 255.0), 0, 255
            ).astype(np.uint8)
            for b_idx in range(images_np.shape[0]):
                scene_id = batch["scene_id"][b_idx]
                frame_id = int(batch["frame_id"][b_idx])
                overlay = render_depth_overlay(
                    images_np[b_idx],
                    pred_np[b_idx, 0],
                    gt_np[b_idx, 0],
                    valid_np[b_idx, 0],
                )
                scene_root = ensure_dir(prediction_root / scene_id / "overlays")
                Image.fromarray(overlay, mode="RGB").save(scene_root / f"{frame_id:06d}.png")
                records.append({
                    "scene_id": scene_id, "frame_id": frame_id,
                    "overlay_path": f"{scene_id}/overlays/{frame_id:06d}.png",
                })

    return meter.to_metrics(), records


def render_depth_overlay(
    rgb: np.ndarray,
    pred: np.ndarray,
    gt: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    """Render 3-panel visualization: RGB | Pred Depth | GT Depth."""
    h, w = rgb.shape[:2]
    max_depth = max(float(gt[valid > 0.5].max()) if (valid > 0.5).any() else 5.0, 0.5)

    def colorize(depth_map: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        d = np.clip(depth_map / max_depth, 0, 1)
        d_uint8 = (d * 255).astype(np.uint8)
        colored = cv2.applyColorMap(d_uint8, cv2.COLORMAP_MAGMA)
        colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
        if mask is not None:
            colored[mask < 0.5] = 0
        return colored

    pred_vis = colorize(np.clip(pred, 0, max_depth))
    gt_vis = colorize(gt, valid)

    # 2px white separator
    sep = np.full((h, 2, 3), 255, dtype=np.uint8)
    panel = np.concatenate([rgb, sep, pred_vis, sep, gt_vis], axis=1)
    return panel


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def select_scene_ids(args: argparse.Namespace, dataset_root: Path) -> list[str]:
    scene_dirs = resolve_scene_dirs(dataset_root, scene_ids=args.scene_ids)
    if args.limit_scenes is not None:
        scene_dirs = scene_dirs[:args.limit_scenes]
    return [d.name for d in scene_dirs]


def train_and_evaluate(
    args: argparse.Namespace,
    run_dir: Path,
    dataset_root: Path,
    splits: dict[str, list[str]],
    device: torch.device,
) -> dict[str, Any]:
    train_variant = normalize_variant_name(args.train_variant)
    eval_variants = normalize_variant_list(args.eval_variants)
    image_size = (args.image_height, args.image_width)

    train_samples = build_depth_samples(dataset_root, train_variant, splits["train"], args.limit_frames_per_scene)
    val_samples = build_depth_samples(dataset_root, train_variant, splits["val"], args.limit_frames_per_scene)
    print(f"  Train samples: {len(train_samples)}, Val samples: {len(val_samples)}")

    model = build_depth_model(args.model).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"  Model: {args.model}, parameters: {param_count:,}")

    lr = min(args.learning_rate, 1e-4) if "transformer" in args.model else args.learning_rate
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    pin_memory = device.type == "cuda"
    train_loader = build_loader(train_samples, image_size, args.batch_size, args.num_workers, args.seed, True, True, pin_memory)
    val_loader = build_loader(val_samples, image_size, args.batch_size, args.num_workers, args.seed + 1, False, False, pin_memory)

    checkpoint_path = run_dir / f"{args.model}_best.pt"
    history: list[dict[str, Any]] = []
    best_abs_rel = float("inf")
    best_epoch = -1

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, epoch, args.epochs)
        scheduler.step()
        val_metrics, _ = evaluate_depth(model, val_loader, device, f"Val epoch {epoch}/{args.epochs}")

        record = {"epoch": epoch, "train_loss": train_loss, "val": val_metrics}
        history.append(record)

        val_abs_rel = float(val_metrics.get("abs_rel", float("inf")))
        if val_abs_rel < best_abs_rel:
            best_abs_rel = val_abs_rel
            best_epoch = epoch
            torch.save({
                "model_name": args.model,
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "train_variant": train_variant,
                "image_size": list(image_size),
                "val_metrics": val_metrics,
            }, checkpoint_path)

        print(f"  Epoch {epoch}/{args.epochs} — train_loss={train_loss:.4f}, val_abs_rel={val_abs_rel:.4f}, best={best_abs_rel:.4f} (ep{best_epoch})")

    write_jsonl(run_dir / "history.jsonl", history)

    # Load best and evaluate all variants
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    evaluation_results: dict[str, Any] = {}
    for variant in eval_variants:
        variant_samples = build_depth_samples(dataset_root, variant, splits["test"], args.limit_frames_per_scene)
        if not variant_samples:
            print(f"  [SKIP] No samples for variant '{variant}'")
            continue

        loader = build_loader(variant_samples, image_size, args.batch_size, args.num_workers, args.seed + 2, False, False, pin_memory)
        pred_root = None
        if args.save_predictions:
            pred_root = ensure_dir(run_dir / "predictions" / variant)

        metrics, records = evaluate_depth(model, loader, device, f"Eval {variant}", pred_root)
        payload = {"variant_name": variant, "num_samples": len(variant_samples), "metrics": metrics}
        variant_dir = ensure_dir(run_dir / "eval" / variant)
        write_json(variant_dir / "summary.json", payload)
        if records:
            write_jsonl(variant_dir / "predictions.jsonl", records)
        evaluation_results[variant] = payload
        print(f"  Eval {variant}: abs_rel={metrics['abs_rel']:.4f}, delta_1={metrics['delta_1']:.4f}")

    return {
        "model_name": args.model,
        "train_variant": train_variant,
        "image_size": list(image_size),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "best_epoch": best_epoch,
        "best_val_abs_rel": best_abs_rel,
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
    splits = split_scene_ids(scene_ids, train_ratio=args.train_ratio, val_ratio=args.val_ratio, seed=args.seed)
    if not splits["test"]:
        raise ValueError("No test scenes in split.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"{args.model}_clean_{timestamp}"
    run_dir = output_dir / run_name
    if run_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Run directory exists: {run_dir}")
    ensure_dir(run_dir)

    write_json(run_dir / "config.json", {
        "task": "depth_estimation",
        "dataset_root": str(dataset_root),
        "model": args.model,
        "train_variant": normalize_variant_name(args.train_variant),
        "eval_variants": normalize_variant_list(args.eval_variants),
        "train_ratio": args.train_ratio, "val_ratio": args.val_ratio,
        "seed": args.seed, "image_height": args.image_height, "image_width": args.image_width,
        "batch_size": args.batch_size, "epochs": args.epochs,
        "learning_rate": args.learning_rate, "weight_decay": args.weight_decay,
        "device": str(device), "save_predictions": args.save_predictions,
    })
    write_json(run_dir / "splits.json", {
        "train": splits["train"], "val": splits["val"], "test": splits["test"],
        "counts": {k: len(v) for k, v in splits.items()},
    })

    print(f"=== Depth Estimation: {args.model} on {device} ===")
    print(f"  Scenes: {len(scene_ids)} (train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])})")
    summary = train_and_evaluate(args, run_dir, dataset_root, splits, device)
    summary["run_dir"] = str(run_dir)
    summary["device"] = str(device)
    write_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
