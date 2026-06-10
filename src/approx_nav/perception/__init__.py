"""Phase 5 free-space perception helpers."""

from .data import (
    FreeSpaceSample,
    FreeSpaceSegmentationDataset,
    build_samples,
    estimate_epoch_steps,
    normalize_variant_name,
    resolve_scene_dirs,
    split_scene_ids,
    summarize_sample_balance,
)
from .metrics import BinarySegmentationMeter, binary_dice_loss, perfect_oracle_metrics
from .models import (
    AVAILABLE_MODELS,
    BiSeNetV2SmallFreeSpace,
    DeepLabV3LiteFreeSpace,
    ENetFreeSpace,
    FastSCNNFreeSpace,
    ICNetFreeSpace,
    MobileNetV3SegFreeSpace,
    SeaFormerFreeSpace,
    SegNetFreeSpace,
    TopFormerFreeSpace,
    TinyUNetFreeSpace,
    build_model,
)

__all__ = [
    "AVAILABLE_MODELS",
    "BiSeNetV2SmallFreeSpace",
    "BinarySegmentationMeter",
    "ENetFreeSpace",
    "DeepLabV3LiteFreeSpace",
    "FastSCNNFreeSpace",
    "ICNetFreeSpace",
    "MobileNetV3SegFreeSpace",
    "SeaFormerFreeSpace",
    "SegNetFreeSpace",
    "TopFormerFreeSpace",
    "TinyUNetFreeSpace",
    "FreeSpaceSample",
    "FreeSpaceSegmentationDataset",
    "binary_dice_loss",
    "build_model",
    "build_samples",
    "estimate_epoch_steps",
    "normalize_variant_name",
    "perfect_oracle_metrics",
    "resolve_scene_dirs",
    "split_scene_ids",
    "summarize_sample_balance",
]
