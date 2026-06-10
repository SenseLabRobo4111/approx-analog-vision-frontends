from __future__ import annotations

from dataclasses import dataclass

import torch


def binary_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probabilities = torch.sigmoid(logits)
    intersection = torch.sum(probabilities * targets, dim=(1, 2, 3))
    denominator = torch.sum(probabilities, dim=(1, 2, 3)) + torch.sum(targets, dim=(1, 2, 3))
    dice_score = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice_score.mean()


@dataclass
class BinarySegmentationMeter:
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0
    loss_sum: float = 0.0
    num_batches: int = 0

    def update(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        threshold: float = 0.5,
        loss: float | None = None,
    ) -> None:
        predictions = torch.sigmoid(logits) >= threshold
        labels = targets >= 0.5

        self.tp += int(torch.logical_and(predictions, labels).sum().item())
        self.fp += int(torch.logical_and(predictions, torch.logical_not(labels)).sum().item())
        self.tn += int(torch.logical_and(torch.logical_not(predictions), torch.logical_not(labels)).sum().item())
        self.fn += int(torch.logical_and(torch.logical_not(predictions), labels).sum().item())
        if loss is not None:
            self.loss_sum += float(loss)
            self.num_batches += 1

    def to_metrics(self) -> dict[str, float]:
        tp = float(self.tp)
        fp = float(self.fp)
        tn = float(self.tn)
        fn = float(self.fn)
        total = tp + fp + tn + fn

        accuracy = (tp + tn) / total if total else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        specificity = tn / (tn + fp) if (tn + fp) else 0.0
        iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
        dice = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) else 0.0
        predicted_positive_ratio = (tp + fp) / total if total else 0.0
        target_positive_ratio = (tp + fn) / total if total else 0.0

        metrics = {
            "pixel_accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "specificity": specificity,
            "iou": iou,
            "dice": dice,
            "predicted_positive_ratio": predicted_positive_ratio,
            "target_positive_ratio": target_positive_ratio,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        }
        if self.num_batches > 0:
            metrics["mean_loss"] = self.loss_sum / self.num_batches
        return metrics


def perfect_oracle_metrics(total_positive: int, total_pixels: int) -> dict[str, float]:
    total_negative = max(total_pixels - total_positive, 0)
    meter = BinarySegmentationMeter(
        tp=int(total_positive),
        fp=0,
        tn=int(total_negative),
        fn=0,
    )
    return meter.to_metrics()
