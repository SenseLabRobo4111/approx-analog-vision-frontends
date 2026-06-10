"""Depth estimation metrics and losses."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


def compute_depth_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    valid: np.ndarray,
) -> dict[str, float]:
    """Compute standard depth estimation metrics on valid pixels."""
    mask = valid.astype(bool).ravel()
    if mask.sum() == 0:
        return {k: 0.0 for k in ("abs_rel", "sq_rel", "rmse", "rmse_log", "delta_1", "delta_2", "delta_3")}

    p = np.clip(pred.ravel()[mask], 1e-3, 10.0)
    g = gt.ravel()[mask]

    thresh = np.maximum(p / g, g / p)
    abs_diff = np.abs(p - g)

    return {
        "abs_rel": float(np.mean(abs_diff / g)),
        "sq_rel": float(np.mean((abs_diff ** 2) / g)),
        "rmse": float(np.sqrt(np.mean(abs_diff ** 2))),
        "rmse_log": float(np.sqrt(np.mean((np.log(p) - np.log(g)) ** 2))),
        "delta_1": float(np.mean(thresh < 1.25)),
        "delta_2": float(np.mean(thresh < 1.25 ** 2)),
        "delta_3": float(np.mean(thresh < 1.25 ** 3)),
    }


@dataclass
class DepthMeter:
    """Accumulates depth predictions for epoch-level metrics."""

    _abs_rel_sum: float = 0.0
    _sq_rel_sum: float = 0.0
    _rmse_sq_sum: float = 0.0
    _rmse_log_sq_sum: float = 0.0
    _delta1_sum: float = 0.0
    _delta2_sum: float = 0.0
    _delta3_sum: float = 0.0
    _valid_count: int = 0
    _loss_sum: float = 0.0
    _num_batches: int = 0

    def update(
        self,
        pred: np.ndarray,
        gt: np.ndarray,
        valid: np.ndarray,
        loss: float | None = None,
    ) -> None:
        mask = valid.astype(bool).ravel()
        n = int(mask.sum())
        if n == 0:
            return

        p = np.clip(pred.ravel()[mask], 1e-3, 10.0)
        g = gt.ravel()[mask]
        thresh = np.maximum(p / g, g / p)
        abs_diff = np.abs(p - g)

        self._abs_rel_sum += float(np.sum(abs_diff / g))
        self._sq_rel_sum += float(np.sum(abs_diff ** 2 / g))
        self._rmse_sq_sum += float(np.sum(abs_diff ** 2))
        self._rmse_log_sq_sum += float(np.sum((np.log(p) - np.log(g)) ** 2))
        self._delta1_sum += float(np.sum(thresh < 1.25))
        self._delta2_sum += float(np.sum(thresh < 1.25 ** 2))
        self._delta3_sum += float(np.sum(thresh < 1.25 ** 3))
        self._valid_count += n
        self._num_batches += 1
        if loss is not None:
            self._loss_sum += loss

    def to_metrics(self) -> dict[str, float]:
        n = max(self._valid_count, 1)
        b = max(self._num_batches, 1)
        return {
            "abs_rel": self._abs_rel_sum / n,
            "sq_rel": self._sq_rel_sum / n,
            "rmse": float(np.sqrt(self._rmse_sq_sum / n)),
            "rmse_log": float(np.sqrt(self._rmse_log_sq_sum / n)),
            "delta_1": self._delta1_sum / n,
            "delta_2": self._delta2_sum / n,
            "delta_3": self._delta3_sum / n,
            "mean_loss": self._loss_sum / b,
        }


def scale_invariant_log_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    valid: torch.Tensor,
    lam: float = 0.5,
) -> torch.Tensor:
    """Scale-invariant logarithmic loss (Eigen et al.)."""
    mask = valid.bool()
    if mask.sum() == 0:
        return pred.sum() * 0.0

    p = torch.clamp(pred[mask], min=1e-3, max=10.0)
    g = gt[mask]
    d = torch.log(p) - torch.log(g)
    return torch.mean(d ** 2) - lam * (torch.mean(d) ** 2)


def gradient_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Edge-aware gradient loss."""
    # valid at both neighbouring pixels
    v_x = valid[:, :, :, 1:] * valid[:, :, :, :-1]
    v_y = valid[:, :, 1:, :] * valid[:, :, :-1, :]

    dx_pred = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dy_pred = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dx_gt = gt[:, :, :, 1:] - gt[:, :, :, :-1]
    dy_gt = gt[:, :, 1:, :] - gt[:, :, :-1, :]

    n_x = v_x.sum().clamp(min=1)
    n_y = v_y.sum().clamp(min=1)

    return (
        (torch.abs(dx_pred - dx_gt) * v_x).sum() / n_x
        + (torch.abs(dy_pred - dy_gt) * v_y).sum() / n_y
    )


def depth_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    valid: torch.Tensor,
    grad_weight: float = 0.5,
) -> torch.Tensor:
    """Combined scale-invariant log + gradient loss."""
    return scale_invariant_log_loss(pred, gt, valid) + grad_weight * gradient_loss(pred, gt, valid)
