"""Visual odometry metrics and losses."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Rodrigues rotation (pure torch, differentiable)
# ---------------------------------------------------------------------------

def axis_angle_to_matrix(aa: torch.Tensor) -> torch.Tensor:
    """Convert axis-angle (B, 3) to rotation matrix (B, 3, 3) via Rodrigues."""
    angle = aa.norm(dim=-1, keepdim=True).clamp(min=1e-8)  # (B, 1)
    axis = aa / angle  # (B, 3)
    K = torch.zeros(*aa.shape[:-1], 3, 3, device=aa.device, dtype=aa.dtype)
    K[..., 0, 1] = -axis[..., 2]
    K[..., 0, 2] = axis[..., 1]
    K[..., 1, 0] = axis[..., 2]
    K[..., 1, 2] = -axis[..., 0]
    K[..., 2, 0] = -axis[..., 1]
    K[..., 2, 1] = axis[..., 0]
    angle = angle.unsqueeze(-1)  # (B, 1, 1)
    I = torch.eye(3, device=aa.device, dtype=aa.dtype).expand_as(K)
    R = I + torch.sin(angle) * K + (1 - torch.cos(angle)) * (K @ K)
    return R


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

def translation_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """L1 loss on translation vectors (B, 3)."""
    return torch.mean(torch.abs(pred - gt))


def rotation_geodesic_loss(pred_aa: torch.Tensor, gt_aa: torch.Tensor) -> torch.Tensor:
    """Geodesic loss between predicted and GT rotations in axis-angle."""
    R_pred = axis_angle_to_matrix(pred_aa)
    R_gt = axis_angle_to_matrix(gt_aa)
    R_diff = R_pred @ R_gt.transpose(-1, -2)
    trace = R_diff.diagonal(dim1=-2, dim2=-1).sum(-1)
    angle = torch.acos(torch.clamp((trace - 1.0) / 2.0, -1.0 + 1e-7, 1.0 - 1e-7))
    return torch.mean(angle)


def vo_loss(
    pred_trans: torch.Tensor,
    gt_trans: torch.Tensor,
    pred_rot: torch.Tensor,
    gt_rot: torch.Tensor,
    rot_weight: float = 1.0,
) -> torch.Tensor:
    """Combined translation + rotation loss."""
    return translation_loss(pred_trans, gt_trans) + rot_weight * rotation_geodesic_loss(pred_rot, gt_rot)


# ---------------------------------------------------------------------------
# Meter
# ---------------------------------------------------------------------------

@dataclass
class VOMeter:
    """Accumulates VO predictions for epoch-level metrics."""

    _pred_trans: list[np.ndarray] = field(default_factory=list)
    _gt_trans: list[np.ndarray] = field(default_factory=list)
    _pred_rot: list[np.ndarray] = field(default_factory=list)
    _gt_rot: list[np.ndarray] = field(default_factory=list)
    _loss_sum: float = 0.0
    _num_batches: int = 0

    def update(
        self,
        pred_trans: np.ndarray,
        gt_trans: np.ndarray,
        pred_rot: np.ndarray,
        gt_rot: np.ndarray,
        loss: float | None = None,
    ) -> None:
        self._pred_trans.append(pred_trans)
        self._gt_trans.append(gt_trans)
        self._pred_rot.append(pred_rot)
        self._gt_rot.append(gt_rot)
        self._num_batches += 1
        if loss is not None:
            self._loss_sum += loss

    def to_metrics(self) -> dict[str, float]:
        if not self._pred_trans:
            return {"ate": 0.0, "rot_error_deg": 0.0, "rpe": 0.0, "mean_loss": 0.0}

        pt = np.concatenate(self._pred_trans, axis=0)
        gt = np.concatenate(self._gt_trans, axis=0)
        pr = np.concatenate(self._pred_rot, axis=0)
        gr = np.concatenate(self._gt_rot, axis=0)

        # Translation error (ATE)
        trans_err = np.linalg.norm(pt - gt, axis=-1)
        ate = float(np.mean(trans_err))
        median_ate = float(np.median(trans_err))

        # Rotation error
        rot_errs = []
        for p, g in zip(pr, gr):
            R_p = _aa_to_mat(p)
            R_g = _aa_to_mat(g)
            R_diff = R_p @ R_g.T
            trace = np.clip(np.trace(R_diff), -1.0, 3.0)
            angle = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
            rot_errs.append(np.degrees(angle))
        rot_err = float(np.mean(rot_errs))
        median_rot_err = float(np.median(rot_errs))

        # RPE combined
        rpe = float(np.mean(np.sqrt(trans_err ** 2 + (np.array(rot_errs) * np.pi / 180) ** 2)))

        b = max(self._num_batches, 1)
        return {
            "ate": ate,
            "median_ate": median_ate,
            "rot_error_deg": rot_err,
            "median_rot_error_deg": median_rot_err,
            "rpe": rpe,
            "mean_loss": self._loss_sum / b,
        }


def _aa_to_mat(aa: np.ndarray) -> np.ndarray:
    """Axis-angle to rotation matrix (numpy)."""
    angle = np.linalg.norm(aa)
    if angle < 1e-8:
        return np.eye(3)
    axis = aa / angle
    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0],
    ])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
