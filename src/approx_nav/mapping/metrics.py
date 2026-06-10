"""Evaluation metrics for 3D mapping quality."""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import open3d as o3d
except ImportError:
    o3d = None  # type: ignore[assignment]


def chamfer_distance(
    pc_a: "o3d.geometry.PointCloud",
    pc_b: "o3d.geometry.PointCloud",
    max_dist: float = 0.5,
) -> dict[str, float]:
    """Bidirectional Chamfer distance using Open3D KDTree.

    Returns accuracy (a→b), completeness (b→a), chamfer (average), all in metres.
    """
    pts_a = np.asarray(pc_a.points)
    pts_b = np.asarray(pc_b.points)

    if len(pts_a) == 0 or len(pts_b) == 0:
        return {"accuracy_m": max_dist, "completeness_m": max_dist, "chamfer_m": max_dist}

    tree_b = o3d.geometry.KDTreeFlann(pc_b)
    dists_a2b = np.empty(len(pts_a), dtype=np.float64)
    for i, pt in enumerate(pts_a):
        _, _, d2 = tree_b.search_knn_vector_3d(pt, 1)
        dists_a2b[i] = min(np.sqrt(d2[0]), max_dist)

    tree_a = o3d.geometry.KDTreeFlann(pc_a)
    dists_b2a = np.empty(len(pts_b), dtype=np.float64)
    for i, pt in enumerate(pts_b):
        _, _, d2 = tree_a.search_knn_vector_3d(pt, 1)
        dists_b2a[i] = min(np.sqrt(d2[0]), max_dist)

    accuracy = float(np.mean(dists_a2b))
    completeness = float(np.mean(dists_b2a))
    return {
        "accuracy_m": accuracy,
        "completeness_m": completeness,
        "chamfer_m": (accuracy + completeness) / 2.0,
    }


def f_score(
    pc_a: "o3d.geometry.PointCloud",
    pc_b: "o3d.geometry.PointCloud",
    threshold: float = 0.05,
) -> dict[str, float]:
    """F-score: harmonic mean of precision and recall at distance threshold."""
    pts_a = np.asarray(pc_a.points)
    pts_b = np.asarray(pc_b.points)

    if len(pts_a) == 0 or len(pts_b) == 0:
        return {"precision": 0.0, "recall": 0.0, "f_score": 0.0}

    tree_b = o3d.geometry.KDTreeFlann(pc_b)
    hits_a = 0
    for pt in pts_a:
        _, _, d2 = tree_b.search_knn_vector_3d(pt, 1)
        if np.sqrt(d2[0]) < threshold:
            hits_a += 1
    precision = hits_a / len(pts_a)

    tree_a = o3d.geometry.KDTreeFlann(pc_a)
    hits_b = 0
    for pt in pts_b:
        _, _, d2 = tree_a.search_knn_vector_3d(pt, 1)
        if np.sqrt(d2[0]) < threshold:
            hits_b += 1
    recall = hits_b / len(pts_b)

    denom = precision + recall
    fs = 2.0 * precision * recall / denom if denom > 0 else 0.0
    return {"precision": precision, "recall": recall, "f_score": fs}


def color_psnr(
    pc_a: "o3d.geometry.PointCloud",
    pc_b: "o3d.geometry.PointCloud",
    max_dist: float = 0.1,
) -> float:
    """Colour PSNR between nearest-neighbour matched points within max_dist."""
    pts_a = np.asarray(pc_a.points)
    cols_a = np.asarray(pc_a.colors)
    pts_b = np.asarray(pc_b.points)
    cols_b = np.asarray(pc_b.colors)

    if len(pts_a) == 0 or len(pts_b) == 0 or len(cols_a) == 0 or len(cols_b) == 0:
        return 0.0

    tree_b = o3d.geometry.KDTreeFlann(pc_b)
    matched_a: list[np.ndarray] = []
    matched_b: list[np.ndarray] = []

    for i, pt in enumerate(pts_a):
        _, idx, d2 = tree_b.search_knn_vector_3d(pt, 1)
        if np.sqrt(d2[0]) < max_dist:
            matched_a.append(cols_a[i])
            matched_b.append(cols_b[idx[0]])

    if len(matched_a) < 10:
        return 0.0

    ca = np.array(matched_a)
    cb = np.array(matched_b)
    mse = float(np.mean((ca - cb) ** 2))
    if mse < 1e-10:
        return 100.0
    return float(10.0 * np.log10(1.0 / mse))


def occupancy_metrics_bev(
    pred_grid: np.ndarray,
    gt_grid: np.ndarray,
) -> dict[str, float]:
    """Occupancy accuracy and free-space IoU for BEV grids.

    Both grids must be same shape. True = occupied.
    """
    if pred_grid.shape != gt_grid.shape:
        h = min(pred_grid.shape[0], gt_grid.shape[0])
        w = min(pred_grid.shape[1], gt_grid.shape[1])
        pred_grid = pred_grid[:h, :w]
        gt_grid = gt_grid[:h, :w]

    pred = pred_grid.astype(bool)
    gt = gt_grid.astype(bool)

    accuracy = float(np.mean(pred == gt))

    # Occupied IoU
    occ_inter = float(np.sum(pred & gt))
    occ_union = float(np.sum(pred | gt))
    occ_iou = occ_inter / max(occ_union, 1.0)

    # Free-space IoU
    free_pred = ~pred
    free_gt = ~gt
    fs_inter = float(np.sum(free_pred & free_gt))
    fs_union = float(np.sum(free_pred | free_gt))
    fs_iou = fs_inter / max(fs_union, 1.0)

    return {
        "bev_occ_acc": accuracy,
        "bev_occ_iou": occ_iou,
        "bev_fs_iou": fs_iou,
    }


class MappingMeter:
    """Accumulate per-scene 3D mapping metrics."""

    def __init__(self) -> None:
        self._records: list[dict[str, Any]] = []

    def update(
        self,
        scene_id: str,
        reconstructed_pc: "o3d.geometry.PointCloud",
        gt_pc: "o3d.geometry.PointCloud",
        reconstructed_bev: np.ndarray | None = None,
        gt_bev: np.ndarray | None = None,
        runtime_s: float = 0.0,
        peak_memory_mb: float = 0.0,
        has_color: bool = True,
    ) -> dict[str, Any]:
        """Compute metrics for one scene and accumulate."""
        record: dict[str, Any] = {"scene_id": scene_id}

        # Geometric metrics
        cd = chamfer_distance(reconstructed_pc, gt_pc)
        record["accuracy_cm"] = round(cd["accuracy_m"] * 100, 4)
        record["completeness_cm"] = round(cd["completeness_m"] * 100, 4)
        record["chamfer_cm"] = round(cd["chamfer_m"] * 100, 4)

        fs5 = f_score(reconstructed_pc, gt_pc, threshold=0.05)
        record["f_score_5cm"] = round(fs5["f_score"], 4)

        fs10 = f_score(reconstructed_pc, gt_pc, threshold=0.10)
        record["f_score_10cm"] = round(fs10["f_score"], 4)

        # Color metrics
        if has_color:
            record["color_psnr"] = round(color_psnr(reconstructed_pc, gt_pc), 2)
        else:
            record["color_psnr"] = 0.0

        # BEV metrics
        if reconstructed_bev is not None and gt_bev is not None:
            bev = occupancy_metrics_bev(reconstructed_bev, gt_bev)
            record.update(bev)
        else:
            record["bev_occ_acc"] = 0.0
            record["bev_occ_iou"] = 0.0
            record["bev_fs_iou"] = 0.0

        record["runtime_s"] = round(runtime_s, 3)
        record["peak_memory_mb"] = round(peak_memory_mb, 1)

        self._records.append(record)
        return record

    def compute(self) -> dict[str, Any]:
        """Return aggregated metrics across all scenes."""
        if not self._records:
            return {"num_scenes": 0}

        keys = [k for k in self._records[0] if k != "scene_id"]
        agg: dict[str, Any] = {"num_scenes": len(self._records)}
        for k in keys:
            vals = [r[k] for r in self._records]
            agg[k] = round(float(np.mean(vals)), 4)
        return agg

    @property
    def records(self) -> list[dict[str, Any]]:
        return list(self._records)
