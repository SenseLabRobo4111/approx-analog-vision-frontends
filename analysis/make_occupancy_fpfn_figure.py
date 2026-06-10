#!/usr/bin/env python3
"""Reviewer-3 evidence (map domain): occupancy-grid false positives / false
negatives vs GT, and depth residuals.

Shows WHY clipping helps planning while noise hurts it:
  - clip[0,0.8] produces almost no false obstacles (FP) vs the clean/GT map,
  - read noise / offset hallucinate many false obstacles (high FP) that block
    the planner.

Panels:
  (top)    GT occupancy | clip FP/FN overlay | read-noise FP/FN overlay
  (bottom) FP-rate and FN-rate bars across variants (mean over scenes)
           + depth-residual magnitude per variant.
"""
from __future__ import annotations
import sys, os, glob
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from run_bev_planning_benchmark import ply_to_bev  # noqa
from approx_nav.mapping.data import degrade_depth  # noqa

FIG = ROOT / "analysis" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
MAP = ROOT / "outputs" / "3d_mapping_benchmark"
METHOD = "tsdf_fusion"
SCENES = ["replica_apt_0", "replica_apt_1", "replica_apt_2", "replica_apt_3",
          "replica_apt_4", "replica_apt_5"]
VARIANTS = ["clean", "q8_clip0_0p8", "q8_rn0p03", "q8_o0p1", "q8_g1p2", "q4"]
VLAB = {"clean": "clean", "q8_clip0_0p8": "clip[0,0.8]", "q8_rn0p03": "rn σ0.03",
        "q8_o0p1": "offset0.1", "q8_g1p2": "gain1.2", "q4": "q4"}

def fp_fn(gt_obs, gt_observed, var_obs):
    region = gt_observed
    fp = var_obs & ~gt_obs & region   # hallucinated obstacle
    fn = ~var_obs & gt_obs & region   # missed obstacle
    denom = max(1, int(region.sum()))
    return fp, fn, fp.sum() / denom, fn.sum() / denom

# ---- aggregate FP/FN over scenes ----
fp_rates = {v: [] for v in VARIANTS}; fn_rates = {v: [] for v in VARIANTS}
panel = {}
for scene in SCENES:
    gt_ply = MAP / scene / METHOD / "clean" / "reconstruction.ply"
    if not gt_ply.exists():
        continue
    gt_obs, gt_observed, gt_meta = ply_to_bev(str(gt_ply))
    for v in VARIANTS:
        ply = MAP / scene / METHOD / v / "reconstruction.ply"
        if not ply.exists():
            continue
        vobs, _, _ = ply_to_bev(str(ply), bounds=gt_meta, gt_floor_y=gt_meta.get("floor_y"))
        h = min(vobs.shape[0], gt_obs.shape[0]); w = min(vobs.shape[1], gt_obs.shape[1])
        fp, fn, fpr, fnr = fp_fn(gt_obs[:h, :w], gt_observed[:h, :w], vobs[:h, :w])
        fp_rates[v].append(fpr); fn_rates[v].append(fnr)
        if scene == "replica_apt_0":
            panel[v] = (gt_obs[:h, :w], gt_observed[:h, :w], vobs[:h, :w], fp, fn)

# ---- depth residual magnitude per variant (over frames of apt_0) ----
depth_res = {}
dfiles = sorted(glob.glob(str(ROOT / "data/3d_bench_prepared/replica_apt_0/depth/*.npy")))[:30]
for v in VARIANTS:
    if v == "clean":
        depth_res[v] = 0.0; continue
    diffs = []
    for i, f in enumerate(dfiles):
        d = np.load(f).astype(np.float32)
        dd = degrade_depth(d, v, scene_id="replica_apt_0", frame_id=i)
        valid = np.isfinite(d) & (d > 0)
        diffs.append(np.abs(dd[valid] - d[valid]).mean())
    depth_res[v] = float(np.mean(diffs))

# ---- plot ----
fig = plt.figure(figsize=(13, 8))
gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1])

def overlay(ax, gt_obs, observed, vobs, fp, fn, title):
    img = np.ones((*gt_obs.shape, 3))
    img[~observed] = [0.85, 0.85, 0.85]      # unobserved gray
    img[gt_obs] = [0.15, 0.15, 0.15]         # true obstacle dark
    img[fp] = [0.90, 0.20, 0.20]             # false positive red
    img[fn] = [0.20, 0.40, 0.95]             # false negative blue
    ax.imshow(img, origin="lower"); ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])

# top: GT, clip, rn
ax0 = fig.add_subplot(gs[0, 0])
g = panel["clean"]; overlay(ax0, g[0], g[1], g[2], g[3], g[4], "GT / clean occupancy")
for col, v in zip([1, 2], ["q8_clip0_0p8", "q8_rn0p03"]):
    ax = fig.add_subplot(gs[0, col]); g = panel[v]
    fpr = np.mean(fp_rates[v]) * 100; fnr = np.mean(fn_rates[v]) * 100
    overlay(ax, g[0], g[1], g[2], g[3], g[4],
            f"{VLAB[v]}  (FP={fpr:.1f}%  FN={fnr:.1f}%)\nred=false obstacle  blue=missed")

# bottom-left+mid: FP/FN bars
axb = fig.add_subplot(gs[1, :2])
x = np.arange(len(VARIANTS)); wbar = 0.38
fpv = [np.mean(fp_rates[v]) * 100 for v in VARIANTS]
fnv = [np.mean(fn_rates[v]) * 100 for v in VARIANTS]
axb.bar(x - wbar/2, fpv, wbar, label="False positive (hallucinated obstacle)", color="#E74C3C")
axb.bar(x + wbar/2, fnv, wbar, label="False negative (missed obstacle)", color="#3498DB")
axb.set_xticks(x); axb.set_xticklabels([VLAB[v] for v in VARIANTS], fontsize=9)
axb.set_ylabel("% of observed cells"); axb.legend(fontsize=8)
axb.set_title("Occupancy errors vs GT — clip stays near clean; noise/offset hallucinate obstacles")

# bottom-right: depth residual
axd = fig.add_subplot(gs[1, 2])
dv = [depth_res[v] for v in VARIANTS]
axd.bar(x, dv, color="#8E44AD")
axd.set_xticks(x); axd.set_xticklabels([VLAB[v] for v in VARIANTS], rotation=40, ha="right", fontsize=8)
axd.set_ylabel("mean |depth residual| (m)"); axd.set_title("Depth residual vs clean")

fig.suptitle("Map-domain evidence: clipping ≈ clean (few false obstacles); read-noise/offset inject false obstacles that block planning", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.96])
out = FIG / "occupancy_fpfn_depth_residual.png"
fig.savefig(str(out), dpi=140, bbox_inches="tight", pad_inches=0.2); plt.close(fig)
print("FP% :", {VLAB[v]: round(np.mean(fp_rates[v])*100, 2) for v in VARIANTS})
print("FN% :", {VLAB[v]: round(np.mean(fn_rates[v])*100, 2) for v in VARIANTS})
print("depthres(m):", {VLAB[v]: round(depth_res[v], 3) for v in VARIANTS})
print("wrote", out)
