#!/usr/bin/env python3
"""Generate causal-collapse figures for the reviewer response.

Uses ONLY data already in the repo (no NAS, no re-run):
  - Seg IoU  : outputs/reports/seg_full_degradation/seg_all_variants.csv
  - Depth d1 : outputs/phase5b_depth/*/summary.json
  - Planning : outputs/bev_planning_benchmark_5methods/stats_by_variant.csv

Figures -> rebuttal/figures/
"""
from __future__ import annotations
import csv, json, glob, os, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "analysis", "figures")
os.makedirs(FIG, exist_ok=True)

# ---------- load metrics ----------
def seg_iou_by_variant():
    agg = collections.defaultdict(list)
    p = os.path.join(ROOT, "outputs/reports/seg_full_degradation/seg_all_variants.csv")
    for r in csv.DictReader(open(p)):
        try: agg[r["variant"]].append(float(r["iou"]))
        except: pass
    return {k: float(np.mean(v)) for k, v in agg.items()}

def depth_d1_by_variant():
    agg = collections.defaultdict(list)
    for f in glob.glob(os.path.join(ROOT, "outputs/phase5b_depth/depth_*_clean_*/summary.json")):
        d = json.load(open(f))
        for v, info in d.get("evaluation", {}).items():
            agg[v].append(info["metrics"]["delta_1"])
    return {k: float(np.mean(v)) for k, v in agg.items()}

def planning_success_by_variant():
    out = {}
    p = os.path.join(ROOT, "outputs/bev_planning_benchmark_5methods/stats_by_variant.csv")
    for r in csv.DictReader(open(p)):
        out[r["variant"]] = float(r["success_rate"])
    return out

SEG = seg_iou_by_variant()
DEPTH = depth_d1_by_variant()
PLAN = planning_success_by_variant()

C_SEG, C_DEPTH, C_PLAN = "#2E86C1", "#E74C3C", "#27AE60"

# ---------- Fig 1: read noise — depth collapses, seg robust ----------
def fig_readnoise():
    vs = ["clean", "q8_rn0p03", "q8_rn0p05", "q8_rn0p1"]
    lbl = ["clean", "σ=0.03", "σ=0.05", "σ=0.10"]
    seg = [SEG[v] / SEG["clean"] * 100 for v in vs]
    dep = [DEPTH[v] / DEPTH["clean"] * 100 for v in vs]
    x = np.arange(len(vs)); w = 0.36
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.bar(x - w/2, seg, w, label="Seg IoU (% of clean)", color=C_SEG)
    ax.bar(x + w/2, dep, w, label="Depth δ1 (% of clean)", color=C_DEPTH)
    for xi, (s, d) in enumerate(zip(seg, dep)):
        ax.text(xi - w/2, s + 1.5, f"{s:.0f}", ha="center", fontsize=8)
        ax.text(xi + w/2, d + 1.5, f"{d:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(lbl)
    ax.set_ylabel("% of clean performance"); ax.set_ylim(0, 115)
    ax.set_title("Read noise: monocular depth collapses, 2-D segmentation is robust")
    ax.axhline(100, ls="--", c="gray", lw=0.8)
    ax.legend(loc="lower left", fontsize=9); fig.tight_layout()
    fig.savefig(os.path.join(FIG, "causal_readnoise_depth_vs_seg.png"), dpi=160)
    plt.close(fig)
    print("read-noise: seg%", [round(s) for s in seg], "depth%", [round(d) for d in dep])

# ---------- Fig 2: offset — navigation cliff, seg gradual ----------
def fig_offset():
    vs = ["clean", "q8_o0p05", "q8_o0p1", "q8_o0p2"]
    lbl = ["clean", "o=0.05", "o=0.10", "o=0.20"]
    seg = [SEG[v] * 100 for v in vs]            # absolute IoU %
    plan = [PLAN[v] * 100 for v in vs]          # absolute success %
    x = np.arange(len(vs))
    fig, ax1 = plt.subplots(figsize=(6.4, 4.0))
    ax1.plot(x, seg, "-o", color=C_SEG, label="Seg IoU (abs %)")
    ax1.set_ylabel("Seg IoU (%)", color=C_SEG); ax1.tick_params(axis="y", labelcolor=C_SEG)
    ax1.set_ylim(0, 100)
    ax2 = ax1.twinx()
    ax2.plot(x, plan, "-s", color=C_PLAN, label="Planning success (abs %)")
    ax2.set_ylabel("Planning success (%)", color=C_PLAN); ax2.tick_params(axis="y", labelcolor=C_PLAN)
    ax2.set_ylim(0, 70)
    ax1.set_xticks(x); ax1.set_xticklabels(lbl)
    ax1.set_title("DC offset: navigation collapses while 2-D segmentation degrades gradually")
    for xi, p in zip(x, plan): ax2.text(xi, p + 1.5, f"{p:.1f}", ha="center", color=C_PLAN, fontsize=8)
    for xi, s in zip(x, seg): ax1.text(xi, s - 5, f"{s:.0f}", ha="center", color=C_SEG, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "causal_offset_nav_vs_seg.png"), dpi=160)
    plt.close(fig)
    print("offset: seg%", [round(s) for s in seg], "plan%", [round(p,1) for p in plan])

# ---------- Fig 3: clip is near-harmless to perception ----------
def fig_clip_harmless():
    vs = ["clean", "q8_clip0_0p6", "q8_clip0_0p8"]
    lbl = ["clean", "clip[0,0.6]", "clip[0,0.8]"]
    seg = [SEG[v] * 100 for v in vs]
    dep = [DEPTH[v] * 100 for v in vs]
    x = np.arange(len(vs)); w = 0.36
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    ax.bar(x - w/2, seg, w, label="Seg IoU (abs %)", color=C_SEG)
    ax.bar(x + w/2, dep, w, label="Depth δ1 (abs %)", color=C_DEPTH)
    for xi, (s, d) in enumerate(zip(seg, dep)):
        ax.text(xi - w/2, s + 1, f"{s:.1f}", ha="center", fontsize=8)
        ax.text(xi + w/2, d + 1, f"{d:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(lbl); ax.set_ylim(0, 100)
    ax.set_ylabel("% (absolute)")
    ax.set_title("Dynamic-range clipping is near-harmless to perception")
    ax.legend(loc="lower center", fontsize=9); fig.tight_layout()
    fig.savefig(os.path.join(FIG, "clip_harmless_perception.png"), dpi=160)
    plt.close(fig)
    print("clip: seg%", [round(s,1) for s in seg], "depth%", [round(d,1) for d in dep])

if __name__ == "__main__":
    fig_readnoise(); fig_offset(); fig_clip_harmless()
    print("figures written to", FIG)
