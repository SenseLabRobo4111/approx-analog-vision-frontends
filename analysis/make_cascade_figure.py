#!/usr/bin/env python3
"""Layer-wise cascade figure (Reviewer 1/2): how a perception change propagates
through 3-D mapping into planning, with amplification.

Layers per variant:
  perception : depth δ1 and seg IoU   (% of clean)
  mapping    : Chamfer distance (m), 5-method mean   (lower = better; shown as
               % of clean error, capped)
  planning   : success rate (% of clean) — uses multi-seed CI table if present,
               else the existing 5-method stats.

Variants ordered by planning severity to make the amplification visible.
"""
from __future__ import annotations
import csv, json, glob, os, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "analysis", "figures"); os.makedirs(FIG, exist_ok=True)
MAP5 = ["tsdf_fusion", "pointcloud", "surfel", "dense_grid", "bilateral_pcl"]

def seg_iou():
    agg = collections.defaultdict(list)
    for r in csv.DictReader(open(os.path.join(ROOT, "outputs/reports/seg_full_degradation/seg_all_variants.csv"))):
        try: agg[r["variant"]].append(float(r["iou"]))
        except: pass
    return {k: float(np.mean(v)) for k, v in agg.items()}

def depth_d1():
    agg = collections.defaultdict(list)
    for f in glob.glob(os.path.join(ROOT, "outputs/phase5b_depth/depth_*_clean_*/summary.json")):
        for v, info in json.load(open(f)).get("evaluation", {}).items():
            agg[v].append(info["metrics"]["delta_1"])
    return {k: float(np.mean(v)) for k, v in agg.items()}

def chamfer():
    agg = collections.defaultdict(list)
    for r in csv.DictReader(open(os.path.join(ROOT, "outputs/3d_mapping_benchmark/summary.csv"))):
        if r["method"] in MAP5:
            try:
                c = float(r["chamfer_m"])
                if np.isfinite(c): agg[r["variant"]].append(c)
            except: pass
    return {k: float(np.mean(v)) for k, v in agg.items()}

def planning():
    ci = os.path.join(ROOT, "outputs/planning_multiseed/ci_by_variant.csv")
    if os.path.exists(ci):
        return {r["variant"]: float(r["success"]) for r in csv.DictReader(open(ci))}
    # fallback to existing 5-method stats
    out = {}
    for r in csv.DictReader(open(os.path.join(ROOT, "outputs/bev_planning_benchmark_5methods/stats_by_variant.csv"))):
        out[r["variant"]] = float(r["success_rate"])
    return out

SEG, DEP, CHM, PLN = seg_iou(), depth_d1(), chamfer(), planning()

VARIANTS = ["clean", "q6", "q4", "q3", "q2", "q8_clip0_0p8",
            "q8_rn0p03", "q8_rn0p05", "q8_rn0p1",
            "q8_g1p2", "q8_o0p05", "q8_o0p1", "q8_o0p2", "q8_fpnc0p02_fpnp0p01"]
VARIANTS = [v for v in VARIANTS if v in PLN and v in DEP and v in SEG]
VARIANTS.sort(key=lambda v: -PLN.get(v, 0))  # by planning success desc

def pct(d, v):  # % of clean for higher-is-better
    return 100 * d[v] / d["clean"] if d.get("clean") else np.nan

# Map layer: Chamfer has no 'clean' row (clean = GT, ~0 error). Show map quality as
# % of the best (lowest-Chamfer) variant so the layer is comparable without a clean ref.
best_chm = min(CHM.values()) if CHM else None
def map_pct(v):
    if v == "clean":
        return 100.0
    return 100 * best_chm / CHM[v] if (best_chm and CHM.get(v)) else np.nan

seg = [pct(SEG, v) for v in VARIANTS]
dep = [pct(DEP, v) for v in VARIANTS]
pln = [pct(PLN, v) for v in VARIANTS]
chm = [map_pct(v) for v in VARIANTS]

x = np.arange(len(VARIANTS))
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(x, seg, "-o", label="① Seg IoU (% clean)", color="#3498DB")
ax.plot(x, dep, "-s", label="① Depth δ1 (% clean)", color="#9B59B6")
ax.plot(x, chm, "-^", label="② Map quality = best-Chamfer/var (%)", color="#E67E22")
ax.plot(x, pln, "-D", label="③ Planning success (% clean)", color="#27AE60", lw=2.4)
ax.set_xticks(x); ax.set_xticklabels(VARIANTS, rotation=55, ha="right", fontsize=8)
ax.set_ylabel("% of clean performance"); ax.set_ylim(0, 118)
ax.axhline(100, ls="--", c="gray", lw=0.7)
ax.set_title("Cross-layer cascade: small perception/map errors amplify into large planning failures")
ax.legend(fontsize=9, loc="lower left"); fig.tight_layout()
out = os.path.join(FIG, "cascade_perception_to_planning.png")
fig.savefig(out, dpi=150, bbox_inches="tight", pad_inches=0.2); plt.close(fig)
print("wrote", out)
print("variants:", VARIANTS)
