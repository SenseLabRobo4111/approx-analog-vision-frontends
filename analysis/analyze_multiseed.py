#!/usr/bin/env python3
"""Aggregate multi-seed planning samples -> CI tables, significance tests, figures.

Reads all outputs/planning_multiseed/*/samples.csv (+ oracle), then:
  1. ci_by_variant.csv   : success/collision/path_found mean + 95% CI
                           (scene-cluster bootstrap, 2000 resamples)
  2. significance.csv     : paired clip-vs-clean tests (McNemar on success,
                            Wilcoxon on path-length ratio), overall + breakdowns
  3. figures/planning_success_ci.png : success rate per variant with 95% CI,
                            with Oracle and clean reference lines
  4. figures/clip_vs_clean_breakdown.png : per-scene/planner clip-vs-clean deltas

Run after the planning jobs finish.
"""
from __future__ import annotations
import csv, glob, json, os, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MSDIR = os.path.join(ROOT, "outputs", "planning_multiseed")
FIG = os.path.join(ROOT, "analysis", "figures")
os.makedirs(FIG, exist_ok=True)

VARIANT_ORDER = [
    "oracle", "clean", "q6", "q4", "q3", "q2",
    "q8_clip0_0p6", "q8_clip0_0p8",
    "q8_rn0p03", "q8_rn0p05", "q8_rn0p1",
    "q8_g0p8", "q8_g1p2", "q8_g1p5",
    "q8_o0p05", "q8_o0p1", "q8_o0p2",
    "q8_fpnc0p02_fpnp0p01",
    "q4_rn0p03", "q4_rn0p03_g1p2",
    "q8_rn0p03_g1p2_fpnc0p02_fpnp0p01",
    "q4_rn0p03_g1p2_o0p05_clip0_0p8_fpnc0p02_fpnp0p01",
]
VLABEL = {
    "oracle": "Oracle (GT)", "clean": "clean", "q8_clip0_0p6": "clip[0,0.6]",
    "q8_clip0_0p8": "clip[0,0.8]", "q8_rn0p03": "rn σ0.03", "q8_rn0p05": "rn σ0.05",
    "q8_rn0p1": "rn σ0.1", "q8_g0p8": "gain0.8", "q8_g1p2": "gain1.2", "q8_g1p5": "gain1.5",
    "q8_o0p05": "off0.05", "q8_o0p1": "off0.1", "q8_o0p2": "off0.2",
    "q8_fpnc0p02_fpnp0p01": "FPN", "q4_rn0p03": "q4+rn", "q4_rn0p03_g1p2": "q4+rn+g",
    "q8_rn0p03_g1p2_fpnc0p02_fpnp0p01": "multi-A",
    "q4_rn0p03_g1p2_o0p05_clip0_0p8_fpnc0p02_fpnp0p01": "multi-B",
}


def load():
    rows = []
    for f in glob.glob(os.path.join(MSDIR, "*", "samples.csv")):
        for r in csv.DictReader(open(f)):
            r["success"] = int(r["success"]); r["collision"] = int(r["collision"])
            r["path_found"] = int(r["path_found"])
            r["path_length_ratio"] = float(r["path_length_ratio"])
            rows.append(r)
    return rows


def cluster_bootstrap_ci(records, field, n_boot=2000):
    """95% CI on the mean of `field`, resampling SCENES (clusters)."""
    by_scene = collections.defaultdict(list)
    for r in records:
        by_scene[r["scene"]].append(r[field])
    scenes = list(by_scene)
    if not scenes:
        return (0.0, 0.0, 0.0)
    means = {s: np.mean(by_scene[s]) for s in scenes}
    overall = float(np.mean([r[field] for r in records]))
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(n_boot):
        samp = rng.choice(scenes, size=len(scenes), replace=True)
        boots.append(np.mean([means[s] for s in samp]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return overall, float(lo), float(hi)


def ci_table(rows):
    out = []
    byv = collections.defaultdict(list)
    for r in rows:
        byv[r["variant"]].append(r)
    for v in VARIANT_ORDER:
        recs = byv.get(v)
        if not recs:
            continue
        s, slo, shi = cluster_bootstrap_ci(recs, "success")
        c, clo, chi = cluster_bootstrap_ci(recs, "collision")
        p, plo, phi = cluster_bootstrap_ci(recs, "path_found")
        out.append({"variant": v, "n": len(recs),
                    "success": s, "success_lo": slo, "success_hi": shi,
                    "collision": c, "collision_lo": clo, "collision_hi": chi,
                    "path_found": p, "path_found_lo": plo, "path_found_hi": phi})
    with open(os.path.join(MSDIR, "ci_by_variant.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    return out


def mcnemar(a_succ, b_succ):
    """McNemar paired test on two equal-length 0/1 arrays. Returns (b, c, p)."""
    a = np.array(a_succ); b = np.array(b_succ)
    n01 = int(np.sum((a == 0) & (b == 1)))  # clean fail, clip success
    n10 = int(np.sum((a == 1) & (b == 0)))  # clean success, clip fail
    if n01 + n10 == 0:
        return n01, n10, 1.0
    # exact binomial (two-sided)
    k = min(n01, n10); n = n01 + n10
    p = float(min(1.0, 2 * stats.binom.cdf(k, n, 0.5)))
    return n01, n10, p


def paired_key(r):
    return (r["scene"], r["method"], r["planner"], r["pair"], r["seed"])


def significance(rows):
    """Paired clip-vs-clean significance, overall + by scene and by planner."""
    idx = {}
    for r in rows:
        idx[(r["variant"],) + paired_key(r)] = r
    results = []
    for clip in ["q8_clip0_0p6", "q8_clip0_0p8"]:
        # gather matched pairs (only method!=oracle)
        keys = set(paired_key(r) for r in rows if r["variant"] == "clean" and r["method"] != "oracle")
        def matched(subset_filter=lambda k: True):
            cl, cp, rc, rp = [], [], [], []
            for k in keys:
                if not subset_filter(k):
                    continue
                a = idx.get(("clean",) + k); b = idx.get((clip,) + k)
                if a is None or b is None:
                    continue
                cl.append(a["success"]); cp.append(b["success"])
                rc.append(a["path_length_ratio"]); rp.append(b["path_length_ratio"])
            return cl, cp, rc, rp
        # overall
        cl, cp, rc, rp = matched()
        n01, n10, pval = mcnemar(cl, cp)
        wil = stats.wilcoxon(rc, rp, zero_method="zsplit")[1] if len(rc) > 10 and np.any(np.array(rc) != np.array(rp)) else 1.0
        results.append({"comparison": f"{clip} vs clean", "subset": "ALL",
                        "n_pairs": len(cl), "mean_clean": np.mean(cl), "mean_clip": np.mean(cp),
                        "delta": np.mean(cp) - np.mean(cl),
                        "mcnemar_clip_better": n01, "mcnemar_clean_better": n10,
                        "mcnemar_p": pval, "wilcoxon_pathratio_p": float(wil)})
        # breakdowns by planner, by scene, by mapping method (Reviewer 2 asked for all three)
        def add_breakdown(dim_name, key_index):
            for val in sorted(set(r[dim_name] for r in rows if r["method"] != "oracle")):
                cl, cp, rc, rp = matched(lambda k, _v=val, _i=key_index: k[_i] == _v)
                if len(cl) < 10:
                    continue
                n01, n10, pval = mcnemar(cl, cp)
                results.append({"comparison": f"{clip} vs clean", "subset": f"{dim_name}={val}",
                                "n_pairs": len(cl), "mean_clean": np.mean(cl), "mean_clip": np.mean(cp),
                                "delta": np.mean(cp) - np.mean(cl),
                                "mcnemar_clip_better": n01, "mcnemar_clean_better": n10,
                                "mcnemar_p": pval, "wilcoxon_pathratio_p": np.nan})
        add_breakdown("planner", 2)
        add_breakdown("scene", 0)
        add_breakdown("method", 1)
    with open(os.path.join(MSDIR, "significance.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys())); w.writeheader(); w.writerows(results)
    return results


def fig_success_ci(ci):
    vs = [c["variant"] for c in ci]
    labels = [VLABEL.get(v, v) for v in vs]
    succ = [c["success"] * 100 for c in ci]
    lo = [(c["success"] - c["success_lo"]) * 100 for c in ci]
    hi = [(c["success_hi"] - c["success"]) * 100 for c in ci]
    x = np.arange(len(vs))
    colors = []
    for v in vs:
        if v == "oracle": colors.append("#16A085")
        elif v == "clean": colors.append("#2980B9")
        elif "clip" in v: colors.append("#E67E22")
        else: colors.append("#95A5A6")
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.bar(x, succ, yerr=[lo, hi], capsize=3, color=colors,
           error_kw=dict(ecolor="#2C3E50", lw=1.0))
    # reference lines
    oracle = next((c for c in ci if c["variant"] == "oracle"), None)
    clean = next((c for c in ci if c["variant"] == "clean"), None)
    if oracle: ax.axhline(oracle["success"] * 100, ls="--", c="#16A085", lw=1, label="Oracle (GT) ceiling")
    if clean: ax.axhline(clean["success"] * 100, ls=":", c="#2980B9", lw=1, label="clean (perception)")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=8)
    ax.set_ylabel("Planning success rate (%)")
    ax.set_title("Planning success with 95% CI (N=20 start/goal × K=5 seeds, scene-cluster bootstrap)")
    ax.legend(fontsize=9, loc="upper right"); ax.set_ylim(0, 108); fig.tight_layout()
    fig.savefig(os.path.join(FIG, "planning_success_ci.png"), dpi=150,
                bbox_inches="tight", pad_inches=0.2); plt.close(fig)
    print("wrote planning_success_ci.png")


if __name__ == "__main__":
    rows = load()
    print(f"loaded {len(rows)} samples; variants={len(set(r['variant'] for r in rows))}; "
          f"scenes={len(set(r['scene'] for r in rows))}")
    ci = ci_table(rows)
    print("CI table:")
    for c in ci:
        print(f"  {c['variant']:42s} succ={c['success']*100:5.1f}% "
              f"[{c['success_lo']*100:5.1f}, {c['success_hi']*100:5.1f}]  n={c['n']}")
    sig = significance(rows)
    print("\nSignificance (overall):")
    for s in sig:
        if s["subset"] == "ALL":
            print(f"  {s['comparison']}: clean={s['mean_clean']*100:.1f}% clip={s['mean_clip']*100:.1f}% "
                  f"Δ={s['delta']*100:+.1f}pp  McNemar p={s['mcnemar_p']:.4f} "
                  f"(clip+:{s['mcnemar_clip_better']} clean+:{s['mcnemar_clean_better']})")
    fig_success_ci(ci)
    print("done.")
