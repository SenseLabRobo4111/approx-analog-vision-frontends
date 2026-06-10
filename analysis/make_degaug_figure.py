#!/usr/bin/env python3
"""Reviewer B2: clean-trained vs degradation-aware-trained perception."""
import os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "analysis", "figures")

# values measured from the runs
data = [
    ("Depth δ1\n(read-noise σ0.03)", 0.4434, 0.8030, 0.8739),   # clean-tr, degaug-tr, clean-on-clean ref
    ("Seg IoU\n(offset 0.1)",        0.7722, 0.8310, 0.8530),
]
labels = [d[0] for d in data]
clean_tr = [d[1] for d in data]
degaug = [d[2] for d in data]
ref = [d[3] for d in data]
x = np.arange(len(data)); w = 0.36
fig, ax = plt.subplots(figsize=(7.5, 4.6))
b1 = ax.bar(x - w/2, clean_tr, w, label="clean-trained (zero-shot)", color="#95A5A6")
b2 = ax.bar(x + w/2, degaug, w, label="degradation-aware trained", color="#27AE60")
for xi, r in zip(x, ref):
    ax.hlines(r, xi - 0.45, xi + 0.45, ls="--", color="#2980B9", lw=1.3)
ax.text(x[0] + 0.47, ref[0], " clean-on-clean", va="center", fontsize=8, color="#2980B9")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.012,
                f"{b.get_height():.3f}", ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel("metric (higher = better)"); ax.set_ylim(0, 1.0)
ax.set_title("Degradation-aware training recovers most of the lost accuracy")
ax.legend(loc="lower right", fontsize=9); fig.tight_layout()
out = os.path.join(FIG, "degradation_aware_training.png")
fig.savefig(out, dpi=150, bbox_inches="tight", pad_inches=0.15)
print("wrote", out)
