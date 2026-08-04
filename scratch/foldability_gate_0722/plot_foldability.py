#!/usr/bin/env python3
"""Exploratory: temperature figure with a pure-foldability AF2 gate vs the current
combined fold+interface Tier-1 gate. Scratchpad only — not a repo figure.
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, "/home/dhc837/ToxicityFilter_mfix")
from figures.figure_style import apply_style, FS, save_figure  # noqa: E402

apply_style()
HERE = Path(__file__).resolve().parent
df = pd.read_csv(HERE / "foldability_sweep.csv")

temps = [0.3, 0.5, 0.7, 1.0, 10.0, 100.0]
x = np.arange(len(temps))
series = [
    ("pct0.50", "pLDDT $\\geq$ 0.50", "#BFD3E6"),
    ("pct0.70", "pLDDT $\\geq$ 0.70", "#3DBFAE"),
    ("pct0.80", "pLDDT $\\geq$ 0.80", "#2C7FB8"),
    ("pct_tier1", "Tier-1 (fold+interface)", "#22506E"),
]

fig, ax = plt.subplots(figsize=(6.2, 3.4))
fig.subplots_adjust(left=0.115, right=0.985, top=0.965, bottom=0.185)
w = 0.2
for i, (col, lab, c) in enumerate(series):
    means, pts = [], []
    for t in temps:
        sub = df[df["temp"] == t][col]
        means.append(sub.mean() if len(sub) else np.nan)
        pts.append(sub.values if len(sub) else np.array([]))
    off = (i - 1.5) * w
    ax.bar(x + off, means, w, color=c, edgecolor="black", linewidth=0.5, label=lab, zorder=2)
    for xi, p in zip(x, pts):
        if len(p):
            ax.scatter(np.full(len(p), xi + off), p, s=7, facecolor="white",
                       edgecolor="black", linewidth=0.5, zorder=3)

ax.set_xticks(x)
ax.set_xticklabels([f"{t:g}" for t in temps], fontsize=FS["tick"])
ax.set_xlabel("MPNN sampling temperature", fontsize=FS["axis"])
ax.set_ylabel("% of generated variants surviving", fontsize=FS["axis"])
ax.tick_params(labelsize=FS["tick"])
ax.set_ylim(0, 100)
ax.legend(fontsize=FS["legend"], frameon=False, loc="upper left",
          bbox_to_anchor=(-0.012, 1.03), handlelength=1.4, handletextpad=0.6,
          labelspacing=0.35, title=None)
ax.grid(axis="y", linewidth=0.4, alpha=0.4, zorder=0)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

save_figure(fig, str(HERE / "foldability_vs_tier1"), width_class="intermediate")
print("saved ->", HERE / "foldability_vs_tier1.png")
