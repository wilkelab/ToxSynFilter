import os
import sys
from pathlib import Path

_REPO = next((_p for _p in Path(__file__).resolve().parents
              if (_p / "data_paths.py").exists() and (_p / "colors.py").exists()), None)
if _REPO is None:
    raise RuntimeError(f"repo root not found above {Path(__file__).resolve()}")


sys.path.insert(0, str(_REPO))
from colors import TOXIC, NONTOXIC
from data_paths import splits_dir  # noqa: E402

import numpy as np
import polars as pl
import matplotlib.pyplot as plt

from figures.figure_style import apply_style, FS, WIDTHS, save_figure, std_size

apply_style()

# ==================== CONFIGURATION ====================
SPLITS_DIR = str(splits_dir(5132026))
# Output path is anchored to the repo root, so the panel lands in the same place
# whichever directory the script is launched from.
OUTPUT_DIR = str(_REPO / "ToxNatFilterPipeline/outputs")
# =======================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

_COLS = ['ID', 'sequence', 'label', 'source_class']

# Pool train and test so each pie covers the whole library, not a single split.
# Sentinels sit outside both splits: counted here, never used to fit a model.
df = pl.concat([
    pl.read_csv(f"{SPLITS_DIR}/Train_bindcraft.csv").select(_COLS),
    pl.read_csv(f"{SPLITS_DIR}/Test_bindcraft.csv").select(_COLS),
    pl.read_csv(f"{SPLITS_DIR}/Train_metagenomic.csv").select(_COLS),
    pl.read_csv(f"{SPLITS_DIR}/Test_metagenomic.csv").select(_COLS),
    pl.read_csv(f"{SPLITS_DIR}/sentinel.csv").select(_COLS),
])

groups = {
    'BindCraft':   df.filter(pl.col('source_class') == 'bindcraft'),
    'Metagenomic': df.filter(pl.col('source_class') == 'metagenomic'),
}

# Build the canvas at the final two-column width so save_figure scales nothing.
_W = WIDTHS["two_col"]
fig, axes = plt.subplots(1, 2, figsize=(_W, _W * 0.5))

PIE_FS = {"tick": 11, "annot": 11, "subtitle": 12}
if os.environ.get("FIG_STD_FONT_PT"):
    # FS already carries the override, so this follows it instead of the local sizes above.
    PIE_FS = dict.fromkeys(PIE_FS, FS["tick"])

# Per-library counts, reused by the stacked-bar version at the end of this script.
bars = []

for ax, (origin, subset) in zip(axes, groups.items()):
    n_toxic    = subset.filter(pl.col('label') == 1).height
    n_nontoxic = subset.filter(pl.col('label') == 0).height
    counts = [n_toxic, n_nontoxic]
    labels = [f'toxic\n(n={n_toxic})', f'nontoxic\n(n={n_nontoxic})']
    wedges, texts, autotexts = ax.pie(
        counts,
        labels=labels,
        autopct='%1.1f%%',
        colors=[TOXIC, NONTOXIC],
        startangle=90,
        wedgeprops=dict(edgecolor='white'),
        textprops=dict(fontsize=PIE_FS['tick']),
        pctdistance=0.8,
    )
    # Pull each large slice's percentage label inward, toward the pie center.
    # Small slices keep the pctdistance=0.8 position set in the pie() call above.
    total = sum(counts)
    for i, (wedge, autotext) in enumerate(zip(wedges, autotexts)):
        fraction = counts[i] / total
        if fraction < 0.15:  # small slice — leave near edge
            continue
        angle = (wedge.theta1 + wedge.theta2) / 2
        x = np.cos(np.deg2rad(angle))
        y = np.sin(np.deg2rad(angle))
        autotext.set_position((x * 0.4, y * 0.4))
        
    for t in autotexts:
        t.set_fontsize(PIE_FS['annot'])
    ax.set_title(f'{origin}\n(n={subset.height:,})', fontsize=PIE_FS['subtitle'])
    bars.append((origin, n_toxic, n_nontoxic, subset.height))

plt.tight_layout()
out_stem = os.path.join(OUTPUT_DIR, "toxicity_by_origin")
save_figure(fig, out_stem, width_class="two_col")
plt.close()
print(f"Saved: {out_stem}.png")

# Stacked-bar version of the same two libraries. Normalising each library to 100% puts both
# toxic fractions on one shared axis, which a pair of separate circles cannot do.
# Fixed strips reserve room for the two-line tick labels and the legend; whatever height is
# left becomes the plotting area, so the legend stays on the canvas at any figure size.
_LEGEND_IN = 0.45
_XLAB_IN = 0.62
_TOP_IN = 0.15
_YLAB_IN = 0.58  # strip the rotated y label and the 0-100 tick labels need, left of the axes
_std = std_size()
if _std is not None:
    _W_BAR, _HFIG = _std
else:
    _W_BAR = WIDTHS["intermediate"] * 0.72  # transposed: the short edge is the width
    _HFIG = 2.78 + _XLAB_IN + _LEGEND_IN + _TOP_IN
_PLOT_IN = _HFIG - _XLAB_IN - _LEGEND_IN - _TOP_IN
fig2, ax2 = plt.subplots(figsize=(_W_BAR, _HFIG))

xs = np.arange(len(bars))
pct_toxic = np.array([100.0 * t / (t + nt) for _, t, nt, _ in bars])
pct_nontoxic = 100.0 - pct_toxic

ax2.bar(xs, pct_toxic, width=0.6, color=TOXIC, edgecolor='white', linewidth=0.8,
        label='toxic')
ax2.bar(xs, pct_nontoxic, bottom=pct_toxic, width=0.6, color=NONTOXIC,
        edgecolor='white', linewidth=0.8, label='nontoxic')

for xi, (pt, pnt) in enumerate(zip(pct_toxic, pct_nontoxic)):
    # Only the value goes in the segment; the legend names which class it belongs to.
    ax2.text(xi, pt / 2, f'{pt:.1f}%', ha='center', va='center', fontsize=PIE_FS['annot'])
    ax2.text(xi, pt + pnt / 2, f'{pnt:.1f}%', ha='center', va='center',
             fontsize=PIE_FS['annot'])

ax2.set_xticks(xs)
ax2.set_xticklabels([f'{name}\n(n={n:,})' for name, _, _, n in bars],
                    fontsize=PIE_FS['subtitle'])
ax2.set_ylabel('Percent of library (%)', fontsize=PIE_FS['tick'])
ax2.set_yticks([0, 25, 50, 75, 100])
ax2.tick_params(axis='y', labelsize=PIE_FS['tick'])
# Bars sit flush on the axis: set_ylim alone is undone by the default 5% y margins.
ax2.set_ylim(0, 100)
ax2.margins(y=0)
for side in ('top', 'right'):
    ax2.spines[side].set_visible(False)

# Toxic is drawn first as the base of the stack, so reverse the handles to lead with nontoxic.
_h, _l = ax2.get_legend_handles_labels()
ax2.legend(_h[::-1], _l[::-1], loc='upper center', ncol=2,
           bbox_to_anchor=(0.5, -(_XLAB_IN + 0.05) / _PLOT_IN),
           frameon=False, fontsize=PIE_FS['tick'], handlelength=1.2)
# Fixed margins rather than tight_layout, which does not reserve room for a legend placed
# outside the axes and would let it run off the canvas.
fig2.subplots_adjust(left=max(0.21, _YLAB_IN / _W_BAR), right=0.97, top=1 - _TOP_IN / _HFIG,
                     bottom=(_XLAB_IN + _LEGEND_IN) / _HFIG)
bar_stem = os.path.join(OUTPUT_DIR, "toxicity_by_origin_stacked")
save_figure(fig2, bar_stem, target_w_in=_W_BAR)
plt.close()
print(f"Saved: {bar_stem}.png")
