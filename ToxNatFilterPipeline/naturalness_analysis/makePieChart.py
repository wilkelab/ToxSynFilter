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

from figures.figure_style import apply_style, FS, WIDTHS, save_figure

apply_style()

# ==================== CONFIGURATION ====================
SPLITS_DIR = str(splits_dir(5132026))
# Anchor outputs to the pipeline directory expected by the figure collector.
OUTPUT_DIR = str(_REPO / "ToxNatFilterPipeline/outputs")
# =======================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

_COLS = ['ID', 'sequence', 'label', 'source_class']

# Load train + test for each library, PLUS the withheld sentinels.
#
# Why sentinels are included here: this panel describes what the LIBRARIES contain, not
# what the models were fit on. The sentinels (4 functional_nontoxic_enzyme_inhibitory
# constructs and their 4 same-cluster mates, 6 nontoxic / 2 toxic) are real library
# members held out of train/test to keep their cluster intact -- see
# <splits>/sentinel.csv and sentinel_cluster_summary.csv. Dropping them understated
# BindCraft at 6,751; with them it is 6,759 and the toxic count is 2,032, which matches
# the DESeq2 label table (BUNDLE.md: "7,330 rows with 2,032 toxic"). Added 2026-10-18.
# Class proportions are unchanged (30.1% / 69.9% either way) -- only the n labels move.
#
# Do NOT copy this to a modelling script: sentinels stay withheld everywhere that fits
# or evaluates a model. The split CSVs exclude them by construction.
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

# Author at the FINAL width so save_figure's rescale is 1x. It was figsize=(10, 5)
# saved at two_col (7.008 in) -- a 0.701x shrink. matplotlib point sizes are absolute,
# so every FS value survived the shrink and rendered ~43% larger relative to the pies
# than intended (8 pt reading like 11.4 pt). Same defect as the SHAP heatmap.
_W = WIDTHS["two_col"]
fig, axes = plt.subplots(1, 2, figsize=(_W, _W * 0.5))

# Fig 2a deliberately runs larger than the 8/9 pt body standard. Two pies on a two_col
# canvas leave a lot of white space, and at FS the slice labels get lost against them.
# These are the single knob -- set PIE_FS = FS to put the panel back on the shared band.
# Kept at or below FONT_MAX (12) so the figure still sits inside the 6-12 pt range.
PIE_FS = {"tick": 11, "annot": 11, "subtitle": 12}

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
    # Set per-text pctdistance manually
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

plt.tight_layout()
out_stem = os.path.join(OUTPUT_DIR, "toxicity_by_origin")
save_figure(fig, out_stem, width_class="two_col")
plt.close()
print(f"Saved: {out_stem}.png")
