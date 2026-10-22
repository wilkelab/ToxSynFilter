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

plt.tight_layout()
out_stem = os.path.join(OUTPUT_DIR, "toxicity_by_origin")
save_figure(fig, out_stem, width_class="two_col")
plt.close()
print(f"Saved: {out_stem}.png")
