import os
import sys
from pathlib import Path

def _find_repo_root():
    """Repo root, located by marker files rather than a fixed number of parent hops.

    Both markers are tracked at the repo root and both ship in the release bundle. Using
    them means this script keeps resolving correctly if it is moved between directory
    levels -- the old `parents[1]` form silently retargeted every path it built, with no
    error, which is exactly the failure the repo's depth contract warns about.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data_paths.py").exists() and (parent / "colors.py").exists():
            return parent
    raise RuntimeError(f"repo root not found above {here}")



sys.path.insert(0, str(_find_repo_root()))
from colors import TOXIC, NONTOXIC
from data_paths import splits_dir  # noqa: E402

import numpy as np
import polars as pl
import matplotlib.pyplot as plt

from figures.figure_style import apply_style, FS, WIDTHS, save_figure

apply_style()

# ==================== CONFIGURATION ====================
SPLITS_DIR = str(splits_dir(5132026))
# Repo-anchored, not cwd-relative. As a bare "outputs" this wrote into whatever
# directory you launched from, so running it from the repo root silently produced a
# SECOND copy at <repo>/outputs/ that nothing reads and that drifts from the real one.
OUTPUT_DIR = str(_find_repo_root() / "ToxNatFilterPipeline/outputs")
# =======================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load train + test for each library
df = pl.concat([
    pl.read_csv(f"{SPLITS_DIR}/Train_bindcraft.csv").select(['ID', 'sequence', 'label', 'source_class']),
    pl.read_csv(f"{SPLITS_DIR}/Test_bindcraft.csv").select(['ID', 'sequence', 'label', 'source_class']),
    pl.read_csv(f"{SPLITS_DIR}/Train_metagenomic.csv").select(['ID', 'sequence', 'label', 'source_class']),
    pl.read_csv(f"{SPLITS_DIR}/Test_metagenomic.csv").select(['ID', 'sequence', 'label', 'source_class']),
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
