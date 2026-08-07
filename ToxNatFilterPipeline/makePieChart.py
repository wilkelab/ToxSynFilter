import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import TOXIC, NONTOXIC
from data_paths import splits_dir  # noqa: E402

import numpy as np
import polars as pl
import matplotlib.pyplot as plt

from figures.figure_style import apply_style, FS, save_figure

apply_style()

# ==================== CONFIGURATION ====================
SPLITS_DIR = str(splits_dir(5132026))
OUTPUT_DIR = "outputs"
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

fig, axes = plt.subplots(1, 2, figsize=(10, 5))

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
        textprops=dict(fontsize=FS['tick']),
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
        t.set_fontsize(FS['annot'])
    ax.set_title(f'{origin}\n(n={subset.height:,})', fontsize=FS['subtitle'])

fig.suptitle('Toxicity by Sequence Origin', fontsize=FS['title'])
plt.tight_layout()
out_stem = os.path.join(OUTPUT_DIR, "toxicity_by_origin")
save_figure(fig, out_stem, width_class="two_col")
plt.close()
print(f"Saved: {out_stem}.pdf / .png")
