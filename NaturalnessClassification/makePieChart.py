import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import TOXIC, NONTOXIC

import polars as pl
import matplotlib.pyplot as plt

# ==================== CONFIGURATION ====================
SPLITS_DIR = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_revamped_OOF_0513"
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
    ax.pie(
        counts,
        labels=labels,
        autopct='%1.1f%%',
        colors=[TOXIC, NONTOXIC],
        startangle=90,
        wedgeprops=dict(edgecolor='white'),
    )
    ax.set_title(f'{origin}\n(n={subset.height:,})', fontsize=13)

fig.suptitle('Toxicity by Sequence Origin', fontsize=15)
plt.tight_layout()
out_path = os.path.join(OUTPUT_DIR, "toxicity_by_origin.png")
plt.savefig(out_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {out_path}")
