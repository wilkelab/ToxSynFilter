"""
PropertyAnalysis/07_correlation_filter.py

1. Loads all physicochemical metrics (bc + meta combined).
2. Computes Pearson correlation matrix and saves a clustered heatmap.
3. Greedily removes redundant metrics (|r| > CORR_THRESHOLD), keeping whichever
   has stronger toxicity signal (higher max |Cohen's d| across both comparisons).
4. Also drops metrics below MIN_EFFECT in both comparisons (not informative).
5. Saves a second heatmap of the reduced set.
6. Overwrites the METRICS list in 06_figure_model_comparison.py and regenerates
   the figure.

Usage (from repo root):
    python PropertyAnalysis/07_correlation_filter.py
"""

# ==================== CONFIGURATION ====================
METRICS_BC   = "PropertyAnalysis/outputs_physicochemical_groundtruth/metrics_groundtruth_bindcraft.csv"
METRICS_META = "PropertyAnalysis/outputs_physicochemical_groundtruth/metrics_groundtruth_metagenomic.csv"
STATS_BC     = "PropertyAnalysis/outputs_physicochemical_groundtruth/stats_groundtruth_all_bc.csv"
STATS_META   = "PropertyAnalysis/outputs_physicochemical_groundtruth/stats_groundtruth_all_meta.csv"
OUTPUT_DIR   = "PropertyAnalysis/outputs_physicochemical_groundtruth"
FIGURE_SCRIPT= "PropertyAnalysis/06_figure_model_comparison.py"

CORR_THRESHOLD = 0.85   # remove a metric if |r| > this with an already-kept metric
MIN_EFFECT     = 0.20   # drop metric if |d| < this in BOTH comparisons
# =======================================================

import os, re, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

_repo_root = Path(__file__).resolve().parents[1]

# All candidate metrics (same order as 05/05b METRIC_COLS)
ALL_METRICS = [
    "seq_length", "gravy_score", "aa_sequence_entropy", "num_cysteines",
    "seq_charge", "isoelectric_point", "molecular_weight", "aromaticity",
    "instability_index", "helix_fraction", "turn_fraction", "sheet_fraction",
    "aliphatic_index", "hydrophobic_moment",
    "max_charge_len_20", "min_charge_len_20",
    "max_gravy_len_20", "min_gravy_len_20", "max_gravy_window_9",
    "net_charge_per_res",
    "ratio_A", "ratio_C", "ratio_D", "ratio_E", "ratio_F",
    "ratio_G", "ratio_H", "ratio_I", "ratio_K", "ratio_L",
    "ratio_M", "ratio_N", "ratio_P", "ratio_Q", "ratio_R",
    "ratio_S", "ratio_T", "ratio_V", "ratio_W", "ratio_Y",
    "ratio_KE", "ratio_positive", "ratio_negative", "ratio_charged",
    "ratio_aromatic", "ratio_aliphatic_aa", "ratio_polar",
    "ratio_pro", "ratio_gly", "ratio_hydrophobic",
    "longest_stretch_of_K", "longest_stretch_of_E",
    "longest_stretch_of_A", "longest_stretch_of_R",
    "num_E_repeats_aa",
    "longest_dup_substr_len", "longest_dup_occurrences", "total_duplicated_residues",
]

# Display names for the final figure (mirrors 06_figure_model_comparison.py)
DISPLAY = {
    "seq_length":            "Sequence length",
    "gravy_score":           "GRAVY score",
    "aa_sequence_entropy":   "AA sequence entropy",
    "num_cysteines":         "Num cysteines",
    "seq_charge":            "Net charge",
    "isoelectric_point":     "Isoelectric point",
    "molecular_weight":      "Molecular weight",
    "aromaticity":           "Aromaticity",
    "instability_index":     "Instability index",
    "helix_fraction":        "α-Helix fraction",
    "turn_fraction":         "Turn fraction",
    "sheet_fraction":        "β-Sheet fraction",
    "aliphatic_index":       "Aliphatic index",
    "hydrophobic_moment":    "Hydrophobic moment",
    "max_charge_len_20":     "Max charge (w=20)",
    "min_charge_len_20":     "Min charge (w=20)",
    "max_gravy_len_20":      "Max GRAVY (w=20)",
    "min_gravy_len_20":      "Min GRAVY (w=20)",
    "max_gravy_window_9":    "Max GRAVY (w=9)",
    "net_charge_per_res":    "Net charge/residue",
    # Individual AA ratios (all 20)
    "ratio_A":               "Ala (A) fraction",
    "ratio_C":               "Cys (C) fraction",
    "ratio_D":               "Asp (D) fraction",
    "ratio_E":               "Glu (E) fraction",
    "ratio_F":               "Phe (F) fraction",
    "ratio_G":               "Gly (G) fraction",
    "ratio_H":               "His (H) fraction",
    "ratio_I":               "Ile (I) fraction",
    "ratio_K":               "Lys (K) fraction",
    "ratio_L":               "Leu (L) fraction",
    "ratio_M":               "Met (M) fraction",
    "ratio_N":               "Asn (N) fraction",
    "ratio_P":               "Pro (P) fraction",
    "ratio_Q":               "Gln (Q) fraction",
    "ratio_R":               "Arg (R) fraction",
    "ratio_S":               "Ser (S) fraction",
    "ratio_T":               "Thr (T) fraction",
    "ratio_V":               "Val (V) fraction",
    "ratio_W":               "Trp (W) fraction",
    "ratio_Y":               "Tyr (Y) fraction",
    # Grouped ratios
    "ratio_KE":              "K+E fraction",
    "ratio_positive":        "Positive (K+R)",
    "ratio_negative":        "Negative (D+E)",
    "ratio_charged":         "Total charged",
    "ratio_aromatic":        "Aromatic (F+W+Y)",
    "ratio_aliphatic_aa":    "Aliphatic (I+L+V)",
    "ratio_polar":           "Polar (S+T+N+Q)",
    "ratio_pro":             "Pro fraction",
    "ratio_gly":             "Gly fraction",
    "ratio_hydrophobic":     "Hydrophobic residues",
    "longest_stretch_of_K":  "Max K run",
    "longest_stretch_of_E":  "Max E run",
    "longest_stretch_of_A":  "Max A run",
    "longest_stretch_of_R":  "Max R run",
    "num_E_repeats_aa":      "E repeat count",
    "longest_dup_substr_len":     "Longest dup substr",
    "longest_dup_occurrences":    "Dup occurrences",
    "total_duplicated_residues":  "Total dup residues",
}

# Categories for the final figure
CATEGORY = {
    # Charged composition
    "ratio_K": "Charged composition",   "ratio_R": "Charged composition",
    "ratio_E": "Charged composition",   "ratio_D": "Charged composition",
    "ratio_H": "Charged composition",
    "ratio_KE": "Charged composition",  "ratio_positive": "Charged composition",
    "ratio_negative": "Charged composition", "ratio_charged": "Charged composition",
    "net_charge_per_res": "Charged composition",
    "min_charge_len_20": "Charged composition",
    # Structural AAs & hydrophobicity
    "ratio_A": "Structural AAs",        "ratio_C": "Structural AAs",
    "ratio_F": "Structural AAs",        "ratio_G": "Structural AAs",
    "ratio_I": "Structural AAs",        "ratio_L": "Structural AAs",
    "ratio_M": "Structural AAs",        "ratio_N": "Structural AAs",
    "ratio_Q": "Structural AAs",        "ratio_S": "Structural AAs",
    "ratio_T": "Structural AAs",        "ratio_V": "Structural AAs",
    "ratio_W": "Structural AAs",        "ratio_Y": "Structural AAs",
    "ratio_pro": "Structural AAs",      "ratio_gly": "Structural AAs",
    "ratio_aliphatic_aa": "Structural AAs", "ratio_hydrophobic": "Structural AAs",
    "hydrophobic_moment": "Structural AAs", "ratio_aromatic": "Structural AAs",
    "ratio_polar": "Structural AAs",    "num_cysteines": "Structural AAs",
    # Bulk physicochemical
    "gravy_score": "Bulk properties",   "aliphatic_index": "Bulk properties",
    "seq_length": "Bulk properties",    "instability_index": "Bulk properties",
    "aa_sequence_entropy": "Bulk properties",
    "max_gravy_len_20": "Bulk properties", "max_gravy_window_9": "Bulk properties",
    "min_gravy_len_20": "Bulk properties",
    # Secondary structure propensity
    "helix_fraction": "Secondary structure",
    "turn_fraction":  "Secondary structure",
    "sheet_fraction": "Secondary structure",
    # Repeat / stretch patterns
    "longest_stretch_of_K": "Repeats", "longest_stretch_of_E": "Repeats",
    "longest_stretch_of_A": "Repeats", "longest_stretch_of_R": "Repeats",
    "num_E_repeats_aa": "Repeats",
    "longest_dup_substr_len": "Repeats", "total_duplicated_residues": "Repeats",
}
DEFAULT_CAT = "Bulk properties"   # fallback — should not be needed

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

print("Loading metrics ...")
bc   = pd.read_csv(str(_repo_root / METRICS_BC))[ALL_METRICS].dropna()
meta = pd.read_csv(str(_repo_root / METRICS_META))[ALL_METRICS].dropna()
combined = pd.concat([bc, meta], ignore_index=True)
print(f"  Combined: {len(combined):,} sequences  ({len(bc):,} bc + {len(meta):,} meta)")

stats_bc   = pd.read_csv(str(_repo_root / STATS_BC)).set_index("metric")
stats_meta = pd.read_csv(str(_repo_root / STATS_META)).set_index("metric")

def _abs_d(col):
    d_bc   = abs(stats_bc.loc[col,   "cohens_d"]) if col in stats_bc.index   else 0.
    d_meta = abs(stats_meta.loc[col, "cohens_d"]) if col in stats_meta.index else 0.
    return max(d_bc, d_meta), d_bc, d_meta

# ---------------------------------------------------------------------------
# Pearson correlation — full set
# ---------------------------------------------------------------------------

print("Computing Pearson correlations ...")
corr = combined[ALL_METRICS].corr(method="pearson")

def _clustered_order(corr_df):
    dist = (1 - corr_df.abs()).values.copy().astype(float)
    np.fill_diagonal(dist, 0)
    np.clip(dist, 0, None, out=dist)
    link = linkage(squareform(dist), method="average")
    return leaves_list(link)

order = _clustered_order(corr)
corr_ordered = corr.iloc[order, order]
labels_ordered = [DISPLAY.get(m, m) for m in corr_ordered.columns]


def _heatmap(corr_df, labels, fname, title):
    n = len(corr_df)
    fig, ax = plt.subplots(figsize=(max(10, n*0.35), max(8, n*0.32)))
    mask = np.zeros_like(corr_df.values, dtype=bool)
    np.fill_diagonal(mask, True)
    sns.heatmap(
        corr_df.values, ax=ax,
        mask=mask,
        cmap="RdBu_r", vmin=-1, vmax=1, center=0,
        xticklabels=labels, yticklabels=labels,
        linewidths=0.3, linecolor="#DDDDDD",
        cbar_kws={"label": "Pearson r", "shrink": 0.6},
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7.5)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=7.5)
    ax.set_title(title, fontsize=11, pad=10)
    plt.tight_layout()
    plt.savefig(fname, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


out_dir = str(_repo_root / OUTPUT_DIR)
_heatmap(corr_ordered, labels_ordered,
         os.path.join(out_dir, "correlation_heatmap_full.png"),
         f"Pearson correlation — all {len(ALL_METRICS)} physicochemical metrics\n"
         f"(combined bc + meta, n={len(combined):,}, hierarchical clustering order)")

# ---------------------------------------------------------------------------
# Greedy selection: remove redundant metrics
# ---------------------------------------------------------------------------

# Sort candidates by importance (max |d| descending) so we keep the best one
# when two metrics are highly correlated
ranked = sorted(ALL_METRICS, key=lambda m: _abs_d(m)[0], reverse=True)

print(f"\nGreedy deduplication  (|r| > {CORR_THRESHOLD} → remove weaker metric) ...")
selected = []
removed  = {}   # metric → reason + correlated_with
for m in ranked:
    max_d, d_bc, d_meta = _abs_d(m)
    # Drop low-effect metrics first (not useful in either comparison)
    if max_d < MIN_EFFECT:
        removed[m] = f"low effect  (max|d|={max_d:.2f} < {MIN_EFFECT})"
        continue
    # Check correlation against already-selected metrics
    correlated_with = None
    for s in selected:
        if abs(corr.loc[m, s]) > CORR_THRESHOLD:
            correlated_with = s
            break
    if correlated_with:
        removed[m] = (f"|r|={abs(corr.loc[m, correlated_with]):.2f} "
                      f"with '{correlated_with}' (max|d|={_abs_d(correlated_with)[0]:.2f} > {max_d:.2f})")
    else:
        selected.append(m)

print(f"\n  Kept {len(selected)}/{len(ALL_METRICS)} metrics")
print(f"\n  Removed ({len(removed)}):")
for m, reason in removed.items():
    print(f"    {m:35s}  → {reason}")

print(f"\n  Selected:")
for m in selected:
    max_d, d_bc, d_meta = _abs_d(m)
    print(f"    {m:35s}  max|d|={max_d:.2f}  (bc={d_bc:.2f}, meta={d_meta:.2f})")

# ---------------------------------------------------------------------------
# Heatmap — reduced set
# ---------------------------------------------------------------------------

corr_red = combined[selected].corr(method="pearson")
order_red = _clustered_order(corr_red)
corr_red_ordered = corr_red.iloc[order_red, order_red]
labels_red = [DISPLAY.get(m, m) for m in corr_red_ordered.columns]

_heatmap(corr_red_ordered, labels_red,
         os.path.join(out_dir, "correlation_heatmap_reduced.png"),
         f"Pearson correlation — {len(selected)} non-redundant metrics "
         f"(|r|<{CORR_THRESHOLD}, max|d|≥{MIN_EFFECT})")

# ---------------------------------------------------------------------------
# Update 06_figure_model_comparison.py METRICS list
# ---------------------------------------------------------------------------

# Build new METRICS block, preserving category grouping
cat_order = ["Charged composition", "Structural AAs", "Bulk properties",
             "Secondary structure", "Repeats", "Other"]
grouped = {c: [] for c in cat_order}
for m in selected:
    cat = CATEGORY.get(m, DEFAULT_CAT)
    if cat not in grouped:
        grouped[cat] = []
    grouped[cat].append(m)

lines = ["METRICS = [\n"]
for cat in cat_order:
    if not grouped.get(cat):
        continue
    lines.append(f"    # ── {cat} {'─'*(50-len(cat))}\n")
    for m in grouped[cat]:
        lines.append(f'    ("{m}", "{DISPLAY.get(m, m)}", "{cat}"),\n')
lines.append("]\n")
new_metrics_block = "".join(lines)

fig_path = str(_repo_root / FIGURE_SCRIPT)
src = Path(fig_path).read_text()

# Replace the METRICS = [...] block
new_src = re.sub(
    r"METRICS\s*=\s*\[.*?\]\n",
    new_metrics_block,
    src,
    count=1,
    flags=re.DOTALL,
)
Path(fig_path).write_text(new_src)
print(f"\nUpdated {FIGURE_SCRIPT} with {len(selected)}-metric METRICS list.")

# ---------------------------------------------------------------------------
# Regenerate figure
# ---------------------------------------------------------------------------

import subprocess
result = subprocess.run(
    ["python3", fig_path],
    capture_output=True, text=True,
    cwd=str(_repo_root),
)
print(result.stdout.strip())
if result.returncode != 0:
    print("Figure script error:", result.stderr[-500:])
else:
    print("Figure regenerated.")
