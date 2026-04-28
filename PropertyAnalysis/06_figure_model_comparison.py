"""
PropertyAnalysis/06_figure_model_comparison.py

Connected dot plot comparing what the two ESMC-based models learned.

Each row = one physicochemical metric.
Two dots per row: one for bcmodel-on-bindcraft, one for natmodel-on-metagenomic.
X-axis = Cohen's d (toxic vs nontoxic predicted sequences within that library).
Filled dot  = FDR < 0.05 (significant).
Open dot    = not significant.
Connector:  gray   → both effects same direction (convergent)
            red    → effects opposite direction (divergent / flip)

To update after new data: re-run the full pipeline and update the two paths below.
"""

# ==================== PATHS (update these when re-running) ====================
# ── test-set only (smaller n) ──────────────────────────────────────────────
# STATS_BC   = "PropertyAnalysis/outputs_physicochemical/stats_tox_bcmodel_bindcraft.csv"
# STATS_META = "PropertyAnalysis/outputs_physicochemical/stats_tox_natmodel_metagenomic.csv"
# OUTPUT_PNG = "PropertyAnalysis/outputs_physicochemical/figure_model_comparison.png"
# OUTPUT_PDF = "PropertyAnalysis/outputs_physicochemical/figure_model_comparison.pdf"

# ── full libraries: train + test (recommended) ─────────────────────────────
STATS_BC   = "PropertyAnalysis/outputs_physicochemical/stats_bcmodel_all_bc.csv"
STATS_META = "PropertyAnalysis/outputs_physicochemical/stats_natmodel_all_meta.csv"
OUTPUT_PNG = "PropertyAnalysis/outputs_physicochemical/figure_model_comparison_full.png"
OUTPUT_PDF = "PropertyAnalysis/outputs_physicochemical/figure_model_comparison_full.pdf"
FDR_THRESHOLD  = 0.05
TOP_N_PER_MODEL = 5     # always show top-N strongest metrics per model
MIN_D_SIG       = 0.35  # additionally show if |d| >= this AND FDR < threshold
# ==============================================================================

# ── Metrics to display ─────────────────────────────────────────────────────
# Edit display labels or add/remove rows as needed.
# Format: (column_name_in_stats_csv, display_label, category)
METRICS = [
    # ── Charged composition ───────────────────────────────
    ("ratio_K", "Lys (K) fraction", "Charged composition"),
    ("ratio_R", "Arg (R) fraction", "Charged composition"),
    ("ratio_KE", "K+E fraction", "Charged composition"),
    ("ratio_negative", "Negative (D+E)", "Charged composition"),
    ("net_charge_per_res", "Net charge/residue", "Charged composition"),
    ("ratio_D", "Asp (D) fraction", "Charged composition"),
    ("ratio_positive", "Positive (K+R)", "Charged composition"),
    ("min_charge_len_20", "Min charge (w=20)", "Charged composition"),
    # ── Structural AAs ────────────────────────────────────
    ("ratio_pro", "Pro fraction", "Structural AAs"),
    ("ratio_hydrophobic", "Hydrophobic residues", "Structural AAs"),
    ("hydrophobic_moment", "Hydrophobic moment", "Structural AAs"),
    ("ratio_aliphatic_aa", "Aliphatic (I+L+V)", "Structural AAs"),
    ("ratio_aromatic", "Aromatic (F+W+Y)", "Structural AAs"),
    ("ratio_gly", "Gly fraction", "Structural AAs"),
    ("ratio_polar", "Polar (S+T+N+Q)", "Structural AAs"),
    ("num_cysteines", "Num cysteines", "Structural AAs"),
    # ── Bulk properties ───────────────────────────────────
    ("instability_index", "Instability index", "Bulk properties"),
    ("aa_sequence_entropy", "AA sequence entropy", "Bulk properties"),
    ("max_gravy_len_20", "Max GRAVY (w=20)", "Bulk properties"),
    ("gravy_score", "GRAVY score", "Bulk properties"),
    ("seq_length", "Sequence length", "Bulk properties"),
    ("max_gravy_window_9", "Max GRAVY (w=9)", "Bulk properties"),
    ("min_gravy_len_20", "Min GRAVY (w=20)", "Bulk properties"),
    # ── Secondary structure ───────────────────────────────
    ("helix_fraction", "α-Helix fraction", "Secondary structure"),
    ("turn_fraction", "Turn fraction", "Secondary structure"),
    ("sheet_fraction", "β-Sheet fraction", "Secondary structure"),
    # ── Repeats ───────────────────────────────────────────
    ("longest_stretch_of_R", "Max R run", "Repeats"),
    ("longest_stretch_of_K", "Max K run", "Repeats"),
    ("longest_stretch_of_A", "Max A run", "Repeats"),
    ("longest_stretch_of_E", "Max E run", "Repeats"),
]

# ── Colour palette (matches project colors.py) ─────────────────────────────
COLOR_BC   = "#F8766D"   # GENERATED / BindCraft
COLOR_META = "#00BFC4"   # NATURAL / metagenomic
COLOR_DIV  = "#C0392B"   # connector when effects flip direction
COLOR_CON  = "#AAAAAA"   # connector when effects agree

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

_repo_root = Path(__file__).resolve().parents[1]

bc   = pd.read_csv(str(_repo_root / STATS_BC)).set_index("metric")
meta = pd.read_csv(str(_repo_root / STATS_META)).set_index("metric")

n_tox_bc   = int(bc["n_a"].iloc[0])
n_ntox_bc  = int(bc["n_b"].iloc[0])
n_tox_meta = int(meta["n_a"].iloc[0])
n_ntox_meta= int(meta["n_b"].iloc[0])


def _get(df, col, field, default=np.nan):
    return df.loc[col, field] if col in df.index else default


# ── Filter METRICS to display-worthy rows ─────────────────────────────────
all_cols = [col for col, _, _ in METRICS]

# Rule 1: top-N per model by abs(d), always included
bc_ranked   = sorted(all_cols, key=lambda c: abs(_get(bc,   c, "cohens_d", 0)), reverse=True)
meta_ranked = sorted(all_cols, key=lambda c: abs(_get(meta, c, "cohens_d", 0)), reverse=True)
must_include = set(bc_ranked[:TOP_N_PER_MODEL]) | set(meta_ranked[:TOP_N_PER_MODEL])

# Rule 2: |d| >= MIN_D_SIG AND FDR < threshold in at least one model
def _qualifies(col):
    d_bc  = abs(_get(bc,   col, "cohens_d",   0))
    d_meta= abs(_get(meta, col, "cohens_d",   0))
    f_bc  = _get(bc,   col, "p_fdr", 1.0)
    f_meta= _get(meta, col, "p_fdr", 1.0)
    return (d_bc  >= MIN_D_SIG and f_bc  < FDR_THRESHOLD) or \
           (d_meta >= MIN_D_SIG and f_meta < FDR_THRESHOLD)

# Rule 3: opposite-sign effect AND significant in at least one model (notable divergence)
def _divergent(col):
    d_bc  = _get(bc,   col, "cohens_d",   0)
    d_meta= _get(meta, col, "cohens_d",   0)
    f_bc  = _get(bc,   col, "p_fdr", 1.0)
    f_meta= _get(meta, col, "p_fdr", 1.0)
    return (d_bc * d_meta < 0) and (f_bc < FDR_THRESHOLD or f_meta < FDR_THRESHOLD)

keep = {col for col in all_cols
        if col in must_include or _qualifies(col) or _divergent(col)}

METRICS = [
    # ── Charged composition ───────────────────────────────
    ("ratio_K", "Lys (K) fraction", "Charged composition"),
    ("ratio_R", "Arg (R) fraction", "Charged composition"),
    ("ratio_KE", "K+E fraction", "Charged composition"),
    ("ratio_negative", "Negative (D+E)", "Charged composition"),
    ("net_charge_per_res", "Net charge/residue", "Charged composition"),
    ("ratio_D", "Asp (D) fraction", "Charged composition"),
    ("ratio_positive", "Positive (K+R)", "Charged composition"),
    ("min_charge_len_20", "Min charge (w=20)", "Charged composition"),
    # ── Structural AAs ────────────────────────────────────
    ("ratio_pro", "Pro fraction", "Structural AAs"),
    ("ratio_hydrophobic", "Hydrophobic residues", "Structural AAs"),
    ("hydrophobic_moment", "Hydrophobic moment", "Structural AAs"),
    ("ratio_aliphatic_aa", "Aliphatic (I+L+V)", "Structural AAs"),
    ("ratio_aromatic", "Aromatic (F+W+Y)", "Structural AAs"),
    ("ratio_gly", "Gly fraction", "Structural AAs"),
    ("ratio_polar", "Polar (S+T+N+Q)", "Structural AAs"),
    ("num_cysteines", "Num cysteines", "Structural AAs"),
    # ── Bulk properties ───────────────────────────────────
    ("instability_index", "Instability index", "Bulk properties"),
    ("aa_sequence_entropy", "AA sequence entropy", "Bulk properties"),
    ("max_gravy_len_20", "Max GRAVY (w=20)", "Bulk properties"),
    ("gravy_score", "GRAVY score", "Bulk properties"),
    ("seq_length", "Sequence length", "Bulk properties"),
    ("max_gravy_window_9", "Max GRAVY (w=9)", "Bulk properties"),
    ("min_gravy_len_20", "Min GRAVY (w=20)", "Bulk properties"),
    # ── Secondary structure ───────────────────────────────
    ("helix_fraction", "α-Helix fraction", "Secondary structure"),
    ("turn_fraction", "Turn fraction", "Secondary structure"),
    ("sheet_fraction", "β-Sheet fraction", "Secondary structure"),
    # ── Repeats ───────────────────────────────────────────
    ("longest_stretch_of_R", "Max R run", "Repeats"),
    ("longest_stretch_of_K", "Max K run", "Repeats"),
    ("longest_stretch_of_A", "Max A run", "Repeats"),
    ("longest_stretch_of_E", "Max E run", "Repeats"),
]
print(f"Displaying {len(METRICS)}/{len(all_cols)} metrics "
      f"(top-{TOP_N_PER_MODEL} per model + |d|≥{MIN_D_SIG}&FDR<{FDR_THRESHOLD} + divergent)")

# ── Build row data ─────────────────────────────────────────────────────────
categories = []
for col, label, cat in METRICS:
    if cat not in categories:
        categories.append(cat)

# Assign y positions: groups separated by a gap of 1 extra unit
y_pos   = {}
y_labels = {}
cat_spans = {}   # category → (y_start, y_end) for background shading

y = 0
for cat in reversed(categories):   # reversed so first category is at the top
    cat_start = y
    rows_in_cat = [(col, lbl) for col, lbl, c in METRICS if c == cat]
    # sort within category by max |d| descending so strongest effects are at top
    rows_in_cat.sort(
        key=lambda x: max(abs(_get(bc, x[0], "cohens_d", 0)),
                          abs(_get(meta, x[0], "cohens_d", 0))),
        reverse=True,
    )
    for col, lbl in rows_in_cat:
        y_pos[col]    = y
        y_labels[col] = lbl
        y += 1
    cat_spans[cat] = (cat_start - 0.5, y - 0.5)
    y += 0.8   # gap between categories

total_height = y


# ── Draw ───────────────────────────────────────────────────────────────────
n_rows = len(METRICS)
n_cats = len(categories)
fig_h  = max(6, n_rows * 0.42 + n_cats * 0.35 + 2.5)
fig, ax = plt.subplots(figsize=(8.5, fig_h))

# Category background bands (alternating)
for i, cat in enumerate(reversed(categories)):
    y0, y1 = cat_spans[cat]
    if i % 2 == 0:
        ax.axhspan(y0, y1, color="#F5F5F5", zorder=0)
    # Category label on the left margin
    y_mid = (y0 + y1) / 2
    ax.text(-2.55, y_mid, cat, ha="left", va="center",
            fontsize=7.5, color="#555555", fontstyle="italic", zorder=3)

# Vertical reference lines
ax.axvline(0, color="#333333", linewidth=0.8, zorder=1)
for x in [-2, -1, 1, 2]:
    ax.axvline(x, color="#DDDDDD", linewidth=0.5, linestyle="--", zorder=1)

# Plot each metric
for col, label, cat in METRICS:
    y = y_pos[col]
    d_bc   = _get(bc,   col, "cohens_d")
    d_meta = _get(meta, col, "cohens_d")
    s_bc   = bool(_get(bc,   col, "significant", False))
    s_meta = bool(_get(meta, col, "significant", False))

    # Connector
    if not (np.isnan(d_bc) or np.isnan(d_meta)):
        divergent = (d_bc * d_meta) < 0   # opposite signs
        conn_color = COLOR_DIV if divergent else COLOR_CON
        conn_lw    = 1.6 if divergent else 0.9
        conn_alpha = 0.85 if divergent else 0.6
        ax.plot([d_bc, d_meta], [y, y],
                color=conn_color, linewidth=conn_lw, alpha=conn_alpha, zorder=2)

    # Dots
    for d, sig, color in [(d_bc, s_bc, COLOR_BC), (d_meta, s_meta, COLOR_META)]:
        if np.isnan(d):
            continue
        marker_kw = dict(
            marker="o",
            markersize=7 if sig else 6,
            color=color if sig else "white",
            markeredgecolor=color,
            markeredgewidth=1.4,
            zorder=4,
            alpha=1.0 if sig else 0.55,
        )
        ax.plot(d, y, **marker_kw)

# Y-axis tick labels (metric display names)
ytick_cols = [col for col, _, _ in METRICS]
ax.set_yticks([y_pos[col] for col in ytick_cols])
ax.set_yticklabels([y_labels[col] for col in ytick_cols], fontsize=8.5)
ax.set_ylim(-0.8, total_height)

# X-axis
ax.set_xlim(-2.6, 2.1)
ax.set_xlabel("Cohen's  $d$  (toxic vs nontoxic predicted)", fontsize=10)
ax.xaxis.set_tick_params(labelsize=9)

# Directional annotations
ax.text(-2.55, -0.6, "← enriched in nontoxic", ha="left", va="bottom",
        fontsize=7.5, color="#666666", style="italic")
ax.text(2.05,  -0.6, "enriched in toxic →", ha="right", va="bottom",
        fontsize=7.5, color="#666666", style="italic")

# Legend
legend_elements = [
    mpatches.Patch(facecolor=COLOR_BC,   edgecolor=COLOR_BC,
                   label=f"BindCraft  (bcmodel,  toxic={n_tox_bc}, nontoxic={n_ntox_bc})"),
    mpatches.Patch(facecolor=COLOR_META, edgecolor=COLOR_META,
                   label=f"Metagenomic  (natmodel,  toxic={n_tox_meta}, nontoxic={n_ntox_meta})"),
    plt.Line2D([0], [0], color=COLOR_DIV, linewidth=2,
               label="Divergent  (opposite direction)"),
    plt.Line2D([0], [0], color=COLOR_CON, linewidth=1,
               label="Convergent  (same direction)"),
    plt.Line2D([0], [0], marker="o", color="gray", markersize=7,
               linestyle="None", label="FDR < 0.05  (filled)"),
    plt.Line2D([0], [0], marker="o", color="white", markersize=6,
               markeredgecolor="gray", markeredgewidth=1.4, linestyle="None",
               label="FDR ≥ 0.05  (open)"),
]
ax.legend(handles=legend_elements, loc="lower right", fontsize=7.5,
          framealpha=0.9, edgecolor="#CCCCCC")

ax.set_title("Physicochemical signatures of model-predicted toxicity\n"
             "BindCraft (bcmodel) vs Metagenomic (natmodel)",
             fontsize=11, pad=10)
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
out_png = str(_repo_root / OUTPUT_PNG)
out_pdf = str(_repo_root / OUTPUT_PDF)
plt.savefig(out_png, dpi=300, bbox_inches="tight")
plt.savefig(out_pdf, bbox_inches="tight")
plt.close()
print(f"Saved: {out_png}")
print(f"Saved: {out_pdf}")
