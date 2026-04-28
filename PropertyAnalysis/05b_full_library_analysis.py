"""
PropertyAnalysis/05b_full_library_analysis.py

Same physicochemical comparison as 05_, but run on the FULL libraries
(train + test combined) for better statistical power:
  - bcmodel  predictions on ALL bindcraft  sequences (592 train + 145 test = 737)
  - natmodel predictions on ALL metagenomic sequences (1736 train + 437 test = 2173)

Note: model predictions on training data are not held-out, so this is purely
for characterising physicochemical properties of sequences the model calls
toxic vs nontoxic — not for evaluating model accuracy.

Outputs (in OUTPUT_DIR):
  metrics_all_bc.csv               — 737 bc sequences + metrics + predictions
  metrics_all_meta.csv             — 2173 meta sequences + metrics + predictions
  stats_bcmodel_all_bc.csv         — ranked metrics: toxic vs nontoxic (bc)
  stats_natmodel_all_meta.csv      — ranked metrics: toxic vs nontoxic (meta)
  top_metrics_all_bc.png
  top_metrics_all_meta.png

Point 06_figure_model_comparison.py at the two stats CSVs above.

Usage (from repo root):
    python PropertyAnalysis/05b_full_library_analysis.py
"""

# ==================== CONFIGURATION ====================
SPLITS_DIR  = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_30pct"
MODELS_DIR  = "/stor/home/dhc837/ToxicityFilter/models/holdoutDoubleFilter"
OUTPUT_DIR  = "PropertyAnalysis/outputs_physicochemical"
TOP_N       = 20
N_PCA       = 20
N_EMBED     = 960
# =======================================================

import math
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import plotnine as pln
import polars as pl
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

_repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_repo_root))
from colors import TOXIC, NONTOXIC, NATURAL, GENERATED

OUTPUT_DIR = str(_repo_root / OUTPUT_DIR)
os.makedirs(OUTPUT_DIR, exist_ok=True)

feature_cols = [f"column_{i}" for i in range(N_EMBED)]

# ---------------------------------------------------------------------------
# Load models
# ---------------------------------------------------------------------------

def _load(name):
    with open(os.path.join(MODELS_DIR, name), "rb") as f:
        return pickle.load(f)

print("Loading models ...")
tox_bc  = _load(f"toxfilter_bindcraft_pca20.pkl")
tox_nat = _load(f"toxfilter_metagenomic_pca20.pkl")

def _predict(bundle, X):
    return bundle["clf"].predict(bundle["pca"].transform(X))

# ---------------------------------------------------------------------------
# Load and concatenate train + test per library
# ---------------------------------------------------------------------------

def _load_library(source: str) -> pd.DataFrame:
    parts = []
    for split in ["Train", "Test"]:
        path = os.path.join(SPLITS_DIR, f"{split}_{source}.csv")
        parts.append(pl.read_csv(path).to_pandas())
    df = pd.concat(parts, ignore_index=True)
    print(f"  {source}: {len(df):,} sequences  "
          f"(labeled: {df['label'].notna().sum()})")
    return df

print("\nLoading libraries ...")
bc_df   = _load_library("bindcraft")
meta_df = _load_library("metagenomic")

# Run predictions
print("\nRunning predictions ...")
bc_df["pred_tox_bcmodel"]  = _predict(tox_bc,  bc_df[feature_cols].values)
meta_df["pred_tox_natmodel"] = _predict(tox_nat, meta_df[feature_cols].values)

bc_df["pred_label"]   = bc_df["pred_tox_bcmodel"].map({0: "nontoxic", 1: "toxic"})
meta_df["pred_label"] = meta_df["pred_tox_natmodel"].map({0: "nontoxic", 1: "toxic"})

# ---------------------------------------------------------------------------
# Physicochemical metric functions
# ---------------------------------------------------------------------------

_STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
_EISENBERG = {
    "A":  0.25, "R": -1.76, "N": -0.64, "D": -0.72, "C":  0.04,
    "Q": -0.69, "E": -0.62, "G":  0.16, "H": -0.40, "I":  0.73,
    "L":  0.53, "K": -1.10, "M":  0.26, "F":  0.61, "P": -0.07,
    "S": -0.26, "T": -0.18, "W":  0.37, "Y":  0.02, "V":  0.54,
}

def _clean(seq):
    return "".join(aa for aa in str(seq).upper() if aa in _STANDARD_AA)

def _pa(seq):
    return ProteinAnalysis(_clean(seq))

def _window(seq, fn, w, agg=max):
    seq = _clean(seq)
    if len(seq) <= w:
        return fn(seq)
    return agg(fn(seq[i:i+w]) for i in range(len(seq) - w + 1))

def _longest_stretch(seq, char):
    mx = cur = 0
    for c in seq:
        cur = cur + 1 if c == char else 0
        mx = max(mx, cur)
    return mx

def _longest_dup(seq):
    n = len(seq)
    suffixes = sorted((seq[i:], i) for i in range(n))
    max_len, best_sub = 0, ""
    for i in range(1, n):
        s1, idx1 = suffixes[i-1]; s2, idx2 = suffixes[i]
        j, lim = 0, min(len(s1), len(s2))
        while j < lim and s1[j] == s2[j]: j += 1
        lcp = min(j, abs(idx1 - idx2))
        if lcp > max_len:
            max_len = lcp
            best_sub = seq[min(idx1, idx2):min(idx1, idx2) + max_len]
    occ = 0
    if max_len:
        idx = 0
        while True:
            idx = seq.find(best_sub, idx)
            if idx == -1: break
            occ += 1; idx += 1
    return max_len, occ

def _hydrophobic_moment(seq, window=11, angle_deg=100.0):
    seq = _clean(seq); n = len(seq)
    if n == 0: return 0.0
    w = min(window, n); delta = math.radians(angle_deg); max_hm = 0.0
    for s in range(n - w + 1):
        win = seq[s:s+w]
        sin_s = sum(_EISENBERG.get(aa, 0.) * math.sin(j*delta) for j, aa in enumerate(win))
        cos_s = sum(_EISENBERG.get(aa, 0.) * math.cos(j*delta) for j, aa in enumerate(win))
        hm = math.sqrt(sin_s**2 + cos_s**2) / w
        if hm > max_hm: max_hm = hm
    return max_hm


def compute_metrics(df: pd.DataFrame, seq_col="sequence") -> pd.DataFrame:
    seqs = df[seq_col].astype(str)
    df = df.copy()
    print("  Lengths and BioPython metrics ...")
    df["seq_length"]        = seqs.apply(len)
    df["gravy_score"]       = seqs.apply(lambda s: _pa(s).gravy())
    df["aa_sequence_entropy"] = seqs.apply(lambda s: sum(
        -(p/100)*math.log2(p/100) for p in _pa(s).amino_acids_percent.values() if p > 0))
    df["num_cysteines"]     = seqs.apply(lambda s: s.upper().count("C"))
    df["seq_charge"]        = seqs.apply(lambda s: _pa(s).charge_at_pH(7.0))
    df["isoelectric_point"] = seqs.apply(lambda s: _pa(s).isoelectric_point())
    df["molecular_weight"]  = seqs.apply(lambda s: _pa(s).molecular_weight())
    df["aromaticity"]       = seqs.apply(lambda s: _pa(s).aromaticity())
    df["instability_index"] = seqs.apply(lambda s: _pa(s).instability_index())
    print("  Secondary structure ...")
    ss = seqs.apply(lambda s: _pa(s).secondary_structure_fraction())
    df["helix_fraction"] = ss.apply(lambda x: x[0])
    df["turn_fraction"]  = ss.apply(lambda x: x[1])
    df["sheet_fraction"] = ss.apply(lambda x: x[2])
    print("  Windows and hydrophobic moment ...")
    _gravy_fn  = lambda s: ProteinAnalysis(s).gravy() if s else 0.
    _charge_fn = lambda s: ProteinAnalysis(s).charge_at_pH(7.0) if s else 0.
    df["max_charge_len_20"]  = seqs.apply(lambda s: _window(s, _charge_fn, 20, max))
    df["min_charge_len_20"]  = seqs.apply(lambda s: _window(s, _charge_fn, 20, min))
    df["max_gravy_len_20"]   = seqs.apply(lambda s: _window(s, _gravy_fn,  20, max))
    df["min_gravy_len_20"]   = seqs.apply(lambda s: _window(s, _gravy_fn,  20, min))
    df["max_gravy_window_9"] = seqs.apply(lambda s: _window(s, _gravy_fn,  9,  max))
    df["hydrophobic_moment"] = seqs.apply(_hydrophobic_moment)
    print("  Composition ratios ...")
    def _r(s, letters): s=s.upper(); return sum(s.count(l) for l in letters)/len(s) if s else 0.
    c = _clean
    df["aliphatic_index"]   = seqs.apply(lambda s: (Counter(c(s))["A"] + 2.9*Counter(c(s))["V"] +
                                                     3.9*(Counter(c(s))["I"]+Counter(c(s))["L"])) / max(len(c(s)),1) * 100)
    df["net_charge_per_res"] = df["seq_charge"] / df["seq_length"]
    for aa in ["K","R","E","D"]:
        df[f"ratio_{aa}"] = seqs.apply(lambda s, a=aa: _r(s,[a]))
    df["ratio_KE"]           = seqs.apply(lambda s: _r(s,["K","E"]))
    df["ratio_positive"]     = seqs.apply(lambda s: _r(s,["K","R"]))
    df["ratio_negative"]     = seqs.apply(lambda s: _r(s,["D","E"]))
    df["ratio_charged"]      = seqs.apply(lambda s: _r(s,["K","R","D","E"]))
    df["ratio_aromatic"]     = seqs.apply(lambda s: _r(s,["F","W","Y"]))
    df["ratio_aliphatic_aa"] = seqs.apply(lambda s: _r(s,["I","L","V"]))
    df["ratio_polar"]        = seqs.apply(lambda s: _r(s,["S","T","N","Q"]))
    df["ratio_pro"]          = seqs.apply(lambda s: _r(s,["P"]))
    df["ratio_gly"]          = seqs.apply(lambda s: _r(s,["G"]))
    df["ratio_hydrophobic"]  = seqs.apply(lambda s: _r(s,["A","V","I","L","M","F","W","P"]))
    print("  Stretches and duplicates (slow) ...")
    for aa in ["K","E","A","R"]:
        df[f"longest_stretch_of_{aa}"] = seqs.apply(lambda s, a=aa: _longest_stretch(s, a))
    dup = seqs.apply(lambda s: pd.Series(_longest_dup(s),
                                         index=["longest_dup_substr_len","longest_dup_occurrences"]))
    df = pd.concat([df, dup], axis=1)
    df["total_duplicated_residues"] = df["longest_dup_substr_len"] * df["longest_dup_occurrences"]
    print("  Done.")
    return df


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

METRIC_COLS = [
    "seq_length","gravy_score","aa_sequence_entropy","num_cysteines",
    "seq_charge","isoelectric_point","molecular_weight","aromaticity",
    "instability_index","helix_fraction","turn_fraction","sheet_fraction",
    "aliphatic_index","hydrophobic_moment",
    "max_charge_len_20","min_charge_len_20",
    "max_gravy_len_20","min_gravy_len_20","max_gravy_window_9",
    "net_charge_per_res",
    "ratio_K","ratio_R","ratio_E","ratio_D","ratio_KE",
    "ratio_positive","ratio_negative","ratio_charged",
    "ratio_aromatic","ratio_aliphatic_aa","ratio_polar",
    "ratio_pro","ratio_gly","ratio_hydrophobic",
    "longest_stretch_of_K","longest_stretch_of_E",
    "longest_stretch_of_A","longest_stretch_of_R",
    "longest_dup_substr_len","longest_dup_occurrences","total_duplicated_residues",
]


def compare_groups(df, metric_cols, group_col, group_a, group_b):
    a = df[df[group_col] == group_a]; b = df[df[group_col] == group_b]
    rows = []
    for col in metric_cols:
        xa = a[col].dropna().values; xb = b[col].dropna().values
        if len(xa) < 5 or len(xb) < 5: continue
        _, p_val = stats.mannwhitneyu(xa, xb, alternative="two-sided")
        pooled_std = math.sqrt((xa.std()**2 + xb.std()**2) / 2) or 1e-9
        d = (xa.mean() - xb.mean()) / pooled_std
        y_true = np.concatenate([np.zeros(len(xa)), np.ones(len(xb))])
        auc = roc_auc_score(y_true, np.concatenate([xa, xb]))
        auc = max(auc, 1 - auc)
        rows.append({"metric": col,
                     f"mean_{group_a}": xa.mean(), f"mean_{group_b}": xb.mean(),
                     "cohens_d": d, "abs_cohens_d": abs(d),
                     "auc_single_feature": auc, "p_value": p_val,
                     "n_a": len(xa), "n_b": len(xb)})
    result = pd.DataFrame(rows)
    if result.empty: return result
    _, p_fdr, _, _ = multipletests(result["p_value"], method="fdr_bh")
    result["p_fdr"] = p_fdr
    result["significant"] = p_fdr < 0.05
    return result.sort_values("abs_cohens_d", ascending=False).reset_index(drop=True)


_GROUP_COLORS = {"toxic": TOXIC, "nontoxic": NONTOXIC}

def plot_top(df, stats_df, group_col, group_a, group_b, label_a, label_b, top_n, fname):
    sig = stats_df[stats_df["significant"]].head(top_n)
    if sig.empty:
        print(f"    No significant metrics — skipping plot"); return
    top = sig["metric"].tolist()
    sub = df[df[group_col].isin([group_a, group_b])][["ID", group_col] + top].copy()
    sub[group_col] = sub[group_col].map({group_a: label_a, group_b: label_b})
    colors = {label_a: _GROUP_COLORS.get(group_a,"#888"), label_b: _GROUP_COLORS.get(group_b,"#aaa")}
    long = sub.melt(id_vars=["ID", group_col], value_vars=top, var_name="metric", value_name="value")
    long["metric"] = pd.Categorical(long["metric"], categories=top)
    (
        pln.ggplot(long, pln.aes(x=group_col, y="value", fill=group_col))
        + pln.geom_violin(alpha=0.7, trim=True)
        + pln.geom_boxplot(width=0.08, outlier_shape="", fill="white", color="#333333")
        + pln.scale_fill_manual(values=colors)
        + pln.facet_wrap("~ metric", scales="free_y", ncol=4)
        + pln.labs(x="", y="", fill="", title=f"{label_a} vs {label_b}  (top {len(top)} FDR<0.05)")
        + pln.theme_minimal()
        + pln.theme(figure_size=(16, max(4, len(top)//4*3.5)),
                    axis_text_x=pln.element_text(size=8),
                    strip_text=pln.element_text(size=7.5),
                    legend_position="top")
    ).save(fname, dpi=200, verbose=False)
    print(f"    Saved: {fname}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

for label, df, pred_col, tag in [
    ("bindcraft",   bc_df,   "pred_label", "bcmodel_all_bc"),
    ("metagenomic", meta_df, "pred_label", "natmodel_all_meta"),
]:
    print(f"\n{'='*60}\n{label.upper()}  ({tag})\n{'='*60}")
    n_tox  = (df[pred_col] == "toxic").sum()
    n_ntox = (df[pred_col] == "nontoxic").sum()
    print(f"  Predicted toxic: {n_tox:,}  |  nontoxic: {n_ntox:,}")

    print(f"\nComputing metrics for {len(df):,} {label} sequences ...")
    df = compute_metrics(df)

    csv_out = os.path.join(OUTPUT_DIR, f"metrics_all_{label}.csv")
    df.to_csv(csv_out, index=False)
    print(f"Saved: {csv_out}")

    # Update the df back
    if label == "bindcraft":
        bc_df = df
    else:
        meta_df = df

    stats_df = compare_groups(df, METRIC_COLS, pred_col, "toxic", "nontoxic")
    n_sig = stats_df["significant"].sum()
    print(f"\n  {n_sig}/{len(stats_df)} metrics significant (FDR<0.05)")
    top5 = stats_df[stats_df["significant"]].head(5)
    for _, row in top5.iterrows():
        print(f"    {row['metric']:30s}  d={row['cohens_d']:+.2f}  "
              f"AUC={row['auc_single_feature']:.3f}  FDR={row['p_fdr']:.2e}")

    stats_csv = os.path.join(OUTPUT_DIR, f"stats_{tag}.csv")
    stats_df.to_csv(stats_csv, index=False)
    print(f"  Saved: {stats_csv}")

    plot_top(df, stats_df, pred_col, "toxic", "nontoxic",
             "Toxic", "Nontoxic",
             TOP_N, os.path.join(OUTPUT_DIR, f"top_metrics_{tag}.png"))

print(f"\nDone. Now update STATS_BC / STATS_META in 06_figure_model_comparison.py:")
print(f"  STATS_BC   = 'PropertyAnalysis/outputs_physicochemical/stats_bcmodel_all_bc.csv'")
print(f"  STATS_META = 'PropertyAnalysis/outputs_physicochemical/stats_natmodel_all_meta.csv'")
print(f"  OUTPUT_PNG = 'PropertyAnalysis/outputs_physicochemical/figure_model_comparison_full.png'")
print(f"  OUTPUT_PDF = 'PropertyAnalysis/outputs_physicochemical/figure_model_comparison_full.pdf'")
