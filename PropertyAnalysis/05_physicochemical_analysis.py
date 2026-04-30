"""
PropertyAnalysis/05_physicochemical_analysis.py

Physicochemical characterization of ESMC model-predicted groups.

Loads test_combined_all_predictions.csv (output of
holdoutDoubleFilter/04_combined_inference.py), computes extended physicochemical
metrics, runs statistical comparisons between predicted groups, and trains a
physicochemical-only logistic regression baseline to quantify how much of the
model's signal is explained by classical sequence properties.

Comparisons run:
  tox_natmodel  — ToxFilter (natmodel): nontoxic-predicted vs toxic-predicted
  tox_bcmodel   — ToxFilter (bcmodel):  nontoxic-predicted vs toxic-predicted
  natfilter     — NatFilter: bindcraft-predicted vs metagenomic-predicted
  ground_truth  — actual label on labeled subset (497 nontoxic / 82 toxic)

Outputs (in OUTPUT_DIR):
  metrics_with_predictions.csv         — all sequences + all computed metrics
  stats_{comparison}.csv               — ranked metrics table per comparison
  top_metrics_{comparison}.png         — violin plots for top significant metrics
  lr_baseline_results.csv             — physicochemical LR vs ESMC AUC summary

Usage (run from repo root):
    python PropertyAnalysis/05_physicochemical_analysis.py
    python PropertyAnalysis/05_physicochemical_analysis.py \\
        --predictions-csv holdoutDoubleFilter/outputs_combined_inference_30pct_thresh0.25/test_combined_all_predictions.csv
"""

# ==================== CONFIGURATION ====================
PREDICTIONS_CSV = "holdoutDoubleFilter/outputs_combined_inference_30pct_thresh0.25/test_combined_all_predictions.csv"
OUTPUT_DIR      = "PropertyAnalysis/outputs_physicochemical_test"
TOP_N_METRICS   = 20   # top metrics to plot per comparison
RANDOM_SEED     = 42
# =======================================================

import argparse
import math
import os
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import plotnine as pln
import polars as pl
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

_repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_repo_root))
from colors import TOXIC, NONTOXIC, NATURAL, GENERATED

_parser = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
_parser.add_argument('--predictions-csv', default=PREDICTIONS_CSV)
_parser.add_argument('--output-dir',      default=OUTPUT_DIR)
_parser.add_argument('--top-n',           type=int, default=TOP_N_METRICS)
_args, _ = _parser.parse_known_args()

PREDICTIONS_CSV = str(_repo_root / _args.predictions_csv) if not os.path.isabs(_args.predictions_csv) else _args.predictions_csv
OUTPUT_DIR      = str(_repo_root / _args.output_dir)      if not os.path.isabs(_args.output_dir)      else _args.output_dir
TOP_N_METRICS   = _args.top_n

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Physicochemical constants
# ---------------------------------------------------------------------------

_STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

# Eisenberg normalized consensus hydrophobicity scale (Eisenberg 1984)
_EISENBERG = {
    'A':  0.25, 'R': -1.76, 'N': -0.64, 'D': -0.72, 'C':  0.04,
    'Q': -0.69, 'E': -0.62, 'G':  0.16, 'H': -0.40, 'I':  0.73,
    'L':  0.53, 'K': -1.10, 'M':  0.26, 'F':  0.61, 'P': -0.07,
    'S': -0.26, 'T': -0.18, 'W':  0.37, 'Y':  0.02, 'V':  0.54,
}


def _clean(seq: str) -> str:
    return "".join(aa for aa in seq.upper() if aa in _STANDARD_AA)


# ---------------------------------------------------------------------------
# Metric functions — base (from compute_sequence_metrics.py, reproduced here
# so the script is self-contained)
# ---------------------------------------------------------------------------

def _gravy(seq):
    cleaned = _clean(seq)
    if not cleaned:
        return 0.0
    return ProteinAnalysis(cleaned).gravy()

def _entropy(seq):
    cleaned = _clean(seq)
    if not cleaned:
        return 0.0
    freqs = ProteinAnalysis(cleaned).amino_acids_percent
    return sum(-(p/100) * math.log2(p/100) for p in freqs.values() if p > 0)

def _charge(seq):
    cleaned = _clean(seq)
    if not cleaned:
        return 0.0
    return ProteinAnalysis(cleaned).charge_at_pH(7.0)

def _window_metric(seq, fn, window):
    seq = _clean(seq)
    n = len(seq)
    if n == 0:
        return 0.0
    if n <= window:
        return fn(seq)
    return max(fn(seq[i:i+window]) for i in range(n - window + 1))

def _window_metric_min(seq, fn, window):
    seq = _clean(seq)
    n = len(seq)
    if n == 0:
        return 0.0
    if n <= window:
        return fn(seq)
    return min(fn(seq[i:i+window]) for i in range(n - window + 1))

def _longest_stretch(seq, char):
    mx = cur = 0
    for c in seq:
        cur = cur + 1 if c == char else 0
        mx = max(mx, cur)
    return mx

def _ratio(seq, letters):
    seq = seq.upper()
    return sum(seq.count(l) for l in letters) / len(seq) if seq else 0.0

def _longest_dup(seq):
    """Longest non-overlapping duplicated substring (suffix array LCP)."""
    n = len(seq)
    suffixes = sorted((seq[i:], i) for i in range(n))
    max_len, best_sub = 0, ""
    for i in range(1, n):
        s1, idx1 = suffixes[i - 1]
        s2, idx2 = suffixes[i]
        j, limit = 0, min(len(s1), len(s2))
        while j < limit and s1[j] == s2[j]:
            j += 1
        lcp = min(j, abs(idx1 - idx2))
        if lcp > max_len:
            max_len = lcp
            best_sub = seq[min(idx1, idx2):min(idx1, idx2) + max_len]
    occ = 0
    if max_len:
        idx = 0
        while True:
            idx = seq.find(best_sub, idx)
            if idx == -1:
                break
            occ += 1
            idx += 1
    return max_len, occ

# ---------------------------------------------------------------------------
# Metric functions — new
# ---------------------------------------------------------------------------

def _isoelectric_point(seq):
    cleaned = _clean(seq)
    if not cleaned:
        return 0.0
    return ProteinAnalysis(cleaned).isoelectric_point()

def _molecular_weight(seq):
    cleaned = _clean(seq)
    if not cleaned:
        return 0.0
    return ProteinAnalysis(cleaned).molecular_weight()

def _aromaticity(seq):
    cleaned = _clean(seq)
    if not cleaned:
        return 0.0
    return ProteinAnalysis(cleaned).aromaticity()

def _instability_index(seq):
    cleaned = _clean(seq)
    if not cleaned:
        return 0.0
    return ProteinAnalysis(cleaned).instability_index()

def _secondary_structure(seq):
    cleaned = _clean(seq)
    if not cleaned:
        return (0.0, 0.0, 0.0)
    return ProteinAnalysis(cleaned).secondary_structure_fraction()  # (helix, turn, sheet)

def _aliphatic_index(seq):
    """(A + 2.9*V + 3.9*(I+L)) / length (per-residue, ×100 by convention)."""
    seq = _clean(seq)
    n = len(seq)
    if n == 0:
        return 0.0
    c = Counter(seq)
    return (c['A'] + 2.9 * c['V'] + 3.9 * (c['I'] + c['L'])) / n * 100

def _hydrophobic_moment(seq, window=11, angle_deg=100.0):
    """Max hydrophobic moment (Eisenberg 1984) over sliding alpha-helix window."""
    seq = _clean(seq)
    n = len(seq)
    if n == 0:
        return 0.0
    window = min(window, n)
    delta = math.radians(angle_deg)
    max_hm = 0.0
    for start in range(n - window + 1):
        win = seq[start:start + window]
        sin_sum = sum(_EISENBERG.get(aa, 0.0) * math.sin(j * delta)
                      for j, aa in enumerate(win))
        cos_sum = sum(_EISENBERG.get(aa, 0.0) * math.cos(j * delta)
                      for j, aa in enumerate(win))
        hm = math.sqrt(sin_sum ** 2 + cos_sum ** 2) / window
        if hm > max_hm:
            max_hm = hm
    return max_hm

def _max_gravy_window9(seq):
    return _window_metric(seq, lambda s: ProteinAnalysis(s).gravy() if s else 0.0, 9)


def _num_e_repeats(seq):
    count = cur = 0
    for aa in seq:
        if aa == "E":
            cur += 1
            if cur >= 2:
                count += 1
        else:
            cur = 0
    return count


def _aa_ratios_dict(seq):
    """All 20 standard amino acid ratios as 0-1 fractions.

    Biopython's amino_acids_percent returns values on a 0-100 scale despite the
    name; divide by 100 to keep parity with the manual count/length ratios used
    elsewhere in this module.
    """
    cleaned = _clean(seq)
    if not cleaned:
        return {f'ratio_{aa}': 0.0 for aa in "ACDEFGHIKLMNPQRSTVWY"}
    aa_pct = ProteinAnalysis(cleaned).amino_acids_percent
    return {f'ratio_{aa}': aa_pct.get(aa, 0.0) / 100.0 for aa in "ACDEFGHIKLMNPQRSTVWY"}


# ---------------------------------------------------------------------------
# Compute all metrics for a dataframe
# ---------------------------------------------------------------------------

def compute_metrics(df: pd.DataFrame, seq_col: str = "sequence") -> pd.DataFrame:
    seqs = df[seq_col].astype(str)
    print(f"  Computing metrics for {len(df):,} sequences...")

    df = df.copy()

    df["seq_length"]           = seqs.apply(len)

    print("  Basic BioPython metrics...")
    df["gravy_score"]          = seqs.apply(_gravy)
    df["aa_sequence_entropy"]  = seqs.apply(_entropy)
    df["num_cysteines"]        = seqs.apply(lambda s: s.upper().count("C"))
    df["seq_charge"]           = seqs.apply(_charge)
    df["isoelectric_point"]    = seqs.apply(_isoelectric_point)
    df["molecular_weight"]     = seqs.apply(_molecular_weight)
    df["aromaticity"]          = seqs.apply(_aromaticity)
    df["instability_index"]    = seqs.apply(_instability_index)

    print("  Secondary structure fractions...")
    ss = seqs.apply(_secondary_structure)
    df["helix_fraction"] = ss.apply(lambda x: x[0])
    df["turn_fraction"]  = ss.apply(lambda x: x[1])
    df["sheet_fraction"] = ss.apply(lambda x: x[2])

    print("  Sliding-window metrics (charge, GRAVY)...")
    df["max_charge_len_20"]    = seqs.apply(lambda s: _window_metric(s, lambda x: _charge(x), 20))
    df["min_charge_len_20"]    = seqs.apply(lambda s: _window_metric_min(s, lambda x: _charge(x), 20))
    df["max_gravy_len_20"]     = seqs.apply(lambda s: _window_metric(s, lambda x: ProteinAnalysis(_clean(x)).gravy() if _clean(x) else 0.0, 20))
    df["min_gravy_len_20"]     = seqs.apply(lambda s: _window_metric_min(s, lambda x: ProteinAnalysis(_clean(x)).gravy() if _clean(x) else 0.0, 20))
    df["max_gravy_window_9"]   = seqs.apply(_max_gravy_window9)

    print("  Hydrophobic moment and aliphatic index...")
    df["hydrophobic_moment"]   = seqs.apply(_hydrophobic_moment)
    df["aliphatic_index"]      = seqs.apply(_aliphatic_index)

    print("  Amino acid composition ratios...")
    df["net_charge_per_res"]   = df["seq_charge"] / df["seq_length"]

    aa_ratios = pd.DataFrame(seqs.apply(_aa_ratios_dict).tolist(), index=df.index)
    df = pd.concat([df, aa_ratios], axis=1)

    df["ratio_KE"]             = seqs.apply(lambda s: _ratio(s, ["K", "E"]))
    df["ratio_positive"]       = seqs.apply(lambda s: _ratio(s, ["K", "R"]))
    df["ratio_negative"]       = seqs.apply(lambda s: _ratio(s, ["D", "E"]))
    df["ratio_charged"]        = seqs.apply(lambda s: _ratio(s, ["K", "R", "D", "E"]))
    df["ratio_aromatic"]       = seqs.apply(lambda s: _ratio(s, ["F", "W", "Y"]))
    df["ratio_aliphatic_aa"]   = seqs.apply(lambda s: _ratio(s, ["I", "L", "V"]))
    df["ratio_polar"]          = seqs.apply(lambda s: _ratio(s, ["S", "T", "N", "Q"]))
    df["ratio_pro"]            = seqs.apply(lambda s: _ratio(s, ["P"]))
    df["ratio_gly"]            = seqs.apply(lambda s: _ratio(s, ["G"]))
    df["ratio_hydrophobic"]    = seqs.apply(lambda s: _ratio(s, ["A", "V", "I", "L", "M", "F", "W", "P"]))

    print("  Repeat / stretch metrics...")
    df["longest_stretch_of_K"] = seqs.apply(lambda s: _longest_stretch(s, "K"))
    df["longest_stretch_of_E"] = seqs.apply(lambda s: _longest_stretch(s, "E"))
    df["longest_stretch_of_A"] = seqs.apply(lambda s: _longest_stretch(s, "A"))
    df["longest_stretch_of_R"] = seqs.apply(lambda s: _longest_stretch(s, "R"))
    df["num_E_repeats_aa"]     = seqs.apply(_num_e_repeats)

    print("  Longest duplicated substring (slow — ~1-3 min)...")
    dup = seqs.apply(lambda s: pd.Series(_longest_dup(s),
                                         index=["longest_dup_substr_len", "longest_dup_occurrences"]))
    df = pd.concat([df, dup], axis=1)
    df["total_duplicated_residues"] = df["longest_dup_substr_len"] * df["longest_dup_occurrences"]

    print("  Done.")
    return df


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def compare_groups(df: pd.DataFrame, metric_cols: list[str],
                   group_col: str, group_a: str, group_b: str) -> pd.DataFrame:
    """Mann-Whitney U + BH FDR + Cohen's d + AUC for each metric."""
    sub = df[[group_col] + metric_cols].dropna(subset=[group_col])
    a = sub[sub[group_col] == group_a]
    b = sub[sub[group_col] == group_b]

    rows = []
    for col in metric_cols:
        xa = a[col].dropna().values
        xb = b[col].dropna().values
        if len(xa) < 5 or len(xb) < 5:
            continue
        u_stat, p_val = stats.mannwhitneyu(xa, xb, alternative='two-sided')
        # Cohen's d
        pooled_std = math.sqrt((xa.std() ** 2 + xb.std() ** 2) / 2) or 1e-9
        cohens_d = (xa.mean() - xb.mean()) / pooled_std
        # AUC: how well does this metric alone separate the groups?
        y_true = np.concatenate([np.zeros(len(xa)), np.ones(len(xb))])
        scores = np.concatenate([xa, xb])
        auc = roc_auc_score(y_true, scores)
        auc = max(auc, 1 - auc)  # always report the better direction
        rows.append({
            'metric': col,
            f'mean_{group_a}': xa.mean(),
            f'mean_{group_b}': xb.mean(),
            'cohens_d': cohens_d,
            'abs_cohens_d': abs(cohens_d),
            'auc_single_feature': auc,
            'p_value': p_val,
            'n_a': len(xa),
            'n_b': len(xb),
        })

    result = pd.DataFrame(rows)
    if result.empty:
        return result
    _, p_fdr, _, _ = multipletests(result['p_value'], method='fdr_bh')
    result['p_fdr'] = p_fdr
    result['significant'] = p_fdr < 0.05
    result = result.sort_values('abs_cohens_d', ascending=False).reset_index(drop=True)
    result['rank'] = result.index + 1
    return result


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

_GROUP_COLORS = {
    'toxic':        TOXIC,
    'nontoxic':     NONTOXIC,
    'bindcraft':    GENERATED,
    'metagenomic':  NATURAL,
    '1':            TOXIC,
    '0':            NONTOXIC,
}


def plot_top_metrics(df: pd.DataFrame, stats_df: pd.DataFrame,
                     metric_cols: list[str], group_col: str,
                     group_a: str, group_b: str,
                     label_a: str, label_b: str,
                     top_n: int, fname: str) -> None:
    sig = stats_df[stats_df['significant']].head(top_n)
    if sig.empty:
        print(f"    No significant metrics for {group_col} ({group_a} vs {group_b})")
        return

    top_metrics = sig['metric'].tolist()
    sub = df[df[group_col].isin([group_a, group_b])][['ID', group_col] + top_metrics].copy()

    # Replace raw group values with display labels for the legend
    sub[group_col] = sub[group_col].map({group_a: label_a, group_b: label_b})
    fill_colors = {label_a: _GROUP_COLORS.get(group_a, '#888888'),
                   label_b: _GROUP_COLORS.get(group_b, '#4a90d9')}

    long = sub.melt(id_vars=['ID', group_col], value_vars=top_metrics,
                    var_name='metric', value_name='value')
    long['metric'] = pd.Categorical(long['metric'], categories=top_metrics)

    p = (
        pln.ggplot(long, pln.aes(x=group_col, y='value', fill=group_col))
        + pln.geom_violin(alpha=0.7, trim=True)
        + pln.geom_boxplot(width=0.08, outlier_shape='', fill='white', color='#333333')
        + pln.scale_fill_manual(values=fill_colors)
        + pln.facet_wrap('~ metric', scales='free_y', ncol=4)
        + pln.labs(x='', y='', fill='', title=f'{label_a} vs {label_b}  (top {len(top_metrics)} significant, FDR<0.05)')
        + pln.theme_minimal()
        + pln.theme(
            figure_size=(16, max(4, len(top_metrics) // 4 * 3.5)),
            axis_text_x=pln.element_text(size=8),
            strip_text=pln.element_text(size=7.5),
            legend_position='top',
        )
    )
    p.save(fname, dpi=200, verbose=False)
    print(f"    Saved: {fname}")


# ---------------------------------------------------------------------------
# Physicochemical-only logistic regression baseline
# ---------------------------------------------------------------------------

def lr_baseline(df: pd.DataFrame, metric_cols: list[str],
                label_col: str, label_name: str,
                pos_label=None) -> dict:
    sub = df[[label_col] + metric_cols].dropna()
    if pos_label is not None:
        sub = sub[sub[label_col].isin([pos_label, 0 if pos_label == 1 else 1])]
    y = (sub[label_col] == pos_label).astype(int).values if pos_label is not None else sub[label_col].values
    X = sub[metric_cols].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    aucs = []
    for train_idx, test_idx in cv.split(X_scaled, y):
        lr = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED, C=1.0)
        lr.fit(X_scaled[train_idx], y[train_idx])
        proba = lr.predict_proba(X_scaled[test_idx])[:, 1]
        if len(np.unique(y[test_idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[test_idx], proba))

    return {
        'label': label_name,
        'n_samples': len(sub),
        'n_pos': int(y.sum()),
        'lr_auc_mean': float(np.mean(aucs)),
        'lr_auc_std': float(np.std(aucs)),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

print(f"Loading {PREDICTIONS_CSV} ...")
raw = pl.read_csv(PREDICTIONS_CSV)
print(f"  {len(raw):,} sequences  |  columns: {raw.columns[:6]} ...")

df = raw.to_pandas()

# Ensure display labels exist
df['pred_tox_nat_label'] = df['pred_tox_natmodel'].map({0: 'nontoxic', 1: 'toxic'})
df['pred_tox_bc_label']  = df['pred_tox_bcmodel'].map({0: 'nontoxic', 1: 'toxic'})

# ── Compute metrics ────────────────────────────────────────────────────────
df = compute_metrics(df, seq_col='sequence')

metric_cols = [
    'seq_length', 'gravy_score', 'aa_sequence_entropy', 'num_cysteines',
    'seq_charge', 'isoelectric_point', 'molecular_weight', 'aromaticity',
    'instability_index', 'helix_fraction', 'turn_fraction', 'sheet_fraction',
    'aliphatic_index', 'hydrophobic_moment',
    'max_charge_len_20', 'min_charge_len_20',
    'max_gravy_len_20', 'min_gravy_len_20', 'max_gravy_window_9',
    'net_charge_per_res',
    'ratio_A', 'ratio_C', 'ratio_D', 'ratio_E', 'ratio_F',
    'ratio_G', 'ratio_H', 'ratio_I', 'ratio_K', 'ratio_L',
    'ratio_M', 'ratio_N', 'ratio_P', 'ratio_Q', 'ratio_R',
    'ratio_S', 'ratio_T', 'ratio_V', 'ratio_W', 'ratio_Y',
    'ratio_KE', 'ratio_positive', 'ratio_negative', 'ratio_charged',
    'ratio_aromatic', 'ratio_aliphatic_aa', 'ratio_polar',
    'ratio_pro', 'ratio_gly', 'ratio_hydrophobic',
    'longest_stretch_of_K', 'longest_stretch_of_E',
    'longest_stretch_of_A', 'longest_stretch_of_R',
    'num_E_repeats_aa',
    'longest_dup_substr_len', 'longest_dup_occurrences', 'total_duplicated_residues',
]

out_csv = os.path.join(OUTPUT_DIR, "metrics_with_predictions.csv")
df.to_csv(out_csv, index=False)
print(f"\nSaved: {out_csv}")

# ── Save per-library metrics CSVs ──────────────────────────────────────────
for src in ["metagenomic", "bindcraft", "uniref"]:
    sub = df[df['source_class'] == src]
    src_csv = os.path.join(OUTPUT_DIR, f"metrics_{src}.csv")
    sub.to_csv(src_csv, index=False)
    print(f"Saved: {src_csv}  ({len(sub):,} sequences)")

# ── Define comparisons ─────────────────────────────────────────────────────
# (tag, group_col, group_a, group_b, label_a, label_b, subset_df)
# ToxFilter comparisons run within each library separately
meta_df = df[df['source_class'] == 'metagenomic'].copy()
bc_df   = df[df['source_class'] == 'bindcraft'].copy()

comparisons = [
    # ToxFilter natmodel — within each library
    ("tox_natmodel_metagenomic", "pred_tox_nat_label", "toxic", "nontoxic",
     "Toxic (natmodel)", "Nontoxic (natmodel)", meta_df),
    ("tox_natmodel_bindcraft",   "pred_tox_nat_label", "toxic", "nontoxic",
     "Toxic (natmodel)", "Nontoxic (natmodel)", bc_df),
    # ToxFilter bcmodel — within each library
    ("tox_bcmodel_metagenomic",  "pred_tox_bc_label", "toxic", "nontoxic",
     "Toxic (bcmodel)",  "Nontoxic (bcmodel)",  meta_df),
    ("tox_bcmodel_bindcraft",    "pred_tox_bc_label", "toxic", "nontoxic",
     "Toxic (bcmodel)",  "Nontoxic (bcmodel)",  bc_df),
    # NatFilter: predicted class across bc+meta sequences
    ("natfilter", "pred_nat_str", "bindcraft", "metagenomic",
     "BindCraft-predicted", "Metagenomic-predicted",
     df[df['pred_nat_str'].isin(['bindcraft', 'metagenomic'])].copy()),
    # Sanity check: actual source class separability
    ("source_class_sanity", "source_class", "bindcraft", "metagenomic",
     "BindCraft (actual)", "Metagenomic (actual)",
     df[df['source_class'].isin(['bindcraft', 'metagenomic'])].copy()),
]

# Ground-truth toxicity: labeled rows, split by library
labeled_df = df[df['label'].notna()].copy()
labeled_df['label_str'] = labeled_df['label'].map({0: 'nontoxic', 1: 'toxic'})
labeled_meta = labeled_df[labeled_df['source_class'] == 'metagenomic'].copy()
labeled_bc   = labeled_df[labeled_df['source_class'] == 'bindcraft'].copy()

comparisons += [
    ("ground_truth_metagenomic", "label_str", "toxic", "nontoxic",
     "Toxic (ground truth)", "Nontoxic (ground truth)", labeled_meta),
    ("ground_truth_bindcraft",   "label_str", "toxic", "nontoxic",
     "Toxic (ground truth)", "Nontoxic (ground truth)", labeled_bc),
]

# ── Run comparisons ────────────────────────────────────────────────────────
print(f"\n{'='*60}\nSTATISTICAL COMPARISONS\n{'='*60}")
all_stats = {}
for tag, group_col, group_a, group_b, label_a, label_b, sub in comparisons:
    n_a = (sub[group_col] == group_a).sum()
    n_b = (sub[group_col] == group_b).sum()
    print(f"\n  [{tag}]  {label_a}: {n_a:,}  |  {label_b}: {n_b:,}")

    stats_df = compare_groups(sub, metric_cols, group_col, group_a, group_b)
    if stats_df.empty:
        print("    No results.")
        continue
    all_stats[tag] = stats_df

    n_sig = stats_df['significant'].sum()
    print(f"    {n_sig}/{len(stats_df)} metrics significant (FDR<0.05)")
    if n_sig:
        top5 = stats_df[stats_df['significant']].head(5)
        for _, row in top5.iterrows():
            print(f"    #{int(row['rank']):2d}  {row['metric']:30s}  "
                  f"|d|={row['abs_cohens_d']:.2f}  AUC={row['auc_single_feature']:.3f}  "
                  f"FDR={row['p_fdr']:.2e}")

    csv_out = os.path.join(OUTPUT_DIR, f"stats_{tag}.csv")
    stats_df.to_csv(csv_out, index=False)
    print(f"    Saved: {csv_out}")

    plot_out = os.path.join(OUTPUT_DIR, f"top_metrics_{tag}.png")
    plot_top_metrics(sub, stats_df, metric_cols, group_col,
                     group_a, group_b, label_a, label_b, TOP_N_METRICS, plot_out)

# ── Physicochemical-only LR baseline ──────────────────────────────────────
print(f"\n{'='*60}\nPHYSICOCHEMICAL-ONLY LOGISTIC REGRESSION BASELINE\n{'='*60}")
print("  Trains LR on physicochemical features, reports 5-fold CV AUC.\n"
      "  Compare to ESMC model AUC to quantify 'what the model adds'.")

lr_results = []

# Per-library: predict ESMC model's own labels (proxy for what model learned)
for src, src_df, model_col in [
    ('metagenomic', meta_df, 'pred_tox_natmodel'),
    ('bindcraft',   bc_df,   'pred_tox_bcmodel'),
]:
    lr_results.append(lr_baseline(
        src_df, metric_cols, model_col,
        f'Predict ESMC ToxFilter labels — {src}', pos_label=1))

# Per-library: predict actual ground-truth toxicity labels
for src, src_ldf in [('metagenomic', labeled_meta), ('bindcraft', labeled_bc)]:
    if len(src_ldf) < 10:
        continue
    src_ldf = src_ldf.copy()
    src_ldf['label_int'] = src_ldf['label'].astype(int)
    lr_results.append(lr_baseline(
        src_ldf, metric_cols, 'label_int',
        f'Predict ground-truth toxicity — {src}', pos_label=1))

# ESMC model AUC on labeled subsets (per library, for direct comparison)
for src, src_ldf, model_col in [
    ('metagenomic', labeled_meta, 'pred_tox_natmodel'),
    ('bindcraft',   labeled_bc,   'pred_tox_bcmodel'),
]:
    if len(src_ldf) < 10 or src_ldf['label'].nunique() < 2:
        continue
    esmc_auc = roc_auc_score(src_ldf['label'].astype(int).values,
                              src_ldf[model_col].values)
    lr_results.append({
        'label': f'ESMC model AUC (ground truth, {src}, test set)',
        'n_samples': len(src_ldf),
        'n_pos': int(src_ldf['label'].sum()),
        'lr_auc_mean': esmc_auc,
        'lr_auc_std': float('nan'),
    })

lr_df = pd.DataFrame(lr_results)
lr_csv = os.path.join(OUTPUT_DIR, "lr_baseline_results.csv")
lr_df.to_csv(lr_csv, index=False)
print(lr_df.to_string(index=False))
print(f"\n  Saved: {lr_csv}")

print(f"\nAll outputs saved to: {OUTPUT_DIR}")
