"""
holdoutDoubleFilter/05_train_properties_classifier.py

Trains two PropertiesClassifier models using sequence-derived features
(AA composition ratios, charge, hydrophobicity, repeats, etc.) with
LassoCV (LogisticRegressionCV L1) for feature selection:
  - one on Train_metagenomic.csv  → PropertiesClassifier_metagenomic.pkl
  - one on Train_bindcraft.csv    → PropertiesClassifier_bindcraft.pkl

Each model is cross-evaluated on both test sets. Surviving Lasso features
(non-zero coefficients) are reported. Results are compared against the
embedding-based models from 02_train_toxfilter.py.

Usage:
    python 05_train_properties_classifier.py
"""

# ==================== CONFIGURATION ====================
SPLITS_DIR   = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_GSAF_0501"
OUTPUT_DIR   = "KE_classifier_toxfilter_GSAF"
MODELS_DIR   = "/stor/home/dhc837/ToxicityFilter/models/holdoutDoubleFilter"
EMBED_OUTPUT = "outputs_toxfilter"
SEED         = 4152026
N_CV_FOLDS   = 10
N_LASSO_CS   = 50
# =======================================================

import math
import multiprocessing
import os
import pickle
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import TOXIC, NONTOXIC, TOX_CM_CMAP, META_CM_CMAP

import numpy as np
import pandas as pd
import polars as pl
import plotnine as pln
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from sklearn.linear_model import LogisticRegressionCV
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, fbeta_score,
    make_scorer, matthews_corrcoef, precision_score, recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
np.random.seed(SEED)
random.seed(SEED)

FEATURE_COLS = [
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

_STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

# Eisenberg normalized consensus hydrophobicity scale (Eisenberg 1984)
_EISENBERG = {
    'A':  0.25, 'R': -1.76, 'N': -0.64, 'D': -0.72, 'C':  0.04,
    'Q': -0.69, 'E': -0.62, 'G':  0.16, 'H': -0.40, 'I':  0.73,
    'L':  0.53, 'K': -1.10, 'M':  0.26, 'F':  0.61, 'P': -0.07,
    'S': -0.26, 'T': -0.18, 'W':  0.37, 'Y':  0.02, 'V':  0.54,
}


def _clean(seq):
    return "".join(aa for aa in seq.upper() if aa in _STANDARD_AA)


def _aliphatic_index(seq):
    """(A + 2.9*V + 3.9*(I+L)) / length × 100. Operates on a cleaned sequence."""
    n = len(seq)
    if n == 0:
        return 0.0
    c = Counter(seq)
    return (c['A'] + 2.9 * c['V'] + 3.9 * (c['I'] + c['L'])) / n * 100


def _hydrophobic_moment(seq, window=11, angle_deg=100.0):
    """Max hydrophobic moment (Eisenberg 1984) over a sliding alpha-helix window."""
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
    n = len(seq)
    if n == 0:
        return 0.0
    if n <= 9:
        return ProteinAnalysis(seq).gravy()
    return max(ProteinAnalysis(seq[i:i+9]).gravy() for i in range(n - 9 + 1))


def _longest_stretch(seq, char):
    max_len = cur = 0
    for c in seq:
        cur = cur + 1 if c == char else 0
        max_len = max(max_len, cur)
    return max_len


def _longest_dup_substr(seq):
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
            best_sub = seq[min(idx1, idx2): min(idx1, idx2) + max_len]
    if not best_sub:
        return 0, 0
    # count non-overlapping occurrences
    count = i = 0
    while True:
        i = seq.find(best_sub, i)
        if i == -1:
            break
        count += 1
        i += len(best_sub)
    return max_len, count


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


def compute_features(seq):
    cleaned = _clean(seq)
    n = len(cleaned)

    if n == 0:
        return {col: 0.0 for col in FEATURE_COLS}

    pa = ProteinAnalysis(cleaned)
    aa_pct = pa.amino_acids_percent  # Biopython returns percentages (0-100)
    aa_frac = {aa: p / 100.0 for aa, p in aa_pct.items()}

    gravy = pa.gravy()
    entropy = sum(-p * math.log2(p) for p in aa_frac.values() if p > 0)
    charge = pa.charge_at_pH(7.0)
    isoelectric = pa.isoelectric_point()
    mw = pa.molecular_weight()
    aromaticity = pa.aromaticity()
    instability = pa.instability_index()
    helix, turn, sheet = pa.secondary_structure_fraction()

    if n < 20:
        windows = [cleaned]
    else:
        windows = [cleaned[i:i+20] for i in range(n - 19)]
    charges = [ProteinAnalysis(w).charge_at_pH(7.0) for w in windows]
    gravies = [ProteinAnalysis(w).gravy() for w in windows]

    dup_len, dup_occ = _longest_dup_substr(seq)

    feats = {
        'seq_length':           n,
        'gravy_score':          gravy,
        'aa_sequence_entropy':  entropy,
        'num_cysteines':        cleaned.count("C"),
        'seq_charge':           charge,
        'isoelectric_point':    isoelectric,
        'molecular_weight':     mw,
        'aromaticity':          aromaticity,
        'instability_index':    instability,
        'helix_fraction':       helix,
        'turn_fraction':        turn,
        'sheet_fraction':       sheet,
        'aliphatic_index':      _aliphatic_index(cleaned),
        'hydrophobic_moment':   _hydrophobic_moment(cleaned),
        'max_charge_len_20':    max(charges),
        'min_charge_len_20':    min(charges),
        'max_gravy_len_20':     max(gravies),
        'min_gravy_len_20':     min(gravies),
        'max_gravy_window_9':   _max_gravy_window9(cleaned),
        'net_charge_per_res':   charge / n,
        'longest_stretch_of_K': _longest_stretch(seq, "K"),
        'longest_stretch_of_E': _longest_stretch(seq, "E"),
        'longest_stretch_of_A': _longest_stretch(seq, "A"),
        'longest_stretch_of_R': _longest_stretch(seq, "R"),
        'num_E_repeats_aa':     _num_e_repeats(seq),
        'longest_dup_substr_len':    dup_len,
        'longest_dup_occurrences':   dup_occ,
        'total_duplicated_residues': dup_len * dup_occ,
    }

    for aa in "ACDEFGHIKLMNPQRSTVWY":
        feats[f'ratio_{aa}'] = aa_frac.get(aa, 0.0)

    feats['ratio_KE']           = aa_frac.get('K', 0.0) + aa_frac.get('E', 0.0)
    feats['ratio_positive']     = aa_frac.get('K', 0.0) + aa_frac.get('R', 0.0)
    feats['ratio_negative']     = aa_frac.get('D', 0.0) + aa_frac.get('E', 0.0)
    feats['ratio_charged']      = sum(aa_frac.get(a, 0.0) for a in "KRDE")
    feats['ratio_aromatic']     = sum(aa_frac.get(a, 0.0) for a in "FWY")
    feats['ratio_aliphatic_aa'] = sum(aa_frac.get(a, 0.0) for a in "ILV")
    feats['ratio_polar']        = sum(aa_frac.get(a, 0.0) for a in "STNQ")
    feats['ratio_pro']          = aa_frac.get('P', 0.0)
    feats['ratio_gly']          = aa_frac.get('G', 0.0)
    feats['ratio_hydrophobic']  = sum(aa_frac.get(a, 0.0) for a in "AVILMFWP")

    return feats


def compute_and_load(path, split_tag):
    df = pd.read_csv(path)
    print(f"  Computing sequence metrics for {len(df):,} sequences ({split_tag})...")
    with multiprocessing.Pool(processes=8) as pool:
        feats = pd.DataFrame(pool.map(compute_features, df['sequence']))
    df = pd.concat([df[['ID', 'sequence', 'label']], feats], axis=1)
    df.to_csv(os.path.join(OUTPUT_DIR, f"metrics_{split_tag}.csv"), index=False)
    print(f"  Saved: metrics_{split_tag}.csv")
    return feats[FEATURE_COLS].to_numpy(dtype=float), df['label'].to_numpy()


def run_lassocv(X_scaled, y_train, split_name):
    cv = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)

    print(f"\n{'='*60}")
    print(f"LASSOCV [{split_name}] — {N_CV_FOLDS}-fold stratified CV, {N_LASSO_CS} Cs")
    print(f"{'='*60}")

    clf = LogisticRegressionCV(
        Cs=N_LASSO_CS,
        l1_ratios=[1.0],              # 1.0 = pure L1 (Lasso); omit penalty= as it's deprecated in sklearn 1.8
        solver='saga',
        class_weight='balanced',
        cv=cv,
        scoring=make_scorer(fbeta_score, beta=0.5, pos_label=1),
        max_iter=5000,
        random_state=SEED,
        n_jobs=1,
        refit=True,
        use_legacy_attributes=False,  # adopt new sklearn 1.10 attribute shapes now
    )
    clf.fit(X_scaled, y_train)

    coefs = clf.coef_[0]
    surviving = sorted(
        [(FEATURE_COLS[i], coefs[i]) for i in range(len(FEATURE_COLS)) if coefs[i] != 0.0],
        key=lambda x: abs(x[1]), reverse=True,
    )

    print(f"\n  Best C: {clf.C_:.5f}")
    print(f"  Surviving features ({len(surviving)}/{len(FEATURE_COLS)}):")
    for feat, coef in surviving:
        print(f"    {feat:35s}  coef={coef:+.4f}")

    extra_cv = cross_validate(
        clf, X_scaled, y_train,
        cv=cv,
        scoring={
            'precision': make_scorer(precision_score, zero_division=0),
            'recall':    make_scorer(recall_score),
            'f1':        make_scorer(f1_score),
            'f05':       make_scorer(fbeta_score, beta=0.5, pos_label=1),
            'accuracy':  make_scorer(accuracy_score),
            'mcc':       make_scorer(matthews_corrcoef),
        },
        n_jobs=1,
    )
    print(f"\n  CV Precision: {extra_cv['test_precision'].mean():.3f} ± {extra_cv['test_precision'].std():.3f}")
    print(f"  CV Recall:    {extra_cv['test_recall'].mean():.3f} ± {extra_cv['test_recall'].std():.3f}")
    print(f"  CV F1:        {extra_cv['test_f1'].mean():.3f} ± {extra_cv['test_f1'].std():.3f}")
    print(f"  CV F0.5:      {extra_cv['test_f05'].mean():.3f} ± {extra_cv['test_f05'].std():.3f}")
    print(f"  CV MCC:       {extra_cv['test_mcc'].mean():.3f} ± {extra_cv['test_mcc'].std():.3f}")

    return clf, surviving, extra_cv


def find_f05_threshold(clf, X_train, y_train, cv_strategy):
    thresholds = np.linspace(0.05, 0.95, 91)
    fold_best = []
    for tr_idx, val_idx in cv_strategy.split(X_train, y_train):
        clf_fold = clone(clf)
        clf_fold.fit(X_train[tr_idx], y_train[tr_idx])
        proba = clf_fold.predict_proba(X_train[val_idx])[:, 1]
        scores = [
            fbeta_score(y_train[val_idx], (proba >= t).astype(int),
                        beta=0.5, pos_label=1, zero_division=0)
            for t in thresholds
        ]
        fold_best.append(thresholds[np.argmax(scores)])
    return float(np.mean(fold_best))


def evaluate_on(clf, scaler, X_raw, y_true, tag, threshold=0.5):
    X_scaled = scaler.transform(X_raw)
    proba = clf.predict_proba(X_scaled)[:, 1]
    y_pred = (proba >= threshold).astype(int)
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    mcc  = matthews_corrcoef(y_true, y_pred)
    print(f"  [{tag}]  acc={acc:.2%}  prec={prec:.3f}  rec={rec:.3f}  f1={f1:.3f}  mcc={mcc:.3f}")
    return {'tag': tag, 'accuracy': acc, 'precision': prec,
            'recall': rec, 'f1': f1, 'mcc': mcc,
            'cm': confusion_matrix(y_true, y_pred)}


def save_cm_plot(cm, title, fname, cmap=TOX_CM_CMAP):
    row0, row1 = cm[0].sum(), cm[1].sum()
    cm_data = [
        {'Actual': 'nontoxic', 'Predicted': 'nontoxic', 'Count': int(cm[0,0]),
         'Percentage': 100*cm[0,0]/row0, 'Pct': f'({100*cm[0,0]/row0:.1f}%)'},
        {'Actual': 'nontoxic', 'Predicted': 'toxic',    'Count': int(cm[0,1]),
         'Percentage': 100*cm[0,1]/row0, 'Pct': f'({100*cm[0,1]/row0:.1f}%)'},
        {'Actual': 'toxic',    'Predicted': 'nontoxic', 'Count': int(cm[1,0]),
         'Percentage': 100*cm[1,0]/row1, 'Pct': f'({100*cm[1,0]/row1:.1f}%)'},
        {'Actual': 'toxic',    'Predicted': 'toxic',    'Count': int(cm[1,1]),
         'Percentage': 100*cm[1,1]/row1, 'Pct': f'({100*cm[1,1]/row1:.1f}%)'},
    ]
    for r in cm_data:
        r['text_color'] = 'white' if r['Percentage'] > 50 else 'black'
    cm_df = pl.DataFrame(cm_data).with_columns(
        pl.col('Count').cast(pl.Utf8).alias('count_label')
    )
    (
        pln.ggplot(cm_df, pln.aes(x='Predicted', y='Actual', fill='Percentage'))
        + pln.geom_tile(color='white', size=1)
        + pln.geom_text(pln.aes(label='count_label', color='text_color'), size=14)
        + pln.geom_text(pln.aes(label='Pct', color='text_color'), size=9, nudge_y=-0.2)
        + pln.scale_color_identity()
        + pln.scale_fill_cmap(cmap, limits=(0, 100))
        + pln.scale_x_discrete(limits=['toxic', 'nontoxic'])
        + pln.scale_y_discrete(limits=['nontoxic', 'toxic'])
        + pln.labs(title=title, x='Predicted', y='Actual', fill='%')
        + pln.theme_minimal()
        + pln.theme(figure_size=(5, 3.5))
    ).save(fname, dpi=300)


def train_and_save(split_name, train_path, test_nat_path, test_bc_path):
    cmap = META_CM_CMAP if split_name == "metagenomic" else TOX_CM_CMAP
    print(f"\n{'#'*60}\nTRAINING PROPERTIES CLASSIFIER: {split_name.upper()}\n{'#'*60}")

    X_train_raw, y_train       = compute_and_load(train_path,    f"train_{split_name}")
    X_test_nat_raw, y_test_nat = compute_and_load(test_nat_path, f"test_metagenomic_for_{split_name}")
    X_test_bc_raw,  y_test_bc  = compute_and_load(test_bc_path,  f"test_bindcraft_for_{split_name}")

    n_toxic    = (y_train == 1).sum()
    n_nontoxic = (y_train == 0).sum()
    print(f"\n  Train: {len(y_train):,} seqs  ({n_nontoxic:,} nontoxic / {n_toxic:,} toxic)")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)

    clf, surviving, extra_cv = run_lassocv(X_train_scaled, y_train, split_name)

    cv_strategy = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
    opt_threshold = find_f05_threshold(clf, X_train_scaled, y_train, cv_strategy)
    print(f"  Optimal F0.5 threshold (CV): {opt_threshold:.3f}")

    pd.DataFrame(surviving, columns=['feature', 'coefficient']).to_csv(
        os.path.join(OUTPUT_DIR, f"lasso_features_{split_name}.csv"), index=False
    )
    print(f"  Saved: lasso_features_{split_name}.csv")

    pd.DataFrame([{
        'Model':                'LassoCV',
        'Trained on':           split_name,
        'Best C':               clf.C_,
        'n_surviving_features': len(surviving),
        'CV F0.5 (mean)':       extra_cv['test_f05'].mean(),
        'CV F0.5 (std)':        extra_cv['test_f05'].std(),
        'CV Precision (mean)':  extra_cv['test_precision'].mean(),
        'CV Precision (std)':   extra_cv['test_precision'].std(),
        'CV Recall (mean)':     extra_cv['test_recall'].mean(),
        'CV Recall (std)':      extra_cv['test_recall'].std(),
        'CV F1 (mean)':         extra_cv['test_f1'].mean(),
        'CV F1 (std)':          extra_cv['test_f1'].std(),
        'CV MCC (mean)':        extra_cv['test_mcc'].mean(),
        'CV MCC (std)':         extra_cv['test_mcc'].std(),
        'Threshold':            opt_threshold,
    }]).to_csv(os.path.join(OUTPUT_DIR, f"cv_results_{split_name}.csv"), index=False)

    print(f"\n  Evaluating on test sets:")
    eval_rows = []
    for tag, X_raw, y_true in [
        (f"Test_metagenomic (trained_on={split_name})", X_test_nat_raw, y_test_nat),
        (f"Test_bindcraft (trained_on={split_name})",   X_test_bc_raw,  y_test_bc),
    ]:
        result = evaluate_on(clf, scaler, X_raw, y_true, tag, threshold=opt_threshold)
        eval_rows.append({k: v for k, v in result.items() if k != 'cm'} | {'trained_on': split_name})
        save_cm_plot(
            result['cm'], tag,
            os.path.join(OUTPUT_DIR, f"cm_{split_name}_on_{tag.split()[0].split('_')[1]}.png"),
            cmap=cmap,
        )

    pkl_path = os.path.join(MODELS_DIR, f"PropertiesClassifier_GSAF_{split_name}.pkl")
    with open(pkl_path, 'wb') as f:
        pickle.dump({
            'scaler':             scaler,
            'clf':                clf,
            'feature_cols':       FEATURE_COLS,
            'surviving_features': surviving,
            'trained_on':         split_name,
            'threshold':          opt_threshold,
        }, f)
    print(f"\n  Saved model: {pkl_path}")

    return eval_rows


# ── Main ──────────────────────────────────────────────────────────────────────

splits_dir = Path(SPLITS_DIR)
all_eval_rows = []

for split_name, train_f, test_nat_f, test_bc_f in [
    ("metagenomic", "Train_metagenomic.csv", "Test_metagenomic.csv", "Test_bindcraft.csv"),
    ("bindcraft",   "Train_bindcraft.csv",   "Test_metagenomic.csv", "Test_bindcraft.csv"),
]:
    all_eval_rows += train_and_save(
        split_name,
        splits_dir / train_f,
        splits_dir / test_nat_f,
        splits_dir / test_bc_f,
    )

props_df = pd.DataFrame(all_eval_rows)
props_df.to_csv(os.path.join(OUTPUT_DIR, "cross_eval_summary.csv"), index=False)
print(f"\nSaved cross_eval_summary.csv")

# ── Compare with embedding-based models ──────────────────────────────────────
embed_path = os.path.join(EMBED_OUTPUT, "cross_eval_summary.csv")
if os.path.exists(embed_path):
    embed_df = pd.read_csv(embed_path)
    embed_df['model_type'] = 'Embedding (PCA+best)'
    props_df['model_type'] = 'Properties (LassoCV)'

    comparison = pd.concat([embed_df, props_df], ignore_index=True)
    comparison.to_csv(os.path.join(OUTPUT_DIR, "comparison_with_embeddings.csv"), index=False)

    print(f"\n{'='*60}")
    print("COMPARISON: Properties (LassoCV) vs Embedding (PCA) models")
    print(f"{'='*60}")
    header = f"  {'Model':<25}  {'Trained':<13}  {'Test set':<13}  {'F1':>6}  {'MCC':>7}  {'Prec':>6}  {'Rec':>6}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for _, row in comparison.sort_values(['trained_on', 'model_type']).iterrows():
        test_set = row['tag'].split()[0].replace('Test_', '')
        print(f"  {row['model_type']:<25}  {row['trained_on']:<13}  {test_set:<13}  "
              f"{row['f1']:>6.3f}  {row['mcc']:>7.3f}  {row['precision']:>6.3f}  {row['recall']:>6.3f}")
else:
    print(f"\nNo embedding model results at {embed_path} — skipping comparison.")

print(f"\n{'='*60}\nALL OUTPUTS SAVED\n{'='*60}")
print(f"Output directory: {OUTPUT_DIR}")
print(f"Models directory: {MODELS_DIR}")
