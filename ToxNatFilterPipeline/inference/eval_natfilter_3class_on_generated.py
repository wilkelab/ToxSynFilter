"""
ToxNatFilterPipeline/inference/eval_natfilter_3class_on_generated.py

Apply the trained 3-class NatFilter (bindcraft / metagenomic / uniref) to held-out
GENERATED binder designs from three methods (BindCraft, RFdiffusion3, BoltzGen) and
summarize how naturally they classify, across all 5 seed models.

Prediction rule: plain 3-class ARGMAX (the bundle's 0.15 ratio override is NOT applied;
that override only ever flips bindcraft->metagenomic, i.e. it would inflate the
non-bindcraft fraction. Argmax is the stricter-on-bindcraft view).

Inputs
------
  models/<MODELS_SUBDIR>/seed_*/natfilter_pca20.pkl   (5 seeds)
  EMBEDDINGS_DIR/{bindcraft,rfdiffusion3,boltzgen}_joint_embeddings.csv

Outputs (OUTPUT_DIR)
--------------------
  confusion_matrix.png                  3 actual (rows) x 3 predicted (cols),
                                         fill = row % (recall) meaned over 5 seeds
                                         (each actual row sums to 100% across predicted),
                                         cells show mean count and mean% +/- std%.
  confusion_matrix_summary.csv          per (actual, predicted): mean/std count, mean/std recall%.
  confusion_matrix_counts_per_seed.csv  long: seed, actual, predicted, count.
  nonbindcraft_pct_by_class.csv         per actual class: mean % predicted non-bindcraft
                                         +/- stdev over the 5 seeds (+ per-seed values).

Usage
-----
    python eval_natfilter_3class_on_generated.py
    python eval_natfilter_3class_on_generated.py --models-root /path --embeddings-dir /path --output-dir out/
"""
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


_REPO = _find_repo_root()

import sys as _sys
_sys.path.insert(0, str(_REPO))
from data_paths import JOINT_UNTESTED  # noqa: E402

# ==================== CONFIGURATION ====================
MODELS_ROOT    = str(_REPO / "models/mfix0611")
NATFILTER_PKL  = "natfilter_pca20.pkl"
EMBEDDINGS_DIR = str(JOINT_UNTESTED)
OUTPUT_DIR     = "outputs/eval_natfilter_3class_on_generated"
N_EMBED_DIMS   = 960

# Which embedding files are the GENERATED test sources (explicit; skips first5 / raw csvs).
# filename -> display label for the actual (y-axis) class.
SOURCE_FILES = {
    "bindcraft_joint_embeddings.csv":    "BindCraft",
    "rfdiffusion3_joint_embeddings.csv": "RFdiffusion3",
    "boltzgen_joint_embeddings.csv":     "BoltzGen",
}
# Row (actual) order on the confusion matrix, per request: BindCraft, RFdiffusion, BoltzGen.
ACTUAL_ORDER = ["BindCraft", "RFdiffusion3", "BoltzGen"]

# Predicted (x-axis) classes = the 3 NatFilter classes. Map model class name -> display.
PRED_DISPLAY = {"bindcraft": "BindCraft", "metagenomic": "Metagenomic", "uniref": "UniRef50"}
PRED_ORDER   = ["BindCraft", "Metagenomic", "UniRef50"]
# =======================================================

import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd
import plotnine as pln

sys.path.insert(0, str(_find_repo_root()))
from colors import naturalness_cm_colors
from figures.plotnine_style import paper_theme, save_plotnine

parser = argparse.ArgumentParser(description="Run 3-class NatFilter on generated designs across 5 seeds")
parser.add_argument("--models-root",    default=MODELS_ROOT)
parser.add_argument("--natfilter-pkl",  default=NATFILTER_PKL)
parser.add_argument("--embeddings-dir", default=EMBEDDINGS_DIR)
parser.add_argument("--output-dir",     default=OUTPUT_DIR)
args = parser.parse_args()

MODELS_ROOT    = args.models_root
NATFILTER_PKL  = args.natfilter_pkl
EMBEDDINGS_DIR = args.embeddings_dir
OUTPUT_DIR     = args.output_dir

os.makedirs(OUTPUT_DIR, exist_ok=True)
feature_cols = [f"column_{i}" for i in range(N_EMBED_DIMS)]


# ── Load generated-design embeddings once ─────────────────────────────────────
def load_source(fname: str) -> np.ndarray:
    path = Path(EMBEDDINGS_DIR) / fname
    df = pd.read_csv(path, usecols=feature_cols)
    if df.isnull().any().any():
        before = len(df)
        df = df.dropna()
        print(f"    dropped {before - len(df):,} rows with NaN embeddings")
    return df[feature_cols].to_numpy(dtype=np.float32)

print("Loading generated-design embeddings ...")
X_by_actual = {}        # display label -> X matrix
for fname, actual in SOURCE_FILES.items():
    X = load_source(fname)
    X_by_actual[actual] = X
    print(f"  {actual:14s} <- {fname}  ({X.shape[0]:,} sequences)")

n_by_actual = {a: X_by_actual[a].shape[0] for a in ACTUAL_ORDER}


# ── Locate seed models ────────────────────────────────────────────────────────
seed_paths = sorted(Path(MODELS_ROOT).glob(f"seed_*/{NATFILTER_PKL}"))
if not seed_paths:
    sys.exit(f"No models found at {MODELS_ROOT}/seed_*/{NATFILTER_PKL}")
seeds = [p.parent.name.replace("seed_", "") for p in seed_paths]
print(f"\nFound {len(seed_paths)} seed models: {', '.join(seeds)}")


# ── Predict (plain argmax) with each seed ─────────────────────────────────────
# counts[seed][actual_idx, pred_idx] ; non_bc_pct[seed][actual] = % predicted != bindcraft
per_seed_counts = {}      # seed -> 3x3 int array (rows=ACTUAL_ORDER, cols=PRED_ORDER)
per_seed_nonbc  = {}      # seed -> {actual: pct}

for seed, pkl_path in zip(seeds, seed_paths):
    with open(pkl_path, "rb") as f:
        bundle = pickle.load(f)
    pca       = bundle["pca"]
    clf       = bundle["clf"]
    classes   = bundle["classes"]            # e.g. ['bindcraft','metagenomic','uniref'], index == class label
    # model label -> predicted display column
    label_to_pred_disp = {i: PRED_DISPLAY[classes[i]] for i in range(len(classes))}
    bc_label = classes.index("bindcraft")

    counts = np.zeros((len(ACTUAL_ORDER), len(PRED_ORDER)), dtype=int)
    nonbc  = {}
    for ai, actual in enumerate(ACTUAL_ORDER):
        X = X_by_actual[actual]
        y_pred = clf.predict(pca.transform(X))          # CPU-only sklearn predict
        n_nonbc = int((y_pred != bc_label).sum())
        nonbc[actual] = 100.0 * n_nonbc / len(y_pred)
        for lbl in np.unique(y_pred):
            pj = PRED_ORDER.index(label_to_pred_disp[int(lbl)])
            counts[ai, pj] = int((y_pred == lbl).sum())

    per_seed_counts[seed] = counts
    per_seed_nonbc[seed]  = nonbc
    print(f"  seed {seed}: non-bindcraft% per source -> "
          + ", ".join(f"{a}={nonbc[a]:.1f}%" for a in ACTUAL_ORDER))


# ── Aggregate across seeds ────────────────────────────────────────────────────
counts_stack = np.stack([per_seed_counts[s] for s in seeds], axis=0)   # (n_seeds, 3, 3)
mean_count   = counts_stack.mean(axis=0)
std_count    = counts_stack.std(axis=0, ddof=1)

# row % (recall) per seed, then mean/std across seeds:
# each actual-class row sums to 100% across the 3 predicted classes.
rowsum   = counts_stack.sum(axis=2, keepdims=True)                     # (n_seeds, 3, 1)
rowpct   = np.divide(counts_stack * 100.0, rowsum,
                     out=np.zeros_like(counts_stack, dtype=float),
                     where=rowsum > 0)                                  # (n_seeds, 3, 3)
mean_rowpct = rowpct.mean(axis=0)
std_rowpct  = rowpct.std(axis=0, ddof=1)


# ── CSV: per-seed counts (long) ───────────────────────────────────────────────
rows = []
for s in seeds:
    c = per_seed_counts[s]
    for ai, actual in enumerate(ACTUAL_ORDER):
        for pj, pred in enumerate(PRED_ORDER):
            rows.append({"seed": s, "actual": actual, "predicted": pred,
                         "count": int(c[ai, pj])})
pd.DataFrame(rows).to_csv(os.path.join(OUTPUT_DIR, "confusion_matrix_counts_per_seed.csv"), index=False)

# ── CSV: confusion-matrix summary ─────────────────────────────────────────────
summary = []
for ai, actual in enumerate(ACTUAL_ORDER):
    for pj, pred in enumerate(PRED_ORDER):
        summary.append({
            "actual": actual, "predicted": pred,
            "mean_count": round(float(mean_count[ai, pj]), 2),
            "std_count":  round(float(std_count[ai, pj]), 2),
            "mean_recall_pct": round(float(mean_rowpct[ai, pj]), 2),
            "std_recall_pct":  round(float(std_rowpct[ai, pj]), 2),
        })
pd.DataFrame(summary).to_csv(os.path.join(OUTPUT_DIR, "confusion_matrix_summary.csv"), index=False)

# ── CSV: % non-bindcraft per actual class (mean +/- std over seeds) ───────────
nonbc_rows = []
# per-source rows
for actual in ACTUAL_ORDER:
    vals = np.array([per_seed_nonbc[s][actual] for s in seeds], dtype=float)
    row = {"actual_class": actual, "n_sequences": n_by_actual[actual],
           "mean_pct_nonbindcraft": round(float(vals.mean()), 3),
           "std_pct_nonbindcraft":  round(float(vals.std(ddof=1)), 3)}
    for s, v in zip(seeds, vals):
        row[f"pct_seed_{s}"] = round(float(v), 3)
    nonbc_rows.append(row)
# pooled "all generated" row: combine all sources per seed, then mean/std over seeds
all_n = sum(n_by_actual[a] for a in ACTUAL_ORDER)
all_vals = []
for s in seeds:
    c = per_seed_counts[s]
    bc_total = c[:, PRED_ORDER.index("BindCraft")].sum()
    all_vals.append(100.0 * (all_n - bc_total) / all_n)
all_vals = np.array(all_vals, dtype=float)
all_row = {"actual_class": "All_generated", "n_sequences": all_n,
           "mean_pct_nonbindcraft": round(float(all_vals.mean()), 3),
           "std_pct_nonbindcraft":  round(float(all_vals.std(ddof=1)), 3)}
for s, v in zip(seeds, all_vals):
    all_row[f"pct_seed_{s}"] = round(float(v), 3)
nonbc_rows.append(all_row)
pd.DataFrame(nonbc_rows).to_csv(os.path.join(OUTPUT_DIR, "nonbindcraft_pct_by_class.csv"), index=False)


# ── Confusion-matrix figure (reference 02_train_natfilter_5class.py style) ────
cm_rows = []
for ai, actual in enumerate(ACTUAL_ORDER):
    for pj, pred in enumerate(PRED_ORDER):
        m = mean_rowpct[ai, pj]
        cm_rows.append({
            "actual": actual, "predicted": pred,
            "recall": float(m),
            "text_color":  "white" if m > 50 else "black",
            "count_label": f"{mean_count[ai, pj]:.0f}",
            "pct_label":   f"{m:.1f}% ± {std_rowpct[ai, pj]:.1f}",
        })
cm_df = pd.DataFrame(cm_rows)

_cm_plot = (
    pln.ggplot(cm_df, pln.aes(x="predicted", y="actual", fill="recall"))
    + pln.geom_tile(color="#888888", size=1.0)
    + pln.geom_text(pln.aes(label="count_label", color="text_color"), size=15, nudge_y=0.15)
    + pln.geom_text(pln.aes(label="pct_label",   color="text_color"), size=10,  nudge_y=-0.18)
    + pln.scale_color_identity()
    + pln.scale_fill_gradientn(colors=naturalness_cm_colors())
    + pln.scale_x_discrete(limits=PRED_ORDER)
    + pln.scale_y_discrete(limits=list(reversed(ACTUAL_ORDER)))
    + pln.labs(x="Predicted naturalness class", y="Actual (generation method)",
               fill="Recall\n(%)")
    + pln.coord_fixed(ratio=1)
    + pln.theme_minimal()
    + paper_theme()
    + pln.theme(
        axis_title=pln.element_text(size=15),
        axis_text=pln.element_text(size=13),
        axis_text_x=pln.element_text(angle=35, hjust=1, size=13),
        legend_title=pln.element_text(size=12),
        legend_text=pln.element_text(size=11),
        legend_background=pln.element_blank(),
    )
)
save_plotnine(_cm_plot, os.path.join(OUTPUT_DIR, "confusion_matrix"),
              width_in=5.625, aspect=0.95, bbox_inches="tight")

print(f"\nDone. Outputs written to: {OUTPUT_DIR}")
print("  - confusion_matrix.png")
print("  - confusion_matrix_summary.csv")
print("  - confusion_matrix_counts_per_seed.csv")
print("  - nonbindcraft_pct_by_class.csv")
