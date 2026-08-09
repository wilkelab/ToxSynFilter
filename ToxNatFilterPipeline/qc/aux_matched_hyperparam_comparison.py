"""
ToxNatFilterPipeline/qc/aux_matched_hyperparam_comparison.py

Matched-hyperparameter ablation: trains BC- and Metagenomic-domain ToxFilters
with IDENTICAL fixed hyperparameters and PCA=20 (no GridSearchCV), then scores
both on the labeled GSAF test set, broken out by BC-source and Meta-source
test subsets. Produces overlaid AUROC and PR curves so a reviewer can attribute
performance differences to training data, not hyperparameter selection.

Outputs are the two curve pairs (PNG), scores_long.csv, metrics_summary.csv
and run_manifest.json. Confusion matrices are NOT plotted here — only their counts
survive, as the *_at_df0 columns of metrics_summary.csv. The manuscript confusion
matrices live in figures/scripts/render_confusion_matrices.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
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



import numpy as np
import pandas as pd
import polars as pl
import plotnine as pln
from sklearn.decomposition import PCA
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

# Allow `from colors import ...` when running from this directory or repo root.
_REPO_ROOT = _find_repo_root()
sys.path.insert(0, str(_REPO_ROOT))
from colors import GENERATED, NATURAL  # noqa: E402
from figures.figure_style import FS  # noqa: E402
from figures.plotnine_style import paper_theme, save_plotnine  # noqa: E402

# ── Default configuration (overridable via CLI) ──────────────────────────────
N_PCA         = 20
SVM_KERNEL    = "rbf"
SVM_C         = 1.0
SVM_GAMMA     = "scale"
SVM_CLASS_WT  = "balanced"
SEED_DEFAULT  = 5132026
N_EMBED_DIMS  = 960

from data_paths import CANONICAL_SPLITS  # noqa: E402
SPLITS_DIR_DEFAULT = CANONICAL_SPLITS   # was holdoutDoubleFilter_splits_revamped_OOF_0513 (did not exist)
OUT_DIR_DEFAULT    = _find_repo_root() / "ToxNatFilterPipeline" / "outputs_0513/outputs_matched_hyperparam_pca20"

_parser = argparse.ArgumentParser(description=__doc__)
_parser.add_argument("--seed",        type=int, default=SEED_DEFAULT)
_parser.add_argument("--splits-dir",  type=Path, default=SPLITS_DIR_DEFAULT)
_parser.add_argument("--output-dir",  type=Path, default=OUT_DIR_DEFAULT)
_args = _parser.parse_args()

SEED       = _args.seed
SPLITS_DIR = _args.splits_dir
OUT_DIR    = _args.output_dir

FEATURE_COLS = [f"column_{i}" for i in range(N_EMBED_DIMS)]

MODEL_COLORS = {
    "BC-trained":   GENERATED,
    "Meta-trained": NATURAL,
}
# Short prefixes for the in-panel metric annotation ("BC AUROC = ...").
MODEL_SHORT = {"BC-trained": "BC", "Meta-trained": "Meta"}



# ── Data helpers ──────────────────────────────────────────────────────────────
def load_train(csv_path: Path):
    df = pl.read_csv(csv_path)
    X = df.select(FEATURE_COLS).to_numpy()
    y = df["label"].to_numpy().astype(int)
    return X, y


def load_test_gsaf(csv_path: Path) -> pd.DataFrame:
    """Load Test_combined.csv, keep only labeled GSAF rows (label not null),
    keep BC and metagenomic sources only (UniRef has no toxicity labels)."""
    df = pl.read_csv(csv_path, null_values=["", "NA", "NaN"])
    df = df.filter(pl.col("label").is_not_null())
    df = df.filter(pl.col("source_class").is_in(["bindcraft", "metagenomic"]))
    return df.to_pandas()


# ── Modeling ─────────────────────────────────────────────────────────────────
def make_pipeline() -> Pipeline:
    return Pipeline([
        ("pca", PCA(n_components=N_PCA, random_state=SEED)),
        ("clf", SVC(
            kernel=SVM_KERNEL,
            C=SVM_C,
            gamma=SVM_GAMMA,
            class_weight=SVM_CLASS_WT,
            random_state=SEED,
            cache_size=2000,
            probability=False,
        )),
    ])


def fit_model(X_train: np.ndarray, y_train: np.ndarray) -> Pipeline:
    pipe = make_pipeline()
    pipe.fit(X_train, y_train)
    return pipe


def score(pipe: Pipeline, X: np.ndarray) -> np.ndarray:
    return pipe.decision_function(X)


# ── Curve dataframes ─────────────────────────────────────────────────────────
def roc_df(y: np.ndarray, s: np.ndarray, model_name: str) -> pd.DataFrame:
    fpr, tpr, _ = roc_curve(y, s, pos_label=1)
    return pd.DataFrame({"fpr": fpr, "tpr": tpr, "model": model_name})


def pr_df(y: np.ndarray, s: np.ndarray, model_name: str) -> pd.DataFrame:
    prec, rec, _ = precision_recall_curve(y, s, pos_label=1)
    return pd.DataFrame({"precision": prec, "recall": rec, "model": model_name})


# ── Plotting ─────────────────────────────────────────────────────────────────
# Panels are titleless and legendless. Each carries its metric as color-coded text
# inside the panel, which doubles as the color key — so the numbers cost no title line
# and no legend box. Typography and geometry follow the reference PR panel
# (01b_crosscheck_toxfilter.py): paper_theme, 2.56 x 2.24 in at 600-dpi PNG.
#
# The text is anchored to whichever corner the curve type vacates: PR curves fall away
# from the upper-right, ROC curves leave the region under the diagonal empty. A legend
# in either spot occluded the curves at this width, which is why there isn't one.
ANNOT_STEP = 0.085      # vertical gap between the two model lines, panel-relative
PR_ANNOT   = dict(x=0.97, ha="right", y0=0.97)    # upper-right
ROC_ANNOT  = dict(x=0.97, ha="right", y0=0.195)   # lower-right, just above the x axis


def metric_annotations(values: dict, metric_label: str, placement: dict) -> list:
    """Color-coded '<short> <metric> = <value>' lines, stacked downward from y0.

    One layer per model so each line carries its own model color; together they are the
    panel's color key.
    """
    layers = []
    for i, model_name in enumerate(m for m in MODEL_COLORS if m in values):
        layers.append(pln.annotate(
            "text",
            x=placement["x"],
            y=placement["y0"] - i * ANNOT_STEP,
            label=f"{MODEL_SHORT[model_name]} {metric_label} = {values[model_name]:.3f}",
            color=MODEL_COLORS[model_name],
            ha=placement["ha"], va="center", size=FS["annot"],
        ))
    return layers


def _curve_panel(df: pd.DataFrame, x_col: str, y_col: str, baseline: pd.DataFrame,
                 x_lab: str, y_lab: str, annotations: list):
    """Shared PR/ROC panel. The baseline is drawn unmapped, matching the curve styling."""
    return (
        pln.ggplot(df, pln.aes(x=x_col, y=y_col, color="model"))
        + pln.geom_line(baseline, pln.aes(x=x_col, y=y_col),
                        color="#CCCCCC", linetype="dashed", size=1.1, inherit_aes=False)
        + pln.geom_line(size=1.1)
        + pln.scale_color_manual(values=MODEL_COLORS)
        + pln.xlim(0, 1)   # y left free: precision never spans 0-1 on this data
        + annotations
        + pln.labs(x=x_lab, y=y_lab)
        + pln.theme_bw()
        + paper_theme()
        + pln.theme(legend_position="none")
    )


def save_curve(p, out_path: Path) -> None:
    """Write at the reference panel geometry (2.56 x 2.24 in), 600-dpi PNG."""
    save_plotnine(p, str(out_path.with_suffix("")), width_in=2.56, aspect=0.875)


def plot_roc(df: pd.DataFrame, aurocs: dict, out_path: Path, subset_name: str) -> None:
    rnd = pd.DataFrame({"fpr": [0.0, 1.0], "tpr": [0.0, 1.0]})
    p = _curve_panel(df, "fpr", "tpr", rnd,
                     "False positive rate", "True positive rate",
                     metric_annotations(aurocs, "AUROC", ROC_ANNOT))
    save_curve(p, out_path)


def plot_pr(df: pd.DataFrame, aps: dict, prevalence: float,
            out_path: Path, subset_name: str) -> None:
    base = pd.DataFrame({"recall": [0.0, 1.0], "precision": [prevalence, prevalence]})
    p = _curve_panel(df, "recall", "precision", base,
                     "Recall", "Precision",
                     metric_annotations(aps, "AP", PR_ANNOT))
    save_curve(p, out_path)


# ── Main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    np.random.seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now().isoformat(timespec="seconds")

    print(f"[load] Train_bindcraft.csv")
    X_bc, y_bc = load_train(SPLITS_DIR / "Train_bindcraft.csv")
    print(f"  shape={X_bc.shape}, pos={int(y_bc.sum())}, neg={int((1 - y_bc).sum())}")

    print(f"[load] Train_metagenomic.csv")
    X_mt, y_mt = load_train(SPLITS_DIR / "Train_metagenomic.csv")
    print(f"  shape={X_mt.shape}, pos={int(y_mt.sum())}, neg={int((1 - y_mt).sum())}")

    print(f"[fit] BC-trained SVM (PCA={N_PCA}, C={SVM_C}, gamma={SVM_GAMMA})")
    pipe_bc = fit_model(X_bc, y_bc)
    print(f"[fit] Meta-trained SVM (same hyperparams)")
    pipe_mt = fit_model(X_mt, y_mt)

    print(f"[load] Test_combined.csv (GSAF-labeled rows only)")
    test_df = load_test_gsaf(SPLITS_DIR / "Test_combined.csv")
    X_test_all = test_df[FEATURE_COLS].to_numpy()
    print(f"  rows kept: {len(test_df)}; sources: "
          f"{test_df['source_class'].value_counts().to_dict()}")

    # Score both models once on the full filtered test set
    scores_bc = score(pipe_bc, X_test_all)
    scores_mt = score(pipe_mt, X_test_all)

    # Long-format per-row scores
    scores_long = pd.concat([
        pd.DataFrame({
            "ID": test_df["ID"].values,
            "source_class": test_df["source_class"].values,
            "label": test_df["label"].astype(int).values,
            "model": "BC-trained",
            "score": scores_bc,
        }),
        pd.DataFrame({
            "ID": test_df["ID"].values,
            "source_class": test_df["source_class"].values,
            "label": test_df["label"].astype(int).values,
            "model": "Meta-trained",
            "score": scores_mt,
        }),
    ], ignore_index=True)
    scores_long.to_csv(OUT_DIR / "scores_long.csv", index=False)

    # Per-subset curves and metrics
    subset_specs = [
        ("bindcraft",   "test_bc",   "auroc_test_bindcraft.png",   "pr_test_bindcraft.png"),
        ("metagenomic", "test_meta", "auroc_test_metagenomic.png", "pr_test_metagenomic.png"),
    ]
    metrics_rows = []
    for source_value, subset_name, roc_png, pr_png in subset_specs:
        mask = (test_df["source_class"].values == source_value)
        y_sub = test_df.loc[mask, "label"].astype(int).values
        s_bc_sub = scores_bc[mask]
        s_mt_sub = scores_mt[mask]
        n = int(mask.sum())
        n_pos = int(y_sub.sum())
        n_neg = n - n_pos
        prevalence = n_pos / n if n > 0 else float("nan")

        aurocs, aps = {}, {}
        roc_frames, pr_frames = [], []
        for model_name, s_sub in [("BC-trained", s_bc_sub), ("Meta-trained", s_mt_sub)]:
            if n_pos == 0 or n_neg == 0:
                print(f"[skip] subset={subset_name} has no positives or no negatives")
                continue
            aurocs[model_name] = float(roc_auc_score(y_sub, s_sub))
            aps[model_name]    = float(average_precision_score(y_sub, s_sub, pos_label=1))
            roc_frames.append(roc_df(y_sub, s_sub, model_name))
            pr_frames.append(pr_df(y_sub, s_sub, model_name))

            # Confusion matrix at decision_function >= 0 (SVM hyperplane).
            # Not plotted — these counts exist only to populate metrics_summary.csv.
            y_pred = (s_sub >= 0).astype(int)
            cm = confusion_matrix(y_sub, y_pred, labels=[0, 1])
            tp = int(cm[1, 1]); fp = int(cm[0, 1]); fn = int(cm[1, 0]); tn = int(cm[0, 0])
            precision_at0 = tp / (tp + fp) if (tp + fp) else float("nan")
            recall_at0    = tp / (tp + fn) if (tp + fn) else float("nan")

            metrics_rows.append({
                "model": model_name,
                "test_subset": subset_name,
                "source_class": source_value,
                "n": n, "n_pos": n_pos, "n_neg": n_neg,
                "prevalence": prevalence,
                "auroc": aurocs[model_name],
                "ap":    aps[model_name],
                "tp_at_df0": tp, "fp_at_df0": fp, "fn_at_df0": fn, "tn_at_df0": tn,
                "precision_at_df0": precision_at0,
                "recall_at_df0":    recall_at0,
            })

        if roc_frames:
            plot_roc(pd.concat(roc_frames, ignore_index=True),
                     aurocs, OUT_DIR / roc_png, subset_name)
            plot_pr(pd.concat(pr_frames, ignore_index=True),
                    aps, prevalence, OUT_DIR / pr_png, subset_name)
            print(f"[plot] {subset_name}: "
                  + " | ".join(f"{m} AUROC={aurocs[m]:.3f} AP={aps[m]:.3f}"
                               for m in aurocs))

    pd.DataFrame(metrics_rows).to_csv(OUT_DIR / "metrics_summary.csv", index=False)

    manifest = {
        "started_at": started_at,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "splits_dir": str(SPLITS_DIR),
        "out_dir": str(OUT_DIR),
        "n_pca": N_PCA,
        "svm": {
            "kernel": SVM_KERNEL, "C": SVM_C, "gamma": SVM_GAMMA,
            "class_weight": SVM_CLASS_WT, "probability": False,
        },
        "seed": SEED,
        "score_method": "decision_function",
        "train_files": {
            "BC-trained":   str(SPLITS_DIR / "Train_bindcraft.csv"),
            "Meta-trained": str(SPLITS_DIR / "Train_metagenomic.csv"),
        },
        "test_file": str(SPLITS_DIR / "Test_combined.csv"),
    }
    with open(OUT_DIR / "run_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"[done] outputs in {OUT_DIR}")


if __name__ == "__main__":
    main()
