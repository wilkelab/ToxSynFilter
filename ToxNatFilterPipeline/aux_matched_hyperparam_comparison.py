"""
ToxNatFilterPipeline/aux_matched_hyperparam_comparison.py

Matched-hyperparameter ablation: trains BC- and Metagenomic-domain ToxFilters
with IDENTICAL fixed hyperparameters and PCA=20 (no GridSearchCV), then scores
both on the labeled GSAF test set, broken out by BC-source and Meta-source
test subsets. Produces overlaid AUROC and PR curves so a reviewer can attribute
performance differences to training data, not hyperparameter selection.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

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
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))
from colors import GENERATED, NATURAL, TOX_CM_CMAP, META_CM_CMAP  # noqa: E402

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
OUT_DIR_DEFAULT    = Path(__file__).resolve().parent / "outputs_0513/outputs_matched_hyperparam_pca20"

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

CLASS_LABELS = ["nontoxic", "toxic"]
CM_CMAPS = {
    "BC-trained":   TOX_CM_CMAP,
    "Meta-trained": META_CM_CMAP,
}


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


# ── Confusion matrices (column-normalized %, style from 01b_crosscheck) ─────
def make_cm_plot(cm: np.ndarray, title: str, model_name: str):
    col_sums = cm.sum(axis=0, keepdims=True)
    cm_pct = np.divide(
        cm, col_sums,
        out=np.zeros_like(cm, dtype=float),
        where=col_sums != 0,
    ) * 100
    pcts = [float(cm_pct[0, 0]), float(cm_pct[0, 1]),
            float(cm_pct[1, 0]), float(cm_pct[1, 1])]
    cm_df = pl.DataFrame({
        "actual":     [CLASS_LABELS[i] for i in [0, 0, 1, 1]],
        "predicted":  [CLASS_LABELS[j] for j in [0, 1, 0, 1]],
        "count":      [int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])],
        "percentage": pcts,
        "text_color": ["white" if p > 50 else "black" for p in pcts],
    }).with_columns([
        pl.col("count").cast(pl.Utf8).alias("count_label"),
        pl.concat_str([
            pl.lit("("),
            pl.col("percentage").round(1).cast(pl.Utf8),
            pl.lit("%)"),
        ]).alias("pct_label"),
    ])

    return (
        pln.ggplot(cm_df, pln.aes(x="predicted", y="actual", fill="percentage"))
        + pln.geom_tile(color="white", size=1.5)
        + pln.geom_text(pln.aes(label="count_label", color="text_color"), size=20)
        + pln.geom_text(pln.aes(label="pct_label", color="text_color"), size=12, nudge_y=-0.15)
        + pln.scale_color_identity()
        + pln.scale_fill_cmap(CM_CMAPS[model_name], limits=(0, 100))
        + pln.scale_x_discrete(limits=["toxic", "nontoxic"])
        + pln.scale_y_discrete(limits=["nontoxic", "toxic"])
        + pln.labs(title=title, x="Predicted", y="Actual", fill="% of predicted")
        + pln.theme_minimal()
        + pln.theme(figure_size=(5, 3.5))
    )


# ── Plotting ─────────────────────────────────────────────────────────────────
def plot_roc(df: pd.DataFrame, aurocs: dict, out_path: Path, subset_name: str) -> None:
    rnd = pd.DataFrame({"fpr": [0.0, 1.0], "tpr": [0.0, 1.0], "model": ["Random", "Random"]})
    df_all = pd.concat([df, rnd], ignore_index=True)
    color_map = dict(MODEL_COLORS, Random="#CCCCCC")
    linetype_map = {**{k: "solid" for k in MODEL_COLORS}, "Random": "dashed"}
    title = (
        f"ROC — test subset: {subset_name}\n"
        + " | ".join(f"{m} AUROC={aurocs[m]:.3f}" for m in MODEL_COLORS if m in aurocs)
    )
    p = (
        pln.ggplot(df_all, pln.aes(x="fpr", y="tpr", color="model", linetype="model"))
        + pln.geom_line(size=1)
        + pln.scale_color_manual(values=color_map)
        + pln.scale_linetype_manual(values=linetype_map)
        + pln.xlim(0, 1) + pln.ylim(0, 1)
        + pln.labs(title=title, x="False positive rate", y="True positive rate",
                   color="", linetype="")
        + pln.theme_bw()
        + pln.theme(figure_size=(6, 4))
    )
    p.save(str(out_path), dpi=300, verbose=False)


def plot_pr(df: pd.DataFrame, aps: dict, prevalence: float,
            out_path: Path, subset_name: str) -> None:
    base = pd.DataFrame({
        "recall": [0.0, 1.0],
        "precision": [prevalence, prevalence],
        "model": ["Random", "Random"],
    })
    df_all = pd.concat([df, base], ignore_index=True)
    color_map = dict(MODEL_COLORS, Random="#CCCCCC")
    linetype_map = {**{k: "solid" for k in MODEL_COLORS}, "Random": "dashed"}
    title = (
        f"PR — test subset: {subset_name} (prevalence={prevalence:.3f})\n"
        + " | ".join(f"{m} AP={aps[m]:.3f}" for m in MODEL_COLORS if m in aps)
    )
    p = (
        pln.ggplot(df_all, pln.aes(x="recall", y="precision", color="model", linetype="model"))
        + pln.geom_line(size=1)
        + pln.scale_color_manual(values=color_map)
        + pln.scale_linetype_manual(values=linetype_map)
        + pln.xlim(0, 1) + pln.ylim(0, 1)
        + pln.labs(title=title, x="Recall", y="Precision",
                   color="", linetype="")
        + pln.theme_bw()
        + pln.theme(figure_size=(6, 4))
    )
    p.save(str(out_path), dpi=300, verbose=False)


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
    # Stores PNG paths in a 2x2 layout: rows = models, cols = test subsets
    cm_png_grid = {("BC-trained", "test_bc"): None, ("BC-trained", "test_meta"): None,
                   ("Meta-trained", "test_bc"): None, ("Meta-trained", "test_meta"): None}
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

            # Confusion matrix at decision_function >= 0 (SVM hyperplane)
            y_pred = (s_sub >= 0).astype(int)
            cm = confusion_matrix(y_sub, y_pred, labels=[0, 1])
            tp = int(cm[1, 1]); fp = int(cm[0, 1]); fn = int(cm[1, 0]); tn = int(cm[0, 0])
            precision_at0 = tp / (tp + fp) if (tp + fp) else float("nan")
            recall_at0    = tp / (tp + fn) if (tp + fn) else float("nan")
            cm_title = (f"{model_name} → {subset_name}\n"
                        f"P={precision_at0:.2f}  R={recall_at0:.2f}  "
                        f"(threshold: decision_function ≥ 0)")
            cm_png = OUT_DIR / f"confusion_matrix_{model_name.replace('-', '_')}_{subset_name}.png"
            make_cm_plot(cm, cm_title, model_name).save(cm_png, dpi=300, verbose=False)
            cm_png_grid[(model_name, subset_name)] = cm_png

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

    # Combined 2x2 CM panel (rows=models, cols=test subsets)
    cm_paths_grid = [
        [cm_png_grid[("BC-trained",   "test_bc")],   cm_png_grid[("BC-trained",   "test_meta")]],
        [cm_png_grid[("Meta-trained", "test_bc")],   cm_png_grid[("Meta-trained", "test_meta")]],
    ]
    if all(p is not None for row in cm_paths_grid for p in row):
        from PIL import Image
        cells = [[Image.open(p) for p in row] for row in cm_paths_grid]
        cell_w = max(img.width  for row in cells for img in row)
        cell_h = max(img.height for row in cells for img in row)
        canvas = Image.new("RGBA", (cell_w * 2, cell_h * 2), (255, 255, 255, 255))
        for i, row in enumerate(cells):
            for j, img in enumerate(row):
                canvas.paste(img, (j * cell_w, i * cell_h))
        panel_path = OUT_DIR / "confusion_matrix_2x2_panel.png"
        canvas.save(panel_path)
        print(f"[plot] combined CM panel: {panel_path}")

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
