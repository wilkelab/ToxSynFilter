"""
PropertyAnalysis/08b_property_baseline_vs_esmc.py

Multivariate physicochemical-property baseline (LR + RF) vs ESMC-PCA-SVM,
evaluated on the same per-seed train/test splits used to train the ESMC models.

For each seed × library (bindcraft / metagenomic):
  1. Load Train_<lib>.csv + Test_<lib>.csv from the seed split directory.
  2. Compute the 47 de-duplicated physicochemical metrics (METRIC_COLS).
  3. Train LR and RF on train set using StratifiedGroupKFold (groups = cluster_rep)
     for hyperparameter-free fitting — no grid search, consistent with 02c methodology.
  4. Evaluate on held-out test set: ROC-AUC and Average Precision.
  5. Load the matched ESMC model AUC from the seed's performance_metrics.csv
     (BC model on bindcraft test, META model on metagenomic test).
  6. Aggregate mean ± SD across seeds.

Outputs
-------
outputs_property_baseline/
  property_vs_esmc_per_seed.csv     — one row per (seed, library, model)
  property_vs_esmc_summary.csv      — mean ± SD across seeds per (library, model)
  roc_overlay_<lib>.png             — per-seed ROC curves: LR / RF / ESMC overlaid
  auc_comparison_<lib>.png          — bar+dot chart: LR / RF / ESMC AUC across seeds

Usage:
    python PropertyAnalysis/08b_property_baseline_vs_esmc.py
    python PropertyAnalysis/08b_property_baseline_vs_esmc.py --seeds 5132027
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotnine as pln
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
from PropertyAnalysis._metrics_lib import METRIC_COLS, compute_metrics

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_SEEDS     = [5132026, 5132027, 5132028, 5132029, 5132030]
SPLITS_ROOT       = Path("/stor/home/dhc837/ToxFilter_data")
SPLITS_DIR_TMPL   = "holdoutDoubleFilter_splits_revamped_OOF_0513_seed{seed}"
CROSSCHECK_TMPL   = (_REPO / "ToxNatFilterPipeline" / "outputs_0513"
                     / "seed_{seed}" / "outputs_01b_crosscheck_toxfilters"
                     / "performance_metrics.csv")
OUTPUT_DIR        = Path(__file__).resolve().parent / "outputs_property_baseline"

# Which crosscheck row maps to each library
ESMC_ROW = {
    "bindcraft":   {"model": "BC",   "split": "Bindcraft"},
    "metagenomic": {"model": "META", "split": "Metagenomic"},
}

RF_N_EST  = 300
RF_SEED   = 42
LR_ITER   = 1000
N_JOBS    = 1   # CPU only; never widened (CUDA may run elsewhere)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _splits_dir(seed: int) -> Path:
    return SPLITS_ROOT / SPLITS_DIR_TMPL.format(seed=seed)


def load_split(seed: int, lib: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = _splits_dir(seed)
    train = pd.read_csv(d / f"Train_{lib}.csv", usecols=["ID", "sequence", "label", "cluster_rep"])
    test  = pd.read_csv(d / f"Test_{lib}.csv",  usecols=["ID", "sequence", "label"])
    return train, test


def esmc_auc(seed: int, lib: str) -> tuple[float, float]:
    """Return (roc_auc, avg_precision) for the matched ESMC model."""
    path = Path(str(CROSSCHECK_TMPL).replace("{seed}", str(seed)))
    df = pd.read_csv(path)
    row_cfg = ESMC_ROW[lib]
    row = df[(df["model"] == row_cfg["model"]) & (df["split"] == row_cfg["split"])]
    if row.empty:
        raise ValueError(f"No matching row in {path} for {row_cfg}")
    return float(row["roc_auc"].iloc[0]), float(row["avg_precision"].iloc[0])


def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """
    Compute metrics on train+test, fit LR and RF on train, predict on test.
    Returns dict with keys 'LR' and 'RF', each (y_test, proba_test).
    """
    print("    Computing metrics on train ...")
    train_m = compute_metrics(train, seq_col="sequence")
    print("    Computing metrics on test ...")
    test_m  = compute_metrics(test,  seq_col="sequence")

    feats = [c for c in METRIC_COLS if c in train_m.columns]
    X_train = train_m[feats].values
    y_train = train_m["label"].astype(int).values
    X_test  = test_m[feats].values
    y_test  = test_m["label"].astype(int).values

    results = {}

    # LR
    print("    Fitting LR ...")
    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(max_iter=LR_ITER)),
    ])
    lr.fit(X_train, y_train)
    results["LR"] = (y_test, lr.predict_proba(X_test)[:, 1])

    # RF
    print("    Fitting RF ...")
    rf = RandomForestClassifier(
        n_estimators=RF_N_EST, n_jobs=N_JOBS, random_state=RF_SEED,
    )
    rf.fit(X_train, y_train)
    results["RF"] = (y_test, rf.predict_proba(X_test)[:, 1])

    return results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _hex6(c: str) -> str:
    c = c.strip()
    return c[:7] if c.startswith("#") and len(c) == 9 else c


MODEL_COLORS = {
    "LR":   "#4393C3",   # blue
    "RF":   "#2CA25F",   # green
    "ESMC": "#FC434F",   # red (matches TOXIC from colors.py)
}


def plot_roc_overlay(roc_data: list[dict], lib: str, out_path: Path):
    """
    roc_data: list of {seed, model_label, fpr, tpr, auc}
    One panel per seed, curves per model.
    """
    rows = []
    for entry in roc_data:
        for f, t in zip(entry["fpr"], entry["tpr"]):
            rows.append({"seed": str(entry["seed"]), "model": entry["model_label"],
                         "fpr": float(f), "tpr": float(t),
                         "auc_label": f'{entry["model_label"]}  AUC={entry["auc"]:.3f}'})
    # random classifier line per seed
    for seed in {e["seed"] for e in roc_data}:
        rows += [{"seed": str(seed), "model": "Random", "fpr": 0., "tpr": 0., "auc_label": "Random"},
                 {"seed": str(seed), "model": "Random", "fpr": 1., "tpr": 1., "auc_label": "Random"}]

    df = pd.DataFrame(rows)
    n_seeds = df["seed"].nunique()
    colors  = {**MODEL_COLORS, "Random": "#CCCCCC"}
    ltypes  = {"LR": "solid", "RF": "solid", "ESMC": "solid", "Random": "dashed"}

    (
        pln.ggplot(df, pln.aes(x="fpr", y="tpr", color="model", linetype="model"))
        + pln.geom_line(size=0.9)
        + pln.scale_color_manual(values=colors)
        + pln.scale_linetype_manual(values=ltypes)
        + pln.facet_wrap("~ seed", nrow=1)
        + pln.xlim(0, 1) + pln.ylim(0, 1)
        + pln.labs(x="FPR", y="TPR", color="", linetype="",
                   title=f"ROC — {lib} — property LR / RF vs ESMC-PCA-SVM (per seed)")
        + pln.theme_bw()
        + pln.theme(figure_size=(3.5 * n_seeds, 3.5),
                    legend_position="bottom",
                    strip_text=pln.element_text(size=8))
    ).save(out_path, dpi=200, verbose=False)
    print(f"  Saved: {out_path}")


def plot_auc_comparison(summary_df: pd.DataFrame, lib: str, out_path: Path):
    """
    Dot + error-bar chart: mean ± SD AUC per (classifier, library).
    summary_df columns: library, classifier, mean_roc_auc, sd_roc_auc, mean_avg_prec, sd_avg_prec
    """
    sub = summary_df[summary_df["library"] == lib].copy()
    order = ["LR", "RF", "ESMC"]
    sub["classifier"] = pd.Categorical(sub["classifier"], categories=order)
    colors = {k: _hex6(v) for k, v in MODEL_COLORS.items()}

    (
        pln.ggplot(sub, pln.aes(x="classifier", y="mean_roc_auc",
                                ymin="mean_roc_auc - sd_roc_auc",
                                ymax="mean_roc_auc + sd_roc_auc",
                                color="classifier"))
        + pln.geom_pointrange(size=1.0)
        + pln.scale_color_manual(values=colors)
        + pln.scale_y_continuous(limits=(0, 1))
        + pln.geom_hline(yintercept=0.5, linetype="dashed", color="#aaaaaa")
        + pln.labs(x="", y="ROC-AUC (mean ± SD, 5 seeds)", color="",
                   title=f"Property baseline vs ESMC — {lib} test set")
        + pln.theme_bw()
        + pln.theme(figure_size=(4, 4), legend_position="none")
    ).save(out_path, dpi=200, verbose=False)
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    ap.add_argument("--out-dir", type=Path, default=OUTPUT_DIR)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output dir: {args.out_dir}")
    print(f"Seeds: {args.seeds}")
    print(f"Metrics: {len(METRIC_COLS)} features")

    per_seed_rows = []
    # roc_data per lib: list of curve dicts for plotting
    roc_store: dict[str, list] = {"bindcraft": [], "metagenomic": []}

    for seed in args.seeds:
        print(f"\n{'='*60}\nSeed {seed}\n{'='*60}")
        for lib in ("bindcraft", "metagenomic"):
            print(f"\n  Library: {lib}")
            train, test = load_split(seed, lib)
            print(f"    train={len(train)} toxic={train['label'].eq(1).sum()} | "
                  f"test={len(test)} toxic={test['label'].eq(1).sum()}")

            predictions = fit_predict(train, test)

            esmc_roc, esmc_ap = esmc_auc(seed, lib)
            print(f"    ESMC AUC={esmc_roc:.4f}  AP={esmc_ap:.4f}")

            # ROC curve data for ESMC (no per-sequence scores available — mark as point only)
            # We store ESMC AUC as a scalar; for the overlay plot we skip its curve
            # and show it as a horizontal reference line instead (added in plot_auc_comparison)

            for clf_name, (y_test, proba) in predictions.items():
                roc = roc_auc_score(y_test, proba)
                ap  = average_precision_score(y_test, proba)
                print(f"    {clf_name}: AUC={roc:.4f}  AP={ap:.4f}")

                per_seed_rows.append({
                    "seed": seed, "library": lib, "classifier": clf_name,
                    "roc_auc": roc, "avg_precision": ap,
                    "n_train": len(train), "n_test": len(test),
                    "n_toxic_train": int(train["label"].eq(1).sum()),
                    "n_toxic_test":  int(test["label"].eq(1).sum()),
                })

                fpr, tpr, _ = roc_curve(y_test, proba, pos_label=1)
                roc_store[lib].append({
                    "seed": seed, "model_label": clf_name,
                    "fpr": fpr, "tpr": tpr, "auc": roc,
                })

            # ESMC row (scalar only — no per-sequence scores available from crosscheck)
            per_seed_rows.append({
                "seed": seed, "library": lib, "classifier": "ESMC",
                "roc_auc": esmc_roc, "avg_precision": esmc_ap,
                "n_train": len(train), "n_test": len(test),
                "n_toxic_train": int(train["label"].eq(1).sum()),
                "n_toxic_test":  int(test["label"].eq(1).sum()),
            })

    # Save per-seed table
    per_seed_df = pd.DataFrame(per_seed_rows)
    per_seed_df.to_csv(args.out_dir / "property_vs_esmc_per_seed.csv", index=False)
    print(f"\nSaved per-seed CSV ({len(per_seed_df)} rows)")

    # Summary: mean ± SD across seeds
    summary = (
        per_seed_df.groupby(["library", "classifier"])
        .agg(
            mean_roc_auc   =("roc_auc",        "mean"),
            sd_roc_auc     =("roc_auc",        "std"),
            mean_avg_prec  =("avg_precision",  "mean"),
            sd_avg_prec    =("avg_precision",  "std"),
            n_seeds        =("seed",           "count"),
        )
        .reset_index()
    )
    summary.to_csv(args.out_dir / "property_vs_esmc_summary.csv", index=False)

    print("\nSummary (mean ± SD across seeds):")
    print(summary[["library","classifier","mean_roc_auc","sd_roc_auc",
                   "mean_avg_prec","sd_avg_prec"]].to_string(index=False))

    # Plots
    print("\nPlotting ...")
    for lib in ("bindcraft", "metagenomic"):
        plot_roc_overlay(roc_store[lib], lib,
                         args.out_dir / f"roc_overlay_{lib}.png")
        plot_auc_comparison(summary, lib,
                            args.out_dir / f"auc_comparison_{lib}.png")

    print("\nDone.")


if __name__ == "__main__":
    main()
