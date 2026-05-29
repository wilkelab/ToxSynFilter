"""
ToxNatFilterPipeline/02c_univariate_auc_homology.py

Bits-to-Binders-style univariate ROC-AUC per physicochemical feature, with
homology-aware StratifiedGroupKFold (groups = MMseqs2 cluster reps).

Per labeled library (bindcraft, metagenomic) and per model (LR, RF):
  - cluster the labeled sequences with MMseqs2 (same params as 00_cluster_and_split.py)
  - compute physicochemical features via PropertyAnalysis._metrics_lib.compute_metrics
  - score each feature independently with cross_val_predict over 10-fold StratifiedGroupKFold
  - report OOF ROC-AUC for every feature; plot top-5 ROC curves overlaid

UniRef is ignored throughout. No threshold sweep, no test set, no model saved.

Outputs (in OUTPUT_DIR):
  feature_aucs.csv
  per_library_clusters/cluster_assignments_{lib}.csv
  per_library_clusters/cluster_sizes_{lib}.csv
  roc_top5_{lib}_{LR|RF}.png
  run_manifest.json

Usage:
    python ToxNatFilterPipeline/02c_univariate_auc_homology.py
    python ToxNatFilterPipeline/02c_univariate_auc_homology.py --max-features 5
"""

# ==================== CONFIGURATION ====================
INPUT_CSV   = "/stor/home/dhc837/ToxFilter_data/MMseqs2_output/df_original_20260501.csv"
OUTPUT_DIR  = "ToxNatFilterPipeline/outputs_univariate_auc_homology"
MIN_SEQ_ID  = 0.30
COVERAGE    = 0.80
SEED        = 838975          # B2B published random_state
N_SPLITS    = 10
N_JOBS      = -1               # CPU sklearn only; never widened (CUDA may run elsewhere)
TOP_N_PLOT  = 5
RF_N_EST    = 300             # B2B spec
BINDCRAFT_PREFIX = "T0"
ID_COL      = "ID"
LABEL_COL   = "label"
SOURCE_COL  = "source_class"
UNIREF_LABEL = "uniref"
SEQ_COL_CANDIDATES = ["Protein_Sequence", "Protein", "Sequence", "sequence", "seq"]
# =======================================================

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import plotnine as pln

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_repo_root))
from PropertyAnalysis._metrics_lib import compute_metrics, METRIC_COLS

MMSEQS_THREADS = os.cpu_count()


# ── CLI ──────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input",       default=INPUT_CSV)
    p.add_argument("--output-dir",  default=OUTPUT_DIR)
    p.add_argument("--min-seq-id",  type=float, default=MIN_SEQ_ID)
    p.add_argument("--coverage",    type=float, default=COVERAGE)
    p.add_argument("--seed",        type=int,   default=SEED)
    p.add_argument("--n-splits",    type=int,   default=N_SPLITS)
    p.add_argument("--n-jobs",      type=int,   default=N_JOBS)
    p.add_argument("--top-n-plot",  type=int,   default=TOP_N_PLOT)
    p.add_argument("--max-features", type=int,  default=None,
                   help="Cap METRIC_COLS to first N features (smoke testing).")
    p.add_argument("--keep-tmp",    action="store_true")
    return p.parse_args()


# ── MMseqs2 clustering (helpers ported from 00_cluster_and_split.py) ─────────
def write_fasta(df, id_col, seq_col, path):
    with open(path, "w") as f:
        for seq_id, seq in df.select([id_col, seq_col]).iter_rows():
            f.write(f">{seq_id}\n{seq}\n")


def run_mmseqs(fasta, prefix, tmp, min_seq_id, coverage, threads):
    cmd = [
        "mmseqs", "easy-cluster",
        fasta, prefix, tmp,
        "--min-seq-id", str(min_seq_id),
        "--cov-mode",   "0",
        "-c",           str(coverage),
        "--cluster-mode", "0",
        "--threads",    str(threads),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tsv = f"{prefix}_cluster.tsv"
    if not os.path.exists(tsv):
        sys.exit(f"MMseqs2 finished but cluster TSV not found at {tsv}")
    return tsv


def parse_cluster_tsv(tsv):
    return pl.read_csv(
        tsv, separator="\t", has_header=False,
        new_columns=["rep_id", "member_id"],
    )


def cluster_subset(df, id_col, seq_col, min_seq_id, coverage, keep_tmp, tag):
    tmp_dir = tempfile.mkdtemp(prefix=f"mmseqs_b2b_{tag}_")
    fasta   = os.path.join(tmp_dir, "seqs.fa")
    pfx     = os.path.join(tmp_dir, "out")
    write_fasta(df, id_col, seq_col, fasta)
    print(f"  [{tag}] MMseqs2 on {len(df):,} sequences "
          f"at {min_seq_id*100:.0f}% identity, coverage {coverage*100:.0f}% ...", flush=True)
    try:
        tsv = run_mmseqs(fasta, pfx, os.path.join(tmp_dir, "tmp"),
                         min_seq_id, coverage, MMSEQS_THREADS)
        cluster_df = parse_cluster_tsv(tsv).with_columns([
            pl.col("rep_id").str.to_lowercase(),
            pl.col("member_id").str.to_lowercase(),
        ])
    finally:
        if not keep_tmp:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    sizes = cluster_df.group_by("rep_id").agg(pl.len().alias("size"))["size"]
    n_clusters = cluster_df["rep_id"].n_unique()
    n_single   = int((sizes == 1).sum())
    print(f"  [{tag}] {len(df):,} seqs → {n_clusters:,} clusters  "
          f"(avg {len(df)/n_clusters:.1f}, max {int(sizes.max())}, singletons {n_single:,})")
    return cluster_df


def attach_clusters(df, cluster_df, id_col):
    df = df.with_columns(pl.col(id_col).str.to_lowercase().alias("_id_lower"))
    df = df.join(cluster_df.rename({"member_id": "_id_lower"}), on="_id_lower", how="left")
    df = df.with_columns(
        pl.when(pl.col("rep_id").is_null())
        .then(pl.col("_id_lower"))
        .otherwise(pl.col("rep_id"))
        .alias("cluster_rep")
    ).drop("_id_lower", "rep_id")
    return df


# ── Load + filter ─────────────────────────────────────────────────────────────
def load_labeled(input_csv):
    df = pl.read_csv(input_csv, ignore_errors=True)
    if SOURCE_COL not in df.columns:
        df = df.with_columns(
            pl.when(pl.col(ID_COL).str.starts_with(BINDCRAFT_PREFIX))
            .then(pl.lit("bindcraft"))
            .otherwise(pl.lit("metagenomic"))
            .alias(SOURCE_COL)
        )
    seq_col = next((c for c in SEQ_COL_CANDIDATES if c in df.columns), None)
    if seq_col is None:
        sys.exit(f"No sequence column found. Tried: {SEQ_COL_CANDIDATES}")
    if seq_col != "sequence":
        df = df.rename({seq_col: "sequence"})
    df = df.filter(pl.col(SOURCE_COL) != UNIREF_LABEL)
    df = df.filter(pl.col(LABEL_COL).is_not_null())
    df = df.unique(subset=[ID_COL], keep="first")
    return df


# ── OOF AUC for a single feature ──────────────────────────────────────────────
def _effective_n_splits(y, groups, requested):
    """Cap folds at min(class count, per-class group count). B2B-style guard."""
    y = np.asarray(y); groups = np.asarray(groups)
    if len(np.unique(y)) < 2:
        return 0
    per_class_group_counts = [
        len(np.unique(groups[y == c])) for c in np.unique(y)
    ]
    return max(0, min(requested, min(per_class_group_counts)))


def build_lr_pipeline():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])


def build_rf(seed):
    return RandomForestClassifier(
        n_estimators=RF_N_EST, max_depth=None, min_samples_leaf=1,
        n_jobs=1, random_state=seed,
    )


def oof_scores_single_feature(x, y, groups, model_name, n_splits, seed, n_jobs):
    """Return (oof_scores, n_splits_eff). oof_scores is None if CV not possible."""
    n_eff = _effective_n_splits(y, groups, n_splits)
    if n_eff < 2:
        return None, n_eff
    cv = StratifiedGroupKFold(n_splits=n_eff, shuffle=True, random_state=seed)
    estimator = build_lr_pipeline() if model_name == "LR" else build_rf(seed)
    X = x.reshape(-1, 1)
    proba = cross_val_predict(
        estimator, X, y, cv=cv, groups=groups,
        method="predict_proba", n_jobs=n_jobs,
    )
    return proba[:, 1], n_eff


# ── Per-library run ───────────────────────────────────────────────────────────
def score_library(df_lib, lib_name, args, out_dir):
    """Run feature-wise OOF AUC for one library. Returns:
       - rows: list of result dicts
       - oof_cache: {(feature, model): (y, oof_scores)} for plotting
    """
    print(f"\n{'='*60}\nLIBRARY: {lib_name}\n{'='*60}")
    print(f"  Rows: {len(df_lib):,}  toxic={int(df_lib[LABEL_COL].sum()):,}  "
          f"nontoxic={int((df_lib[LABEL_COL] == 0).sum()):,}")

    # Cluster
    clusters = cluster_subset(
        df_lib, ID_COL, "sequence", args.min_seq_id, args.coverage,
        args.keep_tmp, tag=lib_name,
    )
    df_lib = attach_clusters(df_lib, clusters, ID_COL)

    # Save cluster artifacts
    cdir = out_dir / "per_library_clusters"
    cdir.mkdir(parents=True, exist_ok=True)
    df_lib.select([ID_COL, "cluster_rep", SOURCE_COL, LABEL_COL]).write_csv(
        cdir / f"cluster_assignments_{lib_name}.csv"
    )
    clusters.group_by("rep_id").agg(pl.len().alias("size")).sort(
        "size", descending=True
    ).write_csv(cdir / f"cluster_sizes_{lib_name}.csv")

    # Compute physicochemical features (pandas)
    pdf = df_lib.to_pandas()
    print(f"  Computing physicochemical metrics for {len(pdf):,} sequences ...")
    pdf = compute_metrics(pdf, seq_col="sequence")

    y_full = pdf[LABEL_COL].astype(int).values
    groups_full = pdf["cluster_rep"].values
    feats = METRIC_COLS[: args.max_features] if args.max_features else METRIC_COLS
    print(f"  Scoring {len(feats)} features × 2 models × {args.n_splits}-fold "
          f"StratifiedGroupKFold ...")

    rows = []
    oof_cache = {}
    for feat in feats:
        x_full = pdf[feat].values
        valid = ~np.isnan(x_full)
        x = x_full[valid]; y = y_full[valid]; g = groups_full[valid]
        for model_name in ("LR", "RF"):
            t0 = time.perf_counter()
            scores, n_eff = oof_scores_single_feature(
                x, y, g, model_name, args.n_splits, args.seed, args.n_jobs,
            )
            elapsed = time.perf_counter() - t0
            if scores is None:
                rows.append({
                    "library": lib_name, "feature": feat, "model": model_name,
                    "auc_oof": float("nan"),
                    "n_samples": int(len(y)), "n_pos": int(y.sum()),
                    "n_groups": int(len(np.unique(g))), "n_splits_eff": int(n_eff),
                    "sec_elapsed": elapsed,
                })
                continue
            auc = roc_auc_score(y, scores)
            rows.append({
                "library": lib_name, "feature": feat, "model": model_name,
                "auc_oof": float(auc),
                "n_samples": int(len(y)), "n_pos": int(y.sum()),
                "n_groups": int(len(np.unique(g))), "n_splits_eff": int(n_eff),
                "sec_elapsed": elapsed,
            })
            oof_cache[(feat, model_name)] = (y, scores)
    return rows, oof_cache


# ── Plotting ──────────────────────────────────────────────────────────────────
def plot_top5_roc(rows, oof_cache, lib_name, model_name, top_n, out_path):
    """Top-N ROC overlay using the AUROC template from 01_train_toxfilter.py:974-995."""
    df = pd.DataFrame(rows)
    sub = df[(df["library"] == lib_name) & (df["model"] == model_name)].copy()
    sub = sub.dropna(subset=["auc_oof"]).sort_values("auc_oof", ascending=False).head(top_n)
    if sub.empty:
        print(f"  No valid AUCs for {lib_name} / {model_name}; skipping plot.")
        return

    curves = []
    legend_order = []
    for _, row in sub.iterrows():
        feat = row["feature"]
        y, scores = oof_cache[(feat, model_name)]
        fpr, tpr, _ = roc_curve(y, scores, pos_label=1)
        label = f"{feat}  AUC={row['auc_oof']:.3f}"
        legend_order.append(label)
        curves.extend({"fpr": float(f), "tpr": float(t), "feature": label}
                      for f, t in zip(fpr, tpr))

    rnd_label = "Random classifier"
    curves.extend([
        {"fpr": 0.0, "tpr": 0.0, "feature": rnd_label},
        {"fpr": 1.0, "tpr": 1.0, "feature": rnd_label},
    ])
    roc_df = pd.DataFrame(curves)
    roc_df["feature"] = pd.Categorical(
        roc_df["feature"], categories=legend_order + [rnd_label]
    )

    palette = ["#E41A1C", "#377EB8", "#4DAF4A", "#984EA3", "#FF7F00",
               "#A65628", "#F781BF", "#999999"]
    color_map = {lab: palette[i % len(palette)] for i, lab in enumerate(legend_order)}
    color_map[rnd_label] = "#CCCCCC"
    linetype_map = {lab: "solid" for lab in legend_order}
    linetype_map[rnd_label] = "dashed"

    plot = (
        pln.ggplot(roc_df, pln.aes(x="fpr", y="tpr", color="feature", linetype="feature"))
        + pln.geom_line(size=1)
        + pln.scale_color_manual(values=color_map)
        + pln.scale_linetype_manual(values=linetype_map)
        + pln.xlim(0, 1) + pln.ylim(0, 1)
        + pln.labs(
            title=f"OOF ROC — {lib_name} {model_name} top-{len(legend_order)} univariate features\n"
                  f"(10-fold StratifiedGroupKFold on MMseqs2 clusters @ "
                  f"{int(MIN_SEQ_ID*100)}% identity)",
            x="False positive rate", y="True positive rate",
            color="", linetype="",
        )
        + pln.theme_bw()
        + pln.theme(figure_size=(6.5, 4.5), legend_position="right")
    )
    plot.save(out_path, dpi=300, verbose=False)
    print(f"  Saved {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = _repo_root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output dir: {out_dir}")

    # Manifest
    manifest = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "script": str(Path(__file__).resolve()),
        "cwd": os.getcwd(),
        "argv": sys.argv,
        "command": " ".join(shlex.quote(a) for a in sys.argv),
        "parsed_args": vars(args),
        "resolved_config": {
            "min_seq_id": args.min_seq_id, "coverage": args.coverage,
            "seed": args.seed, "n_splits": args.n_splits, "n_jobs": args.n_jobs,
            "top_n_plot": args.top_n_plot, "rf_n_estimators": RF_N_EST,
            "n_metric_cols_total": len(METRIC_COLS),
            "n_metric_cols_used": args.max_features or len(METRIC_COLS),
        },
    }
    with open(out_dir / "run_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)

    print(f"Loading {args.input} ...")
    df_all = load_labeled(args.input)
    print(f"  Loaded {len(df_all):,} labeled non-UniRef rows")

    all_rows = []
    all_caches = {}  # (lib, feat, model) -> (y, scores)
    for lib_name in ("bindcraft", "metagenomic"):
        df_lib = df_all.filter(pl.col(SOURCE_COL) == lib_name)
        if len(df_lib) == 0:
            print(f"  Skipping {lib_name}: no rows.")
            continue
        rows, cache = score_library(df_lib, lib_name, args, out_dir)
        all_rows.extend(rows)
        for (feat, model), payload in cache.items():
            all_caches[(lib_name, feat, model)] = payload

    # Write full feature-AUC table
    feat_df = pd.DataFrame(all_rows).sort_values(
        ["library", "model", "auc_oof"], ascending=[True, True, False]
    )
    feat_csv = out_dir / "feature_aucs.csv"
    feat_df.to_csv(feat_csv, index=False)
    print(f"\nSaved {feat_csv}  ({len(feat_df)} rows)")

    # Top-5 ROC plots: one per (library, model)
    print(f"\nPlotting top-{args.top_n_plot} ROC overlays per (library, model) ...")
    for lib_name in feat_df["library"].unique():
        for model_name in ("LR", "RF"):
            lib_cache = {(f, m): all_caches[(lib_name, f, m)]
                         for (l, f, m) in all_caches if l == lib_name}
            out_path = out_dir / f"roc_top5_{lib_name}_{model_name}.png"
            plot_top5_roc(
                all_rows, lib_cache, lib_name, model_name,
                args.top_n_plot, out_path,
            )

    # Summary
    print(f"\n{'='*60}\nSUMMARY\n{'='*60}")
    for (lib, model), grp in feat_df.groupby(["library", "model"]):
        top = grp.dropna(subset=["auc_oof"]).head(5)
        print(f"\n  {lib}  {model}  (top 5):")
        for _, r in top.iterrows():
            print(f"    {r['feature']:30s}  AUC={r['auc_oof']:.3f}  "
                  f"n={r['n_samples']}  groups={r['n_groups']}  "
                  f"folds={r['n_splits_eff']}")

    print(f"\nDone. Outputs in {out_dir}")


if __name__ == "__main__":
    main()
