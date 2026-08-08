"""
ToxNatFilterPipeline/qc/aux_seed_sensitivity_report.py

Aggregates per-seed metrics across the 5-seed sweep and produces:
  seed_metrics_per_seed.csv   — one row per seed, all metrics
  seed_metrics_aggregate.csv  — mean ± SD across all 5 seeds, publication-ready labels
  representative_seed.txt     — which seed is the median representative and why
  strip_bc_metrics.png        — strip plot of key metrics per seed with median bar
  pr_curves_bc_seeds.png      — Test PR curves for BC ToxFilter, all 5 seeds overlaid

Representative-seed rule (locked before looking at the data):
  Seed whose bc_test_ap (at the 75% precision operating point) is closest to
  the median. Tiebreak: lower sentinel_n_false_toxic.

NOTE on META threshold: 01b_crosscheck already used max-OOF-MCC META threshold
selection (--meta-threshold-csv) before the sweep ran. 04_predict_leah.py had
the fix applied after the sweep — rerun those steps before running this script.

Usage:
    python aux_seed_sensitivity_report.py
    python aux_seed_sensitivity_report.py --output-dir /path/to/out
    python aux_seed_sensitivity_report.py --seeds 5132026 5132027 5132028 5132029 5132030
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

import argparse
import glob
import re
import sys

import numpy as np
import pandas as pd
import plotnine as pln

sys.path.insert(0, str(_REPO))
from figures.plotnine_style import paper_theme, save_plotnine, legend_inside  # noqa: E402

SCRIPT_DIR   = Path(__file__).resolve().parent
REPO_ROOT    = _find_repo_root()
OUTPUTS_ROOT = Path(str(_REPO / "ToxNatFilterPipeline/outputs_model_training_0611"))
MODELS_ROOT  = Path(str(_REPO / "models/mfix0611"))

sys.path.insert(0, str(REPO_ROOT))
try:
    from colors import GENERATED, NATURAL
except ImportError:
    GENERATED = "#E69F00"
    NATURAL   = "#56B4E9"

ANCHOR_P      = 0.75   # BC deployment operating point (75% precision)
DEFAULT_SEEDS = [5132026, 5132027, 5132028, 5132029, 5132030]
SEED_PALETTE  = ["#E69F00", "#56B4E9", "#009E73", "#D55E00", "#CC79A7"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    p.add_argument("--output-dir", type=Path,
                   default=OUTPUTS_ROOT / "seed_sensitivity_report")
    return p.parse_args()


# ── Path resolution ───────────────────────────────────────────────────────────

def seed_file_map(seed):
    """Return dict of Path / glob-string for key files for a given seed."""
    pct = int(ANCHOR_P * 100)
    base   = OUTPUTS_ROOT / f"seed_{seed}"
    bc_oof = base / "outputs_01_AP_BC_Training_OOF/OOF_CV"
    return dict(
            bc_metrics_pct    = bc_oof / f"Precision_{pct}pct/metrics_bc.csv",
            bc_sentinel_preds = bc_oof / f"Precision_{pct}pct/sentinel_predictions_bc.csv",
            bc_pr_curves      = bc_oof / "pr_curves_bc.csv",
            crosscheck        = base / "outputs_01b_crosscheck_toxfilters/performance_metrics.csv",
            inference_counts  = base / "outputs_03_thresh_p75/summary_counts.csv",
            natfilter_auroc   = base / "outputs_02_natfilter_OOF/natfilter_bc_vs_meta_auroc.csv",
            leah_metrics      = base / "outputs_04_LEAH_mpnn/performance_metrics.csv",
            bc_model_glob     = str(MODELS_ROOT / f"seed_{seed}/AP-based_BC/toxfilter_bc_pca*_oof.pkl"),
        )


# ── Metric extraction ─────────────────────────────────────────────────────────

def _read(path):
    path = Path(path)
    if not path.exists():
        print(f"  MISSING: {path}", file=sys.stderr)
        return None
    return pd.read_csv(path)


def _matched_bool(series):
    return series.astype(str).str.strip().str.lower().isin(["true", "1"])


def load_seed_row(seed, fm):
    row = {"seed": seed}

    # BC Test AP / AUROC / precision / recall / MCC at 75% operating point
    df = _read(fm["bc_metrics_pct"])
    if df is not None:
        t = df[df["split"].str.strip() == "Test"]
        if not t.empty:
            r = t.iloc[0]
            row["bc_test_ap"]    = float(r["avg_precision"])
            row["bc_test_auroc"] = float(r["roc_auc"])
            row["bc_test_prec"]  = float(r["precision"])
            row["bc_test_rec"]   = float(r["recall"])
            row["bc_test_mcc"]   = float(r["mcc"])

    # Sentinel false-toxic count at 75% operating point
    df = _read(fm["bc_sentinel_preds"])
    if df is not None:
        pred_col = next((c for c in df.columns if c.startswith("pred_at_")), None)
        if pred_col:
            row["sentinel_n_total"]       = len(df)
            row["sentinel_n_false_toxic"] = int(df[pred_col].sum())

    # META crosscheck on matched split (Metagenomic), threshold via max OOF MCC
    df = _read(fm["crosscheck"])
    if df is not None:
        m = df[(df["model"] == "META") & _matched_bool(df["matched"])]
        if not m.empty:
            row["meta_xcheck_ap"]    = float(m.iloc[0]["avg_precision"])
            row["meta_xcheck_auroc"] = float(m.iloc[0]["roc_auc"])
            row["meta_xcheck_prec"]  = float(m.iloc[0]["precision"])
            row["meta_xcheck_rec"]   = float(m.iloc[0]["recall"])
            row["meta_xcheck_mcc"]   = float(m.iloc[0]["mcc"])
            # Record which precision target was actually used for META threshold
            row["meta_threshold_target"] = float(m.iloc[0].get("threshold_precision_target", float("nan")))

    # NatFilter BC-vs-meta AUROC on Test
    df = _read(fm["natfilter_auroc"])
    if df is not None:
        t = df[df["curve"] == "Test"]
        if not t.empty:
            row["natfilter_bc_vs_meta_auroc"] = float(t["roc_auc"].iloc[0])

    # Strict double-filter pass counts
    df = _read(fm["inference_counts"])
    if df is not None:
        s = df[df["group"] == "strict"]
        if not s.empty:
            row["strict_n"]           = int(s["n"].iloc[0])
            row["strict_bindcraft"]   = int(s["bindcraft"].iloc[0])
            row["strict_metagenomic"] = int(s["metagenomic"].iloc[0])
            row["strict_uniref"]      = int(s["uniref"].iloc[0])

    # BC model family winner + PCA components (hyperparameter stability across seeds)
    matches = sorted(glob.glob(fm["bc_model_glob"]))
    if matches:
        m = re.search(r"pca(\d+)", Path(matches[0]).name)
        if m:
            row["bc_pca_winner"] = int(m.group(1))
        try:
            import pickle
            with open(matches[0], "rb") as f:
                bundle = pickle.load(f)
            row["bc_model_family"]   = bundle.get("model_name", "")
            row["bc_platt_applied"]  = bool(bundle.get("platt_applied", False))
        except Exception:
            pass

    # META model family winner
    meta_glob = str(MODELS_ROOT / f"seed_{seed}/AP-based_META/toxfilter_meta_pca*_oof.pkl")
    meta_matches = sorted(glob.glob(meta_glob))
    if meta_matches:
        try:
            import pickle
            with open(meta_matches[0], "rb") as f:
                bundle = pickle.load(f)
            row["meta_model_family"]     = bundle.get("model_name", "")
            row["meta_mcc_threshold"]    = bundle.get("meta_mcc_threshold", float("nan"))
        except Exception:
            pass

    # Leah BC validation metrics (independent external test set)
    df = _read(fm["leah_metrics"])
    if df is not None:
        bc = df[df["model"] == "BC"]
        if not bc.empty:
            row["leah_bc_ap"]    = float(bc.iloc[0]["avg_precision"])
            row["leah_bc_auroc"] = float(bc.iloc[0]["roc_auc"])

    return row


# ── Aggregate table ───────────────────────────────────────────────────────────

# Numeric metrics: (internal_col, publication_label)
NUMERIC_METRICS = [
    ("bc_test_ap",                 "BC ToxFilter — Test Average Precision (P75 op. point)"),
    ("bc_test_auroc",              "BC ToxFilter — Test AUROC"),
    ("bc_test_prec",               "BC ToxFilter — Test Precision (P75)"),
    ("bc_test_rec",                "BC ToxFilter — Test Recall (P75)"),
    ("bc_test_mcc",                "BC ToxFilter — Test MCC (P75)"),
    ("bc_pca_winner",              "BC ToxFilter — PCA Components"),
    ("meta_xcheck_ap",             "META ToxFilter — Test Average Precision (MCC-opt. threshold)"),
    ("meta_xcheck_auroc",          "META ToxFilter — Test AUROC"),
    ("meta_xcheck_prec",           "META ToxFilter — Test Precision"),
    ("meta_xcheck_rec",            "META ToxFilter — Test Recall"),
    ("meta_xcheck_mcc",            "META ToxFilter — Test MCC"),
    ("meta_mcc_threshold",         "META ToxFilter — MCC-optimal Operating Threshold"),
    ("natfilter_bc_vs_meta_auroc", "NatFilter — BC vs. Metagenomic Test AUROC"),
    ("sentinel_n_false_toxic",     "Sentinel Sequences — False Toxic Predictions (n)"),
    ("strict_bindcraft",           "Double Filter — BindCraft Sequences Passing (n)"),
    ("strict_metagenomic",         "Double Filter — Metagenomic Sequences Passing (n)"),
    ("leah_bc_ap",                 "Independent Validation — BC ToxFilter Average Precision"),
    ("leah_bc_auroc",              "Independent Validation — BC ToxFilter AUROC"),
]

# Categorical metrics reported as mode + fraction string
CATEGORICAL_METRICS = [
    ("bc_model_family",  "BC ToxFilter — Winning Model Family"),
    ("meta_model_family","META ToxFilter — Winning Model Family"),
]

# For backward compat with other parts of the script
METRIC_COLS = [col for col, _ in NUMERIC_METRICS] + [col for col, _ in CATEGORICAL_METRICS]


def make_aggregate(per_df):
    """Build publication-ready aggregate table (mean ± SD for numeric, mode for categorical)."""
    rows = []

    for col, label in NUMERIC_METRICS:
        if col not in per_df.columns:
            continue
        vals = per_df[col].dropna()
        if vals.empty:
            continue
        rows.append({
            "Metric":  label,
            "N Seeds": len(vals),
            "Mean":    round(float(vals.mean()), 4),
            "SD":      round(float(vals.std(ddof=1)), 4),
        })

    for col, label in CATEGORICAL_METRICS:
        if col not in per_df.columns:
            continue
        vals = per_df[col].dropna()
        if vals.empty:
            continue
        from collections import Counter
        counts = Counter(vals.tolist())
        n = len(vals)
        # e.g. "MLP (4/5), SVM (1/5)"
        summary = ", ".join(
            f"{fam} ({cnt}/{n})"
            for fam, cnt in counts.most_common()
        )
        rows.append({
            "Metric":  label,
            "N Seeds": n,
            "Mean":    summary,
            "SD":      "",
        })

    return pd.DataFrame(rows)


def select_representative_seed(per_df):
    """Return (seed, median_ap, rep_ap). Rule locked before inspecting numbers."""
    col = "bc_test_ap"
    valid = per_df.dropna(subset=[col]).copy()
    median_ap = valid[col].median()
    valid["_dist"] = (valid[col] - median_ap).abs()
    if "sentinel_n_false_toxic" not in valid.columns:
        valid["sentinel_n_false_toxic"] = 0
    valid = valid.sort_values(["_dist", "sentinel_n_false_toxic"], ascending=[True, True])
    best = valid.iloc[0]
    return int(best["seed"]), float(median_ap), float(best[col])


# ── Plots ─────────────────────────────────────────────────────────────────────

STRIP_METRICS = [
    ("bc_test_ap",                 f"BC Test AP\n(P{int(ANCHOR_P*100)}% op. point)"),
    ("bc_test_auroc",              "BC Test\nAUROC"),
    ("meta_xcheck_ap",             "META crosscheck\nAP (matched)"),
    ("natfilter_bc_vs_meta_auroc", "NatFilter\nAUROC"),
    ("leah_bc_ap",                 "Leah BC\nAP"),
]


def plot_strip(per_df, rep_seed, seeds, out_dir):
    rows = []
    for col, label in STRIP_METRICS:
        if col not in per_df.columns:
            continue
        for _, r in per_df.iterrows():
            v = r.get(col)
            if pd.notna(v):
                rows.append(dict(metric=label, value=float(v),
                                 seed=str(int(r["seed"])),
                                 is_rep=int(r["seed"]) == rep_seed))
    if not rows:
        print("  WARNING: no data for strip plot", file=sys.stderr)
        return

    plot_df = pd.DataFrame(rows)
    med_df  = (plot_df.groupby("metric")["value"]
               .median().reset_index()
               .rename(columns={"value": "med"}))
    med_df["ymin"] = med_df["med"]
    med_df["ymax"] = med_df["med"]

    metric_order = [label for _, label in STRIP_METRICS if label in plot_df["metric"].values]
    plot_df["metric"] = pd.Categorical(plot_df["metric"], categories=metric_order)
    med_df["metric"]  = pd.Categorical(med_df["metric"],  categories=metric_order)

    seed_colors = {str(s): c for s, c in zip(seeds, SEED_PALETTE[:len(seeds)])}

    p = (
        pln.ggplot(plot_df, pln.aes(x="metric", y="value"))
        + pln.geom_crossbar(med_df,
                            pln.aes(x="metric", y="med", ymin="ymin", ymax="ymax"),
                            width=0.45, color="black", size=0.6, inherit_aes=False)
        + pln.geom_jitter(pln.aes(color="seed", shape="is_rep"),
                          width=0.12, size=3, random_state=42)
        + pln.scale_color_manual(values=seed_colors)
        + pln.scale_shape_manual(values={True: "D", False: "o"},
                                 labels={True: f"Rep ({rep_seed})", False: "Other"})
        + pln.guides(shape=pln.guide_legend(title=None))
        + pln.labs(title="Metric stability across 5 cluster-aware seeds",
                   subtitle=f"Black bar = median  |  diamond = representative seed ({rep_seed})",
                   x=None, y="Value", color="Seed")
        + pln.theme_bw()
        + paper_theme()
        + pln.theme(axis_text_x=pln.element_text(angle=0, ha="center", size=7))
    )
    save_plotnine(p, out_dir / "strip_bc_metrics", width_class="two_col", aspect=0.45)
    print("  Saved: strip_bc_metrics.png")


def plot_pr_overlay(seeds, file_maps, rep_seed, out_dir):
    seed_colors = {str(s): c for s, c in zip(seeds, SEED_PALETTE[:len(seeds)])}
    rows = []
    for seed, fm in zip(seeds, file_maps):
        df = _read(fm["bc_pr_curves"])
        if df is None:
            continue
        test_df = df[df["curve"] == "Test"].copy()
        if test_df.empty:
            print(f"  WARNING: no Test PR curve for seed {seed}", file=sys.stderr)
            continue
        test_df["seed"]   = str(seed)
        test_df["is_rep"] = seed == rep_seed
        rows.append(test_df)
    if not rows:
        print("  WARNING: no PR curve data", file=sys.stderr)
        return

    plot_df = pd.concat(rows, ignore_index=True)
    p = (
        pln.ggplot(plot_df, pln.aes(x="recall", y="precision",
                                    color="seed", size="is_rep"))
        + pln.geom_line()
        + pln.scale_color_manual(values=seed_colors)
        + pln.scale_size_manual(values={True: 1.6, False: 0.7},
                                labels={True: f"Rep ({rep_seed})", False: "Other"})
        + pln.guides(size=pln.guide_legend(title=None))
        + pln.labs(title="BC ToxFilter — Test PR curves across 5 seeds",
                   x="Recall", y="Precision", color="Seed")
        + pln.theme_bw()
        + paper_theme()
        + legend_inside()
    )
    save_plotnine(p, out_dir / "pr_curves_bc_seeds", width_class="intermediate", aspect=0.75)
    print("  Saved: pr_curves_bc_seeds.png")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    file_maps = [seed_file_map(s) for s in args.seeds]

    print("Loading per-seed metrics ...")
    per_seed_rows = [load_seed_row(s, fm) for s, fm in zip(args.seeds, file_maps)]
    per_df = pd.DataFrame(per_seed_rows)

    agg_df = make_aggregate(per_df)
    rep_seed, median_ap, rep_ap = select_representative_seed(per_df)

    per_df.to_csv(args.output_dir / "seed_metrics_per_seed.csv", index=False)
    agg_df.to_csv(args.output_dir / "seed_metrics_aggregate.csv", index=False)
    rep_text = (
        f"representative_seed: {rep_seed}\n"
        f"rule: seed with bc_test_ap (P{int(ANCHOR_P*100)}% operating point) "
        f"closest to median; tiebreak: lower sentinel_n_false_toxic\n"
        f"representative bc_test_ap: {rep_ap:.4f}\n"
        f"median bc_test_ap across {len(args.seeds)} seeds: {median_ap:.4f}\n"
    )
    (args.output_dir / "representative_seed.txt").write_text(rep_text)
    print(rep_text, end="")

    print("Generating plots ...")
    plot_strip(per_df, rep_seed, args.seeds, args.output_dir)
    plot_pr_overlay(args.seeds, file_maps, rep_seed, args.output_dir)

    print(f"\nOutputs in {args.output_dir}")
    print("\n--- Aggregate table ---")
    print(agg_df.to_string(index=False))


if __name__ == "__main__":
    main()
