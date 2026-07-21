"""
PropertyAnalysis/09b_shap_nat_decisionfunction.py

NatFilter-only fast variant of 09_shap_pc_property_analysis.py.

Uses clf.decision_function(X)[:, bc_idx] in place of predict_proba(X)[:, bc_idx]
for the SHAP target. The SVC RBF model has decision_function_shape='ovr', so the
two return arrays of the same shape (n, n_classes) and the bindcraft column has
the same relative ordering. SHAP magnitudes on the x-axis change units (decision
score vs probability), but PC rankings and Spearman correlations are identical.

Why: predict_proba on SVC with probability=True runs Platt-scaling 5-fold CV
internally on every call → ~10-50× slower than decision_function.

Outputs identical structure to 09_*: pc_importance.csv, shap_beeswarm_top10_PCs.png,
pc_property_correlations.csv, pc_property_heatmap.png

Usage:
    python -u PropertyAnalysis/09b_shap_nat_decisionfunction.py \\
        --out-dir <path> 2>&1 | tee <log>
"""

import argparse
import pickle
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from scipy.stats import spearmanr

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
from figures.figure_style import apply_style, FS, format_colorbar, save_figure  # noqa: E402

apply_style()
from PropertyAnalysis._metrics_lib import METRIC_COLS, compute_metrics

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_SEED      = 5132030   # representative (median) seed for the mfix0611 run
SEED_OUTPUTS_ROOT = _REPO / "ToxNatFilterPipeline" / "outputs_mfix0611"
MODELS_ROOT       = _REPO / "models" / "mfix0611"
DEFAULT_OUT_DIR   = Path(__file__).resolve().parent / "outputs_shap_pc_property" / "seed_5132030" / "NAT_dscore"

SRC_SUBSET        = ["bindcraft", "metagenomic"]   # uniref excluded
TOP_N_PCS         = 10
BACKGROUND_K      = 50
SHAP_NSAMPLES     = 100
RNG_SEED          = 0


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_natfilter(seed: int):
    path = MODELS_ROOT / f"seed_{seed}" / "natfilter_pca20.pkl"
    b = pickle.load(open(path, "rb"))
    pca = b["pca"]
    clf = b["clf"]
    bc_idx = int(b["bc_idx"])
    assert clf.decision_function_shape == "ovr", \
        f"Expected ovr decision_function_shape, got {clf.decision_function_shape}"
    return pca, clf, bc_idx


def load_test(seed: int) -> pd.DataFrame:
    path = (SEED_OUTPUTS_ROOT / f"seed_{seed}" / "outputs_03_DoubleFilter_inference"
            / "test_combined_all_predictions.csv")
    df = pd.read_csv(path)
    df = df[df["source_class"].isin(SRC_SUBSET)].reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_shap_beeswarm(shap_values, pc_scores, pc_indices, decision_label, title, out_path):
    feature_names = [f"PC{i}" for i in pc_indices]
    sv = shap_values[:, pc_indices]
    fv = pc_scores[:, pc_indices]
    expl = shap.Explanation(values=sv, data=fv, feature_names=feature_names)
    shap.plots.beeswarm(expl, max_display=len(feature_names), show=False)
    fig = plt.gcf(); ax = plt.gca()
    ax.set_title(title, fontsize=FS["subtitle"])
    ax.set_xlabel(f"SHAP value (impact on {decision_label})", fontsize=FS["axis"])
    ax.tick_params(labelsize=FS["tick"])
    for _cb_ax in fig.axes[1:]:  # shap beeswarm colorbar ("Feature value")
        _cb_ax.tick_params(labelsize=FS["cbar_tick"])
        if _cb_ax.get_ylabel():
            _cb_ax.yaxis.label.set_size(FS["cbar_label"])
    plt.tight_layout()
    save_figure(fig, Path(str(out_path).rsplit(".", 1)[0]), width_class="intermediate")
    plt.close()
    print(f"    Saved: {out_path} (standardized)", flush=True)


def plot_corr_heatmap(corr_df, title, out_path):
    n_rows, n_cols = corr_df.shape
    fig, ax = plt.subplots(figsize=(max(10, n_cols * 0.30), max(3, n_rows * 0.45)))
    sns.heatmap(
        corr_df.values, ax=ax,
        cmap="viridis", vmin=0, vmax=1,
        xticklabels=corr_df.columns, yticklabels=corr_df.index,
        cbar_kws={"label": "|Spearman ρ|", "shrink": 0.7},
        linewidths=0.2, linecolor="#eeeeee",
    )
    for i in range(n_rows):
        for j in range(n_cols):
            v = corr_df.iloc[i, j]
            if abs(v) >= 0.5:
                ax.text(j + 0.5, i + 0.5, f"{v:.2f}",
                        ha="center", va="center", color="white", fontsize=FS["cell"])
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=FS["tick"])
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=FS["tick"])
    format_colorbar(ax.collections[0].colorbar)
    ax.set_title(title, fontsize=FS["subtitle"], pad=10)
    plt.tight_layout()
    save_figure(fig, Path(str(out_path).rsplit(".", 1)[0]), width_class="one_col")
    plt.close()
    print(f"    Saved: {out_path}", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--top-n", type=int, default=TOP_N_PCS)
    ap.add_argument("--bg-k", type=int, default=BACKGROUND_K)
    ap.add_argument("--shap-nsamples", type=int, default=SHAP_NSAMPLES)
    ap.add_argument("--max-test", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Seed: {args.seed}", flush=True)
    print(f"Output dir: {args.out_dir}", flush=True)
    print(f"KernelSHAP: bg_k={args.bg_k}, nsamples={args.shap_nsamples}, "
          f"max_test={args.max_test}", flush=True)
    print(f"Target: decision_function (OvR) column for bindcraft "
          f"— uses raw SVC scores, no Platt", flush=True)

    pca, clf, bc_idx = load_natfilter(args.seed)
    print(f"  Bundle: PCA n_components={pca.n_components_}, clf={type(clf).__name__}, "
          f"bc_idx={bc_idx}", flush=True)

    df_test = load_test(args.seed)
    print(f"  Test sequences (source ∈ {SRC_SUBSET}): {len(df_test)}", flush=True)
    if args.max_test is not None and len(df_test) > args.max_test:
        df_test = df_test.sample(n=args.max_test, random_state=RNG_SEED).reset_index(drop=True)
        print(f"  Subsampled to {len(df_test)} for prototyping", flush=True)

    emb_cols = [f"column_{i}" for i in range(960)]
    X_emb = df_test[emb_cols].values
    X_pc  = pca.transform(X_emb)
    print(f"  PC scores shape: {X_pc.shape}", flush=True)

    # decision_function path: SHAP target is the bindcraft column of OvR scores
    decision_fn = lambda X: clf.decision_function(X)[:, bc_idx]

    print(f"  Sanity check: decision_function on first 3 test sequences: "
          f"{decision_fn(X_pc[:3])}", flush=True)

    print(f"  Building KernelSHAP background (kmeans, k={args.bg_k}) ...", flush=True)
    bg = shap.kmeans(X_pc, args.bg_k)

    print(f"  Running KernelSHAP (nsamples={args.shap_nsamples}) ...", flush=True)
    t0 = time.perf_counter()
    explainer = shap.KernelExplainer(decision_fn, bg)
    shap_values = explainer.shap_values(X_pc, nsamples=args.shap_nsamples, silent=True)
    t_elapsed = time.perf_counter() - t0
    print(f"  KernelSHAP done in {t_elapsed:.1f}s "
          f"({t_elapsed/len(X_pc)*1000:.1f}ms / sequence)", flush=True)

    assert shap_values.ndim == 2 and shap_values.shape == X_pc.shape, \
        f"Unexpected SHAP output shape: {shap_values.shape} vs X_pc {X_pc.shape}"

    # PC ranking
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(mean_abs_shap)[::-1][:args.top_n]
    print(f"  Top {args.top_n} PCs by mean |SHAP|: {list(top_idx)}", flush=True)

    importance_df = pd.DataFrame({
        "pc": [f"PC{i}" for i in range(pca.n_components_)],
        "pc_index": np.arange(pca.n_components_),
        "mean_abs_shap": mean_abs_shap,
        "mean_shap": shap_values.mean(axis=0),
        "pca_explained_variance_ratio": pca.explained_variance_ratio_,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    importance_df.to_csv(args.out_dir / "pc_importance.csv", index=False)
    print(f"  Saved: {args.out_dir / 'pc_importance.csv'}", flush=True)

    plot_shap_beeswarm(
        shap_values, X_pc, list(top_idx),
        decision_label="decision_function[bindcraft]",
        title=f"NatFilter (decision_function) — top {args.top_n} PCs by mean |SHAP|",
        out_path=args.out_dir / "shap_beeswarm_top10_PCs.png",
    )

    print(f"  Computing physicochemical metrics ...", flush=True)
    df_metrics = compute_metrics(df_test[["ID", "sequence"]].copy(), seq_col="sequence")

    rows = []
    for pc_i in top_idx:
        pc_vals = X_pc[:, pc_i]
        for metric in METRIC_COLS:
            if metric not in df_metrics.columns:
                continue
            mvals = df_metrics[metric].values
            mask = np.isfinite(pc_vals) & np.isfinite(mvals)
            if mask.sum() < 10:
                rho, p = np.nan, np.nan
            else:
                rho, p = spearmanr(pc_vals[mask], mvals[mask])
            rows.append({
                "pc": f"PC{pc_i}", "pc_index": int(pc_i),
                "metric": metric, "spearman_rho": rho, "abs_rho": abs(rho), "p_value": p,
            })
    corr_long = pd.DataFrame(rows)
    corr_long.to_csv(args.out_dir / "pc_property_correlations.csv", index=False)
    print(f"  Saved: {args.out_dir / 'pc_property_correlations.csv'}", flush=True)

    pc_order = [f"PC{i}" for i in top_idx]
    pivot = corr_long.pivot(index="pc", columns="metric", values="abs_rho")
    pivot = pivot.reindex(index=pc_order)
    metric_order = pivot.max(axis=0).sort_values(ascending=False).index.tolist()
    pivot = pivot[metric_order]

    plot_corr_heatmap(
        pivot,
        title=f"NatFilter (decision_function) — |Spearman ρ| between top {args.top_n} PCs "
              f"and {len(METRIC_COLS)} properties",
        out_path=args.out_dir / "pc_property_heatmap.png",
    )

    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
