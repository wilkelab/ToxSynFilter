"""
PropertyAnalysis/09_shap_pc_property_analysis.py

SHAP + PC×property correlation analysis for BC ToxFilter, META ToxFilter and
NatFilter. Defaults to representative seed 5132030; --seed accepts multiple seeds.
For the published BC analysis, pass --shap-nsamples 700 explicitly (default: 100).

For each filter:
  1. Load the trained pkl bundle. Separate PCA + classifier.
  2. Load test sequences (filtered per-filter; see below) from the seed's
     Test_combined.csv split. Use its precomputed ESMC embeddings (column_0..959).
  3. Apply the bundle's PCA to obtain PC scores (the classifier's input space).
  4. Run KernelSHAP on classifier.predict_proba (P(toxic) for BC/META; P(bindcraft)
     for NatFilter via bc_idx), or decision_function when requested and supported.
  5. Rank PCs by mean |SHAP|, take top-10.
  6. Compute physicochemical metrics on the same test sequences.
  7. Compute Spearman |rho| between top-10 PCs and the 47 deduplicated metrics.
  8. Save: SHAP beeswarm, |rho| heatmap, top-PC importance CSV, PC-prop corr CSV.

Test populations come from the requested seed: BindCraft for BC, metagenomic for
META, and their union for NAT (UniRef excluded). --max-test optionally subsamples.

The supplemental collector uses seed 5132030 BC probability beeswarm and NAT_dscore
decision-score beeswarm. Run 09c_regenerate_heatmaps.py for their collected signed
top-10-by-10 heatmaps; this script also writes an uncollected full |rho| heatmap.

Usage:
    python PropertyAnalysis/09_shap_pc_property_analysis.py
    python PropertyAnalysis/09_shap_pc_property_analysis.py --filters BC
    python PropertyAnalysis/09_shap_pc_property_analysis.py --seed 5132028 --shap-nsamples 200

Notes:
  - KernelSHAP scales poorly. For ~6000 sequences × 300 PCs, expect ~30-60 min CPU.
  - For prototyping, use --max-test N to subsample test sequences.
  - Background dataset for KernelSHAP: k-means cluster centers of the test PCs
    (shap.kmeans), default k=50.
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
from figures.figure_style import apply_style, FS, WIDTHS, format_colorbar, save_figure  # noqa: E402
from data_paths import splits_dir  # noqa: E402

apply_style()
from PropertyAnalysis._metrics_lib import METRIC_COLS, compute_metrics

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_SEED      = 5132030   # representative (median) seed for the mfix0611 run
MODELS_ROOT       = _REPO / "models" / "mfix0611"
OUTPUT_DIR        = Path(__file__).resolve().parent / "outputs_shap_pc_property_0611"

# Bundle values are glob patterns because the selected PCA dimension can vary by
# seed and head; resolve the actual filename at load rather than assuming a winner.
# decision_label      — axis/title text when the SHAP target is predict_proba
# decision_label_df   — ...and when it is decision_function (--svm-decision-function).
#                       These are DIFFERENT quantities: decision_function returns a raw
#                       decision score, not a probability, so reusing the "P(...)" label
#                       mislabels the panel. make_decision_fn() returns the matching
#                       label alongside the function so the two cannot drift apart.
FILTER_CONFIG = {
    "BC":   {
        "bundle":  "AP-based_BC/toxfilter_bc_pca*_oof.pkl",
        "src_class_subset": ["bindcraft"],
        "decision": "binary",                # binary toxicity
        "decision_label": "P(toxic)",
        "decision_label_df": "decision_function (toxic margin)",
    },
    "META": {
        "bundle":  "AP-based_META/toxfilter_meta_pca*_oof.pkl",
        "src_class_subset": ["metagenomic"],
        "decision": "binary",
        "decision_label": "P(toxic)",
        "decision_label_df": "decision_function (toxic margin)",
    },
    "NAT":  {
        "bundle":  "natfilter_pca20.pkl",
        "src_class_subset": ["bindcraft", "metagenomic"],   # uniref excluded
        "decision": "multiclass_bindcraft",  # P(bindcraft) via bc_idx
        "decision_label": "P(bindcraft)",
        # Wording kept identical to the retired 09b so the NAT panel regenerates
        # byte-comparably against outputs_shap_pc_property_0611/*/NAT_dscore/.
        "decision_label_df": "decision_function[bindcraft]",
    },
}

TOP_N_PCS         = 10
BACKGROUND_K      = 50      # kmeans clusters for KernelSHAP background
SHAP_NSAMPLES     = 100     # KernelSHAP perturbation samples per explanation.
                            # Rule of thumb: >= 2*n_features for stability.
                            # ToxFilter has 300 PCs; nsamples=50 produced unstable
                            # huge-magnitude SHAP values, 700 stabilizes.
RNG_SEED          = 0


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------

def load_bundle(filter_name: str, seed: int):
    import glob as _glob
    cfg = FILTER_CONFIG[filter_name]
    pattern = str(MODELS_ROOT / f"seed_{seed}" / cfg["bundle"])
    matches = sorted(_glob.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly 1 bundle for {filter_name} seed {seed} at {pattern}, "
            f"got {len(matches)}: {matches}")
    path = matches[0]
    bundle = pickle.load(open(path, "rb"))

    # Extract PCA + classifier into a uniform interface
    if filter_name == "NAT":
        pca, clf = bundle["pca"], bundle["clf"]
        bc_idx = int(bundle["bc_idx"])
        return pca, clf, {"bc_idx": bc_idx, "classes": bundle["classes"]}
    else:
        pipe = bundle["pipeline"]
        pca = pipe.named_steps["pca"]
        clf = pipe.named_steps["clf"]
        return pca, clf, {}


def load_test(seed: int, src_class_subset: list[str]) -> pd.DataFrame:
    """Load test sequences (with embeddings, labels, source_class) from the split.

    Read the split, NOT 03's test_combined_all_predictions.csv. That file is an
    output of a sibling analysis which happened to forward the embeddings verbatim
    from this same CSV; 03 stopped emitting them (ce95042) and the implicit
    dependency broke. Nothing here reads a prediction column — only source_class,
    the embeddings, ID and sequence — so the split is the correct upstream source,
    and it is the same file 03 itself reads and the bundles were trained on.
    """
    path = splits_dir(seed) / "Test_combined.csv"
    df = pd.read_csv(path)
    df = df[df["source_class"].isin(src_class_subset)].reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Decision function adapters
# ---------------------------------------------------------------------------

def make_decision_fn(clf, cfg: dict, extras: dict, use_decision_function: bool = False):
    """Return (fn, label): fn maps pc_scores -> 1D decision values for SHAP, and
    label is the axis text describing exactly what fn returns.

    They are returned together on purpose. The label is not cosmetic: predict_proba
    yields a probability and decision_function yields an uncalibrated score
    (SVM margin or LogisticRegression log-odds), so the target needs its own label.

    use_decision_function selects clf.decision_function whenever available, including
    LogisticRegression. For SVC, predict_proba applies calibration learned during fit;
    it does not rerun Platt cross-validation at prediction time. Changing the explained
    score can change SHAP values, mean-|SHAP| rankings and the selected top PCs.
    PC-property Spearman correlations for a fixed PC and population do not depend on
    the SHAP target. Classifiers without decision_function (e.g. MLP) fall back to
    predict_proba, including its label.
    """
    decision = cfg["decision"]
    can_df = use_decision_function and hasattr(clf, "decision_function")
    label = cfg["decision_label_df"] if can_df else cfg["decision_label"]
    if decision == "binary":
        if can_df:
            # Binary decision_function returns a 1D (n,) score (SVC or LogReg).
            return (lambda X: np.asarray(clf.decision_function(X)).ravel()), label
        return (lambda X: clf.predict_proba(X)[:, 1]), label
    elif decision == "multiclass_bindcraft":
        idx = extras["bc_idx"]
        if can_df:
            # ovr decision_function returns (n, n_classes); take the bindcraft column
            return (lambda X: clf.decision_function(X)[:, idx]), label
        return (lambda X: clf.predict_proba(X)[:, idx]), label
    raise ValueError(decision)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_shap_beeswarm(shap_values: np.ndarray, pc_scores: np.ndarray,
                       pc_indices: list[int], decision_label: str,
                       title: str, out_path: Path):
    """SHAP beeswarm for top-N PCs.

    shap_values: (n_samples, n_features) — only columns in pc_indices are plotted
    pc_scores:   (n_samples, n_features) — same shape
    pc_indices:  PC indices to plot (e.g. [3, 7, 12, ...])
    """
    feature_names = [f"PC{i}" for i in pc_indices]
    sv = shap_values[:, pc_indices]
    fv = pc_scores[:, pc_indices]

    # Order rows by mean |SHAP| (already passed in that order via pc_indices)
    expl = shap.Explanation(
        values=sv, data=fv, feature_names=feature_names,
    )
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
    print(f"    Saved: {out_path} (standardized)")


# PC-vs-property heatmap is 10 PCs x 47 properties -- far wider than one_col can carry.
HEATMAP_WIDTH_CLASS = "two_col"


def plot_corr_heatmap(corr_df: pd.DataFrame, title: str, out_path: Path):
    """Heatmap of |Spearman rho| (rows = PCs, cols = properties)."""
    n_rows, n_cols = corr_df.shape
    # Author at the FINAL width so save_figure's uniform rescale is ~1x.
    # save_figure scales the canvas but text point sizes are absolute, so authoring at
    # max(10, n_cols*0.30) -- 14.1 in for the real 10x47 matrix -- and then rescaling to
    # one_col (3.425 in) shrank the canvas 4.1x while leaving 8 pt text at 8 pt. The 47
    # property labels would collide into an unreadable band. This full matrix uses
    # two_col; the collector takes the separate top-10-by-10 render produced by 09c.
    _w_in = WIDTHS[HEATMAP_WIDTH_CLASS]
    fig, ax = plt.subplots(figsize=(_w_in, max(2.8, n_rows * 0.28 + 1.5)))
    sns.heatmap(
        corr_df.values, ax=ax,
        cmap="viridis", vmin=0, vmax=1,
        xticklabels=corr_df.columns, yticklabels=corr_df.index,
        cbar_kws={"label": "|Spearman ρ|", "shrink": 0.7},
        linewidths=0.2, linecolor="#eeeeee",
    )
    # Annotate cells with |rho| >= 0.5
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
    save_figure(fig, Path(str(out_path).rsplit(".", 1)[0]), width_class=HEATMAP_WIDTH_CLASS)
    plt.close()
    print(f"    Saved: {out_path}")


# ---------------------------------------------------------------------------
# Per-filter analysis
# ---------------------------------------------------------------------------

def analyze_filter(filter_name: str, seed: int, out_root: Path,
                   top_n: int, bg_k: int, shap_nsamples: int,
                   max_test: int | None = None,
                   use_decision_function: bool = False):
    cfg = FILTER_CONFIG[filter_name]
    print(f"\n{'='*60}\nFilter: {filter_name}\n{'='*60}")

    # 1. Load model
    pca, clf, extras = load_bundle(filter_name, seed)
    print(f"  Bundle: PCA n_components={pca.n_components_}, clf={type(clf).__name__}")

    # SHAP over decision_function explains a different quantity than SHAP over
    # predict_proba, so the two runs must not share an output directory -- otherwise a
    # --svm-decision-function run silently overwrites the predict_proba panels.
    #
    # The suffix keys off what ACTUALLY ran, not off the flag: make_decision_fn() ignores
    # --svm-decision-function for a classifier with no decision_function, and a run
    # that quietly fell back to predict_proba must not be labelled _dscore.
    #
    # The supplemental collector reads BC/ for probability-target figures and
    # NAT_dscore/ for decision-score figures. Pass --svm-decision-function for the
    # published NAT analysis; 09c uses those same directories for signed heatmaps.
    used_decision_function = use_decision_function and hasattr(clf, "decision_function")
    out_name = f"{filter_name}_dscore" if used_decision_function else filter_name
    out_dir = out_root / f"seed_{seed}" / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Output subdir: {out_name}")

    # 2. Load test data
    df_test = load_test(seed, cfg["src_class_subset"])
    print(f"  Test sequences (source ∈ {cfg['src_class_subset']}): {len(df_test)}")
    if max_test is not None and len(df_test) > max_test:
        df_test = df_test.sample(n=max_test, random_state=RNG_SEED).reset_index(drop=True)
        print(f"  Subsampled to {len(df_test)} for prototyping")

    # 3. Apply PCA
    emb_cols = [f"column_{i}" for i in range(960)]
    X_emb = df_test[emb_cols].values
    X_pc  = pca.transform(X_emb)
    print(f"  PC scores shape: {X_pc.shape}")

    # 4. Run KernelSHAP
    decision_fn, decision_label = make_decision_fn(
        clf, cfg, extras, use_decision_function=use_decision_function)
    if used_decision_function:
        print(f"  Using decision_function (margin) instead of predict_proba — fast path")
    print(f"  SHAP target: {decision_label}")
    print(f"  Building KernelSHAP background (kmeans, k={bg_k}) ...")
    bg = shap.kmeans(X_pc, bg_k)
    print(f"  Running KernelSHAP (nsamples={shap_nsamples}) ...")
    t0 = time.perf_counter()
    explainer = shap.KernelExplainer(decision_fn, bg)
    shap_values = explainer.shap_values(X_pc, nsamples=shap_nsamples, silent=False)
    t_elapsed = time.perf_counter() - t0
    print(f"  KernelSHAP done in {t_elapsed:.1f}s "
          f"({t_elapsed/len(X_pc)*1000:.1f}ms / sequence)")

    # 5. Rank PCs by mean |SHAP|
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(mean_abs_shap)[::-1][:top_n]
    print(f"  Top {top_n} PCs by mean |SHAP|: {list(top_idx)}")

    importance_df = pd.DataFrame({
        "pc": [f"PC{i}" for i in range(pca.n_components_)],
        "pc_index": np.arange(pca.n_components_),
        "mean_abs_shap": mean_abs_shap,
        "mean_shap": shap_values.mean(axis=0),
        "pca_explained_variance_ratio": pca.explained_variance_ratio_,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    importance_df.to_csv(out_dir / "pc_importance.csv", index=False)
    print(f"  Saved: {out_dir / 'pc_importance.csv'}")

    # 6. SHAP beeswarm for top-N PCs
    plot_shap_beeswarm(
        shap_values, X_pc, list(top_idx), decision_label,
        title=f"{filter_name} ToxFilter — top {top_n} PCs by mean |SHAP|"
              if filter_name != "NAT" else
              f"NatFilter — {decision_label} — top {top_n} PCs by mean |SHAP|",
        out_path=out_dir / "shap_beeswarm_top10_PCs.png",
    )

    # 7. Compute physicochemical metrics
    print(f"  Computing physicochemical metrics ...")
    df_metrics = compute_metrics(df_test[["ID", "sequence"]].copy(), seq_col="sequence")

    # 8. Spearman rho per (top-PC × property)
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
    corr_long.to_csv(out_dir / "pc_property_correlations.csv", index=False)
    print(f"  Saved: {out_dir / 'pc_property_correlations.csv'}")

    # 9. Heatmap of |rho| (top-PC rows × all metrics cols, sorted by max |rho|)
    pc_order = [f"PC{i}" for i in top_idx]
    pivot = corr_long.pivot(index="pc", columns="metric", values="abs_rho")
    pivot = pivot.reindex(index=pc_order)

    # Order metric columns by max |rho| across the top PCs (most informative left)
    metric_order = pivot.max(axis=0).sort_values(ascending=False).index.tolist()
    pivot = pivot[metric_order]

    plot_corr_heatmap(
        pivot,
        title=f"{filter_name} — |Spearman ρ| between top {top_n} PCs and {len(METRIC_COLS)} properties",
        out_path=out_dir / "pc_property_heatmap.png",
    )

    print(f"  Done: {filter_name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, nargs="+", default=[DEFAULT_SEED])
    ap.add_argument("--filters", nargs="+", default=["BC", "META", "NAT"],
                    choices=["BC", "META", "NAT"])
    ap.add_argument("--top-n", type=int, default=TOP_N_PCS)
    ap.add_argument("--bg-k", type=int, default=BACKGROUND_K)
    ap.add_argument("--shap-nsamples", type=int, default=SHAP_NSAMPLES)
    ap.add_argument("--max-test", type=int, default=None,
                    help="Subsample test set for prototyping (default: full).")
    ap.add_argument("--out-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--svm-decision-function", action="store_true",
                    help="Explain decision_function scores instead of probabilities when supported "
                         "(including SVM and LogisticRegression); otherwise use predict_proba. "
                         "This changes the SHAP target and may change PC rankings; writes _dscore.")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Seeds: {args.seed}")
    print(f"Filters: {args.filters}")
    print(f"Output dir: {args.out_dir}")
    print(f"KernelSHAP: bg_k={args.bg_k}, nsamples={args.shap_nsamples}, max_test={args.max_test}")

    for seed in args.seed:
        for filt in args.filters:
            analyze_filter(
                filt, seed, args.out_dir,
                top_n=args.top_n, bg_k=args.bg_k,
                shap_nsamples=args.shap_nsamples,
                max_test=args.max_test,
                use_decision_function=args.svm_decision_function,
            )

    print("\nAll done.")


if __name__ == "__main__":
    main()
