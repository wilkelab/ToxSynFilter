"""
holdoutDoubleFilter/04_combined_inference.py

Runs all three saved models on Test_combined.csv and identifies sequences that
pass the double filter (predicted nontoxic AND predicted metagenomic).

NatFilter is 3-class: 0=bindcraft / 1=metagenomic / 2=uniref

Two natfilter decision modes are evaluated and saved to separate directories:
  Standard   — argmax of predicted probabilities              → OUTPUT_DIR
  Thresholded — ratio threshold (Option B):                   → OUTPUT_DIR_THRESH
                  if argmax==bindcraft AND
                  P(meta)/(P(meta)+P(bc)) >= NAT_THRESHOLD
                  → override to metagenomic
                  (uniref predictions are never overridden)

ToxFilter metrics and per-source confusion matrices are run once (unaffected
by the natfilter decision mode).

Usage:
    python 04_combined_inference.py
    python 04_combined_inference.py --splits-dir /path/to/splits
"""

# ==================== CONFIGURATION ====================
SPLITS_DIR        = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_GSAF_0501"
MODELS_DIR  = "/home/dhc837/ToxicityFilter/models/holdoutDoubleFilter_pca50_downsampled_precision"
OUTPUT_DIR  = "/stor/home/dhc837/ToxicityFilter/holdoutDoubleFilter/outputs_combined_inference_GSAF_prec"
OUTPUT_DIR_THRESH  = "/stor/home/dhc837/ToxicityFilter/holdoutDoubleFilter/outputs_combined_inference_GSAF_thresh0.15_prec"
T2_BINDCRAFT_CSV  = "/home/dhc837/ToxicityFilter/data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv"
T2_META_CSV       = "/home/dhc837/ToxicityFilter/data/T2_M1_vs_M2_DESeq2_shrunken_30k.csv"
N_PCA             = 50
N_PCA_NAT         = 20
N_EMBED_DIMS      = 960
NAT_THRESHOLD     = 0.15   # ratio threshold for natfilter (see above)
BC_TOX_THRESHOLD  = 0.70   # P(toxic) threshold for BC-trained ToxFilter
# =======================================================

import os
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib_venn import venn2, venn2_circles

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import (TOXIC, NONTOXIC, NATURAL, GENERATED,
                    NATURALNESS_CM_LOW, NATURALNESS_CM_HIGH)

import argparse
import numpy as np
import pandas as pd
import polars as pl
import plotnine as pln
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, matthews_corrcoef, precision_score, recall_score,
)

_parser = argparse.ArgumentParser(description="Run combined double-filter inference")
_parser.add_argument('--splits-dir',        default=SPLITS_DIR)
_parser.add_argument('--models-dir',        default=MODELS_DIR)
_parser.add_argument('--output-dir',        default=OUTPUT_DIR)
_parser.add_argument('--output-dir-thresh', default=OUTPUT_DIR_THRESH)
_parser.add_argument('--nat-threshold',     type=float, default=NAT_THRESHOLD)
_parser.add_argument('--bc-tox-threshold',  type=float, default=BC_TOX_THRESHOLD)
_args, _ = _parser.parse_known_args()
SPLITS_DIR        = _args.splits_dir
MODELS_DIR        = _args.models_dir
OUTPUT_DIR        = _args.output_dir
OUTPUT_DIR_THRESH = _args.output_dir_thresh
NAT_THRESHOLD     = _args.nat_threshold
BC_TOX_THRESHOLD  = _args.bc_tox_threshold

for d in [OUTPUT_DIR, OUTPUT_DIR_THRESH]:
    os.makedirs(d, exist_ok=True)

feature_cols = [f'column_{i}' for i in range(N_EMBED_DIMS)]

NAT_CLASSES        = ["bindcraft", "metagenomic", "uniref"]
NAT_DISPLAY_LABELS = ["BindCraft Designed", "Metagenomically mined", "UniRef50"]
NAT_LABEL_MAP      = {cls: i for i, cls in enumerate(NAT_CLASSES)}
NAT_IDX_TO_STR     = {i: cls for i, cls in enumerate(NAT_CLASSES)}
META_IDX           = NAT_CLASSES.index("metagenomic")
BC_IDX             = NAT_CLASSES.index("bindcraft")


def apply_ratio_threshold(proba: np.ndarray, base_pred: np.ndarray,
                           threshold: float) -> np.ndarray:
    """Option B: only overrides bindcraft→metagenomic when ratio >= threshold."""
    ratio = proba[:, META_IDX] / (proba[:, META_IDX] + proba[:, BC_IDX] + 1e-12)
    return np.where((base_pred == BC_IDX) & (ratio >= threshold), META_IDX, base_pred)


def save_venn_diagram(n_nontox, n_natural, n_both,
                      n_bc_in_both, n_nat_in_both, title, fname):
    n_nontox_only  = n_nontox  - n_both
    n_natural_only = n_natural - n_both

    fig, ax = plt.subplots(figsize=(7, 5))
    v = venn2(subsets=(n_nontox_only, n_natural_only, n_both),
              set_labels=('Non-toxic', 'Metagenomic'),
              set_colors=(NONTOXIC, NATURAL), alpha=0.55, ax=ax)

    # Style circles outline
    venn2_circles(subsets=(n_nontox_only, n_natural_only, n_both),
                  linewidth=1.0, color='#888888', ax=ax)

    # Replace default subset labels with bold counts
    for patch_id, count in [('10', n_nontox_only), ('01', n_natural_only), ('11', n_both)]:
        lbl = v.get_label_by_id(patch_id)
        if lbl is not None:
            lbl.set_text(str(count))
            lbl.set_fontsize(16)
            lbl.set_fontweight('bold')

    # Add breakdown annotation in intersection if needed
    if n_nat_in_both > 0:
        inter_lbl = v.get_label_by_id('11')
        if inter_lbl is not None:
            x, y = inter_lbl.get_position()
            ax.text(x, y - 0.06,
                    f'{n_bc_in_both} bindcraft\n{n_nat_in_both} metagenomic',
                    ha='center', va='center', fontsize=8, color='#333333')

    ax.set_title(title, fontsize=12, pad=10)
    plt.tight_layout()
    plt.savefig(fname, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {fname}")


def _misclassified_tox_plot(df, tox_label_col, title, fname, out_dir):
    """Stacked bar: x=predicted tox, fill=actual tox category (or unlabeled)."""
    n_total = len(df)
    if n_total == 0:
        print(f"  Skipped (empty group): {fname}")
        return
    df2 = df.with_columns(
        pl.when(pl.col("label").is_null())
          .then(pl.lit("unlabeled"))
          .when(pl.col("label") == 0)
          .then(pl.lit("nontoxic (actual)"))
          .otherwise(pl.lit("toxic (actual)"))
          .alias("actual_tox_label")
    )
    counts = (
        df2.group_by([tox_label_col, "actual_tox_label"])
           .agg(pl.len().alias("n"))
           .to_pandas()
    )
    actual_order  = ["nontoxic (actual)", "toxic (actual)", "unlabeled"]
    actual_colors = {
        "nontoxic (actual)": NONTOXIC,
        "toxic (actual)":    TOXIC,
        "unlabeled":         "#BBBBBB",
    }
    (
        pln.ggplot(counts, pln.aes(x=tox_label_col, y="n", fill="actual_tox_label"))
        + pln.geom_bar(stat="identity", position="stack", color="white", size=0.3)
        + pln.scale_fill_manual(values=actual_colors, limits=actual_order)
        + pln.labs(x="Predicted Toxicity", y="Count", fill="Actual Toxicity",
                   title=f"{title}\n(n={n_total})")
        + pln.theme_minimal()
        + pln.theme(figure_size=(5, 4))
    ).save(os.path.join(out_dir, fname), dpi=300)
    print(f"  Saved: {fname}")


def _groupb_tox_ratio_plot(group_b_df, nontox_bc_bindcraft_df, out_dir, fname):
    """Proportional stacked bar: Group B vs nontoxic-but-bindcraft-predicted, by actual toxicity."""
    n_b   = len(group_b_df)
    n_bc  = len(nontox_bc_bindcraft_df)
    lbl_b  = f"Group B\nnontoxic + natural\n(n={n_b})"
    lbl_bc = f"Nontoxic BC-tox\nbindcraft-predicted\n(n={n_bc})"

    def annotate_tox(df, lbl):
        return df.with_columns([
            pl.when(pl.col("label").is_null())
              .then(pl.lit("unlabeled"))
              .when(pl.col("label") == 0)
              .then(pl.lit("nontoxic (actual)"))
              .otherwise(pl.lit("toxic (actual)"))
              .alias("actual_tox_label"),
            pl.lit(lbl).alias("group"),
        ])

    combined = pl.concat([
        annotate_tox(group_b_df, lbl_b),
        annotate_tox(nontox_bc_bindcraft_df, lbl_bc),
    ])
    if len(combined) == 0:
        return

    counts  = combined.group_by(["group", "actual_tox_label"]).agg(pl.len().alias("n"))
    totals  = combined.group_by("group").agg(pl.len().alias("total"))
    plot_df = (
        counts.join(totals, on="group")
        .with_columns((pl.col("n") / pl.col("total")).alias("proportion"))
        .to_pandas()
    )

    actual_order  = ["nontoxic (actual)", "toxic (actual)", "unlabeled"]
    actual_colors = {"nontoxic (actual)": NONTOXIC, "toxic (actual)": TOXIC, "unlabeled": "#BBBBBB"}

    (
        pln.ggplot(plot_df, pln.aes(x="group", y="proportion", fill="actual_tox_label"))
        + pln.geom_bar(stat="identity", position="stack", color="white", size=0.3)
        + pln.scale_fill_manual(values=actual_colors, limits=actual_order)
        + pln.scale_x_discrete(limits=[lbl_b, lbl_bc])
        + pln.labs(x="", y="Proportion", fill="Actual Toxicity",
                   title="BC-ToxFilter Nontoxic:\nPass vs Fail NatFilter (actual toxicity)")
        + pln.theme_minimal()
        + pln.theme(figure_size=(6, 4))
    ).save(os.path.join(out_dir, fname), dpi=300)
    print(f"  Saved: {fname}")


def nat_cm_plot(y_true, y_pred, out_dir):
    nat_cm     = confusion_matrix(y_true, y_pred, labels=list(range(len(NAT_CLASSES))))
    nat_cm_pct = nat_cm / nat_cm.sum(axis=1, keepdims=True) * 100
    rows = []
    for i, actual in enumerate(NAT_DISPLAY_LABELS):
        for j, predicted in enumerate(NAT_DISPLAY_LABELS):
            count = int(nat_cm[i, j]); pct = float(nat_cm_pct[i, j])
            rows.append({'actual': actual, 'predicted': predicted,
                         'count': count, 'percentage': pct,
                         'text_color': 'white' if pct > 50 else 'black',
                         'count_label': str(count), 'pct_label': f'({pct:.1f}%)'})
    (
        pln.ggplot(pl.DataFrame(rows), pln.aes(x='predicted', y='actual', fill='percentage'))
        + pln.geom_tile(color='#888888', size=1.0)
        + pln.geom_text(pln.aes(label='count_label', color='text_color'), size=14)
        + pln.geom_text(pln.aes(label='pct_label',   color='text_color'), size=9, nudge_y=-0.18)
        + pln.scale_color_identity()
        + pln.scale_fill_gradient(low=NATURALNESS_CM_LOW, high=NATURALNESS_CM_HIGH)
        + pln.scale_x_discrete(limits=NAT_DISPLAY_LABELS)
        + pln.scale_y_discrete(limits=list(reversed(NAT_DISPLAY_LABELS)))
        + pln.labs(x='Predicted', y='Actual', fill='%')
        + pln.coord_fixed(ratio=1)
        + pln.theme_minimal()
        + pln.theme(figure_size=(6, 5),
                    axis_text_x=pln.element_text(angle=35, hjust=1),
                    legend_background=pln.element_rect(color='#888888', size=0.8))
    ).save(os.path.join(out_dir, "confusion_matrix_natfilter.png"), dpi=300)
    print(f"  Saved: confusion_matrix_natfilter.png")


def run_natfilter_analysis(test_df, pred_nat, pred_tox_nat, pred_tox_bc,
                           y_nat_true_all, out_dir, tag, t2_data=None):
    """Full natfilter-dependent analysis: metrics, CM, double-filter, venn, cross-ref, summary."""

    pred_nat_pass_strict  = (pred_nat == META_IDX)
    pred_nat_pass_lenient = (pred_nat != BC_IDX)

    results = test_df.with_columns([
        pl.Series("pred_tox_natmodel",      pred_tox_nat.tolist()),
        pl.Series("pred_tox_bcmodel",       pred_tox_bc.tolist()),
        pl.Series("pred_nat",               pred_nat.tolist()),
        pl.Series("pred_nat_str",           [NAT_IDX_TO_STR[p] for p in pred_nat]),
        pl.Series("pred_tox_nat_label",     ["nontoxic" if p == 0 else "toxic" for p in pred_tox_nat]),
        pl.Series("pred_tox_bc_label",      ["nontoxic" if p == 0 else "toxic" for p in pred_tox_bc]),
        pl.Series("natfilter_pass_strict",  pred_nat_pass_strict.tolist()),
        pl.Series("natfilter_pass_lenient", pred_nat_pass_lenient.tolist()),
    ])
    results.write_csv(os.path.join(out_dir, "test_combined_all_predictions.csv"))

    # NatFilter metrics
    nat_acc  = accuracy_score(y_nat_true_all, pred_nat)
    nat_prec = precision_score(y_nat_true_all, pred_nat, average='macro', zero_division=0)
    nat_rec  = recall_score(y_nat_true_all,   pred_nat, average='macro', zero_division=0)
    nat_f1   = f1_score(y_nat_true_all,       pred_nat, average='macro', zero_division=0)
    print(f"\n  NatFilter [{tag}]  acc={nat_acc:.2%}  "
          f"prec={nat_prec:.3f}  rec={nat_rec:.3f}  f1={nat_f1:.3f}")
    print(classification_report(y_nat_true_all, pred_nat, target_names=NAT_DISPLAY_LABELS))
    nat_cm_plot(y_nat_true_all, pred_nat, out_dir)

    # Double-filter groups
    group_a         = results.filter((pl.col("pred_tox_natmodel") == 0) & pl.col("natfilter_pass_strict"))
    group_a_lenient = results.filter((pl.col("pred_tox_natmodel") == 0) & pl.col("natfilter_pass_lenient"))
    group_b         = results.filter((pl.col("pred_tox_bcmodel")  == 0) & pl.col("natfilter_pass_strict"))
    group_b_lenient = results.filter((pl.col("pred_tox_bcmodel")  == 0) & pl.col("natfilter_pass_lenient"))
    nontox_bc_but_bc_nat = results.filter(
        (pl.col("pred_tox_bcmodel") == 0) & (pl.col("pred_nat_str") == "bindcraft")
    )

    for label, grp, fname in [
        ("Group A (meta-tox)", group_a, "double_filter_groupA_meta_tox_nat_filter.csv"),
        ("Group B (bc-tox)",   group_b, "double_filter_groupB_bc_tox_nat_filter.csv"),
    ]:
        print(f"\n  {label}: {len(grp):,} strict / {len(group_a_lenient if 'A' in label else group_b_lenient):,} lenient pass both filters")
        print(f"  source_class breakdown (strict):")
        print(grp['source_class'].value_counts())
        labeled = grp.filter(pl.col('label').is_not_null())
        if len(labeled):
            print(f"  Actual toxicity (labeled rows):")
            print(labeled['label'].value_counts())
        grp.write_csv(os.path.join(out_dir, fname))
        print(f"  Saved: {fname}")

    _groupb_tox_ratio_plot(
        group_b, nontox_bc_but_bc_nat, out_dir,
        "groupb_vs_nontox_bc_bindcraft.png",
    )

    group_ab = results.filter(
        (pl.col("pred_tox_natmodel") == 0) & (pl.col("pred_tox_bcmodel") == 0)
        & pl.col("natfilter_pass_strict")
    )
    group_ab.write_csv(os.path.join(out_dir, "double_filter_both_tox_agree.csv"))
    print(f"\n  Both tox agree + natfilt strict: {len(group_ab):,} sequences")
    print(group_ab['source_class'].value_counts())

    # Venn
    bc_results    = results.filter(pl.col("source_class") == "bindcraft")
    n_bc_nontoxic = bc_results.filter(pl.col("pred_tox_bcmodel") == 0).height
    n_bc_natural  = bc_results.filter(pl.col("natfilter_pass_strict")).height
    n_bc_both     = bc_results.filter(
        (pl.col("pred_tox_bcmodel") == 0) & pl.col("natfilter_pass_strict")
    ).height
    n_bc_total = len(bc_results)
    print(f"\n  Bindcraft false-negatives: nontoxic={n_bc_nontoxic}/{n_bc_total}  "
          f"meta={n_bc_natural}/{n_bc_total}  both={n_bc_both}/{n_bc_total}")
    save_venn_diagram(
        n_nontox=n_bc_nontoxic, n_natural=n_bc_natural, n_both=n_bc_both,
        n_bc_in_both=n_bc_both, n_nat_in_both=0,
        title=f"Bindcraft false negatives (n={n_bc_total})\nBC ToxFilter + NatFilter ({tag})",
        fname=os.path.join(out_dir, "venn_groupB_bindcraft_only.png"),
    )

    # Cross-reference with T2 DESeq2 data
    if t2_data is not None:
        for grp_label, group in [("GroupA", group_a), ("GroupB", group_b), ("BothAgree", group_ab)]:
            joined = group.join(t2_data, on="ID", how="inner")
            if len(joined) == 0:
                continue
            joined.write_csv(os.path.join(out_dir,
                f"double_filter_{grp_label}_t2_data.csv"))
            stat_cols = [c for c in ['source_class', 'ID', 'baseMean', 'log2FoldChange', 'padj']
                         if c in joined.columns]
            if stat_cols:
                print(f"\n  {grp_label} T2 data (n={len(joined)}):")
                print(joined.select(stat_cols).sort('log2FoldChange', descending=True).head(5))
                print(f"    By source_class: {joined['source_class'].value_counts()}")

    # ── Misclassified-by-NatFilter toxicity breakdown ─────────────────────────
    print(f"\n--- NatFilter misclassifications [{tag}] ---")

    pred_meta_act_bc = results.filter(
        (pl.col("pred_nat_str") == "metagenomic") & (pl.col("source_class") == "bindcraft")
    )
    pred_bc_act_meta = results.filter(
        (pl.col("pred_nat_str") == "bindcraft") & (pl.col("source_class") == "metagenomic")
    )

    print(f"\n  Pred-metagenomic / Actually-BindCraft: {len(pred_meta_act_bc):,}")
    if len(pred_meta_act_bc) > 0:
        print(f"    BC-ToxFilter predictions:\n{pred_meta_act_bc['pred_tox_bc_label'].value_counts()}")
        labeled_g1 = pred_meta_act_bc.filter(pl.col("label").is_not_null())
        if len(labeled_g1):
            print(f"    Actual toxicity (n={len(labeled_g1)} labeled):\n{labeled_g1['label'].value_counts()}")
    _misclassified_tox_plot(
        pred_meta_act_bc, "pred_tox_bc_label",
        "Pred-Metagenomic / Actually-BindCraft\n(BC-trained ToxFilter)",
        "misclassified_pred_meta_act_bc.png", out_dir,
    )

    print(f"\n  Pred-BindCraft / Actually-metagenomic: {len(pred_bc_act_meta):,}")
    if len(pred_bc_act_meta) > 0:
        print(f"    Meta-ToxFilter predictions:\n{pred_bc_act_meta['pred_tox_nat_label'].value_counts()}")
        labeled_g2 = pred_bc_act_meta.filter(pl.col("label").is_not_null())
        if len(labeled_g2):
            print(f"    Actual toxicity (n={len(labeled_g2)} labeled):\n{labeled_g2['label'].value_counts()}")
    _misclassified_tox_plot(
        pred_bc_act_meta, "pred_tox_nat_label",
        "Pred-BindCraft / Actually-Metagenomic\n(Meta-trained ToxFilter)",
        "misclassified_pred_bc_act_meta.png", out_dir,
    )

    # Summary
    total      = len(results)
    meta_count = results.filter(pl.col("source_class") == "metagenomic").height
    bc_count   = results.filter(pl.col("source_class") == "bindcraft").height
    uni_count  = results.filter(pl.col("source_class") == "uniref").height
    print(f"\n{'='*60}\nSUMMARY [{tag}]\n{'='*60}")
    for lbl, grp in [
        ("Group A strict",   group_a),
        ("Group A lenient",  group_a_lenient),
        ("Group B strict",   group_b),
        ("Group B lenient",  group_b_lenient),
        ("Both agree strict", group_ab),
    ]:
        n = len(grp)
        print(f"  {lbl:22s}  {n:>5,}  "
              f"bc:{grp.filter(pl.col('source_class')=='bindcraft').height}/{bc_count}  "
              f"meta:{grp.filter(pl.col('source_class')=='metagenomic').height}/{meta_count}  "
              f"uni:{grp.filter(pl.col('source_class')=='uniref').height}/{uni_count}")
    print(f"\n  Total: {total:,}  ({bc_count:,} bc / {meta_count:,} meta / {uni_count:,} uni)")
    print(f"  Outputs → {out_dir}")


def run_adaptive_routing_analysis(test_df, pred_nat, pred_tox_nat, pred_tox_bc, out_dir):
    """
    BindCraft test set only: route each sequence to the ToxFilter that matches
    its NatFilter-predicted class (meta-predicted → meta-trained ToxFilter;
    bindcraft- or uniref-predicted → bc-trained ToxFilter), then compare
    adaptive routing against each fixed ToxFilter on labeled rows.
    Uses argmax NatFilter predictions (standard, not thresholded).
    """
    bc_mask    = test_df['source_class'].to_numpy() == "bindcraft"
    nat_bc     = pred_nat[bc_mask]
    tox_nat_bc = pred_tox_nat[bc_mask]
    tox_bc_bc  = pred_tox_bc[bc_mask]

    tox_adaptive = np.where(nat_bc == META_IDX, tox_nat_bc, tox_bc_bc)

    bc_df = test_df.filter(pl.col("source_class") == "bindcraft").with_columns([
        pl.Series("pred_nat_str",      [NAT_IDX_TO_STR[p] for p in nat_bc]),
        pl.Series("pred_tox_adaptive", tox_adaptive.tolist()),
        pl.Series("pred_tox_bc_only",  tox_bc_bc.tolist()),
        pl.Series("pred_tox_nat_only", tox_nat_bc.tolist()),
    ])

    print(f"\n{'='*60}\nADAPTIVE ROUTING (BindCraft test set, argmax NatFilter)\n{'='*60}")
    print(f"  Total BC test: {len(bc_df):,}")
    print(f"  NatFilter prediction breakdown:")
    print(bc_df["pred_nat_str"].value_counts())

    labeled   = bc_df.filter(pl.col("label").is_not_null())
    n_labeled = len(labeled)
    print(f"  Labeled rows: {n_labeled:,}")
    if n_labeled == 0:
        print("  No labeled rows — skipping metrics and plots.")
        bc_df.write_csv(os.path.join(out_dir, "adaptive_routing_bindcraft_predictions.csv"))
        return

    # ── Plot 1: actual vs predicted toxicity by NatFilter-predicted group ────
    # Build one long dataframe: two entries per sequence (actual label, predicted label),
    # with a "bar" column that combines natfilter group + actual/predicted.
    def _tox_rows(df, bar_suffix, tox_col_expr):
        return (
            df.with_columns([
                tox_col_expr.alias("tox_label"),
                pl.concat_str([pl.col("pred_nat_str"), pl.lit(bar_suffix)]).alias("bar"),
            ])
            .select(["bar", "tox_label"])
        )

    actual_rows = _tox_rows(
        labeled,
        "\n(actual)",
        pl.when(pl.col("label") == 1).then(pl.lit("toxic")).otherwise(pl.lit("nontoxic")),
    )
    pred_rows = _tox_rows(
        labeled,
        "\n(predicted)",
        pl.when(pl.col("pred_tox_adaptive") == 1).then(pl.lit("toxic")).otherwise(pl.lit("nontoxic")),
    )
    combined1 = pl.concat([actual_rows, pred_rows])

    counts1 = combined1.group_by(["bar", "tox_label"]).agg(pl.len().alias("n"))
    totals1 = combined1.group_by("bar").agg(pl.len().alias("total"))
    pd_plot1 = (
        counts1.join(totals1, on="bar")
        .with_columns((pl.col("n") / pl.col("total")).alias("proportion"))
        .to_pandas()
    )

    present   = set(labeled["pred_nat_str"].to_list())
    nat_order = [c for c in NAT_CLASSES if c in present]
    bar_order = [f"{c}{sfx}" for c in nat_order for sfx in ["\n(actual)", "\n(predicted)"]]

    (
        pln.ggplot(pd_plot1, pln.aes(x="bar", y="proportion", fill="tox_label"))
        + pln.geom_bar(stat="identity", position="stack", color="white", size=0.3)
        + pln.scale_fill_manual(
            values={"nontoxic": NONTOXIC, "toxic": TOXIC},
            limits=["nontoxic", "toxic"],
        )
        + pln.scale_x_discrete(limits=bar_order)
        + pln.labs(x="NatFilter-predicted class", y="Proportion", fill="Toxicity",
                   title=f"BindCraft test: actual vs predicted toxicity by NatFilter group\n(n={n_labeled} labeled)")
        + pln.theme_minimal()
        + pln.theme(figure_size=(7, 4), axis_text_x=pln.element_text(size=8))
    ).save(os.path.join(out_dir, "adaptive_routing_tox_by_natgroup.png"), dpi=300)
    print(f"  Saved: adaptive_routing_tox_by_natgroup.png")

    # ── Plot 2: performance comparison across approaches ──────────────────────
    y_true    = labeled["label"].to_numpy()
    perf_rows = []
    approach_order  = ["Adaptive\nrouting", "BC-trained\nonly", "META-trained\nonly"]
    approach_colors = {
        "Adaptive\nrouting":  NATURAL,
        "BC-trained\nonly":   GENERATED,
        "META-trained\nonly": "#4878CF",
    }
    for approach, col in [
        ("Adaptive\nrouting",  "pred_tox_adaptive"),
        ("BC-trained\nonly",   "pred_tox_bc_only"),
        ("META-trained\nonly", "pred_tox_nat_only"),
    ]:
        y_pred = labeled[col].to_numpy()
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec  = recall_score(y_true, y_pred, zero_division=0)
        f1   = f1_score(y_true, y_pred, zero_division=0)
        mcc  = matthews_corrcoef(y_true, y_pred)
        print(f"  [{approach.replace(chr(10), ' ')}]  "
              f"prec={prec:.3f}  rec={rec:.3f}  f1={f1:.3f}  mcc={mcc:.3f}")
        perf_rows.extend([
            {"approach": approach, "metric": "Precision", "value": prec},
            {"approach": approach, "metric": "Recall",    "value": rec},
            {"approach": approach, "metric": "F1",        "value": f1},
            {"approach": approach, "metric": "MCC",       "value": mcc},
        ])

    (
        pln.ggplot(pd.DataFrame(perf_rows), pln.aes(x="approach", y="value", fill="approach"))
        + pln.geom_bar(stat="identity", color="white", size=0.3)
        + pln.scale_fill_manual(values=approach_colors, limits=approach_order)
        + pln.scale_x_discrete(limits=approach_order)
        + pln.facet_wrap("~ metric", scales="free_y", ncol=4)
        + pln.labs(x="", y="Score",
                   title=f"Adaptive routing vs fixed ToxFilter\n(labeled BindCraft test, n={n_labeled})")
        + pln.theme_minimal()
        + pln.theme(figure_size=(10, 3.5), axis_text_x=pln.element_text(size=7),
                    legend_position="none")
    ).save(os.path.join(out_dir, "adaptive_routing_performance.png"), dpi=300)
    print(f"  Saved: adaptive_routing_performance.png")

    bc_df.write_csv(os.path.join(out_dir, "adaptive_routing_bindcraft_predictions.csv"))
    print(f"  Saved: adaptive_routing_bindcraft_predictions.csv")


# ── Load models ───────────────────────────────────────────────────────────────
def load_model(name):
    path = os.path.join(MODELS_DIR, name)
    with open(path, 'rb') as f:
        return pickle.load(f)

print("Loading models ...")
tox_nat = load_model(f"toxfilter_metagenomic_pca{N_PCA}.pkl")
tox_bc  = load_model(f"toxfilter_bindcraft_pca{N_PCA}.pkl")
nat     = load_model(f"natfilter_pca{N_PCA_NAT}.pkl")
print(f"  ToxFilter (metagenomic-trained): {tox_nat['model_name']}")
print(f"  ToxFilter (bindcraft-trained):   {tox_bc['model_name']}")
print(f"  NatFilter: 3-class SVM  ({' / '.join(NAT_CLASSES)})")

# ── Load test data ────────────────────────────────────────────────────────────
print(f"\nLoading Test_combined.csv from {SPLITS_DIR} ...")
test_df = pl.read_csv(Path(SPLITS_DIR) / "Test_combined.csv")
print(f"  {len(test_df):,} sequences")
print(test_df['source_class'].value_counts())

has_label   = test_df.filter(pl.col('label').is_not_null())
X_raw       = test_df.select(feature_cols).to_numpy()
X_raw_label = has_label.select(feature_cols).to_numpy()
print(f"\n  Rows with toxicity label: {len(has_label):,}")

# ── Predict ───────────────────────────────────────────────────────────────────
def predict(bundle, X):
    return bundle['clf'].predict(bundle['pca'].transform(X))

def predict_proba(bundle, X):
    return bundle['clf'].predict_proba(bundle['pca'].transform(X))

print("\nRunning predictions ...")
pred_tox_nat = predict(tox_nat, X_raw)
pred_tox_bc  = (predict_proba(tox_bc, X_raw)[:, 1] >= BC_TOX_THRESHOLD).astype(int)
pred_nat     = predict(nat,     X_raw)
proba_nat    = predict_proba(nat, X_raw)

pred_nat_thresh = apply_ratio_threshold(proba_nat, pred_nat, NAT_THRESHOLD)
n_overridden    = ((pred_nat == BC_IDX) & (pred_nat_thresh == META_IDX)).sum()
print(f"  Ratio threshold {NAT_THRESHOLD}: {n_overridden} bindcraft→metagenomic overrides on test set")

# NatFilter ground truth
y_nat_true_all = test_df['source_class'].map_elements(
    lambda c: NAT_LABEL_MAP.get(c, -1), return_dtype=pl.Int32
).to_numpy()

# ── ToxFilter evaluation (run once — independent of natfilter) ────────────────
pred_tox_nat_labeled = predict(tox_nat, X_raw_label)
pred_tox_bc_labeled  = (predict_proba(tox_bc, X_raw_label)[:, 1] >= BC_TOX_THRESHOLD).astype(int)
y_tox_true = has_label['label'].to_numpy()

print(f"\n{'='*60}\nTOXFILTER PERFORMANCE (labeled rows only)\n{'='*60}")
metrics_rows = []
for tag, y_pred in [("ToxFilter-MetagenomicTrained", pred_tox_nat_labeled),
                    ("ToxFilter-BCTrained",           pred_tox_bc_labeled)]:
    acc  = accuracy_score(y_tox_true, y_pred)
    prec = precision_score(y_tox_true, y_pred, zero_division=0)
    rec  = recall_score(y_tox_true,   y_pred, zero_division=0)
    f1   = f1_score(y_tox_true,       y_pred, zero_division=0)
    cm   = confusion_matrix(y_tox_true, y_pred)
    print(f"\n  {tag}")
    print(f"  acc={acc:.2%}  prec={prec:.3f}  rec={rec:.3f}  f1={f1:.3f}")
    print(f"  CM (nontoxic=0/toxic=1): {cm}")
    metrics_rows.append({'Model': tag, 'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1': f1})

# Per-source ToxFilter CMs (saved to standard output dir only)
for tox_tag, tox_bundle in [("BC", tox_bc), ("NAT", tox_nat)]:
    for src in ["bindcraft", "metagenomic"]:
        sub_lbl = test_df.filter(
            (pl.col("source_class") == src) & pl.col("label").is_not_null()
        )
        if len(sub_lbl) == 0:
            continue
        X_sub      = sub_lbl.select(feature_cols).to_numpy()
        y_sub_pred = predict(tox_bundle, X_sub)
        y_sub_true = sub_lbl["label"].to_numpy()
        cm_sub     = confusion_matrix(y_sub_true, y_sub_pred)
        cm_sub_pct = cm_sub / cm_sub.sum(axis=1, keepdims=True) * 100
        tox_labels = ["nontoxic", "toxic"]
        pcts       = [cm_sub_pct[0,0], cm_sub_pct[0,1], cm_sub_pct[1,0], cm_sub_pct[1,1]]
        src_display = "BindCraft" if src == "bindcraft" else "Natural"
        (
            pln.ggplot(
                pl.DataFrame({
                    'actual':      [tox_labels[0], tox_labels[0], tox_labels[1], tox_labels[1]],
                    'predicted':   [tox_labels[0], tox_labels[1], tox_labels[0], tox_labels[1]],
                    'count':       [cm_sub[0,0], cm_sub[0,1], cm_sub[1,0], cm_sub[1,1]],
                    'percentage':  pcts,
                    'text_color':  ['white' if p > 50 else 'black' for p in pcts],
                    'count_label': [str(int(v)) for v in
                                    [cm_sub[0,0], cm_sub[0,1], cm_sub[1,0], cm_sub[1,1]]],
                    'pct_label':   [f'({p:.1f}%)' for p in pcts],
                }),
                pln.aes(x='predicted', y='actual', fill='percentage')
            )
            + pln.geom_tile(color='#888888', size=1.5)
            + pln.geom_text(pln.aes(label='count_label', color='text_color'), size=20)
            + pln.geom_text(pln.aes(label='pct_label',   color='text_color'), size=12, nudge_y=-0.15)
            + pln.scale_color_identity()
            + pln.scale_fill_gradient(low=NATURALNESS_CM_LOW, high=NATURALNESS_CM_HIGH)
            + pln.scale_x_discrete(limits=["toxic", "nontoxic"])
            + pln.scale_y_discrete(limits=["nontoxic", "toxic"])
            + pln.labs(x='Predicted', y='Actual', fill='%',
                       title=f'ToxFilter ({tox_tag}-trained) on {src_display}')
            + pln.theme_minimal()
            + pln.theme(figure_size=(5, 3.5),
                        legend_background=pln.element_rect(color='#888888', size=0.8))
        ).save(os.path.join(OUTPUT_DIR, f"confusion_matrix_{tox_tag}_{src_display}.png"), dpi=300)
        print(f"  Saved: confusion_matrix_{tox_tag}_{src_display}.png")

# Save toxfilter metrics (same for both runs)
pl.DataFrame(metrics_rows).write_csv(
    os.path.join(OUTPUT_DIR, "toxfilter_performance.csv")
)

# ── Load T2 DESeq2 data (both sources) once ───────────────────────────────────
t2_data = None
try:
    t2_bc   = pl.read_csv(T2_BINDCRAFT_CSV,  ignore_errors=True)
    t2_meta = pl.read_csv(T2_META_CSV, ignore_errors=True)
    t2_data = pl.concat([t2_bc, t2_meta])
    print(f"\n  Loaded T2 data: {len(t2_bc):,} bindcraft + {len(t2_meta):,} metagenomic = {len(t2_data):,} total")
except FileNotFoundError as e:
    print(f"\n  WARNING: T2 data file not found ({e}) — skipping cross-reference.")

# ── Standard analysis (argmax natfilter) ──────────────────────────────────────
print(f"\n{'='*60}\nSTANDARD NATFILTER (argmax)\n{'='*60}")
run_natfilter_analysis(test_df, pred_nat, pred_tox_nat, pred_tox_bc,
                       y_nat_true_all, OUTPUT_DIR, tag="standard", t2_data=t2_data)

# ── Thresholded analysis ──────────────────────────────────────────────────────
print(f"\n{'='*60}\nTHRESHOLDED NATFILTER (ratio={NAT_THRESHOLD})\n{'='*60}")
run_natfilter_analysis(test_df, pred_nat_thresh, pred_tox_nat, pred_tox_bc,
                       y_nat_true_all, OUTPUT_DIR_THRESH,
                       tag=f"thresh={NAT_THRESHOLD}", t2_data=t2_data)

# ── Adaptive routing analysis (bindcraft test set) ───────────────────────────
run_adaptive_routing_analysis(test_df, pred_nat,        pred_tox_nat, pred_tox_bc, OUTPUT_DIR)
run_adaptive_routing_analysis(test_df, pred_nat_thresh, pred_tox_nat, pred_tox_bc, OUTPUT_DIR_THRESH)

print(f"\nAll outputs saved.")
print(f"  Standard:    {OUTPUT_DIR}")
print(f"  Thresholded: {OUTPUT_DIR_THRESH}")
