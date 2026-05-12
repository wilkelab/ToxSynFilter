"""
holdoutDoubleFilter_revamped/05_natfilter_bc_vs_meta_auroc.py

Binary AUROC for the NatFilter on the held-out test set, restricted to
bindcraft vs metagenomic sequences (uniref excluded).

The NatFilter is a 3-class model (bindcraft / metagenomic / uniref).
Here we treat it as a binary discriminator:
  positive (1) = bindcraft
  negative (0) = metagenomic
Score = P(bindcraft) from clf.predict_proba, column index = bundle['bc_idx'].

Because AUROC is rank-based, the 3-class softmax compression does not affect
the relative ordering of scores within the bc/meta subset — so this is a clean
measure of how well the NatFilter separates the two classes of interest.

Outputs (OUTPUT_DIR):
  natfilter_bc_vs_meta_auroc.csv   — fpr / tpr / threshold / roc_auc per row
  natfilter_bc_vs_meta_auroc.png   — AUROC curve + random classifier

Usage:
    python 05_natfilter_bc_vs_meta_auroc.py
    python 05_natfilter_bc_vs_meta_auroc.py \
        --bundle /path/to/natfilter.pkl \
        --splits-dir /path/to/splits \
        --output-dir outputs/
"""

# ==================== CONFIGURATION ====================
NATFILTER_BUNDLE = (
    "/home/dhc837/ToxicityFilter_revamped/models/holdoutDoubleFilter_revamped_OOF/natfilter_pca20.pkl"
)
SPLITS_DIR = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_revamped_OOF_0507"
OUTPUT_DIR = (
    "/home/dhc837/ToxicityFilter_revamped/holdoutDoubleFilter_revamped/outputs_natfilter_GSAF_OOF"
)
N_EMBED_DIMS = 960
# =======================================================

import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import plotnine as pln
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import GENERATED, NATURAL  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", default=NATFILTER_BUNDLE)
    parser.add_argument("--splits-dir", default=SPLITS_DIR)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    feature_cols = [f"column_{i}" for i in range(N_EMBED_DIMS)]

    print(f"Loading NatFilter bundle from {args.bundle} ...")
    with open(args.bundle, "rb") as f:
        bundle = pickle.load(f)

    pca = bundle["pca"]
    clf = bundle["clf"]
    bc_idx = bundle.get("bc_idx", 0)
    classes = bundle.get("classes", ["bindcraft", "metagenomic", "uniref"])
    print(f"  classes={classes}  bc_idx={bc_idx}")

    splits = Path(args.splits_dir)
    bc_df = pl.read_csv(splits / "Test_bindcraft.csv").select(feature_cols)
    meta_df = pl.read_csv(splits / "Test_metagenomic.csv").select(feature_cols)
    print(f"  Test_bindcraft:  {len(bc_df):,} rows")
    print(f"  Test_metagenomic: {len(meta_df):,} rows")

    X = np.vstack([bc_df.to_numpy(), meta_df.to_numpy()])
    y = np.array([1] * len(bc_df) + [0] * len(meta_df))

    X_pca = pca.transform(X)
    proba = clf.predict_proba(X_pca)
    scores = proba[:, bc_idx]

    auc = roc_auc_score(y, scores)
    fpr, tpr, thresholds = roc_curve(y, scores, pos_label=1)
    print(f"\nAUROC (bc vs meta): {auc:.4f}")

    roc_df = pd.DataFrame({
        "fpr": fpr.astype(float),
        "tpr": tpr.astype(float),
        "threshold": thresholds.astype(float),
        "roc_auc": float(auc),
        "curve": "Test",
    })
    csv_path = os.path.join(args.output_dir, "natfilter_bc_vs_meta_auroc.csv")
    roc_df.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")

    rnd = pd.DataFrame({
        "fpr": [0.0, 1.0], "tpr": [0.0, 1.0],
        "threshold": [float("nan"), float("nan")],
        "roc_auc": [0.5, 0.5],
        "curve": ["Random classifier", "Random classifier"],
    })
    plot_df = pl.from_pandas(pd.concat([roc_df, rnd], ignore_index=True))

    png_path = os.path.join(args.output_dir, "natfilter_bc_vs_meta_auroc.png")
    (
        pln.ggplot(plot_df, pln.aes(x="fpr", y="tpr", color="curve", linetype="curve"))
        + pln.geom_line(size=1)
        + pln.scale_color_manual(values={
            "Test": GENERATED,
            "Random classifier": "#CCCCCC",
        })
        + pln.scale_linetype_manual(values={
            "Test": "solid",
            "Random classifier": "dashed",
        })
        + pln.xlim(0, 1)
        + pln.ylim(0, 1)
        + pln.labs(
            title=f"NatFilter AUROC — bindcraft vs metagenomic\nTest AUC={auc:.3f}",
            x="False positive rate  (metagenomic predicted as bindcraft)",
            y="True positive rate  (bindcraft correctly identified)",
            color="",
            linetype="",
        )
        + pln.theme_bw()
        + pln.theme(figure_size=(6, 4))
    ).save(png_path, dpi=300)
    print(f"Saved: {png_path}")


if __name__ == "__main__":
    main()
