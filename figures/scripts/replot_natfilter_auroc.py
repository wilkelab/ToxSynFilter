#!/usr/bin/env python
"""
figures/scripts/replot_natfilter_auroc.py

Re-render the NatFilter BC-vs-metagenomic ROC from the CSV the training run already
wrote. NO retraining, no model loading, no embeddings.

Why this exists
---------------
02_train_natfilter.py draws this panel at the very end of a full PCA + SVM fit, after
loading the 960-column split CSVs. Restyling it must not require that. Every number the
panel shows is on disk next to it:

    outputs_02_natfilter_OOF/natfilter_bc_vs_meta_auroc.csv    fpr, tpr, threshold, roc_auc

so this script reproduces the panel byte-for-byte in content and applies the current
styling. Keep it in sync with the AUROC block at the end of 02_train_natfilter.py -- if
you change one, change the other, or the next training run will silently undo this.

The Test curve is drawn in colors.NATFILTER_ROC. Only one curve is measured on this panel,
so its colour carries no class information; the repo's GENERATED purple would read as "the
bindcraft series" alongside the two-colour ToxFilter curves and imply a contrast that is
not there.

Usage
-----
    python figures/scripts/replot_natfilter_auroc.py                     # seed 5132030
    python figures/scripts/replot_natfilter_auroc.py --seeds 5132026 ... # any subset
"""
from pathlib import Path

def _find_repo_root():
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data_paths.py").exists() and (parent / "colors.py").exists():
            return parent
    raise RuntimeError(f"repo root not found above {here}")


_REPO = _find_repo_root()

import argparse
import sys

sys.path.insert(0, str(_REPO))
import pandas as pd
import plotnine as pln

from colors import NATFILTER_ROC                                             # noqa: E402
from figures.figure_style import FS                                          # noqa: E402
from figures.plotnine_style import paper_theme, save_plotnine, legend_inside  # noqa: E402

OUTPUTS_ROOT = _REPO / "ToxNatFilterPipeline/outputs_model_training_0611"
NAT_DIR = "outputs_02_natfilter_OOF"
STEM = "natfilter_bc_vs_meta_auroc"

TEST_COLOR = NATFILTER_ROC
RANDOM_COLOR = "#CCCCCC"


def replot(nat_dir: Path):
    roc = pd.read_csv(nat_dir / f"{STEM}.csv")
    auc = float(roc["roc_auc"].iloc[0])
    rnd = pd.DataFrame({"fpr": [0.0, 1.0], "tpr": [0.0, 1.0],
                        "threshold": [float("nan")] * 2,
                        "roc_auc": [0.5, 0.5],
                        "curve": ["Random classifier", "Random classifier"]})
    plot_df = pd.concat([roc, rnd], ignore_index=True)

    p = (
        pln.ggplot(plot_df, pln.aes(x="fpr", y="tpr", color="curve", linetype="curve"))
        + pln.geom_line(size=1.1)
        + pln.scale_color_manual(values={"Test": TEST_COLOR,
                                         "Random classifier": RANDOM_COLOR})
        + pln.scale_linetype_manual(values={"Test": "solid",
                                            "Random classifier": "dashed"})
        + pln.xlim(0, 1)
        # AUC as an in-panel annotation, not a title -- same convention as
        # aux_matched_hyperparam_comparison and replot_01_curves. Top-LEFT, legend
        # bottom-right: at bottom-right (where 02_train_natfilter.py used to put it) the
        # legend's white background paints straight over the text and the AUC vanishes.
        + pln.annotate("text", x=0.03, y=0.97, ha="left", va="top", size=FS["annot"],
                       label=f"AUC = {auc:.3f}")
        + pln.labs(x="False positive rate  (metagenomic predicted as bindcraft)",
                   y="True positive rate  (bindcraft correctly identified)",
                   color="", linetype="")
        + pln.theme_bw()
        + paper_theme()
        + legend_inside(x=.98, y=.02, xj=1, yj=0)
    )
    # Long axis labels ("metagenomic predicted as bindcraft"), so intermediate not one_col.
    w, h = save_plotnine(p, nat_dir / STEM, width_class="intermediate", aspect=0.75)
    print(f"  wrote {nat_dir / STEM}.png  ({w} x {h} in)   AUC = {auc:.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=[5132030])
    ap.add_argument("--outputs-root", type=Path, default=OUTPUTS_ROOT)
    args = ap.parse_args()

    for seed in args.seeds:
        nat_dir = args.outputs_root / f"seed_{seed}" / NAT_DIR
        if not (nat_dir / f"{STEM}.csv").exists():
            print(f"  skip seed {seed}: no {STEM}.csv under {nat_dir}")
            continue
        print(f"seed {seed}")
        replot(nat_dir)


if __name__ == "__main__":
    main()
