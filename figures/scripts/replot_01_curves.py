#!/usr/bin/env python
"""
figures/scripts/replot_01_curves.py

Re-render step 01's PR and AUROC curves from the CSVs the training run already wrote.
NO retraining, no model loading, no embeddings -- the curve points, the AUCs and the
per-precision-target operating points are all on disk.

Why this exists
---------------
01_train_toxfilter.py draws these panels as a side effect of a full GridSearchCV +
cross_val_predict run that takes hours. Restyling a figure must not require that. Every
number these panels show is saved next to them:

    OOF_CV/pr_curves_<head>.csv          precision, recall, curve
    OOF_CV/auroc_curves_<head>.csv       fpr, tpr, threshold, curve, roc_auc
    OOF_CV/auroc_summary_<head>.csv      split, roc_auc, n, n_toxic
    OOF_CV/thresholds_summary_<head>.csv target_p, oof_prec/rec, test_prec/rec, ...

so this script reproduces the panels byte-for-byte in content and applies the current
styling. Keep it in sync with the plotting blocks in 01_train_toxfilter.py -- if you
change one, change the other, or a later training run will silently undo this.

Usage
-----
    python figures/scripts/replot_01_curves.py                       # seed 5132030, both heads
    python figures/scripts/replot_01_curves.py --seeds 5132026 ...   # any subset
    python figures/scripts/replot_01_curves.py --heads bc            # one head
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

from colors import GENERATED, NATURAL                                    # noqa: E402
from figures.figure_style import FS                                      # noqa: E402
from figures.plotnine_style import paper_theme, save_plotnine, legend_inside  # noqa: E402

OUTPUTS_ROOT = _REPO / "ToxNatFilterPipeline/outputs_model_training_0611"
HEAD_DIR = {"bc": "outputs_01_AP_BC_Training_OOF", "meta": "outputs_01_AP_META_Training_OOF"}
HEAD_COLOR = {"bc": GENERATED, "meta": NATURAL}
# The precision target each head is actually DEPLOYED at (see CLAUDE.md): BC 75%,
# META 20%. The sweep stores 14 targets; annotating all of them puts 28 labels on a
# panel this size, which is unreadable. Only the deployed point is marked by default.
DEPLOYED_TARGET = {"bc": 0.75, "meta": 0.20}
# ONE size for both panels. The ROC needs 3.6 in because it carries two AUC annotations
# AND a three-entry legend, which crowd each other at the repo's usual 2.56 in. The PR
# curve would fit at 2.56, but these two are read side by side as a pair -- a narrower PR
# next to a wider ROC reads as a rendering mistake, and the placed text is proportionally
# larger in the smaller panel even though both are sized from the same FS.
CURVE_W_IN, CURVE_ASPECT = 3.6, 0.875


def _curve_scales(main_color, with_baseline: bool):
    """Colour + linetype maps shared by the PR and ROC panels of one head."""
    test_color = main_color + "80"          # 50% alpha, as 01 does it
    colors = {"OOF (train)": main_color, "Test": test_color}
    lines = {"OOF (train)": "solid", "Test": "solid"}
    if with_baseline:
        colors["Random classifier"] = "#CCCCCC"
        lines["Random classifier"] = "dashed"
    return colors, lines


def replot_pr(cv_dir: Path, head: str, out_dir: Path, annotate: str = "deployed"):
    pr = pd.read_csv(cv_dir / f"pr_curves_{head}.csv")
    colors, lines = _curve_scales(HEAD_COLOR[head], with_baseline=False)

    p = (
        pln.ggplot(pr, pln.aes(x="recall", y="precision", color="curve", linetype="curve"))
        + pln.geom_line(size=1.1)
        + pln.scale_color_manual(values=colors)
        + pln.scale_linetype_manual(values=lines)
        + pln.xlim(0, 1)              # y left free: precision never spans 0-1 here
        + pln.labs(x="Recall", y="Precision", color="", linetype="")
        + pln.theme_bw()
        + paper_theme()
        + legend_inside()
    )

    # Operating points from the precision sweep, exactly as 01 annotates them.
    ts = cv_dir / f"thresholds_summary_{head}.csv"
    if ts.exists() and annotate != "none":
        t = pd.read_csv(ts)
        t = t[~t["unreachable"].astype(bool)]
        if annotate == "deployed":
            tgt = DEPLOYED_TARGET[head]
            t = t[(t["target_p"] - tgt).abs() < 1e-9]
        annot = pd.concat([
            pd.DataFrame({"recall": t["oof_rec"], "precision": t["oof_prec"],
                          "label": (t["target_p"] * 100).round().astype(int).astype(str) + "%",
                          "curve": "OOF (train)"}),
            pd.DataFrame({"recall": t["test_rec"], "precision": t["test_prec"],
                          "label": (t["target_p"] * 100).round().astype(int).astype(str) + "%",
                          "curve": "Test"}),
        ], ignore_index=True).dropna(subset=["recall", "precision"])
        if len(annot):
            p += pln.geom_point(pln.aes(x="recall", y="precision", color="curve"),
                                data=annot, size=3, shape="o")
            # The OOF and Test operating points for a target often land almost on top of
            # each other (they do for META @ 20%), and both labels carry the SAME text, so
            # a single shared nudge overprints them into an illegible blob. Push the OOF
            # label above its point and the Test label below its own, which stays readable
            # whether the two points coincide or are far apart.
            for curve, dy, va in (("OOF (train)", 0.035, "bottom"),
                                  ("Test", -0.035, "top")):
                sub = annot[annot["curve"] == curve]
                if len(sub):
                    p += pln.geom_text(pln.aes(x="recall", y="precision", label="label"),
                                       data=sub, size=FS["annot"], nudge_y=dy, va=va,
                                       color=colors[curve], show_legend=False)

    w, h = save_plotnine(p, out_dir / f"pr_curves_{head}",
                         width_in=CURVE_W_IN, aspect=CURVE_ASPECT)
    print(f"  wrote {out_dir / f'pr_curves_{head}'}.png  ({w} x {h} in)")


def replot_roc(cv_dir: Path, head: str, out_dir: Path):
    roc = pd.read_csv(cv_dir / f"auroc_curves_{head}.csv")
    rnd = pd.DataFrame({"fpr": [0.0, 1.0], "tpr": [0.0, 1.0],
                        "curve": ["Random classifier", "Random classifier"]})
    plot_df = pd.concat([roc, rnd], ignore_index=True)
    colors, lines = _curve_scales(HEAD_COLOR[head], with_baseline=True)

    auc = pd.read_csv(cv_dir / f"auroc_summary_{head}.csv").set_index("split")["roc_auc"]
    oof, test = float(auc.get("OOF", float("nan"))), float(auc.get("Test", float("nan")))

    p = (
        pln.ggplot(plot_df, pln.aes(x="fpr", y="tpr", color="curve", linetype="curve"))
        + pln.geom_line(size=1.1)
        + pln.scale_color_manual(values=colors)
        + pln.scale_linetype_manual(values=lines)
        + pln.xlim(0, 1)              # y left free, matching the PR panel
        # AUCs top-LEFT, legend bottom-RIGHT. Both used to sit bottom-right and collided.
        + pln.annotate("text", x=0.03, y=0.97, ha="left", va="top", size=FS["annot"],
                       label=f"OOF AUC = {oof:.3f}")
        + pln.annotate("text", x=0.03, y=0.89, ha="left", va="top", size=FS["annot"],
                       label=f"Test AUC = {test:.3f}")
        + pln.labs(x="False positive rate", y="True positive rate", color="", linetype="")
        + pln.theme_bw()
        + paper_theme()
        + legend_inside(x=.98, y=.02, xj=1, yj=0)
    )
    w, h = save_plotnine(p, out_dir / f"auroc_curves_{head}",
                         width_in=CURVE_W_IN, aspect=CURVE_ASPECT)
    print(f"  wrote {out_dir / f'auroc_curves_{head}'}.png  ({w} x {h} in)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=[5132030])
    ap.add_argument("--heads", nargs="+", default=["bc", "meta"], choices=["bc", "meta"])
    ap.add_argument("--outputs-root", type=Path, default=OUTPUTS_ROOT)
    ap.add_argument("--annotate", default="deployed", choices=["deployed", "all", "none"],
                    help="Which precision-sweep operating points to mark on the PR curve. "
                         "'all' is the 14-target sweep and is unreadable at this width.")
    args = ap.parse_args()

    for seed in args.seeds:
        for head in args.heads:
            cv_dir = args.outputs_root / f"seed_{seed}" / HEAD_DIR[head] / "OOF_CV"
            if not (cv_dir / f"pr_curves_{head}.csv").exists():
                print(f"  skip seed {seed} / {head}: no pr_curves_{head}.csv under {cv_dir}")
                continue
            print(f"seed {seed} / {head}")
            replot_pr(cv_dir, head, cv_dir, annotate=args.annotate)
            replot_roc(cv_dir, head, cv_dir)


if __name__ == "__main__":
    main()
