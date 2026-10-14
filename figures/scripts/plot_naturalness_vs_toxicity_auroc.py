#!/usr/bin/env python
"""Does the NatFilter naturalness call predict experimental toxicity? ROC, 5 seeds.

Scores held-out BindCraft designs against the NGS depletion label (padj < 0.05 and
log2FC < -1) and asks how well each model's score ranks toxic above non-toxic:

  NatFilter  -- score = P(bindcraft). The double filter's premise is that designed-looking
                sequences are more likely to burden the host, so this should rank above 0.5.
  ToxFilter  -- score = bc_tox_score. The purpose-built toxicity model, included as a
                positive control: it shows the labels and the evaluation are sound.

Curves are averaged over the five seeds by interpolating TPR onto a common FPR grid
(vertical averaging); the band is +/- 1 SD across seeds. Follows the same style as
replot_natfilter_auroc.py and writes its ROC table in the same column format.

Run from the repo root:
    python figures/scripts/plot_naturalness_vs_toxicity_auroc.py
"""
from pathlib import Path

_REPO = next((_p for _p in Path(__file__).resolve().parents
              if (_p / "data_paths.py").exists() and (_p / "colors.py").exists()), None)
if _REPO is None:
    raise RuntimeError(f"repo root not found above {Path(__file__).resolve()}")

import argparse  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, str(_REPO))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotnine as pln  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

from colors import NATFILTER_ROC, TOXIC  # noqa: E402
from figures.figure_style import FS  # noqa: E402
from figures.plotnine_style import paper_theme, save_plotnine, legend_inside  # noqa: E402

SEEDS = [5132026, 5132027, 5132028, 5132029, 5132030]
SWEEP = _REPO / "ToxNatFilterPipeline/outputs_natfilter_rule_sensitivity/testsplits_per_seed.csv.gz"
PRED = _REPO / ("ToxNatFilterPipeline/outputs_model_training_0611/seed_{s}"
                "/outputs_03_DoubleFilter_inference_p75/test_combined_all_predictions.csv")
OUT_DIR = _REPO / "figures/_renders_natrelaxed"
STEM = "naturalness_vs_toxicity_auroc"
GRID = np.linspace(0, 1, 201)

RANDOM_COLOR = "#CCCCCC"
CURVES = {"NatFilter": ("p_bc", NATFILTER_ROC), "ToxFilter": ("bc_tox_score", TOXIC)}


def load():
    sw = pd.read_csv(SWEEP)
    sw = sw[sw.dataset == "testsplits"]
    meta = pd.concat([
        pd.read_csv(str(PRED).format(s=s),
                    usecols=["ID", "source_class", "label", "bc_tox_score"]).assign(seed=s)
        for s in SEEDS])
    j = sw.merge(meta, left_on=["id", "seed"], right_on=["ID", "seed"])
    j = j[(j.source_class.astype(str).str.strip() == "bindcraft") & (j.label.notna())]
    return j.assign(label=lambda d: d.label.astype(int))


def mean_roc(df, score_col):
    """Vertical-average the per-seed ROC onto GRID; return (tpr_mean, tpr_sd, aucs)."""
    tprs, aucs = [], []
    for s in SEEDS:
        g = df[df.seed == s]
        fpr, tpr, _ = roc_curve(g.label, g[score_col])
        tprs.append(np.interp(GRID, fpr, tpr))
        aucs.append(roc_auc_score(g.label, g[score_col]))
    t = np.vstack(tprs)
    return t.mean(axis=0), t.std(axis=0, ddof=1), np.array(aucs)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = load()
    print(f"held-out BindCraft designs with NGS labels: "
          f"{df.groupby('seed').id.nunique().mean():.0f}/seed, "
          f"{100 * df.label.mean():.1f}% toxic")

    frames, labels = [], {}
    for name, (col, _) in CURVES.items():
        m, sd, aucs = mean_roc(df, col)
        labels[name] = f"{name}  AUC = {aucs.mean():.3f} ± {aucs.std(ddof=1):.3f}"
        frames.append(pd.DataFrame({"fpr": GRID, "tpr": m, "tpr_lo": m - sd,
                                    "tpr_hi": m + sd, "threshold": np.nan,
                                    "roc_auc": aucs.mean(), "curve": labels[name]}))
        print(f"  {name:<10} AUC per seed = {np.round(aucs, 3)}  mean = {aucs.mean():.3f}")

    rnd_lab = "Random classifier"
    frames.append(pd.DataFrame({"fpr": [0.0, 1.0], "tpr": [0.0, 1.0], "tpr_lo": [np.nan] * 2,
                                "tpr_hi": [np.nan] * 2, "threshold": [np.nan] * 2,
                                "roc_auc": [0.5] * 2, "curve": [rnd_lab] * 2}))
    plot_df = pd.concat(frames, ignore_index=True)
    plot_df.to_csv(args.out_dir / f"{STEM}.csv", index=False)

    cols = {labels["NatFilter"]: CURVES["NatFilter"][1],
            labels["ToxFilter"]: CURVES["ToxFilter"][1], rnd_lab: RANDOM_COLOR}
    lts = {labels["NatFilter"]: "solid", labels["ToxFilter"]: "solid", rnd_lab: "dashed"}
    order = [labels["NatFilter"], labels["ToxFilter"], rnd_lab]

    p = (
        pln.ggplot(plot_df, pln.aes(x="fpr", y="tpr", color="curve", linetype="curve"))
        + pln.geom_ribbon(pln.aes(ymin="tpr_lo", ymax="tpr_hi", fill="curve"),
                          alpha=0.18, color=None, show_legend=False)
        + pln.geom_line(size=1.1)
        + pln.scale_color_manual(values=cols, limits=order)
        + pln.scale_fill_manual(values=cols, limits=order)
        + pln.scale_linetype_manual(values=lts, limits=order)
        + pln.xlim(0, 1)
        + pln.annotate("text", x=0.03, y=0.97, ha="left", va="top", size=FS["annot"],
                       label="mean $\\pm$ SD over 5 seeds")
        + pln.labs(x="False positive rate  (non-toxic called toxic)",
                   y="True positive rate  (toxic correctly identified)",
                   color="", linetype="")
        + pln.theme_bw()
        + paper_theme()
        + legend_inside(x=.98, y=.02, xj=1, yj=0)
    )
    w, h = save_plotnine(p, args.out_dir / STEM, width_class="intermediate", aspect=0.75)
    print(f"\n  wrote {args.out_dir / STEM}.png  ({w} x {h} in)")


if __name__ == "__main__":
    main()
