#!/usr/bin/env python
"""Replot ToxFilter precision-recall and ROC curves from the trainer's saved tables.

Reads each seed's OOF_CV directory, which stores both the cross-validated out-of-fold
curves and the held-out test curves. On the PR panel, marks where each head is deployed:
BC at its 75%-precision target, META at its best-OOF-MCC threshold.
"""
from pathlib import Path

_REPO = next((_p for _p in Path(__file__).resolve().parents
              if (_p / "data_paths.py").exists() and (_p / "colors.py").exists()), None)
if _REPO is None:
    raise RuntimeError(f"repo root not found above {Path(__file__).resolve()}")


import argparse
import json
import sys

sys.path.insert(0, str(_REPO))
import numpy as np
import pandas as pd
import plotnine as pln

from colors import GENERATED, NATURAL                                    # noqa: E402
from figures.figure_style import FS                                      # noqa: E402
from figures.plotnine_style import paper_theme, save_plotnine, legend_inside  # noqa: E402

OUTPUTS_ROOT = _REPO / "ToxNatFilterPipeline/outputs_model_training_0611"
HEAD_DIR = {"bc": "outputs_01_AP_BC_Training_OOF", "meta": "outputs_01_AP_META_Training_OOF"}
HEAD_COLOR = {"bc": GENERATED, "meta": NATURAL}
# BC is marked at the lowest OOF threshold reaching this precision, META at its
# best-OOF-MCC threshold; each is then applied unchanged to the held-out test split.
BC_DEPLOYED_TARGET = 0.75
CURVE_W_IN, CURVE_ASPECT = 3.6, 0.875


def _curve_scales(main_color, with_baseline: bool):
    """Colour + linetype maps shared by the PR and ROC panels of one head."""
    test_color = main_color + "80"          # 50% alpha
    colors = {"OOF (train)": main_color, "Test": test_color}
    lines = {"OOF (train)": "solid", "Test": "solid"}
    if with_baseline:
        colors["Random classifier"] = "#CCCCCC"
        lines["Random classifier"] = "dashed"
    return colors, lines


def deployed_meta_points(cv_dir: Path, pr: pd.DataFrame) -> pd.DataFrame:
    """Rebuild META's deployed PR points (one OOF, one test) at the best-OOF-MCC threshold.

    The saved PR curve has no threshold column and the sweep table covers only precision
    targets, so derive both points from the ROC curve, class counts and cached test scores.
    """
    threshold = float(json.loads((cv_dir / "mcc_summary_meta.json").read_text())[
        "best_oof_threshold"
    ])
    if not np.isfinite(threshold):
        raise ValueError(f"Non-finite META MCC threshold in {cv_dir}")
    summary = pd.read_csv(cv_dir / "auroc_summary_meta.csv").set_index("split")
    roc = pd.read_csv(cv_dir / "auroc_curves_meta.csv", float_precision="round_trip")
    oof = roc[(roc["curve"] == "OOF (train)") & (roc["threshold"] == threshold)]
    if len(oof) != 1:
        raise ValueError(f"Expected one exact OOF ROC row at META threshold {threshold}")
    n_oof, positive_oof = int(summary.loc["OOF", "n"]), int(summary.loc["OOF", "n_toxic"])
    tp = float(oof.iloc[0]["tpr"]) * positive_oof
    fp = float(oof.iloc[0]["fpr"]) * (n_oof - positive_oof)
    if not np.allclose([tp, fp], np.rint([tp, fp]), rtol=0, atol=1e-8):
        raise ValueError("META OOF ROC rates disagree with the saved class counts")
    tp, fp = int(round(tp)), int(round(fp))
    records = [{"curve": "OOF (train)", "tp": tp, "fp": fp,
                "fn": positive_oof - tp, "tn": n_oof - positive_oof - fp}]

    predictions = cv_dir.parents[1] / "outputs_01b_crosscheck_toxfilters/crosscheck_predictions.csv"
    test = pd.read_csv(predictions, usecols=["model", "split", "label", "score", "threshold"],
                       float_precision="round_trip")
    test = test[(test["model"] == "META") & (test["split"] == "Metagenomic")]
    if (len(test) != int(summary.loc["Test", "n"])
            or not test["label"].isin([0, 1]).all()
            or int(test["label"].sum()) != int(summary.loc["Test", "n_toxic"])
            or not np.isfinite(test["score"]).all()
            or not test["threshold"].eq(threshold).all()):
        raise ValueError("Cached META test predictions disagree with the MCC deployment artifacts")
    positive = test["label"].eq(1)
    predicted = test["score"].ge(threshold)
    records.append({"curve": "Test", "tp": int((positive & predicted).sum()),
                    "fp": int((~positive & predicted).sum()),
                    "fn": int((positive & ~predicted).sum()),
                    "tn": int((~positive & ~predicted).sum())})
    points = pd.DataFrame(records)
    points["precision"] = points["tp"] / (points["tp"] + points["fp"])
    points["recall"] = points["tp"] / (points["tp"] + points["fn"])
    points["threshold"] = threshold
    points["label"] = "Deployed (MCC)"
    for row in points.itertuples():
        curve = pr[pr["curve"] == row.curve]
        if not (np.isclose(curve["recall"], row.recall, rtol=0, atol=1e-12)
                & np.isclose(curve["precision"], row.precision, rtol=0, atol=1e-12)).any():
            raise ValueError(f"Deployed META {row.curve} point is absent from its saved PR curve")
    return points


def operating_points(cv_dir: Path, head: str, pr: pd.DataFrame, annotate: str) -> pd.DataFrame:
    if annotate == "deployed" and head == "meta":
        return deployed_meta_points(cv_dir, pr)
    ts = cv_dir / f"thresholds_summary_{head}.csv"
    if annotate == "none":
        return pd.DataFrame()
    if not ts.exists():
        # Warn loudly: a panel missing only its marker layer still looks complete, so
        # silence here is harder to notice than a missing file.
        print(f"  WARNING: {ts} missing -- {head} PR panel will have NO operating-point\n"
              f"           markers or labels. The curve itself is unaffected.")
        return pd.DataFrame()
    t = pd.read_csv(ts)
    t = t[~t["unreachable"].astype(bool)]
    if annotate == "deployed":
        t = t[(t["target_p"] - BC_DEPLOYED_TARGET).abs() < 1e-9]
    return pd.concat([
        pd.DataFrame({"recall": t["oof_rec"], "precision": t["oof_prec"],
                      "label": (t["target_p"] * 100).round().astype(int).astype(str) + "%",
                      "curve": "OOF (train)"}),
        pd.DataFrame({"recall": t["test_rec"], "precision": t["test_prec"],
                      "label": (t["target_p"] * 100).round().astype(int).astype(str) + "%",
                      "curve": "Test"}),
    ], ignore_index=True).dropna(subset=["recall", "precision"])


def replot_pr(cv_dir: Path, head: str, out_dir: Path, annotate: str = "deployed"):
    pr = pd.read_csv(cv_dir / f"pr_curves_{head}.csv")
    colors, lines = _curve_scales(HEAD_COLOR[head], with_baseline=False)

    p = (
        pln.ggplot(pr, pln.aes(x="recall", y="precision", color="curve", linetype="curve"))
        + pln.geom_line(size=1.1)
        + pln.scale_color_manual(values=colors)
        + pln.scale_linetype_manual(values=lines)
        + pln.xlim(0, 1)              # y-axis uses the saved curve range
        + pln.labs(x="Recall", y="Precision", color="", linetype="")
        + pln.theme_bw()
        + paper_theme()
        + legend_inside()
    )

    annot = operating_points(cv_dir, head, pr, annotate)
    if len(annot):
        p += pln.geom_point(pln.aes(x="recall", y="precision", color="curve"),
                            data=annot, size=3, shape="o")
        # OOF and Test markers often coincide and carry the same label text, so nudge the
        # two labels in opposite directions.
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
                    help="Mark BC's 75%% precision target and META's deployed MCC threshold. "
                         "'all' marks the precision-target sweep; 'none' hides all markers.")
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
