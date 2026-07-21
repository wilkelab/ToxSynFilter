"""
Fig 5 (CAR-T transfer) — Panel B: frozen bacterial threshold transfers to MPNN CAR-T
non-recovery at high precision.

Renders a single manuscript panel from EXISTING 04_predict_leah outputs (no re-inference):
  Left  : precision-recall curve of the BC ToxFilter on the MPNN CAR-T subset, with
          * a star at the frozen bacterial operating point (precision/recall),
          * a dashed no-skill / prevalence line at the non-recovery base rate, and
          * the average precision annotated.
  Right : composition of the flagged (predicted-toxic) set — not-recovered vs recovered —
          i.e. the precision column of the confusion matrix, isolated so the ~55% base
          rate and the deliberate low recall are both visible without the false-negative
          wall that dominates a full 2x2.

Embedding convention is whatever --input-dir points at. Default = m_conditional
(outputs_04_LEAH_mpnn, the 94% / 218-flagged run that matches the manuscript text);
pass an addM output dir to render the 91.8% / 343 variant instead.
"""
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]

import argparse
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(_REPO))
from figures.figure_style import apply_style, FS, save_figure
from colors import GENERATED, NATURAL, TOXIC

DEF_IN = _REPO / "ToxNatFilterPipeline/outputs_mfix0611/seed_5132030/outputs_04_LEAH_mpnn"
DEF_OUT = _REPO / "figures/fig5_cart/panels"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", default=str(DEF_IN),
                    help="04_predict_leah output dir (pr_curves_leah.csv, "
                         "performance_metrics.csv, predictions.csv).")
    ap.add_argument("--output-dir", default=str(DEF_OUT))
    ap.add_argument("--model", default="BC")
    ap.add_argument("--width-class", default="one_col",
                    choices=["one_col", "intermediate", "two_col"])
    ap.add_argument("--stem", default="panel_B_transfer")
    return ap.parse_args()


def main():
    args = parse_args()
    ind = Path(args.input_dir)
    pr = pd.read_csv(ind / "pr_curves_leah.csv")
    perf = pd.read_csv(ind / "performance_metrics.csv")
    preds = pd.read_csv(ind / "predictions.csv")

    m = args.model
    pr_m = pr[pr["model"] == m].sort_values("recall")
    perf_m = perf[perf["model"] == m].iloc[0]
    prevalence = float(perf_m["n_toxic"]) / float(perf_m["n"])
    ap_val = float(pr_m["avg_precision"].iloc[0])
    op_p, op_r = float(perf_m["precision"]), float(perf_m["recall"])

    pred_col = f"pred_{m}"
    flagged = preds[preds[pred_col] == 1]
    n_flag = len(flagged)
    n_nr = int((flagged["label"] == 1).sum())   # not recovered (true positive)
    n_rec = int((flagged["label"] == 0).sum())  # recovered (false positive vs CAR-T)

    apply_style()
    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(3.4, 2.5), gridspec_kw={"width_ratios": [3.0, 1.0]},
        layout="constrained",
    )

    # ---- Left: PR curve ----
    axL.plot(pr_m["recall"], pr_m["precision"], color="#333333", lw=1.2, zorder=2)
    axL.axhline(prevalence, ls="--", lw=0.8, color="#999999", zorder=1)
    axL.scatter([op_r], [op_p], marker="*", s=90, color=TOXIC, zorder=3,
                edgecolor="black", linewidth=0.4)
    axL.annotate(f"P={op_p:.2f}\nR={op_r:.2f}", xy=(op_r, op_p),
                 xytext=(op_r + 0.22, op_p - 0.06), fontsize=FS["annot"], va="center",
                 arrowprops=dict(arrowstyle="-", lw=0.5, color="black"))
    axL.text(0.98, prevalence + 0.02, f"base rate {prevalence:.0%}",
             fontsize=FS["annot"], ha="right", va="bottom", color="#666666")
    axL.text(0.98, 0.05, f"AP = {ap_val:.2f}", fontsize=FS["annot"], ha="right")
    axL.set_xlim(-0.02, 1.02)
    axL.set_ylim(0, 1.03)
    axL.set_xlabel("Recall (non-recovered)")
    axL.set_ylabel("Precision (non-recovered)")
    axL.set_title("Frozen threshold → CAR-T")

    # ---- Right: flagged-set composition ----
    axR.bar([0], [n_nr], width=0.62, color=GENERATED)
    axR.bar([0], [n_rec], width=0.62, bottom=[n_nr], color=NATURAL)
    axR.text(0, n_nr / 2, f"not recovered: {n_nr} ({n_nr / n_flag:.0%})",
             ha="center", va="center", fontsize=FS["annot"], color="white", rotation=90)
    axR.text(0, n_flag * 1.02, f"recovered: {n_rec} ({n_rec / n_flag:.0%})",
             ha="center", va="bottom", fontsize=FS["annot"], color="#333333")
    axR.set_xlim(-0.6, 0.6)
    axR.set_ylim(0, n_flag * 1.18)
    axR.set_xticks([])
    axR.set_ylabel("Flagged sequences")
    axR.set_title(f"Flagged (n={n_flag})")

    for ax in (axL, axR):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    out = Path(args.output_dir) / args.stem
    size = save_figure(fig, str(out), width_class=args.width_class)
    plt.close(fig)

    print(f"[panel B] input={ind.name}  model={m}")
    print(f"  flagged={n_flag}  not_recovered={n_nr}  recovered={n_rec}  "
          f"precision={n_nr / n_flag:.4f} (perf={op_p:.4f})  recall={op_r:.4f}")
    print(f"  prevalence={prevalence:.4f}  AP={ap_val:.4f}")
    print(f"  saved {out}.pdf/.png at {size} in")


if __name__ == "__main__":
    main()
