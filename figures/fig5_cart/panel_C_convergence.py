"""
Fig 5 (CAR-T transfer) — Panel C: the frozen bacterial classifier converges, independently,
on the same K/E-versus-R compositional axis the CAR-T authors identified.

This is an ATTRIBUTION/CONVERGENCE panel about OUR model — not a re-derivation of the CAR-T
K+E result. Two sub-elements from the existing SHAP outputs (09_shap_pc_property_analysis):
  Left  : the top principal components of the BC ToxFilter by mean |SHAP|, PC1 highlighted,
          with PC1's share of total mean |SHAP| annotated (establishes "PC1 leads").
  Right : PC1's Spearman correlation with computable composition metrics, showing PC1 is a
          lysine-vs-arginine (and K+E) axis with K and R OPPOSITE in sign.

SHAP was computed on the training/holdout embeddings, so this panel is independent of the
Leah embedding convention. The full cumulative-importance / per-seed / NatFilter SHAP
analysis stays in the supplement.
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
from colors import TOXIC

DEF_IN = _REPO / "PropertyAnalysis/outputs_shap_pc_property_0611/seed_5132030/BC"
DEF_OUT = _REPO / "figures/fig5_cart/panels"

# Prespecified composition metrics (chosen a priori for the K/E-vs-R hypothesis, NOT after
# ranking effects). Short labels keep the axis legible at one-column width.
PC1_METRICS = ["ratio_R", "ratio_E", "ratio_KE", "ratio_positive", "helix_fraction", "ratio_K"]
METRIC_LABEL = {
    "ratio_K": "Lys (K)", "ratio_R": "Arg (R)", "ratio_E": "Glu (E)",
    "ratio_KE": "K+E", "ratio_positive": "net +", "helix_fraction": "helix",
}
TOP_N_PC = 4
NEG_COLOR = "#4C72B0"   # negative rho with PC1
POS_COLOR = "#C44E52"   # positive rho with PC1


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", default=str(DEF_IN),
                    help="SHAP output dir with pc_importance.csv and "
                         "pc_property_correlations.csv.")
    ap.add_argument("--output-dir", default=str(DEF_OUT))
    ap.add_argument("--width-class", default="one_col",
                    choices=["one_col", "intermediate", "two_col"])
    ap.add_argument("--stem", default="panel_C_convergence")
    return ap.parse_args()


def main():
    args = parse_args()
    ind = Path(args.input_dir)
    imp = pd.read_csv(ind / "pc_importance.csv").sort_values("mean_abs_shap", ascending=False)
    corr = pd.read_csv(ind / "pc_property_correlations.csv")

    total = float(imp["mean_abs_shap"].sum())
    top = imp.head(TOP_N_PC).iloc[::-1]  # smallest at bottom so PC1 sits at top after barh
    pc1_share = float(imp.iloc[0]["mean_abs_shap"]) / total

    pc1 = corr[corr["pc"] == "PC1"].set_index("metric")
    metrics = [m for m in PC1_METRICS if m in pc1.index]
    rhos = [float(pc1.loc[m, "spearman_rho"]) for m in metrics]
    order = np.argsort(rhos)                      # most negative at bottom, most positive at top
    metrics = [metrics[i] for i in order]
    rhos = [rhos[i] for i in order]
    y = np.arange(len(metrics))
    colors = [POS_COLOR if r >= 0 else NEG_COLOR for r in rhos]

    apply_style()
    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(3.4, 2.2), gridspec_kw={"width_ratios": [1.0, 1.4]},
        layout="constrained",
    )

    # ---- Left: top-PC mean |SHAP| ----
    bar_colors = [TOXIC if pc == "PC1" else "#BBBBBB" for pc in top["pc"]]
    axL.barh(np.arange(len(top)), top["mean_abs_shap"], color=bar_colors)
    axL.set_yticks(np.arange(len(top)))
    axL.set_yticklabels(top["pc"])
    axL.set_xlabel("mean |SHAP|")
    axL.set_title("Top drivers")
    axL.text(0.96, 0.06, f"PC1 = {pc1_share:.0%}", transform=axL.transAxes,
             ha="right", va="bottom", fontsize=FS["annot"], color=TOXIC)
    axL.spines["top"].set_visible(False)
    axL.spines["right"].set_visible(False)

    # ---- Right: PC1 vs composition (lollipop) ----
    axR.hlines(y=y, xmin=0, xmax=rhos, color=colors, lw=1.3, zorder=2)
    axR.scatter(rhos, y, color=colors, s=22, zorder=3)
    axR.axvline(0, color="#888888", lw=0.6, zorder=1)
    # place every value label just interior to its marker (toward 0 for negatives) so none
    # collide with the left-hand metric tick labels
    for yi, r in zip(y, rhos):
        axR.text(r + 0.06, yi + 0.28, f"{r:+.2f}", va="bottom", ha="center",
                 fontsize=FS["annot"])
    axR.set_yticks(y)
    axR.set_yticklabels([METRIC_LABEL.get(m, m) for m in metrics])
    axR.set_ylim(-0.6, len(y) - 1 + 0.85)   # headroom so the top value label clears the title
    axR.set_xlim(-1.05, 1.05)
    axR.set_xlabel("Spearman ρ with PC1")
    axR.set_title("PC1 = K-vs-R axis")
    axR.spines["top"].set_visible(False)
    axR.spines["right"].set_visible(False)

    out = Path(args.output_dir) / args.stem
    size = save_figure(fig, str(out), width_class=args.width_class)
    plt.close(fig)

    print(f"[panel C] input={ind.name}")
    print(f"  PC1 share of mean|SHAP| = {pc1_share:.4f}  (total={total:.4f})")
    print("  PC1 correlations: " + ", ".join(f"{m}={r:+.3f}" for m, r in zip(metrics, rhos)))
    print(f"  saved {out}.pdf/.png at {size} in")


if __name__ == "__main__":
    main()
