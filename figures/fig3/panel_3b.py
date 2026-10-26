"""Figure 3b as a GridSpec panel: precision-recall of each ToxFilter head on its own test split.

Drawn into an axes supplied by the caller and never resized, so the composite figure owns the
layout. The curves are recomputed from stored per-sequence scores -- arithmetic on a table, no
inference -- and reproduce the shipped pr_overlay_matched_tests panel to float precision.
"""
import sys
from pathlib import Path

_repo = next(p for p in Path(__file__).resolve().parents
             if (p / "data_paths.py").exists() and (p / "colors.py").exists())
sys.path.insert(0, str(_repo))

import numpy as np                                      # noqa: E402
import pandas as pd                                     # noqa: E402
from sklearn.metrics import precision_recall_curve      # noqa: E402

from figures.figure_style import FS                     # noqa: E402
from figures.ggplot_theme import GG, ggplot_legend, ggplot_panel   # noqa: E402

# Scores and labels for both ToxFilter heads on both test splits, written by
# 01b_crosscheck_toxfilter.py. Tracked in git, and the only input here -- read, never written.
# The sibling pr_curves_crosscheck.csv holds the same curves already computed but is
# gitignored, so it is absent in a fresh clone.
PREDICTIONS = (_repo / "ToxNatFilterPipeline/outputs_model_training_0611/seed_5132030"
                     / "outputs_01b_crosscheck_toxfilters/crosscheck_predictions.csv")

# Darker than colors.GENERATED / colors.NATURAL, and deliberately local to this panel: two thin
# curves on white need more contrast than the same classes do as filled areas elsewhere.
BC_LINE = "#6D2C81"
META_LINE = "#3C611A"

# Each head against the split drawn from its own training domain, which is the comparison this
# panel makes: (model, split) -> legend label and colour.
MATCHED = [("BC", "Bindcraft", "BindCraft", BC_LINE),
           ("META", "Metagenomic", "Metagenomic", META_LINE)]

LW = GG["data_line"]
LEGEND_TITLE = "Toxicity Classifier Model"
# plotnine pads a continuous scale by 5% of its range at both ends, so a curve that runs
# to 0 or 1 does not sit on the panel border.
EXPAND = 0.05
LABEL_PAD = 2.0


def _curves():
    """Recall and precision for each matched (head, split) pair, in MATCHED order."""
    d = pd.read_csv(PREDICTIONS, usecols=["model", "split", "label", "score"])
    out = []
    for model, split, label, color in MATCHED:
        s = d[(d["model"] == model) & (d["split"] == split)]
        if s.empty:
            raise ValueError(f"no stored {model} scores on the {split} split in {PREDICTIONS}")
        precision, recall, _ = precision_recall_curve(s["label"], s["score"], pos_label=1)
        out.append((recall, precision, label, color))
    return out


def draw(ax):
    for recall, precision, label, color in _curves():
        ax.plot(recall, precision, color=color, lw=LW, label=label)

    ax.set_xlim(-EXPAND, 1 + EXPAND)
    ax.set_ylim(-EXPAND, 1 + EXPAND)
    ax.set_xticks(np.arange(0, 1.01, 0.25))
    ax.set_yticks(np.arange(0, 1.01, 0.25))
    ggplot_panel(ax)
    ax.set_xlabel("Recall", fontsize=FS["axis"], labelpad=LABEL_PAD)
    ax.set_ylabel("Precision", fontsize=FS["axis"], labelpad=LABEL_PAD)

    # Anchored inside the axes: a legend outside would be furniture the layout has to pay for,
    # and the upper right of a PR plot is empty here. The white patch is the one departure from
    # the frameless plotnine key, so the gridlines do not run through the labels.
    ggplot_legend(ax, loc="upper right", title=LEGEND_TITLE,
                  frameon=True, facecolor="white", edgecolor="none", framealpha=1.0,
                  borderpad=0.3, borderaxespad=0.3)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figures.figure_style import apply_style

    apply_style()
    fig = plt.figure(figsize=(3.5, 2.5))
    ax = fig.add_axes([0.28, 0.30, 0.40, 0.56])
    before = ax.get_position().bounds
    draw(ax)
    fig.canvas.draw()
    after = ax.get_position().bounds
    out = _repo / "outputs_std_explore/FIGS/panel_3b.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=600)
    assert np.allclose(before, after), f"draw() resized the axes it was given: {before} -> {after}"
    print(f"before {before}\nafter  {after}\nsaved  {out}")
    for recall, precision, label, _ in _curves():
        print(f"  {label:12s} points={len(recall):5d}  "
              f"AP={float(-np.sum(np.diff(recall) * precision[:-1])):.6f}")
