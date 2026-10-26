"""Figure 2b: PCA of ESM-C embeddings, coloured by toxicity call (left) and library (right).

Draws into an axes supplied by the caller and never moves it: the parent axes is only a
rectangle, subdivided into two equally sized scatter sub-axes. Tick labels, axis titles and
the two legends hang below that rectangle, so the plot boxes stay exactly where the layout
put them.
"""
from __future__ import annotations

import sys
from pathlib import Path

_repo = next(p for p in Path(__file__).resolve().parents
             if (p / "data_paths.py").exists() and (p / "colors.py").exists())
sys.path.insert(0, str(_repo))

import pandas as pd                                      # noqa: E402
from matplotlib.lines import Line2D                      # noqa: E402

from colors import GENERATED, TOXIC, UMAP_DATASET_COLORS            # noqa: E402
from figures.fig2.panel_2a import KEY_MS, LEGEND_DROP_IN, NONTOXIC_FLAT   # noqa: E402
from figures.figure_style import FS                      # noqa: E402
from figures.ggplot_theme import below_axes, ggplot_legend, ggplot_panel   # noqa: E402

# Coordinates and the explained-variance percentages, both written by
# naturalness_analysis/aux_compute_PCA_embeddings.py. Read only -- no PCA is fitted here.
PCA_DIR = _repo / "ToxNatFilterPipeline/outputs/Fig2_PCA_embeddings"
COORDS, META = PCA_DIR / "pca_coords.csv", PCA_DIR / "pca_meta.csv"

# (coords column, {level: colour}, draw order, point alpha) per sub-axes, left to right.
# The last level in each order is drawn last and so ends up on top of the cloud.
# Nontoxic takes the grey panel 2a's bar renders as, so one class is one colour figure-wide.
SUBPANELS = [
    ("Toxicity", {"Nontoxic": NONTOXIC_FLAT, "Toxic": TOXIC},
     ["Nontoxic", "Toxic"], 0.5),
    ("Library", {"Metagenomic": UMAP_DATASET_COLORS["Metagenomically mined"],
                 "BindCraft": GENERATED},
     ["Metagenomic", "BindCraft"], 0.8),
]

GAP = 0.166       # space between the two sub-axes, as a fraction of the parent width.
                  # It clears the right sub-axes' own tick labels and axis title and still
                  # leaves bare white between the panels, so the row does not read as one
                  # strip. Figure 2's column gap is solved from this value.
PT_AREA = 4.0     # marker area in pt^2
PAD_FRAC = 0.05   # range padding, matching the ggplot default 5% expansion


def _limits(v: pd.Series) -> tuple[float, float]:
    lo, hi = float(v.min()), float(v.max())
    pad = PAD_FRAC * (hi - lo)
    return lo - pad, hi + pad


def draw(ax):
    d = pd.read_csv(COORDS, usecols=["PC1", "PC2", "Toxicity", "Library"])
    meta = pd.read_csv(META)
    labels = (f"PC1 ({meta['pc1_var_pct'][0]:.1f}%)", f"PC2 ({meta['pc2_var_pct'][0]:.1f}%)")
    xlim, ylim = _limits(d["PC1"]), _limits(d["PC2"])

    ax.set_axis_off()                       # the parent is a rectangle, not a plot
    width = (1.0 - GAP) / 2
    for i, (column, colours, order, alpha) in enumerate(SUBPANELS):
        sub = ax.inset_axes([i * (width + GAP), 0.0, width, 1.0])
        for level in order:
            rows = d[d[column] == level]
            sub.scatter(rows["PC1"], rows["PC2"], s=PT_AREA, alpha=alpha,
                        color=colours[level], linewidths=0, edgecolors="none")

        sub.set_xlim(*xlim)                 # both sub-axes on one shared range
        sub.set_ylim(*ylim)
        sub.set_xlabel(labels[0], fontsize=FS["axis"])
        sub.set_ylabel(labels[1], fontsize=FS["axis"])
        ggplot_panel(sub)

        # Opaque handles several times the plotted marker, which is too small and too
        # transparent to read as a colour swatch. One row, centred under this sub-axes.
        handles = [Line2D([], [], marker="o", linestyle="none", markersize=KEY_MS,
                          color=colours[level], label=level) for level in order]
        ggplot_legend(sub, handles=handles, loc="upper center",
                      bbox_to_anchor=(0.5, below_axes(sub, LEGEND_DROP_IN)),
                      ncol=len(order), columnspacing=1.0)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figures.figure_style import apply_style

    apply_style()
    fig = plt.figure(figsize=(7.0, 3.2))
    ax = fig.add_axes([0.10, 0.26, 0.82, 0.68])
    before = ax.get_position().bounds
    draw(ax)
    fig.canvas.draw()
    after = ax.get_position().bounds
    print("before", before, "\nafter ", after)
    assert before == after, "draw() resized the axes it was given"
    left, right = (a.get_position().bounds for a in ax.child_axes)
    print("sub boxes", left, right)
    assert max(abs(left[i] - right[i]) for i in (2, 3)) < 1e-9, "sub-axes differ in size"
    out = _repo / "outputs_std_explore/FIGS/panel_2b.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=600)
    print("wrote", out)
