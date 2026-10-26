#!/usr/bin/env python
"""Render five manuscript confusion matrices from saved predictions and count tables.

Panels: tox (3c), natgen (4b), nattest (3d), leah (4d), and nat5 (supplemental).
Each tile shows a count plus a percentage: for natgen that percentage is recall, the share
of each true class; for the other four it is the share of each predicted class.
Nothing is refitted here. See FIGURES.md for the script that produces each input table.
"""

# ======================================================================
# ============================  CONFIG  ================================
# ======================================================================
# Render only the ones you're tuning (comment out the rest to go faster):
RENDER = ["tox", "natgen", "nattest", "leah", "nat5"]

# Find the repo root and import its colors.py here: the palette constants below need it.
import sys as _sys                                                   # noqa: E402
from pathlib import Path                                             # noqa: E402


_REPO = next((_p for _p in Path(__file__).resolve().parents
              if (_p / "data_paths.py").exists() and (_p / "colors.py").exists()), None)
if _REPO is None:
    raise RuntimeError(f"repo root not found above {Path(__file__).resolve()}")


_sys.path.insert(0, str(_REPO))
from colors import TOX_CM_CMAP, NATURALNESS_CM_PALETTE               # noqa: E402

# ---- tox : 2x2 ToxFilter (BC / Bindcraft) --------------------------------
TOX_PALETTE     = TOX_CM_CMAP
TOX_FILL_LIMITS = (0, 100)      # ToxFilter CM is drawn on a fixed 0-100% scale

# ---- natgen : 3x3 NatFilter on generated designs (Recall %) --------------
NATGEN_PALETTE     = NATURALNESS_CM_PALETTE
NATGEN_FILL_LIMITS = None       # None = auto-range to the data

# ---- nattest : 3x3 NatFilter on the test set (Precision %) ---------------
NATTEST_PALETTE     = NATGEN_PALETTE
NATTEST_FILL_LIMITS = (0, 100)  # fixed 0-100, so one shade means one % here and in tox

# ---- nat5 : 5x5 NatFilter (BindCraft/BoltzGen/RFdiffusion3/Meta/UniRef) ---
NAT5_PALETTE     = NATGEN_PALETTE
NAT5_FILL_LIMITS = None

# ---- leah : 2x2 ToxFilter (BC) on the Leah cross-kingdom host-burden set --
LEAH_PALETTE     = TOX_PALETTE
LEAH_FILL_LIMITS = (0, 100)      # fixed 0-100% scale, like the ToxFilter panel
# ======================================================================
# =========================  END CONFIG  ==============================
# ======================================================================

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotnine as pln
import seaborn as sns
import matplotlib.colors as mcolors
from sklearn.metrics import confusion_matrix

HERE = Path(__file__).resolve().parent
REPO = _REPO
# Scratch renders live in figures/_renders/, not beside the script.
RENDERS = REPO / "figures/_renders"
RENDERS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO))
from figures.cm_plotnine import cm_style  # noqa: E402
from figures.plotnine_style import save_plotnine                # noqa: E402
from figures.figure_style import FS  # noqa: E402
from figures.ggplot_theme import GG  # noqa: E402


# The box around a matrix, in the grey and weight every other panel's border uses.
PANEL_BORDER = pln.element_rect(color=GG["border"], fill="none", size=GG["border_lw"])


def _sz(default):
    """Point size for text: the panel's own value, or the one size FIG_STD_FONT_PT asks for.

    These panels predate the shared typography and carry their own sizes, so without this
    an override would move every other figure and leave the matrices behind.
    """
    return FS["tick"] if os.environ.get("FIG_STD_FONT_PT") else default


def _expand():
    """Discrete-axis padding: none when a shared panel rectangle is in force, untouched
    otherwise. plotnine pads a discrete scale by 0.6 of a category at each end, which
    insets the drawn matrix inside its axes by a larger share for a 2x2 than for a 3x3,
    so two matrices on one rectangle still disagree on the size of the box you can see.
    An explicit expansion is measured from the tiles' own edges rather than from the
    category centres, so zero is what makes the matrix meet the axes exactly.
    """
    if not os.environ.get("FIG_STD_PANEL"):
        return {}
    return {"expand": (0, 0)}


def _coord():
    """Square-cell coordinates, or plain cartesian when a shared panel rectangle is in
    force. A fixed ratio re-solves the panel size behind the rectangle's back and draws
    the matrix shrunk and centred inside it; with the padding above removed the cells come
    out square on a square rectangle anyway.
    """
    if os.environ.get("FIG_STD_PANEL"):
        return pln.coord_cartesian()
    return pln.coord_fixed(ratio=1)


def _cbar(fill_lab):
    """Colourbar title and geometry: slim under FIG_STD_FONT_PT, untouched otherwise.

    plotnine grows a colourbar it has to size itself to several times the base font, and a
    legend is as wide as its title, so on a small canvas the two crowd out the matrix.
    Returns the title and theme keywords, the latter empty in a default render.
    """
    if not os.environ.get("FIG_STD_FONT_PT"):
        return fill_lab, {}
    return (fill_lab.replace("% of predicted", "% of\npredicted"),
            dict(legend_key_width=6, legend_key_height=54, legend_box_spacing=0.01))


PIPE = REPO / "ToxNatFilterPipeline"
TOX_CSV     = PIPE / "outputs_model_training_0611/seed_5132030/outputs_01b_crosscheck_toxfilters/crosscheck_predictions.csv"
NATGEN_CSV  = PIPE / "outputs/eval_natfilter_3class_on_generated/confusion_matrix_summary_canonical.csv"
NATTEST_CSV = PIPE / "outputs/natfilter_test_cm/nattest_cm_counts_canonical.csv"
NAT5_CSV    = PIPE / "outputs/5class/outputs_natfilter_5class_mfix/confusion_matrix.csv"
LEAH_CSV    = PIPE / "outputs/figure_tables/leah_canonical/predictions.csv"


# ---------------------------------------------------------------- helpers
def make_cmap(spec):
    """spec is a seaborn palette string OR a cubehelix-kwargs dict."""
    if isinstance(spec, str):
        return sns.color_palette(spec, as_cmap=True)
    return sns.cubehelix_palette(**spec, as_cmap=True)


def grad(cmap):
    return [mcolors.to_hex(cmap(x)) for x in np.linspace(0, 1, 256)]


def text_picker(cmap, lo, hi):
    """Return a function picking a cell's text color: white on a dark fill, black on a light one."""
    def f(v):
        norm = (v - lo) / (hi - lo) if hi > lo else 0.0
        r, g, b, _ = cmap(float(np.clip(norm, 0, 1)))
        return "white" if (0.2126 * r + 0.7152 * g + 0.0722 * b) < 0.5 else "black"
    return f


def col_normalize(cm):
    cs = cm.sum(axis=0, keepdims=True)
    return np.divide(cm, cs, out=np.zeros_like(cm, dtype=float), where=cs != 0) * 100


def fill_scale(cmap, fill_limits):
    kw = {} if fill_limits is None else {"limits": tuple(fill_limits)}
    return pln.scale_fill_gradientn(colors=grad(cmap), **kw)


def limits_for(values, fill_limits):
    return fill_limits if fill_limits is not None else (float(min(values)), float(max(values)))


# ---------------------------------------------------------------- tox 2x2
def build_tox(spec, fill_limits):
    cmap = make_cmap(spec)
    labels = ["Nontoxic", "Toxic"]
    preds = pd.read_csv(TOX_CSV)
    sub = preds[(preds["model"] == "BC") & (preds["split"] == "Bindcraft")]
    cm = confusion_matrix(sub["label"].to_numpy(), sub["prediction"].to_numpy())
    pct = col_normalize(cm)
    pcts = [float(pct[0, 0]), float(pct[0, 1]), float(pct[1, 0]), float(pct[1, 1])]
    lo, hi = limits_for(pcts, fill_limits)
    tcol = text_picker(cmap, lo, hi)
    df = pd.DataFrame({
        "actual": [labels[i] for i in [0, 0, 1, 1]],
        "predicted": [labels[j] for j in [0, 1, 0, 1]],
        "count": [int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])],
        "percentage": pcts,
        "text_color": [tcol(p) for p in pcts],
    })
    df["count_label"] = df["count"].astype(str)
    df["pct_label"] = "(" + df["percentage"].round(1).astype(str) + "%)"
    fill_lab, cbar = _cbar("% Precision")
    p = (
        pln.ggplot(df, pln.aes(x="predicted", y="actual", fill="percentage"))
        + pln.geom_tile(color=GG["cell_border"], size=1.0)
        + pln.geom_text(pln.aes(label="count_label", color="text_color"), size=FS["cell"],
                        nudge_y=0.0625)
        + pln.geom_text(pln.aes(label="pct_label", color="text_color"), size=FS["cell"],
                        nudge_y=-0.0825)
        + pln.scale_color_identity()
        + fill_scale(cmap, fill_limits)
        + pln.scale_x_discrete(limits=["Toxic", "Nontoxic"], **_expand())
        + pln.scale_y_discrete(limits=["Nontoxic", "Toxic"], **_expand())
        + _coord()
        + pln.labs(x="Predicted", y="Actual", fill=fill_lab)
        + pln.theme_minimal()
        + cm_style("one_col")
        + pln.theme(axis_title=pln.element_text(size=FS["axis"]),
                    axis_text=pln.element_text(size=FS["tick"]),
                    legend_title=pln.element_text(size=FS["legend"]),
                    legend_text=pln.element_text(size=FS["legend"]),
                    panel_border=PANEL_BORDER, **cbar)
    )
    return p, dict(width_in=6.0, aspect=0.82)


# ---------------------------------------------------------------- leah 2x2
def build_leah(spec, fill_limits):
    cmap = make_cmap(spec)
    # BC ToxFilter on the Leah cross-kingdom host-burden set, seed 5132030.
    # Stored label 0 = recovered in the CAR-T screen, 1 = not recovered; stored
    # pred_tox_bcmodel 0 = nontoxic, 1 = toxic. The ticks answer the axis titles, so the
    # rows read Yes / No under "Recovered in CAR-T screen".
    labels = ["Yes", "No"]
    d = pd.read_csv(LEAH_CSV)
    cm = pd.crosstab(d["label"], d["pred_tox_bcmodel"]).reindex(
        index=[0, 1], columns=[0, 1], fill_value=0).to_numpy()
    pct = col_normalize(cm)
    pcts = [float(pct[0, 0]), float(pct[0, 1]), float(pct[1, 0]), float(pct[1, 1])]
    lo, hi = limits_for(pcts, fill_limits)
    tcol = text_picker(cmap, lo, hi)
    df = pd.DataFrame({
        "actual": [labels[i] for i in [0, 0, 1, 1]],
        "predicted": ["Nontoxic", "Toxic", "Nontoxic", "Toxic"],
        "count": [int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])],
        "percentage": pcts,
        "text_color": [tcol(p) for p in pcts],
    })
    df["count_label"] = df["count"].astype(str)
    df["pct_label"] = "(" + df["percentage"].round(1).astype(str) + "%)"
    fill_lab, cbar = _cbar("% of predicted")
    p = (
        pln.ggplot(df, pln.aes(x="predicted", y="actual", fill="percentage"))
        + pln.geom_tile(color=GG["cell_border"], size=1.0)
        + pln.geom_text(pln.aes(label="count_label", color="text_color"), size=FS["cell"],
                        nudge_y=0.070)
        + pln.geom_text(pln.aes(label="pct_label", color="text_color"), size=FS["cell"],
                        nudge_y=-0.080)
        + pln.scale_color_identity()
        + fill_scale(cmap, fill_limits)
        + pln.scale_x_discrete(limits=["Toxic", "Nontoxic"], **_expand())
        + pln.scale_y_discrete(limits=["Yes", "No"], **_expand())
        + _coord()
        + pln.labs(x="Predicted $\\it{E.\\,coli}$ toxicity", y="Recovered in CAR-T screen",
                   fill=fill_lab)
        + pln.theme_minimal()
        + cm_style("one_col")
        + pln.theme(axis_title=pln.element_text(size=FS["axis"]),
                    axis_text=pln.element_text(size=FS["tick"]),
                    legend_title=pln.element_text(size=FS["legend"]),
                    legend_text=pln.element_text(size=FS["legend"]),
                    panel_border=PANEL_BORDER, **cbar)
    )
    return p, dict(width_in=6.0, aspect=0.82)


# ------------------------------------------------- shared 3x3 nat renderer
def build_nat3(spec, fill_limits, cm_counts, actual_order, pred_order,
               fill_col, pct_labels, y_lab, fill_lab, width_in=5.625,
               count_nudge=0.0, pct_nudge=-0.18):
    cmap = make_cmap(spec)
    fill_lab, cbar = _cbar(fill_lab)
    pct = col_normalize(cm_counts)              # % of each predicted class = precision
    n_r, n_c = cm_counts.shape
    vals = [float(pct[i, j]) for i in range(n_r) for j in range(n_c)]
    lo, hi = limits_for(vals, fill_limits)
    tcol = text_picker(cmap, lo, hi)
    rows = []
    for i, actual in enumerate(actual_order):
        for j, pred in enumerate(pred_order):
            v = float(pct[i, j])
            rows.append({
                "actual": actual, "predicted": pred, fill_col: v,
                "text_color": tcol(v),
                "count_label": str(int(cm_counts[i, j])),
                "pct_label": pct_labels[(i, j)],
            })
    df = pd.DataFrame(rows)
    p = (
        pln.ggplot(df, pln.aes(x="predicted", y="actual", fill=fill_col))
        + pln.geom_tile(color=GG["cell_border"], size=1.0)
        + pln.geom_text(pln.aes(label="count_label", color="text_color"), size=FS["cell"],
                        nudge_y=count_nudge)
        + pln.geom_text(pln.aes(label="pct_label", color="text_color"), size=FS["annot"],
                        nudge_y=pct_nudge)
        + pln.scale_color_identity()
        + fill_scale(cmap, fill_limits)
        + pln.scale_x_discrete(limits=pred_order, **_expand())
        + pln.scale_y_discrete(limits=list(reversed(actual_order)), **_expand())
        + pln.labs(x="Predicted", y=y_lab, fill=fill_lab)
        + _coord()
        + pln.theme_minimal()
        + cm_style("one_col")
        + pln.theme(axis_title=pln.element_text(size=FS["axis"]),
                    axis_text=pln.element_text(size=FS["tick"]),
                    axis_text_x=pln.element_text(angle=35, hjust=1, size=FS["tick"]),
                    legend_title=pln.element_text(size=FS["legend"]),
                    legend_text=pln.element_text(size=FS["legend"]),
                    panel_border=PANEL_BORDER, **cbar)
    )
    return p, dict(width_in=width_in, aspect=0.95)


# ---------------- nattest : NatFilter test-set CM (Precision %) ----------
# Counts are READ, not literal. The table is a crosstab of stage 03's own canonical
# predictions, published by:
#     python tools/export_figure_tables.py --panel 3d
# Point at a different one with --nattest-csv.
def build_nattest(spec, fill_limits):
    labels = ["BindCraft", "Metagenomic", "Uniref50"]
    pred_order = ["BindCraft", "Metagenomic", "UniRef50"]
    test_rows = ["bindcraft", "metagenomic", "uniref"]
    if not NATTEST_CSV.exists():
        # FileNotFoundError, not SystemExit: main() catches it per panel, so a missing
        # table skips this matrix instead of killing the whole render.
        raise FileNotFoundError(
            2, "missing -- generate with: python tools/export_figure_tables.py "
               "--panel 3d", str(NATTEST_CSV))
    t = pd.read_csv(NATTEST_CSV)
    counts = (t.pivot(index="actual", columns="predicted", values="count")
              .reindex(index=test_rows, columns=pred_order).to_numpy().astype(int))
    pct = col_normalize(counts)
    pct_labels = {(i, j): f"({pct[i, j]:.1f}%)" for i in range(3) for j in range(3)}
    return build_nat3(spec, fill_limits, counts, labels, labels,
                      "precision", pct_labels, "Actual", "% Precision",
                      count_nudge=0.006, pct_nudge=-0.187)


# ---------------- natgen : NatFilter on generated designs (Recall %) -----
def build_natgen(spec, fill_limits):
    actual_order = ["BindCraft", "RFdiffusion3", "BoltzGen"]
    pred_order = ["BindCraft", "Metagenomic", "UniRef50"]
    summ = pd.read_csv(NATGEN_CSV)
    # Recall and its standard deviation are read from the summary CSV, not recomputed.
    counts = np.zeros((3, 3), dtype=int)
    recall = np.zeros((3, 3))
    pct_labels = {}
    for i, a in enumerate(actual_order):
        for j, pr in enumerate(pred_order):
            r = summ[(summ["actual"] == a) & (summ["predicted"] == pr)].iloc[0]
            counts[i, j] = int(round(float(r["mean_count"])))
            recall[i, j] = float(r["mean_recall_pct"])
            pct_labels[(i, j)] = f"{recall[i, j]:.1f}%"
    # Fill is recall -- the share of each TRUE class -- so this panel builds its own frame
    # rather than calling build_nat3, which fills by share of the predicted class.
    cmap = make_cmap(spec)
    fill_lab, cbar = _cbar("Recall (%)")
    vals = [recall[i, j] for i in range(3) for j in range(3)]
    lo, hi = limits_for(vals, fill_limits)
    tcol = text_picker(cmap, lo, hi)
    rows = []
    for i, a in enumerate(actual_order):
        for j, pr in enumerate(pred_order):
            rows.append({"actual": a, "predicted": pr, "recall": recall[i, j],
                         "text_color": tcol(recall[i, j]),
                         "count_label": str(counts[i, j]), "pct_label": pct_labels[(i, j)]})
    df = pd.DataFrame(rows)
    p = (
        pln.ggplot(df, pln.aes(x="predicted", y="actual", fill="recall"))
        + pln.geom_tile(color=GG["cell_border"], size=1.0)
        + pln.geom_text(pln.aes(label="count_label", color="text_color"), size=FS["cell"],
                        nudge_y=0.085)
        + pln.geom_text(pln.aes(label="pct_label", color="text_color"), size=FS["annot"],
                        nudge_y=-0.110)
        + pln.scale_color_identity()
        + fill_scale(cmap, fill_limits)
        + pln.scale_x_discrete(limits=pred_order, **_expand())
        + pln.scale_y_discrete(limits=list(reversed(actual_order)), **_expand())
        + pln.labs(x="Predicted naturalness class", y="Actual (generation method)", fill=fill_lab)
        + _coord()
        + pln.theme_minimal()
        + cm_style("one_col")
        + pln.theme(axis_title=pln.element_text(size=FS["axis"]),
                    axis_text=pln.element_text(size=FS["tick"]),
                    axis_text_x=pln.element_text(angle=35, hjust=1, size=FS["tick"]),
                    legend_title=pln.element_text(size=FS["legend"]),
                    legend_text=pln.element_text(size=FS["legend"]),
                    legend_background=pln.element_blank(),
                    panel_border=PANEL_BORDER, **cbar)
    )
    return p, dict(width_in=5.625, aspect=0.95)


# ---------------- nat5 : 5-class NatFilter CM, replotted from saved counts ----
# Replots counts already on disk. Do not run train/02_train_natfilter_5class.py to refresh
# this panel -- it is a training script and refitting would overwrite models/5class_run_mfix/.
def build_nat5(spec, fill_limits):
    raw = pd.read_csv(NAT5_CSV)
    actual_order = raw["Actual"].tolist()
    pred_cols = [c for c in raw.columns if c.startswith("Predicted_")]
    pred_order = [c.removeprefix("Predicted_") for c in pred_cols]
    counts = raw[pred_cols].to_numpy(dtype=int)
    pct = col_normalize(counts)
    n = len(actual_order)
    pct_labels = {(i, j): f"({pct[i, j]:.1f}%)" for i in range(n) for j in range(len(pred_order))}
    return build_nat3(spec, fill_limits, counts, actual_order, pred_order,
                      "precision", pct_labels, "Actual (generation method)",
                      "Precision\n(%)", width_in=9.0)


BUILDERS = {
    "tox":     (build_tox,     TOX_PALETTE,     TOX_FILL_LIMITS),
    "natgen":  (build_natgen,  NATGEN_PALETTE,  NATGEN_FILL_LIMITS),
    "nattest": (build_nattest, NATTEST_PALETTE, NATTEST_FILL_LIMITS),
    "leah":    (build_leah,    LEAH_PALETTE,    LEAH_FILL_LIMITS),
    "nat5":    (build_nat5,    NAT5_PALETTE,    NAT5_FILL_LIMITS),
}


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--keys", nargs="+", default=None,
                    help="Which matrices to render (default: the module's RENDER list).")
    ap.add_argument("--natgen-csv", type=Path, default=None,
                    help="Override the Fig 4b source CSV (not a directory): the tracked "
                         "_canonical copy published by tools/export_figure_tables.py "
                         "--panel 4b, whose raw input eval_natfilter_3class_on_generated.py "
                         "writes into its _natrelaxed output dir.")
    ap.add_argument("--nattest-csv", type=Path, default=None,
                    help="Override the Fig 3d source table, written by "
                         "tools/export_figure_tables.py --panel 3d.")
    ap.add_argument("--leah-csv", type=Path, default=None,
                    help="Override the Fig 4d source table (slim 04b predictions, written "
                         "by tools/export_figure_tables.py --panel 4e).")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Where to write (default: the module's RENDERS dir).")
    a = ap.parse_args()
    global NATGEN_CSV, NATTEST_CSV, LEAH_CSV, RENDERS
    if a.natgen_csv:
        NATGEN_CSV = a.natgen_csv
        print(f"natgen source -> {NATGEN_CSV}")
    if a.nattest_csv:
        NATTEST_CSV = a.nattest_csv
        print(f"nattest source -> {NATTEST_CSV}")
    if a.leah_csv:
        LEAH_CSV = a.leah_csv
        print(f"leah source -> {LEAH_CSV}")
    if a.out_dir:
        RENDERS = a.out_dir
        RENDERS.mkdir(parents=True, exist_ok=True)
    # A missing input skips just that panel instead of killing the render; the non-zero
    # exit code at the end keeps the skip from passing unnoticed.
    failed = []
    for key in (a.keys or RENDER):
        builder, spec, limits = BUILDERS[key]
        try:
            plot, save_kw = builder(spec, limits)
        except FileNotFoundError as e:
            failed.append((key, e.filename or str(e)))
            print(f"[{key:7s}] SKIPPED -- missing input: {e.filename or e}")
            continue
        stem = str(RENDERS / f"cm_playground_{key}")
        save_plotnine(plot, stem, **save_kw)
        print(f"[{key:7s}] palette={spec!r}  fill_limits={limits}  ->  {stem}.png")
    if failed:
        print(f"\n{len(failed)} of {len(a.keys or RENDER)} panel(s) skipped:")
        for key, src in failed:
            print(f"  {key:7s} needs {src}")
        print("See FIGURES.md for the producer of each input.")
        sys.exit(1)


if __name__ == "__main__":
    main()
