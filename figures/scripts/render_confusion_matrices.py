#!/usr/bin/env python
"""Render five manuscript confusion matrices from saved counts and summaries.

Panels: tox (3c), natgen (4b), nattest (3d), leah (4d), and nat5 (supplemental).
natgen uses row-normalized recall; nattest and nat5 use precision normalization.
CONFIG supplies palettes and fill ranges. See FIGURES.md for input provenance.
"""

# ======================================================================
# ============================  CONFIG  ================================
# ======================================================================
# Render only the ones you're tuning (comment out the rest to go faster):
RENDER = ["tox", "natgen", "nattest", "leah", "nat5"]

# Palettes come from the repo-root colors.py so the pipeline CMs and these
# manuscript panels stay in sync — change the ramp there, not here.
import sys as _sys                                                   # noqa: E402
from pathlib import Path                                             # noqa: E402


_REPO = next((_p for _p in Path(__file__).resolve().parents
              if (_p / "data_paths.py").exists() and (_p / "colors.py").exists()), None)
if _REPO is None:
    raise RuntimeError(f"repo root not found above {Path(__file__).resolve()}")


_sys.path.insert(0, str(_REPO))
from colors import TOX_CM_CMAP, NATURALNESS_CM_PALETTE               # noqa: E402

# ---- tox : 2x2 ToxFilter (BC / Bindcraft) --------------------------------
TOX_PALETTE     = TOX_CM_CMAP   # ColorBrewer BuPu (also colors leah, which = TOX_PALETTE)
# alt cubehelix BuPu-approx: dict(start=0.8, rot=-0.45, gamma=1.05, hue=1.0, dark=0.15, light=0.98, reverse=False)
TOX_FILL_LIMITS = (0, 100)      # ToxFilter CM is drawn on a fixed 0-100% scale

# ---- natgen : 3x3 NatFilter on generated designs (Recall %) --------------
NATGEN_PALETTE     = NATURALNESS_CM_PALETTE   # cubehelix kwargs, see colors.py
NATGEN_FILL_LIMITS = None       # None = auto-range to the data

# ---- nattest : 3x3 NatFilter on the test set (Precision %) ---------------
NATTEST_PALETTE     = NATGEN_PALETTE
NATTEST_FILL_LIMITS = None

# ---- nat5 : 5x5 NatFilter (BindCraft/BoltzGen/RFdiffusion3/Meta/UniRef) ---
NAT5_PALETTE     = NATGEN_PALETTE
NAT5_FILL_LIMITS = None

# ---- leah : 2x2 ToxFilter (BC) on the Leah cross-kingdom host-burden set --
LEAH_PALETTE     = TOX_PALETTE   # shares the ToxFilter palette (per request)
LEAH_FILL_LIMITS = (0, 100)      # native Leah CM scale is fixed 0-100%
# ======================================================================
# =========================  END CONFIG  ==============================
# ======================================================================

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
    """Return f(value)->'white'/'black' using the mapped cell luminance."""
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
    labels = ["nontoxic", "toxic"]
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
    p = (
        pln.ggplot(df, pln.aes(x="predicted", y="actual", fill="percentage"))
        + pln.geom_tile(color="#888888", size=1.0)
        + pln.geom_text(pln.aes(label="count_label", color="text_color"), size=15)
        + pln.geom_text(pln.aes(label="pct_label", color="text_color"), size=13, nudge_y=-0.15)
        + pln.scale_color_identity()
        + fill_scale(cmap, fill_limits)
        + pln.scale_x_discrete(limits=["toxic", "nontoxic"])
        + pln.scale_y_discrete(limits=["nontoxic", "toxic"])
        + pln.coord_equal()
        + pln.labs(x="Predicted", y="Actual", fill="% of predicted")
        + pln.theme_minimal()
        + cm_style("one_col")
        + pln.theme(axis_title=pln.element_text(size=15), axis_text=pln.element_text(size=13),
                    legend_title=pln.element_text(size=12), legend_text=pln.element_text(size=11))
    )
    return p, dict(width_in=6.0, aspect=0.82)


# ---------------------------------------------------------------- leah 2x2
def build_leah(spec, fill_limits):
    cmap = make_cmap(spec)
    # BC ToxFilter on the Leah cross-kingdom host-burden set, seed 5132030.
    # rows = actual [recovered, not recovered]; cols = predicted [nontoxic, toxic].
    # Counts reconcile exactly to the displayed column-normalized % of predicted.
    #
    # Read from the tracked table rather than a literal. These counts were
    # `np.array([[4020, 13], [4723, 205]])` until 2026-10-18 -- the same defect fixed
    # for 3d on 2026-10-14, which left that panel unable to respond to a rule change.
    # The table was already tracked for 4e, so this cost no new data; the derived
    # matrix is identical to the retired literal (verified, 8,961 rows).
    labels = ["recovered", "not recovered"]
    d = pd.read_csv(LEAH_CSV)
    cm = pd.crosstab(d["label"], d["pred_tox_bcmodel"]).reindex(
        index=[0, 1], columns=[0, 1], fill_value=0).to_numpy()
    pct = col_normalize(cm)
    pcts = [float(pct[0, 0]), float(pct[0, 1]), float(pct[1, 0]), float(pct[1, 1])]
    lo, hi = limits_for(pcts, fill_limits)
    tcol = text_picker(cmap, lo, hi)
    df = pd.DataFrame({
        "actual": [labels[i] for i in [0, 0, 1, 1]],
        "predicted": ["nontoxic", "toxic", "nontoxic", "toxic"],
        "count": [int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])],
        "percentage": pcts,
        "text_color": [tcol(p) for p in pcts],
    })
    df["count_label"] = df["count"].astype(str)
    df["pct_label"] = "(" + df["percentage"].round(1).astype(str) + "%)"
    p = (
        pln.ggplot(df, pln.aes(x="predicted", y="actual", fill="percentage"))
        + pln.geom_tile(color="#888888", size=1.0)
        + pln.geom_text(pln.aes(label="count_label", color="text_color"), size=15)
        + pln.geom_text(pln.aes(label="pct_label", color="text_color"), size=13, nudge_y=-0.15)
        + pln.scale_color_identity()
        + fill_scale(cmap, fill_limits)
        + pln.scale_x_discrete(limits=["toxic", "nontoxic"])
        + pln.scale_y_discrete(limits=["recovered", "not recovered"])
        + pln.coord_fixed(ratio=1)
        + pln.labs(x="Predicted $\\it{E.\\,coli}$ toxicity", y="Actual CAR-T recovery",
                   fill="% of predicted")
        + pln.theme_minimal()
        + cm_style("one_col")
        + pln.theme(axis_title=pln.element_text(size=15), axis_text=pln.element_text(size=13),
                    legend_title=pln.element_text(size=12), legend_text=pln.element_text(size=11))
    )
    return p, dict(width_in=6.0, aspect=0.82)


# ------------------------------------------------- shared 3x3 nat renderer
def build_nat3(spec, fill_limits, cm_counts, actual_order, pred_order,
               fill_col, pct_labels, y_lab, fill_lab, width_in=5.625):
    cmap = make_cmap(spec)
    pct = col_normalize(cm_counts)              # every nat CM is column-normalized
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
        + pln.geom_tile(color="#888888", size=1.0)
        + pln.geom_text(pln.aes(label="count_label", color="text_color"), size=15)
        + pln.geom_text(pln.aes(label="pct_label", color="text_color"), size=13, nudge_y=-0.18)
        + pln.scale_color_identity()
        + fill_scale(cmap, fill_limits)
        + pln.scale_x_discrete(limits=pred_order)
        + pln.scale_y_discrete(limits=list(reversed(actual_order)))
        + pln.labs(x="Predicted", y=y_lab, fill=fill_lab)
        + pln.coord_fixed(ratio=1)
        + pln.theme_minimal()
        + cm_style("one_col")
        + pln.theme(axis_title=pln.element_text(size=15), axis_text=pln.element_text(size=13),
                    axis_text_x=pln.element_text(angle=35, hjust=1, size=13),
                    legend_title=pln.element_text(size=12), legend_text=pln.element_text(size=11))
    )
    return p, dict(width_in=width_in, aspect=0.95)


# ---------------- nattest : NatFilter test-set CM (Precision %) ----------
# Counts are READ, not literal. They were a hardcoded array until 2026-10-14, which made this
# the one panel in the repo whose numbers could not respond to a rule change at all -- its
# UniRef50 column stayed frozen under every threshold. Regenerate the table with:
#     python tools/natfilter_cm_tables.py --arm {none,meta,natural}
# and point at a specific one with --nattest-csv. The filename records the rule, because
# nothing inside the file does.
def build_nattest(spec, fill_limits):
    labels = ["BindCraft", "Metagenomic", "Uniref50"]
    pred_order = ["BindCraft", "Metagenomic", "UniRef50"]
    test_rows = ["bindcraft", "metagenomic", "uniref"]
    if not NATTEST_CSV.exists():
        # FileNotFoundError, not SystemExit: main() isolates per key on that type, so a
        # missing 3d table must not take the other four matrices down with it.
        raise FileNotFoundError(
            2, "missing -- generate with: python tools/natfilter_cm_tables.py "
               "--arm natural", str(NATTEST_CSV))
    t = pd.read_csv(NATTEST_CSV)
    counts = (t.pivot(index="actual", columns="predicted", values="count")
              .reindex(index=test_rows, columns=pred_order).to_numpy().astype(int))
    pct = col_normalize(counts)
    pct_labels = {(i, j): f"({pct[i, j]:.1f}%)" for i in range(3) for j in range(3)}
    return build_nat3(spec, fill_limits, counts, labels, labels,
                      "precision", pct_labels, "Actual", "Precision\n(%)")


# ---------------- natgen : NatFilter on generated designs (Recall %) -----
def build_natgen(spec, fill_limits):
    actual_order = ["BindCraft", "RFdiffusion3", "BoltzGen"]
    pred_order = ["BindCraft", "Metagenomic", "UniRef50"]
    summ = pd.read_csv(NATGEN_CSV)
    # recall% and ±std come straight from the summary CSV; recolor only.
    counts = np.zeros((3, 3), dtype=int)
    recall = np.zeros((3, 3))
    pct_labels = {}
    for i, a in enumerate(actual_order):
        for j, pr in enumerate(pred_order):
            r = summ[(summ["actual"] == a) & (summ["predicted"] == pr)].iloc[0]
            counts[i, j] = int(round(float(r["mean_count"])))
            recall[i, j] = float(r["mean_recall_pct"])
            pct_labels[(i, j)] = f"{recall[i, j]:.1f}% ± {float(r['std_recall_pct']):.1f}"
    # natgen fill is ROW-normalized recall (not column) — build rows directly.
    cmap = make_cmap(spec)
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
        + pln.geom_tile(color="#888888", size=1.0)
        + pln.geom_text(pln.aes(label="count_label", color="text_color"), size=15, nudge_y=0.15)
        + pln.geom_text(pln.aes(label="pct_label", color="text_color"), size=10, nudge_y=-0.18)
        + pln.scale_color_identity()
        + fill_scale(cmap, fill_limits)
        + pln.scale_x_discrete(limits=pred_order)
        + pln.scale_y_discrete(limits=list(reversed(actual_order)))
        + pln.labs(x="Predicted naturalness class", y="Actual (generation method)", fill="Recall\n(%)")
        + pln.coord_fixed(ratio=1)
        + pln.theme_minimal()
        + cm_style("one_col")
        + pln.theme(axis_title=pln.element_text(size=15), axis_text=pln.element_text(size=13),
                    axis_text_x=pln.element_text(angle=35, hjust=1, size=13),
                    legend_title=pln.element_text(size=12), legend_text=pln.element_text(size=11),
                    legend_background=pln.element_blank())
    )
    return p, dict(width_in=5.625, aspect=0.95)


# ---------------- nat5 : 5-class NatFilter CM, replotted from saved counts ----
# Render-only path for the 5-class matrix. Its generator
# (ToxNatFilterPipeline/train/02_train_natfilter_5class.py) is a TRAINING script: running it to
# refresh the panel would refit the SVM and rewrite models/5class_run_mfix/. The counts are
# already on disk, so rebuild from those instead -- same rule as every other CM here.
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
                    help="Override the Fig 4b source table, e.g. the _canonical dir written "
                         "by eval_natfilter_3class_on_generated.py --nat-threshold 0.2.")
    ap.add_argument("--nattest-csv", type=Path, default=None,
                    help="Override the Fig 3d source table, written by "
                         "tools/natfilter_cm_tables.py --arm {none,meta,natural}.")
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
    # Render each key independently. `tox` is first in RENDER, and until 2026-10-18 a
    # missing TOX_CSV raised straight out of this loop and took 3d, 4b, 4d and nat5 with
    # it -- four main panels lost to one absent file. Report and continue instead, and
    # exit non-zero at the end so a broken input is never silently skipped.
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
