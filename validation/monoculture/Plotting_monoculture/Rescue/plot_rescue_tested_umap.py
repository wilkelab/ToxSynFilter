#!/usr/bin/env python3
"""
Two-panel rescue UMAP: each toxic parent and the variants that were actually CLONED AND
TESTED on the monoculture plate, coloured by MPNN temperature.

This is the wet-lab counterpart of Fig 6b
(ToxNatFilterPipeline/bindcraft_rescue_pipeline/07c_plot_temp_panels_umap_grouped.py).
6b shows all ~2,000 MPNN variants per temperature bin; this shows the handful that were
carried through to a growth assay -- one panel per parent, so each parent sits with its own
descendants.

Everything visual is deliberately inherited from 6b so the two figures read as one pair:
  * the same combined UMAP cache, so coordinates are identical (no re-fit)
  * the same Designed / Natural backdrop colours (#DFBEED / #A0D6AD)
  * the same white star for the parent binder
  * the same plasma 6-bin temperature ramp, so a temperature keeps its colour across
    figures. Only the temperatures actually tested get a legend key.
The one deliberate difference: tested variants are drawn at the SAME marker size as the
parent star (--point-size, default 120) rather than 6b's small dots, because there are
~5 of them per panel rather than 2,000.

Which variants were tested comes from the `mpnn_variant_id` column of
pooled/rescue_pooled_tidy.csv (written by tidy_monoculture_od.py in this directory) -- the
same table the growth-curve figures use, so the two cannot disagree about what was on the
plate. It was the per-plate rescue_monoculture_od_tidy.csv until 2026-09-07, when the tidy
script stopped writing per-plate tables; the pooled table covers both replicates, and the
tested set is the same either way (the same 10 variants are on both plates).

Writes:
  <stem>.png   two panels, one per parent

Usage:
    python plot_rescue_tested_umap.py
    python plot_rescue_tested_umap.py --point-size 160 --bg-subsample 20000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]                   # .../ToxicityFilter_mfix  (depth-4 script)
sys.path.insert(0, str(REPO))
from figures.figure_style import apply_style, FS, save_figure  # noqa: E402
from data_paths import RESCUE_UMAP_CACHE  # noqa: E402

DEFAULT_TIDY = HERE / "pooled" / "rescue_pooled_tidy.csv"

# Backdrop grouping and colours: identical to 07c's CONFIG["group_colors"].
GROUP_MEMBERS = [
    ("Designed", ["BindCraft", "Boltzgen", "RFDiffusion3"]),
    ("Natural",  ["Metagenomically mined", "Uniref50 (control)"]),
]
GROUP_COLORS = {"Designed": "#DFBEED", "Natural": "#A0D6AD"}
BG_DRAW_ORDER = ["Natural", "Designed"]   # first = bottom layer
PARENT_GROUP = "parent (control)"

# plasma sampled at 6 even points -- the same ramp and slot order 07c uses for Fig 6b.
TEMP_BINS = [0.3, 0.5, 0.7, 1.0, 10.0, 100.0]
TEMP_LABELS = ["T=0.3", "T=0.5", "T=0.7", "T=1.0", "T=10", "T=100"]
TEMP_COLORS = dict(zip(
    TEMP_LABELS,
    ["#0d0887", "#6a00a8", "#b12a90", "#e16462", "#fca636", "#f0f921"]))


def temp_label(t: float) -> str:
    for bin_t, lab in zip(TEMP_BINS, TEMP_LABELS):
        if abs(t - bin_t) < 1e-9:
            return lab
    raise ValueError(f"MPNN temperature {t} is not on the ladder {TEMP_BINS}")


def parse_mid(mid: str):
    """'T01A1011|temp=0.5|mpnn_sample=000510|source=x.pdb' -> (parent, '0.5', '000510')."""
    head, *rest = mid.split("|")
    kv = dict(p.split("=", 1) for p in rest if "=" in p)
    return head, kv.get("temp"), kv.get("mpnn_sample")


def parse_safe_name(safe_name: str):
    """'T01A1011_t0p5_n000784' -> (parent, '0.5', '000784', 0.5)."""
    parent, temp_tok, samp_tok = safe_name.split("_")
    temp = f"{temp_tok[1]}.{temp_tok[3]}"
    return parent, temp, samp_tok[1:], float(temp)


def load_tested(tidy_path: Path):
    """Tested variants per parent, from the tidy table the growth figures use."""
    import pandas as pd
    if not tidy_path.exists():
        sys.exit(f"missing {tidy_path} -- run tidy_monoculture_od.py in this directory first")
    t = pd.read_csv(tidy_path)
    for col in ("mpnn_variant_id", "family", "mpnn_temperature"):
        if col not in t.columns:
            sys.exit(f"{tidy_path.name} has no `{col}` column -- regenerate it with "
                     f"Rescue/tidy_monoculture_od.py")
    v = (t.loc[t["mpnn_variant_id"].notna(),
               ["construct_id", "mpnn_variant_id", "family", "mpnn_temperature"]]
         .drop_duplicates("construct_id").sort_values("construct_id"))
    if v.empty:
        sys.exit(f"{tidy_path.name} has no mapped variants -- fill in RESCUE_VARIANT in "
                 f"tidy_monoculture_od.py")
    print(f"tested variants from {tidy_path.name}: {len(v)}")
    return v


def load_cache():
    if not RESCUE_UMAP_CACHE.exists():
        sys.exit(f"missing UMAP cache: {RESCUE_UMAP_CACHE}")
    z = np.load(RESCUE_UMAP_CACHE, allow_pickle=True)
    bg_emb = z["bg_emb"]
    bg_ds = np.array([str(x) for x in z["bg_groups"].tolist()])
    m_emb = z["m_emb"]
    mids = [str(x) for x in z["mids"].tolist()]
    mg = np.array([str(x) for x in z["mgroups"].tolist()])
    print(f"cache: {len(bg_emb):,} backdrop pts, {len(m_emb):,} rescue pts")
    return bg_emb, bg_ds, m_emb, mids, mg


def subsample_idx(bg_ds, cap, seed=0):
    """Deterministic per-dataset subsample, matching 07c so density is comparable."""
    rng = np.random.default_rng(seed)
    out = {}
    for _g, names in GROUP_MEMBERS:
        for name in names:
            idx = np.where(bg_ds == name)[0]
            if cap and len(idx) > cap:
                idx = rng.choice(idx, cap, replace=False)
            out[name] = idx
    return out


def locate(tested, m_emb, mids, mg):
    """Map each tested variant to its cached UMAP point; collect parent stars too."""
    index = {}
    parents = {}
    for i, mid in enumerate(mids):
        par, temp, samp = parse_mid(mid)
        if mg[i] == PARENT_GROUP:
            parents.setdefault(par, []).append(i)
        elif temp is not None and samp is not None:
            index[(par, temp, samp)] = i

    rows, missing = [], []
    for _, r in tested.iterrows():
        par, temp, samp, tval = parse_safe_name(r["mpnn_variant_id"])
        i = index.get((par, temp, samp))
        if i is None:
            missing.append(r["mpnn_variant_id"])
            continue
        rows.append({"construct_id": r["construct_id"], "parent": par,
                     "label": temp_label(tval), "xy": m_emb[i]})
    if missing:
        print(f"  WARNING: not in the UMAP cache, so not plotted: {missing}",
              file=sys.stderr)
    for par, idx in parents.items():
        print(f"  parent {par}: {len(idx)} star point(s), "
              f"{sum(r['parent'] == par for r in rows)} tested variant(s)")
    return rows, {p: m_emb[i] for p, i in parents.items()}


def render(bg_emb, bg_ds, rows, parent_xy, order, args):
    apply_style()
    keep = subsample_idx(bg_ds, args.bg_subsample)
    members = {g: names for g, names in GROUP_MEMBERS}

    px = args.pad_frac * (bg_emb[:, 0].max() - bg_emb[:, 0].min())
    py = args.pad_frac * (bg_emb[:, 1].max() - bg_emb[:, 1].min())
    xlim = (bg_emb[:, 0].min() - px, bg_emb[:, 0].max() + px)
    ylim = (bg_emb[:, 1].min() - py, bg_emb[:, 1].max() + py)

    ncol = len(order)
    mL, mR, mT, mB = 0.095, args.right_margin, 0.985, 0.13
    base_w = args.col_w * ncol
    cell_w = base_w * (mR - mL) / ncol
    base_h = cell_w / (mT - mB)                      # square flush cells, one row
    fig, axes = plt.subplots(1, ncol, figsize=(base_w, base_h),
                             sharex=True, sharey=True, squeeze=False)
    axf = axes.ravel()

    for ax, parent in zip(axf, order):
        for zi, gname in enumerate(BG_DRAW_ORDER):
            for name in members[gname]:
                idx = keep[name]
                ax.scatter(bg_emb[idx, 0], bg_emb[idx, 1], s=args.bg_point_size,
                           c=[GROUP_COLORS[gname]], alpha=1.0, linewidths=0,
                           rasterized=True, zorder=1 + zi)
        for r in [r for r in rows if r["parent"] == parent]:
            ax.scatter(r["xy"][0], r["xy"][1], s=args.point_size,
                       c=[TEMP_COLORS[r["label"]]], edgecolors="black",
                       linewidths=args.edge_width, zorder=4)
        if parent in parent_xy:
            xy = parent_xy[parent]          # (n_parent_points, 2); normally n=1
            ax.scatter(xy[:, 0], xy[:, 1], s=args.point_size, marker="*", color="white",
                       edgecolors="black", linewidths=args.parent_edge_width, zorder=5)
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        ax.set_xticks(args.xticks); ax.set_yticks(args.yticks)
        ax.tick_params(labelsize=FS["tick"])
        ax.text(0.045, 0.955, parent, transform=ax.transAxes, fontsize=FS["tick"],
                va="top", ha="left", zorder=6,
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.6))
        ax.label_outer()

    fig.subplots_adjust(left=mL, right=mR, top=mT, bottom=mB, wspace=0.0)
    fig.supxlabel("UMAP-1", fontsize=FS["axis"], x=(mL + mR) / 2, y=0.035)
    fig.supylabel("UMAP-2", fontsize=FS["axis"], x=0.02, y=(mB + mT) / 2)

    group_handles = [Line2D([0], [0], marker="o", linestyle="", markersize=9,
                            markerfacecolor=GROUP_COLORS[g], markeredgecolor="none",
                            label=g)
                     for g, _n in GROUP_MEMBERS]
    group_handles.append(Line2D([0], [0], marker="*", linestyle="", markersize=12,
                                markerfacecolor="white", markeredgecolor="black",
                                markeredgewidth=args.parent_edge_width,
                                label="Parent Sequence"))
    present = [l for l in TEMP_LABELS if l in {r["label"] for r in rows}]
    temp_handles = [Line2D([0], [0], marker="o", linestyle="", markersize=9,
                           markerfacecolor=TEMP_COLORS[l], markeredgecolor="black",
                           markeredgewidth=0.3, label=l)
                    for l in present]

    leg1 = fig.legend(handles=group_handles, loc="center left",
                      bbox_to_anchor=args.group_legend_anchor, fontsize=FS["legend"],
                      frameon=True, title="Group", title_fontsize=FS["legend"])
    fig.add_artist(leg1)
    fig.legend(handles=temp_handles, loc="center left",
               bbox_to_anchor=args.temp_legend_anchor, fontsize=FS["legend"],
               frameon=True, title="Temperature", title_fontsize=FS["legend"])

    out = args.outdir / args.stem
    args.outdir.mkdir(parents=True, exist_ok=True)
    w, h = save_figure(fig, str(out), width_class=args.width_class)
    plt.close(fig)
    print(f"wrote {out}.png  ({w:.3f} x {h:.3f} in)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tidy", type=Path, default=DEFAULT_TIDY)
    ap.add_argument("--outdir", type=Path, default=HERE)
    ap.add_argument("--stem", default="rescue_tested_umap")
    ap.add_argument("--point-size", type=float, default=120,
                    help="marker size for the tested variants; the parent star uses the "
                         "same value so they read as the same scale (default 120)")
    ap.add_argument("--bg-point-size", type=float, default=1.5)
    ap.add_argument("--bg-subsample", type=int, default=12000,
                    help="cap per backdrop dataset (0 = keep all); 12000 matches Fig 6b")
    ap.add_argument("--edge-width", type=float, default=0.5)
    ap.add_argument("--parent-edge-width", type=float, default=0.6)
    ap.add_argument("--pad-frac", type=float, default=0.04)
    ap.add_argument("--xticks", nargs="*", type=float, default=[0, 5, 10])
    ap.add_argument("--yticks", nargs="*", type=float, default=[-5, 0, 5, 10])
    ap.add_argument("--right-margin", type=float, default=0.74)
    ap.add_argument("--group-legend-anchor", nargs=2, type=float, default=(0.755, 0.70))
    ap.add_argument("--temp-legend-anchor", nargs=2, type=float, default=(0.755, 0.32))
    ap.add_argument("--col-w", type=float, default=3.0)
    ap.add_argument("--width-class", default="two_col",
                    choices=["one_col", "intermediate", "two_col"])
    args = ap.parse_args()

    tested = load_tested(args.tidy)
    bg_emb, bg_ds, m_emb, mids, mg = load_cache()
    rows, parent_xy = locate(tested, m_emb, mids, mg)
    if not rows:
        sys.exit("no tested variant could be located in the UMAP cache")

    order = sorted({r["parent"] for r in rows})
    counts = {p: sum(r["parent"] == p for r in rows) for p in order}
    print("panels: " + ", ".join(f"{p} (n={counts[p]})" for p in order))
    render(bg_emb, bg_ds, rows, parent_xy, order, args)


if __name__ == "__main__":
    main()
