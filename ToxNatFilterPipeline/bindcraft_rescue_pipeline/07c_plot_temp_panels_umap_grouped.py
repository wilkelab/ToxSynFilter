#!/usr/bin/env python3
"""
Gap-free 2x3 temperature-panel UMAP (a restyle of 07b) built for fast color iteration.

Same data as 07b: reads the EXACT UMAP coordinates the combined figure used
(combined_final/umap_cache.npz, from 07_plot_rescue_umap.py) and splits the rescue
points by temperature into one panel each -- no UMAP re-fit.

Differences from 07b (all driven by the CONFIG block below so you can iterate freely):
  * Background is REGROUPED into two classes and drawn with a single HSL-DESATURATED color
    each, so the temperature points pop:
        Designed = BindCraft + Boltzgen + RFDiffusion3   (colors.GENERATED)
        Natural  = Metagenomically mined + Uniref50      (colors.NATURAL)
  * Panels are packed FLUSH (no gaps); the per-panel temperature title moves into a small
    in-corner label so hspace can be 0.
  * A separate DISCRETE temperature legend (T=0.3 ... T=100) sits beside the group legend.
The parent binders are overlaid on every panel as white/black stars ("Parent Sequences").

By default both parents' variants are pooled into each panel (the original figure). Use
--parent to split the SAME figure per parent binder: only that parent's MPNN siblings are
drawn, and only that parent's star. The background and axis limits are identical across
parents, so the per-parent figures are directly comparable.

CPU only. Edit CONFIG or override the common knobs on the CLI (see argparse at bottom):
    python 07c_plot_temp_panels_umap_grouped.py --cmap plasma --bg-sat 0.35 --bg-light 1.12
    python 07c_plot_temp_panels_umap_grouped.py --sweep plasma,viridis,cividis
    python 07c_plot_temp_panels_umap_grouped.py --parent each        # one figure per parent
    python 07c_plot_temp_panels_umap_grouped.py --parent T01A1011    # just that parent
"""
import sys, colorsys, argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mc
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from colors import GENERATED, NATURAL                       # working-tree palette (edit colors.py)
from figures.figure_style import apply_style, FS, save_figure  # shared manuscript convention

# ---- data locations (same combined cache 07b uses) --------------------------------------
CACHE = Path("/stor/home/dhc837/ToxFilter_data/bindcraft_rescue_mfix_T10/combined_final/umap_cache.npz")

# ---- background regrouping: which datasets fall in each group (edit COLORS in CONFIG below) ----
GROUP_MEMBERS = [
    ("Designed", ["BindCraft", "Boltzgen", "RFDiffusion3"]),
    ("Natural",  ["Metagenomically mined", "Uniref50 (control)"]),
]

# ---- temperature bins: (panel key, display label, temp-group key as written by 07) ----
BINS = [
    ("0.3",    "T=0.3",  "T=0.3"),
    ("0.5",    "T=0.5",  "T=0.5"),
    ("0.7",    "T=0.7",  "T=0.7"),
    ("1.0",    "T=1.0",  "T=1.0"),
    ("10",     "T=10",   "T=10.0"),
    ("100fix", "T=100",  "T=100.0"),
    # T=100 (no fix) intentionally excluded from the panel figure (07b convention).
]
PARENT_GROUP = "parent (control)"   # group name written into the cache by 07
PARENT_LABEL = "Parent Sequences"
PARENT_LABEL_ONE = "Parent Sequence"     # used when a single parent is plotted (--parent)

# =========================================================================================
# CONFIG -- edit freely; the most-iterated knobs are also exposed on the CLI at the bottom.
# =========================================================================================
CONFIG = {
    # --- output ---
    "out_dir":  "/stor/home/dhc837/ToxFilter_data/bindcraft_rescue_mfix_T10/combined_final/temp_panels_grouped",
    "out_stem": "umap_temp_grid_grouped",
    "sweep":    [],            # e.g. ["plasma","viridis","cividis"] -> one figure per cmap; [] = single

    # --- parent binder split ---
    #   "all"  = pool every parent's siblings into each panel (original figure)
    #   "each" = render one separate figure per parent found in the cache
    #   "<ID>" = just that parent, e.g. "T01A1011" (matched case-insensitively)
    "parent":   "all",

    # --- BASE COLORS: edit these hex values right here; no need to touch colors.py ---
    #   defaults come from colors.py (working-tree). Handy alternatives:
    #     {"Designed": "#AD77C0", "Natural": "#349470"}  # current purple / teal
    "group_colors": {"Designed": "#DFBEED", "Natural": "#A0D6AD"},

    # --- temperature colormap (one color per bin, evenly sampled lo..hi) ---
    "cmap":     "plasma",
    "cmap_lo":  0.0,
    "cmap_hi":  1.0,
    # Override the colormap with explicit per-bin colors (must be exactly len(BINS)=6 hex strings);
    # None = use the colormap above. e.g. ["#0d0887","#6a00a8","#b12a90","#e16462","#fca636","#f0f921"]
    "temp_colors": None,

    # --- background: HSL-unsaturated Designed / Natural ---
    "bg_saturation":  1,    # x HLS saturation (0=gray .. 1=original hue)
    "bg_lightness":   1,    # x HLS lightness  (>1 = lighter, so temp points pop)
    "bg_alpha":       1,
    "bg_point_size":  1.5,
    "bg_subsample":   12000,   # cap per source dataset (0/None = keep all)
    "bg_draw_order":  ["Natural", "Designed"],  # first = bottom layer, last = drawn ON TOP

    # --- temperature (foreground) points ---
    "fg_point_size":  9,
    "fg_alpha":       0.90,
    "fg_edge_color":  "black",
    "fg_edge_width":  0.22,

    # --- parent stars (overlaid on every panel) ---
    "parent_size":       120,
    "parent_edge_width": 0.6,

    # --- grid + gaps ---
    "ncol":             3,
    "wspace":           0.0,   # 0 = flush horizontally
    "hspace":           0.0,   # 0 = flush vertically
    "panel_aspect":     "square", # "square" (flush + each panel square) | "auto" (fill cell) | "equal" (data-equal)
    "panel_label_mode": "corner", # "corner" (in-panel, allows gap=0) | "title" (above) | "none"
    "panel_label_xy":   (0.045, 0.955),  # axes-fraction anchor for corner label
    "pad_frac":         0.04,  # data-range padding for the shared x/y limits
    # Interior tick positions kept away from the flush seams so edge labels never collide.
    # Set to None to let matplotlib choose (may re-introduce seam overlap when gap=0).
    "xticks":           [0, 5, 10],
    "yticks":           [-5, 0, 5, 10],

    # --- legends (figure fractions; sit in the reserved right margin) ---
    "right_margin":        0.74,   # axes grid occupies [0, right_margin]; legends go right of it
    "legend_uses_desat":   True,   # legend chips match the on-plot desaturated color
    "group_legend_anchor": (0.755, 0.70),
    "temp_legend_anchor":  (0.755, 0.32),

    # --- physical size (ratio sets panel shape; save_figure rescales width to width_class) ---
    "col_w":       3.0,
    "row_h":       3.0,
    "width_class": "two_col",
}


# ---- helpers ----------------------------------------------------------------------------
def hsl_unsaturate(hex_color, sat_mult, light_mult):
    """Convert a hex color to HLS, scale saturation (and lightness), return an RGB tuple."""
    r, g, b = mc.to_rgb(hex_color)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    l = max(0.0, min(1.0, l * light_mult))
    s = max(0.0, min(1.0, s * sat_mult))
    return colorsys.hls_to_rgb(h, l, s)


def load_cache():
    if not CACHE.exists():
        sys.exit(f"ERROR: combined cache not found: {CACHE}. Run combine_final_umap.sh first.")
    z = np.load(CACHE, allow_pickle=True)
    bg_emb = z["bg_emb"]
    bg_ds = np.array([str(x) for x in z["bg_groups"].tolist()])
    m_emb = z["m_emb"]
    mg = np.array([str(x) for x in z["mgroups"].tolist()])
    # rescue ids look like "T01A1011|temp=0.3|mpnn_sample=000001|source=....pdb"
    # -> the first '|'-field is the parent binder this variant was diversified from.
    mpar = np.array([str(x).split("|")[0] for x in z["mids"].tolist()])
    print(f"Loaded cache: {len(bg_emb):,} bg pts, {len(m_emb):,} rescue pts")
    print(f"  parent binders in cache: {', '.join(sorted(set(mpar.tolist())))}")
    return bg_emb, bg_ds, m_emb, mg, mpar


def split_by_parent(m_emb, mg, mpar, parent):
    """Temperature bins + parent stars for one parent binder ('all' = pool every parent)."""
    sel = np.ones(len(mg), bool) if parent == "all" else (mpar == parent)
    print(f"  [{parent}]")
    bins = {}
    for key, label, tkey in BINS:
        bins[key] = m_emb[sel & (mg == tkey)]
        print(f"    {label:8s} <- '{tkey}': {len(bins[key])} variants")
    parents = m_emb[sel & (mg == PARENT_GROUP)]
    print(f"    parents  <- '{PARENT_GROUP}': {len(parents)} points")
    return bins, parents


def subsample_idx(bg_ds, cap):
    """Deterministic per-dataset subsample (seed 0), so density is comparable to 07b."""
    rng = np.random.default_rng(0)
    out = {}
    for _g, names in GROUP_MEMBERS:
        for name in names:
            idx = np.where(bg_ds == name)[0]
            if cap and len(idx) > cap:
                idx = rng.choice(idx, cap, replace=False)
            out[name] = idx
    return out


def render(data, cfg, cmap_name, suffix=""):
    bg_emb, bg_ds, bins, parents = data
    if cfg.get("temp_colors"):
        if len(cfg["temp_colors"]) != len(BINS):
            sys.exit(f"temp_colors needs {len(BINS)} entries (one per bin), got {len(cfg['temp_colors'])}")
        tcolors = [mc.to_rgba(c) for c in cfg["temp_colors"]]
    else:
        cmap = plt.get_cmap(cmap_name)
        tcolors = [cmap(x) for x in np.linspace(cfg["cmap_lo"], cfg["cmap_hi"], len(BINS))]

    group_color = cfg["group_colors"]
    grp_desat = {g: hsl_unsaturate(group_color[g], cfg["bg_saturation"], cfg["bg_lightness"])
                 for g, _names in GROUP_MEMBERS}
    grp_base = {g: group_color[g] for g, _names in GROUP_MEMBERS}
    group_names = {g: names for g, names in GROUP_MEMBERS}
    keep = subsample_idx(bg_ds, cfg["bg_subsample"])

    # shared, padded limits (identical across panels)
    px = cfg["pad_frac"] * (bg_emb[:, 0].max() - bg_emb[:, 0].min())
    py = cfg["pad_frac"] * (bg_emb[:, 1].max() - bg_emb[:, 1].min())
    xlim = (bg_emb[:, 0].min() - px, bg_emb[:, 0].max() + px)
    ylim = (bg_emb[:, 1].min() - py, bg_emb[:, 1].max() + py)

    n = len(BINS)
    ncol = cfg["ncol"]
    nrow = -(-n // ncol)
    # margins shared by the figsize math and subplots_adjust so panels stay square + flush
    mL, mR, mT, mB = 0.095, cfg["right_margin"], 0.985, 0.11
    base_w = cfg["col_w"] * ncol
    if cfg["panel_aspect"] == "square":
        cell_w = base_w * (mR - mL) / ncol       # width of one flush cell (inches)
        base_h = cell_w * nrow / (mT - mB)       # height that makes each flush cell square
    else:
        base_h = cfg["row_h"] * nrow
    fig, axes = plt.subplots(nrow, ncol, figsize=(base_w, base_h),
                             sharex=True, sharey=True, squeeze=False)
    axf = axes.ravel()

    for i, ((key, label, _tk), tcol) in enumerate(zip(BINS, tcolors)):
        ax = axf[i]
        for zi, gname in enumerate(cfg["bg_draw_order"]):         # draw groups bottom -> top
            for name in group_names[gname]:                       # muted Designed/Natural backdrop
                idx = keep[name]
                ax.scatter(bg_emb[idx, 0], bg_emb[idx, 1], s=cfg["bg_point_size"],
                           c=[grp_desat[gname]], alpha=cfg["bg_alpha"], linewidths=0,
                           rasterized=True, zorder=1 + zi)
        emb = bins[key]                                           # this panel's temperature points
        if len(emb):
            ax.scatter(emb[:, 0], emb[:, 1], s=cfg["fg_point_size"], c=[tcol], alpha=cfg["fg_alpha"],
                       edgecolors=cfg["fg_edge_color"], linewidths=cfg["fg_edge_width"],
                       rasterized=True, zorder=3)
        if len(parents):                                          # parent binders (landmark)
            ax.scatter(parents[:, 0], parents[:, 1], s=cfg["parent_size"], marker="*",
                       color="white", edgecolors="black", linewidths=cfg["parent_edge_width"],
                       zorder=5)
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        if cfg["xticks"] is not None:
            ax.set_xticks(cfg["xticks"])
        if cfg["yticks"] is not None:
            ax.set_yticks(cfg["yticks"])
        if cfg["panel_aspect"] == "equal":
            ax.set_aspect("equal", adjustable="box")
        ax.tick_params(labelsize=FS["tick"])

        mode = cfg["panel_label_mode"]
        if mode == "title":
            ax.set_title(label, fontsize=FS["subtitle"])
        elif mode == "corner":
            lx, ly = cfg["panel_label_xy"]
            ax.text(lx, ly, label, transform=ax.transAxes, fontsize=FS["tick"],
                    va="top", ha="left", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.6))
        ax.label_outer()                                          # hide inner tick labels (flush)

    for j in range(n, nrow * ncol):
        axf[j].set_visible(False)

    # flush packing (same margins used to size the figure above)
    fig.subplots_adjust(left=mL, right=mR, top=mT, bottom=mB,
                        wspace=cfg["wspace"], hspace=cfg["hspace"])
    # center the shared axis labels on the axes GRID (not the whole figure, whose right
    # margin is reserved for the legends), so they stay put at any figure height.
    fig.supxlabel("UMAP-1", fontsize=FS["axis"], x=(mL + mR) / 2, y=0.03)
    fig.supylabel("UMAP-2", fontsize=FS["axis"], x=0.02, y=(mB + mT) / 2)

    # ---- two legends, stacked in the reserved right margin ----
    leg_col = (lambda g: grp_desat[g]) if cfg["legend_uses_desat"] else (lambda g: grp_base[g])
    group_handles = [Line2D([0], [0], marker='o', linestyle='', markersize=9,
                            markerfacecolor=leg_col(g), markeredgecolor='none', label=g)
                     for g, _names in GROUP_MEMBERS]
    group_handles.append(Line2D([0], [0], marker='*', linestyle='', markersize=12,
                          markerfacecolor='white', markeredgecolor='black',
                          markeredgewidth=cfg["parent_edge_width"],
                          label=PARENT_LABEL_ONE if len(parents) == 1 else PARENT_LABEL))
    temp_handles = [Line2D([0], [0], marker='o', linestyle='', markersize=9,
                           markerfacecolor=tcol, markeredgecolor='black', markeredgewidth=0.3,
                           label=lab)
                    for (_k, lab, _tk), tcol in zip(BINS, tcolors)]

    leg1 = fig.legend(handles=group_handles, loc="center left", bbox_to_anchor=cfg["group_legend_anchor"],
                      fontsize=FS["legend"], frameon=True, title="Group", title_fontsize=FS["legend"])
    fig.add_artist(leg1)  # keep the first legend when adding the second
    fig.legend(handles=temp_handles, loc="center left", bbox_to_anchor=cfg["temp_legend_anchor"],
               fontsize=FS["legend"], frameon=True, title="Temperature", title_fontsize=FS["legend"])

    tag = "custom" if cfg.get("temp_colors") else cmap_name
    out = Path(cfg["out_dir"]) / f"{cfg['out_stem']}_{tag}{suffix}"
    save_figure(fig, str(out), width_class=cfg["width_class"])
    plt.close(fig)
    print(f"  saved {out}.png (+ .pdf)")


def parse_args(cfg):
    p = argparse.ArgumentParser(description="Gap-free grouped temperature-panel UMAP.")
    p.add_argument("--cmap", default=cfg["cmap"])
    p.add_argument("--cmap-lo", type=float, default=cfg["cmap_lo"])
    p.add_argument("--cmap-hi", type=float, default=cfg["cmap_hi"])
    p.add_argument("--bg-sat", type=float, default=cfg["bg_saturation"])
    p.add_argument("--bg-light", type=float, default=cfg["bg_lightness"])
    p.add_argument("--bg-alpha", type=float, default=cfg["bg_alpha"])
    p.add_argument("--panel-label", choices=["corner", "title", "none"], default=cfg["panel_label_mode"])
    p.add_argument("--aspect", choices=["square", "auto", "equal"], default=cfg["panel_aspect"])
    p.add_argument("--designed-color", default=cfg["group_colors"]["Designed"],
                   help="hex color for the Designed backdrop group (overrides colors.py)")
    p.add_argument("--natural-color", default=cfg["group_colors"]["Natural"],
                   help="hex color for the Natural backdrop group (overrides colors.py)")
    p.add_argument("--parent", default=cfg["parent"],
                   help="'all' (pool both parents, default), 'each' (one figure per parent), "
                        "or a single parent ID such as T01A1011 (case-insensitive)")
    p.add_argument("--out-stem", default=cfg["out_stem"])
    p.add_argument("--sweep", default=",".join(cfg["sweep"]),
                   help="comma-separated cmaps to render (overrides --cmap)")
    return p.parse_args()


def main():
    apply_style()
    cfg = dict(CONFIG)
    a = parse_args(cfg)
    cfg.update(cmap=a.cmap, cmap_lo=a.cmap_lo, cmap_hi=a.cmap_hi,
               bg_saturation=a.bg_sat, bg_lightness=a.bg_light, bg_alpha=a.bg_alpha,
               panel_label_mode=a.panel_label, panel_aspect=a.aspect, out_stem=a.out_stem,
               parent=a.parent)
    cfg["group_colors"] = {"Designed": a.designed_color, "Natural": a.natural_color}
    Path(cfg["out_dir"]).mkdir(parents=True, exist_ok=True)
    bg_emb, bg_ds, m_emb, mg, mpar = load_cache()

    avail = sorted(set(mpar.tolist()))
    want = cfg["parent"]
    if want == "each":
        targets = avail
    elif want == "all":
        targets = ["all"]
    else:
        hit = [p for p in avail if p.lower() == want.lower()]   # --parent t01a1011 also works
        if not hit:
            sys.exit(f"ERROR: parent '{want}' not in cache. Available: {avail} (or 'all' / 'each')")
        targets = hit

    cmaps = [c for c in a.sweep.split(",") if c] or [cfg["cmap"]]
    print(f"Rendering {len(cmaps)} colormap(s) x {len(targets)} parent set(s): {cmaps} x {targets}")
    for parent in targets:
        bins, parents = split_by_parent(m_emb, mg, mpar, parent)
        suffix = "" if parent == "all" else f"_{parent}"
        for cmap_name in cmaps:
            render((bg_emb, bg_ds, bins, parents), cfg, cmap_name, suffix)
    print("DONE.")


if __name__ == "__main__":
    main()
