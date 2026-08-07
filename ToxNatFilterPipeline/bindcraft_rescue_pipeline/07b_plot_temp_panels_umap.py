#!/usr/bin/env python3
"""
Non-interactive multi-panel UMAP = a TRUE DECONSTRUCTION of the combined figure's
left ("By temperature") panel. Reads the EXACT SAME UMAP coordinates the combined
figure used (combined_final/umap_cache.npz, produced by 07_plot_rescue_umap.py) and
just splits the rescue points by temperature into one panel each. Because it reuses
those coordinates (rather than re-fitting UMAP), the union of the 7 panels reproduces
the combined left panel exactly, and the gray "all temps" bridge context is identical
to the combined bridge.

Backdrop (from the combined cache's background points), two groups (colors.py):
  synthetic (shades of GENERATED salmon): BindCraft, Boltzgen, RFDiffusion3
  natural   (shades of NATURAL teal):     Metagenomically mined, Uniref50 (control)
Foreground: MPNN rescue variants (both parents T01A1011 + T01A1470), temps
  0.3, 0.5, 0.7, 1.0, 10, 100(fix), 100(no-fix) -> one panel each, black-outlined,
  drawn over a faint gray "all temps" bridge context. Renders several colormap options.
The two parent binder sequences are overlaid on every panel as white/black-outlined
stars (matching 07_plot_rescue_umap.py's parent marker) and appear in the legend as
"Parent Sequences".
CPU only.
"""
import sys, colorsys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mc

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from colors import GENERATED, NATURAL  # salmon / teal
from figures.figure_style import apply_style, FS, save_figure  # shared manuscript convention
from data_paths import RESCUE_UMAP_CACHE  # noqa: E402

# EXACT same UMAP coordinates as the combined figure (07 output) -> true deconstruction.
COMBINED_CACHE = RESCUE_UMAP_CACHE
# Panels land beside the cache they deconstruct, not inside the source tree.
OUT = RESCUE_UMAP_CACHE.parent / "temp_panels"
OUT.mkdir(parents=True, exist_ok=True)

# background dataset name (as labeled by 07's DATASET_LABELS) -> group
BG = [
    ("BindCraft",             "synthetic"),
    ("Boltzgen",              "synthetic"),
    ("RFDiffusion3",          "synthetic"),
    ("Metagenomically mined", "natural"),
    ("Uniref50 (control)",    "natural"),
]
BG_SHADE = {"BindCraft": 0.72, "Boltzgen": 0.95, "RFDiffusion3": 1.15,
            "Metagenomically mined": 0.88, "Uniref50 (control)": 1.18}
GROUP_BASE = {"synthetic": GENERATED, "natural": NATURAL}
BG_SUBSAMPLE = 12000
BG_DESAT = 0.45

# Parent-marker style (mirrors 07_plot_rescue_umap.py's "parent (control)" star).
PARENT_LABEL = "Parent Sequences"
PARENT_GROUP = "parent (control)"  # group name as written into the combined cache by 07

# panel bin key, display label, and the temp group label as written by 07's mpnn_temp_group
BINS = [
    ("0.3",      "T=0.3",          "T=0.3"),
    ("0.5",      "T=0.5",          "T=0.5"),
    ("0.7",      "T=0.7",          "T=0.7"),
    ("1.0",      "T=1.0",          "T=1.0"),
    ("10",       "T=10",           "T=10.0"),
    ("100fix",   "T=100",          "T=100.0"),
    # T=100 (no fix) intentionally excluded from the panel figure (user request 2026-07-15)
]


def shade(hex_color, lf):
    r, g, b = mc.to_rgb(hex_color)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    return colorsys.hls_to_rgb(h, max(0, min(1, l * lf)), s)


def desat(rgb, f=BG_DESAT, gray=(0.88, 0.88, 0.88)):
    return tuple((1 - f) * c + f * g for c, g in zip(rgb, gray))


def load_from_combined():
    """Pull background + per-temperature rescue coords straight from the combined cache."""
    if not COMBINED_CACHE.exists():
        sys.exit(f"ERROR: combined cache not found: {COMBINED_CACHE}. Run combine_final_umap.sh first.")
    z = np.load(COMBINED_CACHE, allow_pickle=True)
    data = {"bg_emb": z["bg_emb"],
            "bg_ds": np.array([str(x) for x in z["bg_groups"].tolist()])}
    m_emb = z["m_emb"]
    mgroups = np.array([str(x) for x in z["mgroups"].tolist()])
    print(f"Loaded combined cache: {len(data['bg_emb']):,} bg pts, {len(m_emb):,} rescue pts")
    for binkey, label, temp_label in BINS:
        mask = mgroups == temp_label
        data[f"bin_{binkey}"] = m_emb[mask]
        print(f"  {label:14s} <- '{temp_label}': {int(mask.sum())} variants")
    # The two parent binders, overlaid on every panel as landmark stars.
    data["parents"] = m_emb[mgroups == PARENT_GROUP]
    print(f"  {'parents':14s} <- '{PARENT_GROUP}': {len(data['parents'])} points")
    unmatched = sorted(set(mgroups) - {t for *_, t in BINS} - {PARENT_GROUP})
    if unmatched:
        print(f"  (note: temp groups not shown as panels: {unmatched})")
    return data


def _bg_subsample_idx(bg_ds):
    rng = np.random.default_rng(0)
    keep = []
    for name, _ in BG:
        idx = np.where(bg_ds == name)[0]
        if len(idx) > BG_SUBSAMPLE:
            idx = rng.choice(idx, BG_SUBSAMPLE, replace=False)
        keep.append(idx)
    return keep


def render(data, cmap_name, lo, hi, out_name, backdrop="color", bg_alpha=0.12):
    bg_emb = data["bg_emb"]; bg_ds = data["bg_ds"]
    parents = data["parents"]
    cmap = plt.get_cmap(cmap_name)
    tcolors = [cmap(x) for x in np.linspace(lo, hi, len(BINS))]

    if backdrop == "gray":
        ds_color = {name: (0.78, 0.78, 0.78) if grp == "synthetic" else (0.86, 0.86, 0.86)
                    for name, grp in BG}
    else:
        ds_color = {name: desat(shade(GROUP_BASE[grp], BG_SHADE[name])) for name, grp in BG}
    keep_idx = _bg_subsample_idx(bg_ds)

    n = len(BINS)
    ncol = 3
    nrow = -(-n // ncol)  # ceil -> 3 panels per row (rows: 0.3/0.5/0.7 then 1/10/100)
    # Height per row tuned so the box_aspect=1 (square) axes pack with no vertical dead-band
    # (the old 4.5/row left a ~0.7in empty band above/below every panel).
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.15 * ncol, 2.85 * nrow),
                             sharex=True, sharey=True, squeeze=False)
    axflat = axes.ravel()
    # Font sizes follow the shared manuscript hierarchy (FS: subtitle 9 / axis 8 / tick 7).
    for i, ((binkey, label, _), tcol) in enumerate(zip(BINS, tcolors)):
        ax = axflat[i]
        for (name, _grp), idx in zip(BG, keep_idx):
            ax.scatter(bg_emb[idx, 0], bg_emb[idx, 1], s=1.5, c=[ds_color[name]],
                       alpha=bg_alpha, linewidths=0, rasterized=True, zorder=1)
        emb = data[f"bin_{binkey}"]
        if len(emb):
            ax.scatter(emb[:, 0], emb[:, 1], s=9, c=[tcol], alpha=0.90,
                       edgecolors="black", linewidths=0.22, rasterized=True, zorder=3)
        # Parent binders on top, as white/black-outlined stars (landmark on every panel).
        if len(parents):
            ax.scatter(parents[:, 0], parents[:, 1], s=120, marker="*",
                       color="white", edgecolors="black", linewidths=0.6,
                       alpha=1.0, zorder=5)
        ax.set_title(label, fontsize=FS["subtitle"])
        ax.set_box_aspect(1)
        ax.tick_params(labelsize=FS["tick"])
        if i // ncol == nrow - 1:      # x label on bottom row only
            ax.set_xlabel("UMAP-1", fontsize=FS["axis"])
        if i % ncol == 0:              # y label on left column only
            ax.set_ylabel("UMAP-2", fontsize=FS["axis"])
    for j in range(n, nrow * ncol):    # hide any unused grid cells
        axflat[j].set_visible(False)

    from matplotlib.lines import Line2D
    leg_color = {name: (0.5, 0.5, 0.5) if backdrop == "gray"
                 else shade(GROUP_BASE[grp], BG_SHADE[name]) for name, grp in BG}
    handles = [Line2D([0], [0], marker='o', linestyle='', markersize=10,
                      markerfacecolor=leg_color[name], markeredgecolor='none', label=name)
               for name, _ in BG]
    # Parent-sequence star entry (matches the on-panel landmark marker).
    handles.append(Line2D([0], [0], marker='*', linestyle='', markersize=13,
                          markerfacecolor='white', markeredgecolor='black',
                          markeredgewidth=0.6, label=PARENT_LABEL))
    # boxed legend to the RIGHT of the grid, inside the reserved right margin so the shared
    # save keeps the exact two_col physical width (no bbox-tight crop). Title removed.
    RIGHT = 0.72  # leave room for the longest label ("Metagenomically mined") + frame
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(RIGHT + 0.005, 0.5),
               ncol=1, fontsize=FS["legend"], frameon=True, title="Dataset",
               title_fontsize=FS["legend"])
    fig.tight_layout(rect=[0, 0, RIGHT, 1])  # reserve right margin for the side legend
    save_figure(fig, str((OUT / out_name).with_suffix("")), width_class="two_col")
    plt.close(fig)
    print(f"  saved {OUT / out_name} (+ .pdf)")


def main():
    apply_style()  # shared manuscript rcParams (fonts, thin lines, no auto-tight)
    data = load_from_combined()
    print("Rendering colormap options (black-outlined points, muted salmon/teal backdrop)...")
    opts = [
        ("plasma_trunc",  "plasma",  0.00, 0.72),
        ("plasma_full",   "plasma",  0.00, 1.00),
        ("viridis_full",  "viridis", 0.00, 1.00),
        ("cividis_full",  "cividis", 0.00, 1.00),
        ("magma_trunc",   "magma",   0.12, 0.92),
        ("inferno_trunc", "inferno", 0.10, 0.92),
        ("turbo",         "turbo",   0.05, 0.95),
    ]
    for name, cmap, lo, hi in opts:
        render(data, cmap, lo, hi, f"umap_temp_panels_{name}.png", backdrop="color")
    print("DONE.")


if __name__ == "__main__":
    main()
