#!/usr/bin/env python
"""
Two-panel UMAP of the GSAF metagenomic + BindCraft library ESMC embeddings.

One shared UMAP is fit on the combined embeddings so both panels use identical
coordinates and are directly comparable:
    left  = toxic vs non-toxic   (ground-truth NGS depletion label)
    right = metagenomic vs BindCraft (library source)

Colors come from colors.py. Each panel keeps its own 2-entry legend, placed
identically below the axes so they read as one aligned strip.

Inputs (960-dim ESMC embeddings + label + source_class):
    /stor/home/dhc837/ToxFilter_data/embeddings_PCA_UMAP/GSAF_bindcraft.csv
    /stor/home/dhc837/ToxFilter_data/embeddings_PCA_UMAP/GSAF_metagenomic.csv

The UMAP coordinates are cached so styling can be re-iterated without refitting.
Pass --recompute to force a fresh UMAP fit.

Inspired by NaturalnessClassification/PlotEmbeddingsPCA_UMAP.py.
"""
import argparse
import colorsys
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import TOXIC, NONTOXIC, GENERATED, NATURAL


def _lighten(hex_color, amount=0.10):
    """Shift HSL lightness by `amount` (additive; negative darkens), clamped to [0,1]. Returns 6-digit hex."""
    h = hex_color.lstrip('#')[:6]
    r, g, b = (int(h[i:i+2], 16) / 255 for i in (0, 2, 4))
    hue, l, s = colorsys.rgb_to_hls(r, g, b)
    r, g, b = colorsys.hls_to_rgb(hue, max(0.0, min(1.0, l + amount)), s)
    return '#' + ''.join(f'{round(c * 255):02X}' for c in (r, g, b))


# Library-source panel: metagenomic +10% lighter, bindcraft -10% darker (reversed luminance)
NATURAL_LIB = _lighten(NATURAL, 0.10)
GENERATED_LIB = _lighten(GENERATED, -0.10)

import numpy as np
import polars as pl
import matplotlib.pyplot as plt

from figures.figure_style import apply_style, FS, save_figure

apply_style()

# ==================== CONFIG ====================
EMBED_DIR = "/stor/home/dhc837/ToxFilter_data/embeddings_PCA_UMAP"
FILES = {
    "metagenomic": "GSAF_metagenomic.csv",
    "bindcraft":   "GSAF_bindcraft.csv",
}
OUT_DIR = Path(__file__).resolve().parent / "outputs" / "PCA_UMAP"
CACHE = OUT_DIR / "umap_coords_tox_library.csv"
FIG = OUT_DIR / "umap_tox_vs_library.png"

FEATURE_COLS = [f"column_{i}" for i in range(960)]
SEED = 1282026

# UMAP hyperparameters (match the reference script)
N_NEIGHBORS = 15
MIN_DIST = 0.1

# Font sizes from the shared manuscript hierarchy (figures.figure_style.FS)
FS_TITLE = FS["subtitle"]   # panel title (9 pt)
FS_LABEL = FS["axis"]       # axis label (8 pt)
FS_LEGEND = FS["legend"]    # legend (7 pt)


def load_coords(recompute: bool) -> pl.DataFrame:
    """Return a DataFrame with UMAP1, UMAP2, label, source_class (cached)."""
    if CACHE.exists() and not recompute:
        print(f"Loading cached UMAP coordinates from {CACHE}")
        return pl.read_csv(CACHE)

    np.random.seed(SEED)
    random.seed(SEED)

    feats_list, meta_list = [], []
    for src, fname in FILES.items():
        fpath = os.path.join(EMBED_DIR, fname)
        print(f"Loading {fname} ...")
        df = pl.read_csv(
            fpath,
            columns=FEATURE_COLS + ["label", "source_class"],
            infer_schema_length=10000,
        )
        # drop any rows with missing embedding values
        df = df.filter(pl.all_horizontal(pl.col(FEATURE_COLS).is_not_null()))
        feats_list.append(df.select(FEATURE_COLS).to_numpy())
        meta_list.append(df.select(["label", "source_class"]))
        print(f"  {len(df)} sequences ({src})")

    feats = np.vstack(feats_list)
    meta = pl.concat(meta_list)
    print(f"\nFitting UMAP on {feats.shape[0]} x {feats.shape[1]} embeddings ...")

    from umap import UMAP  # imported late so caching path stays lightweight
    reducer = UMAP(
        n_components=2,
        random_state=SEED,
        n_neighbors=N_NEIGHBORS,
        min_dist=MIN_DIST,
    )
    emb = reducer.fit_transform(feats)

    coords = meta.with_columns(
        UMAP1=pl.Series(emb[:, 0]),
        UMAP2=pl.Series(emb[:, 1]),
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    coords.write_csv(CACHE)
    print(f"Cached UMAP coordinates -> {CACHE}")
    return coords


def scatter_layer(ax, coords, mask, color, label, size, alpha):
    sub = coords.filter(mask)
    ax.scatter(
        sub["UMAP1"].to_numpy(),
        sub["UMAP2"].to_numpy(),
        s=size,
        c=color,
        alpha=alpha,
        linewidths=0,
        label=label,
        rasterized=True,
    )


def style_panel(ax, title):
    ax.set_title(title, fontsize=FS_TITLE)
    ax.set_xlabel("UMAP1", fontsize=FS_LABEL)
    ax.set_ylabel("UMAP2", fontsize=FS_LABEL)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
    # legend below the axes; identical placement in both panels -> aligned strip
    leg = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.03),
        ncol=2,
        fontsize=FS_LEGEND,
        frameon=False,
        handletextpad=0.3,
        columnspacing=1.2,
        markerscale=4,
    )
    for lh in leg.legend_handles:
        lh.set_alpha(1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true",
                    help="Refit UMAP instead of loading the cached coordinates.")
    args = ap.parse_args()

    coords = load_coords(args.recompute)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(2, 0.8))

    # ---- Left panel: toxicity (minority = toxic, drawn on top) ----
    scatter_layer(ax_l, coords, pl.col("label") == 0, NONTOXIC,
                  "Non-toxic", size=3, alpha=0.45)
    scatter_layer(ax_l, coords, pl.col("label") == 1, TOXIC,
                  "Toxic", size=5, alpha=0.45)
    style_panel(ax_l, "NGS Toxicity")

    # ---- Right panel: library source (minority = BindCraft, drawn on top) ----
    scatter_layer(ax_r, coords, pl.col("source_class") == "metagenomic", NATURAL_LIB,
                  "Metagenomic", size=3, alpha=0.45)
    scatter_layer(ax_r, coords, pl.col("source_class") == "bindcraft", GENERATED_LIB,
                  "BindCraft", size=4, alpha=0.8)
    style_panel(ax_r, "Library source")

    fig.tight_layout()
    save_figure(fig, FIG.with_suffix(""), width_class="two_col")
    print(f"Saved figure -> {FIG.with_suffix('')}.pdf / .png")


if __name__ == "__main__":
    main()
