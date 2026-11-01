# Global color palette for all plots in this repo.
# Edit here to restyle (almost) everything at once.

# Class colors used by every plot type: the toxicity call, then
# designed vs natural origin (reused for the BC and META model heads).
TOXIC     = "#FC434F"   # red
NONTOXIC  = "#ADADADAB"   # mid gray; the trailing AB is an alpha byte, so this draws semi-transparent

GENERATED = '#9a4cb2'   # BindCraft-designed (synthetic) sequences
NATURAL   = '#547D31'   # metagenomic / natural sequences

#NGS volcano plot color
ENRICHED  = '#349470'   # significantly enriched after induction -- the opposite DESeq2 call to depleted

# Per-dataset colors for UMAP and PCA scatters, keyed by each dataset's display label.
UMAP_DATASET_COLORS = {
    "BindCraft":              "#8b5a9d",   # dark purple
    "Boltzgen":               "#bb76d2",   # mid purple
    "RFDiffusion3":           "#db8df6",   # light purple
    "Metagenomically mined":  "#a0d6ad",   # green
    "Uniref50 (control)":     "#dfc69d",   # tan
}

UMAP_GROUP_DESIGNED = "#DFBEED"   # the designed datasets (BindCraft, Boltzgen, RFDiffusion3) drawn as one group
UMAP_GROUP_NATURAL  = "#A0D6AD"   # the natural datasets (Metagenomically mined, Uniref50) drawn as one group

NATFILTER_ROC = "#1E4888"   # dark blue

# Confusion-matrix colormaps
TOX_CM_CMAP = 'BuPu'
META_CM_CMAP = 'YlGnBu'

# Naturalness confusion-matrix fill: keyword arguments for seaborn.cubehelix_palette,
# not a colormap name like TOX_CM_CMAP and META_CM_CMAP.
NATURALNESS_CM_PALETTE = dict(start=.5, rot=-.75, hue=0.5, gamma=0.9, light=.95)


def naturalness_cm_colors(n=256):
    """NATURALNESS_CM_PALETTE as a hex ramp for plotnine's scale_fill_gradientn.

    plotnine's scale_fill_distiller accepts only ColorBrewer palette names, so a
    cubehelix fill has to be handed over as an explicit list of colors. seaborn is
    imported inside the function so that importing this module needs no packages.
    """
    import seaborn as sns
    import matplotlib.colors as mcolors

    cmap = sns.cubehelix_palette(**NATURALNESS_CM_PALETTE, as_cmap=True)
    return [mcolors.to_hex(cmap(i / (n - 1))) for i in range(n)]