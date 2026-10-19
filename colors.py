# Global color palette for all plots in this repo.
# Edit here to restyle (almost) everything at once.

# PCA / scatter point colors
TOXIC     = "#FC434F"   # red
NONTOXIC  = "#ADADADAB"   # dark gray

GENERATED = '#9a4cb2'   # (BindCraft / synthetic) #9a4cb2
NATURAL   = '#547D31'   # (metagenomic / natural) #547D31

#NGS volcano plot color
ENRICHED  = '#349470'   # (significantly enriched / depleted-inverse)

# UMAP dataset palettes 
UMAP_DATASET_COLORS = {
    "BindCraft":              "#8b5a9d",   # dark purple
    "Boltzgen":               "#bb76d2",   # mid purple
    "RFDiffusion3":           "#db8df6",   # light purple
    "Metagenomically mined":  "#a0d6ad",   # green
    "Uniref50 (control)":     "#dfc69d",   # tan
}

UMAP_GROUP_DESIGNED = "#DFBEED"   # light purple — BindCraft + Boltzgen + RFDiffusion3
UMAP_GROUP_NATURAL  = "#A0D6AD"   # green        — Metagenomically mined + Uniref50

NATFILTER_ROC = "#1E4888"   # dark blue

# Confusion-matrix colormaps
TOX_CM_CMAP = 'BuPu'
META_CM_CMAP = 'YlGnBu'

# Colormap for naturalness filter confusion matrices
NATURALNESS_CM_PALETTE = dict(start=.5, rot=-.75, hue=0.5, gamma=0.9, light=.95)


def naturalness_cm_colors(n=256):
    """NATURALNESS_CM_PALETTE as a hex ramp for plotnine's scale_fill_gradientn.

    scale_fill_distiller only accepts ColorBrewer palette *names*, so plotnine
    consumers need the expanded ramp instead. seaborn is imported lazily to keep
    the plain hex constants above dependency-free.
    """
    import seaborn as sns
    import matplotlib.colors as mcolors

    cmap = sns.cubehelix_palette(**NATURALNESS_CM_PALETTE, as_cmap=True)
    return [mcolors.to_hex(cmap(i / (n - 1))) for i in range(n)]