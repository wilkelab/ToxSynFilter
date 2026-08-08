# Global color palette for all plots in this repo.
# Edit here to restyle everything at once.

# PCA / scatter point colors
TOXIC     = "#FC434F"   # red
NONTOXIC  = "#ADADADAB"   # dark gray

# GENERATED = '#AD77C0'   # (BindCraft / synthetic) #9a4cb2
# NATURAL   = '#349470'   # (metagenomic / natural) #547D31

GENERATED = '#9a4cb2'   # (BindCraft / synthetic) #9a4cb2
NATURAL   = '#547D31'   # (metagenomic / natural) #547D31
#F8F1FB

# Confusion-matrix colormaps
# BuPu is the palette used by the manuscript ToxFilter confusion matrices
# (Fig 3 BC/Bindcraft, Fig 5 Leah) — see figures/render_confusion_matrices.py.
TOX_CM_CMAP = 'BuPu'
META_CM_CMAP = 'YlGnBu'

# Colormap for naturalness filter confusion matrices.
# Cubehelix kwargs (seaborn), NOT a ColorBrewer name — this is the same spec as
# NATGEN_PALETTE in figures/render_confusion_matrices.py, so the pipeline CMs and
# the manuscript NatFilter panels share one ramp. Light -> dark, like the BuPu it
# replaced (luminance 0.96 -> 0.17), so `white if pct > 50` text rules still hold.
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