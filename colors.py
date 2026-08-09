# Global color palette for all plots in this repo.
# Edit here to restyle everything at once.

# PCA / scatter point colors
TOXIC     = "#FC434F"   # red
NONTOXIC  = "#ADADADAB"   # dark gray

GENERATED = '#9a4cb2'   # (BindCraft / synthetic) #9a4cb2
NATURAL   = '#547D31'   # (metagenomic / natural) #547D31

# Significantly ENRICHED in the induced arm: the mirror of the TOXIC call,
# padj < 0.05 & log2FoldChange > +1. Distinct from NATURAL on purpose --
# this is the "Up" green already used by the DESeq2 volcanoes
# (DESEQ2_pipeline_080426_{7k,30k}.R, T2_M1_vs_M2_volcano_only.R), so the
# enriched class reads the same in Fig 1b and Fig 1c. Declared here rather
# than left as a literal in four files.
ENRICHED  = '#349470'   # (significantly enriched / depleted-inverse)

# Confusion-matrix colormaps
# BuPu is the palette used by the manuscript ToxFilter confusion matrices
# (Fig 3 BC/Bindcraft, Fig 5 Leah) — see figures/scripts/render_confusion_matrices.py.
TOX_CM_CMAP = 'BuPu'
META_CM_CMAP = 'YlGnBu'

# Colormap for naturalness filter confusion matrices.
# Cubehelix kwargs (seaborn), NOT a ColorBrewer name — this is the same spec as
# NATGEN_PALETTE in figures/scripts/render_confusion_matrices.py, so the pipeline CMs and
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