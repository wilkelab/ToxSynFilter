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

# UMAP dataset palette — one colour per source library, shared by every UMAP that
# draws sequences by where they came from: Fig 4b (PlotEmbeddingsPCA_UMAP.py), the
# n_neighbors sweep (umap_neighbors_sweep.py) and the before/after-clustering panel
# (umap_before_after_clustering.py). Keyed by the *display* label so the three scripts
# agree on legend text as well as colour. Declared here rather than left as a literal
# in PlotEmbeddingsPCA_UMAP.py, which is where these hexes used to live.
#
# Deliberately NOT the GENERATED/NATURAL pair: that one is a two-class designed-vs-natural
# split, while this palette has to separate three synthetic sources from two natural ones.
# The three synthetic sets form a purple RAMP (dark -> light) so they read as one family
# against the two natural sets, which are green and tan.
#
# These hexes were recovered from the shipped Fig 4b (figures/main/fig4b_umap_all5.png),
# NOT from the literal that used to sit in PlotEmbeddingsPCA_UMAP.py. That literal had
# drifted out of sync with the figure: it said Boltzgen "#6468a4" and RFDiffusion3
# "#287497" (a blue and a teal), which appear nowhere in the rendered panel. Re-running
# the script would therefore have silently restyled a published main figure. Anchoring to
# the render fixes that -- PlotEmbeddingsPCA_UMAP.py now reproduces Fig 4b.
UMAP_DATASET_COLORS = {
    "BindCraft":              "#8b5a9d",   # dark purple
    "Boltzgen":               "#bb76d2",   # mid purple
    "RFDiffusion3":           "#db8df6",   # light purple
    "Metagenomically mined":  "#a0d6ad",   # green
    "Uniref50 (control)":     "#dfc69d",   # tan
}

# Designed-vs-Natural pair as ACTUALLY RENDERED in Fig 6b, from
# 07c_plot_temp_panels_umap_grouped.py CONFIG["group_colors"]. Deliberately NOT the
# GENERATED/NATURAL pair above: that one is the saturated two-class palette, while these are
# the lighter tints Fig 6b needs so the per-temperature points read on top of them.
#
# 07c does `from colors import GENERATED, NATURAL` (line 41) and its docstring claims the
# groups use them, but CONFIG overrides both and the shipped render contains ZERO pixels of
# either hex — the import is dead. Declared here so anything that has to match Fig 6b reads
# from one place instead of re-hardcoding the literals, which is exactly how the UMAP palette
# drifted out of sync with its own figure (see the note above UMAP_DATASET_COLORS).
UMAP_GROUP_DESIGNED = "#DFBEED"   # light purple — BindCraft + Boltzgen + RFDiffusion3
UMAP_GROUP_NATURAL  = "#A0D6AD"   # green        — Metagenomically mined + Uniref50

# NatFilter bindcraft-vs-metagenomic ROC (supplemental). One measured curve, so the
# colour carries no class information -- deliberately NOT GENERATED, which would read as
# "the bindcraft series" next to the two-colour ToxFilter curves. Declared here because
# two scripts draw this panel (02_train_natfilter.py at the end of a training run, and
# figures/scripts/replot_natfilter_auroc.py from the saved CSV); a literal in both is
# what let the UMAP palette drift out of sync with its own shipped figure.
NATFILTER_ROC = "#1E4888"   # dark blue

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