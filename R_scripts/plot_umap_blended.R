#!/usr/bin/env Rscript
# Blended UMAP of the ESMC embedding space, drawn with ggblend.
#
# Why this exists: drawing ~91k semi-transparent points in one layer makes the
# result depend on draw order -- whichever dataset is plotted last sits on top
# and buries the others. ggblend's `partition` aesthetic splits the single point
# layer into one sub-layer per dataset and composites those sub-layers with
# order-independent blend modes, so no dataset can hide another.
#
# This is the R counterpart to the raster version in
# ToxNatFilterPipeline/PlotEmbeddingsPCA_UMAP.py (umap_blended.png). It reads
# the SAME cached UMAP coordinates, so both figures show identical geometry --
# only the rendering differs (vector points + theme_bw here, a binned 300x300
# density raster there).
#
# Requires R >= 4.2 and a graphics device with compositing support (Cairo).
#
# Usage:  Rscript R_scripts/plot_umap_blended.R
# Runs from any working directory -- paths are resolved from the script location.

suppressMessages({
  library(ggplot2)
  library(ggblend)
  library(cowplot)
  library(data.table)
})

# ---------------------------------------------------------------- paths ----
# Depth contract: this script lives ONE directory below the repo root and
# derives the root from its own location. Moving it changes what it reads.
script_path <- local({
  a <- commandArgs(trailingOnly = FALSE)
  m <- grep("^--file=", a, value = TRUE)
  if (length(m)) normalizePath(sub("^--file=", "", m[1])) else NA_character_
})
if (is.na(script_path)) stop("Cannot resolve script path; run with Rscript.")
REPO <- dirname(dirname(script_path))

CACHE   <- file.path(REPO, "ToxNatFilterPipeline", "outputs", "PCA_UMAP", "umap_coords_cache.csv")
OUT_DIR <- file.path(REPO, "ToxNatFilterPipeline", "outputs", "PCA_UMAP")

# ---------------------------------------------------------------- config ----
# NOTE: these are hand-synced with PlotEmbeddingsPCA_UMAP.py. There is no shared
# source of truth -- if you change DATASET_LABELS or shared_colors there, update
# them here too or the two figures will silently disagree.
DATASET_LABELS <- c(
  "GSAF_metagenomic"              = "Metagenomically mined",
  "GSAF_bindcraft"                = "BindCraft",
  "bindcraft_joint_embeddings"    = "BindCraft (untested)",
  "rfdiffusion3_joint_embeddings" = "RFDiffusion3",
  "boltzgen_joint_embeddings"     = "Boltzgen",
  "uniref50_sample_embeddings"    = "Uniref50 (control)"
)

PALETTE <- c(
  "BindCraft"             = "#8b5a9d",
  "Boltzgen"              = "#BB76D2",
  "RFDiffusion3"          = "#DB8DF6",
  "Metagenomically mined" = "#A0D6AD",
  "Uniref50 (control)"    = "#dfc69d"
)

# Legend order (independent of colour assignment and of blend order).
LEGEND_ORDER <- c("BindCraft", "Boltzgen", "RFDiffusion3",
                  "Metagenomically mined", "Uniref50 (control)")

# Datasets present in the cache but not in PALETTE are dropped; the Python
# script skips bindcraft_joint_embeddings the same way.
DROP <- c("BindCraft (untested)")

POINT_SIZE  <- 0.175  # vector points, so this is a true marker size (not a bin width)
POINT_ALPHA <- 0.15   # low: 50k uniref points saturate fast at higher alpha
FIG_IN      <- 5.25   # match the plotnine figure_size
DPI         <- 300

# ------------------------------------------------------------------ data ----
if (!file.exists(CACHE)) {
  stop("UMAP cache not found: ", CACHE,
       "\nRun ToxNatFilterPipeline/PlotEmbeddingsPCA_UMAP.py first to create it.")
}
d <- fread(CACHE)
cat("Loaded", nrow(d), "rows from", basename(CACHE), "\n")

d[, Dataset := fifelse(Dataset %in% names(DATASET_LABELS),
                       DATASET_LABELS[Dataset], Dataset)]
d <- d[!Dataset %in% DROP]

unknown <- setdiff(unique(d$Dataset), names(PALETTE))
if (length(unknown)) {
  cat("  no colour for:", paste(unknown, collapse = ", "), "-- dropped\n")
  d <- d[Dataset %in% names(PALETTE)]
}

# Factor levels drive the legend only. The blend is order-independent, so the
# level order does NOT change which dataset appears on top.
lv <- LEGEND_ORDER[LEGEND_ORDER %in% unique(d$Dataset)]
d[, Dataset := factor(Dataset, levels = lv)]
print(d[, .N, by = Dataset][order(-N)])

# ------------------------------------------------------------------ plot ----
# partition = Dataset splits the one geom_point layer into per-dataset
# sub-layers. `lighten` keeps sparse groups from being swallowed; `multiply`
# darkens genuine overlaps.
#
# Order-independence: multiply and lighten commute mathematically, so no dataset
# can bury another the way a plain draw-order scatter does. It is NOT bit-exact
# though -- the device composites through 8-bit intermediate surfaces, so
# rounding accumulates differently depending on sub-layer order. Measured over
# reversed group orders: pure multiply differs by at most 4/255, pure lighten by
# 49/255, and this lighten+multiply(alpha=.5) combination by 25/255 (the alpha
# makes it a partial lerp toward the backdrop, which genuinely does not commute).
# The float64 raster version in PlotEmbeddingsPCA_UMAP.py is exact to 2e-16.
p <- ggplot(d, aes(x = UMAP1, y = UMAP2, colour = Dataset, partition = Dataset)) +
  geom_point(size = POINT_SIZE, alpha = POINT_ALPHA) *
    (blend("lighten") + blend("multiply", alpha = 0.5)) +
  scale_colour_manual(values = PALETTE, limits = lv, name = "Dataset") +
  coord_fixed() +
  theme_cowplot() +
  background_grid(major = "xy", minor = "none") +
  # theme_cowplot() draws only the left/bottom axis lines; panel_border() closes
  # the top and right into a full box. Both are black linewidth 0.5, but they
  # OVERLAP on the left/bottom edges -- two coincident strokes there against one
  # on the top/right, which reads as a thicker line on two sides. Blanking
  # axis.line leaves the border as the single source of all four edges, so the
  # frame is uniform.
  panel_border(color = "black", size = 0.5) +
  theme(axis.line = element_blank()) +
  guides(colour = guide_legend(override.aes = list(size = 3, alpha = 1))) +
  labs(x = "UMAP1", y = "UMAP2")

# Blending needs a compositing-capable device, so open Cairo devices explicitly
# rather than letting ggsave pick one.
cap <- local({
  f <- tempfile(fileext = ".png"); png(f, type = "cairo"); on.exit(dev.off())
  dev.capabilities()$compositing
})
if (!"multiply" %in% cap) {
  warning("Device reports no 'multiply' compositing -- output will NOT be blended.")
}

png_out <- file.path(OUT_DIR, "umap_blended_R.png")
pdf_out <- file.path(OUT_DIR, "umap_blended_R.pdf")

t0 <- Sys.time()
png(png_out, type = "cairo", width = FIG_IN, height = FIG_IN,
    units = "in", res = DPI)
print(p)
dev.off()
cat("Saved", png_out, sprintf("(%.1fs)\n", as.numeric(Sys.time() - t0, units = "secs")))

cairo_pdf(pdf_out, width = FIG_IN, height = FIG_IN)
print(p)
dev.off()
cat("Saved", pdf_out, "\n")
