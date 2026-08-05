# Figure 2b — PCA of ESMC embeddings, two panels (toxicity | library origin)
#
# Step 2 of 2. Coordinates are computed in Python; this script only renders them:
#   python ToxNatFilterPipeline/aux_compute_PCA_embeddings.py   -> pca_coords.csv
#   Rscript R_scripts/plot_Fig2_PCA.R                           -> pca_combined.png/.pdf
#
# PCA deliberately stays in Python: re-running prcomp here risks component sign flips and
# LAPACK differences that would silently move the published figure.

suppressPackageStartupMessages({
  library(readr)
  library(dplyr)
  library(ggplot2)
  library(patchwork)
})

# Repo-relative paths (this script lives in R_scripts/, one level under the repo root).
.args <- commandArgs(trailingOnly = FALSE)
.file <- sub("^--file=", "", .args[grep("^--file=", .args)])
.here <- if (length(.file)) dirname(.file) else getwd()
REPO  <- normalizePath(file.path(.here, ".."))

# Repo-root anchored, matching OUTPUT_DIR in aux_compute_PCA_embeddings.py. Neither step
# depends on the working directory it is launched from.
in_dir  <- file.path(REPO, "outputs_Fig2_PCA_embeddings")
out_dir <- in_dir

coords_path <- file.path(in_dir, "pca_coords.csv")
meta_path   <- file.path(in_dir, "pca_meta.csv")
if (!file.exists(coords_path)) {
  stop("Missing ", coords_path,
       "\nRun first:  python ToxNatFilterPipeline/aux_compute_PCA_embeddings.py")
}

coords <- read_csv(coords_path, show_col_types = FALSE)
meta   <- read_csv(meta_path,   show_col_types = FALSE)

pc1_lab <- sprintf("PC1 (%.1f%%)", meta$pc1_var_pct[1])
pc2_lab <- sprintf("PC2 (%.1f%%)", meta$pc2_var_pct[1])

# Colours from colors.py: NONTOXIC / TOXIC, and GENERATED (BindCraft) / metagenomic.
tox_colors <- c("Nontoxic" = "#ADADAD", "Toxic" = "#FC434F")
lib_colors <- c("Metagenomic" = "#A0D6AD", "BindCraft" = "#9a4cb2")

# Draw order: the LAST level is plotted on top, matching the original figure.
TOX_ORDER <- c("Nontoxic", "Toxic")
LIB_ORDER <- c("Metagenomic", "BindCraft")

PT_SIZE  <- 1.15   # geom_point size in MM (not px, not pt). ~35k points at 7 in wide:
                   # 0.35 renders as sparse specks, 1.15 matches the original density.
FONT_PT  <- 10     # every text element, so the "within 2 pt" rule is satisfied trivially

base_theme <- theme_minimal(base_size = FONT_PT) +
  theme(
    aspect.ratio     = 1,                                    # square panel
    panel.border     = element_rect(colour = "#333333", fill = NA, linewidth = 0.4),
    panel.grid.minor = element_blank(),
    axis.title       = element_text(size = FONT_PT),
    axis.text        = element_text(size = FONT_PT),
    legend.text      = element_text(size = FONT_PT),
    legend.title     = element_blank(),
    legend.position  = "bottom",
    legend.margin    = margin(t = -4),
    plot.margin      = margin(t = 2, r = 2, b = 2, l = 2)
  )

panel <- function(col, order, colors, alpha) {
  d <- coords
  d[[col]] <- factor(d[[col]], levels = order)
  d <- d[order(d[[col]]), ]        # last level ends up drawn on top
  ggplot(d, aes(x = PC1, y = PC2, colour = .data[[col]])) +
    geom_point(size = PT_SIZE, alpha = alpha, stroke = 0) +
    scale_colour_manual(values = colors, limits = order) +
    labs(x = pc1_lab, y = pc2_lab) +
    guides(colour = guide_legend(override.aes = list(size = 2.5, alpha = 1))) +
    base_theme
}

p_tox <- panel("Toxicity", TOX_ORDER, tox_colors, alpha = 0.5)
p_lib <- panel("Library",  LIB_ORDER, lib_colors, alpha = 0.8)

combined <- p_tox | p_lib

# two_col width = 17.8 cm (the project's wide class). Height follows the square panels.
W_IN <- 17.8 / 2.54
H_IN <- 3.8

ggsave(file.path(out_dir, "pca_combined.png"), combined,
       width = W_IN, height = H_IN, dpi = 600, bg = "white")
ggsave(file.path(out_dir, "pca_combined.pdf"), combined,
       width = W_IN, height = H_IN, bg = "white")

cat(sprintf("Saved: %s/pca_combined.png / .pdf  at %.3f x %.3f in\n",
            out_dir, W_IN, H_IN))
cat(sprintf("  %s sequences | %s | %s\n",
            format(meta$n_sequences[1], big.mark = ","), pc1_lab, pc2_lab))
