# Figure 2b — PCA of ESMC embeddings, two panels (toxicity | library origin)
#
# Step 2 of 2. Coordinates are computed in Python; this script only renders them:
#   python ToxSynFilterPipeline/naturalness_analysis/aux_compute_PCA_embeddings.py   -> pca_coords.csv
#   Rscript R_scripts/plot_Fig2_PCA.R                           -> pca_combined.png

suppressPackageStartupMessages({
  library(readr)
  library(dplyr)
  library(ggplot2)
  library(patchwork)
})

# Repo-relative paths (this script lives in paper/R_scripts/, two levels under the repo root).
.args <- commandArgs(trailingOnly = FALSE)
.file <- sub("^--file=", "", .args[grep("^--file=", .args)])
.here <- if (length(.file)) dirname(.file) else getwd()
REPO  <- normalizePath(file.path(.here, "..", ".."))

# Repo-root anchored, matching OUTPUT_DIR in aux_compute_PCA_embeddings.py. Neither step
# depends on the working directory it is launched from.
in_dir  <- file.path(REPO, "ToxSynFilterPipeline/outputs/Fig2_PCA_embeddings")
out_dir <- in_dir

# Standardization exploration: FIG_STD_ROOT sends the render to a separate tree, mirroring
# the repo-relative path, so a standardized run never overwrites this script's own output.
if (nzchar(Sys.getenv("FIG_STD_ROOT"))) {
  out_dir <- file.path(Sys.getenv("FIG_STD_ROOT"),
                       sub(paste0(REPO, "/"), "", out_dir, fixed = TRUE))
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
}

coords_path <- file.path(in_dir, "pca_coords.csv")
meta_path   <- file.path(in_dir, "pca_meta.csv")
if (!file.exists(coords_path)) {
  stop("Missing ", coords_path,
       "\nRun first:  python ToxSynFilterPipeline/naturalness_analysis/aux_compute_PCA_embeddings.py")
}

coords <- read_csv(coords_path, show_col_types = FALSE)
meta   <- read_csv(meta_path,   show_col_types = FALSE)

pc1_lab <- sprintf("PC1 (%.1f%%)", meta$pc1_var_pct[1])
pc2_lab <- sprintf("PC2 (%.1f%%)", meta$pc2_var_pct[1])

# Nontoxic is colors.py NONTOXIC flattened over white -- that hex carries an alpha byte,
# and this is the grey it renders as, so the class matches the stacked-bar panel beside it.
tox_colors <- c("Nontoxic" = "#C8C8C8", "Toxic" = "#FC434F")
lib_colors <- c("Metagenomic" = "#A0D6AD", "BindCraft" = "#9a4cb2")

# Draw order: the LAST level is plotted on top, matching the original figure.
TOX_ORDER <- c("Nontoxic", "Toxic")
LIB_ORDER <- c("Metagenomic", "BindCraft")

PT_SIZE  <- 1.00   
FONT_PT  <- 10     

# Standardization exploration: FIG_STD_FONT_PT sets every text element to one size.
if (nzchar(Sys.getenv("FIG_STD_FONT_PT"))) {
  FONT_PT <- as.numeric(Sys.getenv("FIG_STD_FONT_PT"))
}

base_theme <- theme_minimal(base_size = FONT_PT) +
  theme(
    aspect.ratio     = 1,                                    # square panel
    panel.border     = element_rect(colour = "#7F7F7F", fill = NA, linewidth = 0.469),
    panel.grid.minor = element_blank(),
    axis.title       = element_text(size = FONT_PT),
    axis.text        = element_text(size = FONT_PT),
    legend.text      = element_text(size = FONT_PT),
    legend.title     = element_blank(),
    legend.position  = "bottom",
    legend.margin    = margin(t = -4),
    plot.margin      = margin(t = 2, r = 2, b = 2, l = 2)
  )

# Standardization exploration: the default legend key is sized from the device font, not from
# FONT_PT, so on a narrow canvas the wide right-hand legend runs "BindCraft" off the edge.
if (nzchar(Sys.getenv("FIG_STD_FONT_PT"))) {
  base_theme <- base_theme +
    theme(
      legend.key.size      = unit(1.2 * FONT_PT, "pt"),
      legend.key.spacing.x = unit(2, "pt"),
      legend.location      = "plot"   # centre under the whole subpanel, not its data rectangle
    )
}

panel <- function(col, order, colors, alpha) {
  d <- coords
  d[[col]] <- factor(d[[col]], levels = order)
  d <- d[order(d[[col]]), ]        # last level ends up drawn on top
  ggplot(d, aes(x = PC1, y = PC2, colour = .data[[col]])) +
    geom_point(size = PT_SIZE, alpha = alpha, stroke = 0) +
    scale_colour_manual(values = colors, limits = order) +
    labs(x = pc1_lab, y = pc2_lab) +
    guides(colour = guide_legend(override.aes = list(size = 2.2, alpha = 1))) +
    base_theme
}

p_tox <- panel("Toxicity", TOX_ORDER, tox_colors, alpha = 0.5)
p_lib <- panel("Library",  LIB_ORDER, lib_colors, alpha = 0.8)

combined <- p_tox | p_lib

W_IN <- 17.8 / 2.54
H_IN <- 3.8
# Standardization exploration: FIG_STD_SIZE="WxH" gives the saved size in inches.
if (nzchar(Sys.getenv("FIG_STD_SIZE"))) {
  .wh <- as.numeric(strsplit(tolower(Sys.getenv("FIG_STD_SIZE")), "x")[[1]])
  W_IN <- .wh[1]
  H_IN <- .wh[2]
}

ggsave(file.path(out_dir, "pca_combined.png"), combined,
       width = W_IN, height = H_IN, dpi = 600, bg = "white")
cat(sprintf("Saved: %s/pca_combined.png  at %.3f x %.3f in\n",
            out_dir, W_IN, H_IN))
cat(sprintf("  %s sequences | %s | %s\n",
            format(meta$n_sequences[1], big.mark = ","), pc1_lab, pc2_lab))
