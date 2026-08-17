library(tidyverse)
library(cowplot)

# Repo-relative paths (this script lives in R_scripts/Archived_scripts/, two levels under repo root).
.args <- commandArgs(trailingOnly = FALSE)
.file <- sub("^--file=", "", .args[grep("^--file=", .args)])
.here <- if (length(.file)) dirname(.file) else getwd()
REPO  <- normalizePath(file.path(.here, "..", ".."))
# The producing scripts (umap_neighbors_sweep.py -> analyze_lookalike_toxicity.py)
# moved from NaturalnessClassification/ into ToxNatFilterPipeline/, and they write
# relative to their own directory, so their output moved with them.
LOOKALIKES_DIR <- file.path(REPO, "ToxNatFilterPipeline", "outputs", "neighbors_sweep")
# Canonical lookalike sets. The report UMAP moved from n_neighbors=10 to 15 on 2026-08-16 so
# it matches every other manuscript UMAP (Fig 4b, the rescue panels, before/after-clustering);
# these are the seed-0 sets from that run. The old unsuffixed nn=10 CSVs are still on disk.
LOOKALIKE_SUFFIX <- "_nn15_rs0"

tox_colors <- c(toxic = "#D5414B", nontoxic = "gray35")

make_density_plot <- function(df, subtitle_text) {
  df |>
    mutate(toxicity = fct_relevel(toxicity, "toxic", "nontoxic")) |>
    ggplot() +
    aes(log2FoldChange, after_stat(count), color = toxicity, fill = toxicity) +
    geom_density(trim = TRUE, alpha = 0.5) +
    scale_x_continuous(name = "log2 fold change") +
    scale_y_continuous(expand = expansion(mult = c(0, 0.05))) +
    scale_color_manual(name = NULL, values = tox_colors) +
    scale_fill_manual(name  = NULL, values = tox_colors) +
    labs(subtitle = subtitle_text) +
    theme_minimal_grid(12, rel_small = 1) +
    panel_border(color = "black") +
    theme(
      legend.position          = "inside",
      legend.position.inside   = c(0.03, 0.96),
      legend.justification     = c(0, 1),
      legend.box.background    = element_rect(fill = "white", color = "transparent")
    )
}

label_toxicity <- function(df) {
  mutate(df, toxicity = if_else(padj < 0.05 & log2FoldChange < -1, "toxic", "nontoxic"))
}

# ── Panel A: natural-looking BindCraft (synthetic_natural_lookalikes.csv) ──────
bc_ids <- read_csv(file.path(LOOKALIKES_DIR,
                             paste0("synthetic_natural_lookalikes", LOOKALIKE_SUFFIX, ".csv"))) |>
  filter(source_dataset == "BindCraft", str_starts(seq_id, "T0")) |>
  pull(seq_id)

cat("T0 BC lookalike IDs:", length(bc_ids), "\n")

bc_data <- read_csv(file.path(REPO, "data", "T2_M1_vs_M2_DESeq2_shrunken_7k.csv")) |>
  filter(ID %in% bc_ids) |>
  label_toxicity()

cat("BC lookalikes matched in DESeq2 7k:", nrow(bc_data), "\n")
cat("  toxic   :", sum(bc_data$toxicity == "toxic",    na.rm = TRUE), "\n")
cat("  nontoxic:", sum(bc_data$toxicity == "nontoxic", na.rm = TRUE), "\n")

p_bc <- make_density_plot(
  bc_data,
  sprintf("Natural-looking BindCraft (n = %d matched in DESeq2 7k)", nrow(bc_data))
)

# ── Panel B: synthetic-looking Metagenomic (natural_synthetic_lookalikes.csv) ──
meta_ids <- read_csv(file.path(LOOKALIKES_DIR,
                               paste0("natural_synthetic_lookalikes", LOOKALIKE_SUFFIX, ".csv"))) |>
  filter(source_dataset == "Metagenomically mined") |>
  pull(seq_id)

cat("\nMeta lookalike IDs:", length(meta_ids), "\n")

meta_data <- read_csv(file.path(REPO, "data", "T2_M1_vs_M2_DESeq2_shrunken_30k.csv")) |>
  filter(ID %in% meta_ids) |>
  label_toxicity()

cat("Meta lookalikes matched in DESeq2 30k:", nrow(meta_data), "\n")
cat("  toxic   :", sum(meta_data$toxicity == "toxic",    na.rm = TRUE), "\n")
cat("  nontoxic:", sum(meta_data$toxicity == "nontoxic", na.rm = TRUE), "\n")

p_meta <- make_density_plot(
  meta_data,
  sprintf("Synthetic-looking Metagenomic (n = %d matched in DESeq2 30k)", nrow(meta_data))
)

# ── Combined plot ──────────────────────────────────────────────────────────────
combined <- plot_grid(p_bc, p_meta, nrow = 1, labels = c("A", "B"))

out_png <- file.path(LOOKALIKES_DIR, "log2fold-toxic-nontoxic_BC_GSAF_lookalikes.png")
ggsave(out_png, combined, width = 10, height = 4, bg = "white")
cat("\nSaved plot to:", out_png, "\n")
