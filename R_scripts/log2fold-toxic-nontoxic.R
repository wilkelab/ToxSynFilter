library(tidyverse)
library(cowplot)

# Repo-relative paths (this script lives in R_scripts/, one level under repo root).
.args <- commandArgs(trailingOnly = FALSE)
.file <- sub("^--file=", "", .args[grep("^--file=", .args)])
.here <- if (length(.file)) dirname(.file) else getwd()
REPO  <- normalizePath(file.path(.here, ".."))

# One panel per library. The metagenomic panel is collected as dist_log2FC_meta but had
# no producer until 2026-10-19 -- the shipped PNG was an orphan. Same plot, same labelling
# rule, different DESeq2 table. Outputs are anchored to R_scripts/ rather than "./", which
# used to drop a stray PNG wherever the script was launched.
PANELS <- list(
  list(csv = "T2_M1_vs_M2_DESeq2_shrunken_7k.csv",
       png = "log2fold-toxic-nontoxic_BC_GSAF.png"),
  list(csv = "T2_M1_vs_M2_DESeq2_shrunken_30k.csv",
       png = "log2fold-toxic-nontoxic_meta_GSAF.png")
)

for (panel in PANELS) {
  data <- read_csv(file.path(REPO, "data", panel$csv)) |>
    mutate(
      toxicity = if_else(
        padj < 0.05 & log2FoldChange < -1, "toxic",
        "nontoxic"
      )
    )

  p <- data |>
    mutate(
      toxicity = fct_relevel(toxicity, "toxic", "nontoxic")
    ) |>
    ggplot() +
    aes(log2FoldChange, after_stat(count), color = toxicity, fill = toxicity) +
    geom_density(trim = TRUE, alpha = 0.5) +
    scale_x_continuous(
      name = "log2 fold change"
    ) +
    scale_y_continuous(expand = expansion(mult = c(0, 0.05))) +
    scale_color_manual(
      name = NULL,
      values = c(toxic = "#D5414B", nontoxic = "gray35")
    ) +
    scale_fill_manual(
      name = NULL,
      values = c(toxic = "#D5414B", nontoxic = "gray35")
    ) +
    theme_minimal_grid(22, rel_small = 1) +
    panel_border(color = "black") +
    theme(
      legend.position = "inside",
      legend.position.inside = c(0.03, 0.96),
      legend.justification = c(0, 1),
      legend.box.background = element_rect(fill = "white", color = "transparent")
    )

  ggsave(file.path(REPO, "R_scripts", panel$png), p, width = 5, height = 4, bg = "white")
}
