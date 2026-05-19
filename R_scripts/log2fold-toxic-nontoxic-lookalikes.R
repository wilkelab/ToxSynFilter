library(tidyverse)
library(cowplot)

# IDs of UMAP "natural-looking" BindCraft sequences (natural_nn_count >= 8).
# Source: NaturalnessClassification/outputs/neighbors_sweep/synthetic_natural_lookalikes.csv
# Filtered to T0... prefix only (the GSAF NGS screen library) so the IDs join
# against the DESeq2 results. Of 113 T0 lookalikes, only ~55 are present in
# the 7k DESeq2 file (the rest were dropped during DESeq2 inclusion).
lookalikes <- read_csv(
  "/home/dhc837/ToxicityFilter/NaturalnessClassification/outputs/neighbors_sweep/synthetic_natural_lookalikes.csv"
) |>
  filter(source_dataset == "BindCraft", str_starts(seq_id, "T0")) |>
  pull(seq_id)

cat("T0 lookalike IDs:", length(lookalikes), "\n")

data <- read_csv("/home/dhc837/ToxicityFilter/data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv") |>
  filter(ID %in% lookalikes) |>
  mutate(
    toxicity = if_else(
      padj < 0.05 & log2FoldChange < -1, "toxic",
      "nontoxic"
    )
  )

cat("Lookalikes matched in DESeq2 7k file:", nrow(data), "\n")
cat("  toxic   :", sum(data$toxicity == "toxic", na.rm = TRUE), "\n")
cat("  nontoxic:", sum(data$toxicity == "nontoxic", na.rm = TRUE), "\n")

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
  labs(
    subtitle = sprintf(
      "UMAP natural-looking BindCraft (n = %d of 113 T0 lookalikes in DESeq2)",
      nrow(data)
    )
  ) +
  theme_minimal_grid(12, rel_small = 1) +
  panel_border(color = "black") +
  theme(
    legend.position = "inside",
    legend.position.inside = c(0.03, 0.96),
    legend.justification = c(0, 1),
    legend.box.background = element_rect(fill = "white", color = "transparent")
  )

p

out_png <- "/home/dhc837/ToxicityFilter/NaturalnessClassification/outputs/neighbors_sweep/log2fold-toxic-nontoxic_BC_GSAF_lookalikes.png"
ggsave(out_png, p, width = 5, height = 4, bg = "white")
cat("Saved plot to:", out_png, "\n")
