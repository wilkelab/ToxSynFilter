library(tidyverse)
library(cowplot)

bhcas12b <- read_csv("/stor/work/Ellington/DougC/ToxicityFilter_archive/scratch_20260804/bhcas12b_predictions/predictions_per_seed.csv") |>
  mutate(library = "BhCas12b")

lbcas12a <- read_csv("/stor/work/Ellington/DougC/ToxicityFilter_archive/scratch_20260804/lbcas12a_predictions/predictions_per_seed.csv") |>
  mutate(library = "LbCas12a")

data <- bind_rows(bhcas12b, lbcas12a)

p <- data |>
  mutate(library = fct_relevel(library, "BhCas12b", "LbCas12a")) |>
  ggplot() +
  aes(avg_bc_score, after_stat(count), color = library, fill = library) +
  geom_density(trim = TRUE, alpha = 0.5) +
  scale_x_continuous(
    name = "avg BC tox score (5 seeds)",
    limits = c(0, 1)
  ) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.05))) +
  scale_color_manual(
    name = NULL,
    values = c(BhCas12b = "#4C72B0", LbCas12a = "#D5414B")
  ) +
  scale_fill_manual(
    name = NULL,
    values = c(BhCas12b = "#4C72B0", LbCas12a = "#D5414B")
  ) +
  theme_minimal_grid(14, rel_small = 1) +
  panel_border(color = "black") +
  theme(
    legend.position = "inside",
    legend.position.inside = c(0.97, 0.96),
    legend.justification = c(1, 1),
    legend.box.background = element_rect(fill = "white", color = "transparent")
  )

p

ggsave(
  "/stor/work/Ellington/DougC/ToxicityFilter_archive/scratch_20260804/tox_score_dist_comparison.png",
  p, width = 5, height = 4, bg = "white"
)
