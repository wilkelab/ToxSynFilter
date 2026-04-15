library(tidyverse)
library(cowplot)

data <- read_csv("./data/Round1AcrToxData.csv") |>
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
  aes(log2FoldChange, after_stat(density), color = toxicity, fill = toxicity) +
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
  theme_minimal_grid(12, rel_small = 1) +
  panel_border(color = "black") +
  theme(
legend.position = "inside",
    legend.position.inside = c(0.03, 0.96),
    legend.justification = c(0, 1),
    legend.box.background = element_rect(fill = "white", color = "transparent"),
    legend.text = element_text(size = rel(1.5)),
    legend.key.size = unit(1, "cm"),
    axis.text = element_text(size = rel(1.5)),
    axis.title = element_text(size = rel(1.5))
  )

p

ggsave("./outputs/log2fold-toxic-nontoxic.png", p, width = 5, height = 4, bg = "white")

