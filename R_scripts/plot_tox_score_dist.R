library(tidyverse)
library(cowplot)

# Repo- and bundle-relative paths (this script lives in R_scripts/, one level under the
# repo root). Mirrors data_paths.EXTERNAL_DATA on the Python side.
.args <- commandArgs(trailingOnly = FALSE)
.file <- sub("^--file=", "", .args[grep("^--file=", .args)])
.here <- if (length(.file)) dirname(.file) else getwd()
REPO  <- normalizePath(file.path(.here, ".."))

# Keyed off whether the external_data/ sibling EXISTS, never off whether
# TOXFILTER_DATA_ROOT is exported — exporting that variable to the value it already
# defaults to must stay a no-op here, exactly as it is for data_paths.DATA_ROOT.
EXTERNAL_DATA <- Sys.getenv("TOXFILTER_EXTERNAL_DATA", unset = "")
if (!nzchar(EXTERNAL_DATA)) {
  .sibling <- file.path(dirname(REPO), "external_data")
  .droot   <- Sys.getenv("TOXFILTER_DATA_ROOT", unset = "/stor/home/dhc837/ToxFilter_data")
  EXTERNAL_DATA <- if (dir.exists(.sibling)) .sibling else dirname(.droot)
}

# These tables ship under external_data/supplemental/ in a delivered bundle and live in
# the lab archive otherwise. Whichever is present wins, so no edit is needed to switch.
# This script is their only consumer; data_paths.py carries no SUPPLEMENTAL constant.
.supp <- file.path(EXTERNAL_DATA, "supplemental")
SUPPLEMENTAL <- if (dir.exists(.supp)) .supp else
  "/stor/work/Ellington/DougC/ToxicityFilter_archive/scratch_20260804"

bhcas12b <- read_csv(file.path(SUPPLEMENTAL, "bhcas12b_predictions", "predictions_per_seed.csv")) |>
  mutate(library = "BhCas12b")

lbcas12a <- read_csv(file.path(SUPPLEMENTAL, "lbcas12a_predictions", "predictions_per_seed.csv")) |>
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
  file.path(REPO, "R_scripts", "tox_score_dist_comparison.png"),
  p, width = 5, height = 4, bg = "white"
)
