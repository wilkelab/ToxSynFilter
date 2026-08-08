library(tidyverse)

# Repo-relative paths (this script lives in R_scripts/, one level under repo root).
.args    <- commandArgs(trailingOnly = FALSE)
.file    <- sub("^--file=", "", .args[grep("^--file=", .args)])
.here    <- if (length(.file)) dirname(.file) else getwd()
REPO     <- normalizePath(file.path(.here, ".."))
data_dir <- file.path(REPO, "data")
out_dir  <- file.path(REPO, "R_scripts")
id_col   <- "ID"

# Hand-synced with colors.py: GENERATED = BindCraft, NATURAL = metagenomic.
# There is no shared source of truth across Python/R -- if colors.py changes,
# update these too or this figure will silently disagree with the Python panels.
#
# These are LIGHTENED tints of the colors.py values (each channel moved 40% of
# the way to white: #9a4cb2 -> #C294D1, #547D31 -> #98B183). The full-strength
# colors are too dark and too close in luminance to read as separate densities
# once the alpha = 0.35 fills overlap.
lib_colors <- c(
  "BindCraft library"             = "#C294D1",
  "Metagenomically mined library" = "#98B183"
)

metagenomic <- read_csv(file.path(data_dir, "merged_30k_metagenomic_counts.csv")) %>%
  mutate(library = "Metagenomically mined library")

BindCraft <- read_csv(file.path(data_dir, "merged_7k_BindCraft_counts.csv")) %>%
  mutate(library = "BindCraft library")

data_combined <- bind_rows(metagenomic, BindCraft) %>%
  filter(!is.na(Count), Count > 0)

coverage_summary <- data_combined %>%
  group_by(library) %>%
  summarise(
    unique_ids   = n_distinct(.data[[id_col]]),
    total_reads  = sum(Count),
    median_count = median(Count),
    mean_count   = mean(Count),
    .groups = "drop"
  ) %>%
  mutate(
    library_label = paste0(
      library,
      " (n = ", scales::comma(unique_ids), ")"
    )
  )

# Build label-keyed color vector for density plot aesthetics
label_colors <- setNames(
  lib_colors[coverage_summary$library],
  coverage_summary$library_label
)

data_plot <- data_combined %>%
  left_join(
    coverage_summary %>% select(library, library_label),
    by = "library"
  )

p_density <- data_plot %>%
  ggplot(aes(x = Count, color = library_label, fill = library_label)) +
  geom_density(aes(x = Count), alpha = 0.35) +
  scale_color_manual(values = label_colors) +
  scale_fill_manual(values = label_colors) +
  scale_x_log10(
    name   = "read count",
    breaks = c(10, 100, 1000, 10000, 100000),
    labels = scales::label_comma()
  ) +
  scale_y_continuous(
    "normalized frequency",
    expand = expansion(mult = c(0, 0.05))
  ) +
  theme_bw(base_size = 9) +   # manuscript hierarchy: axis-title 9, tick ~7 (0.8x)
  theme(
    legend.title    = element_blank(),
    legend.position = "bottom"
  )

print(p_density)

# Standardized manuscript widths (two_col = 17.8 cm = 7.008 in; intermediate = 11.4 cm = 4.488 in),
# 600-dpi PNG, consistent with the Python figures (PDF output removed repo-wide).
ggsave(file.path(out_dir, "plot_read_count_distribution.png"), p_density, width = 7.008, height = 4.38, dpi = 600)
