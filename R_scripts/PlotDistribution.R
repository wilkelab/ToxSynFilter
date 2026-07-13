library(tidyverse)

# Repo-relative paths (this script lives in R_scripts/, one level under repo root).
.args    <- commandArgs(trailingOnly = FALSE)
.file    <- sub("^--file=", "", .args[grep("^--file=", .args)])
.here    <- if (length(.file)) dirname(.file) else getwd()
REPO     <- normalizePath(file.path(.here, ".."))
data_dir <- file.path(REPO, "data")
out_dir  <- file.path(REPO, "R_scripts")
id_col   <- "ID"

# Colors from colors.py: GENERATED = BindCraft, NATURAL = metagenomic
lib_colors <- c(
  "BindCraft library"            = "#F8766D",
  "Metagenomically mined library" = "#00BFC4"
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
  theme_bw(14) +
  theme(
    legend.title    = element_blank(),
    legend.position = "bottom"
  )

p_unique <- coverage_summary %>%
  ggplot(aes(x = library, y = unique_ids, fill = library)) +
  geom_col(width = 0.65) +
  scale_fill_manual(values = lib_colors) +
  geom_text(
    aes(label = scales::comma(unique_ids)),
    vjust = -0.4,
    size  = 5
  ) +
  scale_y_continuous(
    "detected unique IDs",
    labels = scales::label_comma(),
    expand = expansion(mult = c(0, 0.12))
  ) +
  scale_x_discrete(name = NULL) +
  theme_bw(14) +
  theme(
    legend.position = "none"
  )

print(p_density)
print(p_unique)

ggsave(file.path(out_dir, "plot_read_count_distribution.png"), p_density, width = 8, height = 5, dpi = 150)
ggsave(file.path(out_dir, "plot_unique_ids.png"),              p_unique,  width = 5, height = 5, dpi = 150)