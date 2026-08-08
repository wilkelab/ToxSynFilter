# Quick replot of only the final T2 M1-vs-M2 volcano plot.
# This reuses the newest saved DESeq2 result and does NOT rerun DESeq2.

library(dplyr)
library(ggplot2)

results_root <- "deseq2_results_GSAF_7k"
comparison_name <- "T2_M1_vs_M2"
lfc_threshold <- 1
padj_threshold <- 0.05
y_cap <- 70

highlight_ids <- c(
  "T06A0377", "T02A1985", "T08A0444",
  "T06A1103", "T08A0153", "T08A0122",
  "T08A0445", "T08A0152", "T03A0593",
  "T08A0263", "T04A0949", "T02A0195", "T04A0962"
)

# Find the most recently modified saved result for this comparison.
result_files <- list.files(
  results_root,
  pattern = paste0("^", comparison_name, "_DESeq2_shrunken\\.csv$"),
  recursive = TRUE,
  full.names = TRUE
)

if (length(result_files) == 0) {
  stop(
    "No saved ", comparison_name, " shrunken result was found under '",
    results_root, "'. Run DESeq2 once before using this quick replot script."
  )
}

result_file <- result_files[which.max(file.info(result_files)$mtime)]
message("Using: ", result_file)

res_df <- read.csv(result_file, stringsAsFactors = FALSE, check.names = FALSE)

required_columns <- c("ID", "log2FoldChange", "padj")
missing_columns <- setdiff(required_columns, colnames(res_df))
if (length(missing_columns) > 0) {
  stop("Missing required columns: ", paste(missing_columns, collapse = ", "))
}

plot_df <- res_df %>%
  mutate(
    ID = trimws(as.character(ID)),
    neg_log10_padj = -log10(pmax(padj, .Machine$double.xmin)),
    sig = case_when(
      is.na(padj) ~ "NS",
      padj < padj_threshold & log2FoldChange >= lfc_threshold ~ "Up",
      padj < padj_threshold & log2FoldChange <= -lfc_threshold ~ "Down",
      TRUE ~ "NS"
    ),
    sig = factor(sig, levels = c("Down", "NS", "Up")),
    off_scale = is.finite(neg_log10_padj) & neg_log10_padj > y_cap,
    y_plot = pmin(neg_log10_padj, y_cap)
  )

highlight_df <- plot_df %>%
  filter(
    ID %in% highlight_ids,
    is.finite(log2FoldChange),
    is.finite(y_plot)
  )

y_upper <- y_cap + max(3, 0.06 * y_cap)
y_breaks <- pretty(c(0, y_cap))
y_breaks <- sort(unique(c(
  y_breaks[y_breaks >= 0 & y_breaks <= y_cap],
  y_cap
)))

# Each legend uses its own layer and contributes to only one aesthetic.
# This prevents a circle from being drawn underneath the cap triangle.
status_legend_df <- data.frame(
  x = 0,
  y = 0,
  sig = factor(c("Down", "NS", "Up"), levels = c("Down", "NS", "Up"))
)
cap_legend_df <- data.frame(
  x = 0,
  y = 0,
  off_scale = c(FALSE, TRUE)
)
highlight_legend_df <- data.frame(
  x = 0,
  y = 0,
  highlight = "Sequences tested in monoculture"
)

p <- ggplot(
  plot_df,
  aes(
    x = log2FoldChange,
    y = y_plot,
    color = sig,
    shape = off_scale
  )
) +
  geom_vline(
    xintercept = c(-lfc_threshold, lfc_threshold),
    linetype = "dashed",
    color = "gray50"
  ) +
  geom_hline(
    yintercept = -log10(padj_threshold),
    linetype = "dashed",
    color = "gray50"
  ) +
  geom_hline(
    yintercept = y_cap,
    linetype = "dotted",
    color = "gray60",
    linewidth = 0.45
  ) +
  geom_point(
    alpha = 0.6,
    size = 1.8,
    na.rm = TRUE,
    show.legend = FALSE
  ) +
  geom_point(
    data = filter(highlight_df, !off_scale),
    aes(x = log2FoldChange, y = y_plot),
    inherit.aes = FALSE,
    shape = 21,
    fill = "gold",
    color = "black",
    stroke = 0.9,
    size = 4.2,
    show.legend = FALSE
  ) +
  geom_point(
    data = filter(highlight_df, off_scale),
    aes(x = log2FoldChange, y = y_plot),
    inherit.aes = FALSE,
    shape = 24,
    fill = "gold",
    color = "black",
    stroke = 0.9,
    size = 4.8,
    show.legend = FALSE
  ) +
  geom_point(
    data = status_legend_df,
    aes(x = x, y = y, color = sig),
    inherit.aes = FALSE,
    shape = 16,
    alpha = 0,
    show.legend = c(colour = TRUE, shape = FALSE, fill = FALSE)
  ) +
  geom_point(
    data = cap_legend_df,
    aes(x = x, y = y, shape = off_scale),
    inherit.aes = FALSE,
    color = "black",
    alpha = 0,
    show.legend = c(shape = TRUE, colour = FALSE, fill = FALSE)
  ) +
  geom_point(
    data = highlight_legend_df,
    aes(x = x, y = y, fill = highlight),
    inherit.aes = FALSE,
    shape = 21,
    color = "black",
    alpha = 0,
    show.legend = c(fill = TRUE, colour = FALSE, shape = FALSE)
  ) +
  scale_color_manual(
    values = c(Down = "#FC434F", NS = "#ADADADAB", Up = "#349470"),
    labels = c(Down = "Depleted", NS = "Not significant", Up = "Enriched"),
    name   = "Status"
  ) +
  scale_fill_manual(
    name = NULL,
    values = c("Sequences tested in monoculture" = "gold"),
    breaks = "Sequences tested in monoculture"
  ) +
  scale_shape_manual(
    values = c(`FALSE` = 16, `TRUE` = 17),
    breaks = c("FALSE", "TRUE"),
    labels = c(
      "Within displayed range",
      paste0("Above cap (> ", format(y_cap, trim = TRUE), ")")
    ),
    name = "Y-axis display"
  ) +
  scale_y_continuous(
    limits = c(0, y_upper),
    breaks = y_breaks,
    expand = expansion(mult = c(0, 0))
  ) +
  guides(
    color = guide_legend(
      order = 1,
      override.aes = list(size = 5, alpha = 1)
    ),
    shape = guide_legend(
      order = 2,
      override.aes = list(size = 4, alpha = 1)
    ),
    fill = guide_legend(
      order = 3,
      override.aes = list(
        shape = 21,
        size = 4.2,
        color = "black",
        alpha = 1,
        stroke = 0.9
      )
    )
  ) +
  theme_minimal(base_size = 18) +
  theme(
    panel.border = element_rect(
      color = "black",
      fill = NA,
      linewidth = 0.8
    ),
    axis.ticks = element_line(
      color = "black",
      linewidth = 0.6
    ),
    axis.ticks.length = grid::unit(-0.18, "cm"),
    axis.text.x = element_text(
      color = "black",
      margin = margin(t = 8)
    ),
    axis.text.y = element_text(
      color = "black",
      margin = margin(r = 8)
    )
  ) +
  labs(
    x = expression(log[2] ~ "Fold Change"),
    y = expression(-log[10]("adjusted p-value")),
    color = "Status"
  )

output_file <- file.path(
  dirname(result_file),
  paste0(comparison_name, "_volcano_fixed.png")
)

ggsave(
  filename = output_file,
  plot = p,
  width = 8,
  height = 5,
  units = "in",
  dpi = 300,
  bg = "white"
)

message("Saved: ", output_file)

