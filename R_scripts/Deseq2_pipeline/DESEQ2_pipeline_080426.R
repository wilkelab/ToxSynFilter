############################################################
# DESeq2 pipeline for both GSAF libraries.
#
#   Rscript DESEQ2_pipeline_080426.R 7k     # BindCraft library
#   Rscript DESEQ2_pipeline_080426.R 30k    # metagenomic library
#
# The library argument is required; it selects the input directory, the
# output directory and the volcano highlight list (config block in section 8).
############################################################

############################################################
# Setup: libraries
############################################################
library(dplyr)
library(tidyr)
library(DESeq2)
library(ggplot2)
library(ggrepel)
library(tibble)
library(patchwork)

############################################################
# 1. Build legend from CSV filenames
############################################################
build_legend <- function(dir_path) {
  csv_files <- list.files(dir_path, pattern = "\\.csv$", full.names = TRUE)
  sample_names <- sub("\\.csv$", "", basename(csv_files))
  
  # Extract T, M, R fields from filename using regex
  # Expects a TxMxRx block somewhere in the filename
  parsed <- regmatches(
    sample_names,
    regexpr("T(\\d+)M(\\d+)R(\\d+)", sample_names, perl = TRUE)
  )
  
  if (length(parsed) != length(csv_files)) {
    stop("Some filenames did not match expected TxMxRx pattern. Check input files.")
  }
  
  timepoint  <- sub("T(\\d+)M(\\d+)R(\\d+)", "T\\1", parsed)
  media      <- sub("T(\\d+)M(\\d+)R(\\d+)", "M\\2", parsed)
  replicate  <- sub("T(\\d+)M(\\d+)R(\\d+)", "R\\3", parsed)
  group      <- paste0(timepoint, media)  # e.g. "T0M1"
  
  legend <- data.frame(
    file       = csv_files,
    sample_id  = parsed,           # e.g. "T1M1R1" — unique per sample
    timepoint  = factor(timepoint),
    media      = factor(media),
    replicate  = factor(replicate),
    group      = factor(group),
    stringsAsFactors = FALSE
  )
  
  message("Legend built:")
  print(legend[, c("sample_id", "timepoint", "media", "replicate", "group")])
  
  legend
}

############################################################
# 2. Build all_counts (ID x samples)
############################################################
build_all_counts <- function(legend) {
  all_counts <- NULL
  
  for (i in seq_len(nrow(legend))) {
    fpath <- legend$file[i]
    sname <- legend$sample_id[i]
    
    message("Reading: ", fpath, " as sample: ", sname)
    
    df <- read.csv(fpath, stringsAsFactors = FALSE)
    stopifnot(all(c("ID", "Count") %in% colnames(df)))
    
    df <- df %>%
      mutate(
        ID    = trimws(as.character(ID)),
        Count = as.numeric(Count)
      ) %>%
      group_by(ID) %>%
      summarise(Count = sum(Count), .groups = "drop")
    
    colnames(df)[colnames(df) == "Count"] <- sname
    
    if (is.null(all_counts)) {
      all_counts <- df
    } else {
      all_counts <- full_join(all_counts, df, by = "ID")
    }
  }
  
  all_counts[is.na(all_counts)] <- 0
  all_counts <- all_counts %>% dplyr::filter(ID != "*")
  
  all_counts
}

############################################################
# 3. Build count_mat and coldata
############################################################
build_count_mat_and_coldata <- function(all_counts, legend) {
  count_mat <- all_counts %>%
    select(ID, all_of(legend$sample_id)) %>%
    as.data.frame()
  
  rownames(count_mat) <- count_mat$ID
  count_mat$ID <- NULL
  count_mat <- as.matrix(count_mat)
  mode(count_mat) <- "integer"
  
  coldata <- legend %>%
    transmute(
      sample_id,
      group     = factor(group),
      replicate = factor(replicate),
      timepoint = factor(timepoint),
      media     = factor(media)
    )
  
  rownames(coldata) <- coldata$sample_id
  coldata$sample_id <- NULL
  coldata <- coldata[colnames(count_mat), , drop = FALSE]
  
  stopifnot(all(colnames(count_mat) == rownames(coldata)))
  
  list(count_mat = count_mat, coldata = coldata)
}

############################################################
# 4. Run DESeq2 for any two groups (A vs B)
############################################################
run_deseq_contrast <- function(count_mat, coldata, group_ref, group_treat,
                               sfType = "poscounts", min_row_sum = 0,
                               shrink = TRUE, shrink_type = "apeglm",
                               block_on_replicate = TRUE) {
  keep <- coldata$group %in% c(group_ref, group_treat)
  count_sub  <- count_mat[, keep, drop = FALSE]
  coldata_sub <- coldata[keep, , drop = FALSE]
  coldata_sub$group     <- droplevels(coldata_sub$group)
  coldata_sub$replicate <- droplevels(coldata_sub$replicate)
  coldata_sub$group     <- relevel(coldata_sub$group, ref = group_ref)
  
  if (min_row_sum > 0) {
    keep_rows  <- rowSums(count_sub) >= min_row_sum
    count_sub  <- count_sub[keep_rows, , drop = FALSE]
  }
  
  design_formula <- if (block_on_replicate) ~ replicate + group else ~ group
  
  dds <- DESeqDataSetFromMatrix(
    countData = count_sub,
    colData   = coldata_sub,
    design    = design_formula
  )
  
  dds <- DESeq(dds, sfType = sfType)
  res <- results(dds, contrast = c("group", group_treat, group_ref))
  res <- res[order(res$padj), ]
  
  res_shrink <- NULL
  if (shrink) {
    coef_pattern <- paste0("group_", group_treat, "_vs_", group_ref)
    coef_name    <- grep(coef_pattern, resultsNames(dds), value = TRUE)
    if (length(coef_name) == 1) {
      dds_shrink <- lfcShrink(dds, coef = coef_name, type = shrink_type)
      res_shrink <- as.data.frame(dds_shrink)
      res_shrink <- res_shrink[order(res_shrink$padj), ]
    }
  }
  
  list(
    dds         = dds,
    res         = as.data.frame(res),
    res_shrink  = res_shrink,
    count_sub   = count_sub,
    coldata_sub = coldata_sub
  )
}

############################################################
# 5. Scatter plot of log10 counts for two groups
############################################################
plot_counts_scatter <- function(count_mat, coldata, group_x, group_y) {
  keep <- coldata$group %in% c(group_x, group_y)
  count_sub   <- count_mat[, keep, drop = FALSE]
  coldata_sub <- coldata[keep, , drop = FALSE]
  coldata_sub$group <- droplevels(coldata_sub$group)
  
  counts_long <- as.data.frame(count_sub) %>%
    rownames_to_column("ID") %>%
    pivot_longer(-ID, names_to = "sample", values_to = "count") %>%
    left_join(coldata_sub %>% rownames_to_column("sample"), by = "sample")
  
  counts_group <- counts_long %>%
    group_by(ID, group) %>%
    summarise(total = sum(count), .groups = "drop") %>%
    pivot_wider(names_from = group, values_from = total, names_prefix = "group_")
  
  gx <- paste0("group_", group_x)
  gy <- paste0("group_", group_y)
  
  counts_group <- counts_group %>%
    mutate(
      x = log10(.data[[gx]] + 1),
      y = log10(.data[[gy]] + 1)
    )
  
  ggplot(counts_group, aes(x = x, y = y)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "gray40") +
    geom_point(alpha = 0.5, color = "steelblue", size = 2) +
    theme_minimal(base_size = 18) +
    labs(
      title = paste0("Counts: ", group_x, " vs ", group_y),
      x     = paste0("log10 counts (", group_x, ") + 1"),
      y     = paste0("log10 counts (", group_y, ") + 1")
    )
}

############################################################
# 6.5 PCA plot
############################################################
plot_pca <- function(dds, coldata_sub, comparison_name = "") {
  vsd <- if (nrow(dds) < 1000) {
    varianceStabilizingTransformation(dds, blind = FALSE)
  } else {
    vst(dds, blind = FALSE)
  }
  
  pca_data   <- plotPCA(vsd, intgroup = "group", returnData = TRUE)
  percentVar <- round(100 * attr(pca_data, "percentVar"))
  
  ggplot(pca_data, aes(x = PC1, y = PC2, color = group, label = name)) +
    geom_point(size = 4) +
    geom_text_repel(size = 3, max.overlaps = Inf) +
    theme_minimal(base_size = 14) +
    labs(
      title = paste0("PCA: ", comparison_name),
      x     = paste0("PC1: ", percentVar[1], "% variance"),
      y     = paste0("PC2: ", percentVar[2], "% variance"),
      color = "Group"
    )
}

############################################################
# 6.6 Dispersion plot
############################################################
plot_dispersion <- function(dds, comparison_name = "") {
  plotDispEsts(dds, main = paste0("Dispersion estimates: ", comparison_name))
}

############################################################
# 6.8 Volcano plot
############################################################
# Volcano typography. base_size drives tick labels, legend and annotations; the AXIS
# TITLES are set independently below because at base_size 18 they dominate the panel.
# Change VOLCANO_AXIS_TITLE_SIZE alone to retune them without touching anything else.
VOLCANO_BASE_SIZE       <- 18
VOLCANO_AXIS_TITLE_SIZE <- 13

# The 3-panel overview figure is printed at 18 x 6 in, so its axis text and axis titles
# are doubled relative to the single-contrast volcanoes. Panel-only: the standalone
# volcanoes written by run_comparison_pipeline keep the sizes above.
PANEL_AXIS_TEXT_SIZE  <- 2 * VOLCANO_BASE_SIZE        # tick numbers
PANEL_AXIS_TITLE_SIZE <- 2 * VOLCANO_AXIS_TITLE_SIZE  # x / y axis labels

plot_volcano <- function(res_df, comparison_name = "",
                         lfc_threshold = 1, padj_threshold = 0.05,
                         highlight_ids = character(0),
                         y_cap = 70) {
  # y_cap = NULL  ->  no display cap: plot -log10(padj) as-is, no triangles, no
  # dotted cap line, and let the y scale free-range. Used by the 3-panel volcano
  # figure, where a shared hard limit would misrepresent the other contrasts.
  capped <- !is.null(y_cap)
  if (capped && (length(y_cap) != 1 || !is.finite(y_cap) || y_cap <= 0)) {
    stop("y_cap must be NULL, or one positive finite number.")
  }
  
  if (!"ID" %in% colnames(res_df)) res_df <- res_df %>% rownames_to_column("ID")
  
  df <- res_df %>%
    as.data.frame() %>%
    mutate(
      ID = trimws(as.character(ID)),
      # pmax prevents infinite y-values when an adjusted p-value is exactly 0.
      neg_log10_padj = -log10(pmax(padj, .Machine$double.xmin)),
      sig = dplyr::case_when(
        is.na(padj)                                                  ~ "NS",
        padj < padj_threshold & log2FoldChange >=  lfc_threshold     ~ "Up",
        padj < padj_threshold & log2FoldChange <= -lfc_threshold     ~ "Down",
        TRUE                                                         ~ "NS"
      ),
      # Fix the level order so the dummy legend layer below supplies the same
      # factor levels as the plotted data.
      sig = factor(sig, levels = c("Down", "NS", "Up")),
      # Values above the display cap are drawn at y_cap as upward triangles.
      off_scale = if (capped) is.finite(neg_log10_padj) & neg_log10_padj > y_cap else FALSE,
      y_plot    = if (capped) pmin(neg_log10_padj, y_cap) else neg_log10_padj
    )
  
  highlight_ids <- unique(trimws(as.character(highlight_ids)))
  highlight_ids <- highlight_ids[nzchar(highlight_ids)]
  
  highlight_df <- df %>%
    dplyr::filter(
      ID %in% highlight_ids,
      is.finite(log2FoldChange),
      is.finite(y_plot)
    )
  
  missing_highlight_ids <- setdiff(highlight_ids, highlight_df$ID)
  if (length(highlight_ids) > 0) {
    message(
      "Volcano highlights for ", comparison_name, ": ",
      nrow(highlight_df), " / ", length(highlight_ids), " IDs plotted."
    )
    if (length(missing_highlight_ids) > 0) {
      message(
        "Not plotted because the ID was absent or lacked finite DESeq2 values: ",
        paste(missing_highlight_ids, collapse = ", ")
      )
    }
  }
  
  n_total <- sum(!is.na(df$padj))
  n_down  <- sum(
    df$padj < padj_threshold & df$log2FoldChange <= -lfc_threshold,
    na.rm = TRUE
  )
  n_off_scale <- sum(df$off_scale, na.rm = TRUE)
  
  if (n_total > 0) {
    cat(sprintf(
      "Downregulated: %d / %d (%.2f%%)\n",
      n_down, n_total, 100 * n_down / n_total
    ))
  } else {
    cat("Downregulated: 0 / 0 (no non-missing adjusted p-values)\n")
  }
  
  
  # Add a small amount of room above the capped points so triangle tips are visible.
  if (capped) {
    y_upper  <- y_cap + max(3, 0.06 * y_cap)
    y_breaks <- pretty(c(0, y_cap))
    y_breaks <- sort(unique(c(
      y_breaks[y_breaks >= 0 & y_breaks <= y_cap],
      y_cap
    )))
  } else {
    y_upper  <- NULL
    y_breaks <- ggplot2::waiver()
  }

  # Each legend is built from its own invisible layer that contributes to only
  # one aesthetic. Letting the real data layers drive the legends draws the
  # highlight circle underneath the off-scale cap triangle in the shape key.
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

  # Only advertise the highlight key when something is actually highlighted.
  # Adding NULL to a ggplot is a no-op, so an empty highlight set simply drops
  # the legend entry instead of promising points that are not on the panel.
  # The fill scale and its guide are gated on the same condition, so nothing
  # dangles behind an aesthetic no layer maps.
  show_highlight_key <- nrow(highlight_df) > 0

  highlight_key_layer <- if (show_highlight_key) {
    geom_point(
      data = highlight_legend_df,
      aes(x = x, y = y, fill = highlight),
      inherit.aes = FALSE,
      shape = 21,
      color = "black",
      alpha = 0,
      show.legend = c(fill = TRUE, colour = FALSE, shape = FALSE)
    )
  } else {
    NULL
  }

  highlight_fill_scale <- if (show_highlight_key) {
    scale_fill_manual(
      name = NULL,
      values = c("Sequences tested in monoculture" = "gold"),
      breaks = "Sequences tested in monoculture"
    )
  } else {
    NULL
  }

  highlight_fill_guide <- if (show_highlight_key) {
    guides(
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
    )
  } else {
    NULL
  }

  ggplot(
    df,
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
    {if (capped) geom_hline(
      yintercept = y_cap,
      linetype = "dotted",
      color = "gray60",
      linewidth = 0.45
    )} +
    # The real data layers are muted from every legend; the dummy layers below
    # supply the keys instead.
    geom_point(
      alpha = 0.6,
      size = 1.8,
      na.rm = TRUE,
      show.legend = FALSE
    ) +

    # Highlighted observations within the displayed range remain yellow circles.
    geom_point(
      data = dplyr::filter(highlight_df, !off_scale),
      aes(x = log2FoldChange, y = y_plot),
      inherit.aes = FALSE,
      shape = 21,
      fill = "gold",
      color = "black",
      stroke = 0.9,
      size = 4.2,
      show.legend = FALSE
    ) +

    # Highlighted off-scale observations are yellow upward triangles.
    geom_point(
      data = dplyr::filter(highlight_df, off_scale),
      aes(x = log2FoldChange, y = y_plot),
      inherit.aes = FALSE,
      shape = 24,
      fill = "gold",
      color = "black",
      stroke = 0.9,
      size = 4.8,
      show.legend = FALSE
    ) +

    # Legend-only layers: drawn at the origin with alpha = 0, each restricted to
    # a single aesthetic so no glyph is composited on top of another.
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
    highlight_key_layer +

    scale_color_manual(
      values = c(Down = "#FC434F", NS = "#ADADADAB", Up = "#349470"),
      labels = c(Down = "Depleted", NS = "Not significant", Up = "Enriched"),
      name   = "Status"
    ) +
    highlight_fill_scale +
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
      limits = if (capped) c(0, y_upper) else NULL,
      breaks = y_breaks,
      expand = expansion(mult = c(0, 0.02))
    ) +
    guides(
      color = guide_legend(
        order = 1,
        override.aes = list(size = 5, alpha = 1)
      ),
      shape = guide_legend(
        order = 2,
        override.aes = list(size = 4, alpha = 1)
      )
    ) +
    highlight_fill_guide +
    theme_minimal(base_size = VOLCANO_BASE_SIZE) +
    theme(
      # Axis titles only -- everything else stays at base_size.
      axis.title = element_text(size = VOLCANO_AXIS_TITLE_SIZE),

      # Draw a solid black frame around the plotting panel.
      panel.border = element_rect(
        color = "black",
        fill = NA,
        linewidth = 0.8
      ),
      
      # theme_minimal() hides axis ticks, so turn them back on.
      axis.ticks = element_line(
        color = "black",
        linewidth = 0.6
      ),
      
      # A negative tick length makes the ticks point into the panel.
      axis.ticks.length = grid::unit(-0.18, "cm"),
      
      # Add space between the inward ticks and the tick labels.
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
}
############################################################
# 7b. RUN-LEVEL PANELS  (added 2026-08-08)
############################################################

# T2 replicate correlations: rows = induction, columns = replicate pairs.
# Use log10(normalized count + 1) from this contrast's fitted dds, preserving
# the poscounts normalization used by its volcano plot.
AXIS_MIN <- 0   # fixed replicate-scatter axis range, shared by 7k and 30k
AXIS_MAX <- 5

# Row-strip labels for the replicate panel: show the assay condition rather than the
# internal group code (M1 = uninduced control, M2 = induced).
GROUP_LABELS <- c(T2M1 = "Uninduced", T2M2 = "Induced")

# One size for every piece of text in the replicate panel. theme_minimal() would
# otherwise drop tick labels and strips to rel(0.8) of base_size and leave the
# correlation annotation on its own mm-based scale.
REP_FONT_SIZE <- 14

plot_replicate_scatter_panel <- function(dds, groups = c("T2M1", "T2M2")) {
  norm  <- DESeq2::counts(dds, normalized = TRUE)
  cd    <- as.data.frame(SummarizedExperiment::colData(dds))
  cd$sample <- rownames(cd)

  pairs <- list(c("R1", "R2"), c("R1", "R3"), c("R2", "R3"))
  rows  <- list()
  stats <- list()

  for (g in groups) {
    for (pr in pairs) {
      sx <- cd$sample[cd$group == g & cd$replicate == pr[1]]
      sy <- cd$sample[cd$group == g & cd$replicate == pr[2]]
      if (length(sx) != 1 || length(sy) != 1) next
      x <- log10(norm[, sx] + 1)
      y <- log10(norm[, sy] + 1)
      pair_lab <- paste0(pr[1], " vs ", pr[2])
      rows[[length(rows) + 1]] <- data.frame(
        group = g, pair = pair_lab, x = x, y = y, row.names = NULL
      )
      stats[[length(stats) + 1]] <- data.frame(
        group = g, pair = pair_lab,
        # Two lines: at REP_FONT_SIZE the one-line form runs past the facet edge and
        # the trailing digits of the Spearman value get clipped.
        label = sprintf("Pearson r = %.3f\nSpearman r = %.3f",
                        stats::cor(x, y, method = "pearson"),
                        stats::cor(x, y, method = "spearman")),
        row.names = NULL
      )
    }
  }
  if (length(rows) == 0) return(NULL)

  df  <- do.call(rbind, rows)
  ann <- do.call(rbind, stats)

  # Fixed 0-5 square on both axes, so the 7k and 30k panels are directly comparable
  # and the identity line always sits at 45 degrees. coord_equal() ZOOMS rather than
  # filtering, so nothing is dropped from the correlations either way -- but a point
  # outside the box would be invisible, so say so rather than silently hide it.
  data_max <- max(c(df$x, df$y), na.rm = TRUE)
  if (data_max > AXIS_MAX) {
    warning(sprintf(
      "replicate scatter: %d point(s) exceed the fixed axis max (max = %.2f > %.1f) and are off-panel",
      sum(df$x > AXIS_MAX | df$y > AXIS_MAX, na.rm = TRUE), data_max, AXIS_MAX))
  }
  ann$x <- AXIS_MIN; ann$y <- AXIS_MAX

  df$group  <- factor(GROUP_LABELS[df$group],  levels = unname(GROUP_LABELS[groups]))
  ann$group <- factor(GROUP_LABELS[ann$group], levels = unname(GROUP_LABELS[groups]))

  ggplot(df, aes(x = x, y = y)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "gray40") +
    # alpha halved 0.35 -> 0.175: at 7k-30k points per facet the cloud saturates and
    # the dense core reads as solid, hiding where the mass actually sits.
    geom_point(alpha = 0.175, color = "steelblue", size = 1) +
    # geom_text sizes in mm, themes size in pt -- /.pt converts, so this annotation
    # lands at the same REP_FONT_SIZE points as the axis titles.
    geom_text(data = ann, aes(x = x, y = y, label = label),
              hjust = 0, vjust = 1, size = REP_FONT_SIZE / .pt, inherit.aes = FALSE) +
    facet_grid(group ~ pair) +
    coord_equal(xlim = c(AXIS_MIN, AXIS_MAX), ylim = c(AXIS_MIN, AXIS_MAX)) +
    theme_minimal(base_size = REP_FONT_SIZE) +
    theme(
      axis.text  = element_text(size = REP_FONT_SIZE),
      strip.text = element_text(size = REP_FONT_SIZE)
    ) +
    labs(x = "log10(norm + 1)", y = "log10(norm + 1)")
}

# 1x3 volcano panel: no y-cap, no highlighting. The per-contrast volcanoes written by
# run_comparison_pipeline keep their cap and their gold tested-sequence points; this is
# the companion overview figure, so a shared hard limit and highlights specific to one
# contrast would both be misleading here.
plot_volcano_panel <- function(all_results, panel_order, lfc_threshold = 1,
                               padj_threshold = 0.05) {
  plots <- list()
  for (nm in panel_order) {
    dr <- all_results[[nm]]
    if (is.null(dr)) next
    res <- if (!is.null(dr$res_shrink)) dr$res_shrink else dr$res
    plots[[length(plots) + 1]] <-
      plot_volcano(res, comparison_name = nm,
                   lfc_threshold = lfc_threshold,
                   padj_threshold = padj_threshold,
                   highlight_ids = character(0),
                   y_cap = NULL) +
      # Added after plot_volcano()'s own theme() so these win. axis.text.x/.y are set
      # there without a size, so they inherit the size given here.
      theme(
        legend.position = "none",
        axis.text  = element_text(size = PANEL_AXIS_TEXT_SIZE),
        axis.title = element_text(size = PANEL_AXIS_TITLE_SIZE)
      )
  }
  if (length(plots) == 0) return(NULL)
  patchwork::wrap_plots(plots, nrow = 1)
}


############################################################
# 7. Automated pipeline
############################################################
run_comparison_pipeline <- function(count_mat, coldata, comparisons,
                                    output_dir = "deseq2_results",
                                    volcano_lfc_threshold = 1,
                                    volcano_padj_threshold = 0.05,
                                    volcano_y_cap = 70,
                                    volcano_highlight_ids = character(0),
                                    block_on_replicate = TRUE,
                                    generate_qc_plots = TRUE) {
  if (!dir.exists(output_dir)) dir.create(output_dir, recursive = TRUE)
  
  results_list <- list()
  
  for (i in seq_along(comparisons)) {
    comp  <- comparisons[[i]]
    ref   <- comp$ref
    treat <- comp$treat
    name  <- comp$name
    
    message("\n========================================")
    message("Processing: ", name, "  (", ref, " vs ", treat, ")")
    message("========================================\n")
    
    deseq_out <- run_deseq_contrast(
      count_mat, coldata,
      group_ref  = ref,
      group_treat = treat,
      min_row_sum = 0,
      shrink      = TRUE,
      block_on_replicate = block_on_replicate
    )
    
    # Save full results
    if (!is.null(deseq_out$res_shrink)) {
      res_df <- deseq_out$res_shrink %>% rownames_to_column("ID")
      write.csv(res_df,
                file.path(output_dir, paste0(name, "_DESeq2_shrunken.csv")),
                row.names = FALSE)
    }
    
    # QC plots
    if (generate_qc_plots) {
      png(file.path(output_dir, paste0(name, "_PCA.png")),
          width = 8, height = 6, units = "in", res = 300)
      print(plot_pca(deseq_out$dds, deseq_out$coldata_sub, name))
      dev.off()
      
      png(file.path(output_dir, paste0(name, "_dispersion.png")),
          width = 8, height = 6, units = "in", res = 300)
      plot_dispersion(deseq_out$dds, name)
      dev.off()
    }
    
    # Scatter + volcano
    png(file.path(output_dir, paste0(name, "_scatter.png")),
        width = 10, height = 8, units = "in", res = 300)
    print(plot_counts_scatter(count_mat, coldata, ref, treat))
    
    dev.off()
    
    # Standardization exploration: FIG_STD_SIZE / FIG_STD_FONT_PT resize and resize-text
    # this volcano only, so the scatter written above keeps its shipped dimensions.
    .vw <- 8; .vh <- 5; .vres <- 300
    if (nzchar(Sys.getenv("FIG_STD_SIZE"))) {
      .wh <- as.numeric(strsplit(tolower(Sys.getenv("FIG_STD_SIZE")), "x")[[1]])
      .vw <- .wh[1]; .vh <- .wh[2]; .vres <- 600
    }
    png(file.path(output_dir, paste0(name, "_volcano.png")),
        width = .vw, height = .vh, units = "in", res = .vres)
    .vp <- plot_volcano(
      if (!is.null(deseq_out$res_shrink)) deseq_out$res_shrink else deseq_out$res,
      comparison_name = name,
      lfc_threshold   = volcano_lfc_threshold,
      padj_threshold  = volcano_padj_threshold,
      highlight_ids   = volcano_highlight_ids,
      y_cap           = volcano_y_cap
    )
    if (nzchar(Sys.getenv("FIG_STD_FONT_PT"))) {
      .fp <- as.numeric(Sys.getenv("FIG_STD_FONT_PT"))
      .vp <- .vp + theme(text = element_text(size = .fp),
                         axis.title = element_text(size = .fp),
                         axis.text = element_text(size = .fp),
                         legend.text = element_text(size = .fp),
                         legend.title = element_text(size = .fp),
                         plot.title = element_text(size = .fp),
                         plot.subtitle = element_text(size = .fp))
      # Legend keys are sized in mm by override.aes, so the font override alone leaves
      # them big enough to squeeze the panel off a small canvas.
      # The full key text is wider than half a 3 in canvas, so the legend only fits
      # beside the panel once its longest label is shortened.
      .vp <- suppressMessages(.vp + scale_fill_manual(
        name   = NULL,
        values = c("Sequences tested in monoculture" = "gold"),
        breaks = "Sequences tested in monoculture",
        labels = "Tested in monoculture"
      ))
      .vp <- .vp + guides(
        color = guide_legend(order = 1,
                             override.aes = list(size = 1.3, alpha = 1)),
        # The circle-vs-triangle key restates what the dotted cap line already shows, and
        # on this canvas its row costs more than it explains.
        shape = "none",
        fill  = guide_legend(order = 2,
                             override.aes = list(shape = 21, size = 1.3,
                                                 color = "black", alpha = 1,
                                                 stroke = 0.4))
      ) + theme(
        legend.position    = "bottom",
        legend.box         = "vertical",
        legend.key.size    = unit(0.10, "in"),
        legend.key.spacing = unit(1, "pt"),
        legend.spacing.y   = unit(1, "pt"),
        legend.margin      = margin(0, 0, 0, 0),
        legend.box.spacing = unit(3, "pt")
      )
      # Marker sizes are fixed millimetres set per layer, so on a small canvas the gold
      # highlights merge into each other and spill past the panel border.
      for (.i in seq_along(.vp$layers)) {
        .s <- .vp$layers[[.i]]$aes_params$size
        if (!is.null(.s)) .vp$layers[[.i]]$aes_params$size <- .s * 0.35
      }
    }
    print(.vp)
    dev.off()
    
    results_list[[name]] <- deseq_out
  }
  
  message("\nAll comparisons complete! Results saved to: ", output_dir)
  invisible(results_list)
}

############################################################
# 8. MAIN EXECUTION
############################################################

# Library selection. Required, with no default: the two libraries are not
# interchangeable, and a silent fallback would read one library's counts while
# the caller expected the other.
lib <- commandArgs(trailingOnly = TRUE)[1]
if (!isTRUE(lib %in% c("7k", "30k"))) {
  stop("Usage: Rscript DESEQ2_pipeline_080426.R <7k|30k>", call. = FALSE)
}

dir_path  <- paste0("GSAF_data_", lib)
legend    <- build_legend(dir_path)
all_counts <- build_all_counts(legend)
inputs    <- build_count_mat_and_coldata(all_counts, legend)
count_mat <- inputs$count_mat
coldata   <- inputs$coldata

# Auto-generated comparisons based on your design:
# Within-timepoint (media): T1M1 vs T1M2, T2M1 vs T2M2
# Within-media (timepoint): T0M1 vs T2M1, T0M2 vs T2M2
comparisons <- list(
  # Media comparisons (within timepoint)
  list(ref = "T1M1", treat = "T1M2", name = "T1_M1_vs_M2"),
  list(ref = "T2M1", treat = "T2M2", name = "T2_M1_vs_M2"),
  # Timepoint comparisons (within media)
  list(ref = "T0M1", treat = "T2M1", name = "M1_T0_vs_T2"),
  list(ref = "T1M2", treat = "T2M2", name = "M2_T1_vs_T2")
  
)


# Toggle gold monoculture points and their legend key on volcano plots.
VOLCANO_SHOW_HIGHLIGHTS <- TRUE

# IDs to emphasize as yellow points on every volcano plot, per library.
# 7k = BindCraft design IDs; 30k = metagenomic accessions, verified present in
# all four comparisons. The two lists are disjoint.
volcano_highlight_ids <- list(
  "7k" = c(
    "T06A0377", "T02A1985", "T08A0444",
    "T06A1103", "T08A0153", "T08A0122",
    "T08A0445", "T08A0152", "T03A0593",
    "T08A0263", "T04A0949", "T02A0195", "T04A0962"
  ),
  "30k" = c(
    "KLV09598.1_1", "EOJ97614.1_1", "EOJ57585.1_1",
    "AUJI01000018.16164061954_4", "KMV15954.1_8", "BAE46251.1_8",
    "EGG92674.1", "KMK52890.1"
  )
)[[lib]]

# Timestamped output directory
output_dir <- file.path(paste0("deseq2_results_GSAF_", lib), format(Sys.time(), "%Y%m%d_%H%M%S"))

all_results <- run_comparison_pipeline(
  count_mat             = count_mat,
  coldata               = coldata,
  comparisons           = comparisons,
  output_dir            = output_dir,
  volcano_lfc_threshold = 1,
  volcano_padj_threshold = 0.05,
  volcano_y_cap         = 70,
  volcano_highlight_ids = if (VOLCANO_SHOW_HIGHLIGHTS) volcano_highlight_ids else character(0),
  block_on_replicate    = TRUE,
  generate_qc_plots     = TRUE
)

############################################################
# 9. RUN-LEVEL PANELS
############################################################

# (a) replicate-correlation QC for the T2 contrast
if (!is.null(all_results[["T2_M1_vs_M2"]])) {
  rep_panel <- plot_replicate_scatter_panel(all_results[["T2_M1_vs_M2"]]$dds)
  if (!is.null(rep_panel)) {
    png(file.path(output_dir, "replicate_scatter_T2.png"),
        width = 12, height = 8, units = "in", res = 300)
    print(rep_panel)
    dev.off()
    message("Wrote replicate_scatter_T2.png")
  }
}

# (b) 3-panel volcano overview: uncapped y, no highlighting
volcano_panel <- plot_volcano_panel(
  all_results,
  panel_order = c("M1_T0_vs_T2", "T1_M1_vs_M2", "T2_M1_vs_M2"),
  lfc_threshold = 1, padj_threshold = 0.05
)
if (!is.null(volcano_panel)) {
  png(file.path(output_dir, "volcano_panel_3.png"),
      width = 18, height = 6, units = "in", res = 300)
  print(volcano_panel)
  dev.off()
  message("Wrote volcano_panel_3.png")
}
