############################################################
# Setup: libraries
############################################################
library(dplyr)
library(tidyr)
library(DESeq2)
library(ggplot2)
library(ggrepel)
library(tibble)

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
# 6. Two-panel barplot
############################################################
plot_barplot <- function(count_mat, coldata, group_ref, group_treat) {
  keep <- coldata$group %in% c(group_ref, group_treat)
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
  
  ref_col   <- paste0("group_", group_ref)
  treat_col <- paste0("group_", group_treat)
  
  plot_df <- counts_group %>%
    mutate(ref = .data[[ref_col]], treat = .data[[treat_col]]) %>%
    arrange(desc(ref)) %>%
    mutate(ID = factor(ID, levels = ID)) %>%
    select(ID, ref, treat) %>%
    pivot_longer(cols = c(ref, treat), names_to = "condition", values_to = "count") %>%
    mutate(
      log10_count = log10(count + 1),
      condition   = factor(condition,
                           levels = c("ref", "treat"),
                           labels = c(group_ref, group_treat))
    )
  
  ggplot(plot_df, aes(x = ID, y = log10_count)) +
    geom_col() +
    facet_wrap(~ condition, ncol = 2, scales = "free_y") +
    theme_minimal(base_size = 14) +
    theme(
      axis.text.x  = element_blank(),
      axis.ticks.x = element_blank(),
      panel.spacing = unit(1, "lines")
    ) +
    labs(
      title = paste0("Per-ID counts: ", group_ref, " vs ", group_treat),
      x     = paste0("IDs (sorted by ", group_ref, " counts)"),
      y     = "log10(count + 1)"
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
# 6.7 P-value histogram
############################################################
plot_pvalue_hist <- function(res_df, comparison_name = "") {
  if (!"ID" %in% colnames(res_df)) res_df <- res_df %>% rownames_to_column("ID")
  
  ggplot(res_df, aes(x = pvalue)) +
    geom_histogram(bins = 50, fill = "grey70", color = "black") +
    theme_minimal(base_size = 14) +
    labs(
      title = paste0("P-value distribution: ", comparison_name),
      x     = "P-value",
      y     = "Frequency"
    ) +
    geom_hline(yintercept = nrow(res_df) / 50,
               linetype = "dashed", color = "red", linewidth = 0.5) +
    annotate("text", x = 0.75, y = nrow(res_df) / 50 * 1.1,
             label = "Expected uniform\ndistribution", color = "red", size = 3)
}

############################################################
# 6.8 Volcano plot
############################################################
plot_volcano <- function(res_df, comparison_name = "",
                         lfc_threshold = 1, padj_threshold = 0.05,
                         highlight_ids = character(0),
                         y_cap = 70) {
  if (length(y_cap) != 1 || !is.finite(y_cap) || y_cap <= 0) {
    stop("y_cap must be one positive, finite number.")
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
      off_scale = is.finite(neg_log10_padj) & neg_log10_padj > y_cap,
      y_plot    = pmin(neg_log10_padj, y_cap)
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
  y_upper  <- y_cap + max(3, 0.06 * y_cap)
  y_breaks <- pretty(c(0, y_cap))
  y_breaks <- sort(unique(c(
    y_breaks[y_breaks >= 0 & y_breaks <= y_cap],
    y_cap
  )))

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
    geom_hline(
      yintercept = y_cap,
      linetype = "dotted",
      color = "gray60",
      linewidth = 0.45
    ) +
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
      values = c(Down = "#FC434F", NS = "#ADADADAB", Up = "#349470")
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
# Filter results
############################################################
filter_results <- function(res_df, min_basemean = 5, max_lfcse = 2, max_padj = 0.05) {
  if (!"ID" %in% colnames(res_df)) res_df <- res_df %>% rownames_to_column("ID")
  
  n_before <- nrow(res_df)
  filtered <- res_df %>%
    dplyr::filter(
      !is.na(baseMean), !is.na(lfcSE), !is.na(padj),
      baseMean >= min_basemean,
      lfcSE    <= max_lfcse,
      padj     <  max_padj
    ) %>%
    arrange(padj, desc(abs(log2FoldChange)))
  
  n_after <- nrow(filtered)
  cat(sprintf("\nFiltering Summary:\n"))
  cat(sprintf("  Before: %d  After: %d  Removed: %d (%.1f%%)\n",
              n_before, n_after, n_before - n_after,
              100 * (n_before - n_after) / n_before))
  cat(sprintf("  Criteria: baseMean >= %g, lfcSE <= %g, padj < %g\n\n",
              min_basemean, max_lfcse, max_padj))
  filtered
}

############################################################
# 7. Automated pipeline
############################################################
run_comparison_pipeline <- function(count_mat, coldata, comparisons,
                                    output_dir = "deseq2_results",
                                    label_threshold = 1, top_n = NULL,
                                    volcano_lfc_threshold = 1,
                                    volcano_padj_threshold = 0.05,
                                    volcano_y_cap = 70,
                                    volcano_highlight_ids = character(0),
                                    filter_min_basemean = 5,
                                    filter_max_lfcse = 2,
                                    filter_max_padj = 0.05,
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
    
    # Save full + filtered results
    if (!is.null(deseq_out$res_shrink)) {
      res_df     <- deseq_out$res_shrink %>% rownames_to_column("ID")
      write.csv(res_df,
                file.path(output_dir, paste0(name, "_DESeq2_shrunken.csv")),
                row.names = FALSE)
      
      filtered_df <- filter_results(res_df, filter_min_basemean,
                                    filter_max_lfcse, filter_max_padj)
      write.csv(filtered_df,
                file.path(output_dir, paste0(name, "_DESeq2_filtered.csv")),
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
      
      png(file.path(output_dir, paste0(name, "_pvalue_hist.png")),
          width = 8, height = 6, units = "in", res = 300)
      print(plot_pvalue_hist(
        if (!is.null(deseq_out$res_shrink)) deseq_out$res_shrink else deseq_out$res,
        name))
      dev.off()
    }
    
    # Scatter + barplot + volcano
    png(file.path(output_dir, paste0(name, "_scatter.png")),
        width = 10, height = 8, units = "in", res = 300)
    print(plot_counts_scatter(count_mat, coldata, ref, treat))
    
    dev.off()
    
    png(file.path(output_dir, paste0(name, "_barplot.png")),
        width = 12, height = 6, units = "in", res = 300)
    print(plot_barplot(count_mat, coldata, ref, treat))
    dev.off()
    
    png(file.path(output_dir, paste0(name, "_volcano.png")),
        width = 8, height = 5, units = "in", res = 300)
    print(plot_volcano(
      if (!is.null(deseq_out$res_shrink)) deseq_out$res_shrink else deseq_out$res,
      comparison_name = name,
      lfc_threshold   = volcano_lfc_threshold,
      padj_threshold  = volcano_padj_threshold,
      highlight_ids   = volcano_highlight_ids,
      y_cap           = volcano_y_cap
    ))
    dev.off()
    
    results_list[[name]] <- deseq_out
  }
  
  message("\nAll comparisons complete! Results saved to: ", output_dir)
  invisible(results_list)
}

############################################################
# 8. MAIN EXECUTION
############################################################

dir_path  <- "GSAF_data_7k"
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


# # IDs to emphasize as yellow points on every volcano plot
# volcano_highlight_ids <- c(
#   "T06A0377", "T02A1985", "T01A1011", "T08A0444",
#   "T06A1103", "T08A0153", "T08A0122", "T01A1470",
#   "T05A1201", "T08A0445", "T08A0152", "T03A0593",
#   "T08A0263", "T04A0949", "T02A0195", "T04A0962"
# )
# IDs to emphasize as yellow points on every volcano plot
volcano_highlight_ids <- c(
  "T06A0377", "T02A1985", "T08A0444",
  "T06A1103", "T08A0153", "T08A0122",
  "T08A0445", "T08A0152", "T03A0593",
  "T08A0263", "T04A0949", "T02A0195", "T04A0962"
)

# Timestamped output directory
output_dir <- file.path("deseq2_results_GSAF_7k", format(Sys.time(), "%Y%m%d_%H%M%S"))

all_results <- run_comparison_pipeline(
  count_mat             = count_mat,
  coldata               = coldata,
  comparisons           = comparisons,
  output_dir            = output_dir,
  label_threshold       = 1,
  top_n                 = NULL,
  volcano_lfc_threshold = 1,
  volcano_padj_threshold = 0.05,
  volcano_y_cap         = 70,
  volcano_highlight_ids = volcano_highlight_ids,
  filter_min_basemean   = 5,
  filter_max_lfcse      = 2,
  filter_max_padj       = 0.05,
  block_on_replicate    = TRUE,
  generate_qc_plots     = TRUE
)
