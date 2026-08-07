#!/usr/bin/env Rscript
# Tidy monoculture OD600 growth-curve data and join NGS DESeq2 log2FoldChange.
#
# Input  : plate-reader wide export(s) -- one row per timepoint, one column per well
#          ("Time [s]", "Temp. [degC]", A1, A2, ... H12)
# Output : monoculture_od_tidy.csv         -- one row per (well, timepoint)
#          monoculture_od_well_summary.csv -- one row per well (growth metrics)
#
# Plate layout (96-well, two 6-column blocks; each block is M1 | M2 triplicates):
#
#               cols 1-3 (M1)  cols 4-6 (M2)   |   cols 7-9 (M1)  cols 10-12 (M2)
#     row A     T06A0377                       |   T03A0593
#     row B     T02A1985                       |   T08A0263
#     row C     T08A0444                       |   T04A0949
#     row D     T06A1103                       |   T02A0195
#     row E     T08A0153                       |   T04A0962
#     row F     T08A0122                       |   GFP
#     row G     T08A0445                       |   BLANK
#     row H     T08A0152                       |   BLANK
#
# Usage:
#     Rscript tidy_monoculture_od.R
#     Rscript tidy_monoculture_od.R --od entire_monoculture_dataset.csv --outdir .

suppressPackageStartupMessages({
  library(readr)
  library(dplyr)
  library(tidyr)
  library(stringr)
  library(purrr)
})

here <- tryCatch(
  dirname(normalizePath(sub("^--file=", "",
    grep("^--file=", commandArgs(FALSE), value = TRUE)[1]))),
  error = function(e) getwd()
)
if (is.na(here) || !nzchar(here)) here <- getwd()

DEFAULT_OD    <- file.path(here, "entire_monoculture_dataset.csv")
DEFAULT_DESEQ <- file.path(dirname(dirname(dirname(here))), "data", "T2_M1_vs_M2_DESeq2_shrunken_7k.csv")

LOG_FLOOR <- 1e-3  # OD floor before log, so blank-corrected <=0 does not blow up
MU_WINDOW <- 5     # points per rolling ln(OD) slope fit (5 x 15 min = 1 h)

# --- plate map --------------------------------------------------------------
LEFT_BLOCK <- c(A = "T06A0377", B = "T02A1985", C = "T08A0444", D = "T06A1103",
                E = "T08A0153", F = "T08A0122", G = "T08A0445", H = "T08A0152")
RIGHT_BLOCK <- c(A = "T03A0593", B = "T08A0263", C = "T04A0949", D = "T02A0195",
                 E = "T04A0962", F = "GFP",      G = "BLANK",    H = "BLANK")

COL_MAP <- tibble(
  col_num   = 1:12,
  block     = rep(c("left", "right"), each = 6),
  treatment = rep(c("M1", "M1", "M1", "M2", "M2", "M2"), times = 2)
)

# --- tiny CLI ---------------------------------------------------------------
parse_args <- function(argv) {
  opts <- list(od = DEFAULT_OD, deseq = DEFAULT_DESEQ,
               outdir = here, prefix = "monoculture_od")
  i <- 1
  while (i <= length(argv)) {
    key <- sub("^--", "", argv[i])
    if (!key %in% names(opts)) stop("unknown argument: ", argv[i])
    vals <- character(0)
    j <- i + 1
    while (j <= length(argv) && !startsWith(argv[j], "--")) {
      vals <- c(vals, argv[j]); j <- j + 1
    }
    if (!length(vals)) stop("missing value for ", argv[i])
    opts[[key]] <- vals
    i <- j
  }
  opts
}

# --- steps ------------------------------------------------------------------
parse_plate_csv <- function(path) {
  wide <- suppressMessages(read_csv(path, show_col_types = FALSE))
  nm <- names(wide)

  time_col <- nm[str_detect(str_to_lower(nm), "^time")][1]
  temp_col <- nm[str_detect(str_to_lower(nm), "^temp")][1]
  if (is.na(time_col)) stop("no time column found in ", path)

  well_cols <- nm[str_detect(nm, "^[A-H]([1-9]|1[0-2])$")]
  ignored <- setdiff(nm, c(well_cols, time_col, temp_col))
  if (length(ignored)) message("  note: ignoring non-well columns ",
                               paste(ignored, collapse = ", "))
  if (!length(well_cols)) stop("no well columns (A1..H12) found in ", path)

  out <- wide %>%
    select(all_of(c(time_col, if (!is.na(temp_col)) temp_col, well_cols))) %>%
    rename(time_s = all_of(time_col)) %>%
    { if (!is.na(temp_col)) rename(., temp_C = all_of(temp_col)) else mutate(., temp_C = NA_real_) } %>%
    pivot_longer(all_of(well_cols), names_to = "well", values_to = "OD600") %>%
    mutate(
      source_file = basename(path),
      time_s      = as.numeric(time_s),
      OD600       = as.numeric(OD600),
      time_h      = time_s / 3600
    )
  out
}

annotate_plate_map <- function(df) {
  df %>%
    mutate(
      row_letter = str_match(well, "^([A-H])([0-9]{1,2})$")[, 2],
      col_num    = as.integer(str_match(well, "^([A-H])([0-9]{1,2})$")[, 3])
    ) %>%
    left_join(COL_MAP, by = "col_num") %>%
    mutate(
      replicate    = ((col_num - 1L) %% 3L) + 1L,
      construct_id = if_else(block == "left",
                             unname(LEFT_BLOCK[row_letter]),
                             unname(RIGHT_BLOCK[row_letter])),
      sample_type  = case_when(construct_id == "BLANK" ~ "blank",
                               construct_id == "GFP"   ~ "GFP",
                               TRUE                    ~ "construct")
    )
}

blank_correct <- function(df) {
  blanks <- filter(df, sample_type == "blank")

  if (nrow(blanks) == 0) {
    message("  WARNING: no blank wells found -- OD600_corr == OD600")
    df$OD600_blank <- 0
  } else {
    per_trt <- blanks %>%
      group_by(source_file, treatment, time_s) %>%
      summarise(OD600_blank = mean(OD600, na.rm = TRUE), .groups = "drop")
    pooled <- blanks %>%
      group_by(source_file, time_s) %>%
      summarise(.pooled = mean(OD600, na.rm = TRUE), .groups = "drop")

    df <- df %>%
      left_join(per_trt, by = c("source_file", "treatment", "time_s")) %>%
      left_join(pooled,  by = c("source_file", "time_s"))
    # fall back to the pooled blank if a treatment block has no blank wells
    if (any(is.na(df$OD600_blank))) {
      message("  WARNING: no blanks for treatment(s) ",
              paste(sort(unique(df$treatment[is.na(df$OD600_blank)])), collapse = ", "),
              "; using pooled blank")
      df <- mutate(df, OD600_blank = coalesce(OD600_blank, .pooled))
    }
    df <- select(df, -.pooled)
  }

  df %>%
    mutate(
      OD600_corr    = OD600 - OD600_blank,
      ln_OD600_corr = log(pmax(OD600_corr, LOG_FLOOR))
    ) %>%
    arrange(source_file, well, time_s) %>%
    group_by(source_file, well) %>%
    # per-well fold change over its own t0 (curve-shape comparisons)
    mutate(OD600_corr_norm_t0 = OD600_corr / na_if(first(OD600_corr), 0)) %>%
    ungroup()
}

join_ngs <- function(df, deseq_csv) {
  ngs <- suppressMessages(read_csv(deseq_csv, show_col_types = FALSE)) %>%
    select(construct_id  = ID,
           NGS_lfc       = log2FoldChange,
           NGS_lfcSE     = lfcSE,
           NGS_pvalue    = pvalue,
           NGS_padj      = padj,
           NGS_baseMean  = baseMean)

  wanted <- setdiff(unique(df$construct_id), c("GFP", "BLANK"))
  missing <- setdiff(wanted, ngs$construct_id)
  if (length(missing)) message("  WARNING: no NGS row for ",
                               paste(sort(missing), collapse = ", "))

  df %>%
    left_join(ngs, by = "construct_id") %>%
    # DESeq2 toxic call used throughout the project: padj < 0.05 AND log2FC < -1
    mutate(NGS_toxic_label = if_else(is.na(NGS_lfc), NA_real_,
                                     as.numeric(NGS_padj < 0.05 & NGS_lfc < -1)))
}

well_summary <- function(tidy) {
  meta_cols <- c("source_file", "well", "row_letter", "col_num", "block",
                 "construct_id", "sample_type", "treatment", "replicate",
                 "NGS_lfc", "NGS_lfcSE", "NGS_padj", "NGS_baseMean", "NGS_toxic_label")

  tidy %>%
    arrange(source_file, well, time_s) %>%
    group_by(across(all_of(meta_cols))) %>%
    group_modify(function(g, key) {
      t <- g$time_h; od <- g$OD600_corr; ln <- g$ln_OD600_corr
      mu <- NA_real_; t_mu <- NA_real_
      if (length(t) >= MU_WINDOW) {
        idx <- seq_len(length(t) - MU_WINDOW + 1L)
        slopes <- vapply(idx, function(i) {
          w <- i:(i + MU_WINDOW - 1L)
          stats::cov(t[w], ln[w]) / stats::var(t[w])
        }, numeric(1))
        j <- which.max(slopes)
        mu <- slopes[j]
        t_mu <- t[j + MU_WINDOW %/% 2L]
      }
      tibble(
        n_timepoints     = length(t),
        t_max_h          = max(t),
        OD600_corr_t0    = od[1],
        OD600_corr_final = od[length(od)],
        OD600_corr_max   = max(od, na.rm = TRUE),
        auc_OD_h         = if (length(t) > 1)
          sum(diff(t) * (head(od, -1) + tail(od, -1)) / 2) else NA_real_,
        mu_max_per_h     = mu,
        t_at_mu_max_h    = t_mu,
        doubling_time_h  = if (!is.na(mu) && mu > 0) log(2) / mu else NA_real_
      )
    }) %>%
    ungroup()
}

coverage_report <- function(df) {
  expected <- COL_MAP %>%
    mutate(rows = if_else(block == "left", list(names(LEFT_BLOCK)), list(names(RIGHT_BLOCK)))) %>%
    tidyr::unnest(rows) %>%
    transmute(well = paste0(rows, col_num)) %>%
    pull(well)

  seen <- unique(df$well)
  missing <- setdiff(expected, seen)
  message(sprintf("  wells parsed : %d / %d in plate map", length(seen), length(expected)))
  if (length(missing)) {
    missing <- missing[order(substr(missing, 1, 1),
                             as.integer(substr(missing, 2, nchar(missing))))]
    message("  wells MISSING: ", paste(missing, collapse = ", "))
  }

  odd <- df %>%
    group_by(construct_id, treatment) %>%
    summarise(n_wells = n_distinct(well), .groups = "drop") %>%
    filter(n_wells != 3, construct_id != "BLANK")
  if (nrow(odd)) {
    message("  NOTE: groups without exactly 3 replicate wells:")
    print(as.data.frame(odd))
  }
}

# --- main -------------------------------------------------------------------
opts <- parse_args(commandArgs(trailingOnly = TRUE))
dir.create(opts$outdir, showWarnings = FALSE, recursive = TRUE)

df <- map_dfr(opts$od, function(p) {
  message("reading ", p)
  parse_plate_csv(p)
})

df <- annotate_plate_map(df)
coverage_report(df)
df <- blank_correct(df)
df <- join_ngs(df, opts$deseq)

col_order <- c("source_file", "well", "row_letter", "col_num", "block",
               "construct_id", "sample_type", "treatment", "replicate",
               "time_s", "time_h", "temp_C",
               "OD600", "OD600_blank", "OD600_corr", "ln_OD600_corr", "OD600_corr_norm_t0",
               "NGS_lfc", "NGS_lfcSE", "NGS_pvalue", "NGS_padj", "NGS_baseMean",
               "NGS_toxic_label")

tidy <- df %>%
  select(all_of(col_order)) %>%
  arrange(source_file, construct_id, treatment, replicate, time_s)

tidy_path <- file.path(opts$outdir, paste0(opts$prefix, "_tidy.csv"))
summ_path <- file.path(opts$outdir, paste0(opts$prefix, "_well_summary.csv"))
write_csv(tidy, tidy_path)
write_csv(well_summary(tidy), summ_path)

message(sprintf("wrote %s  (%s rows x %d cols)",
                tidy_path, format(nrow(tidy), big.mark = ","), ncol(tidy)))
message("wrote ", summ_path)
