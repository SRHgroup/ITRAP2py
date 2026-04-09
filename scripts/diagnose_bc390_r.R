#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(Seurat)
  library(tidyverse)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) {
  stop("Usage: diagnose_bc390_r.R <output_dir>", call. = FALSE)
}

out_dir <- args[[1]]
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

setwd("/net/node07/home/projects/pmhc_denoise/ITRAP2")
r_files <- list.files("R", pattern = "\\.R$", full.names = TRUE)
for (f in sort(r_files)) {
  sys.source(f, envir = globalenv())
}

load("data/viral_screen.RData")

viral_screen <- score_pmhc_noise(viral_screen, how = "per_clone", downsample_rate = 0.1, verbose = FALSE)
viral_screen <- ScaleDataNoOutliers(viral_screen, verbose = FALSE)
obj_sub <- subset(viral_screen, BC == "BC390")
obj_sub <- smooth_pmhc(
  object = obj_sub,
  assay = "pMHC",
  cap_upper_quantiles = TRUE,
  replacement_q = 0.85,
  replace_ones = TRUE,
  verbose = FALSE
)

clone_bulk <- ClonePseudobulk(
  object = obj_sub,
  assay = "pMHC",
  clone_col = "clone_id",
  slot = "scale.data",
  FUN = median
)

pmhc_bc <- setNames(obj_sub@misc$pmhc$pmhc, obj_sub@misc$pmhc$Barcode)

diag_rows <- list()
for (clone_id in colnames(clone_bulk)) {
  scores <- sort(clone_bulk[, clone_id], decreasing = FALSE)
  scores[scores < 0] <- 0

  scores_for_rosner <- scores
  if (length(scores[scores != 0]) < 25 & length(scores) > 25) {
    scores_for_rosner <- scores[order(scores)[(length(scores) - 26):length(scores)]]
  } else if (length(scores) > 25) {
    scores_for_rosner <- scores[scores != 0]
  }

  rosner <- tryCatch(
    rosnerTest2(
      scores_for_rosner,
      k = 10,
      alpha = 0.001,
      pval_dist = "normal",
      params = "remove_topx",
      remove_for_params = 2
    ),
    error = function(e) NULL
  )

  if (is.null(rosner) || all(!rosner$all.stats$Outlier)) {
    diag_rows[[length(diag_rows) + 1]] <- tibble(
      clone_id = clone_id,
      barcode = NA_character_,
      pmhc = NA_character_,
      score = NA_real_,
      within_clone_pvalue = NA_real_,
      outlier = FALSE
    )
    next
  }

  out_stats <- rosner$all.stats %>% filter(Outlier)
  gap_pos <- min(out_stats$Value)
  outliers <- scores_for_rosner[scores_for_rosner >= gap_pos]
  out_p <- out_stats$P.Values %>% rev()

  diag_rows[[length(diag_rows) + 1]] <- tibble(
    clone_id = clone_id,
    barcode = names(outliers),
    pmhc = recode(names(outliers), !!!pmhc_bc),
    score = as.numeric(outliers),
    within_clone_pvalue = round(out_p, 3),
    outlier = TRUE
  )
}

diag_df <- bind_rows(diag_rows)
write_tsv(diag_df, file.path(out_dir, "bc390_r_rosner_diagnostics.tsv"))

assign_obj <- assign_pmhc(
  object = obj_sub,
  assay = "pMHC",
  slot = "scale.data",
  assignment = "rosner",
  rosner_alpha = 0.001,
  verbose = FALSE,
  rosner_pval_dist = "normal",
  remove_for_params = 2,
  params = "remove_topx",
  pseudobulk_fun = median,
  adjust_permutation = FALSE,
  adjust_test_within_clone = TRUE,
  padj_method = "BH",
  assign_small_clones = TRUE
)

assign_meta <- assign_obj@meta.data %>%
  rownames_to_column("cell_id") %>%
  select(cell_id, clone_id, any_of(c("pMHC_classification", "pMHC_confidence", "pMHC_pvalues", "pMHC_wclone_pvalues", "pMHC_deltas", "pMHC_scaled_umis")))
write_tsv(assign_meta, file.path(out_dir, "bc390_r_assigned_meta.tsv"))

smooth_mat <- as.data.frame(as.matrix(GetAssayData(obj_sub, assay = "pMHC", layer = "scale.data")))
smooth_mat <- rownames_to_column(smooth_mat, "barcode")
write_tsv(smooth_mat, file.path(out_dir, "bc390_r_smoothed_matrix.tsv"))
