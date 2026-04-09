#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(Seurat)
  library(Matrix)
  library(readr)
  library(tibble)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) {
  stop("Usage: export_viral_screen_fixture.R <output_dir>", call. = FALSE)
}

out_dir <- args[[1]]
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

load("/net/node07/home/projects/pmhc_denoise/ITRAP2/data/viral_screen.RData")

counts <- GetAssayData(viral_screen, assay = "pMHC", layer = "counts")
obs <- viral_screen@meta.data[colnames(counts), , drop = FALSE] %>% rownames_to_column("cell_id")
keep_cols <- intersect(
  c(
    "cell_id",
    "clone_id",
    "BC",
    "cdr3_beta",
    "cdr3_alpha",
    "junction_beta",
    "junction_alpha",
    "productive_beta",
    "productive_alpha",
    "v_call_beta",
    "c_call_beta",
    "j_call_beta",
    "d_call_beta",
    "v_call_alpha",
    "c_call_alpha",
    "j_call_alpha",
    "d_call_alpha"
  ),
  colnames(obs)
)
obs <- obs[, keep_cols, drop = FALSE]
var <- tibble(feature_id = rownames(counts))
pmhc <- viral_screen@misc$pmhc

Matrix::writeMM(counts, file.path(out_dir, "viral_screen_counts.mtx"))
readr::write_tsv(obs, file.path(out_dir, "viral_screen_obs.tsv"))
readr::write_tsv(var, file.path(out_dir, "viral_screen_var.tsv"))
readr::write_tsv(pmhc, file.path(out_dir, "viral_screen_pmhc.tsv"))
