# ITRAP2py

Core Python port of the `ITRAP2` pMHC-TCR pairing workflow using `AnnData`.

Current scope:

- `score_pmhc_noise`
- `scale_data_no_outliers`
- `smooth_pmhc`
- `assign_pmhc`
- `filter_pmhc`
- `extract_pairs`

## AnnData layout

For the core pMHC workflow, `AnnData` is used as the pMHC assay container:

- `adata.X`: raw pMHC counts
- `adata.layers["counts"]`: raw pMHC counts
- `adata.layers["data"]`: scaled values from `scale_data_no_outliers`
- `adata.layers["scale.data"]`: smoothed values from `smooth_pmhc`
- `adata.obs`: cell metadata, equivalent to `Seurat@meta.data`
- `adata.uns["pmhc"]`: pMHC barcode annotation table, equivalent to `object@misc$pmhc`
- `adata.uns["noise_score"]`: per-pMHC noise table
- `adata.uns["itrap2py_commands"]`: markers of completed workflow steps

If RNA or other modalities are needed later, this can be lifted into a multi-object container. For the current core port, the pMHC assay is the primary matrix.
