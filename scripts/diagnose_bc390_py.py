from __future__ import annotations

import sys
from pathlib import Path

import anndata as ad
import pandas as pd

from itrap2py import assign_pmhc, scale_data_no_outliers, score_pmhc_noise, smooth_pmhc
from itrap2py.core import clone_pseudobulk, rosner_test_2


def main(output_dir: str) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad("/net/node07/home/projects/ITRAP2py/tests/data/viral_screen.h5ad")
    score_pmhc_noise(adata, how="per_clone", downsample_rate=0.1)
    scale_data_no_outliers(adata)
    obj = adata[adata.obs["BC"] == "BC390"].copy()
    smooth_pmhc(obj, cap_upper_quantiles=True, replacement_q=0.85, replace_ones=True)

    clone_bulk = clone_pseudobulk(obj, layer="scale.data", fun=lambda x, axis=1: pd.DataFrame(x).median(axis=axis).to_numpy())
    pmhc_map = pd.Series(obj.uns["pmhc"]["pmhc"].to_numpy(), index=obj.uns["pmhc"]["Barcode"].to_numpy())

    rows: list[dict[str, object]] = []
    for clone_id in clone_bulk.columns:
        scores = clone_bulk.loc[:, clone_id].astype(float).sort_values()
        scores[scores < 0] = 0
        scores_for_rosner = scores.copy()
        nonzero = scores[scores != 0]
        if len(nonzero) < 25 and len(scores) > 25:
            scores_for_rosner = scores.iloc[(len(scores) - 26) :]
        elif len(scores) > 25:
            scores_for_rosner = nonzero

        result = rosner_test_2(
            scores_for_rosner.to_numpy(),
            k=min(10, max(1, len(scores_for_rosner) - 2)),
            alpha=0.001,
            pval_dist="normal",
            remove_for_params=2,
        )

        if not result.outlier_mask.any():
            rows.append(
                {
                    "clone_id": clone_id,
                    "barcode": "",
                    "pmhc": "",
                    "score": "",
                    "within_clone_pvalue": "",
                    "outlier": False,
                }
            )
            continue

        gap_pos = result.values[result.outlier_mask].min()
        outliers = scores_for_rosner[scores_for_rosner >= gap_pos]
        out_p = result.p_values[result.outlier_mask][::-1]
        for barcode, score, pval in zip(outliers.index.tolist(), outliers.to_numpy().tolist(), out_p.tolist()):
            rows.append(
                {
                    "clone_id": clone_id,
                    "barcode": barcode,
                    "pmhc": pmhc_map.get(barcode, barcode),
                    "score": score,
                    "within_clone_pvalue": pval,
                    "outlier": True,
                }
            )

    pd.DataFrame(rows).to_csv(out / "bc390_py_rosner_diagnostics.tsv", sep="\t", index=False)

    assign_pmhc(
        obj,
        assignment="rosner",
        rosner_alpha=0.001,
        rosner_pval_dist="normal",
        remove_for_params=2,
        assign_small_clones=True,
        adjust_permutation=False,
        adjust_test_within_clone=True,
        padj_method="fdr_bh",
    )
    keep_cols = [
        "clone_id",
        "pMHC_classification",
        "pMHC_confidence",
        "pMHC_pvalues",
        "pMHC_wclone_pvalues",
        "pMHC_deltas",
        "pMHC_scaled_umis",
    ]
    assigned = obj.obs.reset_index(names="cell_id")[["cell_id"] + [c for c in keep_cols if c in obj.obs.columns]]
    assigned.to_csv(out / "bc390_py_assigned_meta.tsv", sep="\t", index=False)

    smooth = pd.DataFrame(obj.layers["scale.data"].T, index=obj.var_names, columns=obj.obs_names).reset_index(names="barcode")
    smooth.to_csv(out / "bc390_py_smoothed_matrix.tsv", sep="\t", index=False)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: diagnose_bc390_py.py <output_dir>")
    main(sys.argv[1])
