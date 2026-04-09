from __future__ import annotations

from pathlib import Path

import anndata as ad
import pandas as pd
import pytest

from itrap2py import (
    assign_pmhc,
    extract_pairs,
    filter_pmhc,
    scale_data_no_outliers,
    score_pmhc_noise,
    smooth_pmhc,
)

from conftest import TESTDATA


@pytest.mark.smoke
def test_viral_screen_pairs_regression() -> None:
    fixture = TESTDATA / "viral_screen.h5ad"
    expected_path = TESTDATA / "smoke_test_expected_pairs.tsv"
    if not fixture.exists():
        pytest.skip("viral_screen.h5ad fixture has not been exported yet")

    adata = ad.read_h5ad(fixture)
    score_pmhc_noise(adata, how="per_clone", downsample_rate=0.1)
    scale_data_no_outliers(adata)
    bc390 = adata[adata.obs["BC"] == "BC390"].copy()
    smooth_pmhc(
        bc390,
        cap_upper_quantiles=True,
        replacement_q=0.85,
        replace_ones=True,
    )
    assign_pmhc(
        bc390,
        assignment="rosner",
        rosner_alpha=0.001,
        rosner_pval_dist="normal",
        remove_for_params=2,
        assign_small_clones=True,
        adjust_permutation=False,
        adjust_test_within_clone=True,
        padj_method="fdr_bh",
    )
    filter_pmhc(bc390, condition="pvalues < 0.1")
    pairs = extract_pairs(bc390, custom_columns=["BC", "cdr3_beta", "cdr3_alpha"])

    expected = pd.read_csv(expected_path, sep="\t")
    pairs = pairs.astype(str).sort_values(sorted(pairs.columns)).reset_index(drop=True)
    expected = expected.astype(str).sort_values(sorted(expected.columns)).reset_index(drop=True)

    assert list(pairs.columns) == list(expected.columns)
    pd.testing.assert_frame_equal(pairs, expected)
