from __future__ import annotations

import sys
from pathlib import Path

import anndata as ad
import pandas as pd
from scipy import io


def main(raw_dir: str, output_path: str) -> None:
    raw = Path(raw_dir)
    counts = io.mmread(raw / "viral_screen_counts.mtx").tocsr()
    obs = pd.read_csv(raw / "viral_screen_obs.tsv", sep="\t").set_index("cell_id")
    var = pd.read_csv(raw / "viral_screen_var.tsv", sep="\t").set_index("feature_id")
    pmhc = pd.read_csv(raw / "viral_screen_pmhc.tsv", sep="\t")

    for col in obs.columns:
        if obs[col].dtype == object:
            obs[col] = obs[col].fillna("").astype(str)
    for col in pmhc.columns:
        if pmhc[col].dtype == object:
            pmhc[col] = pmhc[col].fillna("").astype(str)

    adata = ad.AnnData(X=counts.T.tocsr(), obs=obs, var=var)
    adata.layers["counts"] = adata.X.copy()
    adata.uns["pmhc"] = pmhc
    adata.write_h5ad(output_path)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: build_h5ad_fixture.py <raw_dir> <output_path>")
    main(sys.argv[1], sys.argv[2])
