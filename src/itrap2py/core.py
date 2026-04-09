from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse, stats
from scipy.stats import chi2, gumbel_r
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.multitest import multipletests


PMHC_COLUMNS = [
    "pMHC_classification",
    "pMHC_confidence",
    "pMHC_pvalues",
    "pMHC_wclone_pvalues",
    "pMHC_deltas",
    "pMHC_scaled_umis",
]


def _commands(adata: AnnData) -> dict:
    return adata.uns.setdefault("itrap2py_commands", {})


def _get_layer(adata: AnnData, layer: str | None) -> np.ndarray:
    if layer in (None, "X"):
        matrix = adata.X
    else:
        matrix = adata.layers[layer]
    if sparse.issparse(matrix):
        matrix = matrix.toarray()
    else:
        matrix = np.asarray(matrix)
    return matrix.T


def _set_layer(adata: AnnData, layer: str, matrix: np.ndarray) -> None:
    adata.layers[layer] = np.asarray(matrix, dtype=float).T


def _ensure_counts_layer(adata: AnnData) -> None:
    if "counts" not in adata.layers:
        matrix = adata.X.copy()
        adata.layers["counts"] = matrix.copy() if not sparse.issparse(matrix) else matrix.copy()


def _ensure_clone_size(adata: AnnData) -> None:
    if "clone_size" in adata.obs.columns:
        return
    clone_ids = adata.obs["clone_id"] if "clone_id" in adata.obs.columns else pd.Series(index=adata.obs_names, dtype=object)
    counts = clone_ids.value_counts(dropna=True)
    adata.obs["clone_size"] = clone_ids.map(counts).astype("float")
    adata.obs.loc[clone_ids.isna(), "clone_size"] = np.nan


def normalize_vector(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=float)
    if vec.size == 0:
        return vec
    lo = np.nanmin(vec)
    hi = np.nanmax(vec)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi == lo:
        return np.zeros_like(vec, dtype=float)
    return (vec - lo) / (hi - lo)


def calc_entropy(vec: np.ndarray, quantiles: np.ndarray, with_weights: bool = False) -> float:
    vec = np.asarray(vec, dtype=float)
    vec = vec[np.isfinite(vec)]
    if vec.size == 0:
        return 0.0
    no0propo = np.sum(vec != 0) / vec.size
    if no0propo < 0.1:
        return 0.0
    if np.unique(vec).size < 2:
        return 0.0
    quantiles = np.unique(np.asarray(quantiles, dtype=float))
    if quantiles.size < 2:
        return 0.0
    bins = np.digitize(vec, quantiles[1:-1], right=True)
    _, counts = np.unique(bins, return_counts=True)
    prob = counts / counts.sum()
    if with_weights:
        weights = np.linspace(1.0, 2.0, num=prob.size)
        weighted = prob * weights
    else:
        weighted = prob
    return float(-(weighted * np.log2(prob + 1e-9)).sum())


def score_pmhc_noise(
    adata: AnnData,
    how: str = "per_clone",
    probs: Iterable[float] = (0.2, 0.4, 0.6, 0.8, 1.0),
    with_weights: bool = False,
    downsample_rate: float = 0.2,
    layer: str = "counts",
    random_state: int = 0,
) -> AnnData:
    if downsample_rate < 0 or downsample_rate > 1:
        raise ValueError("downsample_rate must be between 0 and 1")
    _ensure_counts_layer(adata)
    _ensure_clone_size(adata)
    mat = _get_layer(adata, layer)
    clone_ids = adata.obs["clone_id"]
    valid_mask = clone_ids.notna().to_numpy()
    nonzero = (mat > 0).sum(axis=1) / adata.n_obs
    adata.uns["non0_pmhc"] = pd.Series(nonzero, index=adata.var_names, name="nonzero_ratio")

    object_sub = adata[valid_mask].copy()
    clone_meta = object_sub.obs.loc[object_sub.obs["clone_size"] > 1, "clone_id"].dropna().unique().tolist()
    rng = np.random.default_rng(random_state)
    if clone_meta:
        sample_n = int(round(len(clone_meta) * downsample_rate))
        sample_n = min(max(sample_n, 0), len(clone_meta))
        sampled = rng.choice(np.asarray(clone_meta, dtype=object), size=sample_n, replace=False).tolist() if sample_n else []
    else:
        sampled = []
    biggest = (
        object_sub.obs.loc[:, ["clone_id", "clone_size"]]
        .drop_duplicates()
        .sort_values("clone_size", ascending=False)
        .head(20)["clone_id"]
        .dropna()
        .tolist()
    )
    selected_clones = pd.Index(sampled + biggest).unique().tolist()
    quantiles = np.quantile(mat, q=np.asarray(tuple(probs), dtype=float), axis=1).T

    entropies = []
    if how == "per_clone":
        for clone_id in selected_clones:
            clone_cells = adata.obs.index[adata.obs["clone_id"] == clone_id]
            if len(clone_cells) == 0:
                continue
            sub = mat[:, adata.obs_names.get_indexer(clone_cells)]
            values = [
                calc_entropy(sub[i, :], quantiles[i, :], with_weights=with_weights)
                for i in range(sub.shape[0])
            ]
            entropies.append(values)
        if entropies:
            entropy_mean = np.nanmean(np.asarray(entropies, dtype=float), axis=0)
        else:
            entropy_mean = np.zeros(adata.n_vars, dtype=float)
    elif how == "pseudobulk":
        entropy_mean = np.zeros(adata.n_vars, dtype=float)
        for clone_id in selected_clones:
            clone_cells = adata.obs.index[adata.obs["clone_id"] == clone_id]
            if len(clone_cells) == 0:
                continue
            sub = mat[:, adata.obs_names.get_indexer(clone_cells)]
            agg = np.mean(sub, axis=1)
            entropy_mean += np.asarray(
                [calc_entropy(np.array([agg[i]]), quantiles[i, :], with_weights=with_weights) for i in range(adata.n_vars)]
            )
        if selected_clones:
            entropy_mean = entropy_mean / len(selected_clones)
    else:
        raise ValueError("how must be 'per_clone' or 'pseudobulk'")

    noise = pd.DataFrame(
        {
            "nonzero_ratio": nonzero,
            "entropy": entropy_mean,
            "noise_score": nonzero + entropy_mean,
        },
        index=adata.var_names.copy(),
    )
    adata.uns["noise_score"] = noise
    return adata


def _scale_rows(mat: np.ndarray, replace_zero: bool = False) -> np.ndarray:
    means = np.nanmean(mat, axis=1, keepdims=True)
    sds = np.nanstd(mat, axis=1, ddof=1, keepdims=True)
    if replace_zero:
        sds[sds == 0] = 1e-4
    return (mat - means) / sds


def scale_data_no_outliers(
    adata: AnnData,
    layer: str = "counts",
    outlier: float = 3.0,
) -> AnnData:
    _ensure_counts_layer(adata)
    input_matrix = _get_layer(adata, layer).astype(float)
    umi_matrix = input_matrix.copy()
    sd_history: list[np.ndarray] = [np.nanstd(umi_matrix, axis=1, ddof=1)]
    mean_history: list[np.ndarray] = [np.nanmean(umi_matrix, axis=1)]
    while True:
        scaled = _scale_rows(umi_matrix, replace_zero=False)
        mask = np.abs(scaled) > outlier
        if not np.any(mask & np.isfinite(scaled)):
            break
        umi_matrix[mask] = np.nan
        sd_history.append(np.nanstd(umi_matrix, axis=1, ddof=1))
        mean_history.append(np.nanmean(umi_matrix, axis=1))

    sd_stack = np.vstack(sd_history).T
    mean_stack = np.vstack(mean_history).T

    def _last_nonzero(row: np.ndarray) -> float:
        valid = row[np.isfinite(row) & (row != 0)]
        if valid.size:
            return float(valid[-1])
        return 0.0

    sds = np.apply_along_axis(_last_nonzero, 1, sd_stack)
    means = np.nanmean(umi_matrix, axis=1, keepdims=True)
    centered_scaled = (input_matrix - means) / sds[:, None]
    _set_layer(adata, "data", centered_scaled)
    _commands(adata)["ScaleDataNoOutliers"] = True
    return adata


def _cap_high_outliers(values: np.ndarray, upper_quantile: float = 0.95) -> np.ndarray:
    out = values.copy()
    threshold = np.nanquantile(out, upper_quantile)
    out[out > threshold] = threshold
    return out


def smooth_pmhc(
    adata: AnnData,
    layer: str = "data",
    cap_upper_quantiles: bool = True,
    cl_size_thresh: int = 3,
    span_val: float = 1.0,
    replace_ones: bool = False,
    replacement_q: float = 0.85,
) -> AnnData:
    if cl_size_thresh < 2:
        raise ValueError("cl_size_thresh must be minimum 2")
    if not _commands(adata).get("ScaleDataNoOutliers"):
        raise ValueError("you have to run scale_data_no_outliers() before running smooth_pmhc")
    _ensure_clone_size(adata)
    bigger_clones = (
        adata.obs.loc[adata.obs["clone_size"] > cl_size_thresh, "clone_id"].dropna().unique().tolist()
    )
    if not bigger_clones:
        raise ValueError("there are no expanded clones in the dataset")
    scaled = _get_layer(adata, layer).astype(float)
    smoothable_mask = adata.obs["clone_id"].isin(bigger_clones).to_numpy()
    smoothable_cells = np.where(smoothable_mask)[0]
    unsmoothable_cells = np.where(~smoothable_mask)[0]
    smoothed = np.zeros((adata.n_vars, smoothable_cells.size), dtype=float)
    clone_assignments = adata.obs.iloc[smoothable_cells]["clone_id"].to_numpy()
    for clone_id in bigger_clones:
        clone_idx = np.where(clone_assignments == clone_id)[0]
        if clone_idx.size == 0:
            continue
        x = np.arange(clone_idx.size, dtype=float)
        for feature_idx in range(adata.n_vars):
            counts = scaled[feature_idx, smoothable_cells[clone_idx]].astype(float)
            if np.all(~np.isfinite(counts)):
                continue
            smoothed[feature_idx, clone_idx] = counts
            ratio_zero = np.sum(counts == 0) / counts.size
            one_outlier = (np.sum(counts < 0) == 1) or (ratio_zero > 0.9)
            if replace_ones and one_outlier:
                smoothed[feature_idx, clone_idx] = 0.0
                continue
            if cap_upper_quantiles:
                counts = _cap_high_outliers(counts, upper_quantile=replacement_q)
            try:
                pred = lowess(
                    counts,
                    x,
                    frac=min(max(span_val, 1e-3), 1.0),
                    it=3,
                    return_sorted=False,
                )
                smoothed[feature_idx, clone_idx] = pred
            except Exception:
                smoothed[feature_idx, clone_idx] = counts
    full = np.zeros_like(scaled)
    full[:, smoothable_cells] = smoothed
    full[:, unsmoothable_cells] = scaled[:, unsmoothable_cells]
    full[np.isnan(full)] = 0.0
    _set_layer(adata, "scale.data", full)
    _commands(adata)["smooth_pmhc"] = True
    return adata


def clone_pseudobulk(
    adata: AnnData,
    layer: str,
    fun: Callable[[np.ndarray], np.ndarray] = np.median,
) -> pd.DataFrame:
    clone_ids = adata.obs["clone_id"]
    cols = []
    names = []
    for clone_id in clone_ids.dropna().unique():
        cell_idx = np.where(clone_ids.to_numpy() == clone_id)[0]
        if cell_idx.size == 0:
            continue
        data = _get_layer(adata, layer)[:, cell_idx]
        cols.append(fun(data, axis=1))
        names.append(clone_id)
    if not cols:
        return pd.DataFrame(index=adata.var_names.copy())
    return pd.DataFrame(np.column_stack(cols), index=adata.var_names.copy(), columns=names)


def calculate_pmhc_concordance(pmhc_counts: np.ndarray, z_score_c: float = 1.0, fraction_c: float = 0.5) -> pd.Series:
    max_vals = np.nanmax(pmhc_counts, axis=0)
    max_counts = (pmhc_counts == max_vals[None, :]).sum(axis=1)
    concordance = max_counts / pmhc_counts.shape[1]
    npos = ((pmhc_counts > z_score_c).sum(axis=1) / pmhc_counts.shape[1])
    reactions = np.where(npos > fraction_c)[0]
    top_index = int(np.nanargmax(concordance))
    if reactions.size > 1:
        order = [top_index] + [int(x) for x in reactions if int(x) != top_index]
        for i in range(1, len(order)):
            keep = [j for j in range(pmhc_counts.shape[0]) if j not in order[:i]]
            remaining = pmhc_counts[keep, :]
            adjusted_max = np.nanmax(remaining, axis=0)
            adjusted_counts = (remaining == adjusted_max[None, :]).sum(axis=1) / remaining.shape[1]
            target = order[i]
            if target in keep:
                concordance[target] = adjusted_counts[keep.index(target)]
    return pd.Series(concordance)


def calculate_confidence(
    entropy: np.ndarray,
    concordances: np.ndarray,
    clone_size: float,
    deltas: np.ndarray,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 1.0,
    delta: float = 1.0,
) -> np.ndarray:
    entropy = np.asarray(entropy, dtype=float)
    concordances = np.asarray(concordances, dtype=float)
    deltas = np.asarray(deltas, dtype=float)
    safe_entropy = np.nan_to_num(entropy, nan=0.0)
    safe_conc = np.nan_to_num(concordances, nan=0.0)
    safe_deltas = np.nan_to_num(deltas, nan=0.0)
    clone_size = max(float(clone_size), 1.0)
    scores = alpha * safe_conc + beta * np.log(clone_size) + delta * safe_deltas - gamma * safe_entropy
    return np.round(scores, 2)


@dataclass
class RosnerResult:
    values: np.ndarray
    outlier_mask: np.ndarray
    p_values: np.ndarray


def rosner_test_2(
    x: np.ndarray,
    k: int = 3,
    alpha: float = 0.05,
    pval_dist: str = "t",
    remove_for_params: int = 3,
) -> RosnerResult:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 3:
        raise ValueError("There must be at least 3 finite observations")
    if k > n - 2:
        k = max(1, n - 2)
    if n <= remove_for_params + 1:
        mean_x = x.mean()
        sd_x = x.std(ddof=1)
    else:
        subs = remove_for_params - 1
        trimmed = np.sort(x)[: max(1, n - subs)]
        mean_x = trimmed.mean()
        sd_x = trimmed.std(ddof=1)
    order = np.argsort(x)[::-1][:k]
    values = x[order]
    R = np.abs(values - mean_x) / (sd_x if sd_x else 1e-4)
    l = np.arange(1, k + 1) - 1
    p = 1 - ((alpha / 2) / (n - l))
    tcrit = stats.t.ppf(p, df=np.maximum(n - l - 2, 1))
    lam = tcrit * (n - l - 1) / np.sqrt((n - l - 2 + tcrit**2) * (n - l))
    outlier = R > lam
    if outlier.any():
        outlier[: np.where(outlier)[0].max() + 1] = True
    if pval_dist == "normal":
        p_values = stats.norm.sf(R / np.where(lam == 0, 1e-4, lam))
    else:
        dfs = np.maximum(len(R) - np.arange(1, k + 1) - 2, 1)
        p_values = stats.t.sf(R, df=dfs)
    return RosnerResult(values=values, outlier_mask=outlier, p_values=np.round(p_values, 3))


def tcr_pmhc_permutation_test(
    pmhc_mat: np.ndarray,
    barcodes_to_test: list[str],
    clone_coords: np.ndarray,
    stab_z: float = 1.0,
    df: int = 4,
    n_permutations: int = 1000,
    p_adj_method: str = "none",
    random_state: int = 0,
) -> pd.Series:
    cl_size = len(clone_coords)
    sub_obs = pmhc_mat[:, clone_coords]
    observed_means = pd.Series(np.nanmean(sub_obs, axis=1), index=barcodes_to_test)
    observed_stabs = pd.Series(np.nanmean(sub_obs > stab_z, axis=1), index=barcodes_to_test)
    rng = np.random.default_rng(random_state)
    sim_means = np.full((pmhc_mat.shape[0], n_permutations), np.nan, dtype=float)
    sim_stabs = np.full((pmhc_mat.shape[0], n_permutations), np.nan, dtype=float)
    for i in range(n_permutations):
        sampled = rng.choice(pmhc_mat.shape[1], size=cl_size, replace=False)
        sub = pmhc_mat[:, sampled]
        sim_means[:, i] = np.nanmean(sub, axis=1)
        sim_stabs[:, i] = np.nanmean(sub > stab_z, axis=1)
    mean_p = np.mean(sim_means >= observed_means.to_numpy()[:, None], axis=1)
    stab_p = np.mean(sim_stabs >= observed_stabs.to_numpy()[:, None], axis=1)
    chi_sq = -2 * (np.log(mean_p + 1e-12) + np.log(stab_p + 1e-12))
    combined = chi2.sf(chi_sq, df=df)
    if p_adj_method != "none":
        combined = multipletests(combined, method=p_adj_method)[1]
    return pd.Series(np.round(combined, 3), index=barcodes_to_test)


def assign_pmhc(
    adata: AnnData,
    layer: str = "scale.data",
    assignment: str = "rosner",
    params: str = "remove_topx",
    remove_for_params: int = 2,
    assign_small_clones: bool = False,
    cl_size_thresh: int = 3,
    entropy_thresh: float = 1.0,
    kmax: int = 10,
    rosner_alpha: float = 0.01,
    rosner_pval_dist: str = "t",
    extreme_alpha: float = 0.001,
    pseudobulk_fun: Callable[[np.ndarray], np.ndarray] = np.median,
    adjust_permutation: bool = False,
    adjust_test_within_clone: bool = False,
    padj_method: str = "fdr_bh",
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 1.0,
    delta: float = 1.0,
    force: bool = False,
) -> AnnData:
    if cl_size_thresh < 2:
        raise ValueError("cl_size_thresh must be minimum 2")
    if not force and not _commands(adata).get("smooth_pmhc"):
        raise ValueError("you have to run smooth_pmhc() before running assign_pmhc")
    if not force and assign_small_clones and "noise_score" not in adata.uns:
        raise ValueError("you have to run score_pmhc_noise() before assign_pmhc with assign_small_clones=True")
    if "pmhc" not in adata.uns:
        adata.obs["pMHC_classification"] = "Negative"
        return adata
    _ensure_clone_size(adata)
    clone_ids = adata.obs["clone_id"].dropna()
    big_clones = clone_ids.value_counts()[lambda s: s >= cl_size_thresh].index.tolist()
    clone_bulk = pd.DataFrame(index=adata.var_names.copy())
    if big_clones:
        clone_bulk = clone_pseudobulk(adata[adata.obs["clone_id"].isin(big_clones)].copy(), layer=layer, fun=pseudobulk_fun)
    if assign_small_clones:
        small = adata.obs.loc[~adata.obs["clone_id"].isin(big_clones), "clone_id"].dropna().unique().tolist()
        if small:
            single = clone_pseudobulk(adata[adata.obs["clone_id"].isin(small)].copy(), layer=layer, fun=pseudobulk_fun)
            clone_bulk = pd.concat([clone_bulk, single], axis=1)
    if assign_small_clones and not clone_bulk.empty:
        high_entropy = adata.uns["noise_score"].index[adata.uns["noise_score"]["entropy"] > entropy_thresh]
        small_cols = [c for c in clone_bulk.columns if c in adata.obs.loc[adata.obs["clone_size"] < cl_size_thresh, "clone_id"].tolist()]
        if small_cols:
            clone_bulk.loc[high_entropy, small_cols] = -10
    data_layer = _get_layer(adata, "data").astype(float)
    clone_outliers: dict[str, dict[str, object]] = {}
    for clone in clone_bulk.columns:
        cl_size = float(adata.obs.loc[adata.obs["clone_id"] == clone, "clone_size"].dropna().iloc[0])
        scores = clone_bulk.loc[:, clone].astype(float).sort_values()
        scores[scores < 0] = 0
        scores_interp = pd.Series(normalize_vector(scores.to_numpy()), index=scores.index)
        clone_coords = np.where(adata.obs["clone_id"].to_numpy() == clone)[0]
        if assignment == "rosner":
            nonzero = scores[scores != 0]
            if len(nonzero) < 25 and len(scores) > 25:
                scores = scores.iloc[(len(scores) - 26) :]
            elif len(scores) > 25:
                scores = nonzero
            result = rosner_test_2(
                scores.to_numpy(),
                k=min(kmax, max(1, len(scores) - 2)),
                alpha=rosner_alpha,
                pval_dist=rosner_pval_dist,
                remove_for_params=remove_for_params,
            )
            if not result.outlier_mask.any():
                clone_outliers[clone] = {"confidence_scores": "Negative", "p_values": "Negative", "within_clone_pvalues": "Negative"}
                continue
            gap_pos = result.values[result.outlier_mask].min()
            outliers = scores[scores >= gap_pos]
            within_clone_pvalues = result.p_values[result.outlier_mask][::-1]
        elif assignment == "extreme_distribution":
            values = scores.to_numpy()
            loc, scale = gumbel_r.fit(values)
            pvals = gumbel_r.sf(values, loc=loc, scale=scale)
            keep = pvals < extreme_alpha
            if not keep.any():
                clone_outliers[clone] = {"confidence_scores": "Negative", "p_values": "Negative", "within_clone_pvalues": "Negative"}
                continue
            outliers = scores.iloc[np.where(keep)[0]]
            within_clone_pvalues = np.round(pvals[keep], 3)
        else:
            raise NotImplementedError("Only rosner and extreme_distribution are currently implemented")
        background = scores_interp[~scores_interp.index.isin(outliers.index)]
        positives = scores_interp[scores_interp.index.isin(outliers.index)].round(3)
        deltas = (positives - background.mean()).round(3)
        row_idx = adata.var_names.get_indexer(outliers.index.tolist())
        pmhc_mat = data_layer[row_idx, :]
        p_values = tcr_pmhc_permutation_test(
            pmhc_mat=pmhc_mat,
            barcodes_to_test=outliers.index.tolist(),
            clone_coords=clone_coords,
        )
        entropy = adata.uns["noise_score"].loc[outliers.index, "entropy"].to_numpy()
        concordance = calculate_pmhc_concordance(data_layer[:, clone_coords])
        concordance.index = adata.var_names.copy()
        concordance = concordance.loc[outliers.index].to_numpy()
        confidence = calculate_confidence(
            entropy=entropy,
            concordances=concordance,
            clone_size=cl_size,
            deltas=deltas.to_numpy(),
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            delta=delta,
        )
        clone_outliers[clone] = {
            "confidence_scores": pd.Series(confidence, index=outliers.index),
            "p_values": p_values.loc[outliers.index],
            "within_clone_pvalues": np.round(np.asarray(within_clone_pvalues, dtype=float), 3),
            "deltas": deltas,
            "scaled_umis": scores.loc[positives.index].round(3),
        }
    pmhc_df = pd.DataFrame({"clone_id": list(clone_outliers.keys())})
    pmhc_map = pd.Series(adata.uns["pmhc"]["pmhc"].to_numpy(), index=adata.uns["pmhc"]["Barcode"].to_numpy())
    rows = []
    for clone, payload in clone_outliers.items():
        conf = payload["confidence_scores"]
        if isinstance(conf, str) and conf == "Negative":
            rows.append(
                {
                    "clone_id": clone.replace("-", "_"),
                    "pMHC_classification": "Negative",
                    "pMHC_confidence": "Negative",
                    "pMHC_pvalues": "Negative",
                    "pMHC_wclone_pvalues": "Negative",
                    "pMHC_deltas": "Negative",
                    "pMHC_scaled_umis": "Negative",
                }
            )
            continue
        conf_series = pd.Series(conf)
        names = [pmhc_map.get(x, x) for x in conf_series.index]
        rows.append(
            {
                "clone_id": clone.replace("-", "_"),
                "pMHC_classification": ":".join(map(str, names)),
                "pMHC_confidence": ":".join(map(str, conf_series.tolist())),
                "pMHC_pvalues": ":".join(map(str, pd.Series(payload["p_values"]).tolist())),
                "pMHC_wclone_pvalues": ":".join(map(str, np.asarray(payload["within_clone_pvalues"]).tolist())),
                "pMHC_deltas": ":".join(map(str, pd.Series(payload["deltas"]).tolist())),
                "pMHC_scaled_umis": ":".join(map(str, pd.Series(payload["scaled_umis"]).tolist())),
            }
        )
    df = pd.DataFrame(rows)
    if adjust_permutation or adjust_test_within_clone:
        df = adjust_pmhc_pvalues(df, adjust_permutation=adjust_permutation, adjust_test_within_clone=adjust_test_within_clone, method=padj_method)
    keep = adata.obs.drop(columns=[c for c in PMHC_COLUMNS if c in adata.obs.columns], errors="ignore")
    merged = keep.merge(df, on="clone_id", how="left")
    merged.index = adata.obs.index
    adata.obs = merged
    return adata


def adjust_pmhc_pvalues(df: pd.DataFrame, adjust_permutation: bool, adjust_test_within_clone: bool, method: str = "fdr_bh") -> pd.DataFrame:
    long_rows = []
    for _, row in df.iterrows():
        parts = {
            col: str(row[col]).split(":")
            for col in ["pMHC_classification", "pMHC_pvalues", "pMHC_wclone_pvalues", "pMHC_confidence", "pMHC_deltas", "pMHC_scaled_umis"]
        }
        n = max(len(v) for v in parts.values())
        for i in range(n):
            rec = {"clone_id": row["clone_id"]}
            for col, vals in parts.items():
                rec[col] = vals[i]
            long_rows.append(rec)
    long_df = pd.DataFrame(long_rows)

    def _adjust_series(series: pd.Series) -> pd.Series:
        numeric = pd.to_numeric(series, errors="coerce")
        out = series.astype(object).copy()
        mask = numeric.notna()
        if mask.any():
            out.loc[mask] = multipletests(numeric.loc[mask], method=method)[1]
        return out

    if adjust_permutation:
        long_df["pMHC_pvalues"] = long_df.groupby("clone_id")["pMHC_pvalues"].transform(_adjust_series)
    if adjust_test_within_clone:
        long_df["pMHC_wclone_pvalues"] = long_df.groupby("clone_id")["pMHC_wclone_pvalues"].transform(_adjust_series)
    grouped = long_df.groupby("clone_id", sort=False).agg({col: lambda s: ":".join(map(str, s.tolist())) for col in long_df.columns if col != "clone_id"}).reset_index()
    return grouped


def filter_pmhc(adata: AnnData, condition: str | None = None) -> AnnData:
    if "pMHC_classification_unf" not in adata.obs.columns:
        for col in PMHC_COLUMNS:
            adata.obs[f"{col}_unf"] = adata.obs.get(col)
    else:
        for col in PMHC_COLUMNS:
            adata.obs[col] = adata.obs[f"{col}_unf"]
    meta = adata.obs.copy()
    cols = PMHC_COLUMNS + ["clone_id", "clone_size"]
    meta_long = meta.loc[meta["pMHC_classification"].notna() & (meta["pMHC_classification"] != "Negative"), cols].copy()
    rows = []
    for _, row in meta_long.iterrows():
        split = {col: str(row[col]).split(":") for col in PMHC_COLUMNS}
        n = max(len(v) for v in split.values())
        for i in range(n):
            rec = {"clone_id": row["clone_id"], "clone_size": row["clone_size"]}
            for col in PMHC_COLUMNS:
                rec[col] = split[col][i]
            rows.append(rec)
    long_df = pd.DataFrame(rows)
    for col in ["pMHC_confidence", "pMHC_pvalues", "pMHC_wclone_pvalues", "pMHC_deltas", "pMHC_scaled_umis"]:
        long_df[col] = pd.to_numeric(long_df[col], errors="coerce")
    if condition:
        expr = condition
        replacements = [
            ("wclone_pvalues", "pMHC_wclone_pvalues"),
            ("pvalues", "pMHC_pvalues"),
            ("confidence", "pMHC_confidence"),
            ("classification", "pMHC_classification"),
            ("deltas", "pMHC_deltas"),
            ("scaled_umis", "pMHC_scaled_umis"),
        ]
        for old, new in replacements:
            expr = expr.replace(old, new)
        long_df = long_df.query(expr)
    collapsed = long_df.groupby("clone_id", sort=False).agg({col: lambda s: ":".join(map(str, s.tolist())) for col in PMHC_COLUMNS}).reset_index()
    base = adata.obs.drop(columns=[c for c in PMHC_COLUMNS if c in adata.obs.columns], errors="ignore")
    merged = base.merge(collapsed, on="clone_id", how="left")
    for col in PMHC_COLUMNS:
        neg_mask = (merged.get("pMHC_classification_unf") == "Negative") & merged[col].isna()
        merged.loc[neg_mask, col] = "Negative"
    merged.index = adata.obs.index
    adata.obs = merged
    return adata


def extract_pairs(
    adata: AnnData,
    include_negative: bool = False,
    custom_columns: list[str] | None = None,
) -> pd.DataFrame:
    custom_columns = custom_columns or []
    md = adata.obs.copy()
    maybe_etm = ["epitope_type_multiple"] if "epitope_type_multiple" in md.columns else []
    default_columns = [
        "pMHC_classification",
        "pMHC_confidence",
        "pMHC_pvalues",
        "pMHC_wclone_pvalues",
        "pMHC_deltas",
        "pMHC_scaled_umis",
        "clone_id",
        "junction_beta",
        "junction_alpha",
        "clone_size",
        "v_call_beta",
        "c_call_beta",
        "j_call_beta",
        "d_call_beta",
        "v_call_alpha",
        "c_call_alpha",
        "j_call_alpha",
        "d_call_alpha",
    ]
    cols = [c for c in default_columns + custom_columns + maybe_etm if c in md.columns]
    split_targets = [c for c in ["pMHC_classification", "pMHC_confidence", "pMHC_pvalues", "pMHC_wclone_pvalues", "pMHC_deltas", "pMHC_scaled_umis", "epitope_type_multiple"] if c in md.columns]
    if not include_negative:
        md = md.loc[(md["pMHC_classification"] != "Negative") & md["pMHC_classification"].notna()].copy()
    if "productive_beta" in md.columns:
        beta_ok = md["productive_beta"].astype(str).str.lower().isin(["true", "1", "t"])
        md = md.loc[beta_ok]
    if "productive_alpha" in md.columns:
        alpha_ok = md["productive_alpha"].astype(str).str.lower().isin(["true", "1", "t"])
        md = md.loc[alpha_ok]
    rows = []
    for _, row in md[cols].iterrows():
        parts = {col: str(row[col]).split(":") if col in split_targets else [row[col]] for col in cols}
        n = max(len(parts.get(col, [""])) for col in split_targets) if split_targets else 1
        for i in range(n):
            rec = {}
            for col in cols:
                vals = parts[col]
                rec[col] = vals[i] if col in split_targets and i < len(vals) else vals[0]
            rows.append(rec)
    pairs = pd.DataFrame(rows).drop_duplicates()
    pairs["HLA"] = pairs["pMHC_classification"].str.replace(r"_.+", "", regex=True)
    pairs["peptide"] = pairs["pMHC_classification"].str.replace(r".+_", "", regex=True)
    pairs["tcr_pmhc"] = pairs["junction_beta"].astype(str) + "_" + pairs["junction_alpha"].astype(str) + "_" + pairs["peptide"].astype(str)
    return pairs
