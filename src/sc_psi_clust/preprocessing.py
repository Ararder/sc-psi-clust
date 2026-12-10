"""Unsupervised preprocessing, event selection, host-gene confounder annotation, and read thinning."""

from __future__ import annotations

from typing import Optional

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._data import DEFAULT_K_LAYER, DEFAULT_N_LAYER, get_kn_layers, make_splicing_anndata
from ._kernels import event_summary_stats_numba, extract_observed_aligned


def compute_event_qc(
    adata: ad.AnnData,
    k_layer: str = DEFAULT_K_LAYER,
    n_layer: str = DEFAULT_N_LAYER,
    min_n_phi: float = 2.0,
    inplace: bool = True,
) -> Optional[ad.AnnData]:
    """Compute strictly unsupervised per-event splicing QC & overdispersion metrics in ``adata.var``.

    Adds columns: ``n_cells_obs``, ``n_cells_ge2``, ``n_cells_ge5``, ``total_n``,
    ``cohort_psi``, ``excess_chi2_df`` (unsupervised binomial overdispersion score),
    and ``emp_phi_cell`` (empirical cell-level dispersion ratio).
    """
    out = adata if inplace else adata.copy()
    K, N = get_kn_layers(out, k_layer=k_layer, n_layer=n_layer)
    _, r_indices, k_vals, n_vals, _, n_events = extract_observed_aligned(K, N, min_n=1e-6, n_cap=None)
    n_obs, n_ge2, n_ge5, tot_n, psi_bar, chi2_df, emp_phi = event_summary_stats_numba(
        n_events, r_indices, k_vals, n_vals, min_n_phi=min_n_phi
    )
    out.var["n_cells_obs"] = n_obs
    out.var["n_cells_ge2"] = n_ge2
    out.var["n_cells_ge5"] = n_ge5
    out.var["total_n"] = tot_n.astype(np.float32)
    out.var["cohort_psi"] = psi_bar.astype(np.float32)
    out.var["excess_chi2_df"] = chi2_df.astype(np.float32)
    out.var["emp_phi_cell"] = emp_phi.astype(np.float32)
    return None if inplace else out


def select_events(
    adata: ad.AnnData,
    min_cells: int = 50,
    min_psi: float = 0.02,
    max_psi: float = 0.98,
    top_n_overdispersed: Optional[int] = None,
    k_layer: str = DEFAULT_K_LAYER,
    n_layer: str = DEFAULT_N_LAYER,
    copy: bool = True,
) -> ad.AnnData:
    """Strictly unsupervised feature selection (ZERO cell-type labels used).

    Filters events by minimum observed cells and cohort PSI bounds, optionally
    retaining the top ``top_n_overdispersed`` events ranked by unsupervised
    binomial excess dispersion ``excess_chi2_df``.
    """
    work = adata.copy() if copy else adata
    if "excess_chi2_df" not in work.var.columns or "n_cells_obs" not in work.var.columns:
        compute_event_qc(work, k_layer=k_layer, n_layer=n_layer, inplace=True)

    keep = (
        (work.var["n_cells_obs"].to_numpy() >= min_cells)
        & (work.var["cohort_psi"].to_numpy() >= min_psi)
        & (work.var["cohort_psi"].to_numpy() <= max_psi)
    )
    idx = np.where(keep)[0]
    if top_n_overdispersed is not None and len(idx) > top_n_overdispersed:
        scores = work.var["excess_chi2_df"].to_numpy()[idx]
        scores = np.where(np.isfinite(scores), scores, -1.0)
        top_order = np.argsort(-scores)[:top_n_overdispersed]
        idx = np.sort(idx[top_order])

    return work[:, idx].copy()


def annotate_host_gene_confounders(
    adata: ad.AnnData,
    host_expr: sp.spmatrix,
    host_gene_names: np.ndarray | list,
    group_key: str,
    gene_col: str = "gene_name",
    library_size: Optional[np.ndarray] = None,
    inplace: bool = True,
) -> Optional[ad.AnnData]:
    """Annotate every splicing event with host-gene detection, max |log2FC|, and ANOVA R^2 across groups.

    Useful for building strictly expression-invariant (non-DE) host-gene control tiers
    (e.g., ``host_det_min >= 0.30`` and ``host_expr_r2 < 0.02`` and ``host_expr_max_abs_lfc < 0.35``).
    """
    out = adata if inplace else adata.copy()
    X = host_expr.tocsr().astype(np.float32)
    if X.shape[0] != out.n_obs:
        raise ValueError(f"host_expr rows ({X.shape[0]}) != adata.n_obs ({out.n_obs})")

    if library_size is None:
        lib = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
    else:
        lib = np.asarray(library_size, dtype=np.float64)
    scale = 1e4 / np.maximum(lib, 1.0)
    X_cp10k = sp.diags(scale.astype(np.float32), format="csr") @ X
    X_log = X_cp10k.copy()
    X_log.data = np.log1p(X_log.data)

    groups = pd.Categorical(out.obs[group_key])
    codes = groups.codes
    valid_cells = codes >= 0
    n_groups = len(groups.categories)
    Xc = X_cp10k[valid_cells]
    Xl = X_log[valid_cells]
    X_bin = (X[valid_cells] > 0).astype(np.float32)
    codes_v = codes[valid_cells]

    n_genes = X.shape[1]
    det_mat = np.zeros((n_groups, n_genes), dtype=np.float64)
    mean_cp10k = np.zeros((n_groups, n_genes), dtype=np.float64)
    mean_log = np.zeros((n_groups, n_genes), dtype=np.float64)
    g_counts = np.zeros(n_groups, dtype=np.float64)

    for g in range(n_groups):
        m = codes_v == g
        cnt = int(np.sum(m))
        g_counts[g] = cnt
        if cnt == 0:
            continue
        det_mat[g] = np.asarray(X_bin[m].mean(axis=0)).ravel()
        mean_cp10k[g] = np.asarray(Xc[m].mean(axis=0)).ravel()
        mean_log[g] = np.asarray(Xl[m].mean(axis=0)).ravel()

    # Vectorized one-way ANOVA R^2 of log1p(CP10K)
    n_tot = float(np.sum(g_counts))
    grand_mean = np.asarray(Xl.mean(axis=0)).ravel()
    ss_tot = np.asarray(Xl.multiply(Xl).sum(axis=0)).ravel() - n_tot * (grand_mean ** 2)
    ss_bet = np.sum(g_counts[:, None] * ((mean_log - grand_mean[None, :]) ** 2), axis=0)
    r2_gene = np.where(ss_tot > 1e-10, np.clip(ss_bet / np.maximum(ss_tot, 1e-10), 0.0, 1.0), 0.0)
    det_min_gene = np.min(det_mat, axis=0)
    log2_cp = np.log2(mean_cp10k + 1.0)
    max_lfc_gene = np.max(log2_cp, axis=0) - np.min(log2_cp, axis=0)

    g_to_idx = {str(g): i for i, g in enumerate(host_gene_names)}
    ev_genes = out.var[gene_col].astype(str).to_numpy()
    idx_arr = np.array([g_to_idx.get(g, -1) for g in ev_genes], dtype=np.int32)
    found = idx_arr >= 0

    out.var["host_gene_idx"] = idx_arr
    out.var["host_det_min"] = np.where(found, det_min_gene[np.maximum(idx_arr, 0)], np.nan).astype(np.float32)
    out.var["host_expr_r2"] = np.where(found, r2_gene[np.maximum(idx_arr, 0)], np.nan).astype(np.float32)
    out.var["host_expr_max_abs_lfc"] = np.where(found, max_lfc_gene[np.maximum(idx_arr, 0)], np.nan).astype(np.float32)
    return None if inplace else out


def binomial_thin_counts(
    adata: ad.AnnData,
    keep_prob: np.ndarray | float,
    k_layer: str = DEFAULT_K_LAYER,
    n_layer: str = DEFAULT_N_LAYER,
    seed: int = 42,
) -> ad.AnnData:
    """Binomially thin ``(K, N-K)`` junction counts per cell to simulate lower depth or lower IRF.

    Preserves exact ``0 <= K_thin <= N_thin`` and leaves cells with ``keep_prob >= 1`` untouched.
    """
    K, N = get_kn_layers(adata, k_layer=k_layer, n_layer=n_layer)
    r_indptr, r_indices, k_vals, n_vals, n_cells, n_events = extract_observed_aligned(K, N, min_n=1e-6)

    if np.ndim(keep_prob) == 0:
        p_cell = np.full(n_cells, float(keep_prob), dtype=np.float64)
    else:
        p_cell = np.asarray(keep_prob, dtype=np.float64)
        if len(p_cell) != n_cells:
            raise ValueError("keep_prob length must equal adata.n_obs")
    p_cell = np.clip(p_cell, 0.0, 1.0)

    row_lens = np.diff(r_indptr)
    p_entry = np.repeat(p_cell, row_lens)

    rng = np.random.default_rng(seed)
    k_int = np.rint(k_vals).astype(np.int64)
    nk_int = np.maximum(np.rint(n_vals - k_vals).astype(np.int64), 0)

    k_thin = rng.binomial(k_int, p_entry).astype(np.float32)
    nk_thin = rng.binomial(nk_int, p_entry).astype(np.float32)
    n_thin = k_thin + nk_thin

    # Keep only entries with n_thin > 0
    K_new = sp.csr_matrix((k_thin, r_indices.copy(), r_indptr.copy()), shape=(n_cells, n_events), dtype=np.float32)
    N_new = sp.csr_matrix((n_thin, r_indices.copy(), r_indptr.copy()), shape=(n_cells, n_events), dtype=np.float32)
    K_new.eliminate_zeros()
    N_new.eliminate_zeros()

    return make_splicing_anndata(
        K=K_new,
        N=N_new,
        obs=adata.obs.copy(),
        var=adata.var.copy(),
        k_layer=k_layer,
        n_layer=n_layer,
        validate=True,
        uns={"thinned": True, "seed": seed},
    )
