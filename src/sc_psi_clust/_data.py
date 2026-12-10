"""Core AnnData-backed data structure and invariant validators for sc-psi-clust.

All splicing datasets are stored as standard :class:`anndata.AnnData` objects with:

- ``adata.layers[k_layer]`` (default ``"K"``): sparse CSR matrix of inclusion / junction
  counts :math:`k_{c,e} \\ge 0` (shape ``n_cells x n_events``).
- ``adata.layers[n_layer]`` (default ``"N"``): sparse CSR matrix of total cluster / LSV
  coverage :math:`n_{c,e} \\ge k_{c,e}` (shape ``n_cells x n_events``).
- ``adata.X``: optional raw or observed PSI representation (never assumed to be imputed;
  core factorization and audit functions always read ``K`` and ``N`` directly).
- ``adata.obs``: cell metadata (e.g., ``donor_id``, ``plate_id``, ``n_reads``,
  ``internal_read_frac``, cell-type labels).
- ``adata.var``: splicing event / junction metadata (coordinates, ``event_id``,
  ``cluster_id``, ``gene_id``, ``gene_name``, unsupervised statistics).
- ``adata.uns["sc_psi_clust"]``: provenance, parameters, and audit summaries.
"""

from __future__ import annotations

from typing import Optional, Tuple

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp


DEFAULT_K_LAYER = "K"
DEFAULT_N_LAYER = "N"


def ensure_csr_float32(mat: sp.spmatrix | np.ndarray, copy: bool = False) -> sp.csr_matrix:
    """Convert any sparse/dense 2D array to canonical sorted CSR float32."""
    if sp.issparse(mat):
        out = mat.tocsr(copy=copy).astype(np.float32, copy=copy)
    else:
        out = sp.csr_matrix(np.asarray(mat, dtype=np.float32))
    if not out.has_sorted_indices:
        out.sort_indices()
    return out


def get_kn_layers(
    adata: ad.AnnData,
    k_layer: str = DEFAULT_K_LAYER,
    n_layer: str = DEFAULT_N_LAYER,
) -> Tuple[sp.csr_matrix, sp.csr_matrix]:
    """Extract and validate ``(K, N)`` sparse CSR float32 count layers from an AnnData."""
    if k_layer not in adata.layers:
        raise KeyError(
            f"Layer '{k_layer}' not found in adata.layers (available: {list(adata.layers.keys())}). "
            "Construct an AnnData via sc_psi_clust.io.from_kn(...) or from_starsolo(...)."
        )
    if n_layer not in adata.layers:
        raise KeyError(
            f"Layer '{n_layer}' not found in adata.layers (available: {list(adata.layers.keys())})."
        )
    K = ensure_csr_float32(adata.layers[k_layer])
    N = ensure_csr_float32(adata.layers[n_layer])
    if K.shape != N.shape or K.shape != adata.shape:
        raise ValueError(
            f"Shape mismatch: adata={adata.shape}, {k_layer}={K.shape}, {n_layer}={N.shape}"
        )
    return K, N


def validate_kn(
    K: sp.spmatrix,
    N: sp.spmatrix,
    tol: float = 1e-4,
    strict: bool = True,
) -> dict:
    """Validate splicing count invariants: finite, non-negative, and ``0 <= K <= N``.

    Returns a diagnostics dictionary; raises :class:`ValueError` when ``strict=True``
    and any invariant fails.
    """
    K_csr = ensure_csr_float32(K)
    N_csr = ensure_csr_float32(N)

    if K_csr.shape != N_csr.shape:
        raise ValueError(f"K shape {K_csr.shape} != N shape {N_csr.shape}")

    k_nonfinite = int(np.sum(~np.isfinite(K_csr.data)))
    n_nonfinite = int(np.sum(~np.isfinite(N_csr.data)))
    k_neg = int(np.sum(K_csr.data < -tol))
    n_neg = int(np.sum(N_csr.data < -tol))

    diff = (K_csr - N_csr).tocsr()
    n_k_gt_n = int(np.sum(diff.data > tol))
    max_excess = float(np.max(diff.data)) if diff.nnz > 0 else 0.0

    diag = {
        "shape": K_csr.shape,
        "nnz_K": int(K_csr.nnz),
        "nnz_N": int(N_csr.nnz),
        "k_nonfinite": k_nonfinite,
        "n_nonfinite": n_nonfinite,
        "k_negative": k_neg,
        "n_negative": n_neg,
        "n_k_gt_n": n_k_gt_n,
        "max_k_minus_n": max_excess,
        "valid": (k_nonfinite == 0 and n_nonfinite == 0 and k_neg == 0 and n_neg == 0 and n_k_gt_n == 0),
    }
    if strict and not diag["valid"]:
        raise ValueError(f"Invalid (K, N) splicing count pair: {diag}")
    return diag


def make_splicing_anndata(
    K: sp.spmatrix | np.ndarray,
    N: sp.spmatrix | np.ndarray,
    obs: Optional[pd.DataFrame] = None,
    var: Optional[pd.DataFrame] = None,
    k_layer: str = DEFAULT_K_LAYER,
    n_layer: str = DEFAULT_N_LAYER,
    validate: bool = True,
    uns: Optional[dict] = None,
) -> ad.AnnData:
    """Create a validated AnnData storing splicing inclusion counts ``K`` and totals ``N``.

    ``adata.X`` is set to ``N`` (sparse coverage) rather than an imputed PSI matrix to
    prevent accidental downstream expression leakage via zero-filled PSI.
    """
    K_csr = ensure_csr_float32(K)
    N_csr = ensure_csr_float32(N)
    if validate:
        validate_kn(K_csr, N_csr, strict=True)

    n_cells, n_events = K_csr.shape
    if obs is None:
        obs_df = pd.DataFrame(index=pd.Index([f"cell_{i}" for i in range(n_cells)], name="cell"))
    else:
        obs_df = obs.copy()
        if len(obs_df) != n_cells:
            raise ValueError(f"obs has {len(obs_df)} rows, expected {n_cells}")

    if var is None:
        var_df = pd.DataFrame(index=pd.Index([f"evt_{j:06d}" for j in range(n_events)], name="event_id"))
    else:
        var_df = var.copy()
        if len(var_df) != n_events:
            raise ValueError(f"var has {len(var_df)} rows, expected {n_events}")

    adata = ad.AnnData(
        X=N_csr.copy(),
        obs=obs_df,
        var=var_df,
        layers={k_layer: K_csr, n_layer: N_csr},
        uns={"sc_psi_clust": dict(uns or {}, k_layer=k_layer, n_layer=n_layer)},
    )
    return adata
