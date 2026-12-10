"""Scalable neighborhood graphs, Leiden clustering, UMAP/t-SNE, LODO CV, and donor-level dPSI."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import anndata as ad
import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import (
    adjusted_rand_score,
    balanced_accuracy_score,
    f1_score,
    normalized_mutual_info_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from ._data import DEFAULT_K_LAYER, DEFAULT_N_LAYER, get_kn_layers
from .factorization import row_l2_normalize

try:
    import umap as umap_lib
except ImportError:  # pragma: no cover
    umap_lib = None

try:
    import pynndescent
except ImportError:  # pragma: no cover
    pynndescent = None


def compute_knn_from_embedding(
    X: np.ndarray,
    n_neighbors: int = 15,
    metric: str = "cosine",
    exact_threshold: int = 15_000,
    tile_size: int = 2048,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact row-tiled BLAS kNN (``N <= exact_threshold``) or PyNNDescent ANN (``N > exact_threshold``).

    Never materializes an ``N x N`` dense matrix; returns ``(knn_idx, knn_dist)`` excluding self.
    """
    X32 = np.ascontiguousarray(X, dtype=np.float32)
    n_cells = X32.shape[0]
    k_eff = min(int(n_neighbors), max(n_cells - 1, 1))

    if n_cells > exact_threshold and pynndescent is not None:
        index = pynndescent.NNDescent(X32, metric=metric, n_neighbors=k_eff + 1, random_state=seed)
        idx_raw, dist_raw = index.neighbor_graph
        knn_idx = np.empty((n_cells, k_eff), dtype=np.int32)
        knn_dist = np.empty((n_cells, k_eff), dtype=np.float32)
        for i in range(n_cells):
            row_i = idx_raw[i]
            row_d = dist_raw[i]
            keep = row_i != i
            ri = row_i[keep][:k_eff]
            rd = row_d[keep][:k_eff]
            knn_idx[i, : len(ri)] = ri
            knn_dist[i, : len(rd)] = rd
        return knn_idx, knn_dist

    knn_idx = np.empty((n_cells, k_eff), dtype=np.int32)
    knn_dist = np.empty((n_cells, k_eff), dtype=np.float32)

    if metric == "cosine":
        Xn = row_l2_normalize(X32)
        for r0 in range(0, n_cells, tile_size):
            r1 = min(r0 + tile_size, n_cells)
            bs = r1 - r0
            sim = Xn[r0:r1] @ Xn.T
            lr = np.arange(bs)
            sim[lr, r0 + lr] = -np.inf
            part = np.argpartition(sim, -k_eff, axis=1)[:, -k_eff:]
            pvals = sim[lr[:, None], part]
            order = np.argsort(-pvals, axis=1)
            knn_idx[r0:r1] = part[lr[:, None], order].astype(np.int32)
            knn_dist[r0:r1] = np.clip(1.0 - pvals[lr[:, None], order], 0.0, 2.0).astype(np.float32)
    elif metric == "euclidean":
        sq = np.sum(X32 * X32, axis=1, dtype=np.float32)
        for r0 in range(0, n_cells, tile_size):
            r1 = min(r0 + tile_size, n_cells)
            bs = r1 - r0
            d2 = np.maximum(sq[r0:r1, None] + sq[None, :] - 2.0 * (X32[r0:r1] @ X32.T), np.float32(0.0))
            lr = np.arange(bs)
            d2[lr, r0 + lr] = np.inf
            part = np.argpartition(d2, k_eff, axis=1)[:, :k_eff]
            pvals = d2[lr[:, None], part]
            order = np.argsort(pvals, axis=1)
            knn_idx[r0:r1] = part[lr[:, None], order].astype(np.int32)
            knn_dist[r0:r1] = np.sqrt(pvals[lr[:, None], order]).astype(np.float32)
    else:
        raise ValueError(f"Unsupported metric '{metric}'; choose 'cosine' or 'euclidean'.")

    return knn_idx, knn_dist


def knn_to_igraph_and_sparse(
    knn_idx: np.ndarray,
    knn_dist: Optional[np.ndarray] = None,
    use_snn: bool = False,
) -> Tuple[ig.Graph, sp.csr_matrix, sp.csr_matrix]:
    """Convert ``(knn_idx, knn_dist)`` into an undirected ``igraph.Graph`` and Scanpy-style sparse matrices."""
    n_cells, k_eff = knn_idx.shape
    rows = np.repeat(np.arange(n_cells, dtype=np.int32), k_eff)
    cols = knn_idx.ravel().astype(np.int32)

    A = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_cells, n_cells))
    if knn_dist is not None:
        D = sp.csr_matrix((knn_dist.ravel().astype(np.float32), (rows, cols)), shape=(n_cells, n_cells))
    else:
        D = A.copy()

    if use_snn:
        shared = (A @ A.T).tocsr()
        union = ((A + A.T) > 0).tocsr()
        W = shared.multiply(union).tocoo()
        ut = W.row < W.col
        r_u, c_u, sh_u = W.row[ut], W.col[ut], W.data[ut]
        w_u = 0.15 + sh_u / np.maximum(2.0 * k_eff - sh_u, 1.0)
        C = sp.coo_matrix(
            (np.concatenate([w_u, w_u]), (np.concatenate([r_u, c_u]), np.concatenate([c_u, r_u]))),
            shape=(n_cells, n_cells),
            dtype=np.float32,
        ).tocsr()
    else:
        C = ((A + A.T) > 0).astype(np.float32).tocsr()
        W = sp.triu(C, k=1).tocoo()
        r_u, c_u, w_u = W.row, W.col, W.data

    g = ig.Graph(n=n_cells, edges=list(zip(r_u.tolist(), c_u.tolist())), directed=False)
    g.es["weight"] = w_u.astype(np.float64).tolist()
    return g, C, D


def neighbors(
    adata: ad.AnnData,
    use_rep: str = "X_psi_mf",
    n_neighbors: int = 15,
    metric: str = "cosine",
    use_snn: bool = False,
    seed: int = 42,
    inplace: bool = True,
) -> Optional[ad.AnnData]:
    """Compute kNN graph on a deconfounded splicing embedding and store in Scanpy-compatible slots."""
    out = adata if inplace else adata.copy()
    if use_rep not in out.obsm:
        raise KeyError(f"Representation '{use_rep}' not found in adata.obsm ({list(out.obsm.keys())}).")
    knn_idx, knn_dist = compute_knn_from_embedding(
        out.obsm[use_rep], n_neighbors=n_neighbors, metric=metric, seed=seed
    )
    _, C, D = knn_to_igraph_and_sparse(knn_idx, knn_dist, use_snn=use_snn)
    out.obsp["connectivities"] = C
    out.obsp["distances"] = D
    out.uns["neighbors"] = {
        "connectivities_key": "connectivities",
        "distances_key": "distances",
        "params": {"n_neighbors": int(n_neighbors), "metric": metric, "use_rep": use_rep, "method": "sc_psi_clust"},
    }
    out.uns.setdefault("sc_psi_clust", {})["knn_idx"] = knn_idx
    return None if inplace else out


def run_leiden(graph: ig.Graph, resolution: float = 0.5, seed: int = 42) -> np.ndarray:
    """Deterministic RBConfigurationVertexPartition Leiden clustering."""
    part = leidenalg.find_partition(
        graph,
        leidenalg.RBConfigurationVertexPartition,
        weights=graph.es["weight"] if "weight" in graph.es.attributes() else None,
        resolution_parameter=float(resolution),
        seed=int(seed),
    )
    return np.asarray(part.membership, dtype=np.int32)


def find_leiden_for_target_k(
    graph: ig.Graph,
    target_k: int,
    res_min: float = 0.02,
    res_max: float = 3.0,
    max_steps: int = 14,
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    """Binary-search Leiden resolution to obtain a partition with ``target_k`` clusters."""
    lo, hi = float(res_min), float(res_max)
    best_labels = run_leiden(graph, resolution=0.5, seed=seed)
    best_res = 0.5
    best_diff = abs(len(np.unique(best_labels)) - target_k)

    for _ in range(max_steps):
        mid = 0.5 * (lo + hi)
        labels = run_leiden(graph, resolution=mid, seed=seed)
        k = len(np.unique(labels))
        diff = abs(k - target_k)
        if diff < best_diff:
            best_diff = diff
            best_labels = labels
            best_res = mid
        if k == target_k:
            return labels, mid
        if k < target_k:
            lo = mid
        else:
            hi = mid
    return best_labels, best_res


def _igraph_from_connectivities(C: sp.csr_matrix) -> ig.Graph:
    W = sp.triu(C, k=1).tocoo()
    g = ig.Graph(n=C.shape[0], edges=list(zip(W.row.tolist(), W.col.tolist())), directed=False)
    g.es["weight"] = W.data.astype(np.float64).tolist()
    return g


def leiden(
    adata: ad.AnnData,
    resolution: Optional[float] = 0.5,
    target_k: Optional[int] = None,
    key_added: str = "leiden",
    seed: int = 42,
    inplace: bool = True,
) -> Optional[ad.AnnData]:
    """Run Leiden clustering on ``adata.obsp['connectivities']`` at fixed resolution or exact ``target_k``."""
    out = adata if inplace else adata.copy()
    if "connectivities" not in out.obsp:
        raise KeyError("Connectivities graph missing; call sc_psi_clust.tl.neighbors(adata) first.")
    g = _igraph_from_connectivities(out.obsp["connectivities"].tocsr())
    if target_k is not None:
        labels, used_res = find_leiden_for_target_k(g, target_k=int(target_k), seed=seed)
    else:
        used_res = float(resolution if resolution is not None else 0.5)
        labels = run_leiden(g, resolution=used_res, seed=seed)
    out.obs[key_added] = pd.Categorical([str(x) for x in labels])
    out.uns.setdefault("sc_psi_clust", {})[f"leiden_{key_added}"] = {
        "resolution": used_res,
        "target_k": target_k,
        "n_clusters": int(len(np.unique(labels))),
    }
    return None if inplace else out


def umap(
    adata: ad.AnnData,
    use_rep: str = "X_psi_mf",
    n_neighbors: int = 15,
    min_dist: float = 0.35,
    metric: str = "cosine",
    key_added: str = "X_umap",
    seed: int = 42,
    inplace: bool = True,
) -> Optional[ad.AnnData]:
    """Compute standard 2D UMAP directly on a deconfounded splicing embedding."""
    if umap_lib is None:  # pragma: no cover
        raise ImportError("umap-learn is required for sc_psi_clust.tl.umap")
    out = adata if inplace else adata.copy()
    X = row_l2_normalize(out.obsm[use_rep]) if metric == "cosine" else np.asarray(out.obsm[use_rep], dtype=np.float32)
    reducer = umap_lib.UMAP(
        n_components=2,
        n_neighbors=min(int(n_neighbors), max(out.n_obs - 1, 2)),
        min_dist=float(min_dist),
        metric=metric,
        random_state=int(seed),
    )
    out.obsm[key_added] = reducer.fit_transform(X).astype(np.float32)
    return None if inplace else out


def tsne(
    adata: ad.AnnData,
    use_rep: str = "X_psi_mf",
    perplexity: float = 35.0,
    metric: str = "cosine",
    n_jobs: int = -1,
    key_added: str = "X_tsne",
    seed: int = 42,
    inplace: bool = True,
) -> Optional[ad.AnnData]:
    """Compute standard 2D t-SNE directly on a deconfounded splicing embedding."""
    out = adata if inplace else adata.copy()
    X = row_l2_normalize(out.obsm[use_rep]) if metric == "cosine" else np.asarray(out.obsm[use_rep], dtype=np.float32)
    eff_perp = min(float(perplexity), max(5.0, (out.n_obs - 1) / 3.0))
    model = TSNE(
        n_components=2,
        perplexity=eff_perp,
        metric=metric,
        init="pca",
        learning_rate="auto",
        max_iter=1000,
        random_state=int(seed),
        n_jobs=n_jobs,
    )
    out.obsm[key_added] = model.fit_transform(X).astype(np.float32)
    return None if inplace else out


def knn_purity(knn_idx: np.ndarray, labels: np.ndarray, valid_mask: Optional[np.ndarray] = None) -> float:
    """Mean fraction of each cell's k nearest neighbors sharing its label."""
    lab = np.asarray(labels)
    if valid_mask is None:
        valid_mask = pd.notna(lab)
    vm = np.asarray(valid_mask, dtype=bool)
    nbr_lab = lab[knn_idx]
    matches = (nbr_lab == lab[:, None]) & vm[knn_idx]
    denom = np.maximum(np.sum(vm[knn_idx], axis=1), 1)
    per_cell = np.sum(matches, axis=1) / denom
    return float(np.mean(per_cell[vm])) if np.any(vm) else float("nan")


def cross_donor_cv(
    adata: ad.AnnData,
    use_rep: str = "X_psi_mf",
    labels_key: str = "cell_type",
    donor_key: str = "donor_id",
    n_splits: int = 5,
    C: float = 1.0,
) -> Dict[str, float]:
    """Strict donor-held-out GroupKFold logistic regression benchmark (zero donor leakage)."""
    X = np.asarray(adata.obsm[use_rep], dtype=np.float64)
    y_raw = adata.obs[labels_key].astype(str).to_numpy()
    donors = adata.obs[donor_key].astype(str).to_numpy()
    valid = pd.notna(adata.obs[labels_key].to_numpy()) & pd.notna(adata.obs[donor_key].to_numpy())
    X, y_raw, donors = X[valid], y_raw[valid], donors[valid]

    classes, y = np.unique(y_raw, return_inverse=True)
    n_donors = len(np.unique(donors))
    eff_splits = min(int(n_splits), n_donors)
    if eff_splits < 2 or len(classes) < 2:
        raise ValueError("Need at least 2 donors and 2 classes for cross_donor_cv.")

    gkf = GroupKFold(n_splits=eff_splits)
    oof_pred = np.full(len(y), -1, dtype=np.int32)
    for tr, te in gkf.split(X, y, groups=donors):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr])
        X_te = scaler.transform(X[te])
        clf = LogisticRegression(C=float(C), max_iter=500, class_weight="balanced")
        clf.fit(X_tr, y[tr])
        oof_pred[te] = clf.predict(X_te)

    return {
        "n_cells": int(len(y)),
        "n_classes": int(len(classes)),
        "n_donors": int(n_donors),
        "oof_macro_f1": float(f1_score(y, oof_pred, average="macro")),
        "oof_balanced_accuracy": float(balanced_accuracy_score(y, oof_pred)),
        "oof_accuracy": float(np.mean(y == oof_pred)),
    }


def evaluate_clustering(
    adata: ad.AnnData,
    labels_key: str,
    cluster_key: str = "leiden",
    valid_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute ARI, NMI, and kNN purity (if available) between splicing clusters and reference labels."""
    y_true = adata.obs[labels_key].astype(str).to_numpy()
    y_pred = adata.obs[cluster_key].astype(str).to_numpy()
    valid = pd.notna(adata.obs[labels_key].to_numpy()) & pd.notna(adata.obs[cluster_key].to_numpy())
    if valid_mask is not None:
        valid = valid & np.asarray(valid_mask, dtype=bool)
    res = {
        "ari": float(adjusted_rand_score(y_true[valid], y_pred[valid])),
        "nmi": float(normalized_mutual_info_score(y_true[valid], y_pred[valid])),
        "n_cells": int(np.sum(valid)),
    }
    knn_idx = adata.uns.get("sc_psi_clust", {}).get("knn_idx")
    if knn_idx is not None and knn_idx.shape[0] == adata.n_obs:
        res["knn_purity"] = knn_purity(knn_idx, y_true, valid_mask=valid)
    return res


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = int(np.sum(ok))
    if m == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order]
    q = ranked * m / np.arange(1, m + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    res = np.empty(m, dtype=np.float64)
    res[order] = q
    out[ok] = res
    return out


def donor_dpsi(
    adata: ad.AnnData,
    group_key: str,
    donor_key: str,
    group_a: str | Sequence[str],
    group_b: Optional[str | Sequence[str]] = None,
    min_reads_per_donor: float = 10.0,
    min_paired_donors: int = 5,
    host_expr: Optional[sp.spmatrix] = None,
    event_host_gene_idx: Optional[np.ndarray] = None,
    library_size: Optional[np.ndarray] = None,
    k_layer: str = DEFAULT_K_LAYER,
    n_layer: str = DEFAULT_N_LAYER,
) -> pd.DataFrame:
    """Vectorized donor-paired pseudobulk differential splicing (donor = biological replicate)."""
    K, N = get_kn_layers(adata, k_layer=k_layer, n_layer=n_layer)
    grp_vals = adata.obs[group_key].astype(str).to_numpy()
    don_vals = adata.obs[donor_key].astype(str).to_numpy()

    set_a = {group_a} if isinstance(group_a, str) else set(group_a)
    mask_a = np.isin(grp_vals, list(set_a))
    if group_b is None:
        mask_b = (~mask_a) & pd.notna(adata.obs[group_key].to_numpy())
    else:
        set_b = {group_b} if isinstance(group_b, str) else set(group_b)
        mask_b = np.isin(grp_vals, list(set_b))

    donors = np.unique(don_vals)
    n_don = len(donors)
    d_to_i = {d: i for i, d in enumerate(donors)}
    d_codes = np.array([d_to_i[d] for d in don_vals], dtype=np.int32)

    def _agg(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        idx = np.where(mask)[0]
        G = sp.csr_matrix(
            (np.ones(len(idx), dtype=np.float32), (d_codes[idx], idx)),
            shape=(n_don, adata.n_obs),
        )
        return (G @ K).toarray().astype(np.float64), (G @ N).toarray().astype(np.float64)

    Ka, Na = _agg(mask_a)
    Kb, Nb = _agg(mask_b)

    paired = (Na >= min_reads_per_donor) & (Nb >= min_reads_per_donor)
    n_paired = np.sum(paired, axis=0)
    testable = n_paired >= int(min_paired_donors)
    idx_test = np.where(testable)[0]
    if len(idx_test) == 0:
        return pd.DataFrame()

    p_sub = paired[:, idx_test]
    psi_a = np.where(p_sub, Ka[:, idx_test] / np.maximum(Na[:, idx_test], 1e-8), np.nan)
    psi_b = np.where(p_sub, Kb[:, idx_test] / np.maximum(Nb[:, idx_test], 1e-8), np.nan)
    diff = psi_a - psi_b

    cnt = n_paired[idx_test].astype(np.float64)
    mean_a = np.nanmean(psi_a, axis=0)
    mean_b = np.nanmean(psi_b, axis=0)
    dpsi_mean = np.nanmean(diff, axis=0)
    dpsi_median = np.nanmedian(diff, axis=0)
    sd_diff = np.nanstd(diff, axis=0, ddof=1)
    se = sd_diff / np.sqrt(cnt)
    t_stat = np.where(se > 1e-12, dpsi_mean / np.maximum(se, 1e-12), 0.0)
    p_ttest = np.where(se > 1e-12, 2.0 * stats.t.sf(np.abs(t_stat), df=cnt - 1.0), 1.0)
    fdr = _bh_fdr(p_ttest)

    sign = np.where(dpsi_mean >= 0.0, 1.0, -1.0)
    concord = np.nansum((diff * sign[None, :]) > 0.0, axis=0) / cnt

    out = pd.DataFrame(
        {
            "event_id": adata.var_names[idx_test].astype(str),
            "n_paired_donors": n_paired[idx_test].astype(int),
            "psi_a_mean": mean_a,
            "psi_b_mean": mean_b,
            "dpsi_mean": dpsi_mean,
            "dpsi_median": dpsi_median,
            "t_stat": t_stat,
            "p_ttest": p_ttest,
            "fdr_bh": fdr,
            "donor_concordance": concord,
        }
    )
    for meta_col in ("gene_id", "gene_name", "chrom", "start", "end", "strand", "is_annotated"):
        if meta_col in adata.var.columns:
            out[meta_col] = adata.var[meta_col].to_numpy()[idx_test]

    if host_expr is not None and event_host_gene_idx is not None:
        X = host_expr.tocsr().astype(np.float32)
        lib = np.asarray(X.sum(axis=1)).ravel() if library_size is None else np.asarray(library_size, dtype=np.float64)

        def _agg_expr(mask: np.ndarray) -> np.ndarray:
            idx = np.where(mask)[0]
            G = sp.csr_matrix(
                (np.ones(len(idx), dtype=np.float32), (d_codes[idx], idx)),
                shape=(n_don, adata.n_obs),
            )
            counts = (G @ X).toarray().astype(np.float64)
            d_lib = np.bincount(d_codes[idx], weights=lib[idx], minlength=n_don).astype(np.float64)
            return 1e6 * counts / np.maximum(d_lib[:, None], 1.0)

        cpm_a = _agg_expr(mask_a)
        cpm_b = _agg_expr(mask_b)
        hidx = np.asarray(event_host_gene_idx, dtype=np.int32)[idx_test]
        host_lfc = np.full(len(idx_test), np.nan, dtype=np.float64)
        ok_h = hidx >= 0
        if np.any(ok_h):
            hi = hidx[ok_h]
            lfc_mat = np.log2((cpm_a[:, hi] + 1.0) / (cpm_b[:, hi] + 1.0))
            lfc_masked = np.where(p_sub[:, ok_h], lfc_mat, np.nan)
            host_lfc[ok_h] = np.nanmean(lfc_masked, axis=0)
        out["host_log2fc_paired"] = host_lfc
        out["is_pure_splicing_marker"] = (
            (out["fdr_bh"] < 0.05)
            & (out["dpsi_mean"].abs() >= 0.15)
            & (out["donor_concordance"] >= 0.80)
            & (out["host_log2fc_paired"].abs() < 1.0)
        )

    return out.sort_values(["fdr_bh", "dpsi_mean"], key=lambda s: s.abs() if s.name == "dpsi_mean" else s).reset_index(drop=True)
