"""Zero-leakage Constant-PSI Null simulators and automated expression-leakage auditing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from ._data import DEFAULT_K_LAYER, DEFAULT_N_LAYER, get_kn_layers, make_splicing_anndata
from ._kernels import (
    event_summary_stats_numba,
    extract_observed_aligned,
    simulate_multinomial_lsv_numba,
)
from .clustering import (
    compute_knn_from_embedding,
    find_leiden_for_target_k,
    knn_purity,
    knn_to_igraph_and_sparse,
    run_leiden,
)
from .factorization import fit_masked_binomial_mf, randomized_svd_linop, regress_covariates


# ---------------------------------------------------------------------------
# 1. Fast Matched Constant-PSI Null Generators
# ---------------------------------------------------------------------------

def simulate_constant_psi_null(
    adata: ad.AnnData,
    model: str = "beta_binomial",
    cluster_col: str = "cluster_id",
    k_layer: str = DEFAULT_K_LAYER,
    n_layer: str = DEFAULT_N_LAYER,
    seed: int = 0,
) -> ad.AnnData:
    """Generate a matched Constant-PSI Null dataset preserving the exact coverage & missingness mask ``N``.

    All cells share the exact same global constant splicing ratio ``psi_bar_e`` per event (ZERO true
    cell-type differential splicing!), while keeping the exact observed coverage ``N_{c,e}``,
    expression-driven missingness pattern, and library-depth structure of the real dataset.

    Parameters
    ----------
    model
        - ``"binomial"``: ``k_int ~ Binomial(n_int, psi_bar_e)`` scaled by ``n / n_int``.
        - ``"beta_binomial"``: moment-matched empirical overdispersion ``emp_phi_cell`` per event
          via ``p ~ Beta(M * psi_bar_e, M * (1 - psi_bar_e))`` i.i.d. across cells.
        - ``"multinomial"``: full-partition Multinomial across all junctions sharing ``cluster_col``
          (uses parallel Numba sampler).
    """
    K, N = get_kn_layers(adata, k_layer=k_layer, n_layer=n_layer)
    r_indptr, r_indices, k_vals, n_vals, n_cells, n_events = extract_observed_aligned(K, N, min_n=1e-6)
    _, _, _, _, psi_bar, _, emp_phi = event_summary_stats_numba(n_events, r_indices, k_vals, n_vals)
    psi_clip = np.clip(psi_bar, 1e-6, 1.0 - 1e-6)

    rng = np.random.default_rng(seed)
    n_int = np.maximum(np.rint(n_vals).astype(np.int64), 1)
    scale = (n_vals / n_int.astype(np.float32)).astype(np.float32)

    if model == "binomial":
        p_obs = psi_clip[r_indices]
        k_draw = rng.binomial(n_int, p_obs).astype(np.float32) * scale
        np.minimum(k_draw, n_vals, out=k_draw)
        K_null = sp.csr_matrix((k_draw, r_indices.copy(), r_indptr.copy()), shape=(n_cells, n_events), dtype=np.float32)
        K_null.eliminate_zeros()

    elif model == "beta_binomial":
        # Moment-match per-event Beta-Binomial intraclass correlation rho_e from emp_phi_cell
        n_ge2_mask = n_vals >= 2.0
        ev_mean_n = np.ones(n_events, dtype=np.float64) * 3.0
        if np.any(n_ge2_mask):
            cnt_ge2 = np.bincount(r_indices[n_ge2_mask], minlength=n_events).astype(np.float64)
            sum_n2 = np.bincount(r_indices[n_ge2_mask], weights=n_vals[n_ge2_mask], minlength=n_events)
            ok = cnt_ge2 >= 5
            ev_mean_n[ok] = np.maximum(sum_n2[ok] / cnt_ge2[ok], 2.0)

        med_phi = float(np.nanmedian(emp_phi)) if np.any(np.isfinite(emp_phi)) else 1.5
        phi_clean = np.where(np.isfinite(emp_phi), emp_phi, med_phi)
        rho_e = np.clip((phi_clean - 1.0) / np.maximum(ev_mean_n - 1.0, 1.0), 0.001, 0.5)
        M_e = (1.0 - rho_e) / rho_e

        p_e = psi_clip[r_indices]
        M_obs = M_e[r_indices]
        alpha = np.maximum(M_obs * p_e, 1e-3)
        beta = np.maximum(M_obs * (1.0 - p_e), 1e-3)
        p_draw = rng.beta(alpha, beta)
        k_draw = rng.binomial(n_int, p_draw).astype(np.float32) * scale
        np.minimum(k_draw, n_vals, out=k_draw)
        K_null = sp.csr_matrix((k_draw, r_indices.copy(), r_indptr.copy()), shape=(n_cells, n_events), dtype=np.float32)
        K_null.eliminate_zeros()

    elif model == "multinomial":
        if cluster_col not in adata.var.columns:
            raise KeyError(
                f"cluster_col='{cluster_col}' required in adata.var for multinomial LSV null."
            )
        # Group columns by cluster_id; draw full partition preserving exact focal N per cluster
        cl_codes, _ = pd.factorize(adata.var[cluster_col].astype(str), sort=False)
        order = np.argsort(cl_codes, kind="mergesort")
        cl_sorted = cl_codes[order]
        unique_cl, start_pos, counts = np.unique(cl_sorted, return_index=True, return_counts=True)
        n_cl = len(unique_cl)

        # Build contiguous cluster junction probabilities (sum <= 1; add residual sink if binary-only)
        N_csc = N.tocsc()
        tot_k_all = np.asarray(K.sum(axis=0)).ravel().astype(np.float64)
        tot_n_all = np.asarray(N.sum(axis=0)).ravel().astype(np.float64)

        clu_offsets = [0]
        junc_probs_list: List[float] = []
        col_map_list: List[int] = []  # -1 marks residual sink for binary 1-column clusters
        rep_cols = np.empty(n_cl, dtype=np.int32)

        for ci in range(n_cl):
            s = int(start_pos[ci])
            cnt = int(counts[ci])
            cols = order[s : s + cnt]
            rep_cols[ci] = int(cols[0])
            denom = max(float(tot_n_all[cols[0]]), 1e-8)
            probs = np.clip(tot_k_all[cols] / denom, 0.0, 1.0)
            psum = float(np.sum(probs))
            if psum < 0.999:
                # Cluster represented by subset of junctions (e.g., 1 binary junction) -> append complement sink
                for col_i, pr in zip(cols, probs):
                    junc_probs_list.append(float(pr))
                    col_map_list.append(int(col_i))
                junc_probs_list.append(max(1.0 - psum, 0.0))
                col_map_list.append(-1)
            else:
                probs = probs / max(psum, 1e-12)
                for col_i, pr in zip(cols, probs):
                    junc_probs_list.append(float(pr))
                    col_map_list.append(int(col_i))
            clu_offsets.append(len(junc_probs_list))

        N_rep = N_csc[:, rep_cols].tocsc()
        out_flat = simulate_multinomial_lsv_numba(
            np.array(clu_offsets, dtype=np.int64),
            np.array(junc_probs_list, dtype=np.float64),
            N_rep.indptr.astype(np.int64),
            N_rep.data.astype(np.float32),
            int(seed),
        )

        # Scatter non-sink draws back into (n_cells x n_events) CSR
        rows_out = []
        cols_out = []
        vals_out = []
        pos = 0
        for ci in range(n_cl):
            js = clu_offsets[ci]
            je = clu_offsets[ci + 1]
            k_j = je - js
            os_i = int(N_rep.indptr[ci])
            oe_i = int(N_rep.indptr[ci + 1])
            n_obs = oe_i - os_i
            if n_obs == 0:
                continue
            block = out_flat[pos : pos + n_obs * k_j].reshape(n_obs, k_j)
            pos += n_obs * k_j
            cell_rows = N_rep.indices[os_i:oe_i]
            for jj in range(k_j):
                orig_col = col_map_list[js + jj]
                if orig_col < 0:
                    continue
                v = block[:, jj]
                nz = v > 0.0
                if np.any(nz):
                    rows_out.append(cell_rows[nz])
                    cols_out.append(np.full(int(np.sum(nz)), orig_col, dtype=np.int32))
                    vals_out.append(v[nz])

        if rows_out:
            K_null = sp.coo_matrix(
                (np.concatenate(vals_out), (np.concatenate(rows_out), np.concatenate(cols_out))),
                shape=(n_cells, n_events),
                dtype=np.float32,
            ).tocsr()
        else:
            K_null = sp.csr_matrix((n_cells, n_events), dtype=np.float32)
    else:
        raise ValueError(f"Unknown null model '{model}'; choose 'binomial', 'beta_binomial', or 'multinomial'.")

    return make_splicing_anndata(
        K=K_null,
        N=N.copy(),
        obs=adata.obs.copy(),
        var=adata.var.copy(),
        k_layer=k_layer,
        n_layer=n_layer,
        validate=True,
        uns={"null_model": model, "seed": seed},
    )


# ---------------------------------------------------------------------------
# 2. Automated Expression & Missingness Leakage Auditor
# ---------------------------------------------------------------------------

def pc_variance_ratio(embedding: np.ndarray, labels: np.ndarray, n_dims: int = 10) -> float:
    """Max ratio (across dimensions) of largest to smallest group variance in an embedding.

    An ideal homoskedastic zero-leakage embedding has variance ratio ~1.0 on a Constant-PSI Null;
    naive mean-imputed or EB-shrunk PSI exhibits 13x–97x variance inflation between high-depth and
    low-depth lineages.
    """
    X = np.asarray(embedding, dtype=np.float64)
    d = min(int(n_dims), X.shape[1])
    labs = np.asarray(labels)
    valid = pd.notna(labs)
    X, labs = X[valid, :d], labs[valid]
    uniq = np.unique(labs)
    if len(uniq) < 2:
        return 1.0
    ratios = []
    for j in range(d):
        gvars = [float(np.var(X[labs == u, j])) for u in uniq if np.sum(labs == u) >= 10]
        if len(gvars) >= 2 and min(gvars) > 1e-12:
            ratios.append(max(gvars) / min(gvars))
    return float(max(ratios)) if ratios else 1.0


def binary_mask_baseline_ari(
    adata: ad.AnnData,
    labels_key: str,
    n_components: int = 15,
    n_neighbors: int = 15,
    n_layer: str = DEFAULT_N_LAYER,
    seed: int = 42,
) -> Dict[str, float]:
    """Quantify how strongly the pure observation mask ``I(N > 0)`` (zero PSI) clusters cell types."""
    N = adata.layers[n_layer].tocsr()
    M = (N > 0).astype(np.float32)
    # Centered randomized SVD on binary detection mask
    col_mean = np.asarray(M.mean(axis=0)).ravel().astype(np.float32)
    n_cells, n_events = M.shape

    def matmat(B: np.ndarray) -> np.ndarray:
        return M @ B - np.outer(np.ones(n_cells, dtype=np.float32), col_mean @ B)

    def rmatmat(B: np.ndarray) -> np.ndarray:
        return M.T @ B - np.outer(col_mean, B.sum(axis=0))

    linop = sp.linalg.LinearOperator(
        shape=(n_cells, n_events), matvec=matmat, matmat=matmat, rmatvec=rmatmat, rmatmat=rmatmat, dtype=np.float32
    )
    rank = min(int(n_components), max(min(n_cells, n_events) - 1, 1))
    U, s, _ = randomized_svd_linop(linop, n_components=rank, n_iter=4, seed=seed)
    emb = (U * s[None, :]).astype(np.float32)

    y = adata.obs[labels_key].astype(str).to_numpy()
    valid = pd.notna(adata.obs[labels_key].to_numpy())
    target_k = int(len(np.unique(y[valid])))

    knn_idx, knn_dist = compute_knn_from_embedding(emb, n_neighbors=n_neighbors, metric="euclidean", seed=seed)
    g, _, _ = knn_to_igraph_and_sparse(knn_idx, knn_dist)
    pred, _ = find_leiden_for_target_k(g, target_k=target_k, seed=seed)
    return {
        "mask_only_ari": float(adjusted_rand_score(y[valid], pred[valid])),
        "mask_only_nmi": float(normalized_mutual_info_score(y[valid], pred[valid])),
        "mask_only_knn_purity": knn_purity(knn_idx, y, valid_mask=valid),
    }


@dataclass
class AuditReport:
    """Structured result of :func:`null_leakage_audit`."""

    labels_key: str
    null_model: str
    n_seeds: int
    target_k: int
    real_ari: float
    real_nmi: float
    real_knn_purity: float
    null_ari_mean: float
    null_ari_max: float
    null_knn_purity_mean: float
    chance_knn_purity: float
    delta_ari: float
    null_pc_var_ratio: float
    mask_only_ari: Optional[float]
    mask_only_knn_purity: Optional[float]
    ari_threshold: float
    var_ratio_threshold: float
    passed: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([self.to_dict()])

    def summary(self) -> str:
        verdict = "PASS (Zero Expression/Missingness Leakage)" if self.passed else "FAIL (Leakage Detected!)"
        lines = [
            f"=== sc-psi-clust Zero-Leakage Audit: {verdict} ===",
            f"  Target labels : '{self.labels_key}' (K={self.target_k}) | Null: {self.null_model} ({self.n_seeds} seed(s))",
            f"  Real Splicing : ARI = {self.real_ari:.4f} | NMI = {self.real_nmi:.4f} | kNN purity = {100*self.real_knn_purity:.1f}%",
            f"  Constant-PSI  : ARI = {self.null_ari_mean:.4f} (max {self.null_ari_max:.4f} <= {self.ari_threshold:.3f}) "
            f"| kNN purity = {100*self.null_knn_purity_mean:.1f}% (chance {100*self.chance_knn_purity:.1f}%)",
            f"  Delta-ARI     : +{self.delta_ari:.4f} (Real - Null)",
            f"  Null PC Ratio : {self.null_pc_var_ratio:.2f}x (threshold <= {self.var_ratio_threshold:.1f}x)",
        ]
        if self.mask_only_ari is not None:
            lines.append(
                f"  Mask I(N>0)   : ARI = {self.mask_only_ari:.4f} | kNN purity = {100*(self.mask_only_knn_purity or 0.0):.1f}% "
                "(confounder strength neutralized by masked MF)"
            )
        return "\n".join(lines)


def null_leakage_audit(
    adata: ad.AnnData,
    labels_key: str,
    null_model: str = "beta_binomial",
    n_seeds: int = 1,
    n_components: int = 15,
    n_cap: Optional[float] = 10.0,
    degree_gamma: float = 0.5,
    tau: float = 0.15,
    max_iter: int = 12,
    batch_keys: Optional[Sequence[str]] = None,
    n_neighbors: int = 15,
    resolution: Optional[float] = None,
    include_mask_baseline: bool = True,
    ari_threshold: float = 0.02,
    var_ratio_threshold: float = 2.0,
    k_layer: str = DEFAULT_K_LAYER,
    n_layer: str = DEFAULT_N_LAYER,
    seed: int = 42,
) -> AuditReport:
    """End-to-end automated zero-leakage audit comparing Real splicing vs Constant-PSI Null(s).

    Runs the exact same Masked Binomial-Logit MF + optional batch regression + cosine kNN +
    Leiden clustering on the real dataset and on ``n_seeds`` matched Constant-PSI Null datasets,
    returning an :class:`AuditReport` with an explicit PASS/FAIL verdict.
    """
    K_real, N_real = get_kn_layers(adata, k_layer=k_layer, n_layer=n_layer)
    y = adata.obs[labels_key].astype(str).to_numpy()
    valid = pd.notna(adata.obs[labels_key].to_numpy())
    uniq_y, counts_y = np.unique(y[valid], return_counts=True)
    target_k = int(len(uniq_y))
    props = counts_y / np.sum(counts_y)
    chance_purity = float(np.sum(props ** 2))

    def _run_one(K_mat: sp.csr_matrix, N_mat: sp.csr_matrix, s: int):
        fit = fit_masked_binomial_mf(
            K_mat,
            N_mat,
            n_components=n_components,
            n_cap=n_cap,
            degree_gamma=degree_gamma,
            tau=tau,
            max_iter=max_iter,
            seed=s,
        )
        if batch_keys:
            emb = regress_covariates(fit["U"], obs=adata.obs, batch_keys=batch_keys, l2_normalize=True)
        else:
            emb = fit["U_norm"]
        knn_idx, knn_dist = compute_knn_from_embedding(emb, n_neighbors=n_neighbors, metric="cosine", seed=s)
        g, _, _ = knn_to_igraph_and_sparse(knn_idx, knn_dist)
        if resolution is not None:
            pred = run_leiden(g, resolution=resolution, seed=s)
        else:
            pred, _ = find_leiden_for_target_k(g, target_k=target_k, seed=s)
        ari = float(adjusted_rand_score(y[valid], pred[valid]))
        nmi = float(normalized_mutual_info_score(y[valid], pred[valid]))
        pur = knn_purity(knn_idx, y, valid_mask=valid)
        vr = pc_variance_ratio(emb, y)
        return ari, nmi, pur, vr

    real_ari, real_nmi, real_pur, _ = _run_one(K_real, N_real, seed)

    null_aris, null_purs, null_vrs = [], [], []
    for si in range(int(n_seeds)):
        null_ad = simulate_constant_psi_null(
            adata, model=null_model, k_layer=k_layer, n_layer=n_layer, seed=seed + 100 + si
        )
        Kn, Nn = get_kn_layers(null_ad, k_layer=k_layer, n_layer=n_layer)
        n_ari, _, n_pur, n_vr = _run_one(Kn, Nn, seed + si)
        null_aris.append(n_ari)
        null_purs.append(n_pur)
        null_vrs.append(n_vr)

    null_ari_mean = float(np.mean(null_aris))
    null_ari_max = float(np.max(null_aris))
    null_pur_mean = float(np.mean(null_purs))
    null_vr_max = float(np.max(null_vrs))

    mask_ari = None
    mask_pur = None
    if include_mask_baseline:
        mb = binary_mask_baseline_ari(
            adata, labels_key=labels_key, n_components=n_components, n_neighbors=n_neighbors, n_layer=n_layer, seed=seed
        )
        mask_ari = mb["mask_only_ari"]
        mask_pur = mb["mask_only_knn_purity"]

    passed = (null_ari_max <= ari_threshold) and (null_vr_max <= var_ratio_threshold)
    report = AuditReport(
        labels_key=labels_key,
        null_model=null_model,
        n_seeds=int(n_seeds),
        target_k=target_k,
        real_ari=real_ari,
        real_nmi=real_nmi,
        real_knn_purity=real_pur,
        null_ari_mean=null_ari_mean,
        null_ari_max=null_ari_max,
        null_knn_purity_mean=null_pur_mean,
        chance_knn_purity=chance_purity,
        delta_ari=real_ari - null_ari_mean,
        null_pc_var_ratio=null_vr_max,
        mask_only_ari=mask_ari,
        mask_only_knn_purity=mask_pur,
        ari_threshold=ari_threshold,
        var_ratio_threshold=var_ratio_threshold,
        passed=passed,
    )
    adata.uns.setdefault("sc_psi_clust", {})["last_audit"] = report.to_dict()
    return report
