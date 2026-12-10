"""Unit tests for Cholesky MF, parallel M4 GLM offsets, tiled Exact-Z kNN, clustering, and donor dPSI."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

import sc_psi_clust as spc
from test_zero_leakage import make_confounded_synthetic_dataset


def test_masked_mf_clustering_umap_tsne_and_lodo():
    adata = make_confounded_synthetic_dataset(n_per_group=100, n_events=240, n_signal_events=60, seed=21)
    spc.tl.masked_binomial_mf(
        adata, n_components=8, n_cap=10.0, batch_keys=["donor_id", "plate_id"], max_iter=10
    )
    assert adata.obsm["X_psi_mf"].shape == (300, 8)
    assert np.all(np.isfinite(adata.obsm["X_psi_mf"]))

    spc.tl.neighbors(adata, use_rep="X_psi_mf", n_neighbors=15, metric="cosine")
    spc.tl.leiden(adata, target_k=3, key_added="leiden_k3")
    metrics = spc.tl.evaluate_clustering(adata, labels_key="cell_type", cluster_key="leiden_k3")
    assert metrics["ari"] > 0.65
    assert metrics["knn_purity"] > 0.85

    # Verify evaluate_clustering works cleanly on both valid_mask and sliced AnnData views
    sub_mask = (adata.obs["cell_type"] != "Glia").to_numpy()
    m_mask = spc.tl.evaluate_clustering(adata, labels_key="cell_type", cluster_key="leiden_k3", valid_mask=sub_mask)
    m_slice = spc.tl.evaluate_clustering(adata[sub_mask], labels_key="cell_type", cluster_key="leiden_k3")
    assert abs(m_mask["ari"] - m_slice["ari"]) < 1e-12
    assert "knn_purity" in m_mask and "knn_purity" not in m_slice

    spc.tl.umap(adata, use_rep="X_psi_mf", metric="cosine")
    spc.tl.tsne(adata, use_rep="X_psi_mf", perplexity=20, metric="cosine", n_jobs=2)
    assert adata.obsm["X_umap"].shape == (300, 2)
    assert adata.obsm["X_tsne"].shape == (300, 2)

    cv = spc.tl.cross_donor_cv(adata, use_rep="X_psi_mf", labels_key="cell_type", donor_key="donor_id", n_splits=3)
    assert cv["oof_macro_f1"] > 0.80


def test_parallel_numba_m4_glm_offset_and_host_expr_annotation():
    adata = make_confounded_synthetic_dataset(n_per_group=80, n_events=180, n_signal_events=50, seed=31)
    # Create synthetic host-gene expression matching coverage N
    host_expr = (adata.layers["N"].tocsr() * 3.0).astype(np.float32)
    host_names = adata.var["gene_name"].to_numpy()
    spc.pp.annotate_host_gene_confounders(adata, host_expr, host_names, group_key="cell_type")
    assert "host_expr_r2" in adata.var.columns
    assert "host_det_min" in adata.var.columns

    # Fit M4 per-event host-expression + covariate GLM offset + Masked MF
    spc.tl.masked_binomial_mf(
        adata,
        n_components=8,
        offset_host_expr=host_expr,
        offset_host_gene_idx=adata.var["host_gene_idx"].to_numpy(),
        offset_continuous_keys=["log_reads"],
        offset_batch_keys=["donor_id"],
        key_added="X_psi_m4",
        max_iter=8,
    )
    assert adata.obsm["X_psi_m4"].shape == (240, 8)
    assert np.all(np.isfinite(adata.obsm["X_psi_m4"]))
    spc.tl.neighbors(adata, use_rep="X_psi_m4", metric="cosine")
    spc.tl.leiden(adata, target_k=3, key_added="leiden_m4")
    res = spc.tl.evaluate_clustering(adata, labels_key="cell_type", cluster_key="leiden_m4")
    assert res["ari"] > 0.50


def test_tiled_masked_pairwise_exact_z_and_iterative_svd():
    adata = make_confounded_synthetic_dataset(n_per_group=90, n_events=240, n_signal_events=60, seed=41)
    K, N = adata.layers["K"], adata.layers["N"]

    # Compare tiled Exact-Z (tile_size=64) vs full single-tile (tile_size=1000)
    idx_tiled, sim_tiled, _ = spc.tl.masked_pairwise_knn(K, N, n_neighbors=15, metric="exact_z", tile_size=64)
    idx_full, sim_full, _ = spc.tl.masked_pairwise_knn(K, N, n_neighbors=15, metric="exact_z", tile_size=1000)
    np.testing.assert_array_equal(idx_tiled, idx_full)
    np.testing.assert_allclose(sim_tiled, sim_full, atol=1e-5)

    pur = spc.tl.knn_purity(idx_tiled, adata.obs["cell_type"].to_numpy())
    assert pur > 0.80

    # Iterative masked SVD
    svd_fit = spc.tl.fit_iterative_masked_svd(K, N, n_components=8, max_iter=8)
    assert svd_fit["U_norm"].shape == (270, 8)
    assert np.all(np.isfinite(svd_fit["U_norm"]))


def test_vectorized_donor_dpsi_and_binomial_thinning():
    adata = make_confounded_synthetic_dataset(n_per_group=100, n_events=240, n_signal_events=60, seed=51)
    host_expr = (adata.layers["N"].tocsr() * 2.0 + 1.0).astype(np.float32) if False else adata.layers["N"].tocsr()
    ev_hidx = np.arange(adata.n_vars, dtype=np.int32)

    df = spc.tl.donor_dpsi(
        adata,
        group_key="cell_type",
        donor_key="donor_id",
        group_a="Exc",
        group_b="Glia",
        min_reads_per_donor=5.0,
        min_paired_donors=4,
        host_expr=host_expr,
        event_host_gene_idx=ev_hidx,
    )
    assert len(df) > 20
    sig = df[df["fdr_bh"] < 0.05]
    assert len(sig) >= 15
    # Verify signal events are enriched among top hits
    sig_truth = adata.var.set_index("event_id")["is_signal"]
    top_hit_frac = float(sig_truth.loc[sig["event_id"]].mean())
    assert top_hit_frac > 0.85

    # Binomial read thinning preserves invariants and reduces counts
    thinned = spc.pp.binomial_thin_counts(adata, keep_prob=0.5, seed=7)
    diag = spc.validate_kn(thinned.layers["K"], thinned.layers["N"], strict=True)
    assert diag["valid"]
    assert float(thinned.layers["N"].sum()) < 0.65 * float(adata.layers["N"].sum())
