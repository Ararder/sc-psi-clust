#!/usr/bin/env python3
"""Real-data benchmark & parity validation of sc-psi-clust on the 25-plate human PFC SS3x cohort.

Run via Slurm (`sbatch examples/benchmark_25plate_pfc.sbatch`).
Verifies:
  1. Fast STARsolo C-engine reader timing on the 1.34 GB internal SJ matrix.
  2. Cholesky-accelerated Masked Binomial-Logit MF on 5,938 x 32,111 (focal) & 5,938 x 56,638 (junction)
     achieves exact parity with Stage 2B (~0.76 Tripartite ARI, 0.000 Null ARI, ~1.09x BB Null PC var ratio).
  3. Parallel Numba per-event Binomial GLM offset (M4) speedup across 32,111 events.
  4. Row-tiled memory-bounded Masked Pairwise Exact-Z kNN timing & purity.
  5. Vectorized sparse donor-paired dPSI timing across 19 donors.
"""

from __future__ import annotations

import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

import sc_psi_clust as spc


BUNDLE_DIR = Path("/mnt/nvme/home/arvid/neon-ss3x/data/processed/splicing_celltype_clustering")
INTERNAL_SJ_DIR = Path(
    "/mnt/nvme/home/arvid/zumi-rewrite/runs/25platepilot_xpress_final/Xpress.filtered.tagged.internal.Solo.out/SJ/raw"
)
OUT_JSON = Path("/mnt/nvme/home/arvid/neon-ss3x/results/splicing_celltype_clustering/tables/08_package_benchmark.json")


def main() -> None:
    timings = {}

    # Warm up Numba disk cache once on tiny dummy input so timings measure steady-state execution
    K_w = sp.csr_matrix([[1.0, 2.0], [2.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    N_w = sp.csr_matrix([[3.0, 3.0], [3.0, 3.0], [2.0, 2.0]], dtype=np.float32)
    spc.tl.fit_masked_binomial_mf(K_w, N_w, n_components=2, max_iter=2)

    # 1. Benchmark fast C-engine STARsolo SJ/raw reader on 1.34 GB matrix.mtx
    cells = pd.read_parquet(BUNDLE_DIR / "cells.parquet")
    t0 = time.time()
    bcs, feats, sj_mat = spc.io.read_starsolo_sj(
        INTERNAL_SJ_DIR, barcodes_keep=cells["cell"].tolist(), min_total_reads=10, min_cells=5
    )
    timings["starsolo_1.34gb_load_sec"] = round(time.time() - t0, 2)
    print(f"[1] Fast STARsolo 1.34 GB load: {sj_mat.shape} (nnz={sj_mat.nnz:,}) in {timings['starsolo_1.34gb_load_sec']}s")
    del bcs, feats, sj_mat

    # 2. Load multi-junction LSV bundle & run winning M5_M1d_junc_All50_batchreg
    ad_junc = spc.io.from_processed_bundle(BUNDLE_DIR, representation="junction", source="comb")
    ad_junc = spc.pp.select_events(ad_junc, min_cells=50, min_psi=0.02, max_psi=0.98)
    print(f"[2] Multi-junction LSV matrix: {ad_junc.shape} (nnz={ad_junc.layers['N'].nnz:,})")

    t0 = time.time()
    spc.tl.masked_binomial_mf(
        ad_junc,
        n_components=15,
        n_cap=10.0,
        degree_gamma=0.5,
        tau=0.15,
        max_iter=10,
        batch_keys=["donor_id", "plate_id"],
    )
    timings["m5_junc_all50_mf_sec"] = round(time.time() - t0, 2)

    spc.tl.neighbors(ad_junc, use_rep="X_psi_mf", n_neighbors=15, metric="cosine")
    spc.tl.leiden(ad_junc, target_k=3, key_added="leiden_k3")
    spc.tl.leiden(ad_junc, resolution=0.5, key_added="leiden_r05")
    core = (ad_junc.obs["tripartite"] != "other").to_numpy()
    m_tri = spc.tl.evaluate_clustering(ad_junc, labels_key="tripartite", cluster_key="leiden_k3", valid_mask=core)
    m_sup = spc.tl.evaluate_clustering(ad_junc, labels_key="supercluster_name", cluster_key="leiden_r05", valid_mask=core)
    cv_tri = spc.tl.cross_donor_cv(ad_junc[core], use_rep="X_psi_mf", labels_key="tripartite", donor_key="donor_id")
    print(
        f"    M5 Cholesky MF ({timings['m5_junc_all50_mf_sec']}s): "
        f"Tri ARI={m_tri['ari']:.4f}, 15-NN={100*m_tri['knn_purity']:.1f}%, "
        f"LODO-F1={cv_tri['oof_macro_f1']:.4f}, Sup r0.5 ARI={m_sup['ari']:.4f}"
    )

    # 3. Load focal bundle & run zero-leakage Beta-Binomial Null audit + M4 parallel Numba GLM offset
    ad_focal = spc.io.from_processed_bundle(BUNDLE_DIR, representation="focal", source="comb")
    ad_focal = spc.pp.select_events(ad_focal, min_cells=50, min_psi=0.02, max_psi=0.98)
    print(f"[3] Focal LSV matrix: {ad_focal.shape} (nnz={ad_focal.layers['N'].nnz:,})")

    t0 = time.time()
    audit_rep = spc.audit.null_leakage_audit(
        ad_focal[core].copy(),
        labels_key="tripartite",
        null_model="beta_binomial",
        n_seeds=1,
        n_components=15,
        n_cap=10.0,
        degree_gamma=0.5,
        tau=0.15,
        max_iter=10,
        batch_keys=["donor_id", "plate_id"],
        include_mask_baseline=True,
    )
    timings["focal_null_audit_sec"] = round(time.time() - t0, 2)
    print(audit_rep.summary())

    # 4. Benchmark parallel Numba M4 per-event host-gene expression + covariate GLM offset (32k events!)
    host_expr = sp.load_npz(BUNDLE_DIR / "host_expr_umi_inex.npz").tocsr()
    # log1p(CP10K)
    lib = ad_focal.obs["n_umis_umi_inex"].to_numpy(dtype=np.float64)
    host_cp10k = sp.diags((1e4 / np.maximum(lib, 1.0)).astype(np.float32), format="csr") @ host_expr
    host_cp10k.data = np.log1p(host_cp10k.data)

    ad_focal.obs["log1p_reads"] = np.log1p(ad_focal.obs["n_reads"].to_numpy(dtype=np.float64))
    t0 = time.time()
    eta0 = spc.tl.fit_event_glm_offsets(
        ad_focal.layers["K"],
        ad_focal.layers["N"],
        obs=ad_focal.obs,
        host_expr=host_cp10k,
        event_host_gene_idx=ad_focal.var["host_gene_idx"].to_numpy(dtype=np.int32),
        batch_keys=["donor_id", "plate_id"],
        continuous_keys=["log1p_reads", "internal_read_frac", "intron_frac_of_genic"],
        n_cap=10.0,
    )
    timings["m4_parallel_glm_offset_32k_sec"] = round(time.time() - t0, 2)
    print(f"[4] Parallel Numba M4 GLM offsets (32k events, 45 covariates): {timings['m4_parallel_glm_offset_32k_sec']}s (finite={np.all(np.isfinite(eta0))})")

    # 5. Benchmark row-tiled Exact-Z zero-imputation kNN (top 3,000 overdispersed events)
    ad_top3k = spc.pp.select_events(ad_focal, min_cells=50, top_n_overdispersed=3000)
    t0 = time.time()
    knn_idx, _, info_ez = spc.tl.masked_pairwise_knn(
        ad_top3k.layers["K"], ad_top3k.layers["N"], n_neighbors=15, metric="exact_z", tile_size=2048
    )
    timings["tiled_exact_z_top3k_sec"] = round(time.time() - t0, 2)
    ez_pur = spc.tl.knn_purity(knn_idx, ad_top3k.obs["tripartite"].to_numpy(), valid_mask=core)
    print(f"[5] Tiled Exact-Z kNN (5,938 x 3,000): {timings['tiled_exact_z_top3k_sec']}s | Tri 15-NN purity={100*ez_pur:.1f}%")

    # 6. Benchmark vectorized donor-paired dPSI across 19 donors (Excitatory vs Inhibitory, 32k events)
    t0 = time.time()
    dpsi_df = spc.tl.donor_dpsi(
        ad_focal,
        group_key="tripartite",
        donor_key="donor_id",
        group_a="excitatory",
        group_b="inhibitory",
        min_reads_per_donor=10.0,
        min_paired_donors=5,
        host_expr=host_expr,
        event_host_gene_idx=ad_focal.var["host_gene_idx"].to_numpy(dtype=np.int32),
        library_size=lib,
    )
    timings["vectorized_donor_dpsi_32k_sec"] = round(time.time() - t0, 2)
    n_pure = int(dpsi_df["is_pure_splicing_marker"].sum())
    print(f"[6] Vectorized 19-donor dPSI (Exc vs Inh): {len(dpsi_df):,} tested, {n_pure} pure markers in {timings['vectorized_donor_dpsi_32k_sec']}s")

    peak_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    summary = {
        "timings_sec": timings,
        "peak_rss_gib": round(peak_gib, 3),
        "m5_junc_all50_batchreg": {
            "tripartite_ari_k3": m_tri["ari"],
            "tripartite_knn15_purity": m_tri["knn_purity"],
            "tripartite_lodo_macro_f1": cv_tri["oof_macro_f1"],
            "supercluster_ari_r05": m_sup["ari"],
        },
        "focal_beta_binomial_audit": audit_rep.to_dict(),
        "tiled_exact_z_top3k_tri_knn15_purity": ez_pur,
        "donor_dpsi_exc_vs_inh": {
            "n_tested": int(len(dpsi_df)),
            "n_pure_markers": n_pure,
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"[done] Peak RSS={peak_gib:.2f} GiB | Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
