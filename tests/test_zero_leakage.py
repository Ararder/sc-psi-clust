"""End-to-end zero-leakage proof under extreme 3x sequencing-depth & expression-mask confounding."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

import sc_psi_clust as spc


def make_confounded_synthetic_dataset(
    n_per_group: int = 180,
    n_events: int = 450,
    n_signal_events: int = 75,
    seed: int = 123,
):
    """Create a synthetic dataset with:
    - 3 cell types with 3x depth gap (Group 0: high depth, Group 1: mid, Group 2: 3x lower depth)
    - Strong cell-type-specific expression missingness mask (binary mask ARI > 0.70!)
    - Beta-Binomial overdispersion (rho = 0.08)
    - Real cell-type splicing switches on `n_signal_events` events across co-expressed genes
    - 6 balanced donors for cross-donor CV & donor-paired dPSI testing
    """
    rng = np.random.default_rng(seed)
    n_cells = 3 * n_per_group
    groups = np.repeat(["Exc", "Inh", "Glia"], n_per_group)
    donors = np.array([f"D{i % 6}" for i in range(n_cells)])
    plates = np.array([f"P{i % 3}" for i in range(n_cells)])

    # Group-specific expression probabilities creating strong missingness confounder
    det_probs = np.full((3, n_events), 0.35, dtype=np.float64)
    n_non_sig = max(n_events - n_signal_events, 3)
    b1 = n_non_sig // 3
    b2 = (2 * n_non_sig) // 3
    det_probs[0, :b1] = 0.80
    det_probs[1, :b1] = 0.15
    det_probs[2, :b1] = 0.08
    det_probs[1, b1:b2] = 0.75
    det_probs[0, b1:b2] = 0.15
    det_probs[2, b1:b2] = 0.10
    det_probs[2, b2:n_non_sig] = 0.65
    det_probs[0, b2:n_non_sig] = 0.12
    det_probs[1, b2:n_non_sig] = 0.12
    # Signal events ubiquitously expressed across all 3 lineages
    det_probs[:, n_non_sig:] = 0.65

    depth_lam = np.array([6.0, 4.0, 2.0])  # 3x Neuron vs Glia depth gap
    base_psi = rng.uniform(0.25, 0.75, size=n_events)
    true_psi = np.tile(base_psi, (3, 1))
    # Inject real differential splicing on ubiquitous + semi-shared events
    sig_idx = np.arange(n_events - n_signal_events, n_events)
    for k, e in enumerate(sig_idx):
        if k % 3 == 0:
            true_psi[0, e] = 0.85
            true_psi[1, e] = 0.25
            true_psi[2, e] = 0.15
        elif k % 3 == 1:
            true_psi[0, e] = 0.20
            true_psi[1, e] = 0.85
            true_psi[2, e] = 0.20
        else:
            true_psi[0, e] = 0.80
            true_psi[1, e] = 0.80
            true_psi[2, e] = 0.15

    rows, cols, k_list, n_list = [], [], [], []
    rho = 0.08
    M_bb = (1.0 - rho) / rho
    g_code = np.repeat([0, 1, 2], n_per_group)
    for c in range(n_cells):
        g = g_code[c]
        obs_mask = rng.random(n_events) < det_probs[g]
        ev_idx = np.where(obs_mask)[0]
        if len(ev_idx) == 0:
            continue
        nv = rng.poisson(depth_lam[g], size=len(ev_idx)) + 1
        p_true = true_psi[g, ev_idx]
        p_draw = rng.beta(M_bb * p_true, M_bb * (1.0 - p_true))
        kv = rng.binomial(nv, p_draw)
        rows.append(np.full(len(ev_idx), c, dtype=np.int32))
        cols.append(ev_idx.astype(np.int32))
        k_list.append(kv.astype(np.float32))
        n_list.append(nv.astype(np.float32))

    K = sp.coo_matrix((np.concatenate(k_list), (np.concatenate(rows), np.concatenate(cols))), shape=(n_cells, n_events), dtype=np.float32).tocsr()
    N = sp.coo_matrix((np.concatenate(n_list), (np.concatenate(rows), np.concatenate(cols))), shape=(n_cells, n_events), dtype=np.float32).tocsr()

    obs = pd.DataFrame(
        {
            "cell": [f"c_{i:04d}" for i in range(n_cells)],
            "cell_type": groups,
            "donor_id": donors,
            "plate_id": plates,
            "log_reads": np.log1p(np.asarray(N.sum(axis=1)).ravel()),
        },
        index=[f"c_{i:04d}" for i in range(n_cells)],
    )
    var = pd.DataFrame(
        {
            "event_id": [f"evt_{j:04d}" for j in range(n_events)],
            "cluster_id": [f"clu_{j:04d}" for j in range(n_events)],
            "gene_name": [f"GENE_{j:04d}" for j in range(n_events)],
            "is_signal": np.isin(np.arange(n_events), sig_idx),
        },
        index=[f"evt_{j:04d}" for j in range(n_events)],
    )
    return spc.io.from_kn(K, N, obs=obs, var=var)


def test_zero_leakage_under_severe_expression_and_depth_confounding():
    adata = make_confounded_synthetic_dataset(n_per_group=180, n_events=450, n_signal_events=75, seed=7)
    adata = spc.pp.select_events(adata, min_cells=20, min_psi=0.01, max_psi=0.99)

    report = spc.audit.null_leakage_audit(
        adata,
        labels_key="cell_type",
        null_model="beta_binomial",
        n_seeds=2,
        n_components=8,
        n_cap=10.0,
        degree_gamma=0.5,
        tau=0.15,
        max_iter=10,
        include_mask_baseline=True,
        ari_threshold=0.03,
        var_ratio_threshold=2.2,
    )
    # Confirms confounder trap is genuinely huge, yet Masked Binomial MF has ZERO leakage!
    assert report.mask_only_ari is not None and report.mask_only_ari > 0.55
    assert report.real_ari > 0.70
    assert report.null_ari_max <= 0.03
    assert report.null_pc_var_ratio <= 2.2
    assert report.passed, report.summary()


def test_all_three_null_simulators_preserve_coverage_and_invariants():
    adata = make_confounded_synthetic_dataset(n_per_group=40, n_events=60, n_signal_events=15, seed=11)
    for model in ("binomial", "beta_binomial", "multinomial"):
        null_ad = spc.audit.simulate_constant_psi_null(adata, model=model, seed=42)
        diag = spc.validate_kn(null_ad.layers["K"], null_ad.layers["N"], strict=True)
        assert diag["valid"]
        np.testing.assert_allclose(
            null_ad.layers["N"].toarray(),
            adata.layers["N"].toarray(),
            atol=1e-6,
        )
