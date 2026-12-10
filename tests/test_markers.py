"""Unit tests for sc_psi_clust.tl.find_splice_markers and sc_psi_clust.pl.splice_markers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from test_zero_leakage import make_confounded_synthetic_dataset

import sc_psi_clust as spc


def test_find_splice_markers_donor_paired_and_null_calibration():
    adata = make_confounded_synthetic_dataset(n_per_group=100, n_events=240, n_signal_events=60, seed=101)
    # Convert gene_name to Categorical to mimic AnnData h5ad reload behavior
    adata.var["gene_name"] = pd.Categorical(adata.var["gene_name"])

    markers = spc.tl.find_splice_markers(
        adata,
        group_key="cell_type",
        donor_key="donor_id",
        min_reads_per_donor=5.0,
        min_donors=4,
        min_abs_dpsi=0.12,
        max_fdr=0.05,
        deduplicate_lsv=False,
    )
    assert len(markers) > 30
    assert set(markers["group"].unique()) == {"Exc", "Inh", "Glia"}
    assert set(markers["test_type"].unique()) == {"donor_paired"}
    assert "splice_markers" in adata.uns

    # High precision on planted signal events vs confounded non-signal events
    sig_truth = adata.var.set_index("event_id")["is_signal"]
    precision = float(sig_truth.loc[markers["event_id"]].mean())
    assert precision > 0.90

    # Zero-leakage check: under a matched Constant-PSI Beta-Binomial Null (identical expression mask N),
    # donor-paired find_splice_markers should return ~0 false positives
    null_adata = spc.audit.simulate_constant_psi_null(adata, model="beta_binomial", seed=7)
    null_markers = spc.tl.find_splice_markers(
        null_adata,
        group_key="cell_type",
        donor_key="donor_id",
        min_reads_per_donor=5.0,
        min_donors=4,
        min_abs_dpsi=0.12,
        max_fdr=0.05,
        deduplicate_lsv=False,
    )
    assert len(null_markers) <= 3


def test_specificity_lsv_dedup_and_host_expr_guard():
    rng = np.random.default_rng(202)
    n_cells = 180  # 60 per group across 6 donors (10 cells/group/donor)
    n_events = 30
    groups = np.repeat(["Astro", "Oligo", "Neuron"], 60)
    donors = np.tile(np.repeat([f"D{i}" for i in range(6)], 10), 3)

    N = rng.integers(8, 25, size=(n_cells, n_events)).astype(np.float32)
    psi = np.full((n_cells, n_events), 0.50, dtype=np.float64)

    # Event 0: Astro-EXCLUSIVE switch (Astro=0.90, Oligo=0.10, Neuron=0.10) — co-expressed host gene
    psi[groups == "Astro", 0] = 0.90
    psi[groups != "Astro", 0] = 0.10

    # Event 1: Same LSV cluster as Event 0 (mutually redundant junction, opposite sign)
    psi[groups == "Astro", 1] = 0.12
    psi[groups != "Astro", 1] = 0.88

    # Event 2: Pan-GLIA switch (Astro=0.88, Oligo=0.88, Neuron=0.10) — shared with Oligo!
    psi[groups != "Neuron", 2] = 0.88
    psi[groups == "Neuron", 2] = 0.10

    # Event 3: Astro-exclusive switch BUT host gene is 16x differentially expressed in Astro
    psi[groups == "Astro", 3] = 0.90
    psi[groups != "Astro", 3] = 0.10

    K = rng.binomial(N.astype(np.int64), psi).astype(np.float32)
    cluster_ids = [f"clu_{i:03d}" for i in range(n_events)]
    cluster_ids[1] = "clu_000"  # Event 1 shares LSV cluster with Event 0

    var = pd.DataFrame(
        {
            "event_id": [f"evt_{i:03d}" for i in range(n_events)],
            "cluster_id": cluster_ids,
            "gene_name": [f"GENE{i}" for i in range(n_events)],
            "chrom": ["chr1"] * n_events,
            "start": [1000 + i * 100 for i in range(n_events)],
            "end": [1500 + i * 100 for i in range(n_events)],
            "strand": [1] * n_events,
        },
        index=[f"evt_{i:03d}" for i in range(n_events)],
    )
    obs = pd.DataFrame({"cell_type": groups, "donor_id": donors}, index=[f"c{i}" for i in range(n_cells)])
    adata = spc.io.from_kn(K, N, obs=obs, var=var)

    # Host expression: uniform across all genes EXCEPT GENE3 is 16x higher in Astro
    host_expr = np.full((n_cells, n_events), 20.0, dtype=np.float32)
    host_expr[groups == "Astro", 3] = 320.0
    host_sp = sp.csr_matrix(host_expr)

    # 1. With LSV deduplication + host expression guard + sort_by='specificity'
    mk_spec = spc.tl.find_splice_markers(
        adata,
        group_key="cell_type",
        donor_key="donor_id",
        groups=["Astro"],
        min_reads_per_donor=10.0,
        min_donors=5,
        deduplicate_lsv=True,
        sort_by="specificity",
        host_expr=host_sp,
        host_gene_names=var["gene_name"].tolist(),
    )
    # Event 0 and Event 1 share clu_000 -> only one survives deduplication
    assert len(mk_spec[mk_spec["cluster_id"] == "clu_000"]) == 1

    # Event 0 (Astro-exclusive) should be marked is_group_specific=True and is_pure_splicing_marker=True
    row0 = mk_spec[mk_spec["cluster_id"] == "clu_000"].iloc[0]
    assert bool(row0["is_group_specific"]) is True
    assert bool(row0["is_pure_splicing_marker"]) is True
    assert abs(float(row0["dpsi_vs_closest"])) > 0.65

    # Event 2 (pan-Glia) should have Oligo as second_closest_group and is_group_specific=False
    row2 = mk_spec[mk_spec["event_id"] == "evt_002"].iloc[0]
    assert row2["second_closest_group"] == "Oligo"
    assert bool(row2["is_group_specific"]) is False
    assert abs(float(row2["dpsi_vs_closest"])) < 0.10

    # Event 3 (host-DE) should have large host_log2fc and is_pure_splicing_marker=False
    row3 = mk_spec[mk_spec["event_id"] == "evt_003"].iloc[0]
    assert float(row3["host_log2fc"]) > 3.0
    assert bool(row3["is_pure_splicing_marker"]) is False

    # Pure-only filter excludes Event 3 cleanly
    mk_pure = spc.tl.find_splice_markers(
        adata,
        group_key="cell_type",
        donor_key="donor_id",
        groups=["Astro"],
        min_reads_per_donor=10.0,
        min_donors=5,
        host_expr=host_sp,
        host_gene_names=var["gene_name"].tolist(),
        pure_only=True,
    )
    assert "evt_003" not in set(mk_pure["event_id"])
    assert "evt_000" in set(mk_pure["event_id"]) or "evt_001" in set(mk_pure["event_id"])


def test_donor_welch_case_control_and_rare_fallback_and_pairwise(tmp_path: Path):
    rng = np.random.default_rng(303)
    # 12 donors: 6 SCZ, 6 CTRL (disjoint donors -> auto-selects donor_welch)
    n_don = 12
    cells_per_don = 15
    n_cells = n_don * cells_per_don + 4  # +4 rare cells from 2 donors
    n_events = 25

    donors = np.repeat([f"D{i:02d}" for i in range(n_don)], cells_per_don).tolist() + ["D00", "D00", "D01", "D01"]
    diag = np.repeat(["SCZ"] * 6 + ["CTRL"] * 6, cells_per_don).tolist() + ["SCZ", "SCZ", "SCZ", "SCZ"]
    ctype = np.tile(["Exc", "Inh", "Glia"], n_don * cells_per_don // 3).tolist() + ["RareET"] * 4

    N = rng.integers(8, 20, size=(n_cells, n_events)).astype(np.float32)
    psi = np.full((n_cells, n_events), 0.50, dtype=np.float64)
    diag_arr = np.array(diag)
    ct_arr = np.array(ctype)

    # Plant SCZ vs CTRL case-control splice shifts on events 0..3
    psi[diag_arr == "SCZ", 0:4] = 0.85
    psi[diag_arr == "CTRL", 0:4] = 0.15

    # Plant RareET-specific splice shifts on events 5..7
    psi[ct_arr == "RareET", 5:8] = 0.95
    psi[ct_arr != "RareET", 5:8] = 0.08

    K = rng.binomial(N.astype(np.int64), psi).astype(np.float32)
    obs = pd.DataFrame({"diagnosis": diag, "cell_type": ctype, "donor_id": donors}, index=[f"c{i}" for i in range(n_cells)])
    var = pd.DataFrame(
        {"event_id": [f"e{i:02d}" for i in range(n_events)], "gene_name": [f"G{i:02d}" for i in range(n_events)]},
        index=[f"e{i:02d}" for i in range(n_events)],
    )
    adata = spc.io.from_kn(K, N, obs=obs, var=var)

    # 1. Case-control (disjoint donors) -> auto picks donor_welch
    mk_cc = spc.tl.find_splice_markers(
        adata,
        group_key="diagnosis",
        donor_key="donor_id",
        groups=["SCZ"],
        reference="CTRL",
        min_reads_per_donor=10.0,
        min_donors=5,
    )
    assert len(mk_cc) >= 4
    assert set(mk_cc["test_type"].unique()) == {"donor_welch"}
    assert {"e00", "e01", "e02", "e03"}.issubset(set(mk_cc["event_id"]))

    # 2. Rare cell type (only 2 donors < min_donors=5):
    # Strict default (fallback_rare_groups=False) returns 0 hits for RareET
    mk_strict = spc.tl.find_splice_markers(
        adata, group_key="cell_type", donor_key="donor_id", groups=["RareET"], min_donors=5, fallback_rare_groups=False
    )
    assert len(mk_strict) == 0

    # With fallback_rare_groups=True -> clearly labeled cell_welch_rare_fallback and detects e05..e07
    mk_fb = spc.tl.find_splice_markers(
        adata, group_key="cell_type", donor_key="donor_id", groups=["RareET"], min_donors=5, fallback_rare_groups=True
    )
    assert len(mk_fb) >= 3
    assert set(mk_fb["test_type"].unique()) == {"cell_welch_rare_fallback"}
    assert {"e05", "e06", "e07"}.issubset(set(mk_fb["event_id"]))

    # 3. Pairwise + no donor_key (cell_welch) + h5ad round-trip + plotting
    mk_pw = spc.tl.find_splice_markers(
        adata,
        group_key="cell_type",
        donor_key=None,
        groups=["Exc", "RareET"],
        reference="pairwise",
        top_n=3,
    )
    assert len(mk_pw) == 3
    assert set(mk_pw["test_type"].unique()) == {"cell_welch"}

    # Round-trip h5ad serialization with adata.uns["splice_markers"]
    h5_path = tmp_path / "with_markers.h5ad"
    spc.io.write_h5ad(adata, h5_path)
    reloaded = spc.io.read_h5ad(h5_path)
    retrieved = spc.tl.get_splice_markers(reloaded, top_n=2)
    assert len(retrieved) == 2

    # Dotplot smoke test (skip only if matplotlib not installed)
    pytest.importorskip("matplotlib")
    plot_path = tmp_path / "markers_dotplot.png"
    fig = spc.pl.splice_markers(reloaded, group_key="cell_type", markers="splice_markers", top_n=2, save=plot_path)
    assert plot_path.exists()
    assert fig is not None
