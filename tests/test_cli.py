"""Smoke tests for the sc-psi-clust command-line interface."""

from __future__ import annotations

import json
from pathlib import Path

from test_zero_leakage import make_confounded_synthetic_dataset

import sc_psi_clust as spc
from sc_psi_clust.cli import main as cli_main


def test_cli_cluster_audit_dpsi_end_to_end(tmp_path: Path):
    adata = make_confounded_synthetic_dataset(n_per_group=70, n_events=160, n_signal_events=45, seed=99)
    in_h5ad = tmp_path / "input.h5ad"
    out_h5ad = tmp_path / "clustered.h5ad"
    audit_json = tmp_path / "audit.json"
    dpsi_tsv = tmp_path / "dpsi.tsv"

    spc.io.write_h5ad(adata, in_h5ad)

    rc = cli_main([
        "cluster",
        "--input", str(in_h5ad),
        "--min-cells", "15",
        "--n-components", "6",
        "--batch-keys", "donor_id",
        "--target-k", "3",
        "--out", str(out_h5ad),
    ])
    assert rc == 0
    cl = spc.io.read_h5ad(out_h5ad)
    assert "X_psi_mf" in cl.obsm
    assert "X_umap" in cl.obsm
    assert "leiden" in cl.obs.columns

    rc_aud = cli_main([
        "audit",
        "--input", str(in_h5ad),
        "--labels-key", "cell_type",
        "--null-model", "binomial",
        "--n-seeds", "1",
        "--json-out", str(audit_json),
    ])
    assert rc_aud == 0
    aud_data = json.loads(audit_json.read_text())
    assert aud_data["passed"] is True
    assert aud_data["null_ari_max"] <= 0.03

    rc_dp = cli_main([
        "dpsi",
        "--input", str(in_h5ad),
        "--group-key", "cell_type",
        "--donor-key", "donor_id",
        "--group-a", "Exc",
        "--group-b", "Glia",
        "--min-reads", "5",
        "--min-donors", "4",
        "--out", str(dpsi_tsv),
    ])
    assert rc_dp == 0
    assert dpsi_tsv.exists()

    markers_tsv = tmp_path / "markers.tsv"
    rc_mk = cli_main([
        "markers",
        "--input", str(in_h5ad),
        "--group-key", "cell_type",
        "--donor-key", "donor_id",
        "--min-reads", "5",
        "--min-donors", "4",
        "--top-n", "5",
        "--out", str(markers_tsv),
    ])
    assert rc_mk == 0
    assert markers_tsv.exists()
    assert len(markers_tsv.read_text().splitlines()) > 5
