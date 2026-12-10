"""Tests for STARsolo I/O, GTF mapping, LeafCutter-pruned LSV construction, and AnnData roundtrip."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

import sc_psi_clust as spc


def _write_synthetic_starsolo(root: Path, n_cells: int = 80, seed: int = 0) -> tuple[Path, Path, Path]:
    rng = np.random.default_rng(seed)
    sj_int = root / "internal_sj"
    sj_umi = root / "umi_sj"
    sj_int.mkdir(parents=True)
    sj_umi.mkdir(parents=True)

    barcodes = [f"CELL_{i:04d}" for i in range(n_cells)]
    # 5 junctions:
    #   Cluster 0 (binary LSV at start=1000): j0 (1000-2000), j1 (1000-3000)
    #   Cluster 1 (3-way LSV at start=10000): j2 (10000-11000), j3 (10000-12000), j4 (10000-13000)
    feats = [
        ("chr1", 1000, 2000, 1, 1, 1, 500, 0, 20),
        ("chr1", 1000, 3000, 1, 1, 1, 400, 0, 20),
        ("chr1", 10000, 11000, 1, 1, 1, 300, 0, 20),
        ("chr1", 10000, 12000, 1, 1, 1, 250, 0, 20),
        ("chr1", 10000, 13000, 1, 1, 1, 200, 0, 20),
    ]

    for sdir, lam in [(sj_int, 4.0), (sj_umi, 1.5)]:
        (sdir / "barcodes.tsv").write_text("\n".join(barcodes) + "\n")
        (sdir / "features.tsv").write_text("\n".join("\t".join(map(str, r)) for r in feats) + "\n")
        entries = []
        for c in range(1, n_cells + 1):
            for f in range(1, len(feats) + 1):
                val = int(rng.poisson(lam))
                if val > 0:
                    entries.append((f, c, val))
        lines = [
            "%%MatrixMarket matrix coordinate integer general",
            f"{len(feats)} {n_cells} {len(entries)}",
        ] + [f"{f} {c} {v}" for f, c, v in entries]
        (sdir / "matrix.mtx").write_text("\n".join(lines) + "\n")

    gtf = root / "mini.gtf"
    gtf.write_text(
        'chr1\tHAVANA\tgene\t500\t4000\t.\t+\t.\tgene_id "ENSG0001.1"; gene_name "GENE_A"; gene_type "protein_coding";\n'
        'chr1\tHAVANA\texon\t500\t999\t.\t+\t.\tgene_id "ENSG0001.1"; gene_name "GENE_A"; gene_type "protein_coding";\n'
        'chr1\tHAVANA\tgene\t9500\t14000\t.\t+\t.\tgene_id "ENSG0002.1"; gene_name "GENE_B"; gene_type "protein_coding";\n'
        'chr1\tHAVANA\texon\t9500\t9999\t.\t+\t.\tgene_id "ENSG0002.1"; gene_name "GENE_B"; gene_type "protein_coding";\n'
    )
    return sj_int, sj_umi, gtf


def test_starsolo_focal_and_junction_and_h5ad_roundtrip(tmp_path: Path):
    sj_int, sj_umi, gtf = _write_synthetic_starsolo(tmp_path, n_cells=80)

    # Focal binary representation: 2 clusters -> 2 events
    ad_focal = spc.io.from_starsolo(
        internal_sj_dir=sj_int,
        umi_sj_dir=sj_umi,
        gtf_path=gtf,
        internal_deflation_weights=np.full(80, 0.85, dtype=np.float32),
        representation="focal",
        min_cells_event=10,
    )
    assert ad_focal.shape == (80, 2)
    assert set(ad_focal.var["gene_name"]) == {"GENE_A", "GENE_B"}
    diag = spc.validate_kn(ad_focal.layers["K"], ad_focal.layers["N"], strict=True)
    assert diag["valid"]

    # Junction representation: 1 binary + 3 multi-way = 4 non-redundant junctions
    ad_junc = spc.io.from_starsolo(
        internal_sj_dir=sj_int,
        umi_sj_dir=sj_umi,
        gtf_path=gtf,
        representation="junction",
        min_cells_event=10,
    )
    assert ad_junc.shape == (80, 4)

    # h5ad roundtrip
    out_h5ad = tmp_path / "test_splicing.h5ad"
    spc.io.write_h5ad(ad_focal, out_h5ad)
    reloaded = spc.io.read_h5ad(out_h5ad)
    assert reloaded.shape == ad_focal.shape
    np.testing.assert_allclose(reloaded.layers["K"].toarray(), ad_focal.layers["K"].toarray(), atol=1e-5)
    np.testing.assert_allclose(reloaded.layers["N"].toarray(), ad_focal.layers["N"].toarray(), atol=1e-5)


def test_validate_kn_rejects_k_gt_n():
    K = sp.csr_matrix([[5.0, 1.0]], dtype=np.float32)
    N = sp.csr_matrix([[4.0, 2.0]], dtype=np.float32)
    diag = spc.validate_kn(K, N, strict=False)
    assert not diag["valid"]
    assert diag["n_k_gt_n"] == 1
    try:
        spc.validate_kn(K, N, strict=True)
        assert False, "Expected ValueError"
    except ValueError:
        pass
