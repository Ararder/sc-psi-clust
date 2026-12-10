#!/usr/bin/env python3
"""Self-contained 30-second quickstart demo of sc-psi-clust on synthetic confounded splicing data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

import sc_psi_clust as spc


def main() -> None:
    rng = np.random.default_rng(42)
    n_per = 200
    n_cells = 3 * n_per
    n_events = 400
    groups = np.repeat(["Excitatory", "Inhibitory", "Glia"], n_per)
    donors = np.array([f"Donor_{i % 6}" for i in range(n_cells)])

    # Severe 3x depth gap + strong cell-type expression missingness
    det = np.full((3, n_events), 0.30)
    det[0, :120] = 0.80
    det[1, 120:240] = 0.75
    det[2, 240:320] = 0.65
    det[:, 320:] = 0.60
    lam = np.array([6.0, 4.0, 2.0])

    psi = np.tile(rng.uniform(0.25, 0.75, size=n_events), (3, 1))
    for i, e in enumerate(range(320, 400)):
        if i % 3 == 0:
            psi[:, e] = [0.85, 0.20, 0.15]
        elif i % 3 == 1:
            psi[:, e] = [0.20, 0.85, 0.20]
        else:
            psi[:, e] = [0.80, 0.80, 0.15]

    rows, cols, ks, ns = [], [], [], []
    for c in range(n_cells):
        g = c // n_per
        ev = np.where(rng.random(n_events) < det[g])[0]
        nv = rng.poisson(lam[g], size=len(ev)) + 1
        kv = rng.binomial(nv, psi[g, ev])
        rows.append(np.full(len(ev), c, dtype=np.int32))
        cols.append(ev.astype(np.int32))
        ks.append(kv.astype(np.float32))
        ns.append(nv.astype(np.float32))

    K = sp.coo_matrix((np.concatenate(ks), (np.concatenate(rows), np.concatenate(cols))), shape=(n_cells, n_events), dtype=np.float32).tocsr()
    N = sp.coo_matrix((np.concatenate(ns), (np.concatenate(rows), np.concatenate(cols))), shape=(n_cells, n_events), dtype=np.float32).tocsr()

    adata = spc.io.from_kn(K, N, obs=pd.DataFrame({"cell_type": groups, "donor_id": donors}))
    adata = spc.pp.select_events(adata, min_cells=25)

    spc.tl.masked_binomial_mf(adata, n_components=10, batch_keys=["donor_id"])
    spc.tl.neighbors(adata, use_rep="X_psi_mf", metric="cosine")
    spc.tl.leiden(adata, target_k=3)
    spc.tl.umap(adata, use_rep="X_psi_mf")

    report = spc.audit.null_leakage_audit(adata, labels_key="cell_type", null_model="beta_binomial")
    print(report.summary())


if __name__ == "__main__":
    main()
