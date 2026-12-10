"""sc-psi-clust: Expression- and missingness-deconfounded single-cell clustering from alternative splicing (PSI).

Public submodules follow Scanpy / scverse conventions:
- ``sc_psi_clust.io``: Fast STARsolo SJ/raw, LeafCutter-style LSV builder, AnnData/bundle I/O.
- ``sc_psi_clust.pp``: Unsupervised event filtering, host-gene confounder annotation, read thinning.
- ``sc_psi_clust.tl``: Masked Binomial-Logit MF, per-event GLM expression offset, tiled Exact-Z kNN,
  scalable kNN/Leiden/UMAP/t-SNE, cross-donor CV, and donor-level pseudobulk dPSI.
- ``sc_psi_clust.audit``: Constant-PSI Binomial / Beta-Binomial / Multinomial Null generators
  and automated zero-leakage auditing.
- ``sc_psi_clust.pl``: Plotting utilities for splicing-only embeddings and leakage audits.
"""

from __future__ import annotations

from . import audit, io
from . import plotting as pl
from . import preprocessing as pp
from ._data import DEFAULT_K_LAYER, DEFAULT_N_LAYER, make_splicing_anndata, validate_kn
from .clustering import (
    compute_knn_from_embedding,
    cross_donor_cv,
    donor_dpsi,
    evaluate_clustering,
    find_leiden_for_target_k,
    knn_purity,
    knn_to_igraph_and_sparse,
    leiden,
    neighbors,
    run_leiden,
    tsne,
    umap,
)
from .factorization import (
    fit_event_glm_offsets,
    fit_iterative_masked_svd,
    fit_masked_binomial_mf,
    masked_binomial_mf,
    masked_pairwise_knn,
    regress_covariates,
    row_l2_normalize,
)
from .markers import find_splice_markers, get_splice_markers


class _ToolsNamespace:
    """Unified Scanpy-style ``sc_psi_clust.tl`` namespace exposing factorization, clustering, and dPSI."""

    masked_binomial_mf = staticmethod(masked_binomial_mf)
    fit_masked_binomial_mf = staticmethod(fit_masked_binomial_mf)
    fit_event_glm_offsets = staticmethod(fit_event_glm_offsets)
    fit_iterative_masked_svd = staticmethod(fit_iterative_masked_svd)
    masked_pairwise_knn = staticmethod(masked_pairwise_knn)
    regress_covariates = staticmethod(regress_covariates)
    row_l2_normalize = staticmethod(row_l2_normalize)
    neighbors = staticmethod(neighbors)
    leiden = staticmethod(leiden)
    umap = staticmethod(umap)
    tsne = staticmethod(tsne)
    cross_donor_cv = staticmethod(cross_donor_cv)
    evaluate_clustering = staticmethod(evaluate_clustering)
    donor_dpsi = staticmethod(donor_dpsi)
    find_splice_markers = staticmethod(find_splice_markers)
    get_splice_markers = staticmethod(get_splice_markers)
    compute_knn_from_embedding = staticmethod(compute_knn_from_embedding)
    knn_to_igraph_and_sparse = staticmethod(knn_to_igraph_and_sparse)
    knn_purity = staticmethod(knn_purity)
    run_leiden = staticmethod(run_leiden)
    find_leiden_for_target_k = staticmethod(find_leiden_for_target_k)


tl = _ToolsNamespace()

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DEFAULT_K_LAYER",
    "DEFAULT_N_LAYER",
    "io",
    "pp",
    "tl",
    "audit",
    "pl",
    "make_splicing_anndata",
    "validate_kn",
    "masked_binomial_mf",
    "fit_masked_binomial_mf",
    "fit_event_glm_offsets",
    "fit_iterative_masked_svd",
    "masked_pairwise_knn",
    "regress_covariates",
    "neighbors",
    "leiden",
    "umap",
    "tsne",
    "donor_dpsi",
    "find_splice_markers",
    "get_splice_markers",
    "cross_donor_cv",
    "evaluate_clustering",
]
