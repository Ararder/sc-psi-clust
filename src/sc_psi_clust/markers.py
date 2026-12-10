"""Differential splice-site marker discovery across cell types and conditions.

Provides :func:`find_splice_markers` (Scanpy/Seurat-style ``FindAllMarkers`` purpose-built
for single-cell alternative splicing):

- **Zero cell-level pseudoreplication**: When ``donor_key`` is supplied, uses strict
  vectorized donor-paired pseudobulk inference (``donor_paired``) for within-donor cell-type
  contrasts, or unpaired donor-level Welch inference (``donor_welch``) for across-donor
  case-control contrasts.
- **Strictly observed-entry cell fallback (zero imputation)**: When ``donor_key`` is omitted
  or ``fallback_rare_groups=True`` is enabled for ultra-rare cell types (e.g., ``n < 5``
  donors), uses a vectorized, coverage-capped, overdispersion-aware observed-only cell Welch
  test (``cell_welch``) strictly over ``n_{c,e} > 0`` entries.
- **LSV deduplication**: Prevents multi-way LSV clusters from saturating top-marker lists
  with mutually redundant junctions from the same splice site.
- **Cell-type specificity annotation**: Quantifies each marker's margin over its closest
  competitor cell type (``second_closest_group``, ``dpsi_vs_closest``, ``is_group_specific``)
  to distinguish pan-lineage switches from truly cell-type-exclusive splice sites.
- **Host-gene expression guard**: Optionally computes matched donor-level host-gene
  ``log2FC`` and flags pure co-expressed isoform switches (``is_pure_splicing_marker``).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

from ._data import DEFAULT_K_LAYER, DEFAULT_N_LAYER, get_kn_layers
from ._kernels import extract_observed_aligned
from .clustering import _bh_fdr


def _format_strand(val) -> str:
    if val in (1, "1", "+"):
        return "+"
    if val in (2, "2", "-"):
        return "-"
    return "."


def _build_coord_and_label(df: pd.DataFrame) -> pd.DataFrame:
    """Add human-readable genomic ``coord`` and concise ``marker_label`` columns."""
    out = df.copy()
    has_coords = all(c in out.columns for c in ("chrom", "start", "end"))
    if has_coords:
        chroms = out["chrom"].astype(str).to_numpy()
        starts = out["start"].to_numpy()
        ends = out["end"].to_numpy()
        if "strand" in out.columns:
            strands = [_format_strand(s) for s in out["strand"].to_numpy()]
            coords = [f"{c}:{int(s)}-{int(e)}({sd})" for c, s, e, sd in zip(chroms, starts, ends, strands)]
        else:
            coords = [f"{c}:{int(s)}-{int(e)}" for c, s, e in zip(chroms, starts, ends)]
        out["coord"] = coords
    else:
        out["coord"] = ""

    ev_ids = out["event_id"].astype(str).to_numpy()
    if "gene_name" in out.columns:
        gnames = out["gene_name"].astype("object").fillna("").astype(str).to_numpy()
        if has_coords:
            c_short = [f"{c}:{int(s)}-{int(e)}" for c, s, e in zip(out["chrom"], out["start"], out["end"])]
            out["marker_label"] = [
                f"{g} ({cs})" if g and g != "nan" else f"{eid} ({cs})"
                for g, cs, eid in zip(gnames, c_short, ev_ids)
            ]
        else:
            out["marker_label"] = [
                f"{g} ({eid})" if g and g != "nan" else eid for g, eid in zip(gnames, ev_ids)
            ]
    else:
        out["marker_label"] = ev_ids
    return out


def _resolve_host_gene_idx(
    adata: ad.AnnData,
    host_expr: Optional[sp.spmatrix],
    host_gene_names: Optional[Sequence[str]],
    event_host_gene_idx: Optional[np.ndarray],
    gene_col: str,
) -> Optional[np.ndarray]:
    if host_expr is None:
        return None
    if event_host_gene_idx is not None:
        arr = np.asarray(event_host_gene_idx, dtype=np.int32)
        if len(arr) != adata.n_vars:
            raise ValueError(f"event_host_gene_idx length ({len(arr)}) != adata.n_vars ({adata.n_vars})")
        return arr
    if host_gene_names is not None:
        if gene_col not in adata.var.columns:
            raise KeyError(f"gene_col '{gene_col}' not found in adata.var ({list(adata.var.columns)}).")
        g_to_i = {str(g): i for i, g in enumerate(host_gene_names)}
        return np.array([g_to_i.get(str(g), -1) for g in adata.var[gene_col].to_numpy()], dtype=np.int32)
    if "host_gene_idx" in adata.var.columns:
        return adata.var["host_gene_idx"].to_numpy(dtype=np.int32)
    raise ValueError(
        "When host_expr is provided, pass either event_host_gene_idx or host_gene_names "
        "(or run sc_psi_clust.pp.annotate_host_gene_confounders first)."
    )


def _donor_indicator(mask: np.ndarray, d_codes: np.ndarray, n_don: int, n_obs: int) -> sp.csr_matrix:
    idx = np.where(mask)[0]
    return sp.csr_matrix(
        (np.ones(len(idx), dtype=np.float32), (d_codes[idx], idx)),
        shape=(n_don, n_obs),
    )


def _test_donor_paired(
    Ka: np.ndarray,
    Na: np.ndarray,
    Kb: np.ndarray,
    Nb: np.ndarray,
    min_reads_per_donor: float,
    min_donors: int,
) -> Optional[Dict[str, np.ndarray]]:
    paired = (Na >= min_reads_per_donor) & (Nb >= min_reads_per_donor)
    n_paired = np.sum(paired, axis=0)
    idx_test = np.where(n_paired >= int(min_donors))[0]
    if len(idx_test) == 0:
        return None

    p_sub = paired[:, idx_test]
    Ka_s = Ka[:, idx_test]
    Na_s = Na[:, idx_test]
    Kb_s = Kb[:, idx_test]
    Nb_s = Nb[:, idx_test]

    psi_a = np.where(p_sub, Ka_s / np.maximum(Na_s, 1e-8), np.nan)
    psi_b = np.where(p_sub, Kb_s / np.maximum(Nb_s, 1e-8), np.nan)
    diff = psi_a - psi_b

    cnt = n_paired[idx_test].astype(np.float64)
    mean_a = np.nanmean(psi_a, axis=0)
    mean_b = np.nanmean(psi_b, axis=0)
    dpsi_mean = np.nanmean(diff, axis=0)
    dpsi_median = np.nanmedian(diff, axis=0)
    sd_diff = np.nanstd(diff, axis=0, ddof=1)
    se = sd_diff / np.sqrt(cnt)

    # Guard against exact-zero variance on perfect 100%-vs-0% switches across all donors
    nonzero_se = se > 1e-12
    perfect_switch = (~nonzero_se) & (np.abs(dpsi_mean) > 1e-6)
    t_stat = np.zeros_like(dpsi_mean)
    pval = np.ones_like(dpsi_mean)

    if np.any(nonzero_se):
        t_stat[nonzero_se] = dpsi_mean[nonzero_se] / se[nonzero_se]
        pval[nonzero_se] = 2.0 * stats.t.sf(np.abs(t_stat[nonzero_se]), df=cnt[nonzero_se] - 1.0)
    if np.any(perfect_switch):
        t_stat[perfect_switch] = np.sign(dpsi_mean[perfect_switch]) * 1e3
        pval[perfect_switch] = np.maximum(np.power(2.0, 1.0 - cnt[perfect_switch]), 1e-300)

    sign = np.where(dpsi_mean >= 0.0, 1.0, -1.0)
    concord = np.nansum((diff * sign[None, :]) > 0.0, axis=0) / cnt

    return {
        "idx_test": idx_test,
        "test_type": "donor_paired",
        "n_replicates": n_paired[idx_test].astype(np.int32),
        "psi_group": mean_a,
        "psi_ref": mean_b,
        "dpsi": dpsi_mean,
        "dpsi_median": dpsi_median,
        "stat": t_stat,
        "pval": np.clip(pval, 1e-300, 1.0),
        "donor_concordance": concord,
        "paired_mask": p_sub,
    }


def _test_donor_welch(
    Ka: np.ndarray,
    Na: np.ndarray,
    Kb: np.ndarray,
    Nb: np.ndarray,
    min_reads_per_donor: float,
    min_donors: int,
) -> Optional[Dict[str, np.ndarray]]:
    va_mask = Na >= min_reads_per_donor
    vb_mask = Nb >= min_reads_per_donor
    na = np.sum(va_mask, axis=0)
    nb = np.sum(vb_mask, axis=0)
    idx_test = np.where((na >= int(min_donors)) & (nb >= int(min_donors)))[0]
    if len(idx_test) == 0:
        return None

    ma = va_mask[:, idx_test]
    mb = vb_mask[:, idx_test]
    psi_a = np.where(ma, Ka[:, idx_test] / np.maximum(Na[:, idx_test], 1e-8), np.nan)
    psi_b = np.where(mb, Kb[:, idx_test] / np.maximum(Nb[:, idx_test], 1e-8), np.nan)

    cnt_a = na[idx_test].astype(np.float64)
    cnt_b = nb[idx_test].astype(np.float64)
    mean_a = np.nanmean(psi_a, axis=0)
    mean_b = np.nanmean(psi_b, axis=0)
    dpsi = mean_a - mean_b
    dpsi_med = np.nanmedian(psi_a, axis=0) - np.nanmedian(psi_b, axis=0)

    var_a = np.nanvar(psi_a, axis=0, ddof=1)
    var_b = np.nanvar(psi_b, axis=0, ddof=1)
    sa2 = var_a / cnt_a
    sb2 = var_b / cnt_b
    se2 = sa2 + sb2
    se = np.sqrt(np.maximum(se2, 0.0))

    denom_df = (sa2 * sa2) / np.maximum(cnt_a - 1.0, 1.0) + (sb2 * sb2) / np.maximum(cnt_b - 1.0, 1.0)
    df = np.where(denom_df > 1e-24, (se2 * se2) / np.maximum(denom_df, 1e-24), np.minimum(cnt_a, cnt_b) - 1.0)
    df = np.maximum(df, 1.0)

    nonzero_se = se > 1e-12
    perfect_switch = (~nonzero_se) & (np.abs(dpsi) > 1e-6)
    t_stat = np.zeros_like(dpsi)
    pval = np.ones_like(dpsi)
    if np.any(nonzero_se):
        t_stat[nonzero_se] = dpsi[nonzero_se] / se[nonzero_se]
        pval[nonzero_se] = 2.0 * stats.t.sf(np.abs(t_stat[nonzero_se]), df=df[nonzero_se])
    if np.any(perfect_switch):
        t_stat[perfect_switch] = np.sign(dpsi[perfect_switch]) * 1e3
        pval[perfect_switch] = np.maximum(np.power(2.0, 1.0 - np.minimum(cnt_a, cnt_b)[perfect_switch]), 1e-300)

    return {
        "idx_test": idx_test,
        "test_type": "donor_welch",
        "n_replicates": np.minimum(na[idx_test], nb[idx_test]).astype(np.int32),
        "psi_group": mean_a,
        "psi_ref": mean_b,
        "dpsi": dpsi,
        "dpsi_median": dpsi_med,
        "stat": t_stat,
        "pval": np.clip(pval, 1e-300, 1.0),
        "donor_concordance": np.full(len(idx_test), np.nan, dtype=np.float64),
        "valid_a_mask": ma,
        "valid_b_mask": mb,
    }


def _prepare_cell_welch_matrices(
    K: sp.csr_matrix,
    N: sp.csr_matrix,
    n_cap: Optional[float],
) -> Tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]:
    """Build strictly observed-entry sparse weight matrices (ZERO missing-value imputation)."""
    r_indptr, r_indices, k_vals, n_vals, n_cells, n_events = extract_observed_aligned(K, N, min_n=1e-6, n_cap=None)
    p_vals = np.clip(k_vals / np.maximum(n_vals, 1e-8), 0.0, 1.0)
    w_vals = np.minimum(n_vals, float(n_cap)) if n_cap is not None else n_vals.copy()

    shape = (n_cells, n_events)
    W = sp.csr_matrix((w_vals.astype(np.float64), r_indices, r_indptr), shape=shape)
    W2 = sp.csr_matrix(((w_vals * w_vals).astype(np.float64), r_indices, r_indptr), shape=shape)
    WP = sp.csr_matrix(((w_vals * p_vals).astype(np.float64), r_indices, r_indptr), shape=shape)
    WP2 = sp.csr_matrix(((w_vals * p_vals * p_vals).astype(np.float64), r_indices, r_indptr), shape=shape)
    return W, W2, WP, WP2


def _test_cell_welch(
    sw_a: np.ndarray,
    sw2_a: np.ndarray,
    swp_a: np.ndarray,
    swp2_a: np.ndarray,
    n_obs_a: np.ndarray,
    tot_n_a: np.ndarray,
    sw_b: np.ndarray,
    sw2_b: np.ndarray,
    swp_b: np.ndarray,
    swp2_b: np.ndarray,
    n_obs_b: np.ndarray,
    tot_n_b: np.ndarray,
    min_cells_per_group: int,
    min_reads_per_group: float,
    test_label: str = "cell_welch",
) -> Optional[Dict[str, np.ndarray]]:
    neff_a = np.where(sw2_a > 0, (sw_a * sw_a) / np.maximum(sw2_a, 1e-12), 0.0)
    neff_b = np.where(sw2_b > 0, (sw_b * sw_b) / np.maximum(sw2_b, 1e-12), 0.0)

    testable = (
        (n_obs_a >= int(min_cells_per_group))
        & (n_obs_b >= int(min_cells_per_group))
        & (neff_a >= 2.0)
        & (neff_b >= 2.0)
        & (tot_n_a >= float(min_reads_per_group))
        & (tot_n_b >= float(min_reads_per_group))
    )
    idx_test = np.where(testable)[0]
    if len(idx_test) == 0:
        return None

    swa, swpa, swp2a = sw_a[idx_test], swp_a[idx_test], swp2_a[idx_test]
    swb, swpb, swp2b = sw_b[idx_test], swp_b[idx_test], swp2_b[idx_test]
    nea, neb = neff_a[idx_test], neff_b[idx_test]
    noa, nob = n_obs_a[idx_test], n_obs_b[idx_test]

    mu_a = swpa / np.maximum(swa, 1e-12)
    mu_b = swpb / np.maximum(swb, 1e-12)
    dpsi = mu_a - mu_b

    # Unbiased reliability-weighted variance + Jeffreys binomial sampling floor
    # (prevents zero-variance overconfidence on small groups with PSI=0 or PSI=1)
    raw_va = np.maximum(swp2a / np.maximum(swa, 1e-12) - mu_a * mu_a, 0.0)
    raw_vb = np.maximum(swp2b / np.maximum(swb, 1e-12) - mu_b * mu_b, 0.0)
    va = raw_va * nea / np.maximum(nea - 1.0, 1.0)
    vb = raw_vb * neb / np.maximum(neb - 1.0, 1.0)

    p_jeff_a = (swpa + 0.5) / (swa + 1.0)
    p_jeff_b = (swpb + 0.5) / (swb + 1.0)
    v_floor_a = p_jeff_a * (1.0 - p_jeff_a) / np.maximum(swa / np.maximum(noa, 1.0), 1.0)
    v_floor_b = p_jeff_b * (1.0 - p_jeff_b) / np.maximum(swb / np.maximum(nob, 1.0), 1.0)

    va_eff = np.maximum(va, v_floor_a)
    vb_eff = np.maximum(vb, v_floor_b)

    sa2 = va_eff / nea
    sb2 = vb_eff / neb
    se2 = sa2 + sb2
    se = np.sqrt(np.maximum(se2, 1e-16))

    denom_df = (sa2 * sa2) / np.maximum(nea - 1.0, 1.0) + (sb2 * sb2) / np.maximum(neb - 1.0, 1.0)
    df = np.where(denom_df > 1e-24, (se2 * se2) / np.maximum(denom_df, 1e-24), np.minimum(nea, neb) - 1.0)
    df = np.maximum(df, 1.0)

    t_stat = dpsi / se
    pval = np.clip(2.0 * stats.t.sf(np.abs(t_stat), df=df), 1e-300, 1.0)

    return {
        "idx_test": idx_test,
        "test_type": test_label,
        "n_replicates": noa.astype(np.int32),
        "psi_group": mu_a,
        "psi_ref": mu_b,
        "dpsi": dpsi,
        "dpsi_median": dpsi,
        "stat": t_stat,
        "pval": pval,
        "donor_concordance": np.full(len(idx_test), np.nan, dtype=np.float64),
    }


def find_splice_markers(
    adata: ad.AnnData,
    group_key: str,
    donor_key: Optional[str] = None,
    groups: Optional[Sequence[str]] = None,
    reference: str | Sequence[str] = "rest",
    method: str = "auto",
    fallback_rare_groups: bool = False,
    min_reads_per_donor: float = 10.0,
    min_donors: int = 5,
    min_cells_per_group: int = 3,
    min_reads_per_group: float = 10.0,
    n_cap: Optional[float] = 10.0,
    min_abs_dpsi: float = 0.10,
    max_fdr: float = 0.05,
    min_donor_concordance: float = 0.70,
    direction: str = "both",
    deduplicate_lsv: bool = True,
    lsv_col: Optional[str] = None,
    top_n: Optional[int] = None,
    sort_by: str = "score",
    host_expr: Optional[sp.spmatrix] = None,
    host_gene_names: Optional[Sequence[str]] = None,
    event_host_gene_idx: Optional[np.ndarray] = None,
    gene_col: str = "gene_name",
    library_size: Optional[np.ndarray] = None,
    max_abs_host_log2fc: float = 1.0,
    pure_only: bool = False,
    min_specificity_dpsi: float = 0.10,
    k_layer: str = DEFAULT_K_LAYER,
    n_layer: str = DEFAULT_N_LAYER,
    key_added: Optional[str] = "splice_markers",
) -> pd.DataFrame:
    """Detect top differentiating splice sites (markers) across cell types or clusters.

    Parameters
    ----------
    adata
        Splicing :class:`anndata.AnnData` with sparse layers ``K`` and ``N``.
    group_key
        Column in ``adata.obs`` defining cell types or splicing clusters (e.g., ``"pfc_celltype"``,
        ``"leiden"``, or ``"diagnosis"``).
    donor_key
        Optional column in ``adata.obs`` identifying biological replicate donors. Strongly
        recommended for multi-donor cohorts to prevent cell-level pseudoreplication.
    groups
        Subset of group labels to test. Defaults to all non-null groups in ``group_key``.
    reference
        Comparison baseline:
        - ``"rest"`` *(default)*: One-vs-Rest for every group in ``groups``.
        - ``"pairwise"``: All unordered pairs ``(g1, g2)`` among ``groups``.
        - ``"<group_name>"`` or sequence of group names: compare every other group against
          this explicit reference.
    method
        Statistical inference engine:
        - ``"auto"`` *(default)*: Uses ``"donor_paired"`` when ``donor_key`` is provided and
          groups share ``>= min_donors`` donors; automatically uses ``"donor_welch"`` for
          donor-disjoint contrasts (e.g., case vs. control); uses ``"cell_welch"`` when
          ``donor_key`` is ``None``.
        - ``"donor_paired"``: Strict within-donor paired pseudobulk t-test.
        - ``"donor_welch"``: Unpaired two-sample Welch t-test on donor pseudobulks.
        - ``"cell_welch"``: Strictly observed-only (``n > 0``, zero imputation), coverage-capped,
          overdispersion-aware weighted cell Welch t-test.
    fallback_rare_groups
        When ``donor_key`` is provided, optionally fall back to ``"cell_welch"`` (explicitly
        labeled ``test_type="cell_welch_rare_fallback"``) for ultra-rare cell types that appear
        in fewer than ``min_donors`` donors (e.g., Layer 5 ET or CHODL interneurons). Defaults
        to ``False`` to enforce strict donor-level replication.
    min_reads_per_donor
        Minimum LSV total reads per donor in each group for donor-level tests (default ``10.0``).
    min_donors
        Minimum paired donors (or donors per group for ``donor_welch``) required to test an
        event (default ``5``).
    min_cells_per_group
        Minimum cells with ``n > 0`` required in cell-level tests and specificity estimation.
    min_reads_per_group
        Minimum total LSV reads required in a group for cell-level tests and specificity estimation.
    n_cap
        Per-cell coverage cap for ``cell_welch`` weighting (default ``10.0``).
    min_abs_dpsi
        Minimum ``|dpsi|`` threshold for retained markers (set ``0.0`` for full unfiltered results).
    max_fdr
        Maximum Benjamini-Hochberg FDR threshold (set ``1.0`` for full unfiltered results).
    min_donor_concordance
        Minimum fraction of paired donors agreeing on the sign of ``dpsi`` (applied only to
        ``donor_paired`` tests; set ``0.0`` to disable).
    direction
        ``"both"`` *(default)*, ``"up"`` (``dpsi > 0``), or ``"down"`` (``dpsi < 0``).
    deduplicate_lsv
        When ``True`` *(default)* and an LSV cluster column (``cluster_id`` or ``lsv_id``) is
        present, keeps only the single top-ranked junction per LSV per contrast so multi-way
        clusters do not duplicate hits.
    lsv_col
        Explicit LSV cluster column name in ``adata.var`` (auto-detected if ``None``).
    top_n
        Optional maximum number of top markers to return per contrast.
    sort_by
        Ranking metric: ``"score"`` *(default, signed pi-value ``dpsi * -log10(pval)``)*,
        ``"abs_dpsi"``, ``"fdr"``, ``"stat"``, or ``"specificity"``.
    host_expr
        Optional sparse ``n_obs x n_genes`` host-gene expression count matrix to guard against
        expression-confounded markers and annotate ``host_log2fc`` and ``is_pure_splicing_marker``.
    host_gene_names
        Gene names aligned to columns of ``host_expr`` (used if ``event_host_gene_idx`` is None).
    event_host_gene_idx
        Integer array of length ``adata.n_vars`` mapping each splicing event to a column in
        ``host_expr`` (``-1`` if unmapped).
    gene_col
        Column in ``adata.var`` containing host gene symbols (default ``"gene_name"``).
    library_size
        Optional per-cell total expression count vector for CPM normalization of ``host_expr``.
    max_abs_host_log2fc
        Maximum ``|host_log2fc|`` to classify a marker as ``is_pure_splicing_marker`` (default ``1.0``).
    pure_only
        If ``True``, return only pure co-expressed splicing markers (``|host_log2fc| < max_abs_host_log2fc``).
    min_specificity_dpsi
        Minimum margin ``|dpsi_vs_closest|`` over the second-closest cell type to flag
        ``is_group_specific = True`` (default ``0.10``).
    key_added
        If not ``None``, stores results and parameters in ``adata.uns[key_added]``.

    Returns
    -------
    pd.DataFrame
        Tidy DataFrame of differentiating splice sites ranked within each contrast.
    """
    valid_methods = {"auto", "donor_paired", "donor_welch", "cell_welch"}
    if method not in valid_methods:
        raise ValueError(f"method must be one of {sorted(valid_methods)}, got '{method}'.")
    if direction not in {"both", "up", "down"}:
        raise ValueError(f"direction must be 'both', 'up', or 'down', got '{direction}'.")
    if sort_by not in {"score", "abs_dpsi", "fdr", "stat", "specificity"}:
        raise ValueError(f"sort_by must be one of score/abs_dpsi/fdr/stat/specificity, got '{sort_by}'.")
    if group_key not in adata.obs.columns:
        raise KeyError(f"group_key '{group_key}' not found in adata.obs.")
    if donor_key is not None and donor_key not in adata.obs.columns:
        raise KeyError(f"donor_key '{donor_key}' not found in adata.obs.")
    if method in {"donor_paired", "donor_welch"} and donor_key is None:
        raise ValueError(f"method='{method}' requires donor_key to be provided.")

    K, N = get_kn_layers(adata, k_layer=k_layer, n_layer=n_layer)
    n_obs, n_events = K.shape

    # Observed binary mask (strictly n > 0)
    obs_mat = N.copy()
    obs_mat.data = (obs_mat.data > 0).astype(np.float32)
    obs_mat.eliminate_zeros()

    raw_grp = adata.obs[group_key]
    valid_cell = pd.notna(raw_grp).to_numpy()
    if donor_key is not None:
        valid_cell = valid_cell & pd.notna(adata.obs[donor_key]).to_numpy()

    grp_str = raw_grp.astype(str).to_numpy()
    if isinstance(raw_grp.dtype, pd.CategoricalDtype):
        all_groups = [str(c) for c in raw_grp.cat.categories if np.any(valid_cell & (grp_str == str(c)))]
    else:
        all_groups = sorted(np.unique(grp_str[valid_cell]).tolist())

    if len(all_groups) < 2:
        raise ValueError(f"Need at least 2 non-empty groups in '{group_key}', found {all_groups}.")

    if groups is None:
        target_groups = list(all_groups)
    else:
        target_groups = [str(g) for g in groups]
        missing_g = [g for g in target_groups if g not in set(all_groups)]
        if missing_g:
            raise ValueError(f"Requested groups not found in '{group_key}': {missing_g}")

    # Build contrast list: (group_label, ref_label, mask_a, mask_b)
    contrasts: List[Tuple[str, str, np.ndarray, np.ndarray, bool]] = []
    if isinstance(reference, str) and reference == "rest":
        for g in target_groups:
            ma = valid_cell & (grp_str == g)
            mb = valid_cell & (grp_str != g)
            contrasts.append((g, "rest", ma, mb, True))
    elif isinstance(reference, str) and reference == "pairwise":
        if len(target_groups) < 2:
            raise ValueError("reference='pairwise' requires at least 2 groups.")
        for i in range(len(target_groups)):
            for j in range(i + 1, len(target_groups)):
                g1, g2 = target_groups[i], target_groups[j]
                contrasts.append((g1, g2, valid_cell & (grp_str == g1), valid_cell & (grp_str == g2), False))
    elif isinstance(reference, str):
        if reference not in set(all_groups):
            raise ValueError(f"reference group '{reference}' not found in '{group_key}'.")
        mb_ref = valid_cell & (grp_str == reference)
        for g in target_groups:
            if g == reference:
                continue
            contrasts.append((g, reference, valid_cell & (grp_str == g), mb_ref, False))
    else:
        ref_list = [str(r) for r in reference]
        missing_r = [r for r in ref_list if r not in set(all_groups)]
        if missing_r:
            raise ValueError(f"reference groups not found in '{group_key}': {missing_r}")
        ref_set = set(ref_list)
        ref_label = "+".join(ref_list)
        mb_ref = valid_cell & np.isin(grp_str, ref_list)
        for g in target_groups:
            if g in ref_set:
                continue
            contrasts.append((g, ref_label, valid_cell & (grp_str == g), mb_ref, False))

    # Precompute all-group pooled counts and observed cell counts (for specificity + coverage transparency)
    g_to_i = {g: i for i, g in enumerate(all_groups)}
    n_all_g = len(all_groups)
    valid_idx = np.where(valid_cell)[0]
    g_codes_valid = np.array([g_to_i[grp_str[i]] for i in valid_idx], dtype=np.int32)
    M_all = sp.csr_matrix(
        (np.ones(len(valid_idx), dtype=np.float32), (g_codes_valid, valid_idx)),
        shape=(n_all_g, n_obs),
    )
    G_K = (M_all @ K).toarray().astype(np.float64)
    G_N = (M_all @ N).toarray().astype(np.float64)
    G_obs = (M_all @ obs_mat).toarray().astype(np.int32)
    G_size = np.bincount(g_codes_valid, minlength=n_all_g).astype(np.int32)
    G_valid_psi = (G_N >= float(min_reads_per_group)) & (G_obs >= int(min_cells_per_group))
    G_psi = np.where(G_valid_psi, G_K / np.maximum(G_N, 1e-8), np.nan)

    tot_K_all = G_K.sum(axis=0)
    tot_N_all = G_N.sum(axis=0)
    tot_obs_all = G_obs.sum(axis=0)
    tot_cells_all = int(np.sum(G_size))

    # Donor setup if donor_key is provided
    use_donor_engine = donor_key is not None and method != "cell_welch"
    d_codes: Optional[np.ndarray] = None
    n_don = 0
    K_tot_don: Optional[np.ndarray] = None
    N_tot_don: Optional[np.ndarray] = None
    if use_donor_engine:
        don_vals = adata.obs[donor_key].astype(str).to_numpy()
        donors = np.unique(don_vals[valid_cell])
        n_don = len(donors)
        d_to_i = {d: i for i, d in enumerate(donors)}
        d_codes = np.array([d_to_i.get(d, -1) for d in don_vals], dtype=np.int32)
        if any(is_rest for _, _, _, _, is_rest in contrasts):
            G_tot = _donor_indicator(valid_cell, d_codes, n_don, n_obs)
            K_tot_don = (G_tot @ K).toarray().astype(np.float64)
            N_tot_don = (G_tot @ N).toarray().astype(np.float64)

    # Lazily prepare cell-level observed-only Welch matrices only if needed
    cell_mats: Optional[Tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]] = None
    cell_tots: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None

    def _get_cell_mats():
        nonlocal cell_mats, cell_tots
        if cell_mats is None:
            cell_mats = _prepare_cell_welch_matrices(K, N, n_cap=n_cap)
            W, W2, WP, WP2 = cell_mats
            v_vec = sp.csr_matrix(
                (np.ones(len(valid_idx), dtype=np.float64), (np.zeros(len(valid_idx), dtype=np.int32), valid_idx)),
                shape=(1, n_obs),
            )
            cell_tots = (
                (v_vec @ W).toarray().ravel(),
                (v_vec @ W2).toarray().ravel(),
                (v_vec @ WP).toarray().ravel(),
                (v_vec @ WP2).toarray().ravel(),
            )
        return cell_mats, cell_tots

    # Optional host-gene expression setup
    h_idx = _resolve_host_gene_idx(adata, host_expr, host_gene_names, event_host_gene_idx, gene_col)
    if pure_only and host_expr is None and "host_expr_max_abs_lfc" not in adata.var.columns:
        raise ValueError(
            "pure_only=True requires host_expr (or pre-computed adata.var['host_expr_max_abs_lfc'] "
            "from sc_psi_clust.pp.annotate_host_gene_confounders)."
        )

    X_host: Optional[sp.csr_matrix] = None
    lib_host: Optional[np.ndarray] = None
    X_tot_don: Optional[np.ndarray] = None
    lib_tot_don: Optional[np.ndarray] = None
    if host_expr is not None:
        X_host = host_expr.tocsr().astype(np.float32)
        if X_host.shape[0] != n_obs:
            raise ValueError(f"host_expr rows ({X_host.shape[0]}) != adata.n_obs ({n_obs})")
        lib_host = (
            np.asarray(X_host.sum(axis=1)).ravel().astype(np.float64)
            if library_size is None
            else np.asarray(library_size, dtype=np.float64)
        )
        if use_donor_engine and any(is_rest for _, _, _, _, is_rest in contrasts):
            assert d_codes is not None
            G_tot = _donor_indicator(valid_cell, d_codes, n_don, n_obs)
            X_tot_don = (G_tot @ X_host).toarray().astype(np.float64)
            lib_tot_don = np.bincount(d_codes[valid_idx], weights=lib_host[valid_idx], minlength=n_don).astype(np.float64)

    # Detect LSV cluster column for deduplication
    eff_lsv_col = lsv_col
    if eff_lsv_col is None:
        for cand in ("cluster_id", "lsv_id"):
            if cand in adata.var.columns:
                eff_lsv_col = cand
                break
    elif eff_lsv_col not in adata.var.columns:
        raise KeyError(f"lsv_col '{eff_lsv_col}' not found in adata.var.")

    meta_cols_keep = [
        c
        for c in (
            "gene_name",
            "gene_id",
            "cluster_id",
            "lsv_id",
            "chrom",
            "start",
            "end",
            "strand",
            "is_annotated",
            "focal_n_juncs",
            "host_expr_r2",
            "host_expr_max_abs_lfc",
        )
        if c in adata.var.columns
    ]

    all_tables: List[pd.DataFrame] = []

    for g_label, ref_label, mask_a, mask_b, is_rest in contrasts:
        n_cells_a = int(np.sum(mask_a))
        n_cells_b = int(np.sum(mask_b))
        if n_cells_a < int(min_cells_per_group) or n_cells_b < int(min_cells_per_group):
            continue

        # Coverage & pooled PSI stats for this contrast
        gi = g_to_i[g_label]
        k_a_tot = G_K[gi]
        n_a_tot = G_N[gi]
        obs_a = G_obs[gi]
        if is_rest:
            k_b_tot = tot_K_all - k_a_tot
            n_b_tot = tot_N_all - n_a_tot
            obs_b = tot_obs_all - obs_a
        elif ref_label in g_to_i:
            ri = g_to_i[ref_label]
            k_b_tot = G_K[ri]
            n_b_tot = G_N[ri]
            obs_b = G_obs[ri]
        else:
            idx_b = np.where(mask_b)[0]
            vb_row = sp.csr_matrix(
                (np.ones(len(idx_b), dtype=np.float32), (np.zeros(len(idx_b), dtype=np.int32), idx_b)),
                shape=(1, n_obs),
            )
            k_b_tot = (vb_row @ K).toarray().ravel().astype(np.float64)
            n_b_tot = (vb_row @ N).toarray().ravel().astype(np.float64)
            obs_b = (vb_row @ obs_mat).toarray().ravel().astype(np.int32)

        res: Optional[Dict[str, np.ndarray]] = None

        if use_donor_engine:
            assert d_codes is not None
            don_a = set(np.unique(d_codes[mask_a]).tolist())
            don_b = set(np.unique(d_codes[mask_b]).tolist())
            n_shared = len(don_a & don_b)

            # Choose donor_paired vs donor_welch
            chosen_donor_mode: Optional[str] = None
            if method == "donor_paired":
                chosen_donor_mode = "donor_paired"
            elif method == "donor_welch":
                chosen_donor_mode = "donor_welch"
            else:  # method == "auto"
                if n_shared >= int(min_donors):
                    chosen_donor_mode = "donor_paired"
                elif len(don_a) >= int(min_donors) and len(don_b) >= int(min_donors):
                    chosen_donor_mode = "donor_welch"
                else:
                    chosen_donor_mode = None

            if chosen_donor_mode is not None:
                Ga = _donor_indicator(mask_a, d_codes, n_don, n_obs)
                Ka_d = (Ga @ K).toarray().astype(np.float64)
                Na_d = (Ga @ N).toarray().astype(np.float64)
                if is_rest:
                    assert K_tot_don is not None and N_tot_don is not None
                    Kb_d = K_tot_don - Ka_d
                    Nb_d = N_tot_don - Na_d
                else:
                    Gb = _donor_indicator(mask_b, d_codes, n_don, n_obs)
                    Kb_d = (Gb @ K).toarray().astype(np.float64)
                    Nb_d = (Gb @ N).toarray().astype(np.float64)

                if chosen_donor_mode == "donor_paired":
                    res = _test_donor_paired(Ka_d, Na_d, Kb_d, Nb_d, min_reads_per_donor, min_donors)
                else:
                    res = _test_donor_welch(Ka_d, Na_d, Kb_d, Nb_d, min_reads_per_donor, min_donors)

            if res is None and fallback_rare_groups:
                (W, W2, WP, WP2), (tw, tw2, twp, twp2) = _get_cell_mats()
                idx_a = np.where(mask_a)[0]
                va_row = sp.csr_matrix(
                    (np.ones(len(idx_a), dtype=np.float64), (np.zeros(len(idx_a), dtype=np.int32), idx_a)),
                    shape=(1, n_obs),
                )
                swa = (va_row @ W).toarray().ravel()
                sw2a = (va_row @ W2).toarray().ravel()
                swpa = (va_row @ WP).toarray().ravel()
                swp2a = (va_row @ WP2).toarray().ravel()
                if is_rest:
                    swb, sw2b, swpb, swp2b = tw - swa, tw2 - sw2a, twp - swpa, twp2 - swp2a
                else:
                    idx_b = np.where(mask_b)[0]
                    vb_row = sp.csr_matrix(
                        (np.ones(len(idx_b), dtype=np.float64), (np.zeros(len(idx_b), dtype=np.int32), idx_b)),
                        shape=(1, n_obs),
                    )
                    swb = (vb_row @ W).toarray().ravel()
                    sw2b = (vb_row @ W2).toarray().ravel()
                    swpb = (vb_row @ WP).toarray().ravel()
                    swp2b = (vb_row @ WP2).toarray().ravel()
                res = _test_cell_welch(
                    swa, sw2a, swpa, swp2a, obs_a, n_a_tot,
                    swb, sw2b, swpb, swp2b, obs_b, n_b_tot,
                    min_cells_per_group=min_cells_per_group,
                    min_reads_per_group=min_reads_per_group,
                    test_label="cell_welch_rare_fallback",
                )
        else:
            (W, W2, WP, WP2), (tw, tw2, twp, twp2) = _get_cell_mats()
            idx_a = np.where(mask_a)[0]
            va_row = sp.csr_matrix(
                (np.ones(len(idx_a), dtype=np.float64), (np.zeros(len(idx_a), dtype=np.int32), idx_a)),
                shape=(1, n_obs),
            )
            swa = (va_row @ W).toarray().ravel()
            sw2a = (va_row @ W2).toarray().ravel()
            swpa = (va_row @ WP).toarray().ravel()
            swp2a = (va_row @ WP2).toarray().ravel()
            if is_rest:
                swb, sw2b, swpb, swp2b = tw - swa, tw2 - sw2a, twp - swpa, twp2 - swp2a
            else:
                idx_b = np.where(mask_b)[0]
                vb_row = sp.csr_matrix(
                    (np.ones(len(idx_b), dtype=np.float64), (np.zeros(len(idx_b), dtype=np.int32), idx_b)),
                    shape=(1, n_obs),
                )
                swb = (vb_row @ W).toarray().ravel()
                sw2b = (vb_row @ W2).toarray().ravel()
                swpb = (vb_row @ WP).toarray().ravel()
                swp2b = (vb_row @ WP2).toarray().ravel()
            res = _test_cell_welch(
                swa, sw2a, swpa, swp2a, obs_a, n_a_tot,
                swb, sw2b, swpb, swp2b, obs_b, n_b_tot,
                min_cells_per_group=min_cells_per_group,
                min_reads_per_group=min_reads_per_group,
                test_label="cell_welch",
            )

        if res is None:
            continue

        idx_test = res["idx_test"]
        fdr = _bh_fdr(res["pval"])
        dpsi = res["dpsi"]
        score = dpsi * (-np.log10(np.clip(res["pval"], 1e-50, 1.0)))

        psi_a_pool = k_a_tot[idx_test] / np.maximum(n_a_tot[idx_test], 1e-8)
        psi_b_pool = k_b_tot[idx_test] / np.maximum(n_b_tot[idx_test], 1e-8)
        dpsi_pooled = psi_a_pool - psi_b_pool

        # Cell-type specificity margin across all well-covered groups
        other_mask = np.ones(n_all_g, dtype=bool)
        other_mask[gi] = False
        other_groups = [all_groups[k] for k in range(n_all_g) if k != gi]
        G_other = G_psi[other_mask][:, idx_test]  # (n_all_g - 1, n_test)
        g_self_psi = G_psi[gi, idx_test]

        n_test = len(idx_test)
        closest_grp = np.full(n_test, "", dtype=object)
        closest_psi = np.full(n_test, np.nan, dtype=np.float64)
        dpsi_vs_closest = np.full(n_test, np.nan, dtype=np.float64)

        if G_other.shape[0] > 0:
            has_other = np.any(np.isfinite(G_other), axis=0) & np.isfinite(g_self_psi)
            if np.any(has_other):
                up_mask = has_other & (dpsi >= 0.0)
                dn_mask = has_other & (dpsi < 0.0)
                if np.any(up_mask):
                    sub = np.where(np.isfinite(G_other[:, up_mask]), G_other[:, up_mask], -np.inf)
                    best_i = np.argmax(sub, axis=0)
                    best_v = sub[best_i, np.arange(sub.shape[1])]
                    closest_grp[up_mask] = [other_groups[int(k)] for k in best_i]
                    closest_psi[up_mask] = best_v
                    dpsi_vs_closest[up_mask] = g_self_psi[up_mask] - best_v
                if np.any(dn_mask):
                    sub = np.where(np.isfinite(G_other[:, dn_mask]), G_other[:, dn_mask], np.inf)
                    best_i = np.argmin(sub, axis=0)
                    best_v = sub[best_i, np.arange(sub.shape[1])]
                    closest_grp[dn_mask] = [other_groups[int(k)] for k in best_i]
                    closest_psi[dn_mask] = best_v
                    dpsi_vs_closest[dn_mask] = g_self_psi[dn_mask] - best_v

        is_specific = (
            np.isfinite(dpsi_vs_closest)
            & (np.sign(dpsi) == np.sign(dpsi_vs_closest))
            & (np.abs(dpsi_vs_closest) >= float(min_specificity_dpsi))
        )

        df = pd.DataFrame(
            {
                "group": g_label,
                "reference": ref_label,
                "event_id": adata.var_names[idx_test].astype(str),
                "test_type": res["test_type"],
                "n_replicates": res["n_replicates"],
                "psi_group": res["psi_group"],
                "psi_ref": res["psi_ref"],
                "dpsi": dpsi,
                "dpsi_median": res["dpsi_median"],
                "dpsi_pooled": dpsi_pooled,
                "stat": res["stat"],
                "pval": res["pval"],
                "fdr_bh": fdr,
                "score": score,
                "donor_concordance": res["donor_concordance"],
                "n_cells_obs_group": obs_a[idx_test].astype(np.int32),
                "pct_cells_obs_group": obs_a[idx_test].astype(np.float64) / max(n_cells_a, 1),
                "n_cells_obs_ref": obs_b[idx_test].astype(np.int32),
                "pct_cells_obs_ref": obs_b[idx_test].astype(np.float64) / max(n_cells_b, 1),
                "total_reads_group": n_a_tot[idx_test].astype(np.float64),
                "total_reads_ref": n_b_tot[idx_test].astype(np.float64),
                "second_closest_group": closest_grp.astype(str),
                "psi_closest": closest_psi,
                "dpsi_vs_closest": dpsi_vs_closest,
                "is_group_specific": is_specific,
            }
        )

        for mc in meta_cols_keep:
            df[mc] = adata.var[mc].to_numpy()[idx_test]

        # Optional matched host-gene expression log2FC guard
        if X_host is not None and h_idx is not None:
            assert lib_host is not None
            h_sub = h_idx[idx_test]
            host_lfc = np.full(len(idx_test), np.nan, dtype=np.float64)
            ok_h = h_sub >= 0
            if np.any(ok_h):
                hi = h_sub[ok_h]
                if res["test_type"] == "donor_paired":
                    assert d_codes is not None
                    idx_a = np.where(mask_a)[0]
                    Ga = _donor_indicator(mask_a, d_codes, n_don, n_obs)
                    Xa = (Ga @ X_host).toarray().astype(np.float64)
                    la = np.bincount(d_codes[idx_a], weights=lib_host[idx_a], minlength=n_don).astype(np.float64)
                    if is_rest and X_tot_don is not None and lib_tot_don is not None:
                        Xb = X_tot_don - Xa
                        lb = lib_tot_don - la
                    else:
                        idx_b = np.where(mask_b)[0]
                        Gb = _donor_indicator(mask_b, d_codes, n_don, n_obs)
                        Xb = (Gb @ X_host).toarray().astype(np.float64)
                        lb = np.bincount(d_codes[idx_b], weights=lib_host[idx_b], minlength=n_don).astype(np.float64)
                    cpm_a = 1e6 * Xa[:, hi] / np.maximum(la[:, None], 1.0)
                    cpm_b = 1e6 * Xb[:, hi] / np.maximum(lb[:, None], 1.0)
                    lfc_mat = np.log2((cpm_a + 1.0) / (cpm_b + 1.0))
                    p_sub = res["paired_mask"][:, ok_h]
                    host_lfc[ok_h] = np.nanmean(np.where(p_sub, lfc_mat, np.nan), axis=0)
                else:
                    # Pooled CPM log2FC across group_a vs group_b
                    idx_a = np.where(mask_a)[0]
                    idx_b = np.where(mask_b)[0]
                    ca = np.asarray(X_host[idx_a].sum(axis=0)).ravel().astype(np.float64)[hi]
                    cb = np.asarray(X_host[idx_b].sum(axis=0)).ravel().astype(np.float64)[hi]
                    la_sum = max(float(lib_host[idx_a].sum()), 1.0)
                    lb_sum = max(float(lib_host[idx_b].sum()), 1.0)
                    host_lfc[ok_h] = np.log2((1e6 * ca / la_sum + 1.0) / (1e6 * cb / lb_sum + 1.0))

            df["host_log2fc"] = host_lfc
            concord_ok = (
                (df["donor_concordance"] >= float(min_donor_concordance))
                if res["test_type"] == "donor_paired"
                else True
            )
            df["is_pure_splicing_marker"] = (
                (df["fdr_bh"] <= float(max_fdr))
                & (df["dpsi"].abs() >= float(min_abs_dpsi))
                & concord_ok
                & (df["host_log2fc"].abs() < float(max_abs_host_log2fc))
            )
        elif "host_expr_max_abs_lfc" in df.columns:
            concord_ok = (
                (df["donor_concordance"] >= float(min_donor_concordance))
                if res["test_type"] == "donor_paired"
                else True
            )
            df["is_pure_splicing_marker"] = (
                (df["fdr_bh"] <= float(max_fdr))
                & (df["dpsi"].abs() >= float(min_abs_dpsi))
                & concord_ok
                & (df["host_expr_max_abs_lfc"].abs() < float(max_abs_host_log2fc))
            )

        # Threshold filtering
        keep = (df["fdr_bh"] <= float(max_fdr)) & (df["dpsi"].abs() >= float(min_abs_dpsi))
        if res["test_type"] == "donor_paired" and min_donor_concordance > 0:
            keep = keep & (df["donor_concordance"] >= float(min_donor_concordance))
        if direction == "up":
            keep = keep & (df["dpsi"] > 0.0)
        elif direction == "down":
            keep = keep & (df["dpsi"] < 0.0)
        if pure_only and "is_pure_splicing_marker" in df.columns:
            keep = keep & df["is_pure_splicing_marker"].fillna(False)

        df = df.loc[keep].copy()
        if len(df) == 0:
            continue

        # Sort within contrast
        if sort_by == "score":
            df["_sort1"] = -df["score"].abs()
            df["_sort2"] = df["pval"]
        elif sort_by == "abs_dpsi":
            df["_sort1"] = -df["dpsi"].abs()
            df["_sort2"] = df["pval"]
        elif sort_by == "fdr":
            df["_sort1"] = df["fdr_bh"]
            df["_sort2"] = -df["dpsi"].abs()
        elif sort_by == "stat":
            df["_sort1"] = -df["stat"].abs()
            df["_sort2"] = -df["dpsi"].abs()
        else:  # specificity: prioritize extreme, uniquely specific cell-type switches
            signed_margin = np.where(df["dpsi"].to_numpy() >= 0.0, df["dpsi_vs_closest"].to_numpy(), -df["dpsi_vs_closest"].to_numpy())
            signed_margin = np.where(np.isfinite(signed_margin), signed_margin, -1.0)
            df["_sort1"] = -signed_margin
            df["_sort2"] = -df["score"].abs()

        df = df.sort_values(["_sort1", "_sort2"], ascending=[True, True]).drop(columns=["_sort1", "_sort2"])

        # LSV deduplication: keep top junction per LSV cluster per contrast
        if eff_lsv_col is not None and eff_lsv_col in df.columns:
            is_top_lsv = ~df[eff_lsv_col].astype(str).duplicated(keep="first")
            df["is_lsv_top"] = is_top_lsv.to_numpy()
            if deduplicate_lsv:
                df = df.loc[df["is_lsv_top"]].copy()
        else:
            df["is_lsv_top"] = True

        df = _build_coord_and_label(df)
        df["rank"] = np.arange(1, len(df) + 1, dtype=np.int32)
        if top_n is not None:
            df = df.iloc[: int(top_n)].copy()

        all_tables.append(df)

    if len(all_tables) == 0:
        out = pd.DataFrame(
            columns=[
                "group", "reference", "rank", "event_id", "marker_label", "coord",
                "test_type", "n_replicates", "psi_group", "psi_ref", "dpsi", "dpsi_median",
                "dpsi_pooled", "stat", "pval", "fdr_bh", "score", "donor_concordance",
                "n_cells_obs_group", "pct_cells_obs_group", "n_cells_obs_ref", "pct_cells_obs_ref",
                "total_reads_group", "total_reads_ref", "second_closest_group", "psi_closest",
                "dpsi_vs_closest", "is_group_specific", "is_lsv_top",
            ]
        )
    else:
        out = pd.concat(all_tables, ignore_index=True)
        # Clean, intuitive leading column order
        lead = [
            c
            for c in (
                "group", "reference", "rank", "event_id", "gene_name", "marker_label", "coord",
                "dpsi", "psi_group", "psi_ref", "fdr_bh", "pval", "score", "stat",
                "donor_concordance", "test_type", "n_replicates",
                "second_closest_group", "psi_closest", "dpsi_vs_closest", "is_group_specific",
                "host_log2fc", "is_pure_splicing_marker",
            )
            if c in out.columns
        ]
        rest_cols = [c for c in out.columns if c not in lead]
        out = out[lead + rest_cols]

    if key_added is not None:
        # Store HDF5-safe table & params in adata.uns[key_added]
        safe_tbl = out.copy()
        for col in safe_tbl.columns:
            if not pd.api.types.is_numeric_dtype(safe_tbl[col]) and not pd.api.types.is_bool_dtype(safe_tbl[col]):
                safe_tbl[col] = safe_tbl[col].astype("object").fillna("").astype(str)
        adata.uns[key_added] = {
            "params": {
                "group_key": str(group_key),
                "donor_key": "" if donor_key is None else str(donor_key),
                "reference": reference if isinstance(reference, str) else "+".join(map(str, reference)),
                "method": str(method),
                "min_reads_per_donor": float(min_reads_per_donor),
                "min_donors": int(min_donors),
                "min_abs_dpsi": float(min_abs_dpsi),
                "max_fdr": float(max_fdr),
                "deduplicate_lsv": bool(deduplicate_lsv),
                "sort_by": str(sort_by),
                "n_total_cells": int(tot_cells_all),
                "n_markers": int(len(safe_tbl)),
            },
            "markers": safe_tbl,
        }

    return out


def get_splice_markers(
    adata: ad.AnnData,
    key: str = "splice_markers",
    group: Optional[str | Sequence[str]] = None,
    top_n: Optional[int] = None,
    pure_only: bool = False,
    specific_only: bool = False,
) -> pd.DataFrame:
    """Retrieve and optionally filter stored splice markers from ``adata.uns[key]``."""
    if key not in adata.uns or "markers" not in adata.uns[key]:
        raise KeyError(f"Splice markers not found in adata.uns['{key}']; run sc_psi_clust.tl.find_splice_markers first.")
    df = adata.uns[key]["markers"].copy()
    if group is not None:
        gset = {group} if isinstance(group, str) else set(map(str, group))
        df = df.loc[df["group"].astype(str).isin(gset)].copy()
    if pure_only:
        if "is_pure_splicing_marker" not in df.columns:
            raise KeyError("is_pure_splicing_marker column missing; pass host_expr to find_splice_markers.")
        df = df.loc[df["is_pure_splicing_marker"].fillna(False)].copy()
    if specific_only and "is_group_specific" in df.columns:
        df = df.loc[df["is_group_specific"].fillna(False)].copy()
    if top_n is not None and len(df) > 0:
        df = df.groupby(["group", "reference"], sort=False, group_keys=False).head(int(top_n)).copy()
    return df.reset_index(drop=True)
