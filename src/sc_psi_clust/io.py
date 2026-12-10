"""Input/Output bindings for sc-psi-clust.

Provides fast, harmonized loaders and writers across single-cell splicing formats:

1. **Fast STARsolo SJ/raw loader** (:func:`read_starsolo_sj`) — chunked C-engine parser
   for ``barcodes.tsv``, ``features.tsv``, and ``matrix.mtx`` (~30-60x faster than Python
   line-by-line streaming).
2. **Smart-seq3xpress multi-source combiner & LSV builder** (:func:`from_starsolo`,
   :func:`build_intron_clusters_lsv`, :func:`parse_gtf_exons`) — LeafCutter-style
   iteratively pruned alternative intron clusters + focal mutually-exclusive LSVs
   (both focal binary and full multi-junction representations) with optional internal-read
   paired-end mate deflation + PCR-free UMI merging.
3. **Generic AnnData / MatrixMarket / Bundle I/O** (:func:`from_kn`, :func:`from_anndata`,
   :func:`read_h5ad`, :func:`write_h5ad`, :func:`from_processed_bundle`).
"""

from __future__ import annotations

import bisect
import gzip
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._data import (
    DEFAULT_K_LAYER,
    DEFAULT_N_LAYER,
    ensure_csr_float32,
    make_splicing_anndata,
    validate_kn,
)


# ---------------------------------------------------------------------------
# 1. Generic (K, N) / AnnData / Bundle I/O
# ---------------------------------------------------------------------------

def from_kn(
    K: sp.spmatrix | np.ndarray,
    N: sp.spmatrix | np.ndarray,
    obs: Optional[pd.DataFrame] = None,
    var: Optional[pd.DataFrame] = None,
    k_layer: str = DEFAULT_K_LAYER,
    n_layer: str = DEFAULT_N_LAYER,
    validate: bool = True,
) -> ad.AnnData:
    """Build a validated splicing :class:`anndata.AnnData` from sparse/dense ``(K, N)`` matrices."""
    return make_splicing_anndata(
        K=K, N=N, obs=obs, var=var, k_layer=k_layer, n_layer=n_layer, validate=validate
    )


def from_anndata(
    adata: ad.AnnData,
    k_layer: str = DEFAULT_K_LAYER,
    n_layer: str = DEFAULT_N_LAYER,
    copy: bool = False,
    validate: bool = True,
) -> ad.AnnData:
    """Wrap or validate an existing AnnData containing splicing ``k_layer`` and ``n_layer``."""
    out = adata.copy() if copy else adata
    if k_layer not in out.layers or n_layer not in out.layers:
        raise KeyError(
            f"Expected layers '{k_layer}' and '{n_layer}' in adata.layers "
            f"(found: {list(out.layers.keys())})."
        )
    K = ensure_csr_float32(out.layers[k_layer])
    N = ensure_csr_float32(out.layers[n_layer])
    if validate:
        validate_kn(K, N, strict=True)
    out.layers[k_layer] = K
    out.layers[n_layer] = N
    out.uns.setdefault("sc_psi_clust", {})
    out.uns["sc_psi_clust"].update({"k_layer": k_layer, "n_layer": n_layer})
    return out


def read_h5ad(path: str | Path, k_layer: str = DEFAULT_K_LAYER, n_layer: str = DEFAULT_N_LAYER) -> ad.AnnData:
    """Read a splicing AnnData ``.h5ad`` file and validate its ``(K, N)`` layers."""
    adata = ad.read_h5ad(Path(path))
    return from_anndata(adata, k_layer=k_layer, n_layer=n_layer, copy=False, validate=True)


def write_h5ad(adata: ad.AnnData, path: str | Path, compression: Optional[str] = "gzip") -> Path:
    """Write a splicing AnnData object cleanly to ``.h5ad``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out_path, compression=compression)
    return out_path


def from_processed_bundle(
    bundle_dir: str | Path,
    representation: str = "focal",
    source: str = "comb",
    nonredundant_only: bool = True,
) -> ad.AnnData:
    """Load a pre-built ``sc-psi-clust`` / ``neon-ss3x`` processed splicing bundle directory.

    Parameters
    ----------
    bundle_dir
        Directory containing ``cells.parquet``, ``events.parquet`` (or ``junc_meta.parquet``),
        and ``{focal,junc}_{k,n}_{comb,int_defl,int_raw,umi}.npz``.
    representation
        ``"focal"`` (one focal major junction per LSV cluster) or ``"junction"``
        (all isoforms of multi-way LSV clusters).
    source
        Count source: ``"comb"`` (internal deflated + UMI), ``"int_defl"``, ``"int_raw"``,
        or ``"umi"`` (PCR-free UMI molecules only).
    nonredundant_only
        When ``representation="junction"``, keep 1 junction per binary LSV and all ``k``
        junctions per multi-way LSV (``is_nonredundant_lsv_junc == True``).
    """
    bdir = Path(bundle_dir)
    cells = pd.read_parquet(bdir / "cells.parquet")
    if "cell" in cells.columns:
        cells = cells.set_index("cell", drop=False)

    if representation == "focal":
        var = pd.read_parquet(bdir / "events.parquet")
        if "event_id" in var.columns:
            var = var.set_index("event_id", drop=False)
        K = sp.load_npz(bdir / f"focal_k_{source}.npz")
        N = sp.load_npz(bdir / f"focal_n_{source}.npz")
    elif representation == "junction":
        var = pd.read_parquet(bdir / "junc_meta.parquet")
        K = sp.load_npz(bdir / f"junc_k_{source}.npz").tocsr()
        N = sp.load_npz(bdir / f"junc_n_{source}.npz").tocsr()
        if nonredundant_only and "is_nonredundant_lsv_junc" in var.columns:
            keep = var["is_nonredundant_lsv_junc"].to_numpy(dtype=bool)
            var = var.loc[keep].reset_index(drop=True)
            K = K[:, keep].tocsr()
            N = N[:, keep].tocsr()
        var.index = pd.Index([f"junc_{i:06d}" for i in range(len(var))], name="junc_id")
    else:
        raise ValueError(f"representation must be 'focal' or 'junction', got '{representation}'")

    adata = make_splicing_anndata(
        K=K,
        N=N,
        obs=cells,
        var=var,
        validate=True,
        uns={"bundle_dir": str(bdir), "representation": representation, "source": source},
    )

    # Attach optional expression PCs & host-gene expression references if present
    expr_pcs_path = bdir / "expr_pcs.npy"
    if expr_pcs_path.exists():
        adata.obsm["X_expr_pca"] = np.load(expr_pcs_path)

    host_genes_path = bdir / "host_genes.parquet"
    host_expr_path = bdir / "host_expr_umi_inex.npz"
    if host_genes_path.exists() and host_expr_path.exists():
        adata.uns["sc_psi_clust"]["host_genes_path"] = str(host_genes_path)
        adata.uns["sc_psi_clust"]["host_expr_umi_path"] = str(host_expr_path)

    return adata


# ---------------------------------------------------------------------------
# 2. Blazing-Fast Chunked C-Engine STARsolo SJ/raw Reader
# ---------------------------------------------------------------------------

def _open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, "rt")


def _find_solo_file(sj_dir: Path, stem: str) -> Path:
    for candidate in (sj_dir / stem, sj_dir / f"{stem}.gz"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find {stem} or {stem}.gz in {sj_dir}")


def read_starsolo_sj(
    sj_dir: str | Path,
    barcodes_keep: Optional[Sequence[str]] = None,
    chunksize: int = 5_000_000,
    min_total_reads: int = 1,
    min_cells: int = 1,
) -> Tuple[List[str], pd.DataFrame, sp.csr_matrix]:
    """Fast chunked C-engine reader for STARsolo ``SJ/raw`` directories.

    Reads ``barcodes.tsv``, ``features.tsv`` (9-column STAR SJ table), and
    ``matrix.mtx`` into a ``cells x junctions`` CSR ``int32`` matrix, filtering
    on ``barcodes_keep`` while streaming in vectorized C chunks (~30-60x faster
    than Python line-by-line parsing).
    """
    sdir = Path(sj_dir)
    bc_path = _find_solo_file(sdir, "barcodes.tsv")
    feat_path = _find_solo_file(sdir, "features.tsv")
    mtx_path = _find_solo_file(sdir, "matrix.mtx")

    with _open_text(bc_path) as f:
        all_barcodes = [line.strip() for line in f if line.strip()]
    n_bc_raw = len(all_barcodes)

    if barcodes_keep is not None:
        keep_list = list(barcodes_keep)
        bc_to_new = {bc: i for i, bc in enumerate(keep_list)}
        old_to_new = np.full(n_bc_raw, -1, dtype=np.int32)
        for old_i, bc in enumerate(all_barcodes):
            ni = bc_to_new.get(bc, -1)
            if ni >= 0:
                old_to_new[old_i] = ni
        out_barcodes = keep_list
        n_cells_out = len(keep_list)
    else:
        old_to_new = np.arange(n_bc_raw, dtype=np.int32)
        out_barcodes = all_barcodes
        n_cells_out = n_bc_raw

    feat_cols = [
        "chrom", "start", "end", "strand", "motif",
        "annotated", "uniq_reads_all", "multi_reads_all", "max_overhang",
    ]
    features = pd.read_csv(
        feat_path,
        sep="\t",
        header=None,
        names=feat_cols,
        dtype={
            "chrom": str,
            "start": np.int64,
            "end": np.int64,
            "strand": np.int8,
            "motif": np.int8,
            "annotated": np.int8,
            "uniq_reads_all": np.int64,
            "multi_reads_all": np.int64,
            "max_overhang": np.int32,
        },
        low_memory=False,
    )
    n_feats_raw = len(features)

    # Locate first non-comment MatrixMarket header line (n_rows n_cols nnz)
    skip_rows = 0
    with _open_text(mtx_path) as f:
        for line in f:
            skip_rows += 1
            if not line.startswith("%"):
                # This line is the dimension line; data starts on the next line
                break

    row_chunks: List[np.ndarray] = []
    col_chunks: List[np.ndarray] = []
    val_chunks: List[np.ndarray] = []

    reader = pd.read_csv(
        mtx_path,
        sep=r"\s+",
        engine="c",
        header=None,
        names=["feat", "cell", "val"],
        skiprows=skip_rows,
        dtype={"feat": np.int32, "cell": np.int32, "val": np.int32},
        chunksize=chunksize,
    )

    for chunk in reader:
        c0 = chunk["cell"].to_numpy(dtype=np.int32) - 1
        mapped = old_to_new[c0]
        keep = mapped >= 0
        if not np.any(keep):
            continue
        row_chunks.append(mapped[keep].copy())
        col_chunks.append((chunk["feat"].to_numpy(dtype=np.int32)[keep] - 1).copy())
        val_chunks.append(chunk["val"].to_numpy(dtype=np.int32)[keep].copy())

    if len(row_chunks) == 0:
        mat = sp.csr_matrix((n_cells_out, n_feats_raw), dtype=np.int32)
    else:
        rows = np.concatenate(row_chunks)
        cols = np.concatenate(col_chunks)
        vals = np.concatenate(val_chunks)
        mat = sp.coo_matrix((vals, (rows, cols)), shape=(n_cells_out, n_feats_raw), dtype=np.int32).tocsr()
        mat.sum_duplicates()
        mat.sort_indices()

    if min_total_reads > 1 or min_cells > 1:
        tot = np.asarray(mat.sum(axis=0)).ravel()
        nc = np.bincount(mat.indices, minlength=n_feats_raw)
        keep_f = (tot >= min_total_reads) & (nc >= min_cells)
        mat = mat[:, keep_f].tocsr()
        features = features.loc[keep_f].reset_index(drop=True)

    return out_barcodes, features, mat


# ---------------------------------------------------------------------------
# 3. Fast GTF Exon/Gene Mapper & LeafCutter-Pruned Mutually-Exclusive LSV Builder
# ---------------------------------------------------------------------------

def parse_gtf_exons(gtf_path: str | Path) -> Tuple[Dict[Tuple[str, int], Tuple[List[int], List[int], List[Tuple[str, str, str]]]], Dict[Tuple[str, int, int], List[Tuple[str, str, str]]]]:
    """Parse a GENCODE/Ensembl GTF for fast splice-site and interval gene mapping."""
    gpath = Path(gtf_path)
    gene_bounds: Dict[str, List] = {}
    ss_to_genes: Dict[Tuple[str, int, int], set] = defaultdict(set)

    with _open_text(gpath) as f:
        for line in f:
            if not line or line[0] == "#":
                continue
            parts = line.split("\t", 9)
            if len(parts) < 9:
                continue
            ftype = parts[2]
            if ftype not in ("gene", "exon"):
                continue
            chrom = parts[0]
            start = int(parts[3])
            end = int(parts[4])
            strand_ch = parts[6]
            strand = 1 if strand_ch == "+" else (2 if strand_ch == "-" else 0)
            if strand == 0:
                continue
            attr = parts[8]

            # Fast attribute extraction without regex overhead
            gid = ""
            gname = ""
            gtype = ""
            p1 = attr.find('gene_id "')
            if p1 >= 0:
                p2 = attr.find('"', p1 + 9)
                gid = attr[p1 + 9 : p2].split(".")[0]
            p1 = attr.find('gene_name "')
            if p1 >= 0:
                p2 = attr.find('"', p1 + 11)
                gname = attr[p1 + 11 : p2]
            p1 = attr.find('gene_type "')
            if p1 < 0:
                p1 = attr.find('gene_biotype "')
                off = 14
            else:
                off = 11
            if p1 >= 0:
                p2 = attr.find('"', p1 + off)
                gtype = attr[p1 + off : p2]

            if not gid:
                continue
            info = (gid, gname or gid, gtype)
            if ftype == "gene":
                gene_bounds[gid] = [chrom, strand, start, end, info]
            else:
                # STARsolo SJ start = exon_end + 1; SJ end = next_exon_start - 1
                ss_to_genes[(chrom, strand, end + 1)].add(info)
                ss_to_genes[(chrom, strand, start - 1)].add(info)

    by_cs: Dict[Tuple[str, int], List[Tuple[int, int, Tuple[str, str, str]]]] = defaultdict(list)
    for chrom, strand, start, end, info in gene_bounds.values():
        by_cs[(chrom, strand)].append((start, end, info))

    gene_index: Dict[Tuple[str, int], Tuple[List[int], List[int], List[Tuple[str, str, str]]]] = {}
    for key, items in by_cs.items():
        items.sort(key=lambda x: x[0])
        starts = [x[0] for x in items]
        max_ends = []
        cur = -1
        for _, en, _ in items:
            if en > cur:
                cur = en
            max_ends.append(cur)
        infos = [x[2] for x in items]
        gene_index[key] = (starts, max_ends, infos)

    ss_map = {k: sorted(v) for k, v in ss_to_genes.items()}
    return gene_index, ss_map


def map_junctions_to_genes(
    junc_df: pd.DataFrame,
    gtf_path: str | Path,
) -> pd.DataFrame:
    """Annotate junction DataFrame (``chrom, start, end, strand``) with ``gene_id, gene_name, gene_type``."""
    gene_index, ss_map = parse_gtf_exons(gtf_path)
    n = len(junc_df)
    gene_ids = [""] * n
    gene_names = [""] * n
    gene_types = [""] * n

    chroms = junc_df["chrom"].astype(str).to_numpy()
    starts = junc_df["start"].to_numpy(dtype=np.int64)
    ends = junc_df["end"].to_numpy(dtype=np.int64)
    strands = junc_df["strand"].to_numpy(dtype=np.int8)

    for i in range(n):
        ch = chroms[i]
        st = int(starts[i])
        en = int(ends[i])
        sd = int(strands[i])
        if sd not in (1, 2):
            continue

        # 1. Exact splice-site boundary match (prefer genes matching BOTH ends)
        g_l = ss_map.get((ch, sd, st))
        g_r = ss_map.get((ch, sd, en))
        chosen = None
        if g_l and g_r:
            both = [g for g in g_l if g in g_r]
            if both:
                chosen = sorted(both, key=lambda x: (0 if x[2] == "protein_coding" else 1, x[0]))[0]
        if chosen is None and (g_l or g_r):
            cand = (g_l or []) + (g_r or [])
            chosen = sorted(cand, key=lambda x: (0 if x[2] == "protein_coding" else 1, x[0]))[0]

        # 2. Fallback: enclosing gene body interval search
        if chosen is None:
            entry = gene_index.get((ch, sd))
            if entry is not None:
                g_starts, g_max_ends, g_infos = entry
                hi = bisect.bisect_right(g_starts, st)
                hits = []
                for idx in range(hi - 1, -1, -1):
                    if g_max_ends[idx] < en:
                        break
                    if g_starts[idx] <= st:
                        hits.append(g_infos[idx])
                if hits:
                    chosen = sorted(hits, key=lambda x: (0 if x[2] == "protein_coding" else 1, x[0]))[0]

        if chosen is not None:
            gene_ids[i], gene_names[i], gene_types[i] = chosen

    out = junc_df.copy()
    out["gene_id"] = gene_ids
    out["gene_name"] = gene_names
    out["gene_type"] = gene_types
    return out


def build_intron_clusters_lsv(
    sj_mat: sp.csr_matrix,
    junc_df: pd.DataFrame,
    min_edge_ratio: float = 0.01,
    max_novel_len: int = 1_000_000,
    min_novel_len: int = 20,
    min_cells_event: int = 20,
    min_psi: float = 0.01,
    max_psi: float = 0.99,
    representation: str = "focal",
) -> Tuple[sp.csr_matrix, sp.csr_matrix, pd.DataFrame]:
    """Construct LeafCutter-pruned mutually-exclusive LSV ``(K, N)`` matrices from junction counts.

    Parameters
    ----------
    sj_mat
        ``cells x junctions`` sparse CSR matrix of splice-junction counts.
    junc_df
        Metadata aligned to columns of ``sj_mat`` containing ``chrom, start, end, strand``,
        and optionally ``annotated, motif, gene_id, gene_name, gene_type``.
    min_edge_ratio
        Iterative LeafCutter-style minor-junction pruning threshold at each splice site.
    representation
        ``"focal"`` (1 major junction per alternative LSV cluster) or ``"junction"``
        (non-redundant junctions: 1 for binary LSV, all ``k`` for multi-way LSV).

    Returns
    -------
    K_csr, N_csr, events_df
        Aligned ``cells x events`` inclusion count matrix, LSV total coverage matrix,
        and event metadata DataFrame.
    """
    mat = sj_mat.tocsc()
    n_cells, n_juncs = mat.shape
    if len(junc_df) != n_juncs:
        raise ValueError(f"junc_df rows ({len(junc_df)}) != sj_mat cols ({n_juncs})")

    tot_reads = np.asarray(mat.sum(axis=0)).ravel().astype(np.float64)
    strands = junc_df["strand"].to_numpy(dtype=np.int8)
    starts = junc_df["start"].to_numpy(dtype=np.int64)
    ends = junc_df["end"].to_numpy(dtype=np.int64)
    chroms = junc_df["chrom"].astype(str).to_numpy()
    jlen = ends - starts

    if "annotated" in junc_df.columns and "motif" in junc_df.columns:
        ann = junc_df["annotated"].to_numpy(dtype=np.int8) == 1
        canon = np.isin(junc_df["motif"].to_numpy(dtype=np.int8), [1, 2])
        valid = (
            (tot_reads > 0)
            & np.isin(strands, [1, 2])
            & (ann | (canon & (jlen >= min_novel_len) & (jlen <= max_novel_len)))
        )
    else:
        valid = (tot_reads > 0) & np.isin(strands, [1, 2]) & (jlen >= min_novel_len)

    active = np.where(valid)[0]

    # Iterative LeafCutter-style pruning of ultra-rare edges sharing a splice site
    for _ in range(5):
        ss_tot: Dict[Tuple[str, int, int], float] = defaultdict(float)
        for j in active:
            r = tot_reads[j]
            ss_tot[(chroms[j], int(strands[j]), int(starts[j]))] += r
            ss_tot[(chroms[j], int(strands[j]), int(ends[j]))] += r
        keep_mask = np.ones(len(active), dtype=bool)
        for idx_i, j in enumerate(active):
            r = tot_reads[j]
            tl = ss_tot[(chroms[j], int(strands[j]), int(starts[j]))]
            tr = ss_tot[(chroms[j], int(strands[j]), int(ends[j]))]
            if (r / max(tl, 1e-12) < min_edge_ratio) and (r / max(tr, 1e-12) < min_edge_ratio):
                keep_mask[idx_i] = False
        if np.all(keep_mask):
            break
        active = active[keep_mask]

    # Group junctions by shared splice site via Union-Find
    parent = {int(j): int(j) for j in active}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    ss_first: Dict[Tuple[str, int, int], int] = {}
    for j in active:
        ji = int(j)
        for coord in (int(starts[ji]), int(ends[ji])):
            key = (chroms[ji], int(strands[ji]), coord)
            prev = ss_first.get(key)
            if prev is None:
                ss_first[key] = ji
            else:
                union(prev, ji)

    clusters: Dict[int, List[int]] = defaultdict(list)
    for j in active:
        clusters[find(int(j))].append(int(j))

    # Extract mutually-exclusive focal LSVs (anchor splice site with highest alternative read mass)
    k_cols: List[sp.csc_matrix] = []
    n_cols: List[sp.csc_matrix] = []
    meta_rows: List[dict] = []

    has_gene = "gene_id" in junc_df.columns
    gene_ids = junc_df["gene_id"].astype(str).to_numpy() if has_gene else None
    gene_names = junc_df["gene_name"].astype(str).to_numpy() if "gene_name" in junc_df.columns else None
    gene_types = junc_df["gene_type"].astype(str).to_numpy() if "gene_type" in junc_df.columns else None
    ann_arr = (junc_df["annotated"].to_numpy(dtype=np.int8) == 1) if "annotated" in junc_df.columns else np.ones(n_juncs, dtype=bool)

    clu_num = 0
    evt_num = 0
    for root in sorted(clusters.keys()):
        jlist = clusters[root]
        if len(jlist) < 2:
            continue
        # Group junctions inside cluster by each splice site (mutually exclusive LSVs)
        by_ss: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for j in jlist:
            by_ss[(0, int(starts[j]))].append(j)
            by_ss[(1, int(ends[j]))].append(j)

        # Pick focal anchor splice site with >=2 junctions and maximal minor-isoform reads
        best_ss = None
        best_score = -1.0
        for ss_key, sj_list in by_ss.items():
            if len(sj_list) < 2:
                continue
            r_arr = tot_reads[sj_list]
            minor = float(r_arr.sum() - r_arr.max())
            if minor > best_score:
                best_score = minor
                best_ss = (ss_key, sj_list)

        if best_ss is None:
            continue

        (ss_side, ss_pos), focal_juncs = best_ss
        # Order focal junctions by descending cohort reads
        focal_juncs = sorted(focal_juncs, key=lambda j: -tot_reads[j])
        focal_tot_col = mat[:, focal_juncs].sum(axis=1)
        n_col_csc = sp.csc_matrix(focal_tot_col, dtype=np.float32)
        n_obs_cells = int(n_col_csc.nnz)
        if n_obs_cells < min_cells_event:
            continue

        total_n_sum = float(n_col_csc.data.sum())
        if total_n_sum <= 0.0:
            continue

        major_j = focal_juncs[0]
        major_psi = float(tot_reads[major_j] / total_n_sum)
        if not (min_psi <= major_psi <= max_psi):
            continue

        clu_id = f"clu_{clu_num:06d}"
        clu_num += 1
        n_focal = len(focal_juncs)

        # Pick junctions to emit
        if representation == "focal":
            emit_juncs = [major_j]
        elif representation == "junction":
            emit_juncs = [major_j] if n_focal == 2 else focal_juncs
        else:
            raise ValueError(f"Unknown representation '{representation}'")

        for rank_idx, j in enumerate(emit_juncs):
            k_col_csc = mat[:, j].astype(np.float32).tocsc()
            j_psi = float(tot_reads[j] / total_n_sum)
            k_cols.append(k_col_csc)
            n_cols.append(n_col_csc)
            meta_rows.append(
                {
                    "event_id": f"evt_{evt_num:06d}",
                    "cluster_id": clu_id,
                    "chrom": chroms[j],
                    "strand": int(strands[j]),
                    "start": int(starts[j]),
                    "end": int(ends[j]),
                    "focal_ss_pos": int(ss_pos),
                    "focal_ss_side": "start" if ss_side == 0 else "end",
                    "n_cluster_juncs": len(jlist),
                    "focal_n_juncs": n_focal,
                    "is_focal_major": rank_idx == 0,
                    "is_annotated": bool(ann_arr[j]),
                    "gene_id": gene_ids[j] if gene_ids is not None else "",
                    "gene_name": gene_names[j] if gene_names is not None else "",
                    "gene_type": gene_types[j] if gene_types is not None else "",
                    "cohort_psi": j_psi,
                    "total_n": total_n_sum,
                    "n_cells_obs": n_obs_cells,
                }
            )
            evt_num += 1

    if len(k_cols) == 0:
        empty = sp.csr_matrix((n_cells, 0), dtype=np.float32)
        return empty, empty, pd.DataFrame()

    K_csr = sp.hstack(k_cols, format="csr", dtype=np.float32)
    N_csr = sp.hstack(n_cols, format="csr", dtype=np.float32)
    K_csr.sort_indices()
    N_csr.sort_indices()
    events_df = pd.DataFrame(meta_rows).set_index("event_id", drop=False)
    return K_csr, N_csr, events_df


def from_starsolo(
    internal_sj_dir: str | Path,
    umi_sj_dir: Optional[str | Path] = None,
    obs: Optional[pd.DataFrame] = None,
    barcodes_keep: Optional[Sequence[str]] = None,
    internal_deflation_weights: Optional[np.ndarray] = None,
    gtf_path: Optional[str | Path] = None,
    representation: str = "focal",
    min_edge_ratio: float = 0.01,
    min_cells_event: int = 20,
    min_psi: float = 0.01,
    max_psi: float = 0.99,
) -> ad.AnnData:
    """End-to-end fast loader from STARsolo ``SJ/raw`` directory(ies) into a splicing AnnData.

    Supports both single-directory STARsolo SJ outputs and Smart-seq3xpress dual
    internal + UMI SJ outputs (with optional per-cell paired-end mate deflation weights
    ``1 / (1 + double_rate)``).
    """
    bc_filter = list(barcodes_keep) if barcodes_keep is not None else (
        list(obs.index) if obs is not None else None
    )
    bcs_int, feat_int, mat_int = read_starsolo_sj(internal_sj_dir, barcodes_keep=bc_filter)

    if internal_deflation_weights is not None:
        w = np.asarray(internal_deflation_weights, dtype=np.float32)
        if len(w) != len(bcs_int):
            raise ValueError("internal_deflation_weights length must match number of cells")
        mat_comb = sp.diags(w, format="csr") @ mat_int.astype(np.float32)
    else:
        mat_comb = mat_int.astype(np.float32)

    features = feat_int.copy()
    if umi_sj_dir is not None:
        _, feat_umi, mat_umi = read_starsolo_sj(umi_sj_dir, barcodes_keep=bcs_int)
        # Unify junction keys (chrom, start, end, strand) across internal and UMI matrices
        key_int = list(zip(feat_int["chrom"], feat_int["start"], feat_int["end"], feat_int["strand"]))
        key_umi = list(zip(feat_umi["chrom"], feat_umi["start"], feat_umi["end"], feat_umi["strand"]))
        key_to_idx: Dict[Tuple, int] = {k: i for i, k in enumerate(key_int)}
        extra_rows = []
        umi_col_map = np.empty(len(key_umi), dtype=np.int32)
        for i, k in enumerate(key_umi):
            idx = key_to_idx.get(k)
            if idx is None:
                idx = len(key_to_idx)
                key_to_idx[k] = idx
                extra_rows.append(i)
            umi_col_map[i] = idx

        n_union = len(key_to_idx)
        if extra_rows:
            features = pd.concat([feat_int, feat_umi.iloc[extra_rows]], ignore_index=True)
            mat_comb = sp.csr_matrix(
                (mat_comb.data, mat_comb.indices, mat_comb.indptr),
                shape=(len(bcs_int), n_union),
                dtype=np.float32,
            )
        umi_coo = mat_umi.tocoo()
        mat_umi_aligned = sp.coo_matrix(
            (umi_coo.data.astype(np.float32), (umi_coo.row, umi_col_map[umi_coo.col])),
            shape=(len(bcs_int), n_union),
            dtype=np.float32,
        ).tocsr()
        mat_comb = (mat_comb + mat_umi_aligned).tocsr()

    if gtf_path is not None:
        features = map_junctions_to_genes(features, gtf_path)

    K_csr, N_csr, events_df = build_intron_clusters_lsv(
        sj_mat=mat_comb,
        junc_df=features,
        min_edge_ratio=min_edge_ratio,
        min_cells_event=min_cells_event,
        min_psi=min_psi,
        max_psi=max_psi,
        representation=representation,
    )

    if obs is None:
        obs_df = pd.DataFrame({"cell": bcs_int}, index=pd.Index(bcs_int, name="cell"))
    else:
        obs_df = obs.loc[bcs_int].copy()

    return make_splicing_anndata(
        K=K_csr,
        N=N_csr,
        obs=obs_df,
        var=events_df,
        validate=True,
        uns={"representation": representation, "internal_sj_dir": str(internal_sj_dir)},
    )
