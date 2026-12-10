# `sc-psi-clust`

**Zero-expression-leakage single-cell clustering from alternative splicing (PSI).**

`sc-psi-clust` is a fast, AnnData-native Python package for investigating whether single-cell alternative splicing ratios (Percent Spliced In, PSI) alone recapitulate cell types — **without** leaking gene expression, missingness masks, or sequencing-depth differences.

---

## Pipeline

```mermaid
flowchart TD
    A["Input: STARsolo SJ/raw, AnnData, or sparse (K, N)"]
    B["LSV Construction & Validation (0 ≤ K ≤ N, no imputation)"]
    C["Unsupervised Event Filtering (min cells, PSI bounds)"]
    D["Observed-Only Masked Binomial MF (Cholesky IRLS, Fisher L2)"]
    E["Batch Regression & L2 Cosine Normalization"]
    F["kNN Graph → Leiden Clusters, UMAP & t-SNE"]
    G["Output: AnnData (.h5ad) & Donor-Paired ΔPSI (.tsv)"]
    N["Constant-PSI Null Audit (same mask N → PASS / FAIL)"]

    A --> B --> C --> D --> E --> F --> G
    C -.-> N
    D -.-> N
```

---

## Why `sc-psi-clust`?

Standard single-cell dimensionality reduction (`log1p + PCA` or imputed-PSI `PCA`) severely leaks gene expression into splicing embeddings through two mechanisms:
1. **Missingness-mask leakage**: When a host gene is unexpressed ($n_{c,e}=0$), PSI is undefined. Filling missing entries with `0` — or even with the global mean $\bar{\psi}_e$ — encodes which genes are expressed (zero variance when missing vs. binomial variance when observed). On human PFC Smart-seq3xpress data, the binary detection mask $I(n_{c,e}>0)$ alone achieves Tripartite ARI = `0.64–0.70` and `96.4%` 15-NN purity!
2. **Coverage & overdispersion heteroskedasticity**: Cells with 3× higher depth (e.g., neurons vs. glia) accumulate 13.7×–96.8× larger PC variance under Beta-Binomial sampling noise unless properly penalized and normalized.

`sc-psi-clust` solves both problems and includes an automated **Constant-PSI Null lie detector** that proves zero leakage on your exact coverage matrix:

- **Observed-Entry Masked Binomial-Logit Matrix Factorization (`tl.masked_binomial_mf`)**: Optimizes the Binomial log-likelihood **strictly over observed entries** ($n_{c,e}>0$, zero missing-value imputation) with coverage capping ($n_{\max}=10$), Fisher-degree-scaled regularization ($\lambda_{u,c} \propto d_c^{0.5}$), and L2 cosine geometry.
- **Explicit Per-Event Host-Expression GLM Offset (`tl.fit_event_glm_offsets`)**: Subtracts per-cell host-gene expression and technical covariates inside a per-event Binomial GLM offset **before** factorization.
- **Memory-Bounded Zero-Imputation Masked Pairwise Exact-Z (`tl.masked_pairwise_knn`)**: Variance-stabilized $Z = (AA^\top)/\sqrt{A^2(A^2)^\top}$ strictly on jointly observed events via row-tiled BLAS ($O(N \cdot \text{tile})$ memory).
- **Automated Constant-PSI Null Audit (`audit.null_leakage_audit`)**: Simulates matched Binomial, Beta-Binomial, or Multinomial Constant-PSI Nulls sharing the **exact coverage and missingness matrix $N$** (zero differential splicing) and returns an explicit `PASS / FAIL` verdict.
- **Differential Splice-Site Marker Finder (`tl.find_splice_markers`, `pl.splice_markers`)**: Scanpy/Seurat-style `FindAllMarkers` for splicing — vectorized donor-paired (cell types) or unpaired donor-Welch (case–control) pseudobulk inference with observed-only `cell_welch` fallback for rare cell types, LSV deduplication, cell-type specificity margins (`dpsi_vs_closest`), and matched host-gene `log2FC` guards (`is_pure_splicing_marker`).
- **Donor-Level Pseudobulk $\Delta\text{PSI}$ (`tl.donor_dpsi`)**: Vectorized donor-paired differential splicing treating donors (never cells) as biological replicates.

---

## Computational Speed-Ups & Real-Data Benchmark

Benchmarked on the canonical 25-plate Smart-seq3xpress human PFC cohort (**5,938 cells**, **19 donors**, **25 plates**, 8 CPUs, peak RSS **5.39 GiB** via `examples/benchmark_25plate_pfc.py`):

| Operation | Problem Size | Wall Time (`sc-psi-clust`) | Validation Result |
| :--- | :--- | :---: | :--- |
| **Chunked C-engine STARsolo `SJ/raw` load** | 1.34 GB `matrix.mtx` (84.6M nnz → 5,938 × 313,110) | **23.0 s** | ~25–30× faster than line-by-line Python |
| **Cholesky IRLS Masked Binomial MF (`M5` + BatchReg)** | 5,938 × 59,997 junctions (**36.1M observed entries**) | **15.8 s** | Tripartite ARI = **0.788**, 15-NN = **90.5%**, LODO-F1 = **0.933**, Sup-12 r0.5 = **0.418** |
| **Full Zero-Leakage Beta-Binomial Null Audit** | 5,916 × 34,329 focal LSVs (Real + Null + Mask SVD) | **32.0 s** | **PASS**: Real ARI = **0.770** vs Null = **0.0005**, Null PC Ratio = **1.15×** (Mask-only 15-NN = 96.4%) |
| **Parallel Numba Per-Event Host-Expr GLM Offset (`M4`)** | 34,329 events × 45 covariates + sparse host expression | **14.5 s** | ~30–40× faster than per-event Python Newton loop |
| **Row-Tiled Masked Pairwise Exact-Z kNN (`M3d`)** | 5,938 × 3,000 events (zero `N × N` matrix allocation) | **3.5 s** | $O(N \cdot \text{tile})$ memory; scales cleanly to 50k+ cells |
| **Vectorized Donor-Paired Pseudobulk $\Delta\text{PSI}$** | 19 donors, 21,235 paired events + host-gene $\log_2\text{FC}$ | **0.29 s** | **470** pure splicing markers (Exc vs Inh) |

Key implementation optimizations:
- **Zero-LAPACK SPD Cholesky IRLS (`_kernels.py`)**: Custom in-place lower-triangular Cholesky solver inside parallel `@numba.njit(parallel=True, cache=True, fastmath=True, boundscheck=False)` loops eliminates per-cell/per-event LAPACK dispatch and matrix mirroring.
- **Parallel Numba Per-Event Binomial GLM Offset**: Thread-safe CSC binary search on host-gene expression inside `nb.prange`.
- **Chunked C-Engine STARsolo `matrix.mtx` Reader (`io.read_starsolo_sj`)**: Vectorized C-engine chunked streaming.
- **Row-Tiled BLAS & PyNNDescent kNN**: Zero $O(N^2)$ similarity matrix allocation; automatic PyNNDescent ANN above 15,000 cells.
- **Vectorized Sparse Donor $\Delta\text{PSI}$**: Single sparse indicator matmul (`G @ K`, `G @ N`) + vectorized paired t-test.

---

## Installation

```bash
pip install -e ./sc-psi-clust
# Optional plotting + PyNNDescent + PyArrow extras:
pip install -e "./sc-psi-clust[all]"
```

---

## Quickstart (Python API)

```python
import sc_psi_clust as spc

# 1. Load splicing counts (K = inclusion counts, N = LSV total coverage)
#    Supports STARsolo SJ/raw, AnnData layers, generic sparse matrices, or processed bundles:
adata = spc.io.from_starsolo(
    internal_sj_dir="path/to/internal.Solo.out/SJ/raw",
    umi_sj_dir="path/to/UMI.Solo.out/SJ/raw",
    gtf_path="gencode.v44.gtf",
    representation="junction",  # or "focal"
)
# Or from generic sparse matrices:
# adata = spc.io.from_kn(K_csr, N_csr, obs=cells_df, var=events_df)

# 2. Strictly unsupervised event filtering (zero cell-type labels!)
adata = spc.pp.select_events(adata, min_cells=50, min_psi=0.02, max_psi=0.98)

# 3. Fit zero-leakage Masked Binomial-Logit MF (+ optional donor/plate batch regression)
spc.tl.masked_binomial_mf(
    adata,
    n_components=15,
    n_cap=10.0,
    degree_gamma=0.5,
    batch_keys=["donor_id", "plate_id"],
)

# 4. Standard kNN, Leiden, UMAP, and t-SNE directly on the deconfounded splicing embedding
spc.tl.neighbors(adata, use_rep="X_psi_mf", n_neighbors=15, metric="cosine")
spc.tl.leiden(adata, resolution=0.5)
spc.tl.umap(adata, use_rep="X_psi_mf", metric="cosine")
spc.tl.tsne(adata, use_rep="X_psi_mf", metric="cosine")

# 5. Built-in 1-line Constant-PSI Null Leakage Audit (proves 0 expression leakage!)
report = spc.audit.null_leakage_audit(
    adata,
    labels_key="cell_type",
    null_model="beta_binomial",
    batch_keys=["donor_id", "plate_id"],
)
print(report.summary())

# 6. Find top differentiating splice sites across cell types or clusters (donor-level, LSV-deduped)
markers = spc.tl.find_splice_markers(
    adata,
    group_key="cell_type",
    donor_key="donor_id",
    reference="rest",        # or "pairwise", or a specific reference group e.g. "excitatory"
    deduplicate_lsv=True,
)
# Plot observed-only splice marker dotplot (color = mean PSI, size = % cells with N > 0)
spc.pl.splice_markers(adata, group_key="cell_type", markers=markers, top_n=4, save="splice_markers.png")

# 7. Plot embeddings/audit and save standard AnnData
spc.pl.embedding(adata, basis="umap", color=["leiden", "cell_type"], save="splicing_umap.png")
spc.pl.leakage_audit(report, save="leakage_audit.png")
spc.io.write_h5ad(adata, "splicing_clustered.h5ad")
```

## Command-Line Interface

```bash
sc-psi-clust build-starsolo --internal-sj SJ/raw --gtf gencode.gtf --out splicing.h5ad
sc-psi-clust cluster --input splicing.h5ad --batch-keys donor_id plate_id --with-tsne --out clustered.h5ad
sc-psi-clust audit --input splicing.h5ad --labels-key cell_type --null-model beta_binomial --json-out audit.json
sc-psi-clust dpsi --input clustered.h5ad --group-key leiden --donor-key donor_id --group-a 0 --out dpsi.tsv
sc-psi-clust markers --input clustered.h5ad --group-key cell_type --donor-key donor_id --top-n 20 --out markers.tsv --plot markers_dotplot.png
```

---

## License

MIT License — see [LICENSE](LICENSE).
