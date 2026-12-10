"""Command-line interface for sc-psi-clust."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from . import audit as audit_mod
from . import clustering as tl
from . import factorization as fac
from . import io as io_mod
from . import markers as markers_mod
from . import plotting as pl_mod
from . import preprocessing as pp


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sc-psi-clust",
        description="Zero-expression-leakage single-cell clustering from alternative splicing (PSI).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # 1. build-starsolo
    p_build = sub.add_parser("build-starsolo", help="Build validated splicing .h5ad from STARsolo SJ/raw directory(ies).")
    p_build.add_argument("--internal-sj", required=True, help="Path to STARsolo internal SJ/raw directory.")
    p_build.add_argument("--umi-sj", default=None, help="Optional path to STARsolo UMI SJ/raw directory.")
    p_build.add_argument("--gtf", default=None, help="Optional GENCODE/Ensembl GTF for gene annotation.")
    p_build.add_argument("--representation", choices=["focal", "junction"], default="focal")
    p_build.add_argument("--min-cells", type=int, default=20)
    p_build.add_argument("--out", required=True, help="Output .h5ad path.")

    # 2. cluster
    p_cl = sub.add_parser("cluster", help="Run zero-leakage Masked Binomial MF + kNN + Leiden + UMAP/t-SNE.")
    p_cl.add_argument("--input", required=True, help="Input splicing .h5ad file (with layers K and N).")
    p_cl.add_argument("--out", required=True, help="Output clustered .h5ad path.")
    p_cl.add_argument("--min-cells", type=int, default=50)
    p_cl.add_argument("--n-components", type=int, default=15)
    p_cl.add_argument("--n-cap", type=float, default=10.0)
    p_cl.add_argument("--batch-keys", nargs="*", default=None, help="obs columns to regress out (e.g., donor_id plate_id).")
    p_cl.add_argument("--resolution", type=float, default=0.5)
    p_cl.add_argument("--target-k", type=int, default=None)
    p_cl.add_argument("--with-tsne", action="store_true", help="Also compute cosine t-SNE.")

    # 3. audit
    p_aud = sub.add_parser("audit", help="Run automated Constant-PSI Null leakage audit.")
    p_aud.add_argument("--input", required=True, help="Input splicing .h5ad file.")
    p_aud.add_argument("--labels-key", required=True, help="obs column containing reference cell-type labels.")
    p_aud.add_argument("--null-model", choices=["binomial", "beta_binomial", "multinomial"], default="beta_binomial")
    p_aud.add_argument("--n-seeds", type=int, default=1)
    p_aud.add_argument("--batch-keys", nargs="*", default=None)
    p_aud.add_argument("--json-out", default=None, help="Optional path to save audit JSON.")

    # 4. dpsi
    p_dp = sub.add_parser("dpsi", help="Run donor-level pseudobulk differential splicing (no cell pseudoreplication).")
    p_dp.add_argument("--input", required=True, help="Input splicing .h5ad file.")
    p_dp.add_argument("--group-key", required=True)
    p_dp.add_argument("--donor-key", required=True)
    p_dp.add_argument("--group-a", required=True)
    p_dp.add_argument("--group-b", default=None)
    p_dp.add_argument("--min-reads", type=float, default=10.0)
    p_dp.add_argument("--min-donors", type=int, default=5)
    p_dp.add_argument("--out", required=True, help="Output TSV path.")

    # 5. markers
    p_mk = sub.add_parser("markers", help="Find top differentiating splice sites across cell types or clusters.")
    p_mk.add_argument("--input", required=True, help="Input splicing .h5ad file.")
    p_mk.add_argument("--group-key", required=True, help="obs column defining cell types or clusters.")
    p_mk.add_argument("--donor-key", default=None, help="Optional obs column for donor biological replicates.")
    p_mk.add_argument("--groups", nargs="*", default=None, help="Optional subset of groups to test.")
    p_mk.add_argument("--reference", default="rest", help="'rest', 'pairwise', or specific reference group name.")
    p_mk.add_argument("--method", choices=["auto", "donor_paired", "donor_welch", "cell_welch"], default="auto")
    p_mk.add_argument("--fallback-rare", action="store_true", help="Allow observed-only cell Welch fallback for rare groups (<min-donors).")
    p_mk.add_argument("--min-reads", type=float, default=10.0)
    p_mk.add_argument("--min-donors", type=int, default=5)
    p_mk.add_argument("--min-abs-dpsi", type=float, default=0.10)
    p_mk.add_argument("--max-fdr", type=float, default=0.05)
    p_mk.add_argument("--top-n", type=int, default=None, help="Keep top N markers per contrast.")
    p_mk.add_argument("--sort-by", choices=["score", "abs_dpsi", "fdr", "stat", "specificity"], default="score")
    p_mk.add_argument("--no-dedup-lsv", action="store_true", help="Keep all junctions per multi-way LSV cluster.")
    p_mk.add_argument("--out", required=True, help="Output TSV path.")
    p_mk.add_argument("--plot", default=None, help="Optional path to save observed-only splice marker dotplot.")
    p_mk.add_argument("--plot-top-n", type=int, default=4, help="Top markers per group to show in dotplot.")

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "build-starsolo":
        adata = io_mod.from_starsolo(
            internal_sj_dir=args.internal_sj,
            umi_sj_dir=args.umi_sj,
            gtf_path=args.gtf,
            representation=args.representation,
            min_cells_event=args.min_cells,
        )
        io_mod.write_h5ad(adata, args.out)
        print(f"[sc-psi-clust] Built {adata.shape[0]} cells x {adata.shape[1]} events -> {args.out}")
        return 0

    if args.command == "cluster":
        adata = io_mod.read_h5ad(args.input)
        adata = pp.select_events(adata, min_cells=args.min_cells)
        fac.masked_binomial_mf(
            adata,
            n_components=args.n_components,
            n_cap=args.n_cap,
            batch_keys=args.batch_keys,
        )
        tl.neighbors(adata, use_rep="X_psi_mf", metric="cosine")
        tl.leiden(adata, resolution=args.resolution, target_k=args.target_k)
        tl.umap(adata, use_rep="X_psi_mf", metric="cosine")
        if args.with_tsne:
            tl.tsne(adata, use_rep="X_psi_mf", metric="cosine")
        io_mod.write_h5ad(adata, args.out)
        print(f"[sc-psi-clust] Clustered {adata.shape[0]} cells x {adata.shape[1]} events -> {args.out}")
        return 0

    if args.command == "audit":
        adata = io_mod.read_h5ad(args.input)
        adata = pp.select_events(adata, min_cells=50)
        report = audit_mod.null_leakage_audit(
            adata,
            labels_key=args.labels_key,
            null_model=args.null_model,
            n_seeds=args.n_seeds,
            batch_keys=args.batch_keys,
        )
        print(report.summary())
        if args.json_out:
            out_p = Path(args.json_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report.to_dict(), indent=2))
        return 0 if report.passed else 2

    if args.command == "dpsi":
        adata = io_mod.read_h5ad(args.input)
        df = tl.donor_dpsi(
            adata,
            group_key=args.group_key,
            donor_key=args.donor_key,
            group_a=args.group_a,
            group_b=args.group_b,
            min_reads_per_donor=args.min_reads,
            min_paired_donors=args.min_donors,
        )
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_p, sep="\t", index=False)
        print(f"[sc-psi-clust] Wrote {len(df)} donor-paired splicing events -> {out_p}")
        return 0

    if args.command == "markers":
        adata = io_mod.read_h5ad(args.input)
        df = markers_mod.find_splice_markers(
            adata,
            group_key=args.group_key,
            donor_key=args.donor_key,
            groups=args.groups,
            reference=args.reference,
            method=args.method,
            fallback_rare_groups=args.fallback_rare,
            min_reads_per_donor=args.min_reads,
            min_donors=args.min_donors,
            min_abs_dpsi=args.min_abs_dpsi,
            max_fdr=args.max_fdr,
            deduplicate_lsv=not args.no_dedup_lsv,
            top_n=args.top_n,
            sort_by=args.sort_by,
        )
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_p, sep="\t", index=False)
        print(f"[sc-psi-clust] Wrote {len(df)} splice markers across {df['group'].nunique() if len(df) else 0} groups -> {out_p}")
        if args.plot and len(df) > 0:
            pl_mod.splice_markers(
                adata,
                group_key=args.group_key,
                markers=df,
                top_n=args.plot_top_n,
                groups=args.groups,
                save=args.plot,
            )
            print(f"[sc-psi-clust] Saved marker dotplot -> {args.plot}")
        return 0

    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
