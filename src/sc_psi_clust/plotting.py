"""Clean matplotlib visualization helpers for splicing-only embeddings, audits, and dPSI."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import anndata as ad
import numpy as np
import pandas as pd

from .audit import AuditReport


def _require_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Install plotting extras (`pip install sc-psi-clust[plot]`) to use sc_psi_clust.pl.") from exc


def embedding(
    adata: ad.AnnData,
    basis: str = "umap",
    color: str | Sequence[str] = "leiden",
    save: Optional[str | Path] = None,
    figsize_per_panel: tuple[float, float] = (5.2, 4.6),
    point_size: float = 5.0,
    alpha: float = 0.75,
):
    """Plot 2D splicing-only UMAP or t-SNE colored by one or more ``adata.obs`` columns."""
    plt = _require_matplotlib()
    key = basis if basis in adata.obsm else f"X_{basis}"
    if key not in adata.obsm:
        raise KeyError(f"Basis '{key}' not found in adata.obsm ({list(adata.obsm.keys())}).")
    coords = np.asarray(adata.obsm[key], dtype=np.float32)

    cols = [color] if isinstance(color, str) else list(color)
    fig, axes = plt.subplots(1, len(cols), figsize=(figsize_per_panel[0] * len(cols), figsize_per_panel[1]), squeeze=False)
    palette = plt.get_cmap("tab20").colors

    rng = np.random.default_rng(42)
    order = rng.permutation(len(coords))

    for ax, col in zip(axes[0], cols):
        vals = adata.obs[col]
        if pd.api.types.is_numeric_dtype(vals) and not isinstance(vals.dtype, pd.CategoricalDtype):
            sc = ax.scatter(
                coords[order, 0], coords[order, 1], c=vals.to_numpy()[order],
                s=point_size, alpha=alpha, cmap="viridis", linewidths=0, rasterized=True
            )
            fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
        else:
            cats = pd.Categorical(vals.astype(str))
            codes = cats.codes
            c_arr = np.array([palette[c % len(palette)] for c in codes])
            ax.scatter(coords[order, 0], coords[order, 1], c=c_arr[order], s=point_size, alpha=alpha, linewidths=0, rasterized=True)
            handles = [
                plt.Line2D([], [], marker="o", linestyle="None", markersize=5.5, color=palette[i % len(palette)], label=str(cat))
                for i, cat in enumerate(cats.categories[:16])
            ]
            ax.legend(handles=handles, frameon=False, fontsize=7.5, loc="best", ncol=1 if len(handles) <= 8 else 2)
        ax.set_title(f"Splicing-Only {basis.upper()}: {col}", fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout()
    if save is not None:
        out = Path(save)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")
    return fig


def leakage_audit(report: AuditReport, save: Optional[str | Path] = None):
    """Plot Real vs Constant-PSI Null vs Mask-Only ARI & kNN purity summary bar chart."""
    plt = _require_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.0))

    labels = ["Deconfounded\nSplicing (Real)", f"Constant-PSI Null\n({report.null_model})"]
    aris = [report.real_ari, report.null_ari_mean]
    purs = [100 * report.real_knn_purity, 100 * report.null_knn_purity_mean]
    colors = ["#0072B2", "#BE123C"]
    if report.mask_only_ari is not None:
        labels.append("Binary Mask\nI(N>0) Only")
        aris.append(report.mask_only_ari)
        purs.append(100 * (report.mask_only_knn_purity or 0.0))
        colors.append("#D55E00")

    x = np.arange(len(labels))
    bars1 = ax1.bar(x, aris, color=colors, width=0.55)
    ax1.axhline(report.ari_threshold, color="#009E73", linestyle="--", linewidth=1.0, label=f"Null pass <= {report.ari_threshold}")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Adjusted Rand Index (ARI)")
    ax1.set_ylim(-0.05, max(1.0, max(aris) + 0.12))
    ax1.set_title("Clustering ARI: Real vs Null", fontweight="bold")
    ax1.legend(frameon=False, fontsize=8)
    for b, v in zip(bars1, aris):
        ax1.text(b.get_x() + b.get_width() / 2, max(v, 0) + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    bars2 = ax2.bar(x, purs, color=colors, width=0.55)
    ax2.axhline(100 * report.chance_knn_purity, color="#64748B", linestyle="--", linewidth=1.0, label=f"Random chance ({100*report.chance_knn_purity:.1f}%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("kNN Label Purity (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title(f"Local kNN Purity ({'PASS' if report.passed else 'FAIL'})", fontweight="bold")
    ax2.legend(frameon=False, fontsize=8)
    for b, v in zip(bars2, purs):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.suptitle(f"sc-psi-clust Zero-Leakage Audit ('{report.labels_key}', Null PC Var Ratio = {report.null_pc_var_ratio:.2f}x)", fontweight="bold")
    fig.tight_layout()
    if save is not None:
        out = Path(save)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")
    return fig
