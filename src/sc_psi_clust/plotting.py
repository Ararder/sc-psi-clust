"""Clean matplotlib visualization helpers for splicing-only embeddings, audits, and dPSI."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._data import DEFAULT_K_LAYER, DEFAULT_N_LAYER, get_kn_layers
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


def splice_markers(
    adata: ad.AnnData,
    group_key: str,
    markers: pd.DataFrame | str = "splice_markers",
    top_n: int = 4,
    groups: Optional[Sequence[str]] = None,
    pure_only: bool = False,
    specific_only: bool = False,
    direction: str = "both",
    min_reads_display: float = 5.0,
    cmap: str = "RdBu_r",
    title: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
    k_layer: str = DEFAULT_K_LAYER,
    n_layer: str = DEFAULT_N_LAYER,
    save: Optional[str | Path] = None,
):
    """Observed-only splicing marker dotplot (color = mean observed PSI, size = % cells with N > 0).

    Missing / unobserved entries (``N == 0``) are never imputed: groups with fewer than
    ``min_reads_display`` total junction reads at a locus are left blank.
    """
    plt = _require_matplotlib()
    if isinstance(markers, str):
        if markers not in adata.uns or "markers" not in adata.uns[markers]:
            raise KeyError(
                f"Markers key '{markers}' not found in adata.uns; run sc_psi_clust.tl.find_splice_markers first."
            )
        df = adata.uns[markers]["markers"].copy()
    else:
        df = markers.copy()

    if len(df) == 0:
        raise ValueError("No markers available to plot.")

    if pure_only and "is_pure_splicing_marker" in df.columns:
        df = df.loc[df["is_pure_splicing_marker"].fillna(False)].copy()
    if specific_only and "is_group_specific" in df.columns:
        df = df.loc[df["is_group_specific"].fillna(False)].copy()
    if direction == "up":
        df = df.loc[df["dpsi"] > 0].copy()
    elif direction == "down":
        df = df.loc[df["dpsi"] < 0].copy()

    raw_grp = adata.obs[group_key]
    valid_cell = pd.notna(raw_grp).to_numpy()
    grp_str = raw_grp.astype(str).to_numpy()
    if groups is None:
        if isinstance(raw_grp.dtype, pd.CategoricalDtype):
            row_groups = [str(c) for c in raw_grp.cat.categories if np.any(valid_cell & (grp_str == str(c)))]
        else:
            row_groups = sorted(np.unique(grp_str[valid_cell]).tolist())
    else:
        row_groups = [str(g) for g in groups if np.any(valid_cell & (grp_str == str(g)))]

    # Select up to top_n unique splice events per group (in row_groups order)
    var_to_idx = {str(v): i for i, v in enumerate(adata.var_names)}
    sel_events: List[str] = []
    sel_labels: List[str] = []
    sel_owner: List[str] = []
    seen: set[str] = set()

    has_pure = "is_pure_splicing_marker" in df.columns
    for g in row_groups:
        sub = df.loc[df["group"].astype(str) == g]
        picked = 0
        for _, row in sub.iterrows():
            eid = str(row["event_id"])
            if eid in seen or eid not in var_to_idx:
                continue
            seen.add(eid)
            sel_events.append(eid)
            lbl = str(row["marker_label"]) if "marker_label" in row and str(row["marker_label"]) else eid
            if len(lbl) > 28:
                lbl = lbl[:25] + "..."
            if has_pure and bool(row.get("is_pure_splicing_marker", False)):
                lbl = f"{lbl} *"
            sel_labels.append(lbl)
            sel_owner.append(g)
            picked += 1
            if picked >= int(top_n):
                break

    if len(sel_events) == 0:
        raise ValueError("No matching marker events found in adata.var_names for the selected groups/filters.")

    ev_indices = np.array([var_to_idx[e] for e in sel_events], dtype=np.int32)
    K, N = get_kn_layers(adata, k_layer=k_layer, n_layer=n_layer)
    K_sub = K[:, ev_indices].tocsr()
    N_sub = N[:, ev_indices].tocsr()
    O_sub = N_sub.copy()
    O_sub.data = (O_sub.data > 0).astype(np.float32)
    O_sub.eliminate_zeros()

    g_to_r = {g: i for i, g in enumerate(row_groups)}
    keep_cells = np.where(valid_cell & np.isin(grp_str, row_groups))[0]
    r_codes = np.array([g_to_r[grp_str[i]] for i in keep_cells], dtype=np.int32)
    M = sp.csr_matrix(
        (np.ones(len(keep_cells), dtype=np.float32), (r_codes, keep_cells)),
        shape=(len(row_groups), adata.n_obs),
    )
    G_K = (M @ K_sub).toarray().astype(np.float64)
    G_N = (M @ N_sub).toarray().astype(np.float64)
    G_O = (M @ O_sub).toarray().astype(np.float64)
    G_sz = np.bincount(r_codes, minlength=len(row_groups)).astype(np.float64)

    mean_psi = np.where(G_N >= float(min_reads_display), G_K / np.maximum(G_N, 1e-8), np.nan)
    pct_obs = G_O / np.maximum(G_sz[:, None], 1.0)

    n_rows, n_cols = len(row_groups), len(sel_events)
    if figsize is None:
        w = max(7.5, min(22.0, 0.48 * n_cols + 3.4))
        h = max(3.6, min(12.0, 0.42 * n_rows + 2.4))
        figsize = (w, h)

    fig, ax = plt.subplots(figsize=figsize)
    xs, ys, cs, ss = [], [], [], []
    for r in range(n_rows):
        for c in range(n_cols):
            val = mean_psi[r, c]
            if not np.isfinite(val):
                continue
            xs.append(c)
            ys.append(r)
            cs.append(val)
            ss.append(18.0 + 210.0 * np.clip(pct_obs[r, c], 0.0, 1.0))

    sc = ax.scatter(
        xs, ys, c=cs, s=ss, cmap=cmap, vmin=0.0, vmax=1.0,
        edgecolors="#1E293B", linewidths=0.45, zorder=3,
    )

    # Vertical separators and top group labels
    spans: List[Tuple[str, int, int]] = []
    cur_g = sel_owner[0]
    start_c = 0
    for c_idx in range(1, n_cols):
        if sel_owner[c_idx] != cur_g:
            spans.append((cur_g, start_c, c_idx - 1))
            ax.axvline(c_idx - 0.5, color="#CBD5E1", linestyle="--", linewidth=0.8, zorder=1)
            cur_g = sel_owner[c_idx]
            start_c = c_idx
    spans.append((cur_g, start_c, n_cols - 1))

    has_long_top = any((c1 - c0) < 2 and len(g_name) > 8 for g_name, c0, c1 in spans)
    for g_name, c0, c1 in spans:
        mid = 0.5 * (c0 + c1)
        short_g = g_name if len(g_name) <= 18 else (g_name[:15] + "...")
        ax.text(
            mid, -0.78, short_g, ha="left" if has_long_top else "center", va="bottom",
            fontsize=7.6, fontweight="bold", color="#0F172A",
            rotation=32 if has_long_top else 0,
        )

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(sel_labels, rotation=45, ha="right", fontsize=7.8)
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels([f"{g} (n={int(G_sz[i])})" for i, g in enumerate(row_groups)], fontsize=8.5)
    ax.set_xlim(-0.6, n_cols - 0.4)
    ax.set_ylim(n_rows - 0.45, -0.65)
    ax.grid(axis="y", color="#F1F5F9", linewidth=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    cbar = fig.colorbar(sc, ax=ax, fraction=0.022, pad=0.025, shrink=0.48, anchor=(0.0, 1.0))
    cbar.set_label("Observed Mean PSI", fontsize=8.3)
    cbar.ax.tick_params(labelsize=7.5)

    # Size legend cleanly placed in lower-right below colorbar (zero overlap)
    size_handles = [
        ax.scatter([], [], s=18.0 + 210.0 * frac, color="#64748B", edgecolors="#1E293B", linewidths=0.45, label=f"{int(100*frac)}%")
        for frac in (0.10, 0.35, 0.70, 1.00)
    ]
    ax.legend(
        handles=size_handles,
        title="% Cells Obs\n(N > 0)",
        title_fontsize=7.6,
        fontsize=7.4,
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(1.02, 0.0),
        labelspacing=0.95,
        handletextpad=0.6,
    )

    ttl = title or f"Top Differentiating Splice Sites Across '{group_key}'"
    if has_pure:
        ttl += "  (* = pure co-expressed isoform switch)"
    fig.suptitle(ttl, fontweight="bold", fontsize=10.5, y=1.02 if has_long_top else 0.99)
    fig.tight_layout(rect=(0.0, 0.0, 0.98, 0.93 if has_long_top else 0.95))

    if save is not None:
        out = Path(save)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")
    return fig
