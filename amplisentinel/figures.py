"""Deterministic publication-grade SVG & PNG figure engine (`amplisentinel figure`).

Renders reproducible vector (SVG) and raster (PNG, >= 300 DPI) figures directly
from workspace analysis tables using Matplotlib's headless ``Agg`` backend with
fixed SVG hash salt and timestamp-free metadata so repeated runs produce
bit-for-bit identical SHA-256 digests.

Supported subcommands:
- ``figure pcoa``: 2D PCoA ordination with group centroids, 95% confidence
  ellipses, optional secondary shape variable, and axis % variance explained.
- ``figure rarefaction``: Sequencing-depth rarefaction curves with named
  uncertainty ribbons (95% CI or SD) and optional depth retention markers.
- ``figure taxa-bar``: Stacked relative-abundance barplots (top-N taxa + Other),
  with optional taxonomy rank collapse, metadata grouping, or group means.
- ``figure volcano``: Side-by-side Volcano and MA plots from ``diff-abund``,
  ``aldex``, ``maaslin``, or ``da-consensus`` TSV tables.
- ``figure heatmap``: Hierarchically clustered CLR/z-score feature heatmap with
  dendrograms and aligned metadata color strips.
- ``figure network``: Signed co-occurrence network with deterministic seeded
  force-directed or circular layout, degree sizing, and community colors.
- ``figure richness``: Hill interpolation/extrapolation (q=0, 1, 2) and
  sample-based species accumulation curves with 95% permutation CI ribbons.

Data only: labels report mathematical quantities, counts, thresholds, and
hashes; never emits interpretive or evaluative words.
"""

from __future__ import annotations

import io
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage

from .choices import FIGURES_CI_MODES as CI_MODES
from .choices import FIGURES_FORMATS as FORMATS
from .choices import FIGURES_HEATMAP_LINKAGES as HEATMAP_LINKAGES
from .choices import FIGURES_HEATMAP_SCALES as HEATMAP_SCALES
from .choices import FIGURES_NETWORK_LAYOUTS as NETWORK_LAYOUTS
from .choices import FIGURES_PALETTES as PALETTES
from .choices import FIGURES_RAREFACTION_METRICS as RAREFACTION_METRICS
from .choices import FIGURES_VOLCANO_MODES as VOLCANO_MODES
from .common import (
    column_separator,
    load_distance_matrix,
    read_labeled_tsv,
    read_metadata,
    refuse_duplicate_ids,
    require_finite,
    safe_prefix,
    sha256_file,
    utc_iso,
    write_bytes_atomic,
    write_json_atomic,
)
from .compositional import CompositionalRefused, compute_clr, load_feature_table
from .diversity import _pcoa_from_distance
from .taxonomy import RANKS, TaxonomyRefused, _load_taxonomy_rows, require_rank
from .workspace import Workspace

# Colorblind-safe Okabe-Ito palette (excluding pale yellow from first slots)
OKABE_ITO: tuple[str, ...] = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#CC79A7",
    "#56B4E9",
    "#F0E442",
    "#999999",
)
TOL_BRIGHT: tuple[str, ...] = (
    "#4477AA",
    "#EE6677",
    "#228833",
    "#CCBB44",
    "#66CCEE",
    "#AA3377",
    "#BBBBBB",
)
MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "<", ">", "h")

_SVG_HASHSALT = "amplisentinel-v2"


class FigureRefused(Exception):
    """Publication figure generation could not start."""


def _normalize_figure_prefix(prefix: str | None, default_kind: str) -> str:
    if prefix is None:
        return f"figure_{default_kind}"
    cleaned = safe_prefix(prefix, FigureRefused)
    assert cleaned is not None
    if cleaned.startswith("figure_"):
        return cleaned
    return safe_prefix(f"figure_{cleaned}", FigureRefused) or f"figure_{default_kind}"


def _validate_render_params(
    *,
    fmt: str,
    palette: str,
    width: float,
    height: float,
    dpi: int,
    font_size: float,
) -> None:
    if fmt not in FORMATS:
        raise FigureRefused(f"formato inválido: {fmt!r}; aceitos: {', '.join(FORMATS)}")
    if palette not in PALETTES:
        raise FigureRefused(f"paleta inválida: {palette!r}; aceitas: {', '.join(PALETTES)}")
    require_finite(FigureRefused, width=width, height=height, font_size=font_size)
    if not (2.0 <= float(width) <= 24.0):
        raise FigureRefused(f"width precisa estar entre 2.0 e 24.0 polegadas (recebido: {width})")
    if not (2.0 <= float(height) <= 24.0):
        raise FigureRefused(f"height precisa estar entre 2.0 e 24.0 polegadas (recebido: {height})")
    if not isinstance(dpi, int) or isinstance(dpi, bool) or not (72 <= dpi <= 1200):
        raise FigureRefused(f"dpi precisa ser inteiro entre 72 e 1200 (recebido: {dpi})")
    if not (6.0 <= float(font_size) <= 24.0):
        raise FigureRefused(f"font_size precisa estar entre 6.0 e 24.0 pt (recebido: {font_size})")


def _extend_colors(base: tuple[str, ...], n: int) -> list[str]:
    """First `n` colors: the base ones, then darker and lighter versions of them, so that no two are the same."""
    colors = list(base)
    # The grays stay out: a lighter gray is the color of "Other".
    tinted = [np.array(matplotlib.colors.to_rgb(c)) for c in base if len(set(matplotlib.colors.to_rgb(c))) > 1]
    for toward, share in ((0.0, 0.40), (1.0, 0.50), (0.0, 0.65), (1.0, 0.25)):
        colors += [matplotlib.colors.to_hex(c * (1.0 - share) + toward * share) for c in tinted]
    return [colors[i % len(colors)] for i in range(n)]


def _palette_colors(palette: str, n: int) -> list[str]:
    if n <= 0:
        return []
    if palette == "okabe_ito":
        return _extend_colors(OKABE_ITO, n)
    if palette == "tol_bright":
        return _extend_colors(TOL_BRIGHT, n)
    cmap = matplotlib.colormaps[palette]
    if n == 1:
        positions = [0.5]
    else:
        positions = np.linspace(0.08, 0.92, n).tolist()
    return [matplotlib.colors.to_hex(cmap(p)) for p in positions]


def _rc_params(font_size: float) -> dict[str, Any]:
    fs = float(font_size)
    return {
        "svg.hashsalt": _SVG_HASHSALT,
        "svg.fonttype": "none",
        # The SVG names both, so that a computer without DejaVu Sans does not fall back to a serif font.
        "font.family": ["sans-serif"],
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": fs,
        "axes.titlesize": fs + 1.5,
        "axes.labelsize": fs,
        "xtick.labelsize": max(7.0, fs - 1.0),
        "ytick.labelsize": max(7.0, fs - 1.0),
        "legend.fontsize": max(7.0, fs - 1.0),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "grid.color": "#d9e2ec",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "savefig.facecolor": "#ffffff",
        "path.simplify": True,
    }


def _load_metadata(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FigureRefused(f"arquivo de metadados não encontrado: {path}")
    sep = column_separator(path)
    df = read_metadata(path, FigureRefused, sep=sep)
    if df.empty:
        raise FigureRefused(f"arquivo de metadados está vazio: {path}")
    first = df.columns[0]
    df = df.loc[~df[first].astype(str).str.strip().str.startswith("#q2:")].copy()
    id_col = next(
        (c for c in ("sample", "ID", "sample_id", "sample-id") if c in df.columns),
        first,
    )
    df[id_col] = df[id_col].astype(str).str.strip()
    refuse_duplicate_ids(df[id_col], FigureRefused, what="metadados")
    return df.set_index(id_col)


def _sibling(path: Path, ending: str, other: str) -> Path | None:
    """The other table of the same analysis: `x_edges.tsv` goes with `x_nodes.tsv`, never with the one of `y`."""
    if not path.name.endswith(ending):
        return None
    found = path.with_name(path.name[: -len(ending)] + other)
    return found if found.is_file() else None


def _without_metadata(sample_ids: Any, meta: pd.DataFrame) -> list[str]:
    """Samples that the figure leaves out because the metadata has no row for them."""
    return sorted(str(s) for s in set(sample_ids) if s not in meta.index)


def _save_and_record(
    ws: Workspace,
    *,
    fig: Figure,
    figure_type: str,
    out_pfx: str,
    title: str,
    fmt: str,
    palette: str,
    width: float,
    height: float,
    dpi: int,
    font_size: float,
    seed: int,
    parameters: dict[str, Any],
    summary: dict[str, Any],
    sources: dict[str, dict[str, str]],
) -> dict[str, Any]:
    fig_dir = ws.metrics_dir / "figures"
    artifacts: dict[str, dict[str, Any]] = {}

    with matplotlib.rc_context(_rc_params(font_size)):
        FigureCanvasAgg(fig)
        if fmt in ("svg", "both"):
            svg_buf = io.BytesIO()
            fig.savefig(
                svg_buf,
                format="svg",
                metadata={"Date": None, "Creator": "AmpliSentinel", "Title": title},
                bbox_inches="tight",
                pad_inches=0.15,
            )
            svg_bytes = svg_buf.getvalue()
            svg_path = fig_dir / f"{out_pfx}.svg"
            svg_sha = write_bytes_atomic(svg_path, svg_bytes)
            artifacts["svg"] = {
                "path": str(svg_path),
                "sha256": svg_sha,
                "bytes": len(svg_bytes),
            }

        if fmt in ("png", "both"):
            png_buf = io.BytesIO()
            fig.savefig(
                png_buf,
                format="png",
                dpi=int(dpi),
                metadata={"Software": "AmpliSentinel", "Title": title},
                bbox_inches="tight",
                pad_inches=0.15,
            )
            png_bytes = png_buf.getvalue()
            png_path = fig_dir / f"{out_pfx}.png"
            png_sha = write_bytes_atomic(png_path, png_bytes)
            artifacts["png"] = {
                "path": str(png_path),
                "sha256": png_sha,
                "bytes": len(png_bytes),
            }

    out_path = ws.metrics_dir / f"{out_pfx}.json"
    payload: dict[str, Any] = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "prefix": out_pfx,
        "figure_type": figure_type,
        "title": title,
        "palette": palette,
        "format": fmt,
        "dpi": int(dpi),
        "width_in": float(width),
        "height_in": float(height),
        "font_size_pt": float(font_size),
        "seed": int(seed),
        "matplotlib_version": str(matplotlib.__version__),
        "parameters": parameters,
        "summary": summary,
        "sources": sources,
        "artifacts": artifacts,
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "figure_recorded",
        {
            "run": out_pfx,
            "figure_type": figure_type,
            "title": title,
            "palette": palette,
            "format": fmt,
            "dpi": int(dpi),
            "width_in": float(width),
            "height_in": float(height),
            "font_size_pt": float(font_size),
            "seed": int(seed),
            "summary": summary,
            "sources": sources,
            "artifacts": artifacts,
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {
        "output": {"path": str(out_path), "sha256": out_sha},
        **payload,
    }


# ---------------------------------------------------------------------------
# 1. PCoA ordination figure (`figure pcoa`)
# ---------------------------------------------------------------------------


def _parse_axes_pair(axes: str) -> tuple[int, int]:
    parts = [p.strip() for p in axes.split(",") if p.strip()]
    if len(parts) != 2:
        raise FigureRefused(f"--axes deve informar dois eixos separados por vírgula (ex.: 1,2): {axes!r}")
    try:
        a1, a2 = int(parts[0]), int(parts[1])
    except ValueError:
        raise FigureRefused(f"--axes deve conter inteiros >= 1: {axes!r}") from None
    if a1 < 1 or a2 < 1 or a1 == a2:
        raise FigureRefused(f"--axes exige dois eixos distintos >= 1 (recebido: {a1}, {a2})")
    return a1, a2


def _confidence_ellipse(
    x: np.ndarray, y: np.ndarray, level: float
) -> tuple[float, float, float, float, float] | None:
    """Return (cx, cy, width, height, angle_deg) for a 2D chi-square confidence ellipse."""
    if x.size < 3:
        return None
    cov = np.cov(x, y, ddof=1)
    if not np.all(np.isfinite(cov)):
        return None
    eigvals, eigvecs = np.linalg.eigh(cov)
    if eigvals[1] <= 1e-12 or eigvals[0] <= 1e-12:
        return None
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    scale = float(stats.chi2.ppf(level, df=2))
    width = 2.0 * math.sqrt(max(scale * float(eigvals[0]), 0.0))
    height = 2.0 * math.sqrt(max(scale * float(eigvals[1]), 0.0))
    angle_deg = math.degrees(math.atan2(float(eigvecs[1, 0]), float(eigvecs[0, 0])))
    return float(np.mean(x)), float(np.mean(y)), width, height, angle_deg


def run_figure_pcoa(
    ws: Workspace,
    *,
    dist_path: Path | None = None,
    pcoa_path: Path | None = None,
    beta_json_path: Path | None = None,
    metadata_path: Path | None = None,
    group_col: str | None = None,
    shape_col: str | None = None,
    axes: str = "1,2",
    ellipse_level: float = 0.95,
    no_ellipse: bool = False,
    metric_label: str | None = None,
    title: str | None = None,
    palette: str = "okabe_ito",
    fmt: str = "both",
    width: float = 7.2,
    height: float = 5.2,
    dpi: int = 300,
    font_size: float = 9.0,
    seed: int = 42,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Render deterministic 2D PCoA ordination with centroids and confidence ellipses."""
    _validate_render_params(
        fmt=fmt, palette=palette, width=width, height=height, dpi=dpi, font_size=font_size
    )
    require_finite(FigureRefused, ellipse_level=ellipse_level)
    if not no_ellipse and not (0.0 < float(ellipse_level) < 1.0):
        raise FigureRefused(f"ellipse_level precisa estar entre 0 e 1 (recebido: {ellipse_level})")
    if dist_path is None and pcoa_path is None:
        raise FigureRefused("informe --dist (matriz de distância) ou --pcoa (tabela de coordenadas)")
    if dist_path is not None and pcoa_path is not None:
        raise FigureRefused("informe apenas um entre --dist e --pcoa")

    ax1, ax2 = _parse_axes_pair(axes)
    out_pfx = _normalize_figure_prefix(prefix, "pcoa")
    sources: dict[str, dict[str, str]] = {}
    prop_explained: list[float] = []

    if dist_path is not None:
        dist_df = load_distance_matrix(dist_path, FigureRefused)
        if dist_df.shape[0] < 3:
            raise FigureRefused("PCoA requer pelo menos 3 amostras na matriz de distância")
        coords_arr, prop_explained, _ = _pcoa_from_distance(
            dist_df.to_numpy(dtype=float), max_axes=max(ax1, ax2, 10)
        )
        pc_cols = [f"PC{i + 1}" for i in range(coords_arr.shape[1])]
        coords_df = pd.DataFrame(coords_arr, index=list(dist_df.index), columns=pc_cols)
        sources["distance_matrix"] = {"path": str(dist_path), "sha256": sha256_file(dist_path)}
    else:
        assert pcoa_path is not None
        if not pcoa_path.is_file():
            raise FigureRefused(f"tabela PCoA não encontrada: {pcoa_path}")
        raw_pcoa = read_labeled_tsv(pcoa_path, FigureRefused, index=True)
        if raw_pcoa.empty or raw_pcoa.shape[1] < 2:
            raise FigureRefused(f"tabela PCoA precisa ter >= 2 colunas numéricas: {pcoa_path}")
        raw_pcoa.index = raw_pcoa.index.astype(str).str.strip()
        refuse_duplicate_ids(raw_pcoa.index, FigureRefused, what="tabela PCoA")
        try:
            coords_df = raw_pcoa.apply(pd.to_numeric, errors="raise")
        except (ValueError, TypeError) as exc:
            raise FigureRefused(f"tabela PCoA contém valores não numéricos: {exc}") from None
        if not np.all(np.isfinite(coords_df.to_numpy(dtype=float))):
            raise FigureRefused(f"tabela PCoA contém NaN ou infinito: {pcoa_path}")
        sources["pcoa_table"] = {"path": str(pcoa_path), "sha256": sha256_file(pcoa_path)}
        bjson = beta_json_path
        if bjson is None and pcoa_path.name.endswith("_pcoa.tsv"):
            cand = pcoa_path.with_name(pcoa_path.name.replace("_pcoa.tsv", ".json"))
            if cand.is_file():
                bjson = cand
        if bjson is not None:
            if not bjson.is_file():
                raise FigureRefused(f"arquivo --beta-json não encontrado: {bjson}")
            try:
                bdata = json.loads(bjson.read_text(encoding="utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise FigureRefused(f"JSON malformado em {bjson}: {exc}") from None
            prop_explained = [float(v) for v in (bdata.get("pcoa_proportion_explained") or [])]
            if metric_label is None and bdata.get("metric"):
                metric_label = str(bdata["metric"])
            sources["beta_json"] = {"path": str(bjson), "sha256": sha256_file(bjson)}

    max_req = max(ax1, ax2)
    if coords_df.shape[1] < max_req:
        raise FigureRefused(
            f"eixo solicitado PC{max_req} indisponível (eixos positivos presentes: {coords_df.shape[1]})"
        )

    col_x = coords_df.columns[ax1 - 1]
    col_y = coords_df.columns[ax2 - 1]
    sample_ids = list(coords_df.index)

    group_series: pd.Series | None = None
    shape_series: pd.Series | None = None
    left_out: list[str] = []
    if metadata_path is not None:
        meta = _load_metadata(metadata_path)
        sources["metadata"] = {"path": str(metadata_path), "sha256": sha256_file(metadata_path)}
        common = [s for s in sample_ids if s in meta.index]
        if len(common) < 3:
            raise FigureRefused("menos de 3 amostras em comum entre coordenadas PCoA e metadados")
        left_out = _without_metadata(sample_ids, meta)
        coords_df = coords_df.loc[common]
        sample_ids = common
        if group_col:
            if group_col not in meta.columns:
                raise FigureRefused(f"coluna '{group_col}' ausente nos metadados: {metadata_path}")
            group_series = meta.loc[common, group_col].fillna("NA").astype(str).str.strip()
        if shape_col:
            if shape_col not in meta.columns:
                raise FigureRefused(f"coluna '{shape_col}' ausente nos metadados: {metadata_path}")
            shape_series = meta.loc[common, shape_col].fillna("NA").astype(str).str.strip()
    elif group_col or shape_col:
        raise FigureRefused("--group-col e --shape-col exigem --metadata")

    x_vals = coords_df[col_x].to_numpy(dtype=float)
    y_vals = coords_df[col_y].to_numpy(dtype=float)

    xlabel = (
        f"PC{ax1} ({prop_explained[ax1 - 1] * 100.0:.1f}%)"
        if len(prop_explained) >= ax1
        else str(col_x)
    )
    ylabel = (
        f"PC{ax2} ({prop_explained[ax2 - 1] * 100.0:.1f}%)"
        if len(prop_explained) >= ax2
        else str(col_y)
    )
    fig_title = title or (
        f"PCoA Ordination ({metric_label})" if metric_label else "PCoA Ordination"
    )

    ellipses_drawn: list[str] = []
    group_counts: dict[str, int] = {}

    with matplotlib.rc_context(_rc_params(font_size)):
        fig = Figure(figsize=(width, height))
        ax = fig.add_subplot(111)
        ax.axhline(0.0, color="#cbd5e0", linewidth=0.7, linestyle=":", zorder=1)
        ax.axvline(0.0, color="#cbd5e0", linewidth=0.7, linestyle=":", zorder=1)
        ax.grid(True, alpha=0.5, zorder=0)

        if group_series is not None:
            groups = sorted(group_series.unique().tolist())
            colors = _palette_colors(palette, len(groups))
            color_map = dict(zip(groups, colors))
            shape_levels = sorted(shape_series.unique().tolist()) if shape_series is not None else None
            shape_map = (
                {lv: MARKERS[i % len(MARKERS)] for i, lv in enumerate(shape_levels)}
                if shape_levels is not None
                else {g: MARKERS[i % len(MARKERS)] for i, g in enumerate(groups)}
            )

            for g in groups:
                g_mask = (group_series == g).to_numpy()
                gx = x_vals[g_mask]
                gy = y_vals[g_mask]
                group_counts[g] = int(gx.size)
                col = color_map[g]

                if shape_series is not None and shape_levels is not None:
                    g_shapes = shape_series.to_numpy()[g_mask]
                    for slv in shape_levels:
                        sm = g_shapes == slv
                        if np.any(sm):
                            ax.scatter(
                                gx[sm],
                                gy[sm],
                                c=col,
                                marker=shape_map[slv],
                                s=42,
                                alpha=0.85,
                                edgecolors="#ffffff",
                                linewidths=0.5,
                                zorder=3,
                            )
                else:
                    ax.scatter(
                        gx,
                        gy,
                        c=col,
                        marker=shape_map[g],
                        s=44,
                        alpha=0.85,
                        edgecolors="#ffffff",
                        linewidths=0.5,
                        zorder=3,
                    )

                # Group centroid
                cx, cy = float(np.mean(gx)), float(np.mean(gy))
                ax.scatter(
                    [cx],
                    [cy],
                    c=col,
                    marker="D",
                    s=72,
                    edgecolors="#1a202c",
                    linewidths=1.0,
                    zorder=5,
                )

                if not no_ellipse:
                    ell = _confidence_ellipse(gx, gy, float(ellipse_level))
                    if ell is not None:
                        ecx, ecy, ew, eh, eang = ell
                        patch = Ellipse(
                            (ecx, ecy),
                            width=ew,
                            height=eh,
                            angle=eang,
                            facecolor=col,
                            edgecolor=col,
                            alpha=0.14,
                            linewidth=1.2,
                            zorder=2,
                        )
                        ax.add_patch(patch)
                        border = Ellipse(
                            (ecx, ecy),
                            width=ew,
                            height=eh,
                            angle=eang,
                            facecolor="none",
                            edgecolor=col,
                            linestyle="--",
                            linewidth=1.0,
                            zorder=2,
                        )
                        ax.add_patch(border)
                        ellipses_drawn.append(g)

            handles: list[Any] = [
                Line2D(
                    [0],
                    [0],
                    marker=MARKERS[i % len(MARKERS)] if shape_series is None else "o",
                    color="none",
                    markerfacecolor=color_map[g],
                    markeredgecolor="#ffffff",
                    markersize=6.5,
                    label=f"{g} (n={group_counts[g]})",
                )
                for i, g in enumerate(groups)
            ]
            if not no_ellipse and ellipses_drawn:
                handles.append(
                    Line2D(
                        [0],
                        [0],
                        color="#4a5568",
                        linestyle="--",
                        linewidth=1.0,
                        label=f"{ellipse_level * 100:g}% data ellipse",
                    )
                )
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="D",
                    color="none",
                    markerfacecolor="#4a5568",
                    markeredgecolor="#1a202c",
                    markersize=6.0,
                    label="Group centroid",
                )
            )
            if shape_series is not None and shape_levels is not None:
                for slv in shape_levels:
                    cnt = int((shape_series == slv).sum())
                    handles.append(
                        Line2D(
                            [0],
                            [0],
                            marker=shape_map[slv],
                            color="none",
                            markerfacecolor="#718096",
                            markeredgecolor="#1a202c",
                            markersize=6.0,
                            label=f"{shape_col}={slv} (n={cnt})",
                        )
                    )
            ax.legend(
                handles=handles,
                title=group_col,
                frameon=True,
                facecolor="#ffffff",
                edgecolor="#cbd5e0",
                bbox_to_anchor=(1.02, 1.0),
                loc="upper left",
            )
        else:
            col = _palette_colors(palette, 1)[0]
            ax.scatter(
                x_vals,
                y_vals,
                c=col,
                marker="o",
                s=44,
                alpha=0.85,
                edgecolors="#ffffff",
                linewidths=0.5,
                zorder=3,
                label=f"Samples (n={len(sample_ids)})",
            )
            ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e0", loc="best")

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(fig_title, pad=10)
        fig.tight_layout()

    return _save_and_record(
        ws,
        fig=fig,
        figure_type="pcoa",
        out_pfx=out_pfx,
        title=fig_title,
        fmt=fmt,
        palette=palette,
        width=width,
        height=height,
        dpi=dpi,
        font_size=font_size,
        seed=seed,
        parameters={
            "axes": [ax1, ax2],
            "group_col": group_col,
            "shape_col": shape_col,
            "ellipse_level": None if no_ellipse else float(ellipse_level),
            "metric_label": metric_label,
        },
        summary={
            "samples_plotted": len(sample_ids),
            "samples_without_metadata": left_out,
            "groups_count": len(group_counts),
            "group_counts": group_counts,
            "ellipses_drawn": ellipses_drawn,
            "variance_explained_axes": [
                round(prop_explained[ax1 - 1], 6) if len(prop_explained) >= ax1 else None,
                round(prop_explained[ax2 - 1], 6) if len(prop_explained) >= ax2 else None,
            ],
        },
        sources=sources,
    )


# ---------------------------------------------------------------------------
# 2. Rarefaction curve figure (`figure rarefaction`)
# ---------------------------------------------------------------------------


def _mean_curve(
    df: pd.DataFrame, mean_col: str, ci_mode: str, n_samples: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Depths, mean, half width of the ribbon (NaN with one sample) and where every sample is in the mean.

    A sample leaves the mean at the depths above its number of reads, and the curve can go down only for that.
    """
    agg = df.groupby("depth")[mean_col].agg(["mean", "std", "count"]).sort_index()
    count = agg["count"].to_numpy(dtype=float)
    half = agg["std"].to_numpy(dtype=float)
    if ci_mode == "ci95":
        half = 1.96 * half / np.sqrt(count)
    return agg.index.to_numpy(dtype=float), agg["mean"].to_numpy(dtype=float), half, count == n_samples


def run_figure_rarefaction(
    ws: Workspace,
    *,
    rarefaction_path: Path | None = None,
    metric: str = "observed",
    metadata_path: Path | None = None,
    group_col: str | None = None,
    ci_mode: str = "ci95",
    depth_markers: list[int] | None = None,
    title: str | None = None,
    palette: str = "okabe_ito",
    fmt: str = "both",
    width: float = 7.4,
    height: float = 4.8,
    dpi: int = 300,
    font_size: float = 9.0,
    seed: int = 42,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Render deterministic rarefaction curves with uncertainty ribbons & depth markers."""
    _validate_render_params(
        fmt=fmt, palette=palette, width=width, height=height, dpi=dpi, font_size=font_size
    )
    norm_metric = "coverage" if metric == "goods_coverage" else metric
    if norm_metric not in RAREFACTION_METRICS:
        raise FigureRefused(
            f"métrica inválida: {metric!r}; aceitas: {', '.join(RAREFACTION_METRICS)}"
        )
    if ci_mode not in CI_MODES:
        raise FigureRefused(f"ci_mode inválido: {ci_mode!r}; aceitos: {', '.join(CI_MODES)}")
    if depth_markers is not None and any(d < 1 for d in depth_markers):
        raise FigureRefused("--depth-markers exige inteiros >= 1")

    rpath = rarefaction_path or (ws.metrics_dir / "rarefaction_curve.tsv")
    if not rpath.is_file():
        raise FigureRefused(f"tabela de rarefação não encontrada: {rpath}")

    df = read_labeled_tsv(rpath, FigureRefused)
    col_prefix = "goods_coverage" if norm_metric == "coverage" else norm_metric
    mean_col = f"{col_prefix}_mean"
    req = {"sample", "depth", mean_col}
    missing = sorted(req - set(df.columns))
    if missing:
        raise FigureRefused(f"colunas obrigatórias ausentes em {rpath}: {', '.join(missing)}")
    if df.empty:
        raise FigureRefused(f"tabela de rarefação vazia: {rpath}")

    df["sample"] = df["sample"].astype(str).str.strip()
    try:
        df["depth"] = pd.to_numeric(df["depth"], errors="raise")
        df[mean_col] = pd.to_numeric(df[mean_col], errors="raise")
    except (ValueError, TypeError) as exc:
        raise FigureRefused(f"valores não numéricos em {rpath}: {exc}") from None
    if not (
        np.all(np.isfinite(df["depth"].to_numpy(dtype=float)))
        and np.all(np.isfinite(df[mean_col].to_numpy(dtype=float)))
    ):
        raise FigureRefused(f"tabela de rarefação contém NaN ou infinito: {rpath}")

    sources: dict[str, dict[str, str]] = {
        "rarefaction_table": {"path": str(rpath), "sha256": sha256_file(rpath)}
    }
    group_map: dict[str, str] | None = None
    left_out: list[str] = []
    if metadata_path is not None:
        if not group_col:
            raise FigureRefused("--metadata em figure rarefaction requer --group-col")
        meta = _load_metadata(metadata_path)
        if group_col not in meta.columns:
            raise FigureRefused(f"coluna '{group_col}' ausente nos metadados: {metadata_path}")
        sources["metadata"] = {"path": str(metadata_path), "sha256": sha256_file(metadata_path)}
        left_out = _without_metadata(df["sample"], meta)
        matched = df["sample"].isin(meta.index)
        df = df.loc[matched].copy()
        if df.empty:
            raise FigureRefused("nenhuma amostra em comum entre tabela de rarefação e metadados")
        groups_of = meta[group_col].fillna("NA").astype(str).str.strip()
        group_map = {s: groups_of.loc[s] for s in df["sample"].unique()}
        df["_group"] = df["sample"].map(group_map)
    elif group_col:
        raise FigureRefused("--group-col requer --metadata")

    y_labels = {
        "observed": "Observed features (count)",
        "shannon": "Shannon index (H', log e)",
        "simpson": "Gini-Simpson index (1 - D)",
        "coverage": "Sample coverage (Good's C)",
    }
    ribbon_label = "95% CI" if ci_mode == "ci95" else "SD"
    fig_title = title or f"Rarefaction Curve ({norm_metric})"
    out_pfx = _normalize_figure_prefix(prefix, "rarefaction")

    all_samples = sorted(df["sample"].unique().tolist())
    n_total_samples = len(all_samples)
    sample_max_depth = (
        df.groupby("sample")["library_size"].max().to_dict()
        if "library_size" in df.columns
        else df.groupby("sample")["depth"].max().to_dict()
    )

    marker_retention: list[dict[str, Any]] = []
    group_counts: dict[str, int] = {}
    fewer = False

    with matplotlib.rc_context(_rc_params(font_size)):
        fig = Figure(figsize=(width, height))
        ax = fig.add_subplot(111)
        ax.grid(True, alpha=0.5, zorder=0)

        if group_map is not None:
            groups = sorted(df["_group"].unique().tolist())
            colors = _palette_colors(palette, len(groups))
            for g, col in zip(groups, colors):
                sub = df.loc[df["_group"] == g]
                g_samples = sorted(sub["sample"].unique().tolist())
                group_counts[g] = len(g_samples)
                for sid in g_samples:
                    s_df = sub.loc[sub["sample"] == sid].sort_values("depth")
                    ax.plot(
                        s_df["depth"].to_numpy(dtype=float),
                        s_df[mean_col].to_numpy(dtype=float),
                        color=col,
                        alpha=0.18,
                        linewidth=0.8,
                        zorder=2,
                    )
                d_arr, m_arr, half, whole = _mean_curve(sub, mean_col, ci_mode, len(g_samples))
                fewer = fewer or not whole.all()
                ax.fill_between(
                    d_arr,
                    m_arr - half,
                    m_arr + half,
                    color=col,
                    alpha=0.22,
                    zorder=3,
                )
                ax.plot(d_arr, m_arr, color=col, linewidth=1.6, linestyle=":", zorder=4)
                ax.plot(
                    d_arr[whole],
                    m_arr[whole],
                    color=col,
                    linewidth=2.0,
                    marker="o",
                    markersize=3.5,
                    label=f"{g} (n={len(g_samples)}, mean +/- {ribbon_label})",
                    zorder=4,
                )
        else:
            colors = _palette_colors(palette, max(1, min(len(all_samples), 12)))
            for idx, sid in enumerate(all_samples):
                s_df = df.loc[df["sample"] == sid].sort_values("depth")
                col = colors[idx % len(colors)] if len(all_samples) <= 12 else "#999999"
                ax.plot(
                    s_df["depth"].to_numpy(dtype=float),
                    s_df[mean_col].to_numpy(dtype=float),
                    color=col,
                    alpha=0.55 if len(all_samples) <= 12 else 0.25,
                    linewidth=1.0,
                    zorder=2,
                )
            d_arr, m_arr, half, whole = _mean_curve(df, mean_col, ci_mode, n_total_samples)
            fewer = not whole.all()
            ax.fill_between(d_arr, m_arr - half, m_arr + half, color="#0072B2", alpha=0.20, zorder=3)
            ax.plot(d_arr, m_arr, color="#0072B2", linewidth=1.8, linestyle=":", zorder=4)
            ax.plot(
                d_arr[whole],
                m_arr[whole],
                color="#0072B2",
                linewidth=2.2,
                marker="o",
                markersize=3.8,
                label=f"All samples (n={n_total_samples}, mean +/- {ribbon_label})",
                zorder=4,
            )

        if fewer:
            ax.plot([], [], color="#4a5568", linewidth=1.6, linestyle=":", label="Mean of the samples that reach the depth")
        ymin, ymax = ax.get_ylim()
        if depth_markers:
            for dm in sorted(set(depth_markers)):
                retained = sum(1 for v in sample_max_depth.values() if float(v) >= float(dm))
                marker_retention.append(
                    {
                        "depth": int(dm),
                        "samples_retained": retained,
                        "samples_total": n_total_samples,
                    }
                )
                ax.axvline(
                    float(dm),
                    color="#D55E00",
                    linestyle="--",
                    linewidth=1.1,
                    alpha=0.85,
                    zorder=5,
                )
                ax.text(
                    float(dm),
                    ymax - 0.03 * (ymax - ymin),
                    f" d={dm} (n={retained}/{n_total_samples})",
                    color="#D55E00",
                    fontsize=max(7.0, font_size - 1.5),
                    va="top",
                    ha="left",
                    rotation=0,
                    zorder=6,
                )

        ax.set_xlabel("Sequencing depth (reads)")
        ax.set_ylabel(y_labels[norm_metric])
        ax.set_title(fig_title, pad=10)
        ax.legend(
            frameon=True,
            facecolor="#ffffff",
            edgecolor="#cbd5e0",
            loc="lower right",
        )
        fig.tight_layout()

    return _save_and_record(
        ws,
        fig=fig,
        figure_type="rarefaction",
        out_pfx=out_pfx,
        title=fig_title,
        fmt=fmt,
        palette=palette,
        width=width,
        height=height,
        dpi=dpi,
        font_size=font_size,
        seed=seed,
        parameters={
            "metric": norm_metric,
            "group_col": group_col,
            "ci_mode": ci_mode,
            "depth_markers": sorted(set(depth_markers)) if depth_markers else [],
        },
        summary={
            "samples_plotted": n_total_samples,
            "samples_without_metadata": left_out,
            "depths_count": int(df["depth"].nunique()),
            "depth_min": int(df["depth"].min()),
            "depth_max": int(df["depth"].max()),
            "group_counts": group_counts,
            "samples_per_depth": {str(int(d)): int(n) for d, n in df.groupby("depth")["sample"].nunique().items()},
            "marker_retention": marker_retention,
        },
        sources=sources,
    )


# ---------------------------------------------------------------------------
# 3. Stacked taxonomic relative abundance barplot (`figure taxa-bar`)
# ---------------------------------------------------------------------------


def _collapse_for_bar(df: pd.DataFrame, taxonomy_path: Path, rank: str) -> tuple[pd.DataFrame, list[str]]:
    if rank not in RANKS:
        raise FigureRefused(f"rank inválido: {rank!r}; aceitos: {', '.join(RANKS)}")
    try:
        _fmt, rows = _load_taxonomy_rows(taxonomy_path)
        require_rank(rows, rank)
    except TaxonomyRefused as exc:
        raise FigureRefused(str(exc)) from None
    rank_idx = RANKS.index(rank)
    lookup: dict[str, str] = {}
    for r in rows:
        fid = str(r["feature_id"])
        ranks_dict = r.get("ranks") or {}
        val = ranks_dict.get(rank)
        if val:
            lookup[fid] = str(val)
        else:
            anc = None
            for prev_r in reversed(RANKS[:rank_idx]):
                if ranks_dict.get(prev_r):
                    anc = f"Unclassified_{ranks_dict[prev_r]}"
                    break
            lookup[fid] = anc or "Unclassified"

    mapped = [lookup.get(str(fid), "Unclassified") for fid in df.index]
    grouped = df.copy()
    grouped["_taxon"] = mapped
    return grouped.groupby("_taxon", sort=True).sum(), [str(f) for f in df.index if str(f) not in lookup]


def _short_labels(names: list[str], max_len: int = 30) -> list[str]:
    """Last name of each lineage, with the ranks above it when it is empty (`g__`) or equal to the one of another."""
    parts = [[p.strip() for p in str(name).split(";")] for name in names]
    kept = [1] * len(parts)
    for i, ranks in enumerate(parts):
        while kept[i] < len(ranks) and re.fullmatch(r"(\w|D_\d+)?_*", ranks[-kept[i]]):
            kept[i] += 1
    while True:
        labels = ["; ".join(ranks[-k:]) for ranks, k in zip(parts, kept)]
        short = [t if len(t) <= max_len else t[: max_len - 1] + "…" for t in labels]
        times = Counter(labels)
        grow = [i for i, t in enumerate(labels) if times[t] > 1 and kept[i] < len(parts[i])]
        if not grow:
            break
        for i in grow:
            kept[i] += 1
    times = Counter(short)
    return [full if times[cut] > 1 else cut for cut, full in zip(short, labels)]


def run_figure_taxa_bar(
    ws: Workspace,
    *,
    table_path: Path,
    taxonomy_path: Path | None = None,
    rank: str = "genus",
    metadata_path: Path | None = None,
    group_col: str | None = None,
    group_mean: bool = False,
    top_n: int = 10,
    samples_as_rows: bool = False,
    title: str | None = None,
    palette: str = "okabe_ito",
    fmt: str = "both",
    width: float = 8.4,
    height: float = 4.8,
    dpi: int = 300,
    font_size: float = 9.0,
    seed: int = 42,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Render deterministic stacked relative-abundance barplot (top-N taxa + Other)."""
    _validate_render_params(
        fmt=fmt, palette=palette, width=width, height=height, dpi=dpi, font_size=font_size
    )
    if not isinstance(top_n, int) or isinstance(top_n, bool) or not (1 <= top_n <= 30):
        raise FigureRefused(f"top_n precisa ser inteiro entre 1 e 30 (recebido: {top_n})")
    if group_mean and (metadata_path is None or not group_col):
        raise FigureRefused("--group-mean exige --metadata e --group-col")

    try:
        df = load_feature_table(table_path, samples_as_rows=samples_as_rows)
    except CompositionalRefused as exc:
        raise FigureRefused(str(exc)) from None

    sources: dict[str, dict[str, str]] = {
        "table": {"path": str(table_path), "sha256": sha256_file(table_path)}
    }

    without_taxonomy: list[str] = []
    if taxonomy_path is not None:
        if not taxonomy_path.is_file():
            raise FigureRefused(f"arquivo de taxonomia não encontrado: {taxonomy_path}")
        df, without_taxonomy = _collapse_for_bar(df, taxonomy_path, rank)
        sources["taxonomy"] = {"path": str(taxonomy_path), "sha256": sha256_file(taxonomy_path)}

    col_sums = df.sum(axis=0)
    zero_cols = [str(c) for c, v in col_sums.items() if float(v) <= 0.0]
    if zero_cols:
        raise FigureRefused(
            f"amostras com soma zero não podem ser convertidas em abundância relativa: {zero_cols[:10]}"
        )
    rel_df = df.div(col_sums, axis=1) * 100.0

    group_spans: list[tuple[str, int, int]] = []
    group_counts: dict[str, int] = {}
    left_out: list[str] = []

    if metadata_path is not None:
        if not group_col:
            raise FigureRefused("--metadata em figure taxa-bar requer --group-col")
        meta = _load_metadata(metadata_path)
        if group_col not in meta.columns:
            raise FigureRefused(f"coluna '{group_col}' ausente nos metadados: {metadata_path}")
        sources["metadata"] = {"path": str(metadata_path), "sha256": sha256_file(metadata_path)}
        common = [s for s in rel_df.columns if s in meta.index]
        if not common:
            raise FigureRefused("nenhuma amostra em comum entre tabela e metadados")
        left_out = _without_metadata(rel_df.columns, meta)
        rel_df = rel_df[common]
        g_ser = meta.loc[common, group_col].fillna("NA").astype(str).str.strip()
        groups = sorted(g_ser.unique().tolist())

        if group_mean:
            mean_cols: dict[str, pd.Series] = {}
            for g in groups:
                gsamp = [s for s in common if g_ser.loc[s] == g]
                group_counts[g] = len(gsamp)
                mean_cols[f"{g}\n(n={len(gsamp)})"] = rel_df[gsamp].mean(axis=1)
            plot_df = pd.DataFrame(mean_cols, index=rel_df.index)
        else:
            ordered_cols: list[str] = []
            cursor = 0
            for g in groups:
                gsamp = sorted([s for s in common if g_ser.loc[s] == g])
                group_counts[g] = len(gsamp)
                group_spans.append((g, cursor, cursor + len(gsamp) - 1))
                ordered_cols.extend(gsamp)
                cursor += len(gsamp)
            plot_df = rel_df[ordered_cols]
    elif group_col:
        raise FigureRefused("--group-col requer --metadata")
    else:
        plot_df = rel_df[sorted(rel_df.columns.tolist())]

    # Top-N taxa by global mean relative abundance (ties broken by taxon name asc)
    mean_abund = plot_df.mean(axis=1)
    ranked_taxa = sorted(
        plot_df.index.tolist(), key=lambda t: (-float(mean_abund.loc[t]), str(t))
    )
    top_taxa = ranked_taxa[:top_n]
    rest_taxa = ranked_taxa[top_n:]

    display_rows: list[tuple[str, np.ndarray]] = [
        (str(t), plot_df.loc[t].to_numpy(dtype=float)) for t in top_taxa
    ]
    if rest_taxa:
        other_vals = plot_df.loc[rest_taxa].sum(axis=0).to_numpy(dtype=float)
        display_rows.append(("Other", other_vals))

    bar_labels = list(plot_df.columns)
    n_bars = len(bar_labels)
    x_pos = np.arange(n_bars, dtype=float)
    n_top = len(top_taxa)
    colors = _palette_colors(palette, n_top)
    if rest_taxa:
        colors.append("#cbd5e0")

    fig_title = title or (
        f"Relative Abundance (Top {n_top} {rank})"
        if taxonomy_path is not None
        else f"Relative Abundance (Top {n_top} Features)"
    )
    out_pfx = _normalize_figure_prefix(prefix, "taxa_bar")

    with matplotlib.rc_context(_rc_params(font_size)):
        fig = Figure(figsize=(width, height))
        ax = fig.add_subplot(111)
        bottom = np.zeros(n_bars, dtype=float)
        bar_width = 0.82 if n_bars <= 40 else 0.94

        bar_names = _short_labels([str(t) for t in top_taxa]) + (["Other"] if rest_taxa else [])
        for (_, vals), col, tname in zip(display_rows, colors, bar_names):
            ax.bar(
                x_pos,
                vals,
                width=bar_width,
                bottom=bottom,
                color=col,
                edgecolor="#ffffff" if n_bars <= 40 else "none",
                linewidth=0.35,
                label=tname,
                zorder=2,
            )
            bottom += vals

        if group_spans and not group_mean:
            for idx_g, (g, start_i, end_i) in enumerate(group_spans):
                if idx_g > 0:
                    ax.axvline(start_i - 0.5, color="#1a202c", linewidth=0.9, linestyle="-", zorder=4)
                mid = 0.5 * (start_i + end_i)
                ax.text(
                    mid,
                    102.5,
                    f"{g} (n={end_i - start_i + 1})",
                    ha="center",
                    va="bottom",
                    fontsize=max(7.0, font_size - 0.8),
                    fontweight="bold",
                    color="#1a202c",
                )
            ax.set_ylim(0.0, 110.0)
        else:
            ax.set_ylim(0.0, 102.0)

        ax.set_xlim(-0.6, n_bars - 0.4)
        ax.set_ylabel("Relative abundance (%)")
        ax.set_xlabel("Group" if group_mean else "Sample")
        if n_bars <= 30:
            ax.set_xticks(x_pos)
            ax.set_xticklabels(
                bar_labels,
                rotation=0 if group_mean else 45,
                ha="center" if group_mean else "right",
            )
        else:
            step = max(1, n_bars // 20)
            ax.set_xticks(x_pos[::step])
            ax.set_xticklabels(bar_labels[::step], rotation=45, ha="right")

        ax.set_title(fig_title, pad=14 if group_spans else 10)
        ax.legend(
            frameon=True,
            facecolor="#ffffff",
            edgecolor="#cbd5e0",
            bbox_to_anchor=(1.02, 1.0),
            loc="upper left",
            title="Taxon",
        )
        fig.tight_layout()

    return _save_and_record(
        ws,
        fig=fig,
        figure_type="taxa_bar",
        out_pfx=out_pfx,
        title=fig_title,
        fmt=fmt,
        palette=palette,
        width=width,
        height=height,
        dpi=dpi,
        font_size=font_size,
        seed=seed,
        parameters={
            "top_n": int(top_n),
            "rank": rank if taxonomy_path is not None else None,
            "group_col": group_col,
            "group_mean": bool(group_mean),
        },
        summary={
            "bars_plotted": n_bars,
            "samples_without_metadata": left_out,
            "taxa_total": int(plot_df.shape[0]),
            "top_taxa": [str(t) for t in top_taxa],
            "has_other": bool(rest_taxa),
            "features_without_taxonomy_count": len(without_taxonomy),
            "features_without_taxonomy": without_taxonomy[:50],
            "group_counts": group_counts,
        },
        sources=sources,
    )


# ---------------------------------------------------------------------------
# 4. Differential abundance Volcano + MA figure (`figure volcano`)
# ---------------------------------------------------------------------------

_DA_FEATURE_COLS = ("feature_id", "feature", "taxon", "asv_id", "id")
_DA_EFFECT_COLS = ("effect_size", "diff_btw", "lfc", "log_fc", "log2fc", "coef", "clr_diff", "beta")
_DA_Q_COLS = ("q_value", "we_eBH", "wi_eBH", "q_value_per_term", "qval", "fdr", "padj", "p_value")
_DA_ABUND_COLS = ("rab_all", "mean_abundance", "mean_clr", "base_mean", "n_nonzero", "prevalence")


def _find_da_col(cols: list[str], candidates: tuple[str, ...]) -> str | None:
    low_map = {c.strip().lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in low_map:
            return low_map[cand.lower()]
    return None


def run_figure_volcano(
    ws: Workspace,
    *,
    results_path: Path,
    term: str | None = None,
    feature_col: str | None = None,
    effect_col: str | None = None,
    q_col: str | None = None,
    abundance_col: str | None = None,
    mode: str = "auto",
    alpha: float = 0.05,
    effect_cutoff: float = 1.0,
    label_top: int = 10,
    title: str | None = None,
    palette: str = "okabe_ito",
    fmt: str = "both",
    width: float | None = None,
    height: float = 5.0,
    dpi: int = 300,
    font_size: float = 9.0,
    seed: int = 42,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Render deterministic Volcano (and side-by-side MA when available) figure."""
    if mode not in VOLCANO_MODES:
        raise FigureRefused(f"mode inválido: {mode!r}; aceitos: {', '.join(VOLCANO_MODES)}")
    require_finite(FigureRefused, alpha=alpha, effect_cutoff=effect_cutoff)
    if not (0.0 < float(alpha) < 1.0):
        raise FigureRefused(f"alpha precisa estar entre 0 e 1 (recebido: {alpha})")
    if float(effect_cutoff) < 0.0:
        raise FigureRefused(f"effect_cutoff precisa ser >= 0 (recebido: {effect_cutoff})")
    if not isinstance(label_top, int) or isinstance(label_top, bool) or not (0 <= label_top <= 50):
        raise FigureRefused(f"label_top precisa ser inteiro entre 0 e 50 (recebido: {label_top})")
    if not results_path.is_file():
        raise FigureRefused(f"tabela de resultados não encontrada: {results_path}")

    df = read_labeled_tsv(results_path, FigureRefused)
    if df.empty:
        raise FigureRefused(f"tabela de resultados vazia: {results_path}")

    # Names that pick one test out of a table with several rows per feature.
    terms: list[pd.Series] = []
    if "metadata" in df.columns:
        terms.append(df["metadata"].astype(str))
        if "value" in df.columns:
            terms.append(df["metadata"].astype(str) + ":" + df["value"].astype(str))
    elif "contrast" in df.columns:
        terms.append(df["contrast"].astype(str))
    if term is not None:
        if not terms:
            raise FigureRefused(
                f"--term informado, mas a tabela não possui coluna 'metadata' nem 'contrast': {results_path}"
            )
        mask = next((t == term for t in terms if bool((t == term).any())), None)
        if mask is None:
            raise FigureRefused(
                f"termo '{term}' não encontrado em {results_path} "
                f"(disponíveis: {', '.join(sorted(set(terms[-1]))[:15])})"
            )
        df = df.loc[mask].copy()
        terms = [t.loc[mask] for t in terms]

    cols = list(df.columns)
    fcol = feature_col or _find_da_col(cols, _DA_FEATURE_COLS) or cols[0]
    ecol = effect_col or _find_da_col(cols, _DA_EFFECT_COLS)
    qcol = q_col or _find_da_col(cols, _DA_Q_COLS)
    acol = abundance_col or _find_da_col(cols, _DA_ABUND_COLS)

    # Fallback for da_consensus TSVs (effect_<method>, q_<method>)
    if ecol is None:
        eff_cands = sorted(c for c in cols if c.startswith("effect_"))
        if eff_cands:
            ecol = f"mean of {', '.join(eff_cands)}"
            df[ecol] = df[eff_cands].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    if qcol is None:
        q_cands = sorted(c for c in cols if c.startswith("q_"))
        if q_cands:
            qcol = f"smallest of {', '.join(q_cands)}"
            df[qcol] = df[q_cands].apply(pd.to_numeric, errors="coerce").min(axis=1)

    if ecol is None or ecol not in df.columns:
        raise FigureRefused(f"coluna de efeito não encontrada em {results_path}")
    if qcol is None or qcol not in df.columns:
        raise FigureRefused(f"coluna de q-valor não encontrada em {results_path}")
    if abundance_col is not None and abundance_col not in df.columns:
        raise FigureRefused(f"coluna de abundância '{abundance_col}' não encontrada em {results_path}")
    if df[fcol].astype(str).duplicated().any():
        raise FigureRefused(
            f"a tabela tem mais de uma linha por feature, uma por teste: {results_path}"
            + (f"; escolha com --term ({', '.join(sorted(set(terms[-1]))[:15])})" if terms else "")
        )

    show_ma = (mode == "both") or (mode == "auto" and acol is not None)
    if show_ma and acol is None:
        raise FigureRefused(
            f"mode='both' exige coluna de abundância (use --abundance-col ou --mode volcano): {results_path}"
        )

    eff_width = float(width) if width is not None else (11.0 if show_ma else 6.8)
    _validate_render_params(
        fmt=fmt, palette=palette, width=eff_width, height=height, dpi=dpi, font_size=font_size
    )

    work = pd.DataFrame(
        {
            "feature": df[fcol].astype(str),
            "effect": pd.to_numeric(df[ecol], errors="coerce"),
            "q": pd.to_numeric(df[qcol], errors="coerce"),
        }
    )
    if show_ma and acol is not None:
        work["abund"] = pd.to_numeric(df[acol], errors="coerce")
        work = work.dropna(subset=["effect", "q", "abund"])
    else:
        work = work.dropna(subset=["effect", "q"])

    work = work.loc[
        np.isfinite(work["effect"].to_numpy(dtype=float))
        & np.isfinite(work["q"].to_numpy(dtype=float))
        & (work["q"].to_numpy(dtype=float) >= 0.0)
    ].copy()
    if work.empty:
        raise FigureRefused(f"nenhuma linha numérica válida para plotar em {results_path}")

    work["neg_log10_q"] = np.minimum(20.0, -np.log10(np.maximum(work["q"].to_numpy(dtype=float), 1e-20)))

    pos_mask = (work["q"] <= alpha) & (work["effect"] >= effect_cutoff)
    neg_mask = (work["q"] <= alpha) & (work["effect"] <= -effect_cutoff)
    other_mask = ~(pos_mask | neg_mask)

    n_pos = int(pos_mask.sum())
    n_neg = int(neg_mask.sum())
    n_other = int(other_mask.sum())

    pal = _palette_colors(palette, 4)
    col_pos = "#D55E00" if palette == "okabe_ito" else pal[1]
    col_neg = "#0072B2" if palette == "okabe_ito" else pal[0]
    col_other = "#999999"

    top_df = (
        work.loc[pos_mask | neg_mask]
        .assign(_abs_eff=lambda d: d["effect"].abs())
        .sort_values(by=["q", "_abs_eff", "feature"], ascending=[True, False, True])
        .head(label_top)
    )

    fig_title = title or (
        f"Volcano & MA Plot ({term})" if (show_ma and term) else (
            "Volcano & MA Plot" if show_ma else (f"Volcano Plot ({term})" if term else "Volcano Plot")
        )
    )
    out_pfx = _normalize_figure_prefix(prefix, "volcano")

    # Without a q column the table gives its p-value, and the legend says so.
    q_name = "p" if qcol.strip().lower() == "p_value" else "q"
    lbl_pos = f"{q_name} <= {alpha:g}, effect >= +{effect_cutoff:g} (n={n_pos})"
    lbl_neg = f"{q_name} <= {alpha:g}, effect <= -{effect_cutoff:g} (n={n_neg})"
    lbl_other = f"Other (n={n_other})"

    with matplotlib.rc_context(_rc_params(font_size)):
        fig = Figure(figsize=(eff_width, height))
        if show_ma:
            ax_v = fig.add_subplot(121)
            ax_m = fig.add_subplot(122)
        else:
            ax_v = fig.add_subplot(111)
            ax_m = None

        # Volcano panel
        ax_v.grid(True, alpha=0.5, zorder=0)
        for mask_i, col_i, lbl_i, z_i in (
            (other_mask, col_other, lbl_other, 2),
            (neg_mask, col_neg, lbl_neg, 3),
            (pos_mask, col_pos, lbl_pos, 4),
        ):
            sub = work.loc[mask_i]
            if not sub.empty:
                ax_v.scatter(
                    sub["effect"].to_numpy(dtype=float),
                    sub["neg_log10_q"].to_numpy(dtype=float),
                    c=col_i,
                    s=24,
                    alpha=0.82,
                    edgecolors="none",
                    label=lbl_i,
                    zorder=z_i,
                )

        ax_v.axhline(-math.log10(alpha), color="#4a5568", linestyle="--", linewidth=0.9, zorder=1)
        if effect_cutoff > 0:
            ax_v.axvline(effect_cutoff, color="#4a5568", linestyle=":", linewidth=0.9, zorder=1)
            ax_v.axvline(-effect_cutoff, color="#4a5568", linestyle=":", linewidth=0.9, zorder=1)
        else:
            ax_v.axvline(0.0, color="#cbd5e0", linestyle=":", linewidth=0.9, zorder=1)

        top_names = _short_labels(top_df["feature"].tolist(), 22)
        for idx_r, row in enumerate(top_df.itertuples()):
            dx = 4 if row.effect >= 0 else -4
            dy = 4 if idx_r % 2 == 0 else -8
            ax_v.annotate(
                top_names[idx_r],
                xy=(float(row.effect), float(row.neg_log10_q)),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=max(7.0, font_size - 1.5),
                ha="left" if row.effect >= 0 else "right",
                color="#1a202c",
                zorder=6,
            )

        ax_v.set_xlabel(f"Effect size ({ecol})")
        ax_v.set_ylabel(f"-log10({qcol})")
        ax_v.set_title("Volcano" if show_ma else fig_title, pad=8)
        ax_v.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e0", loc="best")

        # MA panel
        if ax_m is not None:
            ax_m.grid(True, alpha=0.5, zorder=0)
            for mask_i, col_i, z_i in (
                (other_mask, col_other, 2),
                (neg_mask, col_neg, 3),
                (pos_mask, col_pos, 4),
            ):
                sub = work.loc[mask_i]
                if not sub.empty:
                    ax_m.scatter(
                        sub["abund"].to_numpy(dtype=float),
                        sub["effect"].to_numpy(dtype=float),
                        c=col_i,
                        s=24,
                        alpha=0.82,
                        edgecolors="none",
                        zorder=z_i,
                    )
            ax_m.axhline(0.0, color="#4a5568", linestyle="-", linewidth=0.8, zorder=1)
            if effect_cutoff > 0:
                ax_m.axhline(effect_cutoff, color="#4a5568", linestyle=":", linewidth=0.9, zorder=1)
                ax_m.axhline(-effect_cutoff, color="#4a5568", linestyle=":", linewidth=0.9, zorder=1)
            for idx_r, row in enumerate(top_df.itertuples()):
                dy = 4 if row.effect >= 0 else -8
                ax_m.annotate(
                    top_names[idx_r],
                    xy=(float(row.abund), float(row.effect)),
                    xytext=(4, dy),
                    textcoords="offset points",
                    fontsize=max(7.0, font_size - 1.5),
                    ha="left",
                    color="#1a202c",
                    zorder=6,
                )
            ax_m.set_xlabel(f"Abundance / support ({acol})")
            ax_m.set_ylabel(f"Effect size ({ecol})")
            ax_m.set_title("MA Plot", pad=8)
            fig.suptitle(fig_title, y=1.01, fontsize=font_size + 2.0)

        fig.tight_layout()

    return _save_and_record(
        ws,
        fig=fig,
        figure_type="volcano",
        out_pfx=out_pfx,
        title=fig_title,
        fmt=fmt,
        palette=palette,
        width=eff_width,
        height=height,
        dpi=dpi,
        font_size=font_size,
        seed=seed,
        parameters={
            "mode": "both" if show_ma else "volcano",
            "term": term,
            "feature_col": fcol,
            "effect_col": ecol,
            "q_col": qcol,
            "abundance_col": acol if show_ma else None,
            "alpha": float(alpha),
            "effect_cutoff": float(effect_cutoff),
            "label_top": int(label_top),
        },
        summary={
            "features_plotted": len(work),
            "features_without_values": len(df) - len(work),
            "positive_above_cutoff": n_pos,
            "negative_below_cutoff": n_neg,
            "other_count": n_other,
            "labeled_features": [str(f) for f in top_df["feature"].tolist()],
        },
        sources={"results_table": {"path": str(results_path), "sha256": sha256_file(results_path)}},
    )


# ---------------------------------------------------------------------------
# 5. Hierarchically clustered CLR feature heatmap (`figure heatmap`)
# ---------------------------------------------------------------------------


def run_figure_heatmap(
    ws: Workspace,
    *,
    table_path: Path,
    metadata_path: Path | None = None,
    annot_cols: list[str] | None = None,
    top_n: int = 30,
    features: list[str] | None = None,
    already_transformed: bool = False,
    pseudocount: float = 0.5,
    scale: str = "row",
    linkage_method: str = "average",
    cluster_rows: bool = True,
    cluster_cols: bool = True,
    samples_as_rows: bool = False,
    title: str | None = None,
    palette: str = "okabe_ito",
    fmt: str = "both",
    width: float = 8.6,
    height: float = 7.0,
    dpi: int = 300,
    font_size: float = 8.5,
    seed: int = 42,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Render deterministic hierarchically clustered CLR heatmap with metadata strips."""
    _validate_render_params(
        fmt=fmt, palette=palette, width=width, height=height, dpi=dpi, font_size=font_size
    )
    if scale not in HEATMAP_SCALES:
        raise FigureRefused(f"scale inválido: {scale!r}; aceitos: {', '.join(HEATMAP_SCALES)}")
    if linkage_method not in HEATMAP_LINKAGES:
        raise FigureRefused(
            f"linkage inválido: {linkage_method!r}; aceitos: {', '.join(HEATMAP_LINKAGES)}"
        )
    if not isinstance(top_n, int) or isinstance(top_n, bool) or not (2 <= top_n <= 100):
        raise FigureRefused(f"top_n precisa ser inteiro entre 2 e 100 (recebido: {top_n})")
    require_finite(FigureRefused, pseudocount=pseudocount)
    if float(pseudocount) <= 0.0:
        raise FigureRefused("pseudocount precisa ser > 0")

    try:
        raw_df = load_feature_table(
            table_path, samples_as_rows=samples_as_rows, allow_negative=already_transformed
        )
    except CompositionalRefused as exc:
        raise FigureRefused(str(exc)) from None

    if raw_df.shape[0] < 2 or raw_df.shape[1] < 2:
        raise FigureRefused("heatmap exige pelo menos 2 features e 2 amostras")

    sources: dict[str, dict[str, str]] = {
        "table": {"path": str(table_path), "sha256": sha256_file(table_path)}
    }

    if already_transformed:
        mat_df = raw_df.astype(float)
    else:
        try:
            _, mat_df, _ = compute_clr(
                raw_df,
                min_prevalence=0.0,
                pseudocount=float(pseudocount),
                zero_method="pseudocount",
            )
        except CompositionalRefused as exc:
            raise FigureRefused(str(exc)) from None

    meta_df: pd.DataFrame | None = None
    left_out: list[str] = []
    active_annot = list(dict.fromkeys(annot_cols or []))
    if len(active_annot) > 4:
        raise FigureRefused("máximo de 4 colunas em --annot-cols")
    if metadata_path is not None:
        meta_df = _load_metadata(metadata_path)
        sources["metadata"] = {"path": str(metadata_path), "sha256": sha256_file(metadata_path)}
        common = [s for s in mat_df.columns if s in meta_df.index]
        if len(common) < 2:
            raise FigureRefused("menos de 2 amostras em comum entre tabela e metadados")
        left_out = _without_metadata(mat_df.columns, meta_df)
        mat_df = mat_df[common]
        meta_df = meta_df.loc[common]
        for col in active_annot:
            if col not in meta_df.columns:
                raise FigureRefused(f"coluna '{col}' ausente nos metadados: {metadata_path}")
    elif active_annot:
        raise FigureRefused("--annot-cols requer --metadata")

    features_not_found: list[str] = []
    if features:
        keep_f = [f for f in features if f in mat_df.index]
        features_not_found = [f for f in features if f not in mat_df.index]
        if len(keep_f) < 2:
            raise FigureRefused("menos de 2 features válidas encontradas em --features")
        sub_df = mat_df.loc[keep_f].copy()
    else:
        row_var = mat_df.var(axis=1, ddof=0)
        ordered_f = sorted(
            mat_df.index.tolist(), key=lambda f: (-float(row_var.loc[f]), str(f))
        )
        sub_df = mat_df.loc[ordered_f[:top_n]].copy()

    vals = sub_df.to_numpy(dtype=float)
    if scale == "row":
        rmean = vals.mean(axis=1, keepdims=True)
        rsd = vals.std(axis=1, ddof=0, keepdims=True)
        rsd = np.where(rsd > 1e-12, rsd, 1.0)
        vals = (vals - rmean) / rsd

    n_rows, n_cols = vals.shape
    row_order = list(range(n_rows))
    col_order = list(range(n_cols))
    Z_rows: np.ndarray | None = None
    Z_cols: np.ndarray | None = None

    if cluster_rows and n_rows >= 2:
        Z_rows = linkage(vals, method=linkage_method, metric="euclidean", optimal_ordering=True)
        row_order = dendrogram(Z_rows, no_plot=True)["leaves"]
    if cluster_cols and n_cols >= 2:
        Z_cols = linkage(vals.T, method=linkage_method, metric="euclidean", optimal_ordering=True)
        col_order = dendrogram(Z_cols, no_plot=True)["leaves"]

    plot_vals = vals[np.ix_(row_order, col_order)]
    ordered_rows = [str(sub_df.index[i]) for i in row_order]
    ordered_cols = [str(sub_df.columns[j]) for j in col_order]

    fig_title = title or (
        f"Clustered CLR Feature Heatmap (top {n_rows}, {scale} z-score)"
        if scale == "row"
        else f"Clustered CLR Feature Heatmap (top {n_rows})"
    )
    out_pfx = _normalize_figure_prefix(prefix, "heatmap")

    vmax = float(np.percentile(np.abs(plot_vals), 98)) if plot_vals.size else 1.0
    vmax = max(vmax, 1e-6)
    cmap_name = "RdBu_r" if (scale == "row" or float(np.min(plot_vals)) < 0.0) else "viridis"
    vmin = -vmax if cmap_name == "RdBu_r" else float(np.min(plot_vals))
    if cmap_name != "RdBu_r":
        vmax = max(float(np.max(plot_vals)), vmin + 1e-6)

    annot_legend_handles: list[Patch] = []
    with matplotlib.rc_context(_rc_params(font_size)):
        fig = Figure(figsize=(width, height))
        n_ann = len(active_annot) if meta_df is not None else 0
        # GridSpec layout: top dendro | annot strips | main heatmap
        height_ratios = []
        if Z_cols is not None:
            height_ratios.append(0.9)
        if n_ann > 0:
            height_ratios.append(0.28 * n_ann)
        height_ratios.append(5.2)

        width_ratios = []
        if Z_rows is not None:
            width_ratios.append(1.0)
        width_ratios.append(6.2)

        gs = fig.add_gridspec(
            nrows=len(height_ratios),
            ncols=len(width_ratios),
            height_ratios=height_ratios,
            width_ratios=width_ratios,
            wspace=0.04,
            hspace=0.04,
        )
        col_main = 1 if Z_rows is not None else 0
        row_cursor = 0

        if Z_cols is not None:
            ax_cd = fig.add_subplot(gs[row_cursor, col_main])
            d_col = dendrogram(Z_cols, no_plot=True)
            for xs, ys in zip(d_col["icoord"], d_col["dcoord"]):
                ax_cd.plot(xs, ys, color="#2d3748", linewidth=0.8)
            ax_cd.set_xlim(0.0, 10.0 * n_cols)
            ax_cd.set_ylim(0.0, max((max(ys) for ys in d_col["dcoord"]), default=1.0) * 1.08 + 1e-6)
            ax_cd.axis("off")
            row_cursor += 1

        if n_ann > 0 and meta_df is not None:
            ax_ann = fig.add_subplot(gs[row_cursor, col_main])
            strip_rgb = np.zeros((n_ann, n_cols, 3), dtype=float)
            color_offset = 0
            for ai, col_name in enumerate(active_annot):
                vals_a = [str(meta_df.loc[s, col_name]).strip() for s in ordered_cols]
                levels_a = sorted(set(vals_a))
                p_cols = _palette_colors(palette, len(levels_a) + color_offset)[color_offset:]
                color_offset += len(levels_a)
                lv_map = dict(zip(levels_a, p_cols))
                for ci, v_a in enumerate(vals_a):
                    strip_rgb[ai, ci, :] = matplotlib.colors.to_rgb(lv_map[v_a])
                for lv in levels_a:
                    annot_legend_handles.append(
                        Patch(facecolor=lv_map[lv], edgecolor="#ffffff", label=f"{col_name}: {lv}")
                    )
            ax_ann.imshow(strip_rgb, aspect="auto", interpolation="nearest")
            ax_ann.set_yticks(np.arange(n_ann))
            ax_ann.set_yticklabels(active_annot, fontsize=max(7.0, font_size - 1.0))
            ax_ann.set_xticks([])
            for sp in ax_ann.spines.values():
                sp.set_visible(False)
            row_cursor += 1

        if Z_rows is not None:
            ax_rd = fig.add_subplot(gs[row_cursor, 0])
            d_row = dendrogram(Z_rows, no_plot=True)
            max_d = max((max(ys) for ys in d_row["dcoord"]), default=1.0) * 1.08 + 1e-6
            for xs, ys in zip(d_row["icoord"], d_row["dcoord"]):
                ax_rd.plot(ys, xs, color="#2d3748", linewidth=0.8)
            ax_rd.set_xlim(max_d, 0.0)
            ax_rd.set_ylim(10.0 * n_rows, 0.0)
            ax_rd.axis("off")

        ax_hm = fig.add_subplot(gs[row_cursor, col_main])
        im = ax_hm.imshow(
            plot_vals,
            aspect="auto",
            interpolation="nearest",
            cmap=cmap_name,
            vmin=vmin,
            vmax=vmax,
        )
        ax_hm.set_yticks(np.arange(n_rows))
        ax_hm.set_yticklabels(
            _short_labels(ordered_rows, 26),
            fontsize=max(6.5, min(font_size - 0.5, 220.0 / max(n_rows, 1))),
        )
        if Z_rows is not None:
            ax_hm.yaxis.tick_right()
        if n_cols <= 35:
            ax_hm.set_xticks(np.arange(n_cols))
            ax_hm.set_xticklabels(
                ordered_cols,
                rotation=45,
                ha="right",
                fontsize=max(6.5, font_size - 1.0),
            )
        else:
            step = max(1, n_cols // 20)
            ax_hm.set_xticks(np.arange(0, n_cols, step))
            ax_hm.set_xticklabels(ordered_cols[::step], rotation=45, ha="right")
        for sp in ax_hm.spines.values():
            sp.set_visible(False)

        # The feature names are on the right of the map, so the color bar comes after the widest one.
        right = ax_hm.get_position()
        names_width = 0.0
        if Z_rows is not None:
            renderer = FigureCanvasAgg(fig).get_renderer()
            names_width = max(t.get_window_extent(renderer).width for t in ax_hm.get_yticklabels()) / fig.bbox.width
        ax_cb = fig.add_axes((right.x1 + names_width + 0.03, right.y0, 0.025, right.height))
        cbar = fig.colorbar(im, cax=ax_cb)
        cbar.set_label("Row z-score (CLR)" if scale == "row" else "CLR value")

        if annot_legend_handles:
            fig.legend(
                handles=annot_legend_handles,
                loc="lower center",
                bbox_to_anchor=(0.5, -0.04),
                ncol=min(4, len(annot_legend_handles)),
                frameon=True,
                facecolor="#ffffff",
                edgecolor="#cbd5e0",
                fontsize=max(7.0, font_size - 1.2),
            )
        fig.suptitle(fig_title, y=0.98, fontsize=font_size + 1.5)

    return _save_and_record(
        ws,
        fig=fig,
        figure_type="heatmap",
        out_pfx=out_pfx,
        title=fig_title,
        fmt=fmt,
        palette=palette,
        width=width,
        height=height,
        dpi=dpi,
        font_size=font_size,
        seed=seed,
        parameters={
            "top_n": int(top_n),
            "scale": scale,
            "linkage": linkage_method,
            "cluster_rows": bool(cluster_rows),
            "cluster_cols": bool(cluster_cols),
            "already_transformed": bool(already_transformed),
            "annot_cols": active_annot,
        },
        summary={
            "features_plotted": n_rows,
            "features_not_found": features_not_found,
            "samples_plotted": n_cols,
            "samples_without_metadata": left_out,
            "colormap": cmap_name,
            "value_min": round(float(np.min(plot_vals)), 6),
            "value_max": round(float(np.max(plot_vals)), 6),
        },
        sources=sources,
    )


# ---------------------------------------------------------------------------
# 6. Signed co-occurrence network figure (`figure network`)
# ---------------------------------------------------------------------------


def _detect_communities(nodes: list[str], edges: list[tuple[int, int, float]]) -> list[int]:
    """Deterministic label propagation over connected components (sorted order, no randomness)."""
    n = len(nodes)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for u, v, w in edges:
        aw = abs(w)
        adj[u].append((v, aw))
        adj[v].append((u, aw))

    # Each node takes the label its links favor, one node after the other. All at the same time, the two
    # nodes of a pair swap labels forever and end in different communities.
    labels = list(range(n))
    for _ in range(25):
        changed = False
        for u in range(n):
            if not adj[u]:
                continue
            weights: dict[int, float] = defaultdict(float)
            for v, aw in adj[u]:
                weights[labels[v]] += aw
            best_lbl = min(weights.keys(), key=lambda lb: (-weights[lb], lb))
            if weights[best_lbl] > weights.get(labels[u], 0.0):
                labels[u] = best_lbl
                changed = True
        if not changed:
            break

    # Relabel communities 0..K-1 sorted by size descending, then min node index
    counts = Counter(labels)
    first_idx: dict[int, int] = {}
    for i, lb in enumerate(labels):
        if lb not in first_idx:
            first_idx[lb] = i
    ordered_lbls = sorted(counts.keys(), key=lambda lb: (-counts[lb], first_idx[lb]))
    remap = {lb: idx for idx, lb in enumerate(ordered_lbls)}
    return [remap[lb] for lb in labels]


def _fruchterman_reingold_layout(
    n: int, edges: list[tuple[int, int, float]], *, seed: int = 42, iterations: int = 120
) -> np.ndarray:
    """Deterministic seeded Fruchterman-Reingold force-directed 2D layout."""
    if n == 0:
        return np.zeros((0, 2), dtype=float)
    if n == 1:
        return np.zeros((1, 2), dtype=float)
    rng = np.random.default_rng(int(seed))
    pos = rng.uniform(-1.0, 1.0, size=(n, 2))
    k = 1.0 / math.sqrt(float(n))
    temp = 0.5
    cool = temp / float(max(iterations, 1))

    for _ in range(iterations):
        disp = np.zeros((n, 2), dtype=float)
        # Repulsive forces (vectorized)
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(delta, axis=2)
        np.fill_diagonal(dist, np.inf)
        dist = np.maximum(dist, 1e-4)
        rep = (k * k) / dist
        disp += np.sum((delta / dist[:, :, None]) * rep[:, :, None], axis=1)

        # Attractive forces along edges
        for u, v, w in edges:
            d_vec = pos[u] - pos[v]
            d = max(float(np.linalg.norm(d_vec)), 1e-4)
            att = (d * d / k) * (0.5 + 0.5 * abs(w))
            step = (d_vec / d) * att
            disp[u] -= step
            disp[v] += step

        # Weak gravity toward origin to keep disconnected components compact
        disp -= 0.08 * pos

        disp_norm = np.maximum(np.linalg.norm(disp, axis=1, keepdims=True), 1e-6)
        pos += (disp / disp_norm) * np.minimum(disp_norm, temp)
        temp = max(0.01, temp - cool)

    # Normalize to [-1, 1]
    pos -= pos.mean(axis=0, keepdims=True)
    max_abs = float(np.max(np.abs(pos)))
    if max_abs > 1e-9:
        pos /= max_abs
    return pos


def run_figure_network(
    ws: Workspace,
    *,
    edges_path: Path | None = None,
    nodes_path: Path | None = None,
    layout: str = "spring",
    max_nodes: int = 60,
    min_abs_corr: float = 0.0,
    label_top: int = 12,
    title: str | None = None,
    palette: str = "okabe_ito",
    fmt: str = "both",
    width: float = 7.6,
    height: float = 6.2,
    dpi: int = 300,
    font_size: float = 9.0,
    seed: int = 42,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Render deterministic signed co-occurrence network with degree sizing & communities."""
    _validate_render_params(
        fmt=fmt, palette=palette, width=width, height=height, dpi=dpi, font_size=font_size
    )
    if layout not in NETWORK_LAYOUTS:
        raise FigureRefused(f"layout inválido: {layout!r}; aceitos: {', '.join(NETWORK_LAYOUTS)}")
    if not isinstance(max_nodes, int) or isinstance(max_nodes, bool) or not (2 <= max_nodes <= 300):
        raise FigureRefused(f"max_nodes precisa ser inteiro entre 2 e 300 (recebido: {max_nodes})")
    if not isinstance(label_top, int) or isinstance(label_top, bool) or not (0 <= label_top <= 60):
        raise FigureRefused(f"label_top precisa ser inteiro entre 0 e 60 (recebido: {label_top})")
    require_finite(FigureRefused, min_abs_corr=min_abs_corr)
    if not (0.0 <= float(min_abs_corr) <= 1.0):
        raise FigureRefused("min_abs_corr precisa estar entre 0 e 1")

    epath = edges_path or (ws.metrics_dir / "cooccurrence_edges.tsv")
    if not epath.is_file():
        raise FigureRefused(f"tabela de arestas não encontrada: {epath}")
    edf = read_labeled_tsv(epath, FigureRefused)
    for col in ("source", "target", "correlation"):
        if col not in edf.columns:
            raise FigureRefused(f"coluna obrigatória '{col}' ausente em {epath}")

    sources: dict[str, dict[str, str]] = {
        "edges_table": {"path": str(epath), "sha256": sha256_file(epath)}
    }

    hub_set: set[str] = set()
    npath = nodes_path or _sibling(epath, "_edges.tsv", "_nodes.tsv")
    if npath is not None:
        if not npath.is_file():
            raise FigureRefused(f"tabela de nós não encontrada: {npath}")
        ndf = read_labeled_tsv(npath, FigureRefused)
        sources["nodes_table"] = {"path": str(npath), "sha256": sha256_file(npath)}
        if "feature_id" in ndf.columns and "above_hub_quantile" in ndf.columns:
            hub_mask = ndf["above_hub_quantile"].astype(str).str.lower().isin({"true", "1", "yes"})
            hub_set = set(ndf.loc[hub_mask, "feature_id"].astype(str).tolist())

    if not edf.empty:
        try:
            edf["correlation"] = pd.to_numeric(edf["correlation"], errors="raise")
        except (ValueError, TypeError) as exc:
            raise FigureRefused(f"coluna correlation contém valor não numérico: {exc}") from None
        if not np.all(np.isfinite(edf["correlation"].to_numpy(dtype=float))):
            raise FigureRefused(f"coluna correlation contém NaN ou infinito: {epath}")
        edf = edf.loc[edf["correlation"].abs() >= float(min_abs_corr)].copy()

    if edf.empty:
        raise FigureRefused("nenhuma aresta disponível para desenhar a rede após o filtro")

    deg_counter: Counter[str] = Counter()
    raw_edges: list[tuple[str, str, float]] = []
    for row in edf.itertuples():
        u_s = str(row.source).strip()
        v_s = str(row.target).strip()
        r_v = float(row.correlation)
        if u_s == v_s:
            continue
        raw_edges.append((u_s, v_s, r_v))
        deg_counter[u_s] += 1
        deg_counter[v_s] += 1

    if not raw_edges:
        raise FigureRefused("nenhuma aresta entre nós distintos encontrada")

    selected_nodes = sorted(
        deg_counter.keys(), key=lambda nid: (-deg_counter[nid], nid)
    )[:max_nodes]
    node_idx = {nid: i for i, nid in enumerate(selected_nodes)}
    kept_edges: list[tuple[int, int, float]] = [
        (node_idx[u], node_idx[v], r)
        for u, v, r in raw_edges
        if u in node_idx and v in node_idx
    ]
    n_nodes = len(selected_nodes)
    degrees = np.zeros(n_nodes, dtype=int)
    for u, v, _ in kept_edges:
        degrees[u] += 1
        degrees[v] += 1

    communities = _detect_communities(selected_nodes, kept_edges)
    n_comms = max(communities) + 1 if communities else 0
    comm_colors = _palette_colors(palette, max(n_comms, 1))

    if layout == "circular":
        angles = np.linspace(0.0, 2.0 * math.pi, n_nodes, endpoint=False)
        pos = np.column_stack([np.cos(angles), np.sin(angles)])
    else:
        pos = _fruchterman_reingold_layout(n_nodes, kept_edges, seed=seed)

    pos_edges = sum(1 for _, _, r in kept_edges if r >= 0.0)
    neg_edges = len(kept_edges) - pos_edges
    col_pos_edge = "#0072B2"
    col_neg_edge = "#D55E00"

    fig_title = title or f"Co-occurrence Network ({n_nodes} nodes, {len(kept_edges)} edges)"
    out_pfx = _normalize_figure_prefix(prefix, "network")

    # Nodes to label: explicit hubs first, then top degree up to label_top
    ranked_for_label = sorted(
        range(n_nodes),
        key=lambda i: (selected_nodes[i] not in hub_set, -int(degrees[i]), selected_nodes[i]),
    )[:label_top]
    label_set = set(ranked_for_label)

    with matplotlib.rc_context(_rc_params(font_size)):
        fig = Figure(figsize=(width, height))
        ax = fig.add_subplot(111)
        ax.set_aspect("equal", adjustable="datalim")

        for u, v, r in kept_edges:
            lw = 0.6 + 2.2 * min(abs(r), 1.0)
            ax.plot(
                [pos[u, 0], pos[v, 0]],
                [pos[u, 1], pos[v, 1]],
                color=col_pos_edge if r >= 0.0 else col_neg_edge,
                linestyle="-" if r >= 0.0 else "--",
                linewidth=lw,
                alpha=0.52,
                zorder=1,
            )

        max_deg = max(int(degrees.max()), 1)
        node_sizes = 55.0 + 260.0 * (degrees.astype(float) / float(max_deg))
        node_cols = [comm_colors[c % len(comm_colors)] for c in communities]
        edge_cols = [
            "#1a202c" if selected_nodes[i] in hub_set else "#ffffff" for i in range(n_nodes)
        ]
        line_ws = [1.4 if selected_nodes[i] in hub_set else 0.7 for i in range(n_nodes)]

        ax.scatter(
            pos[:, 0],
            pos[:, 1],
            s=node_sizes,
            c=node_cols,
            edgecolors=edge_cols,
            linewidths=line_ws,
            alpha=0.92,
            zorder=3,
        )

        for i, node_name in zip(sorted(label_set), _short_labels([selected_nodes[i] for i in sorted(label_set)], 20)):
            ax.annotate(
                node_name,
                xy=(float(pos[i, 0]), float(pos[i, 1])),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=max(7.0, font_size - 1.5),
                color="#1a202c",
                bbox={"boxstyle": "round,pad=0.15", "fc": "#ffffff", "ec": "none", "alpha": 0.72},
                zorder=5,
            )

        comm_counts = Counter(communities)
        handles: list[Any] = [
            Line2D([0], [0], color=col_pos_edge, linestyle="-", linewidth=1.6, label=f"r > 0 (n={pos_edges})"),
            Line2D([0], [0], color=col_neg_edge, linestyle="--", linewidth=1.6, label=f"r < 0 (n={neg_edges})"),
        ]
        shown_comms = min(n_comms, 8)
        for c_id in range(shown_comms):
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="none",
                    markerfacecolor=comm_colors[c_id % len(comm_colors)],
                    markeredgecolor="#ffffff",
                    markersize=6.5,
                    label=f"Community {c_id + 1} (n={comm_counts[c_id]})",
                )
            )
        if n_comms > shown_comms:
            handles.append(Line2D([], [], color="none", label=f"+ {n_comms - shown_comms} communities"))
        ax.legend(
            handles=handles,
            frameon=True,
            facecolor="#ffffff",
            edgecolor="#cbd5e0",
            bbox_to_anchor=(1.02, 1.0),
            loc="upper left",
        )
        ax.axis("off")
        ax.set_title(fig_title, pad=10)
        fig.tight_layout()

    return _save_and_record(
        ws,
        fig=fig,
        figure_type="network",
        out_pfx=out_pfx,
        title=fig_title,
        fmt=fmt,
        palette=palette,
        width=width,
        height=height,
        dpi=dpi,
        font_size=font_size,
        seed=seed,
        parameters={
            "layout": layout,
            "max_nodes": int(max_nodes),
            "min_abs_corr": float(min_abs_corr),
            "label_top": int(label_top),
        },
        summary={
            "nodes_plotted": n_nodes,
            "nodes_total": len(deg_counter),
            "edges_plotted": len(kept_edges),
            "edges_total": len(raw_edges),
            "positive_edges": pos_edges,
            "negative_edges": neg_edges,
            "communities_count": n_comms,
            "labeled_nodes": [selected_nodes[i] for i in sorted(label_set)],
        },
        sources=sources,
    )


# ---------------------------------------------------------------------------
# 7. Asymptotic richness & species accumulation figure (`figure richness`)
# ---------------------------------------------------------------------------


def run_figure_richness(
    ws: Workspace,
    *,
    hill_curve_path: Path | None = None,
    accumulation_path: Path | None = None,
    samples_table_path: Path | None = None,
    title: str | None = None,
    palette: str = "okabe_ito",
    fmt: str = "both",
    width: float | None = None,
    height: float = 4.8,
    dpi: int = 300,
    font_size: float = 9.0,
    seed: int = 42,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Render deterministic Hill iNEXT curves (q=0,1,2) and species accumulation curve."""
    hpath = hill_curve_path
    apath = accumulation_path
    if hpath is None and apath is None:
        if (ws.metrics_dir / "richness_extrap_hill_curve.tsv").is_file():
            hpath = ws.metrics_dir / "richness_extrap_hill_curve.tsv"
        if (ws.metrics_dir / "richness_extrap_accumulation.tsv").is_file():
            apath = ws.metrics_dir / "richness_extrap_accumulation.tsv"
    elif apath is None:
        apath = _sibling(hpath, "_hill_curve.tsv", "_accumulation.tsv")
    elif hpath is None:
        hpath = _sibling(apath, "_accumulation.tsv", "_hill_curve.tsv")

    if hpath is None and apath is None:
        raise FigureRefused(
            "informe --hill-curve e/ou --accumulation (ou execute richness-extrap antes)"
        )

    sources: dict[str, dict[str, str]] = {}
    hill_df: pd.DataFrame | None = None
    accum_df: pd.DataFrame | None = None

    if hpath is not None:
        if not hpath.is_file():
            raise FigureRefused(f"tabela de curva Hill não encontrada: {hpath}")
        hill_df = read_labeled_tsv(hpath, FigureRefused)
        req_h = {"size_m", "method", "hill_q0", "hill_q1", "hill_q2"}
        miss_h = sorted(req_h - set(hill_df.columns))
        if miss_h:
            raise FigureRefused(f"colunas obrigatórias ausentes em {hpath}: {', '.join(miss_h)}")
        if hill_df.empty:
            raise FigureRefused(f"tabela de curva Hill vazia: {hpath}")
        for col in ("size_m", "hill_q0", "hill_q1", "hill_q2"):
            try:
                hill_df[col] = pd.to_numeric(hill_df[col], errors="raise")
            except (ValueError, TypeError) as exc:
                raise FigureRefused(f"valor não numérico em {hpath}: {exc}") from None
            if not np.all(np.isfinite(hill_df[col].to_numpy(dtype=float))):
                raise FigureRefused(f"NaN ou infinito encontrado em {hpath}")
        hill_df = hill_df.sort_values("size_m")
        sources["hill_curve_table"] = {"path": str(hpath), "sha256": sha256_file(hpath)}

    if apath is not None:
        if not apath.is_file():
            raise FigureRefused(f"tabela de acumulação não encontrada: {apath}")
        accum_df = read_labeled_tsv(apath, FigureRefused)
        req_a = {"n_samples", "mao_tau_mean", "perm_mean", "ci95_low", "ci95_high"}
        miss_a = sorted(req_a - set(accum_df.columns))
        if miss_a:
            raise FigureRefused(f"colunas obrigatórias ausentes em {apath}: {', '.join(miss_a)}")
        if accum_df.empty:
            raise FigureRefused(f"tabela de acumulação vazia: {apath}")
        for col in ("n_samples", "mao_tau_mean", "perm_mean", "ci95_low", "ci95_high"):
            try:
                accum_df[col] = pd.to_numeric(accum_df[col], errors="raise")
            except (ValueError, TypeError) as exc:
                raise FigureRefused(f"valor não numérico em {apath}: {exc}") from None
            if not np.all(np.isfinite(accum_df[col].to_numpy(dtype=float))):
                raise FigureRefused(f"NaN ou infinito encontrado em {apath}")
        accum_df = accum_df.sort_values("n_samples")
        sources["accumulation_table"] = {"path": str(apath), "sha256": sha256_file(apath)}

    chao1_med: float | None = None
    if samples_table_path is not None:
        if not samples_table_path.is_file():
            raise FigureRefused(f"tabela de estimadores por amostra não encontrada: {samples_table_path}")
        sdf = read_labeled_tsv(samples_table_path, FigureRefused)
        if "chao1" in sdf.columns and not sdf.empty:
            c_vals = pd.to_numeric(sdf["chao1"], errors="coerce").dropna()
            if not c_vals.empty:
                chao1_med = round(float(c_vals.median()), 3)
        sources["samples_table"] = {
            "path": str(samples_table_path),
            "sha256": sha256_file(samples_table_path),
        }

    two_panel = hill_df is not None and accum_df is not None
    eff_width = float(width) if width is not None else (11.2 if two_panel else 6.8)
    _validate_render_params(
        fmt=fmt, palette=palette, width=eff_width, height=height, dpi=dpi, font_size=font_size
    )

    fig_title = title or "Asymptotic Richness & Species Accumulation"
    out_pfx = _normalize_figure_prefix(prefix, "richness")
    pal = _palette_colors(palette, 4)

    with matplotlib.rc_context(_rc_params(font_size)):
        fig = Figure(figsize=(eff_width, height))
        panel_idx = 1
        n_panels = 2 if two_panel else 1

        if hill_df is not None:
            ax_h = fig.add_subplot(1, n_panels, panel_idx)
            panel_idx += 1
            ax_h.grid(True, alpha=0.5, zorder=0)

            obs_rows = hill_df.loc[hill_df["method"].astype(str) == "observed"]
            interp_df = hill_df.loc[hill_df["method"].astype(str).isin({"interpolated", "observed"})]
            extrap_df = hill_df.loc[hill_df["method"].astype(str).isin({"observed", "extrapolated"})]

            for (qcol, qlbl), col in zip(
                (("hill_q0", "q=0 (Richness)"), ("hill_q1", "q=1 (Shannon eff.)"), ("hill_q2", "q=2 (Simpson eff.)")),
                pal[:3],
            ):
                if not interp_df.empty:
                    ax_h.plot(
                        interp_df["size_m"].to_numpy(dtype=float),
                        interp_df[qcol].to_numpy(dtype=float),
                        color=col,
                        linestyle="-",
                        linewidth=2.0,
                        label=qlbl,
                        zorder=3,
                    )
                if not extrap_df.empty:
                    ax_h.plot(
                        extrap_df["size_m"].to_numpy(dtype=float),
                        extrap_df[qcol].to_numpy(dtype=float),
                        color=col,
                        linestyle="--",
                        linewidth=1.8,
                        zorder=3,
                    )
                if not obs_rows.empty:
                    ax_h.scatter(
                        obs_rows["size_m"].to_numpy(dtype=float),
                        obs_rows[qcol].to_numpy(dtype=float),
                        color=col,
                        marker="D",
                        s=44,
                        edgecolors="#1a202c",
                        linewidths=0.8,
                        zorder=5,
                    )

            handles_h, _ = ax_h.get_legend_handles_labels()
            handles_h.extend(
                [
                    Line2D([0], [0], color="#4a5568", linestyle="-", linewidth=1.6, label="Interpolated"),
                    Line2D([0], [0], color="#4a5568", linestyle="--", linewidth=1.6, label="Extrapolated"),
                    Line2D(
                        [0],
                        [0],
                        marker="D",
                        color="none",
                        markerfacecolor="#4a5568",
                        markeredgecolor="#1a202c",
                        markersize=5.5,
                        label="Observed size",
                    ),
                ]
            )
            ax_h.set_xlabel("Sequencing reads (m)")
            ax_h.set_ylabel("Effective diversity (Hill numbers)")
            ax_h.set_title("Hill Interpolation / Extrapolation" if two_panel else fig_title, pad=8)
            ax_h.legend(handles=handles_h, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e0", loc="best")

        if accum_df is not None:
            ax_a = fig.add_subplot(1, n_panels, panel_idx)
            ax_a.grid(True, alpha=0.5, zorder=0)
            xs = accum_df["n_samples"].to_numpy(dtype=float)
            mao = accum_df["mao_tau_mean"].to_numpy(dtype=float)
            pmean = accum_df["perm_mean"].to_numpy(dtype=float)
            lo = accum_df["ci95_low"].to_numpy(dtype=float)
            hi = accum_df["ci95_high"].to_numpy(dtype=float)

            ax_a.fill_between(
                xs,
                lo,
                hi,
                color=pal[0],
                alpha=0.22,
                label="Permutation 95% CI",
                zorder=2,
            )
            ax_a.plot(
                xs,
                pmean,
                color=pal[0],
                linewidth=2.0,
                marker="o",
                markersize=3.5,
                label="Permutation mean",
                zorder=3,
            )
            ax_a.plot(
                xs,
                mao,
                color=pal[1],
                linestyle="--",
                linewidth=1.8,
                label="Mao Tau exact",
                zorder=4,
            )
            ax_a.set_xlabel("Samples accumulated (n)")
            ax_a.set_ylabel("Cumulative features (count)")
            subtitle = (
                f"Species Accumulation (median Chao1={chao1_med})"
                if chao1_med is not None
                else "Species Accumulation"
            )
            ax_a.set_title(subtitle if two_panel else fig_title, pad=8)
            ax_a.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e0", loc="lower right")

        if two_panel:
            fig.suptitle(fig_title, y=1.01, fontsize=font_size + 2.0)
        fig.tight_layout()

    return _save_and_record(
        ws,
        fig=fig,
        figure_type="richness",
        out_pfx=out_pfx,
        title=fig_title,
        fmt=fmt,
        palette=palette,
        width=eff_width,
        height=height,
        dpi=dpi,
        font_size=font_size,
        seed=seed,
        parameters={
            "has_hill_curve": hill_df is not None,
            "has_accumulation": accum_df is not None,
        },
        summary={
            "hill_points": len(hill_df) if hill_df is not None else 0,
            "accumulation_samples": len(accum_df) if accum_df is not None else 0,
            "median_sample_chao1": chao1_med,
        },
        sources=sources,
    )
