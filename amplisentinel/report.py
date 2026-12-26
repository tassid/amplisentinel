"""Stage 11 + Bioinformatics Suite: deterministic static HTML report (`amplisentinel report`).

Generated strictly from `.amplisentinel/ledger.jsonl`, `.amplisentinel/state.json`,
`.amplisentinel/metrics/*.json`, `.amplisentinel/metrics/*.tsv`, `.amplisentinel/refdb.json`,
and `.qzv` files inside the workspace. Every number cites its source file and sha256.
Human entries (`actor == "human"`) are copied literally. No AI-generated or interpretive
text appears anywhere in the HTML, and no external scripts or network resources are used.
"""

from __future__ import annotations

import base64
import csv
import html
import json
import math
from pathlib import Path
from typing import Any

from .choices import TAXONOMY_RANKS
from .common import own_file, sha256_file, utc_iso, write_text_atomic
from .queries import classify_metric_stem
from .workspace import Workspace

_PALETTE = [
    "#2b6cb0",
    "#2f855a",
    "#c05621",
    "#6b46c1",
    "#b83280",
    "#2c7a7b",
]


def _esc(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    return html.escape("" if value is None else str(value), quote=True)


def _code(value: Any) -> str:
    return f"<code>{_esc(value)}</code>"


def _rel(ws: Workspace, path: Path) -> str:
    try:
        return path.relative_to(ws.root).as_posix()
    except ValueError:
        return str(path)


def _source_line(ws: Workspace, path: Path, digest: str) -> str:
    return f"<p>Source: {_code(_rel(ws, path))} (sha256 {_code(digest)})</p>"


def _recorded_table(ws: Workspace, info: Any) -> tuple[Path | None, str]:
    """The table an analysis recorded, and a line for the report when its plot cannot be drawn from it.

    A project folder that was moved or copied has its own copy of the file; the one in the old place
    belongs to another project. A file whose sha256 changed is not the one the analysis wrote.
    """
    if not isinstance(info, dict) or not info.get("path"):
        return None, ""
    path = own_file(ws, Path(info["path"]))
    if not path.is_file():
        return None, f"<p>Plot not drawn, file not found: {_code(_rel(ws, path))}</p>"
    if info.get("sha256") and sha256_file(path) != info["sha256"]:
        return None, f"<p>Plot not drawn, sha256 differs from the recorded one: {_code(_rel(ws, path))}</p>"
    return path, ""


def _shown(rows: list[Any], limit: int, total: Any = None) -> str:
    """How many rows a table shows when it does not show all. `total` when the source itself lists only the first."""
    every = total if isinstance(total, int) else len(rows)
    return f"<p>Rows shown: {limit} of {every}</p>" if every > limit else ""


def _svg_volcano_plot(title: str, tsv_path: Path, alpha: float) -> str:
    """Deterministic inline SVG volcano plot (effect / LFC vs -log10(q_value))."""
    if not tsv_path.is_file():
        return ""
    pts: list[tuple[float, float, float]] = []
    try:
        with tsv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            cols = list(reader.fieldnames or [])
            xcol = next((c for c in ("effect_size", "lfc", "effect", "log2fc", "clr_diff") if c in cols), None)
            qcol = next((c for c in ("q_value", "qval", "padj", "p_value") if c in cols), None)
            if not xcol or not qcol:
                return ""
            y_name = "p" if qcol == "p_value" else "q"
            for row in reader:
                try:
                    xv = float(row[xcol])
                    qv = float(row[qcol])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(xv) and math.isfinite(qv) and qv >= 0.0:
                    yv = -math.log10(max(qv, 1e-300))
                    pts.append((xv, yv, qv))
    except OSError:
        return ""
    if len(pts) < 2:
        return ""

    width, height = 620, 260
    pad_l, pad_r, pad_t, pad_b = 54, 24, 32, 38
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b
    max_abs_x = max((abs(p[0]) for p in pts), default=1.0) * 1.1 or 1.0
    max_y = max(max((p[1] for p in pts), default=2.0), -math.log10(max(alpha, 1e-300)) + 0.5) * 1.1

    def sx(x: float) -> float:
        return pad_l + (x + max_abs_x) / (2.0 * max_abs_x) * pw

    def sy(y: float) -> float:
        return pad_t + (1.0 - max(0.0, min(max_y, y)) / max_y) * ph

    y_alpha = sy(-math.log10(max(alpha, 1e-300)))
    x_zero = sx(0.0)
    out = [
        (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}">'),
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" stroke="#e2e8f0"/>',
        f'<text x="{pad_l}" y="20" font-size="13" font-weight="600" fill="#1a365d">{_esc(title)}</text>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ph}" stroke="#4a5568"/>',
        f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{pad_l + pw}" y2="{pad_t + ph}" stroke="#4a5568"/>',
        f'<line x1="{x_zero:.1f}" y1="{pad_t}" x2="{x_zero:.1f}" y2="{pad_t + ph}" stroke="#cbd5e0" stroke-dasharray="3,3"/>',
        f'<line x1="{pad_l}" y1="{y_alpha:.1f}" x2="{pad_l + pw}" y2="{y_alpha:.1f}" stroke="#c05621" stroke-dasharray="4,3"/>',
    ]
    for xv, yv, qv in pts:
        col = "#718096" if qv >= alpha else ("#c05621" if xv >= 0 else "#2b6cb0")
        out.append(f'<circle cx="{sx(xv):.1f}" cy="{sy(yv):.1f}" r="3.0" fill="{col}" fill-opacity="0.8"/>')
    out.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{height - 8}" text-anchor="middle" font-size="11" fill="#2d3748">'
        f'Effect / LFC [-{max_abs_x:.2f} .. +{max_abs_x:.2f}]</text>'
    )
    out.append(
        f'<text x="14" y="{pad_t + ph / 2:.1f}" text-anchor="middle" font-size="11" fill="#2d3748" '
        f'transform="rotate(-90 14 {pad_t + ph / 2:.1f})">-log10({y_name}) [0 .. {max_y:.1f}]</text>'
    )
    out.append("</svg>")
    return "\n".join(out)


def _svg_stacked_taxa_barplot(title: str, rel_tsv_path: Path, *, max_samples: int = 24, top_n: int = 6) -> str:
    """Deterministic inline SVG stacked relative-abundance barplot across samples."""
    if not rel_tsv_path.is_file():
        return ""
    try:
        with rel_tsv_path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.reader(fh, delimiter="\t"))
    except OSError:
        return ""
    if len(rows) < 2 or len(rows[0]) < 2:
        return ""
    samples = rows[0][1 : 1 + max_samples]
    if len(rows[0]) - 1 > max_samples:
        title += f", first {max_samples} of {len(rows[0]) - 1} samples"
    taxa_vals: list[tuple[str, list[float]]] = []
    for r in rows[1:]:
        if len(r) < 2:
            continue
        lbl = r[0]
        vals = [float(r[i]) if i < len(r) else 0.0 for i in range(1, 1 + len(samples))]
        taxa_vals.append((lbl, vals))
    if not taxa_vals:
        return ""

    taxa_vals.sort(key=lambda t: (-sum(t[1]) / max(len(t[1]), 1), t[0]))
    top = taxa_vals[:top_n]
    rest = taxa_vals[top_n:]
    if rest:
        other_vals = [sum(t[1][si] for t in rest) for si in range(len(samples))]
        top.append(("Other", other_vals))

    colors = [*_PALETTE, "#a0aec0"]
    width, height = 660, 270
    pad_l, pad_r, pad_t, pad_b = 46, 175, 32, 48
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b
    n_s = len(samples)
    slot_w = pw / float(max(n_s, 1))
    bar_w = max(4.0, slot_w * 0.72)

    out = [
        (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}">'),
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" stroke="#e2e8f0"/>',
        f'<text x="{pad_l}" y="20" font-size="13" font-weight="600" fill="#1a365d">{_esc(title)}</text>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ph}" stroke="#4a5568"/>',
        f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{pad_l + pw}" y2="{pad_t + ph}" stroke="#4a5568"/>',
    ]
    for si, sid in enumerate(samples):
        bx = pad_l + si * slot_w + (slot_w - bar_w) / 2.0
        cum = 0.0
        for ti, (_, vals) in enumerate(top):
            v = max(0.0, min(1.0 - cum, vals[si]))
            if v <= 1e-6:
                continue
            y_top = pad_t + (1.0 - (cum + v)) * ph
            bh = v * ph
            out.append(f'<rect x="{bx:.1f}" y="{y_top:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{colors[ti % len(colors)]}"/>')
            cum += v
        if n_s <= 16 or si % 2 == 0:
            out.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{pad_t + ph + 13}" text-anchor="middle" '
                f'font-size="9" fill="#4a5568">{_esc(sid[:8])}</text>'
            )

    lx = pad_l + pw + 10
    for ti, (lbl, _) in enumerate(top):
        ly = pad_t + 6 + ti * 18
        short_lbl = lbl.split(";")[-1][:22]
        out.append(f'<rect x="{lx}" y="{ly}" width="10" height="10" fill="{colors[ti % len(colors)]}"/>')
        out.append(f'<text x="{lx + 14}" y="{ly + 9}" font-size="10" fill="#2d3748">{_esc(short_lbl)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def _svg_core_heatmap(title: str, grid_rows: list[dict[str, Any]]) -> str:
    """Deterministic inline SVG heatmap for core microbiome prevalence x detection grid."""
    if not grid_rows:
        return ""
    dets = sorted({float(r["detection_threshold"]) for r in grid_rows})
    prevs = sorted({float(r["prevalence_threshold"]) for r in grid_rows})
    if not dets or not prevs:
        return ""
    lookup = {(float(r["detection_threshold"]), float(r["prevalence_threshold"])): r for r in grid_rows}
    cell_w, cell_h = 74, 30
    pad_l, pad_t, pad_r, pad_b = 92, 46, 20, 26
    width = pad_l + len(prevs) * cell_w + pad_r
    height = pad_t + len(dets) * cell_h + pad_b

    out = [
        (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}">'),
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" stroke="#e2e8f0"/>',
        f'<text x="{pad_l}" y="20" font-size="13" font-weight="600" fill="#1a365d">{_esc(title)}</text>',
    ]
    for pi, p in enumerate(prevs):
        cx = pad_l + pi * cell_w + cell_w / 2.0
        out.append(f'<text x="{cx:.1f}" y="{pad_t - 8}" text-anchor="middle" font-size="10" fill="#2d3748">&gt;={p:g}</text>')
    for di, d in enumerate(dets):
        cy = pad_t + di * cell_h + cell_h / 2.0 + 4
        out.append(f'<text x="{pad_l - 8}" y="{cy:.1f}" text-anchor="end" font-size="10" fill="#2d3748">det {d:g}</text>')
        for pi, p in enumerate(prevs):
            cell = lookup.get((d, p))
            pct = float(cell["core_read_mass_pct"]) if cell else 0.0
            cnt = int(cell["core_taxa_count"]) if cell else 0
            # Interpolate blue intensity from read-mass percentage [0..100]
            alpha_f = 0.08 + 0.78 * max(0.0, min(1.0, pct / 100.0))
            x0 = pad_l + pi * cell_w
            y0 = pad_t + di * cell_h
            out.append(
                f'<rect x="{x0}" y="{y0}" width="{cell_w - 2}" height="{cell_h - 2}" '
                f'fill="#2b6cb0" fill-opacity="{alpha_f:.2f}" stroke="#cbd5e0"/>'
            )
            txt_col = "#ffffff" if alpha_f > 0.55 else "#1a202c"
            out.append(
                f'<text x="{x0 + (cell_w - 2) / 2:.1f}" y="{y0 + 18}" text-anchor="middle" '
                f'font-size="10" fill="{txt_col}">{cnt} ({pct:.0f}%)</text>'
            )
    out.append("</svg>")
    return "\n".join(out)


def _svg_roc_and_calibration(
    title: str,
    roc_pts: list[dict[str, Any]],
    cal_bins: list[dict[str, Any]],
    auc_val: Any,
    ece_val: Any,
) -> str:
    """Side-by-side deterministic inline SVG: ROC curve (left) and calibration reliability (right)."""
    if not roc_pts:
        return ""
    width, height = 660, 290
    pad_t, _pad_b = 38, 40
    size = 205
    x1_l = 52
    x2_l = 395

    def _panel_axes(xl: int, heading: str, xlab: str, ylab: str) -> list[str]:
        out = [
            f'<text x="{xl}" y="22" font-size="12" font-weight="600" fill="#1a365d">{_esc(heading)}</text>',
            f'<rect x="{xl}" y="{pad_t}" width="{size}" height="{size}" fill="#ffffff" stroke="#cbd5e0"/>',
            f'<line x1="{xl}" y1="{pad_t + size}" x2="{xl + size}" y2="{pad_t}" stroke="#a0aec0" stroke-dasharray="4,3"/>',
            f'<text x="{xl + size / 2:.1f}" y="{height - 10}" text-anchor="middle" font-size="10" fill="#2d3748">{_esc(xlab)}</text>',
            (f'<text x="{xl - 34}" y="{pad_t + size / 2:.1f}" text-anchor="middle" font-size="10" fill="#2d3748" '
            f'transform="rotate(-90 {xl - 34} {pad_t + size / 2:.1f})">{_esc(ylab)}</text>'),
        ]
        for t in (0.0, 0.5, 1.0):
            xx = xl + t * size
            yy = pad_t + (1.0 - t) * size
            out.append(f'<text x="{xx:.1f}" y="{pad_t + size + 13}" text-anchor="middle" font-size="9" fill="#4a5568">{t:.1f}</text>')
            out.append(f'<text x="{xl - 6}" y="{yy + 3:.1f}" text-anchor="end" font-size="9" fill="#4a5568">{t:.1f}</text>')
        return out

    parts = [
        (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}">'),
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" stroke="#e2e8f0"/>',
    ]
    parts.extend(_panel_axes(x1_l, f"ROC curve (AUC={auc_val})", "False positive rate", "True positive rate"))
    roc_coords = " ".join(
        f"{x1_l + float(p['fpr']) * size:.1f},{pad_t + (1.0 - float(p['tpr'])) * size:.1f}"
        for p in roc_pts
    )
    parts.append(f'<polyline fill="none" stroke="#2b6cb0" stroke-width="2.0" points="{roc_coords}"/>')

    parts.extend(_panel_axes(x2_l, f"Reliability diagram (ECE={ece_val})", "Mean predicted prob.", "Observed positive rate"))
    valid_bins = [b for b in cal_bins if (b.get("count") or 0) > 0 and b.get("mean_predicted") is not None]
    if valid_bins:
        cal_coords = " ".join(
            f"{x2_l + float(b['mean_predicted']) * size:.1f},{pad_t + (1.0 - float(b['observed_rate'])) * size:.1f}"
            for b in valid_bins
        )
        parts.append(f'<polyline fill="none" stroke="#c05621" stroke-width="1.8" points="{cal_coords}"/>')
        for b in valid_bins:
            cx = x2_l + float(b["mean_predicted"]) * size
            cy = pad_t + (1.0 - float(b["observed_rate"])) * size
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.5" fill="#c05621"/>')

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_sloan_occupancy(title: str, points: list[dict[str, Any]], sloan: dict[str, Any]) -> str:
    """Deterministic log10(mean relative abundance) vs occupancy scatter with Sloan curve & 95% PI."""
    valid_pts = [
        p
        for p in points
        if isinstance(p.get("mean_rel_abund"), (int, float))
        and float(p["mean_rel_abund"]) > 0.0
        and isinstance(p.get("occupancy_observed"), (int, float))
    ]
    if not valid_pts:
        return ""
    width, height = 640, 280
    pad_l, pad_r, pad_t, pad_b = 58, 24, 34, 42
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    xs_log = [math.log10(float(p["mean_rel_abund"])) for p in valid_pts]
    xmin = min(xs_log) - 0.15
    xmax = max(xs_log) + 0.15
    if xmax <= xmin:
        xmax = xmin + 1.0

    def sx(lx: float) -> float:
        return pad_l + (lx - xmin) / (xmax - xmin) * plot_w

    def sy(occ: float) -> float:
        return pad_t + (1.0 - max(0.0, min(1.0, occ))) * plot_h

    band_colors = {
        "above_upper_95pi": "#c05621",
        "within_95pi": "#2b6cb0",
        "below_lower_95pi": "#2f855a",
        "not_fitted": "#718096",
    }

    parts = [
        (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}">'),
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" stroke="#e2e8f0"/>',
        f'<text x="{pad_l}" y="20" font-size="13" font-weight="600" fill="#1a365d">{_esc(title)}</text>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#4a5568"/>',
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="#4a5568"/>',
    ]

    for ytick in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = sy(ytick)
        parts.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + plot_w}" y2="{yy:.1f}" stroke="#edf2f7"/>')
        parts.append(
            f'<text x="{pad_l - 6}" y="{yy + 4:.1f}" text-anchor="end" font-size="10" fill="#4a5568">{ytick:.2f}</text>'
        )

    for p in valid_pts:
        cx = sx(math.log10(float(p["mean_rel_abund"])))
        cy = sy(float(p["occupancy_observed"]))
        col = band_colors.get(str(p.get("sloan_band")), "#718096")
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.0" fill="{col}" fill-opacity="0.75"/>')

    if sloan.get("fitted"):
        curve_pts = sorted(
            [
                (
                    math.log10(float(p["mean_rel_abund"])),
                    float(p["sloan_occupancy_predicted"]),
                    float(p["sloan_pi95_lower"]),
                    float(p["sloan_pi95_upper"]),
                )
                for p in valid_pts
                if p.get("sloan_occupancy_predicted") is not None
                and p.get("sloan_pi95_lower") is not None
                and p.get("sloan_pi95_upper") is not None
            ],
            key=lambda t: t[0],
        )
        if len(curve_pts) >= 2:
            mid_d = " ".join(f"{sx(t[0]):.1f},{sy(t[1]):.1f}" for t in curve_pts)
            lo_d = " ".join(f"{sx(t[0]):.1f},{sy(t[2]):.1f}" for t in curve_pts)
            hi_d = " ".join(f"{sx(t[0]):.1f},{sy(t[3]):.1f}" for t in curve_pts)
            parts.append(f'<polyline fill="none" stroke="#1a202c" stroke-width="1.8" points="{mid_d}"/>')
            parts.append(f'<polyline fill="none" stroke="#4a5568" stroke-width="1.1" stroke-dasharray="4,3" points="{lo_d}"/>')
            parts.append(f'<polyline fill="none" stroke="#4a5568" stroke-width="1.1" stroke-dasharray="4,3" points="{hi_d}"/>')

    parts.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 8}" text-anchor="middle" font-size="11" fill="#2d3748">'
        f'log10(mean relative abundance) [{xmin:.2f} .. {xmax:.2f}]</text>'
    )
    parts.append(
        f'<text x="14" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" font-size="11" fill="#2d3748" '
        f'transform="rotate(-90 14 {pad_t + plot_h / 2:.1f})">Observed occupancy</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_baselga_partition(title: str, baselga: dict[str, Any]) -> str:
    """Deterministic stacked horizontal SVG bars for Baselga turnover vs nestedness."""
    rows: list[tuple[str, float, float]] = []
    for label, key in (
        ("Sorensen (SIM + SNE)", "sorensen"),
        ("Jaccard (JTU + JNE)", "jaccard"),
        ("Bray-Curtis (bal + gra)", "braycurtis"),
    ):
        block = baselga.get(key) or {}
        turn = (block.get("turnover_or_balanced") or {}).get("median")
        nest = (block.get("nestedness_or_gradient") or {}).get("median")
        if turn is not None and nest is not None:
            rows.append((label, float(turn), float(nest)))
    if not rows:
        return ""
    w = 640
    left = 185
    right = 90
    bar_h = 22
    gap = 12
    top = 34
    h = top + len(rows) * (bar_h + gap) + 34
    plot_w = w - left - right
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff" stroke="#cbd5e0"/>',
        f'<text x="12" y="21" font-family="system-ui,sans-serif" font-size="13" font-weight="600" fill="#1a365d">{_esc(title)}</text>',
    ]
    for i, (lbl, t_v, n_v) in enumerate(rows):
        y = top + i * (bar_h + gap)
        tw = max(0.0, min(1.0, t_v)) * plot_w
        nw = max(0.0, min(1.0 - min(1.0, t_v), n_v)) * plot_w
        parts.append(
            f'<text x="{left - 8}" y="{y + 15}" text-anchor="end" font-family="system-ui,sans-serif" font-size="11" fill="#2d3748">{_esc(lbl)}</text>'
        )
        parts.append(f'<rect x="{left}" y="{y}" width="{plot_w:.1f}" height="{bar_h}" fill="#edf2f7"/>')
        parts.append(f'<rect x="{left}" y="{y}" width="{tw:.1f}" height="{bar_h}" fill="#2b6cb0"/>')
        parts.append(f'<rect x="{left + tw:.1f}" y="{y}" width="{nw:.1f}" height="{bar_h}" fill="#ed8936"/>')
        parts.append(
            f'<text x="{left + plot_w + 6}" y="{y + 15}" font-family="ui-monospace,monospace" font-size="10" fill="#1a202c">'
            f'{t_v:.3f}+{n_v:.3f}</text>'
        )
    ly = h - 12
    parts.append(f'<rect x="{left}" y="{ly - 9}" width="10" height="10" fill="#2b6cb0"/>')
    parts.append(f'<text x="{left + 14}" y="{ly}" font-family="system-ui,sans-serif" font-size="10" fill="#2d3748">Turnover / balanced</text>')
    parts.append(f'<rect x="{left + 140}" y="{ly - 9}" width="10" height="10" fill="#ed8936"/>')
    parts.append(f'<text x="{left + 154}" y="{ly}" font-family="system-ui,sans-serif" font-size="10" fill="#2d3748">Nestedness / gradient</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_correlogram(title: str, classes: list[dict[str, Any]]) -> str:
    """Deterministic inline SVG Mantel correlogram across distance classes."""
    pts = [c for c in classes if c.get("mantel_r") is not None and c.get("dist_midpoint") is not None]
    if len(pts) < 2:
        return ""
    w, h = 640, 220
    left, right, top, bottom = 58, 24, 32, 36
    pw = w - left - right
    ph = h - top - bottom
    xs = [float(p["dist_midpoint"]) for p in pts]
    ys = [float(p["mantel_r"]) for p in pts]
    xmin, xmax = min(xs), max(xs)
    if xmax <= xmin:
        xmax = xmin + 1.0
    ymax = max(0.25, max(abs(y) for y in ys) * 1.15)
    ymin = -ymax

    def sx(x: float) -> float:
        return left + ((x - xmin) / (xmax - xmin)) * pw

    def sy(y: float) -> float:
        return top + (1.0 - (y - ymin) / (ymax - ymin)) * ph

    y0 = sy(0.0)
    poly = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff" stroke="#cbd5e0"/>',
        f'<text x="12" y="20" font-family="system-ui,sans-serif" font-size="13" font-weight="600" fill="#1a365d">{_esc(title)}</text>',
        f'<line x1="{left}" y1="{y0:.1f}" x2="{w - right}" y2="{y0:.1f}" stroke="#718096" stroke-dasharray="4,3"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{h - bottom}" stroke="#4a5568"/>',
        f'<line x1="{left}" y1="{h - bottom}" x2="{w - right}" y2="{h - bottom}" stroke="#4a5568"/>',
        f'<polyline fill="none" stroke="#2b6cb0" stroke-width="2" points="{poly}"/>',
        f'<text x="{left - 6}" y="{top + 8}" text-anchor="end" font-family="ui-monospace,monospace" font-size="10" fill="#4a5568">+{ymax:.2f}</text>',
        f'<text x="{left - 6}" y="{y0 + 3:.1f}" text-anchor="end" font-family="ui-monospace,monospace" font-size="10" fill="#4a5568">0.00</text>',
        f'<text x="{left - 6}" y="{h - bottom}" text-anchor="end" font-family="ui-monospace,monospace" font-size="10" fill="#4a5568">-{ymax:.2f}</text>',
    ]
    for p, x, y in zip(pts, xs, ys):
        pholm = p.get("p_holm")
        filled = "#c53030" if (pholm is not None and float(pholm) < 0.05) else "#ffffff"
        parts.append(
            f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4.5" fill="{filled}" stroke="#2b6cb0" stroke-width="1.8"/>'
        )
    parts.append(
        f'<text x="{left + pw / 2:.1f}" y="{h - 10}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="10" fill="#4a5568">'
        'Distance class midpoint (filled red: p_holm &lt; 0.05)</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_source_proportions(title: str, sinks: list[dict[str, Any]], source_names: list[str]) -> str:
    """Deterministic stacked horizontal bar SVG for microbial source proportions per sink."""
    shown = sinks[:20]
    if not shown or not source_names:
        return ""
    palette = ["#2b6cb0", "#38a169", "#d69e2e", "#805ad5", "#dd6b20", "#319795", "#e53e3e", "#718096"]
    w = 660
    left = 130
    right = 24
    bar_h = 18
    gap = 7
    top = 34
    legend_rows = max(1, (len(source_names) + 4) // 5)
    h = top + len(shown) * (bar_h + gap) + 18 + legend_rows * 16
    plot_w = w - left - right
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff" stroke="#cbd5e0"/>',
        f'<text x="12" y="21" font-family="system-ui,sans-serif" font-size="13" font-weight="600" fill="#1a365d">{_esc(title)}</text>',
    ]
    for i, sk in enumerate(shown):
        y = top + i * (bar_h + gap)
        lbl = str(sk.get("sink_id") or "")[:18]
        parts.append(
            f'<text x="{left - 6}" y="{y + 13}" text-anchor="end" font-family="ui-monospace,monospace" font-size="10" fill="#2d3748">{_esc(lbl)}</text>'
        )
        x_cur = float(left)
        props = sk.get("proportions") or {}
        for k_i, sname in enumerate(source_names):
            val = max(0.0, float(props.get(sname, 0.0)))
            seg_w = val * plot_w
            color = "#a0aec0" if sname == "Unknown" else palette[k_i % (len(palette) - 1)]
            if seg_w > 0.2:
                parts.append(f'<rect x="{x_cur:.1f}" y="{y}" width="{seg_w:.1f}" height="{bar_h}" fill="{color}"/>')
            x_cur += seg_w
    ly_base = top + len(shown) * (bar_h + gap) + 16
    for k_i, sname in enumerate(source_names):
        col = k_i % 5
        row = k_i // 5
        lx = left + col * 102
        ly = ly_base + row * 16
        color = "#a0aec0" if sname == "Unknown" else palette[k_i % (len(palette) - 1)]
        parts.append(f'<rect x="{lx}" y="{ly - 9}" width="9" height="9" fill="{color}"/>')
        parts.append(f'<text x="{lx + 13}" y="{ly}" font-family="system-ui,sans-serif" font-size="10" fill="#2d3748">{_esc(sname[:14])}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_bar_chart(title: str, items: list[tuple[str, float, str]]) -> str:
    if not items:
        return ""
    max_val = max((abs(v) for _, v, _ in items), default=1.0) or 1.0
    bar_h = 22
    gap = 8
    label_w = 210
    bar_max_w = 340
    height = 30 + len(items) * (bar_h + gap)
    width = label_w + bar_max_w + 110
    rows: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'role="img" aria-label="{_esc(title)}">'
        ),
        f'<text x="0" y="16" font-size="13" font-weight="bold" fill="#222">{_esc(title)}</text>',
    ]
    for i, (label, val, unit) in enumerate(items):
        y = 26 + i * (bar_h + gap)
        w = max(2.0, (abs(val) / max_val) * bar_max_w) if val > 0 else 0.0
        rows.append(
            f'<text x="{label_w - 8}" y="{y + 15}" text-anchor="end" font-size="12" fill="#333">'
            f"{_esc(label)}</text>"
        )
        rows.append(
            f'<rect x="{label_w}" y="{y + 2}" width="{w:.1f}" height="{bar_h - 4}" '
            'fill="#2b6cb0" rx="2"/>'
        )
        val_txt = f"{val:g}{unit}" if unit else f"{val:g}"
        rows.append(
            f'<text x="{label_w + w + 6:.1f}" y="{y + 15}" font-size="12" fill="#222">'
            f"{_esc(val_txt)}</text>"
        )
    rows.append("</svg>")
    return "\n".join(rows)


def _svg_line_chart(
    title: str,
    series: list[tuple[str, list[tuple[float, float]], str, str]],
    *,
    x_label: str = "Cycle",
    y_label: str = "Phred Q",
    y_min: float = 0.0,
    y_max: float = 42.0,
    ref_lines: list[tuple[float, str]] | None = None,
) -> str:
    """Deterministic inline SVG multi-series line chart (for Phred+33 cycle curves)."""
    valid_series = [(name, pts, color, dash) for name, pts, color, dash in series if pts]
    if not valid_series:
        return ""
    width = 680
    height = 260
    pad_l, pad_r, pad_t, pad_b = 54, 24, 34, 46
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_x = [x for _, pts, _, _ in valid_series for x, _ in pts]
    x_min = min(all_x)
    x_max = max(all_x)
    if x_max <= x_min:
        x_max = x_min + 1.0
    if y_max <= y_min:
        y_max = y_min + 1.0

    def sx(x: float) -> float:
        return pad_l + ((x - x_min) / (x_max - x_min)) * plot_w

    def sy(y: float) -> float:
        clamped = max(y_min, min(y_max, y))
        return pad_t + plot_h - ((clamped - y_min) / (y_max - y_min)) * plot_h

    out: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'role="img" aria-label="{_esc(title)}">'
        ),
        f'<text x="{pad_l}" y="18" font-size="13" font-weight="bold" fill="#222">{_esc(title)}</text>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="#f8fafc" stroke="#cbd5e0"/>',
    ]

    for y_ref, label in ref_lines or []:
        yy = sy(y_ref)
        out.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + plot_w}" y2="{yy:.1f}" '
            'stroke="#a0aec0" stroke-dasharray="4,3" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{pad_l - 6}" y="{yy + 4:.1f}" text-anchor="end" font-size="10" fill="#4a5568">'
            f"{_esc(label)}</text>"
        )

    for y_tick in (y_min, (y_min + y_max) / 2.0, y_max):
        yy = sy(y_tick)
        out.append(
            f'<text x="{pad_l - 6}" y="{yy + 4:.1f}" text-anchor="end" font-size="10" fill="#4a5568">'
            f"{y_tick:g}</text>"
        )

    for x_tick in (x_min, round((x_min + x_max) / 2.0), x_max):
        xx = sx(x_tick)
        out.append(
            f'<text x="{xx:.1f}" y="{pad_t + plot_h + 15}" text-anchor="middle" font-size="10" fill="#4a5568">'
            f"{x_tick:g}</text>"
        )

    out.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 10}" text-anchor="middle" '
        f'font-size="11" fill="#2d3748">{_esc(x_label)}</text>'
    )
    out.append(
        f'<text x="14" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" font-size="11" fill="#2d3748" '
        f'transform="rotate(-90 14 {pad_t + plot_h / 2:.1f})">{_esc(y_label)}</text>'
    )

    for name, pts, color, dash in valid_series:
        pts_sorted = sorted(pts, key=lambda p: p[0])
        poly = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts_sorted)
        dash_attr = f' stroke-dasharray="{_esc(dash)}"' if dash else ""
        out.append(
            f'<polyline fill="none" stroke="{_esc(color)}" stroke-width="2"{dash_attr} points="{poly}"/>'
        )

    # Legend along top right
    lx = pad_l + 6
    ly = pad_t + 14
    for name, _, color, dash in valid_series:
        dash_attr = f' stroke-dasharray="{_esc(dash)}"' if dash else ""
        out.append(
            f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 18}" y2="{ly - 4}" '
            f'stroke="{_esc(color)}" stroke-width="2"{dash_attr}/>'
        )
        out.append(
            f'<text x="{lx + 22}" y="{ly}" font-size="10" fill="#222">{_esc(name)}</text>'
        )
        lx += 28 + max(48, len(name) * 6)

    out.append("</svg>")
    return "\n".join(out)


def _svg_scatter_plot(
    title: str,
    points: list[tuple[str, float, float]],
    *,
    x_label: str = "PC1",
    y_label: str = "PC2",
) -> str:
    """Deterministic inline SVG 2D scatter plot (for PCoA PC1 vs PC2)."""
    if not points:
        return ""
    width = 560
    height = 320
    pad_l, pad_r, pad_t, pad_b = 58, 26, 34, 44
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    xs = [p[1] for p in points]
    ys = [p[2] for p in points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    dx = (x_max - x_min) * 0.1 or 0.5
    dy = (y_max - y_min) * 0.1 or 0.5
    x_lo, x_hi = x_min - dx, x_max + dx
    y_lo, y_hi = y_min - dy, y_max + dy

    def sx(x: float) -> float:
        return pad_l + ((x - x_lo) / (x_hi - x_lo)) * plot_w

    def sy(y: float) -> float:
        return pad_t + plot_h - ((y - y_lo) / (y_hi - y_lo)) * plot_h

    out: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'role="img" aria-label="{_esc(title)}">'
        ),
        f'<text x="{pad_l}" y="18" font-size="13" font-weight="bold" fill="#222">{_esc(title)}</text>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="#f8fafc" stroke="#cbd5e0"/>',
    ]

    if x_lo < 0.0 < x_hi:
        x0 = sx(0.0)
        out.append(
            f'<line x1="{x0:.1f}" y1="{pad_t}" x2="{x0:.1f}" y2="{pad_t + plot_h}" '
            'stroke="#cbd5e0" stroke-dasharray="3,3" stroke-width="1"/>'
        )
    if y_lo < 0.0 < y_hi:
        y0 = sy(0.0)
        out.append(
            f'<line x1="{pad_l}" y1="{y0:.1f}" x2="{pad_l + plot_w}" y2="{y0:.1f}" '
            'stroke="#cbd5e0" stroke-dasharray="3,3" stroke-width="1"/>'
        )

    out.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 10}" text-anchor="middle" '
        f'font-size="11" fill="#2d3748">{_esc(x_label)}</text>'
    )
    out.append(
        f'<text x="14" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" font-size="11" fill="#2d3748" '
        f'transform="rotate(-90 14 {pad_t + plot_h / 2:.1f})">{_esc(y_label)}</text>'
    )
    out.append(
        f'<text x="{pad_l}" y="{pad_t + plot_h + 15}" font-size="10" fill="#4a5568">{x_lo:.2f}</text>'
    )
    out.append(
        f'<text x="{pad_l + plot_w}" y="{pad_t + plot_h + 15}" text-anchor="end" font-size="10" fill="#4a5568">'
        f"{x_hi:.2f}</text>"
    )
    out.append(
        f'<text x="{pad_l - 6}" y="{pad_t + 8}" text-anchor="end" font-size="10" fill="#4a5568">{y_hi:.2f}</text>'
    )
    out.append(
        f'<text x="{pad_l - 6}" y="{pad_t + plot_h}" text-anchor="end" font-size="10" fill="#4a5568">{y_lo:.2f}</text>'
    )

    show_labels = len(points) <= 20
    for sample_id, x, y in sorted(points, key=lambda p: p[0]):
        cx = sx(x)
        cy = sy(y)
        out.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="#2b6cb0" fill-opacity="0.85">'
            f"<title>{_esc(sample_id)} ({x:.4f}, {y:.4f})</title></circle>"
        )
        if show_labels:
            out.append(
                f'<text x="{cx + 6:.1f}" y="{cy + 3:.1f}" font-size="9" fill="#2d3748">'
                f"{_esc(sample_id)}</text>"
            )

    out.append("</svg>")
    return "\n".join(out)


def _svg_forest_plot(
    title: str,
    rows: list[tuple[str, float, float, float]],
) -> str:
    """Deterministic inline SVG forest plot: (label, estimate, ci_lo, ci_hi)."""
    if not rows:
        return ""
    row_h = 22
    gap = 6
    label_w = 180
    plot_w = 340
    val_w = 140
    pad_t = 30
    pad_b = 26
    width = label_w + plot_w + val_w
    height = pad_t + len(rows) * (row_h + gap) + pad_b

    all_x = [0.0]
    for _, est, lo, hi in rows:
        all_x.extend([est, lo, hi])
    x_min, x_max = min(all_x), max(all_x)
    span = (x_max - x_min) or 1.0
    x_lo = x_min - 0.1 * span
    x_hi = x_max + 0.1 * span

    def sx(x: float) -> float:
        return label_w + ((x - x_lo) / (x_hi - x_lo)) * plot_w

    out: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'role="img" aria-label="{_esc(title)}">'
        ),
        f'<text x="0" y="16" font-size="13" font-weight="bold" fill="#222">{_esc(title)}</text>',
        (f'<line x1="{sx(0.0):.1f}" y1="{pad_t - 4}" x2="{sx(0.0):.1f}" y2="{height - pad_b}" '
        'stroke="#718096" stroke-dasharray="4,3" stroke-width="1"/>'),
    ]
    for i, (label, est, lo, hi) in enumerate(rows):
        cy = pad_t + i * (row_h + gap) + row_h / 2.0
        out.append(
            f'<text x="{label_w - 8}" y="{cy + 4:.1f}" text-anchor="end" font-size="11" fill="#333">'
            f"{_esc(label)}</text>"
        )
        out.append(
            f'<line x1="{sx(lo):.1f}" y1="{cy:.1f}" x2="{sx(hi):.1f}" y2="{cy:.1f}" '
            'stroke="#2b6cb0" stroke-width="2"/>'
        )
        out.append(
            f'<circle cx="{sx(est):.1f}" cy="{cy:.1f}" r="3.5" fill="#1a365d"/>'
        )
        out.append(
            f'<text x="{label_w + plot_w + 8}" y="{cy + 4:.1f}" font-size="10" fill="#222">'
            f"{est:.3f} [{lo:.2f}, {hi:.2f}]</text>"
        )
    out.append(
        f'<text x="{label_w}" y="{height - 6}" font-size="10" fill="#4a5568">{x_lo:.2f}</text>'
    )
    out.append(
        f'<text x="{sx(0.0):.1f}" y="{height - 6}" text-anchor="middle" font-size="10" fill="#4a5568">0</text>'
    )
    out.append(
        f'<text x="{label_w + plot_w}" y="{height - 6}" text-anchor="end" font-size="10" fill="#4a5568">'
        f"{x_hi:.2f}</text>"
    )
    out.append("</svg>")
    return "\n".join(out)


def _collect_qzv(ws: Workspace) -> list[dict[str, Any]]:
    found: list[Path] = []
    for base in (ws.root / "runs", ws.home / "merge"):
        if base.exists():
            found.extend(base.rglob("*.qzv"))
    items: list[dict[str, Any]] = []
    for p in sorted(found, key=lambda x: x.as_posix()):
        if p.is_file():
            items.append(
                {
                    "rel": p.relative_to(ws.root).as_posix(),
                    "bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
            )
    return items


def _read_qc_cycles_svg(ws: Workspace, run: str, qdata: dict[str, Any]) -> str:
    cpath, note = _recorded_table(ws, qdata.get("cycles_table"))
    if cpath is None:
        return note
    by_mate_med: dict[str, list[tuple[float, float]]] = {}
    by_mate_q25: dict[str, list[tuple[float, float]]] = {}
    with cpath.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            mate = row.get("mate") or "R1"
            try:
                cyc = float(row["cycle"])
                med = float(row["q50_median"])
                q25 = float(row["q25"])
            except (KeyError, TypeError, ValueError):
                continue
            by_mate_med.setdefault(mate, []).append((cyc, med))
            by_mate_q25.setdefault(mate, []).append((cyc, q25))
    series: list[tuple[str, list[tuple[float, float]], str, str]] = []
    for idx, mate in enumerate(sorted(by_mate_med)):
        color = _PALETTE[idx % len(_PALETTE)]
        series.append((f"{mate} Q50", by_mate_med[mate], color, ""))
        if by_mate_q25.get(mate):
            series.append((f"{mate} Q25", by_mate_q25[mate], color, "4,3"))
    return _svg_line_chart(
        f"Phred+33 quality profile ({run})",
        series,
        x_label="Cycle position",
        y_label="Phred Q",
        y_min=0.0,
        y_max=max([42.0, *(y for pts in by_mate_med.values() for _, y in pts)]),
        ref_lines=[(20.0, "Q20"), (30.0, "Q30")],
    )


def _read_pcoa_svg(ws: Workspace, metric: str, bdata: dict[str, Any]) -> str:
    ppath, note = _recorded_table(ws, bdata.get("pcoa_table"))
    if ppath is None:
        return note
    points: list[tuple[str, float, float]] = []
    with ppath.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            sample = row.get("sample") or ""
            try:
                x = float(row["PC1"])
                y = float(row.get("PC2", 0.0))
            except (KeyError, TypeError, ValueError):
                continue
            points.append((sample, x, y))
    props = bdata.get("pcoa_proportion_explained") or []
    x_lab = f"PC1 ({props[0] * 100:.1f}%)" if len(props) >= 1 else "PC1"
    y_lab = f"PC2 ({props[1] * 100:.1f}%)" if len(props) >= 2 else "PC2"
    return _svg_scatter_plot(f"PCoA ({metric})", points, x_label=x_lab, y_label=y_lab)


def _render_bioinfo_sections(ws: Workspace, known_runs: set[str]) -> tuple[list[str], int]:
    """Render deterministic HTML sections and inline SVGs for recorded bioinformatics artifacts."""
    sections: list[str] = []
    artifact_count = 0

    if not ws.metrics_dir.exists() and not (ws.home / "refdb.json").exists():
        return sections, 0

    by_kind: dict[str, list[Path]] = {}
    if ws.metrics_dir.exists():
        for mpath in sorted(ws.metrics_dir.glob("*.json"), key=lambda x: x.name):
            if not mpath.is_file():
                continue
            info = classify_metric_stem(mpath.stem, known_runs)
            kind = str(info["kind"])
            if kind in ("run_metrics", "between"):
                continue
            by_kind.setdefault(kind, []).append(mpath)

    # 6.1 Primers & QC Profile
    for ppath in by_kind.get("primers", []):
        artifact_count += 1
        pdata = json.loads(ppath.read_text(encoding="utf-8"))
        psha = sha256_file(ppath)
        run_name = pdata.get("run") or ppath.stem
        reval = pdata.get("rule_evaluation") or {}
        cat_rows = "".join(
            f"<tr><td>{_code(c.get('name'))}</td><td>{_esc(c.get('hits'))}</td>"
            f"<td>{_esc(c.get('pct'))}%</td></tr>"
            for c in (pdata.get("catalog_summary") or [])[:15]
        )
        cat_tbl = _shown(pdata.get("catalog_summary") or [], 15) + (
            "<table><thead><tr><th>Catalog primer</th><th>Hits</th><th>Percent</th></tr></thead>"
            f"<tbody>{cat_rows}</tbody></table>"
            if cat_rows
            else "<p>No catalog primers detected above zero.</p>"
        )
        sections.append(
            f"<h3>Primers inspection ({_esc(run_name)})</h3>\n"
            f"{_source_line(ws, ppath, psha)}\n"
            "<table><thead><tr><th>Files checked</th><th>Reads checked</th><th>Declared region</th>"
            "<th>Rule</th><th>Rule result</th></tr></thead><tbody><tr>"
            f"<td>{_esc(pdata.get('files_checked'))}</td>"
            f"<td>{_esc(pdata.get('total_reads_checked'))}</td>"
            f"<td>{_code(pdata.get('declared_region'))}</td>"
            f"<td>{_code(reval.get('rule'))}</td>"
            f"<td>{_code(reval.get('result'))}</td>"
            f"</tr></tbody></table>\n{cat_tbl}"
        )

    for qpath in by_kind.get("qc_profile", []):
        artifact_count += 1
        qdata = json.loads(qpath.read_text(encoding="utf-8"))
        qsha = sha256_file(qpath)
        run_name = qdata.get("run") or qpath.stem
        svg = _read_qc_cycles_svg(ws, run_name, qdata)
        or_rows = "".join(
            f"<tr><td>{_code(mate)}</td><td>{_esc(st.get('reads_checked'))}</td>"
            f"<td>{_esc(st.get('length_median'))}</td>"
            f"<td>{_esc(st.get('first_cycle_median_below_q30'))}</td>"
            f"<td>{_esc(st.get('first_cycle_median_below_q25'))}</td>"
            f"<td>{_esc(st.get('first_cycle_median_below_q20'))}</td></tr>"
            for mate, st in sorted((qdata.get("orientations") or {}).items())
        )
        ov_rows = "".join(
            f"<tr><td>{_code(sc.get('scenario'))}</td>"
            f"<td>{_esc(sc.get('trunc_f'))} / {_esc(sc.get('trunc_r'))}</td>"
            f"<td>{_esc(sc.get('overlap_bp'))}</td>"
            f"<td>{_esc(sc.get('r1_surviving_pct'))}%</td>"
            f"<td>{_esc(sc.get('r2_surviving_pct'))}%</td></tr>"
            for sc in (qdata.get("overlap_scenarios") or [])
        )
        ov_tbl = (
            "<table><thead><tr><th>Scenario</th><th>Trunc F / R</th><th>Overlap (bp)</th>"
            "<th>R1 surviving</th><th>R2 surviving</th></tr></thead>"
            f"<tbody>{ov_rows}</tbody></table>"
            if ov_rows
            else ""
        )
        sections.append(
            f"<h3>FASTQ QC profile ({_esc(run_name)})</h3>\n"
            f"{_source_line(ws, qpath, qsha)}\n"
            f"{svg}\n"
            "<table><thead><tr><th>Mate</th><th>Reads</th><th>Median length</th>"
            "<th>First cycle with median below Q30</th><th>Below Q25</th><th>Below Q20</th></tr></thead>"
            f"<tbody>{or_rows}</tbody></table>\n{ov_tbl}"
        )

    # 6.2 Metadata, Confounders, Region Compat, Reference DBs
    for mpath in by_kind.get("metadata_validation", []):
        artifact_count += 1
        d = json.loads(mpath.read_text(encoding="utf-8"))
        sha = sha256_file(mpath)
        code_rows = "".join(
            f"<tr><td>{_code(k)}</td><td>{_esc(v)}</td></tr>"
            for k, v in sorted((d.get("issue_counts_by_code") or {}).items())
        )
        code_tbl = (
            "<table><thead><tr><th>Issue code</th><th>Count</th></tr></thead>"
            f"<tbody>{code_rows}</tbody></table>"
            if code_rows
            else "<p>Issues count: 0.</p>"
        )
        sections.append(
            "<h3>Biological metadata validation</h3>\n"
            f"{_source_line(ws, mpath, sha)}\n"
            "<table><thead><tr><th>Rows</th><th>Unique sample IDs</th><th>Columns</th>"
            "<th>MIxS package</th><th>Issues</th></tr></thead><tbody><tr>"
            f"<td>{_esc(d.get('rows'))}</td><td>{_esc(d.get('unique_sample_ids'))}</td>"
            f"<td>{_esc(d.get('columns_count'))}</td><td>{_code(d.get('mixs_package'))}</td>"
            f"<td>{_esc(d.get('issues_count'))}</td></tr></tbody></table>\n{code_tbl}"
        )

    for cpath in by_kind.get("confounders", []):
        artifact_count += 1
        d = json.loads(cpath.read_text(encoding="utf-8"))
        sha = sha256_file(cpath)
        cat_list = d.get("categorical") or []
        v_bars = [
            (str(c.get("batch_col")), float(c.get("cramers_v") or 0.0), "")
            for c in cat_list
            if isinstance(c.get("cramers_v"), (int, float))
        ]
        cat_rows = "".join(
            f"<tr><td>{_code(c.get('batch_col'))}</td><td>{_esc(c.get('sample_size'))}</td>"
            f"<td>{_esc(c.get('cramers_v'))}</td><td>{_esc(c.get('cramers_v_bias_corrected'))}</td>"
            f"<td>{_esc(c.get('theils_u_target_given_batch'))}</td><td>{_esc(c.get('normalized_mutual_info'))}</td>"
            f"<td>{_esc(c.get('chi2_p_value'))}</td>"
            f"<td>{_esc(c.get('lopo_evaluable_batches_count'))}</td></tr>"
            for c in cat_list
        )
        num_rows = "".join(
            f"<tr><td>{_code(n.get('column'))}</td><td>{_esc(n.get('sample_size'))}</td>"
            f"<td>{_esc(n.get('kruskal_H'))}</td><td>{_esc(n.get('kruskal_p_value'))}</td>"
            f"<td>{_esc(n.get('epsilon_squared'))}</td></tr>"
            for n in (d.get("numeric") or [])
        )
        num_tbl = (
            "<table><thead><tr><th>Numeric covariate</th><th>N</th><th>Kruskal H</th>"
            "<th>p</th><th>Epsilon squared</th></tr></thead>"
            f"<tbody>{num_rows}</tbody></table>"
            if num_rows
            else ""
        )
        sections.append(
            f"<h3>Confounders and batch collinearity (target: {_code(d.get('target_col'))})</h3>\n"
            f"{_source_line(ws, cpath, sha)}\n"
            f"{_svg_bar_chart('Cramer V by batch variable', v_bars)}\n"
            "<table><thead><tr><th>Batch column</th><th>N</th><th>Cramer V</th>"
            "<th>Bergsma V</th><th>Theil U</th><th>NMI</th><th>Chi2 p</th>"
            "<th>LOPO batches</th></tr></thead>"
            f"<tbody>{cat_rows}</tbody></table>\n{num_tbl}"
        )

    for rpath in by_kind.get("region_compat", []):
        artifact_count += 1
        d = json.loads(rpath.read_text(encoding="utf-8"))
        sha = sha256_file(rpath)
        pair_rows = "".join(
            f"<tr><td>{_code(p.get('run_a'))}</td><td>{_code(p.get('run_b'))}</td>"
            f"<td>{_esc(p.get('overlap_bp'))}</td><td>{_esc(p.get('jaccard_span'))}</td>"
            f"<td>{_code(p.get('compatibility_class'))}</td></tr>"
            for p in (d.get("pairs") or [])
        )
        sections.append(
            "<h3>Multi-region primer compatibility</h3>\n"
            f"{_source_line(ws, rpath, sha)}\n"
            f"<p>Runs checked: {_esc(d.get('runs_checked'))} | "
            f"Markers: {_code(', '.join(d.get('distinct_markers') or []))} | "
            f"Regions: {_code(', '.join(d.get('distinct_regions') or []))}</p>\n"
            "<table><thead><tr><th>Run A</th><th>Run B</th><th>Overlap (bp)</th>"
            "<th>Jaccard</th><th>Class</th></tr></thead>"
            f"<tbody>{pair_rows}</tbody></table>"
        )

    refdb_path = ws.home / "refdb.json"
    if refdb_path.is_file():
        artifact_count += 1
        rd = json.loads(refdb_path.read_text(encoding="utf-8"))
        rsha = sha256_file(refdb_path)
        dbs = rd.get("databases") or {}
        db_rows = "".join(
            f"<tr><td>{_code(name)}</td><td>{_code(info.get('db_type'))}</td>"
            f"<td>{_code(info.get('version'))}</td><td>{_code(info.get('marker'))}</td>"
            f"<td>{_code((info.get('sha256') or '')[:16])}</td></tr>"
            for name, info in sorted(dbs.items())
            if isinstance(info, dict)
        )
        ver_note = ""
        for vpath in by_kind.get("refdb_verification", []):
            artifact_count += 1
            vd = json.loads(vpath.read_text(encoding="utf-8"))
            vsha = sha256_file(vpath)
            ver_note = (
                f"<p>Verification: ok={_esc(vd.get('ok_count'))}, "
                f"failed={_esc(vd.get('failed_count'))}, all_ok={_code(vd.get('all_ok'))} | "
                f"Source: {_code(_rel(ws, vpath))} (sha256 {_code(vsha[:16])})</p>"
            )
        sections.append(
            "<h3>Reference databases</h3>\n"
            f"{_source_line(ws, refdb_path, rsha)}\n"
            f"{ver_note}\n"
            "<table><thead><tr><th>Name</th><th>Type</th><th>Version</th>"
            "<th>Marker</th><th>sha256 (16)</th></tr></thead>"
            f"<tbody>{db_rows}</tbody></table>"
        )

    # 6.3 Taxonomy & Compositional CLR
    for tpath in by_kind.get("taxonomy_check", []):
        artifact_count += 1
        d = json.loads(tpath.read_text(encoding="utf-8"))
        sha = sha256_file(tpath)
        rs = d.get("rank_summary") or {}
        rank_order = list(TAXONOMY_RANKS)
        ranks_present = [r for r in rank_order if r in rs] + [
            r for r in sorted(rs) if r not in rank_order
        ]
        bars = [
            (r, float(rs[r].get("assigned_pct") or 0.0), "%")
            for r in ranks_present
            if isinstance(rs.get(r), dict)
        ]
        rank_rows = "".join(
            f"<tr><td>{_code(r)}</td><td>{_esc(rs[r].get('assigned'))}</td>"
            f"<td>{_esc(rs[r].get('assigned_pct'))}%</td>"
            f"<td>{_esc(rs[r].get('unique_taxa'))}</td>"
            f"<td>{_code(rs[r].get('rule_result'))}</td></tr>"
            for r in ranks_present
            if isinstance(rs.get(r), dict)
        )
        run_lbl = f" ({d.get('run')})" if d.get("run") else ""
        sections.append(
            f"<h3>Taxonomic hierarchy audit{_esc(run_lbl)}</h3>\n"
            f"{_source_line(ws, tpath, sha)}\n"
            f"<p>Features: {_esc(d.get('features_total'))} | "
            f"Target scheme: {_code(d.get('target_scheme'))} | "
            f"Hierarchy gaps: {_esc(d.get('hierarchy_gaps_count'))} | "
            f"Ambiguous parent nodes: {_esc(d.get('ambiguous_parent_nodes_count'))} | "
            f"Harmonization updates: {_esc(d.get('harmonization_changes_total'))}</p>\n"
            f"{_svg_bar_chart('Assigned features by taxonomic rank (%)', bars)}\n"
            "<table><thead><tr><th>Rank</th><th>Assigned</th><th>Assigned %</th>"
            "<th>Unique taxa</th><th>Rule result</th></tr></thead>"
            f"<tbody>{rank_rows}</tbody></table>"
        )

    for clpath in by_kind.get("clr", []):
        artifact_count += 1
        d = json.loads(clpath.read_text(encoding="utf-8"))
        sha = sha256_file(clpath)
        sections.append(
            f"<h3>Compositional CLR transform ({_esc(d.get('prefix') or clpath.stem)})</h3>\n"
            f"{_source_line(ws, clpath, sha)}\n"
            "<table><thead><tr><th>Zero method</th><th>Min prevalence</th>"
            "<th>Taxa before</th><th>Taxa kept</th><th>Samples</th></tr></thead><tbody><tr>"
            f"<td>{_code(d.get('zero_method'))}</td>"
            f"<td>{_esc(d.get('min_prevalence'))}</td>"
            f"<td>{_esc(d.get('taxa_before'))}</td>"
            f"<td>{_esc(d.get('taxa_after'))}</td>"
            f"<td>{_esc(d.get('samples_count'))}</td>"
            "</tr></tbody></table>"
        )

    # 6.4 Alpha, Beta & PERMDISP
    for apath in by_kind.get("alpha", []):
        artifact_count += 1
        d = json.loads(apath.read_text(encoding="utf-8"))
        sha = sha256_file(apath)
        ms = d.get("metrics_summary") or {}
        bars = [
            (m, float(st.get("median") or 0.0), "")
            for m, st in sorted(ms.items())
            if isinstance(st, dict) and isinstance(st.get("median"), (int, float))
        ]
        arows = "".join(
            f"<tr><td>{_code(m)}</td><td>{_esc(st.get('min'))}</td>"
            f"<td>{_esc(st.get('median'))}</td><td>{_esc(st.get('mean'))}</td>"
            f"<td>{_esc(st.get('max'))}</td><td>{_esc(st.get('iteration_cv_pct_median'))}%</td></tr>"
            for m, st in sorted(ms.items())
            if isinstance(st, dict)
        )
        sections.append(
            "<h3>Alpha diversity</h3>\n"
            f"{_source_line(ws, apath, sha)}\n"
            f"<p>Depth: {_esc(d.get('depth'))} | Iterations: {_esc(d.get('iterations'))} | "
            f"Seed: {_esc(d.get('seed'))} | Samples kept: {_esc(d.get('samples_kept'))} / "
            f"{_esc(d.get('samples_total'))}</p>\n"
            f"{_svg_bar_chart('Alpha diversity medians', bars)}\n"
            "<table><thead><tr><th>Metric</th><th>Min</th><th>Median</th><th>Mean</th>"
            "<th>Max</th><th>Median iter CV</th></tr></thead>"
            f"<tbody>{arows}</tbody></table>"
        )

    for lmmpath in by_kind.get("alpha_lmm", []):
        artifact_count += 1
        d = json.loads(lmmpath.read_text(encoding="utf-8"))
        sha = sha256_file(lmmpath)
        lmm_rows = "".join(
            f"<tr><td>{_code(r.get('metric'))}</td><td>{_code(r.get('predictor'))}</td>"
            f"<td>{_code(r.get('predictor_type'))}</td><td>{_esc(r.get('n_samples'))}</td>"
            f"<td>{_esc(r.get('n_groups'))}</td><td>{_esc(r.get('lrt_stat'))}</td>"
            f"<td>{_esc(r.get('df'))}</td><td>{_esc(r.get('p_value'))}</td>"
            f"<td>{_esc(r.get('q_value_bh'))}</td><td>{_esc(r.get('icc'))}</td>"
            f"<td>{_esc(r.get('reason') or '')}</td></tr>"
            for r in (d.get("results") or [])
        )
        sections.append(
            "<h3>Mixed-effects alpha diversity LRT</h3>\n"
            f"{_source_line(ws, lmmpath, sha)}\n"
            f"<p>Random group: {_code(d.get('group_col'))} | Estimation: {_code(d.get('estimation'))} | "
            f"Common samples: {_esc(d.get('samples_common'))} | "
            f"Testable models: {_esc(d.get('models_testable'))} / {_esc(d.get('models_total'))}</p>\n"
            "<table><thead><tr><th>Metric</th><th>Predictor</th><th>Type</th><th>N</th>"
            "<th>Groups</th><th>LRT</th><th>df</th><th>p</th><th>BH q</th><th>ICC</th>"
            "<th>Note</th></tr></thead>"
            f"<tbody>{lmm_rows}</tbody></table>"
        )

    for rcpath in by_kind.get("rarefaction_curve", []):
        artifact_count += 1
        d = json.loads(rcpath.read_text(encoding="utf-8"))
        sha = sha256_file(rcpath)
        ds_list = d.get("depth_summary") or []
        obs_pts = [
            (float(r["depth"]), float(r["observed_median"]))
            for r in ds_list
            if r.get("observed_median") is not None
        ]
        max_obs = max((y for _, y in obs_pts), default=1.0) or 1.0
        obs_svg = _svg_line_chart(
            "Rarefaction curve (median observed features)",
            [("Median observed", obs_pts, _PALETTE[0], "")],
            x_label="Sequencing depth (reads)",
            y_label="Observed features",
            y_min=0.0,
            y_max=max_obs * 1.1,
        )
        rc_rows = "".join(
            f"<tr><td>{_esc(r.get('depth'))}</td><td>{_esc(r.get('samples_retained'))} "
            f"({_esc(r.get('samples_retained_pct'))}%)</td>"
            f"<td>{_esc(r.get('observed_median'))}</td><td>{_esc(r.get('shannon_median'))}</td>"
            f"<td>{_esc(r.get('goods_coverage_median'))}</td>"
            f"<td>{_esc(r.get('slope_observed_per_1k_reads'))}</td></tr>"
            for r in ds_list
        )
        sections.append(
            "<h3>Rarefaction curves</h3>\n"
            f"{_source_line(ws, rcpath, sha)}\n"
            f"<p>Samples: {_esc(d.get('samples_total'))} | Iterations: {_esc(d.get('iterations'))} | "
            f"Seed: {_esc(d.get('seed'))} | Library sizes: {_esc(d.get('library_size_min'))} to "
            f"{_esc(d.get('library_size_max'))}</p>\n"
            f"{obs_svg}\n"
            "<table><thead><tr><th>Depth</th><th>Samples retained</th><th>Observed median</th>"
            "<th>Shannon median</th><th>Good coverage median</th><th>Slope / 1k reads</th></tr></thead>"
            f"<tbody>{rc_rows}</tbody></table>"
        )

    for bpath in by_kind.get("beta", []):
        artifact_count += 1
        d = json.loads(bpath.read_text(encoding="utf-8"))
        sha = sha256_file(bpath)
        metric = str(d.get("metric") or bpath.stem)
        ds = d.get("distance_summary") or {}
        props = d.get("pcoa_proportion_explained") or []
        var_bars = [
            (f"PC{i + 1}", round(float(v) * 100.0, 2), "%")
            for i, v in enumerate(props[:6])
            if isinstance(v, (int, float))
        ]
        pcoa_svg = _read_pcoa_svg(ws, metric, d)
        sections.append(
            f"<h3>Beta diversity and PCoA ({_esc(metric)})</h3>\n"
            f"{_source_line(ws, bpath, sha)}\n"
            f"<p>Depth: {_esc(d.get('depth'))} | Iterations: {_esc(d.get('iterations'))} | "
            f"{'Proportions of each sample | ' if d.get('relative_abundance') else ''}"
            f"Seed: {_esc(d.get('seed'))} | Samples kept: {_esc(d.get('samples_kept'))} | "
            f"Negative eigenvalues: {_esc(d.get('pcoa_negative_eigenvalues_count'))}</p>\n"
            f"{pcoa_svg}\n"
            f"{_svg_bar_chart(f'PCoA variance explained ({metric})', var_bars)}\n"
            "<table><thead><tr><th>Pairs</th><th>Min</th><th>Median</th><th>Mean</th><th>Max</th></tr></thead>"
            f"<tbody><tr><td>{_esc(ds.get('pairs'))}</td><td>{_esc(ds.get('min'))}</td>"
            f"<td>{_esc(ds.get('median'))}</td><td>{_esc(ds.get('mean'))}</td>"
            f"<td>{_esc(ds.get('max'))}</td></tr></tbody></table>"
        )

    for pdpath in by_kind.get("permdisp", []):
        artifact_count += 1
        d = json.loads(pdpath.read_text(encoding="utf-8"))
        sha = sha256_file(pdpath)
        grps = d.get("groups") or {}
        bars = [
            (g, float(st.get("mean_distance") or 0.0), "")
            for g, st in sorted(grps.items())
            if isinstance(st, dict) and isinstance(st.get("mean_distance"), (int, float))
        ]
        g_rows = "".join(
            f"<tr><td>{_code(g)}</td><td>{_esc(st.get('n'))}</td>"
            f"<td>{_esc(st.get('mean_distance'))}</td><td>{_esc(st.get('median_distance'))}</td>"
            f"<td>{_esc(st.get('sd_distance'))}</td></tr>"
            for g, st in sorted(grps.items())
            if isinstance(st, dict)
        )
        pw_rows = "".join(
            f"<tr><td>{_code(pw.get('group_a'))}</td><td>{_code(pw.get('group_b'))}</td>"
            f"<td>{_esc(pw.get('diff_mean_distance'))}</td>"
            f"<td>{_esc(pw.get('p_value'))}</td><td>{_esc(pw.get('p_adj_bh'))}</td></tr>"
            for pw in (d.get("pairwise") or [])
        )
        pw_tbl = (
            "<table><thead><tr><th>Group A</th><th>Group B</th><th>Diff mean dist</th>"
            "<th>p</th><th>BH q</th></tr></thead>"
            f"<tbody>{pw_rows}</tbody></table>"
            if pw_rows
            else ""
        )
        sections.append(
            "<h3>PERMDISP multivariate dispersion</h3>\n"
            f"{_source_line(ws, pdpath, sha)}\n"
            f"<p>Group: {_code(d.get('group_col'))} | Strata: {_code(d.get('strata_col'))} | "
            f"Center: {_code(d.get('center'))} | F: {_esc(d.get('F_statistic'))} | "
            f"p: {_esc(d.get('p_value'))} | Permutations: {_esc(d.get('permutations'))} | "
            f"Seed: {_esc(d.get('seed'))}</p>\n"
            f"{_svg_bar_chart('PERMDISP mean distance to center by group', bars)}\n"
            "<table><thead><tr><th>Group</th><th>N</th><th>Mean dist</th>"
            "<th>Median dist</th><th>SD</th></tr></thead>"
            f"<tbody>{g_rows}</tbody></table>\n{pw_tbl}"
        )

    # 6.5 Differential Abundance, Consensus, IndVal, Co-occurrence
    for dapath in by_kind.get("diff_abund", []):
        artifact_count += 1
        d = json.loads(dapath.read_text(encoding="utf-8"))
        sha = sha256_file(dapath)
        mg = d.get("multigroup") or {}
        mg_rows = ""
        for mg_key, mg_val in sorted(mg.items()):
            if not isinstance(mg_val, dict):
                continue
            below_v = (
                mg_val.get("features_below_alpha")
                if "features_below_alpha" in mg_val
                else mg_val.get("contrasts_below_alpha", mg_val.get("features_below_alpha_pattern"))
            )
            tested_v = (
                mg_val.get("features_tested")
                if "features_tested" in mg_val
                else mg_val.get("contrasts_total")
            )
            mg_rows += (
                f"<tr><td>{_code(mg_key)}</td><td>{_code(mg_val.get('test'))}</td>"
                f"<td>{_esc(tested_v)}</td><td>{_esc(below_v)}</td></tr>"
            )
        mg_tbl = (
            "<table><thead><tr><th>Multi-group block</th><th>Test</th><th>Tested</th><th>Below alpha</th></tr></thead>"
            f"<tbody>{mg_rows}</tbody></table>"
            if mg_rows
            else ""
        )
        res_tsv, volcano_svg = _recorded_table(ws, d.get("results_table"))
        if res_tsv is not None:
            volcano_svg = _svg_volcano_plot(
                f"Volcano plot ({d.get('prefix') or dapath.stem})", res_tsv, float(d.get("alpha") or 0.05)
            )
        sections.append(
            f"<h3>Differential abundance ({_esc(d.get('prefix') or dapath.stem)})</h3>\n"
            f"{_source_line(ws, dapath, sha)}\n"
            f"{volcano_svg}\n"
            "<table><thead><tr><th>Method</th><th>Group</th><th>Comparison</th>"
            "<th>Alpha</th><th>Taxa tested</th><th>Below alpha</th>"
            "<th>Up / Down</th></tr></thead><tbody><tr>"
            f"<td>{_code(d.get('method'))}</td><td>{_code(d.get('group_col'))}</td>"
            f"<td>{_code(d.get('target_level'))} vs {_code(d.get('reference'))}</td>"
            f"<td>{_esc(d.get('alpha'))}</td><td>{_esc(d.get('taxa_tested'))}</td>"
            f"<td>{_esc(d.get('features_below_alpha'))}</td>"
            f"<td>{_esc(d.get('features_up_below_alpha'))} / {_esc(d.get('features_down_below_alpha'))}</td>"
            f"</tr></tbody></table>\n{mg_tbl}"
        )

    for dcpath in by_kind.get("da_consensus", []):
        artifact_count += 1
        d = json.loads(dcpath.read_text(encoding="utf-8"))
        sha = sha256_file(dcpath)
        by_n = d.get("features_by_agreement_count") or {}
        bars = [(f"methods={k}", float(v), "") for k, v in sorted(by_n.items())]
        sections.append(
            "<h3>Differential abundance consensus</h3>\n"
            f"{_source_line(ws, dcpath, sha)}\n"
            f"<p>Methods: {_code(', '.join(d.get('methods') or []))} | "
            f"Alpha: {_esc(d.get('alpha'))} | "
            f"All-methods agree: {_esc(d.get('all_methods_agree_count'))} | "
            f"Features union: {_esc(d.get('features_union'))}</p>\n"
            f"{_svg_bar_chart('Features by method agreement count', bars)}"
        )

    for ivpath in by_kind.get("indval", []):
        artifact_count += 1
        d = json.loads(ivpath.read_text(encoding="utf-8"))
        sha = sha256_file(ivpath)
        by_g = d.get("features_below_alpha_by_group") or {}
        bars = [(str(g), float(v), "") for g, v in sorted(by_g.items())]
        sections.append(
            "<h3>Indicator species analysis (IndVal.g)</h3>\n"
            f"{_source_line(ws, ivpath, sha)}\n"
            f"<p>Taxa tested: {_esc(d.get('taxa_tested'))} | "
            f"Below alpha: {_esc(d.get('features_below_alpha'))} | "
            f"Seed: {_esc(d.get('seed'))}</p>\n"
            f"{_svg_bar_chart('IndVal features below alpha by group', bars)}"
        )

    for copath in by_kind.get("cooccurrence", []):
        artifact_count += 1
        d = json.loads(copath.read_text(encoding="utf-8"))
        sha = sha256_file(copath)
        topo = d.get("topology") or {}
        sections.append(
            "<h3>CLR co-occurrence network</h3>\n"
            f"{_source_line(ws, copath, sha)}\n"
            "<table><thead><tr><th>Method</th><th>Nodes</th><th>Edges</th>"
            "<th>Density</th><th>Components</th><th>Bootstrap reps</th><th>Seed</th>"
            "</tr></thead><tbody><tr>"
            f"<td>{_code(d.get('method'))}</td>"
            f"<td>{_esc(topo.get('nodes_count', topo.get('nodes')))}</td>"
            f"<td>{_esc(topo.get('edges_count', topo.get('edges')))}</td>"
            f"<td>{_esc(topo.get('density'))}</td>"
            f"<td>{_esc(topo.get('connected_components'))}</td>"
            f"<td>{_esc(d.get('bootstrap_reps'))}</td>"
            f"<td>{_esc(d.get('seed'))}</td>"
            "</tr></tbody></table>"
        )

    for ccpath in by_kind.get("cooccurrence_compare", []):
        artifact_count += 1
        d = json.loads(ccpath.read_text(encoding="utf-8"))
        sha = sha256_file(ccpath)
        ov = d.get("overlap") or {}
        gc = d.get("global_comparison") or {}
        gc_rows = "".join(
            f"<tr><td>{_code(k)}</td><td>{_esc(v.get('group_a'))}</td>"
            f"<td>{_esc(v.get('group_b'))}</td><td>{_esc(v.get('diff_a_minus_b'))}</td>"
            f"<td>{_esc(v.get('p_value'))}</td></tr>"
            for k, v in sorted(gc.items())
            if isinstance(v, dict)
        )
        sections.append(
            f"<h3>Co-occurrence network comparison ({_esc(d.get('group_a'))} vs {_esc(d.get('group_b'))})</h3>\n"
            f"{_source_line(ws, ccpath, sha)}\n"
            f"<p>Shared taxa: {_esc(d.get('shared_taxa_count'))} | "
            f"Edge Jaccard: {_esc(ov.get('edge_jaccard'))} | "
            f"Hub Jaccard: {_esc(ov.get('hub_jaccard'))} | "
            f"Sign-flipped shared edges: {_esc(ov.get('sign_flipped_shared_edges'))} | "
            f"Permutations: {_esc(d.get('permutations'))} | Seed: {_esc(d.get('seed'))}</p>\n"
            f"<table><thead><tr><th>Metric</th><th>{_esc(d.get('group_a'))}</th>"
            f"<th>{_esc(d.get('group_b'))}</th><th>Diff (A - B)</th><th>Perm p</th></tr></thead>"
            f"<tbody>{gc_rows}</tbody></table>"
        )

    # 6.6 Functional, MAGs, ASV Search, ML Audit
    for fpath in by_kind.get("functional", []):
        artifact_count += 1
        d = json.loads(fpath.read_text(encoding="utf-8"))
        sha = sha256_file(fpath)
        nsti = d.get("weighted_nsti") or {}
        nsti_txt = (
            f" | Weighted NSTI median: {_esc(nsti.get('median'))}"
            if isinstance(nsti, dict) and nsti.get("median") is not None
            else ""
        )
        sections.append(
            f"<h3>Functional annotation ({_esc(fpath.stem)})</h3>\n"
            f"{_source_line(ws, fpath, sha)}\n"
            f"<p>Mode: {_code(d.get('mode'))} | Features total: {_esc(d.get('features_total'))} | "
            f"Samples: {_esc(d.get('samples_count'))} | "
            f"Panel detected: {_esc(d.get('panel_features_detected'))} / "
            f"{_esc(d.get('panel_features_queried'))}{nsti_txt}</p>"
        )

    for magpath in by_kind.get("mags", []):
        artifact_count += 1
        d = json.loads(magpath.read_text(encoding="utf-8"))
        sha = sha256_file(magpath)
        tiers = d.get("counts_by_tier") or {}
        tier_order = ["high", "high_completeness_only", "medium", "low", "contaminated"]
        bars = [(t, float(tiers.get(t, 0)), "") for t in tier_order]
        sections.append(
            "<h3>MAG quality audit (Bowers et al. 2017 MIMAG)</h3>\n"
            f"{_source_line(ws, magpath, sha)}\n"
            f"<p>MAGs total: {_esc(d.get('mags_total'))} | "
            f"Median completeness: {_esc(d.get('completeness_median'))}% | "
            f"Median contamination: {_esc(d.get('contamination_median'))}% | "
            f"Median N50: {_esc(d.get('n50_median'))} | "
            f"RNA evaluated: {_code(d.get('rna_criteria_evaluated'))}</p>\n"
            f"{_svg_bar_chart('MAG counts by MIMAG tier', bars)}"
        )

    for asvpath in by_kind.get("asv_search", []):
        artifact_count += 1
        d = json.loads(asvpath.read_text(encoding="utf-8"))
        sha = sha256_file(asvpath)
        sections.append(
            "<h3>Cross-run ASV sequence search</h3>\n"
            f"{_source_line(ws, asvpath, sha)}\n"
            "<table><thead><tr><th>Runs indexed</th><th>Unique sequences</th>"
            "<th>Shared across runs</th><th>Queries</th></tr></thead><tbody><tr>"
            f"<td>{_esc(d.get('runs_indexed'))}</td>"
            f"<td>{_esc(d.get('unique_sequences_total'))}</td>"
            f"<td>{_esc(d.get('shared_across_runs_count'))}</td>"
            f"<td>{_esc(len(d.get('queries') or []))}</td>"
            "</tr></tbody></table>"
        )

    for mlpath in by_kind.get("ml_audit", []):
        artifact_count += 1
        d = json.loads(mlpath.read_text(encoding="utf-8"))
        sha = sha256_file(mlpath)
        shap_st = d.get("shap_stability") or {}
        sections.append(
            "<h3>Biological ML audit (LOPO leakage, provenance, SHAP stability)</h3>\n"
            f"{_source_line(ws, mlpath, sha)}\n"
            "<table><thead><tr><th>Folds</th><th>Sample leakage folds</th>"
            "<th>Study leakage folds</th><th>Single-class test folds</th>"
            "<th>Zero leakage</th><th>SHAP available</th></tr></thead><tbody><tr>"
            f"<td>{_esc(d.get('n_folds'))}</td>"
            f"<td>{_esc(d.get('sample_leakage_folds'))}</td>"
            f"<td>{_esc(d.get('study_leakage_folds'))}</td>"
            f"<td>{_esc(d.get('single_class_test_folds'))}</td>"
            f"<td>{_code(d.get('zero_leakage'))}</td>"
            f"<td>{_code(shap_st.get('available'))}</td>"
            "</tr></tbody></table>"
        )

    for mepath in by_kind.get("meta_effect", []):
        artifact_count += 1
        d = json.loads(mepath.read_text(encoding="utf-8"))
        sha = sha256_file(mepath)
        top_res = (d.get("results") or [])[:15]
        forest_rows = [
            (str(r["feature"]), float(r["theta_re"]), float(r["ci95_lo"]), float(r["ci95_hi"]))
            for r in top_res
            if all(isinstance(r.get(k), (int, float)) for k in ("theta_re", "ci95_lo", "ci95_hi"))
        ]
        me_rows = "".join(
            f"<tr><td>{_code(r.get('feature'))}</td><td>{_esc(r.get('k_studies'))}</td>"
            f"<td>{_esc(r.get('theta_re'))}</td>"
            f"<td>[{_esc(r.get('ci95_lo'))}, {_esc(r.get('ci95_hi'))}]</td>"
            f"<td>{_esc(r.get('p_re'))}</td><td>{_esc(r.get('q_re_bh'))}</td>"
            f"<td>{_esc(r.get('I2_pct'))}%</td><td>{_esc(r.get('tau2'))}</td>"
            f"<td>{_code(r.get('loso_sign_flip'))}</td></tr>"
            for r in top_res
        )
        sections.append(
            "<h3>Multi-study meta-analysis (DerSimonian-Laird)</h3>\n"
            f"{_source_line(ws, mepath, sha)}\n"
            f"<p>Mode: {_code(d.get('mode'))} | Features tested: {_esc(d.get('features_tested'))} | "
            f"BH q &lt; 0.05: {_esc(d.get('features_q_below_0_05'))} | "
            f"Median I2: {_esc(d.get('I2_median_pct'))}%</p>\n"
            f"{_svg_forest_plot('Random-effects pooled estimates (95% CI)', forest_rows)}\n"
            "<table><thead><tr><th>Feature</th><th>k</th><th>RE effect</th><th>95% CI</th>"
            "<th>p</th><th>BH q</th><th>I2</th><th>tau2</th><th>LOSO flip</th></tr></thead>"
            f"<tbody>{me_rows}</tbody></table>{_shown(d.get('results') or [], 15)}"
        )

    for pwpath in by_kind.get("power", []):
        artifact_count += 1
        d = json.loads(pwpath.read_text(encoding="utf-8"))
        sha = sha256_file(pwpath)
        curve = d.get("curve") or []
        pts = [
            (float(r["n_per_group"]), float(r["empirical_power"]))
            for r in curve
            if isinstance(r.get("n_per_group"), (int, float)) and isinstance(r.get("empirical_power"), (int, float))
        ]
        pw_svg = _svg_line_chart(
            f"Bootstrap detection rate curve ({d.get('mode')})",
            [("Empirical power", pts, _PALETTE[1], "")],
            x_label="Samples per group (n)",
            y_label="Detection rate",
            y_min=0.0,
            y_max=1.05,
        )
        pw_rows = "".join(
            f"<tr><td>{_esc(r.get('n_per_group'))}</td><td>{_esc(r.get('n_total'))}</td>"
            f"<td>{_esc(r.get('empirical_power'))}</td>"
            f"<td>[{_esc(r.get('power_ci95_lo'))}, {_esc(r.get('power_ci95_hi'))}]</td>"
            f"<td>{_code(r.get('effect_metric'))}={_esc(r.get('effect_median'))}</td></tr>"
            for r in curve
        )
        sections.append(
            f"<h3>Bootstrap power curve ({_esc(d.get('mode'))})</h3>\n"
            f"{_source_line(ws, pwpath, sha)}\n"
            f"<p>Group: {_code(d.get('group_col'))} | Alpha: {_esc(d.get('alpha_level'))} | "
            f"Replicates: {_esc(d.get('replicates'))} | Seed: {_esc(d.get('seed'))}</p>\n"
            f"{pw_svg}\n"
            "<table><thead><tr><th>n / group</th><th>n total</th><th>Power</th>"
            "<th>95% Wilson CI</th><th>Effect median</th></tr></thead>"
            f"<tbody>{pw_rows}</tbody></table>"
        )

    for phpath in by_kind.get("phylo", []):
        artifact_count += 1
        d = json.loads(phpath.read_text(encoding="utf-8"))
        sha = sha256_file(phpath)
        fpd = d.get("faith_pd_summary") or {}
        wu = d.get("weighted_unifrac") or {}
        uu = d.get("unweighted_unifrac") or {}
        wu_svg = _read_pcoa_svg(ws, "weighted_unifrac", wu)
        sections.append(
            "<h3>Phylogenetic diversity (Faith PD and UniFrac)</h3>\n"
            f"{_source_line(ws, phpath, sha)}\n"
            f"<p>Depth: {_esc(d.get('depth'))} | Iterations: {_esc(d.get('iterations'))} | "
            f"Seed: {_esc(d.get('seed'))} | Common features: {_esc(d.get('common_features'))} / "
            f"{_esc(d.get('table_features_total'))} | Median read mass retained: "
            f"{_esc(d.get('read_mass_retained_pct_median'))}%</p>\n"
            f"{wu_svg}\n"
            "<table><thead><tr><th>Metric</th><th>Min</th><th>Median</th><th>Mean</th><th>Max</th></tr></thead>"
            f"<tbody><tr><td><code>faith_pd</code></td><td>{_esc(fpd.get('min'))}</td>"
            f"<td>{_esc(fpd.get('median'))}</td><td>{_esc(fpd.get('mean'))}</td><td>{_esc(fpd.get('max'))}</td></tr>"
            f"<tr><td><code>unweighted_unifrac</code></td>"
            f"<td>{_esc((uu.get('distance_summary') or {}).get('min'))}</td>"
            f"<td>{_esc((uu.get('distance_summary') or {}).get('median'))}</td>"
            f"<td>{_esc((uu.get('distance_summary') or {}).get('mean'))}</td>"
            f"<td>{_esc((uu.get('distance_summary') or {}).get('max'))}</td></tr>"
            f"<tr><td><code>weighted_unifrac</code></td>"
            f"<td>{_esc((wu.get('distance_summary') or {}).get('min'))}</td>"
            f"<td>{_esc((wu.get('distance_summary') or {}).get('median'))}</td>"
            f"<td>{_esc((wu.get('distance_summary') or {}).get('mean'))}</td>"
            f"<td>{_esc((wu.get('distance_summary') or {}).get('max'))}</td></tr>"
            "</tbody></table>"
        )

    for sqpath in by_kind.get("seq_qc", []):
        artifact_count += 1
        d = json.loads(sqpath.read_text(encoding="utf-8"))
        sha = sha256_file(sqpath)
        ls = d.get("length_summary") or {}
        gc = d.get("gc_pct_summary") or {}
        amb = d.get("ambiguous_bases") or {}
        hp = d.get("homopolymers") or {}
        len_bars = [
            (f"{x['length']} bp", float(x["count"]), "")
            for x in sorted(ls.get("top_lengths") or [], key=lambda r: r["length"])
        ]
        run_lbl = f" ({d.get('run')})" if d.get("run") else ""
        sections.append(
            f"<h3>ASV sequence QC audit{_esc(run_lbl)}</h3>\n"
            f"{_source_line(ws, sqpath, sha)}\n"
            f"<p>Sequences: {_esc(d.get('sequences_total'))} | Length median: {_esc(ls.get('median'))} bp "
            f"[{_esc(ls.get('min'))}..{_esc(ls.get('max'))}] | GC median: {_esc(gc.get('median'))}% | "
            f"With N: {_esc(amb.get('sequences_with_n'))} | "
            f"Homopolymers &gt;= {_esc(hp.get('threshold'))}: {_esc(hp.get('sequences_at_or_above_threshold'))} | "
            f"RC duplicates: {_esc(d.get('reverse_complement_duplicate_sequences'))}</p>\n"
            f"{_svg_bar_chart('Top ASV sequence lengths', len_bars)}"
        )

    for mxpath in by_kind.get("mixs_export", []):
        artifact_count += 1
        d = json.loads(mxpath.read_text(encoding="utf-8"))
        sha = sha256_file(mxpath)
        chk_rows = "".join(
            f"<tr><td>{_code(r.get('field'))}</td><td>{_code(r.get('required_by_package'))}</td>"
            f"<td>{_esc(r.get('filled_count'))}</td><td>{_esc(r.get('missing_count'))}</td>"
            f"<td>{_esc(r.get('invalid_format_count'))}</td><td>{_esc(r.get('completeness_pct'))}%</td></tr>"
            for r in (d.get("checklist") or [])
        )
        sections.append(
            f"<h3>MIxS submission draft checklist ({_esc(d.get('package'))})</h3>\n"
            f"{_source_line(ws, mxpath, sha)}\n"
            f"<p>Submitted: {_code(d.get('submitted'))} | Samples: {_esc(d.get('samples_count'))} | "
            f"Missing required cells: {_esc(d.get('required_missing_cells_total'))}</p>\n"
            "<table><thead><tr><th>Field</th><th>Required</th><th>Filled</th><th>Missing</th>"
            "<th>Invalid format</th><th>Completeness</th></tr></thead>"
            f"<tbody>{chk_rows}</tbody></table>"
        )

    for mrpath in by_kind.get("metadata_reconcile", []):
        artifact_count += 1
        d = json.loads(mrpath.read_text(encoding="utf-8"))
        sha = sha256_file(mrpath)
        disc_rows = "".join(
            f"<tr><td>{_code(r.get('accession'))}</td><td>{_code(r.get('field'))}</td>"
            f"<td>{_esc(r.get('metadata_value'))}</td><td>{_esc(r.get('ena_value'))}</td>"
            f"<td>{_code(r.get('category'))}</td></tr>"
            for r in (d.get("discrepancies") or [])[:50]
        )
        disc_tbl = (
            "<table><thead><tr><th>Accession</th><th>Field</th><th>Metadata</th><th>ENA</th>"
            "<th>Category</th></tr></thead>"
            f"<tbody>{disc_rows}</tbody></table>{_shown(d.get('discrepancies') or [], 50, d.get('discrepancies_count'))}"
            if disc_rows
            else "<p>Discrepancies count: 0.</p>"
        )
        sections.append(
            "<h3>Metadata vs ENA inventory reconciliation</h3>\n"
            f"{_source_line(ws, mrpath, sha)}\n"
            f"<p>Matched accessions: {_esc(d.get('matched_accessions_count'))} | "
            f"Only in metadata: {_esc(d.get('only_in_metadata_count'))} | "
            f"Only in ENA: {_esc(d.get('only_in_ena_count'))} | "
            f"Discrepancies: {_esc(d.get('discrepancies_count'))}</p>\n{disc_tbl}"
        )

    for bepath in by_kind.get("bio_export", []):
        artifact_count += 1
        d = json.loads(bepath.read_text(encoding="utf-8"))
        sha = sha256_file(bepath)
        al = d.get("alignment") or {}
        art_rows = "".join(
            f"<tr><td>{_code(k)}</td><td>{_code(v.get('path'))}</td><td>{_code((v.get('sha256') or '')[:16])}</td></tr>"
            for k, v in sorted((d.get("artifacts") or {}).items())
        )
        sections.append(
            f"<h3>Interoperability export ({_esc(d.get('prefix'))})</h3>\n"
            f"{_source_line(ws, bepath, sha)}\n"
            f"<p>Formats: {_esc(', '.join(d.get('formats') or []))} | "
            f"Samples exported: {_esc(al.get('samples_exported'))} | "
            f"Features exported: {_esc(al.get('features_exported'))} | "
            f"QZA UUID: {_code(d.get('source_qza_uuid') or 'none')} | "
            f"Ledger verified: {_code(d.get('ledger_verified'))}</p>\n"
            "<table><thead><tr><th>Artifact</th><th>Path</th><th>SHA-256</th></tr></thead>"
            f"<tbody>{art_rows}</tbody></table>"
        )

    for bpath in by_kind.get("bundle", []):
        artifact_count += 1
        d = json.loads(bpath.read_text(encoding="utf-8"))
        sha = sha256_file(bpath)
        b_info = d.get("bundle") or {}
        sections.append(
            f"<h3>Reproducible RO-Crate bundle ({_esc(d.get('format'))})</h3>\n"
            f"{_source_line(ws, bpath, sha)}\n"
            f"<p>Archive: {_code(b_info.get('path'))} (sha256={_code((b_info.get('sha256') or '')[:16])}, "
            f"bytes={_esc(b_info.get('bytes'))}) | "
            f"Files packaged: {_esc(d.get('files_packaged_count'))} | "
            f"Raw files excluded: {_esc(d.get('excluded_raw_files_count'))} | "
            f"Citations: {_esc(', '.join(d.get('citations_keys') or []))}</p>"
        )

    for dpath in by_kind.get("doctor", []):
        artifact_count += 1
        d = json.loads(dpath.read_text(encoding="utf-8"))
        sha = sha256_file(dpath)
        wc = d.get("workspace_check") or {}
        tool_rows = "".join(
            f"<tr><td>{_code(t.get('tool'))}</td><td>{_code(t.get('found'))}</td>"
            f"<td>{_esc(t.get('version_line') or '')}</td></tr>"
            for t in (d.get("external_tools") or [])
        )
        sections.append(
            "<h3>Preflight environment &amp; workspace doctor</h3>\n"
            f"{_source_line(ws, dpath, sha)}\n"
            f"<p>Python: {_esc((d.get('python') or {}).get('version'))} | "
            f"Packages: {_esc(d.get('python_packages_installed'))}/{_esc(d.get('python_packages_total'))} | "
            f"External tools: {_esc(d.get('external_tools_found'))}/{_esc(d.get('external_tools_total'))} | "
            f"Ledger OK: {_code(wc.get('ledger_ok'))} | "
            f"Disk free: {_esc(wc.get('disk_free_gb'))} GB</p>\n"
            "<table><thead><tr><th>Tool</th><th>Found</th><th>Version</th></tr></thead>"
            f"<tbody>{tool_rows}</tbody></table>"
        )

    for rdapath in by_kind.get("db_rda", []):
        artifact_count += 1
        d = json.loads(rdapath.read_text(encoding="utf-8"))
        sha = sha256_file(rdapath)
        term_rows = "".join(
            f"<tr><td>{_code(r.get('term'))}</td><td>{_esc(r.get('df'))}</td>"
            f"<td>{_esc(r.get('R2_marginal'))}</td><td>{_esc(r.get('F_statistic'))}</td>"
            f"<td>{_esc(r.get('p_value'))}</td></tr>"
            for r in (d.get("term_tests") or [])
        )
        axis_bars = [
            (str(ax.get("axis")), round(float(ax.get("proportion_of_total") or 0.0) * 100.0, 2), "%")
            for ax in (d.get("axes") or [])[:5]
        ]
        sections.append(
            "<h3>Constrained ordination (db-RDA)</h3>\n"
            f"{_source_line(ws, rdapath, sha)}\n"
            f"<p>Constraints: {_esc(', '.join(d.get('constraints') or []))} | "
            f"Condition: {_esc(', '.join(d.get('condition') or []) or 'none')} | "
            f"R2={_esc(d.get('R2'))} | R2_adj={_esc(d.get('R2_adjusted'))} | "
            f"R2 of the total={_esc(d.get('R2_of_total'))} | "
            f"R2_adj of the total={_esc(d.get('R2_of_total_adjusted'))} | "
            f"F={_esc(d.get('F_statistic'))} | p={_esc(d.get('p_value'))} | seed={_esc(d.get('seed'))}</p>\n"
            f"{_svg_bar_chart('db-RDA canonical axes (% of total inertia)', axis_bars)}\n"
            "<table><thead><tr><th>Term</th><th>df</th><th>R2 marginal</th><th>F</th><th>p</th></tr></thead>"
            f"<tbody>{term_rows}</tbody></table>"
        )

    for mtpath in by_kind.get("mantel", []):
        artifact_count += 1
        d = json.loads(mtpath.read_text(encoding="utf-8"))
        sha = sha256_file(mtpath)
        pr = d.get("procrustes") or {}
        sections.append(
            f"<h3>Distance matrix concordance ({_esc(d.get('test_type'))} &amp; Procrustes)</h3>\n"
            f"{_source_line(ws, mtpath, sha)}\n"
            f"<p>Method: {_code(d.get('method'))} | Samples: {_esc(d.get('common_samples'))} | "
            f"Mantel r={_esc(d.get('mantel_r'))} (p={_esc(d.get('p_value_two_sided'))}) | "
            f"Procrustes M2={_esc(pr.get('M2'))}, r={_esc(pr.get('procrustes_r'))} "
            f"(p={_esc(pr.get('p_value'))}) | seed={_esc(d.get('seed'))}</p>"
        )

    for lgpath in by_kind.get("longitudinal", []):
        artifact_count += 1
        d = json.loads(lgpath.read_text(encoding="utf-8"))
        sha = sha256_file(lgpath)
        res_rows = "".join(
            f"<tr><td>{_code(r.get('target'))}</td><td>{_code(r.get('test'))}</td>"
            f"<td>{_esc(r.get('statistic'))}</td><td>{_esc(r.get('p_value'))}</td>"
            f"<td>{_esc(r.get('q_value'))}</td></tr>"
            for r in (d.get("results") or [])[:30]
        )
        sections.append(
            f"<h3>Paired &amp; longitudinal analysis ({_esc(d.get('design'))})</h3>\n"
            f"{_source_line(ws, lgpath, sha)}\n"
            f"<p>Time order: {_esc(' -> '.join(d.get('time_order') or []))} | "
            f"Complete subjects: {_esc(d.get('complete_subjects_count'))} | "
            f"Targets tested: {_esc(d.get('targets_tested'))} | "
            f"Below alpha: {_esc(d.get('targets_below_alpha'))}</p>\n"
            "<table><thead><tr><th>Target</th><th>Test</th><th>Stat</th><th>p</th><th>q</th></tr></thead>"
            f"<tbody>{res_rows}</tbody></table>{_shown(d.get('results') or [], 30)}"
        )

    for dppath in by_kind.get("decontam_py", []):
        artifact_count += 1
        d = json.loads(dppath.read_text(encoding="utf-8"))
        sha = sha256_file(dppath)
        bp = d.get("blank_profile") or {}
        imp_bars = [
            (str(r.get("sample_id")), float(r.get("reads_removed_pct") or 0.0), "%")
            for r in (d.get("sample_impact") or [])[:15]
        ]
        flag_rows = "".join(
            f"<tr><td>{_code(r.get('feature_id'))}</td><td>{_esc(r.get('prevalence_pos'))}</td>"
            f"<td>{_esc(r.get('prevalence_neg'))}</td><td>{_esc(r.get('p_freq'))}</td>"
            f"<td>{_esc(r.get('p_prev'))}</td><td>{_esc(r.get('p_score'))}</td></tr>"
            for r in (d.get("flagged_features") or [])[:30]
        )
        flag_tbl = (
            "<table><thead><tr><th>Feature</th><th>Prev (bio)</th><th>Prev (ctrl)</th>"
            "<th>p_freq</th><th>p_prev</th><th>p_score</th></tr></thead>"
            f"<tbody>{flag_rows}</tbody></table>{_shown(d.get('flagged_features') or [], 30, d.get('features_flagged_contaminant'))}"
            if flag_rows
            else "<p>Flagged features count: 0.</p>"
        )
        sections.append(
            f"<h3>Pure-Python decontamination audit ({_esc(d.get('prefix'))})</h3>\n"
            f"{_source_line(ws, dppath, sha)}\n"
            f"<p>Method: {_code(d.get('method'))} | Mode: {_code(d.get('mode'))} | "
            f"Threshold: {_esc(d.get('threshold'))} | "
            f"Flagged: {_esc(d.get('features_flagged_contaminant'))}/{_esc(d.get('features_total'))} "
            f"({_esc(d.get('flagged_pct'))}%) | Active controls: {_esc(bp.get('n_controls_nonzero'))} | "
            f"Bio reads in control features: {_esc(bp.get('biological_reads_in_control_features_pct'))}%</p>\n"
            f"{_svg_bar_chart('Reads removed per sample (%)', imp_bars)}{_shown(d.get('sample_impact') or [], 15)}\n{flag_tbl}"
        )

    for ctpath in by_kind.get("collapse_taxa", []):
        artifact_count += 1
        d = json.loads(ctpath.read_text(encoding="utf-8"))
        sha = sha256_file(ctpath)
        top_bars = [
            (str(r.get("taxon"))[-32:], round(float(r.get("mean_rel_abund") or 0.0) * 100.0, 2), "%")
            for r in (d.get("top_taxa") or [])[:12]
        ]
        top_rows = "".join(
            f"<tr><td>{_code(r.get('taxon'))}</td><td>{_esc(r.get('features_merged'))}</td>"
            f"<td>{_esc(r.get('total_reads'))}</td><td>{_esc(r.get('mean_rel_abund'))}</td>"
            f"<td>{_esc(r.get('prevalence'))}</td></tr>"
            for r in (d.get("top_taxa") or [])[:20]
        )
        rel_tsv, stacked_svg = _recorded_table(ws, (d.get("artifacts") or {}).get("collapsed_relabund_tsv"))
        if rel_tsv is not None:
            stacked_svg = _svg_stacked_taxa_barplot(f"Per-sample stacked composition ({d.get('rank')})", rel_tsv)
        sections.append(
            f"<h3>Taxonomic collapse ({_esc(d.get('rank'))}: {_esc(d.get('prefix'))})</h3>\n"
            f"{_source_line(ws, ctpath, sha)}\n"
            f"<p>Features in: {_esc(d.get('features_before'))} | Taxa out: {_esc(d.get('taxa_after'))} | "
            f"Unclassified mode: {_code(d.get('unclassified_mode'))} | "
            f"Unclassified reads: {_esc(d.get('unclassified_reads_pct'))}% | "
            f"Missing taxonomy features: {_esc(d.get('features_missing_taxonomy'))} | "
            f"Homonym collisions: {_esc(d.get('homonym_collisions_count'))}</p>\n"
            f"{stacked_svg}\n"
            f"{_svg_bar_chart('Top collapsed taxa (mean relative abundance %)', top_bars)}\n"
            "<table><thead><tr><th>Taxon</th><th>Features merged</th><th>Total reads</th>"
            "<th>Mean rel abund</th><th>Prevalence</th></tr></thead>"
            f"<tbody>{top_rows}</tbody></table>"
        )

    for ptpath in by_kind.get("profile_table", []):
        artifact_count += 1
        d = json.loads(ptpath.read_text(encoding="utf-8"))
        rows = d.get("per_sample") or []
        columns = ("sample", "total_reads", "unclassified_pct", "reads_at_rank", "reads_at_rank_pct",
                   "reads_without_rank", "taxa_present", "reads_without_line")
        body = "".join("<tr>" + "".join(f"<td>{_esc(r.get(c))}</td>" for c in columns) + "</tr>" for r in rows[:50])
        sections.append(
            f"<h3>Read classification table ({_esc(d.get('rank'))}: {_esc(d.get('prefix'))})</h3>\n"
            f"{_source_line(ws, ptpath, sha256_file(ptpath))}\n"
            f"<p>Format: {_code(d.get('format'))} | Samples: {_esc(d.get('samples_count'))} | "
            f"Taxa: {_esc(d.get('taxa_count'))}</p>\n"
            "<table><thead><tr><th>Sample</th><th>Total reads</th><th>Unclassified %</th><th>Reads at rank</th>"
            "<th>Reads at rank %</th><th>Classified without a name at rank</th><th>Taxa</th>"
            f"<th>Reads without a line</th></tr></thead><tbody>{body}</tbody></table>{_shown(rows, 50)}"
        )

    for plpath in by_kind.get("plasmids", []):
        artifact_count += 1
        d = json.loads(plpath.read_text(encoding="utf-8"))
        rows = d.get("per_sample") or []
        titles = {"sample": "Sample", "plasmid_contigs": "Plasmid contigs", "total_length": "Bases", "with_conjugation_genes": "With conjugation genes",
                  "with_amr_genes": "With resistance genes", "score_min": "Lowest score", "score_max": "Highest score",
                  "alignments": "Alignments", "alignments_kept": "Alignments kept", "contigs_aligned": "Contigs aligned",
                  "contigs_kept": "Contigs kept", "database_plasmids": "Plasmids of the database"}
        columns = [c for c in titles if rows and c in rows[0]]
        body = "".join("<tr>" + "".join(f"<td>{_esc(r.get(c))}</td>" for c in columns) + "</tr>" for r in rows[:50])
        limits = (f" | Limits: coverage &gt;= {_esc(d.get('min_coverage'))}, mapping quality &gt;= {_esc(d.get('min_mapq'))}"
                  if d.get("min_mapq") is not None else "")
        sections.append(
            f"<h3>Plasmids ({_esc(d.get('prefix'))})</h3>\n"
            f"{_source_line(ws, plpath, sha256_file(plpath))}\n"
            f"<p>Format: {_code(d.get('format'))} | Samples: {_esc(d.get('samples_count'))}{limits}</p>\n"
            f"<table><thead><tr>{''.join(f'<th>{titles[c]}</th>' for c in columns)}</tr></thead>"
            f"<tbody>{body}</tbody></table>{_shown(rows, 50)}"
        )

    for cmpath in by_kind.get("core_microbiome", []):
        artifact_count += 1
        d = json.loads(cmpath.read_text(encoding="utf-8"))
        sha = sha256_file(cmpath)
        pc = d.get("primary_core") or {}
        sn = d.get("sloan_neutral") or {}
        pts = d.get("occupancy_plot_points") or []
        sloan_svg = _svg_sloan_occupancy(
            f"Occupancy-abundance & Sloan neutral model ({d.get('prefix')})", pts, sn
        )
        heat_svg = _svg_core_heatmap(
            f"Core grid: taxa count (read mass %) ({d.get('prefix')})", d.get("grid") or []
        )
        g_rows = "".join(
            f"<tr><td>{_esc(r.get('detection_operator'))} {_esc(r.get('detection_threshold'))}</td>"
            f"<td>&gt;= {_esc(r.get('prevalence_threshold'))}</td>"
            f"<td>{_esc(r.get('core_taxa_count'))}</td>"
            f"<td>{_esc(r.get('core_taxa_pct'))}%</td>"
            f"<td>{_esc(r.get('core_read_mass_pct'))}%</td></tr>"
            for r in (d.get("grid") or [])
        )
        sections.append(
            f"<h3>Core microbiome &amp; Sloan neutral model ({_esc(d.get('prefix'))})</h3>\n"
            f"{_source_line(ws, cmpath, sha)}\n"
            f"<p>Primary core (prev &gt;= {_esc(pc.get('prevalence_threshold'))}, "
            f"det {_esc(pc.get('detection_operator'))} {_esc(pc.get('detection_threshold'))}): "
            f"{_esc(pc.get('core_taxa_count'))}/{_esc(d.get('features_total'))} "
            f"({_esc(pc.get('core_read_mass_pct'))}% reads) | "
            f"Sloan m={_esc(sn.get('migration_rate_m'))}, Nm={_esc(sn.get('Nm_hat'))}, "
            f"R2={_esc(sn.get('r2_neutral'))}, within 95% PI={_esc(sn.get('taxa_within_95pi_pct'))}%</p>\n"
            f"{sloan_svg}\n{heat_svg}\n"
            "<table><thead><tr><th>Detection</th><th>Prevalence</th><th>Core taxa</th>"
            "<th>Taxa %</th><th>Read mass %</th></tr></thead>"
            f"<tbody>{g_rows}</tbody></table>"
        )

    for bapath in by_kind.get("batch_audit", []):
        artifact_count += 1
        d = json.loads(bapath.read_text(encoding="utf-8"))
        sha = sha256_file(bapath)
        bef = d.get("before") or {}
        pb = bef.get("permanova_batch") or {}
        kb = bef.get("kbet_local_mixing") or {}
        bva = d.get("before_vs_after") or {}
        pc_bars = [
            (f"{r.get('pc')} batch eta2", round(float(r.get("eta2_batch") or 0.0) * 100.0, 2), "%")
            for r in (bef.get("pc_variance_partition") or [])
        ]
        pc_rows = "".join(
            f"<tr><td>{_code(r.get('pc'))}</td><td>{_esc(r.get('variance_explained_pct'))}%</td>"
            f"<td>{_esc(r.get('eta2_batch'))}</td><td>{_esc(r.get('p_batch'))}</td>"
            f"<td>{_esc(r.get('eta2_target'))}</td><td>{_esc(r.get('p_target'))}</td></tr>"
            for r in (bef.get("pc_variance_partition") or [])
        )
        after_line = ""
        if bva:
            after_line = (
                f"<p>After adjustment ({_code(bva.get('adjust_mode'))}): "
                f"R2_batch={_esc(bva.get('r2_batch_after'))} (delta={_esc(bva.get('r2_batch_delta'))}) | "
                f"Silhouette batch={_esc(bva.get('silhouette_batch_after'))} | "
                f"kBET rejection={_esc(bva.get('kbet_rejection_after'))}</p>\n"
            )
        sections.append(
            f"<h3>Batch-effect &amp; CLR adjustment audit ({_esc(d.get('prefix'))})</h3>\n"
            f"{_source_line(ws, bapath, sha)}\n"
            f"<p>Batch col: {_code(d.get('batch_col'))} ({_esc(d.get('batches_count'))} batches) | "
            f"Target col: {_code(d.get('target_col') or 'none')} | "
            f"R2_batch={_esc(pb.get('R2'))} (p={_esc(pb.get('p_value'))}) | "
            f"Silhouette batch={_esc(bef.get('silhouette_batch'))} | "
            f"kBET rejection={_esc(kb.get('rejection_rate'))} | seed={_esc(d.get('seed'))}</p>\n"
            f"{after_line}"
            f"{_svg_bar_chart('PC variance explained by batch (eta2 %)', pc_bars)}\n"
            "<table><thead><tr><th>PC</th><th>Var %</th><th>eta2 batch</th><th>p batch</th>"
            "<th>eta2 target</th><th>p target</th></tr></thead>"
            f"<tbody>{pc_rows}</tbody></table>"
        )

    for ct2path in by_kind.get("community_types", []):
        artifact_count += 1
        d = json.loads(ct2path.read_text(encoding="utf-8"))
        sha = sha256_file(ct2path)
        kevals = d.get("k_evaluations") or []
        sil_bars = [
            (f"{r.get('method')} k={r.get('k')}", float(r.get("silhouette_mean") or 0.0), "")
            for r in kevals
        ]
        k_rows = "".join(
            f"<tr><td>{_code(r.get('method'))}</td><td>{_esc(r.get('k'))}</td>"
            f"<td>{_esc(r.get('silhouette_mean'))}</td><td>{_esc(r.get('calinski_harabasz'))}</td>"
            f"<td>{_esc(r.get('davies_bouldin'))}</td><td>{_esc(r.get('prediction_strength_mean'))}</td>"
            f"<td>{_esc(r.get('bootstrap_ari_mean'))}</td><td>{_esc(r.get('min_cluster_size'))}</td></tr>"
            for r in kevals
        )
        sections.append(
            f"<h3>Community typing &amp; stability audit ({_esc(d.get('prefix'))})</h3>\n"
            f"{_source_line(ws, ct2path, sha)}\n"
            f"<p>Method: {_code(d.get('method'))} | Metric: {_code((d.get('source') or {}).get('metric'))} | "
            f"Samples: {_esc(d.get('samples_count'))} | Bootstraps: {_esc(d.get('bootstraps'))} | "
            f"Seed: {_esc(d.get('seed'))}</p>\n"
            f"{_svg_bar_chart('Mean silhouette width by k', sil_bars)}\n"
            "<table><thead><tr><th>Method</th><th>k</th><th>Silhouette</th><th>CH</th>"
            "<th>DB</th><th>Pred. Strength</th><th>Boot ARI</th><th>Min size</th></tr></thead>"
            f"<tbody>{k_rows}</tbody></table>"
        )

    for bmpath in by_kind.get("biomarker_eval", []):
        artifact_count += 1
        d = json.loads(bmpath.read_text(encoding="utf-8"))
        sha = sha256_file(bmpath)
        disc = d.get("discrimination") or {}
        cal = d.get("calibration") or {}
        roc_svg = _svg_roc_and_calibration(
            f"Biomarker ROC & calibration ({d.get('prefix')})",
            d.get("roc_curve") or [],
            d.get("calibration_bins") or [],
            disc.get("roc_auc"),
            cal.get("ece"),
        )
        c_rows = "".join(
            f"<tr><td>{_esc(r.get('cutoff'))}</td><td>{_esc(r.get('tp'))}</td><td>{_esc(r.get('fp'))}</td>"
            f"<td>{_esc(r.get('tn'))}</td><td>{_esc(r.get('fn'))}</td><td>{_esc(r.get('sensitivity'))}</td>"
            f"<td>{_esc(r.get('specificity'))}</td><td>{_esc(r.get('f1'))}</td><td>{_esc(r.get('mcc'))}</td></tr>"
            for r in (d.get("cutoffs") or [])
        )
        sections.append(
            f"<h3>Biomarker evaluation &amp; calibration audit ({_esc(d.get('prefix'))})</h3>\n"
            f"{_source_line(ws, bmpath, sha)}\n"
            f"<p>Samples: {_esc(d.get('n_samples'))} (pos={_esc(d.get('n_positive'))}, neg={_esc(d.get('n_negative'))}) | "
            f"ROC-AUC={_esc(disc.get('roc_auc'))} (DeLong 95% CI {_esc(disc.get('delong_ci95'))}) | "
            f"PR-AUC={_esc(disc.get('pr_auc'))} | Brier={_esc(cal.get('brier_score'))} | "
            f"ECE={_esc(cal.get('ece'))} | seed={_esc(d.get('seed'))}</p>\n"
            f"{roc_svg}\n"
            "<table><thead><tr><th>Cutoff</th><th>TP</th><th>FP</th><th>TN</th><th>FN</th>"
            "<th>Sens</th><th>Spec</th><th>F1</th><th>MCC</th></tr></thead>"
            f"<tbody>{c_rows}</tbody></table>"
        )

    for pepath in by_kind.get("pathway_enrich", []):
        artifact_count += 1
        d = json.loads(pepath.read_text(encoding="utf-8"))
        sha = sha256_file(pepath)
        res_list = d.get("results") or []
        bars: list[tuple[str, float, str]] = []
        for r in res_list[:12]:
            p_raw = r.get("ora_p_value") if r.get("ora_p_value") is not None else r.get("rank_p_value")
            if p_raw is not None:
                neg_log10 = round(-math.log10(max(float(p_raw), 1e-300)), 3)
                bars.append((str(r.get("pathway_id")), neg_log10, ""))
        p_rows = "".join(
            f"<tr><td>{_code(r.get('pathway_id'))}</td><td>{_esc(r.get('pathway_name'))}</td>"
            f"<td>{_esc(r.get('set_size_in_universe'))}</td><td>{_esc(r.get('ora_hits'))}</td>"
            f"<td>{_esc(r.get('ora_q_value'))}</td><td>{_esc(r.get('rank_biserial_r'))}</td>"
            f"<td>{_esc(r.get('rank_q_value'))}</td></tr>"
            for r in res_list[:25]
        )
        sections.append(
            f"<h3>Functional pathway enrichment ({_esc(d.get('prefix'))})</h3>\n"
            f"{_source_line(ws, pepath, sha)}\n"
            f"<p>Mode: {_code(d.get('mode'))} | Universe features: {_esc(d.get('universe_features_count'))} | "
            f"Pathways tested: {_esc(d.get('pathways_tested'))} | "
            f"ORA q&lt;={_esc(d.get('q_threshold'))}: {_esc(d.get('ora_pathways_q_le_threshold'))} | "
            f"Rank q&lt;={_esc(d.get('q_threshold'))}: {_esc(d.get('rank_pathways_q_le_threshold'))}</p>\n"
            f"{_svg_bar_chart('Top pathways (-log10 p)', bars)}\n"
            "<table><thead><tr><th>Pathway</th><th>Name</th><th>In universe</th>"
            "<th>ORA hits</th><th>ORA q</th><th>Rank-biserial r</th><th>Rank q</th></tr></thead>"
            f"<tbody>{p_rows}</tbody></table>{_shown(res_list, 25)}"
        )

    for aspath in by_kind.get("assembly", []):
        artifact_count += 1
        d = json.loads(aspath.read_text(encoding="utf-8"))
        sha = sha256_file(aspath)
        pcts = d.get("interval_pcts") or {}
        cnts = d.get("interval_counts") or {}
        bars = [(str(k), float(v), "%") for k, v in sorted(pcts.items())]
        b_rows = "".join(
            f"<tr><td>{_code(k)}</td><td>{_esc(cnts.get(k))}</td><td>{_esc(v)}%</td></tr>"
            for k, v in sorted(pcts.items())
        )
        rc_sum = d.get("rc_bray_summary") or {}
        bn_sum = d.get("beta_nti_summary") or {}
        sections.append(
            f"<h3>Ecological assembly null models ({_esc(d.get('prefix'))})</h3>\n"
            f"{_source_line(ws, aspath, sha)}\n"
            f"<p>Pairs: {_esc(d.get('pairs_count'))} | Null reps: {_esc(d.get('null_reps'))} | "
            f"Seed: {_esc(d.get('seed'))} | RC_bray median={_esc(rc_sum.get('median'))} | "
            f"betaNTI median={_esc(bn_sum.get('median') if bn_sum else 'n/a')} | "
            f"Cutoffs: |betaNTI|&gt;{_esc(d.get('beta_nti_cutoff'))}, |RC_bray|&gt;{_esc(d.get('rc_cutoff'))}</p>\n"
            f"{_svg_bar_chart('Pairwise null-model interval share (%)', bars)}\n"
            "<table><thead><tr><th>Interval bucket</th><th>Pairs</th><th>Share (%)</th></tr></thead>"
            f"<tbody>{b_rows}</tbody></table>"
        )

    for snpath in by_kind.get("sensitivity", []):
        artifact_count += 1
        d = json.loads(snpath.read_text(encoding="utf-8"))
        sha = sha256_file(snpath)
        cs = d.get("compositional_stability") or {}
        grid = d.get("compositional_grid") or []
        bars = [
            (str(r.get("cell_id")), float(r["permanova_r2"]), "")
            for r in grid
            if r.get("permanova_r2") is not None
        ][:16]
        g_rows = "".join(
            f"<tr><td>{_code(r.get('cell_id'))}</td><td>{_esc(r.get('status'))}</td>"
            f"<td>{_esc(r.get('taxa_kept'))}</td><td>{_esc(r.get('read_mass_retained_pct_median'))}%</td>"
            f"<td>{_esc(r.get('permanova_r2'))}</td><td>{_esc(r.get('permanova_p'))}</td>"
            f"<td>{_esc(r.get('da_features_q_below_alpha'))}</td></tr>"
            for r in grid
        )
        sections.append(
            f"<h3>Compositional &amp; rarefaction sensitivity ({_esc(d.get('prefix'))})</h3>\n"
            f"{_source_line(ws, snpath, sha)}\n"
            f"<p>Group: {_code(d.get('group_col'))} | Cells ok: {_esc(cs.get('cells_ok'))}/{_esc(cs.get('cells_total'))} | "
            f"PERMANOVA R2 range={_esc((cs.get('permanova_r2') or {}).get('range'))} | "
            f"DA top-K Jaccard median={_esc((cs.get('da_top_k_jaccard') or {}).get('median'))} | "
            f"Seed={_esc(d.get('seed'))}</p>\n"
            f"{_svg_bar_chart('Aitchison PERMANOVA R2 across prevalence x pseudocount grid', bars)}\n"
            "<table><thead><tr><th>Cell</th><th>Status</th><th>Taxa kept</th><th>Read mass med</th>"
            "<th>PERMANOVA R2</th><th>p</th><th>DA q&lt;alpha</th></tr></thead>"
            f"<tbody>{g_rows}</tbody></table>"
        )

    for napath in by_kind.get("niche_audit", []):
        artifact_count += 1
        d = json.loads(napath.read_text(encoding="utf-8"))
        sha = sha256_file(napath)
        bas = d.get("baselga") or {}
        lb = d.get("levins_breadth") or {}
        ov = d.get("niche_overlap") or {}
        fri = d.get("functional_redundancy") or {}
        b_svg = _svg_baselga_partition("Baselga beta-diversity median partitioning", bas)
        t_rows = "".join(
            f"<tr><td>{_code(r.get('taxon'))}</td><td>{_esc(r.get('prevalence'))}</td>"
            f"<td>{_esc(r.get('levins_B'))}</td><td>{_esc(r.get('levins_BA'))}</td></tr>"
            for r in (lb.get("top_broadest_taxa") or [])[:15]
        )
        fri_line = ""
        if fri:
            fri_line = (
                f" | Functional redundancy ratio median={_esc((fri.get('redundancy_ratio_summary') or {}).get('median'))}, "
                f"Mantel r={_esc((fri.get('mantel_tax_vs_func') or {}).get('spearman_r'))}"
            )
        sections.append(
            f"<h3>Niche breadth, overlap &amp; Baselga partitioning ({_esc(d.get('prefix'))})</h3>\n"
            f"{_source_line(ws, napath, sha)}\n"
            f"<p>Samples: {_esc(d.get('samples_active_nonzero'))} | Taxa nonzero: {_esc(d.get('taxa_nonzero'))} | "
            f"Levins BA median={_esc((lb.get('BA_summary') or {}).get('median'))} | "
            f"Pianka O median={_esc((ov.get('pianka_O_summary') or {}).get('median'))}{fri_line} | "
            f"Seed={_esc(d.get('seed'))}</p>\n"
            f"{b_svg}\n"
            "<table><thead><tr><th>Taxon (broadest)</th><th>Prevalence</th><th>Levins B</th><th>Levins BA</th></tr></thead>"
            f"<tbody>{t_rows}</tbody></table>"
        )

    for egpath in by_kind.get("env_gradient", []):
        artifact_count += 1
        d = json.loads(egpath.read_text(encoding="utf-8"))
        sha = sha256_file(egpath)
        bio = d.get("bioenv") or {}
        cor = d.get("correlogram") or {}
        cor_svg = _svg_correlogram("Mantel correlogram across distance classes", cor.get("classes") or [])
        b_rows = "".join(
            f"<tr><td>{_esc(r.get('size'))}</td><td>{_code(','.join(r.get('variables') or []))}</td>"
            f"<td>{_esc(r.get('correlation'))}</td><td>{_esc(r.get('p_value'))}</td>"
            f"<td>{_esc(r.get('p_value_with_search'))}</td></tr>"
            for r in (bio.get("best_by_size") or [])
        )
        sections.append(
            f"<h3>Environmental gradient: BIOENV &amp; Mantel correlogram ({_esc(d.get('prefix'))})</h3>\n"
            f"{_source_line(ws, egpath, sha)}\n"
            f"<p>Samples: {_esc(d.get('samples_analyzed'))} | Method: {_code(d.get('method'))} | "
            f"Gradient: {_code(d.get('gradient_distance_source'))} | "
            f"Subsets evaluated: {_esc(bio.get('subsets_evaluated'))} ({_code(bio.get('search_mode'))}) | "
            f"Seed={_esc(d.get('seed'))}</p>\n"
            f"{cor_svg}\n"
            "<table><thead><tr><th>Subset size</th><th>Variables</th><th>Correlation</th>"
            "<th>p (subset fixed)</th><th>p (search repeated)</th></tr></thead>"
            f"<tbody>{b_rows}</tbody></table>"
        )

    for oapath in by_kind.get("outlier_audit", []):
        artifact_count += 1
        d = json.loads(oapath.read_text(encoding="utf-8"))
        sha = sha256_file(oapath)
        sm = d.get("summary") or {}
        prm = d.get("parameters") or {}
        s_pts = [
            (str(r.get("sample_id") or "sample"), float(r["aitchison_centroid_dist"]), float(r["mahalanobis_d2"]))
            for r in (d.get("samples") or [])
            if r.get("aitchison_centroid_dist") is not None and r.get("mahalanobis_d2") is not None
        ]
        sc_svg = (
            _svg_scatter_plot(
                "Sample Aitchison centroid distance vs Mahalanobis D2",
                s_pts,
                x_label="Aitchison dist",
                y_label="Mahalanobis D2",
            )
            if s_pts
            else ""
        )
        o_rows = "".join(
            f"<tr><td>{_code(r.get('sample_id'))}</td><td>{_esc(r.get('total_reads'))}</td>"
            f"<td>{_esc(r.get('observed_features'))}</td><td>{_esc(r.get('aitchison_centroid_dist'))}</td>"
            f"<td>{_esc(r.get('pca_leverage'))}</td><td>{_esc(r.get('mahalanobis_d2'))}</td>"
            f"<td>{_esc(r.get('mahalanobis_p'))}</td><td>{_esc(r.get('cutoffs_exceeded_count'))}</td></tr>"
            for r in (d.get("top_samples") or [])[:20]
        )
        sections.append(
            f"<h3>Sample outlier &amp; compositional leverage audit ({_esc(d.get('prefix'))})</h3>\n"
            f"{_source_line(ws, oapath, sha)}\n"
            f"<p>Samples: {_esc(sm.get('samples_total'))} (active={_esc(sm.get('samples_active_nonzero'))}) | "
            f"PCs used: {_esc(prm.get('pcs_used'))} ({_esc(prm.get('pcs_variance_explained_pct'))}% var) | "
            f"Exceeding any cutoff: {_esc(sm.get('samples_exceeding_any_cutoff'))} | "
            f"Mahalanobis p&lt;{_esc(prm.get('mahalanobis_alpha'))}: {_esc(sm.get('samples_exceeding_mahalanobis'))} | "
            f"Leverage &gt;2x: {_esc(sm.get('samples_exceeding_2x_leverage'))}</p>\n"
            f"{sc_svg}\n"
            "<table><thead><tr><th>Sample</th><th>Reads</th><th>Observed</th><th>Aitchison dist</th>"
            "<th>Leverage</th><th>Mahalanobis D2</th><th>p</th><th>Cutoffs</th></tr></thead>"
            f"<tbody>{o_rows}</tbody></table>"
        )

    for stpath in by_kind.get("source_track", []):
        artifact_count += 1
        d = json.loads(stpath.read_text(encoding="utf-8"))
        sha = sha256_file(stpath)
        snames = d.get("source_names") or []
        sinks = d.get("sinks") or []
        st_svg = _svg_source_proportions("Estimated microbial source proportions per sink", sinks, snames)
        hdr_cols = "".join(f"<th>{_esc(s)}</th>" for s in snames)
        s_rows = "".join(
            f"<tr><td>{_code(r.get('sink_id'))}</td><td>{_esc(r.get('novel_read_fraction'))}</td>"
            f"<td>{_esc(r.get('reconstruction_jsd'))}</td>"
            + "".join(f"<td>{_esc((r.get('proportions') or {}).get(s))}</td>" for s in snames)
            + "</tr>"
            for r in sinks[:25]
        )
        sections.append(
            f"<h3>Microbial source tracking ({_esc(d.get('prefix'))})</h3>\n"
            f"{_source_line(ws, stpath, sha)}\n"
            f"<p>Sources: {_esc(len(d.get('sources') or []))} (+ Unknown) | Sinks: {_esc(d.get('sinks_analyzed'))} | "
            f"Converged: {_code(d.get('all_converged'))} | Bootstraps: {_esc(d.get('bootstraps'))} | "
            f"Seed={_esc(d.get('seed'))}</p>\n"
            f"{st_svg}{_shown(sinks, 20)}\n"
            f"<table><thead><tr><th>Sink</th><th>Novel reads frac</th><th>Recon JSD</th>{hdr_cols}</tr></thead>"
            f"<tbody>{s_rows}</tbody></table>{_shown(sinks, 25)}"
        )

    for tdpath in by_kind.get("temporal_dynamics", []):
        artifact_count += 1
        d = json.loads(tdpath.read_text(encoding="utf-8"))
        sha = sha256_file(tdpath)
        dec = d.get("distance_decay") or {}
        tay = d.get("taylor_power_law") or {}
        resil = d.get("resilience") or {}
        lag1 = d.get("lag1_turnover_summary") or {}
        s_rows = "".join(
            f"<tr><td>{_code(r.get('subject'))}</td><td>{_esc(r.get('group'))}</td>"
            f"<td>{_esc(r.get('n_timepoints'))}</td><td>{_esc(r.get('lag1_turnover_median'))}</td>"
            f"<td>{_esc(r.get('baseline_to_final_dist'))}</td></tr>"
            for r in (d.get("per_subject_summary") or [])[:25]
        )
        resil_note = ""
        if resil:
            resil_note = (
                f" | Perturbation t={_esc(resil.get('perturbation_time'))}: "
                f"samples after t={_esc(resil.get('samples_after'))}, "
                f"subjects evaluated={_esc(resil.get('subjects_evaluated'))}, "
                f"subjects without post-t samples={_esc(resil.get('subjects_without_post_samples'))}, "
                f"peak disp med={_esc((resil.get('peak_displacement_summary') or {}).get('median'))}, "
                f"recovery idx med={_esc((resil.get('recovery_index_summary') or {}).get('median'))}"
            )
        subj_bars = [
            (str(r.get("subject")), float(r["lag1_turnover_median"]), "")
            for r in (d.get("per_subject_summary") or [])[:16]
            if r.get("lag1_turnover_median") is not None
        ]
        sections.append(
            f"<h3>Temporal dynamics, resilience &amp; Taylor power law ({_esc(d.get('prefix'))})</h3>\n"
            f"{_source_line(ws, tdpath, sha)}\n"
            f"<p>Metric: {_code(d.get('metric'))} | Samples: {_esc(d.get('samples_analyzed'))} | "
            f"Subjects: {_esc(d.get('subjects_count'))} | Lag-1 median={_esc(lag1.get('median'))} | "
            f"Decay slope={_esc(dec.get('slope_per_time_unit'))} (Spearman r={_esc(dec.get('spearman_r'))}, p={_esc(dec.get('permutation_p'))}) | "
            f"Taylor b={_esc(tay.get('slope_b'))} (R2={_esc(tay.get('r2'))}){resil_note} | Seed={_esc(d.get('seed'))}</p>\n"
            f"{_svg_bar_chart('Per-subject lag-1 median turnover', subj_bars)}\n"
            "<table><thead><tr><th>Subject</th><th>Group</th><th>Timepoints</th>"
            "<th>Lag-1 turnover median</th><th>Baseline-to-final dist</th></tr></thead>"
            f"<tbody>{s_rows}</tbody></table>{_shown(d.get('per_subject_summary') or [], 25)}"
        )

    for figpath in by_kind.get("figure", []):
        artifact_count += 1
        d = json.loads(figpath.read_text(encoding="utf-8"))
        sha = sha256_file(figpath)
        arts = d.get("artifacts") or {}
        img_html = ""
        for pref_fmt, mime in (("svg", "image/svg+xml"), ("png", "image/png")):
            art = arts.get(pref_fmt)
            if not art or not art.get("path"):
                continue
            ap, img_html = _recorded_table(ws, art)
            if ap is not None:
                b64 = base64.b64encode(ap.read_bytes()).decode("ascii")
                img_html = (
                    f'<figure style="margin:0.75rem 0;">'
                    f'<img src="data:{mime};base64,{b64}" '
                    f'alt="{_esc(d.get("title") or d.get("prefix"))}" '
                    f'style="max-width:100%;height:auto;border:1px solid #e2e8f0;background:#ffffff;"/>'
                    f"</figure>"
                )
                break
        art_rows = "".join(
            f"<tr><td>{_code(fmt_k)}</td><td>{_code(_rel(ws, Path(art_v['path'])))}</td>"
            f"<td>{_esc(art_v.get('bytes'))}</td><td>{_code(art_v.get('sha256'))}</td></tr>"
            for fmt_k, art_v in sorted(arts.items())
            if isinstance(art_v, dict) and art_v.get("path")
        )
        sections.append(
            f"<h3>Publication figure: {_esc(d.get('title') or d.get('prefix'))} "
            f"({_code(d.get('figure_type'))})</h3>\n"
            f"{_source_line(ws, figpath, sha)}\n"
            f"<p>Prefix: {_code(d.get('prefix'))} | Palette: {_code(d.get('palette'))} | "
            f"Size: {_esc(d.get('width_in'))} x {_esc(d.get('height_in'))} in | "
            f"DPI: {_esc(d.get('dpi'))} | Seed={_esc(d.get('seed'))}</p>\n"
            f"{img_html}\n"
            "<table><thead><tr><th>Format</th><th>Path</th><th>Bytes</th><th>sha256</th></tr></thead>"
            f"<tbody>{art_rows}</tbody></table>"
        )

    for apath in by_kind.get("aldex", []):
        artifact_count += 1
        d = json.loads(apath.read_text(encoding="utf-8"))
        sha = sha256_file(apath)
        rt, v_svg = _recorded_table(ws, d.get("results_table"))
        if rt is not None:
            v_svg = _svg_volcano_plot(f"ALDEx2-like CLR DA ({d.get('prefix')})", rt, float(d.get("alpha") or 0.05))
        sections.append(
            f"<h3>ALDEx2-like compositional DA ({_esc(d.get('prefix'))})</h3>\n"
            f"{_source_line(ws, apath, sha)}\n"
            f"<p>Contrast: {_code(d.get('contrast'))} | Denom: {_code(d.get('denom'))} | "
            f"MC draws: {_esc(d.get('mc_samples'))} | Taxa tested: {_esc(d.get('taxa_tested'))} | "
            f"q&lt;={_esc(d.get('alpha'))}: {_esc(d.get('features_below_alpha'))} "
            f"(Welch={_esc(d.get('features_below_alpha_welch'))}, Wilcoxon={_esc(d.get('features_below_alpha_wilcoxon'))}) | "
            f"Seed={_esc(d.get('seed'))}</p>\n{v_svg}"
        )

    for mpath in by_kind.get("maaslin", []):
        artifact_count += 1
        d = json.loads(mpath.read_text(encoding="utf-8"))
        sha = sha256_file(mpath)
        sections.append(
            f"<h3>MaAsLin2-like multivariate GLM/LMM ({_esc(d.get('prefix'))})</h3>\n"
            f"{_source_line(ws, mpath, sha)}\n"
            f"<p>Normalization: {_code(d.get('normalization'))} | Transform: {_code(d.get('transform'))} | "
            f"Fixed: {_code(', '.join(d.get('fixed_effects') or []))} | "
            f"Random: {_code(d.get('random_effect') or 'none')} | "
            f"Associations tested: {_esc(d.get('associations_tested'))} | "
            f"q&lt;={_esc(d.get('alpha'))}: {_esc(d.get('associations_below_alpha'))} | "
            f"Converged: {_esc(d.get('models_converged'))} (fallback OLS={_esc(d.get('models_ols_fallback'))})</p>"
        )

    for dpath in by_kind.get("diff_prevalence", []):
        artifact_count += 1
        d = json.loads(dpath.read_text(encoding="utf-8"))
        sha = sha256_file(dpath)
        term_rows = "".join(
            f"<tr><td>{_code(term)}</td><td>{_esc(below)}</td></tr>"
            for term, below in (d.get("associations_below_alpha_by_term") or {}).items()
        )
        sections.append(
            f"<h3>Differential prevalence ({_esc(d.get('prefix'))})</h3>\n"
            f"{_source_line(ws, dpath, sha)}\n"
            f"<p>Presence of each taxon (count &gt; {_esc(d.get('detection'))}), Firth logistic regression | "
            f"Fixed: {_code(', '.join(d.get('fixed_effects') or []))} | "
            f"Reads per sample in the model: {_code(d.get('depth_covariate'))} | "
            f"Samples: {_esc(d.get('samples_used'))} | Taxa tested: {_esc(d.get('taxa_tested'))} "
            f"(present in all samples, not tested: {_esc(d.get('taxa_present_in_all'))}) | "
            f"Not converged: {_esc(d.get('models_non_converged'))}</p>\n"
            f"<table><thead><tr><th>Term</th><th>q&lt;={_esc(d.get('alpha'))}</th></tr></thead>"
            f"<tbody>{term_rows}</tbody></table>"
        )

    for vpath in by_kind.get("varpart", []):
        artifact_count += 1
        d = json.loads(vpath.read_text(encoding="utf-8"))
        sha = sha256_file(vpath)
        fr = d.get("fractions") or []
        fm = d.get("full_model") or {}
        f_rows = "".join(
            f"<tr><td>{_code(r.get('fraction'))}</td><td>{_esc(r.get('blocks'))}</td>"
            f"<td>{_code(r.get('kind'))}</td><td>{_esc(r.get('r2_adj'))}</td>"
            f"<td>{_esc(r.get('p_value'))}</td></tr>"
            for r in fr
            if isinstance(r, dict)
        )
        sections.append(
            f"<h3>Variance partitioning ({_esc(d.get('prefix'))})</h3>\n"
            f"{_source_line(ws, vpath, sha)}\n"
            f"<p>Samples: {_esc(d.get('samples_used'))} | Blocks: {_esc(d.get('n_blocks'))} | "
            f"Full R2_adj: {_esc(fm.get('r2_adj'))} (p={_esc(fm.get('p_value'))}) | "
            f"Permutations: {_esc(d.get('permutations'))} | Seed={_esc(d.get('seed'))}</p>\n"
            "<table><thead><tr><th>Fraction</th><th>Blocks</th><th>Kind</th><th>Adjusted R2</th><th>p</th></tr></thead>"
            f"<tbody>{f_rows}</tbody></table>"
        )

    for ppath in by_kind.get("procrustes", []):
        artifact_count += 1
        d = json.loads(ppath.read_text(encoding="utf-8"))
        sha = sha256_file(ppath)
        sections.append(
            f"<h3>Procrustes &amp; PROTEST concordance ({_esc(d.get('prefix'))})</h3>\n"
            f"{_source_line(ws, ppath, sha)}\n"
            f"<p>Samples: {_esc(d.get('samples_used'))} | Mode: {_code('symmetric' if d.get('symmetric') else 'asymmetric')} | "
            f"M2={_esc(d.get('m2'))} | r={_esc(d.get('correlation_r'))} | "
            f"p={_esc(d.get('p_value'))} | Permutations={_esc(d.get('permutations'))} | Seed={_esc(d.get('seed'))}</p>"
        )

    for rpath in by_kind.get("richness_extrap", []):
        artifact_count += 1
        d = json.loads(rpath.read_text(encoding="utf-8"))
        sha = sha256_file(rpath)
        p = d.get("pooled") or {}
        sections.append(
            f"<h3>Asymptotic richness &amp; accumulation ({_esc(d.get('prefix'))})</h3>\n"
            f"{_source_line(ws, rpath, sha)}\n"
            f"<p>Samples: {_esc(d.get('samples_count'))} | Pooled S_obs={_esc(p.get('s_obs'))} | "
            f"Chao1={_esc(p.get('chao1'))} (SE={_esc(p.get('chao1_se'))}) | "
            f"iChao1={_esc(p.get('ichao1'))} | ACE={_esc(p.get('ace'))} | "
            f"Sample coverage={_esc(p.get('goods_coverage'))} | Seed={_esc(d.get('seed'))}</p>"
        )

    for spath in by_kind.get("submission_prep", []):
        artifact_count += 1
        d = json.loads(spath.read_text(encoding="utf-8"))
        sha = sha256_file(spath)
        sm = d.get("summary") or {}
        sections.append(
            f"<h3>Local submission kit ({_esc(d.get('prefix'))}, not submitted)</h3>\n"
            f"{_source_line(ws, spath, sha)}\n"
            f"<p>Portal: {_code(d.get('portal'))} | Package: {_code(d.get('package'))} | "
            f"Samples: {_esc(sm.get('samples_count'))} | FASTQs checksummed: {_esc(sm.get('fastq_files_checksummed'))} | "
            f"Issues: {_esc(sm.get('total_issues_count'))} | Webin manifests: {_esc(sm.get('webin_manifests_written'))}</p>"
        )

    for svpath in by_kind.get("submission_verify", []):
        artifact_count += 1
        d = json.loads(svpath.read_text(encoding="utf-8"))
        sha = sha256_file(svpath)
        sections.append(
            f"<h3>Submission verification ({_esc(d.get('prefix'))})</h3>\n"
            f"{_source_line(ws, svpath, sha)}\n"
            f"<p>Integrity OK: {_code(d.get('integrity_ok'))} | "
            f"Artifacts checked: {_esc(d.get('artifacts_checked'))} (mismatches={_esc(d.get('artifact_mismatches'))}) | "
            f"FASTQs checked: {_esc(d.get('fastqs_checked'))} (missing={_esc(d.get('fastqs_missing'))}, "
            f"mismatches={_esc(d.get('fastq_checksum_mismatches'))}, corrupt={_esc(d.get('fastq_corrupt_count'))})</p>"
        )

    for kind_k, heading in (
        ("biom_convert", "BIOM conversion"),
        ("qza_export", "QIIME 2 .qza bridge"),
        ("r_script", "Reproducible R scripts"),
    ):
        for ipath in by_kind.get(kind_k, []):
            artifact_count += 1
            d = json.loads(ipath.read_text(encoding="utf-8"))
            sha = sha256_file(ipath)
            sections.append(
                f"<h3>{heading} ({_esc(d.get('prefix'))})</h3>\n"
                f"{_source_line(ws, ipath, sha)}\n"
                f"<p>Artifacts: {_esc(len(d.get('artifacts') or {}))} | "
                f"Details: {_code(d.get('target_format') or d.get('semantic_type') or ','.join(d.get('targets_generated') or []))}</p>"
            )

    return sections, artifact_count


def render_report_html(ws: Workspace, *, generated_at: str | None = None) -> tuple[str, dict[str, Any]]:
    """Build deterministic static HTML from ledger, state, and metrics."""
    ts = generated_at or utc_iso()
    verify = ws.ledger.verify()
    entries = ws.ledger.entries()
    states = ws.state.all()
    known_runs = set(states) | set(ws.configured_runs())
    state_sha = sha256_file(ws.state.path) if ws.state.path.exists() else None
    ledger_sha = sha256_file(ws.ledger.path) if ws.ledger.path.exists() else None

    counts: dict[str, int] = {}
    for st in states.values():
        counts[st] = counts.get(st, 0) + 1

    state_chart = _svg_bar_chart(
        "Runs by state",
        [(k, float(counts[k]), "") for k in sorted(counts)],
    )

    state_rows = "\n".join(
        f"<tr><td>{_code(r)}</td><td>{_code(states[r])}</td>"
        f"<td>{_code(ws.state.path.relative_to(ws.root).as_posix() if ws.state.path.exists() else '')} "
        f"(sha256 {_code((state_sha or '')[:16])})</td></tr>"
        for r in sorted(states)
    )

    metrics_sections: list[str] = []
    if ws.metrics_dir.exists():
        for mpath in sorted(ws.metrics_dir.glob("*.json"), key=lambda x: x.name):
            if classify_metric_stem(mpath.stem, known_runs)["kind"] != "run_metrics":
                continue
            mdata = json.loads(mpath.read_text(encoding="utf-8"))
            vals = mdata.get("values")
            if not isinstance(vals, dict):
                continue
            run_name = mdata.get("run") or mpath.stem
            m_sha = sha256_file(mpath)
            pct_bars = [
                (k, float(v["value"]), "%")
                for k, v in sorted(vals.items())
                if isinstance(v, dict) and v.get("unit") == "%" and isinstance(v.get("value"), (int, float))
            ]
            trows: list[str] = []
            for k in sorted(vals):
                v = vals[k]
                if not isinstance(v, dict):
                    continue
                src = v.get("source") or {}
                trows.append(
                    "<tr>"
                    f"<td>{_code(k)}</td>"
                    f"<td>{_esc(v.get('value'))} {_esc(v.get('unit') or '')}</td>"
                    f"<td>{_code(v.get('rule') or 'null')}</td>"
                    f"<td>{_code(v.get('result'))}</td>"
                    f"<td>{_code(src.get('path'))} (sha256 {_code((src.get('sha256') or '')[:16])})</td>"
                    "</tr>"
                )
            chart_html = _svg_bar_chart(f"{run_name} (%) metrics", pct_bars)
            metrics_sections.append(
                f"<h3>Run {_esc(run_name)}</h3>\n"
                f"<p>Source: {_code(mpath.relative_to(ws.root).as_posix())} "
                f"(sha256 {_code(m_sha)})</p>\n"
                f"{chart_html}\n"
                "<table><thead><tr><th>Metric</th><th>Value</th><th>Rule</th><th>Result</th><th>Source</th></tr></thead>"
                f"<tbody>{''.join(trows)}</tbody></table>"
            )

    between_html = "<p>No between-project metrics recorded.</p>"
    between_path = ws.metrics_dir / "between.json"
    if between_path.exists():
        bdata = json.loads(between_path.read_text(encoding="utf-8"))
        b_sha = sha256_file(between_path)
        b_rows: list[str] = []
        for label, st in sorted((bdata.get("results") or {}).items()):
            b_rows.append(
                "<tr>"
                f"<td>{_code(label)}</td>"
                f"<td>{_esc(st.get('R2'))}</td>"
                f"<td>{_esc(st.get('pseudo_F'))}</td>"
                f"<td>{_esc(st.get('p_value'))}</td>"
                f"<td>{_esc(st.get('permutations'))}</td>"
                f"<td>{_esc(bdata.get('seed'))}</td>"
                "</tr>"
            )
        strat = bdata.get("stratified") or {}
        strat_html = ""
        if isinstance(strat, dict) and strat.get("terms"):
            s_rows = "".join(
                "<tr>"
                f"<td>{_code(t.get('term'))}</td>"
                f"<td>{_esc(t.get('df'))}</td>"
                f"<td>{_esc(t.get('R2'))}</td>"
                f"<td>{_esc(t.get('pseudo_F'))}</td>"
                f"<td>{_esc(t.get('p_value'))}</td>"
                "</tr>"
                for t in strat["terms"]
            )
            strat_html = (
                f"<h3>Stratified sequential PERMANOVA (strata: {_code(strat.get('strata_col'))})</h3>\n"
                "<table><thead><tr><th>Term</th><th>df</th><th>R2</th><th>pseudo-F</th><th>p</th></tr></thead>"
                f"<tbody>{s_rows}</tbody></table>"
            )
        between_html = (
            f"<p>Source: {_code(between_path.relative_to(ws.root).as_posix())} "
            f"(sha256 {_code(b_sha)})</p>\n"
            "<table><thead><tr><th>Factor</th><th>R2</th><th>pseudo-F</th><th>p</th><th>Permutations</th><th>Seed</th></tr></thead>"
            f"<tbody>{''.join(b_rows)}</tbody></table>\n{strat_html}"
        )

    human_entries = [e for e in entries if e.get("actor") == "human"]
    decision_rows: list[str] = []
    for e in human_entries:
        d = e.get("data") or {}
        literal_text = d.get("text") if e.get("event") == "decision" else d.get("justification")
        decision_rows.append(
            "<tr>"
            f"<td>{_esc(e.get('ts'))}</td>"
            f"<td>{_code(e.get('event'))}</td>"
            f"<td>{_code(d.get('run'))}</td>"
            f"<td>{_esc(e.get('user'))}</td>"
            f"<td><pre>{_esc(literal_text)}</pre></td>"
            f"<td>{_code((e.get('hash') or '')[:16])}</td>"
            "</tr>"
        )
    decisions_html = (
        "<p>No human decisions recorded.</p>"
        if not decision_rows
        else "<table><thead><tr><th>Timestamp</th><th>Event</th><th>Run</th><th>User</th><th>Literal text</th><th>Ledger hash</th></tr></thead>"
        f"<tbody>{''.join(decision_rows)}</tbody></table>"
    )

    qzv_items = _collect_qzv(ws)
    qzv_rows = "".join(
        f"<tr><td>{_code(q['rel'])}</td><td>{_esc(q['bytes'])}</td><td>{_code(q['sha256'])}</td></tr>"
        for q in qzv_items
    )
    qzv_html = (
        "<p>No .qzv artifacts found in workspace.</p>"
        if not qzv_rows
        else '<p>Open local files in <a href="https://view.qiime2.org">QIIME 2 View (view.qiime2.org)</a>.</p>'
        "<table><thead><tr><th>Path</th><th>Bytes</th><th>sha256</th></tr></thead>"
        f"<tbody>{qzv_rows}</tbody></table>"
    )

    bioinfo_sections, bioinfo_count = _render_bioinfo_sections(ws, known_runs)
    bioinfo_html = (
        "\n".join(bioinfo_sections)
        if bioinfo_sections
        else "<p>No bioinformatics analyses recorded.</p>"
    )

    title = ws.meta.get("title") or ws.name
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="generated-at" content="{_esc(ts)}">
<title>AmpliSentinel Report: {_esc(title)}</title>
<style>
body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem auto; max-width: 1080px; color: #1a202c; line-height: 1.5; }}
h1, h2, h3 {{ color: #1a365d; }}
table {{ border-collapse: collapse; width: 100%; margin: 1rem 0 1.5rem; font-size: 0.92rem; }}
th, td {{ border: 1px solid #cbd5e0; padding: 0.45rem 0.6rem; text-align: left; vertical-align: top; }}
th {{ background: #edf2f7; }}
code, pre {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.86rem; background: #f7fafc; padding: 0.1rem 0.25rem; }}
pre {{ margin: 0; white-space: pre-wrap; }}
svg {{ display: block; margin: 0.75rem 0 1rem; max-width: 100%; height: auto; }}
</style>
</head>
<body>
<h1>AmpliSentinel Report: {_esc(title)}</h1>
<p>Workspace: {_code(ws.name)} | Generated at: {_code(ts)}</p>
<p>Ledger verify: {_code('OK' if verify.ok else 'BROKEN')} ({verify.entries} entries) |
Ledger source: {_code(ws.ledger.path.relative_to(ws.root).as_posix() if ws.ledger.path.exists() else '')}
(sha256 {_code(ledger_sha or 'missing')})</p>

<h2>1. Run states</h2>
{state_chart}
<table>
<thead><tr><th>Run</th><th>State</th><th>Source</th></tr></thead>
<tbody>{state_rows}</tbody>
</table>

<h2>2. Run metrics</h2>
{''.join(metrics_sections) if metrics_sections else '<p>No run metrics recorded.</p>'}

<h2>3. Between-project metrics (PERMANOVA)</h2>
{between_html}

<h2>4. Human decisions (actor: human, verbatim)</h2>
{decisions_html}

<h2>5. QIIME 2 visualizations (.qzv)</h2>
{qzv_html}

<h2>6. Bioinformatics analyses</h2>
{bioinfo_html}
</body>
</html>
"""
    return doc, {
        "workspace": ws.name,
        "generated_at": ts,
        "runs": len(states),
        "decisions": len(human_entries),
        "qzv_count": len(qzv_items),
        "bioinfo_count": bioinfo_count,
        "ledger_entries": verify.entries,
        "ledger_ok": verify.ok,
    }


def generate_report(
    ws: Workspace,
    *,
    out_path: Path | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Generate and atomically write `.amplisentinel/report.html` (or `out_path`)."""
    target = out_path or (ws.home / "report.html")
    html_text, meta = render_report_html(ws, generated_at=generated_at)
    digest = write_text_atomic(target, html_text)
    return {
        **meta,
        "output": {"path": str(target), "sha256": digest},
    }
