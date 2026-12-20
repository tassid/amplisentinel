"""Stage 11 + Bioinformatics Suite: deterministic static HTML report (`amplisentinel report`).

Generated strictly from `.amplisentinel/ledger.jsonl`, `.amplisentinel/state.json`,
`.amplisentinel/metrics/*.json`, `.amplisentinel/metrics/*.tsv`, `.amplisentinel/refdb.json`,
and `.qzv` files inside the workspace. Every number cites its source file and sha256.
Human entries (`actor == "human"`) are copied literally. No AI-generated or interpretive
text appears anywhere in the HTML, and no external scripts or network resources are used.
"""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any

from .common import sha256_file, utc_iso, write_text_atomic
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
        f'<line x1="{sx(0.0):.1f}" y1="{pad_t - 4}" x2="{sx(0.0):.1f}" y2="{height - pad_b}" '
        'stroke="#718096" stroke-dasharray="4,3" stroke-width="1"/>',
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
    cycles_info = qdata.get("cycles_table") or {}
    cpath_str = cycles_info.get("path")
    cpath = Path(cpath_str) if cpath_str else (ws.metrics_dir / f"qc_profile_{run}_cycles.tsv")
    if not cpath.is_file():
        return ""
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
        y_max=42.0,
        ref_lines=[(20.0, "Q20"), (30.0, "Q30")],
    )


def _read_pcoa_svg(ws: Workspace, metric: str, bdata: dict[str, Any]) -> str:
    pcoa_info = bdata.get("pcoa_table") or {}
    ppath_str = pcoa_info.get("path")
    ppath = Path(ppath_str) if ppath_str else (ws.metrics_dir / f"beta_{metric}_pcoa.tsv")
    if not ppath.is_file():
        return ""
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
        cat_tbl = (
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
            f"<td>{_esc(st.get('q30_drop_cycle'))}</td>"
            f"<td>{_esc(st.get('q25_drop_cycle'))}</td>"
            f"<td>{_esc(st.get('q20_drop_cycle'))}</td></tr>"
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
            "<th>Q30 drop</th><th>Q25 drop</th><th>Q20 drop</th></tr></thead>"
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
            f"<td>{_esc(c.get('theils_u'))}</td><td>{_esc(c.get('nmi'))}</td>"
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
            f"<td>{_esc(p.get('overlap_bp'))}</td><td>{_esc(p.get('jaccard'))}</td>"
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
        rank_order = ["Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species"]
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
            f"<td>{_esc(d.get('taxa_kept'))}</td>"
            f"<td>{_esc(d.get('samples'))}</td>"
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
            f"<td>{_esc(pw.get('p_value'))}</td><td>{_esc(pw.get('q_value_bh'))}</td></tr>"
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
        sections.append(
            f"<h3>Differential abundance ({_esc(d.get('prefix') or dapath.stem)})</h3>\n"
            f"{_source_line(ws, dapath, sha)}\n"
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
            f"<tbody>{me_rows}</tbody></table>"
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
            ref_lines=[(0.8, "0.80")],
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
            f"<tbody>{disc_rows}</tbody></table>"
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
            f"<tbody>{res_rows}</tbody></table>"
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
