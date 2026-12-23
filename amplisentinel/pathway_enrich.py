"""Functional pathway enrichment and biogeochemical guild profiling (`amplisentinel pathway-enrich`).

Supports deterministic Over-Representation Analysis (ORA: exact one-sided
hypergeometric test + odds ratio + BH FDR) and rank-based enrichment
(two-sided Mann-Whitney U + rank-biserial effect size + BH FDR + leading-edge
features) over:
- Curated built-in microbial KEGG Orthology (KO) guild libraries:
  `kegg_nitrogen`, `kegg_sulfur`, `kegg_carbon`, `kegg_scfa`,
  `kegg_plastic_degradation`, or `all_builtin`.
- Researcher-supplied MSigDB `.gmt` files (`--gmt`) or tabular gene-set TSVs
  (`--gene-sets` with columns `pathway_id`, `pathway_name`, `feature_id`).

Data only: reports exact overlap counts, fold enrichment, odds ratios, test
statistics, raw p-values, BH q-values, and leading-edge IDs. Never declares
pathways biologically enriched, activated, or suppressed.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .batch_audit import _bh_fdr
from .choices import PATHWAY_ENRICH_ENRICH_MODES as ENRICH_MODES
from .common import (
    input_file_error_message,
    read_labeled_tsv,
    require_finite,
    round_p,
    safe_prefix,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .workspace import Workspace

BUILTIN_LIBRARIES: dict[str, dict[str, tuple[str, list[str]]]] = {
    "kegg_nitrogen": {
        "N_FIXATION": ("Nitrogen fixation (nifHDK)", ["K02588", "K02586", "K02591", "K00531", "K22896"]),
        "N_NITRIFICATION": ("Nitrification (amoABC/hao/nxrAB)", ["K10944", "K10945", "K10946", "K10535", "K00370", "K00371"]),
        "N_DENITRIFICATION": ("Denitrification (narGH/napA/nirKS/norBC/nosZ)", ["K00370", "K00371", "K02567", "K00368", "K15864", "K04561", "K02305", "K00376"]),
        "N_DNRA": ("Dissimilatory nitrate reduction to ammonium (nrfAH/nirBD)", ["K03385", "K15876", "K00362", "K00363"]),
        "N_ANAMMOX": ("Anaerobic ammonium oxidation (hzsA/hdh)", ["K20932", "K20933", "K20934", "K20935"]),
    },
    "kegg_sulfur": {
        "S_ASSIMILATORY": ("Assimilatory sulfate reduction (sat/cysCHI)", ["K00958", "K00860", "K00390", "K00381", "K00380"]),
        "S_DISSIMILATORY": ("Dissimilatory sulfate reduction (dsrAB/aprAB)", ["K11180", "K11181", "K00394", "K00395"]),
        "S_SOX_OXIDATION": ("Thiosulfate oxidation SOX system (soxABCXYZ)", ["K17222", "K17223", "K17224", "K17225", "K17226", "K17227"]),
    },
    "kegg_carbon": {
        "C_METHANOGENESIS": ("Methanogenesis (mcrABG/mtrA/fwdA)", ["K00399", "K00401", "K00402", "K00577", "K00200"]),
        "C_METHANOTROPHY": ("Methanotrophy (pmoA/mmoX/mxaF)", ["K10944", "K16157", "K14028"]),
        "C_CALVIN_CBB": ("Calvin-Benson-Bassham CO2 fixation (rbcLS/prkB)", ["K01601", "K01602", "K00855"]),
        "C_WOOD_LJUNGDAHL": ("Wood-Ljungdahl reductive acetyl-CoA (acsAB/fhs)", ["K00198", "K14138", "K01938", "K00194"]),
    },
    "kegg_scfa": {
        "SCFA_BUTYRATE": ("Butyrate synthesis (buk/ptb/but/bcd/hbd)", ["K00929", "K00634", "K01034", "K01035", "K00248", "K00074"]),
        "SCFA_PROPIONATE": ("Propionate synthesis (mmdA/mutA/pct/pduP)", ["K01847", "K01848", "K01026", "K13922"]),
        "SCFA_ACETATE": ("Acetate synthesis (ackA/pta/acs)", ["K00925", "K13788", "K01895"]),
    },
    "kegg_plastic_degradation": {
        "PLASTIC_ALKANE_OX": ("Alkane / polyethylene oxidation (alkB/ladA/almA/cyp153)", ["K00496", "K20938", "K15778", "K14338"]),
        "PLASTIC_ESTER_AROMATIC": ("Esterase / PET / phthalate aromatic cleavage", ["K01066", "K01046", "K00448", "K00449", "K03381", "K05549", "K18074", "K18068"]),
        "PLASTIC_OXIDASE": ("Multicopper oxidase / catalase-peroxidase / DyP", ["K05909", "K03782", "K15733"]),
    },
}
BUILTIN_NAMES = (*sorted(BUILTIN_LIBRARIES.keys()), "all_builtin")


class PathwayEnrichRefused(Exception):
    """Pathway enrichment audit could not start."""


def _normalize_fid(token: str) -> str:
    txt = str(token).strip()
    if txt.lower().startswith("ko:"):
        txt = txt[3:].strip()
    return txt


def _load_gene_sets(
    *,
    library: str | None,
    gmt_path: Path | None,
    gene_sets_tsv: Path | None,
) -> tuple[dict[str, tuple[str, set[str]]], dict[str, Any]]:
    sets: dict[str, tuple[str, set[str]]] = {}
    sources: dict[str, Any] = {"library": library, "gmt": None, "gene_sets_tsv": None}

    if library:
        if library not in BUILTIN_NAMES:
            raise PathwayEnrichRefused(
                f"biblioteca desconhecida: {library}; aceitas: {', '.join(BUILTIN_NAMES)}"
            )
        chosen = sorted(BUILTIN_LIBRARIES.keys()) if library == "all_builtin" else [library]
        for lib_name in chosen:
            for pid, (pname, members) in BUILTIN_LIBRARIES[lib_name].items():
                sets[pid] = (pname, {_normalize_fid(m) for m in members})

    if gmt_path is not None:
        if not gmt_path.is_file():
            raise PathwayEnrichRefused(f"arquivo GMT não encontrado: {gmt_path}")
        sources["gmt"] = {"path": str(gmt_path), "sha256": sha256_file(gmt_path)}
        try:
            gmt_text = gmt_path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise PathwayEnrichRefused(input_file_error_message(gmt_path, exc)) from None
        for line in gmt_text.splitlines():
            parts = [p.strip() for p in line.split("\t")]  # the description can be empty; it still has its column
            if len(parts) < 3 or not parts[0]:
                continue
            pid, desc = parts[0], parts[1]
            members = {_normalize_fid(m) for m in parts[2:] if m}
            if members:
                sets[pid] = (desc or pid, members)

    if gene_sets_tsv is not None:
        if not gene_sets_tsv.is_file():
            raise PathwayEnrichRefused(f"arquivo gene-sets TSV não encontrado: {gene_sets_tsv}")
        sources["gene_sets_tsv"] = {"path": str(gene_sets_tsv), "sha256": sha256_file(gene_sets_tsv)}
        try:
            with gene_sets_tsv.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh, delimiter="\t")
                cols = {c.strip().lower() for c in (reader.fieldnames or [])}
                if not {"pathway_id", "feature_id"}.issubset(cols):
                    raise PathwayEnrichRefused(
                        "gene-sets TSV precisa das colunas 'pathway_id' e 'feature_id' (opcional 'pathway_name')"
                    )
                grouped: dict[str, tuple[str, set[str]]] = {}
                for row in reader:
                    norm = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
                    pid = norm["pathway_id"]
                    fid = _normalize_fid(norm["feature_id"])
                    pname = norm.get("pathway_name") or pid
                    if pid and fid:
                        if pid not in grouped:
                            grouped[pid] = (pname, set())
                        grouped[pid][1].add(fid)
                sets.update(grouped)
        except UnicodeDecodeError as exc:
            raise PathwayEnrichRefused(input_file_error_message(gene_sets_tsv, exc)) from None

    if not sets:
        raise PathwayEnrichRefused("nenhum conjunto de genes carregado (informe --library, --gmt ou --gene-sets)")
    return sets, sources


def run_pathway_enrich(
    ws: Workspace,
    stats_path: Path,
    *,
    mode: str = "both",
    feature_col: str | None = None,
    score_col: str | None = None,
    q_col: str | None = None,
    q_threshold: float = 0.05,
    min_abs_score: float = 0.0,
    library: str | None = "all_builtin",
    gmt_path: Path | None = None,
    gene_sets_tsv: Path | None = None,
    min_set_size: int = 2,
    prefix: str = "pathway_enrich",
) -> dict[str, Any]:
    """Run ORA and/or rank-based functional pathway enrichment audit."""
    prefix = safe_prefix(prefix, PathwayEnrichRefused)
    require_finite(PathwayEnrichRefused, q_threshold=q_threshold, min_abs_score=min_abs_score)
    if mode not in ENRICH_MODES:
        raise PathwayEnrichRefused(f"mode inválido: {mode}; aceitos: {', '.join(ENRICH_MODES)}")
    if not stats_path.is_file():
        raise PathwayEnrichRefused(f"arquivo de estatísticas de features não encontrado: {stats_path}")
    if not (0.0 < q_threshold <= 1.0):
        raise PathwayEnrichRefused("q_threshold precisa estar em (0, 1]")
    if min_set_size < 1:
        raise PathwayEnrichRefused("min_set_size precisa ser >= 1")

    gene_sets, set_sources = _load_gene_sets(library=library, gmt_path=gmt_path, gene_sets_tsv=gene_sets_tsv)

    df = read_labeled_tsv(stats_path, PathwayEnrichRefused)
    if df.empty:
        raise PathwayEnrichRefused("arquivo de estatísticas vazio")

    fcol = feature_col or next(
        (c for c in ("feature_id", "feature", "taxon", "ko", "gene", "id") if c in df.columns),
        df.columns[0],
    )
    if fcol not in df.columns:
        raise PathwayEnrichRefused(f"coluna de feature não encontrada: {fcol}")

    scol = score_col or next(
        (c for c in ("lfc", "log2fc", "effect", "score", "statistic", "stat") if c in df.columns),
        None,
    )
    qcol = q_col or next(
        (c for c in ("q_value", "qval", "padj", "fdr", "p_value", "pval") if c in df.columns),
        None,
    )

    if mode in ("rank", "both") and scol is None:
        raise PathwayEnrichRefused(f"mode={mode} exige --score-col (coluna numérica de escore/efeito)")
    if mode in ("ora", "both") and qcol is None:
        raise PathwayEnrichRefused(f"mode={mode} exige --q-col (coluna numérica de q-valor/p-valor)")
    if scol is not None and scol not in df.columns:
        raise PathwayEnrichRefused(f"coluna score_col ausente: {scol}")
    if qcol is not None and qcol not in df.columns:
        raise PathwayEnrichRefused(f"coluna q_col ausente: {qcol}")

    # Deduplicate by normalized feature_id (deterministic first-seen order)
    fids_raw = [_normalize_fid(v) for v in df[fcol].tolist()]
    scores_num = pd.to_numeric(df[scol], errors="coerce").to_numpy(dtype=float) if scol else None
    qs_num = pd.to_numeric(df[qcol], errors="coerce").to_numpy(dtype=float) if qcol else None

    universe_order: list[str] = []
    score_map: dict[str, float] = {}
    q_map: dict[str, float] = {}
    seen: set[str] = set()
    for i, fid in enumerate(fids_raw):
        if not fid or fid in seen:
            continue
        seen.add(fid)
        universe_order.append(fid)
        if scores_num is not None and math.isfinite(float(scores_num[i])):
            score_map[fid] = float(scores_num[i])
        if qs_num is not None and math.isfinite(float(qs_num[i])):
            q_map[fid] = float(qs_num[i])

    universe = set(universe_order)
    n_universe = len(universe)
    if n_universe < 2:
        raise PathwayEnrichRefused(f"universo insuficiente de features: {n_universe}")

    # Selected features for ORA. A feature without a q value was not tested, so it could not be selected
    # and does not count in the background either.
    ora_universe = set(q_map)
    ora_selected: set[str] = set()
    if mode in ("ora", "both"):
        for fid in universe_order:
            qv = q_map.get(fid)
            sv = score_map.get(fid)
            if (
                qv is not None
                and qv <= q_threshold
                and (min_abs_score <= 0.0 or (sv is not None and abs(sv) >= min_abs_score))
            ):
                ora_selected.add(fid)

    # Evaluate each pathway
    rows: list[dict[str, Any]] = []
    p_ora_list: list[float | None] = []
    p_rank_list: list[float | None] = []
    all_set_members: set[str] = set()

    for pid in sorted(gene_sets.keys()):
        pname, raw_members = gene_sets[pid]
        all_set_members.update(raw_members)
        in_univ = sorted(raw_members & universe)
        k_in_univ = len(in_univ)
        if k_in_univ < min_set_size:
            continue

        row: dict[str, Any] = {
            "pathway_id": pid,
            "pathway_name": pname,
            "set_size_defined": len(raw_members),
            "set_size_in_universe": k_in_univ,
        }

        if mode in ("ora", "both"):
            hits = sorted(set(in_univ) & ora_selected)
            k_hit = len(hits)
            k_ora = len(raw_members & ora_universe)
            n_sel = len(ora_selected)
            # Hypergeometric survival P(X >= k_hit)
            if n_sel > 0:
                p_ora = float(stats.hypergeom.sf(k_hit - 1, len(ora_universe), k_ora, n_sel)) if k_hit > 0 else 1.0
                expected = float(n_sel * k_ora) / float(len(ora_universe))
                fold_enr = (float(k_hit) / expected) if expected > 0.0 else 0.0
                # 2x2 odds ratio
                a = k_hit
                b = k_ora - k_hit
                c = n_sel - k_hit
                d = max(0, len(ora_universe) - a - b - c)
                odds = (a * d) / float(b * c) if (b * c) > 0 else (float("inf") if (a * d) > 0 else 0.0)
            else:
                p_ora = 1.0
                fold_enr = 0.0
                odds = 0.0
            p_ora_list.append(p_ora)
            row["ora_set_size_tested"] = k_ora
            row["ora_hits"] = k_hit
            row["ora_selected_total"] = n_sel
            row["ora_fold_enrichment"] = round(fold_enr, 6)
            row["ora_odds_ratio"] = "inf" if isinstance(odds, float) and math.isinf(odds) else round(float(odds), 6)
            row["ora_p_value"] = round_p(p_ora, 8)
            row["ora_hit_features"] = ",".join(hits)
        else:
            p_ora_list.append(None)

        if mode in ("rank", "both"):
            in_scores = np.array([score_map[f] for f in in_univ if f in score_map], dtype=float)
            out_scores = np.array([score_map[f] for f in universe_order if (f not in raw_members) and (f in score_map)], dtype=float)
            if len(in_scores) >= min_set_size and len(out_scores) >= 1:
                u_stat, p_mwu = stats.mannwhitneyu(in_scores, out_scores, alternative="two-sided")
                # Rank-biserial correlation in [-1, 1]: positive means pathway scores higher than background
                n1, n2 = float(len(in_scores)), float(len(out_scores))
                rbc = (2.0 * float(u_stat)) / (n1 * n2) - 1.0
                direction = "positive" if rbc >= 0.0 else "negative"
                ranked_members = sorted(
                    [(f, score_map[f]) for f in in_univ if f in score_map],
                    key=lambda x: -x[1] if rbc >= 0.0 else x[1],
                )
                leading_edge = [f for f, _ in ranked_members[:10]]
                p_rank_list.append(float(p_mwu))
                row["rank_n_in"] = len(in_scores)
                row["rank_mean_score_in"] = round(float(np.mean(in_scores)), 6)
                row["rank_mean_score_out"] = round(float(np.mean(out_scores)), 6)
                row["rank_biserial_r"] = round(float(rbc), 6)
                row["rank_direction"] = direction
                row["rank_p_value"] = round_p(float(p_mwu), 8)
                row["leading_edge_features"] = ",".join(leading_edge)
            else:
                p_rank_list.append(None)
                row["rank_n_in"] = len(in_scores)
                row["rank_mean_score_in"] = None
                row["rank_mean_score_out"] = None
                row["rank_biserial_r"] = None
                row["rank_direction"] = None
                row["rank_p_value"] = None
                row["leading_edge_features"] = ""
        else:
            p_rank_list.append(None)

        rows.append(row)

    if not rows:
        raise PathwayEnrichRefused(
            f"nenhuma via teve >= {min_set_size} features em comum com o arquivo de entrada"
        )

    q_ora_list = _bh_fdr(p_ora_list)
    q_rank_list = _bh_fdr(p_rank_list)
    for i, r in enumerate(rows):
        if mode in ("ora", "both"):
            r["ora_q_value"] = q_ora_list[i]
        if mode in ("rank", "both"):
            r["rank_q_value"] = q_rank_list[i]

    # Sort deterministically by best available p-value
    def _sort_key(r: dict[str, Any]) -> tuple[float, str]:
        pvals = [
            float(r[k])
            for k in ("ora_p_value", "rank_p_value")
            if r.get(k) is not None and math.isfinite(float(r[k]))
        ]
        return (min(pvals) if pvals else 1.0, str(r["pathway_id"]))

    rows.sort(key=_sort_key)

    out_dir = ws.metrics_dir / "pathway_enrich"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_tsv = out_dir / f"{prefix}_results.tsv"
    res_sha = write_text_atomic(res_tsv, pd.DataFrame(rows).to_csv(sep="\t", index=False))

    mapped_features = len(universe & all_set_members)
    ora_below = sum(1 for r in rows if r.get("ora_q_value") is not None and float(r["ora_q_value"]) <= q_threshold)
    rank_below = sum(1 for r in rows if r.get("rank_q_value") is not None and float(r["rank_q_value"]) <= q_threshold)

    payload: dict[str, Any] = {
        "generated_at": utc_iso(),
        "prefix": prefix,
        "mode": mode,
        "stats_table": {"path": str(stats_path), "sha256": sha256_file(stats_path)},
        "feature_col": fcol,
        "score_col": scol,
        "q_col": qcol,
        "q_threshold": float(q_threshold),
        "min_abs_score": float(min_abs_score),
        "min_set_size": int(min_set_size),
        "gene_set_sources": set_sources,
        "universe_features_count": n_universe,
        "universe_mapped_to_any_set": mapped_features,
        "ora_background_features_count": len(ora_universe) if mode in ("ora", "both") else None,
        "features_without_q_value": n_universe - len(q_map) if mode in ("ora", "both") else None,
        "features_without_score": n_universe - len(score_map) if mode in ("rank", "both") else None,
        "ora_selected_features_count": len(ora_selected) if mode in ("ora", "both") else None,
        "pathways_defined": len(gene_sets),
        "pathways_tested": len(rows),
        "ora_pathways_q_le_threshold": ora_below if mode in ("ora", "both") else None,
        "rank_pathways_q_le_threshold": rank_below if mode in ("rank", "both") else None,
        "results": rows,
        "artifacts": {
            "results_tsv": {"path": str(res_tsv), "sha256": res_sha},
        },
    }

    metrics_path = ws.metrics_dir / f"{prefix}.json"
    metrics_sha = write_json_atomic(metrics_path, payload)

    ws.ledger.append(
        "pathway_enriched",
        {
            "prefix": prefix,
            "mode": mode,
            "library": library,
            "universe_features_count": n_universe,
            "pathways_tested": len(rows),
            "ora_selected_features_count": payload["ora_selected_features_count"],
            "ora_pathways_q_le_threshold": payload["ora_pathways_q_le_threshold"],
            "rank_pathways_q_le_threshold": payload["rank_pathways_q_le_threshold"],
            "stats_table": payload["stats_table"],
            "artifacts": payload["artifacts"],
            "metrics": {"path": str(metrics_path), "sha256": metrics_sha},
        },
    )

    return {
        "metrics_path": str(metrics_path),
        "metrics_sha256": metrics_sha,
        **payload,
    }
