"""Multi-region primer and amplicon coordinate compatibility analyzer.

`amplisentinel region-compat` inspects the declared regions and primers across
runs in `config/runs.yaml`, maps each amplicon onto standard E. coli 16S rRNA
coordinates (or ITS/18S marker families), computes pairwise coordinate overlaps
and Jaccard span similarity, and records the factual compatibility matrix in
`.amplisentinel/metrics/region_compat.json` and the ledger.

Numbers and coordinates only; never chooses a merge strategy for the researcher.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

from .common import sha256_file, utc_iso, write_json_atomic, write_text_atomic
from .workspace import Workspace

# Approximate E. coli 16S rRNA coordinates (start, end) for standard amplicon regions.
REGION_COORDS: dict[str, dict[str, Any]] = {
    "V1-V2": {"marker": "16S", "start": 27, "end": 338},
    "V1-V3": {"marker": "16S", "start": 27, "end": 534},
    "V3": {"marker": "16S", "start": 341, "end": 534},
    "V3-V4": {"marker": "16S", "start": 341, "end": 805},
    "V3-V5": {"marker": "16S", "start": 341, "end": 926},
    "V4": {"marker": "16S", "start": 515, "end": 806},
    "V4-V5": {"marker": "16S", "start": 515, "end": 926},
    "V5-V7": {"marker": "16S", "start": 799, "end": 1193},
    "V6-V8": {"marker": "16S", "start": 968, "end": 1401},
    "V7-V9": {"marker": "16S", "start": 1114, "end": 1492},
    "V1-V9": {"marker": "16S", "start": 27, "end": 1492},
    "FULL-16S": {"marker": "16S", "start": 27, "end": 1492},
    "ITS1": {"marker": "ITS1", "start": None, "end": None},
    "ITS2": {"marker": "ITS2", "start": None, "end": None},
    "ITS": {"marker": "ITS", "start": None, "end": None},
    "18S": {"marker": "18S", "start": None, "end": None},
    "18S-V4": {"marker": "18S", "start": None, "end": None},
    "18S-V9": {"marker": "18S", "start": None, "end": None},
}


class RegionCompatRefused(Exception):
    """Region compatibility check could not start."""


def _normalize_region(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.strip().upper().replace(" ", "").replace("_", "-")
    cleaned = cleaned.removeprefix("16S-")
    return cleaned


def _norm_primer(seq: str | None) -> str | None:
    if not seq:
        return None
    return seq.strip().upper().replace(" ", "")


def _classify_pair(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    ma, mb = a["marker"], b["marker"]
    ra, rb = a["region_norm"], b["region_norm"]
    pa = (a["primer_forward"], a["primer_reverse"])
    pb = (b["primer_forward"], b["primer_reverse"])
    same_primers = all(pa) and pa == pb
    same_region = (ra is not None) and (ra == rb)

    overlap_start: int | None = None
    overlap_end: int | None = None
    overlap_bp: int | None = None
    jaccard_span: float | None = None

    if (
        ma is not None
        and ma == mb
        and a["coord_start"] is not None
        and a["coord_end"] is not None
        and b["coord_start"] is not None
        and b["coord_end"] is not None
    ):
        os_ = max(a["coord_start"], b["coord_start"])
        oe_ = min(a["coord_end"], b["coord_end"])
        ov = max(0, oe_ - os_)
        union_bp = max(a["coord_end"], b["coord_end"]) - min(a["coord_start"], b["coord_start"])
        overlap_start = os_ if ov > 0 else None
        overlap_end = oe_ if ov > 0 else None
        overlap_bp = ov
        jaccard_span = round(ov / union_bp, 4) if union_bp > 0 else 0.0

    if ma is None or mb is None:
        compat_class = "unknown_coordinates"
    elif ma != mb:
        compat_class = "incompatible_markers"
    elif same_region and same_primers:
        compat_class = "exact_asv_compatible"
    elif same_region:
        compat_class = "same_region_different_primers"
    elif overlap_bp is not None and overlap_bp >= 150:
        compat_class = "trim_overlap_possible"
    else:
        compat_class = "genus_or_phylogeny_only"

    return {
        "run_a": a["run"],
        "run_b": b["run"],
        "region_a": a["region"],
        "region_b": b["region"],
        "marker_a": ma,
        "marker_b": mb,
        "same_region": same_region,
        "same_primers": same_primers,
        "overlap_start": overlap_start,
        "overlap_end": overlap_end,
        "overlap_bp": overlap_bp,
        "jaccard_span": jaccard_span,
        "compatibility_class": compat_class,
    }


def run_region_compat(
    ws: Workspace,
    *,
    run_names: list[str] | None = None,
) -> dict[str, Any]:
    """Analyze region/primer compatibility across configured runs and log to ledger."""
    all_runs = ws.runs()
    if not all_runs:
        raise RegionCompatRefused("nenhuma corrida configurada em config/runs.yaml")

    if run_names is not None:
        missing = [r for r in run_names if r not in all_runs]
        if missing:
            raise RegionCompatRefused(f"corridas desconhecidas em config/runs.yaml: {missing}")
        selected = run_names
    else:
        selected = sorted(r for r, cfg in all_runs.items() if cfg.pipeline.is_ampliseq)
        if not selected:
            raise RegionCompatRefused("nenhuma corrida de amplicon em config/runs.yaml")

    run_profiles: list[dict[str, Any]] = []
    for rname in selected:
        rc = all_runs[rname]
        rnorm = _normalize_region(rc.region)
        info = REGION_COORDS.get(rnorm or "")
        run_profiles.append(
            {
                "run": rname,
                "region": rc.region,
                "region_norm": rnorm,
                "marker": info["marker"] if info else None,
                "coord_start": info["start"] if info else None,
                "coord_end": info["end"] if info else None,
                "amplicon_span_bp": (
                    (info["end"] - info["start"]) if info and info["start"] is not None else None
                ),
                "primer_forward": _norm_primer(rc.primers.forward),
                "primer_reverse": _norm_primer(rc.primers.reverse),
                "accessions": rc.accessions,
            }
        )

    pairs = [_classify_pair(a, b) for a, b in combinations(run_profiles, 2)]

    # Global 16S intersection across all runs that have coordinates
    with_coords = [r for r in run_profiles if r["coord_start"] is not None and r["coord_end"] is not None]
    global_intersection: dict[str, Any] | None = None
    if with_coords:
        g_start = max(r["coord_start"] for r in with_coords)
        g_end = min(r["coord_end"] for r in with_coords)
        g_bp = max(0, g_end - g_start)
        global_intersection = {
            "runs_with_coordinates": len(with_coords),
            "start": g_start if g_bp > 0 else None,
            "end": g_end if g_bp > 0 else None,
            "overlap_bp": g_bp,
        }

    distinct_markers = sorted({r["marker"] for r in run_profiles if r["marker"]})
    distinct_regions = sorted({r["region_norm"] for r in run_profiles if r["region_norm"]})
    missing_region = [r["run"] for r in run_profiles if not r["region"]]
    missing_primers = [r["run"] for r in run_profiles if not (r["primer_forward"] and r["primer_reverse"])]

    class_counts: dict[str, int] = {}
    for p in pairs:
        cls = p["compatibility_class"]
        class_counts[cls] = class_counts.get(cls, 0) + 1

    tsv_lines = [
        "run_a\trun_b\tregion_a\tregion_b\tmarker_a\tmarker_b\tsame_region\tsame_primers\toverlap_bp\tjaccard_span\tcompatibility_class"
    ]
    for p in pairs:
        tsv_lines.append(
            f"{p['run_a']}\t{p['run_b']}\t{p['region_a'] or ''}\t{p['region_b'] or ''}\t"
            f"{p['marker_a'] or ''}\t{p['marker_b'] or ''}\t{p['same_region']}\t{p['same_primers']}\t"
            f"{'' if p['overlap_bp'] is None else p['overlap_bp']}\t"
            f"{'' if p['jaccard_span'] is None else p['jaccard_span']}\t{p['compatibility_class']}"
        )
    pairs_path = ws.metrics_dir / "region_compat_pairs.tsv"
    pairs_sha = write_text_atomic(pairs_path, "\n".join(tsv_lines) + "\n")

    source = {"path": str(ws.runs_file), "sha256": sha256_file(ws.runs_file)}
    out_path = ws.metrics_dir / "region_compat.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "source": source,
        "runs_checked": len(run_profiles),
        "distinct_markers": distinct_markers,
        "distinct_regions": distinct_regions,
        "runs_missing_region": missing_region,
        "runs_missing_primers": missing_primers,
        "global_16s_intersection": global_intersection,
        "pair_counts_by_class": class_counts,
        "pairs_table": {"path": str(pairs_path), "sha256": pairs_sha},
        "runs": run_profiles,
        "pairs": pairs,
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "region_compat_analyzed",
        {
            "run": "region_compat",
            "runs_checked": len(run_profiles),
            "distinct_markers": distinct_markers,
            "distinct_regions": distinct_regions,
            "global_16s_intersection": global_intersection,
            "pair_counts_by_class": class_counts,
            "source": source,
            "pairs_table": payload["pairs_table"],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {
        "output": {"path": str(out_path), "sha256": out_sha},
        "pairs_table": payload["pairs_table"],
        **{k: payload[k] for k in (
            "runs_checked",
            "distinct_markers",
            "distinct_regions",
            "runs_missing_region",
            "runs_missing_primers",
            "global_16s_intersection",
            "pair_counts_by_class",
            "runs",
            "pairs",
        )},
    }
