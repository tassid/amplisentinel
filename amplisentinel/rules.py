"""Validation for researcher-authored rules in config/rules.yaml.

An empty rules.yaml file is valid and yields raw numbers only (`no_rule`).
Unknown groups or keys are refused with the accepted list. AmpliSentinel never
invents or adjusts rule thresholds.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

from .runs import ConfigError

METRIC_GROUPS: dict[str, tuple[str, ...]] = {
    "dada2": (
        "filtered_pct_min",
        "filtered_pct_max",
        "merged_pct_min",
        "merged_pct_max",
        "nonchim_pct_min",
        "nonchim_pct_max",
        "chimera_pct_min",
        "chimera_pct_max",
    ),
    "primers": (
        "found_pct_min",
        "found_pct_max",
    ),
    "depth": (
        "reads_per_sample_min",
        "reads_per_sample_max",
        "reads_per_sample_median_min",
        "reads_per_sample_median_max",
    ),
    "asv": (
        "count_min",
        "count_max",
        "length_min",
        "length_max",
        "length_median_min",
        "length_median_max",
    ),
    "taxonomy": (
        "unassigned_domain_pct_min",
        "unassigned_domain_pct_max",
        "unassigned_kingdom_pct_min",
        "unassigned_kingdom_pct_max",
        "unassigned_phylum_pct_min",
        "unassigned_phylum_pct_max",
        "unassigned_class_pct_min",
        "unassigned_class_pct_max",
        "unassigned_order_pct_min",
        "unassigned_order_pct_max",
        "unassigned_family_pct_min",
        "unassigned_family_pct_max",
        "unassigned_genus_pct_min",
        "unassigned_genus_pct_max",
        "unassigned_species_pct_min",
        "unassigned_species_pct_max",
    ),
    "quality": (
        "fastqc_total_sequences_mean_min",
        "fastqc_total_sequences_mean_max",
        "fastqc_percent_gc_min",
        "fastqc_percent_gc_max",
        "fastqc_avg_sequence_length_min",
        "fastqc_avg_sequence_length_max",
    ),
    "permdisp": (
        "p_value_min",
        "f_statistic_max",
    ),
    "alpha": (
        "observed_median_min",
        "shannon_median_min",
        "simpson_median_min",
        "samples_dropped_max",
    ),
    "mags": (
        "high_quality_min",
        "completeness_median_min",
        "contamination_median_max",
        "low_quality_max",
    ),
    "functional": (
        "weighted_nsti_median_max",
        "samples_above_max_nsti_max",
    ),
    "ml_audit": (
        "sample_leakage_folds_max",
        "study_leakage_folds_max",
        "single_class_test_folds_max",
        "min_class_count_min",
    ),
    "decontam_py": (
        "flagged_pct_max",
        "biological_reads_removed_pct_median_max",
        "zero_total_controls_max",
    ),
    "batch_audit": (
        "r2_batch_max",
        "silhouette_batch_max",
        "kbet_rejection_max",
    ),
    "biomarker_eval": (
        "roc_auc_min",
        "pr_auc_min",
        "brier_score_max",
        "ece_max",
    ),
    "sensitivity": (
        "permanova_r2_range_max",
        "da_top_k_jaccard_median_min",
    ),
    "outlier_audit": (
        "samples_exceeding_mahalanobis_max",
        "samples_exceeding_2x_leverage_max",
        "zero_total_samples_max",
    ),
    "aldex": (
        "features_below_alpha_min",
        "features_below_alpha_max",
    ),
    "maaslin": (
        "associations_below_alpha_min",
        "models_non_converged_max",
    ),
    "diff_prevalence": (
        "associations_below_alpha_min",
        "models_non_converged_max",
    ),
    "varpart": (
        "total_explained_r2_adj_min",
        "residual_r2_adj_max",
    ),
    "procrustes": (
        "correlation_r_min",
        "p_value_max",
    ),
    "richness_extrap": (
        "pooled_goods_coverage_min",
        "pooled_chao1_min",
    ),
    "submission": (
        "total_issues_count_max",
        "artifact_mismatches_max",
        "fastq_checksum_mismatches_max",
    ),
}

# Groups of pipelines whose metric names are only known after they run. The key is
# the metric name of `amplisentinel show metrics <RUN>` plus _min or _max.
OPEN_GROUPS = ("output", "multiqc")
# What `measure` reads from the results of nf-core/ampliseq. The other groups are of other commands.
AMPLISEQ_GROUPS = ("dada2", "primers", "depth", "asv", "taxonomy", "quality")

DECONTAM_KEYS = ("method", "threshold", "notcontaminant_threshold")
DECONTAM_METHODS = ("auto", "frequency", "prevalence", "combined", "minimum", "either", "both")
DEBLUR_KEYS = ("trim_length",)
TOP_GROUPS = tuple(sorted([*METRIC_GROUPS.keys(), *OPEN_GROUPS, "decontam", "deblur"]))


def _check_num(val: object, where: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ConfigError(f"{where}: esperado número")
    num = float(val)
    if not math.isfinite(num):
        raise ConfigError(f"{where}: precisa ser um número finito")
    return num


def parse_rules(data: object) -> dict[str, dict[str, Any]]:
    """Validate parsed rules.yaml and return a normalized dict."""
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError("rules.yaml: a raiz precisa ser um mapa de grupos de regras")

    unknown_groups = sorted(str(k) for k in data if k not in TOP_GROUPS)
    if unknown_groups:
        raise ConfigError(
            f"rules.yaml: grupo desconhecido {unknown_groups}; aceitos: {', '.join(TOP_GROUPS)}"
        )

    out: dict[str, dict[str, Any]] = {}
    for group, body in data.items():
        if body is None:
            continue
        if not isinstance(body, dict):
            raise ConfigError(f"rules.yaml {group}: esperado um mapa")

        if group == "decontam":
            bad = sorted(str(k) for k in body if k not in DECONTAM_KEYS)
            if bad:
                raise ConfigError(
                    f"rules.yaml decontam: chave desconhecida {bad}; aceitas: {', '.join(DECONTAM_KEYS)}"
                )
            parsed: dict[str, Any] = {}
            if "method" in body and body["method"] is not None:
                m = body["method"]
                if not isinstance(m, str) or m not in DECONTAM_METHODS:
                    raise ConfigError(
                        f"rules.yaml decontam.method: aceitos {', '.join(DECONTAM_METHODS)}"
                    )
                parsed["method"] = m
            for tk in ("threshold", "notcontaminant_threshold"):
                if tk in body and body[tk] is not None:
                    v = _check_num(body[tk], f"rules.yaml decontam.{tk}")
                    if not (0.0 < v <= 1.0):
                        raise ConfigError(f"rules.yaml decontam.{tk}: esperado número entre 0 e 1")
                    parsed[tk] = v
            if parsed:
                out["decontam"] = parsed
            continue

        if group == "deblur":
            bad = sorted(str(k) for k in body if k not in DEBLUR_KEYS)
            if bad:
                raise ConfigError(
                    f"rules.yaml deblur: chave desconhecida {bad}; aceitas: {', '.join(DEBLUR_KEYS)}"
                )
            parsed = {}
            if "trim_length" in body and body["trim_length"] is not None:
                tl = body["trim_length"]
                if isinstance(tl, bool) or not isinstance(tl, int) or tl < -1:
                    raise ConfigError("rules.yaml deblur.trim_length: esperado inteiro >= -1")
                parsed["trim_length"] = tl
            if parsed:
                out["deblur"] = parsed
            continue

        if group in OPEN_GROUPS:
            wrong = sorted(str(k) for k in body if not isinstance(k, str) or not k.endswith(("_min", "_max")))
            if wrong:
                raise ConfigError(f"rules.yaml {group}: a chave precisa terminar em _min ou _max: {wrong}")
        accepted = METRIC_GROUPS.get(group, ())
        bad = sorted(str(k) for k in body if group not in OPEN_GROUPS and k not in accepted)
        if bad:
            raise ConfigError(
                f"rules.yaml {group}: chave desconhecida {bad}; aceitas: {', '.join(accepted)}"
            )
        parsed = {}
        for k, v in body.items():
            if v is not None:
                parsed[k] = _check_num(v, f"rules.yaml {group}.{k}")
        if parsed:
            out[group] = parsed
    return out


def load_rules(path: Path) -> dict[str, dict[str, Any]]:
    """Read and validate config/rules.yaml. A missing or empty file returns {}."""
    if not path.exists():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc:
        from .common import input_file_error_message

        raise ConfigError(input_file_error_message(path, exc)) from None
    except yaml.YAMLError as exc:
        raise ConfigError(f"rules.yaml não é YAML válido: {exc}") from None
    return parse_rules(data)
