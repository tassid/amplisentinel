"""Biological ML leakage, class-balance, provenance, and SHAP stability auditor.

`amplisentinel ml-audit` inspects leave-one-project-out (LOPO) cross-validation
folds, training/export provenance manifests, and SHAP value tables to report:
- Sample-level leakage (train/test sample overlap per fold).
- Study/project-level leakage (whether any test study appears in train).
- Fold coverage and per-fold class balance / imbalance ratios.
- Provenance consistency (`source_qza_uuid` across export, folds, and train;
  `folds_sha256` hash verification).
- Cross-study SHAP biomarker stability (pairwise Spearman rank correlation and
  top-K Jaccard overlap of mean `|SHAP|` feature rankings across studies).

Numbers and audit findings only; never claims a model generalizes well or poorly.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .between import _is_missing_series
from .common import (
    input_file_error_message,
    read_labeled_tsv,
    read_metadata,
    refuse_duplicate_ids,
    sha256_file,
    utc_iso,
    write_json_atomic,
)
from .workspace import Workspace


class MlAuditRefused(Exception):
    """ML audit could not start."""


def _class_balance_metrics(counts: dict[str, Any]) -> dict[str, Any]:
    nums = [int(v) for v in counts.values() if int(v) > 0]
    if not nums:
        return {"classes": 0, "total": 0, "min_class": 0, "max_class": 0, "imbalance_ratio": None}
    return {
        "classes": len(nums),
        "total": sum(nums),
        "min_class": min(nums),
        "max_class": max(nums),
        "imbalance_ratio": round(max(nums) / min(nums), 4) if min(nums) > 0 else None,
    }


def _read_json_file(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc:
        raise MlAuditRefused(input_file_error_message(path, exc)) from None
    except json.JSONDecodeError as exc:
        raise MlAuditRefused(f"JSON malformado ({exc}): {path}") from None
    if not isinstance(data, dict):
        raise MlAuditRefused(f"JSON precisa ser um objeto: {path}")
    return data


def _audit_shap_stability(
    shap_path: Path,
    *,
    metadata_path: Path | None,
    study_col: str,
    top_k: int,
) -> dict[str, Any]:
    df = read_labeled_tsv(shap_path, MlAuditRefused, index=True)
    if df.empty or df.shape[1] == 0:
        return {"available": False, "reason": "shap_values.tsv vazio"}
    df.index = df.index.astype(str)
    num = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    abs_mean = num.abs().mean(axis=0).sort_values(ascending=False)
    total_mass = float(abs_mean.sum())
    k = min(top_k, len(abs_mean))
    top_feats = [
        {"feature": str(f), "mean_abs_shap": round(float(v), 6)}
        for f, v in abs_mean.iloc[:k].items()
    ]
    top_share = round(float(abs_mean.iloc[:k].sum() / total_mass), 6) if total_mass > 1e-15 else 0.0

    cross_study: dict[str, Any] = {"evaluated": False}
    if metadata_path is not None and metadata_path.exists():
        meta = read_metadata(metadata_path, MlAuditRefused)
        if not meta.empty:
            id_col = next((c for c in ("sample", "ID", "sample_id", "sample-id") if c in meta.columns), meta.columns[0])
            refuse_duplicate_ids(meta[id_col], MlAuditRefused)
            if study_col in meta.columns:
                meta[id_col] = meta[id_col].astype(str)
                meta = meta.set_index(id_col)
                # A sample with an empty study cell belongs to no study.
                meta = meta[~_is_missing_series(meta[study_col])]
                common = [s for s in num.index if s in meta.index]
                if len(common) >= 4:
                    studies = sorted(meta.loc[common, study_col].astype(str).unique().tolist())
                    if len(studies) >= 2:
                        study_ranks: dict[str, pd.Series] = {}
                        study_topk: dict[str, set[str]] = {}
                        for st in studies:
                            s_ids = [s for s in common if str(meta.loc[s, study_col]) == st]
                            vec = num.loc[s_ids].abs().mean(axis=0)
                            study_ranks[st] = vec
                            study_topk[st] = set(vec.sort_values(ascending=False).index[:k].tolist())
                        pairs: list[dict[str, Any]] = []
                        for s1, s2 in combinations(studies, 2):
                            v1 = study_ranks[s1].to_numpy(dtype=float)
                            v2 = study_ranks[s2].to_numpy(dtype=float)
                            if len(v1) >= 2 and np.std(v1) > 0 and np.std(v2) > 0:
                                rho = float(stats.spearmanr(v1, v2).statistic)
                            else:
                                rho = 0.0
                            inter = len(study_topk[s1] & study_topk[s2])
                            union = len(study_topk[s1] | study_topk[s2])
                            jacc = inter / union if union > 0 else 1.0
                            pairs.append(
                                {
                                    "study_a": s1,
                                    "study_b": s2,
                                    "spearman_rho": round(rho, 6),
                                    f"top_{k}_jaccard": round(jacc, 6),
                                }
                            )
                        cross_study = {
                            "evaluated": True,
                            "studies": studies,
                            "top_k": k,
                            "mean_spearman_rho": round(float(np.mean([p["spearman_rho"] for p in pairs])), 6),
                            f"mean_top_{k}_jaccard": round(float(np.mean([p[f"top_{k}_jaccard"] for p in pairs])), 6),
                            "pairwise": pairs,
                        }

    return {
        "available": True,
        "source": {"path": str(shap_path), "sha256": sha256_file(shap_path)},
        "samples": int(num.shape[0]),
        "features": int(num.shape[1]),
        "top_k": k,
        "top_k_shap_mass_share": top_share,
        "top_features": top_feats,
        "cross_study_stability": cross_study,
    }


def run_ml_audit(
    ws: Workspace,
    *,
    folds_path: Path | None = None,
    metadata_path: Path | None = None,
    shap_path: Path | None = None,
    study_col: str = "study",
    top_k: int = 10,
) -> dict[str, Any]:
    """Audit LOPO ML folds, provenance hashes, and SHAP stability."""
    ml_dir = ws.home / "ml"
    f_path = folds_path if folds_path is not None else (ml_dir / "folds.json")
    if not f_path.exists():
        raise MlAuditRefused(f"arquivo de folds não encontrado: {f_path}")

    folds_data = _read_json_file(f_path)
    fold_list = folds_data.get("folds") or []
    if not fold_list:
        raise MlAuditRefused("folds.json não contém folds")

    sources: dict[str, Any] = {
        "folds": {"path": str(f_path), "sha256": sha256_file(f_path)},
    }

    meta_study_map: dict[str, str] = {}
    if metadata_path is not None:
        if not metadata_path.exists():
            raise MlAuditRefused(f"arquivo de metadados não encontrado: {metadata_path}")
        mdf = read_metadata(metadata_path, MlAuditRefused)
        if mdf.empty:
            raise MlAuditRefused(f"arquivo vazio: {metadata_path}")
        id_col = next((c for c in ("sample", "ID", "sample_id", "sample-id") if c in mdf.columns), mdf.columns[0])
        refuse_duplicate_ids(mdf[id_col], MlAuditRefused)
        if study_col not in mdf.columns:
            raise MlAuditRefused(f"coluna '{study_col}' ausente nos metadados")
        meta_study_map = {str(r[id_col]): str(r[study_col]) for _, r in mdf.iterrows()}
        sources["metadata"] = {"path": str(metadata_path), "sha256": sha256_file(metadata_path)}

    fold_audits: list[dict[str, Any]] = []
    sample_leakage_folds = 0
    study_leakage_folds = 0
    single_class_test_folds = 0
    seen_test_projects: list[str] = []

    for f in fold_list:
        train_ids = {str(x) for x in (f.get("train_samples") or [])}
        test_ids = {str(x) for x in (f.get("test_samples") or [])}
        sample_overlap = sorted(train_ids & test_ids)
        if sample_overlap:
            sample_leakage_folds += 1

        study_overlap: list[str] = []
        if meta_study_map:
            tr_studies = {meta_study_map[s] for s in train_ids if s in meta_study_map}
            te_studies = {meta_study_map[s] for s in test_ids if s in meta_study_map}
            study_overlap = sorted(tr_studies & te_studies)
            if study_overlap:
                study_leakage_folds += 1

        train_bal = _class_balance_metrics(f.get("train_class_counts") or {})
        test_bal = _class_balance_metrics(f.get("test_class_counts") or {})
        if test_bal["classes"] < 2:
            single_class_test_folds += 1

        tp = str(f.get("test_project", ""))
        seen_test_projects.append(tp)
        fold_audits.append(
            {
                "fold": f.get("fold"),
                "test_project": tp,
                "train_size": len(train_ids),
                "test_size": len(test_ids),
                "sample_overlap_count": len(sample_overlap),
                "sample_overlap": sample_overlap[:20],
                "study_overlap_count": len(study_overlap),
                "study_overlap": study_overlap,
                "train_balance": train_bal,
                "test_balance": test_bal,
            }
        )

    dup_test_projects = sorted({p for p in seen_test_projects if seen_test_projects.count(p) > 1})

    # Provenance consistency checks across export_manifest.json, folds.json, and train_manifest.json
    provenance: dict[str, Any] = {
        "folds_qza_uuid": folds_data.get("source_qza_uuid"),
        "folds_sha256_actual": sources["folds"]["sha256"],
        "export_manifest_present": False,
        "train_manifest_present": False,
        "qza_uuid_consistent": True,
        "train_folds_sha256_match": None,
    }
    uuids = {folds_data.get("source_qza_uuid")} if folds_data.get("source_qza_uuid") else set()
    export_man = ml_dir / "export_manifest.json"
    if export_man.exists():
        provenance["export_manifest_present"] = True
        ed = _read_json_file(export_man)
        euuid = (ed.get("source_qza") or {}).get("uuid")
        provenance["export_qza_uuid"] = euuid
        if euuid:
            uuids.add(euuid)
        sources["export_manifest"] = {"path": str(export_man), "sha256": sha256_file(export_man)}

    train_man = ml_dir / "train_manifest.json"
    if train_man.exists():
        provenance["train_manifest_present"] = True
        td = _read_json_file(train_man)
        tuuid = td.get("source_qza_uuid")
        provenance["train_qza_uuid"] = tuuid
        if tuuid:
            uuids.add(tuuid)
        if td.get("folds_sha256"):
            provenance["train_folds_sha256_match"] = td["folds_sha256"] == sources["folds"]["sha256"]
        sources["train_manifest"] = {"path": str(train_man), "sha256": sha256_file(train_man)}

    provenance["qza_uuid_consistent"] = len(uuids) <= 1

    eff_shap = shap_path if shap_path is not None else (ml_dir / "shap_values.tsv")
    if eff_shap.exists():
        shap_audit = _audit_shap_stability(
            eff_shap, metadata_path=metadata_path, study_col=study_col, top_k=top_k
        )
        if shap_audit.get("available"):
            sources["shap_values"] = shap_audit["source"]
    else:
        shap_audit = {"available": False, "reason": f"arquivo não encontrado: {eff_shap}"}

    out_path = ws.metrics_dir / "ml_audit.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "n_folds": len(fold_audits),
        "sample_leakage_folds": sample_leakage_folds,
        "study_leakage_folds": study_leakage_folds,
        "single_class_test_folds": single_class_test_folds,
        "duplicate_test_projects": dup_test_projects,
        "zero_leakage": (sample_leakage_folds == 0 and study_leakage_folds == 0 and len(dup_test_projects) == 0),
        "provenance": provenance,
        "shap_stability": shap_audit,
        "folds": fold_audits,
        "sources": sources,
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "ml_audited",
        {
            "run": "ml_audit",
            "n_folds": len(fold_audits),
            "sample_leakage_folds": sample_leakage_folds,
            "study_leakage_folds": study_leakage_folds,
            "single_class_test_folds": single_class_test_folds,
            "zero_leakage": payload["zero_leakage"],
            "qza_uuid_consistent": provenance["qza_uuid_consistent"],
            "train_folds_sha256_match": provenance["train_folds_sha256_match"],
            "sources": sources,
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {"output": {"path": str(out_path), "sha256": out_sha}, **payload}
