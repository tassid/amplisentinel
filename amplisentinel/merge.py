"""Stage 7: project-wide QIIME 2 merge, taxonomy, and Provenance Replay.

`amplisentinel merge`:
1. Requires every amplicon run to be in `PUBLISHED` or `CLEANED`. Runs of other
   pipelines are left out and listed in the manifest.
2. Checks `region` across `runs.yaml`. If regions differ and no human decision
   has been recorded with `amplisentinel decide merge "..."`, stops in `BLOCKED`
   and lists the regions by run.
3. Verifies the MD5 of the pinned taxonomy classifier against `amplisentinel.yaml`
   (`merge.classifier`: SILVA, UNITE, Greengenes2 or any other `.qza`), runs
   `qiime feature-table merge`, `qiime feature-table merge-seqs`,
   `qiime feature-classifier classify-sklearn`, and
   `qiime tools replay-supplement` in the pinned QIIME 2 container.
4. Appends `merge` to the ledger with strategy, classifier MD5, artifact hashes,
   and the `replay-supplement` archive hash.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import file_info, md5_file, sha256_file, utc_iso, write_json_atomic
from .ext import Runner, ToolError, call, subprocess_runner
from .run import ENGINES
from .runs import ConfigError
from .workspace import Workspace

MERGE_KEYS = ("qiime2_image", "classifier", "classifier_md5", "silva_classifier", "silva_md5")


class MergeRefused(Exception):
    """Merge could not start."""


def merge_settings(ws: Workspace) -> dict[str, Any]:
    """Read and validate `merge` settings from amplisentinel.yaml."""
    meta = ws.meta
    block = meta.get("merge") or {}
    if not isinstance(block, dict):
        raise ConfigError("amplisentinel.yaml: 'merge' precisa ser um mapa")
    unknown = sorted(str(k) for k in block if k not in MERGE_KEYS)
    if unknown:
        raise ConfigError(
            f"amplisentinel.yaml merge: chave desconhecida {unknown}; aceitas: {', '.join(MERGE_KEYS)}"
        )
    run_block = meta.get("run") or {}
    image = block.get("qiime2_image") or (run_block.get("qiime2_image") if isinstance(run_block, dict) else None)
    if not isinstance(image, str) or not image.strip() or "@sha256:" not in image:
        raise MergeRefused(
            "amplisentinel.yaml: falta imagem QIIME 2 travada por digest (@sha256:...) em merge.qiime2_image ou run.qiime2_image"
        )
    # silva_classifier and silva_md5 are the names used before other databases were accepted.
    old_names = block.get("silva_classifier") is not None or block.get("silva_md5") is not None
    if old_names and (block.get("classifier") is not None or block.get("classifier_md5") is not None):
        raise ConfigError(
            "amplisentinel.yaml merge: use classifier e classifier_md5, ou silva_classifier e silva_md5, não os dois pares"
        )
    path_key, md5_key = ("silva_classifier", "silva_md5") if old_names else ("classifier", "classifier_md5")
    classifier, classifier_md5 = block.get(path_key), block.get(md5_key)
    if not isinstance(classifier, str) or not classifier.strip():
        raise MergeRefused(f"amplisentinel.yaml: falta merge.{path_key}")
    if not isinstance(classifier_md5, str) or not classifier_md5.strip():
        raise MergeRefused(f"amplisentinel.yaml: falta merge.{md5_key}")
    engine = meta.get("container_engine", "docker")
    if engine not in ENGINES:
        raise ConfigError(f"amplisentinel.yaml container_engine: aceitos {', '.join(ENGINES)}")
    return {
        "qiime2_image": image.strip(),
        "classifier": classifier.strip(),
        "classifier_md5": classifier_md5.strip().lower(),
        "old_names": old_names,
        "container_engine": engine,
    }


def _find_run_artifacts(ws: Workspace, run: str) -> tuple[Path, Path]:
    q2 = ws.root / "runs" / run / "results" / "qiime2"
    table_candidates = [
        q2 / "abundance_tables" / "filtered-table.qza",
        q2 / "input" / "table.qza",
    ]
    seq_candidates = [
        q2 / "representative_sequences" / "filtered-sequences.qza",
        q2 / "input" / "rep-seqs.qza",
    ]
    table = next((p for p in table_candidates if p.exists()), None)
    seqs = next((p for p in seq_candidates if p.exists()), None)
    if table is None or seqs is None:
        raise MergeRefused(f"corrida {run}: faltam artefatos .qza de tabela/sequências em {q2}")
    return table, seqs


def _latest_merge_decision(ws: Workspace) -> str | None:
    decisions = [
        e for e in ws.ledger.entries()
        if e.get("event") == "decision"
        and e.get("actor") == "human"
        and (e.get("data") or {}).get("run") == "merge"
    ]
    if not decisions:
        return None
    text = (decisions[-1].get("data") or {}).get("text")
    return str(text) if text else None


def run_merge(ws: Workspace, *, runner: Runner = subprocess_runner) -> dict[str, Any]:
    """Merge all PUBLISHED/CLEANED amplicon runs after checking regions and the classifier MD5."""
    configured = ws.runs()
    if not configured:
        raise MergeRefused("nenhuma corrida configurada em config/runs.yaml")
    runs = {r: cfg for r, cfg in configured.items() if cfg.pipeline.is_ampliseq}
    left_out = {r: cfg.pipeline.name for r, cfg in configured.items() if r not in runs}
    if not runs:
        raise MergeRefused(f"merge une só corridas de amplicon; pipelines declarados: {left_out}")

    not_ready = {r: ws.state.get(r) for r in sorted(runs) if ws.state.get(r) not in ("PUBLISHED", "CLEANED")}
    if not_ready:
        raise MergeRefused(f"merge exige todas as corridas em PUBLISHED ou CLEANED; pendentes: {not_ready}")

    regions_by_run = {r: cfg.region for r, cfg in runs.items()}
    missing_region = sorted(r for r, reg in regions_by_run.items() if not reg)
    if missing_region:
        raise MergeRefused(f"corridas sem region em config/runs.yaml: {', '.join(missing_region)}")

    merge_dir = ws.home / "merge"
    merge_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = merge_dir / "merge_manifest.json"

    unique_regions = sorted({str(reg) for reg in regions_by_run.values()})
    strategy = _latest_merge_decision(ws)
    if len(unique_regions) > 1 and not strategy:
        manifest = {
            "workspace": ws.name,
            "generated_at": utc_iso(),
            "status": "BLOCKED",
            "reason": "regiões diferentes entre corridas",
            "regions_by_run": regions_by_run,
        }
        m_sha = write_json_atomic(manifest_path, manifest)
        ws.ledger.append(
            "error",
            {
                "run": "merge",
                "stage": "merge",
                "reason": "regiões diferentes entre corridas; registre decisão com `amplisentinel decide merge`",
                "regions_by_run": regions_by_run,
                "manifest": {"path": str(manifest_path), "sha256": m_sha},
            },
        )
        return {
            "status": "BLOCKED",
            "regions_by_run": regions_by_run,
            "strategy": None,
            "manifest": {"path": str(manifest_path), "sha256": m_sha},
        }

    cfg = merge_settings(ws)
    classifier_path = Path(cfg["classifier"])
    if not classifier_path.is_absolute():
        classifier_path = (ws.root / classifier_path).resolve()
    if not classifier_path.exists():
        ws.ledger.append(
            "error",
            {"run": "merge", "stage": "merge", "reason": f"classificador não encontrado: {classifier_path}"},
        )
        return {"status": "BLOCKED", "reason": f"classificador não encontrado: {classifier_path}", "regions_by_run": regions_by_run}

    got_md5 = md5_file(classifier_path)
    if got_md5 != cfg["classifier_md5"]:
        ws.ledger.append(
            "error",
            {
                "run": "merge",
                "stage": "merge",
                "reason": "MD5 do classificador diferente do configurado",
                "expected_md5": cfg["classifier_md5"],
                "obtained_md5": got_md5,
            },
        )
        return {
            "status": "BLOCKED",
            "reason": f"MD5 do classificador ({got_md5}) difere do esperado ({cfg['classifier_md5']})",
            "regions_by_run": regions_by_run,
        }

    tables: list[Path] = []
    seqs: list[Path] = []
    for r in sorted(runs):
        t, s = _find_run_artifacts(ws, r)
        tables.append(t)
        seqs.append(s)

    merged_table = merge_dir / "merged-table.qza"
    merged_seqs = merge_dir / "merged-rep-seqs.qza"
    merged_tax = merge_dir / "merged-taxonomy.qza"
    replay_zip = merge_dir / "replay-supplement.zip"

    engine = cfg["container_engine"]
    image = cfg["qiime2_image"]
    mounts = ["-v", f"{ws.root}:{ws.root}"]
    if not classifier_path.is_relative_to(ws.root.resolve()):
        mounts.extend(["-v", f"{classifier_path.parent}:{classifier_path.parent}:ro"])
    base = [engine, "run", "--rm", *mounts, image]

    cmd_tables = [*base, "qiime", "feature-table", "merge"]
    for t in tables:
        cmd_tables.extend(["--i-tables", str(t)])
    cmd_tables.extend(["--o-merged-table", str(merged_table)])

    cmd_seqs = [*base, "qiime", "feature-table", "merge-seqs"]
    for s in seqs:
        cmd_seqs.extend(["--i-data", str(s)])
    cmd_seqs.extend(["--o-merged-data", str(merged_seqs)])

    cmd_tax = [
        *base,
        "qiime", "feature-classifier", "classify-sklearn",
        "--i-classifier", str(classifier_path),
        "--i-reads", str(merged_seqs),
        "--o-classification", str(merged_tax),
    ]
    cmd_replay = [
        *base,
        "qiime", "tools", "replay-supplement",
        "--i-in-fp", str(merged_table),
        "--i-in-fp", str(merged_seqs),
        "--i-in-fp", str(merged_tax),
        "--o-out-fp", str(replay_zip),
    ]

    ctx = {"run": "merge", "stage": "merge"}
    try:
        for cmd in (cmd_tables, cmd_seqs, cmd_tax, cmd_replay):
            call(ws, cmd, version_argv=[engine, "--version"], runner=runner, context=ctx)
    except ToolError as exc:
        return {
            "status": "BLOCKED",
            "reason": str(exc),
            "error_log": exc.log,
            "regions_by_run": regions_by_run,
        }

    artifacts = {
        "merged_table": file_info(merged_table),
        "merged_rep_seqs": file_info(merged_seqs),
        "merged_taxonomy": file_info(merged_tax),
        "replay_supplement": file_info(replay_zip),
    }
    classifier = {"path": str(classifier_path), "md5": got_md5, "sha256": sha256_file(classifier_path)}
    # A workspace with the old key names keeps the field its older ledger entries have.
    classifier_fields = {"classifier": classifier, **({"silva_classifier": classifier} if cfg["old_names"] else {})}
    manifest = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "status": "COMPLETED",
        "runs": sorted(runs),
        "runs_left_out": left_out,
        "regions_by_run": regions_by_run,
        "strategy": strategy,
        "qiime2_image": image,
        **classifier_fields,
        "artifacts": {k: v for k, v in artifacts.items() if v is not None},
    }
    m_sha = write_json_atomic(manifest_path, manifest)

    ws.ledger.append(
        "merge",
        {
            "run": "merge",
            "runs": sorted(runs),
            "runs_left_out": left_out,
            "regions_by_run": regions_by_run,
            "strategy": strategy,
            "qiime2_image": image,
            **classifier_fields,
            "artifacts": manifest["artifacts"],
            "manifest": {"path": str(manifest_path), "sha256": m_sha},
        },
    )
    return {
        "status": "COMPLETED",
        "runs": sorted(runs),
        "runs_left_out": left_out,
        "regions_by_run": regions_by_run,
        "strategy": strategy,
        "artifacts": manifest["artifacts"],
        "manifest": {"path": str(manifest_path), "sha256": m_sha},
    }
