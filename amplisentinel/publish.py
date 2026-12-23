"""Stage 6: publish verified run outputs and safely clean local raw files.

`amplisentinel publish <RUN>`:
  Uploads `.qza`, `.qzv`, metrics, logs, the files of results/ that match
  `pipeline.publish` in runs.yaml, and the run's ledger slice to
  `gdrive_rw:<workspace>/<RUN>/`, logs the run in MLflow (including Git commit
  and ledger head hash), checks remote MD5s after upload, and transitions
  `MEASURED -> PUBLISHED`. When the workspace is inside a DVC repository, the
  list of published files goes to `published/<RUN>.json` and is registered in
  DVC. Without a DVC repository that step does not run, and the result says so.

`amplisentinel clean <RUN>`:
  Runs strictly in `PUBLISHED`, re-checks remote MD5s against the published
  manifest before touching disk, deletes `runs/<RUN>/fastq/` and
  `runs/<RUN>/work/`, records every deleted file with its hash in the ledger,
  and transitions `PUBLISHED -> CLEANED`. Links are removed without touching the
  file they point to, so the researcher's own files (`samplesheet`) stay.
  Refused, with nothing deleted, when `fastq/` holds a file that `fetch` did not
  verify (no other copy of it is known) or when a result is only a link to a
  file in the folders that would be deleted.
"""

from __future__ import annotations

import json
import shutil
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

from . import reconcile
from .common import (
    log_mlflow_run,
    md5_file,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .ext import Runner, ToolError, call, subprocess_runner, tool_version
from .ledger import git_commit
from .locks import one_command_per_run
from .run import pipeline_of, settings
from .workspace import Workspace

DRIVE_RW_REMOTE = "gdrive_rw"
CLEANED_FOLDERS = ("fastq", "work")


class PublishRefused(Exception):
    """Publish could not start. The run state did not change."""


class CleanRefused(Exception):
    """Clean was refused. No local files were deleted, unless the message counts files already deleted."""


def _collect_artifacts(
    ws: Workspace, run: str, slice_path: Path, patterns: tuple[str, ...] = ()
) -> list[tuple[Path, str]]:
    run_dir = ws.root / "runs" / run
    items: list[tuple[Path, str]] = []
    seen: set[Path] = set()

    def add(path: Path, rel: str) -> None:
        rp = path.resolve()
        if path.exists() and path.is_file() and rp not in seen:
            seen.add(rp)
            items.append((path, rel.replace("\\", "/")))

    for pattern in ("*.qza", "*.qzv"):
        if run_dir.exists():
            for p in sorted(run_dir.rglob(pattern)):
                rel = p.relative_to(run_dir).as_posix()
                add(p, f"artifacts/{rel}")

    metrics_path = ws.metrics_dir / f"{run}.json"
    add(metrics_path, f"metrics/{run}.json")
    add(ws.metrics_dir / f"{run}_output_files.tsv", f"metrics/{run}_output_files.tsv")

    results = run_dir / "results"
    if patterns and results.exists():
        for p in sorted(results.rglob("*")):
            rel = p.relative_to(results).as_posix()
            if p.is_file() and any(fnmatchcase(rel, pattern) for pattern in patterns):
                add(p, f"artifacts/results/{rel}")

    for folder in ("ampliseq", "pipeline"):
        files_dir = run_dir / folder
        if files_dir.exists():
            for p in sorted(files_dir.rglob("*")):
                if p.is_file():
                    add(p, f"logs/{folder}/{p.relative_to(files_dir).as_posix()}")

    logs_dir = ws.home / "logs"
    if logs_dir.exists():
        for p in sorted(logs_dir.iterdir()):
            if p.is_file():
                add(p, f"logs/ext/{p.name}")

    add(slice_path, "ledger_slice.jsonl")
    return items


def _results_not_sent(ws: Workspace, run: str, items: list[tuple[Path, str]]) -> int:
    """How many files of `results/` are not among the files to send. They stay on this computer."""
    results = ws.root / "runs" / run / "results"
    if not results.exists():
        return 0
    sent = {path.resolve() for path, _ in items}
    return sum(1 for p in results.rglob("*") if p.is_file() and p.resolve() not in sent)


def _write_ledger_slice(ws: Workspace, run: str, dest: Path) -> str:
    entries = [e for e in ws.ledger.entries() if (e.get("data") or {}).get("run") == run]
    text = "".join(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n" for e in entries)
    return write_text_atomic(dest, text)


def _list_remote_md5(ws: Workspace, run: str, remote_root: str, runner: Runner) -> dict[str, str]:
    rec = call(
        ws,
        ["rclone", "lsjson", "--hash", "--recursive", remote_root],
        version_argv=["rclone", "version"],
        runner=runner,
        context={"run": run},
    )
    files = reconcile.parse_listing(rec.stdout)
    out: dict[str, str] = {}
    for f in files:
        key = (f.path or f.name).replace("\\", "/").lstrip("/")
        if f.md5:
            out[key] = f.md5.lower()
    return out


def _dvc_in_use(ws: Workspace, runner: Runner) -> bool:
    """True inside a DVC repository that has a place to push to, False outside any DVC repository."""
    if not any((folder / ".dvc").is_dir() for folder in (ws.root, *ws.root.parents)):
        return False
    if tool_version(["dvc", "version"], runner) is None:
        raise PublishRefused("a pasta é um repositório DVC e o programa dvc não foi encontrado; nada foi enviado")
    if runner(["dvc", "--cd", str(ws.root), "remote", "default"]).returncode != 0:
        raise PublishRefused("o repositório DVC não tem destino padrão (`dvc remote default`); nada foi enviado")
    return True


@one_command_per_run(PublishRefused)
def publish_run(
    ws: Workspace,
    run: str,
    *,
    runner: Runner = subprocess_runner,
) -> dict[str, Any]:
    """Upload outputs to gdrive_rw, register in DVC and MLflow, and verify remote MD5s."""
    runs = ws.runs()
    if run not in runs:
        raise PublishRefused(f"corrida desconhecida neste workspace: {run}")
    rc = runs[run]

    current = ws.state.get(run)
    if current == "BLOCKED":
        raise PublishRefused(
            f"{run} está em BLOCKED; sair de BLOCKED exige `amplisentinel move {run} MEASURED -j`"
        )
    if current != "MEASURED":
        raise PublishRefused(f"{run} está em {current}; publish só roda em MEASURED")
    # Checked before the upload, so that a missing program or setting does not leave a copy sent and the run in BLOCKED.
    if tool_version(["rclone", "version"], runner) is None:
        raise PublishRefused("programa não encontrado neste computador: rclone; nada foi enviado")
    with_dvc = _dvc_in_use(ws, runner)

    run_dir = ws.root / "runs" / run
    publish_dir = run_dir / "publish"
    publish_dir.mkdir(parents=True, exist_ok=True)
    slice_path = publish_dir / "ledger_slice.jsonl"
    slice_sha = _write_ledger_slice(ws, run, slice_path)

    items = _collect_artifacts(ws, run, slice_path, rc.pipeline.publish)
    if not items:
        raise PublishRefused(f"corrida {run}: nenhum artefato para publicar")
    not_sent = _results_not_sent(ws, run, items)

    remote_root = f"{DRIVE_RW_REMOTE}:{ws.name}/{run}"
    staged: list[dict[str, Any]] = []
    for local_path, rel in items:
        staged.append(
            {
                "rel_path": rel,
                "local_path": str(local_path),
                "bytes": local_path.stat().st_size,
                "md5": md5_file(local_path),
                "sha256": sha256_file(local_path),
            }
        )

    manifest_path = run_dir / "publish_manifest.json"
    ctx = {"run": run, "stage": "publish"}

    try:
        for entry in staged:
            call(
                ws,
                ["rclone", "copyto", entry["local_path"], f"{remote_root}/{entry['rel_path']}"],
                version_argv=["rclone", "version"],
                runner=runner,
                context=ctx,
            )
        remote_md5 = _list_remote_md5(ws, run, remote_root, runner)
    except ToolError as exc:
        ws.state.move(run, "BLOCKED")
        return {
            "run": run,
            "state": "BLOCKED",
            "reason": str(exc),
            "error_log": exc.log,
        }

    mismatches: list[dict[str, Any]] = []
    for entry in staged:
        got = remote_md5.get(entry["rel_path"])
        entry["remote_md5"] = got
        entry["equal"] = got == entry["md5"]
        if not entry["equal"]:
            mismatches.append(
                {
                    "rel_path": entry["rel_path"],
                    "expected_md5": entry["md5"],
                    "remote_md5": got,
                }
            )

    if mismatches:
        manifest = {
            "run": run,
            "generated_at": utc_iso(),
            "remote_root": remote_root,
            "result": "BLOCKED",
            "files": staged,
            "mismatches": mismatches,
        }
        m_sha = write_json_atomic(manifest_path, manifest)
        ws.ledger.append(
            "error",
            {"run": run, "stage": "publish", "reason": "hash remoto divergente", "mismatches": mismatches},
        )
        ws.state.move(run, "BLOCKED")
        return {
            "run": run,
            "state": "BLOCKED",
            "mismatches": mismatches,
            "manifest": {"path": str(manifest_path), "sha256": m_sha},
        }

    dvc_info = None
    if with_dvc:
        # Not in runs/, which is usually ignored by git: DVC refuses a .dvc file that git ignores.
        rel = f"published/{run}.json"
        bundle_index = ws.root / rel
        bundle_index.parent.mkdir(parents=True, exist_ok=True)
        bundle_sha = write_json_atomic(bundle_index, {"run": run, "remote_root": remote_root, "files": staged})
        try:
            for args in (["add", rel], ["push", f"{rel}.dvc"]):
                call(
                    ws,
                    ["dvc", "--cd", str(ws.root), *args],
                    version_argv=["dvc", "version"],
                    runner=runner,
                    context=ctx,
                )
        except ToolError as exc:
            ws.state.move(run, "BLOCKED")
            return {
                "run": run,
                "state": "BLOCKED",
                "reason": str(exc),
                "error_log": exc.log,
            }
        dvc_file = ws.root / f"{rel}.dvc"
        dvc_info = {
            "bundle": {"path": str(bundle_index), "sha256": bundle_sha},
            "dvc_file": {"path": str(dvc_file), "sha256": sha256_file(dvc_file)} if dvc_file.exists() else None,
        }

    metrics_path = ws.metrics_dir / f"{run}.json"
    numeric_metrics: dict[str, float] = {}
    if metrics_path.exists():
        m_data = json.loads(metrics_path.read_text(encoding="utf-8"))
        for k, v in (m_data.get("values") or {}).items():
            if isinstance(v, dict) and isinstance(v.get("value"), (int, float)):
                numeric_metrics[k.replace(".", "_")] = float(v["value"])

    pipeline_name, release = pipeline_of(rc, settings(ws))
    head_entries = ws.ledger.entries()
    ledger_head = head_entries[-1]["hash"] if head_entries else ("0" * 64)
    mlflow_info = log_mlflow_run(
        ws,
        run_name=f"{run}-published",
        params={
            "run": run,
            "region": rc.region or "",
            **(
                {"ampliseq_release": release}
                if rc.pipeline.is_ampliseq
                else {"pipeline": pipeline_name, "pipeline_release": release}
            ),
            "git_commit": git_commit(ws.root) or "unknown",
            "ledger_head": ledger_head,
            "ledger_slice_sha256": slice_sha,
        },
        metrics=numeric_metrics,
        tags={"run": run, "stage": "publish", "git_commit": git_commit(ws.root) or "unknown", "ledger_head": ledger_head},
        artifacts=[p for p in (metrics_path, slice_path) if p.exists()],
    )

    manifest = {
        "run": run,
        "generated_at": utc_iso(),
        "remote_root": remote_root,
        "result": "PUBLISHED",
        "ledger_slice": {"path": str(slice_path), "sha256": slice_sha},
        "dvc": dvc_info,
        "mlflow": mlflow_info,
        "files": staged,
        "results_not_sent": not_sent,
    }
    m_sha = write_json_atomic(manifest_path, manifest)
    ws.ledger.append(
        "published",
        {
            "run": run,
            "remote_root": remote_root,
            "files": len(staged),
            "results_not_sent": not_sent,
            "manifest": {"path": str(manifest_path), "sha256": m_sha},
            "dvc": dvc_info,
            "mlflow": mlflow_info,
        },
    )
    ws.state.move(run, "PUBLISHED")
    return {
        "run": run,
        "state": "PUBLISHED",
        "files": len(staged),
        "results_not_sent": not_sent,
        "remote_root": remote_root,
        "manifest": {"path": str(manifest_path), "sha256": m_sha},
        "dvc": dvc_info,
        "mlflow": mlflow_info,
    }


def _files_to_delete(run_dir: Path) -> tuple[list[dict[str, Any]], int]:
    """Every file in fastq/ and work/ with its hashes, and the number of links (their targets are kept)."""
    files: list[dict[str, Any]] = []
    links = 0
    for name in CLEANED_FOLDERS:
        for p in sorted((run_dir / name).rglob("*")):
            if p.is_symlink():
                links += 1
            elif p.is_file():
                files.append(
                    {"path": str(p), "bytes": p.stat().st_size, "md5": md5_file(p), "sha256": sha256_file(p)}
                )
    return files, links


def _without_known_copy(run_dir: Path, files: list[dict[str, Any]]) -> list[str]:
    """Files that `fetch` did not download or verify against the public archive, so no other copy is known."""
    manifest_path = run_dir / "fetch_manifest.json"
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))["files"] if manifest_path.exists() else []
    own = {Path(e["location"]).resolve() for e in entries if e.get("source") == "samplesheet"}
    # A file that was already in the folder has a public copy only when it equals the one ENA lists.
    public = {
        e["file"]: e.get("md5_expected" if e.get("source") == "local" else "md5_obtained")
        for e in entries
        if e.get("source") != "samplesheet"
    }
    fastq_dir = run_dir / "fastq"
    out = []
    for f in files:
        path = Path(f["path"])
        if path.resolve() in own:
            out.append(f["path"])
        elif path.is_relative_to(fastq_dir):
            name = path.relative_to(fastq_dir).as_posix()
            if public.get(name) != f["md5"] and name.removesuffix(".part") not in public.keys() - {name}:
                out.append(f["path"])
    return out


def _results_that_are_links(run_dir: Path) -> list[str]:
    """Links outside fastq/ and work/ whose file is inside them."""
    doomed = [(run_dir / name).resolve() for name in CLEANED_FOLDERS]
    out = []
    for child in sorted(run_dir.iterdir()):
        if child.name in CLEANED_FOLDERS:
            continue
        for p in [child, *(child.rglob("*") if child.is_dir() and not child.is_symlink() else [])]:
            if p.is_symlink() and any(p.resolve().is_relative_to(d) for d in doomed):
                out.append(str(p))
    return out


@one_command_per_run(CleanRefused)
def clean_run(
    ws: Workspace,
    run: str,
    *,
    runner: Runner = subprocess_runner,
) -> dict[str, Any]:
    """Re-verify remote hashes and remove local FASTQ and work/ only in PUBLISHED."""
    runs = ws.runs()
    if run not in runs:
        raise CleanRefused(f"corrida desconhecida neste workspace: {run}")

    current = ws.state.get(run)
    if current != "PUBLISHED":
        raise CleanRefused(f"{run} está em {current}; clean só roda em PUBLISHED")

    run_dir = ws.root / "runs" / run
    manifest_path = run_dir / "publish_manifest.json"
    if not manifest_path.exists():
        raise CleanRefused(f"corrida {run}: falta {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("result") != "PUBLISHED" or not manifest.get("files"):
        raise CleanRefused(f"corrida {run}: publish_manifest.json não confirma publicação")

    remote_root = manifest["remote_root"]
    try:
        remote_md5 = _list_remote_md5(ws, run, remote_root, runner)
    except ToolError as exc:
        raise CleanRefused(f"falha ao conferir hashes remotos antes de apagar: {exc}") from None

    mismatches = [
        {
            "rel_path": entry["rel_path"],
            "expected_md5": entry["md5"],
            "remote_md5": remote_md5.get(entry["rel_path"]),
        }
        for entry in manifest["files"]
        if remote_md5.get(entry["rel_path"]) != entry["md5"]
    ]
    if mismatches:
        ws.ledger.append(
            "error",
            {"run": run, "stage": "clean", "reason": "hash remoto divergente", "mismatches": mismatches},
        )
        raise CleanRefused(
            f"corrida {run}: hash remoto divergente ou arquivo ausente ({len(mismatches)}); nada foi apagado"
        )

    linked = [str(run_dir / f) for f in CLEANED_FOLDERS if (run_dir / f).is_symlink()]
    if linked:
        raise CleanRefused(f"corrida {run}: {linked} aponta para outra pasta; nada foi apagado")

    results_linked = _results_that_are_links(run_dir)
    if results_linked:
        raise CleanRefused(
            f"corrida {run}: {len(results_linked)} resultados são só links para fastq/ ou work/ "
            f"(por exemplo {results_linked[0]}); nada foi apagado"
        )
    deleted, links_removed = _files_to_delete(run_dir)
    unknown = _without_known_copy(run_dir, deleted)
    if unknown:
        raise CleanRefused(
            f"corrida {run}: {len(unknown)} arquivos que o fetch não baixou nem conferiu, sem outra cópia conhecida "
            f"(por exemplo {unknown[0]}); nada foi apagado"
        )
    try:
        for folder_name in CLEANED_FOLDERS:
            if (run_dir / folder_name).exists():
                shutil.rmtree(run_dir / folder_name)
    except OSError as exc:
        gone = [f for f in deleted if not Path(f["path"]).exists()]
        ws.ledger.append(
            "error",
            {"run": run, "stage": "clean", "reason": f"{type(exc).__name__}: {exc}", "deleted_files": gone},
        )
        raise CleanRefused(
            f"corrida {run}: {type(exc).__name__}: {exc}; {len(gone)} de {len(deleted)} arquivos já apagados, "
            "listados no ledger"
        ) from None

    clean_manifest_path = run_dir / "clean_manifest.json"
    cm_sha = write_json_atomic(
        clean_manifest_path,
        {
            "run": run,
            "generated_at": utc_iso(),
            "remote_root": remote_root,
            "deleted_files": deleted,
            "links_removed": links_removed,
        },
    )
    ws.ledger.append(
        "cleaned",
        {
            "run": run,
            "deleted_count": len(deleted),
            "deleted_files": deleted,
            "links_removed": links_removed,
            "manifest": {"path": str(clean_manifest_path), "sha256": cm_sha},
        },
    )
    ws.state.move(run, "CLEANED")
    return {
        "run": run,
        "state": "CLEANED",
        "deleted_count": len(deleted),
        "manifest": {"path": str(clean_manifest_path), "sha256": cm_sha},
    }
