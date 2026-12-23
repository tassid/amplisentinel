"""Run worker: execute one Nextflow pipeline for one verified sequencing run.

`amplisentinel run <RUN>`:

1. Reads `runs.yaml` and `runs/<RUN>/fetch_manifest.json`. Refuses before
   changing state if the run is not in `MD5_OK` or `PROCESSING`, if `region`
   or `primers` are missing, or if any FASTQ listed in the manifest is absent
   or unverified. `region` and `primers` are required only by ampliseq.
   The researcher's own files (`samplesheet`) have their MD5 computed again; a
   file that changed since `fetch` moves the run to `BLOCKED`.
2. Generates the nf-core/ampliseq 3.1.0 samplesheet (`samplesheet.tsv`) and
   parameter file (`params.yaml`) from `runs.yaml`. No scientific parameters
   (such as truncation or quality cutoffs) are suggested or filled in.
   When `run.max_cpus` / `run.max_memory_gb` are declared in amplisentinel.yaml,
   also writes `resources.config` (Nextflow `resourceLimits` and `executor`).
   A run with `pipeline` in runs.yaml uses the pipeline, release, parameters and
   samplesheet columns declared there, and its files go to `runs/<RUN>/pipeline/`
   (`runs/<RUN>/ampliseq/` for ampliseq).
3. Transitions `MD5_OK -> PROCESSING` (or resumes `PROCESSING`).
4. Captures the execution environment through `amplisentinel/ext/` and appends an
   `environment` event to the ledger before running Nextflow: Nextflow version,
   ampliseq release, `colima version`, `docker version` (or `podman`), Colima
   VM settings (`vmType`, `rosetta`), container image digests, and the sha256 of
   `conda env export --no-builds`.
5. Executes Nextflow with `-r <release>`, `-profile <docker|podman>`, `-resume`,
   `-with-trace`, `-with-report`, `-with-timeline`, and
   process events sent to `http://127.0.0.1:<port>/events?run=<RUN>&project=<KEY>`, through the
   nf-weblog plugin (Nextflow 25.10 or later) or `-with-weblog` (older versions).
6. Success keeps the run in `PROCESSING` until `amplisentinel measure` (Stage 5).
   Any Nextflow or required-tool failure transitions `PROCESSING -> BLOCKED`
   with the literal stderr saved and referenced in the ledger.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import yaml

from . import inventory as inv
from .common import log_mlflow_run, replacing, space_in_folder
from .ext import Runner, ToolError, call, make_subprocess_runner, subprocess_runner
from .locks import one_command_per_run
from .runs import AMPLISEQ, ConfigError, PipelineConfig, RunConfig
from .samplesheet import changed_since_fetch, rows_now
from .workspace import Workspace

DEFAULT_AMPLISEQ_RELEASE = "3.1.0"
DEFAULT_WEBLOG_PORT = 8765
WEBLOG_PLUGIN = "nf-weblog@1.3.0"
WEBLOG_PLUGIN_NEXTFLOW = (25, 10)  # oldest Nextflow that the plugin accepts
RUN_SETTINGS_KEYS = (
    "ampliseq_release",
    "weblog_port",
    "qiime2_image",
    "decontam_image",
    "max_cpus",
    "max_memory_gb",
)
ENGINES = ("docker", "podman")
SAMPLE_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]+$")
PAIR1_RE = re.compile(r"_1\.f(ast)?q\.gz$")
PAIR2_RE = re.compile(r"_2\.f(ast)?q\.gz$")
PLACEHOLDER_RE = re.compile(r"\{([^{}]*)\}")


class RunRefused(Exception):
    """The run did not start. The run state did not change."""


@dataclass(frozen=True)
class RunSettings:
    ampliseq_release: str
    weblog_port: int
    container_engine: str
    max_cpus: int | None = None
    max_memory_gb: int | None = None


def settings(ws: Workspace, *, weblog_port_override: int | None = None) -> RunSettings:
    """Run settings from amplisentinel.yaml. Unknown keys in `run` are refused."""
    meta = ws.meta
    block = meta.get("run") or {}
    if not isinstance(block, dict):
        raise ConfigError("amplisentinel.yaml: 'run' precisa ser um mapa")
    unknown = sorted(str(k) for k in block if k not in RUN_SETTINGS_KEYS)
    if unknown:
        raise ConfigError(
            f"amplisentinel.yaml run: chave desconhecida {unknown}; aceitas: {', '.join(RUN_SETTINGS_KEYS)}"
        )
    release = block.get("ampliseq_release", DEFAULT_AMPLISEQ_RELEASE)
    if not isinstance(release, str) or not release.strip():
        raise ConfigError("amplisentinel.yaml run.ampliseq_release: esperado texto")
    port = weblog_port_override if weblog_port_override is not None else block.get("weblog_port", DEFAULT_WEBLOG_PORT)
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ConfigError("amplisentinel.yaml run.weblog_port: esperado inteiro entre 1 e 65535")
    engine = meta.get("container_engine", "docker")
    if engine not in ENGINES:
        raise ConfigError(f"amplisentinel.yaml container_engine: aceitos {', '.join(ENGINES)}")
    limits: dict[str, int | None] = {}
    for key in ("max_cpus", "max_memory_gb"):
        value = block.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
            raise ConfigError(f"amplisentinel.yaml run.{key}: esperado inteiro maior ou igual a 1")
        limits[key] = value
    return RunSettings(release.strip(), port, engine, limits["max_cpus"], limits["max_memory_gb"])


def render_resources_config(cfg: RunSettings) -> str | None:
    """Nextflow config with the declared machine limits, or None when none is declared.

    `resourceLimits` caps what one process may request; the `executor` block caps
    the sum over processes running at the same time. Scientific parameters are
    not part of this file.
    """
    limits: list[str] = []
    executor: list[str] = []
    if cfg.max_cpus is not None:
        limits.append(f"cpus: {cfg.max_cpus}")
        executor.append(f"    cpus = {cfg.max_cpus}")
    if cfg.max_memory_gb is not None:
        limits.append(f"memory: {cfg.max_memory_gb}.GB")
        executor.append(f"    memory = {cfg.max_memory_gb}.GB")
    if not limits:
        return None
    return (
        "process {\n"
        f"    resourceLimits = [{', '.join(limits)}]\n"
        "}\n"
        "executor {\n" + "\n".join(executor) + "\n}\n"
    )


def project_key(ws: Workspace) -> str:
    """Tells the event receiver of one project from that of another on the same port."""
    return hashlib.sha256(str(ws.root).encode("utf-8")).hexdigest()[:16]


def nextflow_folders(ws: Workspace, run: str, environ: Mapping[str, str]) -> dict[str, str]:
    """Environment that gives each run its own `-resume` history.

    Nextflow keeps the history in `.nextflow` of the folder where it was started, and `-resume` takes the last
    run in it. Two runs started in one folder would then share a session: the second stops because the session
    is locked. The same run started from another folder would compute everything again.
    """
    base = environ.get("NXF_CACHE_DIR", "").strip()  # declared when the disk of the project cannot lock files
    cache = Path(base).absolute() / project_key(ws) / run if base else ws.root / "runs" / run / ".nextflow"
    return {"NXF_CACHE_DIR": str(cache), "NXF_WORK": str(ws.root / "runs" / run / "work")}


def weblog_setup(
    nextflow_version: str | None, url: str, config_path: Path, environ: Mapping[str, str]
) -> tuple[list[str], dict[str, str]]:
    """Nextflow arguments and environment variables that send process events to `url`.

    Current Nextflow versions refuse `-with-weblog` and need the nf-weblog plugin.
    The plugin is added with NXF_PLUGINS_DEFAULT, because a `plugins` block in a
    `-c` file replaces the plugins, and their versions, that the pipeline declares.
    Without internet, or with default plugins turned off, no event is sent: a
    missing plugin must not stop the analysis.
    """
    found = re.search(r"(\d+)\.(\d+)", nextflow_version or "")
    if found and (int(found[1]), int(found[2])) < WEBLOG_PLUGIN_NEXTFLOW:
        return ["-with-weblog", url], {}
    declared = environ.get("NXF_PLUGINS_DEFAULT", "").strip()
    if declared.lower() == "false" or environ.get("NXF_OFFLINE", "").strip().lower() == "true":
        return [], {}
    plugins = [p.strip() for p in declared.split(",") if p.strip() and p.strip().lower() != "true"]
    if not any(p.split("@")[0] == "nf-weblog" for p in plugins):
        plugins.append(WEBLOG_PLUGIN)
    _write_text_atomic(config_path, f"weblog {{\n    enabled = true\n    url = '{url}'\n}}\n")
    return ["-c", str(config_path)], {"NXF_PLUGINS_DEFAULT": ",".join(plugins)}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _write_text_atomic(path: Path, text: str) -> str:
    with replacing(path) as tmp:
        tmp.write_text(text, encoding="utf-8")
    return _sha256_file(path)


def _write_json_atomic(path: Path, data: dict) -> str:
    return _write_text_atomic(path, json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True))


def _pick_pair(acc: str, paths: list[Path]) -> tuple[Path, Path | None]:
    if len(paths) == 1:
        return paths[0], None
    if len(paths) == 2:
        p1 = [p for p in paths if PAIR1_RE.search(p.name)]
        p2 = [p for p in paths if PAIR2_RE.search(p.name)]
        if len(p1) == 1 and len(p2) == 1:
            return p1[0], p2[0]
        return paths[0], paths[1]
    p1 = [p for p in paths if PAIR1_RE.search(p.name)]
    p2 = [p for p in paths if PAIR2_RE.search(p.name)]
    if len(p1) == 1 and len(p2) == 1:
        return p1[0], p2[0]
    raise RunRefused(f"accession {acc}: {len(paths)} arquivos FASTQ sem par _1/_2 único")


def _load_manifest(ws: Workspace, run: str) -> dict[str, Any]:
    manifest_path = ws.root / "runs" / run / "fetch_manifest.json"
    if not manifest_path.exists():
        raise RunRefused(f"corrida {run}: falta {manifest_path}; execute `amplisentinel fetch {run}` antes")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RunRefused(f"corrida {run}: fetch_manifest.json inválido ({exc})") from None
    entries = manifest.get("files") or []
    if not isinstance(entries, list) or not entries:
        raise RunRefused(f"corrida {run}: fetch_manifest.json sem arquivos")
    return manifest


def _own_rows(ws: Workspace, run: str, samplesheet: str) -> list[dict[str, str]]:
    """Rows of the researcher's sample sheet, as checked by `fetch`."""
    manifest = _load_manifest(ws, run)
    if manifest.get("source") != "samplesheet" or not manifest.get("rows"):
        raise RunRefused(
            f"corrida {run}: runs.yaml declara samplesheet, mas o último fetch não leu uma samplesheet"
        )
    if manifest.get("problems"):
        raise RunRefused(f"corrida {run}: o último fetch terminou com problemas em fetch_manifest.json")
    return [{**row, "run": run} for row in rows_now(ws.root, samplesheet, manifest)]


def _accession_rows(ws: Workspace, run: str, rc: RunConfig) -> list[dict[str, str]]:
    """One row per accession, with the files that `fetch` checked against ENA."""
    manifest = _load_manifest(ws, run)
    if manifest.get("source") == "samplesheet":
        raise RunRefused(f"corrida {run}: runs.yaml declara accessions, mas o último fetch leu uma samplesheet")
    fastq_dir = ws.root / "runs" / run / "fastq"
    by_acc: dict[str, list[Path]] = {}
    for entry in manifest["files"]:
        acc = entry.get("accession")
        name = entry.get("file")
        if not acc or not name:
            raise RunRefused(f"corrida {run}: entrada incompleta em fetch_manifest.json")
        if entry.get("equal") is not True:
            raise RunRefused(f"corrida {run}: arquivo {name} não está verificado (equal != true)")
        fpath = (fastq_dir / name).resolve()
        if not fpath.exists():
            raise RunRefused(f"corrida {run}: FASTQ ausente no disco: {fpath}")
        by_acc.setdefault(acc, []).append(fpath)

    acc_order: list[str] = []
    if rc.accessions and (ws.root / rc.accessions).exists():
        acc_order = [a for a in inv.read_accessions(ws.root / rc.accessions) if a in by_acc]
    for acc in by_acc:
        if acc not in acc_order:
            acc_order.append(acc)

    rows: list[dict[str, str]] = []
    for acc in acc_order:
        r1, r2 = _pick_pair(acc, by_acc[acc])
        row = {"sample": acc, "fastq_1": str(r1), "run": run}
        if r2 is not None:
            row["fastq_2"] = str(r2)
        rows.append(row)
    return rows


def input_rows(ws: Workspace, run: str, rc: RunConfig) -> list[dict[str, str]]:
    return _own_rows(ws, run, rc.samplesheet) if rc.samplesheet else _accession_rows(ws, run, rc)


def _load_samplesheet_rows(ws: Workspace, run: str, rc: RunConfig) -> tuple[list[dict[str, str]], bool]:
    """Rows for ampliseq and Deblur: valid sample names, one row per sample, one layout."""
    rows: list[dict[str, str]] = []
    layouts: set[bool] = set()
    seen: set[str] = set()
    what = "sample" if rc.samplesheet else "accession"
    for row in input_rows(ws, run, rc):
        sample = row["sample"]
        if not SAMPLE_RE.match(sample):
            raise RunRefused(
                f"{what} {sample} não atende ao padrão de sample do ampliseq (^[a-zA-Z][a-zA-Z0-9_]+$)"
            )
        if sample in seen:
            raise RunRefused(f"corrida {run}: sample {sample} repetido; o ampliseq aceita uma linha por amostra")
        seen.add(sample)
        if not row.get("fastq_1"):
            raise RunRefused(f"corrida {run}: sample {sample} sem fastq_1")
        paired = bool(row.get("fastq_2"))
        layouts.add(paired)
        rows.append({k: row[k] for k in ("sample", "fastq_1", "fastq_2", "run") if row.get(k)})
    if len(layouts) != 1:
        raise RunRefused(f"corrida {run}: mistura arquivos single-end e paired-end no mesmo samplesheet")
    return rows, next(iter(layouts))


def render_columns(rows: list[dict[str, str]], pipeline: PipelineConfig) -> str:
    """Samplesheet of any pipeline, from the `columns` declared in runs.yaml.

    `{sample}`, `{fastq_1}`, `{fastq_2}`, `{run}` and `{<column>}` of the
    researcher's sample sheet are replaced; the rest is written as declared.
    """
    known = {"sample", "fastq_1", "fastq_2", "run"}.union(*(r.keys() for r in rows))
    wanted = {name for text in pipeline.columns.values() for name in PLACEHOLDER_RE.findall(text)}
    unknown = sorted(wanted - known)
    if unknown:
        raise RunRefused(
            f"pipeline.columns: campo desconhecido {unknown}; disponíveis: {', '.join(sorted(known))}"
        )
    out = io.StringIO()
    writer = csv.writer(out, delimiter="," if pipeline.sheet_format == "csv" else "\t", lineterminator="\n")
    writer.writerow(pipeline.columns)
    for row in rows:
        writer.writerow(
            [PLACEHOLDER_RE.sub(lambda m, r=row: r.get(m.group(1), ""), text) for text in pipeline.columns.values()]
        )
    return out.getvalue()


def _with_workspace(value: Any, root: Path) -> Any:
    """Replace `{workspace}` in the text values of the declared parameters."""
    if isinstance(value, str):
        return value.replace("{workspace}", str(root))
    if isinstance(value, list):
        return [_with_workspace(v, root) for v in value]
    if isinstance(value, dict):
        return {k: _with_workspace(v, root) for k, v in value.items()}
    return value


def render_samplesheet(rows: list[dict[str, str]], paired: bool) -> str:
    """Format the nf-core/ampliseq 3.1.0 TSV samplesheet."""
    cols = ["sample", "fastq_1", "fastq_2", "run"] if paired else ["sample", "fastq_1", "run"]
    lines = ["\t".join(cols)]
    for row in rows:
        lines.append("\t".join(row[c] for c in cols))
    return "\n".join(lines) + "\n"


def render_params(
    samplesheet_path: Path,
    outdir: Path,
    rc: RunConfig,
    paired: bool,
    metadata_path: Path | None,
) -> dict[str, Any]:
    """Parameters written to params.yaml for nf-core/ampliseq 3.1.0.

    The parameters declared in `pipeline.params` are added as they are.
    """
    data: dict[str, Any] = {"input": str(samplesheet_path), "outdir": str(outdir)}
    if rc.primers.forward and rc.primers.reverse:
        data["primer_fwd"] = rc.primers.forward
        data["primer_rev"] = rc.primers.reverse
    if metadata_path is not None:
        data["metadata"] = str(metadata_path)
    if not paired and "sequencing_type" not in rc.pipeline.params:
        data["sequencing_type"] = "illumina_se"
    return data


def _first_line(data: bytes) -> str | None:
    lines = [line.strip() for line in data.decode("utf-8", errors="replace").splitlines() if line.strip()]
    return lines[0] if lines else None


def parse_colima_vm(stdout: bytes) -> dict | None:
    """Extract vmType and rosetta settings from `colima list --json` output."""
    text = stdout.decode("utf-8", errors="replace").strip()
    if not text:
        return None
    items: list[dict] = []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            items = [x for x in parsed if isinstance(x, dict)]
        elif isinstance(parsed, dict):
            items = [parsed]
    except json.JSONDecodeError:
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                items.append(obj)
    if not items:
        return None

    chosen = next((i for i in items if str(i.get("status", "")).lower() == "running"), None)
    if chosen is None:
        chosen = next((i for i in items if i.get("name") == "default"), items[0])
    cfg = chosen.get("config") if isinstance(chosen.get("config"), dict) else {}
    vm_type = chosen.get("vmType") or cfg.get("vmType")

    rosetta: bool | None = None
    vm_opts = cfg.get("vmOpts") if isinstance(cfg.get("vmOpts"), dict) else {}
    vz = vm_opts.get("vz") if isinstance(vm_opts.get("vz"), dict) else {}
    vz_rosetta = vz.get("rosetta")
    if isinstance(vz_rosetta, dict) and "enabled" in vz_rosetta:
        rosetta = bool(vz_rosetta["enabled"])
    elif isinstance(vz_rosetta, bool):
        rosetta = vz_rosetta
    elif isinstance(cfg.get("rosetta"), bool):
        rosetta = cfg["rosetta"]
    elif isinstance(chosen.get("rosetta"), bool):
        rosetta = chosen["rosetta"]

    return {
        "name": chosen.get("name"),
        "status": chosen.get("status"),
        "vmType": vm_type,
        "rosetta": rosetta,
    }


def parse_inspect_images(stdout: bytes) -> list[str]:
    """Return unique container image URIs declared by `nextflow inspect -format json`."""
    text = stdout.decode("utf-8", errors="replace")
    # Nextflow can print log lines before and after the JSON document.
    start = re.search(r"^\s*\{", text, re.MULTILINE)
    if start is None:
        return []
    try:
        data, _ = json.JSONDecoder().raw_decode(text, start.end() - 1)
    except json.JSONDecodeError:
        return []
    processes = data.get("processes") if isinstance(data, dict) else None
    if not isinstance(processes, list):
        return []
    seen: list[str] = []
    for proc in processes:
        if not isinstance(proc, dict):
            continue
        image = proc.get("container")
        if isinstance(image, str) and image.strip() and image.strip() not in seen:
            seen.append(image.strip())
    return seen


def parse_image_digests(stdout: bytes) -> dict[str, str]:
    """Parse `<Repository>\\t<Tag>\\t<Digest>\\t<ID>` lines into {image_ref: digest}."""
    digests: dict[str, str] = {}
    for raw in stdout.decode("utf-8", errors="replace").splitlines():
        parts = raw.split("\t")
        if len(parts) < 3:
            continue
        repo, tag, digest = parts[0].strip(), parts[1].strip(), parts[2].strip()
        if not repo or repo == "<none>" or not digest or digest == "<none>":
            continue
        key = f"{repo}:{tag}" if tag and tag != "<none>" else repo
        digests[key] = digest
        if repo not in digests:
            digests[repo] = digest
    return digests


def resolve_images(inspected: list[str], local_digests: dict[str, str]) -> list[dict]:
    """Pair pipeline container references with their local digests.

    Without references from the pipeline the list is empty: the other images on
    the computer say nothing about this run.
    """
    resolved: list[dict] = []
    for image in inspected:
        digest: str | None = None
        if "@sha256:" in image:
            digest = "sha256:" + image.split("@sha256:", 1)[1]
        elif image in local_digests:
            digest = local_digests[image]
        else:
            no_reg = image.split("/", 1)[1] if "/" in image and "." in image.split("/", 1)[0] else image
            digest = local_digests.get(no_reg)
        resolved.append({"image": image, "digest": digest})
    return resolved


def _local_image_digests(
    ws: Workspace, run: str, engine: str, runner: Runner
) -> dict[str, str]:
    rec = call(
        ws,
        [engine, "images", "--digests", "--no-trunc", "--format", "{{.Repository}}\t{{.Tag}}\t{{.Digest}}\t{{.ID}}"],
        version_argv=[engine, "--version"],
        runner=runner,
        context={"run": run},
        check=False,
    )
    if rec.returncode != 0:
        return {}
    return parse_image_digests(rec.stdout)


def collect_environment(
    ws: Workspace,
    run: str,
    cfg: RunSettings,
    pipeline: tuple[str, str],
    params_path: Path,
    samplesheet_info: dict,
    params_info: dict,
    runner: Runner,
    environ: Mapping[str, str],
    resources_info: dict | None = None,
) -> dict:
    """Probe versions, VM settings, image digests, and conda env hash; append to ledger."""
    ctx = {"run": run}
    nf_rec = call(
        ws,
        ["nextflow", "-version"],
        version_argv=["nextflow", "-version"],
        runner=runner,
        context=ctx,
    )
    nf_version = nf_rec.version or _first_line(nf_rec.stdout)

    engine = cfg.container_engine
    eng_rec = call(
        ws,
        [engine, "version"],
        version_argv=[engine, "--version"],
        runner=runner,
        context=ctx,
    )
    eng_version = eng_rec.version or _first_line(eng_rec.stdout)

    colima_ver_rec = call(
        ws,
        ["colima", "version"],
        version_argv=["colima", "version"],
        runner=runner,
        context=ctx,
        check=False,
    )
    colima_version = (
        (colima_ver_rec.version or _first_line(colima_ver_rec.stdout))
        if colima_ver_rec.returncode == 0
        else None
    )
    colima_list_rec = call(
        ws,
        ["colima", "list", "--json"],
        version_argv=["colima", "version"],
        runner=runner,
        context=ctx,
        check=False,
    )
    vm_config = parse_colima_vm(colima_list_rec.stdout) if colima_list_rec.returncode == 0 else None

    inspect_rec = call(
        ws,
        [
            "nextflow",
            "inspect",
            pipeline[0],
            "-r",
            pipeline[1],
            "-profile",
            engine,
            "-params-file",
            str(params_path),
            *(["-c", resources_info["path"]] if resources_info else []),
            "-format",
            "json",
        ],
        version_argv=["nextflow", "-version"],
        runner=runner,
        context=ctx,
        check=False,
    )
    inspected = parse_inspect_images(inspect_rec.stdout) if inspect_rec.returncode == 0 else []
    local_digests = _local_image_digests(ws, run, engine, runner)
    images = resolve_images(inspected, local_digests)

    conda_argv = ["conda", "env", "export", "--no-builds"]
    prefix = environ.get("CONDA_PREFIX")
    if prefix:
        conda_argv.extend(["-p", prefix])
    conda_rec = call(
        ws,
        conda_argv,
        version_argv=["conda", "--version"],
        runner=runner,
        context=ctx,
        check=False,
    )
    if conda_rec.returncode == 0:
        conda_info: dict = {
            "available": True,
            "path": conda_rec.stdout_path,
            "sha256": conda_rec.stdout_sha256,
            "prefix": prefix,
        }
    else:
        conda_info = {
            "available": False,
            "exit_code": conda_rec.returncode,
            "stderr": {"path": conda_rec.stderr_path, "sha256": conda_rec.stderr_sha256},
        }

    env_data = {
        "run": run,
        **pipeline_info(*pipeline),
        "nextflow_version": nf_version,
        "container_engine": engine,
        "container_engine_version": eng_version,
        "docker_version": eng_version if engine == "docker" else None,
        "colima_version": colima_version,
        "vm_config": vm_config,
        "images": images,
        "conda_env": conda_info,
        "samplesheet": samplesheet_info,
        "params": params_info,
        "resources": resources_info,
    }
    ws.ledger.append("environment", env_data)
    return env_data


def pipeline_info(name: str, release: str) -> dict[str, Any]:
    """`ampliseq_release` stays for readers of older ledgers; it is null for other pipelines."""
    return {
        "pipeline": {"name": name, "release": release},
        "ampliseq_release": release if name == AMPLISEQ else None,
    }


def pipeline_of(rc: RunConfig, cfg: RunSettings) -> tuple[str, str]:
    """Pipeline name and pinned release of one run."""
    return rc.pipeline.name, rc.pipeline.release or cfg.ampliseq_release


def _refuse_spaces(ws: Workspace, run: str, pipeline: str, rows: list[dict[str, str]]) -> None:
    """Say it before anything runs: the pipeline would stop with a regular expression as the message."""
    if not pipeline.startswith("nf-core/"):
        return
    notice = space_in_folder(ws.root)
    if notice:
        raise RunRefused(f"corrida {run}: {notice}")
    for row in rows:
        for column in ("fastq_1", "fastq_2"):
            name = Path(row.get(column) or "").name
            if re.search(r"\s", name):
                raise RunRefused(
                    f"corrida {run}: arquivo FASTQ com espaço no nome: {name}; os pipelines nf-core não aceitam"
                )


def _refuse_other_pipeline(run: str, manifest_path: Path, name: str) -> None:
    """Outputs of two pipelines in the same results/ could not be told apart."""
    if not manifest_path.is_file():
        return
    previous = json.loads(manifest_path.read_text(encoding="utf-8"))
    before = (previous.get("pipeline") or {}).get("name") or AMPLISEQ
    if before != name:
        raise RunRefused(
            f"corrida {run}: results/ já tem saídas de {before}; para usar {name}, "
            "crie outra corrida em config/runs.yaml"
        )


def _block_changed_files(ws: Workspace, run: str, current: str, problems: list[dict[str, Any]]) -> dict:
    """The researcher's own files changed after `fetch`: record it and block the run."""
    if current == "MD5_OK":
        ws.state.move(run, "PROCESSING")
    ws.ledger.append("error", {"run": run, "stage": "run", "reason": "arquivos mudaram depois do fetch",
                               "files": problems})
    ws.state.move(run, "BLOCKED")
    return {"run": run, "state": "BLOCKED", "changed_files": problems}


def require_amplicon_fields(run: str, rc: RunConfig) -> None:
    """ampliseq needs the region, and the primers unless `skip_cutadapt` is declared."""
    if not rc.region:
        raise RunRefused(f"corrida {run}: falta 'region' em config/runs.yaml")
    if rc.pipeline.params.get("skip_cutadapt") is True and not (rc.primers.forward or rc.primers.reverse):
        return
    if not rc.primers.forward or not rc.primers.reverse:
        raise RunRefused(f"corrida {run}: faltam 'primers.forward' e 'primers.reverse' em config/runs.yaml")


def _file_info(path: Path) -> dict | None:
    if not path.exists():
        return None
    return {"path": str(path), "sha256": _sha256_file(path)}


@one_command_per_run(RunRefused)
def run_pipeline(
    ws: Workspace,
    run: str,
    *,
    weblog_port: int | None = None,
    runner: Runner = subprocess_runner,
    environ: Mapping[str, str] | None = None,
) -> dict:
    """Generate the pipeline inputs, record the environment, and run Nextflow for one run."""
    runs = ws.runs()
    if run not in runs:
        raise RunRefused(f"corrida desconhecida neste workspace: {run}")
    rc = runs[run]
    cfg = settings(ws, weblog_port_override=weblog_port)

    current = ws.state.get(run)
    if current == "BLOCKED":
        raise RunRefused(f"{run} está em BLOCKED; sair de BLOCKED exige `amplisentinel move {run} PROCESSING -j`")
    if current not in ("MD5_OK", "PROCESSING"):
        raise RunRefused(f"{run} está em {current}; run só roda em MD5_OK ou PROCESSING")

    pipeline = rc.pipeline
    name, release = pipeline_of(rc, cfg)
    if pipeline.is_ampliseq:
        require_amplicon_fields(run, rc)

    metadata_path: Path | None = None
    if rc.metadata and pipeline.is_ampliseq:
        metadata_path = (ws.root / rc.metadata).resolve()
        if not metadata_path.exists():
            raise RunRefused(f"corrida {run}: arquivo metadata não encontrado: {metadata_path}")

    if pipeline.is_ampliseq:
        rows, paired = _load_samplesheet_rows(ws, run, rc)
        sheet_name, sheet_text = "samplesheet.tsv", render_samplesheet(rows, paired)
    else:
        rows = input_rows(ws, run, rc)
        sheet_name, sheet_text = f"samplesheet.{pipeline.sheet_format}", render_columns(rows, pipeline)

    _refuse_spaces(ws, run, name, rows)
    if rc.samplesheet:
        changed = changed_since_fetch(ws.root, rc.samplesheet, _load_manifest(ws, run))
        if changed:
            return _block_changed_files(ws, run, current, changed)

    samples = len({row["sample"] for row in rows})
    run_dir = ws.root / "runs" / run
    _refuse_other_pipeline(run, run_dir / "run_manifest.json", name)
    files_dir = run_dir / ("ampliseq" if pipeline.is_ampliseq else "pipeline")
    info_dir = files_dir / "pipeline_info"
    outdir = run_dir / "results"
    work_dir = run_dir / "work"
    info_dir.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    samplesheet_path = files_dir / sheet_name
    ss_sha = _write_text_atomic(samplesheet_path, sheet_text)
    samplesheet_info = {"path": str(samplesheet_path), "sha256": ss_sha}

    params_path = files_dir / "params.yaml"
    params_obj: dict[str, Any] = (
        render_params(samplesheet_path, outdir, rc, paired, metadata_path)
        if pipeline.is_ampliseq
        else {"input": str(samplesheet_path), "outdir": str(outdir)}
    )
    params_obj.update(_with_workspace(pipeline.params, ws.root))
    params_sha = _write_text_atomic(params_path, yaml.safe_dump(params_obj, sort_keys=False))
    params_info = {"path": str(params_path), "sha256": params_sha}

    resources_info: dict | None = None
    resources_path = files_dir / "resources.config"
    resources_text = render_resources_config(cfg)
    if resources_text is not None:
        resources_info = {
            "path": str(resources_path),
            "sha256": _write_text_atomic(resources_path, resources_text),
            "max_cpus": cfg.max_cpus,
            "max_memory_gb": cfg.max_memory_gb,
        }

    if current == "MD5_OK":
        ws.state.move(run, "PROCESSING")

    env_map = dict(os.environ if environ is None else environ)
    folders_env = nextflow_folders(ws, run, env_map)
    env_map.update(folders_env)
    effective_runner = make_subprocess_runner(env_map) if runner is subprocess_runner else runner
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    nf_log = files_dir / f"nextflow-{stamp}.log"
    trace_path = info_dir / f"trace-{stamp}.txt"
    report_path = info_dir / f"report-{stamp}.html"
    timeline_path = info_dir / f"timeline-{stamp}.html"

    manifest_path = run_dir / "run_manifest.json"

    try:
        env_data = collect_environment(
            ws,
            run,
            cfg,
            (name, release),
            params_path,
            samplesheet_info,
            params_info,
            effective_runner,
            env_map,
            resources_info,
        )
        weblog_argv, weblog_env = weblog_setup(
            env_data["nextflow_version"],
            f"http://127.0.0.1:{cfg.weblog_port}/events?run={quote(run)}&project={project_key(ws)}",
            files_dir / "weblog.config",
            env_map,
        )
        if weblog_env and runner is subprocess_runner:
            nextflow_runner = make_subprocess_runner({**env_map, **weblog_env})
        else:
            nextflow_runner = effective_runner
        argv = [
            "nextflow",
            "-log",
            str(nf_log),
            "run",
            name,
            "-r",
            release,
            "-profile",
            cfg.container_engine,
            "-params-file",
            str(params_path),
            *(["-c", str(resources_path)] if resources_info else []),
            "-work-dir",
            str(work_dir),
            "-resume",
            "-with-trace",
            str(trace_path),
            "-with-report",
            str(report_path),
            "-with-timeline",
            str(timeline_path),
            *weblog_argv,
        ]
        call(ws, argv, version_argv=["nextflow", "-version"], runner=nextflow_runner, context={"run": run})
    except ToolError as exc:
        # The step that stopped is named in Nextflow's own log. A full disk leaves the oddest messages there.
        at_failure = {"nextflow_log": _file_info(nf_log), "disk_free_bytes": shutil.disk_usage(ws.root).free}
        manifest = {
            "run": run,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **pipeline_info(name, release),
            "result": "BLOCKED",
            "samplesheet": samplesheet_info,
            "params": params_info,
            "resources": resources_info,
            "outdir": str(outdir),
            "error_log": exc.log,
            **at_failure,
        }
        m_sha = _write_json_atomic(manifest_path, manifest)
        ws.ledger.append(
            "run_completed",
            {
                "run": run,
                "result": "BLOCKED",
                "manifest": {"path": str(manifest_path), "sha256": m_sha},
                "error_log": exc.log,
                **at_failure,
            },
        )
        ws.state.move(run, "BLOCKED")
        return {
            "run": run,
            "state": "BLOCKED",
            "samples": samples,
            "samplesheet": samplesheet_info,
            "params": params_info,
            "manifest": {"path": str(manifest_path), "sha256": m_sha},
            "error_log": exc.log,
            "error": str(exc),
            **at_failure,
        }

    post_digests = _local_image_digests(ws, run, cfg.container_engine, runner)
    inspected_names = [img["image"] for img in env_data.get("images", [])]
    final_images = resolve_images(inspected_names, post_digests) if post_digests else env_data.get("images", [])

    artifacts = {
        "nextflow_log": _file_info(nf_log),
        "trace": _file_info(trace_path),
        "report": _file_info(report_path),
        "timeline": _file_info(timeline_path),
    }
    manifest = {
        "run": run,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **pipeline_info(name, release),
        "container_engine": cfg.container_engine,
        "result": "PROCESSING",
        "command": argv,
        "nextflow_env": {**folders_env, **weblog_env},
        "samplesheet": samplesheet_info,
        "params": params_info,
        "resources": resources_info,
        "outdir": str(outdir),
        "images": final_images,
        "artifacts": {k: v for k, v in artifacts.items() if v is not None},
    }
    if pipeline.is_ampliseq:
        label, tags = "dada2", {"run": run, "denoiser": "dada2"}
        mlflow_params = {
            "denoiser": "dada2",
            "ampliseq_release": release,
            "container_engine": cfg.container_engine,
            "region": rc.region or "",
            "primer_fwd": rc.primers.forward or "",
            "primer_rev": rc.primers.reverse or "",
        }
    else:
        label, tags = name.rsplit("/", 1)[-1], {"run": run, "pipeline": name}
        mlflow_params = {"pipeline": name, "pipeline_release": release, "container_engine": cfg.container_engine}
    mlflow_info = log_mlflow_run(
        ws,
        run_name=f"{run}-{label}-{stamp}",
        params=mlflow_params,
        metrics={"samples": float(samples)},
        tags=tags,
        artifacts=[samplesheet_path, params_path],
    )
    if mlflow_info is not None:
        manifest["mlflow"] = mlflow_info
    m_sha = _write_json_atomic(manifest_path, manifest)
    ws.ledger.append(
        "run_completed",
        {
            "run": run,
            "result": "PROCESSING",
            "manifest": {"path": str(manifest_path), "sha256": m_sha},
            "outdir": str(outdir),
            "images": final_images,
            "artifacts": manifest["artifacts"],
        },
    )
    return {
        "run": run,
        "state": "PROCESSING",
        "samples": samples,
        "samplesheet": samplesheet_info,
        "params": params_info,
        "manifest": {"path": str(manifest_path), "sha256": m_sha},
        "error_log": None,
    }


run_ampliseq = run_pipeline  # name used before other pipelines were accepted
