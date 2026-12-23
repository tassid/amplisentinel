"""Validated configuration of sequencing runs (config/runs.yaml).

Each run may have the keys listed in RUN_KEYS. A missing key and a null value
mean the same thing: not filled in yet. `region` and `primers` come from each
study's methods, and the researcher fills them. AmpliSentinel never fills in a
scientific value. Unknown keys are refused, and the error lists the accepted keys.

The files of a run come from exactly one place: `accessions` (public data from
ENA) or `samplesheet` (the researcher's own files, see samplesheet.py).

`pipeline` is optional. Without it the run uses nf-core/ampliseq at the release
of amplisentinel.yaml. With it the researcher chooses the pipeline, its release
and its parameters.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

TOP_KEYS = ("runs",)
RUN_KEYS = (
    "accessions",
    "samplesheet",
    "pipeline",
    "region",
    "primers",
    "drive_path",
    "metadata",
    "negative_controls",
)
PRIMER_KEYS = ("forward", "reverse")
PIPELINE_KEYS = ("name", "release", "params", "columns", "format", "publish")
AMPLISEQ = "nf-core/ampliseq"
PIPELINE_NAME_RE = re.compile(r"^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*$")
# A version tag or a full commit. A branch name can point to other code tomorrow.
RELEASE_RE = re.compile(r"^(v?\d+(\.\d+)+[\w.-]*|[0-9a-f]{40})$")
# Written by AmpliSentinel. publish_dir_mode is fixed because links in results/
# would point to work/, which `clean` deletes.
RESERVED_PARAMS = ("input", "outdir", "publish_dir_mode")
AMPLISEQ_RESERVED_PARAMS = ("primer_fwd", "primer_rev", "metadata")
SHEET_FORMATS = ("csv", "tsv")
DEFAULT_COLUMNS = {"sample": "{sample}", "fastq_1": "{fastq_1}", "fastq_2": "{fastq_2}"}
DEFAULT_PUBLISH = ("multiqc/*", "pipeline_info/*")


class ConfigError(Exception):
    """runs.yaml does not match the schema. The message names the problem."""


@dataclass(frozen=True)
class Primers:
    forward: str | None
    reverse: str | None


@dataclass(frozen=True)
class PipelineConfig:
    """Pipeline of one run. `release` is None only for ampliseq (amplisentinel.yaml has it)."""

    name: str = AMPLISEQ
    release: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    columns: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_COLUMNS))
    sheet_format: str = "csv"
    publish: tuple[str, ...] = ()

    @property
    def is_ampliseq(self) -> bool:
        return self.name == AMPLISEQ


@dataclass(frozen=True)
class RunConfig:
    name: str
    accessions: str | None
    region: str | None
    primers: Primers
    drive_path: str | None = None
    metadata: str | None = None
    negative_controls: tuple[str, ...] = ()
    samplesheet: str | None = None
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)


def _text_or_null(value: object, where: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where}: esperado texto ou null")
    return value


def _str_list_or_null(value: object, where: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or any(not isinstance(x, str) or not x.strip() for x in value):
        raise ConfigError(f"{where}: esperado lista de textos ou null")
    return tuple(x.strip() for x in value)


def _unknown(keys: Iterable[object], accepted: tuple[str, ...]) -> list[str]:
    return sorted(str(k) for k in set(keys) if k not in accepted)


def _parse_pipeline(raw: object, where: str) -> PipelineConfig:
    if raw is None:
        return PipelineConfig()
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: esperado um mapa com {', '.join(PIPELINE_KEYS)}")
    unknown = _unknown(raw, PIPELINE_KEYS)
    if unknown:
        raise ConfigError(f"{where}: chave desconhecida {unknown}; aceitas: {', '.join(PIPELINE_KEYS)}")

    name = _text_or_null(raw.get("name"), f"{where}.name") or AMPLISEQ
    if not PIPELINE_NAME_RE.match(name):
        raise ConfigError(f"{where}.name: esperado <organização>/<pipeline>, como nf-core/rnaseq; lido: {name}")
    ampliseq = name == AMPLISEQ

    release = raw.get("release")
    if release is None:
        if not ampliseq:
            raise ConfigError(f"{where}.release: obrigatória para {name} (versão travada, entre aspas)")
    elif not isinstance(release, str) or not RELEASE_RE.match(release):
        raise ConfigError(
            f"{where}.release: esperado um número de versão entre aspas, como \"1.2.0\", "
            f"ou um commit de 40 caracteres; lido: {release!r}"
        )

    params = raw.get("params") or {}
    if not isinstance(params, dict) or any(not isinstance(k, str) or not k.strip() for k in params):
        raise ConfigError(f"{where}.params: esperado um mapa de parâmetro para valor")
    reserved = RESERVED_PARAMS + (AMPLISEQ_RESERVED_PARAMS if ampliseq else ())
    # Nextflow reads --some-param and --someParam as the same parameter.
    taken = {r.replace("_", "") for r in reserved}
    bad = sorted(k for k in params if re.sub(r"[-_]", "", k).lower() in taken)
    if bad:
        raise ConfigError(
            f"{where}.params: {bad} é preenchido pelo AmpliSentinel"
            + (" (primers e metadata têm chave própria na corrida)" if ampliseq else "")
        )

    if ampliseq and (raw.get("columns") is not None or raw.get("format") is not None):
        raise ConfigError(f"{where}: columns e format não se aplicam a {AMPLISEQ}, que tem samplesheet própria")
    columns = raw.get("columns")
    if columns is None:
        columns = dict(DEFAULT_COLUMNS)
    elif not isinstance(columns, dict) or not columns or any(not isinstance(k, str) or not k.strip() for k in columns):
        raise ConfigError(f"{where}.columns: esperado um mapa de coluna para conteúdo")
    else:
        for key, value in columns.items():
            if value is not None and not isinstance(value, str):
                raise ConfigError(f"{where}.columns.{key}: esperado texto entre aspas; lido: {value!r}")
        columns = {k: v or "" for k, v in columns.items()}

    sheet_format = raw.get("format") or "csv"
    if sheet_format not in SHEET_FORMATS:
        raise ConfigError(f"{where}.format: aceitos {', '.join(SHEET_FORMATS)}")

    if raw.get("publish") is None:
        publish = () if ampliseq else DEFAULT_PUBLISH
    else:
        publish = _str_list_or_null(raw["publish"], f"{where}.publish")
    return PipelineConfig(name, release, dict(params), columns, sheet_format, publish)


def parse_runs(data: object) -> dict[str, RunConfig]:
    """Check the parsed YAML and return {run name: RunConfig}."""
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError("runs.yaml: a raiz precisa ser um mapa com a chave 'runs'")
    unknown_top = _unknown(data, TOP_KEYS)
    if unknown_top:
        raise ConfigError(
            f"runs.yaml: chave desconhecida {unknown_top}; aceitas: {', '.join(TOP_KEYS)}"
        )
    runs_raw = data.get("runs") or {}
    if not isinstance(runs_raw, dict):
        raise ConfigError("runs.yaml: 'runs' precisa ser um mapa de corridas")

    out: dict[str, RunConfig] = {}
    for name, body in runs_raw.items():
        where = f"corrida {name}"
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(f"runs.yaml: nome de corrida precisa ser texto: {name!r}")
        if not isinstance(body, dict):
            raise ConfigError(f"{where}: esperado um mapa com as chaves {', '.join(RUN_KEYS)}")
        unknown = _unknown(body, RUN_KEYS)
        if unknown:
            raise ConfigError(f"{where}: chave desconhecida {unknown}; aceitas: {', '.join(RUN_KEYS)}")
        primers_raw = body.get("primers") or {}
        if not isinstance(primers_raw, dict):
            raise ConfigError(f"{where}.primers: esperado um mapa com {', '.join(PRIMER_KEYS)}")
        bad_primer = _unknown(primers_raw, PRIMER_KEYS)
        if bad_primer:
            raise ConfigError(
                f"{where}.primers: chave desconhecida {bad_primer}; aceitas: {', '.join(PRIMER_KEYS)}"
            )

        accessions = _text_or_null(body.get("accessions"), f"{where}.accessions")
        samplesheet = _text_or_null(body.get("samplesheet"), f"{where}.samplesheet")
        if accessions and samplesheet:
            raise ConfigError(f"{where}: use 'accessions' (dados públicos) ou 'samplesheet' (seus arquivos), não os dois")
        if samplesheet and body.get("drive_path") is not None:
            raise ConfigError(f"{where}: 'drive_path' vale só com 'accessions'; a samplesheet aponta arquivos locais")

        out[name] = RunConfig(
            name=name,
            accessions=accessions,
            region=_text_or_null(body.get("region"), f"{where}.region"),
            primers=Primers(
                forward=_text_or_null(primers_raw.get("forward"), f"{where}.primers.forward"),
                reverse=_text_or_null(primers_raw.get("reverse"), f"{where}.primers.reverse"),
            ),
            drive_path=_text_or_null(body.get("drive_path"), f"{where}.drive_path"),
            metadata=_text_or_null(body.get("metadata"), f"{where}.metadata"),
            negative_controls=_str_list_or_null(body.get("negative_controls"), f"{where}.negative_controls"),
            samplesheet=samplesheet,
            pipeline=_parse_pipeline(body.get("pipeline"), f"{where}.pipeline"),
        )
    return out


def load_runs(path: Path) -> dict[str, RunConfig]:
    """Read and validate config/runs.yaml. A missing file means no runs."""
    if not path.exists():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc:
        from .common import input_file_error_message

        raise ConfigError(input_file_error_message(path, exc)) from None
    except yaml.YAMLError as exc:
        raise ConfigError(f"runs.yaml não é YAML válido: {exc}") from None
    return parse_runs(data)
