"""BIOM JSON/HDF5, QIIME 2 `.qza` bidirectional bridge, and deterministic R script generator.

- ``amplisentinel biom-convert``: converts feature tables between TSV, BIOM v1
  JSON (``biom-json``), and BIOM v2.1 HDF5 (``biom-hdf5``), preserving optional
  observation (taxonomy) and sample metadata with SHA-256 provenance.
- ``amplisentinel qza-export``: bidirectional QIIME 2 ``.qza`` import and export
  for ``FeatureTable[Frequency]``, ``FeatureData[Taxonomy]``,
  ``Phylogeny[Rooted]``, and ``DistanceMatrix`` with deterministic UUID
  provenance and fixed ZIP metadata.
- ``amplisentinel export-r-script``: generates reproducible standalone R scripts
  for ``phyloseq``, ``mia`` (TreeSummarizedExperiment), ``SpiecEasi``/``NetCoMi``,
  and ``vegan``, pinning exact workspace file paths, SHA-256 integrity guards,
  and ``set.seed(seed)``.

Data only: reports exact formats, dimensions, UUIDs, file paths, and SHA-256
digests. Never interprets results or recommends downstream software choices.
"""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import biom
import h5py
import numpy as np
import pandas as pd
import yaml

from . import __version__
from .bio_export import (
    READ_LABELED_R,
    BioExportRefused,
    _load_metadata_tsv,
    _load_taxonomy_table,
)
from .choices import INTEROP_BIOM_TARGETS as BIOM_TARGETS
from .choices import INTEROP_QZA_DIRECTIONS as QZA_DIRECTIONS
from .choices import INTEROP_QZA_TYPES as QZA_TYPES
from .choices import INTEROP_R_TARGETS as R_TARGETS
from .common import (
    load_distance_matrix,
    md5_file,
    read_labeled_tsv,
    replacing,
    safe_prefix,
    sha256_file,
    utc_iso,
    write_bytes_atomic,
    write_json_atomic,
    write_text_atomic,
)
from .compositional import CompositionalRefused, load_feature_table
from .ml import MLRefused, extract_qza_uuid
from .workspace import Workspace

_QZA_FORMAT_SPEC: dict[str, tuple[str, str]] = {
    "FeatureTable[Frequency]": ("BIOMV210DirFmt", "feature-table.biom"),
    "FeatureData[Taxonomy]": ("TSVTaxonomyDirectoryFormat", "taxonomy.tsv"),
    "Phylogeny[Rooted]": ("NewickDirectoryFormat", "tree.nwk"),
    "DistanceMatrix": ("DistanceMatrixDirectoryFormat", "distance-matrix.tsv"),
}
_FIXED_ZIP_TIME = (2020, 1, 1, 0, 0, 0)
_FIXED_BIOM_DATE = "2020-01-01T00:00:00"


class InteropRefused(Exception):
    """BIOM, QIIME 2 .qza, or R script bridge operation could not start."""


def _is_hdf5_file(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return fh.read(8) == b"\x89HDF\r\n\x1a\n"
    except OSError:
        return False


def _load_any_feature_table(
    input_path: Path, *, samples_as_rows: bool = False
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[str, dict[str, Any]], str]:
    """Load (features x samples) DataFrame plus optional obs/sample metadata from TSV, BIOM, or QZA."""
    if not input_path.is_file():
        raise InteropRefused(f"arquivo de entrada não encontrado: {input_path}")

    low_name = input_path.name.lower()
    obs_meta: dict[str, dict[str, Any]] = {}
    samp_meta: dict[str, dict[str, Any]] = {}

    if low_name.endswith(".qza"):
        try:
            with zipfile.ZipFile(input_path, "r") as zf:
                biom_names = [n for n in zf.namelist() if n.endswith("/data/feature-table.biom")]
                if not biom_names:
                    raise InteropRefused(f".qza não contém data/feature-table.biom: {input_path}")
                raw = zf.read(min(biom_names))
        except zipfile.BadZipFile:
            raise InteropRefused(f".qza corrompido ou inválido: {input_path}") from None
        bt = _parse_biom_bytes(raw, input_path)
        df, obs_meta, samp_meta = _biom_to_df_and_meta(bt)
        return df, obs_meta, samp_meta, "qza"

    if _is_hdf5_file(input_path) or low_name.endswith((".biom", ".biom.json")):
        try:
            bt = biom.load_table(str(input_path))
        except Exception as exc:  # noqa: BLE001
            kind_lbl = "HDF5" if _is_hdf5_file(input_path) else "JSON"
            raise InteropRefused(
                f"arquivo BIOM {kind_lbl} inválido ou corrompido ({type(exc).__name__}): {input_path}"
            ) from None
        df, obs_meta, samp_meta = _biom_to_df_and_meta(bt)
        in_fmt = "biom-hdf5" if _is_hdf5_file(input_path) else "biom-json"
        return df, obs_meta, samp_meta, in_fmt

    try:
        df = load_feature_table(input_path, samples_as_rows=samples_as_rows)
    except CompositionalRefused as exc:
        raise InteropRefused(str(exc)) from None
    return df, obs_meta, samp_meta, "tsv"


def _parse_biom_bytes(raw: bytes, source_label: Path) -> biom.Table:
    if raw[:8] == b"\x89HDF\r\n\x1a\n":
        with tempfile.NamedTemporaryFile(suffix=".biom", delete=True) as tmp:
            tmp.write(raw)
            tmp.flush()
            try:
                return biom.load_table(tmp.name)
            except Exception as exc:  # noqa: BLE001
                raise InteropRefused(f"BIOM HDF5 inválido em {source_label}: {exc}") from None
    try:
        return biom.Table.from_json(json.loads(raw.decode("utf-8")))
    except Exception as exc:  # noqa: BLE001
        raise InteropRefused(f"BIOM JSON inválido em {source_label}: {exc}") from None


def _biom_to_df_and_meta(
    bt: biom.Table,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    obs_ids = [str(x) for x in bt.ids(axis="observation")]
    samp_ids = [str(x) for x in bt.ids(axis="sample")]
    if not obs_ids or not samp_ids:
        raise InteropRefused("tabela BIOM vazia (0 features ou 0 amostras)")
    mat = bt.matrix_data.toarray().astype(float)
    if not np.all(np.isfinite(mat)):
        raise InteropRefused("tabela BIOM contém valores NaN ou infinito")
    df = pd.DataFrame(mat, index=obs_ids, columns=samp_ids)
    df.index.name = "feature_id"

    obs_meta: dict[str, dict[str, Any]] = {}
    raw_om = bt.metadata(axis="observation")
    if raw_om is not None:
        for oid, md in zip(obs_ids, raw_om):
            if md:
                obs_meta[oid] = dict(md)

    samp_meta: dict[str, dict[str, Any]] = {}
    raw_sm = bt.metadata(axis="sample")
    if raw_sm is not None:
        for sid, md in zip(samp_ids, raw_sm):
            if md:
                samp_meta[sid] = dict(md)

    return df, obs_meta, samp_meta


def _same_keys(ids: list[str], meta: dict[str, dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """Metadata of `ids` in order. BIOM needs the same keys in every entry: the missing ones stay empty."""
    if not any((meta or {}).get(i) for i in ids):
        return None
    blank = {k: [] if isinstance(v, (list, tuple)) else "" for i in ids for k, v in meta.get(i, {}).items()}
    return [{**blank, **meta.get(i, {})} for i in ids]


def _df_to_biom_table(
    df: pd.DataFrame,
    *,
    obs_meta: dict[str, dict[str, Any]] | None = None,
    samp_meta: dict[str, dict[str, Any]] | None = None,
    table_id: str = "AmpliSentinel",
) -> biom.Table:
    obs_ids = [str(x) for x in df.index]
    samp_ids = [str(x) for x in df.columns]
    om_list = _same_keys(obs_ids, obs_meta)
    sm_list = _same_keys(samp_ids, samp_meta)
    return biom.Table(
        df.to_numpy(dtype=float),
        observation_ids=obs_ids,
        sample_ids=samp_ids,
        observation_metadata=om_list,
        sample_metadata=sm_list,
        table_id=table_id,
        create_date=_FIXED_BIOM_DATE,
    )


def _write_biom_hdf5_atomic(bt: biom.Table, out_path: Path) -> str:
    with replacing(out_path) as tmp, h5py.File(tmp, "w") as h5f:
        bt.to_hdf5(h5f, generated_by=f"AmpliSentinel {__version__}", creation_date=datetime.fromisoformat(_FIXED_BIOM_DATE))
    return sha256_file(out_path)


def _write_biom_json_atomic(bt: biom.Table, out_path: Path) -> str:
    raw = json.loads(bt.to_json(generated_by=f"AmpliSentinel {__version__}"))
    raw["date"] = _FIXED_BIOM_DATE
    return write_json_atomic(out_path, raw)


# ---------------------------------------------------------------------------
# 1. BIOM <-> TSV converter (`biom-convert`)
# ---------------------------------------------------------------------------


def run_biom_convert(
    ws: Workspace,
    *,
    input_path: Path,
    to_format: str = "biom-hdf5",
    metadata_path: Path | None = None,
    taxonomy_path: Path | None = None,
    out_path: Path | None = None,
    samples_as_rows: bool = False,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Convert feature table between TSV, BIOM JSON, and BIOM HDF5 with SHA-256 ledger."""
    if to_format not in BIOM_TARGETS:
        raise InteropRefused(
            f"formato destino inválido: {to_format!r}; aceitos: {', '.join(BIOM_TARGETS)}"
        )

    out_pfx = safe_prefix(prefix, InteropRefused) or "biom_convert"
    df, obs_meta, samp_meta, in_fmt = _load_any_feature_table(
        input_path, samples_as_rows=samples_as_rows
    )
    sources: dict[str, dict[str, str]] = {
        "input": {"path": str(input_path), "sha256": sha256_file(input_path)}
    }

    if metadata_path is not None:
        try:
            mdf = _load_metadata_tsv(metadata_path)
        except BioExportRefused as exc:
            raise InteropRefused(str(exc)) from None
        sources["metadata"] = {"path": str(metadata_path), "sha256": sha256_file(metadata_path)}
        for sid in df.columns:
            if sid in mdf.index:
                samp_meta[str(sid)] = {str(k): str(v) for k, v in mdf.loc[sid].to_dict().items()}

    if taxonomy_path is not None:
        try:
            tdf, _ = _load_taxonomy_table(taxonomy_path)
        except BioExportRefused as exc:
            raise InteropRefused(str(exc)) from None
        sources["taxonomy"] = {"path": str(taxonomy_path), "sha256": sha256_file(taxonomy_path)}
        for fid in df.index:
            if fid in tdf.index:
                row_d = tdf.loc[fid].to_dict()
                tax_list = [
                    str(row_d.get(r, ""))
                    for r in ("Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species")
                ]
                obs_meta[str(fid)] = {"taxonomy": tax_list, "Taxon": str(row_d.get("Taxon", ""))}

    out_dir = ws.home / "interop" / out_pfx
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, dict[str, str]] = {}

    if to_format == "tsv":
        target = out_path or (out_dir / f"{out_pfx}.tsv")
        out_df = df.copy()
        if np.all(np.abs(out_df.to_numpy(dtype=float) - np.round(out_df.to_numpy(dtype=float))) <= 1e-9):
            out_df = out_df.round().astype(int)
        sha = write_text_atomic(target, out_df.to_csv(sep="\t", index_label="feature_id"))
        artifacts["table"] = {"path": str(target), "sha256": sha}
        if obs_meta:
            om_rows = [{"feature_id": k, **v} for k, v in sorted(obs_meta.items())]
            om_p = target.parent / f"{out_pfx}_observation_metadata.tsv"
            artifacts["observation_metadata"] = {
                "path": str(om_p),
                "sha256": write_text_atomic(om_p, pd.DataFrame(om_rows).to_csv(sep="\t", index=False)),
            }
        if samp_meta:
            sm_rows = [{"sample_id": k, **v} for k, v in sorted(samp_meta.items())]
            sm_p = target.parent / f"{out_pfx}_sample_metadata.tsv"
            artifacts["sample_metadata"] = {
                "path": str(sm_p),
                "sha256": write_text_atomic(sm_p, pd.DataFrame(sm_rows).to_csv(sep="\t", index=False)),
            }
    elif to_format == "biom-json":
        target = out_path or (out_dir / f"{out_pfx}.biom.json")
        bt = _df_to_biom_table(df, obs_meta=obs_meta or None, samp_meta=samp_meta or None, table_id=out_pfx)
        sha = _write_biom_json_atomic(bt, target)
        artifacts["biom"] = {"path": str(target), "sha256": sha}
    else:
        target = out_path or (out_dir / f"{out_pfx}.biom")
        bt = _df_to_biom_table(df, obs_meta=obs_meta or None, samp_meta=samp_meta or None, table_id=out_pfx)
        sha = _write_biom_hdf5_atomic(bt, target)
        artifacts["biom"] = {"path": str(target), "sha256": sha}

    mat = df.to_numpy(dtype=float)
    nnz = int(np.count_nonzero(mat))
    manifest_path = ws.metrics_dir / f"{out_pfx}.json"
    payload: dict[str, Any] = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "prefix": out_pfx,
        "source_format": in_fmt,
        "target_format": to_format,
        "features_count": int(df.shape[0]),
        "samples_count": int(df.shape[1]),
        "nonzero_entries": nnz,
        "total_sum": round(float(mat.sum()), 6),
        "has_observation_metadata": bool(obs_meta),
        "has_sample_metadata": bool(samp_meta),
        "sources": sources,
        "artifacts": artifacts,
    }
    out_sha = write_json_atomic(manifest_path, payload)

    ws.ledger.append(
        "biom_converted",
        {
            "run": out_pfx,
            "source_format": in_fmt,
            "target_format": to_format,
            "features_count": int(df.shape[0]),
            "samples_count": int(df.shape[1]),
            "nonzero_entries": nnz,
            "sources": sources,
            "artifacts": artifacts,
            "output": {"path": str(manifest_path), "sha256": out_sha},
        },
    )
    return {"output": {"path": str(manifest_path), "sha256": out_sha}, **payload}


# ---------------------------------------------------------------------------
# 2. QIIME 2 `.qza` bidirectional bridge (`qza-export`)
# ---------------------------------------------------------------------------


def _content_uuid(*parts: str) -> str:
    """UUID made from the content. QIIME 2 refuses a file whose UUID does not carry the version 4 mark."""
    digest = hashlib.sha256("\0".join(parts).encode("utf-8")).digest()
    return str(uuid.UUID(bytes=digest[:16], version=4))


def _write_deterministic_qza(
    out_qza: Path,
    *,
    artifact_uuid: str,
    semantic_type: str,
    data_filename: str,
    data_bytes: bytes,
    source_name: str,
    source_sha256: str,
    source_md5: str,
) -> str:
    """Archive of QIIME 2, version 5 of the format: provenance and MD5 of every file."""
    fmt_name, _ = _QZA_FORMAT_SPEC[semantic_type]
    version_txt = "QIIME 2\narchive: 5\nframework: 2024.10.0\n"
    meta_yaml = yaml.safe_dump(
        {"uuid": artifact_uuid, "type": semantic_type, "format": fmt_name},
        sort_keys=False,
    )
    action_yaml = yaml.safe_dump(
        {
            "execution": {
                "uuid": _content_uuid("execution", artifact_uuid),
                "runtime": {"start": _FIXED_BIOM_DATE, "end": _FIXED_BIOM_DATE, "duration": "0 microseconds"},
            },
            "action": {
                "type": "import",
                "format": fmt_name,
                "manifest": [{"name": source_name, "md5sum": source_md5}],
                "amplisentinel_version": __version__,
                "source_sha256": source_sha256,
            },
            "environment": {"plugins": {}, "python-packages": {"amplisentinel": __version__}},
        },
        sort_keys=False,
        allow_unicode=True,
    )

    files = [
        ("VERSION", version_txt.encode("utf-8")),
        ("metadata.yaml", meta_yaml.encode("utf-8")),
        ("provenance/VERSION", version_txt.encode("utf-8")),
        ("provenance/metadata.yaml", meta_yaml.encode("utf-8")),
        ("provenance/action/action.yaml", action_yaml.encode("utf-8")),
        ("provenance/citations.bib", b""),
        (f"data/{data_filename}", data_bytes),
    ]
    checksums = "".join(f"{hashlib.md5(content).hexdigest()}  {name}\n" for name, content in files)
    files.append(("checksums.md5", checksums.encode("utf-8")))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in files:
            zi = zipfile.ZipInfo(filename=f"{artifact_uuid}/{name}", date_time=_FIXED_ZIP_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, content)
    return write_bytes_atomic(out_qza, buf.getvalue())


def run_qza_export(
    ws: Workspace,
    *,
    input_path: Path,
    direction: str = "to-qza",
    semantic_type: str | None = None,
    artifact_uuid: str | None = None,
    out_path: Path | None = None,
    samples_as_rows: bool = False,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Import from or export to a QIIME 2 `.qza` archive with full SHA-256 provenance."""
    if direction not in QZA_DIRECTIONS:
        raise InteropRefused(
            f"direction inválido: {direction!r}; aceitos: {', '.join(QZA_DIRECTIONS)}"
        )
    if not input_path.is_file():
        raise InteropRefused(f"arquivo de entrada não encontrado: {input_path}")

    out_pfx = safe_prefix(prefix, InteropRefused) or "qza_interop"
    src_sha = sha256_file(input_path)
    out_dir = ws.home / "interop" / out_pfx
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, dict[str, str]] = {}
    details: dict[str, Any] = {}

    if direction == "to-qza":
        if semantic_type not in QZA_TYPES:
            raise InteropRefused(
                f"--semantic-type obrigatório em to-qza; aceitos: {', '.join(QZA_TYPES)}"
            )
        if artifact_uuid is not None:
            try:
                given = uuid.UUID(artifact_uuid)
            except ValueError:
                raise InteropRefused(f"UUID inválido: {artifact_uuid!r}") from None
            if given.version != 4:
                raise InteropRefused(f"UUID não é da versão 4, a única que o QIIME 2 aceita: {artifact_uuid!r}")

        _, data_filename = _QZA_FORMAT_SPEC[semantic_type]

        if semantic_type == "FeatureTable[Frequency]":
            df, obs_m, samp_m, _ = _load_any_feature_table(input_path, samples_as_rows=samples_as_rows)
            bt = _df_to_biom_table(df, obs_meta=obs_m or None, samp_meta=samp_m or None, table_id=src_sha)
            with tempfile.NamedTemporaryFile(suffix=".biom", delete=True) as tmp:
                with h5py.File(tmp.name, "w") as h5f:
                    bt.to_hdf5(h5f, generated_by=f"AmpliSentinel {__version__}", creation_date=datetime.fromisoformat(_FIXED_BIOM_DATE))
                data_bytes = Path(tmp.name).read_bytes()
            details = {"features_count": int(df.shape[0]), "samples_count": int(df.shape[1])}
        elif semantic_type == "FeatureData[Taxonomy]":
            tdf = read_labeled_tsv(input_path, InteropRefused, dtype=str).fillna("")
            if tdf.empty or len(tdf.columns) < 2:
                raise InteropRefused(f"tabela de taxonomia vazia ou inválida: {input_path}")
            data_bytes = tdf.to_csv(sep="\t", index=False).encode("utf-8")
            details = {"features_count": len(tdf), "columns": list(tdf.columns)}
        elif semantic_type == "Phylogeny[Rooted]":
            try:
                nwk = input_path.read_text(encoding="utf-8-sig").strip()
            except UnicodeDecodeError as exc:
                raise InteropRefused(f"arquivo Newick não está em UTF-8: {exc}") from None
            if not nwk or "(" not in nwk or not nwk.endswith(";"):
                raise InteropRefused(f"arquivo Newick inválido (esperado parênteses e ';' final): {input_path}")
            data_bytes = (nwk + "\n").encode("utf-8")
            details = {"newick_bytes": len(data_bytes)}
        else:  # DistanceMatrix
            dm = load_distance_matrix(input_path, InteropRefused)
            data_bytes = dm.round(8).to_csv(sep="\t", index_label="").encode("utf-8")
            details = {"samples_count": int(dm.shape[0])}

        art_uuid = (
            str(given)
            if artifact_uuid is not None
            else _content_uuid(semantic_type, src_sha, hashlib.sha256(data_bytes).hexdigest())
        )
        qza_target = out_path or (out_dir / f"{out_pfx}.qza")
        qza_sha = _write_deterministic_qza(
            qza_target,
            artifact_uuid=art_uuid,
            semantic_type=semantic_type,
            data_filename=data_filename,
            data_bytes=data_bytes,
            source_name=input_path.name,
            source_sha256=src_sha,
            source_md5=md5_file(input_path),
        )
        artifacts["qza"] = {"path": str(qza_target), "sha256": qza_sha}
        resolved_type = semantic_type
    else:  # from-qza
        try:
            art_uuid = extract_qza_uuid(input_path)
        except MLRefused as exc:
            raise InteropRefused(str(exc)) from None
        try:
            with zipfile.ZipFile(input_path, "r") as zf:
                names = zf.namelist()
                meta_names = [n for n in names if n == f"{art_uuid}/metadata.yaml"]
                if not meta_names:
                    raise InteropRefused(f".qza sem metadata.yaml na raiz {art_uuid}: {input_path}")
                meta_obj = yaml.safe_load(zf.read(meta_names[0]).decode("utf-8")) or {}
                resolved_type = str(meta_obj.get("type") or "")
                if resolved_type not in QZA_TYPES:
                    raise InteropRefused(
                        f"tipo semântico .qza não suportado: {resolved_type!r}; aceitos: {', '.join(QZA_TYPES)}"
                    )
                _, data_filename = _QZA_FORMAT_SPEC[resolved_type]
                data_member = f"{art_uuid}/data/{data_filename}"
                if data_member not in names:
                    raise InteropRefused(f".qza não contém {data_member}: {input_path}")
                raw_payload = zf.read(data_member)
        except zipfile.BadZipFile:
            raise InteropRefused(f".qza corrompido ou inválido: {input_path}") from None

        if resolved_type == "FeatureTable[Frequency]":
            bt = _parse_biom_bytes(raw_payload, input_path)
            df, _, _ = _biom_to_df_and_meta(bt)
            if np.all(np.abs(df.to_numpy(dtype=float) - np.round(df.to_numpy(dtype=float))) <= 1e-9):
                df = df.round().astype(int)
            target = out_path or (out_dir / f"{out_pfx}_table.tsv")
            sha = write_text_atomic(target, df.to_csv(sep="\t", index_label="feature_id"))
            artifacts["exported"] = {"path": str(target), "sha256": sha}
            details = {"features_count": int(df.shape[0]), "samples_count": int(df.shape[1])}
        elif resolved_type == "FeatureData[Taxonomy]":
            target = out_path or (out_dir / f"{out_pfx}_taxonomy.tsv")
            try:
                text = raw_payload.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise InteropRefused(f"taxonomy.tsv dentro de .qza não está em UTF-8: {exc}") from None
            sha = write_text_atomic(target, text)
            tdf = read_labeled_tsv(target, InteropRefused, dtype=str)
            artifacts["exported"] = {"path": str(target), "sha256": sha}
            details = {"features_count": len(tdf)}
        elif resolved_type == "Phylogeny[Rooted]":
            target = out_path or (out_dir / f"{out_pfx}_tree.nwk")
            try:
                text = raw_payload.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise InteropRefused(f"tree.nwk dentro de .qza não está em UTF-8: {exc}") from None
            sha = write_text_atomic(target, text)
            artifacts["exported"] = {"path": str(target), "sha256": sha}
            details = {"newick_bytes": len(raw_payload)}
        else:  # DistanceMatrix
            target = out_path or (out_dir / f"{out_pfx}_distance_matrix.tsv")
            try:
                text = raw_payload.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise InteropRefused(f"distance-matrix.tsv dentro de .qza não está em UTF-8: {exc}") from None
            sha = write_text_atomic(target, text)
            dm = load_distance_matrix(target, InteropRefused)
            artifacts["exported"] = {"path": str(target), "sha256": sha}
            details = {"samples_count": int(dm.shape[0])}

    manifest_path = ws.metrics_dir / f"{out_pfx}.json"
    payload: dict[str, Any] = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "prefix": out_pfx,
        "direction": direction,
        "semantic_type": resolved_type,
        "qza_uuid": art_uuid,
        "details": details,
        "sources": {"input": {"path": str(input_path), "sha256": src_sha}},
        "artifacts": artifacts,
    }
    out_sha = write_json_atomic(manifest_path, payload)

    ws.ledger.append(
        "qza_interop_recorded",
        {
            "run": out_pfx,
            "direction": direction,
            "semantic_type": resolved_type,
            "qza_uuid": art_uuid,
            "details": details,
            "sources": payload["sources"],
            "artifacts": artifacts,
            "output": {"path": str(manifest_path), "sha256": out_sha},
        },
    )
    return {"output": {"path": str(manifest_path), "sha256": out_sha}, **payload}


# ---------------------------------------------------------------------------
# 3. Reproducible R script generator (`export-r-script`)
# ---------------------------------------------------------------------------


def _r_str(val: str) -> str:
    return '"' + val.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _r_header(
    *,
    target: str,
    ws_name: str,
    seed: int,
    pinned_files: dict[str, dict[str, str]],
) -> str:
    lines = [
        f"# Reproducible R analysis script generated by AmpliSentinel {__version__}",
        f"# Workspace: {ws_name} | Target: {target} | Seed: {seed}",
        "# Verifies SHA-256 checksums of all pinned input files before execution.",
        "",
        f"SEED <- {int(seed)}L",
        "set.seed(SEED)",
        "",
        "verify_sha256 <- function(path, pinned_sha256) {",
        "  if (!file.exists(path)) stop(sprintf('Missing input file: %s', path))",
        "  if (requireNamespace('digest', quietly = TRUE)) {",
        "    actual <- digest::digest(file = path, algo = 'sha256')",
        "    if (!identical(tolower(actual), tolower(pinned_sha256))) {",
        "      stop(sprintf('SHA-256 mismatch for %s: pinned %s, actual %s', path, pinned_sha256, actual))",
        "    }",
        "  } else {",
        "    message(sprintf('SHA-256 not checked for %s: R package digest is not installed', path))",
        "  }",
        "  invisible(TRUE)",
        "}",
        "",
        READ_LABELED_R,
        "# Pinned workspace inputs (path + SHA-256)",
    ]
    for key, info in sorted(pinned_files.items()):
        ukey = key.upper()
        lines.append(f"{ukey}_PATH <- {_r_str(info['path'])}")
        lines.append(f"{ukey}_SHA256 <- {_r_str(info['sha256'])}")
        lines.append(f"verify_sha256({ukey}_PATH, {ukey}_SHA256)")
    lines.append("")
    return "\n".join(lines)


def _render_r_phyloseq(
    *,
    ws_name: str,
    seed: int,
    pinned: dict[str, dict[str, str]],
    group_col: str,
) -> str:
    has_tax = "taxonomy" in pinned
    has_meta = "metadata" in pinned
    has_tree = "tree" in pinned
    body = [
        _r_header(target="phyloseq", ws_name=ws_name, seed=seed, pinned_files=pinned),
        "suppressPackageStartupMessages({",
        "  library(phyloseq)",
        "  library(ape)",
        "})",
        "",
        "otu_mat <- as.matrix(read_labeled(TABLE_PATH))",
        "components <- list(phyloseq::otu_table(otu_mat, taxa_are_rows = TRUE))",
    ]
    if has_meta:
        body.extend(
            [
                "meta_df <- read_labeled(METADATA_PATH)",
                "common_samples <- intersect(colnames(otu_mat), rownames(meta_df))",
                "cat('samples in both files:', length(common_samples), 'of', ncol(otu_mat), 'in the table and', nrow(meta_df), 'in the metadata\\n')",
                "stopifnot(length(common_samples) >= 2L)",
                "otu_mat <- otu_mat[, common_samples, drop = FALSE]",
                "meta_df <- meta_df[common_samples, , drop = FALSE]",
                "components[[1]] <- phyloseq::otu_table(otu_mat, taxa_are_rows = TRUE)",
                "components <- c(components, list(phyloseq::sample_data(meta_df)))",
            ]
        )
    if has_tax:
        body.extend(
            [
                "tax_mat <- as.matrix(read_labeled(TAXONOMY_PATH))",
                "common_taxa <- intersect(rownames(otu_mat), rownames(tax_mat))",
                "cat('features with taxonomy (the others are left out):', length(common_taxa), 'of', nrow(otu_mat), '\\n')",
                "tax_mat <- tax_mat[common_taxa, , drop = FALSE]",
                "components <- c(components, list(phyloseq::tax_table(tax_mat)))",
            ]
        )
    body.extend(
        [
            "ps <- do.call(phyloseq::phyloseq, components)",
            "print(ps)",
            "",
            "# Deterministic alpha diversity and Bray-Curtis PCoA",
            "alpha_df <- phyloseq::estimate_richness(ps, measures = c('Observed', 'Shannon', 'Chao1'))",
            "rownames(alpha_df) <- phyloseq::sample_names(ps)  # phyloseq turns 001 into X001",
            "ord_bc <- phyloseq::ordinate(ps, method = 'PCoA', distance = 'bray')",
            f"# Declared grouping variable: {group_col}",
            "print(head(alpha_df))",
            "print(ord_bc$values$Relative_eig[seq_len(min(5L, length(ord_bc$values$Relative_eig)))])",
        ]
    )
    if has_tree:
        body.extend(
            [
                "",
                "# phyloseq drops the features that the tree does not have, so what does not need it was done above.",
                "phy <- ape::read.tree(TREE_PATH)",
                "cat('features in the tree:', sum(phyloseq::taxa_names(ps) %in% phy$tip.label), 'of', phyloseq::ntaxa(ps), '\\n')",
                "ps_tree <- phyloseq::merge_phyloseq(ps, phyloseq::phy_tree(phy))",
                "print(ps_tree)",
            ]
        )
    body.extend(["", "sessionInfo()", ""])
    return "\n".join(body)


def _render_r_mia(
    *,
    ws_name: str,
    seed: int,
    pinned: dict[str, dict[str, str]],
    group_col: str,
    permutations: int,
) -> str:
    has_tax = "taxonomy" in pinned
    has_meta = "metadata" in pinned
    has_tree = "tree" in pinned
    body = [
        _r_header(target="mia", ws_name=ws_name, seed=seed, pinned_files=pinned),
        "suppressPackageStartupMessages({",
        "  library(TreeSummarizedExperiment)",
        "  library(mia)",
        "  library(scater)",
        "})",
        "",
        "# The results go to the folder of this script, or to the current folder when it runs line by line.",
        "this_file <- gsub('~+~', ' ', sub('^--file=', '', grep('^--file=', commandArgs(), value = TRUE)), fixed = TRUE)",
        "OUT_DIR <- if (length(this_file)) dirname(this_file[1]) else getwd()",
        "",
        "counts <- as.matrix(read_labeled(TABLE_PATH))",
    ]
    if has_meta:
        body.extend(
            [
                "col_df <- read_labeled(METADATA_PATH)",
                "common_samples <- intersect(colnames(counts), rownames(col_df))",
                "cat('samples in both files:', length(common_samples), 'of', ncol(counts), 'in the table and', nrow(col_df), 'in the metadata\\n')",
                "counts <- counts[, common_samples, drop = FALSE]",
                "col_df <- col_df[common_samples, , drop = FALSE]",
            ]
        )
    else:
        body.append("col_df <- S4Vectors::DataFrame(row.names = colnames(counts))")
    if has_tax:
        body.extend(
            [
                "row_df <- read_labeled(TAXONOMY_PATH)",
                "cat('features with taxonomy:', sum(rownames(counts) %in% rownames(row_df)), 'of', nrow(counts), '\\n')",
                "row_df <- row_df[match(rownames(counts), rownames(row_df)), , drop = FALSE]",
                "rownames(row_df) <- rownames(counts)",
            ]
        )
    else:
        body.append("row_df <- S4Vectors::DataFrame(row.names = rownames(counts))")
    body.extend(
        [
            "tse <- TreeSummarizedExperiment(assays = list(counts = counts), colData = col_df, rowData = row_df)",
            "",
            "tse <- mia::transformAssay(tse, assay.type = 'counts', method = 'relabundance')",
            "tse <- mia::transformAssay(tse, assay.type = 'counts', method = 'clr', pseudocount = 0.5)",
            "tse <- mia::addAlpha(tse, assay.type = 'counts', index = c('observed', 'shannon'))",
            "# ntop: without it, only the 500 features that vary most enter the distances",
            "tse <- scater::runMDS(tse, assay.type = 'relabundance', FUN = vegan::vegdist, method = 'bray', ntop = nrow(tse), name = 'PCoA_Bray')",
        ]
    )
    if has_tree:
        body.extend(
            [
                "",
                "# A tree leaves out the features that it does not have, so what does not need it was done above.",
                "row_tree <- ape::read.tree(TREE_PATH)",
                "in_tree <- rownames(tse) %in% row_tree$tip.label",
                "cat('features in the tree:', sum(in_tree), 'of', nrow(tse), '\\n')",
                "stopifnot(sum(in_tree) >= 2L)",
                "tse_tree <- tse[in_tree, ]",
                "rowTree(tse_tree) <- row_tree",
                "tse_tree <- mia::addAlpha(tse_tree, assay.type = 'counts', index = 'faith')",
                "tse_tree <- scater::runMDS(tse_tree, assay.type = 'counts', FUN = mia::getDissimilarity, method = 'unifrac', tree = rowTree(tse_tree), ntop = nrow(tse_tree), name = 'PCoA_UniFrac')",
                "if (all(in_tree)) {",
                "  tse <- tse_tree",
                "} else {",
                "  cat('tse has all the features and no tree; tse_tree has the features of the tree, Faith and UniFrac\\n')",
                "  saveRDS(tse_tree, file.path(OUT_DIR, 'tse_tree.rds'))",
                "}",
            ]
        )
    if has_meta:
        body.extend(
            [
                "",
                f"GROUP_COL <- {_r_str(group_col)}",
                f"PERMUTATIONS <- {int(permutations)}L",
                "if (GROUP_COL %in% colnames(col_df)) {",
                "  group <- trimws(as.character(col_df[[GROUP_COL]]))",
                "  has_value <- !(is.na(group) | tolower(group) %in% c('', 'na', 'n/a', 'nan', 'none', 'null'))",
                "  cat('samples without a value in', GROUP_COL, 'left out of PERMANOVA:', sum(!has_value), '\\n')",
                "  tse_group <- tse[, has_value]",
                "  tse_group$group_tested <- factor(group[has_value])",
                "  set.seed(SEED)",
                "  print(mia::getPERMANOVA(tse_group, assay.type = 'relabundance', formula = x ~ group_tested, method = 'bray', permutations = PERMUTATIONS))",
                "} else {",
                "  cat('PERMANOVA not run: the metadata have no column', GROUP_COL, '\\n')",
                "}",
            ]
        )
    body.extend(
        [
            "",
            "print(tse)",
            "saveRDS(tse, file.path(OUT_DIR, 'tse.rds'))  # opens in R with readRDS, and in miaDash",
            "",
            "sessionInfo()",
            "",
        ]
    )
    return "\n".join(body)


def _render_r_spieceasi(
    *,
    ws_name: str,
    seed: int,
    pinned: dict[str, dict[str, str]],
    min_prevalence: float = 0.2,
) -> str:
    body = [
        _r_header(target="spieceasi", ws_name=ws_name, seed=seed, pinned_files=pinned),
        "suppressPackageStartupMessages({",
        "  library(SpiecEasi)",
        "  library(igraph)",
        "})",
        "",
        "counts <- as.matrix(read_labeled(TABLE_PATH))",
        f"MIN_PREV <- {float(min_prevalence)}",
        "prev <- rowMeans(counts > 0)",
        "counts_filt <- counts[prev >= MIN_PREV, , drop = FALSE]",
        "stopifnot(nrow(counts_filt) >= 3L, ncol(counts_filt) >= 4L)",
        "",
        "# SpiecEasi Meinshausen-Buhlmann (MB) sparse compositional network",
        "set.seed(SEED)",
        "se_mb <- SpiecEasi::spiec.easi(",
        "  t(counts_filt),",
        "  method = 'mb',",
        "  lambda.min.ratio = 1e-2,",
        "  nlambda = 20L,",
        "  pulsar.params = list(rep.num = 20L, seed = SEED)",
        ")",
        "ig_mb <- SpiecEasi::adj2igraph(SpiecEasi::getRefit(se_mb), vertex.attr = list(name = rownames(counts_filt)))",
        "print(ig_mb)",
        "",
        "# Optional NetCoMi construction (runs when NetCoMi is installed and loads)",
        "netcomi_loads <- tryCatch({",
        "  loadNamespace('NetCoMi')",
        "  TRUE",
        "}, error = function(e) {",
        "  cat('NetCoMi part not run:', conditionMessage(e), '\\n')",
        "  FALSE",
        "})",
        "if (netcomi_loads) {",
        "  set.seed(SEED)",
        "  net_nc <- NetCoMi::netConstruct(",
        "    t(counts_filt),",
        "    measure = 'sparcc',",
        "    normMethod = 'none',",
        "    zeroMethod = 'none',",
        "    sparsMethod = 'threshold',",
        "    thresh = 0.3,",
        "    seed = SEED",
        "  )",
        "  cat('NetCoMi (SparCC, absolute correlation >= 0.3), edges:', NROW(net_nc$edgelist1), '\\n')",
        "  print(net_nc$edgelist1)",
        "}",
        "",
        "sessionInfo()",
        "",
    ]
    return "\n".join(body)


def _render_r_vegan(
    *,
    ws_name: str,
    seed: int,
    pinned: dict[str, dict[str, str]],
    group_col: str,
    permutations: int = 999,
) -> str:
    has_dist = "distance_matrix" in pinned
    has_meta = "metadata" in pinned
    body = [
        _r_header(target="vegan", ws_name=ws_name, seed=seed, pinned_files=pinned),
        "suppressPackageStartupMessages({",
        "  library(vegan)",
        "})",
        "",
        f"PERMUTATIONS <- {int(permutations)}L",
        f"GROUP_COL <- {_r_str(group_col)}",
    ]
    if has_dist:
        body.extend(
            [
                "dist_mat <- as.matrix(read_labeled(DISTANCE_MATRIX_PATH))",
                "d_obj <- as.dist(dist_mat)",
                "sample_ids <- rownames(dist_mat)",
            ]
        )
    else:
        body.extend(
            [
                "counts <- as.matrix(read_labeled(TABLE_PATH))",
                "d_obj <- vegan::vegdist(t(counts), method = 'bray')",
                "sample_ids <- colnames(counts)",
            ]
        )
    if has_meta:
        body.extend(
            [
                "meta_df <- read_labeled(METADATA_PATH)",
                "stopifnot(GROUP_COL %in% colnames(meta_df))",
                "common_samples <- intersect(sample_ids, rownames(meta_df))",
                "cat('samples in both files:', length(common_samples), 'of', length(sample_ids), 'in the distances and', nrow(meta_df), 'in the metadata\\n')",
                "group <- trimws(as.character(meta_df[common_samples, GROUP_COL]))",
                "has_value <- !(is.na(group) | tolower(group) %in% c('', 'na', 'n/a', 'nan', 'none', 'null'))",
                "cat('samples without a value in', GROUP_COL, 'left out:', sum(!has_value), '\\n')",
                "common_samples <- common_samples[has_value]",
                "group_df <- data.frame(group = factor(group[has_value]), row.names = common_samples)",
                "d_sub <- as.dist(as.matrix(d_obj)[common_samples, common_samples])",
                "fml <- d_sub ~ group",
                "",
                "# PERMANOVA (adonis2) and PERMDISP (betadisper)",
                "set.seed(SEED)",
                "perm_res <- vegan::adonis2(fml, data = group_df, permutations = PERMUTATIONS)",
                "print(perm_res)",
                "set.seed(SEED)",
                "disp_res <- vegan::betadisper(d_sub, group_df$group)",
                "print(vegan::permutest(disp_res, permutations = PERMUTATIONS))",
                "",
                "# Constrained ordination (capscale / db-RDA)",
                "cap_res <- vegan::capscale(fml, data = group_df)",
                "print(vegan::RsquareAdj(cap_res))",
            ]
        )
    else:
        body.extend(
            [
                "pcoa_res <- stats::cmdscale(d_obj, k = min(5L, length(sample_ids) - 1L), eig = TRUE)",
                "print(head(pcoa_res$points))",
            ]
        )
    body.extend(["", "sessionInfo()", ""])
    return "\n".join(body)


def run_export_r_script(
    ws: Workspace,
    *,
    target: str = "phyloseq",
    table_path: Path | None = None,
    metadata_path: Path | None = None,
    taxonomy_path: Path | None = None,
    tree_path: Path | None = None,
    dist_path: Path | None = None,
    group_col: str = "diagnosis",
    permutations: int = 999,
    seed: int = 42,
    out_dir: Path | None = None,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Generate deterministic R scripts pinning workspace file paths, SHA-256 checks & seed."""
    if target not in R_TARGETS:
        raise InteropRefused(f"target inválido: {target!r}; aceitos: {', '.join(R_TARGETS)}")
    if not isinstance(permutations, int) or isinstance(permutations, bool) or permutations < 19:
        raise InteropRefused("permutations precisa ser inteiro >= 19")
    if table_path is None and dist_path is None:
        raise InteropRefused("informe --table (ou --dist para --target vegan)")
    if target in ("phyloseq", "mia", "spieceasi", "all") and table_path is None:
        raise InteropRefused(f"--target {target} exige --table")

    pinned: dict[str, dict[str, str]] = {}
    for key, path in (
        ("table", table_path),
        ("metadata", metadata_path),
        ("taxonomy", taxonomy_path),
        ("tree", tree_path),
        ("distance_matrix", dist_path),
    ):
        if path is not None:
            if not path.is_file():
                raise InteropRefused(f"arquivo '{key}' não encontrado: {path}")
            pinned[key] = {"path": str(path.resolve()), "sha256": sha256_file(path)}

    out_pfx = safe_prefix(prefix, InteropRefused) or f"r_script_{target}"
    script_dir = out_dir or (ws.home / "interop" / out_pfx)
    script_dir.mkdir(parents=True, exist_ok=True)

    selected = ("phyloseq", "mia", "spieceasi", "vegan") if target == "all" else (target,)
    artifacts: dict[str, dict[str, str]] = {}
    for tgt in selected:
        if tgt == "phyloseq":
            code = _render_r_phyloseq(ws_name=ws.name, seed=seed, pinned=pinned, group_col=group_col)
        elif tgt == "mia":
            code = _render_r_mia(
                ws_name=ws.name, seed=seed, pinned=pinned, group_col=group_col, permutations=permutations)
        elif tgt == "spieceasi":
            code = _render_r_spieceasi(ws_name=ws.name, seed=seed, pinned=pinned)
        else:
            code = _render_r_vegan(
                ws_name=ws.name,
                seed=seed,
                pinned=pinned,
                group_col=group_col,
                permutations=permutations,
            )
        spath = script_dir / f"run_{tgt}.R"
        artifacts[tgt] = {"path": str(spath), "sha256": write_text_atomic(spath, code)}

    manifest_path = ws.metrics_dir / f"{out_pfx}.json"
    payload: dict[str, Any] = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "prefix": out_pfx,
        "target": target,
        "targets_generated": list(selected),
        "group_col": group_col,
        "permutations": int(permutations),
        "seed": int(seed),
        "sources": pinned,
        "artifacts": artifacts,
    }
    out_sha = write_json_atomic(manifest_path, payload)

    ws.ledger.append(
        "r_script_exported",
        {
            "run": out_pfx,
            "target": target,
            "targets_generated": list(selected),
            "seed": int(seed),
            "sources": pinned,
            "artifacts": artifacts,
            "output": {"path": str(manifest_path), "sha256": out_sha},
        },
    )
    return {"output": {"path": str(manifest_path), "sha256": out_sha}, **payload}
