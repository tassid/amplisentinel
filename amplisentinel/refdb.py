"""Reference database registry and MD5/SHA-256 integrity auditor.

`amplisentinel refdb` tracks biological reference databases (SILVA, GTDB, UNITE,
Greengenes2, PR2, Kraken2, CARD, VFDB, PlasticDB, etc.) in `.amplisentinel/refdb.json`,
verifying checksums on registration and on demand, and detecting version
mismatches across entries of the same database family.

Data and hashes only; never chooses a database version for the researcher.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .common import md5_file, sha256_file, utc_iso, write_json_atomic
from .workspace import Workspace

DB_TYPES = (
    "silva",
    "gtdb",
    "unite",
    "greengenes2",
    "pr2",
    "kraken2",
    "card",
    "vfdb",
    "plasticdb",
    "other",
)


class RefDBRefused(Exception):
    """Reference database operation could not proceed."""


def _registry_path(ws: Workspace) -> Path:
    return ws.home / "refdb.json"


def load_registry(ws: Workspace) -> dict[str, Any]:
    path = _registry_path(ws)
    if not path.exists():
        return {"workspace": ws.name, "updated_at": None, "databases": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def register_refdb(
    ws: Workspace,
    *,
    name: str,
    file_path: Path,
    db_type: str,
    version: str,
    marker: str | None = None,
    expected_md5: str | None = None,
    tool_compat: str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Register one reference database file with MD5/SHA-256 verification."""
    clean_name = name.strip()
    if not clean_name:
        raise RefDBRefused("nome do banco de referência não pode ser vazio")
    if db_type not in DB_TYPES:
        raise RefDBRefused(f"db_type desconhecido: {db_type}; aceitos: {', '.join(DB_TYPES)}")
    if not version.strip():
        raise RefDBRefused("versão do banco de referência não pode ser vazia")
    resolved = file_path.expanduser().resolve()
    if not resolved.exists() or not resolved.is_file():
        raise RefDBRefused(f"arquivo de banco de referência não encontrado: {resolved}")

    actual_md5 = md5_file(resolved)
    actual_sha = sha256_file(resolved)
    size_bytes = resolved.stat().st_size

    if expected_md5 is not None:
        exp = expected_md5.strip().lower()
        if actual_md5.lower() != exp:
            ws.ledger.append(
                "error",
                {
                    "run": "refdb",
                    "name": clean_name,
                    "path": str(resolved),
                    "reason": "MD5 divergente ao registrar banco de referência",
                    "md5_expected": exp,
                    "md5_obtained": actual_md5,
                },
            )
            raise RefDBRefused(
                f"MD5 divergente para {clean_name}: esperado {exp}, obtido {actual_md5}"
            )

    reg = load_registry(ws)
    now = utc_iso()
    entry = {
        "name": clean_name,
        "db_type": db_type,
        "version": version.strip(),
        "marker": marker.strip() if marker else None,
        "tool_compat": tool_compat.strip() if tool_compat else None,
        "notes": notes.strip() if notes else None,
        "path": str(resolved),
        "bytes": size_bytes,
        "md5": actual_md5,
        "sha256": actual_sha,
        "expected_md5_verified": expected_md5 is not None,
        "registered_at": now,
    }
    reg["workspace"] = ws.name
    reg["updated_at"] = now
    reg.setdefault("databases", {})[clean_name] = entry

    reg_path = _registry_path(ws)
    reg_sha = write_json_atomic(reg_path, reg)

    ws.ledger.append(
        "refdb_registered",
        {
            "run": "refdb",
            "name": clean_name,
            "db_type": db_type,
            "version": entry["version"],
            "marker": entry["marker"],
            "tool_compat": entry["tool_compat"],
            "path": str(resolved),
            "bytes": size_bytes,
            "md5": actual_md5,
            "sha256": actual_sha,
            "expected_md5_verified": entry["expected_md5_verified"],
            "registry": {"path": str(reg_path), "sha256": reg_sha},
        },
    )
    return {
        "entry": entry,
        "registry": {"path": str(reg_path), "sha256": reg_sha},
    }


def verify_refdbs(ws: Workspace, *, name: str | None = None) -> dict[str, Any]:
    """Re-hash registered reference databases and report integrity and version consistency."""
    reg = load_registry(ws)
    dbs = reg.get("databases") or {}
    if not dbs:
        raise RefDBRefused("nenhum banco de referência registrado neste workspace")

    if name is not None:
        if name not in dbs:
            raise RefDBRefused(f"banco de referência desconhecido: {name}")
        target_names = [name]
    else:
        target_names = sorted(dbs.keys())

    results: list[dict[str, Any]] = []
    ok_count = 0
    for db_name in target_names:
        entry = dbs[db_name]
        p = Path(entry["path"])
        if not p.exists() or not p.is_file():
            results.append(
                {
                    "name": db_name,
                    "db_type": entry["db_type"],
                    "version": entry["version"],
                    "path": entry["path"],
                    "exists": False,
                    "ok": False,
                    "reason": "arquivo ausente no disco",
                }
            )
            continue
        cur_md5 = md5_file(p)
        cur_sha = sha256_file(p)
        cur_bytes = p.stat().st_size
        md5_ok = cur_md5 == entry["md5"]
        sha_ok = cur_sha == entry["sha256"]
        bytes_ok = cur_bytes == entry["bytes"]
        is_ok = md5_ok and sha_ok and bytes_ok
        if is_ok:
            ok_count += 1
        results.append(
            {
                "name": db_name,
                "db_type": entry["db_type"],
                "version": entry["version"],
                "marker": entry.get("marker"),
                "path": entry["path"],
                "exists": True,
                "md5_match": md5_ok,
                "sha256_match": sha_ok,
                "bytes_match": bytes_ok,
                "ok": is_ok,
                "md5_expected": entry["md5"],
                "md5_obtained": cur_md5,
                "sha256_expected": entry["sha256"],
                "sha256_obtained": cur_sha,
            }
        )

    # Detect multiple versions registered under the same db_type
    versions_by_type: dict[str, set[str]] = {}
    for entry in dbs.values():
        versions_by_type.setdefault(entry["db_type"], set()).add(entry["version"])
    multi_version_types = {
        dt: sorted(vs) for dt, vs in sorted(versions_by_type.items()) if len(vs) > 1
    }

    reg_path = _registry_path(ws)
    out_path = ws.metrics_dir / "refdb_verification.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "checked": len(results),
        "ok_count": ok_count,
        "failed_count": len(results) - ok_count,
        "all_ok": ok_count == len(results),
        "multi_version_types": multi_version_types,
        "registry": {"path": str(reg_path), "sha256": sha256_file(reg_path)},
        "results": results,
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "refdb_verified",
        {
            "run": "refdb",
            "checked": len(results),
            "ok_count": ok_count,
            "failed_count": len(results) - ok_count,
            "all_ok": payload["all_ok"],
            "multi_version_types": multi_version_types,
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {
        "output": {"path": str(out_path), "sha256": out_sha},
        **payload,
    }
