"""Tests for reference database registry and MD5/SHA-256 auditor."""

import json
import re

import pytest

from amplisentinel import refdb
from amplisentinel.cli import main
from amplisentinel.common import md5_file
from amplisentinel.workspace import Workspace


def test_refdb_register_verify_tamper_and_multi_version(tmp_path, capsys):
    db1 = tmp_path / "silva_138_1.qza"
    db1.write_bytes(b"silva-classifier-v138.1-payload")
    db2 = tmp_path / "silva_138_2.qza"
    db2.write_bytes(b"silva-classifier-v138.2-payload")

    ws = Workspace.create(tmp_path / "ws_refdb", name="bio")
    md5_1 = md5_file(db1)

    # Reject wrong expected MD5 and log error event
    with pytest.raises(refdb.RefDBRefused):
        refdb.register_refdb(
            ws,
            name="silva-bad",
            file_path=db1,
            db_type="silva",
            version="138.1",
            expected_md5="0" * 32,
        )
    assert ws.ledger.entries()[-1]["event"] == "error"

    # Register two SILVA versions -> triggers multi_version_types factual report
    r1 = refdb.register_refdb(
        ws,
        name="silva-138.1",
        file_path=db1,
        db_type="silva",
        version="138.1",
        marker="16S",
        expected_md5=md5_1,
        tool_compat="qiime2=2024.10",
    )
    assert r1["entry"]["expected_md5_verified"] is True

    refdb.register_refdb(
        ws,
        name="silva-138.2",
        file_path=db2,
        db_type="silva",
        version="138.2",
        marker="16S",
    )

    ver_ok = refdb.verify_refdbs(ws)
    assert ver_ok["all_ok"] is True
    assert ver_ok["ok_count"] == 2
    assert ver_ok["multi_version_types"] == {"silva": ["138.1", "138.2"]}

    # Tamper db2 on disk -> verify detects mismatch and CLI returns 1
    db2.write_bytes(b"corrupted-payload")
    assert main(["-w", str(ws.root), "refdb", "verify"]) == 1
    capsys.readouterr()
    assert main(["-w", str(ws.root), "show", "refdb"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert set(shown["refdb"]["databases"]) == {"silva-138.1", "silva-138.2"}

    raw = (ws.metrics_dir / "refdb_verification.json").read_text(encoding="utf-8").lower()
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw)
    assert ws.ledger.verify().ok


def test_cli_refdb_register_and_list(tmp_path):
    db = tmp_path / "unite.qza"
    db.write_bytes(b"unite-10")
    ws = Workspace.create(tmp_path / "ws_cli", name="bio")
    assert main([
        "-w", str(ws.root),
        "refdb", "register",
        "--name", "unite-10",
        "--path", str(db),
        "--db-type", "unite",
        "--version", "10.0",
        "--marker", "ITS",
    ]) == 0
    assert main(["-w", str(ws.root), "refdb", "list"]) == 0
    assert main(["-w", str(ws.root), "refdb", "verify", "--name", "unite-10"]) == 0
    assert main(["-w", str(ws.root), "verify"]) == 0
