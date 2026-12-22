"""Unit, CLI, integrity, tamper-detection and MCP tests for `submission-prep` & `submission-verify`."""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from amplisentinel import cli, queries, submission
from amplisentinel.cli_help import fill_missing_help
from amplisentinel.mcp_server import build_server
from amplisentinel.workspace import Workspace
from tests._opinion import assert_no_opinion

OPINION_WORDS = [
    "good",
    "bad",
    "suspicious",
    "expected",
    "recommend",
    "should",
    "significant",
    "bom",
    "ruim",
    "suspeito",
    "recomenda",
    "significativo",
]


def _ws(tmp_path: Path, name: str = "ws_sub") -> Workspace:
    ws_dir = tmp_path / name
    assert cli.main(["new", str(ws_dir), "--name", name]) == 0
    return Workspace.open(ws_dir)


def _write_gz_fastq(path: Path, seq_id: str = "read1", seq: str = "ACGTACGTACGT") -> None:
    content = f"@{seq_id}\n{seq}\n+\n{'I' * len(seq)}\n".encode("ascii")
    with gzip.GzipFile(path, mode="wb", mtime=0) as fh:
        fh.write(content)


def _valid_meta_and_fastqs(tmp_path: Path) -> tuple[Path, Path]:
    meta_p = tmp_path / "metadata.tsv"
    pd.DataFrame(
        [
            {
                "sample_name": "S1",
                "organism": "soil metagenome",
                "collection_date": "2024-06-15",
                "geo_loc_name": "Brazil: Sao Paulo",
                "lat_lon": "23.5505 S 46.6333 W",
                "env_broad_scale": "terrestrial biome [ENVO:00000446]",
                "env_local_scale": "agricultural field [ENVO:00000114]",
                "env_medium": "soil [ENVO:00001998]",
                "depth": "0.10 m",
                "elev": "760 m",
            },
            {
                "sample_name": "S2",
                "organism": "soil metagenome",
                "collection_date": "2024-06-16/2024-06-20",
                "geo_loc_name": "Brazil: Parana",
                "lat_lon": "-25.4284 -49.2733",
                "env_broad_scale": "terrestrial biome [ENVO:00000446]",
                "env_local_scale": "agricultural field [ENVO:00000114]",
                "env_medium": "soil [ENVO:00001998]",
                "depth": "0.15 m",
                "elev": "935 m",
            },
        ]
    ).to_csv(meta_p, sep="\t", index=False)

    fq_dir = tmp_path / "fastqs"
    fq_dir.mkdir()
    for sid in ("S1", "S2"):
        _write_gz_fastq(fq_dir / f"{sid}_R1.fastq.gz", f"{sid}_1")
        _write_gz_fastq(fq_dir / f"{sid}_R2.fastq.gz", f"{sid}_2")
    return meta_p, fq_dir


def test_iso_date_and_lat_lon_validators() -> None:
    assert submission.validate_iso_date("2024") is True
    assert submission.validate_iso_date("2024-02") is True
    assert submission.validate_iso_date("2024-02-29") is True  # leap year
    assert submission.validate_iso_date("2023-02-29") is False  # non-leap year
    assert submission.validate_iso_date("2024-02-30") is False
    assert submission.validate_iso_date("2024-13-01") is False
    assert submission.validate_iso_date("2024-06-10/2024-06-15") is True
    assert submission.validate_iso_date("2024-06-15/2024-06-10") is False
    assert submission.validate_iso_date("15/06/2024") is False

    ok1, lat1, lon1 = submission.parse_lat_lon("23.5505 S 46.6333 W")
    assert ok1 is True and lat1 == pytest.approx(-23.5505) and lon1 == pytest.approx(-46.6333)
    ok2, lat2, lon2 = submission.parse_lat_lon("52.2297, 21.0122")
    assert ok2 is True and lat2 == pytest.approx(52.2297) and lon2 == pytest.approx(21.0122)
    assert submission.parse_lat_lon("95.0 N 10.0 E")[0] is False
    assert submission.parse_lat_lon("10.0 N 190.0 E")[0] is False
    assert submission.parse_lat_lon("not-a-coord")[0] is False


def test_submission_prep_and_verify_clean_roundtrip(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_ok")
    meta_p, fq_dir = _valid_meta_and_fastqs(tmp_path)

    prep = submission.run_submission_prep(
        ws,
        metadata_path=meta_p,
        fastq_dir=fq_dir,
        portal="both",
        package="mimarks-soil",
        layout="paired",
        study_accession="PRJEB99999",
    )
    assert prep["local_only"] is True
    assert prep["submitted"] is False
    sm = prep["summary"]
    assert sm["samples_count"] == 2
    assert sm["fastq_files_checksummed"] == 4
    assert sm["total_issues_count"] == 0
    assert sm["webin_manifests_written"] == 2
    assert_no_opinion(json.dumps(prep, ensure_ascii=False), OPINION_WORDS)

    # Check exact MD5 & SHA-256 recorded in fastq_checksums.tsv
    chk_df = pd.read_csv(prep["artifacts"]["fastq_checksums"]["path"], sep="\t")
    assert len(chk_df) == 4
    s1_r1 = fq_dir / "S1_R1.fastq.gz"
    row_s1_r1 = chk_df.loc[chk_df["filename"] == "S1_R1.fastq.gz"].iloc[0]
    assert row_s1_r1["md5"] == hashlib.md5(s1_r1.read_bytes()).hexdigest()
    assert row_s1_r1["sha256"] == hashlib.sha256(s1_r1.read_bytes()).hexdigest()
    assert bool(row_s1_r1["gzip_valid"]) is True
    assert bool(row_s1_r1["fastq_header_ok"]) is True

    # Check ENA Webin manifest content
    m_file = Path(prep["out_dir"]) / "ena_webin_manifests" / "S1.manifest"
    assert m_file.is_file()
    m_txt = m_file.read_text(encoding="utf-8")
    assert "STUDY\tPRJEB99999" in m_txt
    assert "SAMPLE\tS1" in m_txt
    assert "FASTQ\tS1_R1.fastq.gz" in m_txt
    assert "FASTQ\tS1_R2.fastq.gz" in m_txt

    # Verify passes with zero mismatches
    ver = submission.run_submission_verify(ws)
    assert ver["integrity_ok"] is True
    assert ver["artifacts_checked"] == 6
    assert ver["artifact_mismatches"] == 0
    assert ver["fastqs_checked"] == 4
    assert ver["fastqs_missing"] == 0
    assert ver["fastq_checksum_mismatches"] == 0
    assert ver["fastq_corrupt_count"] == 0
    assert ws.ledger.verify().ok


def test_submission_detects_mixs_violations_corrupt_gzip_and_tampering(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_bad")
    meta_p = tmp_path / "bad_meta.tsv"
    pd.DataFrame(
        [
            {
                "sample_name": "S1",
                "organism": "soil metagenome",
                "collection_date": "2024-02-30",  # invalid calendar day
                "geo_loc_name": "Brazil",
                "lat_lon": "99.0 N 10.0 E",  # out-of-bounds lat
                "env_broad_scale": "forest",  # missing ENVO CURIE
                "env_local_scale": "ENVO:00000114",
                "env_medium": "",  # missing required
            },
            {
                "sample_name": "S2",
                "organism": "soil metagenome",
                "collection_date": "2024-05-01",
                "geo_loc_name": "Brazil: SP",
                "lat_lon": "23.5 S 46.6 W",
                "env_broad_scale": "ENVO:00000446",
                "env_local_scale": "ENVO:00000114",
                "env_medium": "ENVO:00001998",
            },
        ]
    ).to_csv(meta_p, sep="\t", index=False)

    fq_dir = tmp_path / "fastqs_bad"
    fq_dir.mkdir()
    # S1 R1 corrupt gzip; S1 R2 missing; S2 R1 invalid FASTQ header (doesn't start with '@')
    (fq_dir / "S1_R1.fastq.gz").write_bytes(b"\x1f\x8bnot-a-valid-gzip-stream")
    with gzip.open(fq_dir / "S2_R1.fastq.gz", "wb") as fh:
        fh.write(b">FASTA_NOT_FASTQ\nACGT\n")
    _write_gz_fastq(fq_dir / "S2_R2.fastq.gz", "s2_r2")
    _write_gz_fastq(fq_dir / "ORPHAN_R1.fastq.gz", "orphan")

    prep = submission.run_submission_prep(
        ws, metadata_path=meta_p, fastq_dir=fq_dir, portal="both", package="mimarks-survey"
    )
    sm = prep["summary"]
    assert sm["missing_required_count"] == 1
    assert sm["invalid_format_count"] == 3  # bad date + bad lat_lon + missing ENVO
    assert sm["missing_fastq_r2_count"] == 1
    assert sm["corrupt_or_empty_fastq_count"] == 1
    assert sm["invalid_fastq_header_count"] == 1
    assert sm["orphan_fastq_files"] == ["ORPHAN_R1.fastq.gz"]

    # Now verify on a clean kit, then tamper with one FASTQ and one TSV -> detect both!
    ws2 = _ws(tmp_path, "ws_tamper")
    ok_meta, ok_fq = _valid_meta_and_fastqs(tmp_path / "clean_case" if False else tmp_path)
    prep2 = submission.run_submission_prep(ws2, metadata_path=ok_meta, fastq_dir=ok_fq)
    # Tamper with S1_R1.fastq.gz and ncbi_biosample.tsv
    _write_gz_fastq(ok_fq / "S1_R1.fastq.gz", "tampered_read", "TTTTTTTTTTTT")
    bs_p = Path(prep2["artifacts"]["ncbi_biosample"]["path"])
    bs_p.write_text(bs_p.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    ver2 = submission.run_submission_verify(ws2)
    assert ver2["integrity_ok"] is False
    assert ver2["artifact_mismatches"] == 1
    assert ver2["fastq_checksum_mismatches"] == 1
    assert ws2.ledger.verify().ok


def test_submission_cli_mcp_and_refusals(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ws = _ws(tmp_path, "ws_cli")
    meta_p, fq_dir = _valid_meta_and_fastqs(tmp_path)

    assert fill_missing_help(cli.build_parser()) == []

    rc = cli.main(
        [
            "-w", str(ws.root), "submission-prep",
            "--metadata", str(meta_p),
            "--fastq-dir", str(fq_dir),
            "--package", "mimarks-soil",
            "--portal", "both",
        ]
    )
    assert rc == 0
    out_p = capsys.readouterr().out
    assert "submission-prep" in out_p and "pendências=0" in out_p
    assert_no_opinion(out_p, OPINION_WORDS)

    rc_v = cli.main(["-w", str(ws.root), "submission-verify"])
    assert rc_v == 0
    out_v = capsys.readouterr().out
    assert "integrity_ok=True" in out_v
    assert_no_opinion(out_v, OPINION_WORDS)

    # Single-end ENA-only mode via CLI
    rc_se = cli.main(
        [
            "-w", str(ws.root), "submission-prep",
            "--metadata", str(meta_p), "--fastq-dir", str(fq_dir),
            "--portal", "ena", "--layout", "single", "--prefix", "submission_ena_se",
        ]
    )
    assert rc_se == 0
    capsys.readouterr()

    # show subcommands and catalog
    assert cli.main(["-w", str(ws.root), "show", "submission-prep"]) == 0
    sp = json.loads(capsys.readouterr().out)
    assert sp["submission_prep"]["summary"]["samples_count"] == 2

    assert cli.main(["-w", str(ws.root), "show", "submission-verify"]) == 0
    sv = json.loads(capsys.readouterr().out)
    assert sv["submission_verify"]["integrity_ok"] is True

    cat = queries.bioinfo_catalog(ws)
    assert cat["counts_by_kind"].get("submission_prep") == 2
    assert cat["counts_by_kind"].get("submission_verify") == 1

    # MCP tools
    pytest.importorskip("mcp")
    srv = build_server(ws)

    async def _go() -> None:
        r1 = json.loads((await srv.call_tool("submission_prep_report", {})).content[0].text)
        r2 = json.loads((await srv.call_tool("submission_verify_report", {})).content[0].text)
        assert r1["submission_prep"]["local_only"] is True
        assert r2["submission_verify"]["integrity_ok"] is True

    asyncio.run(_go())

    # Strict Latin-1 and empty refusals
    latin1 = tmp_path / "latin1.tsv"
    latin1.write_bytes("sample_name\torganism\nSção\tsoil\n".encode("latin-1"))
    with pytest.raises(submission.SubmissionRefused, match="não está em UTF-8"):
        submission.run_submission_prep(ws, metadata_path=latin1)

    empty = tmp_path / "empty.tsv"
    empty.write_bytes(b"")
    with pytest.raises(submission.SubmissionRefused, match="arquivo vazio"):
        submission.run_submission_prep(ws, metadata_path=empty)

    # Duplicate sample IDs refused
    dup = tmp_path / "dup.tsv"
    dup.write_text("sample_name\torganism\nS1\tsoil\nS1\tsoil\n", encoding="utf-8")
    with pytest.raises(submission.SubmissionRefused, match="duplicados"):
        submission.run_submission_prep(ws, metadata_path=dup)

    assert ws.ledger.verify().ok
