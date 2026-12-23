"""Unit, CLI, integrity, tamper-detection and MCP tests for `submission-prep` & `submission-verify`."""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from amplisentinel import cli, mixs_export, queries, submission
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


def test_submission_verify_reads_the_files_of_its_own_project(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_original")
    meta_p, fq_dir = _valid_meta_and_fastqs(tmp_path)
    own = ws.root / "runs" / "P1" / "fastq"
    own.parent.mkdir(parents=True, exist_ok=True)
    fq_dir.rename(own)
    submission.run_submission_prep(
        ws, metadata_path=meta_p, fastq_dir=own, portal="both", package="mimarks-soil",
        layout="paired", study_accession="PRJEB99999",
    )
    shutil.copytree(ws.root, tmp_path / "ws_copy")
    copy = Workspace.open(tmp_path / "ws_copy")
    same = submission.run_submission_verify(copy)
    assert same["integrity_ok"] is True and same["webin_manifests_checked"] == 2 and same["fastqs_checked"] == 4
    assert str(ws.root) not in json.dumps(same)

    # A change in the copy is found, and one in the original does not count for the copy.
    _write_gz_fastq(copy.root / "runs" / "P1" / "fastq" / "S1_R1.fastq.gz", "other")
    assert submission.run_submission_verify(copy)["fastq_checksum_mismatches"] == 1
    assert submission.run_submission_verify(ws)["integrity_ok"] is True

    # Moved: the old folder does not exist any more.
    ws.root.rename(tmp_path / "ws_moved")
    assert submission.run_submission_verify(Workspace.open(tmp_path / "ws_moved"))["integrity_ok"] is True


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
    assert ver["artifacts_checked"] == 7
    assert ver["webin_manifests_checked"] == 2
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


def test_fastq_files_go_to_the_sample_their_name_writes(tmp_path: Path) -> None:
    from amplisentinel.fastq_names import match_samples

    got, orphans = match_samples(
        ["S1_2_R1.fastq.gz", "S1_2_R2.fastq.gz", "S1_R1.fastq.gz", "S1_R2.fastq.gz", "S10_S3_L001_R1_001.fastq.gz",
         "S10_S3_L001_I1_001.fastq.gz", "S3_V4_R1.fastq.gz", "S1_9_R1.fastq.gz", "notes.txt"],
        ["S1", "S1_2", "S10", "S3"],
    )
    assert (got["S1"].r1, got["S1"].r2) == (["S1_R1.fastq.gz"], ["S1_R2.fastq.gz"])
    assert (got["S1_2"].r1, got["S1_2"].r2) == (["S1_2_R1.fastq.gz"], ["S1_2_R2.fastq.gz"])
    assert got["S10"].r1 == ["S10_S3_L001_R1_001.fastq.gz"]
    assert got["S3"].extra_text == ["S3_V4_R1.fastq.gz"]
    assert orphans == ["S10_S3_L001_I1_001.fastq.gz", "S1_9_R1.fastq.gz"]

    # A single file named like the whole ID, even when the ID ends like a mate
    got, orphans = match_samples(["P_1.fastq", "P_2.fastq"], ["P_1", "P_2"])
    assert got["P_1"].r1 == ["P_1.fastq"] and got["P_2"].r1 == ["P_2.fastq"] and orphans == []


def test_submission_names_unclear_files_and_keeps_declared_terms(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_terms")
    meta_p, fq_dir = _valid_meta_and_fastqs(tmp_path)
    df = pd.read_csv(meta_p, sep="\t", dtype=str)
    df.loc[0, ["collection_date", "lat_lon", "geo_loc_name"]] = [
        "missing: human-identifiable", "not collected", "missing: third party data"]
    df.loc[1, ["geo_loc_name", "env_medium"]] = ["Micronesia, Federated States of: Yap", "gut [NCBITaxon:9606]"]
    df.to_csv(meta_p, sep="\t", index=False)
    _write_gz_fastq(fq_dir / "S2_L002_R1_001.fastq.gz")

    prep = submission.run_submission_prep(ws, metadata_path=meta_p, fastq_dir=fq_dir)
    assert prep["instrument"] == "" and prep["blank_declarations"] == ["study_accession", "instrument"]
    assert [i["check_code"] for i in prep["issues"]] == ["several_fastq_files_for_one_mate"]
    assert "S2_L002_R1_001.fastq.gz" in prep["issues"][0]["value"]
    assert prep["summary"]["declared_missing_by_field"] == {"collection_date": 1, "geo_loc_name": 1, "lat_lon": 1}
    ena = pd.read_csv(prep["artifacts"]["ena_samples"]["path"], sep="\t", dtype=str).set_index("sample_alias")
    assert ena.loc["S1", "geographic location (latitude)"] == "not collected"
    assert ena.loc["S1", "geographic location (country and/or sea)"] == "missing: third party data"
    assert ena.loc["S1", "collection date"] == "missing: human-identifiable"
    assert ena.loc["S2", "geographic location (region and locality)"] == "Yap"

    # Webin manifests are covered by the check, and one left by another run is named
    manifests = Path(prep["out_dir"]) / "ena_webin_manifests"
    (manifests / "S1.manifest").write_text("STUDY\tX\n", encoding="utf-8")
    ver = submission.run_submission_verify(ws)
    assert ver["integrity_ok"] is False and ver["webin_manifest_mismatches"] == 1
    df.iloc[[1]].to_csv(meta_p, sep="\t", index=False)
    again = submission.run_submission_prep(ws, metadata_path=meta_p)
    assert again["summary"]["webin_manifests_not_from_this_run"] == ["S1.manifest"]


@pytest.mark.parametrize("names", [["../S1"], ["a/b"], ["S1", "s1"], [" "]])
def test_sample_names_that_cannot_be_files_are_refused(tmp_path: Path, names: list[str]) -> None:
    ws = _ws(tmp_path, "ws_names")
    meta_p = tmp_path / "m.tsv"
    pd.DataFrame({"sample_name": names, "organism": "soil metagenome"}).to_csv(meta_p, sep="\t", index=False)
    with pytest.raises(submission.SubmissionRefused):
        submission.run_submission_prep(ws, metadata_path=meta_p)
    assert not list(tmp_path.rglob("*.manifest"))


def test_cells_and_column_names_with_line_breaks_stay_in_their_row(tmp_path):
    ws = _ws(tmp_path)
    meta = tmp_path / "m.csv"
    meta.write_bytes(b'sample_name,organism,"depth\n(cm)"\na,soil,"10\r\nto 20"\nb,soil,"5\tcm"\n')
    sheets = [
        mixs_export.run_mixs_export(ws, metadata_path=meta)["artifacts"]["biosample_tsv"]["path"],
        submission.run_submission_prep(ws, metadata_path=meta)["artifacts"]["ncbi_biosample"]["path"],
    ]
    for sheet in sheets:
        rows = [line.split("\t") for line in Path(sheet).read_text(encoding="utf-8").splitlines()]
        assert [len(r) for r in rows] == [len(rows[0])] * 3
        assert [r[rows[0].index("depth (cm)")] for r in rows] == ["depth (cm)", "10 to 20", "5 cm"]
