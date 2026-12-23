"""Tests for biological sample metadata validation (QIIME 2 + MIxS/MIMARKS)."""

import json
import re

import pytest

from amplisentinel import metadata_check
from amplisentinel.cli import main
from amplisentinel.workspace import Workspace


def test_validate_metadata_clean_mixs_soil_and_cross_checks(tmp_path):
    meta = tmp_path / "clean_meta.tsv"
    meta.write_text(
        "sample-id\tcollection_date\tgeo_loc_name\tlat_lon\tenv_broad_scale\tenv_local_scale\tenv_medium\t"
        "target_gene\tpcr_primers\tdepth\telev\tph\ttot_org_carb\ttot_nitro\tstudy\n"
        "#q2:types\tcategorical\tcategorical\tcategorical\tcategorical\tcategorical\tcategorical\t"
        "categorical\tcategorical\tnumeric\tnumeric\tnumeric\tnumeric\tnumeric\tcategorical\n"
        "S1\t2025-05-10\tBrazil: Parana\t25.43 S 49.27 W\tENVO:00000446\tENVO:00000077\tENVO:00001998\t"
        "16S rRNA\t515F/806R\t0.1\t900\t6.4\t1.8\t0.15\tP1\n"
        "S2\t2025-05-11\tBrazil: Parana\t25.44 S 49.28 W\tENVO:00000446\tENVO:00000077\tENVO:00001998\t"
        "16S rRNA\t515F/806R\t0.1\t900\t6.8\t2.1\t0.18\tP1\n",
        encoding="utf-8",
    )
    fq_dir = tmp_path / "fq"
    fq_dir.mkdir()
    (fq_dir / "S1_1.fastq.gz").write_bytes(b"")
    (fq_dir / "S2_1.fastq.gz").write_bytes(b"")
    table = tmp_path / "table.tsv"
    table.write_text("ASV\tS1\tS2\nA1\t10\t20\n", encoding="utf-8")

    ws = Workspace.create(tmp_path / "ws_clean", name="bio")
    res = metadata_check.run_validate_metadata(
        ws,
        metadata_path=meta,
        mixs_package="mimarks-soil",
        required_cols=["study"],
        fastq_dir=fq_dir,
        table_path=table,
    )
    assert res["rows"] == 2
    assert res["issues_count"] == 0
    assert res["cross_checks"]["fastq"]["matched"] == 2
    assert res["cross_checks"]["table"]["matched"] == 2
    assert ws.ledger.entries()[-1]["event"] == "metadata_validated"
    assert ws.ledger.verify().ok


def test_validate_metadata_detects_duplicates_mixed_units_bad_mixs_and_mismatches(tmp_path):
    meta = tmp_path / "dirty_meta.tsv"
    meta.write_text(
        "sample_id\tcollection_date\tlat_lon\tenv_medium\tph\tsize\tnotes\n"
        "S1\t2025-05-10\t25.43 S 49.27 W\tENVO:00001998\t6.5\t100 um\tNA\n"
        "S1\tnot-a-date\t99.0 S 49.27 W\tsoil_no_curie\t18.2\t0.2 mm\t\n"
        "sample 3!\t2025-05-12\t-25.4, -49.2\tENVO:00001998\t7.0\t50 um\tmissing\n",
        encoding="utf-8",
    )
    fq_dir = tmp_path / "fq"
    fq_dir.mkdir()
    (fq_dir / "S1_1.fastq.gz").write_bytes(b"")
    (fq_dir / "EXTRA_1.fastq.gz").write_bytes(b"")

    ws = Workspace.create(tmp_path / "ws_dirty", name="bio")
    res = metadata_check.run_validate_metadata(
        ws,
        metadata_path=meta,
        mixs_package="mimarks-survey",
        fastq_dir=fq_dir,
    )
    codes = set(res["issue_counts_by_code"])
    assert "duplicate_sample_id" in codes
    assert "invalid_sample_id_chars" in codes
    assert "invalid_collection_date" in codes
    assert "invalid_lat_lon" in codes
    assert "missing_envo_curie" in codes
    assert "invalid_ph_value" in codes
    assert "mixed_units" in codes
    assert "mixed_missing_tokens" in codes
    assert "missing_mixs_column" in codes
    assert "metadata_samples_missing_fastq" in codes
    assert "fastq_samples_missing_metadata" in codes

    raw = (ws.metrics_dir / "metadata_validation.json").read_text(encoding="utf-8").lower()
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw)


def test_cli_validate_metadata_strict_and_show(tmp_path, capsys):
    meta = tmp_path / "m.tsv"
    meta.write_text("sample\tstudy\nS1\tP1\nS1\tP1\n", encoding="utf-8")
    ws = Workspace.create(tmp_path / "ws_cli", name="bio")
    assert main(["-w", str(ws.root), "validate-metadata", "--metadata", str(meta), "--strict"]) == 1
    capsys.readouterr()
    assert main(["-w", str(ws.root), "show", "metadata-validation"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["metadata_validation"]["issues_count"] >= 1
    assert main(["-w", str(ws.root), "verify"]) == 0


def test_validate_metadata_refusals(tmp_path):
    ws = Workspace.create(tmp_path / "ws_ref", name="bio")
    with pytest.raises(metadata_check.MetadataRefused):
        metadata_check.run_validate_metadata(ws, metadata_path=tmp_path / "nope.tsv")
    meta = tmp_path / "ok.tsv"
    meta.write_text("sample\nS1\n", encoding="utf-8")
    with pytest.raises(metadata_check.MetadataRefused):
        metadata_check.run_validate_metadata(ws, metadata_path=meta, mixs_package="unknown-pkg")


def test_text_among_numbers_spelling_variants_and_qiime2_reading(tmp_path, capsys):
    ws = Workspace.create(tmp_path / "ws", name="bio")
    meta = tmp_path / "m.tsv"
    meta.write_text(
        "\ufeffsample\tgroup\tph\ttemp\tdepth\tcollection_date\n"
        "S1\tControl\t7.1\t20\t1e-1\t2025-02-28\n"
        "S2\tcontrol\t7,5\tNA\t2\t2025-02-30\n"
        "s2\tTreated\t6.9\t21\t\t2025-03\n",
        encoding="utf-8",
    )
    assert main(["-w", str(ws.root), "validate-metadata", "--metadata", str(meta)]) == 0
    out = capsys.readouterr().out
    assert "text_among_numbers [ph]: 2 números e 1 células que não são número: '7,5' (linha 3)" in out
    assert "values_differ_only_in_case_or_spaces [group]: escritas diferentes do mesmo texto: 'Control' (1), 'control' (1)" in out
    assert "sample_ids_differ_only_in_case [sample]" in out
    assert "missing_token_in_numeric_column [temp]" in out
    assert "invalid_collection_date" in out
    assert "nome da coluna de amostras 'sample' não aceito; colunas lidas como número: depth" in out
    res = json.loads((ws.metrics_dir / "metadata_validation.json").read_text(encoding="utf-8"))
    assert next(i for i in res["issues"] if i["code"] == "invalid_collection_date")["lines"] == [3]
    assert res["qiime2"]["columns_read_as"] == {
        "group": "categorical", "ph": "categorical", "temp": "categorical", "depth": "numeric",
        "collection_date": "categorical",
    }  # fmt: skip


def test_metadata_that_is_not_utf8_is_refused(tmp_path, capsys):
    ws = Workspace.create(tmp_path / "ws", name="bio")
    meta = tmp_path / "m.tsv"
    meta.write_bytes("sample-id\tlocal\nS1\tSão Paulo\n".encode("latin-1"))
    assert main(["-w", str(ws.root), "validate-metadata", "--metadata", str(meta)]) == 2
    assert "não está em UTF-8" in capsys.readouterr().err
