"""Session 9: final reader hardening, real-artifact bioinfo rules, and docs/code hygiene tests.

Covers the remaining raw TSV/text readers converted to ``common.read_tsv`` / UTF-8
refusals (`measure`, `ml_audit`, `mags`, `ml`, `decontam`, `functional`,
`bio_export`, `pathway_enrich`, `taxonomy`, `phylo`), real-artifact schema
consistency for ``measure --bioinfo-dry-run``, zero raw ``pd.read_csv`` calls in
the package, and full MCP tool documentation in ``docs/openbot.md``.
"""

from __future__ import annotations

import ast
import asyncio
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amplisentinel import (
    batch_audit,
    bio_export,
    biomarker_eval,
    bundle,
    cli,
    decontam,
    decontam_py,
    diversity,
    functional,
    mags,
    measure,
    ml,
    ml_audit,
    outlier_audit,
    pathway_enrich,
    permdisp,
    phylo,
    report,
    rules,
    runs,
    sensitivity,
    taxonomy,
    ui,
)
from amplisentinel.ext import CallResult
from amplisentinel.mcp_server import build_server
from amplisentinel.workspace import Workspace
from tests._opinion import assert_no_opinion

ROOT = Path(__file__).resolve().parents[1]
OPINION_WORDS = [
    "good",
    "bad",
    "suspicious",
    "expected",
    "recommend",
    "should",
    "bom",
    "ruim",
    "suspeito",
    "recomenda",
]
DECONTAM_IMAGE = "community.wave.seqera.io/library/bioconductor-decontam_r-base@sha256:" + "d" * 64


def _ws(tmp_path: Path, name: str = "ws") -> Workspace:
    ws_dir = tmp_path / name
    assert cli.main(["new", str(ws_dir), "--name", name]) == 0
    return Workspace.open(ws_dir)


def _latin1_bytes(text: str) -> bytes:
    return text.encode("latin-1")


def _assert_neutral_refusal(exc_info: pytest.ExceptionInfo[BaseException]) -> None:
    msg = str(exc_info.value)
    assert msg.strip()
    assert_no_opinion(msg, OPINION_WORDS)


# ---------------------------------------------------------------------------
# 1. measure.py readers (DADA2, cutadapt, ASV table, lengths, FASTA, taxonomy, MultiQC)
# ---------------------------------------------------------------------------


def _setup_measure_run(tmp_path: Path) -> tuple[Workspace, Path]:
    ws = _ws(tmp_path, "ws_meas")
    ws.runs_file.write_text("runs:\n  P1: {}\n", encoding="utf-8")
    ws.state.register(["P1"])
    ws.state.move("P1", "FETCHING")
    ws.state.move("P1", "MD5_OK")
    ws.state.move("P1", "PROCESSING")
    outdir = ws.root / "runs" / "P1" / "results"
    (outdir / "dada2").mkdir(parents=True, exist_ok=True)
    (outdir / "dada2" / "DADA2_stats.tsv").write_text(
        "sample\tDADA2_input\tfiltered\tmerged\tnonchim\nS1\t100\t90\t85\t80\n",
        encoding="utf-8",
    )
    return ws, outdir


@pytest.mark.parametrize(
    "rel_path,bad_bytes,match_re",
    [
        ("dada2/DADA2_stats.tsv", _latin1_bytes("sample\tDADA2_input\nSção\t100\n"), "não está em UTF-8"),
        ("dada2/DADA2_stats.tsv", b"", "arquivo vazio"),
        ("cutadapt/cutadapt_summary.tsv", _latin1_bytes("sample\tcutadapt_total_processed\nSção\t100\n"), "não está em UTF-8"),
        ("cutadapt/cutadapt_summary.tsv", b"", "arquivo vazio"),
        ("dada2/ASV_table.tsv", _latin1_bytes("ASV_ID\tSção\nasv1\t10\n"), "não está em UTF-8"),
        ("dada2/ASV_table.tsv", b"", "arquivo vazio"),
        ("asv_length_filter/ASV_len_orig.tsv", _latin1_bytes("Length\tCounts\n250\tção\n"), "não está em UTF-8"),
        ("dada2/ASV_seqs.fasta", _latin1_bytes(">asv_ção\nACGTACGT\n"), "não está em UTF-8"),
        ("dada2/ASV_tax.tsv", _latin1_bytes("ASV_ID\tTaxon\nasv1\tBacteria_ção\n"), "não está em UTF-8"),
        ("multiqc/multiqc_data/multiqc_general_stats.txt", _latin1_bytes("Sample\tTotal\nSção\t10\n"), "não está em UTF-8"),
    ],
)
def test_measure_refuses_unreadable_inputs(
    tmp_path: Path, rel_path: str, bad_bytes: bytes, match_re: str
) -> None:
    ws, outdir = _setup_measure_run(tmp_path)
    target = outdir / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(bad_bytes)
    with pytest.raises(measure.MeasureRefused, match=match_re) as exc_info:
        measure.measure_run(ws, "P1")
    _assert_neutral_refusal(exc_info)
    assert ws.state.get("P1") == "PROCESSING"
    assert ws.ledger.verify().ok


# ---------------------------------------------------------------------------
# 2. mags.py readers (CheckM2, GTDB-Tk, QUAST, RNA + NaN/non-numeric guards)
# ---------------------------------------------------------------------------


def test_mags_refuses_unreadable_and_non_finite_inputs(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_mags")
    cm_ok = tmp_path / "cm_ok.tsv"
    cm_ok.write_text("Name\tCompleteness\tContamination\nM1\t95.0\t1.0\n", encoding="utf-8")

    # Latin-1 and empty on CheckM2
    latin1 = tmp_path / "latin1.tsv"
    latin1.write_bytes(_latin1_bytes("Name\tCompleteness\tContamination\nMção\t95.0\t1.0\n"))
    with pytest.raises(mags.MagsRefused, match="não está em UTF-8") as exc_info:
        mags.run_mags(ws, checkm2_path=latin1)
    _assert_neutral_refusal(exc_info)

    empty = tmp_path / "empty.tsv"
    empty.write_bytes(b"")
    with pytest.raises(mags.MagsRefused, match="arquivo vazio"):
        mags.run_mags(ws, checkm2_path=empty)

    # Non-numeric and NaN completeness/contamination
    cm_nan = tmp_path / "cm_nan.tsv"
    cm_nan.write_text("Name\tCompleteness\tContamination\nM1\tnan\t1.0\n", encoding="utf-8")
    with pytest.raises(mags.MagsRefused, match="NaN ou infinito"):
        mags.run_mags(ws, checkm2_path=cm_nan)

    cm_txt = tmp_path / "cm_txt.tsv"
    cm_txt.write_text("Name\tCompleteness\tContamination\nM1\tabc\t1.0\n", encoding="utf-8")
    with pytest.raises(mags.MagsRefused, match="não numérico"):
        mags.run_mags(ws, checkm2_path=cm_txt)

    # Optional tables: GTDB-Tk, QUAST, RNA unreadable & invalid types
    for kw_name in ("gtdbtk_path", "quast_path", "rna_path"):
        with pytest.raises(mags.MagsRefused, match="não está em UTF-8"):
            mags.run_mags(ws, checkm2_path=cm_ok, **{kw_name: latin1})
        with pytest.raises(mags.MagsRefused, match="arquivo vazio"):
            mags.run_mags(ws, checkm2_path=cm_ok, **{kw_name: empty})

    quast_bad = tmp_path / "quast_bad.tsv"
    quast_bad.write_text("Assembly\tN50\nM1\tnotanumber\n", encoding="utf-8")
    with pytest.raises(mags.MagsRefused, match="não numéricos"):
        mags.run_mags(ws, checkm2_path=cm_ok, quast_path=quast_bad)

    rna_bad = tmp_path / "rna_bad.tsv"
    rna_bad.write_text("genome\t23S\t16S\t5S\ttRNA\nM1\tx\t1\t1\t20\n", encoding="utf-8")
    with pytest.raises(mags.MagsRefused, match="não inteiras"):
        mags.run_mags(ws, checkm2_path=cm_ok, rna_path=rna_bad)
    assert ws.ledger.verify().ok


# ---------------------------------------------------------------------------
# 3. ml.py and ml_audit.py readers (TSV, metadata, duplicate IDs, malformed JSON, .qza)
# ---------------------------------------------------------------------------


def _fake_qza(path: Path, uuid: str = "11111111-1111-1111-1111-111111111111") -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{uuid}/metadata.yaml", f"uuid: {uuid}\ntype: FeatureTable[Frequency]\n")
    return path


def test_ml_refuses_unreadable_and_duplicate_inputs(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_ml")
    qza = _fake_qza(tmp_path / "tab.qza")

    latin1_tsv = tmp_path / "latin1.tsv"
    latin1_tsv.write_bytes(_latin1_bytes("feature\tSção\nF1\t10\n"))
    empty = tmp_path / "empty.tsv"
    empty.write_bytes(b"")

    with pytest.raises(ml.MLRefused, match="não está em UTF-8") as exc_info:
        ml.export_features(ws, qza_path=qza, table_path=latin1_tsv)
    _assert_neutral_refusal(exc_info)

    with pytest.raises(ml.MLRefused, match="arquivo vazio"):
        ml.export_features(ws, qza_path=qza, table_path=empty)

    with pytest.raises(ml.MLRefused, match="não está em UTF-8"):
        ml.build_folds(ws, metadata_path=latin1_tsv)

    with pytest.raises(ml.MLRefused, match="arquivo vazio"):
        ml.build_folds(ws, metadata_path=empty)

    dup_meta = tmp_path / "dup_meta.tsv"
    dup_meta.write_text(
        "sample\tstudy\tdiagnosis\nS1\tP1\tA\nS1\tP2\tB\nS2\tP2\tB\n",
        encoding="utf-8",
    )
    with pytest.raises(ml.MLRefused, match="IDs de amostra duplicados"):
        ml.build_folds(ws, metadata_path=dup_meta)

    bad_cfg = tmp_path / "ml_latin1.yaml"
    bad_cfg.write_bytes(_latin1_bytes("seed: 42\ntarget_column: diagnóstico\n"))
    with pytest.raises(ml.MLRefused, match="não está em UTF-8"):
        ml.load_ml_config(bad_cfg)
    assert ws.ledger.verify().ok


def test_ml_audit_refuses_unreadable_json_tsv_and_duplicate_metadata(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_ml_audit")
    bad_json = tmp_path / "folds_bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ml_audit.MlAuditRefused, match="JSON malformado") as exc_info:
        ml_audit.run_ml_audit(ws, folds_path=bad_json)
    _assert_neutral_refusal(exc_info)

    latin_json = tmp_path / "folds_latin1.json"
    latin_json.write_bytes(_latin1_bytes('{"folds": [{"test_project": "ação"}]}'))
    with pytest.raises(ml_audit.MlAuditRefused, match="não está em UTF-8"):
        ml_audit.run_ml_audit(ws, folds_path=latin_json)

    ok_folds = tmp_path / "folds_ok.json"
    ok_folds.write_text(
        json.dumps(
            {
                "folds": [
                    {
                        "fold": 0,
                        "test_project": "P1",
                        "train_samples": ["S1", "S2"],
                        "test_samples": ["S3", "S4"],
                        "train_class_counts": {"A": 1, "B": 1},
                        "test_class_counts": {"A": 1, "B": 1},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    bad_meta = tmp_path / "meta_latin1.tsv"
    bad_meta.write_bytes(_latin1_bytes("sample\tstudy\nSção\tP1\n"))
    with pytest.raises(ml_audit.MlAuditRefused, match="não está em UTF-8"):
        ml_audit.run_ml_audit(ws, folds_path=ok_folds, metadata_path=bad_meta)

    dup_meta = tmp_path / "meta_dup.tsv"
    dup_meta.write_text("sample\tstudy\nS1\tP1\nS1\tP1\n", encoding="utf-8")
    with pytest.raises(ml_audit.MlAuditRefused, match="IDs de amostra duplicados"):
        ml_audit.run_ml_audit(ws, folds_path=ok_folds, metadata_path=dup_meta)

    bad_shap = tmp_path / "shap_latin1.tsv"
    bad_shap.write_bytes(_latin1_bytes("sample\tFção\nS1\t0.1\n"))
    with pytest.raises(ml_audit.MlAuditRefused, match="não está em UTF-8"):
        ml_audit.run_ml_audit(ws, folds_path=ok_folds, shap_path=bad_shap)

    empty_shap = tmp_path / "shap_empty.tsv"
    empty_shap.write_bytes(b"")
    with pytest.raises(ml_audit.MlAuditRefused, match="arquivo vazio"):
        ml_audit.run_ml_audit(ws, folds_path=ok_folds, shap_path=empty_shap)
    assert ws.ledger.verify().ok


# ---------------------------------------------------------------------------
# 4. decontam.py, functional.py, bio_export.py, pathway_enrich.py, taxonomy.py, phylo.py
# ---------------------------------------------------------------------------


def test_decontam_refuses_unreadable_asv_and_details_tables(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_dec")
    (ws.root / "amplisentinel.yaml").write_text(
        f"name: ws_dec\ntitle: t\nrun:\n  decontam_image: '{DECONTAM_IMAGE}'\n",
        encoding="utf-8",
    )
    ws.runs_file.write_text("runs:\n  P1:\n    negative_controls: [NEG1]\n", encoding="utf-8")
    ws.rules_file.write_text("decontam:\n  method: prevalence\n  threshold: 0.1\n", encoding="utf-8")
    ws.state.register(["P1"])
    for st in ("FETCHING", "MD5_OK", "PROCESSING", "MEASURED"):
        ws.state.move("P1", st)

    asv_path = ws.root / "runs" / "P1" / "results" / "dada2" / "ASV_table.tsv"
    asv_path.parent.mkdir(parents=True, exist_ok=True)
    asv_path.write_bytes(_latin1_bytes("ASV_ID\tSção\tNEG1\nasv1\t10\t0\n"))
    with pytest.raises(decontam.DecontamRefused, match="não está em UTF-8") as exc_info:
        decontam.run_decontam(ws, "P1", runner=lambda argv: CallResult(0, b"", b""))
    _assert_neutral_refusal(exc_info)

    # Valid ASV_table, but container produces unreadable details TSV
    asv_path.write_text("ASV_ID\tS1\tNEG1\nasv1\t10\t0\n", encoding="utf-8")

    def fake_bad_details(argv: list[str]) -> CallResult:
        if argv[1] in ("version", "--version"):
            return CallResult(0, b"docker 27\n", b"")
        dec_dir = Path(argv[-1]).parent
        (dec_dir / "decontaminated.tsv").write_text("ASV_ID\tS1\nasv1\t10\n", encoding="utf-8")
        (dec_dir / "decontaminated_details.tsv").write_bytes(b"")
        return CallResult(0, b"", b"")

    with pytest.raises(decontam.DecontamRefused, match="arquivo vazio"):
        decontam.run_decontam(ws, "P1", runner=fake_bad_details)
    assert ws.ledger.verify().ok


def test_functional_refuses_unreadable_corrupt_gz_and_non_finite_max_nsti(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_func")
    ok_tab = tmp_path / "ko.tsv"
    ok_tab.write_text("function\tS1\tS2\nK10944\t10\t20\n", encoding="utf-8")
    ok_nsti = tmp_path / "nsti.tsv"
    ok_nsti.write_text("sample\tweighted_NSTI\nS1\t0.1\nS2\t0.2\n", encoding="utf-8")

    bad_latin = tmp_path / "bad.tsv"
    bad_latin.write_bytes(_latin1_bytes("function\tSção\nK10944\t10\n"))
    with pytest.raises(functional.FunctionalRefused, match="não está em UTF-8"):
        functional.run_functional(ws, table_path=bad_latin)

    bad_gz = tmp_path / "corrupt.tsv.gz"
    bad_gz.write_bytes(b"not a gzip stream")
    with pytest.raises(functional.FunctionalRefused, match="compactado inválido"):
        functional.run_functional(ws, table_path=bad_gz)

    bad_genes = tmp_path / "genes_latin1.tsv"
    bad_genes.write_bytes(_latin1_bytes("id\tdesc\nK10944\treação\n"))
    with pytest.raises(functional.FunctionalRefused, match="não está em UTF-8"):
        functional.run_functional(ws, table_path=ok_tab, gene_list_path=bad_genes)

    dup_meta = tmp_path / "meta_dup.tsv"
    dup_meta.write_text("sample\tgroup\nS1\tA\nS1\tB\n", encoding="utf-8")
    with pytest.raises(functional.FunctionalRefused, match="IDs de amostra duplicados"):
        functional.run_functional(
            ws, table_path=ok_tab, nsti_path=ok_nsti, metadata_path=dup_meta, group_col="group"
        )

    with pytest.raises(functional.FunctionalRefused, match="finito"):
        functional.run_functional(ws, table_path=ok_tab, nsti_path=ok_nsti, max_nsti=float("nan"))
    assert ws.ledger.verify().ok


def test_bio_export_refuses_unreadable_metadata_and_taxonomy(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_exp")
    ok_tab = tmp_path / "counts.tsv"
    ok_tab.write_text("feature\tS1\tS2\nF1\t10\t20\nF2\t5\t8\n", encoding="utf-8")

    bad_meta = tmp_path / "meta.tsv"
    bad_meta.write_bytes(_latin1_bytes("sample\tgroup\nSção\tA\n"))
    with pytest.raises(bio_export.BioExportRefused, match="não está em UTF-8"):
        bio_export.run_bio_export(ws, table_path=ok_tab, metadata_path=bad_meta, formats=["biom"])

    empty = tmp_path / "empty.tsv"
    empty.write_bytes(b"")
    with pytest.raises(bio_export.BioExportRefused, match="arquivo vazio"):
        bio_export.run_bio_export(ws, table_path=ok_tab, metadata_path=empty, formats=["biom"])

    bad_tax = tmp_path / "tax.tsv"
    bad_tax.write_bytes(_latin1_bytes("Feature ID\tTaxon\nF1\td__Bactéria_ção\n"))
    with pytest.raises(bio_export.BioExportRefused, match="não está em UTF-8"):
        bio_export.run_bio_export(ws, table_path=ok_tab, taxonomy_path=bad_tax, formats=["biom"])

    # Latin-1 taxonomy.tsv inside a .qza
    bad_tax_qza = tmp_path / "tax_latin1.qza"
    uid = "22222222-2222-2222-2222-222222222222"
    with zipfile.ZipFile(bad_tax_qza, "w") as zf:
        zf.writestr(f"{uid}/metadata.yaml", f"uuid: {uid}\ntype: FeatureData[Taxonomy]\n")
        zf.writestr(f"{uid}/data/taxonomy.tsv", _latin1_bytes("Feature ID\tTaxon\nF1\td__Bactéria_ção\n"))
    with pytest.raises(bio_export.BioExportRefused, match="não está em UTF-8"):
        bio_export.run_bio_export(ws, table_path=ok_tab, taxonomy_path=bad_tax_qza, formats=["biom"])
    assert ws.ledger.verify().ok


def test_pathway_enrich_taxonomy_and_phylo_refuse_unreadable_inputs(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_misc")
    stats_ok = tmp_path / "stats.tsv"
    stats_ok.write_text(
        "feature_id\tlfc\tq_value\nK02588\t2.0\t0.01\nK02586\t1.5\t0.02\nK99999\t-0.1\t0.9\n",
        encoding="utf-8",
    )

    bad_stats = tmp_path / "stats_latin1.tsv"
    bad_stats.write_bytes(_latin1_bytes("feature_id\tlfc\tq_value\nKção\t1.0\t0.01\n"))
    with pytest.raises(pathway_enrich.PathwayEnrichRefused, match="não está em UTF-8"):
        pathway_enrich.run_pathway_enrich(ws, bad_stats)

    bad_gmt = tmp_path / "bad.gmt"
    bad_gmt.write_bytes(_latin1_bytes("P1\treação\tK02588\tK02586\n"))
    with pytest.raises(pathway_enrich.PathwayEnrichRefused, match="não está em UTF-8"):
        pathway_enrich.run_pathway_enrich(ws, stats_ok, library=None, gmt_path=bad_gmt)

    bad_gs = tmp_path / "bad_gs.tsv"
    bad_gs.write_bytes(_latin1_bytes("pathway_id\tpathway_name\tfeature_id\nP1\treação\tK02588\n"))
    with pytest.raises(pathway_enrich.PathwayEnrichRefused, match="não está em UTF-8"):
        pathway_enrich.run_pathway_enrich(ws, stats_ok, library=None, gene_sets_tsv=bad_gs)

    with pytest.raises(pathway_enrich.PathwayEnrichRefused, match="finito"):
        pathway_enrich.run_pathway_enrich(ws, stats_ok, min_abs_score=float("nan"))

    # taxonomy synonyms Latin-1 refusal
    tax_ok = tmp_path / "tax_ok.tsv"
    tax_ok.write_text("Feature ID\tTaxon\nF1\td__Bacteria;p__Firmicutes\n", encoding="utf-8")
    bad_syn = tmp_path / "syn_latin1.tsv"
    bad_syn.write_bytes(_latin1_bytes("rank\tsource_name\ttarget_name\nphylum\tFirmicutes\tBacillota_ção\n"))
    with pytest.raises(taxonomy.TaxonomyRefused, match="não está em UTF-8"):
        taxonomy.run_taxonomy_check(ws, taxonomy_path=tax_ok, synonyms_path=bad_syn)

    # phylo Latin-1 Newick refusal
    counts_ok = tmp_path / "counts.tsv"
    counts_ok.write_text("feature\tS1\tS2\nF1\t10\t5\nF2\t4\t8\n", encoding="utf-8")
    bad_tree = tmp_path / "tree_latin1.nwk"
    bad_tree.write_bytes(_latin1_bytes("(Fção:0.1,F2:0.2);\n"))
    with pytest.raises(phylo.PhyloRefused, match="não está em UTF-8"):
        phylo.run_phylo(ws, table_path=counts_ok, tree_path=bad_tree)
    assert ws.ledger.verify().ok


# ---------------------------------------------------------------------------
# 5. Real-artifact integration test for `measure --bioinfo-dry-run` (all 10 groups)
# ---------------------------------------------------------------------------


def test_bioinfo_dry_run_evaluates_real_module_outputs_across_all_10_groups(tmp_path: Path) -> None:
    """Run all 10 opt-in bioinfo rule producers for real and check evaluate_bioinfo_rules."""
    ws = _ws(tmp_path, "ws_bio_rules")
    rng = np.random.default_rng(7)
    n_s, n_f = 12, 10
    samples = [f"S{i}" for i in range(n_s)]
    feats = [f"F{j}" for j in range(n_f)]
    mat = rng.poisson(25, (n_f, n_s)) + 1
    table_path = tmp_path / "counts.tsv"
    pd.DataFrame(mat, index=feats, columns=samples).to_csv(table_path, sep="\t")

    meta_path = tmp_path / "meta.tsv"
    pd.DataFrame(
        {
            "sample": samples,
            "group": ["A" if i < 6 else "B" for i in range(n_s)],
            "batch": ["b1" if i % 2 == 0 else "b2" for i in range(n_s)],
            "is_control": ["true" if i < 2 else "false" for i in range(n_s)],
            "study": ["st1" if i < 6 else "st2" for i in range(n_s)],
            "y_true": [0 if i < 6 else 1 for i in range(n_s)],
            "y_prob": [0.15 if i < 6 else 0.85 for i in range(n_s)],
        }
    ).to_csv(meta_path, sep="\t", index=False)

    # 1. permdisp
    permdisp.run_permdisp(ws, metadata_path=meta_path, table_path=table_path, group_col="group", permutations=19)
    # 2. alpha
    diversity.run_alpha(ws, table_path=table_path, depth=20, iterations=3)
    # 3. mags (real counts_by_tier uses "high" and "low")
    cm2 = tmp_path / "cm2.tsv"
    cm2.write_text(
        "Name\tCompleteness\tContamination\nM1\t96.0\t1.0\nM2\t40.0\t2.0\n",
        encoding="utf-8",
    )
    rna = tmp_path / "rna.tsv"
    rna.write_text("genome\t23S\t16S\t5S\ttRNA\nM1\t1\t1\t1\t20\nM2\t0\t0\t0\t5\n", encoding="utf-8")
    mags.run_mags(ws, checkm2_path=cm2, rna_path=rna)
    # 4. functional (real weighted_nsti has samples_above_max_nsti as list + samples_above_max_nsti_count as int)
    ko = tmp_path / "ko.tsv"
    ko.write_text("function\tS0\tS1\tS2\nK10944\t10\t20\t30\nK02588\t5\t5\t5\n", encoding="utf-8")
    nsti = tmp_path / "nsti.tsv"
    nsti.write_text("sample\tweighted_NSTI\nS0\t0.1\nS1\t0.2\nS2\t1.5\n", encoding="utf-8")
    functional.run_functional(ws, table_path=ko, mode="picrust2", nsti_path=nsti, max_nsti=1.0)
    # 5. ml_audit (real schema has folds[*].test_balance.min_class, not top-level class_balance)
    folds_path = tmp_path / "folds.json"
    folds_path.write_text(
        json.dumps(
            {
                "folds": [
                    {
                        "fold": 0,
                        "test_project": "st1",
                        "train_samples": samples[6:],
                        "test_samples": samples[:6],
                        "train_class_counts": {"A": 3, "B": 3},
                        "test_class_counts": {"A": 2, "B": 4},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    ml_audit.run_ml_audit(ws, folds_path=folds_path, metadata_path=meta_path, study_col="study")
    # 6. decontam-py
    decontam_py.run_decontam_py(
        ws, table_path, meta_path, neg_col="is_control", method="prevalence", threshold=0.1
    )
    # 7. batch-audit
    batch_audit.run_batch_audit(ws, table_path, meta_path, batch_col="batch", sample_col="sample", permutations=19)
    # 8. biomarker-eval
    biomarker_eval.run_biomarker_eval(ws, meta_path, bootstraps=10)
    # 9. sensitivity
    sensitivity.run_sensitivity(
        ws,
        table_path=table_path,
        metadata_path=meta_path,
        group_col="group",
        prevalences=[0.0, 0.2],
        pseudocounts=[0.5],
        permutations=19,
    )
    # 10. outlier-audit
    outlier_audit.run_outlier_audit(ws, table_path=table_path)

    # Evaluate with empty rules: must evaluate all 10 groups without crashing
    res_empty = measure.evaluate_bioinfo_rules(ws)
    keys = set(res_empty["values"].keys())
    expected_present = {
        "permdisp.p_value",
        "alpha.shannon_median",
        "mags.high_quality",
        "mags.low_quality",
        "functional.weighted_nsti_median",
        "functional.samples_above_max_nsti",
        "ml_audit.sample_leakage_folds",
        "ml_audit.min_class_count",
        "decontam_py.flagged_pct",
        "batch_audit.r2_batch",
        "biomarker_eval.roc_auc",
        "sensitivity.permanova_r2_range",
        "outlier_audit.samples_exceeding_mahalanobis",
    }
    assert expected_present.issubset(keys), f"missing keys: {expected_present - keys}"
    assert res_empty["values"]["mags.high_quality"]["value"] == 1.0
    assert res_empty["values"]["mags.low_quality"]["value"] == 1.0
    assert res_empty["values"]["functional.samples_above_max_nsti"]["value"] == 1.0
    assert res_empty["values"]["ml_audit.min_class_count"]["value"] == 2.0
    assert res_empty["violations_count"] == 0

    # Trigger rules across the newly fixed keys
    draft_rules = tmp_path / "draft.yaml"
    draft_rules.write_text(
        "mags:\n  high_quality_min: 5\n"
        "functional:\n  samples_above_max_nsti_max: 0\n"
        "ml_audit:\n  min_class_count_min: 10\n",
        encoding="utf-8",
    )
    res_strict = measure.evaluate_bioinfo_rules(ws, rules_path=draft_rules)
    violated = {v["metric"] for v in res_strict["violations"]}
    assert violated == {"mags.high_quality", "functional.samples_above_max_nsti", "ml_audit.min_class_count"}

    # Render deterministic HTML report over all 10 real module artifacts
    html1, _ = report.render_report_html(ws, generated_at="2026-12-20T00:00:00Z")
    html2, _ = report.render_report_html(ws, generated_at="2026-12-20T00:00:00Z")
    assert html1 == html2
    assert "<svg" in html1

    # Package full RO-Crate 1.1 bundle (with decoy FASTQ excluded) and verify every MANIFEST.sha256 entry
    decoy_fq = ws.root / "runs" / "P1" / "fastq" / "S1_R1.fastq.gz"
    decoy_fq.parent.mkdir(parents=True, exist_ok=True)
    decoy_fq.write_bytes(b"fake fastq bytes")
    b_res = bundle.create_bundle(ws, include_report=True)
    zip_path = Path(b_res["bundle"]["path"])
    assert zip_path.is_file()
    import hashlib

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "ro-crate-metadata.json" in names
        assert "MANIFEST.sha256" in names
        assert "citations.bib" in names
        assert not any(n.endswith((".fastq", ".fastq.gz", ".fq", ".fq.gz")) for n in names)

        crate = json.loads(zf.read("ro-crate-metadata.json").decode("utf-8"))
        assert isinstance(crate.get("@graph"), list) and len(crate["@graph"]) > 0

        bib = zf.read("citations.bib").decode("utf-8")
        for cite_key in ("anderson2006permdisp", "davis2018decontam", "bowers2017mimag", "douglas2020picrust2"):
            assert cite_key in bib

        manifest_lines = [ln for ln in zf.read("MANIFEST.sha256").decode("utf-8").splitlines() if ln.strip()]
        assert len(manifest_lines) >= 10
        for line in manifest_lines:
            expected_sha, member = line.split("  ", 1)
            assert member in names
            actual_sha = hashlib.sha256(zf.read(member)).hexdigest()
            assert actual_sha == expected_sha, member

    assert ws.ledger.verify().ok


def test_rules_and_runs_yaml_refuse_non_finite_and_latin1(tmp_path: Path) -> None:
    for bad_val in (".nan", ".inf", "-.inf"):
        rpath = tmp_path / f"rules_{bad_val}.yaml"
        rpath.write_text(f"dada2:\n  nonchim_pct_min: {bad_val}\n", encoding="utf-8")
        with pytest.raises(runs.ConfigError, match="finito"):
            rules.load_rules(rpath)

    latin_rules = tmp_path / "rules_latin1.yaml"
    latin_rules.write_bytes(_latin1_bytes("# mínimo de leituras\ndada2:\n  nonchim_pct_min: 50\n"))
    with pytest.raises(runs.ConfigError, match="não está em UTF-8"):
        rules.load_rules(latin_rules)

    latin_runs = tmp_path / "runs_latin1.yaml"
    latin_runs.write_bytes(_latin1_bytes("# região V4\nruns:\n  P1: {}\n"))
    with pytest.raises(runs.ConfigError, match="não está em UTF-8"):
        runs.load_runs(latin_runs)


# ---------------------------------------------------------------------------
# 6. Code & documentation hygiene invariants
# ---------------------------------------------------------------------------


def test_no_unprotected_pd_read_csv_calls_in_package() -> None:
    """Every TSV/CSV read in amplisentinel/ must go through common.read_tsv (except guarded StringIO)."""
    offenders: list[str] = []
    for path in sorted((ROOT / "amplisentinel").rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"read_csv", "read_table"}
            ):
                if rel == "amplisentinel/common.py":
                    continue
                if rel == "amplisentinel/bio_export.py" and node.args and "StringIO" in ast.unparse(node.args[0]):
                    continue
                offenders.append(f"{rel}:{node.lineno}")
    assert offenders == [], f"Unprotected pandas read_csv/read_table calls: {offenders}"


def test_every_mcp_tool_is_documented_in_openbot_docs_and_readme_count_matches(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_mcp_docs")
    srv = build_server(ws)

    async def _list() -> list[str]:
        tools = await srv.list_tools()
        return sorted(t.name for t in tools)

    tool_names = asyncio.run(_list())
    assert len(tool_names) == 78

    openbot_doc = (ROOT / "docs" / "openbot.md").read_text(encoding="utf-8")
    missing = [name for name in tool_names if f"`{name}`" not in openbot_doc and f"`{name}(" not in openbot_doc]
    assert missing == [], f"MCP tools missing from docs/openbot.md: {missing}"

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    m = re.search(r"MCP server \(read only, (\d+) tools", readme)
    assert m is not None, "README.md Status table missing MCP server tool count"
    assert int(m.group(1)) == len(tool_names)


def test_all_ui_bioinfo_actions_build_valid_cli_args(tmp_path: Path) -> None:
    """Every allowlisted UI action must produce an argv accepted by cli.build_parser()."""
    ws = _ws(tmp_path, "ws_ui_cli")
    ws.runs_file.write_text("runs:\n  P1: {}\n", encoding="utf-8")
    ws.state.register(["P1"])
    for fname in ("counts.tsv", "meta.tsv", "tax.tsv", "dist.tsv", "tree.nwk", "seqs.fa", "eff.tsv", "stats.tsv", "preds.tsv"):
        (ws.root / fname).write_text("placeholder\n", encoding="utf-8")

    parser = cli.build_parser()
    sample_forms: dict[str, dict[str, str]] = {
        "validate-metadata": {"metadata": "meta.tsv", "mixs_package": "mimarks-survey"},
        "confounders": {"metadata": "meta.tsv", "target_col": "group", "batch_cols": "study", "numeric_cols": "age"},
        "taxonomy-check": {"taxonomy": "tax.tsv", "target_scheme": "silva"},
        "clr": {"table": "counts.tsv", "min_prevalence": "0.1", "zero_method": "pseudocount"},
        "alpha": {"table": "counts.tsv", "depth": "100", "iterations": "5", "seed": "42"},
        "alpha-lmm": {"metadata": "meta.tsv", "predictors": "group", "group_col": "study", "alpha_table": "counts.tsv"},
        "rarefaction-curve": {"table": "counts.tsv", "steps": "5", "iterations": "5", "seed": "42"},
        "meta-effect": {"effects_table": "eff.tsv", "min_studies": "2"},
        "phylo": {"table": "counts.tsv", "tree": "tree.nwk", "depth": "0", "seed": "42", "prune_missing": "yes", "midpoint_root": "yes"},
        "seq-qc": {"fasta": "seqs.fa", "homopolymer_min": "6"},
        "mixs-export": {"metadata": "meta.tsv", "package": "mimarks-survey", "layout": "paired"},
        "metadata-reconcile": {"metadata": "meta.tsv", "ena_table": "eff.tsv"},
        "cooccurrence-compare": {"table": "counts.tsv", "metadata": "meta.tsv", "group_col": "group", "permutations": "19", "seed": "42"},
        "beta": {"table": "counts.tsv", "metric": "braycurtis", "depth": "0", "iterations": "5", "seed": "42"},
        "permdisp": {"table": "counts.tsv", "metadata": "meta.tsv", "group_col": "group", "metric": "braycurtis", "center": "median", "permutations": "19", "seed": "42", "strata_col": "study", "pairwise": "yes"},
        "bio-export": {"table": "counts.tsv", "formats": "biom,phyloseq,anndata", "metadata": "meta.tsv", "taxonomy": "tax.tsv"},
        "db-rda": {"dist": "dist.tsv", "metadata": "meta.tsv", "constraints": "pH,temp", "condition": "study", "permutations": "19", "seed": "42"},
        "mantel": {"dist_a": "dist.tsv", "dist_b": "dist.tsv", "method": "spearman", "permutations": "19", "seed": "42"},
        "longitudinal": {"metadata": "meta.tsv", "subject_col": "subj", "time_col": "time", "time_order": "t0,t1,t2", "table": "counts.tsv"},
        "decontam-py": {"table": "counts.tsv", "metadata": "meta.tsv", "method": "prevalence", "neg_col": "is_ctrl", "neg_value": "true", "threshold": "0.1"},
        "collapse-taxa": {"table": "counts.tsv", "taxonomy": "tax.tsv", "rank": "genus", "unclassified_mode": "ancestor"},
        "core-microbiome": {"table": "counts.tsv", "core_prevalence": "0.8", "core_detection": "0.001", "metadata": "meta.tsv", "group_col": "group", "seed": "42"},
        "batch-audit": {"table": "counts.tsv", "metadata": "meta.tsv", "batch_col": "batch", "target_col": "group", "adjust": "clr_center", "seed": "42"},
        "community-types": {"table": "counts.tsv", "metric": "jsd", "method": "pam", "k_range": "2..4", "bootstraps": "5", "seed": "42"},
        "biomarker-eval": {"predictions": "preds.tsv", "y_true_col": "y_true", "y_prob_col": "y_prob", "study_col": "study", "bootstraps": "10", "seed": "42"},
        "pathway-enrich": {"stats": "stats.tsv", "mode": "both", "library": "all_builtin", "q_threshold": "0.05"},
        "assembly": {"table": "counts.tsv", "tree": "tree.nwk", "null_reps": "19", "seed": "42", "prune_missing": "yes"},
        "sensitivity": {"table": "counts.tsv", "metadata": "meta.tsv", "group_col": "group", "prevalences": "0.0,0.1", "pseudocounts": "0.5", "depths": "100", "permutations": "19", "seed": "42"},
        "niche-audit": {"table": "counts.tsv", "metadata": "meta.tsv", "group_col": "group", "functional_table": "counts.tsv", "seed": "42"},
        "env-gradient": {"dist": "dist.tsv", "metadata": "meta.tsv", "env_cols": "pH,temp", "method": "spearman", "permutations": "19", "seed": "42"},
        "outlier-audit": {"table": "counts.tsv", "pcs": "3", "taxonomy": "tax.tsv", "metadata": "meta.tsv", "group_col": "group"},
        "source-track": {"table": "counts.tsv", "metadata": "meta.tsv", "role_col": "SourceSink", "env_col": "Env", "bootstraps": "5", "seed": "42"},
        "temporal-dynamics": {"table": "counts.tsv", "metadata": "meta.tsv", "time_col": "time", "subject_col": "subj", "metric": "braycurtis", "perturbation_time": "2.0", "seed": "42"},
        "primers": {"run": "P1", "max_reads": "500"},
        "qc-profile": {"run": "P1", "max_reads": "500", "amplicon_length": "450"},
        "figure-pcoa": {"dist": "dist.tsv", "metadata": "meta.tsv", "group_col": "group", "palette": "okabe_ito"},
        "figure-rarefaction": {"rarefaction": "counts.tsv", "metric": "observed", "palette": "viridis"},
        "figure-taxa-bar": {"table": "counts.tsv", "taxonomy": "tax.tsv", "metadata": "meta.tsv", "group_col": "group", "top_n": "8"},
        "figure-volcano": {"results": "stats.tsv", "term": "group"},
        "figure-heatmap": {"table": "counts.tsv", "metadata": "meta.tsv", "annot_cols": "group", "top_n": "15"},
        "figure-network": {"edges": "eff.tsv", "nodes": "stats.tsv", "layout": "spring"},
        "figure-richness": {"hill_curve": "eff.tsv", "accumulation": "stats.tsv"},
        "aldex": {"table": "counts.tsv", "metadata": "meta.tsv", "group_col": "group", "denom": "iqlr"},
        "maaslin": {"table": "counts.tsv", "metadata": "meta.tsv", "fixed_effects": "group", "random_effect": "study"},
        "diff-prevalence": {"table": "counts.tsv", "metadata": "meta.tsv", "fixed_effects": "group,study", "depth_covariate": "log"},
        "varpart": {"dist": "dist.tsv", "metadata": "meta.tsv", "block1": "group", "block2": "study"},
        "procrustes": {"input_a": "dist.tsv", "input_b": "dist.tsv"},
        "richness-extrap": {"table": "counts.tsv", "steps": "5"},
        "submission-prep": {"metadata": "meta.tsv", "portal": "both", "package": "mimarks-survey"},
        "submission-verify": {},
        "biom-convert": {"input": "counts.tsv", "to_format": "biom-hdf5"},
        "qza-export": {"input": "counts.tsv", "direction": "to-qza", "semantic_type": "FeatureTable[Frequency]"},
        "export-r-script": {"table": "counts.tsv", "target": "all", "metadata": "meta.tsv"},
    }
    for action in sorted(ui.BIOINFO_WS_ACTIONS):
        argv = ui.build_args(ws, action, {})
        ns = parser.parse_args(argv)
        assert hasattr(ns, "func"), action
    for action, form in sorted(sample_forms.items()):
        argv = ui.build_args(ws, action, form)
        ns = parser.parse_args(argv)
        assert hasattr(ns, "func"), action


def test_every_show_subcommand_handles_empty_workspace_cleanly(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Every `amplisentinel show <kind>` must return JSON cleanly even when no artifact exists."""
    import argparse

    ws = _ws(tmp_path, "ws_show")
    parser = cli.build_parser()
    top_sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    show_parser = top_sub.choices["show"]
    what_action = next(a for a in show_parser._actions if a.dest == "what")
    # Skip kinds that require a positional run argument
    needs_run = {"run", "metrics", "fetch-manifest", "process-events", "primers", "qc-profile"}
    tested = 0
    for kind in sorted(what_action.choices):
        if kind in needs_run:
            continue
        capsys.readouterr()
        rc = cli.main(["-w", str(ws.root), "show", kind])
        assert rc == 0, f"show {kind} returned {rc}"
        out = capsys.readouterr().out
        parsed = json.loads(out)
        assert isinstance(parsed, dict), kind
        tested += 1
    assert tested >= 50


def test_cli_refusals_for_newly_hardened_readers_and_nan_rules(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = _ws(tmp_path, "ws_cli_ref")
    latin1 = tmp_path / "latin1.tsv"
    latin1.write_bytes(_latin1_bytes("Name\tCompleteness\tContamination\nMção\t95\t1\n"))

    cases = [
        (["-w", str(ws.root), "mags", "--checkm2", str(latin1)], "não está em UTF-8"),
        (["-w", str(ws.root), "functional", "--table", str(latin1)], "não está em UTF-8"),
        (["-w", str(ws.root), "pathway-enrich", "--stats", str(latin1)], "não está em UTF-8"),
    ]
    for argv, expected in cases:
        capsys.readouterr()
        rc = cli.main(argv)
        err = capsys.readouterr().err
        assert rc == 2, argv
        assert err.startswith("recusado:"), err
        assert expected in err
        assert "Traceback" not in err
        assert_no_opinion(err, OPINION_WORDS)

    nan_rules = tmp_path / "nan_rules.yaml"
    nan_rules.write_text("mags:\n  high_quality_min: .nan\n", encoding="utf-8")
    capsys.readouterr()
    rc = cli.main(["-w", str(ws.root), "measure", "--bioinfo-dry-run", "--rules", str(nan_rules)])
    err = capsys.readouterr().err
    assert rc == 2
    assert "finito" in err
    assert "Traceback" not in err
    assert ws.ledger.verify().ok


