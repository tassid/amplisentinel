"""Runs with the researcher's own files (`samplesheet`) and with other pipelines (`pipeline`)."""

import csv
import gzip
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from amplisentinel import (
    bundle,
    deblur,
    fetch,
    measure,
    merge,
    primers,
    publish,
    qc_profile,
    reconcile,
    region_compat,
    run,
)
from amplisentinel.cli import main
from amplisentinel.runs import ConfigError, parse_runs
from amplisentinel.samplesheet import (
    SamplesheetError,
    own_fastq_files,
    read_samplesheet,
)
from amplisentinel.workspace import Workspace, WorkspaceError
from tests.test_deblur import QIIME_DIGEST_IMAGE, FakeDeblurTools
from tests.test_merge import FakeMergeTools, _setup_merge_ws
from tests.test_publish_clean import FakePublishTools
from tests.test_run import FakeRunTools

AMPLICON = '    region: V4\n    primers: {forward: GTGYCAGCMGCCGCGGTAA, reverse: GGACTACNVGGGTWTCTAAT}\n'
RNASEQ = "    pipeline:\n      name: nf-core/rnaseq\n      release: \"3.28.0\"\n"


def fastq(read: bytes = b"ACGTACGTAC", n: int = 20) -> bytes:
    return gzip.compress(b"".join(b"@r%d\n%s\n+\n%s\n" % (i, read, b"I" * len(read)) for i in range(n)), mtime=0)


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def own_ws(tmp_path: Path, extra: str = AMPLICON, *, header: str = "", rows: list[str] | None = None) -> tuple[Workspace, Path]:
    """Workspace whose run S1 uses two paired samples of a folder outside the workspace."""
    ws = Workspace.create(tmp_path / "ws", name="t")
    lab = tmp_path / "lab data"
    lab.mkdir()
    # File names say nothing about the direction: only the sheet does.
    for name in ("a_fwd", "a_rev", "b_fwd", "b_rev"):
        (lab / f"{name}.fq.gz").write_bytes(fastq(name.encode().replace(b"_", b"").upper()))
    sheet = lab / "samples.tsv"
    sheet.write_text(
        (header or "sample\tfastq_1\tfastq_2\tgroup") + "\n"
        + "\n".join(rows or ["alpha\ta_fwd.fq.gz\ta_rev.fq.gz\tcase", "beta\tb_fwd.fq.gz\tb_rev.fq.gz\tcontrol"]) + "\n",
        encoding="utf-8",
    )
    ws.runs_file.write_text(f'runs:\n  S1:\n    samplesheet: "{sheet}"\n{extra}', encoding="utf-8")
    ws.state.register(["S1"])
    return ws, lab


def snapshot(folder: Path) -> dict[str, str]:
    return {p.name: md5(p) for p in sorted(folder.iterdir())}


def go(ws: Workspace, tools: FakeRunTools | None = None) -> dict:
    return run.run_pipeline(ws, "S1", runner=tools or FakeRunTools(), environ={})


# Sample sheet ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "arquivo vazio"),
        ("sample\n", "coluna de arquivo"),
        ("fastq_1\nx.fq\n", "coluna de arquivo"),
        ("sample,fastq_1,fastq_1\na,x.fq,y.fq\n", "repetida"),
        ("sample,fastq_1,fastq_3\na,x.fq,y.fq\n", "coluna sem uso"),
        ("sample,fastq_1,md5_2\na,x.fq,y\n", "coluna sem uso"),
        ("sample,fastq_1,run\na,x.fq,y\n", "reservado"),
        ("sample,fastq_1\n", "nenhuma amostra"),
        ("sample,fastq_1\na\n", "1 colunas"),
        ("sample,fastq_1\n,x.fq\n", "'sample' vazio"),
        ("sample,fastq_1,group\na,,g\n", "nenhum arquivo"),
        ("sample,fastq_1,fastq_2\na,,y.fq\n", "fastq_2 sem fastq_1"),
        ("sample,fastq_1\na,x.fq\nb,x.fq\n", "já aparece na linha 2"),
        ("sample,fastq_1,fastq_2\na,x.fq,x.fq\n", "já aparece"),
        ("sample,fastq_1,md5_1\na,x.fq,123\n", "não é um MD5"),
        ("sample,fastq_1\na,ws/runs/S1/fastq/x.fq\n", "originais precisam ficar fora"),
    ],
)
def test_samplesheet_refusals(tmp_path, text, message):
    sheet = tmp_path / "s.csv"
    sheet.write_text(text, encoding="utf-8")
    with pytest.raises(SamplesheetError, match=message):
        read_samplesheet(tmp_path / "ws", str(sheet))


def test_samplesheet_paths_start_at_the_sheet_folder_and_bom_is_accepted(tmp_path):
    sheet = tmp_path / "sheet.csv"
    sheet.write_text("\ufeffsample,fastq_1,file_long,batch\na,x.fq.gz,/abs/l.fq.gz,1\n\nb,y.fq.gz,,2\n", encoding="utf-8")
    data = read_samplesheet(tmp_path / "ws", str(sheet))
    assert data.file_columns == ("fastq_1", "file_long")
    assert data.rows[0] == {"sample": "a", "fastq_1": str(tmp_path / "x.fq.gz"), "file_long": "/abs/l.fq.gz", "batch": "1"}
    assert [f.path.name for f in data.files] == ["x.fq.gz", "l.fq.gz", "y.fq.gz"]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"accessions": "a.txt", "samplesheet": "s.tsv"}, "não os dois"),
        ({"samplesheet": "s.tsv", "drive_path": "gdrive:x"}, "drive_path"),
        ({"pipeline": {"name": "nf-core/rnaseq"}}, "obrigatória"),
        ({"pipeline": {"name": "nf-core/rnaseq", "release": "master"}}, "número de versão"),
        ({"pipeline": {"name": "nf-core/rnaseq", "release": 3.28}}, "número de versão"),
        ({"pipeline": {"name": "rnaseq", "release": "3.28.0"}}, "organização"),
        ({"pipeline": {"name": "nf-core/rnaseq", "release": "3.28.0", "params": {"outdir": "x"}}}, "preenchido"),
        ({"pipeline": {"name": "nf-core/rnaseq", "release": "3.28.0", "params": {"publish-dir-mode": "link"}}}, "preenchido"),
        ({"pipeline": {"params": {"primerFwd": "ACGT"}}}, "chave própria"),
        ({"pipeline": {"columns": {"sample": "{sample}"}}}, "não se aplicam"),
        ({"pipeline": {"name": "nf-core/rnaseq", "release": "3.28.0", "format": "xlsx"}}, "aceitos"),
        ({"pipeline": {"nome": "x"}}, "chave desconhecida"),
    ],
)
def test_run_config_refusals(body, message):
    with pytest.raises(ConfigError, match=message):
        parse_runs({"runs": {"S1": body}})


# fetch ----------------------------------------------------------------------


def test_own_files_are_checked_in_place_without_reference_md5(tmp_path, capsys):
    ws, lab = own_ws(tmp_path)
    before = snapshot(lab)
    assert main(["-w", str(ws.root), "fetch", "S1"]) == 0
    out = capsys.readouterr().out
    assert "sem MD5 de referência: 4" in out and "ENA" not in out
    assert ws.state.get("S1") == "MD5_OK"
    assert snapshot(lab) == before
    assert not (ws.root / "runs" / "S1" / "fastq").exists()
    manifest = json.loads((ws.root / "runs" / "S1" / "fetch_manifest.json").read_text(encoding="utf-8"))
    assert manifest["samplesheet"]["sha256"] == hashlib.sha256((lab / "samples.tsv").read_bytes()).hexdigest()
    assert manifest["files"][0]["md5_obtained"] == md5(lab / "a_fwd.fq.gz")
    assert {f["equal"] for f in manifest["files"]} == {None}
    done = [e for e in ws.ledger.entries() if e["event"] == "fetch_completed"][-1]["data"]
    assert (done["equal"], done["without_reference_md5"]) == (0, 4)
    assert ws.ledger.verify().ok


def test_declared_md5_is_compared(tmp_path):
    ws, lab = own_ws(tmp_path, header="sample\tfastq_1\tmd5_1", rows=["a\ta_fwd.fq.gz\t@", "b\tb_fwd.fq.gz\t" + "0" * 32])
    sheet = lab / "samples.tsv"
    sheet.write_text(sheet.read_text().replace("@", md5(lab / "a_fwd.fq.gz").upper()), encoding="utf-8")
    res = fetch.run_fetch(ws, "S1")
    assert (res["state"], res["equal"], res["without_reference_md5"]) == ("BLOCKED", 1, 0)
    assert [(p["sample"], p["reason"]) for p in res["problems"]] == [("b", "MD5 local diferente do MD5 da samplesheet")]


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        (lambda p: p.write_bytes(p.read_bytes()[:-12]), "gzip incompleto"),
        (lambda p: p.write_bytes(b""), "arquivo vazio"),
        (lambda p: p.unlink(), "não encontrado"),
    ],
)
def test_damaged_own_file_blocks_and_the_others_are_still_checked(tmp_path, damage, reason):
    ws, lab = own_ws(tmp_path)
    damage(lab / "a_rev.fq.gz")
    assert main(["-w", str(ws.root), "fetch", "S1"]) == 1
    assert ws.state.get("S1") == "BLOCKED"
    error = [e for e in ws.ledger.entries() if e["event"] == "error"][-1]["data"]
    assert len(error["files"]) == 1 and reason in error["files"][0]["reason"]
    manifest = json.loads((ws.root / "runs" / "S1" / "fetch_manifest.json").read_text(encoding="utf-8"))
    assert sum(f["md5_obtained"] is not None for f in manifest["files"]) >= 3


def test_fetch_of_own_files_refuses_download_options_and_missing_sheet(tmp_path):
    ws, lab = own_ws(tmp_path)
    with pytest.raises(fetch.FetchRefused, match="accessions"):
        fetch.run_fetch(ws, "S1", source="ena")
    (lab / "samples.tsv").unlink()
    with pytest.raises(fetch.FetchRefused, match="não encontrada"):
        fetch.run_fetch(ws, "S1")
    assert ws.state.get("S1") == "PENDING"


# run ------------------------------------------------------------------------


def test_ampliseq_with_own_files_and_declared_params(tmp_path):
    extra = (
        "    region: ITS1\n    primers: {forward: null, reverse: null}\n    pipeline:\n      params:\n"
        "        skip_cutadapt: true\n        sequencing_type: pacbio\n        cut_its: its1\n"
        '        dada_ref_tax_custom: "{workspace}/ref.fa"\n'
    )
    ws, lab = own_ws(tmp_path, extra, header="sample\tfastq_1", rows=["alpha\ta_fwd.fq.gz", "beta\tb_fwd.fq.gz"])
    fetch.run_fetch(ws, "S1")
    tools = FakeRunTools()
    assert go(ws, tools)["state"] == "PROCESSING"
    folder = ws.root / "runs" / "S1" / "ampliseq"
    assert str(lab / "a_fwd.fq.gz") in (folder / "samplesheet.tsv").read_text(encoding="utf-8")
    params = yaml.safe_load((folder / "params.yaml").read_text(encoding="utf-8"))
    assert params == {
        "input": str(folder / "samplesheet.tsv"),
        "outdir": str(ws.root / "runs" / "S1" / "results"),
        "skip_cutadapt": True,
        "sequencing_type": "pacbio",
        "cut_its": "its1",
        "dada_ref_tax_custom": f"{ws.root}/ref.fa",
    }


@pytest.mark.parametrize("extra", [AMPLICON, RNASEQ])
def test_a_project_folder_with_a_space_is_refused_before_the_run_and_can_be_renamed(tmp_path, extra):
    ws, lab = own_ws(tmp_path, extra)
    # The files are inside the project, declared from its folder, as after `cp -R` or a rename of the folder.
    lab.rename(ws.root / "reads")
    ws.runs_file.write_text(f"runs:\n  S1:\n    samplesheet: reads/samples.tsv\n{extra}", encoding="utf-8")
    spaced = Workspace(ws.root.rename(tmp_path / "Minha Tese"))
    fetch.run_fetch(spaced, "S1")
    tools = FakeRunTools()
    with pytest.raises(run.RunRefused, match="espaço no caminho"):
        go(spaced, tools)
    assert spaced.state.get("S1") == "MD5_OK"
    assert tools.calls == []

    renamed = Workspace(spaced.root.rename(tmp_path / "Minha_Tese"))
    assert go(renamed)["state"] == "PROCESSING"
    folder = renamed.root / "runs" / "S1" / ("ampliseq" if extra == AMPLICON else "pipeline")
    sheet = next(folder.glob("samplesheet.*")).read_text(encoding="utf-8")
    assert str(renamed.root / "reads" / "a_fwd.fq.gz") in sheet
    assert "Minha Tese" not in sheet


def test_a_changed_file_is_still_found_after_the_project_folder_is_renamed(tmp_path):
    ws, lab = own_ws(tmp_path)
    lab.rename(ws.root / "reads")
    ws.runs_file.write_text(f"runs:\n  S1:\n    samplesheet: reads/samples.tsv\n{AMPLICON}", encoding="utf-8")
    fetch.run_fetch(ws, "S1")
    moved = Workspace(ws.root.rename(tmp_path / "other"))
    (moved.root / "reads" / "a_fwd.fq.gz").write_bytes(fastq(b"TTTT"))
    assert go(moved)["state"] == "BLOCKED"


def test_a_fastq_name_with_a_space_is_refused_before_the_run(tmp_path):
    ws, lab = own_ws(tmp_path, rows=["alpha\ta fwd.fq.gz\ta_rev.fq.gz\tcase"])
    (lab / "a_fwd.fq.gz").rename(lab / "a fwd.fq.gz")
    fetch.run_fetch(ws, "S1")
    with pytest.raises(run.RunRefused, match="espaço no nome: a fwd.fq.gz"):
        go(ws)
    assert ws.state.get("S1") == "MD5_OK"


def test_other_pipeline_gets_its_own_sheet_release_and_params(tmp_path):
    extra = RNASEQ + (
        "      params: {aligner: star_salmon}\n"
        "      columns:\n        sample: \"{sample}\"\n        fastq_1: \"{fastq_1}\"\n        fastq_2: \"{fastq_2}\"\n"
        "        strandedness: auto\n        note: \"{group}, {run}\"\n"
    )
    # Two rows of the same sample are two lanes, which rnaseq joins.
    ws, lab = own_ws(tmp_path, extra, rows=["01-A\ta_fwd.fq.gz\ta_rev.fq.gz\tcase", "01-A\tb_fwd.fq.gz\tb_rev.fq.gz\tcase"])
    fetch.run_fetch(ws, "S1")
    tools = FakeRunTools()
    res = go(ws, tools)
    assert (res["state"], res["samples"]) == ("PROCESSING", 1)
    folder = ws.root / "runs" / "S1" / "pipeline"
    with (folder / "samplesheet.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows[0] == {
        "sample": "01-A", "fastq_1": str(lab / "a_fwd.fq.gz"), "fastq_2": str(lab / "a_rev.fq.gz"),
        "strandedness": "auto", "note": "case, S1",
    }
    assert yaml.safe_load((folder / "params.yaml").read_text(encoding="utf-8")) == {
        "input": str(folder / "samplesheet.csv"), "outdir": str(ws.root / "runs" / "S1" / "results"),
        "aligner": "star_salmon",
    }
    argv = next(c for c in tools.calls if c[0] == "nextflow" and "run" in c)
    assert "nf-core/rnaseq" in argv and argv[argv.index("-r") + 1] == "3.28.0"
    assert not any("ampliseq" in part for part in argv)
    env = [e for e in ws.ledger.entries() if e["event"] == "environment"][-1]["data"]
    cited = bundle._detect_citations(list(ws.ledger.entries()))
    assert "straub2020ampliseq" not in cited
    assert env["pipeline"] == {"name": "nf-core/rnaseq", "release": "3.28.0"} and env["ampliseq_release"] is None


def test_public_data_with_other_pipeline(tmp_path):
    from tests.test_run import make_ready_ws

    ws = make_ready_ws(tmp_path, region=None, fwd=None, rev=None)
    ws.runs_file.write_text(
        "runs:\n  S1:\n    accessions: data/accessions/S1_runs.txt\n" + RNASEQ + "      format: tsv\n", encoding="utf-8"
    )
    assert go(ws)["state"] == "PROCESSING"
    lines = (ws.root / "runs" / "S1" / "pipeline" / "samplesheet.tsv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "sample\tfastq_1\tfastq_2" and lines[1].startswith("SRR1\t") and len(lines) == 3


def test_unknown_placeholder_and_repeated_ampliseq_sample_are_refused(tmp_path):
    ws, _ = own_ws(tmp_path, RNASEQ + '      columns: {sample: "{smaple}"}\n')
    fetch.run_fetch(ws, "S1")
    with pytest.raises(run.RunRefused, match="smaple"):
        go(ws)
    (tmp_path / "x").mkdir()
    other, _ = own_ws(tmp_path / "x", rows=["a1\ta_fwd.fq.gz\ta_rev.fq.gz\tg", "a1\tb_fwd.fq.gz\tb_rev.fq.gz\tg"])
    fetch.run_fetch(other, "S1")
    with pytest.raises(run.RunRefused, match="repetido"):
        go(other)
    assert other.state.get("S1") == "MD5_OK"


@pytest.mark.parametrize("change", ["file", "sheet"])
def test_files_changed_after_fetch_block_the_run(tmp_path, change, monkeypatch, capsys):
    ws, lab = own_ws(tmp_path)
    fetch.run_fetch(ws, "S1")
    if change == "file":
        (lab / "b_rev.fq.gz").write_bytes(fastq(b"TTTTTTTTTT"))
    else:
        with (lab / "samples.tsv").open("a", encoding="utf-8") as fh:
            fh.write("gamma\tc.fq.gz\t\tcase\n")
    tools = FakeRunTools()
    original = run.run_pipeline
    with monkeypatch.context() as patch:
        patch.setattr(run, "run_pipeline", lambda w, r, **kw: original(w, r, runner=tools, environ={}, **kw))
        assert main(["-w", str(ws.root), "run", "S1"]) == 1
    assert ("b_rev.fq.gz" if change == "file" else "samples.tsv") in capsys.readouterr().out
    assert ws.state.get("S1") == "BLOCKED"
    assert not any(c[0] == "nextflow" and "run" in c for c in tools.calls)
    # The researcher can check the files again, with a justification.
    ws.state.move("S1", "FETCHING", justification="arquivo trocado pelo laboratório")
    if change == "file":
        assert fetch.run_fetch(ws, "S1")["state"] == "MD5_OK"
        assert go(ws)["state"] == "PROCESSING"
    assert ws.ledger.verify().ok


def test_results_of_another_pipeline_are_not_mixed(tmp_path):
    ws, _ = own_ws(tmp_path)
    fetch.run_fetch(ws, "S1")
    go(ws)
    text = ws.runs_file.read_text(encoding="utf-8")
    ws.runs_file.write_text(text + RNASEQ, encoding="utf-8")
    with pytest.raises(run.RunRefused, match="já tem saídas de nf-core/ampliseq"):
        go(ws)


# measure, rules, publish, clean -----------------------------------------------


def _with_results(ws: Workspace) -> Path:
    fetch.run_fetch(ws, "S1")
    go(ws)
    results = ws.root / "runs" / "S1" / "results"
    data = results / "multiqc" / "star_salmon" / "multiqc_report_data"
    data.mkdir(parents=True)
    (data / "multiqc_general_stats.txt").write_text(
        "Sample\tSTAR-uniquely_mapped_percent\tnote\nalpha\t91.5\tx\nbeta\t40.0\ty\n", encoding="utf-8"
    )
    (results / "multiqc" / "report.html").write_text("<html></html>", encoding="utf-8")
    (results / "star_salmon").mkdir()
    (results / "star_salmon" / "big.bam").write_bytes(b"bam")
    return results


def test_generic_metrics_rules_publish_and_clean_keep_the_originals(tmp_path, capsys):
    ws, lab = own_ws(tmp_path, RNASEQ)
    results = _with_results(ws)
    before = snapshot(lab)
    ws.rules_file.write_text(
        "output: {files_min: 1}\nmultiqc: {star_uniquely_mapped_percent_min: 30, other_column_max: 5}\n", encoding="utf-8"
    )
    assert main(["-w", str(ws.root), "measure", "S1"]) == 0
    assert "multiqc.other_column_max" in capsys.readouterr().out
    report = json.loads((ws.metrics_dir / "S1.json").read_text(encoding="utf-8"))
    values = report["values"]
    assert values["output.files"]["value"] == 3 and values["output.files"]["result"] == "within"
    assert [values[f"multiqc.star_uniquely_mapped_percent_{s}"]["value"] for s in ("min", "median", "max")] == [40, 65.75, 91.5]
    assert not any("note" in key for key in values)
    assert report["samples"]["beta"] == {"star_uniquely_mapped_percent": 40}
    listing = Path(values["output.bytes"]["source"]["path"])
    assert "star_salmon/big.bam\t3" in listing.read_text(encoding="utf-8")
    assert values["output.bytes"]["source"]["sha256"] == hashlib.sha256(listing.read_bytes()).hexdigest()

    tools = FakePublishTools()
    assert publish.publish_run(ws, "S1", runner=tools)["state"] == "PUBLISHED"
    sent = set(tools.remote)
    assert "artifacts/results/multiqc/report.html" in sent and "metrics/S1_output_files.tsv" in sent
    assert not any(name.endswith((".bam", ".fq.gz")) for name in sent)

    work = ws.root / "runs" / "S1" / "work" / "ab"
    work.mkdir(parents=True)
    (work / "out.txt").write_text("x", encoding="utf-8")
    (work / "a_fwd.fq.gz").symlink_to(lab / "a_fwd.fq.gz")
    (work / "lab").symlink_to(lab, target_is_directory=True)
    assert publish.clean_run(ws, "S1", runner=tools)["state"] == "CLEANED"
    assert not work.exists() and snapshot(lab) == before and results.exists()
    cleaned = [e for e in ws.ledger.entries() if e["event"] == "cleaned"][-1]["data"]
    assert (cleaned["deleted_count"], cleaned["links_removed"]) == (1, 2)
    assert ws.ledger.verify().ok


def test_generic_rule_violation_blocks_and_dry_run_writes_nothing(tmp_path):
    ws, _ = own_ws(tmp_path, RNASEQ)
    _with_results(ws)
    ws.rules_file.write_text("multiqc: {star_uniquely_mapped_percent_min: 50}\n", encoding="utf-8")
    assert measure.dry_run_measure(ws, "S1")["simulated_state"] == "BLOCKED"
    assert not (ws.metrics_dir / "S1_output_files.tsv").exists() and ws.state.get("S1") == "PROCESSING"
    res = measure.measure_run(ws, "S1")
    assert res["state"] == "BLOCKED"
    assert [v["metric"] for v in res["violations"]] == ["multiqc.star_uniquely_mapped_percent_min"]
    assert res["rules_without_metric"] == []


def test_two_multiqc_tables_are_kept_apart_and_empty_results_are_refused(tmp_path):
    ws, _ = own_ws(tmp_path, RNASEQ)
    fetch.run_fetch(ws, "S1")
    go(ws)
    with pytest.raises(measure.MeasureRefused, match="nenhum arquivo de resultado"):
        measure.measure_run(ws, "S1")
    results = ws.root / "runs" / "S1" / "results"
    for name, value in (("one", 1), ("two", 2)):
        (results / name).mkdir(parents=True)
        (results / name / "multiqc_general_stats.txt").write_text(f"Sample\treads\na\t{value}\n", encoding="utf-8")
    measure.measure_run(ws, "S1")
    values = json.loads((ws.metrics_dir / "S1.json").read_text(encoding="utf-8"))["values"]
    assert (values["multiqc.one_reads_max"]["value"], values["multiqc.two_reads_max"]["value"]) == (1, 2)


@pytest.mark.parametrize("suffix", [".txt", ".tsv", ".csv", ".json", ".yaml"])
def test_the_multiqc_table_is_read_in_the_format_the_pipeline_chose(tmp_path, suffix):
    rows = {"007": {"fastp-q30_rate": 91.5, "passed": True}, "b": {"fastp-q30_rate": 40.0, "bowtie2-rate": 3}}
    path = tmp_path / f"multiqc_general_stats{suffix}"
    if suffix == ".json":
        text = json.dumps(rows)
    elif suffix == ".yaml":
        text = yaml.safe_dump(rows)
    else:
        sep = "," if suffix == ".csv" else "\t"
        lines = (["Sample", "fastp-q30_rate", "passed", "bowtie2-rate"], ["007", "91.5", "True", ""], ["b", "40.0", "", "3"])
        text = "".join(sep.join(line) + "\n" for line in lines)
    path.write_text(text, encoding="utf-8")
    values, samples = measure._extract_generic_values("S1", tmp_path, {})
    numbers = {k: v["value"] for k, v in values.items() if k.startswith("multiqc.")}
    assert numbers == {
        "multiqc.fastp_q30_rate_min": 40.0, "multiqc.fastp_q30_rate_median": 65.75, "multiqc.fastp_q30_rate_max": 91.5,
        "multiqc.bowtie2_rate_min": 3.0, "multiqc.bowtie2_rate_median": 3.0, "multiqc.bowtie2_rate_max": 3.0,
    }
    assert samples == {"007": {"fastp_q30_rate": 91.5}, "b": {"fastp_q30_rate": 40.0, "bowtie2_rate": 3.0}}


def test_the_same_multiqc_table_in_two_formats_counts_once_and_a_broken_one_is_refused(tmp_path):
    (tmp_path / "multiqc_general_stats.yaml").write_text("a: {reads: 1}\n", encoding="utf-8")
    (tmp_path / "multiqc_general_stats.json").write_text('{"a": {"reads": 1}}', encoding="utf-8")
    values, _ = measure._extract_generic_values("S1", tmp_path, {})
    assert values["multiqc.reads_max"]["source"]["path"].endswith(".json")
    (tmp_path / "multiqc_general_stats.json").write_text("{", encoding="utf-8")
    with pytest.raises(measure.MeasureRefused, match="não pode ser lida"):
        measure._extract_generic_values("S1", tmp_path, {})


def test_a_rule_is_compared_with_the_number_and_not_with_a_short_version_of_it(tmp_path):
    values: dict = {}
    rules = {"multiqc": {"depth_min": 30, "error_max": 0.00002}}
    for key, number in (("multiqc.depth", 29.99996), ("multiqc.error", 0.00004), ("output.bytes", 12345678901.0)):
        measure._add_metric(values, rules, key, number, "", {})
    assert {k: (v["value"], v["result"]) for k, v in values.items()} == {
        "multiqc.depth": (29.99996, "below"), "multiqc.error": (0.00004, "above"), "output.bytes": (12345678901.0, "no_rule"),
    }


def test_open_rule_keys_need_min_or_max(tmp_path):
    from amplisentinel.rules import load_rules

    ws, _ = own_ws(tmp_path, RNASEQ)
    ws.rules_file.write_text("multiqc: {reads: 5}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="_min ou _max"):
        load_rules(ws.rules_file)


def test_clean_refuses_when_the_fastq_folder_is_a_link(tmp_path):
    ws, lab = own_ws(tmp_path, RNASEQ)
    _with_results(ws)
    measure.measure_run(ws, "S1")
    tools = FakePublishTools()
    publish.publish_run(ws, "S1", runner=tools)
    before = snapshot(lab)
    (ws.root / "runs" / "S1" / "fastq").symlink_to(lab, target_is_directory=True)
    with pytest.raises(publish.CleanRefused, match="aponta para outra pasta"):
        publish.clean_run(ws, "S1", runner=tools)
    assert snapshot(lab) == before


# Tools that are only for amplicon ---------------------------------------------


def test_deblur_mounts_own_folders_read_only_and_refuses_other_pipelines(tmp_path):
    ws, lab = own_ws(tmp_path)
    with (ws.root / "amplisentinel.yaml").open("a", encoding="utf-8") as fh:
        fh.write(f"run:\n  qiime2_image: '{QIIME_DIGEST_IMAGE}'\n")
    ws.rules_file.write_text("deblur:\n  trim_length: 120\n", encoding="utf-8")
    fetch.run_fetch(ws, "S1")
    tools = FakeDeblurTools()
    deblur.run_deblur(ws, "S1", runner=tools)
    docker = [c for c in tools.calls if "--rm" in c]
    assert docker and all(f"{lab}:{lab}:ro" in c for c in docker)
    ws.runs_file.write_text(ws.runs_file.read_text(encoding="utf-8") + RNASEQ, encoding="utf-8")
    with pytest.raises(run.RunRefused, match="só para amplicon"):
        deblur.run_deblur(ws, "S1", runner=tools)


def test_primers_and_qc_profile_take_the_direction_from_the_sheet(tmp_path):
    ws, lab = own_ws(tmp_path)
    assert own_fastq_files(ws.root, str(lab / "samples.tsv")) == {
        lab / "a_fwd.fq.gz": "R1", lab / "a_rev.fq.gz": "R2", lab / "b_fwd.fq.gz": "R1", lab / "b_rev.fq.gz": "R2",
    }
    found = primers.run_primers(ws, "S1")
    assert "R2" in json.dumps(found)
    quality = qc_profile.run_qc_profile(ws, "S1")
    assert "R2" in json.dumps(quality)


def test_drive_reconciliation_and_region_compat_skip_what_does_not_apply(tmp_path):
    ws, _ = own_ws(tmp_path, RNASEQ)
    with pytest.raises(WorkspaceError, match="samplesheet"):
        reconcile.build(ws)
    with pytest.raises(region_compat.RegionCompatRefused, match="amplicon"):
        region_compat.run_region_compat(ws)


def test_merge_leaves_other_pipelines_out(tmp_path):
    ws = _setup_merge_ws(tmp_path)
    ws.runs_file.write_text(ws.runs_file.read_text(encoding="utf-8") + "  R1:\n" + RNASEQ, encoding="utf-8")
    ws.state.register(["R1"])
    res = merge.run_merge(ws, runner=FakeMergeTools())
    assert res["status"] == "COMPLETED" and res["runs_left_out"] == {"R1": "nf-core/rnaseq"}
    ws.runs_file.write_text("runs:\n  R1:\n" + RNASEQ, encoding="utf-8")
    with pytest.raises(merge.MergeRefused, match="amplicon"):
        merge.run_merge(ws, runner=FakeMergeTools())


def test_merge_accepts_any_classifier_outside_the_workspace(tmp_path):
    ws = _setup_merge_ws(tmp_path)
    unite = tmp_path / "refs" / "unite.qza"
    unite.parent.mkdir()
    unite.write_bytes(b"unite")
    config = ws.root / "amplisentinel.yaml"
    old = yaml.safe_load(config.read_text(encoding="utf-8"))
    image = old["merge"]["qiime2_image"]
    block = {"qiime2_image": image, "classifier": str(unite), "classifier_md5": md5(unite)}
    config.write_text(yaml.safe_dump({**old, "merge": block}), encoding="utf-8")
    tools = FakeMergeTools()
    assert merge.run_merge(ws, runner=tools)["status"] == "COMPLETED"
    assert any(f"{unite.parent}:{unite.parent}:ro" in c for c in tools.calls)
    data = [e for e in ws.ledger.entries() if e["event"] == "merge"][-1]["data"]
    assert data["classifier"]["md5"] == md5(unite) and "silva_classifier" not in data
    config.write_text(yaml.safe_dump({**old, "merge": {**old["merge"], **block}}), encoding="utf-8")
    with pytest.raises(ConfigError, match="não os dois pares"):
        merge.run_merge(ws, runner=tools)
