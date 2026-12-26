"""`amplisentinel steps`: ordered steps in plain words, with what is on record."""

import argparse
import asyncio
import hashlib
import http.client
import json
import threading
from pathlib import Path

import pytest

from amplisentinel import cli, oma, steps, ui
from amplisentinel.cli_help import COMMAND_GROUPS
from amplisentinel.queries import QueryError
from amplisentinel.run import render_columns
from amplisentinel.workspace import Workspace

ROOT = Path(__file__).resolve().parents[1]
OPINION = ("recomend", "sugeri", "sugest", "ideal", "melhor", "pior", "suspeit", "adequad", "recommend", "should", "optimal")

RUNS = """runs:
  A1:
    metadata: data/meta.tsv
    pipeline:
      params: {trunclenf: 230, skip_barplot: true}
  A2: {}
  M1:
    pipeline: {name: nf-core/mag, release: "5.0.0"}
  O1:
    pipeline: {name: nf-core/demo, release: "1.0.2"}
"""


def _ws(tmp_path) -> Workspace:
    ws = Workspace.create(tmp_path / "ws", name="geral", title="Projeto geral")
    ws.runs_file.write_text(RUNS, encoding="utf-8")
    ws.state.register(["A1", "A2", "M1", "O1"])
    return ws


def _subcommands() -> dict[str, argparse.ArgumentParser]:
    parser = cli.build_parser()
    action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return action.choices


def _digest(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


def _by_id(data: dict) -> dict[str, dict]:
    return {s["id"]: s for s in data["steps"]}


def test_every_command_is_in_exactly_one_help_group():
    grouped = [c for _, commands in COMMAND_GROUPS for c in commands]
    assert len(grouped) == len(set(grouped))
    assert set(grouped) == set(_subcommands())


def test_root_help_lists_every_command_once():
    text = cli.build_parser().format_help()
    for title, commands in COMMAND_GROUPS:
        assert title in text
        for c in commands:
            assert sum(line.startswith(f"  {c} ") or line == f"  {c}" for line in text.splitlines()) == 1, c


@pytest.mark.parametrize("path", steps.PATHS)
def test_paths_are_consistent(path):
    route = steps.PATHS[path]
    ids = [s.id for s in route.steps]
    phases = [p.id for p in route.phases]
    assert len(ids) == len(set(ids))
    order = [phases.index(s.phase) for s in route.steps]
    assert order == sorted(order) and set(order) == set(range(len(phases)))
    known = _subcommands()
    for text in [c for s in route.steps for c in s.commands] + [p.command for p in route.phases if p.command]:
        words = text.split()
        assert words[0] == "amplisentinel" and words[1] in known, text
        options = {o for a in known[words[1]]._actions for o in a.option_strings}
        assert all(w in options for w in words if w.startswith("--")), text


def test_ledger_events_named_in_steps_are_documented():
    documented = (ROOT / "docs" / "ledger-events.md").read_text(encoding="utf-8")
    for route in steps.PATHS.values():
        for s in route.steps:
            for event in s.events:
                assert f"`{event}`" in documented, event


def test_texts_have_no_opinion_and_no_long_dash():
    text = steps.render_markdown()
    assert "\u2014" not in text and "\u2013" not in text
    low = text.lower()
    for word in OPINION:
        assert word not in low, word


def test_doc_equals_generated_text():
    assert (ROOT / "docs" / "etapas.md").read_text(encoding="utf-8") == steps.render_markdown()


def test_run_shows_declared_values_records_and_writes_nothing(tmp_path):
    ws = _ws(tmp_path)
    (ws.root / "data" / "meta.tsv").write_text("sample\tgroup\ns1\ta\n", encoding="utf-8")
    ws.ledger.append("fetch_completed", {"run": "A1", "result": "MD5_OK"})
    ws.ledger.append("fetch_completed", {"run": "A2", "result": "BLOCKED"})
    ws.state.move("A2", "FETCHING")
    ws.state.move("A2", "BLOCKED")
    table = ws.root / "runs" / "A1" / "results" / "dada2" / "ASV_table.tsv"
    table.parent.mkdir(parents=True)
    table.write_text("ASV\ts1\n", encoding="utf-8")
    before = _digest(ws.root)

    a1 = steps.steps_report(ws, "A1")
    s = _by_id(a1)
    assert a1["path"] == "amplicon"
    assert s["planilha"]["status"] == steps.RECORDED
    assert s["arquivos"]["status"] == steps.RECORDED
    assert s["arquivos"]["records"][0]["event"] == "fetch_completed"
    assert s["asv"]["status"] == steps.RECORDED
    assert s["asv"]["declared"]["pipeline.params.trunclenf"] == 230
    assert s["asv"]["declared"]["pipeline.params.trunclenr"] is None
    assert s["composicao"]["status"] == steps.SKIPPED
    assert s["taxonomia"]["status"] == steps.NOT_RECORDED
    assert all(len(src["sha256"]) == 64 for src in a1["sources"])

    a2 = _by_id(steps.steps_report(ws, "A2"))
    assert a2["arquivos"]["status"] == steps.BLOCKED
    assert a2["asv"]["status"] == steps.NOT_RECORDED, "the files of another run are not a record of this one"

    assert steps.steps_report(ws, "M1")["path"] == "metagenome"
    assert steps.steps_report(ws, "O1")["path"] == "other"
    assert _digest(ws.root) == before


def test_readme_example_of_taxprofiler_follows_the_profiling_path(tmp_path):
    ws = _ws(tmp_path)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    blocks = [b.split("```")[0] for b in readme.split("```yaml\n")]
    example = next(b for b in blocks if "name: nf-core/taxprofiler" in b)
    ws.runs_file.write_text(example, encoding="utf-8")
    ws.state.register(["SHOT1"])
    data = steps.steps_report(ws, "SHOT1")
    assert data["path"] == "profiling"
    assert _by_id(data)["taxonomia"]["declared"]["pipeline.params.run_kraken2"] is True
    rows = [{"sample": "S1", "run": "SHOT1", "fastq_1": "/x/S1_1.fastq.gz", "fastq_2": "/x/S1_2.fastq.gz"}]
    assert render_columns(rows, ws.runs()["SHOT1"].pipeline).splitlines() == [
        "sample,run_accession,instrument_platform,fastq_1,fastq_2",
        "S1,SHOT1,ILLUMINA,/x/S1_1.fastq.gz,/x/S1_2.fastq.gz",
    ]


def test_galaxy_tools_come_with_their_tutorial():
    used = {s.tutorial for route in steps.PATHS.values() for s in route.steps if s.tutorial}
    listed = [name for _, names, _ in steps.GALAXY_MODULES for name in names]
    assert used <= set(listed) == set(steps.GALAXY_TUTORIALS)
    assert len(listed) == len(set(listed))
    assert all(s.tutorial for route in steps.PATHS.values() for s in route.steps if s.galaxy)
    for _, names, without in steps.GALAXY_MODULES:
        assert bool(without) is not bool(used & set(names)), names
    text = steps.render_step(steps.steps_map("profiling"), steps.find_step(steps.steps_map("profiling"), "abundancia"))
    assert "no Galaxy:\n  Bracken\n" in text and "tutorials/taxonomic-profiling/tutorial.html" in text


def test_oma_chapters_name_real_commands():
    known = _subcommands()
    for page, c in oma.CHAPTERS.items():
        assert c.functions and (c.commands or c.missing), page
        for command in c.commands:
            words = command.split()
            options = {o for a in known[words[0]]._actions for o in a.option_strings}
            assert all(w in options for w in words if w.startswith("--")), command
    assert [c.number for c in oma.CHAPTERS.values()] == list(range(3, 23))
    assert {page for route in steps.PATHS.values() for s in route.steps for page in s.oma} <= set(oma.CHAPTERS)
    data = steps.steps_map("amplicon")
    text = steps.render_step(data, steps.find_step(data, "diferencas"))
    assert "cap. 16, Differential prevalence: maaslin3, dipper" in text
    assert f"{oma.BOOK}pages/differential_prevalence.html" in text


@pytest.mark.parametrize(("pipeline", "path"), [
    ("nf-core/ampliseq", "amplicon"), ("nf-core/mag", "metagenome"), ("nf-core/taxprofiler", "profiling"),
    ("nf-core/metatdenovo", "metatranscriptome"), ("nf-core/rnaseq", "other")])
def test_path_of_each_pipeline(tmp_path, pipeline, path):
    ws = _ws(tmp_path)
    ws.runs_file.write_text(f'runs:\n  R1:\n    pipeline: {{name: {pipeline}, release: "1.0.0"}}\n', encoding="utf-8")
    ws.state.register(["R1"])
    assert steps.steps_report(ws, "R1")["path"] == path
    choices = next(a for a in _subcommands()["steps"]._actions if a.dest == "path").choices
    assert list(choices) == list(steps.PATHS)


def test_merge_does_not_apply_to_a_project_with_one_amplicon_run(tmp_path):
    ws = _ws(tmp_path)
    ws.runs_file.write_text("runs:\n  A1: {}\n", encoding="utf-8")
    assert _by_id(steps.steps_report(ws, "A1"))["juntar"]["status"] == steps.NOT_APPLICABLE


def test_refusals(tmp_path):
    ws = _ws(tmp_path)
    with pytest.raises(QueryError):
        steps.steps_report(ws, "NOPE")
    with pytest.raises(QueryError):
        steps.steps_report(ws, "../A1")
    with pytest.raises(QueryError):
        steps.steps_report(ws, "A1", "metagenome")
    with pytest.raises(QueryError):
        steps.steps_map("nope")
    with pytest.raises(QueryError):
        steps.find_step(steps.steps_map(), "99")


def test_cli(tmp_path, capsys):
    ws = _ws(tmp_path)
    base = ["-w", str(ws.root), "steps"]
    assert cli.main([*base, "A1"]) == 0
    text = capsys.readouterr().out
    assert "corrida: A1" in text and "amplisentinel run A1" in text and "<CORRIDA>" not in text
    assert cli.main([*base, "A1", "--step", "asv"]) == 0
    by_name = capsys.readouterr().out
    assert "pipeline.params.trunclenf: 230" in by_name and "pipeline.params.trunclenr: não declarado" in by_name
    assert cli.main([*base, "A1", "--step", "5"]) == 0
    assert capsys.readouterr().out == by_name
    assert cli.main([*base, "--path", "metagenome", "--format", "json"]) == 0
    assert "nf-core/mag" in capsys.readouterr().out
    assert cli.main([*base, "NOPE"]) != 0


def test_dashboard_pages(tmp_path):
    ws = _ws(tmp_path)
    before = _digest(ws.root)
    srv = ui.UiServer(ws, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        def get(path):
            con = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=10)
            con.request("GET", path)
            res = con.getresponse()
            return res.status, res.read().decode("utf-8")

        code, body = get("/steps")
        assert code == 200 and 'href="/steps/A1"' in body and "Das leituras às ASVs" in body
        code, body = get("/steps/A1")
        assert code == 200 and "amplisentinel run A1" in body and "<CORRIDA>" not in body and "&lt;CORRIDA&gt;" not in body
        assert 'href="/steps/A1"' in get("/run/A1")[1]
        code, body = get("/steps/%3Cscript%3E")
        assert code == 404 and "<script>" not in body
    finally:
        srv.shutdown()
        srv.server_close()
    assert _digest(ws.root) == before


def test_mcp_tool(tmp_path):
    pytest.importorskip("mcp")
    from mcp.server.mcpserver.exceptions import ToolError

    from amplisentinel.mcp_server import build_server

    srv = build_server(_ws(tmp_path))

    async def go():
        res = json.loads((await srv.call_tool("analysis_steps", {"run": "A1"})).content[0].text)
        assert res["run"] == "A1" and res["steps"][0]["id"] == "planilha"
        res = json.loads((await srv.call_tool("analysis_steps", {})).content[0].text)
        assert [m["path"] for m in res["maps"]] == ["amplicon", "metagenome", "other"]
        with pytest.raises(ToolError):
            await srv.call_tool("analysis_steps", {"run": "NOPE"})

    asyncio.run(go())


# One output of each kind, with the folders of the output lists in the tests of nf-core/mag 5.0.0 and 5.5.0.
MAG_OUTPUTS = {
    "limpeza": ("QC_shortreads/trimmomatic/s1/s1_trimmomatic_trim.log", "QC_longreads/NanoPlot/s1/raw_NanoStats.txt"),
    "genomas": ("GenomeBinning/SemiBin2/bins/MEGAHIT-SemiBin2-s1_0.fa.gz",),
    "funcao": ("Annotation/Prodigal/MEGAHIT/s1/MEGAHIT-s1_prodigal.faa.gz",
               "Annotation/Prokka/MEGAHIT/MEGAHIT-MetaBAT2-s1.1/MEGAHIT-MetaBAT2-s1.1.faa"),
}


# Names from the output lists in the tests of nf-core/taxprofiler 2.0.1.
TAXPROFILER_OUTPUTS = {
    "limpeza": ("fastqc/raw/2612_ERR5766176_raw_1_fastqc.html", "falco/raw/ERR3201952_ERR3201952_raw_falco_report.html",
                "fastp/2612_ERR5766176.fastp.json", "nanoq/ERR3201952_ERR3201952_filtered.stats"),
    "hospedeiro": ("bowtie2/align/2612_ERR5766176.bowtie2.log",),
    "taxonomia": ("kraken2/db2/2612_ERR5766176_db2.kraken2.kraken2.report.txt",
                  "metaphlan/metaphlan4/2612_ERR5766176_metaphlan4.metaphlan_profile.txt"),
    "abundancia": ("bracken/db1/2612_ERR5766176_db1.bracken.tsv",),
    "composicao": ("krona/kraken2_db2.html",),
    "padrao": ("taxpasta/bracken_db1.tsv",),
}


# Names from the output lists in the tests of nf-core/metatdenovo 2.1.0.
METATDENOVO_OUTPUTS = {
    "limpeza": ("trimgalore/fastqc/R1_1_val_1_fastqc.html",),
    "ribossomo": ("bbmap/bbduk/SAMPLE1_PE.bbduk.log",),
    "montagem": ("megahit/megahit_assembly.contigs.fa.gz", "quast/megahit.tsv"),
    "genes": ("summary_tables/megahit.prodigal.counts.tsv.gz", "featurecounts/SAMPLE1_PE.prodigal.featureCounts.tsv"),
    "funcao": ("summary_tables/megahit.prodigal.kofamscan-uniq.tsv.gz", "summary_tables/megahit.prodigal.emapper.tsv.gz"),
    "taxonomia": ("summary_tables/megahit.prodigal.gtdb-r220-test.diamond.taxonomy.tsv.gz",),
}
OUTPUTS = [(MAG_OUTPUTS, steps.METAGENOME), (TAXPROFILER_OUTPUTS, steps.PROFILING),
           (METATDENOVO_OUTPUTS, steps.METATRANSCRIPTOME)]


@pytest.mark.parametrize(("outputs", "step"), [(o, s) for o, route in OUTPUTS for s in route],
                         ids=lambda v: getattr(v, "id", ""))
def test_steps_find_the_files_of_the_pipeline(tmp_path, outputs, step):
    for rel in outputs.get(step.id, ()):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
        found = steps._file_records(tmp_path, step.files, tmp_path)
        assert rel in {r["path"] for r in found}, rel
