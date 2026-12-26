"""Command line interface.

Every command acts on one workspace (one research project), chosen with
--workspace, the AMPLISENTINEL_WORKSPACE variable, or the current folder.

Output rule: every command prints data (values, states, file paths, hashes).
No command prints recommendations.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import __version__, choices
from . import inventory as inv
from . import queries as q
from . import run as run_worker
from .cli_help import GroupedParser, fill_missing_help
from .common import input_file_error_message, safe_prefix, space_in_folder
from .ext import ToolError
from .lazy import LazyModule
from .nextflow_log import pipeline_errors, pipeline_warnings
from .runs import ConfigError
from .sample_match import report_match
from .state import SET_BY_COMMAND, TransitionError
from .workspace import Workspace, WorkspaceError

if TYPE_CHECKING:
    from . import (
        aldex,
        alpha_lmm,
        assembly,
        asv_search,
        batch_audit,
        between,
        bio_export,
        biomarker_eval,
        bundle,
        collapse_taxa,
        community_types,
        compositional,
        confounders,
        cooccurrence,
        core_microbiome,
        da_consensus,
        deblur,
        decontam,
        decontam_py,
        diff_abund,
        diff_prevalence,
        diversity,
        doctor,
        env_gradient,
        fetch,
        figures,
        functional,
        indval,
        interop,
        listen,
        longitudinal,
        maaslin,
        mags,
        measure,
        merge,
        meta_effect,
        metadata_check,
        metadata_reconcile,
        mixs_export,
        ml,
        ml_audit,
        niche_audit,
        ordination,
        outlier_audit,
        pathway_enrich,
        permdisp,
        phylo,
        plasmids,
        power,
        primers,
        procrustes,
        profile_table,
        publish,
        qc_profile,
        rarefaction,
        reconcile,
        refdb,
        region_compat,
        report,
        richness_extrap,
        sensitivity,
        seq_qc,
        serve_all,
        source_track,
        submission,
        taxonomy,
        temporal_dynamics,
        varpart,
        workspace_compare,
    )
else:
    # Loaded on first use: the analysis modules bring in pandas, scipy and matplotlib.
    aldex = LazyModule("aldex")
    alpha_lmm = LazyModule("alpha_lmm")
    assembly = LazyModule("assembly")
    asv_search = LazyModule("asv_search")
    batch_audit = LazyModule("batch_audit")
    between = LazyModule("between")
    bio_export = LazyModule("bio_export")
    biomarker_eval = LazyModule("biomarker_eval")
    bundle = LazyModule("bundle")
    collapse_taxa = LazyModule("collapse_taxa")
    community_types = LazyModule("community_types")
    compositional = LazyModule("compositional")
    confounders = LazyModule("confounders")
    cooccurrence = LazyModule("cooccurrence")
    core_microbiome = LazyModule("core_microbiome")
    da_consensus = LazyModule("da_consensus")
    deblur = LazyModule("deblur")
    decontam = LazyModule("decontam")
    decontam_py = LazyModule("decontam_py")
    diff_abund = LazyModule("diff_abund")
    diversity = LazyModule("diversity")
    doctor = LazyModule("doctor")
    env_gradient = LazyModule("env_gradient")
    fetch = LazyModule("fetch")
    figures = LazyModule("figures")
    functional = LazyModule("functional")
    indval = LazyModule("indval")
    interop = LazyModule("interop")
    listen = LazyModule("listen")
    longitudinal = LazyModule("longitudinal")
    diff_prevalence = LazyModule("diff_prevalence")
    maaslin = LazyModule("maaslin")
    mags = LazyModule("mags")
    measure = LazyModule("measure")
    merge = LazyModule("merge")
    meta_effect = LazyModule("meta_effect")
    metadata_check = LazyModule("metadata_check")
    metadata_reconcile = LazyModule("metadata_reconcile")
    mixs_export = LazyModule("mixs_export")
    ml = LazyModule("ml")
    ml_audit = LazyModule("ml_audit")
    niche_audit = LazyModule("niche_audit")
    ordination = LazyModule("ordination")
    outlier_audit = LazyModule("outlier_audit")
    pathway_enrich = LazyModule("pathway_enrich")
    permdisp = LazyModule("permdisp")
    phylo = LazyModule("phylo")
    plasmids = LazyModule("plasmids")
    power = LazyModule("power")
    primers = LazyModule("primers")
    procrustes = LazyModule("procrustes")
    profile_table = LazyModule("profile_table")
    publish = LazyModule("publish")
    qc_profile = LazyModule("qc_profile")
    rarefaction = LazyModule("rarefaction")
    reconcile = LazyModule("reconcile")
    refdb = LazyModule("refdb")
    region_compat = LazyModule("region_compat")
    report = LazyModule("report")
    richness_extrap = LazyModule("richness_extrap")
    sensitivity = LazyModule("sensitivity")
    seq_qc = LazyModule("seq_qc")
    serve_all = LazyModule("serve_all")
    source_track = LazyModule("source_track")
    submission = LazyModule("submission")
    taxonomy = LazyModule("taxonomy")
    temporal_dynamics = LazyModule("temporal_dynamics")
    varpart = LazyModule("varpart")
    workspace_compare = LazyModule("workspace_compare")


def _ws(args) -> Workspace:
    return Workspace.open(args.workspace)


def _plain(value: Any) -> str:
    """A list, a count per name or an absent value in words, not in Python notation."""
    if value is None:
        return "não definido"
    if isinstance(value, dict):
        return ", ".join(f"{k}: {_plain(v)}" for k, v in value.items()) or "nenhum"
    if isinstance(value, (list, tuple, set)):
        return ", ".join(_plain(v) for v in value) or "nenhum"
    return str(value)


def _print_space_notice(ws: Workspace) -> None:
    notice = space_in_folder(ws.root)
    if notice:
        print(f"aviso: {notice}")


def cmd_new(args) -> int:
    ws = Workspace.create(args.path, args.name, args.title)
    ws.ledger.append("workspace_created", {"name": ws.name, "version": __version__})
    print(f"workspace criado: {ws.root}")
    _print_space_notice(ws)
    return 0


def cmd_init(args) -> int:
    ws = _ws(args)
    ws.ledger.append("init", {"version": __version__, "workspace": ws.name})
    new = ws.state.register(ws.configured_runs())
    print(f"workspace: {ws.name}")
    print(f"corridas registradas: {len(new)}")
    print(f"ledger: {ws.ledger.path}")
    _print_space_notice(ws)
    return 0


def cmd_status(args) -> int:
    data = q.status(_ws(args))
    if not data["runs"]:
        print(f"{data['workspace']}: nenhuma corrida registrada")
        return 0
    width = max(len(r) for r in data["runs"])
    print(f"workspace: {data['workspace']}")
    for run, st in data["runs"].items():
        print(f"{run.ljust(width)}  {st}")
    return 0


def cmd_steps(args) -> int:
    from . import steps

    if args.format == "md":
        print(steps.render_markdown(), end="")
        return 0
    try:
        if args.run is None and args.path:
            maps = [steps.steps_map(args.path)]
            data = {"run": None, "maps": maps}
        else:
            data = steps.steps_report(_ws(args), args.run, args.path)
            maps = data["maps"] if args.run is None else [data]
        found = [steps.find_step(m, args.step) for m in maps] if args.step else []
    except q.QueryError as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    if args.format == "json":
        print(json.dumps(found if args.step else data, indent=2, ensure_ascii=False, default=str))
    elif args.step:
        print("\n\n".join(steps.render_step(m, s) for m, s in zip(maps, found, strict=True)))
    else:
        print("\n\n".join(steps.render_map(m) for m in maps))
    return 0


def cmd_move(args) -> int:
    ws = _ws(args)
    command = SET_BY_COMMAND.get(args.to.upper())
    if command:
        print(
            f"recusado: {args.to.upper()} só é definido por `amplisentinel {command} {args.run}`, que confere os hashes",
            file=sys.stderr,
        )
        return 2
    try:
        ws.state.move(args.run, args.to.upper(), args.justification)
    except TransitionError as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(f"{ws.name}/{args.run} -> {args.to.upper()}")
    return 0


def cmd_decide(args) -> int:
    ws = _ws(args)
    entry = ws.ledger.append("decision", {"run": args.run, "text": args.text}, actor="human")
    print(f"decisão registrada: {entry['hash'][:12]}")
    return 0


def cmd_inventory(args) -> int:
    ws = _ws(args)
    summary = inv.build(ws.accessions_dir, ws.inventory_dir)
    ws.ledger.append("inventory_built", summary)
    print(f"workspace: {ws.name}")
    print(f"estudos: {summary['projects']}")
    print(f"accessions: {summary['accessions']}")
    print(f"não encontrados no ENA: {summary['not_found']}")
    for path, digest in summary["files"].items():
        print(f"{path}  sha256={digest[:16]}")
    if args.drive:
        rec = reconcile.build(ws)
        print("reconciliação com o Google Drive (sem download):")
        print(f"arquivos FASTQ esperados: {rec['files']}")
        print(f"presentes no Drive: {rec['present_in_drive']}")
        print(f"MD5 iguais ao ENA: {rec['equal']}")
        if rec["runs_with_own_data"]:
            print(f"corridas com arquivos próprios (sem registro no ENA): {', '.join(rec['runs_with_own_data'])}")
        if rec["runs_without_drive_path"]:
            print(f"corridas sem drive_path (não consultadas): {', '.join(rec['runs_without_drive_path'])}")
        print(f"{rec['output']['path']}  sha256={rec['output']['sha256'][:16]}")
    return 0


def cmd_fetch(args) -> int:
    ws = _ws(args)
    try:
        res = fetch.run_fetch(ws, args.run, via=args.via, source=args.source)
    except fetch.FetchRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(f"{ws.name}/{res['run']} -> {res['state']}")
    if res["source"] == "samplesheet":
        print(
            f"arquivos: {res['files']}  MD5 igual ao da samplesheet: {res['equal']}  "
            f"sem MD5 de referência: {res['without_reference_md5']}"
        )
        print("os arquivos foram lidos onde estão; nada foi copiado, movido ou apagado")
    else:
        print(f"arquivos: {res['files']}  MD5 igual ao ENA: {res['equal']}")
    for p in res["problems"]:
        where = p.get("file") or p.get("accession") or res["run"]
        log = f"  log: {p['log']['path']}" if p.get("log") else ""
        print(f"  {where}: {p['reason']}{log}")
    print(f"{res['manifest']['path']}  sha256={res['manifest']['sha256'][:16]}")
    _print_space_notice(ws)
    return 0 if res["state"] == "MD5_OK" else 1


def cmd_run(args) -> int:
    ws = _ws(args)
    if args.denoiser == "deblur":
        try:
            res = deblur.run_deblur(ws, args.run, trim_length=args.trim_length)
        except run_worker.RunRefused as exc:
            print(f"recusado: {exc}", file=sys.stderr)
            return 2
        print(f"{ws.name}/{res['run']} ({res['experiment_id']}) -> {res['status']}")
        if res.get("paired"):
            print("leituras usadas: só as forward (R1); o Deblur do QIIME 2 não usa as reverse")
        if res.get("error_log"):
            print(f"erro literal: {res['error_log']['path']}  sha256={res['error_log']['sha256'][:16]}")
        print(f"{res['manifest']['path']}  sha256={res['manifest']['sha256'][:16]}")
        return 0 if res["status"] == "COMPLETED" else 1
    try:
        res = run_worker.run_pipeline(ws, args.run, weblog_port=args.weblog_port)
    except run_worker.RunRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(f"{ws.name}/{res['run']} -> {res['state']}")
    if res.get("changed_files"):
        for c in res["changed_files"]:
            print(f"  {c['file']}: {c['reason']} (esperado {c['expected']}, obtido {c['obtained']})")
        return 1
    print(f"amostras: {res['samples']}")
    print(f"samplesheet: {res['samplesheet']['path']}  sha256={res['samplesheet']['sha256'][:16]}")
    print(f"params: {res['params']['path']}  sha256={res['params']['sha256'][:16]}")
    if res.get("error_log"):
        print(f"erro literal: {res['error_log']['path']}  sha256={res['error_log']['sha256'][:16]}")
    print(f"{res['manifest']['path']}  sha256={res['manifest']['sha256'][:16]}")
    from . import steps

    run_dir = ws.root / "runs" / res["run"]
    if res["state"] == "BLOCKED":
        print(f"espaço livre no disco quando parou: {res['disk_free_bytes'] / 1e9:.1f} GB")
        failures = pipeline_errors(run_dir)
        if failures["messages"]:
            print(f"{steps.ERRORS_TITLE}:")
            print("\n".join(steps.warning_lines(failures["messages"], "  ")))
            print(f"{failures['source']['path']}  sha256={failures['source']['sha256'][:16]}")
    messages = pipeline_warnings(run_dir)["messages"]
    if messages:
        print(f"{steps.WARNINGS_TITLE}:")
        print("\n".join(steps.warning_lines(messages, "  ")))
    return 0 if res["state"] == "PROCESSING" else 1


def cmd_verify(args) -> int:
    data = q.ledger_verify(_ws(args))
    if data["ok"]:
        print(f"ledger íntegro: {data['entries']} entradas")
        return 0
    print(f"ledger quebrado na linha {data['broken_at_line']}: {data['reason']}")
    return 1


def cmd_show(args) -> int:
    ws = _ws(args)
    fn = {
        "workspace": lambda: q.workspace_info(ws),
        "run": lambda: q.run_detail(ws, args.arg),
        "metrics": lambda: q.run_metrics(ws, args.arg),
        "inventory": lambda: q.inventory(ws, args.arg),
        "ledger": lambda: q.ledger_tail(ws, int(args.arg or 20)),
        "errors": lambda: q.errors(ws, args.arg),
        "reconciliation": lambda: q.reconciliation(ws, args.arg),
        "fetch-manifest": lambda: q.fetch_manifest(ws, args.arg),
        "process-events": lambda: q.process_events(ws, args.arg),
        "between": lambda: q.between_metrics(ws),
        "bioinfo-catalog": lambda: q.bioinfo_catalog(ws),
        "permdisp": lambda: q.permdisp_metrics(ws),
        "primers": lambda: q.primers_report(ws, args.arg),
        "qc-profile": lambda: q.qc_profile_report(ws, args.arg),
        "metadata-validation": lambda: q.metadata_validation(ws),
        "confounders": lambda: q.confounders_report(ws),
        "taxonomy-check": lambda: q.taxonomy_check_report(ws, args.arg),
        "region-compat": lambda: q.region_compat_report(ws),
        "refdb": lambda: q.refdb_registry(ws),
        "clr": lambda: q.clr_report(ws, args.arg),
        "alpha": lambda: q.alpha_diversity(ws),
        "alpha-lmm": lambda: q.alpha_lmm_report(ws),
        "rarefaction-curve": lambda: q.rarefaction_curve_report(ws),
        "richness-extrap": lambda: q.richness_extrap_report(ws, args.arg),
        "beta": lambda: q.beta_diversity(ws, args.arg),
        "diff-abund": lambda: q.diff_abund_report(ws, args.arg),
        "aldex": lambda: q.aldex_report(ws, args.arg),
        "maaslin": lambda: q.maaslin_report(ws, args.arg),
        "diff-prevalence": lambda: q.diff_prevalence_report(ws, args.arg),
        "da-consensus": lambda: q.da_consensus_report(ws),
        "indval": lambda: q.indval_report(ws),
        "cooccurrence": lambda: q.cooccurrence_report(ws),
        "cooccurrence-compare": lambda: q.cooccurrence_compare_report(ws),
        "functional": lambda: q.functional_report(ws, args.arg),
        "mags": lambda: q.mags_report(ws),
        "asv-search": lambda: q.asv_search_report(ws),
        "ml-audit": lambda: q.ml_audit_report(ws),
        "meta-effect": lambda: q.meta_effect_report(ws),
        "power": lambda: q.power_report(ws),
        "phylo": lambda: q.phylo_report(ws),
        "seq-qc": lambda: q.seq_qc_report(ws, args.arg),
        "mixs-export": lambda: q.mixs_export_report(ws),
        "metadata-reconcile": lambda: q.metadata_reconcile_report(ws),
        "bio-export": lambda: q.bio_export_report(ws, args.arg),
        "bundle": lambda: q.bundle_report(ws),
        "doctor": lambda: q.doctor_report(ws),
        "db-rda": lambda: q.db_rda_report(ws),
        "varpart": lambda: q.varpart_report(ws, args.arg),
        "procrustes": lambda: q.procrustes_report(ws, args.arg),
        "mantel": lambda: q.mantel_report(ws),
        "longitudinal": lambda: q.longitudinal_report(ws),
        "decontam-py": lambda: q.decontam_py_report(ws, args.arg),
        "collapse-taxa": lambda: q.collapse_taxa_report(ws, args.arg),
        "profile-table": lambda: q.profile_table_report(ws, args.arg),
        "plasmids": lambda: q.plasmids_report(ws, args.arg),
        "core-microbiome": lambda: q.core_microbiome_report(ws, args.arg),
        "batch-audit": lambda: q.batch_audit_report(ws, args.arg),
        "community-types": lambda: q.community_types_report(ws, args.arg),
        "biomarker-eval": lambda: q.biomarker_eval_report(ws, args.arg),
        "pathway-enrich": lambda: q.pathway_enrich_report(ws, args.arg),
        "assembly": lambda: q.assembly_report(ws, args.arg),
        "sensitivity": lambda: q.sensitivity_report(ws, args.arg),
        "niche-audit": lambda: q.niche_audit_report(ws, args.arg),
        "env-gradient": lambda: q.env_gradient_report(ws, args.arg),
        "outlier-audit": lambda: q.outlier_audit_report(ws, args.arg),
        "source-track": lambda: q.source_track_report(ws, args.arg),
        "temporal-dynamics": lambda: q.temporal_dynamics_report(ws, args.arg),
        "figure": lambda: q.figure_report(ws, args.arg),
        "submission-prep": lambda: q.submission_prep_report(ws, args.arg),
        "submission-verify": lambda: q.submission_verify_report(ws, args.arg),
        "biom-convert": lambda: q.biom_convert_report(ws, args.arg),
        "qza-export": lambda: q.qza_export_report(ws, args.arg),
        "export-r-script": lambda: q.r_script_report(ws, args.arg),
        "folds": lambda: q.folds(ws),
    }[args.what]
    try:
        print(json.dumps(fn(), indent=2, ensure_ascii=False))
    except q.QueryError as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    return 0


def cmd_mcp(args) -> int:
    from .mcp_server import serve

    serve(_ws(args), http=args.http, host=args.host, port=args.port)
    return 0


def cmd_serve_all(args) -> int:
    serve_all.serve_all(Path(args.config) if args.config else None)
    return 0


def cmd_launchd(args) -> int:
    ws = _ws(args)
    program = serve_all.program_path(args.amplisentinel_bin)
    if args.service == "watch":
        plist = serve_all.render_watch_plist(ws, amplisentinel_bin=program)
    else:
        plist = serve_all.render_launchd_plist(ws, port=args.port, amplisentinel_bin=program)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(plist, encoding="utf-8")
        print(f"plist salvo: {out}")
    else:
        print(plist, end="")
    return 0


def cmd_report(args) -> int:
    ws = _ws(args)
    res = report.generate_report(ws, out_path=Path(args.out) if args.out else None)
    print(f"relatório: {res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    print(f"corridas={res['runs']}  decisões={res['decisions']}  qzv={res['qzv_count']}")
    return 0


def cmd_listen(args) -> int:
    return listen.serve(_ws(args), port=args.port, default_run=args.run)


def cmd_watch(args) -> int:
    from . import watch, watch_files

    ws = _ws(args)
    if args.run and not args.add:
        print("recusado: --run só vale junto com --add", file=sys.stderr)
        return 2
    if args.add or args.remove:
        cfg = watch_files.add_folder(ws, args.add, args.run) if args.add else watch_files.remove_folder(ws, args.remove)
        print(f"pastas vigiadas: {len(cfg.folders)}")
        for f in cfg.folders:
            print(f"  {f.path}" + (f"  corrida {f.run}" if f.run else ""))
        return 0
    if args.show or args.json:
        data = watch.watch_report(ws)
        print(json.dumps(data, indent=2, ensure_ascii=False) if args.json else watch.render_report(data))
        return 0
    if args.interval is not None:
        watch_files.check_interval(args.interval)
    if not watch_files.load_config(ws).folders:
        print("recusado: nenhuma pasta indicada. Para indicar: amplisentinel watch --add <PASTA>", file=sys.stderr)
        return 2

    def say(text: str) -> None:
        print(f"{datetime.now().strftime('%H:%M:%S')}  {text}", flush=True)

    try:
        if args.once:
            watch.look_once(ws, act=not args.list_only, say=say)
            print(watch.render_report(watch.watch_report(ws)))
            return 0
        print(f"vigiando {ws.name}  (Ctrl+C para parar)", flush=True)
        watch.keep_watching(ws, threading.Event(), act=not args.list_only, interval=args.interval, say=say)
    except watch.AlreadyWatching as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("vigia parado")
    return 0


def cmd_measure(args) -> int:
    ws = _ws(args)
    rules_path = Path(args.rules) if args.rules else None
    if args.bioinfo_dry_run:
        try:
            res = measure.evaluate_bioinfo_rules(ws, rules_path=rules_path)
        except (measure.MeasureRefused, ConfigError) as exc:
            print(f"recusado: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            print(
                f"{ws.name} (bioinfo dry-run): métricas={res['metrics_evaluated']}  "
                f"violações={res['violations_count']}"
            )
            for v in res["violations"]:
                print(f"  {v['metric']}: {v['value']} ({v['result']} {v['rule']})")
        return 0 if res["violations_count"] == 0 else 1

    if not args.run:
        print("recusado: informe <run> ou --bioinfo-dry-run", file=sys.stderr)
        return 2

    if args.dry_run:
        try:
            res = measure.dry_run_measure(ws, args.run, rules_path=rules_path)
        except (measure.MeasureRefused, ConfigError) as exc:
            print(f"recusado: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            print(
                f"{ws.name}/{res['run']} (dry-run, {res['source_mode']}): "
                f"atual={res['current_state']} -> simulado={res['simulated_state']}"
            )
            print(
                f"métricas: {res['metrics_count']}  violações: {res['violations_count']}  "
                f"alterações: {len(res['changes_vs_recorded'])}"
            )
            for v in res["violations"]:
                print(f"  {v['metric']}: {v['value']} ({v['result']} {v['rule']})")
        return 0 if res["simulated_state"] == "MEASURED" else 1

    try:
        res = measure.measure_run(ws, args.run)
    except measure.MeasureRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(f"{ws.name}/{res['run']} -> {res['state']}")
    print(f"métricas: {res['metrics_count']}  violações: {len(res['violations'])}")
    for v in res["violations"]:
        print(f"  {v['metric']}: {v['value']} ({v['result']} {v['rule']})")
    for ref in res["rules_without_metric"]:
        print(f"  regra {ref}: nenhuma métrica com esse nome nesta corrida")
    for note in res["not_read"]:
        print(f"  {note}")
    left_out = (res["samples_sent"] or {}).get("without_numbers") or []
    if left_out:
        print(f"amostras enviadas ao pipeline e sem números em DADA2_stats.tsv: {len(left_out)} de "
              f"{res['samples_sent']['sent']} ({', '.join(left_out)})")
    print(f"{res['metrics']['path']}  sha256={res['metrics']['sha256'][:16]}")
    return 0 if res["state"] == "MEASURED" else 1


def cmd_doctor(args) -> int:
    ws = None
    try:
        ws = _ws(args)
    except WorkspaceError:
        if args.record:
            print("recusado: --record exige um workspace válido", file=sys.stderr)
            return 2
    ports = [int(p.strip()) for p in args.ports.split(",") if p.strip()] if args.ports else None
    res = doctor.run_doctor(ws, ports=ports, record=args.record)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(f"doctor (AmpliSentinel {res['amplisentinel_version']}  Python {res['python']['version']})")
        print(
            f"pacotes python: {res['python_packages_installed']}/{res['python_packages_total']}  "
            f"ferramentas externas: {res['external_tools_found']}/{res['external_tools_total']}"
        )
        for t in res["external_tools"]:
            st = t["version_line"] or t["path"] if t["found"] else "ausente"
            print(f"  {t['tool']}: {st}")
        for p in res["ports"]:
            print(f"  porta {p['host']}:{p['port']}: {'em_uso' if p['in_use'] else 'livre'}")
        wc = res.get("workspace_check")
        if wc:
            print(
                f"workspace {wc['workspace']}: ledger_ok={wc['ledger_ok']} ({wc['ledger_entries']} entradas)  "
                f"runs_ok={wc['runs_yaml_valid']}  rules_ok={wc['rules_yaml_valid']}  "
                f"disco_livre_gb={wc['disk_free_gb']}"
            )
        if res.get("output"):
            print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    wc = res.get("workspace_check")
    if wc and (not wc["ledger_ok"] or not wc["runs_yaml_valid"] or not wc["rules_yaml_valid"]):
        return 1
    return 0


def cmd_decontam(args) -> int:
    ws = _ws(args)
    try:
        res = decontam.run_decontam(ws, args.run)
    except decontam.DecontamRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    if res["status"] == "skipped":
        print(f"{ws.name}/{res['run']}: {res['reason']}")
        return 0
    print(f"{ws.name}/{res['run']} -> {res['state']} (decontam: {res['status']})")
    if res["status"] == "COMPLETED":
        print(f"ASVs marcados: {len(res['flagged_asvs'])}")
        if res["controls_not_in_table"]:
            print(f"controles negativos que não estão na tabela: {', '.join(res['controls_not_in_table'])}")
        print(f"{res['manifest']['path']}  sha256={res['manifest']['sha256'][:16]}")
        return 0
    print(f"motivo: {res.get('reason')}")
    return 1


def cmd_publish(args) -> int:
    ws = _ws(args)
    try:
        res = publish.publish_run(ws, args.run)
    except publish.PublishRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(f"{ws.name}/{res['run']} -> {res['state']}")
    if res["state"] == "PUBLISHED":
        print(f"arquivos publicados: {res['files']}  destino: {res['remote_root']}")
        if res["results_not_sent"]:
            print(
                f"arquivos de results/ não enviados: {res['results_not_sent']} (continuam neste computador; "
                "`publish`, em `pipeline` de config/runs.yaml, define quais são enviados)"
            )
        print("DVC: registrado" if res["dvc"] else "DVC: não usado (esta pasta não está em um repositório DVC)")
        print(f"{res['manifest']['path']}  sha256={res['manifest']['sha256'][:16]}")
        return 0
    if res.get("error_log"):
        print(f"erro literal: {res['error_log']['path']}  sha256={res['error_log']['sha256'][:16]}")
    return 1


def cmd_clean(args) -> int:
    ws = _ws(args)
    try:
        res = publish.clean_run(ws, args.run)
    except publish.CleanRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(f"{ws.name}/{res['run']} -> {res['state']}")
    print(f"arquivos apagados: {res['deleted_count']}")
    print(f"{res['manifest']['path']}  sha256={res['manifest']['sha256'][:16]}")
    return 0


def cmd_merge(args) -> int:
    ws = _ws(args)
    try:
        res = merge.run_merge(ws)
    except merge.MergeRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(f"{ws.name}/merge -> {res['status']}")
    for r, reg in sorted((res.get("regions_by_run") or {}).items()):
        print(f"  {r}: {reg}")
    for r, name in sorted((res.get("runs_left_out") or {}).items()):
        print(f"  {r}: fora do merge ({name})")
    if res.get("strategy"):
        print(f"estratégia: {res['strategy']}")
    if res["status"] != "COMPLETED":
        print(f"motivo: {res.get('reason') or 'regiões diferentes; registre a decisão com `amplisentinel decide merge`'}")
    if res.get("error_log"):
        print(f"erro literal: {res['error_log']['path']}  sha256={res['error_log']['sha256'][:16]}")
    if res.get("manifest"):
        print(f"{res['manifest']['path']}  sha256={res['manifest']['sha256'][:16]}")
    return 0 if res["status"] == "COMPLETED" else 1


def cmd_between(args) -> int:
    ws = _ws(args)
    try:
        res = between.run_between(
            ws,
            metadata_path=Path(args.metadata),
            matrix_path=Path(args.matrix) if args.matrix else None,
            table_path=Path(args.table) if args.table else None,
            study_col=args.study_col,
            diagnosis_col=args.diagnosis_col,
            strata_col=args.strata_col,
            stratified=not args.no_stratified,
            sqrt_dist=args.sqrt_dist,
            permutations=args.permutations,
            seed=args.seed,
            metric=args.metric,
        )
    except between.BetweenRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    for label, stats in res["results"].items():
        print(
            f"{label}: R2={stats['R2']}  pseudo_F={stats['pseudo_F']}  "
            f"p={stats['p_value']}  permutations={stats['permutations']}  seed={res['seed']}"
        )
    strat = res.get("stratified")
    if strat:
        print(
            f"estratificado (SS={strat['ss_type']}  strata={strat['strata_col']}  "
            f"sqrt_dist={strat['sqrt_dist']}  dropped={strat['dropped_count']}):"
        )
        for t in strat["terms"]:
            print(
                f"  {t['term']}: df={t['df']}  R2={t['R2']}  "
                f"pseudo_F={t['pseudo_F']}  p={t['p_value']}"
            )
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_permdisp(args) -> int:
    ws = _ws(args)
    try:
        res = permdisp.run_permdisp(
            ws,
            metadata_path=Path(args.metadata),
            matrix_path=Path(args.matrix) if args.matrix else None,
            table_path=Path(args.table) if args.table else None,
            group_col=args.group_col,
            strata_col=args.strata_col,
            center=args.center,
            bias_adjust=args.bias_adjust,
            pairwise=args.pairwise,
            permutations=args.permutations,
            seed=args.seed,
            metric=args.metric,
        )
    except permdisp.PermdispRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"permdisp ({res['group_col']}  center={res['center']}  strata={_plain(res['strata_col'])}): "
        f"F={res['F_statistic']}  p={res['p_value']}  permutations={res['permutations']}  seed={res['seed']}"
    )
    for grp, st in res["groups"].items():
        print(
            f"  {grp}: n={st['n']}  mean={st['mean_distance']}  "
            f"median={st['median_distance']}  sd={st['sd_distance']}"
        )
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_primers(args) -> int:
    ws = _ws(args)
    try:
        res = primers.run_primers(
            ws,
            args.run,
            fastq_dir=Path(args.fastq_dir) if args.fastq_dir else None,
            forward_primer=args.forward,
            reverse_primer=args.reverse,
            max_reads=args.max_reads,
            max_error_rate=args.max_error_rate,
            start_window=args.start_window,
            scan_catalog=not args.no_catalog,
        )
    except primers.PrimersRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(f"{ws.name}/{res['run']}  arquivos={res['files_checked']}  leituras={res['total_reads_checked']}")
    reval = res["rule_evaluation"]
    print(f"primers.found_pct={reval['value']}  regra={reval['rule']}  resultado={reval['result']}")
    for entry in res["catalog_summary"][:5]:
        print(f"  catálogo {entry['name']} ({entry['region']}): {entry['hits']} ({entry['pct']}%)")
    for adp in res["adapter_summary"]:
        print(f"  adaptador {adp['name']}: {adp['hits']} ({adp['pct']}%)")
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_qc_profile(args) -> int:
    ws = _ws(args)
    try:
        res = qc_profile.run_qc_profile(
            ws,
            args.run,
            fastq_dir=Path(args.fastq_dir) if args.fastq_dir else None,
            max_reads=args.max_reads,
            amplicon_length=args.amplicon_length,
            trunc_f=args.trunc_f,
            trunc_r=args.trunc_r,
            trim_left_f=args.trim_left_f,
            trim_left_r=args.trim_left_r,
            max_ee_f=args.max_ee_f,
            max_ee_r=args.max_ee_r,
        )
    except qc_profile.QcProfileRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(f"{ws.name}/{res['run']}  arquivos={res['files_checked']}")
    for mate, st in res["orientations"].items():
        print(
            f"  {mate}: n={st['reads_checked']}  len_med={st['length_median']}  "
            f"Q30_drop={st['first_cycle_median_below_q30']}  Q25_drop={st['first_cycle_median_below_q25']}  "
            f"Q20_drop={st['first_cycle_median_below_q20']}  EE<=2={st['pct_reads_ee_le_2']}%"
        )
    for sc in res["overlap_scenarios"]:
        print(
            f"  {sc['scenario']}: trunc=({sc['trunc_f']},{sc['trunc_r']})  "
            f"overlap={sc['overlap_bp']}bp  R1_kept={sc['r1_surviving_pct']}%  R2_kept={sc['r2_surviving_pct']}%"
        )
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_validate_metadata(args) -> int:
    ws = _ws(args)
    req_cols = [c.strip() for c in args.required_cols.split(",") if c.strip()] if args.required_cols else None
    try:
        res = metadata_check.run_validate_metadata(
            ws,
            metadata_path=Path(args.metadata),
            mixs_package=args.mixs_package,
            required_cols=req_cols,
            fastq_dir=Path(args.fastq_dir) if args.fastq_dir else None,
            table_path=Path(args.table) if args.table else None,
        )
    except metadata_check.MetadataRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"metadados: linhas={res['rows']}  colunas={res['columns_count']}  "
        f"pacote={res['mixs_package']}  achados={res['issues_count']}"
    )
    for issue in res["issues"][:30]:
        where = f" [{issue['column']}]" if issue["column"] else ""
        print(f"  {issue['code']}{where}: {issue['detail']}")
    if len(res["issues"]) > 30:
        print(f"  ... e mais {len(res['issues']) - 30}, todos no arquivo JSON")
    accepted = "aceito" if res["qiime2"]["id_column_accepted"] else "não aceito"
    numeric = [c for c, kind in res["qiime2"]["columns_read_as"].items() if kind == "numeric"]
    print(
        f"  QIIME 2: nome da coluna de amostras '{res['id_column']}' {accepted}; "
        f"colunas lidas como número: {', '.join(numeric) or 'nenhuma'}"
    )
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    if args.strict and res["issues_count"] > 0:
        return 1
    return 0


def cmd_confounders(args) -> int:
    ws = _ws(args)
    batch_cols = [c.strip() for c in args.batch_cols.split(",") if c.strip()]
    num_cols = [c.strip() for c in args.numeric_cols.split(",") if c.strip()] if args.numeric_cols else None
    try:
        res = confounders.run_confounders(
            ws,
            metadata_path=Path(args.metadata),
            target_col=args.target_col,
            batch_cols=batch_cols,
            numeric_cols=num_cols,
        )
    except confounders.ConfoundersRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    for item in res["categorical"]:
        print(
            f"{item['batch_col']} x {item['target_col']}: n={item['sample_size']}  "
            f"cramers_v={item['cramers_v']}  theils_u={item['theils_u_target_given_batch']}  "
            f"p={item['chi2_p_value']}  single_class_batches={item['batches_with_single_target_class_count']}  "
            f"lopo_evaluable={item['lopo_evaluable_batches_count']}"
        )
    for item in res["numeric"]:
        if item.get("testable"):
            print(
                f"{item['column']} x {item['target_col']}: n={item['sample_size']}  "
                f"H={item['kruskal_H']}  p={item['kruskal_p_value']}  eps2={item['epsilon_squared']}"
            )
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def _print_by_position(features: int) -> None:
    if features:
        order = ", ".join(f"{i}º {rank}" for i, rank in enumerate(choices.TAXONOMY_RANKS, 1))
        print(f"  {features} linhas sem prefixo (como g__): o nível foi lido pela posição ({order})")


def cmd_taxonomy_check(args) -> int:
    ws = _ws(args)
    try:
        res = taxonomy.run_taxonomy_check(
            ws,
            taxonomy_path=Path(args.taxonomy),
            target_scheme=args.target_scheme,
            synonyms_path=Path(args.synonyms) if args.synonyms else None,
            run=args.run,
        )
    except taxonomy.TaxonomyRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"taxonomia ({res['input_format']}  scheme={res['target_scheme']}): "
        f"features={res['features_total']}  gaps={res['hierarchy_gaps_count']}  "
        f"ambíguos={res['ambiguous_parent_nodes_count']}  mapeamentos={res['harmonization_changes_total']}"
    )
    org = res["organelle_and_domain_counts"]
    print(
        f"  organelas/domínios: bacteria={org['bacteria']}  archaea={org['archaea']}  "
        f"eukaryota={org['eukaryota']}  mitochondria={org['mitochondria']}  chloroplast={org['chloroplast']}"
    )
    if res["ranks_without_column"]:
        print(f"  níveis sem coluna nesta tabela: {', '.join(res['ranks_without_column'])}")
    _print_by_position(res["features_ranked_by_position"])
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_region_compat(args) -> int:
    ws = _ws(args)
    runs_list = [r.strip() for r in args.runs.split(",") if r.strip()] if args.runs else None
    try:
        res = region_compat.run_region_compat(ws, run_names=runs_list)
    except region_compat.RegionCompatRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"corridas={res['runs_checked']}  marcadores: {_plain(res['distinct_markers'])}  "
        f"regiões: {_plain(res['distinct_regions'])}"
    )
    gi = res["global_16s_intersection"]
    if gi:
        print(f"interseção global 16S: {gi['start']}-{gi['end']} ({gi['overlap_bp']} bp)")
    for cls, cnt in sorted(res["pair_counts_by_class"].items()):
        print(f"  {cls}: {cnt}")
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_refdb(args) -> int:
    ws = _ws(args)
    try:
        if args.refdb_cmd == "register":
            res = refdb.register_refdb(
                ws,
                name=args.name,
                file_path=Path(args.path),
                db_type=args.db_type,
                version=args.version,
                marker=args.marker,
                expected_md5=args.expected_md5,
                tool_compat=args.tool_compat,
                notes=args.notes,
            )
            e = res["entry"]
            print(
                f"refdb registrado: {e['name']} ({e['db_type']} {e['version']})  "
                f"md5={e['md5']}  sha256={e['sha256'][:16]}"
            )
            return 0
        if args.refdb_cmd == "verify":
            res = refdb.verify_refdbs(ws, name=args.name)
            print(f"refdb verificado: {res['ok_count']}/{res['checked']} íntegros")
            if res["multi_version_types"]:
                print(f"múltiplas versões por tipo: {_plain(res['multi_version_types'])}")
            print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
            return 0 if res["all_ok"] else 1
        reg = refdb.load_registry(ws)
        dbs = reg.get("databases") or {}
        if not dbs:
            print(f"{ws.name}: nenhum banco de referência registrado")
            return 0
        for name, e in sorted(dbs.items()):
            print(f"{name}  {e['db_type']}  v={e['version']}  md5={e['md5'][:12]}  {e['path']}")
        return 0
    except refdb.RefDBRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2


def cmd_clr(args) -> int:
    ws = _ws(args)
    try:
        res = compositional.run_clr(
            ws,
            table_path=Path(args.table),
            min_prevalence=args.min_prevalence,
            pseudocount=args.pseudocount,
            zero_method=args.zero_method,
            min_total_reads=args.min_total_reads,
            samples_as_rows=args.samples_as_rows,
            allow_proportions=args.allow_proportions,
            prefix=args.prefix,
        )
    except compositional.CompositionalRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"clr ({res['zero_method']}  prev>={res['min_prevalence']}): "
        f"táxons {res['taxa_before']} -> {res['taxa_after']} ({res['taxa_retained_pct']}%)  "
        f"amostras={res['samples_count']}  massa_mediana={res['read_mass_retained_pct_median']}%"
    )
    print(f"matriz CLR: {res['clr_matrix']['path']}  sha256={res['clr_matrix']['sha256'][:16]}")
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_alpha(args) -> int:
    ws = _ws(args)
    try:
        res = diversity.run_alpha(
            ws,
            table_path=Path(args.table),
            depth=args.depth,
            iterations=args.iterations,
            seed=args.seed,
            samples_as_rows=args.samples_as_rows,
            extra=tuple(args.extra),
        )
    except diversity.DiversityRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"alpha (depth={res['depth']}  iter={res['iterations']}  seed={res['seed']}): "
        f"mantidas={res['samples_kept']}  descartadas={res['samples_dropped']}"
    )
    for m, st in res["metrics_summary"].items():
        empty = len(res["samples_without_value"].get(m, []))
        if st["median"] is not None:
            print(f"  {m}: median={st['median']}  mean={st['mean']}  cv_med={st['iteration_cv_pct_median']}%"
                  + (f"  amostras sem valor={empty}" if empty else ""))
        else:
            print(f"  {m}: sem valor nas {empty} amostras (precisa de contagens de leituras)")
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_alpha_lmm(args) -> int:
    ws = _ws(args)
    preds = [p.strip() for p in args.predictors.split(",") if p.strip()]
    mets = [m.strip() for m in args.metrics.split(",") if m.strip()] if args.metrics else None
    nums = [n.strip() for n in args.numeric_predictors.split(",") if n.strip()] if args.numeric_predictors else None
    try:
        res = alpha_lmm.run_alpha_lmm(
            ws,
            metadata_path=Path(args.metadata),
            predictors=preds,
            group_col=args.group_col,
            alpha_table_path=Path(args.alpha_table) if args.alpha_table else None,
            metrics=mets,
            numeric_predictors=nums,
            standardize=not args.no_standardize,
        )
    except alpha_lmm.AlphaLmmRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"alpha-lmm (group={res['group_col']}  ML): "
        f"amostras={res['samples_common']}  modelos={res['models_testable']}/{res['models_total']}"
    )
    for r in res["results"]:
        if r["testable"]:
            print(
                f"  {r['metric']} ~ {r['predictor']} ({r['predictor_type']}): "
                f"LRT={r['lrt_stat']}  df={r['df']}  p={r['p_value']}  q_bh={r['q_value_bh']}  ICC={r['icc']}"
            )
        else:
            print(f"  {r['metric']} ~ {r['predictor']}: não testável ({r['reason']})")
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_rarefaction_curve(args) -> int:
    ws = _ws(args)
    depths = None
    if args.depths:
        try:
            depths = [int(x.strip()) for x in args.depths.split(",") if x.strip()]
        except ValueError:
            print(f"recusado: --depths deve conter inteiros separados por vírgula: {args.depths}", file=sys.stderr)
            return 2
    try:
        res = rarefaction.run_rarefaction_curve(
            ws,
            table_path=Path(args.table),
            depths=depths,
            steps=args.steps,
            min_depth=args.min_depth,
            max_depth=args.max_depth,
            iterations=args.iterations,
            seed=args.seed,
            samples_as_rows=args.samples_as_rows,
        )
    except rarefaction.RarefactionRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"rarefaction-curve (depths={len(res['depths'])}  iter={res['iterations']}  seed={res['seed']}): "
        f"amostras={res['samples_total']}  lib=[{res['library_size_min']}..{res['library_size_max']}]"
    )
    for ds in res["depth_summary"]:
        print(
            f"  depth={ds['depth']}: mantidas={ds['samples_retained']}/{res['samples_total']}  "
            f"obs_med={ds['observed_median']}  goods_med={_plain(ds['goods_coverage_median'])}  "
            f"slope_1k={_plain(ds['slope_observed_per_1k_reads'])}"
        )
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_richness_extrap(args) -> int:
    ws = _ws(args)
    try:
        res = richness_extrap.run_richness_extrap(
            ws,
            table_path=Path(args.table),
            rare_cutoff=args.rare_cutoff,
            steps=args.steps,
            extrap_factor=args.extrap_factor,
            permutations=args.permutations,
            seed=args.seed,
            samples_as_rows=args.samples_as_rows,
            prefix=args.prefix,
        )
    except richness_extrap.RichnessExtrapRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    p = res["pooled"]
    print(
        f"richness-extrap (amostras={res['samples_count']}  S_obs={p['s_obs']}  "
        f"Chao1={p['chao1']}  iChao1={p['ichao1']}  ACE={p['ace']}  "
        f"goods_cov={p['goods_coverage']}  seed={res['seed']})"
    )
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_meta_effect(args) -> int:
    ws = _ws(args)
    try:
        res = meta_effect.run_meta_effect(
            ws,
            effects_table_path=Path(args.effects_table) if args.effects_table else None,
            table_path=Path(args.table) if args.table else None,
            metadata_path=Path(args.metadata) if args.metadata else None,
            study_col=args.study_col,
            group_col=args.group_col,
            reference=args.reference,
            target_level=args.target_level,
            min_studies=args.min_studies,
            samples_as_rows=args.samples_as_rows,
        )
    except meta_effect.MetaEffectRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"meta-effect ({res['mode']}  {res['estimator']}): "
        f"features={res['features_tested']}  q<0.05={res['features_q_below_0_05']}  "
        f"I2_med={res['I2_median_pct']}%"
    )
    if res["study_effects_left_out_count"]:
        first = res["study_effects_left_out"][0]
        print(
            f"pares feature e estudo fora da conta: {res['study_effects_left_out_count']}  "
            f"(ex.: {first['feature']} em {first['study']}: {first['reason']})"
        )
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_power(args) -> int:
    ws = _ws(args)
    try:
        sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]
    except ValueError:
        print(f"recusado: --sizes deve conter inteiros separados por vírgula: {args.sizes}", file=sys.stderr)
        return 2
    try:
        res = power.run_power(
            ws,
            mode=args.mode,
            metadata_path=Path(args.metadata),
            group_col=args.group_col,
            sizes=sizes,
            alpha_level=args.alpha,
            replicates=args.replicates,
            seed=args.seed,
            alpha_table_path=Path(args.alpha_table) if args.alpha_table else None,
            alpha_metric=args.alpha_metric,
            alpha_test=args.alpha_test,
            table_path=Path(args.table) if args.table else None,
            matrix_path=Path(args.matrix) if args.matrix else None,
            beta_metric=args.beta_metric,
            permutations=args.permutations,
            samples_as_rows=args.samples_as_rows,
        )
    except power.PowerRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"power ({res['mode']}  alpha={res['alpha_level']}  reps={res['replicates']}  seed={res['seed']}):"
    )
    for row in res["curve"]:
        print(
            f"  n_per_group={row['n_per_group']}: power={row['empirical_power']} "
            f"[{row['power_ci95_lo']}, {row['power_ci95_hi']}]  "
            f"{row['effect_metric']}_med={row['effect_median']}"
        )
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_beta(args) -> int:
    ws = _ws(args)
    try:
        res = diversity.run_beta(
            ws,
            table_path=Path(args.table),
            metric=args.metric,
            depth=args.depth,
            iterations=args.iterations,
            pseudocount=args.pseudocount,
            seed=args.seed,
            samples_as_rows=args.samples_as_rows,
            relative=args.relative,
        )
    except diversity.DiversityRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    pe = res["pcoa_proportion_explained"][:3]
    print(
        f"beta ({res['metric']}{'  proporções' if res['relative_abundance'] else ''}  depth={res['depth']}  iter={res['iterations']}  seed={res['seed']}): "
        f"mantidas={res['samples_kept']}  descartadas={res['samples_dropped']}  PCoA_top3={pe}"
    )
    print(f"matriz: {res['distance_matrix']['path']}  sha256={res['distance_matrix']['sha256'][:16]}")
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_phylo(args) -> int:
    ws = _ws(args)
    try:
        res = phylo.run_phylo(
            ws,
            table_path=Path(args.table),
            tree_path=Path(args.tree),
            depth=args.depth,
            iterations=args.iterations,
            seed=args.seed,
            prune_missing=args.prune_missing,
            midpoint_root=args.midpoint_root,
            samples_as_rows=args.samples_as_rows,
        )
    except phylo.PhyloRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"phylo (depth={res['depth']}  iter={res['iterations']}  seed={res['seed']}): "
        f"amostras={res['samples_kept']}/{res['samples_total']}  "
        f"features_comuns={res['common_features']}/{res['table_features_total']}  "
        f"faith_pd_med={res['faith_pd_summary']['median']}"
    )
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_seq_qc(args) -> int:
    ws = _ws(args)
    try:
        res = seq_qc.run_seq_qc(
            ws,
            fasta_path=Path(args.fasta),
            run=args.run,
            min_length=args.min_length,
            max_length=args.max_length,
            homopolymer_min=args.homopolymer_min,
        )
    except seq_qc.SeqQcRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    ls = res["length_summary"]
    gc = res["gc_pct_summary"]
    print(
        f"seq-qc: sequencias={res['sequences_total']}  len=[{ls['min']}..{ls['median']}..{ls['max']}]  "
        f"GC_med={gc['median']}%  com_N={res['ambiguous_bases']['sequences_with_n']}  "
        f"homopol>={res['homopolymers']['threshold']}={res['homopolymers']['sequences_at_or_above_threshold']}  "
        f"rc_dups={res['reverse_complement_duplicate_sequences']}"
    )
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_mixs_export(args) -> int:
    ws = _ws(args)
    try:
        res = mixs_export.run_mixs_export(
            ws,
            metadata_path=Path(args.metadata),
            package=args.package,
            organism=args.organism,
            platform=args.platform,
            instrument=args.instrument,
            layout=args.layout,
            library_strategy=args.library_strategy,
            library_source=args.library_source,
            library_selection=args.library_selection,
            fastq_dir=Path(args.fastq_dir) if args.fastq_dir else None,
            out_dir=Path(args.out_dir) if args.out_dir else None,
        )
    except mixs_export.MixsExportRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"mixs-export ({res['package']}  rascunho local, submitted=False): "
        f"amostras={res['samples_count']}  celulas_obrigatorias_ausentes={res['required_missing_cells_total']}"
    )
    for row in res["checklist"]:
        if row["invalid_format_count"] or (row["required_by_package"] and row["missing_count"]):
            print(f"  {row['field']}: ausentes={row['missing_count']}  fora do formato={row['invalid_format_count']}")
    for sid, names in list(res["samples_with_several_files"].items())[:10]:
        print(f"  {sid}: mais de um arquivo por par, nenhum gravado: {', '.join(names)}")
    if res["fastq_files_without_sample"]:
        print(f"  FASTQ sem amostra na planilha: {', '.join(res['fastq_files_without_sample'][:10])}")
    _print_library(res)
    print(f"biosample: {res['artifacts']['biosample_tsv']['path']}")
    print(f"sra:       {res['artifacts']['sra_metadata_tsv']['path']}")
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_metadata_reconcile(args) -> int:
    ws = _ws(args)
    try:
        res = metadata_reconcile.run_metadata_reconcile(
            ws,
            metadata_path=Path(args.metadata),
            ena_table_path=Path(args.ena_table) if args.ena_table else None,
            key_col=args.key_col,
            marker_col=args.marker_col,
            study_col=args.study_col,
        )
    except metadata_reconcile.MetadataReconcileRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"metadata-reconcile (key={res['key_col']}): "
        f"pareados={res['matched_accessions_count']}  so_meta={res['only_in_metadata_count']}  "
        f"so_ena={res['only_in_ena_count']}  divergencias={res['discrepancies_count']}"
    )
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_diff_abund(args) -> int:
    ws = _ws(args)
    covs = [c.strip() for c in args.covariates.split(",") if c.strip()] if args.covariates else None
    trend_order = (
        [x.strip() for x in args.trend_order.split(",") if x.strip()]
        if args.trend_order
        else None
    )
    try:
        res = diff_abund.run_diff_abund(
            ws,
            table_path=Path(args.table),
            metadata_path=Path(args.metadata),
            group_col=args.group_col,
            reference=args.reference,
            target_level=args.target_level,
            covariates=covs,
            categorical_covariates=[c.strip() for c in (args.categorical_covariates or "").split(",") if c.strip()],
            method=args.method,
            min_prevalence=args.min_prevalence,
            pseudocount=args.pseudocount,
            alpha=args.alpha,
            p_adjust=args.p_adjust,
            sensitivity=args.sensitivity,
            global_test=args.global_test,
            pairwise=args.pairwise,
            dunnett=args.dunnett,
            trend_order=trend_order,
            bootstraps=args.bootstraps,
            permutations=args.permutations,
            seed=args.seed,
            samples_as_rows=args.samples_as_rows,
            prefix=args.prefix,
        )
    except diff_abund.DiffAbundRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"diff-abund ({res['method']}  {res['target_level']} vs {res['reference']}  "
        f"alpha={res['alpha']}): testados={res['taxa_tested']}  "
        f"abaixo_alpha={res['features_below_alpha']} (up={res['features_up_below_alpha']}  "
        f"down={res['features_down_below_alpha']})  struc_zero={res['structural_zero_count']}"
    )
    if res.get("covariate_types"):
        print("covariáveis: " + "  ".join(f"{c}={kind}" for c, kind in res["covariate_types"].items()))
    print(f"tabela: {res['results_table']['path']}  sha256={res['results_table']['sha256'][:16]}")
    for mg_name, mg_ref in sorted((res.get("multigroup_tables") or {}).items()):
        print(f"multigrupo[{mg_name}]: {mg_ref['path']}  sha256={mg_ref['sha256'][:16]}")
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_aldex(args) -> int:
    ws = _ws(args)
    try:
        res = aldex.run_aldex(
            ws,
            table_path=Path(args.table),
            metadata_path=Path(args.metadata),
            group_col=args.group_col,
            reference=args.reference,
            target_level=args.target_level,
            denom=args.denom,
            mc_samples=args.mc_samples,
            dirichlet_prior=args.dirichlet_prior,
            min_prevalence=args.min_prevalence,
            min_total_reads=args.min_total_reads,
            alpha=args.alpha,
            primary_test=args.primary_test,
            kw=args.kw,
            seed=args.seed,
            samples_as_rows=args.samples_as_rows,
            allow_proportions=args.allow_proportions,
            prefix=args.prefix,
        )
    except aldex.AldexRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"aldex ({res['denom']}  mc={res['mc_samples']}  {res['target_level']} vs {res['reference']}  "
        f"alpha={res['alpha']}  seed={res['seed']}): testados={res['taxa_tested']}  "
        f"welch={res['features_below_alpha_welch']}  wilcoxon={res['features_below_alpha_wilcoxon']}  "
        f"ambos={res['features_below_alpha_both']}  |efeito|>=1={res['features_abs_effect_ge_1']}"
    )
    print(f"tabela: {res['results_table']['path']}  sha256={res['results_table']['sha256'][:16]}")
    if res.get("kw"):
        kw_ref = res["kw"]["results_table"]
        print(
            f"kw: kw_abaixo_alpha={res['kw']['features_below_alpha_kw']}  "
            f"glm_abaixo_alpha={res['kw']['features_below_alpha_glm']}  "
            f"{kw_ref['path']}  sha256={kw_ref['sha256'][:16]}"
        )
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_maaslin(args) -> int:
    ws = _ws(args)
    fixed_effects = [c.strip() for c in args.fixed_effects.split(",") if c.strip()]
    numeric_effects = (
        [c.strip() for c in args.numeric_effects.split(",") if c.strip()]
        if args.numeric_effects
        else None
    )
    try:
        res = maaslin.run_maaslin(
            ws,
            table_path=Path(args.table),
            metadata_path=Path(args.metadata),
            fixed_effects=fixed_effects,
            random_effect=args.random_effect,
            normalization=args.normalization,
            transform=args.transform,
            pseudocount=args.pseudocount,
            log_zero_floor=args.log_zero_floor,
            min_prevalence=args.min_prevalence,
            min_abundance=args.min_abundance,
            min_variance=args.min_variance,
            alpha=args.alpha,
            standardize=not args.no_standardize,
            references=args.references,
            numeric_effects=numeric_effects,
            samples_as_rows=args.samples_as_rows,
            prefix=args.prefix,
        )
    except maaslin.MaaslinRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"maaslin ({res['method']}  norm={res['normalization']}  trans={res['transform']}  "
        f"alpha={res['alpha']}): testados={res['taxa_tested']}  "
        f"associacoes={res['associations_tested']}  abaixo_alpha={res['associations_below_alpha']}  "
        f"lmm={res['models_lmm_reml']}  fallback_ols={res['models_ols_fallback']}"
    )
    print(f"tabela: {res['results_table']['path']}  sha256={res['results_table']['sha256'][:16]}")
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_diff_prevalence(args) -> int:
    ws = _ws(args)
    try:
        res = diff_prevalence.run_diff_prevalence(
            ws,
            table_path=Path(args.table),
            metadata_path=Path(args.metadata),
            fixed_effects=args.fixed_effects.split(","),
            depth_covariate=args.depth_covariate,
            detection=args.detection,
            min_prevalence=args.min_prevalence,
            alpha=args.alpha,
            references=args.references,
            numeric_effects=[c.strip() for c in (args.numeric_effects or "").split(",") if c.strip()],
            samples_as_rows=args.samples_as_rows,
            prefix=args.prefix,
        )
    except diff_prevalence.DiffPrevalenceRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"diff-prevalence (leituras no modelo={res['depth_covariate']}  presente se contagem > {res['detection']:g}  "
        f"alpha={res['alpha']}): amostras={res['samples_used']}  testados={res['taxa_tested']}  "
        f"em_todas={res['taxa_present_in_all']}  associacoes={res['associations_tested']}  "
        f"abaixo_alpha={res['associations_below_alpha']}  sem_convergencia={res['models_non_converged']}"
    )
    for term, below in res["associations_below_alpha_by_term"].items():
        print(f"  {term}: abaixo_alpha={below}")
    print(f"tabela: {res['results_table']['path']}  sha256={res['results_table']['sha256'][:16]}")
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_da_consensus(args) -> int:
    ws = _ws(args)
    method_tables: dict[str, Path] = {}
    for spec in args.method:
        if "=" not in spec:
            print(f"recusado: --method espera formato nome=arquivo.tsv (recebido: {spec})", file=sys.stderr)
            return 2
        mname, mpath = spec.split("=", 1)
        mname = mname.strip()
        if not mname:
            print("recusado: nome de método vazio em --method", file=sys.stderr)
            return 2
        method_tables[mname] = Path(mpath.strip())
    rows: dict[str, list[tuple[str, str]]] = {}
    for spec in args.rows or []:
        mname, colon, rest = spec.partition(":")
        col, eq, value = rest.partition("=")
        if not (colon and eq and mname.strip() and col.strip()):
            print(f"recusado: --rows espera formato método:coluna=valor (recebido: {spec})", file=sys.stderr)
            return 2
        rows.setdefault(mname.strip(), []).append((col.strip(), value.strip()))
    try:
        res = da_consensus.run_da_consensus(
            ws,
            method_tables=method_tables,
            alpha=args.alpha,
            require_same_direction=not args.ignore_direction,
            rows=rows,
        )
    except da_consensus.ConsensusRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"da-consensus (métodos: {_plain(res['methods'])}  alpha={res['alpha']}): "
        f"união={res['features_union']}  concordância_total={res['all_methods_agree_count']}"
    )
    for pw in res["pairwise_overlap"]:
        print(
            f"  {pw['method_a']} x {pw['method_b']}: inter={pw['intersection']}  "
            f"jaccard={'não definido' if pw['jaccard'] is None else pw['jaccard']}  mesmo_sinal={pw['same_direction_in_intersection']}"
        )
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_indval(args) -> int:
    ws = _ws(args)
    try:
        res = indval.run_indval(
            ws,
            table_path=Path(args.table),
            metadata_path=Path(args.metadata),
            group_col=args.group_col,
            strata_col=args.strata_col,
            min_prevalence=args.min_prevalence,
            permutations=args.permutations,
            seed=args.seed,
            alpha=args.alpha,
            samples_as_rows=args.samples_as_rows,
        )
    except indval.IndValRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"indval ({res['group_col']}  strata={_plain(res['strata_col'])}  seed={res['seed']}): "
        f"testados={res['taxa_tested']}  abaixo_alpha={res['features_below_alpha']}  "
        f"por grupo: {_plain(res['features_below_alpha_by_group'])}"
    )
    print(f"tabela: {res['results_table']['path']}  sha256={res['results_table']['sha256'][:16]}")
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_cooccurrence(args) -> int:
    ws = _ws(args)
    try:
        res = cooccurrence.run_cooccurrence(
            ws,
            table_path=Path(args.table),
            min_prevalence=args.min_prevalence,
            pseudocount=args.pseudocount,
            method=args.method,
            min_abs_corr=args.min_abs_corr,
            max_fdr=args.max_fdr,
            hub_quantile=args.hub_quantile,
            bootstrap_reps=args.bootstrap_reps,
            seed=args.seed,
            samples_as_rows=args.samples_as_rows,
        )
    except cooccurrence.CooccurrenceRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    top = res["topology"]
    print(
        f"cooccurrence ({res['method']}  |r|>={res['min_abs_corr']}  fdr<={res['max_fdr']}): "
        f"nós={top['nodes_count']}  arestas={top['edges_count']} "
        f"(+{top['positive_edges']}/-{top['negative_edges']})  "
        f"densidade={top['density']}  componentes={top['connected_components']}"
    )
    print(f"graphml: {res['graphml']['path']}  sha256={res['graphml']['sha256'][:16]}")
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_cooccurrence_compare(args) -> int:
    ws = _ws(args)
    try:
        res = cooccurrence.run_cooccurrence_compare(
            ws,
            table_path=Path(args.table),
            metadata_path=Path(args.metadata),
            group_col=args.group_col,
            group_a=args.group_a,
            group_b=args.group_b,
            min_prevalence=args.min_prevalence,
            pseudocount=args.pseudocount,
            method=args.method,
            min_abs_corr=args.min_abs_corr,
            max_fdr=args.max_fdr,
            hub_quantile=args.hub_quantile,
            permutations=args.permutations,
            seed=args.seed,
            samples_as_rows=args.samples_as_rows,
        )
    except cooccurrence.CooccurrenceRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    ov = res["overlap"]
    print(
        f"cooccurrence-compare ({res['group_a']} vs {res['group_b']}  taxa={res['shared_taxa_count']}  "
        f"perms={res['permutations']}  seed={res['seed']}): "
        f"edge_jaccard={ov['edge_jaccard']}  hub_jaccard={ov['hub_jaccard']}  "
        f"diff_edges_q<0.05={res['diff_edges_q_below_0_05']}"
    )
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_bio_export(args) -> int:
    ws = _ws(args)
    fmts = [f.strip() for f in args.formats.split(",") if f.strip()] if args.formats else None
    try:
        res = bio_export.run_bio_export(
            ws,
            table_path=Path(args.table),
            metadata_path=Path(args.metadata) if args.metadata else None,
            taxonomy_path=Path(args.taxonomy) if args.taxonomy else None,
            tree_path=Path(args.tree) if args.tree else None,
            qza_path=Path(args.qza) if args.qza else None,
            formats=fmts,
            outdir=Path(args.outdir) if args.outdir else None,
            samples_as_rows=args.samples_as_rows,
            prefix=args.prefix,
        )
    except bio_export.BioExportRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    al = res["alignment"]
    print(
        f"bio-export ({','.join(res['formats'])}): amostras={al['samples_exported']}  "
        f"features={al['features_exported']}  taxonomia={al['features_with_taxonomy']}  "
        f"qza_uuid={res['source_qza_uuid'] or 'none'}  arquivos={len(res['artifacts'])}"
    )
    print(f"outdir: {res['outdir']}")
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_bundle(args) -> int:
    ws = _ws(args)
    try:
        res = bundle.create_bundle(
            ws,
            out_path=Path(args.out) if args.out else None,
            include_report=not args.no_report,
            title=args.title,
            description=args.description,
        )
    except bundle.BundleRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"bundle ({res['format']}): arquivos={res['files_packaged_count']}  "
        f"raw_excluidos={res['excluded_raw_files_count']}  "
        f"citacoes={len(res['citations_keys'])}  ledger_ok={res['ledger_verified']}"
    )
    if res["files_with_home_folder_path_count"]:
        print(f"  {res['files_with_home_folder_path_count']} arquivos do pacote trazem escrito o caminho da sua pasta "
              f"de usuário ({Path.home()}); a lista está no JSON abaixo")
    print(f"zip: {res['bundle']['path']}  sha256={res['bundle']['sha256'][:16]}  bytes={res['bundle']['bytes']}")
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_db_rda(args) -> int:
    ws = _ws(args)
    cons = [c.strip() for c in args.constraints.split(",") if c.strip()]
    cond = [c.strip() for c in args.condition.split(",") if c.strip()] if args.condition else None
    try:
        res = ordination.run_db_rda(
            ws,
            dist_path=Path(args.dist),
            metadata_path=Path(args.metadata),
            constraints=cons,
            condition=cond,
            strata_col=args.strata,
            permutations=args.permutations,
            seed=args.seed,
            sqrt_dist=args.sqrt_dist,
        )
    except ordination.OrdinationRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"db-rda (n={res['samples_used']}  perms={res['permutations']}  seed={res['seed']}): "
        f"R2={res['R2']}  R2_adj={res['R2_adjusted']}  F={res['F_statistic']}  p={res['p_value']}"
    )
    if res["condition"]:
        print(
            f"  R2 sobre o que resta depois de {', '.join(res['condition'])}; "
            f"sobre o total (como no vegan): R2={res['R2_of_total']}  R2_adj={res['R2_of_total_adjusted']}"
        )
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_varpart(args) -> int:
    ws = _ws(args)
    try:
        blocks = varpart.parse_block_specs(args.block)
        res = varpart.run_varpart(
            ws,
            dist_path=Path(args.dist),
            metadata_path=Path(args.metadata),
            blocks=blocks,
            strata_col=args.strata_col,
            permutations=args.permutations,
            seed=args.seed,
            sqrt_dist=args.sqrt_dist,
            prefix=args.prefix,
        )
    except varpart.VarpartRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    fm = res["full_model"]
    uniq = "  ".join(
        f"{r['blocks']}:R2_adj={r['r2_adj']}(p={r['p_value']})"
        for r in res["fractions"]
        if r["kind"] == "unique"
    )
    print(
        f"varpart (blocos={res['n_blocks']}  n={res['samples_used']}  perms={res['permutations']}  "
        f"seed={res['seed']}): full_R2_adj={fm['r2_adj']}  full_p={fm['p_value']}  {uniq}"
    )
    print(f"tabela: {res['fractions_table']['path']}  sha256={res['fractions_table']['sha256'][:16]}")
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_procrustes(args) -> int:
    ws = _ws(args)
    try:
        res = procrustes.run_procrustes(
            ws,
            input_a_path=Path(args.input_a),
            input_b_path=Path(args.input_b),
            input_kind=args.input_kind,
            axes=args.axes,
            symmetric=not args.asymmetric,
            permutations=args.permutations,
            metadata_path=Path(args.metadata) if args.metadata else None,
            strata_col=args.strata_col,
            seed=args.seed,
            prefix=args.prefix,
        )
    except procrustes.ProcrustesRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    mode = "simétrico" if res["symmetric"] else "assimétrico"
    print(
        f"procrustes ({mode}  n={res['samples_used']}  eixos={res['axes_used']}  "
        f"perms={res['permutations']}  seed={res['seed']}): "
        f"M2={res['m2']}  r={res['correlation_r']}  escala={res['scale']}  p={res['p_value']}"
    )
    print(f"residuos: {res['residuals_table']['path']}  sha256={res['residuals_table']['sha256'][:16]}")
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_mantel(args) -> int:
    ws = _ws(args)
    try:
        res = ordination.run_mantel(
            ws,
            dist_a_path=Path(args.dist_a),
            dist_b_path=Path(args.dist_b),
            control_dist_path=Path(args.control_dist) if args.control_dist else None,
            method=args.method,
            permutations=args.permutations,
            seed=args.seed,
            procrustes_axes=args.procrustes_axes,
        )
    except ordination.OrdinationRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    pr = res["procrustes"]
    print(
        f"{res['test_type']} ({res['method']}  n={res['common_samples']}  perms={res['permutations']}  seed={res['seed']}): "
        f"r={res['mantel_r']}  p={res['p_value_two_sided']}  "
        f"procrustes_M2={pr['M2']}  procrustes_p={pr['p_value']}"
    )
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_longitudinal(args) -> int:
    ws = _ws(args)
    t_order = [t.strip() for t in args.time_order.split(",") if t.strip()]
    m_cols = [c.strip() for c in args.metrics_cols.split(",") if c.strip()] if args.metrics_cols else None
    try:
        res = longitudinal.run_longitudinal(
            ws,
            metadata_path=Path(args.metadata),
            subject_col=args.subject_col,
            time_col=args.time_col,
            time_order=t_order,
            metrics_path=Path(args.metrics_tsv) if args.metrics_tsv else None,
            metrics_cols=m_cols,
            table_path=Path(args.table) if args.table else None,
            dist_path=Path(args.dist) if args.dist else None,
            group_col=args.group_col,
            min_prevalence=args.min_prevalence,
            pseudocount=args.pseudocount,
            alpha=args.alpha,
            samples_as_rows=args.samples_as_rows,
        )
    except longitudinal.LongitudinalRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"longitudinal ({res['design']}  {res['target_kind']}  sujeitos={res['complete_subjects_count']}  "
        f"incompletos_removidos={res['incomplete_subjects_dropped_count']}): "
        f"alvos={res['targets_tested']}  abaixo_alpha={res['targets_below_alpha']}"
    )
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_decontam_py(args) -> int:
    ws = _ws(args)
    neg_vals = [v.strip() for v in args.neg_value.split(",") if v.strip()] if args.neg_value else None
    try:
        res = decontam_py.run_decontam_py(
            ws,
            table_path=Path(args.table),
            metadata_path=Path(args.metadata),
            method=args.method,
            sample_col=args.sample_col,
            neg_col=args.neg_col,
            neg_values=neg_vals,
            conc_col=args.conc_col,
            batch_col=args.batch_col,
            batch_combine=args.batch_combine,
            threshold=args.threshold,
            threshold_freq=args.threshold_freq,
            threshold_prev=args.threshold_prev,
            not_contaminant=args.not_contaminant,
            normalize=not args.no_normalize,
            prev_test=args.prev_test,
            drop_controls=args.drop_controls,
            samples_as_rows=args.samples_as_rows,
            prefix=args.prefix,
        )
    except decontam_py.DecontamPyRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"decontam-py (method={res['method']}  mode={res['mode']}  threshold={res['threshold']}): "
        f"features={res['features_total']}  contaminantes={res['features_flagged_contaminant']}  "
        f"retidos={res['features_retained']}  controles_ativos={res['blank_profile']['n_controls_nonzero']}"
    )
    print(f"{res['metrics_path']}  sha256={res['metrics_sha256'][:16]}")
    return 0


def cmd_collapse_taxa(args) -> int:
    ws = _ws(args)
    try:
        res = collapse_taxa.run_collapse_taxa(
            ws,
            table_path=Path(args.table),
            taxonomy_path=Path(args.taxonomy),
            rank=args.rank,
            unclassified_mode=args.unclassified_mode,
            label_mode=args.label_mode,
            target_scheme=args.harmonize,
            synonyms_path=Path(args.synonyms) if args.synonyms else None,
            samples_as_rows=args.samples_as_rows,
            prefix=args.prefix,
        )
    except collapse_taxa.CollapseTaxaRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"collapse-taxa (rank={res['rank']}  unclassified_mode={res['unclassified_mode']}): "
        f"features_in={res['features_before']}  taxa_out={res['taxa_after']}  "
        f"unclassified_reads_pct={res['unclassified_reads_pct']}%"
    )
    _print_by_position(res["features_ranked_by_position"])
    print(f"{res['metrics_path']}  sha256={res['metrics_sha256'][:16]}")
    return 0


def cmd_plasmids(args) -> int:
    ws = _ws(args)
    try:
        res = plasmids.run_plasmids(
            ws, [Path(t) for t in args.tables], run=args.run, assembler=args.assembler, suffix=args.suffix,
            min_coverage=args.min_coverage, min_mapq=args.min_mapq, gff=Path(args.gff) if args.gff else None,
            prefix=args.prefix,
        )
    except plasmids.PlasmidsRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(f"plasmids ({res['format']}): amostras={res['samples_count']}")
    width = max(len(r["sample"]) for r in res["per_sample"])
    for r in res["per_sample"]:
        line = f"  {r['sample'].ljust(width)}  "
        if res["format"] == plasmids.PAF:
            line += (f"contigs mantidos={r['contigs_kept']} de {r['contigs_aligned']} alinhados  "
                     f"plasmídeos do banco={r['database_plasmids']}")
        else:
            line += (f"contigs de plasmídeo={r['plasmid_contigs']}  bases={r['total_length']}  com gene de resistência={r['with_amr_genes']}  "
                     f"com gene de conjugação={r['with_conjugation_genes']}")
            if r["plasmid_contigs"]:
                line += f"  score={r['score_min']} a {r['score_max']}"
        print(line)
    if res["samples_without_table"]:
        print(f"na samplesheet e sem tabela do geNomad: {', '.join(res['samples_without_table'])}")
    if "features" in res:
        print("anotações dos plasmídeos do banco: " + (", ".join(f"{k}={n}" for k, n in res["features"].items()) or "nenhuma"))
        if res["database_plasmids_without_features"]:
            print(f"plasmídeos do banco sem anotação no GFF: {len(res['database_plasmids_without_features'])}")
    for artifact in res["artifacts"].values():
        print(artifact["path"])
    print(f"{res['metrics']['path']}  sha256={res['metrics']['sha256'][:16]}")
    return 0


def cmd_profile_table(args) -> int:
    ws = _ws(args)
    try:
        res = profile_table.run_profile_table(
            ws, [Path(r) for r in args.reports], rank=args.rank, suffix=args.suffix, runs=args.run, db=args.db,
            prefix=args.prefix,
        )
    except profile_table.ProfileTableRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(f"profile-table (rank={res['rank']}  formato={res['format']}): "
          f"amostras={res['samples_count']}  táxons={res['taxa_count']}")
    width = max(len(r["sample"]) for r in res["per_sample"])
    for r in res["per_sample"]:
        at_rank = f"{r['reads_at_rank_pct']}%" if r["reads_at_rank"] is None else r["reads_at_rank"]
        line = f"  {r['sample'].ljust(width)}  no nível={at_rank}  táxons={r['taxa_present']}"
        if r["reads_without_rank"] is not None:
            line += f"  sem nome nesse nível={r['reads_without_rank']}"
        if r["unclassified_reads"] is not None:
            line += f"  não classificadas={r['unclassified_reads']}"
        elif r["unclassified_pct"] is not None:
            line += f"  não classificadas={r['unclassified_pct']}%"
        if r["reads_without_line"]:
            line += f"  sem linha no relatório={r['reads_without_line']}"
        print(line)
    if res["samples_without_report"]:
        print(f"na samplesheet e sem relatório de {res['pipeline_db']}: {', '.join(res['samples_without_report'])}")
    for artifact in res["artifacts"].values():
        print(artifact["path"])
    print(f"{res['metrics']['path']}  sha256={res['metrics']['sha256'][:16]}")
    return 0


def cmd_core_microbiome(args) -> int:
    ws = _ws(args)
    try:
        res = core_microbiome.run_core_microbiome(
            ws,
            table_path=Path(args.table),
            prevalences=args.prevalences,
            detections=args.detections,
            core_prevalence=args.core_prevalence,
            core_detection=args.core_detection,
            metadata_path=Path(args.metadata) if args.metadata else None,
            group_col=args.group_col,
            sample_col=args.sample_col,
            bootstraps=args.bootstraps,
            seed=args.seed,
            samples_as_rows=args.samples_as_rows,
            prefix=args.prefix,
        )
    except core_microbiome.CoreMicrobiomeRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    pc = res["primary_core"]
    sn = res["sloan_neutral"]
    print(
        f"core-microbiome (prev>={pc['prevalence_threshold']}  det{pc['detection_operator']}{pc['detection_threshold']}): "
        f"core={pc['core_taxa_count']}/{res['features_total']} ({pc['core_read_mass_pct']}% leituras)  "
        f"sloan_m={_plain(sn.get('migration_rate_m'))}  sloan_R2={_plain(sn.get('r2_neutral'))}"
    )
    print(f"{res['metrics_path']}  sha256={res['metrics_sha256'][:16]}")
    return 0


def cmd_batch_audit(args) -> int:
    ws = _ws(args)
    try:
        res = batch_audit.run_batch_audit(
            ws,
            table_path=Path(args.table),
            metadata_path=Path(args.metadata),
            batch_col=args.batch_col,
            target_col=args.target_col,
            sample_col=args.sample_col,
            min_prevalence=args.min_prevalence,
            pseudocount=args.pseudocount,
            zero_method=args.zero_method,
            adjust=args.adjust,
            k_neighbors=args.k_neighbors,
            permutations=args.permutations,
            seed=args.seed,
            samples_as_rows=args.samples_as_rows,
            prefix=args.prefix,
        )
    except batch_audit.BatchAuditRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    bef = res["before"]
    pb = bef["permanova_batch"]
    kb = bef["kbet_local_mixing"]
    print(
        f"batch-audit (batch={res['batch_col']}  adjust={res['adjust_mode']}  seed={res['seed']}): "
        f"R2_batch={pb.get('R2')}  p={pb.get('p_value')}  sil_batch={bef.get('silhouette_batch')}  "
        f"kBET_rej={kb.get('rejection_rate')}"
    )
    if res.get("before_vs_after"):
        bva = res["before_vs_after"]
        print(
            f"  after ({bva['adjust_mode']}): R2_batch={bva['r2_batch_after']} "
            f"(delta={bva['r2_batch_delta']})  kBET_rej={bva['kbet_rejection_after']}"
        )
    print(f"{res['metrics_path']}  sha256={res['metrics_sha256'][:16]}")
    return 0


def cmd_community_types(args) -> int:
    ws = _ws(args)
    try:
        res = community_types.run_community_types(
            ws,
            table_path=Path(args.table) if args.table else None,
            dist_path=Path(args.dist) if args.dist else None,
            metric=args.metric,
            method=args.method,
            k_range=args.k_range,
            pseudocount=args.pseudocount,
            bootstraps=args.bootstraps,
            ps_splits=args.ps_splits,
            seed=args.seed,
            metadata_path=Path(args.metadata) if args.metadata else None,
            group_col=args.group_col,
            sample_col=args.sample_col,
            samples_as_rows=args.samples_as_rows,
            prefix=args.prefix,
        )
    except community_types.CommunityTypesRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"community-types (method={res['method']}  metric={res['source']['metric']}  "
        f"k={res['k_values']}  seed={res['seed']}):"
    )
    for row in res["k_evaluations"]:
        print(
            f"  {row['method']} k={row['k']}: sil={row['silhouette_mean']}  CH={row['calinski_harabasz']}  "
            f"DB={row['davies_bouldin']}  PS={row['prediction_strength_mean']}  "
            f"boot_ARI={row['bootstrap_ari_mean']}"
        )
    print(f"{res['metrics_path']}  sha256={res['metrics_sha256'][:16]}")
    return 0


def cmd_biomarker_eval(args) -> int:
    ws = _ws(args)
    try:
        res = biomarker_eval.run_biomarker_eval(
            ws,
            predictions_path=Path(args.predictions),
            y_true_col=args.y_true_col,
            y_prob_col=args.y_prob_col,
            positive_label=args.positive_label,
            study_col=args.study_col,
            cutoffs=args.cutoffs,
            n_bins=args.n_bins,
            bootstraps=args.bootstraps,
            seed=args.seed,
            prefix=args.prefix,
        )
    except biomarker_eval.BiomarkerEvalRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    disc = res["discrimination"]
    cal = res["calibration"]
    print(
        f"biomarker-eval (n={res['n_samples']}  pos={res['n_positive']}  neg={res['n_negative']}  seed={res['seed']}): "
        f"ROC_AUC={disc['roc_auc']} (DeLong 95% CI {disc['delong_ci95']})  PR_AUC={disc['pr_auc']}  "
        f"Brier={cal['brier_score']}  ECE={cal['ece']}"
    )
    print(f"{res['metrics_path']}  sha256={res['metrics_sha256'][:16]}")
    return 0


def cmd_pathway_enrich(args) -> int:
    ws = _ws(args)
    lib = None if (args.library or "").lower() == "none" else args.library
    try:
        res = pathway_enrich.run_pathway_enrich(
            ws,
            stats_path=Path(args.stats),
            mode=args.mode,
            feature_col=args.feature_col,
            score_col=args.score_col,
            q_col=args.q_col,
            q_threshold=args.q_threshold,
            min_abs_score=args.min_abs_score,
            library=lib,
            gmt_path=Path(args.gmt) if args.gmt else None,
            gene_sets_tsv=Path(args.gene_sets) if args.gene_sets else None,
            min_set_size=args.min_set_size,
            prefix=args.prefix,
        )
    except pathway_enrich.PathwayEnrichRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"pathway-enrich (mode={res['mode']}  universo={res['universe_features_count']}  "
        f"vias_testadas={res['pathways_tested']}): "
        f"ora_q<={res['q_threshold']}={res['ora_pathways_q_le_threshold']}  "
        f"rank_q<={res['q_threshold']}={res['rank_pathways_q_le_threshold']}"
    )
    if res["features_without_q_value"]:
        print(f"features sem q-valor, fora da comparação ORA: {res['features_without_q_value']}")
    print(f"{res['metrics_path']}  sha256={res['metrics_sha256'][:16]}")
    return 0


def cmd_assembly(args) -> int:
    ws = _ws(args)
    try:
        res = assembly.run_assembly(
            ws,
            table_path=Path(args.table),
            tree_path=Path(args.tree) if args.tree else None,
            metadata_path=Path(args.metadata) if args.metadata else None,
            group_col=args.group_col,
            sample_col=args.sample_col,
            null_reps=args.null_reps,
            beta_nti_cutoff=args.beta_nti_cutoff,
            rc_cutoff=args.rc_cutoff,
            prune_missing=args.prune_missing,
            midpoint_root=args.midpoint_root,
            seed=args.seed,
            samples_as_rows=args.samples_as_rows,
            prefix=args.prefix,
        )
    except assembly.AssemblyRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    rc_med = res["rc_bray_summary"]["median"]
    bnti_med = res["beta_nti_summary"]["median"] if res.get("beta_nti_summary") else None
    print(
        f"assembly (pares={res['pairs_count']}  null_reps={res['null_reps']}  "
        f"phylo={res['has_phylogeny']}  seed={res['seed']}): "
        f"RC_bray_median={rc_med}  betaNTI_median={bnti_med}"
    )
    print(f"{res['metrics_path']}  sha256={res['metrics_sha256'][:16]}")
    return 0


def cmd_workspace_compare(args) -> int:
    paths = [Path(p) for p in args.workspaces]
    try:
        res = workspace_compare.run_workspace_compare(
            paths,
            out_dir=Path(args.out) if args.out else None,
            verify_ledgers=not args.no_verify,
            title=args.title,
        )
    except workspace_compare.WorkspaceCompareRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    print(
        f"workspace-compare (workspaces={res['workspaces_count']}  "
        f"ledgers_ok={res['all_ledgers_verified_ok']}  "
        f"tipos_compartilhados={len(res['shared_artifact_kinds'])})"
    )
    for w in res["workspaces"]:
        print(
            f"  {w['name']}: runs={w['runs']['tracked_count']}  "
            f"artefatos={w['bioinfo_catalog']['total_artifacts']}  "
            f"ledger={w['ledger']['entries']} ({w['ledger']['head_hash'][:12]})"
        )
    if res["artifacts"].get("html"):
        print(
            f"html: {res['artifacts']['html']['path']}  "
            f"sha256={res['artifacts']['html']['sha256'][:16]}"
        )
    if res["artifacts"].get("json"):
        print(
            f"json: {res['artifacts']['json']['path']}  "
            f"sha256={res['artifacts']['json']['sha256'][:16]}"
        )
    return 0


def cmd_sensitivity(args) -> int:
    ws = _ws(args)
    try:
        prevs = [float(x.strip()) for x in args.prevalences.split(",") if x.strip()]
        pcs = [float(x.strip()) for x in args.pseudocounts.split(",") if x.strip()]
        depths = [int(x.strip()) for x in args.depths.split(",") if x.strip()] if args.depths else None
    except ValueError as exc:
        print(f"recusado: lista numérica inválida: {exc}", file=sys.stderr)
        return 2
    try:
        res = sensitivity.run_sensitivity(
            ws,
            table_path=Path(args.table),
            metadata_path=Path(args.metadata),
            group_col=args.group_col,
            prevalences=prevs,
            pseudocounts=pcs,
            depths=depths,
            strata_col=args.strata_col,
            da_method=args.da_method,
            da_top_k=args.da_top_k,
            da_alpha=args.da_alpha,
            permutations=args.permutations,
            rarefaction_iterations=args.rarefaction_iterations,
            seed=args.seed,
            samples_as_rows=args.samples_as_rows,
            prefix=args.prefix,
        )
    except sensitivity.SensitivityRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    cs = res["compositional_stability"]
    print(
        f"sensitivity (celulas_ok={cs['cells_ok']}/{cs['cells_total']}  "
        f"R2_range={cs['permanova_r2']['range']}  "
        f"DA_topK_jaccard_med={cs['da_top_k_jaccard']['median']}  seed={res['seed']})"
    )
    print(f"{res['artifacts']['json']['path']}  sha256={res['artifacts']['json']['sha256'][:16]}")
    return 0


def cmd_niche_audit(args) -> int:
    ws = _ws(args)
    try:
        res = niche_audit.run_niche_audit(
            ws,
            table_path=Path(args.table),
            metadata_path=Path(args.metadata) if args.metadata else None,
            group_col=args.group_col,
            functional_table_path=Path(args.functional_table) if args.functional_table else None,
            max_overlap_taxa=args.max_overlap_taxa,
            top_pairs=args.top_pairs,
            multisite_n=args.multisite_n,
            multisite_draws=args.multisite_draws,
            permutations=args.permutations,
            seed=args.seed,
            samples_as_rows=args.samples_as_rows,
            prefix=args.prefix,
        )
    except niche_audit.NicheAuditRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    sor = res["baselga"]["sorensen"]
    print(
        f"niche-audit (amostras={res['samples_active_nonzero']}  taxons={res['taxa_nonzero']}  "
        f"beta_SOR_med={sor['total']['median']}  beta_SIM_med={sor['turnover_or_balanced']['median']}  "
        f"beta_SNE_med={sor['nestedness_or_gradient']['median']}  "
        f"levins_BA_med={res['levins_breadth']['BA_summary']['median']}  seed={res['seed']})"
    )
    func = res["functional_redundancy"]
    if func:
        for key, words in (
            ("samples_not_in_functional_table", "amostras sem coluna na tabela funcional"),
            ("samples_with_zero_functional_total", "amostras com soma funcional zero"),
        ):
            if func[key]:
                print(f"{words}, fora da comparação funcional: {len(func[key])} ({', '.join(func[key][:10])})")
    print(f"{res['artifacts']['json']['path']}  sha256={res['artifacts']['json']['sha256'][:16]}")
    return 0


def cmd_env_gradient(args) -> int:
    ws = _ws(args)
    env_cols = [c.strip() for c in args.env_cols.split(",") if c.strip()]
    sp_cols = [c.strip() for c in args.spatial_cols.split(",") if c.strip()] if args.spatial_cols else None
    try:
        res = env_gradient.run_env_gradient(
            ws,
            dist_path=Path(args.dist),
            metadata_path=Path(args.metadata),
            env_cols=env_cols,
            spatial_cols=sp_cols,
            spatial_metric=args.spatial_metric,
            method=args.method,
            n_classes=args.n_classes,
            binning=args.binning,
            max_subset_size=args.max_subset_size,
            permutations=args.permutations,
            seed=args.seed,
            prefix=args.prefix,
        )
    except env_gradient.EnvGradientRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    top = res["bioenv"].get("top_subset") or {}
    print(
        f"env-gradient (amostras={res['samples_analyzed']}  method={res['method']}  "
        f"bioenv_top_r={top.get('correlation')}  vars={','.join(top.get('variables') or [])}  "
        f"correlogram_classes={res['correlogram']['classes_count']}  seed={res['seed']})"
    )
    print(f"{res['artifacts']['json']['path']}  sha256={res['artifacts']['json']['sha256'][:16]}")
    return 0


def cmd_outlier_audit(args) -> int:
    ws = _ws(args)
    try:
        res = outlier_audit.run_outlier_audit(
            ws,
            table_path=Path(args.table),
            taxonomy_path=Path(args.taxonomy) if args.taxonomy else None,
            metadata_path=Path(args.metadata) if args.metadata else None,
            group_col=args.group_col,
            min_prevalence=args.min_prevalence,
            pseudocount=args.pseudocount,
            pcs=args.pcs,
            iqr_k=args.iqr_k,
            mad_z=args.mad_z,
            mahalanobis_alpha=args.mahalanobis_alpha,
            samples_as_rows=args.samples_as_rows,
            prefix=args.prefix,
        )
    except outlier_audit.OutlierAuditRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    sm = res["summary"]
    print(
        f"outlier-audit (amostras={sm['samples_total']}  pcs={res['parameters']['pcs_used']}  "
        f"acima_qualquer_corte={sm['samples_exceeding_any_cutoff']}  "
        f"mahalanobis={sm['samples_exceeding_mahalanobis']}  "
        f"leverage_2x={sm['samples_exceeding_2x_leverage']})"
    )
    print(f"{res['artifacts']['json']['path']}  sha256={res['artifacts']['json']['sha256'][:16]}")
    return 0


def cmd_source_track(args) -> int:
    ws = _ws(args)
    try:
        res = source_track.run_source_track(
            ws,
            table_path=Path(args.table),
            metadata_path=Path(args.metadata),
            role_col=args.role_col,
            env_col=args.env_col,
            source_value=args.source_value,
            sink_value=args.sink_value,
            source_smoothing=args.source_smoothing,
            max_iter=args.max_iter,
            tol=args.tol,
            bootstraps=args.bootstraps,
            seed=args.seed,
            samples_as_rows=args.samples_as_rows,
            prefix=args.prefix,
        )
    except source_track.SourceTrackRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    means_str = "  ".join(f"{k}={v:.4f}" for k, v in res["mean_proportions"].items())
    print(
        f"source-track (fontes={len(res['sources'])}  sinks={res['sinks_analyzed']}  "
        f"convergido={res['all_converged']}  seed={res['seed']}): {means_str}"
    )
    print(f"{res['artifacts']['json']['path']}  sha256={res['artifacts']['json']['sha256'][:16]}")
    return 0


def cmd_temporal_dynamics(args) -> int:
    ws = _ws(args)
    try:
        res = temporal_dynamics.run_temporal_dynamics(
            ws,
            table_path=Path(args.table),
            metadata_path=Path(args.metadata),
            time_col=args.time_col,
            subject_col=args.subject_col,
            group_col=args.group_col,
            perturbation_time=args.perturbation_time,
            metric=args.metric,
            pseudocount=args.pseudocount,
            permutations=args.permutations,
            seed=args.seed,
            samples_as_rows=args.samples_as_rows,
            prefix=args.prefix,
        )
    except temporal_dynamics.TemporalDynamicsRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    dec = res["distance_decay"]
    tay = res["taylor_power_law"]
    print(
        f"temporal-dynamics (amostras={res['samples_analyzed']}  sujeitos={res['subjects_count']}  "
        f"metric={res['metric']}  lag1_med={res['lag1_turnover_summary']['median']}  "
        f"decay_slope={dec['slope_per_time_unit']}  taylor_b={tay['slope_b']}  seed={res['seed']})"
    )
    print(f"{res['artifacts']['json']['path']}  sha256={res['artifacts']['json']['sha256'][:16]}")
    return 0


def cmd_functional(args) -> int:
    ws = _ws(args)
    try:
        res = functional.run_functional(
            ws,
            table_path=[Path(t) for t in args.table],
            mode=args.mode,
            suffix=args.suffix,
            annotation_path=Path(args.annotation) if args.annotation else None,
            annotation_by=args.by,
            above_threshold=args.above_threshold,
            each_name=args.each_name,
            separator=args.separator,
            nsti_path=Path(args.nsti) if args.nsti else None,
            metadata_path=Path(args.metadata) if args.metadata else None,
            group_col=args.group_col,
            max_nsti=args.max_nsti,
            panel=args.panel,
            gene_list_path=Path(args.gene_list) if args.gene_list else None,
            prefix=args.prefix,
        )
    except functional.FunctionalRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    if args.mode == "amr":
        print(f"functional (amr): hits={res['total_hits']}  genes_únicos={res['unique_genes']}")
    else:
        print(
            f"functional ({res['mode']}): features={res['features_total']}  "
            f"amostras={res['samples_count']}  painel_detectados={res['panel_features_detected']}/{res['panel_features_queried']}"
        )
        for name, share in (res.get("left_out") or {}).items():
            print(f"  {name}, fora da tabela: mediana={share['pct_median']}%  de {share['pct_min']}% a {share['pct_max']}%")
        if res.get("reads_below_threshold"):
            share = res["reads_below_threshold"]
            print(f"  leituras de genes com score abaixo do limite do KO, ou KO sem limite "
                  f"({'fora' if args.above_threshold else 'dentro'} da tabela): mediana={share['pct_median']}%  "
                  f"de {share['pct_min']}% a {share['pct_max']}%")
        if res.get("reads_with_more_than_one_name"):
            share = res["reads_with_more_than_one_name"]
            print(f"  leituras de genes com mais de um nome, contadas em cada nome: mediana={share['pct_median']}%  "
                  f"de {share['pct_min']}% a {share['pct_max']}%")
        if res.get("function_table"):
            print(res["function_table"]["path"])
        if res.get("weighted_nsti"):
            nsti = res["weighted_nsti"]
            print(f"  weighted_nsti: median={nsti['median']}  max={nsti['max']}")
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_mags(args) -> int:
    ws = _ws(args)
    try:
        res = mags.run_mags(
            ws,
            checkm2_path=Path(args.checkm2),
            gtdbtk_path=Path(args.gtdbtk) if args.gtdbtk else None,
            quast_path=Path(args.quast) if args.quast else None,
            rna_path=Path(args.rna_table) if args.rna_table else None,
        )
    except mags.MagsRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    t = res["counts_by_tier"]
    print(
        f"mags ({res['quality_program'] or 'programa não identificado'}): total={res['mags_total']}  high={t['high']}  high_comp_only={t['high_completeness_only']}  "
        f"medium={t['medium']}  low={t['low']}  contaminated={t['contaminated']}"
    )
    for table, missing in res["genomes_not_in_table"].items():
        if missing:
            print(f"genomas da tabela de qualidade ausentes em {table}: {len(missing)} ({', '.join(missing[:5])})")
    if res["genomes_without_gtdb_name"]:
        print(f"genomas sem classificação na tabela do GTDB-Tk: {res['genomes_without_gtdb_name']}")
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_asv_search(args) -> int:
    ws = _ws(args)
    fasta_map: dict[str, Path] | None = None
    if args.fasta:
        fasta_map = {}
        for spec in args.fasta:
            if "=" not in spec:
                print(f"recusado: --fasta espera formato RUN=arquivo.fasta (recebido: {spec})", file=sys.stderr)
                return 2
            rname, fpath = spec.split("=", 1)
            fasta_map[rname.strip()] = Path(fpath.strip())
    try:
        res = asv_search.run_asv_search(
            ws,
            fasta_map=fasta_map,
            query_seq=args.query,
            query_fasta=Path(args.query_fasta) if args.query_fasta else None,
            kmer_size=args.kmer_size,
            min_jaccard=args.min_jaccard,
            top_k=args.top_k,
        )
    except asv_search.AsvSearchRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"asv-search: corridas={res['runs_indexed']}  únicas={res['unique_sequences_total']}  "
        f"compartilhadas={res['shared_across_runs_count']}"
    )
    for qr in res["queries"]:
        print(f"  query {qr['query_id']} ({qr['query_length']} bp): {qr['hits_count']} hits")
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_ml_audit(args) -> int:
    ws = _ws(args)
    try:
        res = ml_audit.run_ml_audit(
            ws,
            folds_path=Path(args.folds) if args.folds else None,
            metadata_path=Path(args.metadata) if args.metadata else None,
            shap_path=Path(args.shap) if args.shap else None,
            study_col=args.study_col,
            top_k=args.top_k,
        )
    except ml_audit.MlAuditRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"ml-audit: folds={res['n_folds']}  zero_leakage={res['zero_leakage']}  "
        f"sample_leak={res['sample_leakage_folds']}  study_leak={res['study_leakage_folds']}  "
        f"single_class_test={res['single_class_test_folds']}"
    )
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_export(args) -> int:
    ws = _ws(args)
    try:
        res = ml.export_features(ws, qza_path=Path(args.qza), table_path=Path(args.table))
    except ml.MLRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(f"uuid={res['source_qza']['uuid']}")
    print(f"{res['tsv']['path']}  sha256={res['tsv']['sha256'][:16]}")
    print(f"{res['parquet']['path']}  sha256={res['parquet']['sha256'][:16]}")
    return 0


def cmd_folds(args) -> int:
    ws = _ws(args)
    try:
        res = ml.build_folds(
            ws,
            metadata_path=Path(args.metadata),
            study_col=args.study_col,
            target_col=args.target_col,
        )
    except ml.MLRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    for f in res["folds"]:
        print(
            f"fold {f['fold']} ({f['test_project']}): "
            f"treino: {_plain(f['train_class_counts'])}  teste: {_plain(f['test_class_counts'])}"
        )
    if res["dropped_samples"]:
        print(f"amostras fora por falta de {args.study_col} ou {args.target_col}: {len(res['dropped_samples'])}")
    print(f"{res['folds_file']['path']}  sha256={res['folds_file']['sha256'][:16]}")
    return 0


def cmd_train(args) -> int:
    ws = _ws(args)
    try:
        res = ml.train_models(
            ws,
            metadata_path=Path(args.metadata),
            config_path=Path(args.config) if args.config else None,
        )
    except ml.MLRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"seed={res['seed']}  qza_uuid={res['source_qza_uuid']}  "
        f"lopo_acc={res['metrics']['lopo_accuracy_mean']:.4f}"
    )
    if res["samples_without_features"]:
        print(f"amostras dos folds ausentes da tabela exportada: {len(res['samples_without_features'])}")
    for f in res["folds_not_evaluated"]:
        print(f"fold {f['fold']} ({f['test_project']}) não avaliado: sem amostras de treino ou de teste na tabela")
    print(f"shap: {res['artifacts']['shap_values']['path']}  sha256={res['artifacts']['shap_values']['sha256'][:16]}")
    return 0


def _print_figure_result(res: dict) -> None:
    arts = res.get("artifacts") or {}
    parts = [f"{k}={v['sha256'][:12]}" for k, v in sorted(arts.items())]
    print(
        f"figure {res['figure_type']} ({res['prefix']}  palette={res['palette']}  "
        f"dpi={res['dpi']}  seed={res['seed']}): {'  '.join(parts)}"
    )
    summary = res.get("summary") or {}
    left_out = summary.get("samples_without_metadata") or []
    if left_out:
        shown = ", ".join(left_out[:10]) + (", ..." if len(left_out) > 10 else "")
        print(f"  fora da figura, sem linha nos metadados: {len(left_out)} ({shown})")
    if summary.get("nodes_total", 0) > summary.get("nodes_plotted", 0):
        print(f"  nós desenhados: {summary['nodes_plotted']} de {summary['nodes_total']} (--max-nodes)")
    for k, v in sorted(arts.items()):
        print(f"  {k}: {v['path']}  sha256={v['sha256'][:16]}")
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")


def cmd_figure_pcoa(args) -> int:
    ws = _ws(args)
    try:
        res = figures.run_figure_pcoa(
            ws,
            dist_path=Path(args.dist) if args.dist else None,
            pcoa_path=Path(args.pcoa) if args.pcoa else None,
            beta_json_path=Path(args.beta_json) if args.beta_json else None,
            metadata_path=Path(args.metadata) if args.metadata else None,
            group_col=args.group_col,
            shape_col=args.shape_col,
            axes=args.axes,
            ellipse_level=args.ellipse_level,
            no_ellipse=args.no_ellipse,
            metric_label=args.metric_label,
            title=args.title,
            palette=args.palette,
            fmt=args.format,
            width=args.width,
            height=args.height,
            dpi=args.dpi,
            font_size=args.font_size,
            seed=args.seed,
            prefix=args.prefix,
        )
    except figures.FigureRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    _print_figure_result(res)
    return 0


def cmd_figure_rarefaction(args) -> int:
    ws = _ws(args)
    depth_markers: list[int] | None = None
    if args.depth_markers:
        try:
            depth_markers = [int(x.strip()) for x in args.depth_markers.split(",") if x.strip()]
        except ValueError:
            print(
                f"recusado: --depth-markers deve conter inteiros separados por vírgula: {args.depth_markers}",
                file=sys.stderr,
            )
            return 2
    try:
        res = figures.run_figure_rarefaction(
            ws,
            rarefaction_path=Path(args.rarefaction) if args.rarefaction else None,
            metric=args.metric,
            metadata_path=Path(args.metadata) if args.metadata else None,
            group_col=args.group_col,
            ci_mode=args.ci_mode,
            depth_markers=depth_markers,
            title=args.title,
            palette=args.palette,
            fmt=args.format,
            width=args.width,
            height=args.height,
            dpi=args.dpi,
            font_size=args.font_size,
            seed=args.seed,
            prefix=args.prefix,
        )
    except figures.FigureRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    _print_figure_result(res)
    return 0


def cmd_figure_taxa_bar(args) -> int:
    ws = _ws(args)
    try:
        res = figures.run_figure_taxa_bar(
            ws,
            table_path=Path(args.table),
            taxonomy_path=Path(args.taxonomy) if args.taxonomy else None,
            rank=args.rank,
            metadata_path=Path(args.metadata) if args.metadata else None,
            group_col=args.group_col,
            group_mean=args.group_mean,
            top_n=args.top_n,
            samples_as_rows=args.samples_as_rows,
            title=args.title,
            palette=args.palette,
            fmt=args.format,
            width=args.width,
            height=args.height,
            dpi=args.dpi,
            font_size=args.font_size,
            seed=args.seed,
            prefix=args.prefix,
        )
    except figures.FigureRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    _print_figure_result(res)
    return 0


def cmd_figure_volcano(args) -> int:
    ws = _ws(args)
    try:
        res = figures.run_figure_volcano(
            ws,
            results_path=Path(args.results),
            term=args.term,
            feature_col=args.feature_col,
            effect_col=args.effect_col,
            q_col=args.q_col,
            abundance_col=args.abundance_col,
            mode=args.mode,
            alpha=args.alpha,
            effect_cutoff=args.effect_cutoff,
            label_top=args.label_top,
            title=args.title,
            palette=args.palette,
            fmt=args.format,
            width=args.width,
            height=args.height,
            dpi=args.dpi,
            font_size=args.font_size,
            seed=args.seed,
            prefix=args.prefix,
        )
    except figures.FigureRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    _print_figure_result(res)
    return 0


def cmd_figure_heatmap(args) -> int:
    ws = _ws(args)
    annot_cols = [c.strip() for c in args.annot_cols.split(",") if c.strip()] if args.annot_cols else None
    feats = [f.strip() for f in args.features.split(",") if f.strip()] if args.features else None
    try:
        res = figures.run_figure_heatmap(
            ws,
            table_path=Path(args.table),
            metadata_path=Path(args.metadata) if args.metadata else None,
            annot_cols=annot_cols,
            top_n=args.top_n,
            features=feats,
            already_transformed=args.already_transformed,
            pseudocount=args.pseudocount,
            scale=args.scale,
            linkage_method=args.linkage,
            cluster_rows=not args.no_cluster_rows,
            cluster_cols=not args.no_cluster_cols,
            samples_as_rows=args.samples_as_rows,
            title=args.title,
            palette=args.palette,
            fmt=args.format,
            width=args.width,
            height=args.height,
            dpi=args.dpi,
            font_size=args.font_size,
            seed=args.seed,
            prefix=args.prefix,
        )
    except figures.FigureRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    _print_figure_result(res)
    return 0


def cmd_figure_network(args) -> int:
    ws = _ws(args)
    try:
        res = figures.run_figure_network(
            ws,
            edges_path=Path(args.edges) if args.edges else None,
            nodes_path=Path(args.nodes) if args.nodes else None,
            layout=args.layout,
            max_nodes=args.max_nodes,
            min_abs_corr=args.min_abs_corr,
            label_top=args.label_top,
            title=args.title,
            palette=args.palette,
            fmt=args.format,
            width=args.width,
            height=args.height,
            dpi=args.dpi,
            font_size=args.font_size,
            seed=args.seed,
            prefix=args.prefix,
        )
    except figures.FigureRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    _print_figure_result(res)
    return 0


def cmd_figure_richness(args) -> int:
    ws = _ws(args)
    try:
        res = figures.run_figure_richness(
            ws,
            hill_curve_path=Path(args.hill_curve) if args.hill_curve else None,
            accumulation_path=Path(args.accumulation) if args.accumulation else None,
            samples_table_path=Path(args.samples_table) if args.samples_table else None,
            title=args.title,
            palette=args.palette,
            fmt=args.format,
            width=args.width,
            height=args.height,
            dpi=args.dpi,
            font_size=args.font_size,
            seed=args.seed,
            prefix=args.prefix,
        )
    except figures.FigureRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    _print_figure_result(res)
    return 0


def _print_library(res: dict) -> None:
    """What the drafts say about the sequencing, since most of it comes from option defaults."""
    print(
        f"  gravado nos rascunhos: plataforma={res['platform']}  aparelho={res['instrument'] or '(em branco)'}  "
        f"biblioteca={res['library_strategy']}/{res['library_source']}/{res['library_selection']}"
        + (f"  estudo={res['study_accession'] or '(em branco)'}" if "study_accession" in res else "")
    )


def cmd_submission_prep(args) -> int:
    ws = _ws(args)
    try:
        res = submission.run_submission_prep(
            ws,
            metadata_path=Path(args.metadata),
            fastq_dir=Path(args.fastq_dir) if args.fastq_dir else None,
            portal=args.portal,
            package=args.package,
            layout=args.layout,
            study_accession=args.study_accession,
            organism=args.organism,
            platform=args.platform,
            instrument=args.instrument,
            library_strategy=args.library_strategy,
            library_source=args.library_source,
            library_selection=args.library_selection,
            out_dir=Path(args.out_dir) if args.out_dir else None,
            prefix=args.prefix,
        )
    except submission.SubmissionRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    sm = res["summary"]
    print(
        f"submission-prep ({res['portal']}  {res['package']}  layout={res['layout']}): "
        f"amostras={sm['samples_count']}  fastqs={sm['fastq_files_checksummed']}  "
        f"pendências={sm['total_issues_count']}  (local apenas, não submetido)"
    )
    for issue in res["issues"][:30]:
        value = f": {issue['value']}" if issue["value"] else ""
        print(f"  {issue['sample_name'] or '(várias)'} [{issue['field']}] {issue['check_code']}{value}")
    if len(res["issues"]) > 30:
        print(f"  ... e mais {len(res['issues']) - 30}, todas em {res['artifacts']['compliance_checklist']['path']}")
    if sm["orphan_fastq_files"]:
        print(f"  FASTQ sem amostra na planilha: {', '.join(sm['orphan_fastq_files'][:10])}"
              + (f" e mais {sm['orphan_fastq_count'] - 10}" if sm["orphan_fastq_count"] > 10 else ""))
    if sm["declared_missing_by_field"]:
        print("  ausência declarada (termos INSDC): "
              + ", ".join(f"{field}={n}" for field, n in sm["declared_missing_by_field"].items()))
    if sm["webin_manifests_not_from_this_run"]:
        print(f"  manifestos de outra preparação na mesma pasta: {', '.join(sm['webin_manifests_not_from_this_run'][:10])}")
    _print_library(res)
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_submission_verify(args) -> int:
    ws = _ws(args)
    try:
        res = submission.run_submission_verify(
            ws,
            manifest_path=Path(args.manifest) if args.manifest else None,
            fastq_dir=Path(args.fastq_dir) if args.fastq_dir else None,
            check_gzip=not args.no_check_gzip,
            prefix=args.prefix,
        )
    except submission.SubmissionRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"submission-verify: integrity_ok={res['integrity_ok']}  "
        f"artefatos={res['artifacts_checked']} (divergências={res['artifact_mismatches']})  "
        f"manifestos={res['webin_manifests_checked']} (divergências={res['webin_manifest_mismatches']})  "
        f"fastqs={res['fastqs_checked']} (ausentes={res['fastqs_missing']}  "
        f"divergências={res['fastq_checksum_mismatches']}  corrompidos={res['fastq_corrupt_count']})"
    )
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0 if res["integrity_ok"] else 1


def cmd_biom_convert(args) -> int:
    ws = _ws(args)
    try:
        res = interop.run_biom_convert(
            ws,
            input_path=Path(args.input),
            to_format=args.to_format,
            metadata_path=Path(args.metadata) if args.metadata else None,
            taxonomy_path=Path(args.taxonomy) if args.taxonomy else None,
            out_path=Path(args.out) if args.out else None,
            samples_as_rows=args.samples_as_rows,
            prefix=args.prefix,
        )
    except interop.InteropRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"biom-convert ({res['source_format']} -> {res['target_format']}): "
        f"features={res['features_count']}  amostras={res['samples_count']}  nnz={res['nonzero_entries']}"
    )
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_qza_export(args) -> int:
    ws = _ws(args)
    try:
        res = interop.run_qza_export(
            ws,
            input_path=Path(args.input),
            direction=args.direction,
            semantic_type=args.semantic_type,
            artifact_uuid=args.uuid,
            out_path=Path(args.out) if args.out else None,
            samples_as_rows=args.samples_as_rows,
            prefix=args.prefix,
        )
    except interop.InteropRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    print(
        f"qza-export ({res['direction']}  {res['semantic_type']}  uuid={res['qza_uuid']})"
    )
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_export_r_script(args) -> int:
    ws = _ws(args)
    try:
        res = interop.run_export_r_script(
            ws,
            target=args.target,
            table_path=Path(args.table) if args.table else None,
            metadata_path=Path(args.metadata) if args.metadata else None,
            taxonomy_path=Path(args.taxonomy) if args.taxonomy else None,
            tree_path=Path(args.tree) if args.tree else None,
            dist_path=Path(args.dist) if args.dist else None,
            group_col=args.group_col,
            permutations=args.permutations,
            seed=args.seed,
            out_dir=Path(args.out_dir) if args.out_dir else None,
            prefix=args.prefix,
        )
    except interop.InteropRefused as exc:
        print(f"recusado: {exc}", file=sys.stderr)
        return 2
    tgts = ",".join(res["targets_generated"])
    print(f"export-r-script ({tgts}  seed={res['seed']})")
    for k, v in sorted(res["artifacts"].items()):
        print(f"  {k}: {v['path']}  sha256={v['sha256'][:16]}")
    print(f"{res['output']['path']}  sha256={res['output']['sha256'][:16]}")
    return 0


def cmd_ui(args) -> int:
    from . import ui

    ws = _ws(args)
    ui.serve(ws, port=args.port, open_browser=not args.no_browser, with_listener=not args.no_listen,
             with_watch=not args.no_watch)
    return 0


def _first_non_finite_option(args: argparse.Namespace) -> str | None:
    """Return the first option holding NaN or +/-inf (argparse ``type=float`` accepts them)."""
    for name, value in sorted(vars(args).items()):
        values = value if isinstance(value, (list, tuple)) else [value]
        for v in values:
            if isinstance(v, float) and not math.isfinite(v):
                return name
    return None


def build_parser() -> argparse.ArgumentParser:
    """Build the full ``amplisentinel`` parser (all subcommands, help filled)."""
    p = GroupedParser(prog="amplisentinel", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument(
        "-w",
        "--workspace",
        default=os.environ.get("AMPLISENTINEL_WORKSPACE", "."),
        help="pasta do projeto (padrão: AMPLISENTINEL_WORKSPACE ou a pasta atual)",
    )
    sub = p.add_subparsers(dest="cmd", required=True, parser_class=argparse.ArgumentParser)

    s = sub.add_parser("new", help="cria um workspace para um projeto")
    s.add_argument("path")
    s.add_argument("--name", required=True)
    s.add_argument("--title")
    s.set_defaults(func=cmd_new)

    s = sub.add_parser("init", help="registra as corridas de config/runs.yaml")
    s.set_defaults(func=cmd_init)

    s = sub.add_parser("status", help="estado de cada corrida")
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("steps", help="mostra as etapas em ordem, em palavras simples, e quais já têm registro")
    s.add_argument("run", nargs="?", help="corrida de config/runs.yaml; sem ela, mostra só o mapa")
    s.add_argument("--step", help="detalhe de uma etapa: número ou nome (ex.: 5 ou asv)")
    s.add_argument("--path", choices=["amplicon", "metagenome", "profiling", "metatranscriptome", "other"],
                   help="mostra o mapa de um caminho sem ler nenhuma corrida")
    s.add_argument("--format", choices=["text", "json", "md"], default="text",
                   help="formato da saída; md gera docs/etapas.md")
    s.set_defaults(func=cmd_steps)

    s = sub.add_parser("move", help="muda o estado de uma corrida")
    s.add_argument("run")
    s.add_argument("to")
    s.add_argument("-j", "--justification", help="obrigatória para sair de BLOCKED")
    s.set_defaults(func=cmd_move)

    s = sub.add_parser("decide", help="registra uma decisão escrita pela pesquisadora")
    s.add_argument("run")
    s.add_argument("text")
    s.set_defaults(func=cmd_decide)

    s = sub.add_parser("inventory", help="accessions x ENA")
    s.add_argument("--drive", action="store_true", help="também cruza com o Drive (rclone, sem download)")
    s.set_defaults(func=cmd_inventory)

    s = sub.add_parser("fetch", help="baixa os FASTQ de uma corrida e confere o MD5 do ENA, ou confere seus arquivos no lugar (samplesheet)")
    s.add_argument("run")
    s.add_argument("--via", choices=["direct", "fetchngs"], default="direct",
                   help="direct: rclone/HTTPS (padrão); fetchngs: nf-core/fetchngs travado")
    s.add_argument("--source", choices=["auto", "drive", "ena"], default="auto",
                   help="auto: Drive quando o arquivo está lá, senão ENA")
    s.set_defaults(func=cmd_fetch)

    s = sub.add_parser("run", help="executa o pipeline da corrida: nf-core/ampliseq (padrão), o declarado em runs.yaml, ou Deblur")
    s.add_argument("run")
    s.add_argument("--denoiser", choices=["dada2", "deblur"], default="dada2",
                   help="dada2: pipeline da corrida, nf-core/ampliseq por padrão; deblur: experimento separado no QIIME 2")
    s.add_argument("--trim-length", type=int, default=None,
                   help="comprimento de corte para Deblur (ou deblur.trim_length em rules.yaml)")
    s.add_argument("--weblog-port", type=int, default=None,
                   help="porta local que recebe os eventos do Nextflow (padrão: amplisentinel.yaml ou 8765)")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("listen", help="escuta eventos de processo do Nextflow em 127.0.0.1")
    s.add_argument("--port", type=int, default=None,
                   help="porta local (padrão: run.weblog_port ou 8765)")
    s.add_argument("--run", default=None, help="nome da corrida quando não estiver nos parâmetros do evento")
    s.set_defaults(func=cmd_listen)

    s = sub.add_parser("watch", help="vigia as pastas que você indicou: lista o que chega, confere arquivos e coleta números")
    s.add_argument("--add", metavar="PASTA", help="passa a vigiar uma pasta")
    s.add_argument("--run", help="com --add: a corrida a que os arquivos da pasta pertencem")
    s.add_argument("--remove", metavar="PASTA", help="deixa de vigiar uma pasta; a pasta continua como está")
    s.add_argument("--show", action="store_true", help="mostra o que o vigia já registrou, sem olhar as pastas")
    s.add_argument("--json", action="store_true", help="como --show, em JSON")
    s.add_argument("--once", action="store_true", help="olha uma vez e termina")
    s.add_argument("--list-only", action="store_true", help="só lista os arquivos; não confere nem coleta números")
    s.add_argument("--interval", type=int, help="segundos entre uma olhada e outra (padrão: 60)")
    s.set_defaults(func=cmd_watch)

    s = sub.add_parser("measure", help="extrai métricas dos resultados e compara com config/rules.yaml")
    s.add_argument("run", nargs="?", default=None)
    s.add_argument("--dry-run", action="store_true", help="simula avaliação contra config/rules.yaml ou --rules sem alterar ledger ou estado")
    s.add_argument("--bioinfo-dry-run", action="store_true", help="avalia regras opcionais de bioinformática (permdisp/alpha/mags/functional/ml_audit) sem mutação")
    s.add_argument("--rules", default=None, help="arquivo rules.yaml alternativo para --dry-run ou --bioinfo-dry-run")
    s.add_argument("--json", action="store_true", help="imprime saída completa em JSON")
    s.set_defaults(func=cmd_measure)

    s = sub.add_parser("doctor", help="auditoria pré-voo de Python, ferramentas externas, portas, disco, configs e ledger")
    s.add_argument("--ports", default=None, help="portas locais separadas por vírgula (padrão: 8765,8701)")
    s.add_argument("--record", action="store_true", help="grava .amplisentinel/metrics/doctor.json e registra evento no ledger")
    s.add_argument("--json", action="store_true", help="imprime saída completa em JSON")
    s.set_defaults(func=cmd_doctor)

    s = sub.add_parser("decontam", help="identifica contaminantes quando runs.yaml declara negative_controls")
    s.add_argument("run")
    s.set_defaults(func=cmd_decontam)

    s = sub.add_parser("publish", help="envia artefatos para gdrive_rw, DVC e MLflow e confere hashes")
    s.add_argument("run")
    s.set_defaults(func=cmd_publish)

    s = sub.add_parser("clean", help="apaga FASTQ e work/ locais apenas em PUBLISHED após conferir hashes remotos")
    s.add_argument("run")
    s.set_defaults(func=cmd_clean)

    s = sub.add_parser("merge", help="une corridas PUBLISHED/CLEANED, atribui taxonomia com o classificador declarado e gera replay-supplement")
    s.set_defaults(func=cmd_merge)

    s = sub.add_parser("between", help="PERMANOVA global e sequencial estratificada entre estudos e diagnósticos")
    s.add_argument("--metadata", required=True)
    s.add_argument("--matrix")
    s.add_argument("--table")
    s.add_argument("--study-col", default="study")
    s.add_argument("--diagnosis-col", default="diagnosis")
    s.add_argument("--strata-col", default=None, help="coluna de estratificação das permutações (padrão: --study-col)")
    s.add_argument("--no-stratified", action="store_true", help="desativa o bloco sequencial estratificado")
    s.add_argument("--sqrt-dist", action="store_true", help="usa raiz quadrada das distâncias na PERMANOVA sequencial")
    s.add_argument("--permutations", type=int, default=999)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--metric", default="braycurtis")
    s.set_defaults(func=cmd_between)

    s = sub.add_parser("permdisp", help="homogeneidade de dispersão multivariada (PERMDISP) com permutação estratificada")
    s.add_argument("--metadata", required=True)
    s.add_argument("--matrix")
    s.add_argument("--table")
    s.add_argument("--group-col", default="diagnosis")
    s.add_argument("--strata-col", default=None, help="restringe as permutações de resíduos a blocos desta coluna")
    s.add_argument("--center", choices=["median", "centroid"], default="median")
    s.add_argument("--bias-adjust", action="store_true", help="ajuste para grupos pequenos sqrt(n/(n-1))")
    s.add_argument("--pairwise", action="store_true", help="executa comparações pareadas com FDR Benjamini-Hochberg")
    s.add_argument("--permutations", type=int, default=999)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--metric", default="braycurtis")
    s.set_defaults(func=cmd_permdisp)

    s = sub.add_parser("primers", help="inspeciona primers IUPAC, read-through e adaptadores nos FASTQ de uma corrida")
    s.add_argument("run")
    s.add_argument("--fastq-dir", default=None, help="pasta alternativa com arquivos FASTQ/FASTQ.gz")
    s.add_argument("--forward", default=None, help="primer forward (padrão: config/runs.yaml)")
    s.add_argument("--reverse", default=None, help="primer reverse (padrão: config/runs.yaml)")
    s.add_argument("--max-reads", type=int, default=2000)
    s.add_argument("--max-error-rate", type=float, default=0.1)
    s.add_argument("--start-window", type=int, default=35)
    s.add_argument("--no-catalog", action="store_true", help="não varre o catálogo padrão de primers/adaptadores")
    s.set_defaults(func=cmd_primers)

    s = sub.add_parser("qc-profile", help="calcula perfil Phred por ciclo, EE e tabela aritmética de sobreposição R1/R2")
    s.add_argument("run")
    s.add_argument("--fastq-dir", default=None, help="pasta alternativa com arquivos FASTQ/FASTQ.gz")
    s.add_argument("--max-reads", type=int, default=5000)
    s.add_argument("--amplicon-length", type=int, default=None, help="comprimento esperado do amplicon (pb) para cálculo de overlap")
    s.add_argument("--trunc-f", type=int, default=None)
    s.add_argument("--trunc-r", type=int, default=None)
    s.add_argument("--trim-left-f", type=int, default=0)
    s.add_argument("--trim-left-r", type=int, default=0)
    s.add_argument("--max-ee-f", type=float, default=2.0)
    s.add_argument("--max-ee-r", type=float, default=2.0)
    s.set_defaults(func=cmd_qc_profile)

    s = sub.add_parser("validate-metadata", help="valida metadados de amostras (QIIME 2, MIxS/MIMARKS, unidades e cruzamento)")
    s.add_argument("--metadata", required=True)
    s.add_argument("--mixs-package", choices=["none", "mimarks-survey", "mimarks-soil", "mimarks-human"], default="none")
    s.add_argument("--required-cols", default=None, help="colunas obrigatórias separadas por vírgula")
    s.add_argument("--fastq-dir", default=None, help="pasta FASTQ para conferir correspondência de IDs")
    s.add_argument("--table", default=None, help="tabela de abundância para conferir correspondência de IDs")
    s.add_argument("--strict", action="store_true", help="retorna código 1 se houver qualquer achado")
    s.set_defaults(func=cmd_validate_metadata)

    s = sub.add_parser("confounders", help="mede confundimento e colinearidade entre variável alvo e variáveis técnicas/estudo")
    s.add_argument("--metadata", required=True)
    s.add_argument("--target-col", default="diagnosis")
    s.add_argument("--batch-cols", default="study", help="colunas categóricas de lote/estudo separadas por vírgula")
    s.add_argument("--numeric-cols", default=None, help="covariáveis numéricas separadas por vírgula")
    s.set_defaults(func=cmd_confounders)

    s = sub.add_parser("taxonomy-check", help="valida hierarquia taxonômica, detecta homônimos/organelas e harmoniza SILVA/GTDB/NCBI")
    s.add_argument("--taxonomy", required=True)
    s.add_argument("--target-scheme", choices=["none", "gtdb", "ncbi", "silva"], default="none")
    s.add_argument("--synonyms", default=None, help="TSV opcional com colunas rank, source_name, target_name")
    s.add_argument("--run", default=None, help="identificador opcional da corrida")
    s.set_defaults(func=cmd_taxonomy_check)

    s = sub.add_parser("region-compat", help="analisa sobreposição de coordenadas 16S/ITS/18S e compatibilidade de primers entre corridas")
    s.add_argument("--runs", default=None, help="subconjunto de corridas separadas por vírgula (padrão: todas)")
    s.set_defaults(func=cmd_region_compat)

    s = sub.add_parser("refdb", help="registra, lista e verifica bancos de referência biológicos (SILVA, GTDB, UNITE, CARD...) por MD5")
    rsub = s.add_subparsers(dest="refdb_cmd", required=True)
    sr = rsub.add_parser("register", help="registra um arquivo de banco de referência com checksum")
    sr.add_argument("--name", required=True)
    sr.add_argument("--path", required=True)
    sr.add_argument("--db-type", choices=list(choices.REFDB_DB_TYPES), required=True)
    sr.add_argument("--version", required=True)
    sr.add_argument("--marker", default=None)
    sr.add_argument("--expected-md5", default=None)
    sr.add_argument("--tool-compat", default=None)
    sr.add_argument("--notes", default=None)
    sr.set_defaults(func=cmd_refdb)
    sv = rsub.add_parser("verify", help="recalcula MD5/SHA-256 e checa integridade dos bancos registrados")
    sv.add_argument("--name", default=None)
    sv.set_defaults(func=cmd_refdb)
    sl = rsub.add_parser("list", help="lista os bancos de referência registrados")
    sl.set_defaults(func=cmd_refdb)

    s = sub.add_parser("clr", help="aplica filtro de prevalência declarado e transformação composicional CLR")
    s.add_argument("--table", required=True)
    s.add_argument("--min-prevalence", type=float, required=True, help="fração mínima de amostras com presença (>=, entre 0 e 1)")
    s.add_argument("--pseudocount", type=float, default=0.5)
    s.add_argument("--zero-method", choices=["pseudocount", "multi_replace"], default="pseudocount")
    s.add_argument("--min-total-reads", type=float, default=0.0)
    s.add_argument("--samples-as-rows", action="store_true")
    s.add_argument("--allow-proportions", action="store_true")
    s.add_argument("--prefix", default="clr")
    s.set_defaults(func=cmd_clr)

    s = sub.add_parser("alpha", help="diversidade alfa (Observed, Shannon, Simpson, Pielou, Chao1) com rarefação repetida determinística")
    s.add_argument("--table", required=True)
    s.add_argument("--depth", type=int, required=True, help="profundidade de rarefação declarada (use 0 para não rarefazer)")
    s.add_argument("--iterations", type=int, default=10)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--samples-as-rows", action="store_true")
    s.add_argument("--extra", nargs="+", default=[], choices=list(choices.DIVERSITY_ALPHA_EXTRA),
                   help="índices a mais, além dos cinco de sempre")
    s.set_defaults(func=cmd_alpha)

    s = sub.add_parser("alpha-lmm", help="teste LRT em modelo linear misto para diversidade alfa com intercepto aleatório por estudo/projeto (ML)")
    s.add_argument("--metadata", required=True)
    s.add_argument("--predictors", required=True, help="colunas preditoras separadas por vírgula")
    s.add_argument("--group-col", default="study", help="coluna de efeito aleatório (padrão: study)")
    s.add_argument("--alpha-table", default=None, help="TSV de diversidade alfa por amostra (padrão: .amplisentinel/metrics/alpha_samples.tsv)")
    s.add_argument("--metrics", default=None, help="colunas de métricas alfa separadas por vírgula")
    s.add_argument("--numeric-predictors", default=None, help="preditores tratados explicitamente como numéricos")
    s.add_argument("--no-standardize", action="store_true", help="não padronizar resposta e preditores numéricos para z-score")
    s.set_defaults(func=cmd_alpha_lmm)

    s = sub.add_parser("rarefaction-curve", help="curvas de rarefação determinísticas em múltiplas profundidades (Observed, Shannon, Simpson, Good coverage)")
    s.add_argument("--table", required=True)
    s.add_argument("--depths", default=None, help="lista explícita de profundidades inteiras separadas por vírgula")
    s.add_argument("--steps", type=int, default=10, help="número de passos quando --depths não é informado")
    s.add_argument("--min-depth", type=int, default=None)
    s.add_argument("--max-depth", type=int, default=None)
    s.add_argument("--iterations", type=int, default=10)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--samples-as-rows", action="store_true")
    s.set_defaults(func=cmd_rarefaction_curve)

    s = sub.add_parser("richness-extrap", help="estimadores assintóticos de riqueza (Chao1, iChao1, ACE), curvas Hill iNEXT (q=0,1,2) e acumulação de espécies")
    s.add_argument("--table", required=True)
    s.add_argument("--rare-cutoff", type=int, default=10)
    s.add_argument("--steps", type=int, default=10)
    s.add_argument("--extrap-factor", type=float, default=2.0)
    s.add_argument("--permutations", type=int, default=199)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--samples-as-rows", action="store_true")
    s.add_argument("--prefix", default=None)
    s.set_defaults(func=cmd_richness_extrap)

    s = sub.add_parser("meta-effect", help="meta-análise de efeitos aleatórios DerSimonian-Laird entre estudos (I2, Q, tau2, LOSO)")
    s.add_argument("--effects-table", default=None, help="TSV com colunas feature, study, effect, se (ou variance)")
    s.add_argument("--table", default=None, help="tabela de features/métricas por amostra para cálculo de Hedges g por estudo")
    s.add_argument("--metadata", default=None, help="metadados com colunas study e group (para modo --table)")
    s.add_argument("--study-col", default="study")
    s.add_argument("--group-col", default="diagnosis")
    s.add_argument("--reference", default=None)
    s.add_argument("--target-level", default=None)
    s.add_argument("--min-studies", type=int, default=2)
    s.add_argument("--samples-as-rows", action="store_true")
    s.set_defaults(func=cmd_meta_effect)

    s = sub.add_parser("power", help="curva de poder estatístico por bootstrap determinístico (alpha ou permanova)")
    s.add_argument("--mode", choices=list(choices.POWER_MODES), required=True)
    s.add_argument("--metadata", required=True)
    s.add_argument("--group-col", default="diagnosis")
    s.add_argument("--sizes", required=True, help="tamanhos por grupo separados por vírgula (ex.: 5,10,20,30)")
    s.add_argument("--alpha", type=float, default=0.05)
    s.add_argument("--replicates", type=int, default=100)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--alpha-table", default=None)
    s.add_argument("--alpha-metric", default="shannon_mean")
    s.add_argument("--alpha-test", choices=list(choices.POWER_ALPHA_TESTS), default="mannwhitney")
    s.add_argument("--table", default=None)
    s.add_argument("--matrix", default=None)
    s.add_argument("--beta-metric", choices=list(choices.DIVERSITY_BETA_METRICS), default="braycurtis")
    s.add_argument("--permutations", type=int, default=99)
    s.add_argument("--samples-as-rows", action="store_true")
    s.set_defaults(func=cmd_power)

    s = sub.add_parser("phylo", help="diversidade filogenética (Faith PD, UniFrac ponderado e não ponderado) a partir de árvore Newick ou .qza")
    s.add_argument("--table", required=True)
    s.add_argument("--tree", required=True, help="arquivo Newick (.nwk/.tre) ou QIIME 2 Phylogeny[Rooted] .qza")
    s.add_argument("--depth", type=int, default=0, help="profundidade de rarefação (0 = sem rarefação)")
    s.add_argument("--iterations", type=int, default=10)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--prune-missing", action="store_true", help="descarta features da tabela ausentes na árvore")
    s.add_argument("--midpoint-root", action="store_true", help="enraíza pelo ponto médio se a árvore estiver não enraizada")
    s.add_argument("--samples-as-rows", action="store_true")
    s.set_defaults(func=cmd_phylo)

    s = sub.add_parser("seq-qc", help="auditoria de sequências ASV/FASTA (comprimentos, outliers, GC%%, N/IUPAC, homopolímeros, duplicatas RC)")
    s.add_argument("--fasta", required=True, help="FASTA (.fasta/.fa/.gz) ou QIIME 2 FeatureData[Sequence] .qza")
    s.add_argument("--run", default=None, help="identificador opcional da corrida")
    s.add_argument("--min-length", type=int, default=None)
    s.add_argument("--max-length", type=int, default=None)
    s.add_argument("--homopolymer-min", type=int, default=6)
    s.set_defaults(func=cmd_seq_qc)

    s = sub.add_parser("mixs-export", help="gera rascunhos locais BioSample/SRA (MIxS/MIMARKS) e checklist; nunca submete")
    s.add_argument("--metadata", required=True)
    s.add_argument("--package", choices=list(choices.MIXS_EXPORT_PACKAGE_NAMES), default="mimarks-survey")
    s.add_argument("--organism", default=None)
    s.add_argument("--platform", default="ILLUMINA")
    s.add_argument("--instrument", default="")
    s.add_argument("--layout", choices=["paired", "single"], default="paired")
    s.add_argument("--library-strategy", default="AMPLICON")
    s.add_argument("--library-source", default="METAGENOMIC")
    s.add_argument("--library-selection", default="PCR")
    s.add_argument("--fastq-dir", default=None)
    s.add_argument("--out-dir", default=None)
    s.set_defaults(func=cmd_mixs_export)

    s = sub.add_parser("metadata-reconcile", help="cruza metadados locais contra inventário ENA (.amplisentinel/inventory/ena_cache.json ou --ena-table)")
    s.add_argument("--metadata", required=True)
    s.add_argument("--ena-table", default=None)
    s.add_argument("--key-col", default=None)
    s.add_argument("--marker-col", default=None)
    s.add_argument("--study-col", default=None)
    s.set_defaults(func=cmd_metadata_reconcile)

    s = sub.add_parser("beta", help="matrizes de diversidade beta (Bray-Curtis, Jaccard, Sørensen, Aitchison) e PCoA")
    s.add_argument("--table", required=True)
    s.add_argument("--metric", choices=list(choices.DIVERSITY_BETA_METRICS), default="braycurtis")
    s.add_argument("--depth", type=int, default=0, help="profundidade de rarefação avgdist (0 = sem rarefação)")
    s.add_argument("--relative", action="store_true",
                   help="divide cada amostra pelo próprio total antes do Bray-Curtis; só com --metric braycurtis --depth 0. "
                        "Sem esta opção, com --depth 0 os valores da tabela entram como estão")
    s.add_argument("--iterations", type=int, default=10)
    s.add_argument("--pseudocount", type=float, default=0.5, help="pseudo-contagem para Aitchison")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--samples-as-rows", action="store_true")
    s.set_defaults(func=cmd_beta)

    s = sub.add_parser("diff-abund", help="abundância diferencial composicional (ancombc, clr_mw, clr_welch)")
    s.add_argument("--table", required=True)
    s.add_argument("--metadata", required=True)
    s.add_argument("--group-col", default="diagnosis")
    s.add_argument("--reference", default=None, help="nível de referência explícito para o contraste")
    s.add_argument("--target-level", default=None, help="nível alvo comparado contra a referência")
    s.add_argument("--covariates", default=None, help="covariáveis separadas por vírgula para fórmula ANCOM-BC (ex.: study)")
    s.add_argument("--categorical-covariates", default=None, help="covariáveis com códigos numéricos tratadas como categorias (ex.: lote 1, 2, 3)")
    s.add_argument("--method", choices=list(choices.DIFF_ABUND_DA_METHODS), default="ancombc")
    s.add_argument("--min-prevalence", type=float, default=0.0)
    s.add_argument("--pseudocount", type=float, default=1.0)
    s.add_argument("--alpha", type=float, default=0.05)
    s.add_argument("--p-adjust", default="bh")
    s.add_argument("--sensitivity", action="store_true", help="análise de sensibilidade a pseudocontagem (0.1, 0.5, 1.0) no ANCOM-BC")
    s.add_argument("--global-test", action="store_true", help="teste global multigrupo (requer >= 3 grupos)")
    s.add_argument("--pairwise", action="store_true", help="comparações par a par multigrupo com controle de FDR")
    s.add_argument("--dunnett", action="store_true", help="comparações de todos os grupos contra --reference (Dunnett / mdFDR)")
    s.add_argument("--trend-order", default=None, help="ordem explícita dos grupos separada por vírgula para teste de tendência e guarda-chuva (ex.: low,mid,high)")
    s.add_argument("--bootstraps", type=int, default=100, help="iterações bootstrap para Dunnett/trend do ANCOM-BC")
    s.add_argument("--permutations", type=int, default=199, help="permutações determinísticas para o teste de padrão guarda-chuva")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--samples-as-rows", action="store_true")
    s.add_argument("--prefix", default=None)
    s.set_defaults(func=cmd_diff_abund)

    s = sub.add_parser("aldex", help="abundância diferencial ALDEx2 via Dirichlet-CLR Monte Carlo (Welch, Wilcoxon, efeito, sobreposição e KW opcional)")
    s.add_argument("--table", required=True)
    s.add_argument("--metadata", required=True)
    s.add_argument("--group-col", default="diagnosis")
    s.add_argument("--reference", default=None)
    s.add_argument("--target-level", default=None)
    s.add_argument("--denom", choices=list(choices.ALDEX_DENOM_METHODS), default="all")
    s.add_argument("--mc-samples", type=int, default=128)
    s.add_argument("--dirichlet-prior", type=float, default=0.5)
    s.add_argument("--min-prevalence", type=float, default=0.0)
    s.add_argument("--min-total-reads", type=float, default=0.0)
    s.add_argument("--alpha", type=float, default=0.05)
    s.add_argument("--primary-test", choices=list(choices.ALDEX_PRIMARY_TESTS), default="welch")
    s.add_argument("--kw", action="store_true")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--samples-as-rows", action="store_true")
    s.add_argument("--allow-proportions", action="store_true")
    s.add_argument("--prefix", default=None)
    s.set_defaults(func=cmd_aldex)

    s = sub.add_parser("maaslin", help="modelo linear/misto multivariado estilo MaAsLin2 (TSS/CLR, LOG/AST, REML e FDR BH)")
    s.add_argument("--table", required=True)
    s.add_argument("--metadata", required=True)
    s.add_argument("--fixed-effects", required=True)
    s.add_argument("--random-effect", default=None)
    s.add_argument("--normalization", choices=list(choices.MAASLIN_NORMALIZATIONS), default="tss")
    s.add_argument("--transform", choices=list(choices.MAASLIN_TRANSFORMS), default="log")
    s.add_argument("--log-zero-floor", choices=list(choices.MAASLIN_LOG_ZERO_FLOORS), default="table",
                   help="valor que substitui o zero antes do log: metade do menor valor positivo da tabela inteira (table) "
                        "ou da mesma feature (feature, como no MaAsLin2)")
    s.add_argument("--pseudocount", type=float, default=0.5)
    s.add_argument("--min-prevalence", type=float, default=0.1)
    s.add_argument("--min-abundance", type=float, default=0.0)
    s.add_argument("--min-variance", type=float, default=0.0)
    s.add_argument("--alpha", type=float, default=0.05)
    s.add_argument("--no-standardize", action="store_true")
    s.add_argument("--references", action="append", default=None)
    s.add_argument("--numeric-effects", default=None)
    s.add_argument("--samples-as-rows", action="store_true")
    s.add_argument("--prefix", default=None)
    s.set_defaults(func=cmd_maaslin)

    s = sub.add_parser("diff-prevalence", help="compara a presença de cada táxon entre os grupos, e não a quantidade (regressão logística de Firth)")
    s.add_argument("--table", required=True)
    s.add_argument("--metadata", required=True)
    s.add_argument("--fixed-effects", required=True)
    s.add_argument("--depth-covariate", choices=list(choices.DIFF_PREVALENCE_DEPTH_COVARIATES), default="reads",
                   help="como o total de leituras da amostra entra no modelo: reads (o número), log (o logaritmo) "
                        "ou none (não entra); padrão: reads")
    s.add_argument("--detection", type=float, default=0.0,
                   help="o táxon está presente quando a contagem é maior que este valor; padrão: 0")
    s.add_argument("--min-prevalence", type=float, default=0.1)
    s.add_argument("--alpha", type=float, default=0.05)
    s.add_argument("--references", action="append", default=None)
    s.add_argument("--numeric-effects", default=None)
    s.add_argument("--samples-as-rows", action="store_true")
    s.add_argument("--prefix", default=None)
    s.set_defaults(func=cmd_diff_prevalence)

    s = sub.add_parser("da-consensus", help="calcula concordância, direção e sobreposição Jaccard entre métodos de abundância diferencial")
    s.add_argument("--method", action="append", required=True, help="par nome=caminho.tsv (repita >= 2 vezes)")
    s.add_argument("--alpha", type=float, default=0.05)
    s.add_argument("--ignore-direction", action="store_true", help="não exige o mesmo sinal de efeito para concordância total")
    s.add_argument(
        "--rows", action="append", default=None, metavar="MÉTODO:COLUNA=VALOR",
        help="linhas a usar de uma tabela com várias linhas por feature (ex.: maaslin:metadata=idade); pode repetir",
    )
    s.set_defaults(func=cmd_da_consensus)

    s = sub.add_parser("indval", help="espécies indicadoras estratificadas (IndVal.g) com permutação em blocos e FDR")
    s.add_argument("--table", required=True)
    s.add_argument("--metadata", required=True)
    s.add_argument("--group-col", default="diagnosis")
    s.add_argument("--strata-col", default=None)
    s.add_argument("--min-prevalence", type=float, default=0.05)
    s.add_argument("--permutations", type=int, default=999)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--alpha", type=float, default=0.05)
    s.add_argument("--samples-as-rows", action="store_true")
    s.set_defaults(func=cmd_indval)

    s = sub.add_parser("cooccurrence", help="rede de coocorrência composicional (CLR), centralidade, estabilidade bootstrap e GraphML")
    s.add_argument("--table", required=True)
    s.add_argument("--min-prevalence", type=float, default=0.2)
    s.add_argument("--pseudocount", type=float, default=0.5)
    s.add_argument("--method", choices=list(choices.COOCCURRENCE_CORR_METHODS), default="clr_spearman")
    s.add_argument("--min-abs-corr", type=float, default=0.5)
    s.add_argument("--max-fdr", type=float, default=0.05)
    s.add_argument("--hub-quantile", type=float, default=0.95)
    s.add_argument("--bootstrap-reps", type=int, default=0)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--samples-as-rows", action="store_true")
    s.set_defaults(func=cmd_cooccurrence)

    s = sub.add_parser("cooccurrence-compare", help="compara redes CLR entre dois grupos no mesmo conjunto de táxons com testes de permutação")
    s.add_argument("--table", required=True)
    s.add_argument("--metadata", required=True)
    s.add_argument("--group-col", default="diagnosis")
    s.add_argument("--group-a", default=None)
    s.add_argument("--group-b", default=None)
    s.add_argument("--min-prevalence", type=float, default=0.2)
    s.add_argument("--pseudocount", type=float, default=0.5)
    s.add_argument("--method", choices=list(choices.COOCCURRENCE_CORR_METHODS), default="clr_spearman")
    s.add_argument("--min-abs-corr", type=float, default=0.3)
    s.add_argument("--max-fdr", type=float, default=0.05)
    s.add_argument("--hub-quantile", type=float, default=0.9)
    s.add_argument("--permutations", type=int, default=99)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--samples-as-rows", action="store_true")
    s.set_defaults(func=cmd_cooccurrence_compare)

    s = sub.add_parser("functional", help="resume saídas funcionais (PICRUSt2 + NSTI, HUMAnN3, nf-core/metatdenovo) ou resistoma (AMRFinderPlus/CARD)")
    s.add_argument("--table", required=True, nargs="+",
                   help="tabela de funções; com --mode humann pode ser mais de uma, uma por amostra")
    s.add_argument("--annotation", default=None,
                   help="com --mode metatdenovo, tabela com uma linha por gene (ex.: *.kofamscan-uniq.tsv.gz)")
    s.add_argument("--by", default=None, help="coluna de --annotation que dá o nome da linha, como está escrito nela (ex.: ko, ou genus na tabela de taxonomia)")
    s.add_argument("--above-threshold", action="store_true",
                   help="só os genes com score no limite do KO ou acima dele (colunas score e thrshld do KofamScan)")
    s.add_argument("--each-name", action="store_true",
                   help="um gene com mais de um nome (várias linhas, ou uma lista como ko:K00001,ko:K00002) conta uma vez em cada nome")
    s.add_argument("--separator", default=None, help="com --each-name, o que separa os nomes na coluna; padrão: vírgula")
    s.add_argument("--suffix", default=None, help="com mais de uma tabela, fim do nome dos arquivos que não é nome da amostra")
    s.add_argument("--mode", choices=list(choices.FUNCTIONAL_FUNC_MODES), default="picrust2")
    s.add_argument("--nsti", default=None, help="arquivo weighted_nsti.tsv[.gz] do PICRUSt2")
    s.add_argument("--metadata", default=None)
    s.add_argument("--group-col", default=None, help="coluna de grupo nos metadados para comparar NSTI (Kruskal-Wallis)")
    s.add_argument("--max-nsti", type=float, default=None, help="corte declarado de NSTI para contagem de amostras acima")
    s.add_argument("--panel", default=None, help="painel embutido (ex.: nitrogen_cycle)")
    s.add_argument("--gene-list", default=None, help="TSV opcional com IDs de genes/vias de interesse")
    s.add_argument("--prefix", default=None)
    s.set_defaults(func=cmd_functional)

    s = sub.add_parser("mags", help="audita genomas montados (MAGs) pelos critérios MIMAG usando CheckM2 (ou CheckM, ou Binette), GTDB-Tk, QUAST e rRNA/tRNA")
    s.add_argument("--checkm2", required=True)
    s.add_argument("--gtdbtk", default=None)
    s.add_argument("--quast", default=None)
    s.add_argument("--rna-table", default=None, help="TSV com colunas genome, 23S, 16S, 5S, tRNA")
    s.set_defaults(func=cmd_mags)

    s = sub.add_parser("asv-search", help="indexa sequências ASV entre corridas e busca exata/reverso-complementar/k-mer")
    s.add_argument("--fasta", action="append", default=None, help="par RUN=caminho.fasta (pode repetir; padrão: autodescoberta)")
    s.add_argument("--query", default=None, help="sequência DNA para buscar")
    s.add_argument("--query-fasta", default=None, help="arquivo FASTA de sequências para buscar")
    s.add_argument("--kmer-size", type=int, default=8)
    s.add_argument("--min-jaccard", type=float, default=0.3)
    s.add_argument("--top-k", type=int, default=20)
    s.set_defaults(func=cmd_asv_search)

    s = sub.add_parser("ml-audit", help="audita vazamento em folds LOPO, balanceamento de classes, proveniência e estabilidade SHAP")
    s.add_argument("--folds", default=None, help="caminho alternativo para folds.json")
    s.add_argument("--metadata", default=None, help="metadados para checar vazamento por estudo e estabilidade SHAP por estudo")
    s.add_argument("--shap", default=None, help="caminho alternativo para shap_values.tsv")
    s.add_argument("--study-col", default="study")
    s.add_argument("--top-k", type=int, default=10)
    s.set_defaults(func=cmd_ml_audit)

    s = sub.add_parser("export", help="exporta tabela para TSV/Parquet gravando UUID do .qza")
    s.add_argument("--qza", required=True)
    s.add_argument("--table", required=True)
    s.set_defaults(func=cmd_export)

    s = sub.add_parser("bio-export", help="exporta tabela alinhada para BIOM v1, phyloseq e AnnData preservando UUID .qza e hash do ledger")
    s.add_argument("--table", required=True, help="tabela de contagens TSV/CSV, BIOM ou .qza FeatureTable")
    s.add_argument("--metadata", default=None, help="TSV de metadados das amostras (alinhado por ID)")
    s.add_argument("--taxonomy", default=None, help="TSV ou .qza FeatureData[Taxonomy]")
    s.add_argument("--tree", default=None, help="árvore Newick (.nwk) ou .qza Phylogeny")
    s.add_argument("--qza", default=None, help="arquivo .qza de origem para gravar UUID de proveniência")
    s.add_argument("--formats", default="biom,phyloseq,anndata", help="formatos separados por vírgula: biom,phyloseq,anndata")
    s.add_argument("--outdir", default=None, help="diretório de saída (padrão: <workspace>/exports/<prefix>)")
    s.add_argument("--samples-as-rows", action="store_true")
    s.add_argument("--prefix", default="bio_export")
    s.set_defaults(func=cmd_bio_export)

    s = sub.add_parser("bundle", help="empacota o workspace em arquivo ZIP RO-Crate 1.1 com ledger verificado, citações BibTeX e manifesto SHA-256 (sem FASTQs)")
    s.add_argument("--out", default=None, help="caminho de saída do arquivo .zip")
    s.add_argument("--no-report", action="store_true", help="não gerar relatório HTML se ainda não existir")
    s.add_argument("--title", default=None)
    s.add_argument("--description", default=None)
    s.set_defaults(func=cmd_bundle)

    s = sub.add_parser("db-rda", help="ordenação restrita db-RDA / parcial com R2 ajustado e teste de permutação global e marginal")
    s.add_argument("--dist", required=True, help="matriz de distância TSV")
    s.add_argument("--metadata", required=True, help="TSV de metadados das amostras")
    s.add_argument("--constraints", required=True, help="variáveis explicativas separadas por vírgula")
    s.add_argument("--condition", default=None, help="covariáveis condicionantes separadas por vírgula (db-RDA parcial)")
    s.add_argument("--strata", default=None, help="coluna de estrato para permutação restrita")
    s.add_argument("--permutations", type=int, default=999)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--sqrt-dist", action="store_true", help="aplica raiz quadrada na distância (reduz autovalores negativos)")
    s.set_defaults(func=cmd_db_rda)

    s = sub.add_parser("varpart", help="particionamento de variância (db-RDA parcial, R2 ajustado) em 2 ou 3 blocos de variáveis")
    s.add_argument("--dist", required=True, help="matriz de distância TSV")
    s.add_argument("--metadata", required=True)
    s.add_argument("--block", action="append", required=True, help="bloco nome=col1,col2 (repita 2 ou 3 vezes)")
    s.add_argument("--strata-col", default=None)
    s.add_argument("--permutations", type=int, default=999)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--sqrt-dist", action="store_true", help="aplica raiz quadrada na distância (reduz autovalores negativos)")
    s.add_argument("--prefix", default=None)
    s.set_defaults(func=cmd_varpart)

    s = sub.add_parser("procrustes", help="sobreposição de Procrustes (simétrica/assimétrica) e teste de permutação PROTEST")
    s.add_argument("--input-a", required=True)
    s.add_argument("--input-b", required=True)
    s.add_argument("--input-kind", choices=list(choices.PROCRUSTES_INPUT_KINDS), default="auto")
    s.add_argument("--axes", type=int, default=3)
    s.add_argument("--asymmetric", action="store_true")
    s.add_argument("--permutations", type=int, default=999)
    s.add_argument("--metadata", default=None)
    s.add_argument("--strata-col", default=None)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--prefix", default=None)
    s.set_defaults(func=cmd_procrustes)

    s = sub.add_parser("mantel", help="teste de Mantel / Mantel parcial e Procrustes (protest) entre matrizes de distância")
    s.add_argument("--dist-a", required=True, help="primeira matriz de distância TSV")
    s.add_argument("--dist-b", required=True, help="segunda matriz de distância TSV")
    s.add_argument("--control-dist", default=None, help="terceira matriz de distância TSV para Mantel parcial")
    s.add_argument("--method", choices=list(choices.ORDINATION_MANTEL_METHODS), default="spearman")
    s.add_argument("--permutations", type=int, default=999)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--procrustes-axes", type=int, default=3)
    s.set_defaults(func=cmd_mantel)

    s = sub.add_parser("longitudinal", help="análise pareada (Wilcoxon) e longitudinal (Friedman, Kendall W, volatilidade beta)")
    s.add_argument("--metadata", required=True, help="TSV de metadados com sujeito e tempo")
    s.add_argument("--subject-col", required=True, help="coluna de identificador de sujeito")
    s.add_argument("--time-col", required=True, help="coluna de tempo")
    s.add_argument("--time-order", required=True, help="ordem explícita dos tempos separada por vírgula (ex.: T0,T1 ou T0,T1,T2)")
    s.add_argument("--metrics-tsv", default=None, help="TSV de métricas por amostra (ex.: alpha_samples.tsv)")
    s.add_argument("--metrics-cols", default=None, help="colunas numéricas separadas por vírgula para testar")
    s.add_argument("--table", default=None, help="tabela de contagens de features (transformada em CLR)")
    s.add_argument("--dist", default=None, help="matriz de distância TSV para volatilidade beta intra-sujeito")
    s.add_argument("--group-col", default=None, help="coluna de grupo para comparar deltas/slopes/volatilidade")
    s.add_argument("--min-prevalence", type=float, default=0.0)
    s.add_argument("--pseudocount", type=float, default=1.0)
    s.add_argument("--alpha", type=float, default=0.05)
    s.add_argument("--samples-as-rows", action="store_true")
    s.set_defaults(func=cmd_longitudinal)

    s = sub.add_parser("decontam-py", help="auditoria de contaminantes em Python puro (Davis et al. frequência, prevalência, combinado e perfil de brancos)")
    s.add_argument("--table", required=True, help="tabela de contagens TSV/CSV, BIOM ou .qza")
    s.add_argument("--metadata", required=True, help="TSV de metadados das amostras")
    s.add_argument("--method", choices=list(choices.DECONTAM_PY_METHODS), default="auto")
    s.add_argument("--sample-col", default=None)
    s.add_argument("--neg-col", default=None, help="coluna que identifica controles negativos")
    s.add_argument("--neg-value", default=None, help="valor(es) de controle negativo separados por vírgula (ex.: blank,control)")
    s.add_argument("--conc-col", default=None, help="coluna numérica (> 0) de concentração de DNA")
    s.add_argument("--batch-col", default=None, help="coluna de lote/corrida de extração")
    s.add_argument("--batch-combine", choices=list(choices.DECONTAM_PY_BATCH_COMBINE_MODES), default="minimum")
    s.add_argument("--threshold", type=float, default=None, help="limiar estrito p < threshold (padrão 0.1 ou 0.5 com --not-contaminant)")
    s.add_argument("--threshold-freq", type=float, default=None)
    s.add_argument("--threshold-prev", type=float, default=None)
    s.add_argument("--not-contaminant", action="store_true", help="modo isNotContaminant para baixa biomassa")
    s.add_argument("--no-normalize", action="store_true", help="não normalizar contagens em frequências relativas")
    s.add_argument("--prev-test", choices=list(choices.DECONTAM_PY_PREV_TEST_MODES), default="decontam_auto")
    s.add_argument("--drop-controls", action="store_true", help="omitir colunas de controles negativos da tabela limpa")
    s.add_argument("--samples-as-rows", action="store_true")
    s.add_argument("--prefix", default="decontam_py")
    s.set_defaults(func=cmd_decontam_py)

    s = sub.add_parser("collapse-taxa", help="agrega tabela de abundância por nível taxonômico rastreando massa não classificada")
    s.add_argument("--table", required=True, help="tabela de contagens TSV/CSV, BIOM ou .qza")
    s.add_argument("--taxonomy", required=True, help="tabela de taxonomia QIIME 2/DADA2 TSV ou .qza")
    s.add_argument("--rank", default="genus", help="nível alvo: domain/kingdom, phylum, class, order, family, genus, species")
    s.add_argument("--unclassified-mode", choices=list(choices.COLLAPSE_TAXA_UNCLASSIFIED_MODES), default="ancestor")
    s.add_argument("--label-mode", choices=list(choices.COLLAPSE_TAXA_LABEL_MODES), default="lineage")
    s.add_argument("--harmonize", choices=list(choices.TAXONOMY_SCHEMES), default="none")
    s.add_argument("--synonyms", default=None, help="TSV opcional de sinônimos (rank, source_name, target_name)")
    s.add_argument("--samples-as-rows", action="store_true")
    s.add_argument("--prefix", default=None)
    s.set_defaults(func=cmd_collapse_taxa)

    s = sub.add_parser("profile-table", help="junta os relatórios do Kraken2, do Bracken ou do MetaPhlAn, um por amostra, em uma tabela de um nível só")
    s.add_argument("--run", action="append", default=None, metavar="CORRIDA",
                   help="usa os relatórios de uma corrida do nf-core/taxprofiler, sem informar arquivos; pode repetir")
    s.add_argument("--db", default=None, help="com --run, nome do banco em databases.csv, ou programa/banco (ex.: kraken2/meubanco)")
    s.add_argument("reports", nargs="*", metavar="RELATÓRIO", help="relatórios do Kraken2 ou do Bracken, tabelas do Bracken ou perfis do MetaPhlAn (também .gz)")
    s.add_argument("--rank", required=True, choices=list(choices.TAXONOMY_RANKS), help="nível da tabela")
    s.add_argument("--suffix", default=None,
                   help="fim do nome dos arquivos que não faz parte do nome da amostra (ex.: _db1.kraken2.report.txt)")
    s.add_argument("--prefix", default=None)
    s.set_defaults(func=cmd_profile_table)

    s = sub.add_parser("plasmids", help="junta os contigs de plasmídeo de cada amostra em uma tabela (geNomad do nf-core/mag, ou minimap2 contra um banco)")
    s.add_argument("--run", default=None, metavar="CORRIDA",
                   help="usa as tabelas do geNomad de uma corrida do nf-core/mag, sem informar arquivos")
    s.add_argument("--assembler", default=None, help="com --run, montador dos contigs, quando há mais de um (ex.: MEGAHIT)")
    s.add_argument("tables", nargs="*", metavar="TABELA",
                   help="tabelas *_plasmid_summary.tsv do geNomad, ou arquivos .paf do minimap2, um por amostra (também .gz)")
    s.add_argument("--suffix", default=None, help="fim do nome dos arquivos que não faz parte do nome da amostra")
    s.add_argument("--min-coverage", type=float, default=None,
                   help="com .paf: menor parte do plasmídeo do banco com bases iguais às do contig, de 0 a 1")
    s.add_argument("--min-mapq", type=int, default=None, help="com .paf: menor qualidade do alinhamento (coluna 12)")
    s.add_argument("--gff", default=None, help="com .paf: anotação do banco de plasmídeos, para listar os genes dos plasmídeos achados")
    s.add_argument("--prefix", default=None)
    s.set_defaults(func=cmd_plasmids)

    s = sub.add_parser("core-microbiome", help="grade prevalência-detecção do microbioma core, core por grupo e modelo neutro de Sloan")
    s.add_argument("--table", required=True, help="tabela de contagens TSV/CSV, BIOM ou .qza")
    s.add_argument("--prevalences", default="0.5,0.7,0.8,0.9,1.0", help="grade de prevalências (>=) separadas por vírgula")
    s.add_argument("--detections", default="0.0,0.0001,0.001,0.01", help="grade de detecções de abundância relativa separadas por vírgula")
    s.add_argument("--core-prevalence", type=float, default=0.8)
    s.add_argument("--core-detection", type=float, default=0.001)
    s.add_argument("--metadata", default=None, help="metadados opcionais para estratificação por grupo")
    s.add_argument("--group-col", default=None, help="coluna de grupo para core compartilhado e exclusivo")
    s.add_argument("--sample-col", default=None)
    s.add_argument("--bootstraps", type=int, default=0, help="réplicas bootstrap determinísticas para IC 95%% de m e R2")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--samples-as-rows", action="store_true")
    s.add_argument("--prefix", default="core_microbiome")
    s.set_defaults(func=cmd_core_microbiome)

    s = sub.add_parser("batch-audit", help="diagnóstico de efeito de lote/estudo em CLR (R2, eta2 por PC/táxon, silhueta, kBET) e auditoria de ajuste antes/depois")
    s.add_argument("--table", required=True, help="tabela de contagens TSV/CSV, BIOM ou .qza")
    s.add_argument("--metadata", required=True, help="TSV de metadados das amostras")
    s.add_argument("--batch-col", required=True, help="coluna de lote ou estudo")
    s.add_argument("--target-col", default=None, help="coluna biológica alvo para comparar variância e confundimento")
    s.add_argument("--sample-col", default=None)
    s.add_argument("--min-prevalence", type=float, default=0.1)
    s.add_argument("--pseudocount", type=float, default=0.5)
    s.add_argument("--zero-method", choices=list(choices.COMPOSITIONAL_ZERO_METHODS), default="pseudocount")
    s.add_argument("--adjust", choices=list(choices.BATCH_AUDIT_ADJUST_MODES), default="none")
    s.add_argument("--k-neighbors", type=int, default=None, help="vizinhos k para teste local estilo kBET")
    s.add_argument("--permutations", type=int, default=199)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--samples-as-rows", action="store_true")
    s.add_argument("--prefix", default="batch_audit")
    s.set_defaults(func=cmd_batch_audit)

    s = sub.add_parser("community-types", help="agrupamento de tipos comunitários / enterótipos (PAM, Ward, UPGMA) com silhueta, CH, DB, Prediction Strength e estabilidade bootstrap")
    s.add_argument("--table", default=None, help="tabela de contagens TSV/CSV, BIOM ou .qza")
    s.add_argument("--dist", default=None, help="matriz de distância TSV pré-computada (alternativa a --table)")
    s.add_argument("--metric", choices=list(choices.COMMUNITY_TYPES_METRICS), default="jsd")
    s.add_argument("--method", choices=list(choices.COMMUNITY_TYPES_METHODS), default="pam")
    s.add_argument("--k-range", default="2..5", help="faixa ou lista declarada de k (ex.: 2..5 ou 2,3,4)")
    s.add_argument("--pseudocount", type=float, default=0.5)
    s.add_argument("--bootstraps", type=int, default=30)
    s.add_argument("--ps-splits", type=int, default=10, help="divisões aleatórias para Prediction Strength")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--metadata", default=None, help="metadados opcionais para associação com grupos")
    s.add_argument("--group-col", default=None, help="coluna de grupo nos metadados")
    s.add_argument("--sample-col", default=None)
    s.add_argument("--samples-as-rows", action="store_true")
    s.add_argument("--prefix", default="community_types")
    s.set_defaults(func=cmd_community_types)

    s = sub.add_parser("biomarker-eval", help="avalia predições binárias out-of-fold (ROC-AUC DeLong/bootstrap, PR-AUC, Brier, ECE, matriz de confusão e LOPO por estudo)")
    s.add_argument("--predictions", required=True, help="TSV de predições out-of-fold")
    s.add_argument("--y-true-col", default="y_true")
    s.add_argument("--y-prob-col", default="y_prob")
    s.add_argument("--positive-label", default=None, help="rótulo textual da classe positiva (se y_true não for 0/1)")
    s.add_argument("--study-col", default=None, help="coluna de estudo/fold para desagregação LOPO")
    s.add_argument("--cutoffs", default="0.25,0.5,0.75", help="pontos de corte de probabilidade separados por vírgula")
    s.add_argument("--n-bins", type=int, default=10)
    s.add_argument("--bootstraps", type=int, default=200)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--prefix", default="biomarker_eval")
    s.set_defaults(func=cmd_biomarker_eval)

    s = sub.add_parser("pathway-enrich", help="enriquecimento funcional ORA (hipergeométrico) e por ranqueamento (Mann-Whitney / rank-biserial) sobre vias KEGG/GMT/TSV")
    s.add_argument("--stats", required=True, help="TSV com estatísticas por feature (ex.: saída de diff-abund ou tabela de KOs)")
    s.add_argument("--mode", choices=list(choices.PATHWAY_ENRICH_ENRICH_MODES), default="both")
    s.add_argument("--feature-col", default=None)
    s.add_argument("--score-col", default=None)
    s.add_argument("--q-col", default=None)
    s.add_argument("--q-threshold", type=float, default=0.05)
    s.add_argument("--min-abs-score", type=float, default=0.0)
    s.add_argument("--library", default="all_builtin", help="biblioteca KEGG embutida (kegg_nitrogen, kegg_sulfur, kegg_carbon, kegg_scfa, kegg_plastic_degradation, all_builtin ou none)")
    s.add_argument("--gmt", default=None, help="arquivo .gmt opcional de conjuntos de genes")
    s.add_argument("--gene-sets", default=None, help="TSV opcional com colunas pathway_id, pathway_name, feature_id")
    s.add_argument("--min-set-size", type=int, default=2)
    s.add_argument("--prefix", default="pathway_enrich")
    s.set_defaults(func=cmd_pathway_enrich)

    s = sub.add_parser("assembly", help="modelos nulos de montagem ecológica (Raup-Crick Bray-Curtis RC_bray e betaNTI filogenético com semente fixa)")
    s.add_argument("--table", required=True, help="tabela de contagens TSV/CSV, BIOM ou .qza")
    s.add_argument("--tree", default=None, help="árvore Newick (.nwk) ou .qza Phylogeny opcional para betaNTI")
    s.add_argument("--metadata", default=None, help="metadados opcionais para estratificar pares intra/inter-grupo")
    s.add_argument("--group-col", default=None)
    s.add_argument("--sample-col", default=None)
    s.add_argument("--null-reps", type=int, default=99, help="número de réplicas do modelo nulo (>= 9)")
    s.add_argument("--beta-nti-cutoff", type=float, default=2.0)
    s.add_argument("--rc-cutoff", type=float, default=0.95)
    s.add_argument("--prune-missing", action="store_true", help="podar features ausentes da árvore ao calcular betaNTI")
    s.add_argument("--midpoint-root", action="store_true", help="enraíza pelo ponto médio se a árvore estiver não enraizada")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--samples-as-rows", action="store_true")
    s.add_argument("--prefix", default="assembly")
    s.set_defaults(func=cmd_assembly)

    s = sub.add_parser("workspace-compare", help="compara dois ou mais workspaces em modo estritamente só de leitura (sem mesclar ledgers)")
    s.add_argument("workspaces", nargs="+", help="caminhos dos workspaces a comparar (mínimo 2)")
    s.add_argument("--out", default=None, help="pasta externa opcional para gravar JSON, TSV e HTML de comparação")
    s.add_argument("--no-verify", action="store_true", help="pular verificação completa da cadeia de hashes do ledger")
    s.add_argument("--title", default=None, help="título opcional do relatório comparativo")
    s.add_argument("--json", action="store_true", help="imprime saída completa em JSON")
    s.set_defaults(func=cmd_workspace_compare)

    s = sub.add_parser("sensitivity", help="matriz de sensibilidade composicional (prevalência x pseudo-contagem) e de profundidade de rarefação")
    s.add_argument("--table", required=True, help="tabela de contagens TSV/CSV, BIOM ou .qza")
    s.add_argument("--metadata", required=True, help="TSV de metadados das amostras")
    s.add_argument("--group-col", required=True, help="coluna de grupo nos metadados")
    s.add_argument("--prevalences", default="0.0,0.05,0.1,0.2", help="cortes de prevalência (>=) separados por vírgula")
    s.add_argument("--pseudocounts", default="0.1,0.5,1.0", help="pseudo-contagens CLR separadas por vírgula")
    s.add_argument("--depths", default=None, help="profundidades de rarefação opcionais separadas por vírgula")
    s.add_argument("--strata-col", default=None, help="coluna de estrato opcional para permutações PERMANOVA")
    s.add_argument("--da-method", choices=list(choices.SENSITIVITY_DA_METHODS), default="clr_mw")
    s.add_argument("--da-top-k", type=int, default=20)
    s.add_argument("--da-alpha", type=float, default=0.05)
    s.add_argument("--permutations", type=int, default=199)
    s.add_argument("--rarefaction-iterations", type=int, default=5)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--samples-as-rows", action="store_true")
    s.add_argument("--prefix", default="sensitivity")
    s.set_defaults(func=cmd_sensitivity)

    s = sub.add_parser("niche-audit", help="partição beta de Baselga (turnover vs aninhamento), largura de nicho de Levins, sobreposição Pianka/Schoener e redundância funcional")
    s.add_argument("--table", required=True, help="tabela de contagens TSV/CSV, BIOM ou .qza")
    s.add_argument("--metadata", default=None, help="TSV de metadados opcional")
    s.add_argument("--group-col", default=None, help="coluna de grupo para partição intra/inter-grupo e nicho por habitat")
    s.add_argument("--functional-table", default=None, help="tabela funcional opcional (KO/EC/via) para redundância funcional")
    s.add_argument("--max-overlap-taxa", type=int, default=50)
    s.add_argument("--top-pairs", type=int, default=30)
    s.add_argument("--multisite-n", type=int, default=5, help="tamanho fixo da subamostra multi-sítio de Baselga")
    s.add_argument("--multisite-draws", type=int, default=25)
    s.add_argument("--permutations", type=int, default=199)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--samples-as-rows", action="store_true")
    s.add_argument("--prefix", default="niche_audit")
    s.set_defaults(func=cmd_niche_audit)

    s = sub.add_parser("env-gradient", help="BIOENV (melhores subconjuntos ambientais) e correlograma de Mantel por classes de distância com Holm/BH")
    s.add_argument("--dist", required=True, help="matriz de distância comunitária TSV")
    s.add_argument("--metadata", required=True, help="TSV de metadados com variáveis numéricas")
    s.add_argument("--env-cols", required=True, help="colunas ambientais numéricas separadas por vírgula")
    s.add_argument("--spatial-cols", default=None, help="par opcional de coordenadas (ex.: lat,lon ou x,y) para o correlograma")
    s.add_argument("--spatial-metric", choices=list(choices.ENV_GRADIENT_SPATIAL_METRICS), default="haversine")
    s.add_argument("--method", choices=list(choices.ENV_GRADIENT_CORR_METHODS), default="spearman")
    s.add_argument("--n-classes", type=int, default=0, help="número de classes de distância (0 = regra de Sturges)")
    s.add_argument("--binning", choices=list(choices.ENV_GRADIENT_BINNING_MODES), default="equal_width")
    s.add_argument("--max-subset-size", type=int, default=4)
    s.add_argument("--permutations", type=int, default=199)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--prefix", default="env_gradient")
    s.set_defaults(func=cmd_env_gradient)

    s = sub.add_parser("outlier-audit", help="diagnóstico multivariado de outliers e alavancagem composicional (Aitchison, PCA hat-matrix, Mahalanobis e limites Tukey/MAD)")
    s.add_argument("--table", required=True, help="tabela de contagens TSV/CSV, BIOM ou .qza")
    s.add_argument("--taxonomy", default=None, help="tabela de taxonomia opcional para calcular fração não classificada")
    s.add_argument("--metadata", default=None, help="TSV de metadados opcional")
    s.add_argument("--group-col", default=None, help="coluna de grupo opcional para distância intra-grupo")
    s.add_argument("--min-prevalence", type=float, default=0.0)
    s.add_argument("--pseudocount", type=float, default=0.5)
    s.add_argument("--pcs", type=int, default=5, help="número de componentes CLR para Mahalanobis e alavancagem")
    s.add_argument("--iqr-k", type=float, default=1.5)
    s.add_argument("--mad-z", type=float, default=3.5)
    s.add_argument("--mahalanobis-alpha", type=float, default=0.01)
    s.add_argument("--samples-as-rows", action="store_true")
    s.add_argument("--prefix", default="outlier_audit")
    s.set_defaults(func=cmd_outlier_audit)

    s = sub.add_parser("source-track", help="rastreamento microbiano de fontes (EM convexo sobre fontes declaradas + fração Unknown e IC 95%% bootstrap)")
    s.add_argument("--table", required=True, help="tabela de contagens TSV/CSV, BIOM ou .qza")
    s.add_argument("--metadata", required=True, help="TSV de metadados com papel source/sink e ambiente")
    s.add_argument("--role-col", default="SourceSink", help="coluna que distingue source de sink")
    s.add_argument("--env-col", default="Env", help="coluna com o nome do ambiente de fonte")
    s.add_argument("--source-value", default="source")
    s.add_argument("--sink-value", default="sink")
    s.add_argument("--source-smoothing", type=float, default=1e-6)
    s.add_argument("--max-iter", type=int, default=10_000)
    s.add_argument("--tol", type=float, default=1e-7)
    s.add_argument("--bootstraps", type=int, default=50)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--samples-as-rows", action="store_true")
    s.add_argument("--prefix", default="source_track")
    s.set_defaults(func=cmd_source_track)

    s = sub.add_parser("temporal-dynamics", help="dinâmica temporal: decaimento por defasagem, turnover lag-1, resiliência pós-perturbação e lei de potência de Taylor")
    s.add_argument("--table", required=True, help="tabela de contagens TSV/CSV, BIOM ou .qza")
    s.add_argument("--metadata", required=True, help="TSV de metadados com coluna de tempo numérica")
    s.add_argument("--time-col", required=True, help="coluna numérica de tempo")
    s.add_argument("--subject-col", default=None, help="coluna de sujeito opcional para trajetórias pareadas")
    s.add_argument("--group-col", default=None, help="coluna de grupo opcional para comparar resiliência")
    s.add_argument("--perturbation-time", type=float, default=None, help="instante numérico da perturbação para calcular resistência e recuperação")
    s.add_argument("--metric", choices=list(choices.TEMPORAL_METRICS), default="braycurtis")
    s.add_argument("--pseudocount", type=float, default=0.5)
    s.add_argument("--permutations", type=int, default=199)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--samples-as-rows", action="store_true")
    s.add_argument("--prefix", default="temporal_dynamics")
    s.set_defaults(func=cmd_temporal_dynamics)

    s = sub.add_parser("folds", help="gera folds leave-one-project-out determinísticos")
    s.add_argument("--metadata", required=True)
    s.add_argument("--study-col", default="study")
    s.add_argument("--target-col", default="diagnosis")
    s.set_defaults(func=cmd_folds)

    s = sub.add_parser("train", help="registra Random Forest, t-SNE e SHAP no MLflow via config/ml.yaml")
    s.add_argument("--metadata", required=True)
    s.add_argument("--config")
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("verify", help="confere a cadeia de hashes do ledger")
    s.set_defaults(func=cmd_verify)

    s = sub.add_parser("show", help="mostra dados em JSON (o mesmo que o MCP devolve)")
    s.add_argument(
        "what",
        choices=[
            "workspace",
            "run",
            "metrics",
            "inventory",
            "ledger",
            "errors",
            "reconciliation",
            "fetch-manifest",
            "process-events",
            "between",
            "bioinfo-catalog",
            "permdisp",
            "primers",
            "qc-profile",
            "metadata-validation",
            "confounders",
            "taxonomy-check",
            "region-compat",
            "refdb",
            "clr",
            "alpha",
            "alpha-lmm",
            "rarefaction-curve",
            "richness-extrap",
            "beta",
            "diff-abund",
            "aldex",
            "maaslin",
            "diff-prevalence",
            "da-consensus",
            "indval",
            "cooccurrence",
            "cooccurrence-compare",
            "functional",
            "mags",
            "asv-search",
            "ml-audit",
            "meta-effect",
            "power",
            "phylo",
            "seq-qc",
            "mixs-export",
            "metadata-reconcile",
            "bio-export",
            "bundle",
            "doctor",
            "db-rda",
            "varpart",
            "procrustes",
            "mantel",
            "longitudinal",
            "decontam-py",
            "collapse-taxa",
            "profile-table",
            "plasmids",
            "core-microbiome",
            "batch-audit",
            "community-types",
            "biomarker-eval",
            "pathway-enrich",
            "assembly",
            "sensitivity",
            "niche-audit",
            "env-gradient",
            "outlier-audit",
            "source-track",
            "temporal-dynamics",
            "figure",
            "submission-prep",
            "submission-verify",
            "biom-convert",
            "qza-export",
            "export-r-script",
            "folds",
        ],
    )
    s.add_argument("arg", nargs="?")
    s.set_defaults(func=cmd_show)

    def _add_figure_style_args(
        fp: argparse.ArgumentParser,
        *,
        default_width: float | None = 7.2,
        default_height: float = 5.0,
        default_font_size: float = 9.0,
    ) -> None:
        fp.add_argument("--title", default=None)
        fp.add_argument("--palette", choices=list(choices.FIGURES_PALETTES), default="okabe_ito")
        fp.add_argument("--format", choices=list(choices.FIGURES_FORMATS), default="both")
        fp.add_argument("--width", type=float, default=default_width)
        fp.add_argument("--height", type=float, default=default_height)
        fp.add_argument("--dpi", type=int, default=300)
        fp.add_argument("--font-size", type=float, default=default_font_size)
        fp.add_argument("--seed", type=int, default=42)
        fp.add_argument("--prefix", default=None)

    sf = sub.add_parser(
        "figure",
        help="gera figuras determinísticas de publicação em SVG e PNG com manifesto SHA-256 e evento no ledger",
    )
    fsub = sf.add_subparsers(dest="figure_cmd", required=True)

    fp = fsub.add_parser("pcoa", help="ordenação PCoA 2D com centroides, elipses de confiança e variância explicada")
    fp.add_argument("--dist", default=None)
    fp.add_argument("--pcoa", default=None)
    fp.add_argument("--beta-json", default=None)
    fp.add_argument("--metadata", default=None)
    fp.add_argument("--group-col", default=None)
    fp.add_argument("--shape-col", default=None)
    fp.add_argument("--axes", default="1,2")
    fp.add_argument("--ellipse-level", type=float, default=0.95)
    fp.add_argument("--no-ellipse", action="store_true")
    fp.add_argument("--metric-label", default=None)
    _add_figure_style_args(fp, default_width=7.2, default_height=5.2)
    fp.set_defaults(func=cmd_figure_pcoa)

    fp = fsub.add_parser("rarefaction", help="curvas de rarefação com bandas de incerteza e marcadores de profundidade")
    fp.add_argument("--rarefaction", default=None)
    fp.add_argument("--metric", choices=list(choices.FIGURES_RAREFACTION_METRICS), default="observed")
    fp.add_argument("--metadata", default=None)
    fp.add_argument("--group-col", default=None)
    fp.add_argument("--ci-mode", choices=list(choices.FIGURES_CI_MODES), default="ci95")
    fp.add_argument("--depth-markers", default=None)
    _add_figure_style_args(fp, default_width=7.4, default_height=4.8)
    fp.set_defaults(func=cmd_figure_rarefaction)

    fp = fsub.add_parser("taxa-bar", help="barras empilhadas de abundância relativa (top-N táxons + Other)")
    fp.add_argument("--table", required=True)
    fp.add_argument("--taxonomy", default=None)
    fp.add_argument("--rank", choices=list(choices.TAXONOMY_RANKS), default="genus")
    fp.add_argument("--metadata", default=None)
    fp.add_argument("--group-col", default=None)
    fp.add_argument("--group-mean", action="store_true")
    fp.add_argument("--top-n", type=int, default=10)
    fp.add_argument("--samples-as-rows", action="store_true")
    _add_figure_style_args(fp, default_width=8.4, default_height=4.8)
    fp.set_defaults(func=cmd_figure_taxa_bar)

    fp = fsub.add_parser("volcano", help="gráficos Volcano e MA a partir de resultados de diff-abund, aldex, maaslin ou da-consensus")
    fp.add_argument("--results", required=True)
    fp.add_argument(
        "--term", default=None,
        help="qual teste desenhar quando a tabela tem vários por feature (ex.: diagnosis, diagnosis:CIN1 ou o contraste)",
    )
    fp.add_argument("--feature-col", default=None)
    fp.add_argument("--effect-col", default=None)
    fp.add_argument("--q-col", default=None)
    fp.add_argument("--abundance-col", default=None)
    fp.add_argument("--mode", choices=list(choices.FIGURES_VOLCANO_MODES), default="auto")
    fp.add_argument("--alpha", type=float, default=0.05)
    fp.add_argument("--effect-cutoff", type=float, default=1.0)
    fp.add_argument("--label-top", type=int, default=10)
    _add_figure_style_args(fp, default_width=None, default_height=5.0)
    fp.set_defaults(func=cmd_figure_volcano)

    fp = fsub.add_parser("heatmap", help="heatmap hierárquico de features CLR com dendrogramas e faixas de metadados")
    fp.add_argument("--table", required=True)
    fp.add_argument("--metadata", default=None)
    fp.add_argument("--annot-cols", default=None)
    fp.add_argument("--top-n", type=int, default=30)
    fp.add_argument("--features", default=None)
    fp.add_argument("--already-transformed", action="store_true")
    fp.add_argument("--pseudocount", type=float, default=0.5)
    fp.add_argument("--scale", choices=list(choices.FIGURES_HEATMAP_SCALES), default="row")
    fp.add_argument("--linkage", choices=list(choices.FIGURES_HEATMAP_LINKAGES), default="average")
    fp.add_argument("--no-cluster-rows", action="store_true")
    fp.add_argument("--no-cluster-cols", action="store_true")
    fp.add_argument("--samples-as-rows", action="store_true")
    _add_figure_style_args(fp, default_width=8.6, default_height=7.0, default_font_size=8.5)
    fp.set_defaults(func=cmd_figure_heatmap)

    fp = fsub.add_parser("network", help="rede de coocorrência com arestas positivas/negativas, grau e comunidades")
    fp.add_argument("--edges", default=None)
    fp.add_argument("--nodes", default=None)
    fp.add_argument("--layout", choices=list(choices.FIGURES_NETWORK_LAYOUTS), default="spring")
    fp.add_argument("--max-nodes", type=int, default=60)
    fp.add_argument("--min-abs-corr", type=float, default=0.0)
    fp.add_argument("--label-top", type=int, default=12)
    _add_figure_style_args(fp, default_width=7.6, default_height=6.2)
    fp.set_defaults(func=cmd_figure_network)

    fp = fsub.add_parser("richness", help="curvas de interpolação/extrapolação Hill (q=0,1,2) e acumulação de espécies")
    fp.add_argument("--hill-curve", default=None)
    fp.add_argument("--accumulation", default=None)
    fp.add_argument("--samples-table", default=None)
    _add_figure_style_args(fp, default_width=None, default_height=4.8)
    fp.set_defaults(func=cmd_figure_richness)

    s = sub.add_parser(
        "submission-prep",
        help="prepara kit local ENA Webin / NCBI SRA com checksums MD5/SHA-256 e validação MIxS/BioSample (nunca submete)",
    )
    s.add_argument("--metadata", required=True)
    s.add_argument("--fastq-dir", default=None)
    s.add_argument("--portal", choices=list(choices.SUBMISSION_PORTALS), default="both")
    s.add_argument("--package", choices=list(choices.SUBMISSION_PACKAGE_NAMES), default="mimarks-survey")
    s.add_argument("--layout", choices=list(choices.SUBMISSION_LAYOUTS), default="paired")
    s.add_argument("--study-accession", default="")
    s.add_argument("--organism", default=None)
    s.add_argument("--platform", default="ILLUMINA")
    s.add_argument("--instrument", default="")
    s.add_argument("--library-strategy", default="AMPLICON")
    s.add_argument("--library-source", default="METAGENOMIC")
    s.add_argument("--library-selection", default="PCR")
    s.add_argument("--out-dir", default=None)
    s.add_argument("--prefix", default=None)
    s.set_defaults(func=cmd_submission_prep)

    s = sub.add_parser(
        "submission-verify",
        help="revalida SHA-256 dos TSVs, MD5/SHA-256 e integridade gzip dos FASTQ de um kit preparado",
    )
    s.add_argument("--manifest", default=None)
    s.add_argument("--fastq-dir", default=None)
    s.add_argument("--no-check-gzip", action="store_true")
    s.add_argument("--prefix", default=None)
    s.set_defaults(func=cmd_submission_verify)

    s = sub.add_parser(
        "biom-convert",
        help="converte tabelas de features entre TSV, BIOM JSON (v1) e BIOM HDF5 (v2.1) com metadados e SHA-256",
    )
    s.add_argument("--input", required=True)
    s.add_argument("--to-format", choices=list(choices.INTEROP_BIOM_TARGETS), default="biom-hdf5")
    s.add_argument("--metadata", default=None)
    s.add_argument("--taxonomy", default=None)
    s.add_argument("--out", default=None)
    s.add_argument("--samples-as-rows", action="store_true")
    s.add_argument("--prefix", default=None)
    s.set_defaults(func=cmd_biom_convert)

    s = sub.add_parser(
        "qza-export",
        help="importa ou exporta artefatos QIIME 2 .qza (FeatureTable, Taxonomy, Phylogeny, DistanceMatrix) com proveniência",
    )
    s.add_argument("--input", required=True)
    s.add_argument("--direction", choices=list(choices.INTEROP_QZA_DIRECTIONS), default="to-qza")
    s.add_argument("--semantic-type", choices=list(choices.INTEROP_QZA_TYPES), default=None)
    s.add_argument("--uuid", default=None)
    s.add_argument("--out", default=None)
    s.add_argument("--samples-as-rows", action="store_true")
    s.add_argument("--prefix", default=None)
    s.set_defaults(func=cmd_qza_export)

    s = sub.add_parser(
        "export-r-script",
        help="gera scripts R reprodutíveis (phyloseq, mia, SpiecEasi/NetCoMi, vegan) com verificação SHA-256 e seed",
    )
    s.add_argument("--target", choices=list(choices.INTEROP_R_TARGETS), default="phyloseq")
    s.add_argument("--table", default=None)
    s.add_argument("--metadata", default=None)
    s.add_argument("--taxonomy", default=None)
    s.add_argument("--tree", default=None)
    s.add_argument("--dist", default=None)
    s.add_argument("--group-col", default="diagnosis")
    s.add_argument("--permutations", type=int, default=999)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--out-dir", default=None)
    s.add_argument("--prefix", default=None)
    s.set_defaults(func=cmd_export_r_script)

    s = sub.add_parser("mcp", help="servidor MCP só de leitura, travado neste workspace")
    s.add_argument("--http", action="store_true", help="Streamable HTTP em vez de stdio")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8701)
    s.set_defaults(func=cmd_mcp)

    s = sub.add_parser("serve-all", help="sobe um servidor MCP por workspace listado em ~/.amplisentinel/workspaces.yaml")
    s.add_argument("--config", help="caminho alternativo para workspaces.yaml")
    s.set_defaults(func=cmd_serve_all)

    s = sub.add_parser("launchd", help="gera plist do launchd (macOS) para o servidor MCP ou para o vigia do workspace")
    s.add_argument("--service", choices=["mcp", "watch"], default="mcp",
                   help="o que o macOS inicia junto com a sua sessão: o servidor MCP ou o vigia de pastas")
    s.add_argument("--port", type=int, default=8701)
    s.add_argument("--amplisentinel-bin", default="amplisentinel")
    s.add_argument("--out")
    s.set_defaults(func=cmd_launchd)

    s = sub.add_parser("report", help="gera relatório HTML estático determinístico do workspace")
    s.add_argument("--out")
    s.set_defaults(func=cmd_report)

    s = sub.add_parser("ui", help="painel no navegador em 127.0.0.1: acompanha e roda os comandos deste workspace")
    s.add_argument("--port", type=int, default=8800)
    s.add_argument("--no-browser", action="store_true", help="não abre o navegador automaticamente")
    s.add_argument("--no-listen", action="store_true",
                   help="não inicia o receptor weblog do Nextflow (use se `amplisentinel listen` já estiver rodando)")
    s.add_argument("--no-watch", action="store_true",
                   help="não liga o vigia de pastas junto com o painel")
    s.set_defaults(func=cmd_ui)

    fill_missing_help(p)
    return p


def main(argv: list[str] | None = None) -> int:
    p = build_parser()
    args = p.parse_args(argv)
    bad_number = _first_non_finite_option(args)
    if bad_number is not None:
        print(f"recusado: --{bad_number.replace('_', '-')} precisa ser um número finito", file=sys.stderr)
        return 2
    prefix_value = getattr(args, "prefix", None)
    if isinstance(prefix_value, str):
        try:
            safe_prefix(prefix_value)
        except ValueError as exc:
            print(f"recusado: {exc}", file=sys.stderr)
            return 2
    try:
        code = args.func(args)
        for line in report_match(args, _ws if code == 0 else None):
            print(line, file=sys.stdout if code == 0 else sys.stderr)
        sys.stdout.flush()
        return code
    except BrokenPipeError:
        # the reader stopped reading, as in `amplisentinel steps | head`
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 141  # what a shell shows for SIGPIPE
    except (WorkspaceError, ConfigError, ToolError) as exc:
        print(f"erro: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrompido (Ctrl+C)", file=sys.stderr)
        if args.func is cmd_run and args.denoiser != "deblur":
            print(f"{args.run} continua no estado em que estava; `amplisentinel run {args.run}` "
                  "reaproveita as tarefas já concluídas (-resume)", file=sys.stderr)
        return 130
    except Exception as exc:
        # Safety net for input files read outside the shared loaders: non-UTF-8,
        # empty or malformed TSV. Any other exception propagates unchanged.
        msg = input_file_error_message("arquivo de entrada", exc)
        if msg is None:
            raise
        print(f"recusado: {msg}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
