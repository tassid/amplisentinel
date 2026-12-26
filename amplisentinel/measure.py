"""Stage 5: measure worker reading the outputs of one run with pandas.

`amplisentinel measure <RUN>` extracts neutral numeric metrics from DADA2, cutadapt,
ASV lengths, taxonomy, per-sample depth, and MultiQC `multiqc_data/`, compares
each value strictly against thresholds written by the researcher in
`config/rules.yaml`, writes `.amplisentinel/metrics/<RUN>.json`, and transitions the
run to `MEASURED` (or `BLOCKED` if any rule evaluates to `below` or `above`).
Empty `rules.yaml` produces `no_rule` only and never blocks.

These metrics are for nf-core/ampliseq 3.1.0. For any other pipeline the values
are the number and size of the output files (`output.*`) and every numeric
column of the MultiQC general statistics table (`multiqc.*`).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .common import (
    file_info,
    input_file_error_message,
    log_mlflow_run,
    read_labeled_tsv,
    read_tsv,
    round_value,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .lineage import RANKS, LineageRefused, split_lineage
from .locks import one_command_per_run
from .rules import AMPLISEQ_GROUPS, OPEN_GROUPS, load_rules
from .workspace import Workspace


class MeasureRefused(Exception):
    """Measurement could not run. The run state did not change."""


def _num_series(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="coerce")


def _fasta_lengths(path: Path) -> list[int]:
    lengths: list[int] = []
    cur = 0
    in_seq = False
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise MeasureRefused(input_file_error_message(path, exc)) from None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if in_seq:
                lengths.append(cur)
            cur = 0
            in_seq = True
        else:
            cur += len(line)
    if in_seq:
        lengths.append(cur)
    return lengths


def _is_unassigned(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    text = str(val).strip()
    if not text or text.lower() in {"na", "nan", "none", "unassigned", "unclassified"}:
        return True
    return re_suffix_empty(text)


def re_suffix_empty(text: str) -> bool:
    return len(text) >= 3 and text[1:3] == "__" and len(text) == 3


def _eval_rule(
    metric_key: str, value: float, rules: dict[str, dict[str, Any]]
) -> tuple[str | None, str]:
    group, name = metric_key.split(".", 1)
    grp = rules.get(group) or {}
    if name in grp and name.endswith(("_min", "_max")):
        limit = grp[name]
        if name.endswith("_min"):
            return f"{group}.{name}", ("below" if value < limit else "within")
        return f"{group}.{name}", ("above" if value > limit else "within")

    min_key = f"{name}_min"
    max_key = f"{name}_max"
    has_min = min_key in grp
    has_max = max_key in grp
    if has_min and value < grp[min_key]:
        return f"{group}.{min_key}", "below"
    if has_max and value > grp[max_key]:
        return f"{group}.{max_key}", "above"
    if has_min and has_max:
        return f"{group}.{min_key}, {group}.{max_key}", "within"
    if has_min:
        return f"{group}.{min_key}", "within"
    if has_max:
        return f"{group}.{max_key}", "within"
    return None, "no_rule"


def _add_metric(
    values: dict[str, dict[str, Any]],
    rules: dict[str, dict[str, Any]],
    key: str,
    value: float,
    unit: str,
    source: dict[str, Any],
) -> None:
    rounded = round_value(value)
    rule_ref, result = _eval_rule(key, rounded, rules)
    values[key] = {
        "value": rounded,
        "unit": unit,
        "rule": rule_ref,
        "result": result,
        "source": source,
    }


def _find_taxonomy_file(outdir: Path) -> Path | None:
    dada2_dir = outdir / "dada2"
    if dada2_dir.exists():
        consolidated = sorted(dada2_dir.glob("ASV_tax.consolidated*.tsv"))
        if consolidated:
            return consolidated[0]
        plain = sorted(
            p for p in dada2_dir.glob("ASV_tax*.tsv")
            if "_species" not in p.name
        )
        if plain:
            return plain[0]
        any_tax = sorted(dada2_dir.glob("ASV_tax*.tsv"))
        if any_tax:
            return any_tax[0]
    q_tax = outdir / "qiime2" / "taxonomy" / "taxonomy.tsv"
    if q_tax.exists():
        return q_tax
    return None


def _parse_multiqc(mqc_dir: Path) -> tuple[dict[str, tuple[float, str, dict]], dict[str, dict]]:
    out: dict[str, tuple[float, str, dict]] = {}
    if not mqc_dir.exists():
        return out, {}

    candidates = [
        mqc_dir / "multiqc_general_stats.txt",
        mqc_dir / "multiqc_fastqc.txt",
    ]
    for path in candidates:
        if not path.exists():
            continue
        df = read_tsv(path, MeasureRefused)
        if df.empty:
            continue
        src = {"path": str(path), "sha256": sha256_file(path)}
        col_map = {str(c).lower(): str(c) for c in df.columns}
        for low, orig in col_map.items():
            if low == "total sequences":
                # Only multiqc_fastqc.txt has the count in reads. MultiQC can write
                # the column of the general statistics in millions.
                vals = _num_series(df[orig]).dropna()
                if not vals.empty and "quality.fastqc_total_sequences_mean" not in out:
                    out["quality.fastqc_total_sequences_mean"] = (float(vals.mean()), "reads", src)
            elif "percent_gc" in low or "% gc" in low:
                vals = _num_series(df[orig]).dropna()
                if not vals.empty and "quality.fastqc_percent_gc" not in out:
                    out["quality.fastqc_percent_gc"] = (float(vals.mean()), "%", src)
            elif "avg_sequence_length" in low or "avg sequence length" in low:
                vals = _num_series(df[orig]).dropna()
                if not vals.empty and "quality.fastqc_avg_sequence_length" not in out:
                    out["quality.fastqc_avg_sequence_length"] = (float(vals.mean()), "bp", src)
    return out, {}


def _extract_run_values(
    run: str,
    outdir: Path,
    rules: dict[str, dict[str, Any]],
    notes: list[str] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, int]]:
    """Extract numeric metrics from `runs/<RUN>/results` and compare against `rules`.

    `notes` receives what could not be read, in words.
    """
    notes = [] if notes is None else notes
    if not outdir.exists():
        raise MeasureRefused(f"corrida {run}: pasta de resultados não encontrada: {outdir}")

    dada2_stats_path = outdir / "dada2" / "DADA2_stats.tsv"
    if not dada2_stats_path.exists():
        raise MeasureRefused(f"corrida {run}: arquivo obrigatório não encontrado: {dada2_stats_path}")

    values: dict[str, dict[str, Any]] = {}
    samples: dict[str, dict[str, Any]] = {}

    d_df = read_labeled_tsv(dada2_stats_path, MeasureRefused)
    if d_df.empty or "sample" not in d_df.columns or "DADA2_input" not in d_df.columns:
        raise MeasureRefused(f"corrida {run}: formato inválido em {dada2_stats_path}")
    d_src = {"path": str(dada2_stats_path), "sha256": sha256_file(dada2_stats_path)}

    for col in ("DADA2_input", "filtered", "denoisedF", "denoisedR", "denoisedPairs", "denoised", "merged", "nonchim"):
        if col in d_df.columns:
            d_df[col] = _num_series(d_df[col]).fillna(0)

    for _, row in d_df.iterrows():
        sid = str(row["sample"])
        s_entry = samples.setdefault(sid, {})
        for col in ("DADA2_input", "filtered", "denoisedF", "denoisedR", "denoisedPairs", "denoised", "merged", "nonchim"):
            if col in d_df.columns:
                s_entry[col] = int(row[col])

    total_in = float(d_df["DADA2_input"].sum())
    total_filt = float(d_df["filtered"].sum()) if "filtered" in d_df.columns else 0.0
    total_nonchim = float(d_df["nonchim"].sum()) if "nonchim" in d_df.columns else 0.0
    if total_in > 0:
        _add_metric(values, rules, "dada2.filtered_pct", (total_filt / total_in) * 100.0, "%", d_src)
        _add_metric(values, rules, "dada2.nonchim_pct", (total_nonchim / total_in) * 100.0, "%", d_src)

    if "merged" in d_df.columns:
        total_merged = float(d_df["merged"].sum())
        if total_in > 0:
            _add_metric(values, rules, "dada2.merged_pct", (total_merged / total_in) * 100.0, "%", d_src)
        if total_merged > 0:
            chim_pct = max(0.0, ((total_merged - total_nonchim) / total_merged) * 100.0)
            _add_metric(values, rules, "dada2.chimera_pct", chim_pct, "%", d_src)
    elif "denoised" in d_df.columns:
        total_den = float(d_df["denoised"].sum())
        if total_den > 0:
            chim_pct = max(0.0, ((total_den - total_nonchim) / total_den) * 100.0)
            _add_metric(values, rules, "dada2.chimera_pct", chim_pct, "%", d_src)

    cut_path = outdir / "cutadapt" / "cutadapt_summary.tsv"
    if cut_path.exists():
        c_df = read_labeled_tsv(cut_path, MeasureRefused)
        if not c_df.empty and {"cutadapt_total_processed", "cutadapt_passing_filters"}.issubset(c_df.columns):
            c_src = {"path": str(cut_path), "sha256": sha256_file(cut_path)}
            tot = float(_num_series(c_df["cutadapt_total_processed"]).fillna(0).sum())
            pas = float(_num_series(c_df["cutadapt_passing_filters"]).fillna(0).sum())
            if tot > 0:
                _add_metric(values, rules, "primers.found_pct", (pas / tot) * 100.0, "%", c_src)
            if "sample" in c_df.columns:
                for _, row in c_df.iterrows():
                    sid = str(row["sample"])
                    t_v = _num_series(pd.Series([row["cutadapt_total_processed"]])).iloc[0]
                    p_v = _num_series(pd.Series([row["cutadapt_passing_filters"]])).iloc[0]
                    if pd.notna(t_v) and pd.notna(p_v):
                        samples.setdefault(sid, {})["cutadapt_total_processed"] = int(t_v)
                        samples.setdefault(sid, {})["cutadapt_passing_filters"] = int(p_v)

    asv_table_path = outdir / "dada2" / "ASV_table.tsv"
    depths: list[float] = []
    if asv_table_path.exists():
        a_df = read_tsv(asv_table_path, MeasureRefused)
        depth_src = {"path": str(asv_table_path), "sha256": sha256_file(asv_table_path)}
        sample_cols = [c for c in a_df.columns[1:]]
        for col in sample_cols:
            s_depth = float(_num_series(a_df[col]).fillna(0).sum())
            depths.append(s_depth)
            samples.setdefault(str(col), {})["depth"] = int(s_depth)
    elif "nonchim" in d_df.columns:
        depth_src = d_src
        for _, row in d_df.iterrows():
            s_depth = float(row["nonchim"])
            depths.append(s_depth)
            samples.setdefault(str(row["sample"]), {})["depth"] = int(s_depth)

    if depths:
        depth_s = pd.Series(depths)
        _add_metric(values, rules, "depth.reads_per_sample_min", float(depth_s.min()), "reads", depth_src)
        _add_metric(values, rules, "depth.reads_per_sample_median", float(depth_s.median()), "reads", depth_src)
        _add_metric(values, rules, "depth.reads_per_sample_max", float(depth_s.max()), "reads", depth_src)

    len_dist: dict[str, int] = {}
    len_orig_path = outdir / "asv_length_filter" / "ASV_len_orig.tsv"
    fasta_path = outdir / "dada2" / "ASV_seqs.fasta"
    if len_orig_path.exists():
        l_df = read_tsv(len_orig_path, MeasureRefused)
        l_src = {"path": str(len_orig_path), "sha256": sha256_file(len_orig_path)}
        if not l_df.empty and {"Length", "Counts"}.issubset(l_df.columns):
            lens: list[int] = []
            for _, row in l_df.iterrows():
                ln = int(row["Length"])
                cnt = int(row["Counts"])
                len_dist[str(ln)] = cnt
                lens.extend([ln] * cnt)
            if lens:
                ls = pd.Series(lens)
                _add_metric(values, rules, "asv.count", float(len(lens)), "ASVs", l_src)
                _add_metric(values, rules, "asv.length_min", float(ls.min()), "bp", l_src)
                _add_metric(values, rules, "asv.length_median", float(ls.median()), "bp", l_src)
                _add_metric(values, rules, "asv.length_max", float(ls.max()), "bp", l_src)
    elif fasta_path.exists():
        lens = _fasta_lengths(fasta_path)
        f_src = {"path": str(fasta_path), "sha256": sha256_file(fasta_path)}
        if lens:
            ls = pd.Series(lens)
            for ln, cnt in ls.value_counts().sort_index().items():
                len_dist[str(int(ln))] = int(cnt)
            _add_metric(values, rules, "asv.count", float(len(lens)), "ASVs", f_src)
            _add_metric(values, rules, "asv.length_min", float(ls.min()), "bp", f_src)
            _add_metric(values, rules, "asv.length_median", float(ls.median()), "bp", f_src)
            _add_metric(values, rules, "asv.length_max", float(ls.max()), "bp", f_src)

    tax_path = _find_taxonomy_file(outdir)
    if tax_path is not None:
        t_df = read_tsv(tax_path, MeasureRefused)
        t_src = {"path": str(tax_path), "sha256": sha256_file(tax_path)}
        if not t_df.empty:
            rank_names = ("domain", "kingdom", "phylum", "class", "order", "family", "genus", "species")
            if "Taxon" in t_df.columns:
                try:
                    named = [split_lineage(text)[0] for text in t_df["Taxon"].fillna("").astype(str)]
                except LineageRefused as exc:
                    notes.append(f"métricas taxonomy.* não extraídas de {tax_path}: {exc}")
                    named = []
                for rk in RANKS if named else ():
                    pct = 100.0 * sum(_is_unassigned(row.get(rk)) for row in named) / len(named)
                    _add_metric(values, rules, f"taxonomy.unassigned_{rk}_pct", pct, "%", t_src)
            else:
                low_cols = {str(c).lower(): str(c) for c in t_df.columns}
                for rk in rank_names:
                    if rk in low_cols:
                        pct = float(t_df[low_cols[rk]].apply(_is_unassigned).mean() * 100.0)
                        _add_metric(values, rules, f"taxonomy.unassigned_{rk}_pct", pct, "%", t_src)

    mqc_metrics, _ = _parse_multiqc(outdir / "multiqc" / "multiqc_data")
    for k, (val, unit, src) in mqc_metrics.items():
        _add_metric(values, rules, k, val, unit, src)

    return values, samples, len_dist


def _samples_without_numbers(ws: Workspace, run: str, samples: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """Samples that were sent to nf-core/ampliseq and are not in DADA2_stats.tsv.

    With parameters such as `ignore_failed_filtering` the pipeline leaves a sample out and still ends well.
    """
    sent_path = ws.root / "runs" / run / "ampliseq" / "samplesheet.tsv"
    if not sent_path.is_file():
        return None
    table = read_labeled_tsv(sent_path, MeasureRefused)
    sent = list(dict.fromkeys(table.iloc[:, 0].astype(str)))
    counted = {name for name, entry in samples.items() if "DADA2_input" in entry}
    return {
        "sent": len(sent),
        "without_numbers": [name for name in sent if name not in counted],
        "source": file_info(sent_path),
    }


# MultiQC writes its tables in the format that the pipeline chose: nf-core/mag asks for YAML.
GENERAL_STATS = tuple(f"multiqc_general_stats{suffix}" for suffix in (".txt", ".tsv", ".csv", ".json", ".yaml"))


def _general_stats_tables(files: list[Path]) -> list[Path]:
    """One general statistics table per folder; the same table can be there in more than one format."""
    chosen: dict[Path, Path] = {}
    for path in files:
        if path.name in GENERAL_STATS:
            other = chosen.get(path.parent)
            if other is None or GENERAL_STATS.index(path.name) < GENERAL_STATS.index(other.name):
                chosen[path.parent] = path
    return [chosen[folder] for folder in sorted(chosen)]


def _read_general_stats(path: Path) -> pd.DataFrame:
    """First column with the row names, as text, and one column per statistic."""
    if path.suffix not in (".json", ".yaml"):
        return read_labeled_tsv(path, MeasureRefused, sep="," if path.suffix == ".csv" else "\t")
    try:
        text = path.read_text(encoding="utf-8")
        data = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    except (UnicodeDecodeError, json.JSONDecodeError, yaml.YAMLError) as exc:
        raise MeasureRefused(f"tabela do MultiQC que não pode ser lida: {path}: {exc}") from None
    if not data:
        return pd.DataFrame()
    if not isinstance(data, dict) or not all(isinstance(row, dict) for row in data.values()):
        raise MeasureRefused(f"tabela do MultiQC sem uma linha por amostra: {path}")
    columns = list(dict.fromkeys(column for row in data.values() for column in row))
    rows = [[row.get(c) for c in columns] for row in data.values()]
    return pd.DataFrame([[str(name), *row] for name, row in zip(data, rows)], columns=["Sample", *map(str, columns)])


def _metric_name(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _extract_generic_values(
    run: str,
    outdir: Path,
    rules: dict[str, dict[str, Any]],
    listing_path: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Metrics that exist for any pipeline: output files and MultiQC general statistics.

    `listing_path` receives the list of output files, which is then the source of
    `output.*`. A dry run passes None and writes nothing.
    """
    files = sorted(p for p in outdir.rglob("*") if p.is_file()) if outdir.is_dir() else []
    if not files:
        raise MeasureRefused(f"corrida {run}: nenhum arquivo de resultado em {outdir}")
    sizes = [(p.relative_to(outdir).as_posix(), p.stat().st_size) for p in files]
    source: dict[str, Any] = {"path": str(outdir)}
    if listing_path is not None:
        text = "path\tbytes\n" + "".join(f"{name}\t{size}\n" for name, size in sizes)
        source = {"path": str(listing_path), "sha256": write_text_atomic(listing_path, text)}

    values: dict[str, dict[str, Any]] = {}
    samples: dict[str, dict[str, Any]] = {}
    _add_metric(values, rules, "output.files", float(len(sizes)), "files", source)
    _add_metric(values, rules, "output.bytes", float(sum(size for _, size in sizes)), "bytes", source)

    tables = _general_stats_tables(files)
    for path in tables:
        df = _read_general_stats(path)  # sample 007 is not sample 7
        if df.empty or df.shape[1] < 2:
            continue
        src = {"path": str(path), "sha256": sha256_file(path)}
        # With more than one table the folder is part of the name, so none is hidden.
        prefix = _metric_name(path.parent.relative_to(outdir).as_posix()) + "_" if len(tables) > 1 else ""
        ids = df.iloc[:, 0].astype(str)
        used: set[str] = set()
        for column in df.columns[1:]:
            if df[column].map(lambda cell: isinstance(cell, (bool, np.bool_))).any():
                continue  # True is not the number 1
            numbers = pd.to_numeric(df[column], errors="coerce")
            if numbers.notna().sum() == 0 or numbers.notna().sum() != df[column].notna().sum():
                continue  # text column
            base = name = prefix + _metric_name(str(column))
            suffix = 2
            while name in used:
                name, suffix = f"{base}_{suffix}", suffix + 1
            used.add(name)
            known = numbers.dropna()
            for stat, number in (("min", known.min()), ("median", known.median()), ("max", known.max())):
                if math.isfinite(number):
                    _add_metric(values, rules, f"multiqc.{name}_{stat}", float(number), "", src)
            for sample, number in zip(ids, numbers):
                if pd.notna(number) and math.isfinite(number):
                    samples.setdefault(sample, {})[name] = round_value(number)
    return values, samples


def _rules_without_metric(
    values: dict[str, dict[str, Any]], rules: dict[str, dict[str, Any]], groups: tuple[str, ...]
) -> list[str]:
    """Rules of these groups that no metric of this run answered."""
    refs = [f"{group}.{key}" for group in groups for key in (rules.get(group) or {})]
    return sorted(ref for ref in refs if ref not in values and ref.rsplit("_", 1)[0] not in values)


@one_command_per_run(MeasureRefused)
def measure_run(ws: Workspace, run: str) -> dict[str, Any]:
    """Read the pipeline outputs of `run`, compare against rules.yaml, and record metrics."""
    runs = ws.runs()
    if run not in runs:
        raise MeasureRefused(f"corrida desconhecida neste workspace: {run}")

    current = ws.state.get(run)
    if current == "BLOCKED":
        raise MeasureRefused(
            f"{run} está em BLOCKED; sair de BLOCKED exige `amplisentinel move {run} PROCESSING -j`"
        )
    if current != "PROCESSING":
        raise MeasureRefused(f"{run} está em {current}; measure só roda em PROCESSING")

    rules = load_rules(ws.rules_file)
    outdir = ws.root / "runs" / run / "results"
    pipeline = runs[run].pipeline
    len_dist: dict[str, int] = {}
    notes: list[str] = []
    sent: dict[str, Any] | None = None
    if pipeline.is_ampliseq:
        values, samples, len_dist = _extract_run_values(run, outdir, rules, notes)
        sent = _samples_without_numbers(ws, run, samples)
        unanswered = _rules_without_metric(values, rules, AMPLISEQ_GROUPS)
    else:
        listing_path = ws.metrics_dir / f"{run}_output_files.tsv"
        values, samples = _extract_generic_values(run, outdir, rules, listing_path)
        unanswered = _rules_without_metric(values, rules, OPEN_GROUPS)

    violations = [
        {"metric": k, "value": v["value"], "rule": v["rule"], "result": v["result"], "source": v["source"]}
        for k, v in values.items()
        if v["result"] in {"below", "above"}
    ]
    next_state = "BLOCKED" if violations else "MEASURED"

    metrics_path = ws.metrics_dir / f"{run}.json"
    report = {
        "run": run,
        "pipeline": pipeline.name,
        "generated_at": utc_iso(),
        "rules_source": file_info(ws.rules_file),
        "values": values,
        "samples": samples,
        "samples_sent": sent,
        "asv_length_distribution": len_dist,
        "rules_without_metric": unanswered,
        "not_read": notes,
        "result": next_state,
    }
    m_sha = write_json_atomic(metrics_path, report)

    ws.ledger.append(
        "metrics_recorded",
        {
            "run": run,
            "metrics": {"path": str(metrics_path), "sha256": m_sha},
            "rules_source": report["rules_source"],
            "result": next_state,
            "samples_without_numbers": sent["without_numbers"] if sent else [],
            "violations": violations,
            "rules_without_metric": unanswered,
            "not_read": notes,
        },
    )
    if violations:
        ws.ledger.append(
            "error",
            {"run": run, "stage": "measure", "reason": "regra excedida", "violations": violations},
        )
    ws.state.move(run, next_state)

    numeric_metrics = {k.replace(".", "_"): v["value"] for k, v in values.items()}
    mlflow_info = log_mlflow_run(
        ws,
        run_name=f"{run}-measured",
        params={"run": run, "state": next_state},
        metrics=numeric_metrics,
        tags={
            "run": run,
            "stage": "measure",
            **({"denoiser": "dada2"} if pipeline.is_ampliseq else {"pipeline": pipeline.name}),
        },
        artifacts=[metrics_path],
    )
    return {
        "run": run,
        "state": next_state,
        "metrics_count": len(values),
        "samples_sent": sent,
        "violations": violations,
        "rules_without_metric": unanswered,
        "not_read": notes,
        "metrics": {"path": str(metrics_path), "sha256": m_sha},
        "mlflow": mlflow_info,
    }


def dry_run_measure(
    ws: Workspace,
    run: str,
    *,
    rules_path: Path | None = None,
) -> dict[str, Any]:
    """Re-evaluate a run against `rules.yaml` or a draft rules file without mutating state or ledger."""
    runs = ws.runs()
    if run not in runs:
        raise MeasureRefused(f"corrida desconhecida neste workspace: {run}")

    eff_rules_path = rules_path if rules_path is not None else ws.rules_file
    if rules_path is not None and not eff_rules_path.is_file():
        raise MeasureRefused(f"arquivo de regras não encontrado: {eff_rules_path}")

    rules = load_rules(eff_rules_path)
    current_state = ws.state.get(run)
    recorded_path = ws.metrics_dir / f"{run}.json"

    changes: list[dict[str, Any]] = []
    if recorded_path.is_file():
        rec = json.loads(recorded_path.read_text(encoding="utf-8"))
        raw_values = rec.get("values") or {}
        values: dict[str, dict[str, Any]] = {}
        for k, entry in raw_values.items():
            val = float(entry["value"])
            rule_ref, result = _eval_rule(k, val, rules)
            values[k] = {
                "value": val,
                "unit": entry.get("unit", ""),
                "rule": rule_ref,
                "result": result,
                "source": entry.get("source"),
            }
            prev_res = entry.get("result")
            if prev_res != result:
                changes.append(
                    {
                        "metric": k,
                        "value": val,
                        "previous_result": prev_res,
                        "simulated_result": result,
                        "rule": rule_ref,
                    }
                )
        source_mode = "recorded_metrics"
        metrics_source = file_info(recorded_path)
    else:
        outdir = ws.root / "runs" / run / "results"
        if runs[run].pipeline.is_ampliseq:
            values, _, _ = _extract_run_values(run, outdir, rules)
        else:
            values, _ = _extract_generic_values(run, outdir, rules)
        source_mode = "raw_results"
        metrics_source = {"path": str(outdir), "exists": outdir.exists()}

    violations = [
        {
            "metric": k,
            "value": v["value"],
            "rule": v["rule"],
            "result": v["result"],
            "source": v["source"],
        }
        for k, v in values.items()
        if v["result"] in {"below", "above"}
    ]
    simulated_state = "BLOCKED" if violations else "MEASURED"

    return {
        "dry_run": True,
        "workspace": ws.name,
        "run": run,
        "source_mode": source_mode,
        "metrics_source": metrics_source,
        "rules_source": file_info(eff_rules_path),
        "current_state": current_state,
        "simulated_state": simulated_state,
        "metrics_count": len(values),
        "violations_count": len(violations),
        "violations": violations,
        "changes_vs_recorded": changes,
        "values": values,
    }


def evaluate_bioinfo_rules(
    ws: Workspace,
    *,
    rules_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate opt-in bioinformatics rules (`permdisp`, `alpha`, `mags`, `functional`, `ml_audit`) read-only."""
    eff_rules_path = rules_path if rules_path is not None else ws.rules_file
    if rules_path is not None and not eff_rules_path.is_file():
        raise MeasureRefused(f"arquivo de regras não encontrado: {eff_rules_path}")

    rules = load_rules(eff_rules_path)
    values: dict[str, dict[str, Any]] = {}

    def _load(name: str) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        p = ws.metrics_dir / name
        if not p.is_file():
            return None, {"path": str(p), "exists": False}
        return json.loads(p.read_text(encoding="utf-8")), {"path": str(p), "sha256": sha256_file(p)}

    p_data, p_src = _load("permdisp.json")
    if p_data:
        if p_data.get("p_value") is not None:
            _add_metric(values, rules, "permdisp.p_value", float(p_data["p_value"]), "p", p_src)
        if p_data.get("F_statistic") is not None:
            _add_metric(values, rules, "permdisp.f_statistic", float(p_data["F_statistic"]), "F", p_src)

    a_data, a_src = _load("alpha.json")
    if a_data:
        ms = a_data.get("metrics_summary") or {}
        for m_name in ("observed", "shannon", "simpson"):
            # `alpha` calls it observed_features; config/rules.yaml, observed
            med = (ms.get(m_name) or ms.get(f"{m_name}_features") or {}).get("median")
            if med is not None:
                _add_metric(values, rules, f"alpha.{m_name}_median", float(med), "index", a_src)
        if a_data.get("samples_dropped") is not None:
            _add_metric(values, rules, "alpha.samples_dropped", float(a_data["samples_dropped"]), "samples", a_src)

    m_data, m_src = _load("mags.json")
    if m_data:
        tiers = m_data.get("counts_by_tier") or {}
        high_val = tiers.get("high_quality") if "high_quality" in tiers else tiers.get("high")
        if high_val is not None:
            _add_metric(values, rules, "mags.high_quality", float(high_val), "MAGs", m_src)
        low_val = tiers.get("low_quality") if "low_quality" in tiers else tiers.get("low")
        if low_val is not None:
            _add_metric(values, rules, "mags.low_quality", float(low_val), "MAGs", m_src)
        if m_data.get("completeness_median") is not None:
            _add_metric(values, rules, "mags.completeness_median", float(m_data["completeness_median"]), "%", m_src)
        if m_data.get("contamination_median") is not None:
            _add_metric(values, rules, "mags.contamination_median", float(m_data["contamination_median"]), "%", m_src)

    f_data, f_src = _load("functional_picrust2.json")
    if f_data:
        nsti = f_data.get("weighted_nsti") or {}
        if nsti.get("median") is not None:
            _add_metric(values, rules, "functional.weighted_nsti_median", float(nsti["median"]), "NSTI", f_src)
        above_count: float | None = None
        if nsti.get("samples_above_max_nsti_count") is not None:
            above_count = float(nsti["samples_above_max_nsti_count"])
        elif isinstance(nsti.get("samples_above_max_nsti"), list):
            above_count = float(len(nsti["samples_above_max_nsti"]))
        elif nsti.get("samples_above_max_nsti") is not None:
            above_count = float(nsti["samples_above_max_nsti"])
        if above_count is not None:
            _add_metric(
                values,
                rules,
                "functional.samples_above_max_nsti",
                above_count,
                "samples",
                f_src,
            )

    ml_data, ml_src = _load("ml_audit.json")
    if ml_data:
        for k_src, k_rule in (
            ("sample_leakage_folds", "ml_audit.sample_leakage_folds"),
            ("study_leakage_folds", "ml_audit.study_leakage_folds"),
            ("single_class_test_folds", "ml_audit.single_class_test_folds"),
        ):
            if ml_data.get(k_src) is not None:
                _add_metric(values, rules, k_rule, float(ml_data[k_src]), "folds", ml_src)
        cb = ml_data.get("class_balance") or {}
        min_cls = cb.get("min_class_count")
        if min_cls is None and isinstance(ml_data.get("folds"), list):
            fold_mins = [
                f["test_balance"]["min_class"]
                for f in ml_data["folds"]
                if isinstance(f, dict)
                and isinstance(f.get("test_balance"), dict)
                and f["test_balance"].get("min_class") is not None
            ]
            if fold_mins:
                min_cls = min(fold_mins)
        if min_cls is not None:
            _add_metric(values, rules, "ml_audit.min_class_count", float(min_cls), "samples", ml_src)

    dp_data, dp_src = _load("decontam_py.json")
    if dp_data:
        if dp_data.get("flagged_pct") is not None:
            _add_metric(values, rules, "decontam_py.flagged_pct", float(dp_data["flagged_pct"]), "%", dp_src)
        if dp_data.get("biological_reads_removed_pct_median") is not None:
            _add_metric(
                values,
                rules,
                "decontam_py.biological_reads_removed_pct_median",
                float(dp_data["biological_reads_removed_pct_median"]),
                "%",
                dp_src,
            )
        if isinstance(dp_data.get("zero_total_controls"), list):
            _add_metric(
                values,
                rules,
                "decontam_py.zero_total_controls",
                float(len(dp_data["zero_total_controls"])),
                "controls",
                dp_src,
            )

    ba_data, ba_src = _load("batch_audit.json")
    if ba_data:
        bef = ba_data.get("before") or {}
        r2_b = (bef.get("permanova_batch") or {}).get("R2")
        if r2_b is not None:
            _add_metric(values, rules, "batch_audit.r2_batch", float(r2_b), "R2", ba_src)
        if bef.get("silhouette_batch") is not None:
            _add_metric(values, rules, "batch_audit.silhouette_batch", float(bef["silhouette_batch"]), "score", ba_src)
        kbet_r = (bef.get("kbet_local_mixing") or {}).get("rejection_rate")
        if kbet_r is not None:
            _add_metric(values, rules, "batch_audit.kbet_rejection", float(kbet_r), "rate", ba_src)

    bm_data, bm_src = _load("biomarker_eval.json")
    if bm_data:
        disc = bm_data.get("discrimination") or {}
        cal = bm_data.get("calibration") or {}
        if disc.get("roc_auc") is not None:
            _add_metric(values, rules, "biomarker_eval.roc_auc", float(disc["roc_auc"]), "AUC", bm_src)
        if disc.get("pr_auc") is not None:
            _add_metric(values, rules, "biomarker_eval.pr_auc", float(disc["pr_auc"]), "AUC", bm_src)
        if cal.get("brier_score") is not None:
            _add_metric(values, rules, "biomarker_eval.brier_score", float(cal["brier_score"]), "Brier", bm_src)
        if cal.get("ece") is not None:
            _add_metric(values, rules, "biomarker_eval.ece", float(cal["ece"]), "ECE", bm_src)

    sens_data, sens_src = _load("sensitivity.json")
    if sens_data:
        cs = sens_data.get("compositional_stability") or {}
        r2_rng = (cs.get("permanova_r2") or {}).get("range")
        if r2_rng is not None:
            _add_metric(values, rules, "sensitivity.permanova_r2_range", float(r2_rng), "R2", sens_src)
        j_med = (cs.get("da_top_k_jaccard") or {}).get("median")
        if j_med is not None:
            _add_metric(values, rules, "sensitivity.da_top_k_jaccard_median", float(j_med), "Jaccard", sens_src)

    out_data, out_src = _load("outlier_audit.json")
    if out_data:
        osum = out_data.get("summary") or {}
        if osum.get("samples_exceeding_mahalanobis") is not None:
            _add_metric(
                values, rules, "outlier_audit.samples_exceeding_mahalanobis",
                int(osum["samples_exceeding_mahalanobis"]), "samples", out_src,
            )
        if osum.get("samples_exceeding_2x_leverage") is not None:
            _add_metric(
                values, rules, "outlier_audit.samples_exceeding_2x_leverage",
                int(osum["samples_exceeding_2x_leverage"]), "samples", out_src,
            )
        if osum.get("zero_total_samples_count") is not None:
            _add_metric(
                values, rules, "outlier_audit.zero_total_samples",
                int(osum["zero_total_samples_count"]), "samples", out_src,
            )

    ald_data, ald_src = _load("aldex.json")
    if ald_data and ald_data.get("features_below_alpha") is not None:
        _add_metric(
            values, rules, "aldex.features_below_alpha",
            int(ald_data["features_below_alpha"]), "features", ald_src,
        )

    maa_data, maa_src = _load("maaslin.json")
    if maa_data:
        if maa_data.get("associations_below_alpha") is not None:
            _add_metric(
                values, rules, "maaslin.associations_below_alpha",
                int(maa_data["associations_below_alpha"]), "associations", maa_src,
            )
        if maa_data.get("models_non_converged") is not None:
            _add_metric(
                values, rules, "maaslin.models_non_converged",
                int(maa_data["models_non_converged"]), "models", maa_src,
            )

    vp_data, vp_src = _load("varpart.json")
    if vp_data:
        fm = vp_data.get("full_model") or {}
        if fm.get("r2_adj") is not None:
            _add_metric(
                values, rules, "varpart.total_explained_r2_adj",
                float(fm["r2_adj"]), "R2_adj", vp_src,
            )
        fr = vp_data.get("fractions") or []
        resid_row = next((r for r in fr if isinstance(r, dict) and r.get("kind") == "residual"), None)
        if resid_row is not None and resid_row.get("r2_adj") is not None:
            _add_metric(
                values, rules, "varpart.residual_r2_adj",
                float(resid_row["r2_adj"]), "R2_adj", vp_src,
            )

    pr_data, pr_src = _load("procrustes.json")
    if pr_data:
        if pr_data.get("correlation_r") is not None:
            _add_metric(
                values, rules, "procrustes.correlation_r",
                float(pr_data["correlation_r"]), "r", pr_src,
            )
        if pr_data.get("p_value") is not None:
            _add_metric(
                values, rules, "procrustes.p_value",
                float(pr_data["p_value"]), "p", pr_src,
            )

    re_data, re_src = _load("richness_extrap.json")
    if re_data:
        pooled = re_data.get("pooled") or {}
        if pooled.get("goods_coverage") is not None:
            _add_metric(
                values, rules, "richness_extrap.pooled_goods_coverage",
                float(pooled["goods_coverage"]), "coverage", re_src,
            )
        if pooled.get("chao1") is not None:
            _add_metric(
                values, rules, "richness_extrap.pooled_chao1",
                float(pooled["chao1"]), "features", re_src,
            )

    sp_data, sp_src = _load("submission.json")
    if sp_data:
        ssum = sp_data.get("summary") or {}
        if ssum.get("total_issues_count") is not None:
            _add_metric(
                values, rules, "submission.total_issues_count",
                int(ssum["total_issues_count"]), "issues", sp_src,
            )

    sv_data, sv_src = _load("submission_verify.json")
    if sv_data:
        if sv_data.get("artifact_mismatches") is not None:
            _add_metric(
                values, rules, "submission.artifact_mismatches",
                int(sv_data["artifact_mismatches"]), "files", sv_src,
            )
        if sv_data.get("fastq_checksum_mismatches") is not None:
            _add_metric(
                values, rules, "submission.fastq_checksum_mismatches",
                int(sv_data["fastq_checksum_mismatches"]), "files", sv_src,
            )

    violations = [
        {
            "metric": k,
            "value": v["value"],
            "rule": v["rule"],
            "result": v["result"],
            "source": v["source"],
        }
        for k, v in values.items()
        if v["result"] in {"below", "above"}
    ]
    return {
        "dry_run": True,
        "workspace": ws.name,
        "rules_source": file_info(eff_rules_path),
        "metrics_evaluated": len(values),
        "violations_count": len(violations),
        "violations": violations,
        "values": values,
    }
