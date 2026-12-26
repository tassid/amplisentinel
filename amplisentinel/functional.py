"""Functional annotation, PICRUSt2 NSTI, and AMR/resistome summary bridge.

`amplisentinel functional` parses and audits functional profiles without
modifying source files:
- Mode `picrust2` / `humann`: summarizes feature abundance tables (KO, EC,
  MetaCyc pathways; plain TSV or `.tsv.gz`), optional `weighted_nsti.tsv[.gz]`
  (with optional Kruskal-Wallis test of NSTI across metadata groups), and
  targeted gene panels (built-in `nitrogen_cycle` or researcher-provided
  `--gene-list` TSV).
  In mode `humann` the table can come in one file per sample, as HUMAnN and Galaxy
  give it. The rows UNMAPPED, UNGROUPED and UNINTEGRATED are not functions: they
  are left out of the counts and reported apart. `<prefix>_table.tsv` has only the
  functions of the whole community, one column per sample, for the other commands.
- Mode `metatdenovo`: the count table of nf-core/metatdenovo has one row per gene
  and sample. It becomes genes x samples or, with `--annotation` (one row per gene)
  and `--by` (one of its columns, such as `ko`, or `genus` in the table of taxonomy),
  functions or organisms x samples. The reads of genes without a name in that column
  are left out and reported apart. The tables of KofamScan in that pipeline keep
  matches below the limit of the KO (`thrshld`): their share is always reported, and
  `--above-threshold` leaves them out. A gene with more than one name, in several rows
  or in a list as eggNOG-mapper writes it (`ko:K00001,ko:K00002`), is refused or kept as
  one name, as written. With `--each-name` it counts once in each of its names: the sum
  of the table is then larger than the number of reads, and the share of the reads that
  count more than once is reported.
- Mode `amr`: parses AMRFinderPlus or Abricate/CARD TSV reports, summarizing
  gene hits by drug class, gene symbol, element type/subtype, and per-sample
  hit counts.

Numbers and hashes only; never interprets inferred potential as measured expression.
"""

from __future__ import annotations

import csv
import gzip
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .between import _is_missing_series
from .choices import FUNCTIONAL_FUNC_MODES as FUNC_MODES
from .common import (
    input_file_error_message,
    read_labeled_tsv,
    read_metadata,
    refuse_duplicate_ids,
    require_finite,
    round_p,
    round_value,
    safe_prefix,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .profile_table import ProfileTableRefused, named_reports
from .workspace import Workspace

BUILTIN_PANELS: dict[str, dict[str, str]] = {
    "nitrogen_cycle": {
        "K10944": "amoA (ammonia monooxygenase subunit A)",
        "K10945": "amoB (ammonia monooxygenase subunit B)",
        "K10946": "amoC (ammonia monooxygenase subunit C)",
        "K02588": "nifH (nitrogenase iron protein)",
        "K00370": "narG (nitrate reductase alpha subunit)",
        "K00371": "narH (nitrate reductase beta subunit)",
        "K00376": "nosZ (nitrous-oxide reductase)",
    },
}


# Rows that HUMAnN adds for what it could not name, not functions.
NOT_FUNCTIONS = ("UNMAPPED", "READS_UNMAPPED", "UNGROUPED", "UNINTEGRATED")
HUMANN_HEADER = re.compile(r"^(?P<sample>.*?)_Abundance(?:-(?P<unit>[A-Za-z]+))?$")


class FunctionalRefused(Exception):
    """Functional summary could not start."""


def _read_tsv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FunctionalRefused(f"arquivo não encontrado: {path}")
    try:
        return read_labeled_tsv(path, FunctionalRefused, compression="infer")
    except (gzip.BadGzipFile, EOFError, OSError) as exc:
        raise FunctionalRefused(f"arquivo compactado inválido ({exc}): {path}") from None


def _humann_samples(table: pd.DataFrame, path: Path) -> tuple[pd.DataFrame, set[str]]:
    """`S1_Abundance-RPKs` is the sample S1 in RPK. Returns the table with the sample names, and the units."""
    units: set[str] = set()
    names = [str(table.columns[0])]
    for column in table.columns[1:]:
        found = HUMANN_HEADER.match(str(column))
        names.append(found["sample"] if found and found["sample"] else str(column))
        if found:
            units.add(found["unit"] or "sem unidade")
    if len(set(names)) != len(names):
        raise FunctionalRefused(f"{path}: amostras repetidas no cabeçalho: {', '.join(names[1:])}")
    return table.set_axis(names, axis=1), units


def _join_humann(paths: list[Path], suffix: str | None) -> tuple[pd.DataFrame, str | None]:
    """One table from the files of HUMAnN. Several files are one sample each, named by the file."""
    tables, units = [], set()
    if len(paths) == 1:
        if suffix:
            raise FunctionalRefused("--suffix é para mais de uma tabela")
        table, units = _humann_samples(_read_tsv(paths[0]), paths[0])
    else:
        try:
            named = named_reports(paths, suffix)
        except ProfileTableRefused as exc:
            raise FunctionalRefused(str(exc)) from None
        for sample, path in sorted(named.items()):
            one, unit = _humann_samples(_read_tsv(path), path)
            if one.shape[1] != 2:
                raise FunctionalRefused(f"{path}: {one.shape[1] - 1} amostras; com mais de uma tabela, cada uma tem uma amostra")
            if one.iloc[:, 0].duplicated().any():
                raise FunctionalRefused(f"{path}: linha repetida: {one.iloc[:, 0][one.iloc[:, 0].duplicated()].iloc[0]}")
            units |= unit
            tables.append(one.set_axis(["id", sample], axis=1).set_index("id"))
        # a function that a file does not list was not found in that sample
        table = pd.concat(tables, axis=1, sort=True).fillna(0.0).rename_axis("id").reset_index()
    if len(units) > 1:
        raise FunctionalRefused(f"tabelas do HUMAnN em unidades diferentes: {', '.join(sorted(units))}")
    return table, next(iter(units), None)


def _gene_counts(
    path: Path, annotation: Path | None, by: str | None, above_threshold: bool, separator: str | None
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Genes, or functions, x samples from a `*.counts.tsv.gz`; and the reads per sample of the genes to report apart."""
    long = _read_tsv(path)
    if not {"orf", "sample", "count"} <= set(long.columns):
        raise FunctionalRefused(f"{path}: sem as colunas orf, sample e count do nf-core/metatdenovo")
    counts = pd.to_numeric(long["count"], errors="coerce")
    if long.empty or counts.isna().any() or (counts < 0).any():
        raise FunctionalRefused(f"{path}: tabela vazia, ou coluna count com valor que não é uma contagem")
    long = long.assign(count=counts, sample=long["sample"].astype(str))
    if long.duplicated(["orf", "sample"]).any():
        raise FunctionalRefused(f"{path}: gene repetido na mesma amostra: {long['orf'][long.duplicated(['orf', 'sample'])].iloc[0]}")
    wide = long.pivot(index="orf", columns="sample", values="count").fillna(0.0)
    apart: dict[str, pd.Series] = {}
    if annotation is not None:
        table = _read_tsv(annotation)
        if "orf" not in table.columns or by not in table.columns:
            raise FunctionalRefused(f"{annotation}: precisa das colunas orf e {by}; tem: {', '.join(map(str, table.columns))}")
        if separator is None and table["orf"].duplicated().any():
            raise FunctionalRefused(f"{annotation}: mais de uma linha para o gene {table['orf'][table['orf'].duplicated()].iloc[0]}; "
                                    "as leituras dele contariam mais de uma vez. Com --each-name, o gene conta em cada nome")
        table = table.set_index("orf")
        names = table[by].dropna().astype(str).str.strip()
        names = names[~names.isin(["", "-"])]
        if {"score", "thrshld"} <= set(table.columns):
            # the mark of KofamScan: a KO without a limit has no mark
            limit, score = (pd.to_numeric(table[c], errors="coerce") for c in ("thrshld", "score"))
            named = table[by].notna() & ~table[by].astype(str).str.strip().isin(["", "-"])
            marked = (score >= limit)[named].to_numpy()
            apart["below_threshold"] = wide[wide.index.isin(names.index.difference(names.index[marked]))].sum(axis=0)
            if above_threshold:
                names = names[marked]
        elif above_threshold:
            raise FunctionalRefused(f"{annotation}: --above-threshold precisa das colunas score e thrshld do KofamScan")
        if separator is not None:
            names = names.str.split(separator, regex=False).explode().str.strip()
            names = names[~names.isin(["", "-"])]
            pairs = names.rename("name").rename_axis("orf").reset_index().drop_duplicates()
            names = pairs.set_index("orf")["name"]
            many = names.index[names.index.duplicated()]
            apart["more_than_one_name"] = wide[wide.index.isin(many)].sum(axis=0)
        known = wide.index.isin(names.index)
        apart["total"] = wide.sum(axis=0)
        apart["nameless"] = wide[~known].sum(axis=0)
        if not known.any():
            raise FunctionalRefused(f"nenhum gene de {path} tem nome na coluna {by} de {annotation}"
                                    + (" com score no limite do KO ou acima dele" if above_threshold else ""))
        names = names[names.index.isin(wide.index)]
        wide = wide.loc[names.index].groupby(names.to_numpy()).sum()
    return wide.rename_axis("id").rename_axis(None, axis=1).reset_index(), apart


def _listed(name: str) -> list[str]:
    """`ko:K00001,ko:K00002`, as eggNOG-mapper writes a gene with two KOs, is K00001 and K00002."""
    return [part.strip().removeprefix("ko:") for part in name.split(",")]


def _load_gene_list(panel: str | None, gene_list_path: Path | None) -> dict[str, str]:
    genes: dict[str, str] = {}
    if panel:
        if panel not in BUILTIN_PANELS:
            raise FunctionalRefused(
                f"painel desconhecido: {panel}; aceitos: {', '.join(sorted(BUILTIN_PANELS))}"
            )
        genes.update(BUILTIN_PANELS[panel])
    if gene_list_path is not None:
        if not gene_list_path.exists():
            raise FunctionalRefused(f"lista de genes não encontrada: {gene_list_path}")
        opener = gzip.open if gene_list_path.name.endswith(".gz") else open
        try:
            with opener(gene_list_path, "rt", encoding="utf-8") as fh:
                reader = csv.reader(fh, delimiter="\t")
                rows = [r for r in reader if r and any(c.strip() for c in r)]
        except UnicodeDecodeError as exc:
            raise FunctionalRefused(input_file_error_message(gene_list_path, exc)) from None
        except (gzip.BadGzipFile, EOFError, OSError) as exc:
            raise FunctionalRefused(f"arquivo compactado inválido ({exc}): {gene_list_path}") from None
        if not rows:
            raise FunctionalRefused("lista de genes vazia")
        start_idx = 1 if rows[0][0].strip().lower() in ("id", "gene", "ko", "ec", "feature_id", "pathway") else 0
        for row in rows[start_idx:]:
            gid = row[0].strip()
            desc = row[1].strip() if len(row) > 1 else ""
            if gid:
                genes[gid] = desc
    return genes


def _summarize_nsti(
    nsti_path: Path,
    *,
    metadata_path: Path | None = None,
    group_col: str | None = None,
    max_nsti: float | None = None,
) -> dict[str, Any]:
    df = _read_tsv(nsti_path)
    if df.shape[1] < 2:
        raise FunctionalRefused("arquivo weighted_nsti precisa de pelo menos 2 colunas (sample, weighted_NSTI)")
    s_col = df.columns[0]
    refuse_duplicate_ids(df[s_col], FunctionalRefused)
    v_col = next((c for c in df.columns[1:] if "nsti" in str(c).lower()), df.columns[1])
    vals = pd.to_numeric(df[v_col], errors="coerce").dropna()
    if vals.empty:
        raise FunctionalRefused("nenhum valor numérico encontrado em weighted_nsti")
    arr = vals.to_numpy(dtype=float)
    q25, q50, q75 = np.percentile(arr, [25, 50, 75])
    out: dict[str, Any] = {
        "source": {"path": str(nsti_path), "sha256": sha256_file(nsti_path)},
        "samples": int(arr.size),
        "min": round(float(arr.min()), 6),
        "q25": round(float(q25), 6),
        "median": round(float(q50), 6),
        "mean": round(float(arr.mean()), 6),
        "q75": round(float(q75), 6),
        "max": round(float(arr.max()), 6),
    }
    if max_nsti is not None:
        above = df.loc[pd.to_numeric(df[v_col], errors="coerce") > max_nsti, s_col].astype(str).tolist()
        out["max_nsti_cutoff"] = float(max_nsti)
        out["samples_above_max_nsti_count"] = len(above)
        out["samples_above_max_nsti"] = above

    if metadata_path is not None and group_col is not None:
        if not metadata_path.exists():
            raise FunctionalRefused(f"metadados não encontrados: {metadata_path}")
        meta = read_metadata(metadata_path, FunctionalRefused)
        if meta.empty:
            raise FunctionalRefused(f"arquivo vazio: {metadata_path}")
        id_col = next((c for c in ("sample", "ID", "sample_id", "sample-id") if c in meta.columns), meta.columns[0])
        refuse_duplicate_ids(meta[id_col], FunctionalRefused)
        if group_col not in meta.columns:
            raise FunctionalRefused(f"coluna '{group_col}' ausente nos metadados")
        meta[id_col] = meta[id_col].astype(str)
        meta = meta.set_index(id_col)
        nsti_s = pd.Series(pd.to_numeric(df[v_col], errors="coerce").to_numpy(), index=df[s_col].astype(str)).dropna()
        common = [s for s in nsti_s.index if s in meta.index]
        if len(common) >= 3:
            gser = meta.loc[common, group_col]
            valid = ~_is_missing_series(gser)
            common_v = [s for s, ok in zip(common, valid) if ok]
            gvals = meta.loc[common_v, group_col].astype(str)
            groups = sorted(gvals.unique().tolist())
            if len(groups) >= 2:
                arrays = [nsti_s.loc[gvals[gvals == g].index].to_numpy(dtype=float) for g in groups]
                if len({float(v) for a in arrays for v in a}) >= 2:
                    kw = stats.kruskal(*arrays)
                    out["group_comparison"] = {
                        "group_col": group_col,
                        "samples": len(common_v),
                        "kruskal_H": round(float(kw.statistic), 6),
                        "kruskal_p_value": round_p(float(kw.pvalue), 6),
                        "medians_by_group": {g: round(float(np.median(a)), 6) for g, a in zip(groups, arrays)},
                    }
    return out


def _run_amr_summary(table_path: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    df = _read_tsv(table_path)
    if df.empty:
        raise FunctionalRefused("tabela AMR vazia")
    low_map = {str(c).strip().lower(): c for c in df.columns}
    gene_col = next(
        (low_map[k] for k in ("gene symbol", "gene", "element symbol", "product", "aro name") if k in low_map),
        None,
    )
    class_col = next(
        (low_map[k] for k in ("class", "drug class", "resistance", "subclass") if k in low_map),
        None,
    )
    sample_col = next(
        (low_map[k] for k in ("#file", "file", "sample", "sample_id", "name") if k in low_map),
        None,
    )
    type_col = next(
        (low_map[k] for k in ("element type", "type", "scope") if k in low_map),
        None,
    )
    if gene_col is None:
        raise FunctionalRefused("tabela AMR sem coluna de gene reconhecida ('Gene symbol', 'GENE', 'Element symbol')")

    genes_count = Counter(df[gene_col].dropna().astype(str).str.strip())
    classes_count = Counter(df[class_col].dropna().astype(str).str.strip()) if class_col else Counter()
    types_count = Counter(df[type_col].dropna().astype(str).str.strip()) if type_col else Counter()
    samples_count = Counter(df[sample_col].dropna().astype(str).str.strip()) if sample_col else Counter()

    summary_rows = [
        {"gene": g, "hits": int(c)}
        for g, c in sorted(genes_count.items(), key=lambda x: (-x[1], x[0]))
    ]
    out_df = pd.DataFrame(summary_rows)
    payload = {
        "total_hits": len(df),
        "unique_genes": len(genes_count),
        "unique_samples": len(samples_count) if sample_col else None,
        "hits_by_class": dict(sorted(classes_count.items(), key=lambda x: (-x[1], x[0]))),
        "hits_by_element_type": dict(sorted(types_count.items(), key=lambda x: (-x[1], x[0]))),
        "hits_by_sample": dict(sorted(samples_count.items())),
        "top_genes": summary_rows[:25],
    }
    return payload, out_df


def run_functional(
    ws: Workspace,
    *,
    table_path: Path | list[Path],
    mode: str = "picrust2",
    suffix: str | None = None,
    annotation_path: Path | None = None,
    annotation_by: str | None = None,
    above_threshold: bool = False,
    each_name: bool = False,
    separator: str | None = None,
    nsti_path: Path | None = None,
    metadata_path: Path | None = None,
    group_col: str | None = None,
    max_nsti: float | None = None,
    panel: str | None = None,
    gene_list_path: Path | None = None,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Summarize PICRUSt2/HUMAnN3 functional profiles or AMR/resistome tables."""
    prefix = safe_prefix(prefix, FunctionalRefused)
    require_finite(FunctionalRefused, max_nsti=max_nsti)
    if mode not in FUNC_MODES:
        raise FunctionalRefused(f"modo inválido: {mode}; aceitos: {', '.join(FUNC_MODES)}")

    paths = [table_path] if isinstance(table_path, Path) else list(table_path)
    for path in paths:
        if not path.is_file():
            raise FunctionalRefused(f"tabela funcional não encontrada: {path}")
    if mode != "humann" and (len(paths) != 1 or suffix):
        raise FunctionalRefused(f"--mode {mode} lê uma tabela; mais de uma, e --suffix, só com --mode humann")
    if bool(annotation_path) != bool(annotation_by) or (annotation_path and mode != "metatdenovo"):
        raise FunctionalRefused("--annotation e --by vão juntos, e só com --mode metatdenovo")
    if (above_threshold or each_name) and not annotation_path:
        raise FunctionalRefused("--above-threshold e --each-name precisam de --annotation")
    if separator is not None and (not each_name or not separator.strip()):
        raise FunctionalRefused("--separator é o texto que separa os nomes de um gene, e só vale com --each-name")
    if each_name:
        separator = separator or ","
    table_path = paths[0]
    sources: dict[str, Any] = {"table": {"path": str(table_path), "sha256": sha256_file(table_path)}}
    if len(paths) > 1:
        sources = {"tables": [{"path": str(p), "sha256": sha256_file(p)} for p in paths]}

    out_pfx = prefix or f"functional_{mode}"

    if mode == "amr":
        amr_summary, summary_df = _run_amr_summary(table_path)
        tsv_path = ws.metrics_dir / f"{out_pfx}_summary.tsv"
        tsv_sha = write_text_atomic(tsv_path, summary_df.to_csv(sep="\t", index=False))
        out_path = ws.metrics_dir / f"{out_pfx}.json"
        payload = {
            "workspace": ws.name,
            "generated_at": utc_iso(),
            "mode": mode,
            "sources": sources,
            "summary_table": {"path": str(tsv_path), "sha256": tsv_sha},
            **amr_summary,
        }
        out_sha = write_json_atomic(out_path, payload)
        ws.ledger.append(
            "functional_recorded",
            {
                "run": out_pfx,
                "mode": mode,
                "total_hits": amr_summary["total_hits"],
                "unique_genes": amr_summary["unique_genes"],
                "sources": sources,
                "summary_table": payload["summary_table"],
                "output": {"path": str(out_path), "sha256": out_sha},
            },
        )
        return {"output": {"path": str(out_path), "sha256": out_sha}, **payload}

    unit: str | None = None
    if mode == "humann":
        df, unit = _join_humann(paths, suffix)
    elif mode == "metatdenovo":
        df, apart = _gene_counts(table_path, annotation_path, annotation_by, above_threshold, separator)
        unit = "reads"
        if annotation_path is not None:
            sources["annotation"] = {"path": str(annotation_path), "sha256": sha256_file(annotation_path), "column": annotation_by,
                                     "above_threshold": above_threshold, "each_name": each_name, "separator": separator}
    else:
        df = _read_tsv(table_path)
    if df.empty or df.shape[1] < 2:
        raise FunctionalRefused("tabela funcional precisa de coluna de ID e pelo menos 1 coluna de amostra")

    id_col = df.columns[0]
    df[id_col] = df[id_col].astype(str)
    # Drop optional description column if non-numeric
    sample_cols = [c for c in df.columns[1:] if str(c).strip().lower() != "description"]
    num_df = df[sample_cols].apply(pd.to_numeric, errors="coerce")
    if num_df.isna().all().any():
        bad_cols = [c for c in sample_cols if num_df[c].isna().all()]
        raise FunctionalRefused(f"colunas não numéricas na tabela funcional: {bad_cols}")
    empty = num_df.isna()
    for col in sample_cols:
        text = df[col][empty[col] & df[col].notna()]
        if len(text):
            raise FunctionalRefused(
                f"valor que não é número na tabela funcional: amostra {col}, "
                f"{df[id_col][text.index[0]]} = {text.iloc[0]!r}"
            )
    num_df = num_df.fillna(0.0)
    num_df.index = df[id_col]
    # HUMAnN writes the community total ("PWY-1") and the same amount again per species ("PWY-1|g__X.s__y").
    # With both in the file only the totals are counted.
    ids = set(num_df.index)
    by_species = [("|" in i and i.split("|", 1)[0] in ids) for i in num_df.index]
    num_df = num_df[[not b for b in by_species]]
    left_out: dict[str, dict[str, float]] = {}

    def share(amount: pd.Series, totals: pd.Series) -> dict[str, float]:
        pct = (100.0 * amount / totals.where(totals > 0)).fillna(0.0)
        return {f"pct_{how}": round_value(float(getattr(pct, how)())) for how in ("min", "median", "max")}

    below_threshold: dict[str, float] | None = None
    more_than_one_name: dict[str, float] | None = None
    if mode == "metatdenovo" and annotation_path is not None:
        totals = apart["total"]
        left_out[f"gene sem {annotation_by}"] = share(apart["nameless"], totals)
        if "below_threshold" in apart:
            below_threshold = share(apart["below_threshold"], totals)
        if "more_than_one_name" in apart:
            more_than_one_name = share(apart["more_than_one_name"], totals)
    if mode == "humann":
        totals = num_df.sum(axis=0)
        for name in NOT_FUNCTIONS:
            if name in num_df.index:
                left_out[name] = share(num_df.loc[[name]].sum(axis=0), totals)
        num_df = num_df[[i.split("|", 1)[0] not in NOT_FUNCTIONS for i in num_df.index]]
        if num_df.empty:
            raise FunctionalRefused("nenhuma função na tabela do HUMAnN, só leituras sem função")

    mat = num_df.to_numpy(dtype=float)
    n_features, n_samples = mat.shape
    sample_sums = mat.sum(axis=0)
    nonzero_features = int(np.sum(mat.sum(axis=1) > 0))

    genes_of_interest = _load_gene_list(panel, gene_list_path)
    if gene_list_path is not None:
        sources["gene_list"] = {"path": str(gene_list_path), "sha256": sha256_file(gene_list_path)}

    panel_rows: list[dict[str, Any]] = []
    if genes_of_interest:
        for gid, desc in genes_of_interest.items():
            # Match exact ID or prefix before ':' (HUMAnN3 style "K10944: ...")
            matches = [idx for idx in num_df.index if idx == gid or idx.startswith(f"{gid}:")
                       or (mode == "metatdenovo" and gid in _listed(idx))]
            if matches:
                sub = num_df.loc[matches].sum(axis=0).to_numpy(dtype=float)
                prev = float(np.mean(sub > 0))
                panel_rows.append(
                    {
                        "feature_id": gid,
                        "description": desc,
                        "detected": True,
                        "prevalence": round(prev, 4),
                        "samples_present": int(np.sum(sub > 0)),
                        "total_abundance": round_value(float(sub.sum())),
                        "median_abundance": round_value(float(np.median(sub))),
                        "max_abundance": round_value(float(np.max(sub))),
                    }
                )
            else:
                panel_rows.append(
                    {
                        "feature_id": gid,
                        "description": desc,
                        "detected": False,
                        "prevalence": 0.0,
                        "samples_present": 0,
                        "total_abundance": 0.0,
                        "median_abundance": 0.0,
                        "max_abundance": 0.0,
                    }
                )

    nsti_summary: dict[str, Any] | None = None
    if nsti_path is not None:
        nsti_summary = _summarize_nsti(
            nsti_path,
            metadata_path=metadata_path,
            group_col=group_col,
            max_nsti=max_nsti,
        )
        sources["weighted_nsti"] = nsti_summary["source"]

    panel_df = pd.DataFrame(panel_rows) if panel_rows else pd.DataFrame(
        columns=["feature_id", "description", "detected", "prevalence", "samples_present", "total_abundance", "median_abundance", "max_abundance"]
    )
    tsv_path = ws.metrics_dir / f"{out_pfx}_panel.tsv"
    tsv_sha = write_text_atomic(tsv_path, panel_df.to_csv(sep="\t", index=False))

    joined: dict[str, Any] = {}
    if mode in ("humann", "metatdenovo"):
        table_out = ws.metrics_dir / f"{out_pfx}_table.tsv"
        text = num_df.rename_axis("function" if mode == "humann" else annotation_by or "gene").to_csv(sep="\t")
        joined = {
            "unit": unit,
            "left_out": left_out,
            **({"reads_below_threshold": below_threshold} if below_threshold else {}),
            **({"reads_with_more_than_one_name": more_than_one_name} if more_than_one_name else {}),
            "function_table": {"path": str(table_out), "sha256": write_text_atomic(table_out, text)},
        }

    out_path = ws.metrics_dir / f"{out_pfx}.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "mode": mode,
        **joined,
        "features_total": int(n_features),
        "features_nonzero": nonzero_features,
        "samples_count": int(n_samples),
        "species_rows_not_counted": sum(by_species),
        "empty_cells_read_as_zero": int(empty.to_numpy().sum()),
        "sample_sum_min": round_value(float(sample_sums.min())),
        "sample_sum_median": round_value(float(np.median(sample_sums))),
        "sample_sum_max": round_value(float(sample_sums.max())),
        "panel": panel,
        "panel_features_queried": len(panel_rows),
        "panel_features_detected": sum(1 for r in panel_rows if r["detected"]),
        "panel_results": panel_rows,
        "weighted_nsti": nsti_summary,
        "sources": sources,
        "panel_table": {"path": str(tsv_path), "sha256": tsv_sha},
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "functional_recorded",
        {
            "run": out_pfx,
            "mode": mode,
            "features_total": int(n_features),
            "samples_count": int(n_samples),
            "panel": panel,
            "panel_features_detected": payload["panel_features_detected"],
            "weighted_nsti_median": nsti_summary["median"] if nsti_summary else None,
            "sources": sources,
            "panel_table": payload["panel_table"],
            **joined,
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {"output": {"path": str(out_path), "sha256": out_sha}, **payload}
