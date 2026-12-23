"""Interoperability exports (`amplisentinel bio-export`): BIOM v1, phyloseq, and AnnData.

Exports aligned feature tables, sample metadata, taxonomy, and optional phylogenetic
trees into standards-compliant downstream formats while preserving full AmpliSentinel
provenance (`.qza` UUIDs, input SHA-256 digests, and ledger hash-chain head):
- `biom`: BIOM 1.0 JSON (`table.biom.json`) with observation/sample metadata and
  `amplisentinel_provenance`.
- `phyloseq`: aligned `otu_table.tsv`, `tax_table.tsv`, `sample_data.tsv`, optional
  `phy_tree.nwk`, `provenance.json`, and `load_phyloseq.R` with strict ID-alignment
  assertions.
- `anndata`: aligned `X.tsv`, Matrix Market `X.mtx` (`n_obs x n_vars`), `obs.tsv`,
  `var.tsv`, `uns.json`, and `load_anndata.py`.

Data only: reports exact alignment counts, dropped IDs, UUIDs, file paths, and
SHA-256 digests. Never recommends formats, filters, or analyses.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import biom
import numpy as np
import pandas as pd

from . import __version__
from .common import (
    input_file_error_message,
    read_labeled_tsv,
    safe_prefix,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .compositional import CompositionalRefused, load_feature_table
from .lineage import RANKS, LineageRefused, split_lineage
from .ml import MLRefused, extract_qza_uuid
from .phylo import PhyloRefused, _load_tree_text
from .workspace import Workspace

EXPORT_FORMATS = ("biom", "phyloseq", "anndata")
TAX_RANKS = ("Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species")


class BioExportRefused(Exception):
    """Bioinformatics interoperability export could not start."""


def _load_counts_or_qza(
    table_path: Path, *, samples_as_rows: bool = False
) -> tuple[pd.DataFrame, str | None]:
    """Load feature counts (features x samples) from TSV/CSV, BIOM, or QIIME 2 .qza."""
    if not table_path.is_file():
        raise BioExportRefused(f"tabela de entrada não encontrada: {table_path}")

    suffix = table_path.suffix.lower()
    if suffix == ".qza":
        try:
            qza_uuid = extract_qza_uuid(table_path)
        except MLRefused as exc:
            raise BioExportRefused(str(exc)) from None
        try:
            with zipfile.ZipFile(table_path, "r") as zf:
                biom_names = [n for n in zf.namelist() if n.endswith("/data/feature-table.biom")]
                if not biom_names:
                    raise BioExportRefused(f".qza não contém data/feature-table.biom: {table_path}")
                raw = zf.read(min(biom_names))
        except zipfile.BadZipFile:
            raise BioExportRefused(f".qza corrompido ou inválido: {table_path}") from None
        try:
            bt = biom.parse_table(io.BytesIO(raw))
        except Exception:  # noqa: BLE001
            try:
                bt = biom.Table.from_json(json.loads(raw.decode("utf-8")))
            except Exception as exc:  # noqa: BLE001
                raise BioExportRefused(f"erro ao ler BIOM dentro de .qza: {exc}") from None
        df = bt.to_dataframe(dense=True).astype(float)
        df.index = df.index.astype(str)
        df.columns = df.columns.astype(str)
        df.index.name = "feature_id"
        return df, qza_uuid

    if suffix in (".biom", ".json") and table_path.name.endswith(".biom") or table_path.name.endswith(".biom.json"):
        try:
            bt = biom.load_table(str(table_path))
        except Exception as exc:  # noqa: BLE001
            raise BioExportRefused(f"erro ao ler arquivo BIOM: {exc}") from None
        df = bt.to_dataframe(dense=True).astype(float)
        df.index = df.index.astype(str)
        df.columns = df.columns.astype(str)
        df.index.name = "feature_id"
        return df, None

    try:
        df = load_feature_table(table_path, samples_as_rows=samples_as_rows)
    except CompositionalRefused as exc:
        raise BioExportRefused(str(exc)) from None
    return df, None


def _load_metadata_tsv(metadata_path: Path) -> pd.DataFrame:
    if not metadata_path.is_file():
        raise BioExportRefused(f"arquivo de metadados não encontrado: {metadata_path}")
    df = read_labeled_tsv(metadata_path, BioExportRefused, dtype=str).fillna("")
    if df.empty:
        raise BioExportRefused(f"metadados vazios: {metadata_path}")
    id_col = next(
        (c for c in ("sample", "ID", "sample_id", "sample-id", "#SampleID") if c in df.columns),
        df.columns[0],
    )
    # Drop QIIME 2 #q2:types comment directive row if present
    mask_q2 = df[id_col].astype(str).str.strip().str.lower().isin({"#q2:types", "#q2:comment"})
    df = df.loc[~mask_q2].copy()
    if df.empty:
        raise BioExportRefused(f"metadados sem linhas de amostra após #q2:types: {metadata_path}")
    df[id_col] = df[id_col].astype(str).str.strip()
    if df[id_col].duplicated().any():
        dups = sorted(df.loc[df[id_col].duplicated(), id_col].unique().tolist())
        raise BioExportRefused(f"IDs de amostra duplicados nos metadados: {dups[:5]}")
    df = df.set_index(id_col)
    df.index.name = "sample_id"
    return df


def _parse_taxon_ranks(taxon_str: str) -> dict[str, str]:
    try:
        named, _ = split_lineage(taxon_str)
    except LineageRefused as exc:
        raise BioExportRefused(str(exc)) from None
    return {column: named.get(rank, "") for column, rank in zip(TAX_RANKS, RANKS)}


def _load_taxonomy_table(taxonomy_path: Path) -> tuple[pd.DataFrame, str | None]:
    if not taxonomy_path.is_file():
        raise BioExportRefused(f"arquivo de taxonomia não encontrado: {taxonomy_path}")
    qza_uuid: str | None = None
    if taxonomy_path.suffix.lower() == ".qza":
        try:
            qza_uuid = extract_qza_uuid(taxonomy_path)
        except MLRefused as exc:
            raise BioExportRefused(str(exc)) from None
        try:
            with zipfile.ZipFile(taxonomy_path, "r") as zf:
                tsv_names = [n for n in zf.namelist() if n.endswith("/data/taxonomy.tsv")]
                if not tsv_names:
                    raise BioExportRefused(f".qza não contém data/taxonomy.tsv: {taxonomy_path}")
                raw = zf.read(min(tsv_names)).decode("utf-8")
            df = pd.read_csv(io.StringIO(raw), sep="\t", dtype=str).fillna("")
        except zipfile.BadZipFile:
            raise BioExportRefused(f".qza corrompido ou inválido: {taxonomy_path}") from None
        except (UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            raise BioExportRefused(input_file_error_message(taxonomy_path, exc)) from None
    else:
        df = read_labeled_tsv(taxonomy_path, BioExportRefused, dtype=str).fillna("")

    if df.empty or len(df.columns) < 2:
        raise BioExportRefused(f"tabela de taxonomia vazia ou com menos de 2 colunas: {taxonomy_path}")

    id_col = next(
        (c for c in ("Feature ID", "feature_id", "ASV", "OTU", "id") if c in df.columns),
        df.columns[0],
    )
    df[id_col] = df[id_col].astype(str).str.strip()
    df = df.drop_duplicates(subset=[id_col], keep="first").set_index(id_col)
    df.index.name = "feature_id"

    taxon_col = next((c for c in ("Taxon", "taxon", "taxonomy", "Taxonomy") if c in df.columns), None)
    by_name = {str(c).strip().lower(): c for c in df.columns}
    rank_cols = {r: by_name[r.lower()] for r in TAX_RANKS if r.lower() in by_name}
    if "Kingdom" not in rank_cols:
        first = next((by_name[n] for n in ("domain", "superkingdom") if n in by_name), None)
        if first is not None:
            rank_cols["Kingdom"] = first
    # PR2 has levels without a name here (Supergroup, Division): they are between the others.
    places = [df.columns.get_loc(c) for c in rank_cols.values()]
    level_cols = list(df.columns[min(places) : max(places) + 1]) if places else []
    rows: list[dict[str, str]] = []
    for fid, row in df.iterrows():
        if taxon_col is not None:
            raw_tax = str(row[taxon_col]).strip()
            ranks = _parse_taxon_ranks(raw_tax)
        else:
            ranks = {r: str(row[rank_cols[r]]).strip() if r in rank_cols else "" for r in TAX_RANKS}
            # An empty level stays in the text, or the names after it would change place.
            raw_tax = "; ".join(str(row[c]).strip() for c in level_cols).rstrip("; ")
        rec = {"feature_id": str(fid), **ranks, "Taxon": raw_tax}
        if "Confidence" in df.columns:
            rec["Confidence"] = str(row["Confidence"]).strip()
        rows.append(rec)
    return pd.DataFrame(rows).set_index("feature_id"), qza_uuid


def _write_matrix_market(counts_obs_by_var: pd.DataFrame, out_path: Path) -> str:
    """Write deterministic Matrix Market coordinate format (samples x features)."""
    arr = counts_obs_by_var.to_numpy(dtype=float)
    n_rows, n_cols = arr.shape
    nz_rows, nz_cols = np.nonzero(arr)
    lines = [
        "%%MatrixMarket matrix coordinate real general",
        "% Generated by AmpliSentinel bio-export (rows=samples, cols=features)",
        f"{n_rows} {n_cols} {len(nz_rows)}",
    ]
    for r, c in zip(nz_rows.tolist(), nz_cols.tolist()):
        val = arr[r, c]
        val_str = str(int(val)) if float(val).is_integer() else f"{val:.10g}"
        lines.append(f"{r + 1} {c + 1} {val_str}")
    return write_text_atomic(out_path, "\n".join(lines) + "\n")


# R alone reads the label 007 as the number 7, and then the sample no longer matches the other tables.
READ_LABELED_R = """read_labeled <- function(path) {
  # Labels stay as written (007 is not 7); comment lines of BIOM and QIIME 2 are skipped
  lines <- readLines(path, encoding = "UTF-8")
  if (startsWith(lines[1], "# Constructed from biom file")) lines <- lines[-1]
  lines <- c(lines[1], grep("^\\"?#", lines[-1], value = TRUE, invert = TRUE))
  columns <- length(strsplit(lines[1], "\t", fixed = TRUE)[[1]])
  df <- read.delim(text = lines, check.names = FALSE, colClasses = c("character", rep(NA, columns - 1L)))
  # A sample called NA is a name, not an empty cell
  labels <- read.delim(text = lines, check.names = FALSE, na.strings = character(0),
                       colClasses = c("character", rep("NULL", columns - 1L)))
  rownames(df) <- labels[[1]]
  df[-1]
}
"""


def _phyloseq_loader_r(has_tree: bool) -> str:
    tree_line = (
        'phy <- ape::read.tree("phy_tree.nwk")\n'
        'ps <- phyloseq::phyloseq(phyloseq::otu_table(otu, taxa_are_rows = TRUE), '
        'phyloseq::tax_table(tax), phyloseq::sample_data(meta), phyloseq::phy_tree(phy))\n'
        if has_tree
        else 'ps <- phyloseq::phyloseq(phyloseq::otu_table(otu, taxa_are_rows = TRUE), '
        'phyloseq::tax_table(tax), phyloseq::sample_data(meta))\n'
    )
    return (
        "# Deterministic loader generated by AmpliSentinel bio-export\n"
        f"{READ_LABELED_R}"
        'otu <- as.matrix(read_labeled("otu_table.tsv"))\n'
        'tax <- as.matrix(read_labeled("tax_table.tsv"))\n'
        'meta <- read_labeled("sample_data.tsv")\n'
        "stopifnot(identical(colnames(otu), rownames(meta)))\n"
        "stopifnot(identical(rownames(otu), rownames(tax)))\n"
        f"{tree_line}"
        "print(ps)\n"
    )


def _anndata_loader_py() -> str:
    return (
        '"""Deterministic AnnData loader generated by AmpliSentinel bio-export."""\n'
        "import json\n"
        "import warnings\n"
        "from pathlib import Path\n"
        "import anndata as ad\n"
        "import pandas as pd\n"
        "from scipy.io import mmread\n"
        "from scipy.sparse import csr_matrix\n\n\n"
        "base = Path(__file__).resolve().parent\n"
        'warnings.filterwarnings("ignore", message="The default value for `spmatrix`")\n'
        'X = csr_matrix(mmread(base / "X.mtx"))\n'
        "def labeled(name):  # labels stay as written: 007 is not 7, and NA is a name\n"
        '    columns = pd.read_csv(base / name, sep="\\t", nrows=0).columns\n'
        '    empty = {c: ["", "NA", "NaN", "nan"] for c in columns[1:]}\n'
        '    df = pd.read_csv(base / name, sep="\\t", converters={0: str}, keep_default_na=False, na_values=empty)\n'
        "    return df.set_index(df.columns[0])\n\n\n"
        'obs = labeled("obs.tsv")\n'
        'var = labeled("var.tsv")\n'
        'uns = json.loads((base / "uns.json").read_text(encoding="utf-8"))\n'
        "assert X.shape == (len(obs), len(var)), f'shape mismatch: {X.shape} vs {(len(obs), len(var))}'\n"
        "adata = ad.AnnData(X=X, obs=obs, var=var, uns=uns)\n"
        "print(adata)\n"
    )


def run_bio_export(
    ws: Workspace,
    *,
    table_path: Path,
    metadata_path: Path | None = None,
    taxonomy_path: Path | None = None,
    tree_path: Path | None = None,
    qza_path: Path | None = None,
    formats: list[str] | None = None,
    outdir: Path | None = None,
    samples_as_rows: bool = False,
    prefix: str = "bio_export",
) -> dict[str, Any]:
    """Export aligned feature table + metadata/taxonomy/tree to BIOM v1, phyloseq, and AnnData."""
    prefix = safe_prefix(prefix, BioExportRefused)
    chosen = list(dict.fromkeys(formats or list(EXPORT_FORMATS)))
    if not chosen:
        raise BioExportRefused(f"nenhum formato informado; aceitos: {', '.join(EXPORT_FORMATS)}")
    invalid = [f for f in chosen if f not in EXPORT_FORMATS]
    if invalid:
        raise BioExportRefused(f"formato inválido: {invalid}; aceitos: {', '.join(EXPORT_FORMATS)}")

    counts_df, table_qza_uuid = _load_counts_or_qza(table_path, samples_as_rows=samples_as_rows)
    if counts_df.empty:
        raise BioExportRefused("tabela de contagens vazia")

    sources: dict[str, dict[str, str]] = {
        "table": {"path": str(table_path), "sha256": sha256_file(table_path)}
    }

    source_qza_uuid = table_qza_uuid
    if qza_path is not None:
        try:
            explicit_uuid = extract_qza_uuid(qza_path)
        except MLRefused as exc:
            raise BioExportRefused(str(exc)) from None
        if source_qza_uuid is not None and source_qza_uuid != explicit_uuid:
            raise BioExportRefused(
                f"UUID do .qza da tabela ({source_qza_uuid}) difere de --qza ({explicit_uuid})"
            )
        source_qza_uuid = explicit_uuid
        sources["qza"] = {"path": str(qza_path), "sha256": sha256_file(qza_path)}

    table_samples = list(counts_df.columns)
    samples_only_in_table: list[str] = []
    samples_only_in_metadata: list[str] = []
    if metadata_path is not None:
        meta_raw = _load_metadata_tsv(metadata_path)
        sources["metadata"] = {"path": str(metadata_path), "sha256": sha256_file(metadata_path)}
        common_samples = [s for s in table_samples if s in meta_raw.index]
        if not common_samples:
            raise BioExportRefused("nenhuma amostra em comum entre tabela e metadados")
        samples_only_in_table = [s for s in table_samples if s not in meta_raw.index]
        samples_only_in_metadata = [s for s in meta_raw.index if s not in set(table_samples)]
        aligned_meta = meta_raw.loc[common_samples].copy()
        aligned_counts = counts_df[common_samples].copy()
        samples_in_metadata = len(meta_raw)
    else:
        common_samples = list(table_samples)
        aligned_counts = counts_df.copy()
        aligned_meta = pd.DataFrame(index=pd.Index(common_samples, name="sample_id"))
        aligned_meta["sample_id"] = common_samples
        samples_in_metadata = 0

    feature_ids = list(aligned_counts.index)
    taxonomy_qza_uuid: str | None = None
    if taxonomy_path is not None:
        tax_raw, taxonomy_qza_uuid = _load_taxonomy_table(taxonomy_path)
        sources["taxonomy"] = {"path": str(taxonomy_path), "sha256": sha256_file(taxonomy_path)}
        aligned_tax = tax_raw.reindex(feature_ids).fillna("")
        aligned_tax.index.name = "feature_id"
        features_with_taxonomy = int(sum(1 for f in feature_ids if f in tax_raw.index))
        features_missing_taxonomy = int(len(feature_ids) - features_with_taxonomy)
    else:
        aligned_tax = pd.DataFrame(
            {rank: [""] * len(feature_ids) for rank in TAX_RANKS},
            index=pd.Index(feature_ids, name="feature_id"),
        )
        aligned_tax["Taxon"] = ""
        features_with_taxonomy = 0
        features_missing_taxonomy = len(feature_ids)

    tree_text: str | None = None
    tree_qza_uuid: str | None = None
    tree_tips_total = 0
    tree_tips_matched = 0
    tree_tips_missing = 0
    if tree_path is not None:
        try:
            tree_text, tree_qza_uuid = _load_tree_text(tree_path)
        except PhyloRefused as exc:
            raise BioExportRefused(str(exc)) from None
        from skbio import TreeNode

        try:
            tree_obj = TreeNode.read(io.StringIO(tree_text), convert_underscores=False)
        except Exception as exc:  # noqa: BLE001
            raise BioExportRefused(f"erro ao ler árvore Newick: {exc}") from None
        tip_set = {t.name for t in tree_obj.tips() if t.name}
        tree_tips_total = len(tip_set)
        tree_tips_matched = sum(1 for f in feature_ids if f in tip_set)
        tree_tips_missing = len(feature_ids) - tree_tips_matched
        sources["tree"] = {"path": str(tree_path), "sha256": sha256_file(tree_path)}

    # Capture current ledger chain state for embedded provenance
    v_res = ws.ledger.verify()
    entries = ws.ledger.entries()
    ledger_head_hash = entries[-1]["hash"] if entries else None

    alignment = {
        "samples_in_table": len(table_samples),
        "samples_in_metadata": samples_in_metadata,
        "samples_exported": len(common_samples),
        "samples_only_in_table": samples_only_in_table,
        "samples_only_in_metadata": samples_only_in_metadata,
        "features_exported": len(feature_ids),
        "features_with_taxonomy": features_with_taxonomy,
        "features_missing_taxonomy": features_missing_taxonomy,
        "tree_provided": tree_text is not None,
        "tree_tips_total": tree_tips_total,
        "tree_tips_matched": tree_tips_matched,
        "tree_tips_missing_from_tree": tree_tips_missing,
    }

    provenance = {
        "workspace": ws.name,
        "amplisentinel_version": __version__,
        "generated_at": utc_iso(),
        "ledger_verified": bool(v_res.ok),
        "ledger_entries_at_export": len(entries),
        "ledger_head_hash": ledger_head_hash,
        "source_qza_uuid": source_qza_uuid,
        "taxonomy_qza_uuid": taxonomy_qza_uuid,
        "tree_qza_uuid": tree_qza_uuid,
        "sources": sources,
        "alignment": alignment,
    }

    target_dir = outdir if outdir is not None else (ws.root / "exports" / prefix)
    target_dir.mkdir(parents=True, exist_ok=True)
    exported_files: dict[str, dict[str, str]] = {}

    if "biom" in chosen:
        obs_meta = []
        for fid in feature_ids:
            row = aligned_tax.loc[fid]
            tax_list = [str(row[r]) for r in TAX_RANKS if str(row[r])]
            meta_entry: dict[str, Any] = {"taxonomy": tax_list}
            if str(row.get("Taxon", "")):
                meta_entry["taxon_raw"] = str(row["Taxon"])
            obs_meta.append(meta_entry)

        sample_meta = [
            {str(k): str(v) for k, v in aligned_meta.loc[sid].to_dict().items()}
            for sid in common_samples
        ]
        bt = biom.Table(
            aligned_counts.to_numpy(dtype=float),
            observation_ids=feature_ids,
            sample_ids=common_samples,
            observation_metadata=obs_meta,
            sample_metadata=sample_meta,
            table_id=f"{ws.name}:{prefix}",
        )
        biom_dict = json.loads(bt.to_json(f"AmpliSentinel {__version__}"))
        biom_dict["amplisentinel_provenance"] = provenance
        biom_path = target_dir / "table.biom.json"
        biom_sha = write_json_atomic(biom_path, biom_dict)
        exported_files["biom_json"] = {"path": str(biom_path), "sha256": biom_sha}

    if "phyloseq" in chosen:
        ps_dir = target_dir / "phyloseq"
        ps_dir.mkdir(parents=True, exist_ok=True)
        otu_path = ps_dir / "otu_table.tsv"
        tax_out = ps_dir / "tax_table.tsv"
        meta_out = ps_dir / "sample_data.tsv"
        prov_out = ps_dir / "provenance.json"
        loader_out = ps_dir / "load_phyloseq.R"

        exported_files["phyloseq_otu_table"] = {
            "path": str(otu_path),
            "sha256": write_text_atomic(otu_path, aligned_counts.to_csv(sep="\t", index_label="feature_id")),
        }
        exported_files["phyloseq_tax_table"] = {
            "path": str(tax_out),
            "sha256": write_text_atomic(tax_out, aligned_tax.to_csv(sep="\t", index_label="feature_id")),
        }
        exported_files["phyloseq_sample_data"] = {
            "path": str(meta_out),
            "sha256": write_text_atomic(meta_out, aligned_meta.to_csv(sep="\t", index_label="sample_id")),
        }
        if tree_text is not None:
            tree_out = ps_dir / "phy_tree.nwk"
            exported_files["phyloseq_phy_tree"] = {
                "path": str(tree_out),
                "sha256": write_text_atomic(tree_out, tree_text),
            }
        exported_files["phyloseq_provenance"] = {
            "path": str(prov_out),
            "sha256": write_json_atomic(prov_out, provenance),
        }
        exported_files["phyloseq_loader_r"] = {
            "path": str(loader_out),
            "sha256": write_text_atomic(loader_out, _phyloseq_loader_r(tree_text is not None)),
        }

    if "anndata" in chosen:
        ad_dir = target_dir / "anndata"
        ad_dir.mkdir(parents=True, exist_ok=True)
        obs_by_var = aligned_counts.T.copy()
        obs_by_var.index.name = "sample_id"

        x_tsv = ad_dir / "X.tsv"
        x_mtx = ad_dir / "X.mtx"
        obs_tsv = ad_dir / "obs.tsv"
        var_tsv = ad_dir / "var.tsv"
        uns_json = ad_dir / "uns.json"
        loader_py = ad_dir / "load_anndata.py"

        exported_files["anndata_x_tsv"] = {
            "path": str(x_tsv),
            "sha256": write_text_atomic(x_tsv, obs_by_var.to_csv(sep="\t", index_label="sample_id")),
        }
        exported_files["anndata_x_mtx"] = {
            "path": str(x_mtx),
            "sha256": _write_matrix_market(obs_by_var, x_mtx),
        }
        exported_files["anndata_obs_tsv"] = {
            "path": str(obs_tsv),
            "sha256": write_text_atomic(obs_tsv, aligned_meta.to_csv(sep="\t", index_label="sample_id")),
        }
        exported_files["anndata_var_tsv"] = {
            "path": str(var_tsv),
            "sha256": write_text_atomic(var_tsv, aligned_tax.to_csv(sep="\t", index_label="feature_id")),
        }
        exported_files["anndata_uns_json"] = {
            "path": str(uns_json),
            "sha256": write_json_atomic(uns_json, {"amplisentinel_provenance": provenance}),
        }
        exported_files["anndata_loader_py"] = {
            "path": str(loader_py),
            "sha256": write_text_atomic(loader_py, _anndata_loader_py()),
        }

    out_path = ws.metrics_dir / f"{prefix}.json"
    payload = {
        "workspace": ws.name,
        "generated_at": provenance["generated_at"],
        "prefix": prefix,
        "formats": chosen,
        "outdir": str(target_dir),
        "source_qza_uuid": source_qza_uuid,
        "taxonomy_qza_uuid": taxonomy_qza_uuid,
        "tree_qza_uuid": tree_qza_uuid,
        "ledger_head_hash": ledger_head_hash,
        "ledger_verified": bool(v_res.ok),
        "alignment": alignment,
        "sources": sources,
        "artifacts": exported_files,
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "bio_exported",
        {
            "run": prefix,
            "formats": chosen,
            "outdir": str(target_dir),
            "source_qza_uuid": source_qza_uuid,
            "ledger_head_hash": ledger_head_hash,
            "samples_exported": alignment["samples_exported"],
            "features_exported": alignment["features_exported"],
            "artifacts_count": len(exported_files),
            "sources": sources,
            "artifacts": exported_files,
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {"output": {"path": str(out_path), "sha256": out_sha}, **payload}
