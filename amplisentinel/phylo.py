"""Phylogenetic diversity (`amplisentinel phylo`): Faith's PD and UniFrac (weighted & unweighted).

Validates Newick trees (or QIIME 2 Phylogeny[Rooted] .qza files): checks rooting,
duplicate tips, missing/negative branch lengths, and tip-to-feature overlap.
Supports deterministic repeated multivariate hypergeometric rarefaction (`--depth > 0`)
with explicit `--seed`, removing zero-count features before Faith's PD and averaging
UniFrac distance matrices (`avgdist`) plus computing PCoA coordinates.

Data only: reports tree overlap statistics, Faith's PD summaries, UniFrac distance
summaries, and PCoA explained variance. Never suggests depths, pruning, or thresholds.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import (
    input_file_error_message,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .compositional import CompositionalRefused, load_feature_table
from .diversity import _pcoa_from_distance, _rarefy_matrix
from .workspace import Workspace


class PhyloRefused(Exception):
    pass


def _load_tree_text(tree_path: Path) -> tuple[str, str | None]:
    """Read Newick text from a plain file or a QIIME 2 Phylogeny .qza archive."""
    if not tree_path.is_file():
        raise PhyloRefused(f"arquivo de árvore não encontrado: {tree_path}")
    if tree_path.suffix.lower() == ".qza":
        try:
            with zipfile.ZipFile(tree_path, "r") as zf:
                nwk_names = [n for n in zf.namelist() if n.endswith("/data/tree.nwk")]
                if not nwk_names:
                    raise PhyloRefused(f".qza não contém data/tree.nwk: {tree_path}")
                nwk_name = min(nwk_names)
                uuid = nwk_name.split("/")[0]
                return zf.read(nwk_name).decode("utf-8"), uuid
        except zipfile.BadZipFile:
            raise PhyloRefused(f".qza corrompido ou inválido: {tree_path}") from None
        except UnicodeDecodeError as exc:
            raise PhyloRefused(input_file_error_message(tree_path, exc)) from None
    try:
        return tree_path.read_text(encoding="utf-8-sig"), None
    except UnicodeDecodeError as exc:
        raise PhyloRefused(input_file_error_message(tree_path, exc)) from None


def _validate_and_prepare_tree(
    tree_text: str,
    *,
    midpoint_root: bool = False,
) -> tuple[Any, dict[str, Any]]:
    from skbio import TreeNode

    if not tree_text.strip():
        raise PhyloRefused("arquivo Newick vazio")
    try:
        # ASV_1 stays ASV_1, as in QIIME 2; the default of Newick turns it into "ASV 1", which is in no table
        tree = TreeNode.read(io.StringIO(tree_text), convert_underscores=False)
    except Exception as exc:  # noqa: BLE001
        raise PhyloRefused(f"erro ao ler árvore Newick: {exc}") from None

    tip_names = [t.name for t in tree.tips()]
    if any(not n for n in tip_names):
        raise PhyloRefused("árvore contém folhas sem nome")
    if len(set(tip_names)) != len(tip_names):
        raise PhyloRefused("árvore contém nomes de folhas duplicados")
    if len(tip_names) < 2:
        raise PhyloRefused("árvore precisa de pelo menos 2 folhas")

    missing_len = 0
    neg_len = 0
    zero_len = 0
    for node in tree.traverse():
        if node.is_root():
            continue
        if node.length is None:
            missing_len += 1
        elif node.length < 0:
            neg_len += 1
        elif node.length == 0:
            zero_len += 1

    if neg_len > 0:
        raise PhyloRefused(f"árvore contém {neg_len} ramos com comprimento negativo")
    if missing_len > 0:
        raise PhyloRefused(f"árvore contém {missing_len} nós sem comprimento de ramo")

    root_children = len(tree.children)
    was_rooted = root_children == 2
    midpoint_applied = False
    if not was_rooted:
        if midpoint_root:
            tree = tree.root_at_midpoint()
            midpoint_applied = True
        else:
            raise PhyloRefused(
                f"árvore não enraizada ({root_children} filhos na raiz); forneça árvore enraizada ou --midpoint-root"
            )

    info = {
        "tree_tips_total": len(tip_names),
        "root_children_initial": root_children,
        "was_rooted": was_rooted,
        "midpoint_root_applied": midpoint_applied,
        "zero_length_branches": zero_len,
    }
    return tree, info


def _whole_counts(mat: np.ndarray) -> np.ndarray:
    """The same proportions in whole numbers: the diversity functions cut decimals, and 0.4 would be an absence.

    The factor is one for the whole table, so UniFrac, which uses proportions within each sample, does not change.
    """
    if np.array_equal(mat, np.round(mat)):
        return mat
    scaled = np.rint(mat * (2.0**50 / float(mat.sum(axis=0).max())))
    return np.where(mat > 0.0, np.maximum(scaled, 1.0), 0.0)


def run_phylo(
    ws: Workspace,
    *,
    table_path: Path,
    tree_path: Path,
    depth: int = 0,
    iterations: int = 10,
    seed: int = 42,
    prune_missing: bool = False,
    midpoint_root: bool = False,
    samples_as_rows: bool = False,
) -> dict[str, Any]:
    """Compute Faith's PD and unweighted/weighted UniFrac, write atomic outputs + ledger."""
    from skbio.diversity import alpha_diversity as sk_alpha
    from skbio.diversity import beta_diversity as sk_beta

    if depth < 0:
        raise PhyloRefused("--depth deve ser >= 0")
    if iterations < 1 or iterations > 200:
        raise PhyloRefused("--iterations deve estar entre 1 e 200")

    try:
        df = load_feature_table(table_path, samples_as_rows=samples_as_rows)
    except CompositionalRefused as exc:
        raise PhyloRefused(str(exc)) from None

    tree_text, tree_qza_uuid = _load_tree_text(tree_path)
    tree, tree_info = _validate_and_prepare_tree(tree_text, midpoint_root=midpoint_root)

    tip_set = {t.name for t in tree.tips()}
    table_features = [str(f) for f in df.index]
    common_features = [f for f in table_features if f in tip_set]
    missing_from_tree = [f for f in table_features if f not in tip_set]

    if missing_from_tree and not prune_missing:
        raise PhyloRefused(
            f"{len(missing_from_tree)} features da tabela não estão na árvore "
            f"(ex.: {', '.join(missing_from_tree[:5])}); use --prune-missing para filtrar"
        )
    if len(common_features) < 2:
        raise PhyloRefused(f"menos de 2 features em comum entre tabela e árvore ({len(common_features)})")

    raw_full = df.to_numpy(dtype=float)
    raw_totals = raw_full.sum(axis=0)
    sub_df = df.loc[common_features]
    sub_mat = sub_df.to_numpy(dtype=float)
    sub_totals = sub_mat.sum(axis=0)
    mass_pct = np.where(raw_totals > 0, 100.0 * sub_totals / np.where(raw_totals > 0, raw_totals, 1.0), 0.0)

    # Shear tree to exact common features
    sheared_tree = tree.shear(common_features)
    pruned_tips = tree_info["tree_tips_total"] - len(common_features)

    sample_names = [str(c) for c in sub_df.columns]
    if depth > 0:
        if not np.all(np.abs(sub_mat - np.round(sub_mat)) <= 1e-9):
            raise PhyloRefused("rarefação filogenética exige tabela de contagens inteiras")
        int_mat = np.round(sub_mat).astype(np.int64)
        lib_sizes = int_mat.sum(axis=0)
        keep_mask = lib_sizes >= depth
        kept_names = [s for s, k in zip(sample_names, keep_mask) if k]
        dropped = [s for s, k in zip(sample_names, keep_mask) if not k]
        if len(kept_names) < 3:
            raise PhyloRefused(f"menos de 3 amostras atingem depth={depth} após alinhamento com a árvore")
        sub_int = int_mat[:, keep_mask]
        eff_iterations = int(iterations)
    else:
        # A sample with no reads has no proportions, and its weighted UniFrac would be a number without meaning.
        keep_mask = sub_totals > 0.0
        kept_names = [s for s, k in zip(sample_names, keep_mask) if k]
        dropped = [s for s, k in zip(sample_names, keep_mask) if not k]
        if len(kept_names) < 3:
            raise PhyloRefused(f"análise filogenética exige pelo menos 3 amostras com leituras (há {len(kept_names)})")
        sub_int = _whole_counts(sub_mat[:, keep_mask])
        eff_iterations = 1

    rng = np.random.default_rng(int(seed))
    n_kept = len(kept_names)
    faith_stack = np.zeros((eff_iterations, n_kept), dtype=float)
    uu_acc = np.zeros((n_kept, n_kept), dtype=float)
    wu_acc = np.zeros((n_kept, n_kept), dtype=float)

    for it in range(eff_iterations):
        mat_it = _rarefy_matrix(sub_int, depth, rng) if depth > 0 else sub_int
        # Remove zero-sum features in this draw before Faith PD / UniFrac
        nz_mask = mat_it.sum(axis=1) > 0
        if int(nz_mask.sum()) < 2:
            raise PhyloRefused("menos de 2 features com contagem > 0 após rarefação")
        nz_taxa = [common_features[i] for i, ok in enumerate(nz_mask) if ok]
        counts_sx_f = mat_it[nz_mask, :].T  # skbio expects samples x features
        it_tree = sheared_tree if len(nz_taxa) == len(common_features) else sheared_tree.shear(nz_taxa)

        fpd = sk_alpha("faith_pd", counts_sx_f, ids=kept_names, taxa=nz_taxa, tree=it_tree, validate=False)
        faith_stack[it, :] = np.asarray(fpd.values, dtype=float)

        dm_u = sk_beta("unweighted_unifrac", counts_sx_f, ids=kept_names, taxa=nz_taxa, tree=it_tree, validate=False)
        dm_w = sk_beta("weighted_unifrac", counts_sx_f, ids=kept_names, taxa=nz_taxa, tree=it_tree, validate=False)
        uu_acc += dm_u.data
        wu_acc += dm_w.data

    uu_mat = uu_acc / eff_iterations
    wu_mat = wu_acc / eff_iterations
    faith_mean = faith_stack.mean(axis=0)
    faith_sd = faith_stack.std(axis=0, ddof=1) if eff_iterations > 1 else np.zeros(n_kept, dtype=float)
    faith_cv = np.where(faith_mean > 1e-12, 100.0 * faith_sd / np.where(faith_mean > 1e-12, faith_mean, 1.0), 0.0)

    # Write Faith's PD TSV
    fpd_lines = ["sample\tfaith_pd_mean\tfaith_pd_sd\tfaith_pd_cv_pct"]
    for i, sname in enumerate(kept_names):
        fpd_lines.append(f"{sname}\t{faith_mean[i]:.6f}\t{faith_sd[i]:.6f}\t{faith_cv[i]:.4f}")
    fpd_path = ws.metrics_dir / "phylo_faith_pd.tsv"
    fpd_sha = write_text_atomic(fpd_path, "\n".join(fpd_lines) + "\n")

    def _write_beta_outputs(name: str, D: np.ndarray) -> dict[str, Any]:
        coords, prop_exp, neg_eigs = _pcoa_from_distance(D)
        dm_path = ws.metrics_dir / f"phylo_{name}.tsv"
        dm_sha = write_text_atomic(
            dm_path,
            pd.DataFrame(D, index=kept_names, columns=kept_names).round(8).to_csv(sep="\t", index_label="sample"),
        )
        pc_cols = [f"PC{i + 1}" for i in range(coords.shape[1])]
        pc_path = ws.metrics_dir / f"phylo_{name}_pcoa.tsv"
        pc_sha = write_text_atomic(
            pc_path,
            pd.DataFrame(coords, index=kept_names, columns=pc_cols).round(8).to_csv(sep="\t", index_label="sample"),
        )
        tri = D[np.triu_indices(n_kept, k=1)]
        return {
            "distance_summary": {
                "pairs": int(tri.size),
                "min": round(float(np.min(tri)), 6),
                "median": round(float(np.median(tri)), 6),
                "mean": round(float(np.mean(tri)), 6),
                "max": round(float(np.max(tri)), 6),
            },
            "pcoa_proportion_explained": prop_exp,
            "pcoa_negative_eigenvalues_count": neg_eigs,
            "distance_matrix": {"path": str(dm_path), "sha256": dm_sha},
            "pcoa_table": {"path": str(pc_path), "sha256": pc_sha},
        }

    uu_info = _write_beta_outputs("unweighted_unifrac", uu_mat)
    wu_info = _write_beta_outputs("weighted_unifrac", wu_mat)

    sources = {
        "table": {"path": str(table_path), "sha256": sha256_file(table_path)},
        "tree": {"path": str(tree_path), "sha256": sha256_file(tree_path), "qza_uuid": tree_qza_uuid},
    }
    out_path = ws.metrics_dir / "phylo.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "depth": int(depth),
        "rarefied": depth > 0,
        "table_has_decimals": not np.array_equal(sub_mat, np.round(sub_mat)),
        "weighted_unifrac_normalized": False,
        "iterations": eff_iterations,
        "seed": int(seed),
        "samples_total": len(sample_names),
        "samples_kept": n_kept,
        "samples_dropped": len(dropped),
        "dropped_samples": dropped,
        "table_features_total": len(table_features),
        "common_features": len(common_features),
        "features_missing_from_tree": len(missing_from_tree),
        "tree_tips_pruned": int(pruned_tips),
        "read_mass_retained_pct_median": round(float(np.median(mass_pct)), 4),
        "tree": tree_info,
        "faith_pd_summary": {
            "min": round(float(np.min(faith_mean)), 6),
            "median": round(float(np.median(faith_mean)), 6),
            "mean": round(float(np.mean(faith_mean)), 6),
            "max": round(float(np.max(faith_mean)), 6),
            "iteration_cv_pct_median": round(float(np.median(faith_cv)), 4),
        },
        "faith_pd_table": {"path": str(fpd_path), "sha256": fpd_sha},
        "unweighted_unifrac": uu_info,
        "weighted_unifrac": wu_info,
        "sources": sources,
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "phylo_diversity_recorded",
        {
            "run": "phylo",
            "depth": int(depth),
            "iterations": eff_iterations,
            "seed": int(seed),
            "samples_kept": n_kept,
            "samples_dropped": len(dropped),
            "common_features": len(common_features),
            "features_missing_from_tree": len(missing_from_tree),
            "faith_pd_median": payload["faith_pd_summary"]["median"],
            "sources": sources,
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {"output": {"path": str(out_path), "sha256": out_sha}, **payload}
