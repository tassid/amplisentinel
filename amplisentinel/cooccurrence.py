"""Compositional microbial co-occurrence network and node centrality analysis.

`amplisentinel cooccurrence` builds a CLR-based microbial association network
from a raw feature count table with researcher-declared prevalence filtering
(`>=`), correlation method (`clr_spearman` or `clr_pearson`), edge cutoffs
(`--min-abs-corr` and `--max-fdr`), optional bootstrap edge stability, and pure-
Python graph analytics (degree, weighted degree, Brandes betweenness centrality,
eigenvector centrality, hub quantile, connected components, global clustering
coefficient) plus GraphML export.

Reports mathematical associations and topology only; never interprets edges as
ecological competition or cooperation.
"""

from __future__ import annotations

from collections import deque
from functools import cache
from itertools import permutations as permutations_of
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
from scipy import linalg, stats
from scipy.sparse import csgraph, csr_matrix

from .choices import COOCCURRENCE_CORR_METHODS as CORR_METHODS
from .common import (
    column_separator,
    read_metadata,
    round_p,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .compositional import CompositionalRefused, compute_clr, load_feature_table
from .permdisp import _bh_adjust
from .workspace import Workspace

# Up to this many samples the t approximation for Spearman is far off (4 samples in the same order give p = 0
# instead of 2/24), so the p-value comes from all possible orders.
MAX_EXACT_SAMPLES = 8


class CooccurrenceRefused(Exception):
    """Co-occurrence network calculation could not start."""


def _defined_pairs(X: np.ndarray, iu: np.ndarray, ju: np.ndarray) -> np.ndarray:
    """Mask of feature pairs whose correlation is defined (both rows vary across samples).

    A zero-variance row makes Pearson/Spearman 0/0; such pairs are left out of the
    test family (and of the BH correction) instead of being counted as r=0, p=1.
    """
    const = np.ptp(X, axis=1) <= 1e-12
    return ~(const[iu] | const[ju])


def _bh_on_defined(raw_p: list[float], defined: np.ndarray) -> list[float]:
    """BH-adjust only the defined pairs; undefined pairs get NaN."""
    q = [float("nan")] * len(raw_p)
    idx = [k for k in range(len(raw_p)) if defined[k]]
    if idx:
        for k, qk in zip(idx, _bh_adjust([raw_p[k] for k in idx])):
            q[k] = float(qk)
    return q


@cache
def _exact_abs_rho(n: int) -> np.ndarray:
    """Sorted |rho| of all n! orders of n ranks without ties: the exact null distribution of Spearman."""
    ranks = np.arange(n) - (n - 1) / 2
    orders = np.array(list(permutations_of(range(n))), dtype=np.int8)
    return np.sort(np.abs(ranks[orders] @ ranks) / float(ranks @ ranks))


def _corr_and_pvalues(X: np.ndarray, method: str) -> tuple[np.ndarray, np.ndarray]:
    """Compute pairwise correlation matrix and two-sided p-value matrix for (n_features x n_samples)."""
    p, n = X.shape
    # Zero-variance rows give 0/0; callers exclude those pairs via _defined_pairs.
    with np.errstate(invalid="ignore", divide="ignore"):
        if method == "clr_spearman":
            ranked = np.apply_along_axis(stats.rankdata, 1, X)
            R = np.corrcoef(ranked)
        else:
            R = np.corrcoef(X)
    R = np.nan_to_num(R, nan=0.0)
    R = np.clip(0.5 * (R + R.T), -1.0, 1.0)
    np.fill_diagonal(R, 1.0)

    df = n - 2
    P = np.ones((p, p), dtype=float)
    if df > 0:
        iu, ju = np.triu_indices(p, k=1)
        r_vals = R[iu, ju]
        denom = np.clip(1.0 - r_vals ** 2, 1e-15, None)
        t_vals = np.abs(r_vals) * np.sqrt(df / denom)
        p_vals = 2.0 * stats.t.sf(t_vals, df)
        p_vals = np.where(np.abs(r_vals) >= 1.0 - 1e-12, 0.0, p_vals)
        if method == "clr_spearman" and n <= MAX_EXACT_SAMPLES:
            null = _exact_abs_rho(n)
            p_vals = 1.0 - np.searchsorted(null, np.abs(r_vals) - 1e-9) / len(null)
        P[iu, ju] = p_vals
        P[ju, iu] = p_vals
    return R, P


def _brandes_betweenness(n: int, adj: list[list[int]]) -> np.ndarray:
    """Exact unweighted Brandes betweenness centrality, normalized for undirected graphs."""
    cb = np.zeros(n, dtype=float)
    for s in range(n):
        stack: list[int] = []
        pred: list[list[int]] = [[] for _ in range(n)]
        sigma = np.zeros(n, dtype=float)
        sigma[s] = 1.0
        dist = np.full(n, -1, dtype=int)
        dist[s] = 0
        q: deque[int] = deque([s])
        while q:
            v = q.popleft()
            stack.append(v)
            for w in adj[v]:
                if dist[w] < 0:
                    q.append(w)
                    dist[w] = dist[v] + 1
                if dist[w] == dist[v] + 1:
                    sigma[w] += sigma[v]
                    pred[w].append(v)
        delta = np.zeros(n, dtype=float)
        while stack:
            w = stack.pop()
            for v in pred[w]:
                if sigma[w] > 0:
                    delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
            if w != s:
                cb[w] += delta[w]
    if n > 2:
        cb /= float((n - 1) * (n - 2))
    else:
        cb[:] = 0.0
    return cb


def _eigenvector_centrality(W: np.ndarray) -> np.ndarray:
    """Leading eigenvector of the weighted network, of length 1 and never negative.

    Solved exactly, one connected part at a time: repeated multiplication swings between two answers in star
    and chain shaped networks. Parts tied for the largest eigenvalue share the result, each in proportion to
    the sum of its own vector.
    """
    n = W.shape[0]
    out = np.zeros(n, dtype=float)
    n_parts, part = csgraph.connected_components(csr_matrix(W), directed=False)
    found: list[tuple[float, np.ndarray, np.ndarray]] = []
    for size, k in zip(np.bincount(part, minlength=n_parts), range(n_parts)):
        if size < 2:
            continue
        members = np.flatnonzero(part == k)
        top = len(members) - 1
        value, vector = linalg.eigh(W[np.ix_(members, members)], subset_by_index=[top, top])
        found.append((float(value[0]), members, np.abs(vector[:, 0])))
    if not found:
        return out
    largest = max(value for value, _, _ in found)
    for value, members, vector in found:
        if value >= largest * (1.0 - 1e-9):
            out[members] = vector * vector.sum()
    return out / np.linalg.norm(out)


def _connected_components(n: int, adj: list[list[int]]) -> list[list[int]]:
    visited = [False] * n
    comps: list[list[int]] = []
    for i in range(n):
        if visited[i]:
            continue
        comp: list[int] = []
        q: deque[int] = deque([i])
        visited[i] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        comps.append(comp)
    comps.sort(key=len, reverse=True)
    return comps


def _global_transitivity(n: int, adj_sets: list[set[int]]) -> float:
    triangles_x3 = 0
    triples = 0
    for u in range(n):
        nbrs = adj_sets[u]
        d = len(nbrs)
        if d < 2:
            continue
        triples += d * (d - 1) // 2
        nbr_list = list(nbrs)
        for i in range(d):
            vi = nbr_list[i]
            for j in range(i + 1, d):
                if nbr_list[j] in adj_sets[vi]:
                    triangles_x3 += 1
    return float(triangles_x3 / triples) if triples > 0 else 0.0


def _render_graphml(nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> str:
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
        '  <key id="d_deg" for="node" attr.name="degree" attr.type="int"/>',
        '  <key id="d_bet" for="node" attr.name="betweenness" attr.type="double"/>',
        '  <key id="d_eig" for="node" attr.name="eigenvector" attr.type="double"/>',
        '  <key id="d_r" for="edge" attr.name="correlation" attr.type="double"/>',
        '  <key id="d_q" for="edge" attr.name="q_value" attr.type="double"/>',
        '  <key id="d_sign" for="edge" attr.name="sign" attr.type="string"/>',
        '  <graph id="cooccurrence" edgedefault="undirected">',
    ]
    for nd in nodes:
        nid = escape(nd["feature_id"])
        lines.append(f'    <node id="{nid}">')
        lines.append(f'      <data key="d_deg">{nd["degree"]}</data>')
        lines.append(f'      <data key="d_bet">{nd["betweenness_centrality"]}</data>')
        lines.append(f'      <data key="d_eig">{nd["eigenvector_centrality"]}</data>')
        lines.append("    </node>")
    for idx, ed in enumerate(edges, 1):
        s = escape(ed["source"])
        t = escape(ed["target"])
        lines.append(f'    <edge id="e{idx}" source="{s}" target="{t}">')
        lines.append(f'      <data key="d_r">{ed["correlation"]}</data>')
        lines.append(f'      <data key="d_q">{ed["q_value"]}</data>')
        lines.append(f'      <data key="d_sign">{ed["sign"]}</data>')
        lines.append("    </edge>")
    lines.append("  </graph>")
    lines.append("</graphml>")
    return "\n".join(lines) + "\n"


def run_cooccurrence(
    ws: Workspace,
    *,
    table_path: Path,
    min_prevalence: float = 0.2,
    pseudocount: float = 0.5,
    method: str = "clr_spearman",
    min_abs_corr: float = 0.5,
    max_fdr: float = 0.05,
    hub_quantile: float = 0.95,
    bootstrap_reps: int = 0,
    seed: int = 42,
    samples_as_rows: bool = False,
) -> dict[str, Any]:
    """Build compositional CLR co-occurrence network, compute topology, and log to ledger."""
    if method not in CORR_METHODS:
        raise CooccurrenceRefused(f"método inválido: {method}; aceitos: {', '.join(CORR_METHODS)}")
    if not (0.0 <= min_abs_corr <= 1.0):
        raise CooccurrenceRefused("min_abs_corr precisa estar entre 0.0 e 1.0")
    if not (0.0 < max_fdr <= 1.0):
        raise CooccurrenceRefused("max_fdr precisa estar entre 0 e 1")
    if not (0.0 < hub_quantile <= 1.0):
        raise CooccurrenceRefused("hub_quantile precisa estar entre 0 e 1")
    if bootstrap_reps < 0:
        raise CooccurrenceRefused("bootstrap_reps precisa ser >= 0")

    try:
        raw_df = load_feature_table(table_path, samples_as_rows=samples_as_rows)
        if raw_df.shape[1] < 4:
            raise CooccurrenceRefused("rede de coocorrência precisa de pelo menos 4 amostras")
        _, clr_df, filt_stats = compute_clr(
            raw_df,
            min_prevalence=min_prevalence,
            pseudocount=pseudocount,
            zero_method="pseudocount",
        )
    except CompositionalRefused as exc:
        raise CooccurrenceRefused(str(exc)) from None

    feat_ids = list(clr_df.index)
    X = clr_df.to_numpy(dtype=float)
    p, n = X.shape

    R, P = _corr_and_pvalues(X, method)
    iu, ju = np.triu_indices(p, k=1)
    raw_p = [float(P[i, j]) for i, j in zip(iu, ju)]
    defined = _defined_pairs(X, iu, ju)
    q_vals = _bh_on_defined(raw_p, defined)
    zero_var_ids = [feat_ids[i] for i in np.flatnonzero(np.ptp(X, axis=1) <= 1e-12)] if p else []

    # Optional bootstrap edge stability (resample samples with replacement)
    boot_counts = np.zeros(len(iu), dtype=int)
    if bootstrap_reps > 0:
        rng = np.random.default_rng(seed)
        for _ in range(bootstrap_reps):
            idx = rng.integers(0, n, size=n)
            Rb, Pb = _corr_and_pvalues(X[:, idx], method)
            pb_list = [float(Pb[i, j]) for i, j in zip(iu, ju)]
            defined_b = _defined_pairs(X[:, idx], iu, ju)
            qb_list = _bh_on_defined(pb_list, defined_b)
            for k, (i, j) in enumerate(zip(iu, ju)):
                if defined_b[k] and abs(float(Rb[i, j])) >= min_abs_corr and qb_list[k] <= max_fdr:
                    boot_counts[k] += 1

    edges: list[dict[str, Any]] = []
    adj: list[list[int]] = [[] for _ in range(p)]
    adj_sets: list[set[int]] = [set() for _ in range(p)]
    W = np.zeros((p, p), dtype=float)
    pos_deg = np.zeros(p, dtype=int)
    neg_deg = np.zeros(p, dtype=int)
    w_deg = np.zeros(p, dtype=float)

    for k, (i, j) in enumerate(zip(iu, ju)):
        if not defined[k]:
            continue
        r_ij = float(R[i, j])
        q_ij = float(q_vals[k])
        if abs(r_ij) >= min_abs_corr and q_ij <= max_fdr:
            sign = "positive" if r_ij >= 0 else "negative"
            stab = round(float(boot_counts[k] / bootstrap_reps), 4) if bootstrap_reps > 0 else None
            edges.append(
                {
                    "source": feat_ids[i],
                    "target": feat_ids[j],
                    "correlation": round(r_ij, 6),
                    "abs_correlation": round(abs(r_ij), 6),
                    "p_value": round_p(raw_p[k], 6),
                    "q_value": round_p(q_ij, 6),
                    "sign": sign,
                    "bootstrap_stability": stab,
                }
            )
            adj[i].append(j)
            adj[j].append(i)
            adj_sets[i].add(j)
            adj_sets[j].add(i)
            W[i, j] = abs(r_ij)
            W[j, i] = abs(r_ij)
            w_deg[i] += abs(r_ij)
            w_deg[j] += abs(r_ij)
            if r_ij >= 0:
                pos_deg[i] += 1
                pos_deg[j] += 1
            else:
                neg_deg[i] += 1
                neg_deg[j] += 1

    edges.sort(key=lambda e: (-e["abs_correlation"], e["source"], e["target"]))
    betweenness = _brandes_betweenness(p, adj)
    eigenvector = _eigenvector_centrality(W)
    comps = _connected_components(p, adj)
    transitivity = _global_transitivity(p, adj_sets)

    max_possible_edges = p * (p - 1) // 2
    density = float(len(edges) / max_possible_edges) if max_possible_edges > 0 else 0.0
    pos_edges = sum(1 for e in edges if e["sign"] == "positive")
    neg_edges = len(edges) - pos_edges

    eig_thresh = float(np.quantile(eigenvector, hub_quantile)) if p > 0 and len(edges) > 0 else float("inf")
    nodes: list[dict[str, Any]] = []
    for i, fid in enumerate(feat_ids):
        deg = len(adj[i])
        is_hub = bool(deg > 0 and eigenvector[i] >= eig_thresh - 1e-12)
        nodes.append(
            {
                "feature_id": fid,
                "degree": deg,
                "positive_degree": int(pos_deg[i]),
                "negative_degree": int(neg_deg[i]),
                "weighted_degree": round(float(w_deg[i]), 6),
                "betweenness_centrality": round(float(betweenness[i]), 6),
                "eigenvector_centrality": round(float(eigenvector[i]), 6),
                "above_hub_quantile": is_hub,
            }
        )
    nodes.sort(key=lambda nd: (-nd["degree"], -nd["eigenvector_centrality"], nd["feature_id"]))

    edges_df = pd.DataFrame(
        edges,
        columns=[
            "source",
            "target",
            "correlation",
            "abs_correlation",
            "p_value",
            "q_value",
            "sign",
            "bootstrap_stability",
        ],
    )
    nodes_df = pd.DataFrame(nodes)

    edges_path = ws.metrics_dir / "cooccurrence_edges.tsv"
    nodes_path = ws.metrics_dir / "cooccurrence_nodes.tsv"
    graphml_path = ws.metrics_dir / "cooccurrence.graphml"
    edges_sha = write_text_atomic(edges_path, edges_df.to_csv(sep="\t", index=False))
    nodes_sha = write_text_atomic(nodes_path, nodes_df.to_csv(sep="\t", index=False))
    graphml_sha = write_text_atomic(graphml_path, _render_graphml(nodes, edges))

    hub_nodes = [nd["feature_id"] for nd in nodes if nd["above_hub_quantile"]]
    topology = {
        "nodes_count": p,
        "edges_count": len(edges),
        "positive_edges": pos_edges,
        "negative_edges": neg_edges,
        "positive_edge_pct": round(100.0 * pos_edges / len(edges), 4) if edges else 0.0,
        "density": round(density, 6),
        "connected_components": len(comps),
        "largest_component_size": len(comps[0]) if comps else 0,
        "isolated_nodes": sum(1 for nd in nodes if nd["degree"] == 0),
        "global_clustering_transitivity": round(transitivity, 6),
        "mean_degree": round(float(np.mean([nd["degree"] for nd in nodes])), 4) if nodes else 0.0,
        "hub_quantile": float(hub_quantile),
        "hub_nodes": hub_nodes,
    }

    source = {"path": str(table_path), "sha256": sha256_file(table_path)}
    out_path = ws.metrics_dir / "cooccurrence.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "method": method,
        "min_prevalence": float(min_prevalence),
        "pseudocount": float(pseudocount),
        "min_abs_corr": float(min_abs_corr),
        "max_fdr": float(max_fdr),
        "bootstrap_reps": int(bootstrap_reps),
        "seed": int(seed),
        "samples_used": n,
        "taxa_before_filter": filt_stats["taxa_before"],
        "zero_variance_taxa": zero_var_ids,
        "zero_variance_taxa_count": len(zero_var_ids),
        "pairs_total": len(iu),
        "pairs_tested": int(defined.sum()),
        "pairs_undefined": int(len(iu) - defined.sum()),
        "topology": topology,
        "source": source,
        "edges_table": {"path": str(edges_path), "sha256": edges_sha},
        "nodes_table": {"path": str(nodes_path), "sha256": nodes_sha},
        "graphml": {"path": str(graphml_path), "sha256": graphml_sha},
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "cooccurrence_recorded",
        {
            "run": "cooccurrence",
            "method": method,
            "min_prevalence": float(min_prevalence),
            "pseudocount": float(pseudocount),
            "min_abs_corr": float(min_abs_corr),
            "max_fdr": float(max_fdr),
            "bootstrap_reps": int(bootstrap_reps),
            "seed": int(seed),
            "topology": topology,
            "pairs_tested": payload["pairs_tested"],
            "pairs_undefined": payload["pairs_undefined"],
            "source": source,
            "edges_table": payload["edges_table"],
            "nodes_table": payload["nodes_table"],
            "graphml": payload["graphml"],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {
        "output": {"path": str(out_path), "sha256": out_sha},
        **payload,
    }


def _network_metrics_from_clr(
    X: np.ndarray,
    *,
    method: str,
    min_abs_corr: float,
    max_fdr: float,
    hub_quantile: float,
) -> dict[str, Any]:
    p = X.shape[0]
    R, P = _corr_and_pvalues(X, method)
    iu, ju = np.triu_indices(p, k=1)
    defined = _defined_pairs(X, iu, ju)
    q_vals = _bh_on_defined(P[iu, ju].tolist(), defined)

    adj: list[list[int]] = [[] for _ in range(p)]
    adj_sets: list[set[int]] = [set() for _ in range(p)]
    W = np.zeros((p, p), dtype=float)
    edge_map: dict[tuple[int, int], float] = {}
    pos_edges = 0
    for k, (i, j) in enumerate(zip(iu.tolist(), ju.tolist())):
        r_ij = float(R[i, j])
        if defined[k] and abs(r_ij) >= min_abs_corr and q_vals[k] <= max_fdr:
            edge_map[(i, j)] = r_ij
            adj[i].append(j)
            adj[j].append(i)
            adj_sets[i].add(j)
            adj_sets[j].add(i)
            W[i, j] = abs(r_ij)
            W[j, i] = abs(r_ij)
            if r_ij >= 0:
                pos_edges += 1

    deg = np.array([len(a) for a in adj], dtype=float)
    bet = _brandes_betweenness(p, adj)
    eig = _eigenvector_centrality(W)
    comps = _connected_components(p, adj)
    trans = _global_transitivity(p, adj_sets)
    max_e = p * (p - 1) // 2
    n_e = len(edge_map)
    density = float(n_e / max_e) if max_e > 0 else 0.0
    pos_pct = (100.0 * pos_edges / n_e) if n_e > 0 else 0.0
    eig_thresh = float(np.quantile(eig, hub_quantile)) if p > 0 and n_e > 0 else float("inf")
    hubs = {i for i in range(p) if deg[i] > 0 and eig[i] >= eig_thresh - 1e-12}

    return {
        "R": R,
        "defined": defined,
        "edge_map": edge_map,
        "degree": deg,
        "betweenness": bet,
        "eigenvector": eig,
        "hubs": hubs,
        "summary": {
            "nodes_count": p,
            "edges_count": n_e,
            "positive_edges": pos_edges,
            "negative_edges": n_e - pos_edges,
            "positive_edge_pct": round(pos_pct, 4),
            "density": round(density, 6),
            "connected_components": len(comps),
            "global_clustering_transitivity": round(trans, 6),
            "mean_degree": round(float(deg.mean()), 4) if p > 0 else 0.0,
        },
    }


def run_cooccurrence_compare(
    ws: Workspace,
    *,
    table_path: Path,
    metadata_path: Path,
    group_col: str = "diagnosis",
    group_a: str | None = None,
    group_b: str | None = None,
    min_prevalence: float = 0.2,
    pseudocount: float = 0.5,
    method: str = "clr_spearman",
    min_abs_corr: float = 0.3,
    max_fdr: float = 0.05,
    hub_quantile: float = 0.9,
    permutations: int = 99,
    seed: int = 42,
    samples_as_rows: bool = False,
) -> dict[str, Any]:
    """Compare two group co-occurrence networks on a shared taxon set with permutation tests."""
    if method not in CORR_METHODS:
        raise CooccurrenceRefused(f"método inválido: {method}; aceitos: {', '.join(CORR_METHODS)}")
    if not (0.0 <= min_abs_corr <= 1.0):
        raise CooccurrenceRefused("--min-abs-corr deve estar entre 0 e 1")
    if not (0.0 < max_fdr <= 1.0):
        raise CooccurrenceRefused("--max-fdr deve estar entre 0 e 1")
    if not (0.0 < hub_quantile <= 1.0):
        raise CooccurrenceRefused("--hub-quantile deve estar entre 0 e 1")
    if permutations < 19 or permutations > 2000:
        raise CooccurrenceRefused("--permutations deve estar entre 19 e 2000")
    if not metadata_path.is_file():
        raise CooccurrenceRefused(f"arquivo de metadados não encontrado: {metadata_path}")

    try:
        df = load_feature_table(table_path, samples_as_rows=samples_as_rows)
    except CompositionalRefused as exc:
        raise CooccurrenceRefused(str(exc)) from None

    sep_m = column_separator(metadata_path)
    meta = read_metadata(metadata_path, CooccurrenceRefused, sep=sep_m)
    first_col = meta.columns[0]
    meta = meta.loc[~meta[first_col].astype(str).str.strip().str.startswith("#q2:")].copy()
    meta[first_col] = meta[first_col].astype(str).str.strip()
    meta = meta.set_index(first_col)
    if group_col not in meta.columns:
        raise CooccurrenceRefused(f"coluna de grupo ausente nos metadados: {group_col}")

    common = [s for s in df.columns if s in meta.index]
    grps = meta.loc[common, group_col].fillna("").astype(str).str.strip()
    levels = sorted(v for v in grps.unique().tolist() if v and v.lower() not in {"na", "nan", "none"})
    if group_a is None or group_b is None:
        if len(levels) != 2:
            raise CooccurrenceRefused(
                f"informe --group-a e --group-b quando {group_col} não tem exatamente 2 níveis (encontrados: {levels})"
            )
        ga, gb = levels[0], levels[1]
    else:
        ga, gb = group_a, group_b
        if ga == gb:
            raise CooccurrenceRefused("--group-a e --group-b devem ser distintos")

    s_a = [s for s in common if grps.loc[s] == ga]
    s_b = [s for s in common if grps.loc[s] == gb]
    if len(s_a) < 4 or len(s_b) < 4:
        raise CooccurrenceRefused(
            f"cada grupo exige pelo menos 4 amostras ({ga}={len(s_a)}, {gb}={len(s_b)})"
        )

    pooled_samples = s_a + s_b
    sub_df = df[pooled_samples]
    try:
        _, clr_df, filt_stats = compute_clr(
            sub_df,
            min_prevalence=min_prevalence,
            pseudocount=pseudocount,
            zero_method="pseudocount",
        )
    except CompositionalRefused as exc:
        raise CooccurrenceRefused(str(exc)) from None

    feat_ids = [str(f) for f in clr_df.index]
    p = len(feat_ids)
    if p < 3:
        raise CooccurrenceRefused(f"pelo menos 3 táxons compartilhados necessários após filtro (obtidos: {p})")

    X_all = clr_df.to_numpy(dtype=float)
    n_a = len(s_a)
    n_b = len(s_b)
    n_tot = n_a + n_b

    net_a = _network_metrics_from_clr(
        X_all[:, :n_a], method=method, min_abs_corr=min_abs_corr, max_fdr=max_fdr, hub_quantile=hub_quantile
    )
    net_b = _network_metrics_from_clr(
        X_all[:, n_a:], method=method, min_abs_corr=min_abs_corr, max_fdr=max_fdr, hub_quantile=hub_quantile
    )

    # Observed global differences (A - B)
    obs_glob = {
        "density": net_a["summary"]["density"] - net_b["summary"]["density"],
        "global_clustering_transitivity": (
            net_a["summary"]["global_clustering_transitivity"]
            - net_b["summary"]["global_clustering_transitivity"]
        ),
        "positive_edge_pct": net_a["summary"]["positive_edge_pct"] - net_b["summary"]["positive_edge_pct"],
        "mean_degree": net_a["summary"]["mean_degree"] - net_b["summary"]["mean_degree"],
    }
    obs_d_deg = net_a["degree"] - net_b["degree"]
    obs_d_bet = net_a["betweenness"] - net_b["betweenness"]
    obs_d_eig = net_a["eigenvector"] - net_b["eigenvector"]

    ge_glob = {k: 0 for k in obs_glob}
    ge_deg = np.zeros(p, dtype=int)
    ge_bet = np.zeros(p, dtype=int)
    ge_eig = np.zeros(p, dtype=int)

    rng = np.random.default_rng(int(seed))
    for _ in range(permutations):
        perm = rng.permutation(n_tot)
        pa = _network_metrics_from_clr(
            X_all[:, perm[:n_a]],
            method=method,
            min_abs_corr=min_abs_corr,
            max_fdr=max_fdr,
            hub_quantile=hub_quantile,
        )
        pb = _network_metrics_from_clr(
            X_all[:, perm[n_a:]],
            method=method,
            min_abs_corr=min_abs_corr,
            max_fdr=max_fdr,
            hub_quantile=hub_quantile,
        )
        for k, obs_k in obs_glob.items():
            diff_p = pa["summary"][k] - pb["summary"][k]
            if abs(diff_p) >= abs(obs_k) - 1e-12:
                ge_glob[k] += 1
        ge_deg += (np.abs(pa["degree"] - pb["degree"]) >= np.abs(obs_d_deg) - 1e-12).astype(int)
        ge_bet += (np.abs(pa["betweenness"] - pb["betweenness"]) >= np.abs(obs_d_bet) - 1e-12).astype(int)
        ge_eig += (np.abs(pa["eigenvector"] - pb["eigenvector"]) >= np.abs(obs_d_eig) - 1e-12).astype(int)

    global_comparison = {
        k: {
            "group_a": net_a["summary"][k],
            "group_b": net_b["summary"][k],
            "diff_a_minus_b": round(float(obs_glob[k]), 6),
            "p_value": round(float((ge_glob[k] + 1) / (permutations + 1)), 6),
        }
        for k in obs_glob
    }

    # Edge set & hub set overlap
    ea = set(net_a["edge_map"])
    eb = set(net_b["edge_map"])
    e_inter = ea & eb
    e_union = ea | eb
    edge_jaccard = (len(e_inter) / float(len(e_union))) if e_union else 0.0
    sign_flipped = sum(1 for k in e_inter if net_a["edge_map"][k] * net_b["edge_map"][k] < 0)

    ha, hb = net_a["hubs"], net_b["hubs"]
    h_union = ha | hb
    hub_jaccard = (len(ha & hb) / float(len(h_union))) if h_union else 0.0

    # Per-node differential centrality with BH FDR
    p_deg = [(int(ge_deg[i]) + 1) / float(permutations + 1) for i in range(p)]
    p_bet = [(int(ge_bet[i]) + 1) / float(permutations + 1) for i in range(p)]
    p_eig = [(int(ge_eig[i]) + 1) / float(permutations + 1) for i in range(p)]
    q_deg = _bh_adjust(p_deg)
    q_bet = _bh_adjust(p_bet)
    q_eig = _bh_adjust(p_eig)

    node_rows: list[dict[str, Any]] = []
    for i, fid in enumerate(feat_ids):
        node_rows.append(
            {
                "feature_id": fid,
                "degree_a": int(net_a["degree"][i]),
                "degree_b": int(net_b["degree"][i]),
                "delta_degree": int(obs_d_deg[i]),
                "p_degree": round_p(p_deg[i], 6),
                "q_degree_bh": round_p(q_deg[i], 6),
                "betweenness_a": round(float(net_a["betweenness"][i]), 6),
                "betweenness_b": round(float(net_b["betweenness"][i]), 6),
                "delta_betweenness": round(float(obs_d_bet[i]), 6),
                "p_betweenness": round_p(p_bet[i], 6),
                "q_betweenness_bh": round_p(q_bet[i], 6),
                "eigenvector_a": round(float(net_a["eigenvector"][i]), 6),
                "eigenvector_b": round(float(net_b["eigenvector"][i]), 6),
                "delta_eigenvector": round(float(obs_d_eig[i]), 6),
                "p_eigenvector": round_p(p_eig[i], 6),
                "q_eigenvector_bh": round_p(q_eig[i], 6),
            }
        )
    node_rows.sort(key=lambda r: (r["p_degree"], r["feature_id"]))

    # Per-edge Fisher-z differential correlation across all pairs in union (or all pairs)
    iu, ju = np.triu_indices(p, k=1)
    # Variance of the Fisher z of a Spearman correlation: 1.06 / (n - 3) (Fieller, Hartley and Pearson, 1957)
    unit = 1.06 if method == "clr_spearman" else 1.0
    se_z = float(np.sqrt(unit / (n_a - 3) + unit / (n_b - 3)))
    r_a = np.where(net_a["defined"], net_a["R"][iu, ju], np.nan)
    r_b = np.where(net_b["defined"], net_b["R"][iu, ju], np.nan)
    z_all = (np.arctanh(np.clip(r_a, -0.999999, 0.999999)) - np.arctanh(np.clip(r_b, -0.999999, 0.999999))) / se_z
    both = net_a["defined"] & net_b["defined"]
    raw_ep = 2.0 * stats.norm.sf(np.abs(z_all))
    q_ep = _bh_on_defined(raw_ep.tolist(), both)
    edge_rows: list[dict[str, Any]] = []
    for k, (i, j) in enumerate(zip(iu.tolist(), ju.tolist())):
        edge_rows.append(
            {
                "source": feat_ids[i],
                "target": feat_ids[j],
                "r_a": round(float(r_a[k]), 6),
                "r_b": round(float(r_b[k]), 6),
                "delta_r": round(float(r_a[k] - r_b[k]), 6),
                "fisher_z": round(float(z_all[k]), 6),
                "p_value": round_p(float(raw_ep[k]), 6),
                "in_net_a": (i, j) in ea,
                "in_net_b": (i, j) in eb,
                "q_value_bh": round_p(q_ep[k], 6),
            }
        )
    edge_rows.sort(key=lambda r: (np.isnan(r["p_value"]), r["p_value"], r["source"], r["target"]))

    nodes_path = ws.metrics_dir / "cooccurrence_compare_nodes.tsv"
    edges_path = ws.metrics_dir / "cooccurrence_compare_edges.tsv"
    nodes_sha = write_text_atomic(nodes_path, pd.DataFrame(node_rows).to_csv(sep="\t", index=False))
    edges_sha = write_text_atomic(edges_path, pd.DataFrame(edge_rows).to_csv(sep="\t", index=False))

    sources = {
        "table": {"path": str(table_path), "sha256": sha256_file(table_path)},
        "metadata": {"path": str(metadata_path), "sha256": sha256_file(metadata_path)},
    }
    out_path = ws.metrics_dir / "cooccurrence_compare.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "group_col": group_col,
        "group_a": ga,
        "group_b": gb,
        "n_group_a": n_a,
        "n_group_b": n_b,
        "shared_taxa_count": p,
        "pairs_total": len(iu),
        "pairs_undefined": int(len(iu) - both.sum()),
        "taxa_before_filter": filt_stats["taxa_before"],
        "method": method,
        "min_prevalence": float(min_prevalence),
        "min_abs_corr": float(min_abs_corr),
        "max_fdr": float(max_fdr),
        "permutations": int(permutations),
        "seed": int(seed),
        "network_a": net_a["summary"],
        "network_b": net_b["summary"],
        "overlap": {
            "shared_edges": len(e_inter),
            "only_group_a_edges": len(ea - eb),
            "only_group_b_edges": len(eb - ea),
            "edge_jaccard": round(edge_jaccard, 6),
            "sign_flipped_shared_edges": sign_flipped,
            "hub_jaccard": round(hub_jaccard, 6),
        },
        "global_comparison": global_comparison,
        "diff_edges_q_below_0_05": sum(1 for r in edge_rows if r["q_value_bh"] < 0.05),
        "sources": sources,
        "nodes_table": {"path": str(nodes_path), "sha256": nodes_sha},
        "edges_table": {"path": str(edges_path), "sha256": edges_sha},
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "cooccurrence_compared",
        {
            "run": "cooccurrence_compare",
            "group_col": group_col,
            "group_a": ga,
            "group_b": gb,
            "n_group_a": n_a,
            "n_group_b": n_b,
            "shared_taxa_count": p,
            "permutations": int(permutations),
            "seed": int(seed),
            "overlap": payload["overlap"],
            "sources": sources,
            "nodes_table": payload["nodes_table"],
            "edges_table": payload["edges_table"],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {"output": {"path": str(out_path), "sha256": out_sha}, **payload}
