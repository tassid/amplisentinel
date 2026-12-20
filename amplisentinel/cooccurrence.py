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
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
from scipy import stats

from .common import sha256_file, utc_iso, write_json_atomic, write_text_atomic
from .compositional import CompositionalRefused, compute_clr, load_feature_table
from .permdisp import _bh_adjust
from .workspace import Workspace

CORR_METHODS = ("clr_spearman", "clr_pearson")


class CooccurrenceRefused(Exception):
    """Co-occurrence network calculation could not start."""


def _corr_and_pvalues(X: np.ndarray, method: str) -> tuple[np.ndarray, np.ndarray]:
    """Compute pairwise correlation matrix and two-sided p-value matrix for (n_features x n_samples)."""
    p, n = X.shape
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


def _eigenvector_centrality(W: np.ndarray, max_iter: int = 200, tol: float = 1e-8) -> np.ndarray:
    n = W.shape[0]
    if n == 0 or float(W.sum()) <= 1e-15:
        return np.zeros(n, dtype=float)
    v = np.ones(n, dtype=float) / np.sqrt(n)
    for _ in range(max_iter):
        v_next = W @ v
        norm = float(np.linalg.norm(v_next))
        if norm <= 1e-15:
            return np.zeros(n, dtype=float)
        v_next /= norm
        if float(np.linalg.norm(v_next - v)) < tol:
            return v_next
        v = v_next
    return v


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
    q_vals = _bh_adjust(raw_p)

    # Optional bootstrap edge stability (resample samples with replacement)
    boot_counts = np.zeros(len(iu), dtype=int)
    if bootstrap_reps > 0:
        rng = np.random.default_rng(seed)
        for _ in range(bootstrap_reps):
            idx = rng.integers(0, n, size=n)
            Rb, Pb = _corr_and_pvalues(X[:, idx], method)
            pb_list = [float(Pb[i, j]) for i, j in zip(iu, ju)]
            qb_list = _bh_adjust(pb_list)
            for k, (i, j) in enumerate(zip(iu, ju)):
                if abs(float(Rb[i, j])) >= min_abs_corr and qb_list[k] <= max_fdr:
                    boot_counts[k] += 1

    edges: list[dict[str, Any]] = []
    adj: list[list[int]] = [[] for _ in range(p)]
    adj_sets: list[set[int]] = [set() for _ in range(p)]
    W = np.zeros((p, p), dtype=float)
    pos_deg = np.zeros(p, dtype=int)
    neg_deg = np.zeros(p, dtype=int)
    w_deg = np.zeros(p, dtype=float)

    for k, (i, j) in enumerate(zip(iu, ju)):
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
                    "p_value": round(raw_p[k], 6),
                    "q_value": round(q_ij, 6),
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
