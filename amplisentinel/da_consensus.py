"""Multi-method differential abundance consensus engine.

`amplisentinel da-consensus` ingests result tables from two or more
differential abundance methods (for example `ancombc`, `clr_mw`, `clr_welch`,
MaAsLin2, ALDEx2, LinDA), aligns features across tables, applies a single
researcher-declared FDR cutoff (`--alpha`), and reports:
- Per-feature count of methods with `q <= alpha` and direction consistency
  (all methods agreeing on `up` or `down`).
- Exact counts of features detected by 1, 2, ..., K methods.
- Pairwise Jaccard overlap and sign-agreement matrix between every pair of
  methods.

Numbers and overlap counts only; never declares a taxon validated or fragile.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any

import pandas as pd

from .common import read_tsv, sha256_file, utc_iso, write_json_atomic, write_text_atomic
from .workspace import Workspace

_FEATURE_COLS = ("feature_id", "feature", "taxon", "asv_id", "asv", "genus", "id")
_Q_COLS = ("q_value", "qvalue", "qval", "fdr", "padj", "adj_p", "adj.p.val", "bh")
_EFFECT_COLS = ("effect_size", "log_fc", "log(fc)", "lfc", "log2foldchange", "coef", "diff", "beta")


class ConsensusRefused(Exception):
    """Consensus calculation could not start."""


def _find_col(cols: list[str], candidates: tuple[str, ...]) -> str | None:
    low_map = {c.strip().lower(): c for c in cols}
    for cand in candidates:
        if cand in low_map:
            return low_map[cand]
    return None


def _load_da_table(name: str, path: Path) -> pd.DataFrame:
    if not path.exists():
        raise ConsensusRefused(f"tabela do método '{name}' não encontrada: {path}")
    df = read_tsv(path, ConsensusRefused)
    if df.empty:
        raise ConsensusRefused(f"tabela do método '{name}' está vazia: {path}")

    fcol = _find_col(list(df.columns), _FEATURE_COLS) or df.columns[0]
    qcol = _find_col(list(df.columns), _Q_COLS)
    ecol = _find_col(list(df.columns), _EFFECT_COLS)
    if qcol is None:
        raise ConsensusRefused(
            f"tabela do método '{name}' não tem coluna de q-valor reconhecida ({_Q_COLS})"
        )

    out = pd.DataFrame()
    out["feature_id"] = df[fcol].astype(str)
    out["q_value"] = pd.to_numeric(df[qcol], errors="coerce")
    if ecol is not None:
        out["effect_size"] = pd.to_numeric(df[ecol], errors="coerce")
    else:
        out["effect_size"] = float("nan")
    out = out.dropna(subset=["q_value"]).drop_duplicates(subset=["feature_id"], keep="first")
    return out.set_index("feature_id")


def run_da_consensus(
    ws: Workspace,
    *,
    method_tables: dict[str, Path],
    alpha: float = 0.05,
    require_same_direction: bool = True,
) -> dict[str, Any]:
    """Compare >= 2 differential abundance method tables at a single FDR cutoff."""
    if len(method_tables) < 2:
        raise ConsensusRefused("da-consensus exige pelo menos 2 tabelas de métodos (--method nome=arquivo.tsv)")
    if not (0.0 < alpha < 1.0):
        raise ConsensusRefused("alpha precisa estar entre 0 e 1")

    method_names = sorted(method_tables.keys())
    loaded = {m: _load_da_table(m, method_tables[m]) for m in method_names}

    all_features = sorted(set().union(*(set(df.index) for df in loaded.values())))
    common_features = sorted(set.intersection(*(set(df.index) for df in loaded.values())))

    rows: list[dict[str, Any]] = []
    below_sets: dict[str, set[str]] = {m: set() for m in method_names}
    dir_maps: dict[str, dict[str, str]] = {m: {} for m in method_names}

    for fid in all_features:
        row: dict[str, Any] = {"feature_id": fid}
        hit_methods: list[str] = []
        hit_dirs: set[str] = set()
        present_in = 0
        for m in method_names:
            df = loaded[m]
            if fid in df.index:
                present_in += 1
                qv = float(df.loc[fid, "q_value"])
                ev = float(df.loc[fid, "effect_size"])
                below = qv <= alpha
                d = "up" if ev > 0 else ("down" if ev < 0 else ("zero" if ev == 0 else "na"))
                row[f"q_{m}"] = round(qv, 8)
                row[f"effect_{m}"] = round(ev, 6) if pd.notna(ev) else ""
                row[f"below_{m}"] = below
                dir_maps[m][fid] = d
                if below:
                    hit_methods.append(m)
                    below_sets[m].add(fid)
                    if d in ("up", "down"):
                        hit_dirs.add(d)
            else:
                row[f"q_{m}"] = ""
                row[f"effect_{m}"] = ""
                row[f"below_{m}"] = False

        n_hits = len(hit_methods)
        dir_consistent = (len(hit_dirs) <= 1) if n_hits > 0 else True
        full_consensus = (n_hits == len(method_names)) and (dir_consistent if require_same_direction else True)

        row["methods_tested"] = present_in
        row["methods_below_alpha"] = n_hits
        row["direction_consistent"] = dir_consistent
        row["all_methods_agree"] = full_consensus
        rows.append(row)

    out_df = pd.DataFrame(rows).sort_values(
        by=["methods_below_alpha", "feature_id"], ascending=[False, True]
    )

    counts_by_n: dict[str, int] = {}
    for k in range(len(method_names) + 1):
        counts_by_n[str(k)] = int((out_df["methods_below_alpha"] == k).sum())

    all_agree_features = out_df.loc[out_df["all_methods_agree"], "feature_id"].tolist()
    per_method_counts = {m: len(below_sets[m]) for m in method_names}

    pairwise: list[dict[str, Any]] = []
    for m1, m2 in combinations(method_names, 2):
        s1, s2 = below_sets[m1], below_sets[m2]
        inter = sorted(s1 & s2)
        union = s1 | s2
        jacc = round(len(inter) / len(union), 6) if union else 1.0
        same_sign = sum(
            1 for f in inter
            if dir_maps[m1].get(f) in ("up", "down") and dir_maps[m1].get(f) == dir_maps[m2].get(f)
        )
        pairwise.append(
            {
                "method_a": m1,
                "method_b": m2,
                "count_a": len(s1),
                "count_b": len(s2),
                "intersection": len(inter),
                "union": len(union),
                "jaccard": jacc,
                "same_direction_in_intersection": same_sign,
            }
        )

    tsv_path = ws.metrics_dir / "da_consensus.tsv"
    tsv_sha = write_text_atomic(tsv_path, out_df.to_csv(sep="\t", index=False))

    sources = {
        m: {"path": str(method_tables[m]), "sha256": sha256_file(method_tables[m])}
        for m in method_names
    }
    out_path = ws.metrics_dir / "da_consensus.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "methods": method_names,
        "alpha": float(alpha),
        "require_same_direction": bool(require_same_direction),
        "features_union": len(all_features),
        "features_intersection": len(common_features),
        "per_method_below_alpha": per_method_counts,
        "features_by_agreement_count": counts_by_n,
        "all_methods_agree_count": len(all_agree_features),
        "all_methods_agree_features": all_agree_features,
        "pairwise_overlap": pairwise,
        "sources": sources,
        "consensus_table": {"path": str(tsv_path), "sha256": tsv_sha},
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "da_consensus_recorded",
        {
            "run": "da_consensus",
            "methods": method_names,
            "alpha": float(alpha),
            "require_same_direction": bool(require_same_direction),
            "features_union": len(all_features),
            "features_intersection": len(common_features),
            "per_method_below_alpha": per_method_counts,
            "all_methods_agree_count": len(all_agree_features),
            "pairwise_overlap": pairwise,
            "sources": sources,
            "consensus_table": payload["consensus_table"],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {
        "output": {"path": str(out_path), "sha256": out_sha},
        **payload,
    }
