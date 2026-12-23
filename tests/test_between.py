"""Stage 8: PERMANOVA between studies and diagnoses using scikit-bio."""

import json
import re
from pathlib import Path

from amplisentinel import between
from amplisentinel.cli import main
from amplisentinel.workspace import Workspace


def _write_between_inputs(tmp_path: Path) -> tuple[Path, Path]:
    table = tmp_path / "merged_table.tsv"
    table.write_text(
        "ASV_ID\tS1\tS2\tS3\tS4\tS5\tS6\n"
        "asv1\t100\t95\t90\t5\t10\t8\n"
        "asv2\t5\t8\t10\t100\t92\t88\n"
        "asv3\t20\t22\t18\t30\t28\t35\n",
        encoding="utf-8",
    )
    meta = tmp_path / "metadata.tsv"
    meta.write_text(
        "sample\tstudy\tdiagnosis\n"
        "S1\tP1\tcontrol\n"
        "S2\tP1\tcontrol\n"
        "S3\tP1\tcase\n"
        "S4\tP2\tcase\n"
        "S5\tP2\tcase\n"
        "S6\tP2\tcontrol\n",
        encoding="utf-8",
    )
    return table, meta


def test_between_fixed_seed_reproduces_exact_numbers_and_no_opinions(tmp_path):
    table, meta = _write_between_inputs(tmp_path)
    ws1 = Workspace.create(tmp_path / "ws1", name="t")
    ws2 = Workspace.create(tmp_path / "ws2", name="t")

    r1 = between.run_between(ws1, metadata_path=meta, table_path=table, permutations=99, seed=123)
    r2 = between.run_between(ws2, metadata_path=meta, table_path=table, permutations=99, seed=123)

    assert r1["results"] == r2["results"]
    for key in ("study", "diagnosis"):
        stats = r1["results"][key]
        assert set(stats) == {"column", "groups", "sample_size", "dropped_samples", "permutations", "pseudo_F", "R2", "p_value"}
        assert stats["permutations"] == 99
        assert 0.0 <= stats["R2"] <= 1.0
        assert 0.0 < stats["p_value"] <= 1.0

    raw = (ws1.metrics_dir / "between.json").read_text(encoding="utf-8").lower()
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw)
    assert ws1.ledger.entries()[-1]["event"] == "between_metrics"
    assert ws1.ledger.verify().ok


def test_cli_between(tmp_path):
    table, meta = _write_between_inputs(tmp_path)
    ws = Workspace.create(tmp_path / "ws", name="t")
    assert main([
        "-w", str(ws.root),
        "between",
        "--metadata", str(meta),
        "--table", str(table),
        "--permutations", "49",
        "--seed", "7",
    ]) == 0
    out = json.loads((ws.metrics_dir / "between.json").read_text(encoding="utf-8"))
    assert out["seed"] == 7 and out["permutations"] == 49
    assert out["stratified"]["ss_type"] == "sequential_type_I"
    assert out["stratified"]["strata_col"] == "study"
    assert main(["-w", str(ws.root), "verify"]) == 0


def test_sequential_permanova_matches_skbio_single_factor(tmp_path):
    import numpy as np
    import pandas as pd
    from skbio.diversity import beta_diversity
    from skbio.stats.distance import permanova as skbio_permanova

    counts = np.array([
        [100, 5, 20],
        [95, 8, 22],
        [90, 10, 18],
        [5, 100, 30],
        [10, 92, 28],
        [8, 88, 35],
    ], dtype=float)
    ids = ["S1", "S2", "S3", "S4", "S5", "S6"]
    dm = beta_diversity("braycurtis", counts, ids=ids)
    meta = pd.DataFrame({"group": ["A", "A", "A", "B", "B", "B"]}, index=ids)

    sk = skbio_permanova(dm, meta, column="group", permutations=99, seed=11)
    seq = between.sequential_permanova(dm.data, ids, meta, ["group"], permutations=99, seed=11)

    t0 = seq["terms"][0]
    assert t0["df"] == 1
    assert t0["testable"] is True
    assert abs(t0["pseudo_F"] - float(sk["test statistic"])) < 1e-5
    expected_r2 = between._permanova_r2(float(sk["test statistic"]), 6, 2)
    assert abs(t0["R2"] - expected_r2) < 1e-5
    assert abs((t0["ss"] + seq["residual"]["ss"]) - seq["total_ss"]) < 1e-4


def test_sequential_permanova_handles_confounded_term_and_missing_values(tmp_path):
    import numpy as np
    import pandas as pd
    from skbio.diversity import beta_diversity

    counts = np.array([
        [100, 5, 20],
        [95, 8, 22],
        [90, 10, 18],
        [5, 100, 30],
        [10, 92, 28],
        [8, 88, 35],
        [50, 50, 25],
    ], dtype=float)
    ids = ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]
    dm = beta_diversity("braycurtis", counts, ids=ids)
    # P1 has only control, P2 has only case -> diagnosis is collinear with study; S7 has NA
    meta = pd.DataFrame(
        {
            "study": ["P1", "P1", "P1", "P2", "P2", "P2", "P2"],
            "diagnosis": ["control", "control", "control", "case", "case", "case", "NA"],
        },
        index=ids,
    )
    res = between.sequential_permanova(
        dm.data, ids, meta, ["study", "diagnosis"], strata_col="study", permutations=49, seed=5
    )
    assert res["dropped_count"] == 1
    assert res["dropped_samples"] == ["S7"]
    assert res["sample_size"] == 6
    diag_term = res["terms"][1]
    assert diag_term["term"] == "diagnosis"
    assert diag_term["df"] == 0
    assert diag_term["testable"] is False
    assert diag_term["pseudo_F"] is None
    assert diag_term["p_value"] is None


def test_between_sqrt_dist_and_no_stratified_flags(tmp_path):
    table, meta = _write_between_inputs(tmp_path)
    ws = Workspace.create(tmp_path / "ws_sqrt", name="t")
    assert main([
        "-w", str(ws.root),
        "between",
        "--metadata", str(meta),
        "--table", str(table),
        "--sqrt-dist",
        "--permutations", "49",
        "--seed", "9",
    ]) == 0
    out = json.loads((ws.metrics_dir / "between.json").read_text(encoding="utf-8"))
    assert out["sqrt_dist"] is True
    assert out["stratified"]["sqrt_dist"] is True

    ws2 = Workspace.create(tmp_path / "ws_nostrat", name="t")
    assert main([
        "-w", str(ws2.root),
        "between",
        "--metadata", str(meta),
        "--table", str(table),
        "--no-stratified",
        "--permutations", "49",
        "--seed", "9",
    ]) == 0
    out2 = json.loads((ws2.metrics_dir / "between.json").read_text(encoding="utf-8"))
    assert out2["stratified"] is None


def test_single_factor_permanova_matches_skbio_and_is_deterministic() -> None:
    import numpy as np
    import pandas as pd
    from skbio.diversity import beta_diversity
    from skbio.stats.distance import permanova as skbio_permanova

    counts = np.array(
        [
            [100, 5, 20],
            [95, 8, 22],
            [90, 10, 18],
            [5, 100, 30],
            [10, 92, 28],
            [8, 88, 35],
        ],
        dtype=float,
    )
    ids = ["S1", "S2", "S3", "S4", "S5", "S6"]
    dm = beta_diversity("braycurtis", counts, ids=ids)
    groups = np.array(["A", "A", "A", "B", "B", "B"])
    meta = pd.DataFrame({"group": groups}, index=ids)

    sk = skbio_permanova(dm, meta, column="group", permutations=99, seed=11)
    f1, p1, n1, g1 = between._single_factor_permanova(dm.data, groups, permutations=99, seed=11)
    f2, p2, n2, g2 = between._single_factor_permanova(dm.data, groups, permutations=99, seed=11)

    assert (f1, p1, n1, g1) == (f2, p2, n2, g2)
    assert n1 == 6 and g1 == 2
    assert abs(f1 - float(sk["test statistic"])) < 1e-12
    assert abs(p1 - float(sk["p-value"])) <= 1.0 / 100.0
