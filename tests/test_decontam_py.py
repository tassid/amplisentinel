"""Tests for pure-Python decontamination (`amplisentinel decontam-py`)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import biom
import numpy as np
import pandas as pd
import pytest

from amplisentinel import bundle, cli, decontam_py, report
from amplisentinel import queries as q
from amplisentinel.workspace import Workspace


def _init_ws(tmp_path: Path) -> Workspace:
    ws_dir = tmp_path / "ws"
    assert cli.main(["new", str(ws_dir), "--name", "dec_test"]) == 0
    return Workspace.open(ws_dir)


def _write_tsv(path: Path, df: pd.DataFrame, *, index: bool = True) -> Path:
    df.to_csv(path, sep="\t", index=index)
    return path


def _make_qza_table(path: Path, df: pd.DataFrame, uuid_str: str) -> Path:
    bt = biom.Table(
        df.to_numpy(dtype=float),
        observation_ids=list(df.index),
        sample_ids=list(df.columns),
    )
    biom_json = bt.to_json("amplisentinel-test")
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{uuid_str}/metadata.yaml", f"uuid: {uuid_str}\ntype: FeatureTable[Frequency]\nformat: BIOMV210DirFmt\n")
        zf.writestr(f"{uuid_str}/data/feature-table.biom", biom_json)
    return path


def test_decontam_py_prevalence_detects_blank_contaminant(tmp_path: Path, capsys) -> None:
    ws = _init_ws(tmp_path)

    samples = [f"S{i}" for i in range(1, 13)] + [f"BLK{i}" for i in range(1, 7)]
    # 12 bio samples + 6 blanks
    data = {
        "ASV_contam": [0] * 11 + [5] + [400, 350, 500, 420, 380, 410],
        "ASV_real_1": [500, 480, 510, 490, 520, 470, 530, 505, 495, 515, 460, 0] + [0] * 6,
        "ASV_real_2": [300, 310, 290, 305, 320, 280, 315, 295, 300, 310, 285, 295] + [0] * 6,
        "ASV_ubiq": [50] * 12 + [40] * 6,
        "ASV_single": [20] + [0] * 17,
    }
    counts_df = pd.DataFrame(data, index=samples).T
    counts_df.index.name = "ASV_ID"
    tbl = _write_tsv(ws.root / "counts.tsv", counts_df)

    meta_df = pd.DataFrame(
        {
            "sample_id": samples,
            "sample_type": ["soil"] * 12 + ["blank"] * 6,
        }
    )
    meta = _write_tsv(ws.root / "metadata.tsv", meta_df, index=False)

    rc = cli.main(
        [
            "-w",
            str(ws.root),
            "decontam-py",
            "--table",
            str(tbl),
            "--metadata",
            str(meta),
            "--method",
            "prevalence",
            "--neg-col",
            "sample_type",
            "--neg-value",
            "blank",
            "--threshold",
            "0.1",
            "--drop-controls",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "contaminantes=1" in out
    # No opinions/recommendations
    for banned in ("recommend", "recomendo", "sugiro", "bom", "ruim", "suspeito"):
        assert banned not in out.lower()

    rep = q.decontam_py_report(ws)["decontam_py"]
    assert rep["method"] == "prevalence"
    assert rep["features_total"] == 5
    assert rep["features_flagged_contaminant"] == 1
    assert rep["ubiquitous_features_count"] == 1
    assert rep["na_score_features_count"] == 1
    flagged = [r["feature_id"] for r in rep["flagged_features"]]
    assert flagged == ["ASV_contam"]

    # Check details TSV for exact Davis et al. edge cases
    det = pd.read_csv(rep["artifacts"]["details_tsv"]["path"], sep="\t").set_index("feature_id")
    assert det.loc["ASV_ubiq", "p_prev"] == pytest.approx(0.5)
    assert bool(det.loc["ASV_ubiq", "contaminant"]) is False
    assert pd.isna(det.loc["ASV_single", "p_prev"])
    assert bool(det.loc["ASV_single", "contaminant"]) is False
    assert float(det.loc["ASV_contam", "p_prev"]) < 0.01

    # Check cleaned table dropped both ASV_contam and blank columns
    cleaned = pd.read_csv(rep["artifacts"]["cleaned_table_tsv"]["path"], sep="\t", index_col=0)
    assert "ASV_contam" not in cleaned.index
    assert len(cleaned.columns) == 12
    assert all(not c.startswith("BLK") for c in cleaned.columns)

    # Check blank profile overlap & ledger verify
    assert rep["blank_profile"]["n_controls_nonzero"] == 6
    assert rep["blank_profile"]["features_in_controls"] == 2
    html_text, _ = report.render_report_html(ws, generated_at="2026-12-20T00:00:00Z")
    assert "Pure-Python decontamination audit" in html_text
    assert "Reads removed per sample (%)" in html_text
    bres = bundle.create_bundle(ws)
    assert "davis2018decontam" in bres["citations_keys"]
    assert ws.ledger.verify().ok


def test_decontam_py_frequency_inverse_dna_concentration(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    concs = np.array([0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 0.8, 1.5, 3.0, 6.0, 12.0, 24.0])
    samples = [f"S{i}" for i in range(1, len(concs) + 1)]
    total_reads = 10000.0
    # Contaminant frequency strictly proportional to 1/conc
    f_contam = 0.08 / concs
    f_const1 = np.full_like(concs, 0.50)
    f_const2 = 1.0 - f_contam - f_const1

    counts_df = pd.DataFrame(
        {
            "ASV_inv": np.round(f_contam * total_reads),
            "ASV_const1": np.round(f_const1 * total_reads),
            "ASV_const2": np.round(f_const2 * total_reads),
        },
        index=samples,
    ).T
    counts_df.index.name = "ASV_ID"
    tbl = _write_tsv(ws.root / "freq_counts.tsv", counts_df)

    meta_df = pd.DataFrame({"sample": samples, "dna_conc": concs})
    meta = _write_tsv(ws.root / "freq_meta.tsv", meta_df, index=False)

    res = decontam_py.run_decontam_py(
        ws,
        tbl,
        meta,
        method="auto",
        conc_col="dna_conc",
        threshold=0.1,
        prefix="decontam_py_freq",
    )
    assert res["method"] == "frequency"
    assert res["features_flagged_contaminant"] == 1
    assert [r["feature_id"] for r in res["flagged_features"]] == ["ASV_inv"]
    assert res["flagged_features"][0]["freq_slope_loglog"] == pytest.approx(-1.0, abs=0.05)
    assert res["flagged_features"][0]["p_freq"] < 1e-4

    # Check read-only query with custom prefix
    queried = q.decontam_py_report(ws, "decontam_py_freq")
    assert queried["decontam_py"]["features_flagged_contaminant"] == 1
    assert ws.ledger.verify().ok


def test_decontam_py_combined_batches_zero_control_and_not_contaminant(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    # 2 batches, each with 6 bio + 3 controls + 1 zero-total control
    rows = []
    counts = {"ASV_kit": [], "ASV_bio": [], "ASV_bg": []}
    concs_bio = [1.0, 2.0, 4.0, 8.0, 12.0, 20.0]
    for b in ("B1", "B2"):
        for idx, c in enumerate(concs_bio):
            sid = f"{b}_S{idx+1}"
            rows.append({"ID": sid, "is_neg": "false", "conc": c, "batch": b})
            counts["ASV_kit"].append(round(200.0 / c))
            counts["ASV_bio"].append(4500)
            counts["ASV_bg"].append(4000)
        for idx in range(3):
            sid = f"{b}_NTC{idx+1}"
            rows.append({"ID": sid, "is_neg": "true", "conc": 0.1, "batch": b})
            counts["ASV_kit"].append(500)
            counts["ASV_bio"].append(0)
            counts["ASV_bg"].append(50)
    # Add zero-total control
    rows.append({"ID": "B1_NTC_ZERO", "is_neg": "true", "conc": 0.05, "batch": "B1"})
    for col in counts.values():
        col.append(0)

    sample_ids = [r["ID"] for r in rows]
    counts_df = pd.DataFrame(counts, index=sample_ids).T
    tbl = _write_tsv(ws.root / "b_counts.tsv", counts_df)
    meta = _write_tsv(ws.root / "b_meta.tsv", pd.DataFrame(rows), index=False)

    res_comb = decontam_py.run_decontam_py(
        ws,
        tbl,
        meta,
        method="combined",
        neg_col="is_neg",
        conc_col="conc",
        batch_col="batch",
        batch_combine="fisher",
        threshold=0.1,
    )
    assert res_comb["zero_total_controls"] == ["B1_NTC_ZERO"]
    assert len(res_comb["batches"]) == 2
    assert [r["feature_id"] for r in res_comb["flagged_features"]] == ["ASV_kit"]

    # Test isNotContaminant low-biomass mode
    res_not = decontam_py.run_decontam_py(
        ws,
        tbl,
        meta,
        method="prevalence",
        neg_col="is_neg",
        batch_col="batch",
        batch_combine="minimum",
        not_contaminant=True,
        threshold=0.5,
        prefix="decontam_py_lowbio",
    )
    assert res_not["mode"] == "is_not_contaminant"
    det = pd.read_csv(res_not["artifacts"]["details_tsv"]["path"], sep="\t").set_index("feature_id")
    assert bool(det.loc["ASV_bio", "not_contaminant"]) is True
    assert bool(det.loc["ASV_kit", "not_contaminant"]) is False
    assert ws.ledger.verify().ok


def test_decontam_py_refusals_and_qza_uuid(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    df = pd.DataFrame(
        {"S1": [100, 10], "S2": [100, 20], "N1": [0, 80], "N2": [0, 90]},
        index=["F1", "F2"],
    )
    qza_uuid = "11111111-2222-3333-4444-555555555555"
    qza_path = _make_qza_table(ws.root / "table.qza", df, qza_uuid)
    meta = _write_tsv(
        ws.root / "meta.tsv",
        pd.DataFrame(
            {
                "sample": ["S1", "S2", "N1", "N2"],
                "ctrl": ["sample", "sample", "blank", "blank"],
                "bad_conc": [1.0, 0.0, 0.2, 0.2],
                "ambig": ["alpha", "alpha", "beta", "beta"],
                "bad_batch": ["B1", "B2", "B2", "B2"],
            }
        ),
        index=False,
    )

    # Missing neg & conc
    with pytest.raises(decontam_py.DecontamPyRefused):
        decontam_py.run_decontam_py(ws, qza_path, meta, method="auto")

    # Zero DNA concentration
    with pytest.raises(decontam_py.DecontamPyRefused):
        decontam_py.run_decontam_py(ws, qza_path, meta, method="frequency", conc_col="bad_conc")

    # Ambiguous neg column without --neg-value
    with pytest.raises(decontam_py.DecontamPyRefused):
        decontam_py.run_decontam_py(ws, qza_path, meta, method="prevalence", neg_col="ambig")

    # Singleton batch
    with pytest.raises(decontam_py.DecontamPyRefused):
        decontam_py.run_decontam_py(
            ws, qza_path, meta, method="prevalence", neg_col="ctrl", batch_col="bad_batch"
        )

    # Valid run on .qza preserves UUID
    res = decontam_py.run_decontam_py(ws, qza_path, meta, method="prevalence", neg_col="ctrl")
    assert res["table"]["qza_uuid"] == qza_uuid
    assert ws.ledger.verify().ok


@pytest.mark.parametrize(
    ("neg_with", "bio_with", "n_neg", "n_bio", "p"),
    [
        (5, 2, 6, 20, 0.000896929),  # Fisher, mid-p
        (1, 8, 6, 20, 0.825296443),
        (18, 12, 24, 40, 0.000610757),  # chi-squared with continuity correction
        (4, 30, 24, 40, 0.999990166),
        (12, 20, 24, 40, 0.5),
        (6, 20, 6, 20, 0.5),
        (1, 0, 6, 20, None),
    ],
)
def test_prevalence_p_value_is_the_one_of_decontam_in_r(neg_with, bio_with, n_neg, n_bio, p) -> None:
    """Reference: decontam 1.30.0, `isContaminantPrevalence`."""
    neg = np.r_[np.ones(n_neg, bool), np.zeros(n_bio, bool)]
    present = np.r_[np.arange(n_neg) < neg_with, np.arange(n_bio) < bio_with].astype(float)
    got, _ = decontam_py._prevalence_pvalue(present, neg, "decontam_auto")
    if p is None:
        assert np.isnan(got)
    else:
        assert got == pytest.approx(p, abs=1e-8)


def test_negative_controls_do_not_enter_the_frequency_test(tmp_path: Path) -> None:
    ws = Workspace.create(tmp_path / "ws", name="t")
    rng = np.random.default_rng(1)
    samples = [f"S{i}" for i in range(14)]
    counts = pd.DataFrame(rng.integers(1, 200, (6, 14)), index=[f"f{i}" for i in range(6)], columns=samples)
    conc = rng.uniform(1, 30, 14).round(3)
    meta = pd.DataFrame({"sample": samples, "conc": conc, "kind": ["blank"] * 4 + ["real"] * 10})
    p_freq = []
    for k, blank_conc in enumerate((0.01, 5.0)):
        meta.loc[:3, "conc"] = blank_conc
        counts.to_csv(tmp_path / "t.tsv", sep="\t", index_label="feature")
        meta.to_csv(tmp_path / "m.tsv", sep="\t", index=False)
        decontam_py.run_decontam_py(
            ws, tmp_path / "t.tsv", tmp_path / "m.tsv", method="combined",
            conc_col="conc", neg_col="kind", neg_values=["blank"], prefix=f"r{k}",
        )
        p_freq.append(pd.read_csv(ws.metrics_dir / "decontam_py" / f"r{k}_details.tsv", sep="\t")["p_freq"].tolist())
    assert p_freq[0] == p_freq[1]


def test_batch_without_a_p_value_counts_as_in_decontam() -> None:
    nan = float("nan")
    assert decontam_py._combine_batch_pvals([0.2, nan], "minimum") == 0.2
    assert decontam_py._combine_batch_pvals([0.2, nan], "product") == 0.2
    assert decontam_py._combine_batch_pvals([0.2, nan], "fisher") == pytest.approx(0.3302585093, abs=1e-9)
    assert np.isnan(decontam_py._combine_batch_pvals([nan, nan], "fisher"))
    assert np.isnan(decontam_py._fisher_combine([0.01, nan]))
