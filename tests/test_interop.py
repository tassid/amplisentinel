"""Comprehensive unit, CLI, roundtrip, determinism, refusal and MCP tests for `amplisentinel.interop`."""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amplisentinel import cli, interop, queries
from amplisentinel.cli_help import fill_missing_help
from amplisentinel.common import sha256_file
from amplisentinel.mcp_server import build_server
from amplisentinel.workspace import Workspace
from tests._opinion import assert_no_opinion

OPINION_WORDS = [
    "good",
    "bad",
    "suspicious",
    "expected",
    "recommend",
    "should",
    "significant",
    "bom",
    "ruim",
    "suspeito",
    "recomenda",
    "significativo",
]


def _ws(tmp_path: Path, name: str = "ws_interop") -> Workspace:
    ws_dir = tmp_path / name
    assert cli.main(["new", str(ws_dir), "--name", name]) == 0
    return Workspace.open(ws_dir)


def _sample_inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path]:
    table_p = tmp_path / "counts.tsv"
    pd.DataFrame(
        [[10, 0, 5, 20], [3, 15, 8, 1], [0, 4, 12, 6]],
        index=["ASV1", "ASV2", "ASV3"],
        columns=["S1", "S2", "S3", "S4"],
    ).to_csv(table_p, sep="\t", index_label="feature_id")

    meta_p = tmp_path / "metadata.tsv"
    pd.DataFrame(
        {"sample": ["S1", "S2", "S3", "S4"], "diagnosis": ["Control", "Control", "Case", "Case"]}
    ).to_csv(meta_p, sep="\t", index=False)

    tax_p = tmp_path / "taxonomy.tsv"
    pd.DataFrame(
        {
            "Feature ID": ["ASV1", "ASV2", "ASV3"],
            "Taxon": [
                "d__Bacteria; p__Firmicutes; g__Lactobacillus",
                "d__Bacteria; p__Actinobacteriota; g__Gardnerella",
                "d__Bacteria; p__Bacteroidota; g__Prevotella",
            ],
            "Confidence": ["0.99", "0.97", "0.95"],
        }
    ).to_csv(tax_p, sep="\t", index=False)

    tree_p = tmp_path / "tree.nwk"
    tree_p.write_text("((ASV1:0.1,ASV2:0.2):0.05,ASV3:0.3);\n", encoding="utf-8")

    dist_p = tmp_path / "dist.tsv"
    dm = np.array(
        [
            [0.0, 0.2, 0.6, 0.7],
            [0.2, 0.0, 0.5, 0.6],
            [0.6, 0.5, 0.0, 0.1],
            [0.7, 0.6, 0.1, 0.0],
        ]
    )
    pd.DataFrame(dm, index=["S1", "S2", "S3", "S4"], columns=["S1", "S2", "S3", "S4"]).to_csv(
        dist_p, sep="\t", index_label="sample"
    )
    return table_p, meta_p, tax_p, tree_p, dist_p


def test_biom_convert_tsv_hdf5_json_roundtrip(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_biom")
    table_p, meta_p, tax_p, _, _ = _sample_inputs(tmp_path)

    # TSV -> BIOM HDF5 (with embedded sample & obs metadata)
    r_h5 = interop.run_biom_convert(
        ws,
        input_path=table_p,
        to_format="biom-hdf5",
        metadata_path=meta_p,
        taxonomy_path=tax_p,
        prefix="biom_convert_h5",
    )
    h5_p = Path(r_h5["artifacts"]["biom"]["path"])
    assert h5_p.is_file()
    assert h5_p.read_bytes()[:8] == b"\x89HDF\r\n\x1a\n"
    assert r_h5["has_observation_metadata"] is True
    assert r_h5["has_sample_metadata"] is True
    assert_no_opinion(json.dumps(r_h5, ensure_ascii=False), OPINION_WORDS)

    # BIOM HDF5 -> BIOM JSON (deterministic)
    r_j1 = interop.run_biom_convert(
        ws, input_path=h5_p, to_format="biom-json", prefix="biom_convert_j1"
    )
    r_j2 = interop.run_biom_convert(
        ws, input_path=h5_p, to_format="biom-json", prefix="biom_convert_j2"
    )
    assert r_j1["source_format"] == "biom-hdf5"
    assert r_j1["target_format"] == "biom-json"
    # JSON content identical except table_id (when same prefix is used, SHA is bit-for-bit identical)
    r_j1_repeat = interop.run_biom_convert(
        ws, input_path=h5_p, to_format="biom-json", prefix="biom_convert_j1"
    )
    assert r_j1["artifacts"]["biom"]["sha256"] == r_j1_repeat["artifacts"]["biom"]["sha256"]

    # BIOM JSON -> TSV + companion metadata tables
    r_tsv = interop.run_biom_convert(
        ws,
        input_path=Path(r_j2["artifacts"]["biom"]["path"]),
        to_format="tsv",
        prefix="biom_convert_tsv",
    )
    assert r_tsv["source_format"] == "biom-json"
    assert "observation_metadata" in r_tsv["artifacts"]
    assert "sample_metadata" in r_tsv["artifacts"]

    orig = pd.read_csv(table_p, sep="\t", index_col=0)
    back = pd.read_csv(r_tsv["artifacts"]["table"]["path"], sep="\t", index_col=0)
    pd.testing.assert_frame_equal(orig, back, check_names=False)
    assert ws.ledger.verify().ok


@pytest.mark.parametrize(
    "sem_type,file_idx",
    [
        ("FeatureTable[Frequency]", 0),
        ("FeatureData[Taxonomy]", 2),
        ("Phylogeny[Rooted]", 3),
        ("DistanceMatrix", 4),
    ],
)
def test_qza_export_bidirectional_all_four_types(
    tmp_path: Path, sem_type: str, file_idx: int
) -> None:
    ws = _ws(tmp_path, f"ws_qza_{file_idx}")
    inputs = _sample_inputs(tmp_path)
    src = inputs[file_idx]

    r_to1 = interop.run_qza_export(
        ws, input_path=src, direction="to-qza", semantic_type=sem_type, prefix="qza_interop_to"
    )
    r_to2 = interop.run_qza_export(
        ws, input_path=src, direction="to-qza", semantic_type=sem_type, prefix="qza_interop_to2"
    )
    assert r_to1["qza_uuid"] == r_to2["qza_uuid"]
    qza_p = Path(r_to1["artifacts"]["qza"]["path"])
    assert qza_p.is_file()
    if sem_type != "FeatureTable[Frequency]":
        # Text-based payloads produce bit-for-bit identical ZIP archives
        assert r_to1["artifacts"]["qza"]["sha256"] == r_to2["artifacts"]["qza"]["sha256"]

    # Inspect archive structure
    with zipfile.ZipFile(qza_p, "r") as zf:
        names = set(zf.namelist())
        u = r_to1["qza_uuid"]
        assert f"{u}/VERSION" in names
        assert f"{u}/metadata.yaml" in names
        assert f"{u}/provenance/action/action.yaml" in names

    # Roundtrip back from .qza
    r_from = interop.run_qza_export(
        ws, input_path=qza_p, direction="from-qza", prefix="qza_interop_from"
    )
    assert r_from["semantic_type"] == sem_type
    assert r_from["qza_uuid"] == r_to1["qza_uuid"]
    exp_p = Path(r_from["artifacts"]["exported"]["path"])
    assert exp_p.is_file()

    if sem_type == "FeatureTable[Frequency]":
        pd.testing.assert_frame_equal(
            pd.read_csv(src, sep="\t", index_col=0),
            pd.read_csv(exp_p, sep="\t", index_col=0),
            check_names=False,
        )
    elif sem_type == "Phylogeny[Rooted]":
        assert exp_p.read_text(encoding="utf-8").strip() == src.read_text(encoding="utf-8").strip()
    elif sem_type == "DistanceMatrix":
        a = pd.read_csv(src, sep="\t", index_col=0).to_numpy(dtype=float)
        b = pd.read_csv(exp_p, sep="\t", index_col=0).to_numpy(dtype=float)
        np.testing.assert_allclose(a, b, atol=1e-7)

    assert ws.ledger.verify().ok


def test_export_r_script_all_targets_deterministic_and_pinned(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_r")
    table_p, meta_p, tax_p, tree_p, dist_p = _sample_inputs(tmp_path)

    r1 = interop.run_export_r_script(
        ws,
        target="all",
        table_path=table_p,
        metadata_path=meta_p,
        taxonomy_path=tax_p,
        tree_path=tree_p,
        dist_path=dist_p,
        group_col="diagnosis",
        permutations=499,
        seed=77,
        prefix="r_script_all1",
    )
    r2 = interop.run_export_r_script(
        ws,
        target="all",
        table_path=table_p,
        metadata_path=meta_p,
        taxonomy_path=tax_p,
        tree_path=tree_p,
        dist_path=dist_p,
        group_col="diagnosis",
        permutations=499,
        seed=77,
        prefix="r_script_all2",
    )
    assert set(r1["artifacts"].keys()) == {"phyloseq", "mia", "spieceasi", "vegan"}
    tbl_sha = sha256_file(table_p)
    for tgt in ("phyloseq", "mia", "spieceasi", "vegan"):
        assert r1["artifacts"][tgt]["sha256"] == r2["artifacts"][tgt]["sha256"]
        code = Path(r1["artifacts"][tgt]["path"]).read_text(encoding="utf-8")
        assert "SEED <- 77L" in code
        assert "verify_sha256" in code
        assert "SHA-256 not checked for %s" in code  # without the R package digest, the script says so
        assert tbl_sha in code
        assert "sessionInfo()" in code
        assert_no_opinion(code, OPINION_WORDS)
    phyloseq = Path(r1["artifacts"]["phyloseq"]["path"]).read_text(encoding="utf-8")
    assert "rownames(alpha_df) <- phyloseq::sample_names(ps)" in phyloseq  # keeps sample 001 as 001
    mia = Path(r1["artifacts"]["mia"]["path"]).read_text(encoding="utf-8")
    assert "ntop = nrow(tse)" in mia  # the default of scater uses only 500 features
    assert "permutations = PERMUTATIONS" in mia and "PERMUTATIONS <- 499L" in mia
    # both packages drop the features that are not in the tree, so the numbers come before it
    assert mia.index("addAlpha(tse,") < mia.index("read.tree(") and mia.count("features in the tree:") == 1
    assert phyloseq.index("estimate_richness(") < phyloseq.index("read.tree(") and "features in the tree:" in phyloseq
    assert ws.ledger.verify().ok


def test_interop_cli_mcp_and_refusals(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ws = _ws(tmp_path, "ws_cli")
    table_p, meta_p, tax_p, tree_p, _ = _sample_inputs(tmp_path)

    assert fill_missing_help(cli.build_parser()) == []

    assert (
        cli.main(["-w", str(ws.root), "biom-convert", "--input", str(table_p), "--to-format", "biom-json"])
        == 0
    )
    assert "biom-convert" in capsys.readouterr().out

    assert (
        cli.main(
            [
                "-w", str(ws.root), "qza-export",
                "--input", str(tree_p), "--direction", "to-qza",
                "--semantic-type", "Phylogeny[Rooted]",
            ]
        )
        == 0
    )
    assert "qza-export" in capsys.readouterr().out

    assert (
        cli.main(
            [
                "-w", str(ws.root), "export-r-script",
                "--target", "phyloseq", "--table", str(table_p),
                "--metadata", str(meta_p), "--taxonomy", str(tax_p),
                "--seed", "42",
            ]
        )
        == 0
    )
    assert "export-r-script" in capsys.readouterr().out

    # show subcommands + catalog
    for kind in ("biom-convert", "qza-export", "export-r-script"):
        assert cli.main(["-w", str(ws.root), "show", kind]) == 0
        parsed = json.loads(capsys.readouterr().out)
        assert isinstance(parsed, dict)

    cat = queries.bioinfo_catalog(ws)
    assert cat["counts_by_kind"].get("biom_convert") == 1
    assert cat["counts_by_kind"].get("qza_export") == 1
    assert cat["counts_by_kind"].get("r_script") == 1

    # MCP tools
    pytest.importorskip("mcp")
    srv = build_server(ws)

    async def _go() -> None:
        b = json.loads((await srv.call_tool("biom_convert_report", {})).content[0].text)
        qza = json.loads((await srv.call_tool("qza_export_report", {})).content[0].text)
        rs = json.loads((await srv.call_tool("r_script_report", {})).content[0].text)
        assert b["biom_convert"]["target_format"] == "biom-json"
        assert qza["qza_export"]["semantic_type"] == "Phylogeny[Rooted]"
        assert rs["r_script"]["seed"] == 42

    asyncio.run(_go())

    # Strict refusals
    bad_zip = tmp_path / "bad.qza"
    bad_zip.write_bytes(b"not-a-zip-file")
    with pytest.raises(interop.InteropRefused):
        interop.run_qza_export(ws, input_path=bad_zip, direction="from-qza")

    bad_nwk = tmp_path / "bad.nwk"
    bad_nwk.write_text("not a newick tree", encoding="utf-8")
    with pytest.raises(interop.InteropRefused, match="Newick"):
        interop.run_qza_export(
            ws, input_path=bad_nwk, direction="to-qza", semantic_type="Phylogeny[Rooted]"
        )

    with pytest.raises(interop.InteropRefused, match="UUID inválido"):
        interop.run_qza_export(
            ws,
            input_path=tree_p,
            direction="to-qza",
            semantic_type="Phylogeny[Rooted]",
            artifact_uuid="not-a-uuid",
        )

    with pytest.raises(interop.InteropRefused, match="--table"):
        interop.run_export_r_script(ws, target="phyloseq", metadata_path=meta_p)

    assert ws.ledger.verify().ok


def test_exported_qza_follows_the_rules_of_the_qiime2_archive(tmp_path: Path) -> None:
    """QIIME 2 refuses an archive without a version 4 UUID and reads the MD5 of every file in it."""
    ws = _ws(tmp_path, "ws_qza_rules")
    src = _sample_inputs(tmp_path)[0]
    hashes = set()
    for name in ("first", "second"):
        res = interop.run_qza_export(
            ws, input_path=src, direction="to-qza", semantic_type="FeatureTable[Frequency]", prefix=name
        )
        hashes.add(res["artifacts"]["qza"]["sha256"])
    assert len(hashes) == 1
    root = res["qza_uuid"]
    assert uuid.UUID(root).version == 4
    with zipfile.ZipFile(res["artifacts"]["qza"]["path"]) as zf:
        listed = dict(line.split("  ", 1)[::-1] for line in zf.read(f"{root}/checksums.md5").decode().splitlines())
        inside = {n.removeprefix(f"{root}/") for n in zf.namelist()} - {"checksums.md5"}
        assert set(listed) == inside
        for name, md5 in listed.items():
            assert hashlib.md5(zf.read(f"{root}/{name}")).hexdigest() == md5

    given = "0b0c8d0e-1f0a-4b3c-8d2e-9f0a1b2c3d4e"
    res = interop.run_qza_export(
        ws, input_path=src, direction="to-qza", semantic_type="FeatureTable[Frequency]", artifact_uuid=given
    )
    assert res["qza_uuid"] == given
    with pytest.raises(interop.InteropRefused, match="versão 4"):
        interop.run_qza_export(
            ws, input_path=src, direction="to-qza", semantic_type="FeatureTable[Frequency]",
            artifact_uuid="80683c0f-1658-56a2-9893-b977ab4a02e1",
        )


def test_network_script_says_why_netcomi_was_not_run(tmp_path):
    """An installed NetCoMi with a broken dependency was skipped in silence."""
    text = interop._render_r_spieceasi(ws_name="w", seed=1, pinned={"table": {"path": "/t.tsv", "sha256": "0" * 64}})
    assert "requireNamespace('NetCoMi'" not in text
    assert "NetCoMi part not run:" in text
    assert "print(net_nc$edgelist1)" in text
