"""Verify calibrated registries (all 21 classes UNVERIFIED_POWER) and ledger enforcement."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from voynich_lab.ledger import (
    LEDGER_COLUMNS,
    append_claim,
    apply_bh_fdr,
    init_ledger,
    perm_p_bound,
    read_ledger,
    validate_p_string,
    write_stdout_artifact,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HYP_REG = REPO_ROOT / "registry" / "hypothesis_registry.json"
REG_BASE = REPO_ROOT / "registry" / "regularities_baseline.json"


def test_hypothesis_registry_downgrades_all_21_classes_to_unverified_power() -> None:
    assert HYP_REG.exists()
    data = json.loads(HYP_REG.read_text(encoding="utf-8"))
    assert data["total_classes"] == 21
    classes = data["classes"]
    assert len(classes) == 21
    for idx, entry in enumerate(classes, start=1):
        assert entry["prior_number"] == idx
        assert entry["calibrated_status"] == "UNVERIFIED_POWER"
        assert entry["hard_banned"] is False
        assert len(entry["original_cycles"]) >= 1
        assert len(entry["original_metrics_and_evidence"]) > 10


def test_regularities_baseline_encodes_laws_and_open_frontiers() -> None:
    assert REG_BASE.exists()
    data = json.loads(REG_BASE.read_text(encoding="utf-8"))
    reg_ids = {r["id"] for r in data["replicated_structural_regularities"]}
    assert "REG_01_AE_RIGHT_CONTEXT" in reg_ids
    assert "REG_02_LINE_FINAL_M_CONSERVATION" in reg_ids
    assert "REG_03_U_SHAPE_EDGE_ENTROPY" in reg_ids

    frontier_ids = {f["id"] for f in data["open_frontiers"]}
    assert "FRONTIER_02_H3_WITHIN_SCRIBE_AB" in frontier_ids
    assert "FRONTIER_03_V101_CROSS_CHECK" in frontier_ids
    assert "FRONTIER_04_BITS_PER_PAGE_CEILING" in frontier_ids
    assert "FRONTIER_05_LZ_ICONOGRAPHIC_AND_VISUAL_CV" in frontier_ids


@pytest.mark.parametrize(
    "bad_p",
    ["p = 0.0000", "p=0.0000", "p = 0", "p=0.0", "0.0000", "SD=0.1; p = 0.0000", "p = 0.0e+00"],
)
def test_ledger_rejects_zero_p_value_formatting(bad_p: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Forbidden zero"):
        validate_p_string(bad_p)

    stdout_dir = tmp_path / "raw_stdout"
    art = write_stdout_artifact("unit.txt", "raw output\n", raw_stdout_dir=stdout_dir)
    ledger = init_ledger(tmp_path / "ledger.csv", overwrite=True)

    with pytest.raises(ValueError, match="Forbidden zero"):
        append_claim(
            claim_id="T_BAD_P",
            experiment="UNIT",
            metric_name="test_metric",
            value=1.23,
            ci_or_p=bad_p,
            script_path="tests/test_ledger_and_registry.py",
            seed=42,
            raw_stdout_path=art,
            corpus_sha256="abc123",
            ledger_path=ledger,
            raw_stdout_dir=stdout_dir,
        )


def test_ledger_perm_bound_bh_fdr_and_stdout_enforcement(tmp_path: Path) -> None:
    p_val, label = perm_p_bound(0, 1000)
    assert abs(p_val - 1.0 / 1001.0) < 1e-12
    assert "p < 1/1001" in label

    reject, q_vals = apply_bh_fdr([0.001, 0.02, 0.50], alpha=0.05)
    assert reject == [True, True, False]
    assert q_vals[0] <= q_vals[1] <= q_vals[2]

    stdout_dir = tmp_path / "raw_stdout"
    ledger = init_ledger(tmp_path / "ledger.csv", overwrite=True)

    # Reject non-existent stdout artifact
    with pytest.raises(FileNotFoundError):
        append_claim(
            claim_id="T_NO_STDOUT",
            experiment="UNIT",
            metric_name="m",
            value=1.0,
            ci_or_p=label,
            script_path="tests/test_ledger_and_registry.py",
            seed=42,
            raw_stdout_path=stdout_dir / "missing.txt",
            corpus_sha256="abc123",
            ledger_path=ledger,
            raw_stdout_dir=stdout_dir,
        )

    # Valid append persists exact 10-column row
    art = write_stdout_artifact("ok.txt", "metric=42.0\n", raw_stdout_dir=stdout_dir)
    append_claim(
        claim_id="T_OK",
        experiment="UNIT",
        metric_name="m",
        value=42.0,
        ci_or_p=label,
        q_bh_fdr=f"{q_vals[0]:.4g}",
        script_path="tests/test_ledger_and_registry.py",
        seed=42,
        raw_stdout_path=art,
        corpus_sha256="abc123",
        ledger_path=ledger,
        raw_stdout_dir=stdout_dir,
    )
    rows = read_ledger(ledger)
    assert len(rows) == 1
    assert tuple(rows[0].keys()) == LEDGER_COLUMNS
    assert rows[0]["claim_id"] == "T_OK"
    assert rows[0]["raw_stdout_path"].endswith("ok.txt")
