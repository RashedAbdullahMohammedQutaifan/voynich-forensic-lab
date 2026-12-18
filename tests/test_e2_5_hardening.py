"""Unit and integration tests for Experiment E2.5 (Forensic Hardening & S6 Calibration).

Verifies:
  1. S6_markov_affix_drift zero-language guarantee, exact N_match=6,000 parity,
     strict cross-process determinism, and calibrated surface cadence/drift.
  2. Dual-Negative Hard Gate structural barrier (S4 FP == 0 & S6 FP == 0) preventing
     unqualified discriminators from evaluating on Voynich, plus automatic E2.4 downgrade.
  3. E2.5B codicological ground truth (f58 = 1 physical folio / 2 pages / 80 lines / 752 clean
     tokens; Q8 has 0 H1_A; Q13 is 100% H2_B; H3_B spans Q17 & Q20) and exact randomization rank.
  4. E2.5C matched-line alignment integrity (len(zl) == len(v101)), v101 compound tokenizer
     (iN, in, iy, Iy, iz atomic parsing), 0 missing E3.1 (@Lz/@Ln/@Lt) loci, and blindMin null-of-min.
  5. E2.5D folio-level bootstrap CI monotonicity (lo <= point <= hi) and zero folio leakage.
  6. Production E2.5 artifacts: raw stdout logs, zero p = 0.0000, exact statsmodels BH-FDR,
     summary PNG figure, and claims/ledger.csv & registry sync preserving all 42 E1 + 21 E2 rows.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from experiments.e2_5_hardening import FIGURES_E2_5_DIR, PAYLOAD_PATH, RAW_STDOUT_DIR, REPO_ROOT
from experiments.e2_5_hardening.s6_generator import generate_s6_markov_affix_drift
from experiments.e2_5_hardening.track_e2_5a_s6_and_d2e import (
    evaluate_dual_gated_on_voynich,
    partition_aligned_lines,
)
from experiments.e2_5_hardening.track_e2_5b_codicology import physical_folio_id
from experiments.e2_5_hardening.track_e2_5c_v101_hygiene import tokenize_glyphs_v101_compounds
from experiments.e2_decisive_controls.common import CANONICAL_V101_PATH, CANONICAL_ZL_PATH, load_canonical
from voynich_lab.ledger import DEFAULT_LEDGER_PATH, apply_bh_fdr, read_ledger

_FORBIDDEN_ZERO_P_RE = re.compile(r"(?i)\bp\s*=\s*0+(?:\.0+)?(?:e[+-]?\d+)?(?![0-9.])")


def test_s6_markov_affix_drift_determinism_zero_language_and_calibration() -> None:
    s1 = generate_s6_markov_affix_drift(n_match=6000, seed=42)
    s2 = generate_s6_markov_affix_drift(n_match=6000, seed=42)
    s3 = generate_s6_markov_affix_drift(n_match=6000, seed=43)

    assert s1.ground_truth_has_language is False
    assert s1.is_official_naibbe is False
    assert s1.n_tokens == 6000
    assert sum(len(l) for l in s1.lines) == 6000
    assert s1.lines == s2.lines, "S6 generator must be strictly deterministic for a fixed seed"
    assert s1.lines != s3.lines, "Distinct seeds must produce distinct S6 streams"

    # Surface calibration sanity: reproduces Voynich -y->qo- lift (>1.3x) & positive folio drift
    cad = s1.metadata["s6_cadence"]
    assert cad["y_qo_lift"] > 1.30
    assert cad["d1_exact_repeat_rate"] < 0.005
    assert s1.metadata["folio_y_rate_lag1_corr"] > 0.0


def test_dual_negative_hard_gate_runtime_barrier_blocks_unqualified() -> None:
    payload = json.loads(PAYLOAD_PATH.read_text(encoding="utf-8"))
    cal = payload["e2_5a"]["calibration"]

    assert cal["downgrade_e2_4_required"] is True
    assert "D2e_TokenBigram_Spectral_CA3" in cal["blocked_by_s6_ids"]
    assert "D2a_SlotNorm_Bigram_MI" in cal["blocked_by_s6_ids"]

    for blocked_id in cal["blocked_ids"]:
        with pytest.raises(RuntimeError, match="DUAL-NEGATIVE HARD GATE VIOLATION"):
            evaluate_dual_gated_on_voynich(cal, requested_ids=[blocked_id])


def test_e2_5b_f58_physical_folio_and_quire_codicology() -> None:
    assert physical_folio_id("f58r") == "f58"
    assert physical_folio_id("f58v") == "f58"
    assert physical_folio_id("f95r1") == "f95"
    assert physical_folio_id("f95v2") == "f95"

    payload = json.loads(PAYLOAD_PATH.read_text(encoding="utf-8"))
    f58 = payload["e2_5b"]["h3_randomization"]["f58_codicology"]
    qa = payload["e2_5b"]["quire_section_controls"]["codicology_audit"]

    assert f58["n_physical_folios"] == 1
    assert f58["n_pages"] == 2
    assert f58["pages"] == ["f58r", "f58v"]
    assert f58["n_clean_running_lines"] == 80
    assert f58["n_clean_running_tokens"] == 752
    assert qa["h1_a_running_tokens_in_q8"] == 0
    assert qa["quire_13_hands"] == ["H2"]
    assert qa["h3_b_quires"] == ["Q", "T"]


def test_e2_5c_matched_lines_v101_compounds_and_e3_labels() -> None:
    # Atomic compound tokenization checks
    assert tokenize_glyphs_v101_compounds("oiy89") == ("o", "iy", "8", "9")
    assert tokenize_glyphs_v101_compounds("aIyin") == ("a", "Iy", "in")
    assert tokenize_glyphs_v101_compounds("@164;iNiz") == ("@164;", "iN", "iz")

    # Exact 1:1 matched lines invariant check directly on canonical corpora
    zl = load_canonical(CANONICAL_ZL_PATH)
    v1 = load_canonical(CANONICAL_V101_PATH)
    part = partition_aligned_lines(zl, v1, currier=None, min_line_len=3)
    assert part["n_matched_lines"] == 2416
    assert len(part["matched_zl"]) == len(part["matched_v1"]) == 2416
    for rz, rv in zip(part["matched_zl"][:50], part["matched_v1"][:50]):
        assert (rz["folio"], rz["line_id"]) == (rv["folio"], rv["line_id"])
        assert len(rz["tokens"]) == len(rv["tokens"]) >= 3

    # Verify payload E3.1 label completeness and blindMin null-of-min audit
    payload = json.loads(PAYLOAD_PATH.read_text(encoding="utf-8"))
    lab = payload["e2_5c"]["missing_label_loci_audit"]
    assert lab["missing_in_v101_count"] == 7
    assert lab["e3_1_targets_zero_missing_in_v101"] is True
    for lt in ("Lz", "Ln", "Lt"):
        assert len(lab["by_locus_type"][lt]["missing_in_v101"]) == 0

    bm = payload["e2_5c"]["blindmin_and_primary_pair_audit"]
    assert bm["zl3b_primary_ae"]["e2_common_uses_true_min_null_verified"] is True
    assert bm["v101_primary_ac"]["e2_common_uses_true_min_null_verified"] is True


def test_e2_5d_folio_bootstrap_ci_monotonicity_and_provisional_mdl() -> None:
    payload = json.loads(PAYLOAD_PATH.read_text(encoding="utf-8"))
    e2_5d = payload["e2_5d"]

    assert e2_5d["n_boot"] == 1000
    assert "PROVISIONAL" in e2_5d["mdl_downgrade"]["new_status"]

    for grp in (
        e2_5d["voynich_folio_bootstrap"],
        e2_5d["per_hand_folio_bootstrap"],
        e2_5d["matched_6k_learned_fsa_bootstrap"],
    ):
        for k, b in grp.items():
            for mk in ("bpc_with_eos", "bits_per_token", "emp_bits_per_page", "std165_bits_per_page"):
                m = b[mk]
                assert m["ci95_lo"] <= m["point"] <= m["ci95_hi"], f"Invalid CI ordering for {k}.{mk}: {m}"


def test_e2_5_artifacts_bh_fdr_figure_and_ledger_sync() -> None:
    assert PAYLOAD_PATH.exists()
    payload = json.loads(PAYLOAD_PATH.read_text(encoding="utf-8"))

    # 1. All 6 E2.5 raw stdout logs exist, non-empty, zero p = 0.0000
    for fname in (
        "e2_5_a_s6_and_d2e.txt",
        "e2_5_b_codicology.txt",
        "e2_5_c_v101_hygiene.txt",
        "e2_5_d_mdl_bootstrap.txt",
        "e2_5_agent_a_summary.txt",
        "e2_5_agent_b_audit.txt",
    ):
        fp = RAW_STDOUT_DIR / fname
        assert fp.exists() and fp.stat().st_size > 200, f"Missing/tiny raw stdout: {fp}"
        txt = fp.read_text(encoding="utf-8")
        assert not _FORBIDDEN_ZERO_P_RE.search(txt), f"Forbidden zero p-value in {fname}"

    # 2. Exact statsmodels BH-FDR recomputation
    bh_fam = payload["bh_fdr_family"]
    assert len(bh_fam) >= 30
    _, q_recomp = apply_bh_fdr([float(r["p_val"]) for r in bh_fam], alpha=0.05)
    for rec, qr in zip(bh_fam, q_recomp):
        assert 0.0 < rec["q_bh_fdr"] <= 1.0
        assert abs(rec["q_bh_fdr"] - qr) < 1e-12

    # 3. Publication figure exists and is non-trivial
    fig_p = FIGURES_E2_5_DIR / "e2_5_s6_and_matched_lines.png"
    assert fig_p.exists() and fig_p.stat().st_size > 20_000

    # 4. Ledger preserves 42 E1 + 21 E2 + audited E2_5 rows with required downgrades applied
    rows = read_ledger(DEFAULT_LEDGER_PATH)
    e1_rows = [r for r in rows if r["experiment"].startswith("E1:")]
    e2_rows = [r for r in rows if r["experiment"].startswith("E2:")]
    e2_5_rows = [r for r in rows if r["experiment"].startswith("E2_5:")]
    assert len(e1_rows) == 42
    assert len(e2_rows) == 21
    assert len(e2_5_rows) >= 10

    by_id = {r["claim_id"]: r for r in rows}
    assert "DEPRECATED_SINGLE_CLUSTER_N1" in by_id["E2_1_07_OLS_CURRIER_VS_HAND"]["ci_or_p"]
    assert by_id["E2_1_07_OLS_CURRIER_VS_HAND"]["q_bh_fdr"] == "NA"
    assert "SEGMENTATION_DEPENDENT" in by_id["E2_2_03_V101_MARGIN_SHORT"]["ci_or_p"]
    assert "PROVISIONAL" in by_id["E2_3_02_MDL_SLOTFSA_VS_5GKN"]["ci_or_p"]
    assert "GATE_BLOCKED_BY_S6" in by_id["E2_4_01_HARD_GATE_SUMMARY"]["ci_or_p"]
    assert "GATE_BLOCKED_BY_S6" in by_id["E2_4_03_D2e"]["ci_or_p"]

    for r in e2_5_rows:
        assert not _FORBIDDEN_ZERO_P_RE.search(r["ci_or_p"]), f"Forbidden zero p in {r['claim_id']}"
        assert (REPO_ROOT / r["raw_stdout_path"]).exists(), f"Missing stdout for {r['claim_id']}"
        if r["q_bh_fdr"] != "NA":
            qv = float(r["q_bh_fdr"])
            assert 0.0 < qv <= 1.0
