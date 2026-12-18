"""Verify unified IVTFF 2.0 preprocessor preserves H1..H5, Currier A/B/None, labels, and N invariance."""

from __future__ import annotations

import json
from pathlib import Path

from prep.clean import (
    DEFAULT_OUTPUT_PATH,
    get_h3_within_scribe_slices,
    parse_ivtff,
    to_polars,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_ZL = REPO_ROOT / "tests" / "fixtures" / "sample_ivtff_zl.txt"
FIXTURE_V101 = REPO_ROOT / "tests" / "fixtures" / "sample_ivtff_v101.txt"


def test_preprocessor_preserves_hands_currier_slots_and_labels_on_fixture() -> None:
    parsed = parse_ivtff(FIXTURE_ZL)
    summary = parsed["summary"]
    tokens = parsed["tokens"]

    # All 5 scribe hands H1..H5 preserved
    hands = set(summary["counts_by_hand"].keys())
    assert {"H1", "H2", "H3", "H4", "H5"}.issubset(hands)

    # H4 explicitly captures zodiac folios f67-f73 with Currier=None
    h4_tokens = [t for t in tokens if t["hand"] == "H4"]
    assert len(h4_tokens) > 0
    assert {t["folio"] for t in h4_tokens} == {"f67r1", "f70v2"}
    assert all(t["currier"] is None for t in h4_tokens)

    # Currier A, B, and None all preserved
    currier_vals = {t["currier"] for t in tokens}
    assert currier_vals == {"A", "B", None}

    # Line slots INIT, BODY, FINAL all preserved
    slots = {t["line_slot"] for t in tokens}
    assert slots == {"INIT", "BODY", "FINAL"}

    # Label tags (@Lz, @Ln, @Lt) vs running-text tags (@P0, @Cc) preserved
    locus_types = {t["locus_type"] for t in tokens}
    assert {"P0", "Cc", "Lz", "Ln", "Lt"}.issubset(locus_types)
    assert all(t["is_label"] for t in tokens if t["locus_type"] in {"Lz", "Ln", "Lt"})
    assert all(t["is_running_text"] and not t["is_label"] for t in tokens if t["locus_type"] in {"P0", "Cc"})

    # Paragraph index increments across @P0 blocks on multi-paragraph folio f1r
    f1r_paras = sorted({t["paragraph_index"] for t in tokens if t["folio"] == "f1r" and t["locus_type"] == "P0"})
    assert f1r_paras == [1, 2]

    # Quire and side preserved
    assert any(t["quire"] == "A" and t["side"] == "r" for t in tokens)
    assert any(t["quire"] == "A" and t["side"] == "v" for t in tokens)

    # Filter rules explicitly recorded
    assert parsed["filter_rules"]["alphabet"] == "eva"
    assert parsed["filter_rules"]["uncertain_bracket_policy"] == "first_reading"


def test_token_count_determinism_and_no_drift() -> None:
    run1 = parse_ivtff(FIXTURE_ZL)
    run2 = parse_ivtff(FIXTURE_ZL)
    assert run1["summary"]["token_count_N"] == run2["summary"]["token_count_N"]
    assert run1["canonical_token_stream_sha256"] == run2["canonical_token_stream_sha256"]
    assert run1["tokens"] == run2["tokens"]

    # Polars DataFrame conversion matches exact N
    df = to_polars(run1)
    assert df.height == run1["summary"]["token_count_N"]


def test_h3_within_scribe_helper_slices_a_vs_b() -> None:
    parsed = parse_ivtff(FIXTURE_ZL)
    slices = get_h3_within_scribe_slices(parsed, running_text_only=True)
    assert slices["summary"]["n_H3_A"] > 0
    assert slices["summary"]["n_H3_B"] > 0
    assert all(t["hand"] == "H3" and t["currier"] == "A" for t in slices["H3_A"])
    assert all(t["hand"] == "H3" and t["currier"] == "B" for t in slices["H3_B"])
    assert set(slices["summary"]["folios_H3_A"]).isdisjoint(set(slices["summary"]["folios_H3_B"]))


def test_v101_alphabet_preserves_numeric_glyphs() -> None:
    parsed = parse_ivtff(FIXTURE_V101)
    assert parsed["filter_rules"]["alphabet"] == "v101"
    toks = [t["token"] for t in parsed["tokens"]]
    assert "fa19s" in toks
    assert "4o8e9y" in toks
    assert any(any(ch.isdigit() for ch in tok) for tok in toks)


def test_real_canonical_json_preserves_all_five_hands_and_h3_ab() -> None:
    assert DEFAULT_OUTPUT_PATH.exists(), "data/processed/canonical.json must exist"
    data = json.loads(DEFAULT_OUTPUT_PATH.read_text(encoding="utf-8"))
    summary = data["summary"]
    assert summary["token_count_N"] > 35000
    for hand in ("H1", "H2", "H3", "H4", "H5"):
        assert summary["counts_by_hand"].get(hand, 0) > 500, f"Missing or under-populated hand {hand}"
    assert summary["counts_by_currier"]["A"] > 10000
    assert summary["counts_by_currier"]["B"] > 20000
    assert summary["counts_by_currier"]["None"] > 2000
    slices = get_h3_within_scribe_slices(data)
    assert slices["summary"]["n_H3_A"] > 500
    assert slices["summary"]["n_H3_B"] > 10000
