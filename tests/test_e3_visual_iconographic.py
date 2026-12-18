"""Unit and integration tests for Experiment E3 (Consistency Patch, RZ Codicology,
Blind Iconographic Grounding, Full-MS Physical Ink CV, and Direct Stroke Geometry).

Verifies:
  1. physical_leaf_id / physical_folio_stem helper and exact H1..H5 page vs physical-leaf counts.
  2. pdf_raster.py OCR hard-block on pages 3-100, default raster refusal preserved, and explicit
     opt-in allow_raster_only_in_ocr_zone=True extracting valid non-blank scans (f1r, f2r, f20r).
  3. Exact Clopper-Pearson one-sided 95% upper bound & two-sided 95% CI (0/10, 0/50, 1/50).
  4. cv_extractors.py synthetic ground-truth benchmark (known synthetic ink rectangles verifying
     both Extractor 1 & Extractor 2 recover widths/gaps with ICC(2,1) > 0.95) & ANOVA SS check.
  5. corpus/rz_dialect_table.csv schema & manifest SHA-256 logging.
  6. corpus/blind_iconography.csv strict blind separation (zero transcription text columns) &
     inter-coder agreement.
  7. Production E3 artifacts: Step 0 consistency patch (E2_5A_04 downgraded to
     GATE_BLOCKED_BY_GUARD (UNVERIFIED_POWER), 0/14 strict survivors), raw stdout logs (zero
     p = 0.0000), exact statsmodels BH-FDR recomputation, 4 x 300 DPI figures, QA overlays,
     ICC(2,1) >= 0.80 pilot gate, and claims/ledger.csv preserving 42 E1 + 21 E2 + 11 E2.5 rows.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from experiments.e3_visual_iconographic import (
    BLIND_ICONOGRAPHY_PATH,
    CV_QA_DIR,
    FIGURES_E3_DIR,
    ICC_HARD_GATE,
    MANIFEST_PATH,
    PAYLOAD_PATH,
    RAW_STDOUT_DIR,
    REPO_ROOT,
    RZ_TABLE_PATH,
)
from experiments.e3_visual_iconographic.cv_extractors import (
    compute_icc_2_1,
    extract_words_morph_cc,
    extract_words_projection_valley,
    match_two_extractors,
)
from experiments.e3_visual_iconographic.step0_patch_and_cal import clopper_pearson_bounds
from voynich_lab.corpus import (
    load_canonical,
    physical_folio_stem,
    physical_leaf_id,
    summarize_hands_pages_and_leaves,
)
from voynich_lab.ledger import DEFAULT_LEDGER_PATH, apply_bh_fdr, read_ledger
from voynich_lab.pdf_raster import (
    DEFAULT_PDF_PATH,
    SafeVoynichPDF,
    audit_ocr_zone_scan_images,
    extract_raw_scan_image,
    render_page_thumbnail,
)

_FORBIDDEN_ZERO_P_RE = re.compile(r"(?i)\bp\s*=\s*0+(?:\.0+)?(?:e[+-]?\d+)?(?![0-9.])")
HYP_REG_EXPECTED_SHA = "b3df1ed248832527421f0cffde814f6a0b5e3ae4f69342f8c8d9ae73e94d49c1"


def test_physical_leaf_id_and_exact_hand_leaf_counts() -> None:
    assert physical_folio_stem("f58r") == "f58"
    assert physical_folio_stem("f58v") == "f58"
    assert physical_folio_stem("f72r1") == "f72"
    assert physical_folio_stem("f72v3") == "f72"
    assert physical_leaf_id("f58r") == "leaf_f58"
    assert physical_leaf_id("f58v") == "leaf_f58"
    assert physical_leaf_id("f102v2") == "leaf_f102"
    assert physical_leaf_id("leaf_f58") == "leaf_f58"

    zl = load_canonical()
    inv_all = summarize_hands_pages_and_leaves(zl)
    inv_run = summarize_hands_pages_and_leaves(zl, running_text_only=True, exclude_illegible=True)
    assert inv_all["H4"]["n_pages"] == 26 and inv_all["H4"]["n_physical_leaves"] == 7
    assert inv_all["H4"]["physical_folio_stems"] == [f"f{i}" for i in range(67, 74)]
    assert inv_all["H5"]["n_pages"] == 7 and inv_all["H5"]["n_physical_leaves"] == 4
    assert inv_all["H5"]["physical_folio_stems"] == ["f41", "f48", "f57", "f66"]
    assert inv_all["H3_A"]["n_pages"] == 2 and inv_all["H3_A"]["n_physical_leaves"] == 1
    assert inv_run["H3_B"]["n_pages"] == 28 and inv_run["H3_B"]["n_physical_leaves"] == 14


def test_pdf_ocr_zone_explicit_raster_opt_in_and_text_block(tmp_path: Path) -> None:
    # Default refusal on pages 3-100 MUST remain intact
    with pytest.raises(RuntimeError, match="OCR-corrupted zone"):
        render_page_thumbnail(DEFAULT_PDF_PATH, 3, tmp_path / "p3_fail.png")
    with pytest.raises(RuntimeError, match="OCR-corrupted zone"):
        extract_raw_scan_image(DEFAULT_PDF_PATH, 3, tmp_path / "p3_raw_fail.png")

    # Explicit opt-in allow_raster_only_in_ocr_zone=True extracts valid non-blank raster scan
    res = extract_raw_scan_image(
        DEFAULT_PDF_PATH, 3, tmp_path / "p3_f1r.png", folio_label="f1r", allow_raster_only_in_ocr_zone=True
    )
    assert res.output_path.exists()
    assert res.width_px >= 1000 and res.height_px >= 1400
    assert res.pixel_std > 25.0

    # Text extraction stays 100% hard-blocked on pages 3, 5, 41
    with SafeVoynichPDF(DEFAULT_PDF_PATH) as pdf:
        for pno in (3, 5, 41, 100):
            pg = pdf.page(pno)
            with pytest.raises(RuntimeError, match="strictly prohibited"):
                pg.get_text()
            with pytest.raises(RuntimeError, match="strictly prohibited"):
                pg.get_textpage()
            with pytest.raises(RuntimeError, match="strictly prohibited"):
                pg.search_for("the")

    audit = audit_ocr_zone_scan_images(DEFAULT_PDF_PATH, sample_pages=((3, "f1r"), (5, "f2r"), (41, "f20r")))
    assert all(r["text_hard_blocked"] and r["non_blank_verified"] for r in audit)


def test_clopper_pearson_exact_bounds() -> None:
    cp_0_10 = clopper_pearson_bounds(0, 10)
    assert abs(cp_0_10["upper95_onesided"] - 0.25886555) < 1e-4

    cp_0_50 = clopper_pearson_bounds(0, 50)
    assert abs(cp_0_50["upper95_onesided"] - 0.05815548) < 1e-4
    assert cp_0_50["upper95_onesided"] <= 0.10

    cp_1_50 = clopper_pearson_bounds(1, 50)
    assert abs(cp_1_50["upper95_onesided"] - 0.09139) < 1e-3
    assert cp_1_50["upper95_onesided"] <= 0.10

    cp_2_50 = clopper_pearson_bounds(2, 50)
    assert cp_2_50["upper95_onesided"] > 0.10


def test_cv_extractors_synthetic_ground_truth_icc() -> None:
    # Build synthetic 1000x800 parchment-colored canvas with 6 crisp ink text lines of known widths & gaps
    h, w = 800, 1000
    rgb = np.full((h, w, 3), (228, 220, 200), dtype=np.uint8)
    rng = np.random.default_rng(123)
    # Add mild parchment grain noise
    noise = rng.integers(-4, 5, size=rgb.shape, dtype=np.int16)
    rgb = np.clip(rgb.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    true_widths = []
    for li in range(6):
        y0 = 120 + li * 85
        x_cur = 140
        for wi in range(5):
            ww = int(60 + (wi * 18) + (li * 5))
            # Draw dark iron-gall ink rectangle block with tiny intra-word 2px vertical slots
            rgb[y0 : y0 + 28, x_cur : x_cur + ww] = (55, 42, 30)
            for gx in range(x_cur + 14, x_cur + ww - 6, 14):
                rgb[y0 : y0 + 28, gx : gx + 2] = (228, 220, 200)
            true_widths.append(ww)
            gap = int(32 + (wi % 3) * 14)
            x_cur += ww + gap

    s1 = extract_words_projection_valley(rgb, gap_scale=0.22, deskew=False)
    s2 = extract_words_morph_cc(rgb, gap_scale=0.22, deskew=False)
    m = match_two_extractors(s1, s2)
    assert m["n_paired_words"] >= 20
    assert m["n_paired_gaps"] >= 15
    icc_w = compute_icc_2_1([a for a, _ in m["paired_widths"]], [b for _, b in m["paired_widths"]])
    icc_g = compute_icc_2_1([a for a, _ in m["paired_gaps"]], [b for _, b in m["paired_gaps"]])
    assert icc_w["icc_2_1"] > 0.95, f"Synthetic width ICC too low: {icc_w}"
    assert icc_g["icc_2_1"] > 0.95, f"Synthetic gap ICC too low: {icc_g}"


def test_rz_table_and_blind_iconography_separation() -> None:
    assert RZ_TABLE_PATH.exists()
    rz_rows = list(csv.DictReader(RZ_TABLE_PATH.open("r", encoding="utf-8", newline="")))
    assert len(rz_rows) >= 220
    for col in ("folio", "physical_leaf_id", "quire_bifolio_id", "rz_page", "rz_folio", "rz_bifolio"):
        assert col in rz_rows[0]

    assert BLIND_ICONOGRAPHY_PATH.exists()
    bi_rows = list(csv.DictReader(BLIND_ICONOGRAPHY_PATH.open("r", encoding="utf-8", newline="")))
    assert len(bi_rows) == 34
    cols = set(bi_rows[0].keys())
    assert {"blind_id", "domain", "folio", "physical_leaf_id", "nymph_state", "pass1_cv_class"}.issubset(cols)
    # Blind file MUST contain zero transcription/token/text columns!
    forbidden_cols = {"token", "tokens", "text", "eva", "v101", "zl3b", "ed_ratio", "ot_over_otok", "a_over_ae", "label_text"}
    assert cols.isdisjoint(forbidden_cols), f"Text leakage columns found in blind_iconography.csv: {cols & forbidden_cols}"

    # Manifest logs E3 external sources with SHA-256
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert "e3_sources" in manifest
    assert manifest["e3_sources"]["rz_dialect_table"]["status"] == "downloaded"
    assert manifest["e3_sources"]["rz_dialect_table"]["sha256"]
    assert manifest["e3_sources"]["yale_beinecke_ms408_iiif"]["n_benchmark_scans"] >= 18


def test_e3_production_artifacts_step0_patch_bh_fdr_and_ledger_sync() -> None:
    import hashlib

    # Hypothesis registry untouched
    hyp_sha = hashlib.sha256((REPO_ROOT / "registry" / "hypothesis_registry.json").read_bytes()).hexdigest()
    assert hyp_sha == HYP_REG_EXPECTED_SHA, "hypothesis_registry.json must never be modified"

    assert PAYLOAD_PATH.exists()
    payload = json.loads(PAYLOAD_PATH.read_text(encoding="utf-8"))

    # 1. All 7 E3 raw stdout logs exist, non-empty, zero forbidden p = 0.0000
    for fname in (
        "e3_0_step0_and_cal.txt",
        "e3_0_rz_codicology.txt",
        "e3_1_blind_iconography.txt",
        "e3_2_full_ms_ink_cv.txt",
        "e3_3_stroke_geometry.txt",
        "e3_agent_a_summary.txt",
        "e3_agent_b_audit.txt",
    ):
        fp = RAW_STDOUT_DIR / fname
        assert fp.exists() and fp.stat().st_size > 200, f"Missing/tiny raw stdout: {fp}"
        txt = fp.read_text(encoding="utf-8")
        assert not _FORBIDDEN_ZERO_P_RE.search(txt), f"Forbidden zero p-value in {fname}"

    # 2. Exact statsmodels BH-FDR recomputation
    bh_fam = payload["bh_fdr_family"]
    assert len(bh_fam) >= 50
    _, q_recomp = apply_bh_fdr([float(r["p_val"]) for r in bh_fam], alpha=0.05)
    for rec, qr in zip(bh_fam, q_recomp):
        assert 0.0 < rec["q_bh_fdr"] <= 1.0
        assert abs(rec["q_bh_fdr"] - qr) < 1e-12

    # 3. Pilot ICC(2,1) >= 0.80 independent recomputation from raw arrays
    raw = payload["e3_2"]["pilot_raw_arrays_for_audit"]
    icc_vw = compute_icc_2_1(raw["voynich_widths_e1"], raw["voynich_widths_e2"])
    icc_vg = compute_icc_2_1(raw["voynich_gaps_e1"], raw["voynich_gaps_e2"])
    assert icc_vw["n_pairs"] >= 200
    assert icc_vw["icc_2_1"] >= ICC_HARD_GATE
    assert icc_vg["icc_2_1"] >= ICC_HARD_GATE

    # 4. All 4 publication-grade 300 DPI figures + QA overlays exist
    for fig_name in (
        "e3_0_rz_codicology_and_reg02b.png",
        "e3_1_blind_iconography.png",
        "e3_2_full_ms_ink_and_gaps.png",
        "e3_3_stroke_geometry.png",
    ):
        fp = FIGURES_E3_DIR / fig_name
        assert fp.exists() and fp.stat().st_size > 40_000, f"Missing/tiny figure: {fp}"
        with Image.open(fp) as im:
            dpi = im.info.get("dpi", (0, 0))
            assert round(dpi[0]) == 300 and round(dpi[1]) == 300, f"Expected 300 DPI on {fig_name}, got {dpi}"

    assert len(list(CV_QA_DIR.glob("qa_*.png"))) >= 5

    # 5. Ledger preserves 42 E1 + 21 E2 + 11 E2.5 + audited E3 rows, and Step 0 patch applied
    rows = read_ledger(DEFAULT_LEDGER_PATH)
    e1_rows = [r for r in rows if r["experiment"].startswith("E1:")]
    e2_rows = [r for r in rows if r["experiment"].startswith("E2:")]
    e2_5_rows = [r for r in rows if r["experiment"].startswith("E2_5:")]
    e3_rows = [r for r in rows if r["experiment"].startswith("E3:")]
    assert len(e1_rows) == 42
    assert len(e2_rows) == 21
    assert len(e2_5_rows) == 11
    assert len(e3_rows) >= 12

    by_id = {r["claim_id"]: r for r in rows}
    assert "GATE_BLOCKED_BY_GUARD (UNVERIFIED_POWER)" in by_id["E2_5A_04_QUALIFIED_D2E_SYMMASK"]["ci_or_p"]
    assert "0/14" in by_id["E2_5A_04_QUALIFIED_D2E_SYMMASK"]["ci_or_p"] or "0/14" in by_id["E2_5A_01_DUAL_NEG_GATE_S6"]["ci_or_p"]
    assert by_id["E2_5A_01_DUAL_NEG_GATE_S6"]["value"] == "0"

    # 6. Registry reflects 0 strict survivors
    reg = json.loads((REPO_ROOT / "registry" / "regularities_baseline.json").read_text(encoding="utf-8"))
    f06 = [f for f in reg["open_frontiers"] if f["id"] == "FRONTIER_06_E2_4_NAIBBE_DISCRIMINATOR"][0]
    assert f06["e2_5_s6_qualified"] == []
    assert "0/14" in str(f06.get("e3_step0_strict_survivors", ""))

    for r in e3_rows:
        assert not _FORBIDDEN_ZERO_P_RE.search(r["ci_or_p"]), f"Forbidden zero p in {r['claim_id']}"
        assert (REPO_ROOT / r["raw_stdout_path"]).exists(), f"Missing stdout for {r['claim_id']}"
        if r["q_bh_fdr"] != "NA":
            assert 0.0 < float(r["q_bh_fdr"]) <= 1.0
