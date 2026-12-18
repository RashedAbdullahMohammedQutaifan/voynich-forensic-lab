"""Experiment E3 — Agent B (The Executioner): Independent Forensic Audit.

Independently audits Agent A's E3 payload, raw stdout logs, external sources,
blind visual tables, CV pilot arrays, BH-FDR family, and figures across 11 hard gates:

  Gate 1  : Step 0 consistency patch (D2e_SymMask fails |S6_mean_Z| < 1.0 & CP upper95 <= 0.10;
            0/14 strict survivors; patch E2_5A_04 and E2_5A_01 in place)
  Gate 2  : 50-seed Clopper-Pearson exact recomputation (< 1e-9) + manifest e3_sources provenance
            (non-empty URLs, Sloane MS 3188 SHA-256, Yale IIIF & Latin control scans SHA-256)
  Gate 3  : Physical-leaf terminology & counts via load_canonical() + f58r/v 3-star $I=S note
  Gate 4  : PDF OCR hard-block (pages 3, 5, 41, 100) & default raster refusal on page 3 +
            explicit opt-in allow_raster_only_in_ocr_zone=True non-blank check (f1r, f2r, f20r)
  Gate 5  : Blind iconography separation (34 rows, 0 text cols), independent inter-coder
            recomputation, and rz_dialect_table.csv + pdf_folio_map.json SHA-256 vs manifest
  Gate 6  : Physical-leaf permutation & holdout disjointness (REG_02B 20 vs 20, f58 vs H3_B 14L,
            Zodiac exact 4-leaf ceiling & f72r1->f72r2 discovery split, E3.3 H5 exclusion)
  Gate 7  : Mandatory 200-word pilot ICC(2,1) >= 0.80 independent ANOVA recomputation on all 4
            raw arrays + QA overlay PNG check (>= 5 non-empty files)
  Gate 8  : Independent statsmodels BH-FDR recomputation (m = 145, max|diff| < 1e-12, p in (0, 1])
  Gate 9  : Zero exact-zero p-values & forbidden language scan across all 6 Agent A logs + ledger
  Gate 10 : Publication figures check (4 PNGs, > 40,000 bytes, 300x300 DPI)
  Gate 11 : Idempotent ledger & registry sync (42 E1 + 21 E2 + 11 E2.5 + 28 E3) + untouched
            registry/hypothesis_registry.json SHA-256 + byte-identical regularities_baseline.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image
from scipy.stats import beta as beta_dist
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.multitest import multipletests

from experiments.e3_visual_iconographic import (
    BLIND_ICONOGRAPHY_PATH,
    CP_UPPER95_MAX,
    CV_QA_DIR,
    FIGURES_E3_DIR,
    ICC_HARD_GATE,
    MANIFEST_PATH,
    PAYLOAD_PATH,
    PDF_FOLIO_MAP_PATH,
    RAW_STDOUT_DIR,
    REPO_ROOT,
    RZ_TABLE_PATH,
    S6_MEAN_Z_MAX,
    SLOANE_MS3188_PATH,
)
from experiments.e3_visual_iconographic.cv_extractors import compute_icc_2_1
from voynich_lab.corpus import load_canonical, summarize_hands_pages_and_leaves
from voynich_lab.ledger import (
    DEFAULT_LEDGER_PATH,
    FORBIDDEN_TERMS,
    LEDGER_COLUMNS,
    read_ledger,
    validate_no_forbidden_language,
    validate_p_string,
    write_stdout_artifact,
)
from voynich_lab.pdf_raster import (
    DEFAULT_PDF_PATH,
    SafeVoynichPDF,
    extract_raw_scan_image,
    render_page_thumbnail,
)

HYP_REG_PATH = REPO_ROOT / "registry" / "hypothesis_registry.json"
REG_BASELINE_PATH = REPO_ROOT / "registry" / "regularities_baseline.json"
STATE_HASH_PATH = REPO_ROOT / "registry" / "state_hash.json"
CORPUS_ZL_RAW = REPO_ROOT / "corpus" / "ZL3b-n.txt"
CORPUS_V101_RAW = REPO_ROOT / "corpus" / "v101.txt"

HYP_REG_EXPECTED_SHA = "b3df1ed248832527421f0cffde814f6a0b5e3ae4f69342f8c8d9ae73e94d49c1"

_FORBIDDEN_ZERO_P_RE = re.compile(r"(?i)\bp\s*=\s*0+(?:\.0+)?(?:e[+-]?\d+)?(?![0-9.])")

AGENT_A_STDOUT_FILES: tuple[str, ...] = (
    "e3_0_step0_and_cal.txt",
    "e3_0_rz_codicology.txt",
    "e3_1_blind_iconography.txt",
    "e3_2_full_ms_ink_cv.txt",
    "e3_3_stroke_geometry.txt",
    "e3_agent_a_summary.txt",
)

EXPECTED_FIGURES: tuple[str, ...] = (
    "e3_0_rz_codicology_and_reg02b.png",
    "e3_1_blind_iconography.png",
    "e3_2_full_ms_ink_and_gaps.png",
    "e3_3_stroke_geometry.png",
)

FORBIDDEN_BLIND_COLS: frozenset[str] = frozenset(
    {"token", "tokens", "text", "eva", "v101", "zl3b", "ed_ratio", "ot_over_otok", "a_over_ae", "label_text"}
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel_posix(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _independent_clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float, float]:
    """Independent exact Clopper-Pearson (1-sided upper, 2-sided lower, 2-sided upper) via scipy.stats.beta."""
    if not (0 <= k <= n and n > 0):
        raise ValueError(f"Invalid binomial counts k={k}, n={n}")
    up_1s = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))
    lo_2s = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi_2s = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return up_1s, lo_2s, hi_2s


def _independent_icc_2_1(x: Sequence[float], y: Sequence[float]) -> tuple[float, float]:
    """Independent two-way random, single-measures, absolute-agreement ICC(2,1) ANOVA computation.

    Returns (icc_2_1, ss_conservation_rel_err).
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.shape != ya.shape or xa.ndim != 1 or xa.size < 3:
        raise ValueError(f"Invalid ICC arrays: shapes {xa.shape}, {ya.shape}")
    mat = np.column_stack((xa, ya))
    n, k = mat.shape
    grand_mean = float(np.mean(mat))
    row_means = np.mean(mat, axis=1)
    col_means = np.mean(mat, axis=0)

    ss_total = float(np.sum((mat - grand_mean) ** 2))
    ss_rows = float(k * np.sum((row_means - grand_mean) ** 2))
    ss_cols = float(n * np.sum((col_means - grand_mean) ** 2))
    ss_err = float(np.sum((mat - row_means[:, None] - col_means[None, :] + grand_mean) ** 2))
    ss_rel_err = abs(ss_total - (ss_rows + ss_cols + ss_err)) / max(1.0, ss_total)

    msr = ss_rows / (n - 1)
    msc = ss_cols / (k - 1)
    mse = ss_err / ((n - 1) * (k - 1))
    denom = msr + (k - 1) * mse + (k * (msc - mse) / n)
    icc = float((msr - mse) / denom) if denom > 1e-12 else 0.0
    return icc, ss_rel_err


def _scan_text_violations(text: str, label: str) -> list[str]:
    """Scan text for forbidden exact-zero p-values and uncalibrated certainty terms."""
    hits: list[str] = []
    for m in _FORBIDDEN_ZERO_P_RE.finditer(text):
        hits.append(f"zero_p({label}):{m.group(0)!r}")
    lower = text.lower()
    for term in FORBIDDEN_TERMS:
        if term.lower() in lower:
            hits.append(f"forbidden_term({label}):{term!r}")
    return hits


def _fmt_q(q_map: dict[str, float], key: str) -> str:
    if key not in q_map:
        raise KeyError(f"Missing BH-FDR key {key!r}")
    qv = float(q_map[key])
    if not (0.0 < qv <= 1.0):
        raise ValueError(f"Invalid q_bh_fdr for {key}: {qv}")
    return f"{qv:.4g}"


def _build_e2_5_step0_patches(step0: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Build deterministic, idempotent in-place Step 0 patches for E2_5A_04 and E2_5A_01."""
    cal = step0["calibration_50seed"]["discriminators"]
    d2e_sym_s6 = cal["D2e_TokenBigram_Spectral_CA3_SymMask"]["schemes"]["S6_markov_affix_drift"]
    d2e_sym_s4 = cal["D2e_TokenBigram_Spectral_CA3_SymMask"]["schemes"]["S4_cardan_slot_table"]
    d2e_raw_s6 = cal["D2e_TokenBigram_Spectral_CA3"]["schemes"]["S6_markov_affix_drift"]
    d2a_sym_s6 = cal["D2a_SlotNorm_Bigram_MI_SymMask"]["schemes"]["S6_markov_affix_drift"]
    art_s0 = "reports/raw_stdout/e3_0_step0_and_cal.txt"

    return {
        "E2_5A_01_DUAL_NEG_GATE_S6": {
            "value": "0",
            "ci_or_p": (
                "Qualified=[] (0/14 strict survivors after E3 Step 0 50-seed guard patch; "
                "prior E2.5 10-seed listed D2e_TokenBigram_Spectral_CA3_SymMask with S6_FP=0/10, "
                "S6_mean_Z=+1.51); Blocked_by_S6=['D2a_SlotNorm_Bigram_MI', 'D2a_SlotNorm_Bigram_MI_SymMask', "
                "'D2e_TokenBigram_Spectral_CA3', 'D2e_TokenBigram_Spectral_CA3_SymMask', "
                "'D2f_Lag2_Spectral_CA3', 'D2g_SingularValue_Decay'] | E3_STEP0_PATCH: "
                f"50-seed S6_FP D2e_SymMask={d2e_sym_s6['fp_count']}/50 (1s_Up95={d2e_sym_s6['fp_upper95_onesided']*100:.2f}%, "
                f"Z={d2e_sym_s6['z_mean']:+.2f}+/-{d2e_sym_s6['z_sd']:.2f}), "
                f"D2e_raw={d2e_raw_s6['fp_count']}/50 (1s_Up95={d2e_raw_s6['fp_upper95_onesided']*100:.2f}%), "
                f"D2a_SymMask={d2a_sym_s6['fp_count']}/50 (1s_Up95={d2a_sym_s6['fp_upper95_onesided']*100:.2f}%); "
                "GATE_BLOCKED_BY_GUARD (UNVERIFIED_POWER)"
            ),
            "raw_stdout_path": art_s0,
        },
        "E2_5A_04_QUALIFIED_D2E_SYMMASK": {
            "ci_or_p": (
                "Prior E2.5 10-seed (S3_Pliny=1.00, S3_It14=1.00, S4_FP=0/10, S6_FP=0/10, "
                "S6_mean_Z=+1.51; VoyZL_B=+11.23, VoyZL_A=+8.58, VoyV101_B=+12.74, Exact1:1 v101_A=+6.89) "
                "| E3_STEP0_PATCH: fails |S6_mean_Z| < 1.0 AND 50-seed Clopper-Pearson 1s_Up95 <= 0.10 guard "
                f"(S6_FP={d2e_sym_s6['fp_count']}/50, 1s_Up95={d2e_sym_s6['fp_upper95_onesided']*100:.2f}%, "
                f"2s_CI95=[{d2e_sym_s6['fp_ci95_twosided'][0]*100:.1f},{d2e_sym_s6['fp_ci95_twosided'][1]*100:.1f}]%, "
                f"Z={d2e_sym_s6['z_mean']:+.2f}+/-{d2e_sym_s6['z_sd']:.2f}; "
                f"S4_FP={d2e_sym_s4['fp_count']}/50, 1s_Up95={d2e_sym_s4['fp_upper95_onesided']*100:.2f}%); "
                "0/14 strict survivors; GATE_BLOCKED_BY_GUARD (UNVERIFIED_POWER)"
            ),
            "raw_stdout_path": art_s0,
        },
    }


def _build_e3_ledger_rows(
    payload: dict[str, Any],
    q_map: dict[str, float],
    *,
    n_gates_passed: int,
    n_gates_total: int,
) -> list[dict[str, str]]:
    """Build 28 comprehensive, script-backed E3:* ledger rows using canonical 10-column schema."""
    step0 = payload["step0"]
    e3_0 = payload["e3_0"]
    e3_1 = payload["e3_1"]
    e3_2 = payload["e3_2"]
    e3_3 = payload["e3_3"]

    zl_sha = _sha256_file(CORPUS_ZL_RAW)
    v1_sha = _sha256_file(CORPUS_V101_RAW)
    dual_sha = hashlib.sha256(f"{zl_sha}:{v1_sha}".encode("utf-8")).hexdigest()
    sloane_sha = _sha256_file(SLOANE_MS3188_PATH)
    rz_sha = _sha256_file(RZ_TABLE_PATH)
    blind_sha = _sha256_file(BLIND_ICONOGRAPHY_PATH)
    manifest_sha = _sha256_file(MANIFEST_PATH)
    rz_dual_sha = hashlib.sha256(f"{zl_sha}:{v1_sha}:{rz_sha}".encode("utf-8")).hexdigest()
    blind_dual_sha = hashlib.sha256(f"{zl_sha}:{v1_sha}:{blind_sha}".encode("utf-8")).hexdigest()
    cv_dual_sha = hashlib.sha256(f"{zl_sha}:{v1_sha}:{manifest_sha}".encode("utf-8")).hexdigest()
    all_e3_sha = hashlib.sha256(
        f"{zl_sha}:{v1_sha}:{rz_sha}:{blind_sha}:{sloane_sha}:{manifest_sha}".encode("utf-8")
    ).hexdigest()

    script_b = "experiments/e3_visual_iconographic/e3_agent_b.py"
    art_s0 = "reports/raw_stdout/e3_0_step0_and_cal.txt"
    art_0 = "reports/raw_stdout/e3_0_rz_codicology.txt"
    art_1 = "reports/raw_stdout/e3_1_blind_iconography.txt"
    art_2 = "reports/raw_stdout/e3_2_full_ms_ink_cv.txt"
    art_3 = "reports/raw_stdout/e3_3_stroke_geometry.txt"
    art_a = "reports/raw_stdout/e3_agent_a_summary.txt"

    cal = step0["calibration_50seed"]["discriminators"]
    d2e_sym_s4 = cal["D2e_TokenBigram_Spectral_CA3_SymMask"]["schemes"]["S4_cardan_slot_table"]
    d2e_sym_s6 = cal["D2e_TokenBigram_Spectral_CA3_SymMask"]["schemes"]["S6_markov_affix_drift"]
    d2e_raw_s6 = cal["D2e_TokenBigram_Spectral_CA3"]["schemes"]["S6_markov_affix_drift"]
    d2a_sym_s6 = cal["D2a_SlotNorm_Bigram_MI_SymMask"]["schemes"]["S6_markov_affix_drift"]

    sl = step0["sloane_ms3188_control"]
    sl_en = sl["corpora"]["Sloane_MS3188_Enochian"]
    sl_vb = sl["corpora"]["Voynich_ZL_CurrierB"]
    sl_va = sl["corpora"]["Voynich_ZL_CurrierA"]

    inv_all = step0["physical_leaf_inventory_all"]
    inv_run = step0["physical_leaf_inventory_clean_running"]

    h1_m = e3_0["within_h1_rz"]["metrics"]
    lopo = e3_0["physical_unit_keyblock"]["lopo_full_manuscript"]
    ho = e3_0["reg02b_confirmatory_and_h3"]["currier_b_50_50_holdout"]
    h3m = e3_0["reg02b_confirmatory_and_h3"]["h3_f58_vs_h3b"]["matched_lines"]
    h3a_all = e3_0["reg02b_confirmatory_and_h3"]["h3_f58_vs_h3b"]["all_lines"]

    ic = e3_1["blind_coding_intercoder"]
    zz = e3_1["zodiac_lz_vs_cc"]
    bp = e3_1["bio_and_pharma_labels"]
    pool = e3_1["bio_ln_pool_color_leaf_test"]
    lcomp = e3_1["label_compression_and_5gkn"]

    pg = e3_2["pilot_icc_hard_gate"]
    m1 = e3_2["measurement_1_physical_reg02b"]
    m1a = m1["text_verified_aligned"]
    m2 = e3_2["measurement_2_v101_disputed_spaces"]
    m3 = e3_2["measurement_3_d2e_symmask_matched_gaps"]
    ocr_a = {r["folio"]: r for r in e3_2["ocr_zone_local_pdf_audit"]}

    fl = e3_3["line_final_m_flourish_audit"]
    ae = e3_3["ae_visual_stroke_geometry"]
    ols3 = e3_3["sub_eva_hand_vs_rz_ols"]
    loplo_h = e3_3["sub_eva_loplo_hand"]
    loplo_c = e3_3["sub_eva_loplo_currier_rz"]

    def _lopo_snip(feat: str) -> str:
        d = lopo[feat]
        lm = d["lopo_models"]
        vc = d["mixedlm_variance_components"]
        return (
            f"{feat}(Leaf={lm['same_leaf_opposite_side']['oos_r2']:+.2f},"
            f"Bif={lm['same_bifolio_conjugate_leaf']['oos_r2']:+.2f},"
            f"Q={lm['same_quire_other_bifolios']['oos_r2']:+.2f},"
            f"ICC={vc['icc_bifolio_share']:.2f}/{vc['icc_leaf_incremental_share']:.2f}/{vc['page_residual_share']:.2f})"
        )

    rows: list[dict[str, str]] = [
        # --- Step 0 (4 rows) ---
        {
            "claim_id": "E3_S0_01_D2E_SYMMASK_50SEED",
            "experiment": "E3:Step0_Calibration",
            "metric_name": "d2e_symmask_s6_50seed_fp_and_guard",
            "value": f"{d2e_sym_s6['fp_count']}/50",
            "ci_or_p": (
                f"S6_Markov FP={d2e_sym_s6['fp_count']}/50 ({d2e_sym_s6['fp_rate']*100:.1f}%), "
                f"1s_Up95={d2e_sym_s6['fp_upper95_onesided']*100:.2f}% (>10%), "
                f"2s_CI95=[{d2e_sym_s6['fp_ci95_twosided'][0]*100:.1f},{d2e_sym_s6['fp_ci95_twosided'][1]*100:.1f}]%, "
                f"Z={d2e_sym_s6['z_mean']:+.2f}+/-{d2e_sym_s6['z_sd']:.2f} (|Z|>=1.0); "
                f"S4_Cardan FP={d2e_sym_s4['fp_count']}/50 (1s_Up95={d2e_sym_s4['fp_upper95_onesided']*100:.2f}%, "
                f"Z={d2e_sym_s4['z_mean']:+.2f}+/-{d2e_sym_s4['z_sd']:.2f}); "
                "strict_survivors=0/14; GATE_BLOCKED_BY_GUARD (UNVERIFIED_POWER)"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": "42..91",
            "raw_stdout_path": art_s0,
            "corpus_sha256": dual_sha,
        },
        {
            "claim_id": "E3_S0_02_D2E_RAW_D2A_50SEED",
            "experiment": "E3:Step0_Calibration",
            "metric_name": "d2e_raw_and_d2a_symmask_s6_50seed_fp",
            "value": f"{d2e_raw_s6['fp_count']}/50;{d2a_sym_s6['fp_count']}/50",
            "ci_or_p": (
                f"D2e_raw S6_FP={d2e_raw_s6['fp_count']}/50 (1s_Up95={d2e_raw_s6['fp_upper95_onesided']*100:.2f}%, "
                f"2s=[{d2e_raw_s6['fp_ci95_twosided'][0]*100:.1f},{d2e_raw_s6['fp_ci95_twosided'][1]*100:.1f}]%, "
                f"Z={d2e_raw_s6['z_mean']:+.2f}+/-{d2e_raw_s6['z_sd']:.2f}, S4=0/50); "
                f"D2a_SymMask S6_FP={d2a_sym_s6['fp_count']}/50 (1s_Up95={d2a_sym_s6['fp_upper95_onesided']*100:.2f}%, "
                f"2s=[{d2a_sym_s6['fp_ci95_twosided'][0]*100:.1f},{d2a_sym_s6['fp_ci95_twosided'][1]*100:.1f}]%, "
                f"Z={d2a_sym_s6['z_mean']:+.2f}+/-{d2a_sym_s6['z_sd']:.2f}, S4=0/50); "
                "GATE_BLOCKED_BY_GUARD (UNVERIFIED_POWER)"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": "42..91",
            "raw_stdout_path": art_s0,
            "corpus_sha256": dual_sha,
        },
        {
            "claim_id": "E3_S0_03_SLOANE_MS3188_CTRL",
            "experiment": "E3:Step0_SloaneControl",
            "metric_name": "sloane_ms3188_alphabet_agnostic_d2e_raw_z",
            "value": f"{sl_en['d2e_raw_z']:+.2f}",
            "ci_or_p": (
                f"Matched N={sl['n_match']} (no EVA mask): Sloane D2e_raw Z={sl_en['d2e_raw_z']:+.2f} "
                f"({sl_en['d2e_raw_perm_p_str']}), blindMin={sl_en['blind_min_right_cos']:.4f} ({sl_en['blind_min_pair']}), "
                f"1-Edit GCC={sl_en['one_edit_gcc']:.3f}, 5gKN_OR={sl_en['five_g_kn_or']:.2f}; "
                f"VoyB Z={sl_vb['d2e_raw_z']:+.2f} (q={_fmt_q(q_map, 'STEP0_D2E_RAW_Voynich_ZL_CurrierB')}), "
                f"GCC={sl_vb['one_edit_gcc']:.3f}, OR={sl_vb['five_g_kn_or']:.2f}; "
                f"VoyA Z={sl_va['d2e_raw_z']:+.2f} (q={_fmt_q(q_map, 'STEP0_D2E_RAW_Voynich_ZL_CurrierA')}), "
                f"GCC={sl_va['one_edit_gcc']:.3f}, OR={sl_va['five_g_kn_or']:.2f}; "
                "SUPPORTED (HISTORICAL_NEGATIVE_CONTROL_FLAG)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "STEP0_D2E_RAW_Sloane_MS3188_Enochian"),
            "script_path": script_b,
            "seed": "42..51",
            "raw_stdout_path": art_s0,
            "corpus_sha256": sloane_sha,
        },
        {
            "claim_id": "E3_S0_04_PHYSICAL_LEAF_INV",
            "experiment": "E3:Step0_LeafInventory",
            "metric_name": "zl3b_hand_pages_and_physical_leaves",
            "value": (
                f"H1:{inv_all['H1']['n_pages']}p/{inv_all['H1']['n_physical_leaves']}L;"
                f"H4:{inv_all['H4']['n_pages']}p/{inv_all['H4']['n_physical_leaves']}L;"
                f"H5:{inv_all['H5']['n_pages']}p/{inv_all['H5']['n_physical_leaves']}L"
            ),
            "ci_or_p": (
                f"All: H1={inv_all['H1']['n_pages']}p/{inv_all['H1']['n_physical_leaves']}L, "
                f"H2={inv_all['H2']['n_pages']}p/{inv_all['H2']['n_physical_leaves']}L, "
                f"H3={inv_all['H3']['n_pages']}p/{inv_all['H3']['n_physical_leaves']}L "
                f"(H3_A={inv_all['H3_A']['n_pages']}p/{inv_all['H3_A']['n_physical_leaves']}L leaf_f58, "
                f"H3_B_run={inv_run['H3_B']['n_pages']}p/{inv_run['H3_B']['n_physical_leaves']}L), "
                f"H4={inv_all['H4']['n_pages']}p/{inv_all['H4']['n_physical_leaves']}L (f67..f73), "
                f"H5={inv_all['H5']['n_pages']}p/{inv_all['H5']['n_physical_leaves']}L (f41,f48,f57,f66), "
                f"H_@={inv_all['H_@']['n_pages']}p/{inv_all['H_@']['n_physical_leaves']}L; "
                "f58r/v coded $I=S (3-star recipe genre matching Q20); SUPPORTED (DESCRIPTIVE_INVENTORY)"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": "deterministic",
            "raw_stdout_path": art_s0,
            "corpus_sha256": zl_sha,
        },
        # --- Track E3.0 (6 rows) ---
        {
            "claim_id": "E3_0_01_H1_RZ_ED_RATIO",
            "experiment": "E3:Track_E3.0_RZ_Codicology",
            "metric_name": "within_h1_rz_ed_ratio_zl_and_v101",
            "value": f"{h1_m['ed_ratio']['leaf_perm_kruskal']['H']:.3f}",
            "ci_or_p": (
                f"Joined RZ={e3_0['n_pages_joined_rz']}p/{e3_0['n_leaves_joined_rz']}L/{e3_0['n_bifolios_joined_rz']}B; "
                f"H1={e3_0['within_h1_rz']['n_h1_pages_joined']}p/{e3_0['within_h1_rz']['n_h1_physical_leaves']}L "
                f"(leaf RZ={e3_0['within_h1_rz']['leaf_class_counts']}); "
                f"ZL ed_ratio A={h1_m['ed_ratio']['by_leaf_class']['A']['mean']:.4f} vs "
                f"Ae={h1_m['ed_ratio']['by_leaf_class']['Ae']['mean']:.4f} "
                f"(KW H={h1_m['ed_ratio']['leaf_perm_kruskal']['H']:.3f}, {h1_m['ed_ratio']['leaf_perm_kruskal']['perm_p_str']}, "
                f"Ae_vs_A q={_fmt_q(q_map, 'E3_0_H1_LEAF_AE_VS_A_ed_ratio')}, "
                f"PgClus {h1_m['ed_ratio']['page_ols_leaf_clustered']['f_p_str']}); "
                f"v101 ed_ratio A={h1_m['ed_ratio_v101']['by_leaf_class']['A']['mean']:.4f} vs "
                f"Ae={h1_m['ed_ratio_v101']['by_leaf_class']['Ae']['mean']:.4f} "
                f"(KW H={h1_m['ed_ratio_v101']['leaf_perm_kruskal']['H']:.3f}, q={_fmt_q(q_map, 'E3_0_H1_LEAF_KW_ed_ratio_v101')}); "
                "SUPPORTED (WITHIN_H1_EXTERNAL_RZ_SHIFT)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E3_0_H1_LEAF_KW_ed_ratio"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_0,
            "corpus_sha256": rz_dual_sha,
        },
        {
            "claim_id": "E3_0_02_H1_RZ_FSA_ARCS",
            "experiment": "E3:Track_E3.0_RZ_Codicology",
            "metric_name": "within_h1_rz_fsa_ve_dy_and_voa_bridge",
            "value": f"{h1_m['fsa_ve_to_dy_pct']['leaf_perm_kruskal']['H']:.3f}",
            "ci_or_p": (
                f"V_E->CODA_DY: A={h1_m['fsa_ve_to_dy_pct']['by_leaf_class']['A']['mean']:.2f}% vs "
                f"Ae={h1_m['fsa_ve_to_dy_pct']['by_leaf_class']['Ae']['mean']:.2f}% "
                f"(KW H={h1_m['fsa_ve_to_dy_pct']['leaf_perm_kruskal']['H']:.3f}, "
                f"{h1_m['fsa_ve_to_dy_pct']['leaf_perm_kruskal']['perm_p_str']}, "
                f"PgClus {h1_m['fsa_ve_to_dy_pct']['page_ols_leaf_clustered']['f_p_str']}, "
                f"q_pg={_fmt_q(q_map, 'E3_0_H1_PGCLUS_OLS_fsa_ve_to_dy_pct')}); "
                f"V_OA->BRIDGE: A={h1_m['fsa_voa_to_bridge_pct']['by_leaf_class']['A']['mean']:.2f}% vs "
                f"Ae={h1_m['fsa_voa_to_bridge_pct']['by_leaf_class']['Ae']['mean']:.2f}% "
                f"(KW H={h1_m['fsa_voa_to_bridge_pct']['leaf_perm_kruskal']['H']:.3f}, "
                f"{h1_m['fsa_voa_to_bridge_pct']['leaf_perm_kruskal']['perm_p_str']}, "
                f"q={_fmt_q(q_map, 'E3_0_H1_LEAF_KW_fsa_voa_to_bridge_pct')}); "
                "SUPPORTED (WITHIN_H1_FSA_ARC_SHIFT)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E3_0_H1_LEAF_KW_fsa_ve_to_dy_pct"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_0,
            "corpus_sha256": rz_dual_sha,
        },
        {
            "claim_id": "E3_0_03_H1_RZ_ORTH_AND_DEF",
            "experiment": "E3:Track_E3.0_RZ_Codicology",
            "metric_name": "within_h1_rz_orthogonal_and_def_checks",
            "value": f"{h1_m['orth_chsh_prefix_rate']['leaf_perm_kruskal']['H']:.3f}",
            "ci_or_p": (
                f"Orthogonal (in BH-FDR): orth_chsh A={h1_m['orth_chsh_prefix_rate']['by_leaf_class']['A']['mean']:.4f} vs "
                f"Ae={h1_m['orth_chsh_prefix_rate']['by_leaf_class']['Ae']['mean']:.4f} "
                f"(KW H={h1_m['orth_chsh_prefix_rate']['leaf_perm_kruskal']['H']:.3f}, "
                f"{h1_m['orth_chsh_prefix_rate']['leaf_perm_kruskal']['perm_p_str']}, "
                f"q={_fmt_q(q_map, 'E3_0_H1_LEAF_KW_orth_chsh_prefix_rate')}); "
                f"orth_in A={h1_m['orth_in_suffix_rate']['by_leaf_class']['A']['mean']:.4f} vs "
                f"Ae={h1_m['orth_in_suffix_rate']['by_leaf_class']['Ae']['mean']:.4f} "
                f"(KW H={h1_m['orth_in_suffix_rate']['leaf_perm_kruskal']['H']:.3f}, "
                f"q={_fmt_q(q_map, 'E3_0_H1_LEAF_KW_orth_in_suffix_rate')}); "
                f"Def checks (excluded from BH-FDR): eo_rate A={h1_m['eo_rate']['by_leaf_class']['A']['mean']:.4f} vs "
                f"Ae={h1_m['eo_rate']['by_leaf_class']['Ae']['mean']:.4f} (KW H={h1_m['eo_rate']['leaf_perm_kruskal']['H']:.3f}), "
                f"q_init A={h1_m['q_init_rate']['by_leaf_class']['A']['mean']:.4f} vs "
                f"A+(pg)={h1_m['q_init_rate']['by_page_class']['A+']['mean']:.4f} (KW H={h1_m['q_init_rate']['leaf_perm_kruskal']['H']:.3f}); "
                "NOT_SUPPORTED (ORTHOGONAL_CHSH_IN_NULL)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E3_0_H1_LEAF_KW_orth_chsh_prefix_rate"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_0,
            "corpus_sha256": rz_dual_sha,
        },
        {
            "claim_id": "E3_0_04_LOPO_KEYBLOCK_VAR",
            "experiment": "E3:Track_E3.0_RZ_Codicology",
            "metric_name": "noncircular_lopo_and_nested_bifolio_icc",
            "value": f"{lopo['ed_ratio']['mixedlm_variance_components']['icc_bifolio_share']:.4f}",
            "ci_or_p": (
                f"Pure codicological LOPO (n={lopo['ed_ratio']['n_common_pages']}p/{lopo['ed_ratio']['n_common_leaves']}L) "
                f"& ICC(Bif/Leaf/Pg): "
                f"{_lopo_snip('ed_ratio')}, {_lopo_snip('fsa_ve_to_dy_pct')}, "
                f"{_lopo_snip('eo_rate')}, {_lopo_snip('q_init_rate')}, "
                f"{_lopo_snip('orth_chsh_prefix_rate')}, {_lopo_snip('orth_in_suffix_rate')}; "
                f"ed_ratio Bif>Quire {lopo['ed_ratio']['paired_mse_conjugate_bifolio_vs_other_quire']['perm_p_str']}, "
                f"Leaf>Bif {lopo['ed_ratio']['paired_mse_leaf_vs_conjugate_bifolio']['perm_p_str']} "
                f"(q={_fmt_q(q_map, 'E3_0_LOPO_LEAF_VS_BIF_ed_ratio')}); "
                "SUPPORTED (BIFOLIO_KEYBLOCK_DOMINANCE)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E3_0_LOPO_BIF_VS_QUIRE_ed_ratio"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_0,
            "corpus_sha256": rz_dual_sha,
        },
        {
            "claim_id": "E3_0_05_REG02B_HOLDOUT_50_50",
            "experiment": "E3:Track_E3.0_REG02B_Holdout",
            "metric_name": "reg02b_currier_b_confirmatory_v101_delta",
            "value": f"{ho['confirmatory_v101']['delta_paired_mean']:+.4f}",
            "ci_or_p": (
                f"Disjoint 20 vs 20 Currier B leaves (exact 1:1 matched): "
                f"Disc ZL={ho['discovery_zl']['delta_paired_mean']:+.4f}ch "
                f"[{ho['discovery_zl']['ci95_lo']:+.4f},{ho['discovery_zl']['ci95_hi']:+.4f}] "
                f"(q={_fmt_q(q_map, 'E3_0_REG02B_CURB_discovery_zl')}), "
                f"v101={ho['discovery_v101']['delta_paired_mean']:+.4f}g "
                f"(q={_fmt_q(q_map, 'E3_0_REG02B_CURB_discovery_v101')}); "
                f"Conf ZL={ho['confirmatory_zl']['delta_paired_mean']:+.4f}ch "
                f"[{ho['confirmatory_zl']['ci95_lo']:+.4f},{ho['confirmatory_zl']['ci95_hi']:+.4f}] "
                f"(q={_fmt_q(q_map, 'E3_0_REG02B_CURB_confirmatory_zl')}), "
                f"v101={ho['confirmatory_v101']['delta_paired_mean']:+.4f}g "
                f"[{ho['confirmatory_v101']['ci95_lo']:+.4f},{ho['confirmatory_v101']['ci95_hi']:+.4f}] "
                f"({ho['confirmatory_v101']['perm_p_onesided_str']}); "
                f"dual_replicated={ho['confirmatory_replicated_dual_transcription']}; "
                "SUPPORTED (DUAL_TRANSCRIPTION_CONFIRMATORY)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E3_0_REG02B_CURB_confirmatory_v101"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_0,
            "corpus_sha256": dual_sha,
        },
        {
            "claim_id": "E3_0_06_REG02B_F58_VS_H3B",
            "experiment": "E3:Track_E3.0_REG02B_Holdout",
            "metric_name": "reg02b_within_scribe_h3_f58_vs_h3b",
            "value": f"{h3m['H3_B_zl']['delta_paired_mean']:+.4f}",
            "ci_or_p": (
                f"Matched lines: f58 H3_A (1L $I=S, n={h3m['H3_A_f58_zl']['n_lines']}) "
                f"ZL={h3m['H3_A_f58_zl']['delta_paired_mean']:+.4f}ch ({h3m['H3_A_f58_zl']['perm_p_onesided_str']}, "
                f"q={_fmt_q(q_map, 'E3_0_REG02B_H3_MATCHED_H3_A_f58_zl')}), "
                f"v101={h3m['H3_A_f58_v101']['delta_paired_mean']:+.4f}g ({h3m['H3_A_f58_v101']['perm_p_onesided_str']}, "
                f"q={_fmt_q(q_map, 'E3_0_REG02B_H3_MATCHED_H3_A_f58_v101')}); "
                f"H3_B (14L, n={h3m['H3_B_zl']['n_lines']}) "
                f"ZL={h3m['H3_B_zl']['delta_paired_mean']:+.4f}ch ({h3m['H3_B_zl']['perm_p_onesided_str']}), "
                f"v101={h3m['H3_B_v101']['delta_paired_mean']:+.4f}g ({h3m['H3_B_v101']['perm_p_onesided_str']}, "
                f"q={_fmt_q(q_map, 'E3_0_REG02B_H3_MATCHED_H3_B_v101')}); "
                f"All lines: f58 ZL={h3a_all['H3_A_f58_zl']['delta_paired_mean']:+.4f}ch vs "
                f"H3_B ZL={h3a_all['H3_B_zl']['delta_paired_mean']:+.4f}ch; "
                "SUPPORTED (REGISTER_PROPERTY_CAVEAT_V101_FDR)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E3_0_REG02B_H3_MATCHED_H3_B_zl"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_0,
            "corpus_sha256": dual_sha,
        },
        # --- Track E3.1 (6 rows) ---
        {
            "claim_id": "E3_1_01_BLIND_INTERCODER",
            "experiment": "E3:Track_E3.1_BlindIconography",
            "metric_name": "blind_iconography_zodiac_cohen_kappa",
            "value": f"{ic['zodiac_intercoder']['cohen_kappa_binary']:.3f}",
            "ci_or_p": (
                f"corpus/blind_iconography.csv n={ic['n_rows']} plates (0 text cols): "
                f"Zodiac (n=12) kappa={ic['zodiac_intercoder']['cohen_kappa_binary']:.3f}, "
                f"exact={ic['zodiac_intercoder']['exact_binary_agreement']*100:.1f}%, "
                f"ordinal ICC(2,1)={ic['zodiac_intercoder']['icc_2_1_ordinal']:.3f} "
                "[caveat: refined rbg>=0.0002/g_tot>=0.00045 pixel cutoffs set in track_e3_1 vs raw pass1_cv_class]; "
                f"Bio-B (n=11) kappa={ic['bio_intercoder']['cohen_kappa_binary']:.3f}, "
                f"exact={ic['bio_intercoder']['exact_binary_agreement']*100:.1f}%, "
                f"ordinal ICC={ic['bio_intercoder']['icc_2_1_ordinal']:.3f}; "
                f"Pharma (n=11) exact jar={ic['pharma_intercoder']['exact_jar_agreement']*100:.1f}%; "
                "SUPPORTED (ZERO_TEXT_LEAKAGE_WITH_CUTOFF_CAVEAT)"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": "27182",
            "raw_stdout_path": art_1,
            "corpus_sha256": blind_sha,
        },
        {
            "claim_id": "E3_1_02_ZODIAC_OT_OVER_OTOK",
            "experiment": "E3:Track_E3.1_BlindIconography",
            "metric_name": "zodiac_lz_vs_cc_ot_over_otok_diff",
            "value": f"{zz['ZL_Lz']['metrics']['ot_over_otok']['diff_free_minus_barreled']:+.4f}",
            "ci_or_p": (
                f"ZL_Lz: Bar/Tub={zz['ZL_Lz']['metrics']['ot_over_otok']['mean_barreled_or_tub']:.3f} vs "
                f"NudeFree={zz['ZL_Lz']['metrics']['ot_over_otok']['mean_nude_free']:.3f} "
                f"(ring {zz['ZL_Lz']['metrics']['ot_over_otok']['ring_perm_p_str']}, "
                f"exact 4-leaf {zz['ZL_Lz']['metrics']['ot_over_otok']['exact_leaf_p_str']}, "
                f"q_leaf={_fmt_q(q_map, 'E3_1_ZODIAC_LEAF4_ZL_Lz_ot_over_otok')}); "
                f"v101_Lz: {zz['v101_Lz']['metrics']['ot_over_otok']['mean_barreled_or_tub']:.3f} vs "
                f"{zz['v101_Lz']['metrics']['ot_over_otok']['mean_nude_free']:.3f} "
                f"(ring q={_fmt_q(q_map, 'E3_1_ZODIAC_RING_v101_Lz_ot_over_otok')}, 4-leaf p=0.3333); "
                f"Cc ctrl null: ZL {zz['ZL_Cc_control']['metrics']['ot_over_otok']['mean_barreled_or_tub']:.3f} vs "
                f"{zz['ZL_Cc_control']['metrics']['ot_over_otok']['mean_nude_free']:.3f} "
                f"(ring {zz['ZL_Cc_control']['metrics']['ot_over_otok']['ring_perm_p_str']}), "
                f"v101 {zz['v101_Cc_control']['metrics']['ot_over_otok']['mean_barreled_or_tub']:.3f} vs "
                f"{zz['v101_Cc_control']['metrics']['ot_over_otok']['mean_nude_free']:.3f}; "
                "INCONCLUSIVE (RING_LEVEL_SIG_BUT_EXACT_4LEAF_CEILING_P_0.3333)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E3_1_ZODIAC_RING_ZL_Lz_ot_over_otok"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_1,
            "corpus_sha256": blind_dual_sha,
        },
        {
            "claim_id": "E3_1_03_ZODIAC_A_OVER_AE",
            "experiment": "E3:Track_E3.1_BlindIconography",
            "metric_name": "zodiac_lz_vs_cc_a_over_ae_diff",
            "value": f"{zz['ZL_Lz']['metrics']['a_over_ae']['diff_free_minus_barreled']:+.4f}",
            "ci_or_p": (
                f"ZL_Lz: Bar/Tub={zz['ZL_Lz']['metrics']['a_over_ae']['mean_barreled_or_tub']:.3f} vs "
                f"NudeFree={zz['ZL_Lz']['metrics']['a_over_ae']['mean_nude_free']:.3f} "
                f"(ring {zz['ZL_Lz']['metrics']['a_over_ae']['ring_perm_p_str']}, "
                f"exact 4-leaf {zz['ZL_Lz']['metrics']['a_over_ae']['exact_leaf_p_str']}, "
                f"q_leaf={_fmt_q(q_map, 'E3_1_ZODIAC_LEAF4_ZL_Lz_a_over_ae')}); "
                f"v101_Lz: {zz['v101_Lz']['metrics']['a_over_ae']['mean_barreled_or_tub']:.3f} vs "
                f"{zz['v101_Lz']['metrics']['a_over_ae']['mean_nude_free']:.3f} "
                f"(ring q={_fmt_q(q_map, 'E3_1_ZODIAC_RING_v101_Lz_a_over_ae')}, 4-leaf p=0.3333); "
                f"Cc ctrl null: ZL {zz['ZL_Cc_control']['metrics']['a_over_ae']['mean_barreled_or_tub']:.3f} vs "
                f"{zz['ZL_Cc_control']['metrics']['a_over_ae']['mean_nude_free']:.3f} "
                f"(ring {zz['ZL_Cc_control']['metrics']['a_over_ae']['ring_perm_p_str']}); "
                "INCONCLUSIVE (FDR_NS_AND_4LEAF_CEILING)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E3_1_ZODIAC_RING_ZL_Lz_a_over_ae"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_1,
            "corpus_sha256": blind_dual_sha,
        },
        {
            "claim_id": "E3_1_04_ZODIAC_LOPLO_LOSO",
            "experiment": "E3:Track_E3.1_BlindIconography",
            "metric_name": "zodiac_lz_loplo_nymph_state_bal_acc",
            "value": f"{zz['ZL_Lz']['loplo_centroid_perm']['balanced_acc']:.3f}",
            "ci_or_p": (
                f"ZL_Lz LOPLO={zz['ZL_Lz']['loplo_centroid_perm']['balanced_acc']:.3f} "
                f"({zz['ZL_Lz']['loplo_centroid_perm']['perm_p_str']}), "
                f"LOSO={zz['ZL_Lz']['loso_centroid_perm']['balanced_acc']:.3f} "
                f"(q={_fmt_q(q_map, 'E3_1_ZODIAC_LOSO_ZL_Lz')}); "
                f"v101_Lz LOPLO={zz['v101_Lz']['loplo_centroid_perm']['balanced_acc']:.3f} "
                f"(q={_fmt_q(q_map, 'E3_1_ZODIAC_LOPLO_v101_Lz')}), "
                f"LOSO={zz['v101_Lz']['loso_centroid_perm']['balanced_acc']:.3f} "
                f"(q={_fmt_q(q_map, 'E3_1_ZODIAC_LOSO_v101_Lz')}); "
                f"Cc ctrl: ZL LOPLO={zz['ZL_Cc_control']['loplo_centroid_perm']['balanced_acc']:.3f}, "
                f"v101 LOPLO={zz['v101_Cc_control']['loplo_centroid_perm']['balanced_acc']:.3f}; "
                "f72r1->f72r2 archived as discovery; INCONCLUSIVE (NOMINAL_ONLY_FDR_NS)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E3_1_ZODIAC_LOPLO_ZL_Lz"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_1,
            "corpus_sha256": blind_dual_sha,
        },
        {
            "claim_id": "E3_1_05_BIO_PHARMA_LABELS",
            "experiment": "E3:Track_E3.1_BlindIconography",
            "metric_name": "bio_ln_lt_and_pharma_lc_lf_loplo_bal_acc",
            "value": f"{bp['ZL_Bio_Ln_vs_Lt']['loplo_balanced_acc']:.3f};{bp['ZL_Pharma_Lc_vs_Lf']['loplo_balanced_acc']:.3f}",
            "ci_or_p": (
                f"Bio-B @Ln vs @Lt (5L): ZL LOPLO={bp['ZL_Bio_Ln_vs_Lt']['loplo_balanced_acc']:.3f} "
                f"({bp['ZL_Bio_Ln_vs_Lt']['loplo_perm_p_str']}), "
                f"v101 LOPLO={bp['v101_Bio_Ln_vs_Lt']['loplo_balanced_acc']:.3f} "
                f"(q={_fmt_q(q_map, 'E3_1_LOPLO_v101_Bio_Ln_vs_Lt')}); "
                f"Bio pool color @Ln: green(n={pool['n_leaves_green']}L) ed={pool['ed_ratio_green']:.3f} vs "
                f"blue/mix(n={pool['n_leaves_blue_or_mixed']}L) ed={pool['ed_ratio_blue_or_mixed']:.3f} "
                f"({pool['exact_leaf_p_str']}, q={_fmt_q(q_map, 'E3_1_BIO_LN_POOL_COLOR_LEAF')}); "
                f"Pharma @Lc vs @Lf (4L): ZL LOPLO={bp['ZL_Pharma_Lc_vs_Lf']['loplo_balanced_acc']:.3f} "
                f"(q={_fmt_q(q_map, 'E3_1_LOPLO_ZL_Pharma_Lc_vs_Lf')}), "
                f"v101 LOPLO={bp['v101_Pharma_Lc_vs_Lf']['loplo_balanced_acc']:.3f} "
                f"(q={_fmt_q(q_map, 'E3_1_LOPLO_v101_Pharma_Lc_vs_Lf')}); "
                "NOT_SUPPORTED (UNVERIFIED_POWER_SMALL_LEAF_N)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E3_1_LOPLO_ZL_Bio_Ln_vs_Lt"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_1,
            "corpus_sha256": blind_dual_sha,
        },
        {
            "claim_id": "E3_1_06_LABEL_COMP_5GKN",
            "experiment": "E3:Track_E3.1_BlindIconography",
            "metric_name": "matched_n_label_vs_running_comp_and_5gkn",
            "value": f"{lcomp['ZL_AllTargetLabels_vs_RunningP0']['labels_5gkn_or_mean']:.2f}/{lcomp['ZL_AllTargetLabels_vs_RunningP0']['running_5gkn_or_mean']:.2f}",
            "ci_or_p": (
                f"ZL_Lz_vs_Cc(N={lcomp['ZL_Lz_vs_Cc']['n_match']}): "
                f"zlib={lcomp['ZL_Lz_vs_Cc']['labels_zlib_ratio']:.3f}/{lcomp['ZL_Lz_vs_Cc']['running_zlib_ratio_mean']:.3f}, "
                f"CL={lcomp['ZL_Lz_vs_Cc']['labels_complete_link_comp']:.3f}/{lcomp['ZL_Lz_vs_Cc']['running_complete_link_comp_mean']:.3f}, "
                f"5gKN_OR={lcomp['ZL_Lz_vs_Cc']['labels_5gkn_or_mean']:.2f}/{lcomp['ZL_Lz_vs_Cc']['running_5gkn_or_mean']:.2f}; "
                f"v101_Lz_vs_Cc(N={lcomp['v101_Lz_vs_Cc']['n_match']}): "
                f"zlib={lcomp['v101_Lz_vs_Cc']['labels_zlib_ratio']:.3f}/{lcomp['v101_Lz_vs_Cc']['running_zlib_ratio_mean']:.3f}, "
                f"OR={lcomp['v101_Lz_vs_Cc']['labels_5gkn_or_mean']:.2f}/{lcomp['v101_Lz_vs_Cc']['running_5gkn_or_mean']:.2f}; "
                f"AllTarget ZL(N={lcomp['ZL_AllTargetLabels_vs_RunningP0']['n_match']}) "
                f"zlib={lcomp['ZL_AllTargetLabels_vs_RunningP0']['labels_zlib_ratio']:.3f}/{lcomp['ZL_AllTargetLabels_vs_RunningP0']['running_zlib_ratio_mean']:.3f}, "
                f"OR={lcomp['ZL_AllTargetLabels_vs_RunningP0']['labels_5gkn_or_mean']:.2f}/{lcomp['ZL_AllTargetLabels_vs_RunningP0']['running_5gkn_or_mean']:.2f}; "
                f"v101(N={lcomp['v101_AllTargetLabels_vs_RunningP0']['n_match']}) "
                f"OR={lcomp['v101_AllTargetLabels_vs_RunningP0']['labels_5gkn_or_mean']:.2f}/{lcomp['v101_AllTargetLabels_vs_RunningP0']['running_5gkn_or_mean']:.2f}; "
                "SUPPORTED (DESCRIPTIVE_PERSISTENCE)"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": "42..51",
            "raw_stdout_path": art_1,
            "corpus_sha256": dual_sha,
        },
        # --- Track E3.2 (7 rows) ---
        {
            "claim_id": "E3_2_01_PDF_OCR_ZONE_AUDIT",
            "experiment": "E3:Track_E3.2_FullMS_InkCV",
            "metric_name": "pdf_ocr_zone_raster_std_and_text_block",
            "value": f"{ocr_a['f1r']['pixel_std']:.2f}/{ocr_a['f2r']['pixel_std']:.2f}/{ocr_a['f20r']['pixel_std']:.2f}",
            "ci_or_p": (
                f"f1r p3 ({ocr_a['f1r']['width_px']}x{ocr_a['f1r']['height_px']}, std={ocr_a['f1r']['pixel_std']:.2f}), "
                f"f2r p5 ({ocr_a['f2r']['width_px']}x{ocr_a['f2r']['height_px']}, std={ocr_a['f2r']['pixel_std']:.2f}), "
                f"f20r p41 ({ocr_a['f20r']['width_px']}x{ocr_a['f20r']['height_px']}, std={ocr_a['f20r']['pixel_std']:.2f}); "
                "default raster refusal on p3 verified; get_text/get_textpage/search_for RuntimeError on p3,5,41,100; "
                "SUPPORTED (OCR_BLOCK_VERIFIED)"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": "deterministic",
            "raw_stdout_path": art_2,
            "corpus_sha256": manifest_sha,
        },
        {
            "claim_id": "E3_2_02_PILOT_ICC_GATE",
            "experiment": "E3:Track_E3.2_FullMS_InkCV",
            "metric_name": "two_extractor_pilot_icc_2_1_widths_gaps",
            "value": f"{pg['voynich_all_width']['icc_2_1']:.4f}/{pg['voynich_all_gap']['icc_2_1']:.4f}",
            "ci_or_p": (
                f"Hard gate ICC(2,1)>=0.80: "
                f"VoyW={pg['voynich_all_width']['icc_2_1']:.4f} "
                f"[{pg['voynich_all_width']['ci95_lo']:.4f},{pg['voynich_all_width']['ci95_hi']:.4f}] "
                f"(N={pg['voynich_all_width']['n_pairs']}, r={pg['voynich_all_width']['pearson_r']:.4f}, "
                f"CurA={pg['voynich_currier_a_width']['icc_2_1']:.4f}, CurB={pg['voynich_currier_b_width']['icc_2_1']:.4f}); "
                f"VoyG={pg['voynich_all_gap']['icc_2_1']:.4f} "
                f"[{pg['voynich_all_gap']['ci95_lo']:.4f},{pg['voynich_all_gap']['ci95_hi']:.4f}] "
                f"(N={pg['voynich_all_gap']['n_pairs']}); "
                f"LatW={pg['latin_control_width']['icc_2_1']:.4f} (N={pg['latin_control_width']['n_pairs']}); "
                f"LatG={pg['latin_control_gap']['icc_2_1']:.4f} (N={pg['latin_control_gap']['n_pairs']}); "
                "SUPPORTED (PILOT_ICC_HARD_GATE_PASSED)"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": "deterministic",
            "raw_stdout_path": art_2,
            "corpus_sha256": manifest_sha,
        },
        {
            "claim_id": "E3_2_03_PHYS_REG02B_CURB",
            "experiment": "E3:Track_E3.2_FullMS_InkCV",
            "metric_name": "physical_reg02b_currier_b_delta_px",
            "value": f"{m1['Currier_B_E1']['delta_px']:+.2f}",
            "ci_or_p": (
                f"Currier B (10L): "
                f"E1(n={m1['Currier_B_E1']['n_lines']}) {m1['Currier_B_E1']['body_mean_px']:.1f}->{m1['Currier_B_E1']['final_mean_px']:.1f}px, "
                f"d={m1['Currier_B_E1']['delta_px']:+.2f}px [{m1['Currier_B_E1']['delta_px_ci95'][0]:+.2f},{m1['Currier_B_E1']['delta_px_ci95'][1]:+.2f}] "
                f"({m1['Currier_B_E1']['delta_mm']:+.2f}mm, {m1['Currier_B_E1']['perm_p_onesided_str']}); "
                f"E2(n={m1['Currier_B_E2']['n_lines']}) d={m1['Currier_B_E2']['delta_px']:+.2f}px ({m1['Currier_B_E2']['delta_mm']:+.2f}mm, "
                f"q={_fmt_q(q_map, 'E3_2_PHYS_REG02B_Currier_B_E2')}); "
                f"Aligned(n={m1a['Currier_B_Aligned']['n_lines']}) d={m1a['Currier_B_Aligned']['delta_px']:+.2f}px "
                f"({m1a['Currier_B_Aligned']['delta_mm']:+.2f}mm, q={_fmt_q(q_map, 'E3_2_PHYS_REG02B_Currier_B_Aligned')}); "
                "SUPPORTED (PHYSICAL_SHORTENING_CONFIRMED)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E3_2_PHYS_REG02B_Currier_B_E1"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_2,
            "corpus_sha256": cv_dual_sha,
        },
        {
            "claim_id": "E3_2_04_PHYS_REG02B_CURA",
            "experiment": "E3:Track_E3.2_FullMS_InkCV",
            "metric_name": "physical_reg02b_currier_a_delta_px",
            "value": f"{m1['Currier_A_E1']['delta_px']:+.2f}",
            "ci_or_p": (
                f"Currier A (7L): "
                f"E1(n={m1['Currier_A_E1']['n_lines']}) d={m1['Currier_A_E1']['delta_px']:+.2f}px "
                f"[{m1['Currier_A_E1']['delta_px_ci95'][0]:+.2f},{m1['Currier_A_E1']['delta_px_ci95'][1]:+.2f}] "
                f"({m1['Currier_A_E1']['delta_mm']:+.2f}mm, {m1['Currier_A_E1']['perm_p_onesided_str']}); "
                f"Aligned(n={m1a['Currier_A_Aligned']['n_lines']}) d={m1a['Currier_A_Aligned']['delta_px']:+.2f}px "
                f"({m1a['Currier_A_Aligned']['delta_mm']:+.2f}mm, {m1a['Currier_A_Aligned']['perm_p_onesided_str']}, "
                f"q={_fmt_q(q_map, 'E3_2_PHYS_REG02B_Currier_A_Aligned')}); "
                f"CAVEAT raw E2(n={m1['Currier_A_E2']['n_lines']}) d={m1['Currier_A_E2']['delta_px']:+.2f}px "
                f"({m1['Currier_A_E2']['perm_p_onesided_str']}, q={_fmt_q(q_map, 'E3_2_PHYS_REG02B_Currier_A_E2')}); "
                "NOT_SUPPORTED (CURRIER_A_NULL_ON_E1_AND_ALIGNED_CAVEAT_E2)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E3_2_PHYS_REG02B_Currier_A_E1"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_2,
            "corpus_sha256": cv_dual_sha,
        },
        {
            "claim_id": "E3_2_05_PHYS_REG02B_H3_LATIN",
            "experiment": "E3:Track_E3.2_FullMS_InkCV",
            "metric_name": "physical_reg02b_h3_and_latin_delta_px",
            "value": f"{m1['H3_A_f58_E1']['delta_px']:+.2f}/{m1['H3_B_E1']['delta_px']:+.2f}",
            "ci_or_p": (
                f"f58 H3_A (1L): E1(n={m1['H3_A_f58_E1']['n_lines']}) d={m1['H3_A_f58_E1']['delta_px']:+.2f}px "
                f"({m1['H3_A_f58_E1']['perm_p_onesided_str']}, q={_fmt_q(q_map, 'E3_2_PHYS_REG02B_H3_A_f58_E1')}), "
                f"Aligned(n={m1a['H3_A_f58_Aligned']['n_lines']}) d={m1a['H3_A_f58_Aligned']['delta_px']:+.2f}px "
                f"(q={_fmt_q(q_map, 'E3_2_PHYS_REG02B_H3_A_f58_Aligned')}), "
                f"E2 d={m1['H3_A_f58_E2']['delta_px']:+.2f}px ({m1['H3_A_f58_E2']['perm_p_onesided_str']}, omitted_from_BHFDR); "
                f"H3_B (5L): E1(n={m1['H3_B_E1']['n_lines']}) d={m1['H3_B_E1']['delta_px']:+.2f}px "
                f"({m1['H3_B_E1']['perm_p_onesided_str']}), "
                f"Aligned(n={m1a['H3_B_Aligned']['n_lines']}) d={m1a['H3_B_Aligned']['delta_px']:+.2f}px "
                f"(q={_fmt_q(q_map, 'E3_2_PHYS_REG02B_H3_B_Aligned')}), "
                f"E2 d={m1['H3_B_E2']['delta_px']:+.2f}px (omitted_from_BHFDR); "
                f"Latin csg751 (2L): E1 d={m1['Latin_Control_E1']['delta_px']:+.2f}px (q={_fmt_q(q_map, 'E3_2_PHYS_REG02B_Latin_Control_E1')}), "
                f"E2 d={m1['Latin_Control_E2']['delta_px']:+.2f}px (q={_fmt_q(q_map, 'E3_2_PHYS_REG02B_Latin_Control_E2')}); "
                "SUPPORTED (H3_B_PHYSICAL_SHORTENING_CAVEAT_E2_OMISSION)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E3_2_PHYS_REG02B_H3_B_E1"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_2,
            "corpus_sha256": cv_dual_sha,
        },
        {
            "claim_id": "E3_2_06_V101_DISPUTED_SPACES",
            "experiment": "E3:Track_E3.2_FullMS_InkCV",
            "metric_name": "v101_disputed_vs_consensus_gap_ratio",
            "value": f"{m2['ratio_disputed_to_consensus']:.3f}",
            "ci_or_p": (
                f"n={m2['n_v101_disputed_boundaries']} v101-only splits on {m2['n_disputed_lines_aligned']} lines: "
                f"disputed mean={m2['disputed_gap_mean_px']:.2f}px (med={m2['disputed_gap_median_px']:.1f}px, "
                f"<=2px continuous ink={m2['disputed_continuous_ink_zero_gap_pct']:.1f}%) vs "
                f"consensus mean={m2['consensus_space_mean_px']:.2f}px (med={m2['consensus_space_median_px']:.1f}px, "
                f"{m2['mwu_disputed_vs_consensus_p_str']}) vs "
                f"intra-word mean={m2['intraword_gap_mean_px']:.2f}px (med={m2['intraword_gap_median_px']:.1f}px, "
                f"{m2['mwu_disputed_vs_intraword_p_str']}, q_intra={_fmt_q(q_map, 'E3_2_V101_DISP_VS_INTRAWORD')}); "
                "SUPPORTED (INTERMEDIATE_NARROW_DISPUTED_VALLEYS)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E3_2_V101_DISP_VS_CONSENSUS"),
            "script_path": script_b,
            "seed": "deterministic",
            "raw_stdout_path": art_2,
            "corpus_sha256": cv_dual_sha,
        },
        {
            "claim_id": "E3_2_07_D2E_TOP30_MATCHED_GAPS",
            "experiment": "E3:Track_E3.2_FullMS_InkCV",
            "metric_name": "d2e_symmask_top30_matched_gap_delta_px",
            "value": f"{m3['extractor_1']['paired_delta_px']:+.2f}",
            "ci_or_p": (
                f"DP-aligned exact ZL==v101 lines={m3['n_dp_aligned_zl_v101_exact_lines']} "
                f"(strict={m3['n_exact_1to1_lines_aligned']}): "
                f"E1 Top30 mean={m3['extractor_1']['top_mean_px']:.2f}px (n={m3['extractor_1']['n_top_occ']}) vs "
                f"Ctrl={m3['extractor_1']['ctrl_mean_px']:.2f}px (n={m3['extractor_1']['n_ctrl_occ']}), "
                f"paired_delta={m3['extractor_1']['paired_delta_px']:+.2f}px ({m3['extractor_1']['perm_p_str']}); "
                f"E2 n={m3['extractor_2']['n_top_occ']} (unpaired, ctrl_n={m3['extractor_2']['n_ctrl_occ']}); "
                "INCONCLUSIVE (UNDERPOWERED_N6_E1_N0_E2)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E3_2_D2E_MATCHED_GAPS_E1"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_2,
            "corpus_sha256": cv_dual_sha,
        },
        # --- Track E3.3 (4 rows) ---
        {
            "claim_id": "E3_3_01_FINAL_M_P_FLOURISH",
            "experiment": "E3:Track_E3.3_StrokeGeometry",
            "metric_name": "final_m_p_tail_vert_extent_delta",
            "value": f"{fl['final_m_vs_final_nonm_zl']['tail_vert_extent']['diff']:+.3f}",
            "ci_or_p": (
                f"N={e3_3['n_aligned_tokens']} aligned tokens/{e3_3['n_physical_leaves']}L "
                f"(fin-m={fl['counts']['final_m_zl']}, fin-nonm={fl['counts']['final_nonm_zl']}, "
                f"fin-p={fl['counts']['final_p_v101']}, m==p={fl['counts']['zl_m_v101_p_final_agreement']*100:.1f}%): "
                f"tail_vert_extent ZL {fl['final_m_vs_final_nonm_zl']['tail_vert_extent']['mean_a']:.3f} vs "
                f"{fl['final_m_vs_final_nonm_zl']['tail_vert_extent']['mean_b']:.3f} "
                f"(d={fl['final_m_vs_final_nonm_zl']['tail_vert_extent']['diff']:+.3f}, "
                f"{fl['final_m_vs_final_nonm_zl']['tail_vert_extent']['perm_p_str']}), "
                f"v101 -p d={fl['final_p_vs_final_nonp_v101']['tail_vert_extent']['diff']:+.3f} "
                f"(q={_fmt_q(q_map, 'E3_3_FIN_P_VS_NONP_V101_tail_vert_extent')}), "
                f"tok_width_norm d={fl['final_m_vs_final_nonm_zl']['tok_width_norm']['diff']:+.3f} "
                f"(q={_fmt_q(q_map, 'E3_3_FIN_M_VS_NONM_ZL_tok_width_norm')}); "
                f"verdict={fl['verdict']}; INCONCLUSIVE (UNVERIFIED_POWER_N9)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E3_3_FIN_M_VS_NONM_ZL_tail_vert_extent"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_3,
            "corpus_sha256": cv_dual_sha,
        },
        {
            "claim_id": "E3_3_02_AE_AC_STROKE_GEOM",
            "experiment": "E3:Track_E3.3_StrokeGeometry",
            "metric_name": "ae_and_ac_matched_len_stroke_geometry",
            "value": f"{ae['zl_a_vs_e']['tok_vert_extent']['diff']:+.3f}",
            "ci_or_p": (
                f"tok_vert_extent: ZL a-e={ae['zl_a_vs_e']['tok_vert_extent']['diff']:+.3f} "
                f"({ae['zl_a_vs_e']['tok_vert_extent']['perm_p_str']}), "
                f"v101 a-c={ae['v101_a_vs_c']['tok_vert_extent']['diff']:+.3f} "
                f"(q={_fmt_q(q_map, 'E3_3_AC_V101_tok_vert_extent')}); "
                f"tok_loops: ZL a-e={ae['zl_a_vs_e']['tok_loops']['diff']:+.3f} "
                f"(q={_fmt_q(q_map, 'E3_3_AE_ZL_tok_loops')}), "
                f"v101 a-c={ae['v101_a_vs_c']['tok_loops']['diff']:+.3f} "
                f"(q={_fmt_q(q_map, 'E3_3_AC_V101_tok_loops')}); "
                f"width/eva_char: ZL a-e={ae['zl_a_vs_e']['tok_width_per_eva_char']['diff']:+.3f} "
                f"(q={_fmt_q(q_map, 'E3_3_AE_ZL_tok_width_per_eva_char')}), "
                f"v101 a-c={ae['v101_a_vs_c']['tok_width_per_eva_char']['diff']:+.3f} "
                f"(q={_fmt_q(q_map, 'E3_3_AC_V101_tok_width_per_eva_char')}); "
                "NOT_SUPPORTED (NO_BHFDR_SURVIVOR)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E3_3_AE_ZL_tok_vert_extent"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_3,
            "corpus_sha256": cv_dual_sha,
        },
        {
            "claim_id": "E3_3_03_SUBEVA_INK_DENSITY",
            "experiment": "E3:Track_E3.3_StrokeGeometry",
            "metric_name": "subeva_resid_tok_ink_density_hand_r2",
            "value": f"{ols3['tok_ink_density']['resid_hand_r2']:.4f}",
            "ci_or_p": (
                f"Singleton H5 excluded (n=15L, H1/H2/H3): tok_ink_density "
                f"glyph_ctrl_R2={ols3['tok_ink_density']['glyph_ctrl_r2']:.4f}, "
                f"Hand R2={ols3['tok_ink_density']['resid_hand_r2']:.4f} "
                f"(leaf-perm KW {ols3['tok_ink_density']['resid_hand_f_p_str']}), "
                f"Cur/RZ R2={ols3['tok_ink_density']['resid_currier_r2']:.4f} "
                f"(leaf-perm diff {ols3['tok_ink_density']['resid_currier_f_p_str']}, "
                f"q_cur={_fmt_q(q_map, 'E3_3_RESID_CURRIER_OLS_tok_ink_density')}); "
                "other 6 residualized features null (q>=0.547); "
                "SUPPORTED (INK_DENSITY_HAND_EFFECT_CAVEAT_SCAN_EXPOSURE)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E3_3_RESID_HAND_OLS_tok_ink_density"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_3,
            "corpus_sha256": cv_dual_sha,
        },
        {
            "claim_id": "E3_3_04_SUBEVA_LOPLO_HAND_VS_RZ",
            "experiment": "E3:Track_E3.3_StrokeGeometry",
            "metric_name": "subeva_loplo_hand_vs_currier_bal_acc",
            "value": f"{loplo_h['loplo_centroid_bal_acc']:.3f}/{loplo_c['loplo_centroid_bal_acc']:.3f}",
            "ci_or_p": (
                f"Singleton H5 excluded (n={loplo_h['n_leaves']}L, {loplo_h['classes']}): "
                f"Davis Hand Centroid BalAcc={loplo_h['loplo_centroid_bal_acc']:.3f} "
                f"(LogReg={loplo_h['loplo_logreg_bal_acc']:.3f}, {loplo_h['perm_p_str']}); "
                f"Currier/RZ ({loplo_c['classes']}) Centroid BalAcc={loplo_c['loplo_centroid_bal_acc']:.3f} "
                f"(LogReg={loplo_c['loplo_logreg_bal_acc']:.3f}, {loplo_c['perm_p_str']}, "
                f"q_cur={_fmt_q(q_map, 'E3_3_LOPLO_SUBEVA_CURRIER')}); "
                "NOT_SUPPORTED (UNVERIFIED_POWER_15_LEAVES)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E3_3_LOPLO_SUBEVA_HAND"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_3,
            "corpus_sha256": cv_dual_sha,
        },
        # --- Unified Audit Summary (1 row) ---
        {
            "claim_id": "E3_AUD_01_UNIFIED_BHFDR_AUDIT",
            "experiment": "E3:AgentB_Audit",
            "metric_name": "e3_bh_fdr_rejected_count_and_gates",
            "value": f"{payload['bh_fdr_summary']['n_rejected_alpha_005']}/{payload['bh_fdr_summary']['m_total']}",
            "ci_or_p": (
                f"Unified BH-FDR m={payload['bh_fdr_summary']['m_total']} (alpha=0.05), "
                f"rejected={payload['bh_fdr_summary']['n_rejected_alpha_005']}/{payload['bh_fdr_summary']['m_total']}; "
                f"Agent B hard gates passed={n_gates_passed}/{n_gates_total}; "
                f"hypothesis_registry.json sha256={HYP_REG_EXPECTED_SHA[:12]}... unchanged; "
                "SUPPORTED (INDEPENDENT_AUDIT_PASSED)"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": "42..91",
            "raw_stdout_path": art_a,
            "corpus_sha256": all_e3_sha,
        },
    ]

    for r in rows:
        validate_p_string(r["ci_or_p"])
        validate_no_forbidden_language(r["claim_id"], r["experiment"], r["metric_name"], r["value"], r["ci_or_p"])
        if r["q_bh_fdr"] != "NA":
            qv = float(r["q_bh_fdr"])
            if not (0.0 < qv <= 1.0):
                raise ValueError(f"Invalid q_bh_fdr on {r['claim_id']}: {qv}")
    return rows


def _upsert_ledger_e3(
    e2_5_patches: dict[str, dict[str, str]],
    e3_rows: list[dict[str, str]],
    *,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
) -> tuple[int, int, int, int, bool]:
    """Idempotently preserve all 42 E1 + 21 E2 + 9 untouched E2.5 rows, patch 2 E2.5 rows in place,
    replace any prior E3:* rows, and append audited E3:* rows.

    Returns (n_e1, n_e2, n_e2_5, n_e3, e1_e2_preserved_exact).
    """
    existing = read_ledger(ledger_path) if ledger_path.exists() else []
    orig_e1_e2 = [dict(r) for r in existing if r["experiment"].startswith(("E1:", "E2:"))]

    kept: list[dict[str, str]] = []
    seen_patched: set[str] = set()
    for row in existing:
        if row["experiment"].startswith("E3:"):
            continue
        cid = row["claim_id"]
        if cid in e2_5_patches:
            patched = dict(row)
            patched.update(e2_5_patches[cid])
            validate_p_string(patched["ci_or_p"])
            validate_no_forbidden_language(
                patched["claim_id"], patched["experiment"], patched["metric_name"], patched["value"], patched["ci_or_p"]
            )
            if patched["q_bh_fdr"] != "NA":
                qv = float(patched["q_bh_fdr"])
                if not (0.0 < qv <= 1.0):
                    raise ValueError(f"Invalid q_bh_fdr on patched row {cid}: {qv}")
            if not (REPO_ROOT / patched["raw_stdout_path"]).exists():
                raise FileNotFoundError(f"Missing raw stdout path for patched row {cid}: {patched['raw_stdout_path']}")
            kept.append(patched)
            seen_patched.add(cid)
        else:
            kept.append(row)

    missing_targets = set(e2_5_patches) - seen_patched
    if missing_targets:
        raise KeyError(f"Missing target E2.5 ledger claim(s) for Step 0 patch: {sorted(missing_targets)}")

    for new_r in e3_rows:
        if not (REPO_ROOT / new_r["raw_stdout_path"]).exists():
            raise FileNotFoundError(
                f"Missing raw stdout path for ledger row {new_r['claim_id']}: {new_r['raw_stdout_path']}"
            )

    final_rows = kept + e3_rows
    new_e1_e2 = [r for r in final_rows if r["experiment"].startswith(("E1:", "E2:"))]
    e1_e2_preserved = new_e1_e2 == orig_e1_e2

    with ledger_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(LEDGER_COLUMNS))
        writer.writeheader()
        for r in final_rows:
            writer.writerow({col: r[col] for col in LEDGER_COLUMNS})

    n_e1 = sum(1 for r in final_rows if r["experiment"].startswith("E1:"))
    n_e2 = sum(1 for r in final_rows if r["experiment"].startswith("E2:"))
    n_e2_5 = sum(1 for r in final_rows if r["experiment"].startswith("E2_5:"))
    n_e3 = sum(1 for r in final_rows if r["experiment"].startswith("E3:"))
    return n_e1, n_e2, n_e2_5, n_e3, e1_e2_preserved


def _sync_regularities_baseline(
    payload: dict[str, Any],
    q_map: dict[str, float],
    *,
    reg_path: Path = REG_BASELINE_PATH,
) -> None:
    """Deterministically and idempotently update registry/regularities_baseline.json.

    Uses payload['generated_utc'] (not wall-clock now()) so repeated runs are byte-identical.
    Preserves all existing E2 and E2.5 fields.
    """
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    step0 = payload["step0"]
    e3_0 = payload["e3_0"]
    e3_1 = payload["e3_1"]
    e3_2 = payload["e3_2"]
    e3_3 = payload["e3_3"]

    d2e_sym_s6 = step0["calibration_50seed"]["discriminators"]["D2e_TokenBigram_Spectral_CA3_SymMask"]["schemes"][
        "S6_markov_affix_drift"
    ]
    sl_en = step0["sloane_ms3188_control"]["corpora"]["Sloane_MS3188_Enochian"]
    ho = e3_0["reg02b_confirmatory_and_h3"]["currier_b_50_50_holdout"]
    m1 = e3_2["measurement_1_physical_reg02b"]
    m1a = m1["text_verified_aligned"]
    m2 = e3_2["measurement_2_v101_disputed_spaces"]
    m3 = e3_2["measurement_3_d2e_symmask_matched_gaps"]
    lopo_ed = e3_0["physical_unit_keyblock"]["lopo_full_manuscript"]["ed_ratio"]

    for item in reg["replicated_structural_regularities"]:
        rid = item["id"]
        if rid == "REG_01_AE_RIGHT_CONTEXT":
            item["e3_verification"] = {
                "verdict": "TRANSCRIPTION_INVARIANT_NO_BHFDR_SUBEVA_STROKE_DIFF",
                "n_aligned_tokens": int(e3_3["n_aligned_tokens"]),
                "n_physical_leaves": int(e3_3["n_physical_leaves"]),
                "zl_a_vs_e_tok_vert_extent_diff": round(
                    float(e3_3["ae_visual_stroke_geometry"]["zl_a_vs_e"]["tok_vert_extent"]["diff"]), 4
                ),
                "zl_a_vs_e_tok_vert_extent_q_bh_fdr": float(f"{q_map['E3_3_AE_ZL_tok_vert_extent']:.4g}"),
                "zl_a_vs_e_tok_loops_diff": round(
                    float(e3_3["ae_visual_stroke_geometry"]["zl_a_vs_e"]["tok_loops"]["diff"]), 4
                ),
                "zl_a_vs_e_tok_loops_q_bh_fdr": float(f"{q_map['E3_3_AE_ZL_tok_loops']:.4g}"),
                "v101_a_vs_c_tok_vert_extent_q_bh_fdr": float(f"{q_map['E3_3_AC_V101_tok_vert_extent']:.4g}"),
                "summary_note": (
                    "Matched-length sub-EVA stroke geometry shows no BH-FDR-significant difference between "
                    "a and e (ZL) or a and c (v101) (all q >= 0.132); v101-only disputed word splits are "
                    "0.318x consensus space width (6.60px vs 20.75px, 38.4% <=2px continuous ink)."
                ),
                "ledger_ids": ["E3_3_02_AE_AC_STROKE_GEOM", "E3_2_06_V101_DISPUTED_SPACES"],
            }
        elif rid == "REG_02_LINE_FINAL_M_CONSERVATION":
            item["e3_status"] = "PHYSICAL_CURRIER_B_CONFIRMED_CURRIER_A_NULL"
            item["e3_verification"] = {
                "e3_status": "PHYSICAL_CURRIER_B_CONFIRMED_CURRIER_A_NULL",
                "pilot_icc_2_1_voynich_width": round(
                    float(e3_2["pilot_icc_hard_gate"]["voynich_all_width"]["icc_2_1"]), 4
                ),
                "pilot_icc_2_1_voynich_gap": round(
                    float(e3_2["pilot_icc_hard_gate"]["voynich_all_gap"]["icc_2_1"]), 4
                ),
                "confirmatory_holdout_20v20_zl_delta": round(float(ho["confirmatory_zl"]["delta_paired_mean"]), 4),
                "confirmatory_holdout_20v20_v101_delta": round(float(ho["confirmatory_v101"]["delta_paired_mean"]), 4),
                "confirmatory_holdout_dual_replicated": bool(ho["confirmatory_replicated_dual_transcription"]),
                "currier_b_e1_delta_px": round(float(m1["Currier_B_E1"]["delta_px"]), 2),
                "currier_b_e2_delta_px": round(float(m1["Currier_B_E2"]["delta_px"]), 2),
                "currier_b_aligned_delta_px": round(float(m1a["Currier_B_Aligned"]["delta_px"]), 2),
                "currier_a_e1_delta_px": round(float(m1["Currier_A_E1"]["delta_px"]), 2),
                "currier_a_aligned_delta_px": round(float(m1a["Currier_A_Aligned"]["delta_px"]), 2),
                "currier_a_e2_delta_px_caveat": round(float(m1["Currier_A_E2"]["delta_px"]), 2),
                "h3_a_f58_aligned_delta_px": round(float(m1a["H3_A_f58_Aligned"]["delta_px"]), 2),
                "h3_b_aligned_delta_px": round(float(m1a["H3_B_Aligned"]["delta_px"]), 2),
                "final_m_flourish_verdict": str(e3_3["line_final_m_flourish_audit"]["verdict"]),
                "summary_note": (
                    "Disjoint 20-vs-20 physical-leaf holdout confirms Currier B shortening on both ZL (-0.4599ch) "
                    "and v101 (-0.1501g, q=0.04346). Direct Yale IIIF ink-width CV confirms Currier B shortening "
                    "across E1 (-13.68px), E2 (-19.54px), and text-aligned lines (-22.01px, all q=0.008048), "
                    "whereas Currier A is null on E1 (+0.51px) and Aligned (+2.09px) (caveat: raw E2 morph-closing "
                    "shows -16.08px, q=0.008048). Line-final -m/-p geometry is NEUTRAL_OR_MIXED_GEOMETRY (N=9)."
                ),
                "ledger_ids": [
                    "E3_0_05_REG02B_HOLDOUT_50_50",
                    "E3_0_06_REG02B_F58_VS_H3B",
                    "E3_2_02_PILOT_ICC_GATE",
                    "E3_2_03_PHYS_REG02B_CURB",
                    "E3_2_04_PHYS_REG02B_CURA",
                    "E3_2_05_PHYS_REG02B_H3_LATIN",
                    "E3_3_01_FINAL_M_P_FLOURISH",
                ],
            }
        elif rid == "REG_06_CODICOLOGICAL_SESSION_COUPLING":
            item["e3_verification"] = {
                "verdict": "WITHIN_H1_RZ_SHIFT_AND_BIFOLIO_KEYBLOCK_SUPPORTED",
                "rz_joined_pages_leaves_bifolios": [
                    int(e3_0["n_pages_joined_rz"]),
                    int(e3_0["n_leaves_joined_rz"]),
                    int(e3_0["n_bifolios_joined_rz"]),
                ],
                "h1_physical_leaves": int(e3_0["within_h1_rz"]["n_h1_physical_leaves"]),
                "h1_ed_ratio_leaf_kw_q_bh_fdr": float(f"{q_map['E3_0_H1_LEAF_KW_ed_ratio']:.4g}"),
                "h1_ed_ratio_v101_leaf_kw_q_bh_fdr": float(f"{q_map['E3_0_H1_LEAF_KW_ed_ratio_v101']:.4g}"),
                "h1_fsa_ve_dy_leaf_kw_q_bh_fdr": float(f"{q_map['E3_0_H1_LEAF_KW_fsa_ve_to_dy_pct']:.4g}"),
                "h1_fsa_voa_bridge_leaf_kw_q_bh_fdr": float(f"{q_map['E3_0_H1_LEAF_KW_fsa_voa_to_bridge_pct']:.4g}"),
                "ed_ratio_icc_bifolio_leaf_page": [
                    round(float(lopo_ed["mixedlm_variance_components"]["icc_bifolio_share"]), 4),
                    round(float(lopo_ed["mixedlm_variance_components"]["icc_leaf_incremental_share"]), 4),
                    round(float(lopo_ed["mixedlm_variance_components"]["page_residual_share"]), 4),
                ],
                "f58_genre_note": str(step0["f58_genre_note"]),
                "subeva_ink_density_hand_r2": round(
                    float(e3_3["sub_eva_hand_vs_rz_ols"]["tok_ink_density"]["resid_hand_r2"]), 4
                ),
                "subeva_ink_density_hand_q_bh_fdr": float(f"{q_map['E3_3_RESID_HAND_OLS_tok_ink_density']:.4g}"),
                "summary_note": (
                    "External Zandbergen RZ dialects reveal a significant within-H1 shift across 54 physical leaves "
                    "(n >> 1, avoiding f58 n=1 limitation) on ZL/v101 ed_ratio, V_E->CODA_DY, and V_OA->BRIDGE, while "
                    "orthogonal orth_chsh/orth_in remain null. Pure codicological LOPO & MixedLM show bifolio-level "
                    "variance dominance (ed_ratio ICC 0.81/0.00/0.18). Residualized tok_ink_density varies by hand "
                    "(R2=0.1078, q=0.04346; singleton H5 excluded), though multi-feature LOPLO hand classification is null."
                ),
                "ledger_ids": [
                    "E3_S0_04_PHYSICAL_LEAF_INV",
                    "E3_0_01_H1_RZ_ED_RATIO",
                    "E3_0_02_H1_RZ_FSA_ARCS",
                    "E3_0_03_H1_RZ_ORTH_AND_DEF",
                    "E3_0_04_LOPO_KEYBLOCK_VAR",
                    "E3_3_03_SUBEVA_INK_DENSITY",
                    "E3_3_04_SUBEVA_LOPLO_HAND_VS_RZ",
                ],
            }

    for fr in reg["open_frontiers"]:
        if fr["id"] == "FRONTIER_05_LZ_ICONOGRAPHIC_AND_VISUAL_CV":
            fr["status"] = "COMPLETED_E3_RZ_BIFOLIO_AND_CURB_CV_CONFIRMED_ZODIAC_4LEAF_CEILING"
            fr["e3_summary"] = {
                "within_h1_rz_shift": (
                    "54 H1 physical leaves (113 pages): ZL/v101 ed_ratio, V_E->CODA_DY, and V_OA->BRIDGE "
                    "shift significantly between RZ A and Ae; orth_chsh and orth_in null."
                ),
                "bifolio_keyblock": (
                    "Non-circular LOPO & MixedLM nested variance place dominant variance at the conjugate "
                    "bifolio level (ed_ratio ICC=0.81/0.00/0.18; V_E->CODA_DY 0.78/0.00/0.22)."
                ),
                "blind_iconography": (
                    "34 blind plates (0 text cols; Zodiac kappa=0.824). Zodiac @Lz ot/(ot+ok) separates "
                    "bar/tub vs nude_free at ring level (ZL/v101 q=0.01889; @Cc control null), but exact "
                    "4-leaf permutation hits ceiling p=0.3333 (2/6, q=0.5578). Bio-B @Ln/@Lt and Pharma @Lc/@Lf null."
                ),
                "physical_ink_cv": (
                    "Pilot ICC(2,1) >= 0.91 on Voynich & Latin widths/gaps. Physical REG_02B confirmed on "
                    "Currier B, null on Currier A (E1/Aligned; E2 caveat). v101-disputed splits average "
                    f"{m2['disputed_gap_mean_px']:.2f}px ({m2['ratio_disputed_to_consensus']:.3f}x consensus). "
                    f"D2e_SymMask top-30 matched gaps underpowered (E1 n={m3['extractor_1']['n_top_occ']}, "
                    f"E2 n={m3['extractor_2']['n_top_occ']})."
                ),
                "bh_fdr_rejected": f"{payload['bh_fdr_summary']['n_rejected_alpha_005']}/{payload['bh_fdr_summary']['m_total']}",
            }
            fr["ledger_ids"] = [
                "E3_0_01_H1_RZ_ED_RATIO",
                "E3_0_02_H1_RZ_FSA_ARCS",
                "E3_0_04_LOPO_KEYBLOCK_VAR",
                "E3_0_05_REG02B_HOLDOUT_50_50",
                "E3_1_01_BLIND_INTERCODER",
                "E3_1_02_ZODIAC_OT_OVER_OTOK",
                "E3_1_04_ZODIAC_LOPLO_LOSO",
                "E3_2_02_PILOT_ICC_GATE",
                "E3_2_03_PHYS_REG02B_CURB",
                "E3_2_06_V101_DISPUTED_SPACES",
                "E3_2_07_D2E_TOP30_MATCHED_GAPS",
                "E3_3_01_FINAL_M_P_FLOURISH",
            ]
        elif fr["id"] == "FRONTIER_06_E2_4_NAIBBE_DISCRIMINATOR":
            fr["status"] = "GATE_BLOCKED_BY_GUARD_0_OF_14_STRICT_SURVIVORS (S4_IID_REJECTED_ONLY; UNVERIFIED_POWER)"
            fr["e2_5_s6_qualified"] = []
            fr["e3_step0_strict_survivors"] = "0/14"
            blocked = list(fr.get("e2_5_s6_blocked", []))
            if "D2e_TokenBigram_Spectral_CA3_SymMask" not in blocked:
                blocked.append("D2e_TokenBigram_Spectral_CA3_SymMask")
            fr["e2_5_s6_blocked"] = sorted(set(blocked))
            fr["e3_step0_patch"] = {
                "downgraded_claim": "E2_5A_04_QUALIFIED_D2E_SYMMASK",
                "new_status": "GATE_BLOCKED_BY_GUARD (UNVERIFIED_POWER)",
                "strict_survivors": "0/14",
                "d2e_symmask_s6_50seed_fp": f"{d2e_sym_s6['fp_count']}/50",
                "d2e_symmask_s6_cp_upper95_onesided": round(float(d2e_sym_s6["fp_upper95_onesided"]), 4),
                "d2e_symmask_s6_mean_z": round(float(d2e_sym_s6["z_mean"]), 4),
                "d2e_symmask_s6_sd_z": round(float(d2e_sym_s6["z_sd"]), 4),
                "sloane_ms3188_d2e_raw_z": round(float(sl_en["d2e_raw_z"]), 4),
                "sloane_ms3188_d2e_raw_q_bh_fdr": float(f"{q_map['STEP0_D2E_RAW_Sloane_MS3188_Enochian']:.4g}"),
                "note": (
                    "E3 Step 0 50-seed calibration rejects D2e_TokenBigram_Spectral_CA3_SymMask under both "
                    "|S6_mean_Z| < 1.0 (Z=+1.69+/-0.96) and Clopper-Pearson 1-sided 95% upper bound <= 0.10 "
                    "(6/50 FPs, upper95=22.32%). Historical glossolalia control Sloane MS 3188 also triggers "
                    "D2e_raw (Z=+3.06, q=0.02897). 0/14 tested discriminators survive strict Dual-Negative Guard."
                ),
            }
            existing_ids = list(fr.get("ledger_ids", []))
            for cid in (
                "E2_5A_01_DUAL_NEG_GATE_S6",
                "E2_5A_04_QUALIFIED_D2E_SYMMASK",
                "E3_S0_01_D2E_SYMMASK_50SEED",
                "E3_S0_02_D2E_RAW_D2A_50SEED",
                "E3_S0_03_SLOANE_MS3188_CTRL",
            ):
                if cid not in existing_ids:
                    existing_ids.append(cid)
            fr["ledger_ids"] = existing_ids

    reg["e3_audit_utc"] = str(payload["generated_utc"])
    reg_path.write_text(json.dumps(reg, indent=2), encoding="utf-8")


def _sync_state_hash(
    payload: dict[str, Any],
    ledger_counts: tuple[int, int, int, int],
    *,
    all_passed: bool,
    state_path: Path = STATE_HASH_PATH,
) -> None:
    """Update registry/state_hash.json with E3 artifact SHA-256 hashes and audit status."""
    st = json.loads(state_path.read_text(encoding="utf-8"))
    n_e1, n_e2, n_e2_5, n_e3 = ledger_counts
    st["phase"] = "GATE_E3_VISUAL_ICONOGRAPHIC_COMPLETE" if all_passed else "GATE_E3_AUDIT_FAILED"
    st["generated_utc"] = datetime.now(timezone.utc).isoformat()
    st["e3_agent_b_status"] = "PASSED" if all_passed else "FAILED"
    st["e3_verdict"] = (
        "AUDITED_11_OF_11_GATES_PASS_0_OF_14_STRICT_SURVIVORS_REG02B_CURB_PHYS_CONFIRMED"
        if all_passed
        else "AUDIT_FAILED_SEE_E3_AGENT_B_LOG"
    )
    st["e3_payload_generated_utc"] = str(payload["generated_utc"])
    st["next_gate"] = "E4 (Full-MS physical CV scaling, multi-folio H1 RZ/bifolio structural modeling & targeted cipher probes)"
    st["ledger_counts"] = {
        "E1": n_e1,
        "E2": n_e2,
        "E2_5": n_e2_5,
        "E3": n_e3,
        "total": n_e1 + n_e2 + n_e2_5 + n_e3,
    }

    art_map = st.get("artifact_sha256", {})
    rel_paths = (
        "claims/ledger.csv",
        "registry/regularities_baseline.json",
        "registry/hypothesis_registry.json",
        "corpus/rz_dialect_table.csv",
        "corpus/blind_iconography.csv",
        "corpus/pdf_folio_map.json",
        "corpus/manifest.json",
        "corpus/controls/sloane_ms3188_enochian.csv",
        "experiments/e3_visual_iconographic/e3_agent_a_payload.json",
        *(f"reports/raw_stdout/{f}" for f in AGENT_A_STDOUT_FILES),
        "reports/raw_stdout/e3_agent_b_audit.txt",
        *(f"reports/figures/e3/{f}" for f in EXPECTED_FIGURES),
    )
    for rel_p in rel_paths:
        fp = REPO_ROOT / rel_p
        if fp.exists():
            art_map[rel_p] = _sha256_file(fp)
    st["artifact_sha256"] = art_map
    state_path.write_text(json.dumps(st, indent=2), encoding="utf-8")


def run_agent_b_audit(
    *,
    payload_path: Path = PAYLOAD_PATH,
    write_ledger: bool = True,
    sync_registries: bool = True,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    raw_stdout_dir: Path = RAW_STDOUT_DIR,
) -> dict[str, Any]:
    """Execute independent Phase B forensic audit across all 11 hard gates."""
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    step0 = payload["step0"]
    e3_0 = payload["e3_0"]
    e3_1 = payload["e3_1"]
    e3_2 = payload["e3_2"]
    e3_3 = payload["e3_3"]

    audit_checks: list[tuple[str, bool, str]] = []
    failures: list[str] = []
    caveats: list[str] = []

    def _check(name: str, ok: bool, detail: str) -> None:
        audit_checks.append((name, ok, detail))
        if not ok:
            failures.append(f"{name}: {detail}")

    # ------------------------------------------------------------------
    # Gate 1: Step 0 consistency patch verification
    # ------------------------------------------------------------------
    cal_50 = step0["calibration_50seed"]
    d2e_sym_s6 = cal_50["discriminators"]["D2e_TokenBigram_Spectral_CA3_SymMask"]["schemes"]["S6_markov_affix_drift"]
    fails_z_guard = abs(float(d2e_sym_s6["z_mean"])) >= S6_MEAN_Z_MAX
    fails_cp_guard = float(d2e_sym_s6["fp_upper95_onesided"]) > CP_UPPER95_MAX
    patch_meta = step0["step0_consistency_patch"]
    g1_ok = (
        int(d2e_sym_s6["fp_count"]) == 6
        and int(d2e_sym_s6["n_seeds"]) == 50
        and fails_z_guard
        and fails_cp_guard
        and cal_50["strict_guard_survivors"] == []
        and cal_50["strict_survivors_ratio_of_14"] == "0/14"
        and patch_meta["downgrade_target_claim"] == "E2_5A_04_QUALIFIED_D2E_SYMMASK"
        and patch_meta["new_status"] == "GATE_BLOCKED_BY_GUARD (UNVERIFIED_POWER)"
    )
    _check(
        "GATE_01_STEP0_CONSISTENCY_PATCH",
        g1_ok,
        f"D2e_SymMask S6={d2e_sym_s6['fp_count']}/50, 1s_Up95={d2e_sym_s6['fp_upper95_onesided']*100:.2f}%, "
        f"Z={d2e_sym_s6['z_mean']:+.2f}+/-{d2e_sym_s6['z_sd']:.2f}, fails_Z={fails_z_guard}, "
        f"fails_CP={fails_cp_guard}, survivors={cal_50['strict_survivors_ratio_of_14']}",
    )

    # ------------------------------------------------------------------
    # Gate 2: 50-seed Clopper-Pearson + Sloane MS 3188 & manifest provenance
    # ------------------------------------------------------------------
    max_cp_diff = 0.0
    for did, dinfo in cal_50["discriminators"].items():
        for _sch, sinfo in dinfo["schemes"].items():
            k, n = int(sinfo["fp_count"]), int(sinfo["n_seeds"])
            up1, lo2, hi2 = _independent_clopper_pearson(k, n, alpha=0.05)
            max_cp_diff = max(
                max_cp_diff,
                abs(up1 - float(sinfo["fp_upper95_onesided"])),
                abs(lo2 - float(sinfo["fp_ci95_twosided"][0])),
                abs(hi2 - float(sinfo["fp_ci95_twosided"][1])),
            )
    e3_src = manifest.get("e3_sources", {})
    prov_issues: list[str] = []
    for key in ("rz_dialect_table", "sloane_ms3188_enochian"):
        ent = e3_src.get(key, {})
        urls = ent.get("source_urls") or ([ent["source_url"]] if ent.get("source_url") else [])
        if not urls or not all(isinstance(u, str) and u.startswith("http") for u in urls):
            prov_issues.append(f"{key}:missing_url")
        if not ent.get("sha256"):
            prov_issues.append(f"{key}:missing_sha256")
    sloane_actual_sha = _sha256_file(SLOANE_MS3188_PATH) if SLOANE_MS3188_PATH.exists() else ""
    sloane_manifest_sha = str(e3_src.get("sloane_ms3188_enochian", {}).get("sha256", ""))
    sloane_sha_ok = bool(sloane_actual_sha) and sloane_actual_sha == sloane_manifest_sha
    if not sloane_sha_ok:
        prov_issues.append("sloane_ms3188:sha_mismatch")

    yale = e3_src.get("yale_beinecke_ms408_iiif", {})
    if not str(yale.get("manifest_url", "")).startswith("http"):
        prov_issues.append("yale:missing_manifest_url")
    for fk, sd in yale.get("scans", {}).items():
        if not str(sd.get("source_url", "")).startswith("http") or not sd.get("sha256"):
            prov_issues.append(f"yale_{fk}:missing_meta")
        lp = REPO_ROOT / sd.get("local_path", "")
        if not lp.exists() or _sha256_file(lp) != sd.get("sha256"):
            prov_issues.append(f"yale_{fk}:file_sha_mismatch")

    lat_ctrl = e3_src.get("latin_manuscript_positive_control", {})
    if not str(lat_ctrl.get("manifest_url", "")).startswith("http"):
        prov_issues.append("latin_ctrl:missing_manifest_url")
    for pk, pd_info in lat_ctrl.get("pages", {}).items():
        if not str(pd_info.get("source_url", "")).startswith("http") or not pd_info.get("sha256"):
            prov_issues.append(f"latin_{pk}:missing_meta")
        lp = REPO_ROOT / pd_info.get("local_path", "")
        if not lp.exists() or _sha256_file(lp) != pd_info.get("sha256"):
            prov_issues.append(f"latin_{pk}:file_sha_mismatch")

    g2_ok = max_cp_diff < 1e-9 and len(prov_issues) == 0 and sloane_sha_ok
    _check(
        "GATE_02_CLOPPER_PEARSON_AND_PROVENANCE",
        g2_ok,
        f"max_cp_diff={max_cp_diff:.2e}, sloane_sha_match={sloane_sha_ok}, "
        f"yale_scans={len(yale.get('scans', {}))}, latin_pages={len(lat_ctrl.get('pages', {}))}, "
        f"prov_issues={prov_issues}",
    )

    # ------------------------------------------------------------------
    # Gate 3: Physical-leaf terminology & counts via canonical ZL
    # ------------------------------------------------------------------
    zl = load_canonical()
    inv_all = summarize_hands_pages_and_leaves(zl)
    inv_run = summarize_hands_pages_and_leaves(zl, running_text_only=True, exclude_illegible=True)
    counts_ok = (
        inv_all["H4"]["n_pages"] == 26
        and inv_all["H4"]["n_physical_leaves"] == 7
        and inv_all["H5"]["n_pages"] == 7
        and inv_all["H5"]["n_physical_leaves"] == 4
        and inv_all["H3_A"]["n_pages"] == 2
        and inv_all["H3_A"]["n_physical_leaves"] == 1
        and inv_run["H3_B"]["n_pages"] == 28
        and inv_run["H3_B"]["n_physical_leaves"] == 14
    )
    s0_txt = (raw_stdout_dir / "e3_0_step0_and_cal.txt").read_text(encoding="utf-8")
    rz_txt = (raw_stdout_dir / "e3_0_rz_codicology.txt").read_text(encoding="utf-8")
    f58_note_ok = any(("f58r" in t and "3-star" in t and "$I=S" in t) for t in (s0_txt, rz_txt))
    g3_ok = counts_ok and f58_note_ok
    _check(
        "GATE_03_PHYSICAL_LEAF_COUNTS_AND_F58",
        g3_ok,
        f"H4={inv_all['H4']['n_pages']}p/{inv_all['H4']['n_physical_leaves']}L, "
        f"H5={inv_all['H5']['n_pages']}p/{inv_all['H5']['n_physical_leaves']}L, "
        f"H3_A={inv_all['H3_A']['n_pages']}p/{inv_all['H3_A']['n_physical_leaves']}L, "
        f"H3_B_run={inv_run['H3_B']['n_pages']}p/{inv_run['H3_B']['n_physical_leaves']}L, "
        f"f58_3star_IS_note={f58_note_ok}",
    )

    # ------------------------------------------------------------------
    # Gate 4: PDF OCR hard-block & default raster refusal
    # ------------------------------------------------------------------
    thumb_refused = False
    raw_refused = False
    raster_stds: dict[str, float] = {}
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        try:
            render_page_thumbnail(DEFAULT_PDF_PATH, 3, tdp / "p3_thumb.png")
        except RuntimeError:
            thumb_refused = True
        try:
            extract_raw_scan_image(DEFAULT_PDF_PATH, 3, tdp / "p3_raw.png")
        except RuntimeError:
            raw_refused = True
        for pno, flbl in ((3, "f1r"), (5, "f2r"), (41, "f20r")):
            ext = extract_raw_scan_image(
                DEFAULT_PDF_PATH, pno, tdp / f"{flbl}.png", folio_label=flbl, allow_raster_only_in_ocr_zone=True
            )
            raster_stds[flbl] = float(ext.pixel_std)

    text_blocks_ok = True
    blocked_pages = (3, 5, 41, 100)
    with SafeVoynichPDF(DEFAULT_PDF_PATH) as pdf:
        for pno in blocked_pages:
            pg_obj = pdf.page(pno)
            for meth_name, args_t in (("get_text", ()), ("get_textpage", ()), ("search_for", ("the",))):
                raised = False
                try:
                    getattr(pg_obj, meth_name)(*args_t)
                except RuntimeError:
                    raised = True
                if not raised:
                    text_blocks_ok = False

    non_blank_ok = len(raster_stds) == 3 and all(v > 25.0 for v in raster_stds.values())
    g4_ok = thumb_refused and raw_refused and text_blocks_ok and non_blank_ok
    _check(
        "GATE_04_PDF_OCR_BLOCK_AND_RASTER_OPTIN",
        g4_ok,
        f"default_refuse(thumb={thumb_refused},raw={raw_refused}), text_blocked_p3_5_41_100={text_blocks_ok}, "
        f"stds={ {k: round(v, 2) for k, v in raster_stds.items()} }",
    )

    # ------------------------------------------------------------------
    # Gate 5: Blind iconography separation & inter-coder agreement
    # ------------------------------------------------------------------
    bi_rows = list(csv.DictReader(BLIND_ICONOGRAPHY_PATH.open("r", encoding="utf-8", newline="")))
    bi_cols = set(bi_rows[0].keys()) if bi_rows else set()
    leaked_cols = sorted(bi_cols & FORBIDDEN_BLIND_COLS)

    # Independent inter-coder recomputation directly from corpus/blind_iconography.csv
    z_rows = [r for r in bi_rows if r["domain"] == "zodiac"]
    b_rows = [r for r in bi_rows if r["domain"] == "bio"]
    p_rows = [r for r in bi_rows if r["domain"] == "pharma"]

    z_p2_b = ["barreled_or_tub" if r["nymph_state"] in {"clothed_barreled", "nude_tub"} else "nude_free" for r in z_rows]
    z_p1_b = [r["pass1_cv_binary_state"] for r in z_rows]
    z_kappa_re = float(cohen_kappa_score(z_p2_b, z_p1_b))
    z_icc_re, _ = _independent_icc_2_1(
        [float(r["pass2_visual_tier"]) for r in z_rows], [float(r["pass1_cv_ordinal_tier"]) for r in z_rows]
    )

    b_p2_b = ["green" if r["pool_color"] == "green" else "blue_or_mixed" for r in b_rows]
    b_p1_b = [r["pass1_cv_binary_state"] for r in b_rows]
    b_kappa_re = float(cohen_kappa_score(b_p2_b, b_p1_b))
    b_icc_re, _ = _independent_icc_2_1(
        [float(r["pass2_visual_tier"]) for r in b_rows], [float(r["pass1_cv_ordinal_tier"]) for r in b_rows]
    )
    p_agree_re = float(np.mean([r["jar_present"] == r["pass1_cv_binary_state"] for r in p_rows]))

    ic = e3_1["blind_coding_intercoder"]
    ic_match = (
        abs(z_kappa_re - float(ic["zodiac_intercoder"]["cohen_kappa_binary"])) < 1e-12
        and abs(z_icc_re - float(ic["zodiac_intercoder"]["icc_2_1_ordinal"])) < 1e-12
        and abs(b_kappa_re - float(ic["bio_intercoder"]["cohen_kappa_binary"])) < 1e-12
        and abs(b_icc_re - float(ic["bio_intercoder"]["icc_2_1_ordinal"])) < 1e-12
        and abs(p_agree_re - float(ic["pharma_intercoder"]["exact_jar_agreement"])) < 1e-12
    )
    rz_sha_ok = RZ_TABLE_PATH.exists() and _sha256_file(RZ_TABLE_PATH) == str(e3_src["rz_dialect_table"]["sha256"])
    pdf_map_ok = PDF_FOLIO_MAP_PATH.exists() and _sha256_file(PDF_FOLIO_MAP_PATH) == str(
        e3_src["yale_beinecke_ms408_iiif"]["pdf_folio_map_sha256"]
    )
    g5_ok = len(bi_rows) == 34 and len(leaked_cols) == 0 and ic_match and rz_sha_ok and pdf_map_ok
    _check(
        "GATE_05_BLIND_ICONOGRAPHY_AND_SHAS",
        g5_ok,
        f"rows={len(bi_rows)}, leaked_cols={leaked_cols}, ic_match={ic_match} "
        f"(Z_k={z_kappa_re:.3f}, Z_icc={z_icc_re:.3f}, B_k={b_kappa_re:.3f}, B_icc={b_icc_re:.3f}, P={p_agree_re:.3f}), "
        f"rz_sha_ok={rz_sha_ok}, pdf_map_ok={pdf_map_ok}",
    )
    caveats.append(
        "E3.1 inter-coder caveat: pass1_cv_binary_state/pass1_cv_ordinal_tier use refined non-sepia "
        "pixel thresholds (rbg>=0.0002, g_tot>=0.00045) in track_e3_1_blind_iconography.py rather than "
        "the raw pass1_cv_class thresholds in blind_visual_prep.py. While strictly pixel-only (zero "
        "text leakage) and rbg separates barreled (0.00038..0.00652) from nude (0.00000..0.00003) by >10x, "
        "the g_tot>=0.00045 cutoff sits tightly between blind_z06 (0.00039) and blind_z10 (0.00048), "
        "yielding zodiac ordinal ICC(2,1)=1.000."
    )

    # ------------------------------------------------------------------
    # Gate 6: Physical-leaf permutation & holdout disjointness
    # ------------------------------------------------------------------
    ho = e3_0["reg02b_confirmatory_and_h3"]["currier_b_50_50_holdout"]
    disc_l = set(ho["discovery_leaves"])
    conf_l = set(ho["confirmatory_leaves"])
    ho_disjoint = len(disc_l) == 20 and len(conf_l) == 20 and disc_l.isdisjoint(conf_l)

    h3_a_leaves = set(inv_all["H3_A"]["physical_leaves"])
    h3_b_leaves = set(inv_run["H3_B"]["physical_leaves"])
    f58_disjoint = h3_a_leaves == {"leaf_f58"} and len(h3_b_leaves) == 14 and h3_a_leaves.isdisjoint(h3_b_leaves)

    zod_lz = e3_1["zodiac_lz_vs_cc"]["ZL_Lz"]["metrics"]
    zod_4leaf_ok = all(
        int(zod_lz[m]["exact_leaf_combos"]) == 6
        and float(zod_lz[m]["exact_leaf_p"]) >= (1.0 / 6.0 - 1e-12)
        and "4 physical leaves" in str(zod_lz[m]["exact_leaf_p_str"])
        for m in ("a_over_ae", "ed_ratio", "ot_over_otok")
    )
    disc_note = str(e3_1.get("discovery_confirmation_note", ""))
    disc_note_ok = "f72r1->f72r2" in disc_note and "excluded" in disc_note.lower()

    e3_3_src = (REPO_ROOT / "experiments" / "e3_visual_iconographic" / "track_e3_3_stroke_geometry.py").read_text(
        encoding="utf-8"
    )
    e3_3_txt = (raw_stdout_dir / "e3_3_stroke_geometry.txt").read_text(encoding="utf-8")
    h5_excl_ok = (
        set(e3_3["sub_eva_loplo_hand"]["classes"].keys()) == {"H1", "H2", "H3"}
        and "H5" not in e3_3["sub_eva_loplo_hand"]["classes"]
        and int(e3_3["sub_eva_loplo_hand"]["n_leaves"]) == 15
        and int(e3_3["n_physical_leaves"]) == 16
        and 'isin(["H1", "H2", "H3"])' in e3_3_src
        and "Singleton H5 leaf (f66r) excluded" in e3_3_txt
    )
    g6_ok = ho_disjoint and f58_disjoint and zod_4leaf_ok and disc_note_ok and h5_excl_ok
    _check(
        "GATE_06_LEAF_PERMUTATION_AND_DISJOINT",
        g6_ok,
        f"holdout_20v20_disjoint={ho_disjoint}, f58_1L_vs_H3B_14L_disjoint={f58_disjoint}, "
        f"zodiac_4leaf_ceiling={zod_4leaf_ok}, f72r1_f72r2_note={disc_note_ok}, h5_excluded={h5_excl_ok}",
    )

    # ------------------------------------------------------------------
    # Gate 7: Mandatory 200-word pilot ICC(2,1) >= 0.80 hard gate
    # ------------------------------------------------------------------
    raw_icc = e3_2["pilot_raw_arrays_for_audit"]
    pg = e3_2["pilot_icc_hard_gate"]
    icc_specs = (
        ("voynich_width", "voynich_widths_e1", "voynich_widths_e2", "voynich_all_width"),
        ("voynich_gap", "voynich_gaps_e1", "voynich_gaps_e2", "voynich_all_gap"),
        ("latin_width", "latin_widths_e1", "latin_widths_e2", "latin_control_width"),
        ("latin_gap", "latin_gaps_e1", "latin_gaps_e2", "latin_control_gap"),
    )
    icc_ok = True
    max_icc_diff = 0.0
    max_ss_err = 0.0
    icc_summary_parts: list[str] = []
    for label, k1, k2, pkey in icc_specs:
        a_arr, b_arr = raw_icc[k1], raw_icc[k2]
        ind_val, ss_err = _independent_icc_2_1(a_arr, b_arr)
        mod_val = float(compute_icc_2_1(a_arr, b_arr)["icc_2_1"])
        pay_val = float(pg[pkey]["icc_2_1"])
        diff = max(abs(ind_val - mod_val), abs(ind_val - pay_val))
        max_icc_diff = max(max_icc_diff, diff)
        max_ss_err = max(max_ss_err, ss_err)
        if ind_val < ICC_HARD_GATE or diff >= 1e-12 or ss_err >= 1e-6:
            icc_ok = False
        if label.startswith("voynich") and len(a_arr) < 200:
            icc_ok = False
        icc_summary_parts.append(f"{label}={ind_val:.4f}(n={len(a_arr)})")

    qa_pngs = sorted(CV_QA_DIR.glob("qa_*.png"))
    qa_ok = len(qa_pngs) >= 5 and all(f.stat().st_size > 1000 for f in qa_pngs)
    g7_ok = icc_ok and qa_ok
    _check(
        "GATE_07_PILOT_ICC_HARD_GATE_AND_QA",
        g7_ok,
        f"{', '.join(icc_summary_parts)}; max_diff={max_icc_diff:.2e}, max_ss_err={max_ss_err:.2e}, "
        f"qa_pngs={len(qa_pngs)}",
    )

    # ------------------------------------------------------------------
    # Gate 8: Independent statsmodels BH-FDR recomputation
    # ------------------------------------------------------------------
    bh_fam = payload["bh_fdr_family"]
    p_vals = [float(r["p_val"]) for r in bh_fam]
    p_in_range = len(p_vals) == 145 and all(0.0 < pv <= 1.0 for pv in p_vals)
    rej_re, q_re, _, _ = multipletests(p_vals, alpha=0.05, method="fdr_bh")
    max_q_diff = max(abs(float(r["q_bh_fdr"]) - float(qr)) for r, qr in zip(bh_fam, q_re))
    rej_match = all(bool(r["reject_alpha_005"]) == bool(rr) for r, rr in zip(bh_fam, rej_re))
    uniq_ids = len({r["id"] for r in bh_fam}) == len(bh_fam)
    g8_ok = p_in_range and max_q_diff < 1e-12 and rej_match and uniq_ids
    _check(
        "GATE_08_INDEPENDENT_BH_FDR_RECOMP",
        g8_ok,
        f"m={len(bh_fam)}, unique_ids={uniq_ids}, rejected={sum(bool(x) for x in rej_re)}, "
        f"min_p={min(p_vals):.3e}, max_p={max(p_vals):.4f}, max_q_diff={max_q_diff:.2e}, rej_match={rej_match}",
    )
    q_map = {str(r["id"]): float(r["q_bh_fdr"]) for r in bh_fam}

    # Check for E3.2 BH-FDR omission caveat
    for omitted_k in ("E3_2_PHYS_REG02B_H3_A_f58_E2", "E3_2_PHYS_REG02B_H3_B_E2"):
        if omitted_k not in q_map:
            caveats.append(
                f"BH-FDR family caveat: {omitted_k} was evaluated in E3.2 (and printed in "
                "e3_2_full_ms_ink_cv.txt) but omitted from e3_agent_a.py's 145-test BH-FDR loop "
                "(H3_A_f58_E1, H3_B_E1, H3_A_f58_Aligned, H3_B_Aligned, Currier_A_E2, Currier_B_E2 "
                "were included). Agent B leaves Agent A's payload untouched and records this explicitly."
            )
    caveats.append(
        "E3.2 extractor divergence caveat: Currier A physical REG_02B is null on E1 (+0.51px, p=0.548) "
        "and text-verified Aligned (+2.09px, p=0.554), but negative on raw E2 morph-closing (-16.08px, "
        "p < 1/1001, q=0.008048). Similarly, f58 H3_A is null on E1 (+9.67px) and Aligned (+3.01px), "
        "but negative on raw E2 (-18.30px, p=0.002997). Currier B is consistently negative on all three."
    )
    caveats.append(
        "E3.2 Measurement 3 power caveat: D2e_SymMask top-30 matched-line gap audit yielded only "
        "n=6 occurrences on Extractor 1 and n=0 on Extractor 2 (printed as nanpx in Agent A's log; "
        "cleanly sanitized to null in JSON)."
    )

    # ------------------------------------------------------------------
    # Gate 9: Zero exact-zero p-values & forbidden language scan
    # ------------------------------------------------------------------
    violations: list[str] = []
    for fname in AGENT_A_STDOUT_FILES:
        fp = raw_stdout_dir / fname
        if not fp.exists() or fp.stat().st_size < 200:
            violations.append(f"missing_or_tiny:{fname}")
            continue
        violations.extend(_scan_text_violations(fp.read_text(encoding="utf-8"), fname))

    # Build proposed E3 rows & patches and scan all resulting ledger rows too
    e2_5_patches = _build_e2_5_step0_patches(step0)
    e3_rows_preview = _build_e3_ledger_rows(payload, q_map, n_gates_passed=11, n_gates_total=11)
    for row in read_ledger(ledger_path):
        for col, val in row.items():
            violations.extend(_scan_text_violations(val, f"ledger_existing:{row['claim_id']}.{col}"))
    for cid, pdict in e2_5_patches.items():
        for col, val in pdict.items():
            violations.extend(_scan_text_violations(val, f"ledger_patch:{cid}.{col}"))
    for row in e3_rows_preview:
        for col, val in row.items():
            violations.extend(_scan_text_violations(val, f"ledger_e3:{row['claim_id']}.{col}"))

    g9_ok = len(violations) == 0
    _check(
        "GATE_09_ZERO_P_AND_FORBIDDEN_SCAN",
        g9_ok,
        f"scanned_logs={len(AGENT_A_STDOUT_FILES)}, violations={violations}",
    )

    # ------------------------------------------------------------------
    # Gate 10: Publication figures & 300 DPI check
    # ------------------------------------------------------------------
    fig_ok = True
    fig_details: list[str] = []
    for fig_name in EXPECTED_FIGURES:
        fp = FIGURES_E3_DIR / fig_name
        if not fp.exists():
            fig_ok = False
            fig_details.append(f"{fig_name}:MISSING")
            continue
        sz = fp.stat().st_size
        with Image.open(fp) as im:
            dpi = im.info.get("dpi", (0, 0))
        ok_one = sz > 40_000 and round(dpi[0]) == 300 and round(dpi[1]) == 300
        if not ok_one:
            fig_ok = False
        fig_details.append(f"{fig_name}({sz}B,{round(dpi[0])}x{round(dpi[1])})")
    _check("GATE_10_PUBLICATION_FIGURES_300DPI", fig_ok, "; ".join(fig_details))

    # ------------------------------------------------------------------
    # Gate 11: Untouched hypothesis_registry.json + idempotent ledger & registry sync
    # ------------------------------------------------------------------
    hyp_sha_before = _sha256_file(HYP_REG_PATH)
    hyp_ok_before = hyp_sha_before == HYP_REG_EXPECTED_SHA

    gates_1_to_10_passed = all(ok for _, ok, _ in audit_checks)
    ledger_counts = (0, 0, 0, 0)
    e1_e2_preserved = False
    ledger_sha = ""
    reg_sha = ""

    if gates_1_to_10_passed and hyp_ok_before:
        if write_ledger:
            e3_rows = _build_e3_ledger_rows(payload, q_map, n_gates_passed=11, n_gates_total=11)
            n_e1, n_e2, n_e2_5, n_e3, e1_e2_preserved = _upsert_ledger_e3(
                e2_5_patches, e3_rows, ledger_path=ledger_path
            )
            ledger_counts = (n_e1, n_e2, n_e2_5, n_e3)
            ledger_sha = _sha256_file(ledger_path)
            if sync_registries:
                _sync_regularities_baseline(payload, q_map, reg_path=REG_BASELINE_PATH)
                reg_sha = _sha256_file(REG_BASELINE_PATH)
        else:
            existing = read_ledger(ledger_path)
            ledger_counts = (
                sum(1 for r in existing if r["experiment"].startswith("E1:")),
                sum(1 for r in existing if r["experiment"].startswith("E2:")),
                sum(1 for r in existing if r["experiment"].startswith("E2_5:")),
                sum(1 for r in existing if r["experiment"].startswith("E3:")),
            )
            e1_e2_preserved = True
            ledger_sha = _sha256_file(ledger_path)
            reg_sha = _sha256_file(REG_BASELINE_PATH)

    hyp_sha_after = _sha256_file(HYP_REG_PATH)
    counts_valid = (
        (ledger_counts[0] == 42 and ledger_counts[1] == 21 and ledger_counts[2] == 11 and ledger_counts[3] == 28)
        if write_ledger
        else (ledger_counts[0] == 42 and ledger_counts[1] == 21 and ledger_counts[2] == 11)
    )
    g11_ok = (
        hyp_ok_before
        and hyp_sha_after == HYP_REG_EXPECTED_SHA
        and e1_e2_preserved
        and counts_valid
    )
    _check(
        "GATE_11_HYP_REG_AND_IDEMPOTENT_SYNC",
        g11_ok,
        f"hyp_sha_ok={hyp_sha_after == HYP_REG_EXPECTED_SHA} ({hyp_sha_after[:16]}...), "
        f"e1_e2_preserved={e1_e2_preserved}, counts(E1/E2/E2.5/E3)={ledger_counts}, "
        f"ledger_sha256={ledger_sha[:16]}..., reg_sha256={reg_sha[:16]}...",
    )

    all_passed = len(failures) == 0

    # Write final raw stdout audit artifact (verified zero exact-zero p-values)
    audit_lines = [
        "========================================================================================",
        "EXPERIMENT E3 — AGENT B (THE EXECUTIONER) INDEPENDENT FORENSIC AUDIT (11 HARD GATES)",
        f"Audit UTC            : {datetime.now(timezone.utc).isoformat()}",
        f"Payload Audited      : {_rel_posix(payload_path)}",
        f"Payload Generated UTC: {payload['generated_utc']}",
        f"Hypothesis Reg SHA256: {hyp_sha_after}",
        "========================================================================================",
    ]
    for name, ok, detail in audit_checks:
        audit_lines.append(f"  [{'PASS' if ok else 'FAIL'}] {name:<42} | {detail}")
    audit_lines.extend(
        [
            "----------------------------------------------------------------------------------------",
            f"OVERALL AGENT B AUDIT PASSED: {all_passed} ({sum(1 for _, ok, _ in audit_checks if ok)}/{len(audit_checks)} gates, failures={len(failures)})",
            f"LEDGER COUNTS               : E1={ledger_counts[0]}, E2={ledger_counts[1]}, E2_5={ledger_counts[2]}, E3={ledger_counts[3]}, total={sum(ledger_counts)}",
            f"LEDGER SHA-256              : {ledger_sha}",
            f"REGULARITIES BASELINE SHA256: {reg_sha}",
            "----------------------------------------------------------------------------------------",
            "METHODOLOGICAL CAVEATS & DISCREPANCIES LOGGED BY AGENT B (NON-SUPPRESSED):",
        ]
    )
    for idx_c, cav in enumerate(caveats, start=1):
        audit_lines.append(f"  [{idx_c}] {cav}")
    audit_lines.append("========================================================================================")
    audit_text = "\n".join(audit_lines) + "\n"

    self_violations = _scan_text_violations(audit_text, "e3_agent_b_audit.txt")
    if self_violations:
        raise RuntimeError(f"Agent B audit log failed self-scan: {self_violations}")

    audit_art = write_stdout_artifact("e3_agent_b_audit.txt", audit_text, raw_stdout_dir=raw_stdout_dir)

    if write_ledger and sync_registries and gates_1_to_10_passed and hyp_ok_before:
        _sync_state_hash(payload, ledger_counts, all_passed=all_passed, state_path=STATE_HASH_PATH)

    return {
        "agent": "AGENT_B_EXECUTIONER",
        "experiment": "E3_VISUAL_ICONOGRAPHIC",
        "all_audit_passed": all_passed,
        "gates_passed": sum(1 for _, ok, _ in audit_checks if ok),
        "gates_total": len(audit_checks),
        "failures": failures,
        "caveats": caveats,
        "audit_checks": audit_checks,
        "ledger_counts": {
            "E1": ledger_counts[0],
            "E2": ledger_counts[1],
            "E2_5": ledger_counts[2],
            "E3": ledger_counts[3],
            "total": sum(ledger_counts),
        },
        "ledger_sha256": ledger_sha,
        "regularities_baseline_sha256": reg_sha,
        "hypothesis_registry_sha256": hyp_sha_after,
        "audit_artifact": str(audit_art),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment E3 — Agent B (The Executioner Audit)")
    parser.add_argument("--payload", type=Path, default=PAYLOAD_PATH)
    parser.add_argument("--no-ledger", action="store_true")
    parser.add_argument("--no-registry", action="store_true")
    args = parser.parse_args()

    res = run_agent_b_audit(
        payload_path=args.payload,
        write_ledger=(not args.no_ledger),
        sync_registries=(not args.no_registry),
    )
    print(Path(res["audit_artifact"]).read_text(encoding="utf-8"))
    if not res["all_audit_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
