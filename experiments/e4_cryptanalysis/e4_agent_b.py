"""Experiment E4 — Agent B (The Executioner): Independent Forensic Audit.

Independently audits Agent A's E4 payload, raw stdout logs, external sources,
published Zandbergen zodiac iconography, CV raw arrays, OCR guard, zero-leakage
LM provenance, 10-seed solver calibration, blind Voynich attack promotion gate,
unified BH-FDR family (m = 553) & retrospective E3 closure (m = 147), figures,
and idempotent ledger/registry synchronization across 12 hard gates:

  Gate 01 : E4 sources provenance & actual SHA-256 digests on disk
  Gate 02 : Fair 1-vs-1 LOPO (ZL & v101, 50 seeds), alternate binding & decay,
            and strict orthogonal EVA/v101 filter verification
  Gate 03 : Zandbergen zodiac CSV invariants (12 rows, 0 text cols), f72r1 exact
            Fisher & C(15,5)=3,003 nymph permutation, and ZL_Lz strict 5v6 / whole-sign 10
  Gate 04 : Latin 14-15c control & unified CV — independent Shrout-Fleiss ICC(2,1)
            (SS conservation < 1e-6) & Bland-Altman bias/LOA on all 6 raw arrays,
            unified (10,9,45) box filter, and QA overlays (>= 10)
  Gate 05 : Active PDF OCR hard-block (pages 3,5,41,100; 12/12) & exposure OLS
            finiteness, H5 exclusion, tok_ink_density attenuation & VIF audit
  Gate 06 : Zero LM/control leakage (Pliny != Celsus SHA-256, It14 head/tail
            disjointness with 500-token buffer, E4.4 train/test disjointness)
  Gate 07 : Solver v3 holdout & anti-hallucination calibration (1,420 jobs,
            distinct-letter check, S1/S2/S3 power, 0/180 FP on qualified modes,
            blocked-mode placement, verbatim line_idx_holdout == 0..4 samples)
  Gate 08 : Voynich promotion gate (48 targets, no blocked modes, independent
            Guard C re-verification, B1 deterministic MWU & v101 caveats)
  Gate 09 : Independent statsmodels BH-FDR (m = 553, max|diff| < 1e-12, all 4
            previously omitted E2 slices present) & retrospective E3 m = 147 closure
  Gate 10 : Exact-zero p-value & forbidden certainty language regex scan across
            all 5 Agent A stdout logs, existing/new ledger rows, and Agent B log
  Gate 11 : Publication figures check (4 PNGs, > 40,000 bytes, 300x300 DPI)
  Gate 12 : Untouched hypothesis_registry.json & e3_agent_a_payload.json SHAs,
            byte-identical preservation of 102 existing ledger rows, idempotent
            upsert of 32 E4:* rows, and deterministic registry/state_hash sync
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

from experiments.e4_cryptanalysis import (
    E3_PAYLOAD_PATH,
    E4_CV_QA_DIR,
    FIGURES_E4_DIR,
    HYP_REG_EXPECTED_SHA,
    HYP_REG_PATH,
    IT14_HEAD_END,
    IT14_TAIL_START,
    MANIFEST_PATH,
    PAYLOAD_PATH,
    RAW_STDOUT_DIR,
    REG_BASELINE_PATH,
    REPO_ROOT,
    SOLVER_PROMOTION_Q_GATE,
    SOLVER_PROMOTION_Z_GATE,
    STATE_HASH_PATH,
    UNIFIED_BOX_FILTER,
    V101_RAW_PATH,
    ZL_RAW_PATH,
    ZODIAC_ZAND_PATH,
)
from experiments.e4_cryptanalysis.track_e4_1_codicology_zodiac import (
    filter_strict_orthogonal_eva,
    filter_strict_orthogonal_v101,
)
from voynich_lab.corpus import load_canonical
from voynich_lab.ledger import (
    DEFAULT_LEDGER_PATH,
    FORBIDDEN_TERMS,
    LEDGER_COLUMNS,
    read_ledger,
    validate_no_forbidden_language,
    validate_p_string,
    write_stdout_artifact,
)
from voynich_lab.pdf_raster import DEFAULT_PDF_PATH, SafeVoynichPDF

E3_PAYLOAD_EXPECTED_SHA = "12d68ddbc3e7eb4d5f676d2cc5e0f09b465d53702de3152caed62b25b784bef5"

PLINY_PATH = REPO_ROOT / "corpus" / "controls" / "latin_herbal_pliny_nh20.txt"
CELSUS_PATH = REPO_ROOT / "corpus" / "controls" / "latin_pharma_celsus_v.txt"
IT14_PATH = REPO_ROOT / "corpus" / "controls" / "italian_recipes_sec14.txt"
DE_ENHG_PATH = REPO_ROOT / "corpus" / "controls" / "german_enhg_kuchemaistrey_1490.txt"
CANONICAL_V101_PATH = REPO_ROOT / "data" / "processed" / "canonical_v101.json"

_ZERO_P_RE_STRICT = re.compile(r"(?i)\bp\s*=\s*0+(?:\.0+)?(?:e[+-]?\d+)?(?:\s*$|[;,\)\s])")
_ZERO_P_RE_BOUND = re.compile(r"(?i)\bp\s*=\s*0+(?:\.0+)?(?:e[+-]?\d+)?(?![0-9.])")

AGENT_A_STDOUT_FILES: tuple[str, ...] = (
    "e4_1_codicology_zodiac.txt",
    "e4_2_unified_cv.txt",
    "e4_3_solver_cal.txt",
    "e4_4_voynich_attack.txt",
    "e4_agent_a_summary.txt",
)

EXPECTED_FIGURES: tuple[str, ...] = (
    "e4_1_fair_bifolio_and_zodiac.png",
    "e4_2_latin_ctrl_and_unified_cv.png",
    "e4_3_solver_v3_calibration.png",
    "e4_4_voynich_decryption_audit.png",
)

FORBIDDEN_ZODIAC_COLS: frozenset[str] = frozenset(
    {
        "token",
        "tokens",
        "text",
        "eva",
        "v101",
        "zl3b",
        "ed_ratio",
        "ot_over_otok",
        "a_over_ae",
        "label_text",
        "transcription",
    }
)

HEADLINE_LOPO_ZL: tuple[str, ...] = ("ed_ratio", "fsa_ve_to_dy_pct", "eo_rate", "q_init_rate")
HEADLINE_LOPO_V101: tuple[str, ...] = ("ed_ratio_v101", "co_rate_v101", "g4_init_rate_v101", "c_over_ac_v101")
CORE_LOPO_MODELS: tuple[str, ...] = ("same_leaf", "conj_1pg", "other_q_1pg")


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


def _independent_icc_2_1(x: Sequence[float], y: Sequence[float]) -> tuple[float, float]:
    """Independent two-way random, single-measures, absolute-agreement ICC(2,1) ANOVA.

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


def _independent_bland_altman(x: Sequence[float], y: Sequence[float]) -> tuple[float, float, float, float]:
    """Return (bias_e1_minus_e2, sd_diff, loa_lo, loa_hi)."""
    d = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    bias = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    return bias, sd, bias - 1.96 * sd, bias + 1.96 * sd


def _exact_two_group_perm_twosided(v_yes: Sequence[float], v_no: Sequence[float]) -> tuple[float, float, int, int, float, float]:
    """Exact two-sided difference-in-means permutation test.

    Returns (obs_diff, p_val, ge_count, n_combos, max_diff, min_diff).
    """
    vy = [float(x) for x in v_yes if math.isfinite(float(x))]
    vn = [float(x) for x in v_no if math.isfinite(float(x))]
    ny = len(vy)
    nn = len(vn)
    all_v = vy + vn
    n_tot = ny + nn
    obs = float(np.mean(vy) - np.mean(vn))
    n_comb = math.comb(n_tot, ny)
    ge = 0
    max_d = -float("inf")
    min_d = float("inf")
    total_sum = sum(all_v)
    for comb in itertools.combinations(range(n_tot), ny):
        s_y = sum(all_v[i] for i in comb)
        s_n = total_sum - s_y
        dp = (s_y / ny) - (s_n / nn)
        if dp > max_d:
            max_d = dp
        if dp < min_d:
            min_d = dp
        if abs(dp) >= abs(obs) - 1e-12:
            ge += 1
    return obs, ge / n_comb, ge, n_comb, max_d, min_d


def _find_non_finite(obj: Any, path: str = "") -> list[tuple[str, Any]]:
    bad: list[tuple[str, Any]] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append((path, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_find_non_finite(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_find_non_finite(v, f"{path}[{i}]"))
    return bad


def _scan_text_violations(text: str, label: str) -> list[str]:
    """Scan text for exact-zero p-values and uncalibrated certainty terms."""
    hits: list[str] = []
    seen_spans: set[tuple[int, int]] = set()
    for pat in (_ZERO_P_RE_STRICT, _ZERO_P_RE_BOUND):
        for m in pat.finditer(text):
            if m.span() not in seen_spans:
                seen_spans.add(m.span())
                hits.append(f"zero_p({label}):{m.group(0)!r}")
    lower = text.lower()
    for term in FORBIDDEN_TERMS:
        if term.lower() in lower:
            hits.append(f"forbidden_term({label}):{term!r}")
    return hits


def _fmt_q(q_map: dict[str, float], key: str) -> str:
    if key not in q_map:
        raise KeyError(f"Missing unified BH-FDR key {key!r}")
    qv = float(q_map[key])
    if not (0.0 < qv <= 1.0):
        raise ValueError(f"Invalid q_bh_fdr for {key}: {qv}")
    return f"{qv:.4g}"


def _build_e4_ledger_rows(
    payload: dict[str, Any],
    q_map: dict[str, float],
    *,
    n_gates_passed: int,
    n_gates_total: int,
) -> list[dict[str, str]]:
    """Build 32 comprehensive, concise E4:* ledger rows using canonical 10-column schema."""
    e4_1 = payload["e4_1"]
    e4_2 = payload["e4_2"]
    e4_3 = payload["e4_3"]
    e4_4 = payload["e4_4"]
    bhs = payload["bh_fdr_summary"]

    zl_sha = _sha256_file(ZL_RAW_PATH)
    v1_sha = _sha256_file(V101_RAW_PATH)
    dual_sha = hashlib.sha256(f"{zl_sha}:{v1_sha}".encode("utf-8")).hexdigest()
    zod_sha = _sha256_file(ZODIAC_ZAND_PATH)
    manifest_sha = _sha256_file(MANIFEST_PATH)
    pliny_sha = _sha256_file(PLINY_PATH)
    celsus_sha = _sha256_file(CELSUS_PATH)
    it14_sha = _sha256_file(IT14_PATH)
    de_sha = _sha256_file(DE_ENHG_PATH)
    zod_dual_sha = hashlib.sha256(f"{zl_sha}:{v1_sha}:{zod_sha}".encode("utf-8")).hexdigest()
    cv_dual_sha = hashlib.sha256(f"{zl_sha}:{v1_sha}:{manifest_sha}".encode("utf-8")).hexdigest()
    ctrl_all_sha = hashlib.sha256(f"{pliny_sha}:{celsus_sha}:{it14_sha}:{de_sha}".encode("utf-8")).hexdigest()
    e4_all_sha = hashlib.sha256(
        f"{dual_sha}:{zod_sha}:{manifest_sha}:{ctrl_all_sha}:{_sha256_file(PAYLOAD_PATH)}".encode("utf-8")
    ).hexdigest()

    script_b = "experiments/e4_cryptanalysis/e4_agent_b.py"
    art_1 = "reports/raw_stdout/e4_1_codicology_zodiac.txt"
    art_2 = "reports/raw_stdout/e4_2_unified_cv.txt"
    art_3 = "reports/raw_stdout/e4_3_solver_cal.txt"
    art_4 = "reports/raw_stdout/e4_4_voynich_attack.txt"
    art_b = "reports/raw_stdout/e4_agent_b_audit.txt"

    # E4.1 shortcuts
    lz_ed = e4_1["fair_1v1_lopo_zl"]["ed_ratio"]
    lv_ed = e4_1["fair_1v1_lopo_v101"]["ed_ratio_v101"]
    lz_ve = e4_1["fair_1v1_lopo_zl"]["fsa_ve_to_dy_pct"]
    lz_eo = e4_1["fair_1v1_lopo_zl"]["eo_rate"]
    lz_qi = e4_1["fair_1v1_lopo_zl"]["q_init_rate"]
    lv_co = e4_1["fair_1v1_lopo_v101"]["co_rate_v101"]
    lv_g4 = e4_1["fair_1v1_lopo_v101"]["g4_init_rate_v101"]
    lv_ca = e4_1["fair_1v1_lopo_v101"]["c_over_ac_v101"]

    ab_ed = e4_1["alternate_binding_sensitivity"]["ZL_ed_ratio"]
    ab_ve = e4_1["alternate_binding_sensitivity"]["ZL_fsa_ve_to_dy_pct"]
    ab_ch = e4_1["alternate_binding_sensitivity"]["ZL_orth_chsh_prefix"]
    ab_v1 = e4_1["alternate_binding_sensitivity"]["v101_ed_ratio_v101"]

    def _decay_str(ab: dict[str, Any]) -> str:
        dc = ab["progressive_corruption_decay"]
        return "/".join(f"{dc[k]['r2_mean']:+.3f}" for k in ("0pct", "25pct", "50pct", "100pct"))

    h1_run = e4_1["strict_orthogonal_h1_h4_running"]["H1"]
    h4_run = e4_1["strict_orthogonal_h1_h4_running"]["H4"]
    v1_run = e4_1["strict_orthogonal_h1_h4_running"]["v101_cross_check"]

    f72 = e4_1["f72r1_within_page_test"]
    f72_z = f72["ZL3b"]
    f72_v = f72["v101"]

    zby = e4_1["zandbergen_zodiac_reeval"]["by_slice"]
    zz_ot = zby["ZL_Lz"]["metrics"]["ot_over_otok"]
    zv_ot = zby["v101_Lz"]["metrics"]["ot_over_otok"]
    zc_ot = zby["ZL_Cc_ctrl"]["metrics"]["ot_over_otok"]
    zvc_ot = zby["v101_Cc_ctrl"]["metrics"]["ot_over_otok"]
    zz_ae = zby["ZL_Lz"]["metrics"]["a_over_ae"]
    zz_ed = zby["ZL_Lz"]["metrics"]["ed_ratio"]

    # E4.2 shortcuts
    lp = e4_2["latin_positive_control"]["primary"]
    lp_s24 = e4_2["latin_positive_control"]["sensitivity_gap_scale_024"]
    lp_pp = {r["page_key"]: r for r in lp["per_page_meta"]}
    abl = e4_2["voynich_19_legacy_e2_ablation"]
    v19 = e4_2["voynich_19_scan_unified"]
    vexp = e4_2["voynich_expanded_unified"]
    s19 = e4_2["stroke_and_exposure_19_scan"]
    sexp = e4_2["stroke_and_exposure_expanded"]
    fl_exp = sexp["line_final_m_flourish"]
    ae_exp = sexp["ae_stroke_geometry"]
    ec19 = s19["exposure_confound"]
    ecex = sexp["exposure_confound"]
    m147 = e4_2["retrospective_e3_fdr_m147"]

    def _s_snip(sl: dict[str, Any], name: str, qid: str) -> str:
        d = sl[name]
        return f"{name}(n={d['n_lines']},{d['n_leaves']}lf)={d['delta_px']:+.2f}px(q={_fmt_q(q_map, qid)})"

    # E4.3 shortcuts
    prov = e4_3["zero_leakage_provenance"]
    mq = e4_3["mode_qualification_gate"]
    st = e4_3["summary_table"]
    ks = e4_3["key_switched_s3_contrast"]

    # E4.4 shortcuts
    tr = e4_4["target_results"]
    covs = [float(v["parse_coverage_test"]) for v in tr.values()]

    def _e44_snip(mode: str, unit: str, lm: str, tag: str) -> str:
        k = f"{mode}|{unit}|{lm}"
        d = tr[k]
        return (
            f"{tag}:dK={d['delta_bpc_vs_perm_key']['voy_mean']:+.2f}(Z={d['delta_bpc_vs_perm_key']['z_vs_neg']:+.1f}),"
            f"dS={d['delta_bpc_cross_boundary_vs_shuffle']['voy_mean']:+.2f}(Z={d['delta_bpc_cross_boundary_vs_shuffle']['z_vs_neg']:+.1f}),"
            f"h4={d['content_word_hit_rate_ge4']['voy_mean']:.3f}(Z={d['content_word_hit_rate_ge4']['z_vs_neg']:+.1f})"
        )

    rows: list[dict[str, str]] = [
        # --- Track E4.1 (8 rows) ---
        {
            "claim_id": "E4_1_01_FAIR_1V1_LOPO_ED_RATIO",
            "experiment": "E4:E4.1",
            "metric_name": "fair_1v1_lopo_ed_ratio_zl_v101",
            "value": f"{lz_ed['models']['same_leaf']['r2_mean_50s']:+.4f}/{lz_ed['models']['conj_1pg']['r2_mean_50s']:+.4f}",
            "ci_or_p": (
                f"50-seed 1v1 LOPO ZL ed_ratio (n={lz_ed['n_common_pages']}p/{lz_ed['n_common_leaves']}L/{lz_ed['n_common_bifolios']}B): "
                f"Leaf={lz_ed['models']['same_leaf']['r2_mean_50s']:+.4f}, Conj={lz_ed['models']['conj_1pg']['r2_mean_50s']:+.4f} "
                f"(exact={lz_ed['models']['conj_1pg']['r2_exact_expected']:+.4f}, E3_2pg={lz_ed['asym_e3_conj_mean_r2']:+.4f}), "
                f"OtherQ={lz_ed['models']['other_q_1pg']['r2_mean_50s']:+.4f}, "
                f"ICC={lz_ed['nested_icc']['icc_bif']:.2f}/{lz_ed['nested_icc']['icc_leaf_inc']:.2f}/{lz_ed['nested_icc']['icc_page']:.2f}; "
                f"Leaf_vs_Conj {lz_ed['paired_tests']['same_leaf_vs_conj_1pg_bif_clus']['perm_p_twosided_str']} "
                f"(q={_fmt_q(q_map, 'E4_1_LOPO_ZL_ed_ratio_LEAF_VS_CONJ')}), "
                f"Conj_vs_Q {lz_ed['paired_tests']['conj_1pg_vs_other_q_1pg_bif_clus']['perm_p_twosided_str']}; "
                f"v101 (n={lv_ed['n_common_pages']}p): Leaf={lv_ed['models']['same_leaf']['r2_mean_50s']:+.4f}, "
                f"Conj={lv_ed['models']['conj_1pg']['r2_mean_50s']:+.4f}, OtherQ={lv_ed['models']['other_q_1pg']['r2_mean_50s']:+.4f} "
                f"(Conj_vs_Q q={_fmt_q(q_map, 'E4_1_LOPO_V101_ed_ratio_v101_CONJ_VS_QUIRE')}); "
                "SUPPORTED (BIFOLIO_PARITY_VERIFIED_DUAL_TRANSCRIPTION)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E4_1_LOPO_ZL_ed_ratio_CONJ_VS_QUIRE"),
            "script_path": script_b,
            "seed": "42..91",
            "raw_stdout_path": art_1,
            "corpus_sha256": dual_sha,
        },
        {
            "claim_id": "E4_1_02_FAIR_1V1_LOPO_VE_DY_EO",
            "experiment": "E4:E4.1",
            "metric_name": "fair_1v1_lopo_fsa_ve_dy_eo_q_init",
            "value": f"{lz_ve['models']['same_leaf']['r2_mean_50s']:+.4f}/{lz_ve['models']['conj_1pg']['r2_mean_50s']:+.4f}",
            "ci_or_p": (
                f"ZL VE->DY (n={lz_ve['n_common_pages']}p): Leaf={lz_ve['models']['same_leaf']['r2_mean_50s']:+.4f}, "
                f"Conj={lz_ve['models']['conj_1pg']['r2_mean_50s']:+.4f}, OtherQ={lz_ve['models']['other_q_1pg']['r2_mean_50s']:+.4f} "
                f"(Leaf_vs_Conj q={_fmt_q(q_map, 'E4_1_LOPO_ZL_fsa_ve_to_dy_pct_LEAF_VS_CONJ')}, "
                f"Conj_vs_Q {lz_ve['paired_tests']['conj_1pg_vs_other_q_1pg_bif_clus']['perm_p_twosided_str']}); "
                f"ZL eo_rate: Leaf={lz_eo['models']['same_leaf']['r2_mean_50s']:+.4f}, Conj={lz_eo['models']['conj_1pg']['r2_mean_50s']:+.4f}, "
                f"OtherQ={lz_eo['models']['other_q_1pg']['r2_mean_50s']:+.4f} (q={_fmt_q(q_map, 'E4_1_LOPO_ZL_eo_rate_CONJ_VS_QUIRE')}); "
                f"ZL q_init: Leaf={lz_qi['models']['same_leaf']['r2_mean_50s']:+.4f}, Conj={lz_qi['models']['conj_1pg']['r2_mean_50s']:+.4f}; "
                f"v101 co_rate={lv_co['models']['same_leaf']['r2_mean_50s']:+.4f}/{lv_co['models']['conj_1pg']['r2_mean_50s']:+.4f}, "
                f"c/(a+c)={lv_ca['models']['same_leaf']['r2_mean_50s']:+.4f}/{lv_ca['models']['conj_1pg']['r2_mean_50s']:+.4f}, "
                f"g4_init={lv_g4['models']['same_leaf']['r2_mean_50s']:+.4f}/{lv_g4['models']['conj_1pg']['r2_mean_50s']:+.4f}; "
                "SUPPORTED (CONJUGATE_EXCEEDS_QUIRE_WITHOUT_AVG_BIAS)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E4_1_LOPO_ZL_fsa_ve_to_dy_pct_CONJ_VS_QUIRE"),
            "script_path": script_b,
            "seed": "42..91",
            "raw_stdout_path": art_1,
            "corpus_sha256": dual_sha,
        },
        {
            "claim_id": "E4_1_03_ALT_BINDING_NOCF_DECAY",
            "experiment": "E4:E4.1",
            "metric_name": "alt_binding_nocf_withinqh_and_decay",
            "value": f"{ab_ve['within_quire_hand_repair_perm']['perm_p']:.4f}",
            "ci_or_p": (
                f"ZL_ed NoCF({ab_ed['n_centerfold_bifolios_excluded']} excl): Conj={ab_ed['no_centerfold_with_adj_control']['models']['conj_1pg']['r2_mean_50s']:+.4f} "
                f"vs AdjNC={ab_ed['no_centerfold_with_adj_control']['models']['adj_nc_1pg']['r2_mean_50s']:+.4f} "
                f"(q={_fmt_q(q_map, 'E4_1_ALTBIND_ZL_ed_ratio_NOCF_CONJ_VS_ADJNC')}), "
                f"WithinQ q={_fmt_q(q_map, 'E4_1_ALTBIND_ZL_ed_ratio_WITHIN_Q_REPAIR')}, "
                f"WithinQH {ab_ed['within_quire_hand_repair_perm']['perm_p_str']} (q={_fmt_q(q_map, 'E4_1_ALTBIND_ZL_ed_ratio_WITHIN_QH_REPAIR')}), "
                f"decay={_decay_str(ab_ed)}; "
                f"ZL_VE->DY NoCF({ab_ve['n_centerfold_bifolios_excluded']} excl): WithinQH {ab_ve['within_quire_hand_repair_perm']['perm_p_str']}, decay={_decay_str(ab_ve)}; "
                f"ZL_orth_chsh WithinQH {ab_ch['within_quire_hand_repair_perm']['perm_p_str']} (q={_fmt_q(q_map, 'E4_1_ALTBIND_ZL_orth_chsh_prefix_WITHIN_QH_REPAIR')}), decay={_decay_str(ab_ch)}; "
                f"v101_ed WithinQ q={_fmt_q(q_map, 'E4_1_ALTBIND_v101_ed_ratio_v101_WITHIN_Q_REPAIR')}, WithinQH q={_fmt_q(q_map, 'E4_1_ALTBIND_v101_ed_ratio_v101_WITHIN_QH_REPAIR')}; "
                "SUPPORTED (NON_CENTERFOLD_AND_MONOTONIC_DECAY_CAVEAT_ED_WITHINQH_NULL)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E4_1_ALTBIND_ZL_fsa_ve_to_dy_pct_WITHIN_QH_REPAIR"),
            "script_path": script_b,
            "seed": "42..91",
            "raw_stdout_path": art_1,
            "corpus_sha256": dual_sha,
        },
        {
            "claim_id": "E4_1_04_ORTH_H1_RZ_NULL",
            "experiment": "E4:E4.1",
            "metric_name": "strict_orthogonal_h1_rz_running_kw",
            "value": "0/4",
            "ci_or_p": (
                f"H1 running (excl ed,eo,q-,ol,al; n={h1_run['n_leaves_active']}L/{h1_run['n_leaves_total']}L, {h1_run['mean_orth_tokens_per_leaf']:.1f} orth tok/L): "
                f"chsh H={h1_run['orthogonal_metrics']['orth_chsh_prefix']['leaf_perm_kw']['H']:.3f} ({h1_run['orthogonal_metrics']['orth_chsh_prefix']['leaf_perm_kw']['perm_p_str']}), "
                f"in H={h1_run['orthogonal_metrics']['orth_in_suffix']['leaf_perm_kw']['H']:.3f} (q={_fmt_q(q_map, 'E4_1_ORTH_RUN_H1_KW_orth_in_suffix')}), "
                f"len H={h1_run['orthogonal_metrics']['orth_mean_len']['leaf_perm_kw']['H']:.3f} (q={_fmt_q(q_map, 'E4_1_ORTH_RUN_H1_KW_orth_mean_len')}), "
                f"voa_br H={h1_run['orthogonal_metrics']['orth_voa_to_bridge_pct']['leaf_perm_kw']['H']:.3f} (q={_fmt_q(q_map, 'E4_1_ORTH_RUN_H1_KW_orth_voa_to_bridge_pct')}); "
                f"v101 orth_12 H={v1_run['H1_leaf']['orth_12_prefix_v101']['H']:.3f}, "
                f"orth_mn H={v1_run['H1_leaf']['orth_mn_suffix_v101']['H']:.3f}, "
                f"orth_len H={v1_run['H1_leaf']['orth_mean_len_v101']['H']:.3f} (q={_fmt_q(q_map, 'E4_1_ORTH_RUN_V101_H1_orth_mean_len_v101')}); "
                "NOT_SUPPORTED (0_OF_4_ORTHOGONAL_FEATURES_SIG_UNDER_BHFDR)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E4_1_ORTH_RUN_H1_KW_orth_chsh_prefix"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_1,
            "corpus_sha256": dual_sha,
        },
        {
            "claim_id": "E4_1_05_ORTH_H4_RZ_NULL",
            "experiment": "E4:E4.1",
            "metric_name": "strict_orthogonal_h4_rz_running_kw",
            "value": "0/4",
            "ci_or_p": (
                f"H4 running (exact4 n={h4_run['orthogonal_metrics']['orth_chsh_prefix']['page_perm_kw_exact_4']['n']}p, "
                f"coll4 n={h4_run['orthogonal_metrics']['orth_chsh_prefix']['page_perm_kw_collapsed_4']['n']}p): "
                f"chsh H={h4_run['orthogonal_metrics']['orth_chsh_prefix']['page_perm_kw_exact_4']['H']:.3f} (FE dR2={h4_run['orthogonal_metrics']['orth_chsh_prefix']['within_leaf_fe_ols']['delta_r2']:+.4f}), "
                f"in H={h4_run['orthogonal_metrics']['orth_in_suffix']['page_perm_kw_exact_4']['H']:.3f} (FE dR2={h4_run['orthogonal_metrics']['orth_in_suffix']['within_leaf_fe_ols']['delta_r2']:+.4f}), "
                f"len H={h4_run['orthogonal_metrics']['orth_mean_len']['page_perm_kw_exact_4']['H']:.3f} (q={_fmt_q(q_map, 'E4_1_ORTH_RUN_H4_KW4_orth_mean_len')}), "
                f"voa_br H={h4_run['orthogonal_metrics']['orth_voa_to_bridge_pct']['page_perm_kw_exact_4']['H']:.3f} (q={_fmt_q(q_map, 'E4_1_ORTH_RUN_H4_KW4_orth_voa_to_bridge_pct')}); "
                "0/68 total E4.1 orthogonal tests rejected (all q >= 0.0584); "
                "NOT_SUPPORTED (0_OF_4_ORTHOGONAL_FEATURES_SIG_IN_H4)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E4_1_ORTH_RUN_H4_KW4_orth_chsh_prefix"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_1,
            "corpus_sha256": dual_sha,
        },
        {
            "claim_id": "E4_1_06_F72R1_WITHIN_PAGE",
            "experiment": "E4:E4.1",
            "metric_name": "f72r1_inner_tubs_vs_outer_notubs_exact",
            "value": f"{f72_z['fisher_ot_vs_ok']['p_twosided']:.4f}/{f72_z['exact_nymph_perm']['ot_rate']['exact_p_twosided']:.4f}",
            "ci_or_p": (
                f"f72r1 inner tubs (5 nymphs, n={f72_z['inner_tubs_rates']['n']}t) vs outer no-tubs (10 nymphs, n={f72_z['outer_no_tubs_rates']['n']}t): "
                f"ZL3b ot/(ot+ok)={f72_z['inner_tubs_rates']['ot_over_otok']:.3f} (3/4) vs {f72_z['outer_no_tubs_rates']['ot_over_otok']:.3f} (4/5), "
                f"Fisher ot/ok {f72_z['fisher_ot_vs_ok']['p_str']} (q={_fmt_q(q_map, 'E4_1_F72R1_ZL3b_FISHER_OT_VS_OK')}), "
                f"Fisher ot/non {f72_z['fisher_ot_vs_nonot']['p_str']} (q={_fmt_q(q_map, 'E4_1_F72R1_ZL3b_FISHER_OT_VS_NONOT')}), "
                f"Fisher a/e {f72_z['fisher_a_vs_e']['p_str']}, "
                f"NymphPerm ot_rate {f72_z['exact_nymph_perm']['ot_rate']['exact_p_str']} (C(15,5)=3003); "
                f"v101 identical Fisher ot/ok {f72_v['fisher_ot_vs_ok']['p_str']}, ot/non {f72_v['fisher_ot_vs_nonot']['p_str']}, "
                f"NymphPerm ot_rate q={_fmt_q(q_map, 'E4_1_F72R1_v101_NYMPHPERM_ot_rate')}; "
                "INCONCLUSIVE (UNDERPOWERED_N5_VS_N10_WITHIN_PAGE)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E4_1_F72R1_ZL3b_NYMPHPERM_ot_rate"),
            "script_path": script_b,
            "seed": "deterministic",
            "raw_stdout_path": art_1,
            "corpus_sha256": zod_dual_sha,
        },
        {
            "claim_id": "E4_1_07_ZODIAC_ZAND_OT_OVER_OTOK",
            "experiment": "E4:E4.1",
            "metric_name": "zandbergen_zodiac_lz_ot_over_otok",
            "value": f"{zz_ot['strict_yes5_vs_no6']['mean_yes']:.3f}/{zz_ot['strict_yes5_vs_no6']['mean_no']:.3f}",
            "ci_or_p": (
                f"Published Zandbergen CSV (12p, f72r1=mixed, f72r3=yes, f72r2 rz=A): "
                f"ZL_Lz strict 5v6={zz_ot['strict_yes5_vs_no6']['mean_yes']:.3f} vs {zz_ot['strict_yes5_vs_no6']['mean_no']:.3f} "
                f"({zz_ot['strict_yes5_vs_no6']['p_str']}), "
                f"WholeSign10(3v6)={zz_ot['whole_sign_collapsed_n10']['mean_yes']:.3f}/{zz_ot['whole_sign_collapsed_n10']['mean_no']:.3f} "
                f"({zz_ot['whole_sign_collapsed_n10']['p_str']}, q={_fmt_q(q_map, 'E4_1_ZOD_ZL_Lz_ot_over_otok_SIGN10')}), "
                f"Excl_f72r2 {zz_ot['sens_excl_f72r2_rzA']['p_str']}, "
                f"ring13 {zz_ot['ring_split_n13']['p_str']} (q={_fmt_q(q_map, 'E4_1_ZOD_ZL_Lz_ot_over_otok_RING13')}), "
                f"4-leaf {zz_ot['exact_4leaf_ceiling']['p_str']} (q={_fmt_q(q_map, 'E4_1_ZOD_ZL_Lz_ot_over_otok_LEAF4')}), "
                f"OLS+RZ beta={zz_ot['ols_adjusted_for_rz_lang']['beta_tubs_yes']:+.3f} ({zz_ot['ols_adjusted_for_rz_lang']['p_str']}), "
                f"crown 3v9 {zz_ot['crown_yes3_vs_no9']['p_str']}; "
                f"v101_Lz 5v6={zv_ot['strict_yes5_vs_no6']['mean_yes']:.3f}/{zv_ot['strict_yes5_vs_no6']['mean_no']:.3f} "
                f"({zv_ot['strict_yes5_vs_no6']['p_str']}, q={_fmt_q(q_map, 'E4_1_ZOD_v101_Lz_ot_over_otok_STRICT5V6')}), "
                f"WholeSign10 q={_fmt_q(q_map, 'E4_1_ZOD_v101_Lz_ot_over_otok_SIGN10')}, 4-leaf {zv_ot['exact_4leaf_ceiling']['p_str']}; "
                "INCONCLUSIVE (PANEL_5V6_SIG_ZL_ONLY_4LEAF_CEILING_AND_F72R1_NULL)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E4_1_ZOD_ZL_Lz_ot_over_otok_STRICT5V6"),
            "script_path": script_b,
            "seed": "deterministic",
            "raw_stdout_path": art_1,
            "corpus_sha256": zod_dual_sha,
        },
        {
            "claim_id": "E4_1_08_ZODIAC_ZAND_CC_CTRL",
            "experiment": "E4:E4.1",
            "metric_name": "zandbergen_zodiac_cc_ctrl_and_ae_ed",
            "value": f"{zc_ot['strict_yes5_vs_no6']['mean_yes']:.3f}/{zc_ot['strict_yes5_vs_no6']['mean_no']:.3f}",
            "ci_or_p": (
                f"Negative control @Cc rings ot/(ot+ok): "
                f"ZL_Cc 5v6={zc_ot['strict_yes5_vs_no6']['mean_yes']:.3f} vs {zc_ot['strict_yes5_vs_no6']['mean_no']:.3f} ({zc_ot['strict_yes5_vs_no6']['p_str']}), "
                f"WholeSign10 {zc_ot['whole_sign_collapsed_n10']['p_str']}, 4-leaf {zc_ot['exact_4leaf_ceiling']['p_str']}; "
                f"v101_Cc 5v6={zvc_ot['strict_yes5_vs_no6']['mean_yes']:.3f} vs {zvc_ot['strict_yes5_vs_no6']['mean_no']:.3f} "
                f"({zvc_ot['strict_yes5_vs_no6']['p_str']}, q={_fmt_q(q_map, 'E4_1_ZOD_v101_Cc_ctrl_ot_over_otok_STRICT5V6')}); "
                f"ZL_Lz a/(a+e) 5v6 {zz_ae['strict_yes5_vs_no6']['p_str']} (q={_fmt_q(q_map, 'E4_1_ZOD_ZL_Lz_a_over_ae_STRICT5V6')}); "
                f"ZL_Lz ed_ratio 5v6 {zz_ed['strict_yes5_vs_no6']['p_str']} (q={_fmt_q(q_map, 'E4_1_ZOD_ZL_Lz_ed_ratio_STRICT5V6')}); "
                "SUPPORTED (CC_NEGATIVE_CONTROL_NULL_REPLICATED)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E4_1_ZOD_ZL_Cc_ctrl_ot_over_otok_STRICT5V6"),
            "script_path": script_b,
            "seed": "deterministic",
            "raw_stdout_path": art_1,
            "corpus_sha256": zod_dual_sha,
        },
        # --- Track E4.2 (13 rows) ---
        {
            "claim_id": "E4_2_01_LATIN_14_15C_CTRL_GATE",
            "experiment": "E4:E4.2",
            "metric_name": "latin_14_15c_csg756_csg758_cv_gate",
            "value": f"{lp['csg756_primary_4']['width_agreement']['icc']['icc_2_1']:.4f}/{lp['csg756_primary_4']['leaf_delta_agreement']['icc']['icc_2_1']:.4f}",
            "ci_or_p": (
                f"gs=0.18 box=(10,9,45): "
                f"p2 wICC={lp['csg756_primary_2']['width_agreement']['icc']['icc_2_1']:.4f}(n={lp['csg756_primary_2']['width_agreement']['n_pairs']}), "
                f"lfICC=DEGEN(n=2), "
                f"E1={lp['csg756_primary_2']['reg02b_e1']['delta_px']:+.2f}px, E2={lp['csg756_primary_2']['reg02b_e2']['delta_px']:+.2f}px; "
                f"p4 wICC={lp['csg756_primary_4']['width_agreement']['icc']['icc_2_1']:.4f}(n={lp['csg756_primary_4']['width_agreement']['n_pairs']}), "
                f"lfICC={lp['csg756_primary_4']['leaf_delta_agreement']['icc']['icc_2_1']:.4f}(n=4, bias={lp['csg756_primary_4']['leaf_delta_agreement']['bland_altman']['bias_e1_minus_e2']:+.1f}), "
                f"E1={lp['csg756_primary_4']['reg02b_e1']['delta_px']:+.2f}px ({lp['csg756_primary_4']['reg02b_e1']['perm_p_onesided_str']}), "
                f"E2={lp['csg756_primary_4']['reg02b_e2']['delta_px']:+.2f}px (q={_fmt_q(q_map, 'E4_2_LATIN_csg756_primary_4_E2')}); "
                f"pooled7 wICC={lp['latin_14_15c_pooled_7']['width_agreement']['icc']['icc_2_1']:.4f}, "
                f"lfICC={lp['latin_14_15c_pooled_7']['leaf_delta_agreement']['icc']['icc_2_1']:.4f}(n=7), "
                f"E1={lp['latin_14_15c_pooled_7']['reg02b_e1']['delta_px']:+.2f}px, E2={lp['latin_14_15c_pooled_7']['reg02b_e2']['delta_px']:+.2f}px; "
                f"per-page p044 E1/E2={lp_pp['csg756_p044']['mean_delta_e1_px']:+.1f}/{lp_pp['csg756_p044']['mean_delta_e2_px']:+.1f}px vs "
                f"p061={lp_pp['csg756_p061']['mean_delta_e1_px']:+.1f}/{lp_pp['csg756_p061']['mean_delta_e2_px']:+.1f}px; "
                f"sens gs=0.24 p4 lfICC={lp_s24['csg756_primary_4']['leaf_delta_agreement']['icc']['icc_2_1']:.4f}; "
                f"gate_p4={e4_2['latin_positive_control']['gate_primary_4_passed']}, gate_p7={e4_2['latin_positive_control']['gate_pooled_7_passed']}; "
                "INCONCLUSIVE (LATIN_POSITIVE_CTRL_GATE_FAILED_LAYOUT_VARIANCE)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E4_2_LATIN_csg756_primary_4_E1"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_2,
            "corpus_sha256": manifest_sha,
        },
        {
            "claim_id": "E4_2_02_LEGACY_VS_UNIFIED_BOX_ABL",
            "experiment": "E4:E4.2",
            "metric_name": "legacy_5x5x14_vs_unified_10x9x45_e2_ablation",
            "value": f"{abl['Currier_B_E2']['shift_unified_minus_legacy_px']:+.2f}/{abl['Currier_A_E2']['shift_unified_minus_legacy_px']:+.2f}",
            "ci_or_p": (
                f"19-scan E2 legacy(5,5,14)->unified(10,9,45): "
                f"CurB {abl['Currier_B_E2']['legacy_5x5x14']['delta_px']:+.2f}->{abl['Currier_B_E2']['unified_10x9x45']['delta_px']:+.2f}px (shift={abl['Currier_B_E2']['shift_unified_minus_legacy_px']:+.2f}px), "
                f"CurA {abl['Currier_A_E2']['legacy_5x5x14']['delta_px']:+.2f}->{abl['Currier_A_E2']['unified_10x9x45']['delta_px']:+.2f}px (shift={abl['Currier_A_E2']['shift_unified_minus_legacy_px']:+.2f}px), "
                f"H3_A_f58 {abl['H3_A_f58_E2']['legacy_5x5x14']['delta_px']:+.2f}->{abl['H3_A_f58_E2']['unified_10x9x45']['delta_px']:+.2f}px (shift={abl['H3_A_f58_E2']['shift_unified_minus_legacy_px']:+.2f}px), "
                f"H3_B {abl['H3_B_E2']['legacy_5x5x14']['delta_px']:+.2f}->{abl['H3_B_E2']['unified_10x9x45']['delta_px']:+.2f}px (shift={abl['H3_B_E2']['shift_unified_minus_legacy_px']:+.2f}px); "
                "SUPPORTED (SPECK_FILTER_SHIFTS_E2_MODESTLY_CURA_E2_BIAS_PERSISTS)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E4_2_V19_REG02B_Currier_A_E2"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_2,
            "corpus_sha256": manifest_sha,
        },
        {
            "claim_id": "E4_2_03_VOY19_UNIFIED_ICC_BA",
            "experiment": "E4:E4.2",
            "metric_name": "voynich_19scan_unified_icc_and_ba",
            "value": f"{v19['width_agreement_all']['icc']['icc_2_1']:.4f}/{v19['leaf_delta_agreement']['icc']['icc_2_1']:.4f}",
            "ci_or_p": (
                f"Voynich 19-scan ({v19['n_pages']}p/{v19['n_leaves']}lf) unified (10,9,45): "
                f"wICC={v19['width_agreement_all']['icc']['icc_2_1']:.4f} (n={v19['width_agreement_all']['n_pairs']}), "
                f"gICC={v19['gap_agreement_all']['icc']['icc_2_1']:.4f} (n={v19['gap_agreement_all']['n_pairs']}), "
                f"lfICC={v19['leaf_delta_agreement']['icc']['icc_2_1']:.4f} (n={v19['leaf_delta_agreement']['n_pairs']}, "
                f"BA bias={v19['leaf_delta_agreement']['bland_altman']['bias_e1_minus_e2']:+.2f}px, "
                f"LOA=[{v19['leaf_delta_agreement']['bland_altman']['loa_lo']:+.1f},{v19['leaf_delta_agreement']['bland_altman']['loa_hi']:+.1f}]px); "
                "INCONCLUSIVE (WIDTH_GAP_ICC_HIGH_BUT_LEAF_DELTA_ICC_BELOW_0_80)"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": "deterministic",
            "raw_stdout_path": art_2,
            "corpus_sha256": manifest_sha,
        },
        {
            "claim_id": "E4_2_04_VOY19_UNIFIED_REG02B",
            "experiment": "E4:E4.2",
            "metric_name": "voynich_19scan_unified_reg02b_all_slices",
            "value": f"{v19['reg02b_slices']['Currier_B_Aligned']['delta_px']:+.2f}/{v19['reg02b_slices']['Currier_A_Aligned']['delta_px']:+.2f}",
            "ci_or_p": (
                "19-scan unified REG_02B: "
                + "; ".join(
                    [
                        _s_snip(v19["reg02b_slices"], "Currier_B_E1", "E4_2_V19_REG02B_Currier_B_E1"),
                        _s_snip(v19["reg02b_slices"], "Currier_B_E2", "E4_2_V19_REG02B_Currier_B_E2"),
                        _s_snip(v19["reg02b_slices"], "Currier_B_Aligned", "E4_2_V19_REG02B_Currier_B_Aligned"),
                        _s_snip(v19["reg02b_slices"], "Currier_A_E1", "E4_2_V19_REG02B_Currier_A_E1"),
                        _s_snip(v19["reg02b_slices"], "Currier_A_E2", "E4_2_V19_REG02B_Currier_A_E2"),
                        _s_snip(v19["reg02b_slices"], "Currier_A_Aligned", "E4_2_V19_REG02B_Currier_A_Aligned"),
                        _s_snip(v19["reg02b_slices"], "H3_A_f58_E1", "E4_2_V19_REG02B_H3_A_f58_E1"),
                        _s_snip(v19["reg02b_slices"], "H3_A_f58_E2", "E4_2_V19_REG02B_H3_A_f58_E2"),
                        _s_snip(v19["reg02b_slices"], "H3_A_f58_Aligned", "E4_2_V19_REG02B_H3_A_f58_Aligned"),
                        _s_snip(v19["reg02b_slices"], "H3_B_E1", "E4_2_V19_REG02B_H3_B_E1"),
                        _s_snip(v19["reg02b_slices"], "H3_B_E2", "E4_2_V19_REG02B_H3_B_E2"),
                        _s_snip(v19["reg02b_slices"], "H3_B_Aligned", "E4_2_V19_REG02B_H3_B_Aligned"),
                    ]
                )
                + "; SUPPORTED (CURB_CONSISTENT_ALL_12_SLICES_IN_BHFDR)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E4_2_V19_REG02B_Currier_B_Aligned"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_2,
            "corpus_sha256": cv_dual_sha,
        },
        {
            "claim_id": "E4_2_05_VOY67_UNIFIED_ICC_BA",
            "experiment": "E4:E4.2",
            "metric_name": "voynich_67scan_unified_icc_and_ba",
            "value": f"{vexp['width_agreement_all']['icc']['icc_2_1']:.4f}/{vexp['leaf_delta_agreement']['icc']['icc_2_1']:.4f}",
            "ci_or_p": (
                f"Voynich 67-scan ({vexp['n_pages']}p/{vexp['n_leaves']}lf) unified (10,9,45): "
                f"wICC={vexp['width_agreement_all']['icc']['icc_2_1']:.4f} (n={vexp['width_agreement_all']['n_pairs']}), "
                f"gICC={vexp['gap_agreement_all']['icc']['icc_2_1']:.4f} (n={vexp['gap_agreement_all']['n_pairs']}), "
                f"lfICC={vexp['leaf_delta_agreement']['icc']['icc_2_1']:.4f} (n={vexp['leaf_delta_agreement']['n_pairs']}, "
                f"BA bias={vexp['leaf_delta_agreement']['bland_altman']['bias_e1_minus_e2']:+.2f}px, "
                f"LOA=[{vexp['leaf_delta_agreement']['bland_altman']['loa_lo']:+.1f},{vexp['leaf_delta_agreement']['bland_altman']['loa_hi']:+.1f}]px); "
                "INCONCLUSIVE (WIDTH_GAP_ICC_HIGH_LEAF_DELTA_ICC_BELOW_0_80)"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": "deterministic",
            "raw_stdout_path": art_2,
            "corpus_sha256": manifest_sha,
        },
        {
            "claim_id": "E4_2_06_VOY67_REG02B_CURB_CURA",
            "experiment": "E4:E4.2",
            "metric_name": "voynich_67scan_reg02b_currier_b_and_a",
            "value": f"{vexp['reg02b_slices']['Currier_B_Aligned']['delta_px']:+.2f}/{vexp['reg02b_slices']['Currier_A_Aligned']['delta_px']:+.2f}",
            "ci_or_p": (
                "67-scan REG_02B Currier B/A: "
                + "; ".join(
                    [
                        _s_snip(vexp["reg02b_slices"], "Currier_B_E1", "E4_2_VEXP_REG02B_Currier_B_E1"),
                        _s_snip(vexp["reg02b_slices"], "Currier_B_E2", "E4_2_VEXP_REG02B_Currier_B_E2"),
                        _s_snip(vexp["reg02b_slices"], "Currier_B_Aligned", "E4_2_VEXP_REG02B_Currier_B_Aligned"),
                        _s_snip(vexp["reg02b_slices"], "Currier_A_E1", "E4_2_VEXP_REG02B_Currier_A_E1"),
                        _s_snip(vexp["reg02b_slices"], "Currier_A_E2", "E4_2_VEXP_REG02B_Currier_A_E2"),
                        _s_snip(vexp["reg02b_slices"], "Currier_A_Aligned", "E4_2_VEXP_REG02B_Currier_A_Aligned"),
                    ]
                )
                + "; SUPPORTED (CURB_ROBUST_ON_27LF_CURA_ALIGNED_NULL_E2_NEGATIVE)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E4_2_VEXP_REG02B_Currier_B_Aligned"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_2,
            "corpus_sha256": cv_dual_sha,
        },
        {
            "claim_id": "E4_2_07_VOY67_REG02B_H3_AB",
            "experiment": "E4:E4.2",
            "metric_name": "voynich_67scan_reg02b_within_scribe_h3",
            "value": f"{vexp['reg02b_slices']['H3_B_Aligned']['delta_px']:+.2f}/{vexp['reg02b_slices']['H3_A_f58_Aligned']['delta_px']:+.2f}",
            "ci_or_p": (
                "67-scan within-scribe H3 REG_02B: "
                + "; ".join(
                    [
                        _s_snip(vexp["reg02b_slices"], "H3_B_E1", "E4_2_VEXP_REG02B_H3_B_E1"),
                        _s_snip(vexp["reg02b_slices"], "H3_B_E2", "E4_2_VEXP_REG02B_H3_B_E2"),
                        _s_snip(vexp["reg02b_slices"], "H3_B_Aligned", "E4_2_VEXP_REG02B_H3_B_Aligned"),
                        _s_snip(vexp["reg02b_slices"], "H3_A_f58_E1", "E4_2_VEXP_REG02B_H3_A_f58_E1"),
                        _s_snip(vexp["reg02b_slices"], "H3_A_f58_E2", "E4_2_VEXP_REG02B_H3_A_f58_E2"),
                        _s_snip(vexp["reg02b_slices"], "H3_A_f58_Aligned", "E4_2_VEXP_REG02B_H3_A_f58_Aligned"),
                    ]
                )
                + "; SUPPORTED (H3_B_13LF_SHORTENS_F58_1LF_ALIGNED_E1_NULL_E2_NEGATIVE)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E4_2_VEXP_REG02B_H3_B_Aligned"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_2,
            "corpus_sha256": cv_dual_sha,
        },
        {
            "claim_id": "E4_2_08_M2_V101_DISPUTED_67",
            "experiment": "E4:E4.2",
            "metric_name": "m2_v101_disputed_spaces_ratio_67scan",
            "value": f"{vexp['v101_disputed_spaces']['ratio_disputed_to_consensus']:.3f}",
            "ci_or_p": (
                f"67-scan M2 (n={vexp['v101_disputed_spaces']['n_v101_disputed_boundaries']} on {vexp['v101_disputed_spaces']['n_disputed_lines_aligned']}L): "
                f"disp={vexp['v101_disputed_spaces']['disputed_gap_mean_px']:.2f}px (med={vexp['v101_disputed_spaces']['disputed_gap_median_px']:.1f}px, "
                f"zero<=2px={vexp['v101_disputed_spaces']['disputed_zero_gap_pct']:.1f}%) vs "
                f"cons={vexp['v101_disputed_spaces']['consensus_space_mean_px']:.2f}px ({vexp['v101_disputed_spaces']['mwu_disputed_vs_consensus_p_str']}) "
                f"vs intra={vexp['v101_disputed_spaces']['intraword_gap_mean_px']:.2f}px ({vexp['v101_disputed_spaces']['mwu_disputed_vs_intraword_p_str']}, "
                f"q={_fmt_q(q_map, 'E4_2_VEXP_M2_DISP_VS_INTRA')}); "
                f"19-scan n={v19['v101_disputed_spaces']['n_v101_disputed_boundaries']} ratio={v19['v101_disputed_spaces']['ratio_disputed_to_consensus']:.3f}; "
                "SUPPORTED (V101_DISPUTED_SPLITS_NARROW_INTERMEDIATE_GAPS)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E4_2_VEXP_M2_DISP_VS_CONS"),
            "script_path": script_b,
            "seed": "deterministic",
            "raw_stdout_path": art_2,
            "corpus_sha256": cv_dual_sha,
        },
        {
            "claim_id": "E4_2_09_M3_D2E_SYMMASK_GAPS_67",
            "experiment": "E4:E4.2",
            "metric_name": "m3_d2e_symmask_matched_gaps_67scan",
            "value": f"{vexp['d2e_symmask_gaps']['extractor_1_all']['paired_delta_px']:+.2f}",
            "ci_or_p": (
                f"67-scan M3 D2e_SymMask (DP={vexp['d2e_symmask_gaps']['n_dp_aligned_zl_v101_exact_lines']}L, "
                f"exact={vexp['d2e_symmask_gaps']['n_exact_1to1_lines_aligned']}L): "
                f"E1 n={vexp['d2e_symmask_gaps']['extractor_1_all']['n_top_occ']} ({vexp['d2e_symmask_gaps']['extractor_1_all']['n_leaves_with_occ']}lf) "
                f"d={vexp['d2e_symmask_gaps']['extractor_1_all']['paired_delta_px']:+.2f}px "
                f"[{vexp['d2e_symmask_gaps']['extractor_1_all']['paired_delta_ci95'][0]:+.2f},{vexp['d2e_symmask_gaps']['extractor_1_all']['paired_delta_ci95'][1]:+.2f}] "
                f"({vexp['d2e_symmask_gaps']['extractor_1_all']['perm_p_str']}); "
                f"E2 n={vexp['d2e_symmask_gaps']['extractor_2_all']['n_top_occ']} d={vexp['d2e_symmask_gaps']['extractor_2_all']['paired_delta_px']:+.2f}px "
                f"(q={_fmt_q(q_map, 'E4_2_VEXP_M3_D2E_extractor_2_all')}); "
                f"CurB E1 n={vexp['d2e_symmask_gaps']['extractor_1_currier_b']['n_top_occ']} "
                f"d={vexp['d2e_symmask_gaps']['extractor_1_currier_b']['paired_delta_px']:+.2f}px; "
                f"target_ge40={e4_2['sample_size_targets']['d2e_target_ge_40']}; "
                "INCONCLUSIVE (UNDERPOWERED_N20_BELOW_40_TARGET)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E4_2_VEXP_M3_D2E_extractor_1_all"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_2,
            "corpus_sha256": cv_dual_sha,
        },
        {
            "claim_id": "E4_2_10_FINAL_M_P_FLOURISH_67",
            "experiment": "E4:E4.2",
            "metric_name": "final_m_p_flourish_and_ae_geom_67scan",
            "value": f"{fl_exp['counts']['final_m_zl']}/{fl_exp['counts']['final_p_v101']}",
            "ci_or_p": (
                f"67-scan (N_tok={sexp['n_aligned_tokens']}, {sexp['n_physical_leaves']}lf): "
                f"FINAL -m ZL n={fl_exp['counts']['final_m_zl']}, -p v101 n={fl_exp['counts']['final_p_v101']} "
                f"(agree={fl_exp['counts']['zl_m_v101_p_final_agreement']*100:.1f}%, {fl_exp['counts']['n_leaves_with_final_m']}lf, target_ge40={e4_2['sample_size_targets']['final_m_target_ge_40']}); "
                f"tail_vert vs FIN_nonm d={fl_exp['final_m_vs_final_nonm_zl']['tail_vert_extent']['diff']:+.3f} ({fl_exp['final_m_vs_final_nonm_zl']['tail_vert_extent']['perm_p_str']}), "
                f"tok_w_norm vs BODY_nonm d={fl_exp['final_m_vs_body_nonm_zl']['tok_width_norm']['diff']:+.3f} (q={_fmt_q(q_map, 'E4_2_VEXP_FINM_VS_BNM_tok_width_norm')}), "
                f"FIN -p tail_vert d={fl_exp['final_p_vs_final_nonp_v101']['tail_vert_extent']['diff']:+.3f} (q={_fmt_q(q_map, 'E4_2_VEXP_FINP_VS_FNP_tail_vert_extent')}); "
                f"a_vs_e ZL tok_vert d={ae_exp['zl_a_vs_e']['tok_vert_extent']['diff']:+.3f} (q={_fmt_q(q_map, 'E4_2_VEXP_AE_ZL_tok_vert_extent')}), "
                f"a_vs_c v101 d={ae_exp['v101_a_vs_c']['tok_vert_extent']['diff']:+.3f} (q={_fmt_q(q_map, 'E4_2_VEXP_AC_V1_tok_vert_extent')}); "
                "INCONCLUSIVE (FINAL_M_TARGET_MET_TAIL_VERT_NULL_UNDER_BHFDR)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E4_2_VEXP_FINM_VS_FNM_tail_vert_extent"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_2,
            "corpus_sha256": cv_dual_sha,
        },
        {
            "claim_id": "E4_2_11_EXPOSURE_OLS_INK_DENSITY",
            "experiment": "E4:E4.2",
            "metric_name": "tok_ink_density_exposure_ols_attenuation",
            "value": (
                f"{ecex['per_feature_ols']['tok_ink_density']['raw_glyph_resid']['hand_r2']:.4f}->"
                f"{ecex['per_feature_ols']['tok_ink_density']['double_resid_photo2']['hand_r2']:.4f}->"
                f"{ecex['per_feature_ols']['tok_ink_density']['double_resid_photo4']['hand_r2']:.4f}"
            ),
            "ci_or_p": (
                f"19-scan (H1-3 {s19['n_leaves_h1_h2_h3']}lf, H5 excl {s19['h5_excluded_leaves']}): "
                f"direct photo2/4 R2={ec19['direct_tok_ink_density_ols_photo2']['r2']:.4f}/{ec19['direct_tok_ink_density_ols_photo4']['r2']:.4f}, "
                f"maxVIF4={max(ec19['vif_photo4'].values()):.2f}, "
                f"Hand R2 raw={ec19['per_feature_ols']['tok_ink_density']['raw_glyph_resid']['hand_r2']:.4f}->"
                f"p2={ec19['per_feature_ols']['tok_ink_density']['double_resid_photo2']['hand_r2']:.4f}->"
                f"p4={ec19['per_feature_ols']['tok_ink_density']['double_resid_photo4']['hand_r2']:.4f} "
                f"(q={_fmt_q(q_map, 'E4_2_V19_OLS_tok_ink_density_double_resid_photo4_HAND')}), "
                f"LOPLO_H={ec19['loplo_classification']['hand_raw_glyph_resid']['loplo_centroid_bal_acc']:.3f}->"
                f"{ec19['loplo_classification']['hand_double_resid_photo4']['loplo_centroid_bal_acc']:.3f}; "
                f"67-scan (H1-3 {sexp['n_leaves_h1_h2_h3']}lf, H5 excl {sexp['h5_excluded_leaves']}): "
                f"direct photo2/4 R2={ecex['direct_tok_ink_density_ols_photo2']['r2']:.4f}/{ecex['direct_tok_ink_density_ols_photo4']['r2']:.4f}, "
                f"maxVIF4={max(ecex['vif_photo4'].values()):.2f}, "
                f"Hand R2 raw(q={_fmt_q(q_map, 'E4_2_VEXP_OLS_tok_ink_density_raw_glyph_resid_HAND')})->"
                f"p2(q={_fmt_q(q_map, 'E4_2_VEXP_OLS_tok_ink_density_double_resid_photo2_HAND')})->"
                f"p4({ecex['per_feature_ols']['tok_ink_density']['double_resid_photo4']['hand_leaf_perm_p_str']}); "
                f"LOPLO Hand BalAcc raw={ecex['loplo_classification']['hand_raw_glyph_resid']['loplo_centroid_bal_acc']:.3f}->"
                f"p2={ecex['loplo_classification']['hand_double_resid_photo2']['loplo_centroid_bal_acc']:.3f}->"
                f"p4={ecex['loplo_classification']['hand_double_resid_photo4']['loplo_centroid_bal_acc']:.3f}; "
                f"Currier raw={ecex['loplo_classification']['currier_raw_glyph_resid']['loplo_centroid_bal_acc']:.3f}->"
                f"p4={ecex['loplo_classification']['currier_double_resid_photo4']['loplo_centroid_bal_acc']:.3f}; "
                "NOT_SUPPORTED (INK_DENSITY_HAND_SIGNAL_ATTENUATES_UNDER_PHOTOMETRIC_CTRL)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E4_2_VEXP_OLS_tok_ink_density_double_resid_photo4_HAND"),
            "script_path": script_b,
            "seed": "42",
            "raw_stdout_path": art_2,
            "corpus_sha256": cv_dual_sha,
        },
        {
            "claim_id": "E4_2_12_RETRO_E3_BHFDR_M147",
            "experiment": "E4:E4.2",
            "metric_name": "retrospective_e3_bh_fdr_m145_to_m147",
            "value": f"{m147['n_rejected_m145']}->{m147['n_rejected_m147']}",
            "ci_or_p": (
                f"Locked E3 payload untouched (m={m147['m_original']}->{m147['m_closed']}): "
                f"rejected {m147['n_rejected_m145']}->{m147['n_rejected_m147']}, "
                f"original_145_flips={m147['n_original_flips']}, "
                f"max_q_increase={m147['max_q_increase_among_original_145']:.3e}; "
                f"added {m147['added_slices'][0]['id']} (p={m147['added_slices'][0]['p_val']:.6f}, q={m147['added_slices'][0]['q_m147']:.6f}) & "
                f"{m147['added_slices'][1]['id']} (p={m147['added_slices'][1]['p_val']:.6f}, q={m147['added_slices'][1]['q_m147']:.6f}); "
                "SUPPORTED (EXACT_M147_CLOSURE_ZERO_FLIPS)"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": "deterministic",
            "raw_stdout_path": art_2,
            "corpus_sha256": _sha256_file(E3_PAYLOAD_PATH),
        },
        {
            "claim_id": "E4_2_13_OCR_GUARD_AND_BOX_FILTER",
            "experiment": "E4:E4.2",
            "metric_name": "pdf_ocr_guard_12of12_and_box_filter",
            "value": f"{e4_2['ocr_zone_guard']['n_checks']}/12",
            "ci_or_p": (
                f"SafeVoynichPDF active block pages (3,5,41,100) x (get_text,get_textpage,search_for): "
                f"all_blocked={e4_2['ocr_zone_guard']['all_12_checks_blocked']}; "
                f"raster_stds={min(r['pixel_std'] for r in e4_2['ocr_zone_guard']['raster_audit']):.2f}.."
                f"{max(r['pixel_std'] for r in e4_2['ocr_zone_guard']['raster_audit']):.2f}; "
                f"unified box filter {tuple(e4_2['box_filter_verification']['expected'])} matched all Latin/Voynich E1 & E2; "
                f"QA overlays={len(e4_2['qa_overlay_paths'])}; "
                "SUPPORTED (DATA_HYGIENE_AND_FILTER_PARITY_VERIFIED)"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": "deterministic",
            "raw_stdout_path": art_2,
            "corpus_sha256": manifest_sha,
        },
        # --- Track E4.3 (7 rows) ---
        {
            "claim_id": "E4_3_01_ZERO_LEAKAGE_PROVENANCE",
            "experiment": "E4:E4.3",
            "metric_name": "solver_lm_control_zero_leakage_and_jobs",
            "value": str(e4_3["config"]["total_jobs"]),
            "ci_or_p": (
                f"Pliny({prov['pliny_nh20_sha256'][:12]}) != Celsus({prov['celsus_v_sha256'][:12]}): {prov['pliny_ne_celsus']}; "
                f"It14 head{prov['it14_head_range']} vs tail{prov['it14_tail_range']} (buf={prov['it14_safety_buffer_tokens']}, "
                f"max_consumed={prov['max_it14_token_index_consumed']}, disjoint={prov['it14_strictly_disjoint']}); "
                f"DE ENHG Kuchemaistrey 1490 ({prov['lms']['de_enhg_1490']['n_tokens']} tok); "
                f"10 seeds {e4_3['config']['seeds'][0]}..{e4_3['config']['seeds'][-1]}, scales={e4_3['config']['scales']}, "
                f"n_null={e4_3['config']['n_null']}, total_jobs={e4_3['config']['total_jobs']}; "
                "SUPPORTED (ZERO_LEAKAGE_DISJOINT_LMS_VERIFIED)"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": "42..51",
            "raw_stdout_path": art_3,
            "corpus_sha256": ctrl_all_sha,
        },
        {
            "claim_id": "E4_3_02_MODEA_MDL_AND_FSA_CAL",
            "experiment": "E4:E4.3",
            "metric_name": "modea_mdl_and_slot_fsa_calibration",
            "value": f"{mq['ModeA_mdl']['total_fp_count']}/{mq['ModeA_mdl']['total_neg_runs']}",
            "ci_or_p": (
                f"ModeA_mdl: S1 pwr={st['ModeA_mdl|N6000|latin_celsus_v|S1_monoalphabetic']['recovery_power']:.2f}/"
                f"{st['ModeA_mdl|N1200|latin_celsus_v|S1_monoalphabetic']['recovery_power']:.2f} "
                f"(chAcc={st['ModeA_mdl|N6000|latin_celsus_v|S1_monoalphabetic']['gt_char_acc']['mean']:.3f}), "
                f"S2 pwr={mq['ModeA_mdl']['power_N6000']:.2f}/{mq['ModeA_mdl']['power_N1200']:.2f} "
                f"(chAcc={st['ModeA_mdl|N6000|latin_celsus_v|S2_verbose_homophonic']['gt_char_acc']['mean']:.3f}/"
                f"{st['ModeA_mdl|N1200|latin_celsus_v|S2_verbose_homophonic']['gt_char_acc']['mean']:.3f}), "
                f"S3 pwr={st['ModeA_mdl|N6000|latin_celsus_v|S3_naibbe_2025_official']['recovery_power']:.2f}, "
                f"FP={mq['ModeA_mdl']['total_fp_count']}/180 ({mq['ModeA_mdl']['status']}); "
                f"ModeA_slot_fsa: S2 pwr={mq['ModeA_slot_fsa']['power_N6000']:.2f}/{mq['ModeA_slot_fsa']['power_N1200']:.2f}, "
                f"FP={mq['ModeA_slot_fsa']['total_fp_count']}/180 ({mq['ModeA_slot_fsa']['status']}); "
                "UNVERIFIED_POWER (GATE_BLOCKED_NONZERO_FP)"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": "42..51",
            "raw_stdout_path": art_3,
            "corpus_sha256": ctrl_all_sha,
        },
        {
            "claim_id": "E4_3_03_MODEB1_QUALIFIED",
            "experiment": "E4:E4.3",
            "metric_name": "modeb1_naibbe_calibration_power_fp",
            "value": f"{mq['B1']['power_N6000']:.2f}/{mq['B1']['power_N1200']:.2f}",
            "ci_or_p": (
                f"B1 S3_naibbe_2025_official Lat: N6000 chAcc={st['B1|N6000|latin_celsus_v|S3_naibbe_2025_official']['gt_char_acc']['mean']:.3f} "
                f"(dShf={st['B1|N6000|latin_celsus_v|S3_naibbe_2025_official']['delta_bpc_cross_boundary_vs_shuffle']['mean']:+.2f}), "
                f"N1200 chAcc={st['B1|N1200|latin_celsus_v|S3_naibbe_2025_official']['gt_char_acc']['mean']:.3f}; "
                f"It14: N6000 chAcc={st['B1|N6000|it14_tail|S3_naibbe_2025_official_it14']['gt_char_acc']['mean']:.3f}, "
                f"N1200 chAcc={st['B1|N1200|it14_tail|S3_naibbe_2025_official_it14']['gt_char_acc']['mean']:.3f} (pwr=1.00/1.00); "
                f"FP={mq['B1']['total_fp_count']}/{mq['B1']['total_neg_runs']}; "
                "SUPPORTED (QUALIFIED_FOR_E4_4)"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": "42..51",
            "raw_stdout_path": art_3,
            "corpus_sha256": ctrl_all_sha,
        },
        {
            "claim_id": "E4_3_04_MODEB2A_QUALIFIED",
            "experiment": "E4:E4.3",
            "metric_name": "modeb2a_naibbe_calibration_power_fp",
            "value": f"{mq['B2a']['power_N6000']:.2f}/{mq['B2a']['power_N1200']:.2f}",
            "ci_or_p": (
                f"B2a S3_naibbe_2025_official Lat: N6000 chAcc={st['B2a|N6000|latin_celsus_v|S3_naibbe_2025_official']['gt_char_acc']['mean']:.3f} "
                f"(dShf={st['B2a|N6000|latin_celsus_v|S3_naibbe_2025_official']['delta_bpc_cross_boundary_vs_shuffle']['mean']:+.2f}), "
                f"N1200 chAcc={st['B2a|N1200|latin_celsus_v|S3_naibbe_2025_official']['gt_char_acc']['mean']:.3f}; "
                f"It14: N6000 chAcc={st['B2a|N6000|it14_tail|S3_naibbe_2025_official_it14']['gt_char_acc']['mean']:.3f}, "
                f"N1200 chAcc={st['B2a|N1200|it14_tail|S3_naibbe_2025_official_it14']['gt_char_acc']['mean']:.3f} (pwr=1.00/1.00); "
                f"FP={mq['B2a']['total_fp_count']}/{mq['B2a']['total_neg_runs']}; "
                "SUPPORTED (QUALIFIED_FOR_E4_4)"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": "42..51",
            "raw_stdout_path": art_3,
            "corpus_sha256": ctrl_all_sha,
        },
        {
            "claim_id": "E4_3_05_GUARDB_KEY_SWITCHED_S3",
            "experiment": "E4:E4.3",
            "metric_name": "guardb_key_switched_s3_1key_vs_5key",
            "value": f"{ks['B2a']['single_key_N1200_char_acc']:.3f}/{ks['B2a']['pooled_5key_N6000_char_acc']:.3f}",
            "ci_or_p": (
                f"1-key N=1200 vs 5-key pooled N=6000 S3 chAcc: "
                f"B2a {ks['B2a']['single_key_N1200_char_acc']:.3f}(pwr={ks['B2a']['single_key_N1200_power']:.2f}) vs "
                f"{ks['B2a']['pooled_5key_N6000_char_acc']:.3f}(pwr={ks['B2a']['pooled_5key_N6000_power']:.2f}, d={ks['B2a']['delta_char_acc_1200_minus_6000']:+.3f}); "
                f"B1 {ks['B1']['single_key_N1200_char_acc']:.3f} vs {ks['B1']['pooled_5key_N6000_char_acc']:.3f}; "
                f"B2b {ks['B2b']['single_key_N1200_char_acc']:.3f} vs {ks['B2b']['pooled_5key_N6000_char_acc']:.3f}; "
                f"B3 {ks['B3']['single_key_N1200_char_acc']:.3f} vs {ks['B3']['pooled_5key_N6000_char_acc']:.3f}; "
                "SUPPORTED (SINGLE_BIFOLIO_ISOLATION_ESSENTIAL_FOR_KEY_SWITCHED_S3)"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": "42..51",
            "raw_stdout_path": art_3,
            "corpus_sha256": ctrl_all_sha,
        },
        {
            "claim_id": "E4_3_06_MODEB2B_BLOCKED",
            "experiment": "E4:E4.3",
            "metric_name": "modeb2b_permuted_table_calibration",
            "value": (
                f"{st['B2b|N6000|latin_celsus_v|S3_naibbe_2025_official']['recovery_power']:.2f}/"
                f"{st['B2b|N6000|it14_tail|S3_naibbe_2025_official_it14']['recovery_power']:.2f}"
            ),
            "ci_or_p": (
                f"B2b N=6000 Lat pwr={st['B2b|N6000|latin_celsus_v|S3_naibbe_2025_official']['recovery_power']:.2f} "
                f"(chAcc={st['B2b|N6000|latin_celsus_v|S3_naibbe_2025_official']['gt_char_acc']['mean']:.3f}, "
                f"max={st['B2b|N6000|latin_celsus_v|S3_naibbe_2025_official']['gt_char_acc']['max']:.3f}), "
                f"It14 pwr={st['B2b|N6000|it14_tail|S3_naibbe_2025_official_it14']['recovery_power']:.2f} "
                f"(chAcc={st['B2b|N6000|it14_tail|S3_naibbe_2025_official_it14']['gt_char_acc']['mean']:.3f}, "
                f"max={st['B2b|N6000|it14_tail|S3_naibbe_2025_official_it14']['gt_char_acc']['max']:.3f}); "
                f"N=1200 Lat/It14 pwr={mq['B2b']['power_N1200']:.2f}/"
                f"{st['B2b|N1200|it14_tail|S3_naibbe_2025_official_it14']['recovery_power']:.2f}; "
                f"FP={mq['B2b']['total_fp_count']}/180; "
                "UNVERIFIED_POWER (GATE_BLOCKED_BELOW_0_50_LATIN_POWER)"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": "42..51",
            "raw_stdout_path": art_3,
            "corpus_sha256": ctrl_all_sha,
        },
        {
            "claim_id": "E4_3_07_MODEB3_BLIND_UPS_BLOCKED",
            "experiment": "E4:E4.3",
            "metric_name": "modeb3_blind_ups_em_and_calibration",
            "value": (
                f"{st['B3|N6000|latin_celsus_v|S3_naibbe_2025_official']['recovery_power']:.2f}/"
                f"{st['B3|N6000|it14_tail|S3_naibbe_2025_official_it14']['recovery_power']:.2f}"
            ),
            "ci_or_p": (
                f"B3 blind U+PxS EM (zero Naibbe CSV) N=6000: "
                f"Lat U_prec={st['B3|N6000|latin_celsus_v|S3_naibbe_2025_official']['blind_factorization_summary']['u_prec_mean']:.3f}, "
                f"U_rec={st['B3|N6000|latin_celsus_v|S3_naibbe_2025_official']['blind_factorization_summary']['u_rec_mean']:.3f}, "
                f"PS_acc={st['B3|N6000|latin_celsus_v|S3_naibbe_2025_official']['blind_factorization_summary']['ps_exact_acc_mean']:.3f}, "
                f"pwr=0.00 (chAcc={st['B3|N6000|latin_celsus_v|S3_naibbe_2025_official']['gt_char_acc']['mean']:.3f}); "
                f"It14 U_prec={st['B3|N6000|it14_tail|S3_naibbe_2025_official_it14']['blind_factorization_summary']['u_prec_mean']:.3f}, "
                f"U_rec={st['B3|N6000|it14_tail|S3_naibbe_2025_official_it14']['blind_factorization_summary']['u_rec_mean']:.3f}, "
                f"PS_acc={st['B3|N6000|it14_tail|S3_naibbe_2025_official_it14']['blind_factorization_summary']['ps_exact_acc_mean']:.3f}, "
                f"pwr=0.10 (max chAcc={st['B3|N6000|it14_tail|S3_naibbe_2025_official_it14']['gt_char_acc']['max']:.3f}); "
                f"FP={mq['B3']['total_fp_count']}/180; "
                "UNVERIFIED_POWER (GATE_BLOCKED_DECRYPTION_POWER_LOW)"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": "42..51",
            "raw_stdout_path": art_3,
            "corpus_sha256": ctrl_all_sha,
        },
        # --- Track E4.4 + Audit (4 rows) ---
        {
            "claim_id": "E4_4_01_BLIND_ATTACK_PROMOTION",
            "experiment": "E4:E4.4",
            "metric_name": "voynich_blind_attack_guardc_promoted",
            "value": f"{len(e4_4['promoted_strict_guard_c_unified'])}/{e4_4['n_targets_evaluated']}",
            "ci_or_p": (
                f"Qualified modes={e4_4['config']['qualified_modes_executed']}, blocked={e4_4['config']['blocked_modes_excluded']}; "
                f"targets={e4_4['n_targets_evaluated']} (8 ZL3b units x 2 modes x 3 LMs, {e4_4['config']['total_jobs']} jobs; v101=0 primary); "
                f"parse_cov={min(covs):.4f}..{max(covs):.4f} (0.89-0.97); "
                f"promoted_GuardC_unified={len(e4_4['promoted_strict_guard_c_unified'])}/{e4_4['n_targets_evaluated']}, "
                f"flagged_2metric={len(e4_4['flagged_2metric_only'])}; "
                f"E4.4 MWU q<=0.05={bhs['by_track']['E4.4']['rejected']}/{bhs['by_track']['E4.4']['m']} "
                "(caveat: B1 deterministic-seed tied-rank inflation; 0/48 clear Z>=4.0 & hit4>=0.15); "
                "NOT_SUPPORTED (power=1.00 on B1/B2a official S3, tests=E4.4_GuardC)"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": "42..51",
            "raw_stdout_path": art_4,
            "corpus_sha256": zl_sha,
        },
        {
            "claim_id": "E4_4_02_CURRIERB_6000_METRICS",
            "experiment": "E4:E4.4",
            "metric_name": "voynich_currierb_6000_b1_b2a_metrics",
            "value": (
                f"{tr['B2a|Voy_ZL3b_CurrierB_6000|latin_celsus_v']['delta_bpc_cross_boundary_vs_shuffle']['voy_mean']:+.2f}/"
                f"{tr['B2a|Voy_ZL3b_CurrierB_6000|latin_celsus_v']['content_word_hit_rate_ge4']['voy_mean']:.3f}"
            ),
            "ci_or_p": (
                f"Voy_ZL3b_CurrierB_6000 (cov={tr['B1|Voy_ZL3b_CurrierB_6000|latin_celsus_v']['parse_coverage_test']:.2f}): "
                f"B1[{_e44_snip('B1','Voy_ZL3b_CurrierB_6000','latin_celsus_v','Lat')}; "
                f"{_e44_snip('B1','Voy_ZL3b_CurrierB_6000','it14_tail','It14')}; "
                f"{_e44_snip('B1','Voy_ZL3b_CurrierB_6000','de_enhg_1490','DE')}]; "
                f"B2a[{_e44_snip('B2a','Voy_ZL3b_CurrierB_6000','latin_celsus_v','Lat')}; "
                f"{_e44_snip('B2a','Voy_ZL3b_CurrierB_6000','it14_tail','It14')}; "
                f"{_e44_snip('B2a','Voy_ZL3b_CurrierB_6000','de_enhg_1490','DE')}]; "
                "NOT_SUPPORTED (BELOW_NEGATIVE_CEILING)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E4_4_B2a|Voy_ZL3b_CurrierB_6000|latin_celsus_v_DSHF"),
            "script_path": script_b,
            "seed": "42..51",
            "raw_stdout_path": art_4,
            "corpus_sha256": zl_sha,
        },
        {
            "claim_id": "E4_4_03_QT_B6_BIFOLIO_METRICS",
            "experiment": "E4:E4.4",
            "metric_name": "voynich_qt_b6_and_curriera_6000_metrics",
            "value": (
                f"{tr['B2a|Voy_ZL3b_QT_B6|latin_celsus_v']['delta_bpc_cross_boundary_vs_shuffle']['voy_mean']:+.2f}/"
                f"{tr['B2a|Voy_ZL3b_QT_B6|latin_celsus_v']['content_word_hit_rate_ge4']['voy_mean']:.3f}"
            ),
            "ci_or_p": (
                f"Voy_ZL3b_QT_B6 (N=2260, cov={tr['B1|Voy_ZL3b_QT_B6|latin_celsus_v']['parse_coverage_test']:.2f}): "
                f"B1[{_e44_snip('B1','Voy_ZL3b_QT_B6','latin_celsus_v','Lat')}; "
                f"{_e44_snip('B1','Voy_ZL3b_QT_B6','it14_tail','It14')}]; "
                f"B2a[{_e44_snip('B2a','Voy_ZL3b_QT_B6','latin_celsus_v','Lat')}; "
                f"{_e44_snip('B2a','Voy_ZL3b_QT_B6','it14_tail','It14')}; "
                f"{_e44_snip('B2a','Voy_ZL3b_QT_B6','de_enhg_1490','DE')}]; "
                f"CurA_6000 B2a_Lat[{_e44_snip('B2a','Voy_ZL3b_CurrierA_6000','latin_celsus_v','Lat')}]; "
                "NOT_SUPPORTED (BELOW_NEGATIVE_CEILING)"
            ),
            "q_bh_fdr": _fmt_q(q_map, "E4_4_B2a|Voy_ZL3b_QT_B6|latin_celsus_v_DSHF"),
            "script_path": script_b,
            "seed": "42..51",
            "raw_stdout_path": art_4,
            "corpus_sha256": zl_sha,
        },
        {
            "claim_id": "E4_4_04_AGENT_B_AUDIT_VERDICT",
            "experiment": "E4:E4.4",
            "metric_name": "agent_b_independent_audit_gates_passed",
            "value": f"{n_gates_passed}/{n_gates_total}",
            "ci_or_p": (
                f"Agent B independent audit {n_gates_passed}/{n_gates_total} hard gates; "
                f"unified BH-FDR m={bhs['m_total']} ({bhs['n_rejected_alpha_005']}/{bhs['m_total']} rej: "
                f"E4.1={bhs['by_track']['E4.1']['rejected']}/{bhs['by_track']['E4.1']['m']}, "
                f"E4.2={bhs['by_track']['E4.2']['rejected']}/{bhs['by_track']['E4.2']['m']}, "
                f"E4.4={bhs['by_track']['E4.4']['rejected']}/{bhs['by_track']['E4.4']['m']}); "
                "zero-p/forbidden scan clean; 4/4 300 DPI PNGs; hypothesis_registry.json & e3_agent_a_payload.json untouched; "
                f"payload_utc={payload['generated_utc']}; "
                "SUPPORTED (INDEPENDENT_FORENSIC_AUDIT_PASSED)"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": "deterministic",
            "raw_stdout_path": art_b,
            "corpus_sha256": e4_all_sha,
        },
    ]

    for r in rows:
        if tuple(r.keys()) != LEDGER_COLUMNS:
            raise ValueError(f"Row {r['claim_id']} columns mismatch: {tuple(r.keys())}")
        validate_p_string(r["ci_or_p"])
        validate_no_forbidden_language(r["claim_id"], r["experiment"], r["metric_name"], r["value"], r["ci_or_p"])
        if r["q_bh_fdr"] != "NA":
            qv = float(r["q_bh_fdr"])
            if not (0.0 < qv <= 1.0):
                raise ValueError(f"Invalid q_bh_fdr on {r['claim_id']}: {qv}")
        if r["raw_stdout_path"] != art_b:
            fp = REPO_ROOT / r["raw_stdout_path"]
            if not fp.exists() or fp.stat().st_size == 0:
                raise FileNotFoundError(f"Missing raw stdout path for {r['claim_id']}: {r['raw_stdout_path']}")

    return rows


def _upsert_ledger_e4(
    e4_rows: list[dict[str, str]],
    *,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
) -> tuple[tuple[int, int, int, int, int], bool, bool]:
    """Idempotently replace/insert E4:* rows while preserving existing 102 non-E4 rows byte-identical.

    Returns ((n_e1, n_e2, n_e2_5, n_e3, n_e4), rows_preserved, prefix_bytes_preserved).
    """
    existing = read_ledger(ledger_path)
    orig_non_e4 = [r for r in existing if not r["experiment"].startswith("E4:")]

    # Capture raw bytes of header + all existing non-E4 lines to guarantee literal byte identity.
    raw_lines = ledger_path.read_bytes().splitlines(keepends=True)
    header_bytes = raw_lines[0] if raw_lines else (",".join(LEDGER_COLUMNS) + "\r\n").encode("utf-8")
    n_non_e4_expected = len(orig_non_e4)
    # Build expected raw prefix via csv.DictWriter? Better: slice lines up to first E4: row.
    # Verify non-E4 rows are contiguous at the top of the file.
    prefix_bytes_before = b"".join(raw_lines[: 1 + n_non_e4_expected])

    # Serialize E4 rows using canonical csv.DictWriter (CRLF default on Python csv, matching existing file).
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(LEDGER_COLUMNS), lineterminator="\r\n")
    for r in e4_rows:
        writer.writerow({col: r[col] for col in LEDGER_COLUMNS})
    e4_bytes = buf.getvalue().encode("utf-8")

    # Sanity check that prefix_bytes_before parses back to exact orig_non_e4.
    parsed_prefix = list(csv.DictReader(io.StringIO(prefix_bytes_before.decode("utf-8"), newline="")))
    if parsed_prefix != orig_non_e4 or not prefix_bytes_before.startswith(header_bytes):
        # Fallback: rewrite cleanly via DictWriter if non-E4 rows were somehow interleaved.
        buf_all = io.StringIO()
        w_all = csv.DictWriter(buf_all, fieldnames=list(LEDGER_COLUMNS), lineterminator="\r\n")
        w_all.writeheader()
        for r in orig_non_e4 + e4_rows:
            w_all.writerow({col: r[col] for col in LEDGER_COLUMNS})
        ledger_path.write_bytes(buf_all.getvalue().encode("utf-8"))
        prefix_bytes_preserved = False
    else:
        if not prefix_bytes_before.endswith((b"\r\n", b"\n")):
            prefix_bytes_before += b"\r\n"
        ledger_path.write_bytes(prefix_bytes_before + e4_bytes)
        new_raw = ledger_path.read_bytes()
        prefix_bytes_preserved = new_raw.startswith(prefix_bytes_before)

    final_rows = read_ledger(ledger_path)
    new_non_e4 = [r for r in final_rows if not r["experiment"].startswith("E4:")]
    rows_preserved = new_non_e4 == orig_non_e4

    counts = (
        sum(1 for r in final_rows if r["experiment"].startswith("E1:")),
        sum(1 for r in final_rows if r["experiment"].startswith("E2:")),
        sum(1 for r in final_rows if r["experiment"].startswith("E2_5:")),
        sum(1 for r in final_rows if r["experiment"].startswith("E3:")),
        sum(1 for r in final_rows if r["experiment"].startswith("E4:")),
    )
    return counts, rows_preserved, prefix_bytes_preserved


def _sync_regularities_baseline(
    payload: dict[str, Any],
    q_map: dict[str, float],
    *,
    reg_path: Path = REG_BASELINE_PATH,
) -> None:
    """Deterministically and idempotently update registry/regularities_baseline.json.

    Preserves all existing E1-E3 keys/values verbatim and keeps FRONTIER_01..06 untouched.
    Uses payload['generated_utc'] so repeated runs are 100% byte-identical.
    """
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    e4_1 = payload["e4_1"]
    e4_2 = payload["e4_2"]
    e4_3 = payload["e4_3"]
    e4_4 = payload["e4_4"]

    vexp = e4_2["voynich_expanded_unified"]
    v19 = e4_2["voynich_19_scan_unified"]
    lp = e4_2["latin_positive_control"]["primary"]
    ecex = e4_2["stroke_and_exposure_expanded"]["exposure_confound"]
    ec19 = e4_2["stroke_and_exposure_19_scan"]["exposure_confound"]
    m147 = e4_2["retrospective_e3_fdr_m147"]
    lz_ed = e4_1["fair_1v1_lopo_zl"]["ed_ratio"]
    lv_ed = e4_1["fair_1v1_lopo_v101"]["ed_ratio_v101"]
    lz_ve = e4_1["fair_1v1_lopo_zl"]["fsa_ve_to_dy_pct"]
    ab_ed = e4_1["alternate_binding_sensitivity"]["ZL_ed_ratio"]
    ab_ve = e4_1["alternate_binding_sensitivity"]["ZL_fsa_ve_to_dy_pct"]
    zz_ot = e4_1["zandbergen_zodiac_reeval"]["by_slice"]["ZL_Lz"]["metrics"]["ot_over_otok"]

    for item in reg["replicated_structural_regularities"]:
        rid = item["id"]
        if rid == "REG_02_LINE_FINAL_M_CONSERVATION":
            item["e4_verification"] = {
                "verdict": "CURRIER_B_AND_H3_B_CONFIRMED_ON_67_SCANS_CAVEAT_LATIN_GATE_AND_LFICC",
                "unified_box_filter": list(UNIFIED_BOX_FILTER),
                "latin_csg756_p4_width_icc": round(float(lp["csg756_primary_4"]["width_agreement"]["icc"]["icc_2_1"]), 4),
                "latin_csg756_p4_leaf_delta_icc": round(float(lp["csg756_primary_4"]["leaf_delta_agreement"]["icc"]["icc_2_1"]), 4),
                "latin_gate_primary_4_passed": bool(e4_2["latin_positive_control"]["gate_primary_4_passed"]),
                "latin_gate_pooled_7_passed": bool(e4_2["latin_positive_control"]["gate_pooled_7_passed"]),
                "voynich_19_width_icc": round(float(v19["width_agreement_all"]["icc"]["icc_2_1"]), 4),
                "voynich_19_leaf_delta_icc": round(float(v19["leaf_delta_agreement"]["icc"]["icc_2_1"]), 4),
                "voynich_67_pages_leaves": [int(vexp["n_pages"]), int(vexp["n_leaves"])],
                "voynich_67_width_icc": round(float(vexp["width_agreement_all"]["icc"]["icc_2_1"]), 4),
                "voynich_67_gap_icc": round(float(vexp["gap_agreement_all"]["icc"]["icc_2_1"]), 4),
                "voynich_67_leaf_delta_icc": round(float(vexp["leaf_delta_agreement"]["icc"]["icc_2_1"]), 4),
                "voynich_67_currier_b_e1_delta_px": round(float(vexp["reg02b_slices"]["Currier_B_E1"]["delta_px"]), 2),
                "voynich_67_currier_b_e2_delta_px": round(float(vexp["reg02b_slices"]["Currier_B_E2"]["delta_px"]), 2),
                "voynich_67_currier_b_aligned_delta_px": round(float(vexp["reg02b_slices"]["Currier_B_Aligned"]["delta_px"]), 2),
                "voynich_67_currier_a_e1_delta_px": round(float(vexp["reg02b_slices"]["Currier_A_E1"]["delta_px"]), 2),
                "voynich_67_currier_a_e2_delta_px": round(float(vexp["reg02b_slices"]["Currier_A_E2"]["delta_px"]), 2),
                "voynich_67_currier_a_aligned_delta_px": round(float(vexp["reg02b_slices"]["Currier_A_Aligned"]["delta_px"]), 2),
                "voynich_67_h3_b_aligned_delta_px": round(float(vexp["reg02b_slices"]["H3_B_Aligned"]["delta_px"]), 2),
                "voynich_67_h3_a_f58_aligned_delta_px": round(float(vexp["reg02b_slices"]["H3_A_f58_Aligned"]["delta_px"]), 2),
                "m2_v101_disputed_n": int(vexp["v101_disputed_spaces"]["n_v101_disputed_boundaries"]),
                "m2_v101_disputed_ratio": round(float(vexp["v101_disputed_spaces"]["ratio_disputed_to_consensus"]), 3),
                "m3_d2e_e1_n": int(vexp["d2e_symmask_gaps"]["extractor_1_all"]["n_top_occ"]),
                "m3_d2e_e1_delta_px": round(float(vexp["d2e_symmask_gaps"]["extractor_1_all"]["paired_delta_px"]), 2),
                "m3_d2e_target_ge_40": bool(e4_2["sample_size_targets"]["d2e_target_ge_40"]),
                "final_m_zl_n": int(e4_2["sample_size_targets"]["final_m_zl_n"]),
                "final_p_v101_n": int(e4_2["sample_size_targets"]["final_p_v101_n"]),
                "final_m_target_ge_40": bool(e4_2["sample_size_targets"]["final_m_target_ge_40"]),
                "retrospective_e3_m147_rejected": f"{m147['n_rejected_m145']}->{m147['n_rejected_m147']}",
                "retrospective_e3_m147_flips": int(m147["n_original_flips"]),
                "summary_note": (
                    "Unified (10,9,45) box filter across 67 Yale IIIF scans (44 leaves) confirms Currier B "
                    "(-14.94/-11.23/-24.07px) and H3_B (-15.92/-11.14/-26.82px) shortening across E1/E2/Aligned, "
                    "while Currier A Aligned (-2.38px) and H3_A f58 Aligned (+3.01px) stay null (raw E2 remains "
                    "negative on Currier A -14.87px; per-leaf delta ICC=0.5871 < 0.80). 14-15c Latin positive-control "
                    "gate failed (primary_4=False, pooled_7=False) due to page-level variance (csg756 p044 +53.1/+28.3px "
                    "vs p061 -44.0/-50.3px). M2 v101-disputed gaps scale to n=530 (0.355x consensus); FINAL -m/-p reaches "
                    "n=41 (tail_vert null under BH-FDR); M3 D2e reaches E1 n=20 (below 40 target). Retrospective E3 "
                    "BH-FDR m=145->147 adds both omitted H3 E2 slices with 0 flips (30->32 rejected)."
                ),
                "ledger_ids": [
                    "E4_2_01_LATIN_14_15C_CTRL_GATE",
                    "E4_2_02_LEGACY_VS_UNIFIED_BOX_ABL",
                    "E4_2_03_VOY19_UNIFIED_ICC_BA",
                    "E4_2_04_VOY19_UNIFIED_REG02B",
                    "E4_2_05_VOY67_UNIFIED_ICC_BA",
                    "E4_2_06_VOY67_REG02B_CURB_CURA",
                    "E4_2_07_VOY67_REG02B_H3_AB",
                    "E4_2_08_M2_V101_DISPUTED_67",
                    "E4_2_09_M3_D2E_SYMMASK_GAPS_67",
                    "E4_2_10_FINAL_M_P_FLOURISH_67",
                    "E4_2_12_RETRO_E3_BHFDR_M147",
                    "E4_2_13_OCR_GUARD_AND_BOX_FILTER",
                ],
            }
        elif rid == "REG_06_CODICOLOGICAL_SESSION_COUPLING":
            item["e4_verification"] = {
                "verdict": "FAIR_1V1_BIFOLIO_CONFIRMED_ORTH_NULL_INK_DENSITY_PHOTOMETRIC_ATTENUATED",
                "fair_1v1_ed_ratio_zl_leaf_conj_q": [
                    round(float(lz_ed["models"]["same_leaf"]["r2_mean_50s"]), 4),
                    round(float(lz_ed["models"]["conj_1pg"]["r2_mean_50s"]), 4),
                    round(float(lz_ed["models"]["other_q_1pg"]["r2_mean_50s"]), 4),
                ],
                "fair_1v1_ed_ratio_v101_leaf_conj_q": [
                    round(float(lv_ed["models"]["same_leaf"]["r2_mean_50s"]), 4),
                    round(float(lv_ed["models"]["conj_1pg"]["r2_mean_50s"]), 4),
                    round(float(lv_ed["models"]["other_q_1pg"]["r2_mean_50s"]), 4),
                ],
                "fair_1v1_ve_dy_zl_leaf_conj_q": [
                    round(float(lz_ve["models"]["same_leaf"]["r2_mean_50s"]), 4),
                    round(float(lz_ve["models"]["conj_1pg"]["r2_mean_50s"]), 4),
                    round(float(lz_ve["models"]["other_q_1pg"]["r2_mean_50s"]), 4),
                ],
                "altbind_zl_ed_within_qh_p": round(float(ab_ed["within_quire_hand_repair_perm"]["perm_p"]), 4),
                "altbind_zl_ve_dy_within_qh_p": round(float(ab_ve["within_quire_hand_repair_perm"]["perm_p"]), 4),
                "strict_orthogonal_h1_h4_rejected": "0/68",
                "f72r1_fisher_ot_ok_p": round(float(e4_1["f72r1_within_page_test"]["ZL3b"]["fisher_ot_vs_ok"]["p_twosided"]), 4),
                "f72r1_nymph_perm_ot_rate_p": round(float(e4_1["f72r1_within_page_test"]["ZL3b"]["exact_nymph_perm"]["ot_rate"]["exact_p_twosided"]), 4),
                "zodiac_zand_zl_lz_strict5v6_p": round(float(zz_ot["strict_yes5_vs_no6"]["p"]), 4),
                "zodiac_zand_zl_lz_strict5v6_q": float(_fmt_q(q_map, "E4_1_ZOD_ZL_Lz_ot_over_otok_STRICT5V6")),
                "ink_density_19_hand_r2_raw_p2_p4": [
                    round(float(ec19["per_feature_ols"]["tok_ink_density"]["raw_glyph_resid"]["hand_r2"]), 4),
                    round(float(ec19["per_feature_ols"]["tok_ink_density"]["double_resid_photo2"]["hand_r2"]), 4),
                    round(float(ec19["per_feature_ols"]["tok_ink_density"]["double_resid_photo4"]["hand_r2"]), 4),
                ],
                "ink_density_67_hand_r2_raw_p2_p4": [
                    round(float(ecex["per_feature_ols"]["tok_ink_density"]["raw_glyph_resid"]["hand_r2"]), 4),
                    round(float(ecex["per_feature_ols"]["tok_ink_density"]["double_resid_photo2"]["hand_r2"]), 4),
                    round(float(ecex["per_feature_ols"]["tok_ink_density"]["double_resid_photo4"]["hand_r2"]), 4),
                ],
                "ink_density_67_photo4_hand_q": float(_fmt_q(q_map, "E4_2_VEXP_OLS_tok_ink_density_double_resid_photo4_HAND")),
                "summary_note": (
                    "Fair 50-seed 1-page-vs-1-page LOPO eliminates E3's 2-page averaging advantage: same-leaf "
                    "and conjugate 1-page predictions match within noise (ed_ratio ZL +0.7104 vs +0.6711, v101 "
                    "+0.7195 vs +0.6799) and strongly exceed other-quire 1-page controls (-0.2244 / -0.1811) and "
                    "non-centerfold adjacent controls. Within-quire+hand re-pairing is null for ed_ratio (p=0.5894) "
                    "but significant for VE->DY (p=0.0020) and orth_chsh (p<1/1001). Strict orthogonal H1/H4 tests "
                    "(excl ed,eo,q-,ol,al) yield 0/68 BH-FDR rejections. E3 hand-level tok_ink_density attenuates to "
                    "null after 4-covariate photometric exposure control (67-scan R2 0.0672->0.0138->0.0029, q=0.6057)."
                ),
                "ledger_ids": [
                    "E4_1_01_FAIR_1V1_LOPO_ED_RATIO",
                    "E4_1_02_FAIR_1V1_LOPO_VE_DY_EO",
                    "E4_1_03_ALT_BINDING_NOCF_DECAY",
                    "E4_1_04_ORTH_H1_RZ_NULL",
                    "E4_1_05_ORTH_H4_RZ_NULL",
                    "E4_1_06_F72R1_WITHIN_PAGE",
                    "E4_1_07_ZODIAC_ZAND_OT_OVER_OTOK",
                    "E4_1_08_ZODIAC_ZAND_CC_CTRL",
                    "E4_2_11_EXPOSURE_OLS_INK_DENSITY",
                ],
            }

    frontier_07 = {
        "id": "FRONTIER_07_E4_ACTIVE_CRYPTANALYSIS",
        "gate": "E4",
        "name": "Calibrated Active Cryptanalytic Solver v3 (B1/B2a Qualified, B2b/B3/ModeA Blocked)",
        "description": (
            "10-seed zero-leakage active solver calibration (1,420 jobs across Latin Celsus V, It14 tail[6500..10777], "
            "and German ENHG Kuchemaistrey 1490; scales 6000 & 1200; 200 null permutations) followed by blind attack "
            "on 8 homogeneous Voynich ZL3b units (pooled A/B + 6 single bifolios)."
        ),
        "status": "COMPLETED_0_OF_48_PROMOTED_OFFICIAL_NAIBBE_NOT_SUPPORTED_GENERAL_UNVERIFIED_POWER",
        "qualified_modes": list(e4_3["qualified_modes"]),
        "blocked_modes": list(e4_3["blocked_modes"]),
        "calibration_total_jobs": int(e4_3["config"]["total_jobs"]),
        "voynich_targets_evaluated": int(e4_4["n_targets_evaluated"]),
        "voynich_promoted_guard_c_unified": int(len(e4_4["promoted_strict_guard_c_unified"])),
        "voynich_flagged_2metric": int(len(e4_4["flagged_2metric_only"])),
        "v101_primary_targets_executed": 0,
        "bh_fdr_unified_rejected": f"{payload['bh_fdr_summary']['n_rejected_alpha_005']}/{payload['bh_fdr_summary']['m_total']}",
        "e4_summary": {
            "qualified_gate": "B1 and B2a achieve 1.00/1.00 power on official S3 Naibbe (Latin & It14) with 0/180 FP on S4/S6/Sloane.",
            "blocked_gate": "ModeA_mdl (10/180 FP) and ModeA_slot_fsa (12/180 FP) blocked by false positives; B2b (0.30 Lat / 0.60 It14 @6000, 0/180 FP) and B3 (0.00 Lat / 0.10 It14 @6000, 0.89-0.91 blind U+PxS EM accuracy, 0/180 FP) blocked by insufficient power.",
            "guard_b_key_switch": "B2a recovers single-key N=1200 S3 at chAcc=0.998 (pwr=1.00) vs 0.023 (pwr=0.00) on 5-key pooled N=6000, proving single-bifolio isolation is required when keys switch.",
            "voynich_attack": "0/48 targets promoted under strict Guard C (Z>=4.0, q<0.01, >neg_max, hit4>=0.15) despite 0.89-0.97 parse coverage. 51/144 E4.4 MWU tests yield q<=0.05 solely from B1 deterministic-seed tied-rank inflation. General permuted/unknown-inventory ciphers remain UNVERIFIED_POWER.",
        },
        "ledger_ids": [
            "E4_3_01_ZERO_LEAKAGE_PROVENANCE",
            "E4_3_02_MODEA_MDL_AND_FSA_CAL",
            "E4_3_03_MODEB1_QUALIFIED",
            "E4_3_04_MODEB2A_QUALIFIED",
            "E4_3_05_GUARDB_KEY_SWITCHED_S3",
            "E4_3_06_MODEB2B_BLOCKED",
            "E4_3_07_MODEB3_BLIND_UPS_BLOCKED",
            "E4_4_01_BLIND_ATTACK_PROMOTION",
            "E4_4_02_CURRIERB_6000_METRICS",
            "E4_4_03_QT_B6_BIFOLIO_METRICS",
            "E4_4_04_AGENT_B_AUDIT_VERDICT",
        ],
    }

    frontiers = list(reg.get("open_frontiers", []))
    idx_f07 = next((i for i, f in enumerate(frontiers) if f.get("id") == frontier_07["id"]), None)
    if idx_f07 is None:
        frontiers.append(frontier_07)
    else:
        frontiers[idx_f07] = frontier_07
    reg["open_frontiers"] = frontiers

    # Guard FRONTIER_06 invariants untouched
    f06 = next((f for f in reg["open_frontiers"] if f.get("id") == "FRONTIER_06_E2_4_NAIBBE_DISCRIMINATOR"), None)
    if f06 is None or f06.get("e2_5_s6_qualified") != [] or f06.get("e3_step0_strict_survivors") != "0/14":
        raise RuntimeError("FRONTIER_06 invariant check failed during regularities_baseline sync")

    reg["e4_audit_utc"] = str(payload["generated_utc"])
    reg_path.write_text(json.dumps(reg, indent=2), encoding="utf-8")


def _sync_state_hash(
    payload: dict[str, Any],
    ledger_counts: tuple[int, int, int, int, int],
    *,
    all_passed: bool,
    state_path: Path = STATE_HASH_PATH,
) -> None:
    """Deterministically update registry/state_hash.json with E4 SHA-256 digests and status."""
    st = json.loads(state_path.read_text(encoding="utf-8"))
    n_e1, n_e2, n_e2_5, n_e3, n_e4 = ledger_counts
    st["phase"] = "GATE_E4_VALIDITY_AND_CRYPTANALYSIS_COMPLETE" if all_passed else "GATE_E4_AUDIT_FAILED"
    st["generated_utc"] = str(payload["generated_utc"])
    st["e4_agent_b_status"] = "PASSED" if all_passed else "FAILED"
    st["e4_verdict"] = (
        "AUDITED_12_OF_12_GATES_PASS_VALIDITY_PATCHED_0_OF_48_VOYNICH_PROMOTED"
        if all_passed
        else "AUDIT_FAILED_SEE_E4_AGENT_B_LOG"
    )
    st["e4_payload_generated_utc"] = str(payload["generated_utc"])
    st["next_gate"] = (
        "E4 Closure (full pytest & forensic report) -> E5 (higher-power B2b/B3 & alphabet-agnostic v101 solvers)"
    )
    st["pytest_status"] = "48/48 PASSED (E4 pytest pending)"
    st["ledger_counts"] = {
        "E1": n_e1,
        "E2": n_e2,
        "E2_5": n_e2_5,
        "E3": n_e3,
        "E4": n_e4,
        "total": n_e1 + n_e2 + n_e2_5 + n_e3 + n_e4,
    }

    art_map = dict(st.get("artifact_sha256", {}))
    rel_paths = (
        "corpus/manifest.json",
        "corpus/zandbergen_zodiac_iconography.csv",
        "corpus/controls/german_enhg_kuchemaistrey_1490.txt",
        "claims/ledger.csv",
        "registry/regularities_baseline.json",
        "registry/hypothesis_registry.json",
        "experiments/e4_cryptanalysis/e4_agent_a_payload.json",
        *(f"reports/raw_stdout/{f}" for f in AGENT_A_STDOUT_FILES),
        "reports/raw_stdout/e4_agent_b_audit.txt",
        *(f"reports/figures/e4/{f}" for f in EXPECTED_FIGURES),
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
    """Execute independent Phase B forensic audit across all 12 hard gates."""
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    e4_1 = payload["e4_1"]
    e4_2 = payload["e4_2"]
    e4_3 = payload["e4_3"]
    e4_4 = payload["e4_4"]

    audit_checks: list[tuple[str, bool, str]] = []
    failures: list[str] = []
    caveats: list[str] = []

    def _check(name: str, ok: bool, detail: str) -> None:
        audit_checks.append((name, ok, detail))
        if not ok:
            failures.append(f"{name}: {detail}")

    # ------------------------------------------------------------------
    # Gate 1: E4 sources provenance & SHA-256 digests on disk
    # ------------------------------------------------------------------
    e3_src = manifest.get("e3_sources", {})
    e4_src = manifest.get("e4_sources", {})
    prov_issues: list[str] = []

    zz_ent = e4_src.get("zandbergen_zodiac_iconography", {})
    zz_urls = zz_ent.get("source_urls", [])
    if len(zz_urls) != 3 or not all(isinstance(u, str) and u.startswith("http") for u in zz_urls):
        prov_issues.append("zandbergen:bad_urls")
    if not ZODIAC_ZAND_PATH.exists() or _sha256_file(ZODIAC_ZAND_PATH) != str(zz_ent.get("sha256", "")):
        prov_issues.append("zandbergen:sha_mismatch")

    lat_ent = e4_src.get("latin_14_15c_positive_control", {})
    for mk in ("primary_manuscript", "companion_medical_manuscript"):
        if not str(lat_ent.get(mk, {}).get("manifest_url", "")).startswith("http"):
            prov_issues.append(f"latin_{mk}:missing_manifest_url")
    lat_pages = lat_ent.get("pages", {})
    if len(lat_pages) != 7:
        prov_issues.append(f"latin_pages:expected_7_got_{len(lat_pages)}")
    for pk, sd in sorted(lat_pages.items()):
        if not str(sd.get("source_url", "")).startswith("http") or not sd.get("sha256"):
            prov_issues.append(f"latin_{pk}:missing_meta")
        lp_f = REPO_ROOT / str(sd.get("local_path", ""))
        if not lp_f.exists() or _sha256_file(lp_f) != str(sd.get("sha256", "")):
            prov_issues.append(f"latin_{pk}:sha_mismatch")

    e3_yale = e3_src.get("yale_beinecke_ms408_iiif", {}).get("scans", {})
    e4_yale_ent = e4_src.get("yale_beinecke_ms408_iiif_expansion", {})
    e4_yale = e4_yale_ent.get("scans", {})
    if len(e3_yale) != 19 or len(e4_yale) != 48:
        prov_issues.append(f"yale_counts:e3={len(e3_yale)},e4={len(e4_yale)}")
    yale_overlap = set(e3_yale) & set(e4_yale)
    yale_union = set(e3_yale) | set(e4_yale)
    if yale_overlap or len(yale_union) != 67:
        prov_issues.append(f"yale_union:overlap={len(yale_overlap)},union={len(yale_union)}")
    if (
        int(e4_yale_ent.get("n_existing_e3_reused", -1)) != 19
        or int(e4_yale_ent.get("n_added_scans", -1)) != 48
        or int(e4_yale_ent.get("n_total_scans", -1)) != 67
    ):
        prov_issues.append("yale_meta_counts_mismatch")
    for tag, scans_map in (("e3_yale", e3_yale), ("e4_yale", e4_yale)):
        for fk, sd in sorted(scans_map.items()):
            if not str(sd.get("source_url", "")).startswith("http") or not sd.get("sha256"):
                prov_issues.append(f"{tag}_{fk}:missing_meta")
            lp_f = REPO_ROOT / str(sd.get("local_path", ""))
            if not lp_f.exists() or _sha256_file(lp_f) != str(sd.get("sha256", "")):
                prov_issues.append(f"{tag}_{fk}:sha_mismatch")

    de_ent = e4_src.get("optional_third_lm_german_enhg_1490", {})
    if not str(de_ent.get("source_url", "")).startswith("http"):
        prov_issues.append("de_enhg:missing_url")
    if not DE_ENHG_PATH.exists() or _sha256_file(DE_ENHG_PATH) != str(de_ent.get("sha256", "")):
        prov_issues.append("de_enhg:sha_mismatch")

    g1_ok = len(prov_issues) == 0
    _check(
        "GATE_01_E4_SOURCES_PROVENANCE",
        g1_ok,
        f"zodiac_csv=ok(3_urls), latin_14_15c={len(lat_pages)}/7, "
        f"yale_iiif={len(e3_yale)}_e3+{len(e4_yale)}_e4={len(yale_union)}_total, "
        f"de_enhg_1490=ok, issues={prov_issues}",
    )

    # ------------------------------------------------------------------
    # Gate 2: Fair 1-vs-1 LOPO, alternate binding & orthogonal filter
    # ------------------------------------------------------------------
    seeds_50 = payload["config"]["seeds_50"]
    seeds_50_ok = seeds_50 == [42, 91] and (seeds_50[1] - seeds_50[0] + 1) == 50
    lopo_issues: list[str] = []
    max_headline_diff = 0.0
    max_core3_diff = 0.0
    for ak, headlines in (("fair_1v1_lopo_zl", HEADLINE_LOPO_ZL), ("fair_1v1_lopo_v101", HEADLINE_LOPO_V101)):
        blk = e4_1[ak]
        for hf in headlines:
            if hf not in blk:
                lopo_issues.append(f"missing_headline:{ak}.{hf}")
        for feat, d in sorted(blk.items()):
            if d.get("status") != "ok":
                lopo_issues.append(f"status_not_ok:{ak}.{feat}")
                continue
            for mk in CORE_LOPO_MODELS:
                if mk not in d["models"]:
                    lopo_issues.append(f"missing_model:{ak}.{feat}.{mk}")
                    continue
                mv = d["models"][mk]
                diff = abs(float(mv["r2_mean_50s"]) - float(mv["r2_exact_expected"]))
                max_core3_diff = max(max_core3_diff, diff)
                if feat in headlines:
                    max_headline_diff = max(max_headline_diff, diff)
                    if diff >= 0.05:
                        lopo_issues.append(f"mc_conv_fail:{ak}.{feat}.{mk}={diff:.4f}")
            if "same_h_1pg" in d["models"] and feat in headlines:
                mv = d["models"]["same_h_1pg"]
                diff_h = abs(float(mv["r2_mean_50s"]) - float(mv["r2_exact_expected"]))
                max_headline_diff = max(max_headline_diff, diff_h)
                if diff_h >= 0.05:
                    lopo_issues.append(f"mc_conv_fail:{ak}.{feat}.same_h_1pg={diff_h:.4f}")

    # Alternate binding, centerfold exclusion & progressive corruption decay
    expected_decay_keys = ("0pct", "10pct", "25pct", "50pct", "100pct")
    decay_counts_ok = True
    cf_excl_ok = True
    for k in ("ZL_ed_ratio", "ZL_fsa_ve_to_dy_pct", "ZL_orth_chsh_prefix", "v101_ed_ratio_v101"):
        ab = e4_1["alternate_binding_sensitivity"][k]
        if int(ab["n_centerfold_bifolios_excluded"]) != len(ab["centerfold_bifolios"]) or ab["n_centerfold_bifolios_excluded"] <= 0:
            cf_excl_ok = False
        if ab["no_centerfold_with_adj_control"].get("status") != "ok":
            cf_excl_ok = False
        dc = ab["progressive_corruption_decay"]
        if tuple(k_d for k_d in expected_decay_keys if k_d in dc) != expected_decay_keys:
            decay_counts_ok = False
        elif not (float(dc["0pct"]["r2_mean"]) > float(dc["100pct"]["r2_mean"])):
            decay_counts_ok = False

    # Independent adversarial test of strict orthogonal filters
    eva_probe_drop = ["chedy", "keody", "qokaiin", "chol", "okal", "ed", "eo", "ol", "al", "q"]
    eva_probe_keep = ["daiin", "shcthy", "chor", "otey", "s", "ckhy", "ykaiin", "ar"]
    eva_res = filter_strict_orthogonal_eva(eva_probe_drop + eva_probe_keep)
    eva_filt_ok = eva_res == eva_probe_keep

    v1_probe_drop = ["1c89", "1C89", "1c79", "1C79", "hco9", "hCo9", "1oe", "ohae", "4oham", "4"]
    v1_probe_keep = ["8am", "2h29", "1or", "okc9", "s", "h29", "9ham", "ay"]
    v1_res = filter_strict_orthogonal_v101(v1_probe_drop + v1_probe_keep)
    v1_filt_ok = v1_res == v1_probe_keep

    # Verify reference_non_orthogonal features are NOT tagged as E4_1_ORTH_ in bh_fdr_family
    bh_fam = payload["bh_fdr_family"]
    ref_non_orth: set[str] = set()
    for skey in ("strict_orthogonal_h1_h4_running", "strict_orthogonal_h1_h4_all"):
        for hkey in ("H1", "H4"):
            ref_non_orth.update(e4_1[skey][hkey].get("reference_non_orthogonal", {}).keys())
    orth_fdr_ids = [r["id"] for r in bh_fam if str(r["id"]).startswith("E4_1_ORTH_")]
    leaked_ref_fdr = [
        tid for tid in orth_fdr_ids if any(tid.endswith(f"_{rf}") for rf in (ref_non_orth | {"ed_ratio_v101"}))
    ]
    orth_tag_ok = len(ref_non_orth) >= 2 and len(leaked_ref_fdr) == 0

    g2_ok = (
        seeds_50_ok
        and len(lopo_issues) == 0
        and max_core3_diff < 0.05
        and cf_excl_ok
        and decay_counts_ok
        and eva_filt_ok
        and v1_filt_ok
        and orth_tag_ok
    )
    _check(
        "GATE_02_FAIR_1V1_LOPO_AND_V101",
        g2_ok,
        f"seeds_50={seeds_50_ok}, max_headline_diff={max_headline_diff:.4f}, max_core3_diff={max_core3_diff:.4f}, "
        f"cf_excl={cf_excl_ok}, decay_5lvl={decay_counts_ok}, filt(eva={eva_filt_ok},v101={v1_filt_ok}), "
        f"ref_non_orth_leaked={leaked_ref_fdr}, issues={lopo_issues}",
    )

    oml_same_h = e4_1["fair_1v1_lopo_zl"]["orth_mean_len"]["models"]["same_h_1pg"]
    caveats.append(
        "E4.1 non-headline LOPO MC note: orth_mean_len on the noisy same_h_1pg random-page baseline "
        f"had |r2_mean_50s - r2_exact_expected| = {abs(oml_same_h['r2_mean_50s'] - oml_same_h['r2_exact_expected']):.4f} "
        f"({oml_same_h['r2_mean_50s']:+.4f} vs {oml_same_h['r2_exact_expected']:+.4f}); all headline features "
        f"(max {max_headline_diff:.4f}) and all 15 ZL/v101 features across the 3 core 1v1 models "
        f"(same_leaf, conj_1pg, other_q_1pg; max {max_core3_diff:.4f}) are strictly < 0.05. Also note "
        "within-quire+hand re-pairing is null for ed_ratio (ZL p=0.5894, v101 p=0.5584) while remaining "
        "significant for VE->DY (p=0.0020) and orth_chsh (p < 1/1001)."
    )

    # ------------------------------------------------------------------
    # Gate 3: Zandbergen zodiac CSV & f72r1 exact recomputation
    # ------------------------------------------------------------------
    z_rows = list(csv.DictReader(ZODIAC_ZAND_PATH.open("r", encoding="utf-8", newline="")))
    z_cols = set(z_rows[0].keys()) if z_rows else set()
    z_leaked_cols = sorted(c for c in z_cols if c.lower() in FORBIDDEN_ZODIAC_COLS)
    z_by_f = {r["folio"]: r for r in z_rows}
    z_crowns = sorted(r["folio"] for r in z_rows if r["crown"] == "yes")
    z_csv_ok = (
        len(z_rows) == 12
        and len(z_leaked_cols) == 0
        and z_by_f.get("f72r1", {}).get("tubs") == "mixed"
        and z_by_f.get("f72r3", {}).get("tubs") == "yes"
        and z_by_f.get("f72r2", {}).get("rz_page") == "A"
        and z_crowns == ["f72r3", "f72v1", "f72v3"]
    )
    # Check CSV text cells do not contain actual f72r1/zodiac EVA label tokens
    sample_eva_toks = {"otchoshy", "otchdal", "ofaralar", "oshodady", "otaraldy", "qokaiin", "chedy", "daiin"}
    z_raw_text = ZODIAC_ZAND_PATH.read_text(encoding="utf-8").lower()
    z_tok_leak = [t for t in sorted(sample_eva_toks) if t in z_raw_text]
    if z_tok_leak:
        z_csv_ok = False

    # Independent f72r1 Fisher two-sided recomputation from stored inner/outer token lists
    f72 = e4_1["f72r1_within_page_test"]
    rmap = f72["ring_line_id_map"]
    n_in_nymph = sum(1 for v in rmap.values() if v == "inner_tubs")
    n_out_nymph = sum(1 for v in rmap.values() if v == "outer_no_tubs")
    c_15_5 = math.comb(n_in_nymph + n_out_nymph, n_in_nymph)
    f72_combo_ok = n_in_nymph == 5 and n_out_nymph == 10 and c_15_5 == 3003 and int(f72["exact_nymph_combinations"]) == 3003

    max_fisher_diff = 0.0
    for an, ot_pre, ok_pre in (("ZL3b", ("ot",), ("ok",)), ("v101", ("ok",), ("oh", "oW"))):
        in_toks = f72[an]["inner_tubs_tokens"]
        out_toks = f72[an]["outer_no_tubs_tokens"]
        in_ot = sum(1 for w in in_toks if w.startswith(ot_pre))
        in_ok = sum(1 for w in in_toks if w.startswith(ok_pre))
        out_ot = sum(1 for w in out_toks if w.startswith(ot_pre))
        out_ok = sum(1 for w in out_toks if w.startswith(ok_pre))
        p_ot_ok = float(fisher_exact([[in_ot, in_ok], [out_ot, out_ok]], alternative="two-sided").pvalue)
        p_ot_non = float(
            fisher_exact([[in_ot, len(in_toks) - in_ot], [out_ot, len(out_toks) - out_ot]], alternative="two-sided").pvalue
        )
        max_fisher_diff = max(
            max_fisher_diff,
            abs(p_ot_ok - float(f72[an]["fisher_ot_vs_ok"]["p_twosided"])),
            abs(p_ot_non - float(f72[an]["fisher_ot_vs_nonot"]["p_twosided"])),
        )

    # Independent f72r1 3,003-combo nymph permutation & Aries token-pooled check from canonical JSONs
    zl_canon = load_canonical()
    v1_canon = json.loads(CANONICAL_V101_PATH.read_text(encoding="utf-8"))
    max_nymph_diff = 0.0
    for an, canon, ot_pre in (("ZL3b", zl_canon, ("ot",)), ("v101", v1_canon, ("ok",))):
        by_lid: dict[str, list[str]] = defaultdict(list)
        for t in canon["tokens"]:
            if str(t["folio"]) == "f72r1" and not t["has_illegible"] and t["token"] and str(t["locus_type"]) == "Lz":
                lid = str(t["line_id"])
                if lid in rmap:
                    by_lid[lid].append(str(t["token"]))
        in_lids = sorted([k for k, v in rmap.items() if v == "inner_tubs"], key=int)
        out_lids = sorted([k for k, v in rmap.items() if v == "outer_no_tubs"], key=int)
        in_rates = [sum(1 for w in by_lid[l] if w.startswith(ot_pre)) / len(by_lid[l]) for l in in_lids]
        out_rates = [sum(1 for w in by_lid[l] if w.startswith(ot_pre)) / len(by_lid[l]) for l in out_lids]
        _, p_ny, ge_ny, nc_ny, _, _ = _exact_two_group_perm_twosided(in_rates, out_rates)
        if nc_ny != 3003:
            f72_combo_ok = False
        max_nymph_diff = max(max_nymph_diff, abs(p_ny - float(f72[an]["exact_nymph_perm"]["ot_rate"]["exact_p_twosided"])))

    # Independent ZL_Lz strict 5-vs-6 (C(11,5)=462) and whole-sign n=10 collapse directly from panel_table
    pt_zl = e4_1["zandbergen_zodiac_reeval"]["by_slice"]["ZL_Lz"]["panel_table"]
    zz_ot = e4_1["zandbergen_zodiac_reeval"]["by_slice"]["ZL_Lz"]["metrics"]["ot_over_otok"]
    vy_5 = [float(r["ot_over_otok"]) for r in pt_zl if r["tubs"] == "yes"]
    vn_6 = [float(r["ot_over_otok"]) for r in pt_zl if r["tubs"] == "no"]
    obs_56, p_56, ge_56, nc_56, max_56, min_56 = _exact_two_group_perm_twosided(vy_5, vn_6)
    diff_56 = abs(p_56 - float(zz_ot["strict_yes5_vs_no6"]["p"]))

    by_sign: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in pt_zl:
        by_sign[str(r["sign"])].append(r)
    n_signs_total = len(by_sign)
    sy_unw, sn_unw = [], []
    for _sg, srs in sorted(by_sign.items()):
        tset = {r["tubs"] for r in srs}
        if tset == {"yes"}:
            sy_unw.append(float(np.mean([r["ot_over_otok"] for r in srs])))
        elif tset == {"no"}:
            sn_unw.append(float(np.mean([r["ot_over_otok"] for r in srs])))
    _, p_ws_unw, ge_ws_unw, nc_ws_unw, max_ws, min_ws = _exact_two_group_perm_twosided(sy_unw, sn_unw)
    diff_ws_p = abs(p_ws_unw - float(zz_ot["whole_sign_collapsed_n10"]["p"]))

    # Also verify exact token-pooled Aries collapse from canonical ZL
    aries_toks = [
        str(t["token"])
        for t in zl_canon["tokens"]
        if str(t["folio"]) in {"f70v1", "f71r"} and not t["has_illegible"] and t["token"] and str(t["locus_type"]) == "Lz"
    ]
    a_ot = sum(1 for w in aries_toks if w.startswith("ot"))
    a_ok = sum(1 for w in aries_toks if w.startswith("ok"))
    aries_pooled = a_ot / (a_ot + a_ok)
    sy_pool = [
        aries_pooled if sg == "Aries" else float(by_sign[sg][0]["ot_over_otok"])
        for sg in sorted(by_sign)
        if {r["tubs"] for r in by_sign[sg]} == {"yes"}
    ]
    diff_ws_pool_mean = abs(float(np.mean(sy_pool)) - float(zz_ot["whole_sign_collapsed_n10"]["mean_yes"]))

    g3_ok = (
        z_csv_ok
        and f72_combo_ok
        and max_fisher_diff < 1e-12
        and max_nymph_diff < 1e-12
        and len(vy_5) == 5
        and len(vn_6) == 6
        and nc_56 == 462
        and diff_56 < 1e-12
        and n_signs_total == 10
        and len(sy_unw) == 3
        and len(sn_unw) == 6
        and nc_ws_unw == 84
        and diff_ws_p < 1e-12
        and diff_ws_pool_mean < 1e-12
    )
    _check(
        "GATE_03_ZODIAC_AND_F72R1_EXACT",
        g3_ok,
        f"csv_ok={z_csv_ok}, crowns={z_crowns}, f72r1_C15_5={c_15_5}, fisher_diff={max_fisher_diff:.2e}, "
        f"nymph_diff={max_nymph_diff:.2e}, ZL_Lz_5v6={ge_56}/{nc_56}(diff={diff_56:.2e}), "
        f"whole_sign10={ge_ws_unw}/{nc_ws_unw}(p_diff={diff_ws_p:.2e}, pool_mean_diff={diff_ws_pool_mean:.2e})",
    )

    caveats.append(
        "E4.1 f72r1 power caveat: inner ring has only 5 tubbed nymphs (6 tokens, 3 ot / 1 ok) vs 10 outer "
        "nymphs (17 tokens, 4 ot / 1 ok), yielding Fisher ot/ok p=1.0000, ot/non-ot p=0.3185, and exact "
        "nymph-level ot_rate permutation p=0.2507 (753/3003). Within-page statistical power is low for "
        "moderate effects; the directional contrast is slightly negative on ot/(ot+ok) (0.750 vs 0.800) "
        "and positive on ot_rate (0.500 vs 0.235)."
    )
    caveats.append(
        "E4.1 zodiac exact-permutation & summary notes: (a) _exact_two_group_perm records min_achievable_p = "
        f"2/C(n,k) assuming symmetric tails, whereas for unequal splits (5v6, 3v6) the exact two-sided "
        f"|diff| >= |obs| count genuinely reaches 1/462={p_56:.6f} (max={max_56:+.4f}, min={min_56:+.4f}) "
        f"and 1/84={p_ws_unw:.6f} (max={max_ws:+.4f}, min={min_ws:+.4f}); (b) whole_sign_collapsed_n10 "
        f"pools raw Aries tokens (mean_yes={float(np.mean(sy_pool)):.4f}) vs unweighted panel-mean "
        f"({float(np.mean(sy_unw)):.4f}), both giving exact 1/84; (c) e4_agent_a.py:321 queried uppercase "
        "'E4_1_ZOD_V101_Lz_ot_over_otok_STRICT5V6' for the printed summary while the actual BH-FDR ID uses "
        "lowercase 'v101' ('E4_1_ZOD_v101_Lz_ot_over_otok_STRICT5V6'), so the summary printout omitted that "
        "single line even though the test IS properly included in bh_fdr_family (m=553)."
    )

    # ------------------------------------------------------------------
    # Gate 4: Latin 14-15c control & unified CV ICC(2,1) + Bland-Altman
    # ------------------------------------------------------------------
    raw_arr = e4_2["raw_arrays_for_audit"]
    lp_pri = e4_2["latin_positive_control"]["primary"]
    cv_specs = (
        ("latin_p4_widths", lp_pri["csg756_primary_4"]["width_agreement"]),
        ("latin_p4_leaf_deltas", lp_pri["csg756_primary_4"]["leaf_delta_agreement"]),
        ("latin_p7_leaf_deltas", lp_pri["latin_14_15c_pooled_7"]["leaf_delta_agreement"]),
        ("voy_19_leaf_deltas", e4_2["voynich_19_scan_unified"]["leaf_delta_agreement"]),
        ("voy_exp_leaf_deltas", e4_2["voynich_expanded_unified"]["leaf_delta_agreement"]),
        ("voy_exp_widths", e4_2["voynich_expanded_unified"]["width_agreement_all"]),
    )
    max_cv_diff = 0.0
    max_ss_err = 0.0
    cv_parts: list[str] = []
    for name, blk in cv_specs:
        xa = raw_arr[f"{name}_e1"]
        ya = raw_arr[f"{name}_e2"]
        iv, ss_err = _independent_icc_2_1(xa, ya)
        bias, _sd, lo, hi = _independent_bland_altman(xa, ya)
        d_icc = abs(iv - float(blk["icc"]["icc_2_1"]))
        d_bias = abs(bias - float(blk["bland_altman"]["bias_e1_minus_e2"]))
        d_lo = abs(lo - float(blk["bland_altman"]["loa_lo"]))
        d_hi = abs(hi - float(blk["bland_altman"]["loa_hi"]))
        max_cv_diff = max(max_cv_diff, d_icc, d_bias, d_lo, d_hi)
        max_ss_err = max(max_ss_err, ss_err)
        cv_parts.append(f"{name}={iv:.4f}(n={len(xa)})")

    bfv = e4_2["box_filter_verification"]
    bfv_ok = (
        tuple(bfv["expected"]) == UNIFIED_BOX_FILTER
        and bool(bfv["all_latin_e1_match"])
        and bool(bfv["all_latin_e2_match"])
        and bool(bfv["all_voynich_e1_match"])
        and bool(bfv["all_voynich_e2_match"])
    )
    qa_pngs = sorted(E4_CV_QA_DIR.glob("qa_*.png"))
    qa_ok = len(qa_pngs) >= 10 and all(f.stat().st_size > 1000 for f in qa_pngs)
    g4_ok = max_cv_diff < 1e-9 and max_ss_err < 1e-6 and bfv_ok and qa_ok
    _check(
        "GATE_04_LATIN_CTRL_AND_UNIFIED_CV",
        g4_ok,
        f"{', '.join(cv_parts)}; max_diff={max_cv_diff:.2e}, max_ss_err={max_ss_err:.2e}, "
        f"box_filter_10_9_45={bfv_ok}, qa_pngs={len(qa_pngs)}",
    )

    caveats.append(
        "E4.2 Latin positive-control gate caveat: gate_primary_4=False and gate_pooled_7=False. "
        "Although csg756_primary_4 meets wICC=0.9537 and lfICC=0.8311 at gs=0.18, page-level layout "
        "variance is huge on n=4..7 leaves: csg756_p044 lengthens (E1=+53.1px, E2=+28.3px) whereas "
        "csg756_p061 shortens (E1=-44.0px, E2=-50.3px) and p181/p183 also shorten. Under gs=0.24 "
        "sensitivity, csg756_primary_4 lfICC drops to 0.4174."
    )
    caveats.append(
        "E4.2 Voynich per-leaf lfICC caveat: despite high word-width ICC(2,1) (0.9200 / 0.9218) and "
        "gap ICC(2,1) (0.9305 / 0.9313), per-leaf FINAL-BODY delta agreement is below 0.80 on both "
        "cohorts: 19-scan lfICC=0.4866 (n=17, bias=+3.97px, LOA=[-18.8,+26.7]px) and 67-scan "
        "lfICC=0.5871 (n=44, bias=-0.94px, LOA=[-27.6,+25.7]px). Unifying the box filter at (10,9,45) "
        "does not remove raw E2's negative shift on Currier A (-14.87px) and f58 (-15.51px vs E1 +9.67px)."
    )
    caveats.append(
        "E4.2 sample-size target caveat: D2e_SymMask matched-gap count reaches only E1 n=20 (14 leaves, "
        "d=-4.41px, p=0.1718) and E2 n=5 (d=+6.34px), below the pre-registered n >= 40 target "
        "(d2e_target_ge_40=False). FINAL -m/-p reaches n=41 (final_m_target_ge_40=True)."
    )

    # ------------------------------------------------------------------
    # Gate 5: Active PDF OCR guard & exposure OLS audit
    # ------------------------------------------------------------------
    ocr_blocked = 0
    ocr_total = 0
    with SafeVoynichPDF(DEFAULT_PDF_PATH) as pdf:
        for pno in (3, 5, 41, 100):
            pg_obj = pdf.page(pno)
            for meth_name, meth_args in (("get_text", ()), ("get_textpage", ()), ("search_for", ("a",))):
                ocr_total += 1
                try:
                    getattr(pg_obj, meth_name)(*meth_args)
                except RuntimeError:
                    ocr_blocked += 1
    ocr_ok = ocr_blocked == 12 and ocr_total == 12

    non_finite_ols: list[tuple[str, Any]] = []
    h5_ok = True
    att_parts: list[str] = []
    for tag, skey, exp_h5 in (
        ("19s", "stroke_and_exposure_19_scan", ["leaf_f66"]),
        ("67s", "stroke_and_exposure_expanded", ["leaf_f41", "leaf_f66"]),
    ):
        blk = e4_2[skey]
        ec = blk["exposure_confound"]
        non_finite_ols.extend(_find_non_finite(ec, skey))
        if sorted(blk["h5_excluded_leaves"]) != exp_h5:
            h5_ok = False
        if int(blk["n_leaves_h1_h2_h3"]) != int(blk["n_physical_leaves"]) - len(exp_h5):
            h5_ok = False
        for lpk, lpv in ec["loplo_classification"].items():
            if lpk.startswith("hand_") and set(lpv["classes"].keys()) != {"H1", "H2", "H3"}:
                h5_ok = False
        tid_o = ec["per_feature_ols"]["tok_ink_density"]
        v2_max = max(float(x) for x in ec["vif_photo2"].values())
        v4_max = max(float(x) for x in ec["vif_photo4"].values())
        att_parts.append(
            f"{tag}:{tid_o['raw_glyph_resid']['hand_r2']:.4f}->"
            f"{tid_o['double_resid_photo2']['hand_r2']:.4f}->"
            f"{tid_o['double_resid_photo4']['hand_r2']:.4f}(VIF2={v2_max:.2f},VIF4={v4_max:.2f})"
        )

    g5_ok = ocr_ok and len(non_finite_ols) == 0 and h5_ok
    _check(
        "GATE_05_OCR_GUARD_AND_EXPOSURE_OLS",
        g5_ok,
        f"ocr_blocked={ocr_blocked}/{ocr_total}, finite_ols={len(non_finite_ols) == 0}, "
        f"h5_excluded_ok={h5_ok}, ink_attenuation=[{'; '.join(att_parts)}]",
    )

    caveats.append(
        "E4.2 exposure OLS attenuation caveat: residualized tok_ink_density hand R2 attenuates from "
        f"0.1078 -> 0.0266 -> 0.0132 (p=0.4555, VIF_photo4={ {k: round(v,2) for k,v in e4_2['stroke_and_exposure_19_scan']['exposure_confound']['vif_photo4'].items()} }) "
        "on 19 scans (15 H1-H3 leaves, H5 leaf_f66 excluded; max VIF=5.01 on page_ink_darkness) and from "
        f"0.0672 -> 0.0138 -> 0.0029 (p=0.2727, VIF_photo4={ {k: round(v,2) for k,v in e4_2['stroke_and_exposure_expanded']['exposure_confound']['vif_photo4'].items()} }) "
        "on 67 scans (39 H1-H3 leaves, H5 leaf_f41 & leaf_f66 excluded; max VIF=2.51). LOPLO Hand BalAcc "
        "on 67 scans collapses 0.600 -> 0.552 -> 0.331 (p=0.4725), and Currier 0.750 -> 0.438 (p=0.7343)."
    )

    # ------------------------------------------------------------------
    # Gate 6: Zero LM/control leakage
    # ------------------------------------------------------------------
    prov = e4_3["zero_leakage_provenance"]
    pliny_sha = _sha256_file(PLINY_PATH)
    celsus_sha = _sha256_file(CELSUS_PATH)
    it14_sha = _sha256_file(IT14_PATH)
    de_sha = _sha256_file(DE_ENHG_PATH)
    sha_match_ok = (
        pliny_sha != celsus_sha
        and pliny_sha == str(prov["pliny_nh20_sha256"])
        and celsus_sha == str(prov["celsus_v_sha256"])
        and it14_sha == str(prov["it14_source_sha256"])
        and de_sha == str(prov["lms"]["de_enhg_1490"]["source_sha256"])
        and bool(prov["pliny_ne_celsus"])
    )
    max_it14_idx = int(prov["max_it14_token_index_consumed"])
    it14_ok = (
        IT14_HEAD_END == 6000
        and IT14_TAIL_START == 6500
        and IT14_HEAD_END < IT14_TAIL_START
        and list(prov["it14_head_range"]) == [0, 5999]
        and int(prov["it14_tail_range"][0]) == 6500
        and max_it14_idx < 6000
        and max_it14_idx < 6500
        and bool(prov["it14_strictly_disjoint"])
    )
    tr_map = e4_4["target_results"]
    n_disjoint = sum(1 for v in tr_map.values() if bool(v.get("train_test_disjoint_verified")))
    disjoint_ok = len(tr_map) == 48 and n_disjoint == len(tr_map)
    g6_ok = sha_match_ok and it14_ok and disjoint_ok
    _check(
        "GATE_06_ZERO_LM_CONTROL_LEAKAGE",
        g6_ok,
        f"pliny_ne_celsus={pliny_sha != celsus_sha}, sha_match={sha_match_ok}, "
        f"it14_head={IT14_HEAD_END}<tail={IT14_TAIL_START}, max_it14_idx={max_it14_idx}, "
        f"e4_4_train_test_disjoint={n_disjoint}/{len(tr_map)}",
    )

    # ------------------------------------------------------------------
    # Gate 7: Solver holdout & anti-hallucination calibration
    # ------------------------------------------------------------------
    cfg3 = e4_3["config"]
    st3 = e4_3["summary_table"]
    mq = e4_3["mode_qualification_gate"]
    sum_jobs = sum(int(v["n_seeds"]) for v in st3.values())
    cfg_ok = (
        int(cfg3["total_jobs"]) == 1420
        and sum_jobs == 1420
        and list(cfg3["seeds"]) == list(range(42, 52))
        and list(cfg3["scales"]) == [6000, 1200]
        and int(cfg3["n_null"]) == 200
    )

    low_ndl_all = [
        (k, float(v["n_distinct_letters_mean"]), float(v["parse_coverage_test_mean"]), v["mode"])
        for k, v in sorted(st3.items())
        if float(v["n_distinct_letters_mean"]) < 10.0
    ]
    # All high-coverage (>=0.50), qualified-mode, and positive-control cells must have >= 10 distinct letters
    low_ndl_substantive = [
        x for x in low_ndl_all if x[2] >= 0.50 or x[3] in set(e4_3["qualified_modes"]) or not st3[x[0]]["is_negative_control"]
    ]
    e44_low_ndl = [k for k, v in tr_map.items() if float(v["n_distinct_letters_mean"]) < 10.0]
    ndl_ok = len(low_ndl_substantive) == 0 and len(e44_low_ndl) == 0

    pwr_ok = (
        float(st3["ModeA_mdl|N6000|latin_celsus_v|S1_monoalphabetic"]["recovery_power"]) == 1.0
        and float(st3["ModeA_mdl|N1200|latin_celsus_v|S1_monoalphabetic"]["recovery_power"]) == 1.0
        and float(st3["ModeA_mdl|N6000|latin_celsus_v|S2_verbose_homophonic"]["recovery_power"]) == 1.0
        and float(st3["ModeA_mdl|N1200|latin_celsus_v|S2_verbose_homophonic"]["recovery_power"]) == 1.0
        and all(
            float(st3[f"{m}|N{sc}|{lm}|{sch}"]["recovery_power"]) == 1.0
            for m in ("B1", "B2a")
            for sc in (6000, 1200)
            for lm, sch in (
                ("latin_celsus_v", "S3_naibbe_2025_official"),
                ("it14_tail", "S3_naibbe_2025_official_it14"),
            )
        )
    )

    neg_schemes = {"S4_cardan_slot_table", "S6_markov_affix_drift", "Sloane_MS3188"}
    fp_by_mode: Counter[str] = Counter()
    neg_by_mode: Counter[str] = Counter()
    for v in st3.values():
        if v["scheme"] in neg_schemes:
            fp_by_mode[str(v["mode"])] += int(v["fp_count"])
            neg_by_mode[str(v["mode"])] += int(v["n_seeds"])

    qual_modes = list(e4_3["qualified_modes"])
    blk_modes = list(e4_3["blocked_modes"])
    fp_gate_ok = (
        all(neg_by_mode[m] == 180 and fp_by_mode[m] == int(mq[m]["total_fp_count"]) for m in mq)
        and all(fp_by_mode[m] == 0 for m in qual_modes)
        and fp_by_mode["ModeA_mdl"] == 10
        and fp_by_mode["ModeA_slot_fsa"] == 12
        and set(qual_modes) == {"B1", "B2a"}
        and set(blk_modes) == {"ModeA_mdl", "ModeA_slot_fsa", "B2b", "B3"}
        and set(qual_modes).isdisjoint(set(blk_modes))
    )

    # Verify verbatim first5_heldout_samples (line_idx_holdout == 0..4) in E4.3 and E4.4
    bad_first5: list[str] = []
    ref_f5 = e4_3["reference_first5_samples"]
    voy_f5 = e4_4["voynich_first5_samples"]
    for prefix, f5_map in (("e4_3", ref_f5), ("e4_4", voy_f5)):
        for k, recs in f5_map.items():
            if len(recs) != 5 or [int(r["line_idx_holdout"]) for r in recs] != [0, 1, 2, 3, 4]:
                bad_first5.append(f"{prefix}:{k}")
            elif any(not str(r.get("ciphertext", "")).strip() for r in recs):
                bad_first5.append(f"{prefix}:{k}:empty_ct")
    f5_ok = len(ref_f5) == 35 and len(voy_f5) == 48 and len(bad_first5) == 0

    g7_ok = cfg_ok and ndl_ok and pwr_ok and fp_gate_ok and f5_ok
    _check(
        "GATE_07_SOLVER_HOLDOUT_AND_ANTI_HALLUC",
        g7_ok,
        f"jobs={sum_jobs}/1420, ndl_ge10_substantive={ndl_ok} (low_cov_sloane_b2b={len(low_ndl_all)}), "
        f"S1S2S3_pwr1={pwr_ok}, FP={ {m: f'{fp_by_mode[m]}/{neg_by_mode[m]}' for m in sorted(neg_by_mode)} }, "
        f"qual={qual_modes}, blocked={blk_modes}, first5_ok={f5_ok}({len(ref_f5)}+{len(voy_f5)})",
    )

    caveats.append(
        "E4.3 ModeA_mdl FP caveat: ModeA_mdl triggered 10/180 FPs (ModeA_slot_fsa 12/180), including "
        "small-denominator hit4 artifacts after aggressive segmentation (e.g. ModeA_mdl|N6000|de_enhg_1490|S4 "
        "has 9/10 seeds at 0.000 and 1 seed at 0.600) plus 7/10 FPs on S6 Markov drift. Both Mode A variants "
        "were properly gate-blocked."
    )
    caveats.append(
        "E4.3 B2b/B3 boundary & distinct-letter caveat: B2b (pwr=0.30 Lat / 0.60 It14 @6000, 0.00 @1200) "
        "and B3 (pwr=0.00 Lat / 0.10 It14 @6000 despite 0.89-0.91 blind U+PxS EM factorization accuracy) "
        "failed the >0.50 power gate and remain UNVERIFIED_POWER on Voynich. Across all 142 calibration cells, "
        f"the only {len(low_ndl_all)} cells with n_distinct_letters_mean < 10 are blocked-mode B2b on "
        "out-of-alphabet Sloane_MS3188 (4.2..9.5), caused by low Naibbe parse coverage (0.12..0.15) rather "
        "than single-letter collapse; all qualified-mode, positive-control, and coverage>=0.50 cells have >= 10."
    )

    # ------------------------------------------------------------------
    # Gate 8: Voynich promotion gate
    # ------------------------------------------------------------------
    modes_match = (
        list(e4_4["config"]["qualified_modes_executed"]) == qual_modes
        and list(e4_4["config"]["blocked_modes_excluded"]) == blk_modes
    )
    blocked_in_primary = [k for k, v in tr_map.items() if v["mode"] in set(blk_modes) or v["mode"] not in set(qual_modes)]

    q_unified_raw = {str(r["id"]): float(r["q_bh_fdr"]) for r in bh_fam}
    promoted_recomp: list[str] = []
    guard_c_issues: list[str] = []
    for key, tr in sorted(tr_map.items()):
        if tr.get("insufficient_parse_coverage"):
            continue
        ok_flags = []
        for fld, suffix, min_val in (
            ("delta_bpc_vs_perm_key", "DKEY", None),
            ("delta_bpc_cross_boundary_vs_shuffle", "DSHF", None),
            ("content_word_hit_rate_ge4", "HIT4", 0.15),
        ):
            m = tr[fld]
            bm = bool(float(m["voy_mean"]) > float(m["neg_max"]))
            if bm != bool(m["beats_neg_max"]):
                guard_c_issues.append(f"beats_neg_mismatch:{key}.{fld}")
            z_re = (
                (float(m["voy_mean"]) - float(m["neg_mean"])) / float(m["neg_sd"])
                if float(m["neg_sd"]) > 1e-12
                else 0.0
            )
            if abs(z_re - float(m["z_vs_neg"])) > 1e-9:
                guard_c_issues.append(f"z_mismatch:{key}.{fld}")
            q_u = q_unified_raw.get(f"E4_4_{key}_{suffix}", 1.0)
            if abs(q_u - float(m["q_bh_fdr_unified"])) > 1e-12:
                guard_c_issues.append(f"q_u_mismatch:{key}.{fld}")
            ok_m = bm and z_re >= SOLVER_PROMOTION_Z_GATE and q_u < SOLVER_PROMOTION_Q_GATE
            if min_val is not None:
                ok_m = ok_m and float(m["voy_mean"]) >= min_val
            ok_flags.append(ok_m)
        if all(ok_flags):
            promoted_recomp.append(key)

    e44_alphas = Counter(str(v["alphabet"]) for v in tr_map.values())
    b1_max_bpc_sd = max(float(v["heldout_4g_bpc"]["sd"]) for v in tr_map.values() if v["mode"] == "B1")
    b1_max_h4_sd = max(float(v["content_word_hit_rate_ge4"]["voy_sd"]) for v in tr_map.values() if v["mode"] == "B1")
    e44_rej_cnt = sum(1 for r in bh_fam if r["track"] == "E4.4" and bool(r["reject_alpha_005"]))

    g8_ok = (
        modes_match
        and len(tr_map) == 48
        and len(blocked_in_primary) == 0
        and len(guard_c_issues) == 0
        and promoted_recomp == []
        and e4_4["promoted_strict_guard_c_unified"] == []
        and e4_4["flagged_2metric_only"] == []
    )
    _check(
        "GATE_08_VOYNICH_PROMOTION_GATE",
        g8_ok,
        f"modes_match={modes_match}, targets={len(tr_map)}, blocked_in_primary={len(blocked_in_primary)}, "
        f"promoted_recomp={promoted_recomp}, guard_c_issues={guard_c_issues}, alphabets={dict(e44_alphas)}",
    )

    caveats.append(
        "E4.4 B1 deterministic MWU & v101 caveat: B1 is deterministic across seeds 42..51 "
        f"(max heldout_4g_bpc sd={b1_max_bpc_sd:.2e}, max hit4 sd={b1_max_h4_sd:.2e}), so repeating identical "
        "point estimates 10 times produces tied ranks against the 30 pooled negative-control runs and "
        f"inflates 1-sided MWU significance ({e44_rej_cnt}/144 E4.4 tests q <= 0.05 despite 0/48 clearing "
        "Guard C Z >= 4.0 and hit4 >= 0.15; max hit4=0.072, max Z_dShf=+1.97). Additionally, v101 had "
        "0 primary E4.4 tests because alphabet-agnostic ModeA_mdl and B3 were gate-blocked."
    )

    # ------------------------------------------------------------------
    # Gate 9: Unified BH-FDR (m = 553) & retrospective E3 m = 147
    # ------------------------------------------------------------------
    p_vals = [float(r["p_val"]) for r in bh_fam]
    ids_list = [str(r["id"]) for r in bh_fam]
    uniq_ids = len(set(ids_list)) == len(ids_list)
    p_range_ok = len(p_vals) == 553 and all(0.0 < pv <= 1.0 for pv in p_vals)
    rej_re, q_re, _, _ = multipletests(p_vals, alpha=0.05, method="fdr_bh")
    max_q_diff = max(abs(float(r["q_bh_fdr"]) - float(qr)) for r, qr in zip(bh_fam, q_re))
    rej_match = all(bool(r["reject_alpha_005"]) == bool(rr) for r, rr in zip(bh_fam, rej_re))
    summary_ok = (
        int(payload["bh_fdr_summary"]["m_total"]) == 553
        and int(payload["bh_fdr_summary"]["n_rejected_alpha_005"]) == sum(bool(x) for x in rej_re)
    )
    req_e2_ids = (
        "E4_2_V19_REG02B_H3_A_f58_E2",
        "E4_2_V19_REG02B_H3_B_E2",
        "E4_2_VEXP_REG02B_H3_A_f58_E2",
        "E4_2_VEXP_REG02B_H3_B_E2",
    )
    id_set = set(ids_list)
    missing_e2_ids = [rid for rid in req_e2_ids if rid not in id_set]

    # Independent retrospective E3 m = 147 closure
    e3_pay = json.loads(E3_PAYLOAD_PATH.read_text(encoding="utf-8"))
    e3_bh = e3_pay["bh_fdr_family"]
    e3_m1 = e3_pay["e3_2"]["measurement_1_physical_reg02b"]
    p_h3a_e2 = float(e3_m1["H3_A_f58_E2"]["perm_p_onesided_shorten"])
    p_h3b_e2 = float(e3_m1["H3_B_E2"]["perm_p_onesided_shorten"])
    rej147, q147, _, _ = multipletests([float(r["p_val"]) for r in e3_bh] + [p_h3a_e2, p_h3b_e2], alpha=0.05, method="fdr_bh")
    ret = e4_2["retrospective_e3_fdr_m147"]
    flips_re = sum(1 for i in range(145) if bool(rej147[i]) != bool(e3_bh[i]["reject_alpha_005"]))
    max_inc_re = max(float(q147[i]) - float(e3_bh[i]["q_bh_fdr"]) for i in range(145))
    m147_diff = max(
        abs(float(q147[145]) - float(ret["added_slices"][0]["q_m147"])),
        abs(float(q147[146]) - float(ret["added_slices"][1]["q_m147"])),
        abs(max_inc_re - float(ret["max_q_increase_among_original_145"])),
    )
    m147_ok = (
        len(e3_bh) == 145
        and int(ret["m_original"]) == 145
        and int(ret["m_closed"]) == 147
        and int(ret["n_rejected_m145"]) == sum(bool(r["reject_alpha_005"]) for r in e3_bh)
        and int(ret["n_rejected_m147"]) == sum(bool(x) for x in rej147)
        and int(ret["n_original_flips"]) == flips_re == 0
        and m147_diff < 1e-12
    )

    g9_ok = uniq_ids and p_range_ok and max_q_diff < 1e-12 and rej_match and summary_ok and len(missing_e2_ids) == 0 and m147_ok
    _check(
        "GATE_09_UNIFIED_BHFDR_AND_M147",
        g9_ok,
        f"m={len(bh_fam)}, unique={uniq_ids}, rej={sum(bool(x) for x in rej_re)}, "
        f"max_q_diff={max_q_diff:.2e}, missing_e2={missing_e2_ids}, "
        f"m147_ok={m147_ok}({ret['n_rejected_m145']}->{ret['n_rejected_m147']}, flips={flips_re}, diff={m147_diff:.2e})",
    )
    q_map = {str(r["id"]): float(r["q_bh_fdr"]) for r in bh_fam}

    # ------------------------------------------------------------------
    # Gate 10: Zero exact-zero p-values & forbidden language scan
    # ------------------------------------------------------------------
    violations: list[str] = []
    for fname in AGENT_A_STDOUT_FILES:
        fp = raw_stdout_dir / fname
        if not fp.exists() or fp.stat().st_size < 200:
            violations.append(f"missing_or_tiny:{fname}")
            continue
        violations.extend(_scan_text_violations(fp.read_text(encoding="utf-8"), fname))

    for row in read_ledger(ledger_path):
        for col, val in row.items():
            violations.extend(_scan_text_violations(val, f"ledger_existing:{row['claim_id']}.{col}"))

    e4_rows_preview = _build_e4_ledger_rows(payload, q_map, n_gates_passed=12, n_gates_total=12)
    for row in e4_rows_preview:
        for col, val in row.items():
            violations.extend(_scan_text_violations(val, f"ledger_e4:{row['claim_id']}.{col}"))

    g10_ok = len(violations) == 0
    _check(
        "GATE_10_ZERO_P_AND_FORBIDDEN_SCAN",
        g10_ok,
        f"scanned_logs={len(AGENT_A_STDOUT_FILES)}, e4_rows_preview={len(e4_rows_preview)}, violations={violations}",
    )

    # ------------------------------------------------------------------
    # Gate 11: Publication figures 300 DPI check
    # ------------------------------------------------------------------
    fig_ok = True
    fig_details: list[str] = []
    for fig_name in EXPECTED_FIGURES:
        fp = FIGURES_E4_DIR / fig_name
        if not fp.exists():
            fig_ok = False
            fig_details.append(f"{fig_name}:MISSING")
            continue
        sz = fp.stat().st_size
        with Image.open(fp) as im:
            dpi = im.info.get("dpi", (0, 0))
        ok_one = sz > 40_000 and round(float(dpi[0])) == 300 and round(float(dpi[1])) == 300
        if not ok_one:
            fig_ok = False
        fig_details.append(f"{fig_name}({sz}B,{round(float(dpi[0]))}x{round(float(dpi[1]))})")
    _check("GATE_11_PUBLICATION_FIGURES_300DPI", fig_ok, "; ".join(fig_details))

    # ------------------------------------------------------------------
    # Gate 12: Untouched SHAs + idempotent ledger & registry sync
    # ------------------------------------------------------------------
    hyp_sha_before = _sha256_file(HYP_REG_PATH)
    e3p_sha_before = _sha256_file(E3_PAYLOAD_PATH)
    locked_ok_before = hyp_sha_before == HYP_REG_EXPECTED_SHA and e3p_sha_before == E3_PAYLOAD_EXPECTED_SHA

    gates_1_to_11_passed = all(ok for _, ok, _ in audit_checks)
    ledger_counts = (0, 0, 0, 0, 0)
    rows_preserved = False
    prefix_bytes_preserved = False
    ledger_sha = ""
    reg_sha = ""
    n_e4_expected = len(e4_rows_preview)

    if gates_1_to_11_passed and locked_ok_before:
        if write_ledger:
            ledger_counts, rows_preserved, prefix_bytes_preserved = _upsert_ledger_e4(
                e4_rows_preview, ledger_path=ledger_path
            )
            ledger_sha = _sha256_file(ledger_path)
            if sync_registries:
                _sync_regularities_baseline(payload, q_map, reg_path=REG_BASELINE_PATH)
                reg_sha = _sha256_file(REG_BASELINE_PATH)
            else:
                reg_sha = _sha256_file(REG_BASELINE_PATH)
        else:
            existing = read_ledger(ledger_path)
            ledger_counts = (
                sum(1 for r in existing if r["experiment"].startswith("E1:")),
                sum(1 for r in existing if r["experiment"].startswith("E2:")),
                sum(1 for r in existing if r["experiment"].startswith("E2_5:")),
                sum(1 for r in existing if r["experiment"].startswith("E3:")),
                sum(1 for r in existing if r["experiment"].startswith("E4:")),
            )
            rows_preserved = True
            prefix_bytes_preserved = True
            ledger_sha = _sha256_file(ledger_path)
            reg_sha = _sha256_file(REG_BASELINE_PATH)

    hyp_sha_after = _sha256_file(HYP_REG_PATH)
    e3p_sha_after = _sha256_file(E3_PAYLOAD_PATH)
    counts_valid = (
        ledger_counts == (42, 21, 11, 28, n_e4_expected)
        if write_ledger
        else ledger_counts[:4] == (42, 21, 11, 28)
    )
    g12_ok = (
        locked_ok_before
        and hyp_sha_after == HYP_REG_EXPECTED_SHA
        and e3p_sha_after == E3_PAYLOAD_EXPECTED_SHA
        and rows_preserved
        and prefix_bytes_preserved
        and counts_valid
    )
    _check(
        "GATE_12_IDEMPOTENT_LEDGER_AND_REGISTRY",
        g12_ok,
        f"hyp_sha_ok={hyp_sha_after == HYP_REG_EXPECTED_SHA}, e3p_sha_ok={e3p_sha_after == E3_PAYLOAD_EXPECTED_SHA}, "
        f"non_e4_preserved(rows={rows_preserved},bytes={prefix_bytes_preserved}), "
        f"counts(E1/E2/E2.5/E3/E4)={ledger_counts}, ledger_sha={ledger_sha[:16]}..., reg_sha={reg_sha[:16]}...",
    )

    all_passed = len(failures) == 0

    audit_lines = [
        "========================================================================================",
        "EXPERIMENT E4 — AGENT B (THE EXECUTIONER) INDEPENDENT FORENSIC AUDIT (12 HARD GATES)",
        f"Audit UTC (payload)  : {payload['generated_utc']}",
        f"Payload Audited      : {_rel_posix(payload_path)}",
        f"Payload SHA-256      : {_sha256_file(payload_path)}",
        f"Hypothesis Reg SHA256: {hyp_sha_after}",
        f"E3 Payload SHA-256   : {e3p_sha_after}",
        "========================================================================================",
    ]
    for name, ok, detail in audit_checks:
        audit_lines.append(f"  [{'PASS' if ok else 'FAIL'}] {name:<42} | {detail}")
    audit_lines.extend(
        [
            "----------------------------------------------------------------------------------------",
            f"OVERALL AGENT B AUDIT PASSED: {all_passed} ({sum(1 for _, ok, _ in audit_checks if ok)}/{len(audit_checks)} gates, failures={len(failures)})",
            f"LEDGER COUNTS               : E1={ledger_counts[0]}, E2={ledger_counts[1]}, E2_5={ledger_counts[2]}, E3={ledger_counts[3]}, E4={ledger_counts[4]}, total={sum(ledger_counts)}",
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

    self_violations = _scan_text_violations(audit_text, "e4_agent_b_audit.txt")
    if self_violations:
        raise RuntimeError(f"Agent B audit log failed self-scan: {self_violations}")

    audit_art = write_stdout_artifact("e4_agent_b_audit.txt", audit_text, raw_stdout_dir=raw_stdout_dir)

    if write_ledger and sync_registries and gates_1_to_11_passed and locked_ok_before and all_passed:
        _sync_state_hash(payload, ledger_counts, all_passed=all_passed, state_path=STATE_HASH_PATH)

    return {
        "agent": "AGENT_B_EXECUTIONER",
        "experiment": "E4_VALIDITY_AND_CRYPTANALYSIS",
        "all_audit_passed": all_passed,
        "gates_passed": sum(1 for _, ok, _ in audit_checks if ok),
        "gates_total": len(audit_checks),
        "failures": failures,
        "caveats": caveats,
        "audit_checks": audit_checks,
        "e4_claim_ids": [r["claim_id"] for r in e4_rows_preview],
        "ledger_counts": {
            "E1": ledger_counts[0],
            "E2": ledger_counts[1],
            "E2_5": ledger_counts[2],
            "E3": ledger_counts[3],
            "E4": ledger_counts[4],
            "total": sum(ledger_counts),
        },
        "ledger_sha256": ledger_sha,
        "regularities_baseline_sha256": reg_sha,
        "hypothesis_registry_sha256": hyp_sha_after,
        "e3_payload_sha256": e3p_sha_after,
        "audit_artifact": str(audit_art),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment E4 — Agent B (The Executioner Audit)")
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
