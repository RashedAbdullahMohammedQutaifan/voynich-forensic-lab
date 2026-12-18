"""Track E4.2 — Physical CV Positive-Control Gate (14th-15th c. Latin), Unified Box Filter,
Stratified Yale IIIF Expansion, Photometric Exposure/Fading OLS Audit & E3 m=147 FDR Closure.

Fixes Track E3.2 / E3.3 validity defects:
  1. Well-spaced 14th-15th c. pure Latin prose positive-control gate (Cod. Sang. 756 primary
     2-scan [p44, p79] & 4-leaf [p44, p61, p79, p183], plus p181 & companion Cod. Sang. 758
     [p5, p9], alongside legacy 9th-c. Cod. Sang. 751), with ICC(2,1) >= 0.80 on word widths
     AND per-leaf FINAL - BODY deltas (+ Bland-Altman bias/LOA) and right-margin shortening.
  2. Unified minimum box filter (10x9 px, area >= 45) on BOTH E1 and E2 extractors across the
     19-scan E3 cohort (plus legacy E2 (5, 5, 14) ablation) and the stratified expanded cohort,
     with per-leaf FINAL - BODY ICC(2,1), physical-leaf cluster bootstrap 95% CIs (N_boot=2000),
     and scaled D2e_SymMask & FINAL -m/-p stroke geometry.
  3. Photometric exposure/fading OLS confound check on tok_ink_density (and all 7 sub-EVA
     stroke features) against page_bg_brightness, page_ink_darkness, page_bg_sd, and
     page_sauvola_min_delta (statsmodels OLS with leaf-clustered SEs & VIF), comparing raw
     (glyph-residualized) vs photometric-residualized hand classification.
  4. Retrospective E3 m = 147 BH-FDR closure (preserving locked e3_agent_a_payload.json
     untouched and adding the two omitted E2 slices H3_A_f58_E2 and H3_B_E2).
  5. Active PDF OCR-zone hard-block verification on pages 3, 5, 41, and 100.
"""

from __future__ import annotations

import csv
import json
import math
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import kruskal, mannwhitneyu, pearsonr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

from experiments.e2_decisive_controls.common import (
    CANONICAL_V101_PATH,
    CANONICAL_ZL_PATH,
    load_canonical,
    tokenize_glyphs,
)
from experiments.e3_visual_iconographic.cv_extractors import (
    LineSeg,
    compute_bland_altman,
    compute_crop_stroke_geometry,
    compute_icc_2_1,
    extract_words_morph_cc,
    extract_words_projection_valley,
    load_rgb_array,
    match_two_extractors,
    render_cv_qa_overlay,
)
from experiments.e3_visual_iconographic.track_e3_2_full_ms_ink_cv import (
    CSG751_LEAF_HEIGHT_MM,
    VOYNICH_LEAF_HEIGHT_MM,
    _align_folio_lines_to_cv,
    _extract_top_d2e_symmask_pairs,
    _measure_valley_at_x,
)
from experiments.e3_visual_iconographic.track_e3_3_stroke_geometry import (
    _dp_align_words,
    _perm_diff_test,
)
from experiments.e4_cryptanalysis import (
    E3_PAYLOAD_PATH,
    E4_CV_QA_DIR,
    E4_DIR,
    E4_N_BOOT,
    E4_N_PERMS,
    ICC_HARD_GATE,
    LEGACY_E2_BOX_FILTER,
    MANIFEST_PATH,
    RAW_STDOUT_DIR,
    REPO_ROOT,
    RZ_TABLE_PATH,
    UNIFIED_BOX_FILTER,
)
from voynich_lab.corpus import physical_leaf_id
from voynich_lab.ledger import apply_bh_fdr, format_exact_p, perm_p_bound
from voynich_lab.pdf_raster import DEFAULT_PDF_PATH, SafeVoynichPDF, audit_ocr_zone_scan_images

QA_VOYNICH_FOLIOS: tuple[str, ...] = ("f49r", "f58r", "f76r", "f103r", "f108r", "f111r")
GEOM_COLS: tuple[str, ...] = (
    "tok_vert_extent",
    "tok_aspect_ratio",
    "tok_ink_density",
    "tok_loops",
    "tok_upper_ink",
    "tok_lower_ink",
    "tok_width_per_eva_char",
)
GLYPH_CTRL_FORMULA = (
    "zl_len + v101_len + has_gallows + ends_m_zl + ends_y_zl + "
    "starts_qo_zl + has_a_only_zl + has_e_only_zl + C(slot)"
)
PHOTO_COLS_2: tuple[str, ...] = ("page_bg_brightness", "page_ink_darkness")
PHOTO_COLS_4: tuple[str, ...] = (
    "page_bg_brightness",
    "page_ink_darkness",
    "page_bg_sd",
    "page_sauvola_min_delta",
)


def _line_reg02b_records_with_leaf(
    lines: Sequence[LineSeg],
    *,
    page_id: str,
    leaf_id: str,
    img_w: int,
    img_h: int,
    leaf_height_mm: float,
    min_words: int = 4,
    min_span_frac: float = 0.30,
) -> list[dict[str, Any]]:
    """Extract clean within-line physical FINAL vs BODY ink-width pairs with explicit physical leaf_id."""
    mm_per_px = leaf_height_mm / max(1.0, float(img_h))
    recs: list[dict[str, Any]] = []
    for ln in lines:
        if len(ln.words) < min_words:
            continue
        span_w = ln.words[-1].x1 - ln.words[0].x0
        if span_w < img_w * min_span_frac:
            continue
        widths = np.array([w.width_px for w in ln.words], dtype=np.float64)
        if float(np.max(widths)) > 0.42 * span_w:
            continue
        body_w = widths[1:-1]
        final_w = float(widths[-1])
        init_w = float(widths[0])
        body_mean = float(np.mean(body_w))
        recs.append(
            {
                "folio": page_id,
                "physical_leaf_id": leaf_id,
                "line_idx": int(ln.line_idx),
                "n_words": int(len(ln.words)),
                "widths_px": [float(x) for x in widths.tolist()],
                "init_px": init_w,
                "body_mean_px": body_mean,
                "final_px": final_w,
                "delta_px": float(final_w - body_mean),
                "delta_mm": float((final_w - body_mean) * mm_per_px),
                "ratio_final_over_body": float(final_w / max(1.0, body_mean)),
                "mm_per_px": float(mm_per_px),
            }
        )
    return recs


def _matched_line_delta_pairs(
    m_res: dict[str, Any],
    recs_e1: Sequence[dict[str, Any]],
    recs_e2: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Pair per-line FINAL - BODY deltas on geometrically matched E1/E2 lines (both valid)."""
    by_l1 = {r["line_idx"]: r for r in recs_e1}
    by_l2 = {r["line_idx"]: r for r in recs_e2}
    pairs: list[dict[str, Any]] = []
    for l1, l2 in m_res["matched_lines"]:
        r1 = by_l1.get(int(l1.line_idx))
        r2 = by_l2.get(int(l2.line_idx))
        if r1 is not None and r2 is not None:
            pairs.append(
                {
                    "folio": r1["folio"],
                    "physical_leaf_id": r1["physical_leaf_id"],
                    "delta_e1_px": float(r1["delta_px"]),
                    "delta_e2_px": float(r2["delta_px"]),
                    "delta_e1_mm": float(r1["delta_mm"]),
                    "delta_e2_mm": float(r2["delta_mm"]),
                }
            )
    return pairs


def _summarize_reg02b_e4(
    recs: Sequence[dict[str, Any]],
    *,
    seed: int,
    n_perms: int = E4_N_PERMS,
    n_boot: int = E4_N_BOOT,
) -> dict[str, Any]:
    """Paired within-line permutation test + physical-leaf cluster bootstrap 95% CI (px & mm)."""
    if not recs:
        return {
            "n_lines": 0,
            "n_leaves": 0,
            "body_mean_px": float("nan"),
            "final_mean_px": float("nan"),
            "delta_px": float("nan"),
            "delta_px_ci95": [float("nan"), float("nan")],
            "delta_mm": float("nan"),
            "delta_mm_ci95": [float("nan"), float("nan")],
            "ratio_final_over_body": float("nan"),
            "perm_p_onesided_shorten": 1.0,
            "perm_p_onesided_str": "p = 1.0000",
            "perm_p_twosided": 1.0,
            "perm_p_twosided_str": "p = 1.0000",
            "ci_unit": "none",
        }

    deltas_px = np.array([r["delta_px"] for r in recs], dtype=np.float64)
    deltas_mm = np.array([r["delta_mm"] for r in recs], dtype=np.float64)
    ratios = np.array([r["ratio_final_over_body"] for r in recs], dtype=np.float64)
    body_px = float(np.mean([r["body_mean_px"] for r in recs]))
    final_px = float(np.mean([r["final_px"] for r in recs]))
    obs_px = float(np.mean(deltas_px))
    obs_mm = float(np.mean(deltas_mm))
    obs_ratio = float(np.mean(ratios))

    rng = np.random.default_rng(seed)
    w_arrs = [np.asarray(r["widths_px"], dtype=np.float64) for r in recs]
    w_sums = [float(np.sum(a)) for a in w_arrs]
    n_recs = len(w_arrs)
    le_cnt = 0
    abs_ge_cnt = 0
    for _ in range(n_perms):
        p_sum = 0.0
        for arr, s_val in zip(w_arrs, w_sums):
            L = len(arr)
            i_f = int(rng.integers(0, L))
            i_i = int(rng.integers(0, L - 1))
            if i_i >= i_f:
                i_i += 1
            f_p = arr[i_f]
            b_p = (s_val - f_p - arr[i_i]) / (L - 2)
            p_sum += f_p - b_p
        pm = p_sum / n_recs
        if pm <= obs_px + 1e-12:
            le_cnt += 1
        if abs(pm) >= abs(obs_px) - 1e-12:
            abs_ge_cnt += 1
    p_one, p_one_str = perm_p_bound(le_cnt, n_perms)
    p_two, p_two_str = perm_p_bound(abs_ge_cnt, n_perms)

    by_lf_px: dict[str, list[float]] = defaultdict(list)
    by_lf_mm: dict[str, list[float]] = defaultdict(list)
    for r in recs:
        lf = str(r["physical_leaf_id"])
        by_lf_px[lf].append(float(r["delta_px"]))
        by_lf_mm[lf].append(float(r["delta_mm"]))
    lf_keys = sorted(by_lf_px.keys())
    rng_b = np.random.default_rng(seed + 404)
    boots_px = np.empty(n_boot, dtype=np.float64)
    boots_mm = np.empty(n_boot, dtype=np.float64)
    if len(lf_keys) >= 2:
        lf_spx = np.array([sum(by_lf_px[k]) for k in lf_keys], dtype=np.float64)
        lf_smm = np.array([sum(by_lf_mm[k]) for k in lf_keys], dtype=np.float64)
        lf_cnt = np.array([len(by_lf_px[k]) for k in lf_keys], dtype=np.float64)
        picks = rng_b.integers(0, len(lf_keys), size=(n_boot, len(lf_keys)))
        tot_n = lf_cnt[picks].sum(axis=1)
        boots_px = lf_spx[picks].sum(axis=1) / tot_n
        boots_mm = lf_smm[picks].sum(axis=1) / tot_n
        ci_unit = "physical_leaf_cluster_bootstrap"
    else:
        picks = rng_b.integers(0, n_recs, size=(n_boot, n_recs))
        boots_px = deltas_px[picks].mean(axis=1)
        boots_mm = deltas_mm[picks].mean(axis=1)
        ci_unit = "line_bootstrap_single_leaf"

    return {
        "n_lines": int(n_recs),
        "n_leaves": int(len(lf_keys)),
        "body_mean_px": body_px,
        "final_mean_px": final_px,
        "delta_px": obs_px,
        "delta_px_ci95": [float(np.percentile(boots_px, 2.5)), float(np.percentile(boots_px, 97.5))],
        "delta_mm": obs_mm,
        "delta_mm_ci95": [float(np.percentile(boots_mm, 2.5)), float(np.percentile(boots_mm, 97.5))],
        "ratio_final_over_body": obs_ratio,
        "perm_p_onesided_shorten": p_one,
        "perm_p_onesided_str": p_one_str,
        "perm_p_twosided": p_two,
        "perm_p_twosided_str": p_two_str,
        "ci_unit": ci_unit,
    }


def _safe_icc_and_ba(x: Sequence[float], y: Sequence[float]) -> dict[str, Any]:
    xa = [float(v) for v in x]
    ya = [float(v) for v in y]
    n = len(xa)
    out: dict[str, Any] = {"n_pairs": n}
    if n >= 3:
        out["icc"] = compute_icc_2_1(xa, ya)
        out["bland_altman"] = compute_bland_altman(xa, ya)
        out["icc_status"] = "OK"
    elif n == 2:
        out["icc"] = None
        out["bland_altman"] = compute_bland_altman(xa, ya)
        out["icc_status"] = "DEGENERATE_N2_REQUIRES_GE3"
    else:
        out["icc"] = None
        out["bland_altman"] = None
        out["icc_status"] = "INSUFFICIENT_N"
    return out


def _per_leaf_delta_agreement(
    recs_e1: Sequence[dict[str, Any]],
    recs_e2: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compute per-leaf mean FINAL - BODY delta in E1 and E2 and their ICC(2,1) + Bland-Altman."""
    m1: dict[str, list[float]] = defaultdict(list)
    m2: dict[str, list[float]] = defaultdict(list)
    for r in recs_e1:
        m1[str(r["physical_leaf_id"])].append(float(r["delta_px"]))
    for r in recs_e2:
        m2[str(r["physical_leaf_id"])].append(float(r["delta_px"]))
    common = sorted(set(m1.keys()) & set(m2.keys()))
    v1 = [float(np.mean(m1[k])) for k in common]
    v2 = [float(np.mean(m2[k])) for k in common]
    ag = _safe_icc_and_ba(v1, v2)
    ag["leaves"] = common
    ag["leaf_deltas_e1_px"] = v1
    ag["leaf_deltas_e2_px"] = v2
    ag["leaf_n_lines_e1"] = [len(m1[k]) for k in common]
    ag["leaf_n_lines_e2"] = [len(m2[k]) for k in common]
    return ag


def _align_words_dp_eva(cv_words: Sequence[Any], tokens: Sequence[str], *, alphabet: str = "eva") -> tuple[list[tuple[int, int]], float]:
    """Monotonic DP word-level alignment (matches track_e3_2)."""
    nc, nt = len(cv_words), len(tokens)
    if nc == 0 or nt == 0:
        return [], float("nan")
    if nc == nt:
        pw = np.array([w.width_px for w in cv_words], dtype=np.float64)
        tw = np.array([max(1, len(tokenize_glyphs(t, alphabet))) for t in tokens], dtype=np.float64)
        r = float(pearsonr(pw, tw).statistic) if (nc >= 4 and np.std(pw) > 1e-6 and np.std(tw) > 1e-6) else 0.70
        return [(i, i) for i in range(nc)], r
    x0, x1 = float(cv_words[0].x0), float(cv_words[-1].x1)
    span = max(1.0, x1 - x0)
    c_pos = [((0.5 * (w.x0 + w.x1)) - x0) / span for w in cv_words]
    c_w = [w.width_px / span for w in cv_words]
    tlens = [max(1, len(tokenize_glyphs(t, alphabet))) for t in tokens]
    ttot = float(sum(tlens) + max(0, nt - 1))
    t_pos, t_w, acc = [], [], 0.0
    for ln in tlens:
        t_pos.append((acc + 0.5 * ln) / ttot)
        t_w.append(ln / ttot)
        acc += ln + 1.0
    skip = 0.14
    dp = np.full((nc + 1, nt + 1), 1e9, dtype=np.float64)
    bt = np.zeros((nc + 1, nt + 1), dtype=np.int8)
    dp[0, 0] = 0.0
    for i in range(1, nc + 1):
        dp[i, 0], bt[i, 0] = i * skip, 2
    for j in range(1, nt + 1):
        dp[0, j], bt[0, j] = j * skip, 3
    for i in range(1, nc + 1):
        for j in range(1, nt + 1):
            cm = dp[i - 1, j - 1] + abs(c_pos[i - 1] - t_pos[j - 1]) + 0.8 * abs(c_w[i - 1] - t_w[j - 1])
            cs1, cs2 = dp[i - 1, j] + skip, dp[i, j - 1] + skip
            if cm <= cs1 and cm <= cs2:
                dp[i, j], bt[i, j] = cm, 1
            elif cs1 <= cs2:
                dp[i, j], bt[i, j] = cs1, 2
            else:
                dp[i, j], bt[i, j] = cs2, 3
    pairs: list[tuple[int, int]] = []
    i, j = nc, nt
    while i > 0 and j > 0:
        if bt[i, j] == 1:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif bt[i, j] == 2:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    if len(pairs) < 4:
        return pairs, float("nan")
    pw = np.array([cv_words[a].width_px for a, _ in pairs], dtype=np.float64)
    tw = np.array([tlens[b] for _, b in pairs], dtype=np.float64)
    r = float(pearsonr(pw, tw).statistic) if (np.std(pw) > 1e-6 and np.std(tw) > 1e-6) else float("nan")
    return pairs, r


def _worker_process_latin_page(task: dict[str, Any]) -> dict[str, Any]:
    """Deterministic worker for a single Latin control scan at one gap_scale."""
    pkey = task["page_key"]
    leaf_id = task["physical_leaf_id"]
    img_path = Path(task["img_path"])
    height_mm = float(task["leaf_height_mm"])
    gap_scale = float(task["gap_scale"])
    min_box = tuple(task["min_box"])
    render_qa = task.get("qa_path")

    rgb = load_rgb_array(img_path)
    h, w, _ = rgb.shape
    seg1 = extract_words_projection_valley(rgb, gap_scale=gap_scale, min_box=min_box)
    seg2 = extract_words_morph_cc(rgb, gap_scale=gap_scale, min_box=min_box)
    m_res = match_two_extractors(seg1, seg2)

    r_e1 = _line_reg02b_records_with_leaf(
        seg1["lines"], page_id=pkey, leaf_id=leaf_id, img_w=w, img_h=h, leaf_height_mm=height_mm
    )
    r_e2 = _line_reg02b_records_with_leaf(
        seg2["lines"], page_id=pkey, leaf_id=leaf_id, img_w=w, img_h=h, leaf_height_mm=height_mm
    )
    ml_pairs = _matched_line_delta_pairs(m_res, r_e1, r_e2)

    qa_saved = None
    if render_qa:
        q_out = render_cv_qa_overlay(
            rgb,
            seg1,
            seg2,
            Path(render_qa),
            title=f"Latin Ctrl {pkey} ({leaf_id}) gs={gap_scale:.2f} box={min_box}",
        )
        qa_saved = q_out.relative_to(REPO_ROOT).as_posix()

    return {
        "page_key": pkey,
        "physical_leaf_id": leaf_id,
        "manuscript": task["manuscript"],
        "tier": task["tier"],
        "gap_scale": gap_scale,
        "h": int(h),
        "w": int(w),
        "box_filter_e1": list(seg1.get("box_filter_used", min_box)),
        "box_filter_e2": list(seg2.get("box_filter_used", min_box)),
        "line_pitch_e1": float(seg1["line_pitch_px"]),
        "line_pitch_e2": float(seg2["line_pitch_px"]),
        "n_lines_e1": int(seg1["n_lines"]),
        "n_lines_e2": int(seg2["n_lines"]),
        "n_words_e1": int(seg1["n_words"]),
        "n_words_e2": int(seg2["n_words"]),
        "n_matched_lines": int(m_res["n_matched_lines"]),
        "paired_widths": [(int(a), int(b)) for a, b in m_res["paired_widths"]],
        "paired_gaps": [(int(a), int(b)) for a, b in m_res["paired_gaps"]],
        "recs_e1": r_e1,
        "recs_e2": r_e2,
        "matched_line_deltas": ml_pairs,
        "photometric": {
            "page_bg_brightness": float(seg1["page_bg_brightness"]),
            "page_bg_sd": float(seg1["page_bg_sd"]),
            "page_ink_gray_med": float(seg1["page_ink_gray_med"]),
            "page_ink_darkness": float(seg1["page_ink_darkness"]),
            "page_sauvola_min_delta": float(seg1["sauvola_min_delta"]),
        },
        "qa_path": qa_saved,
    }


def _worker_process_voynich_page(task: dict[str, Any]) -> dict[str, Any]:
    """Deterministic worker for a single Voynich Yale IIIF scan (unified + optional legacy E2)."""
    folio = task["folio"]
    cur = task["currier"]
    hand = task["hand"]
    is_e3 = bool(task["is_e3_cohort"])
    rz_lang = task["rz_lang"]
    rz_dial = task["rz_dialect"]
    leaf = physical_leaf_id(folio)
    img_path = Path(task["img_path"])
    z_lines = task["z_lines"]
    v_map = task["v_map"]
    top_pairs_cur = set(tuple(x) for x in task["top_pairs_cur"])
    min_box = tuple(task["min_box"])
    legacy_box = tuple(task["legacy_box"])
    qa_path = task.get("qa_path")

    rgb = load_rgb_array(img_path)
    h, w, _ = rgb.shape
    seg1 = extract_words_projection_valley(rgb, gap_scale=0.24, min_box=min_box)
    seg2 = extract_words_morph_cc(rgb, gap_scale=0.24, min_box=min_box)
    m_res = match_two_extractors(seg1, seg2)

    r_e1 = _line_reg02b_records_with_leaf(
        seg1["lines"], page_id=folio, leaf_id=leaf, img_w=w, img_h=h, leaf_height_mm=VOYNICH_LEAF_HEIGHT_MM
    )
    r_e2 = _line_reg02b_records_with_leaf(
        seg2["lines"], page_id=folio, leaf_id=leaf, img_w=w, img_h=h, leaf_height_mm=VOYNICH_LEAF_HEIGHT_MM
    )
    ml_pairs = _matched_line_delta_pairs(m_res, r_e1, r_e2)

    legacy_r_e2: list[dict[str, Any]] = []
    if is_e3:
        seg2_leg = extract_words_morph_cc(rgb, gap_scale=0.24, min_box=legacy_box)
        legacy_r_e2 = _line_reg02b_records_with_leaf(
            seg2_leg["lines"], page_id=folio, leaf_id=leaf, img_w=w, img_h=h, leaf_height_mm=VOYNICH_LEAF_HEIGHT_MM
        )

    qa_saved = None
    if qa_path:
        q_out = render_cv_qa_overlay(
            rgb,
            seg1,
            seg2,
            Path(qa_path),
            title=f"Voynich {folio} (Cur={cur}, {hand}) box={min_box}",
        )
        qa_saved = q_out.relative_to(REPO_ROOT).as_posix()

    photo = {
        "page_bg_brightness": float(seg1["page_bg_brightness"]),
        "page_bg_sd": float(seg1["page_bg_sd"]),
        "page_ink_gray_med": float(seg1["page_ink_gray_med"]),
        "page_ink_darkness": float(seg1["page_ink_darkness"]),
        "page_sauvola_min_delta": float(seg1["sauvola_min_delta"]),
    }

    # Text-aligned measurements (REG_02B aligned, M2 disputed spaces, M3 D2e gaps, stroke geometry)
    aligned_reg02b: list[dict[str, Any]] = []
    disp_valleys: list[int] = []
    disp_spec: dict[str, list[int]] = defaultdict(list)
    cons_valleys: list[int] = []
    intra_valleys: list[int] = []
    d2e_e1_recs: list[dict[str, Any]] = []
    d2e_e1_ctrl: list[float] = []
    d2e_e2_recs: list[dict[str, Any]] = []
    d2e_e2_ctrl: list[float] = []
    token_rows: list[dict[str, Any]] = []
    n_exact_all3 = 0
    n_dp_exact = 0
    n_disp_lines = 0

    ink1 = seg1["ink_mask"]
    if z_lines and v_map:
        aligned1 = _align_folio_lines_to_cv(seg1["lines"], z_lines, v_map)
        aligned2_by_lid = {a["line_id"]: a for a in _align_folio_lines_to_cv(seg2["lines"], z_lines, v_map)}
        mm_px = VOYNICH_LEAF_HEIGHT_MM / max(1.0, float(h))

        for al in aligned1:
            cl: LineSeg = al["cv_line"]
            zt = al["zl_tokens"]
            vt = al["v101_tokens"]

            is_zl_v1_exact = (al["n_zl"] == al["n_v101"]) and (al["n_zl"] >= 4) and (abs(al["n_cv"] - al["n_zl"]) <= 2)
            if is_zl_v1_exact:
                wpairs1, r_dp1 = _align_words_dp_eva(cl.words, zt, alphabet="eva")
                if not math.isnan(r_dp1) and r_dp1 >= 0.60:
                    if al["exact_1to1_all3"]:
                        n_exact_all3 += 1
                    n_dp_exact += 1
                    tok_to_cv = {ti: ci for ci, ti in wpairs1}

                    if 0 in tok_to_cv and (len(zt) - 1) in tok_to_cv and len(wpairs1) >= 4:
                        body_ws = [cl.words[tok_to_cv[k]].width_px for k in range(1, len(zt) - 1) if k in tok_to_cv]
                        fin_w = float(cl.words[tok_to_cv[len(zt) - 1]].width_px)
                        init_w = float(cl.words[tok_to_cv[0]].width_px)
                        if len(body_ws) >= 2:
                            b_mu = float(np.mean(body_ws))
                            aligned_reg02b.append(
                                {
                                    "folio": folio,
                                    "physical_leaf_id": leaf,
                                    "line_idx": int(cl.line_idx),
                                    "n_words": len(body_ws) + 2,
                                    "widths_px": [init_w] + [float(x) for x in body_ws] + [fin_w],
                                    "body_mean_px": b_mu,
                                    "final_px": fin_w,
                                    "delta_px": float(fin_w - b_mu),
                                    "delta_mm": float((fin_w - b_mu) * mm_px),
                                    "ratio_final_over_body": float(fin_w / max(1.0, b_mu)),
                                }
                            )

                    line_top_g1: list[tuple[str, float]] = []
                    line_ctrl_g1: list[float] = []
                    for idx_p in range(len(zt) - 1):
                        if idx_p in tok_to_cv and (idx_p + 1) in tok_to_cv and tok_to_cv[idx_p + 1] == tok_to_cv[idx_p] + 1:
                            pair = (zt[idx_p], zt[idx_p + 1])
                            g_px = float(cl.gaps_px[tok_to_cv[idx_p]])
                            if pair in top_pairs_cur:
                                line_top_g1.append((f"{pair[0]}|{pair[1]}", g_px))
                            else:
                                line_ctrl_g1.append(g_px)
                                d2e_e1_ctrl.append(g_px)
                    if line_top_g1 and line_ctrl_g1:
                        ctrl_mu = float(np.mean(line_ctrl_g1))
                        lmed = float(np.median(cl.gaps_px))
                        for pstr, tg in line_top_g1:
                            d2e_e1_recs.append(
                                {
                                    "folio": folio,
                                    "physical_leaf_id": leaf,
                                    "currier": cur,
                                    "line_id": al["line_id"],
                                    "pair": pstr,
                                    "gap_px": tg,
                                    "ctrl_mean_px": ctrl_mu,
                                    "delta_px": float(tg - ctrl_mu),
                                    "line_med_gap_px": lmed,
                                }
                            )

                    al2 = aligned2_by_lid.get(al["line_id"])
                    if al2 and abs(al2["n_cv"] - al2["n_zl"]) <= 2:
                        cl2: LineSeg = al2["cv_line"]
                        wpairs2, r_dp2 = _align_words_dp_eva(cl2.words, zt, alphabet="eva")
                        if not math.isnan(r_dp2) and r_dp2 >= 0.60:
                            t2c2 = {ti: ci for ci, ti in wpairs2}
                            lt2: list[tuple[str, float]] = []
                            lc2: list[float] = []
                            for idx_p in range(len(zt) - 1):
                                if idx_p in t2c2 and (idx_p + 1) in t2c2 and t2c2[idx_p + 1] == t2c2[idx_p] + 1:
                                    g2 = float(cl2.gaps_px[t2c2[idx_p]])
                                    pair = (zt[idx_p], zt[idx_p + 1])
                                    if pair in top_pairs_cur:
                                        lt2.append((f"{pair[0]}|{pair[1]}", g2))
                                    else:
                                        lc2.append(g2)
                                        d2e_e2_ctrl.append(g2)
                            if lt2 and lc2:
                                c2_mu = float(np.mean(lc2))
                                for pstr, tg in lt2:
                                    d2e_e2_recs.append(
                                        {
                                            "folio": folio,
                                            "physical_leaf_id": leaf,
                                            "currier": cur,
                                            "line_id": al["line_id"],
                                            "pair": pstr,
                                            "gap_px": tg,
                                            "ctrl_mean_px": c2_mu,
                                            "delta_px": float(tg - c2_mu),
                                        }
                                    )

                # Stroke geometry rows (exact E3.3 alignment operator for direct 19-scan comparability!)
                wp_g, r_g = _dp_align_words(cl.words, zt)
                if not math.isnan(r_g) and r_g >= 0.60:
                    ref_h = float(np.median([wb.height_px for wb in cl.words]))
                    if ref_h >= 8.0:
                        for ci, idx in wp_g:
                            wb = cl.words[ci]
                            zw = zt[idx]
                            vw = vt[idx]
                            slot = "INIT" if idx == 0 else ("FINAL" if idx == len(zt) - 1 else "BODY")
                            full_crop = ink1[cl.y0 : cl.y1, wb.x0 : wb.x1]
                            tail_w = max(12, int(round(wb.width_px * 0.35)))
                            tx0 = max(wb.x0, wb.x1 - tail_w)
                            tail_crop = ink1[cl.y0 : cl.y1, tx0 : wb.x1]
                            fg = compute_crop_stroke_geometry(full_crop, ref_x_height=ref_h)
                            tg = compute_crop_stroke_geometry(tail_crop, ref_x_height=ref_h)
                            if math.isnan(fg["vertical_extent_ratio"]) or math.isnan(tg["vertical_extent_ratio"]):
                                continue
                            v_glyphs = tokenize_glyphs(vw, "v101")
                            token_rows.append(
                                {
                                    "folio": folio,
                                    "physical_leaf_id": leaf,
                                    "is_e3_cohort": int(is_e3),
                                    "hand": hand,
                                    "currier": cur,
                                    "rz_lang": rz_lang,
                                    "rz_dialect": rz_dial,
                                    "slot": slot,
                                    "zl_len": len(zw),
                                    "v101_len": len(v_glyphs),
                                    "has_gallows": int(any(ch in zw for ch in ("k", "t", "p", "f"))),
                                    "ends_m_zl": int(zw.endswith("m")),
                                    "ends_p_v1": int(bool(v_glyphs) and v_glyphs[-1] == "p"),
                                    "ends_y_zl": int(zw.endswith("y")),
                                    "starts_qo_zl": int(zw.startswith("qo")),
                                    "has_a_only_zl": int(("a" in zw) and ("e" not in zw)),
                                    "has_e_only_zl": int(("e" in zw) and ("a" not in zw)),
                                    "has_a_only_v1": int(("a" in v_glyphs) and ("c" not in v_glyphs)),
                                    "has_c_only_v1": int(("c" in v_glyphs) and ("a" not in v_glyphs)),
                                    "tok_width_norm": float(fg["width_px"] / ref_h),
                                    "tok_width_per_eva_char": float(fg["width_px"] / max(1, len(zw))),
                                    "tok_width_per_v101_glyph": float(fg["width_px"] / max(1, len(v_glyphs))),
                                    "tok_vert_extent": float(fg["vertical_extent_ratio"]),
                                    "tok_aspect_ratio": float(fg["aspect_ratio"]),
                                    "tok_ink_density": float(fg["ink_density"]),
                                    "tok_loops": float(fg["n_enclosed_loops"]),
                                    "tok_upper_ink": float(fg["upper_ink_frac"]),
                                    "tok_lower_ink": float(fg["lower_ink_frac"]),
                                    "tail_vert_extent": float(tg["vertical_extent_ratio"]),
                                    "tail_aspect_ratio": float(tg["aspect_ratio"]),
                                    "tail_ink_density": float(tg["ink_density"]),
                                    "tail_loops": float(tg["n_enclosed_loops"]),
                                    "tail_upper_ink": float(tg["upper_ink_frac"]),
                                    "tail_lower_ink": float(tg["lower_ink_frac"]),
                                    **photo,
                                }
                            )

            # M2: v101-disputed spaces
            if al["is_v101_split_disputed"]:
                _, r_z = _align_words_dp_eva(cl.words, zt, alphabet="eva")
                if math.isnan(r_z) or r_z < 0.50:
                    continue
                n_disp_lines += 1
                line_x0 = cl.words[0].x0
                line_x1 = cl.words[-1].x1
                line_span = max(1, line_x1 - line_x0)
                band_ink = ink1[cl.y0 : cl.y1, :]
                eq_half = max(6, min(14, int(round(0.30 * (cl.y1 - cl.y0)))))
                z_lens = [max(1, len(w)) for w in zt]
                v_lens = [max(1, len(tokenize_glyphs(w, "v101"))) for w in vt]
                z_tot = sum(z_lens)
                v_tot = sum(v_lens)
                z_bfracs = [sum(z_lens[: k + 1]) / z_tot for k in range(len(z_lens) - 1)]
                for k_g in range(len(cl.words) - 1):
                    gx_mid = int(0.5 * (cl.words[k_g].x1 + cl.words[k_g + 1].x0))
                    cv_w, _ = _measure_valley_at_x(band_ink, gx_mid, half_search=eq_half)
                    if cv_w > 0:
                        cons_valleys.append(int(cv_w))
                for wb in cl.words:
                    if wb.width_px >= 50:
                        mid_x = int(0.5 * (wb.x0 + wb.x1))
                        iv_w, _ = _measure_valley_at_x(band_ink, mid_x, half_search=eq_half)
                        intra_valleys.append(int(iv_w))
                for j_b in range(len(vt) - 1):
                    v_frac = sum(v_lens[: j_b + 1]) / v_tot
                    min_dist = min((abs(v_frac - zf) for zf in z_bfracs), default=1.0)
                    if min_dist > 0.035:
                        x_est = int(round(line_x0 + v_frac * line_span))
                        val_w, _ = _measure_valley_at_x(band_ink, x_est, half_search=eq_half)
                        disp_valleys.append(int(val_w))
                        p_key = f"{vt[j_b]}|{vt[j_b + 1]}"
                        if p_key in {"8|am", "s|am", "oy|am", "o|am", "4|am", "8|an"}:
                            disp_spec[p_key].append(int(val_w))

    return {
        "folio": folio,
        "physical_leaf_id": leaf,
        "currier": cur,
        "hand": hand,
        "is_e3_cohort": is_e3,
        "h": int(h),
        "w": int(w),
        "box_filter_e1": list(seg1.get("box_filter_used", min_box)),
        "box_filter_e2": list(seg2.get("box_filter_used", min_box)),
        "line_pitch_e1": float(seg1["line_pitch_px"]),
        "n_lines_e1": int(seg1["n_lines"]),
        "n_lines_e2": int(seg2["n_lines"]),
        "n_words_e1": int(seg1["n_words"]),
        "n_words_e2": int(seg2["n_words"]),
        "paired_widths": [(int(a), int(b)) for a, b in m_res["paired_widths"]],
        "paired_gaps": [(int(a), int(b)) for a, b in m_res["paired_gaps"]],
        "recs_e1": r_e1,
        "recs_e2": r_e2,
        "legacy_recs_e2": legacy_r_e2,
        "matched_line_deltas": ml_pairs,
        "aligned_reg02b": aligned_reg02b,
        "n_exact_all3": int(n_exact_all3),
        "n_dp_exact": int(n_dp_exact),
        "n_disp_lines": int(n_disp_lines),
        "disp_valleys": disp_valleys,
        "disp_spec": dict(disp_spec),
        "cons_valleys": cons_valleys,
        "intra_valleys": intra_valleys,
        "d2e_e1_recs": d2e_e1_recs,
        "d2e_e1_ctrl": d2e_e1_ctrl,
        "d2e_e2_recs": d2e_e2_recs,
        "d2e_e2_ctrl": d2e_e2_ctrl,
        "token_rows": token_rows,
        "photometric": photo,
        "qa_path": qa_saved,
    }


def _folio_para_lines(canon: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    by_fl: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    order: list[tuple[str, str]] = []
    for t in canon["tokens"]:
        if t["text_class"] == "running_paragraph" and not t["has_illegible"] and t["token"]:
            k = (str(t["folio"]), str(t["line_id"]))
            if k not in by_fl:
                order.append(k)
            by_fl[k].append(t)
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fol, lid in order:
        items = by_fl[(fol, lid)]
        out[fol].append({"folio": fol, "line_id": lid, "tokens": [str(x["token"]) for x in items]})
    return out


def _summarize_latin_subset(
    page_results: Sequence[dict[str, Any]],
    *,
    seed: int,
    n_perms: int = E4_N_PERMS,
    n_boot: int = E4_N_BOOT,
) -> dict[str, Any]:
    pw: list[tuple[int, int]] = []
    pg: list[tuple[int, int]] = []
    r1: list[dict[str, Any]] = []
    r2: list[dict[str, Any]] = []
    mld: list[dict[str, Any]] = []
    for pr in page_results:
        pw.extend(pr["paired_widths"])
        pg.extend(pr["paired_gaps"])
        r1.extend(pr["recs_e1"])
        r2.extend(pr["recs_e2"])
        mld.extend(pr["matched_line_deltas"])

    width_ag = _safe_icc_and_ba([a for a, _ in pw], [b for _, b in pw])
    gap_ag = _safe_icc_and_ba([a for a, _ in pg], [b for _, b in pg])
    line_d_ag = _safe_icc_and_ba([d["delta_e1_px"] for d in mld], [d["delta_e2_px"] for d in mld])
    leaf_d_ag = _per_leaf_delta_agreement(r1, r2)
    reg_e1 = _summarize_reg02b_e4(r1, seed=seed + 1, n_perms=n_perms, n_boot=n_boot)
    reg_e2 = _summarize_reg02b_e4(r2, seed=seed + 2, n_perms=n_perms, n_boot=n_boot)

    w_icc = width_ag["icc"]["icc_2_1"] if width_ag["icc"] else float("nan")
    g_icc = gap_ag["icc"]["icc_2_1"] if gap_ag["icc"] else float("nan")
    lf_icc = leaf_d_ag["icc"]["icc_2_1"] if leaf_d_ag["icc"] else float("nan")

    return {
        "pages": [pr["page_key"] for pr in page_results],
        "n_pages": len(page_results),
        "n_leaves": len({pr["physical_leaf_id"] for pr in page_results}),
        "width_agreement": width_ag,
        "gap_agreement": gap_ag,
        "line_delta_agreement": line_d_ag,
        "leaf_delta_agreement": leaf_d_ag,
        "reg02b_e1": reg_e1,
        "reg02b_e2": reg_e2,
        "width_icc_ge_gate": bool(math.isfinite(w_icc) and w_icc >= ICC_HARD_GATE),
        "gap_icc_ge_gate": bool(math.isfinite(g_icc) and g_icc >= ICC_HARD_GATE),
        "leaf_delta_icc_ge_gate": bool(math.isfinite(lf_icc) and lf_icc >= ICC_HARD_GATE),
        "shortening_e1_p_lt_005": bool(reg_e1["delta_px"] < 0 and reg_e1["perm_p_onesided_shorten"] < 0.05),
        "shortening_e2_p_lt_005": bool(reg_e2["delta_px"] < 0 and reg_e2["perm_p_onesided_shorten"] < 0.05),
        "raw_widths_e1": [int(a) for a, _ in pw],
        "raw_widths_e2": [int(b) for _, b in pw],
    }


def _d2e_gap_stats_with_boot(
    recs: Sequence[dict[str, Any]],
    ctrl_gaps: Sequence[float],
    *,
    seed: int,
    n_perms: int = E4_N_PERMS,
    n_boot: int = E4_N_BOOT,
) -> dict[str, Any]:
    if len(recs) < 3:
        return {
            "n_top_occ": len(recs),
            "n_leaves_with_occ": len({r["physical_leaf_id"] for r in recs}),
            "n_ctrl_occ": len(ctrl_gaps),
            "paired_delta_px": float("nan"),
            "paired_delta_ci95": [float("nan"), float("nan")],
            "perm_p": 1.0,
            "perm_p_str": "p = 1.0000",
        }
    top_g = np.array([r["gap_px"] for r in recs], dtype=np.float64)
    da = np.array([r["delta_px"] for r in recs], dtype=np.float64)
    obs = float(np.mean(da))
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perms):
        pm = float(np.mean(rng.choice([-1.0, 1.0], size=len(da)) * da))
        if abs(pm) >= abs(obs) - 1e-12:
            ge += 1
    pv, ps = perm_p_bound(ge, n_perms)

    by_lf: dict[str, list[float]] = defaultdict(list)
    for r in recs:
        by_lf[str(r["physical_leaf_id"])].append(float(r["delta_px"]))
    lf_keys = sorted(by_lf.keys())
    rng_b = np.random.default_rng(seed + 505)
    if len(lf_keys) >= 2:
        lf_s = np.array([sum(by_lf[k]) for k in lf_keys], dtype=np.float64)
        lf_n = np.array([len(by_lf[k]) for k in lf_keys], dtype=np.float64)
        picks = rng_b.integers(0, len(lf_keys), size=(n_boot, len(lf_keys)))
        boots = lf_s[picks].sum(axis=1) / lf_n[picks].sum(axis=1)
        ci_unit = "physical_leaf_cluster_bootstrap"
    else:
        picks = rng_b.integers(0, len(da), size=(n_boot, len(da)))
        boots = da[picks].mean(axis=1)
        ci_unit = "occ_bootstrap_single_leaf"

    return {
        "n_top_occ": int(len(recs)),
        "n_leaves_with_occ": int(len(lf_keys)),
        "n_ctrl_occ": int(len(ctrl_gaps)),
        "top_mean_px": float(np.mean(top_g)),
        "top_median_px": float(np.median(top_g)),
        "ctrl_mean_px": float(np.mean(ctrl_gaps)) if ctrl_gaps else float("nan"),
        "ctrl_median_px": float(np.median(ctrl_gaps)) if ctrl_gaps else float("nan"),
        "ratio_top_to_ctrl": float(np.mean(top_g) / max(1e-6, float(np.mean(ctrl_gaps)))) if ctrl_gaps else float("nan"),
        "paired_delta_px": obs,
        "paired_delta_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "ci_unit": ci_unit,
        "perm_p": pv,
        "perm_p_str": ps,
    }


def _summarize_voynich_cohort(
    page_results: Sequence[dict[str, Any]],
    *,
    seed: int,
    n_perms: int = E4_N_PERMS,
    n_boot: int = E4_N_BOOT,
) -> dict[str, Any]:
    pw_all: list[tuple[int, int]] = []
    pg_all: list[tuple[int, int]] = []
    pw_a: list[tuple[int, int]] = []
    pw_b: list[tuple[int, int]] = []
    mld_all: list[dict[str, Any]] = []

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    disp_v: list[int] = []
    cons_v: list[int] = []
    intra_v: list[int] = []
    disp_spec: dict[str, list[int]] = defaultdict(list)
    d2e_e1_recs: list[dict[str, Any]] = []
    d2e_e1_ctrl: list[float] = []
    d2e_e2_recs: list[dict[str, Any]] = []
    d2e_e2_ctrl: list[float] = []
    n_exact_all3 = 0
    n_dp_exact = 0
    n_disp_lines = 0

    for pr in page_results:
        fol = pr["folio"]
        cur = pr["currier"]
        hand = pr["hand"]
        pw_all.extend(pr["paired_widths"])
        pg_all.extend(pr["paired_gaps"])
        if cur == "A":
            pw_a.extend(pr["paired_widths"])
        elif cur == "B":
            pw_b.extend(pr["paired_widths"])
        mld_all.extend(pr["matched_line_deltas"])

        r1, r2, ra = pr["recs_e1"], pr["recs_e2"], pr["aligned_reg02b"]
        buckets["ALL_E1"].extend(r1)
        buckets["ALL_E2"].extend(r2)
        if cur == "B":
            buckets["Currier_B_E1"].extend(r1)
            buckets["Currier_B_E2"].extend(r2)
            buckets["Currier_B_Aligned"].extend(ra)
        elif cur == "A":
            buckets["Currier_A_E1"].extend(r1)
            buckets["Currier_A_E2"].extend(r2)
            buckets["Currier_A_Aligned"].extend(ra)
        if fol in {"f58r", "f58v"}:
            buckets["H3_A_f58_E1"].extend(r1)
            buckets["H3_A_f58_E2"].extend(r2)
            buckets["H3_A_f58_Aligned"].extend(ra)
        elif hand == "H3" and cur == "B":
            buckets["H3_B_E1"].extend(r1)
            buckets["H3_B_E2"].extend(r2)
            buckets["H3_B_Aligned"].extend(ra)

        n_exact_all3 += pr["n_exact_all3"]
        n_dp_exact += pr["n_dp_exact"]
        n_disp_lines += pr["n_disp_lines"]
        disp_v.extend(pr["disp_valleys"])
        cons_v.extend(pr["cons_valleys"])
        intra_v.extend(pr["intra_valleys"])
        for k, vals in pr["disp_spec"].items():
            disp_spec[k].extend(vals)
        d2e_e1_recs.extend(pr["d2e_e1_recs"])
        d2e_e1_ctrl.extend(pr["d2e_e1_ctrl"])
        d2e_e2_recs.extend(pr["d2e_e2_recs"])
        d2e_e2_ctrl.extend(pr["d2e_e2_ctrl"])

    slices_order = (
        "Currier_B_E1",
        "Currier_B_E2",
        "Currier_A_E1",
        "Currier_A_E2",
        "H3_A_f58_E1",
        "H3_A_f58_E2",
        "H3_B_E1",
        "H3_B_E2",
        "Currier_B_Aligned",
        "Currier_A_Aligned",
        "H3_A_f58_Aligned",
        "H3_B_Aligned",
    )
    reg02b_slices = {
        sk: _summarize_reg02b_e4(buckets[sk], seed=seed + 10 + i, n_perms=n_perms, n_boot=n_boot)
        for i, sk in enumerate(slices_order)
    }

    disp_arr = np.asarray(disp_v, dtype=np.float64)
    cons_arr = np.asarray(cons_v, dtype=np.float64)
    intra_arr = np.asarray(intra_v, dtype=np.float64)
    if len(disp_arr) >= 5 and len(cons_arr) >= 5:
        p_dc, p_dc_s = format_exact_p(float(mannwhitneyu(disp_arr, cons_arr, alternative="two-sided").pvalue), floor_n=n_perms)
        p_di, p_di_s = format_exact_p(float(mannwhitneyu(disp_arr, intra_arr, alternative="two-sided").pvalue), floor_n=n_perms) if len(intra_arr) >= 5 else (1.0, "p = 1.0000")
    else:
        p_dc, p_dc_s, p_di, p_di_s = 1.0, "p = 1.0000", 1.0, "p = 1.0000"

    d2e_e1_b = [r for r in d2e_e1_recs if r["currier"] == "B"]
    d2e_e1_a = [r for r in d2e_e1_recs if r["currier"] == "A"]

    return {
        "n_pages": len(page_results),
        "n_leaves": len({pr["physical_leaf_id"] for pr in page_results}),
        "pages": [pr["folio"] for pr in page_results],
        "width_agreement_all": _safe_icc_and_ba([a for a, _ in pw_all], [b for _, b in pw_all]),
        "gap_agreement_all": _safe_icc_and_ba([a for a, _ in pg_all], [b for _, b in pg_all]),
        "width_agreement_cur_a": _safe_icc_and_ba([a for a, _ in pw_a], [b for _, b in pw_a]),
        "width_agreement_cur_b": _safe_icc_and_ba([a for a, _ in pw_b], [b for _, b in pw_b]),
        "line_delta_agreement": _safe_icc_and_ba([d["delta_e1_px"] for d in mld_all], [d["delta_e2_px"] for d in mld_all]),
        "leaf_delta_agreement": _per_leaf_delta_agreement(buckets["ALL_E1"], buckets["ALL_E2"]),
        "reg02b_slices": reg02b_slices,
        "v101_disputed_spaces": {
            "n_disputed_lines_aligned": int(n_disp_lines),
            "n_v101_disputed_boundaries": int(len(disp_arr)),
            "disputed_gap_mean_px": float(np.mean(disp_arr)) if len(disp_arr) else float("nan"),
            "disputed_gap_median_px": float(np.median(disp_arr)) if len(disp_arr) else float("nan"),
            "disputed_zero_gap_pct": float(100.0 * np.mean(disp_arr <= 2.0)) if len(disp_arr) else float("nan"),
            "consensus_space_mean_px": float(np.mean(cons_arr)) if len(cons_arr) else float("nan"),
            "intraword_gap_mean_px": float(np.mean(intra_arr)) if len(intra_arr) else float("nan"),
            "ratio_disputed_to_consensus": float(np.mean(disp_arr) / max(1e-6, float(np.mean(cons_arr)))) if len(disp_arr) and len(cons_arr) else float("nan"),
            "mwu_disputed_vs_consensus_p": p_dc,
            "mwu_disputed_vs_consensus_p_str": p_dc_s,
            "mwu_disputed_vs_intraword_p": p_di,
            "mwu_disputed_vs_intraword_p_str": p_di_s,
            "specific_pairs": {
                k: {"n": len(v), "mean_px": float(np.mean(v)), "median_px": float(np.median(v))}
                for k, v in sorted(disp_spec.items())
            },
        },
        "d2e_symmask_gaps": {
            "n_exact_1to1_lines_aligned": int(n_exact_all3),
            "n_dp_aligned_zl_v101_exact_lines": int(n_dp_exact),
            "extractor_1_all": _d2e_gap_stats_with_boot(d2e_e1_recs, d2e_e1_ctrl, seed=seed + 201, n_perms=n_perms, n_boot=n_boot),
            "extractor_2_all": _d2e_gap_stats_with_boot(d2e_e2_recs, d2e_e2_ctrl, seed=seed + 202, n_perms=n_perms, n_boot=n_boot),
            "extractor_1_currier_b": _d2e_gap_stats_with_boot(d2e_e1_b, d2e_e1_ctrl, seed=seed + 203, n_perms=n_perms, n_boot=n_boot),
            "extractor_1_currier_a": _d2e_gap_stats_with_boot(d2e_e1_a, d2e_e1_ctrl, seed=seed + 204, n_perms=n_perms, n_boot=n_boot),
            "sample_pairs": d2e_e1_recs[:15],
        },
    }


def _loplo_geom_classify(
    sub_df: pd.DataFrame,
    feat_cols: Sequence[str],
    target_col: str,
    *,
    seed: int,
    n_perms: int = E4_N_PERMS,
) -> dict[str, Any]:
    leaf_agg = (
        sub_df.groupby("physical_leaf_id")
        .agg(target=(target_col, "first"), **{c: (c, "mean") for c in feat_cols})
        .reset_index()
    )
    X = leaf_agg[list(feat_cols)].to_numpy(dtype=np.float64)
    y = leaf_agg["target"].to_numpy()
    uniq_c = sorted(set(y))
    if len(uniq_c) < 2 or len(leaf_agg) < 6 or not np.all(np.isfinite(X)):
        return {
            "n_leaves": int(len(leaf_agg)),
            "classes": {str(c): int(np.sum(y == c)) for c in uniq_c},
            "loplo_logreg_bal_acc": float("nan"),
            "loplo_centroid_bal_acc": float("nan"),
            "perm_p": 1.0,
            "perm_p_str": "p = 1.0000",
        }

    preds_lr = np.empty_like(y)
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        sc = StandardScaler()
        X_tr = sc.fit_transform(X[tr])
        X_te = sc.transform(X[i : i + 1])
        clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=300, random_state=seed)
        clf.fit(X_tr, y[tr])
        preds_lr[i] = clf.predict(X_te)[0]
    obs_lr = float(balanced_accuracy_score(y, preds_lr))

    def _loo_cent(yv: np.ndarray) -> float:
        preds = np.empty_like(yv)
        for i in range(len(yv)):
            tr = np.arange(len(yv)) != i
            mu_tr = X[tr].mean(axis=0)
            sd_tr = np.maximum(1e-6, X[tr].std(axis=0))
            Xs = (X - mu_tr) / sd_tr
            best_c, best_d = None, 1e18
            for c in uniq_c:
                cmask = tr & (yv == c)
                if not np.any(cmask):
                    continue
                d = float(np.sum((Xs[i] - Xs[cmask].mean(axis=0)) ** 2))
                if d < best_d:
                    best_d = d
                    best_c = c
            preds[i] = best_c
        return float(balanced_accuracy_score(yv, preds))

    obs_cent = _loo_cent(y)
    rng = np.random.default_rng(seed)
    ge = sum(1 for _ in range(n_perms) if _loo_cent(rng.permutation(y)) >= obs_cent - 1e-12)
    pv, ps = perm_p_bound(ge, n_perms)
    return {
        "n_leaves": int(len(leaf_agg)),
        "classes": {str(c): int(np.sum(y == c)) for c in uniq_c},
        "loplo_logreg_bal_acc": obs_lr,
        "loplo_centroid_bal_acc": obs_cent,
        "perm_p": pv,
        "perm_p_str": ps,
    }


def _run_stroke_and_exposure_audit(
    df_all: pd.DataFrame,
    *,
    label: str,
    seed: int,
    n_perms: int = E4_N_PERMS,
) -> dict[str, Any]:
    """Run FINAL -m/-p, a/e, and photometric exposure OLS (raw vs double-residualized) on a token cohort."""
    n_tok = int(len(df_all))
    n_leaves = int(df_all["physical_leaf_id"].nunique()) if n_tok else 0
    if n_tok == 0:
        return {"label": label, "n_aligned_tokens": 0, "n_physical_leaves": 0}

    # 1. FINAL -m / -p flourish vs contraction
    fin_m = df_all[(df_all["slot"] == "FINAL") & (df_all["ends_m_zl"] == 1)]
    fin_nonm = df_all[(df_all["slot"] == "FINAL") & (df_all["ends_m_zl"] == 0)]
    body_nonm = df_all[(df_all["slot"] == "BODY") & (df_all["ends_m_zl"] == 0)]
    fin_p = df_all[(df_all["slot"] == "FINAL") & (df_all["ends_p_v1"] == 1)]
    fin_nonp = df_all[(df_all["slot"] == "FINAL") & (df_all["ends_p_v1"] == 0)]
    fin_all = df_all[df_all["slot"] == "FINAL"]
    mp_agree = float(np.mean(fin_all["ends_m_zl"] == fin_all["ends_p_v1"])) if len(fin_all) else float("nan")

    flourish_cols = (
        "tail_vert_extent",
        "tail_upper_ink",
        "tail_lower_ink",
        "tail_aspect_ratio",
        "tail_ink_density",
        "tail_loops",
        "tok_width_norm",
        "tok_width_per_eva_char",
        "tok_vert_extent",
    )
    flourish = {
        "counts": {
            "final_m_zl": int(len(fin_m)),
            "final_nonm_zl": int(len(fin_nonm)),
            "body_nonm_zl": int(len(body_nonm)),
            "final_p_v101": int(len(fin_p)),
            "n_leaves_with_final_m": int(fin_m["physical_leaf_id"].nunique()) if len(fin_m) else 0,
            "zl_m_v101_p_final_agreement": mp_agree,
        },
        "final_m_vs_final_nonm_zl": {},
        "final_m_vs_body_nonm_zl": {},
        "final_p_vs_final_nonp_v101": {},
    }
    for i_m, col in enumerate(flourish_cols):
        flourish["final_m_vs_final_nonm_zl"][col] = _perm_diff_test(
            fin_m[col].to_numpy(dtype=np.float64), fin_nonm[col].to_numpy(dtype=np.float64), seed=seed + 100 + i_m, n_perms=n_perms
        )
        flourish["final_m_vs_body_nonm_zl"][col] = _perm_diff_test(
            fin_m[col].to_numpy(dtype=np.float64), body_nonm[col].to_numpy(dtype=np.float64), seed=seed + 200 + i_m, n_perms=n_perms
        )
        flourish["final_p_vs_final_nonp_v101"][col] = _perm_diff_test(
            fin_p[col].to_numpy(dtype=np.float64), fin_nonp[col].to_numpy(dtype=np.float64), seed=seed + 300 + i_m, n_perms=n_perms
        )

    # 2. a/e (ZL) and a/c (v101)
    ae_sub = df_all[(df_all["slot"] == "BODY") & (df_all["zl_len"].between(4, 6))]
    a_zl = ae_sub[ae_sub["has_a_only_zl"] == 1]
    e_zl = ae_sub[ae_sub["has_e_only_zl"] == 1]
    ac_sub = df_all[(df_all["slot"] == "BODY") & (df_all["v101_len"].between(3, 5))]
    a_v1 = ac_sub[ac_sub["has_a_only_v1"] == 1]
    c_v1 = ac_sub[ac_sub["has_c_only_v1"] == 1]
    ae_geom: dict[str, Any] = {"zl_a_vs_e": {}, "v101_a_vs_c": {}}
    for i_m, col in enumerate(("tok_width_per_eva_char", "tok_width_per_v101_glyph", "tok_vert_extent", "tok_aspect_ratio", "tok_ink_density", "tok_loops")):
        ae_geom["zl_a_vs_e"][col] = _perm_diff_test(
            a_zl[col].to_numpy(dtype=np.float64), e_zl[col].to_numpy(dtype=np.float64), seed=seed + 400 + i_m, n_perms=n_perms
        )
        ae_geom["v101_a_vs_c"][col] = _perm_diff_test(
            a_v1[col].to_numpy(dtype=np.float64), c_v1[col].to_numpy(dtype=np.float64), seed=seed + 450 + i_m, n_perms=n_perms
        )

    # 3. Photometric exposure/fading OLS (H1/H2/H3, excluding singleton/tiny H5 from Wald/KW)
    h5_leaves = sorted(df_all[df_all["hand"] == "H5"]["physical_leaf_id"].unique().tolist())
    df_c = df_all[df_all["hand"].isin(["H1", "H2", "H3"]) & df_all["currier"].isin(["A", "B"])].copy()
    need_cols = list(GEOM_COLS) + list(PHOTO_COLS_4)
    df_c = df_c.dropna(subset=need_cols).reset_index(drop=True)

    # Compute VIF for the 4 photometric predictors (on page-level unique rows and token-level)
    pg_df = df_c.groupby("folio").agg(
        physical_leaf_id=("physical_leaf_id", "first"),
        hand=("hand", "first"),
        currier=("currier", "first"),
        **{p: (p, "first") for p in PHOTO_COLS_4},
    ).reset_index()

    def _compute_vifs(frame: pd.DataFrame, cols: Sequence[str]) -> dict[str, float]:
        X_mat = sm.add_constant(frame[list(cols)].to_numpy(dtype=np.float64))
        out_v: dict[str, float] = {}
        for idx, c in enumerate(cols, start=1):
            try:
                out_v[c] = float(variance_inflation_factor(X_mat, idx))
            except Exception:  # noqa: BLE001
                out_v[c] = float("nan")
        return out_v

    vif_tok_4 = _compute_vifs(df_c, PHOTO_COLS_4)
    vif_tok_2 = _compute_vifs(df_c, PHOTO_COLS_2)

    # Check if photometric exposure itself varies across hands (leaf-level KW)
    photo_by_hand: dict[str, Any] = {}
    for ip, pc in enumerate(PHOTO_COLS_4):
        lf_p = pg_df.groupby("physical_leaf_id").agg(hand=("hand", "first"), val=(pc, "mean")).reset_index()
        lv = lf_p["val"].to_numpy(dtype=np.float64)
        lh = lf_p["hand"].to_numpy()
        grps = [lv[lh == g] for g in ("H1", "H2", "H3") if np.any(lh == g)]
        h_obs = float(kruskal(*grps).statistic) if len(grps) >= 2 else 0.0
        rng_p = np.random.default_rng(seed + 520 + ip)
        ge = 0
        for _ in range(n_perms):
            ph = rng_p.permutation(lh)
            gp = [lv[ph == g] for g in ("H1", "H2", "H3") if np.any(ph == g)]
            if len(gp) >= 2 and float(kruskal(*gp).statistic) >= h_obs - 1e-12:
                ge += 1
        pv, ps = perm_p_bound(ge, n_perms)
        photo_by_hand[pc] = {
            "hand_means": {g: float(np.mean(lv[lh == g])) for g in ("H1", "H2", "H3") if np.any(lh == g)},
            "kw_stat": h_obs,
            "leaf_perm_p": pv,
            "leaf_perm_p_str": ps,
        }

    # Direct tok_ink_density ~ page_bg_brightness + page_ink_darkness OLS (unresidualized & leaf-clustered)
    def _pack_ols(fit: Any, predictors: Sequence[str]) -> dict[str, Any]:
        coefs: dict[str, Any] = {}
        for pr in predictors:
            pv_raw = float(fit.pvalues[pr])
            pv_c, ps_c = format_exact_p(max(0.0, min(1.0, pv_raw)), floor_n=n_perms)
            coefs[pr] = {
                "coef": float(fit.params[pr]),
                "se_cluster": float(fit.bse[pr]),
                "t": float(fit.tvalues[pr]),
                "p": pv_c,
                "p_str": ps_c,
            }
        return {
            "r2": float(fit.rsquared),
            "adj_r2": float(fit.rsquared_adj),
            "nobs": int(fit.nobs),
            "n_clusters": int(df_c["physical_leaf_id"].nunique()),
            "coefs": coefs,
        }

    f_raw_dens_2 = smf.ols(
        "tok_ink_density ~ " + " + ".join(PHOTO_COLS_2), data=df_c, missing="raise"
    ).fit(cov_type="cluster", cov_kwds={"groups": df_c["physical_leaf_id"]})
    f_raw_dens_4 = smf.ols(
        "tok_ink_density ~ " + " + ".join(PHOTO_COLS_4), data=df_c, missing="raise"
    ).fit(cov_type="cluster", cov_kwds={"groups": df_c["physical_leaf_id"]})

    resid_raw_cols: list[str] = []
    resid_p2_cols: list[str] = []
    resid_p4_cols: list[str] = []
    feat_ols: dict[str, Any] = {}
    for ic, col in enumerate(GEOM_COLS):
        f_g = smf.ols(f"{col} ~ {GLYPH_CTRL_FORMULA}", data=df_c, missing="raise").fit()
        rc_raw = f"r_raw_{col}"
        df_c[rc_raw] = f_g.resid
        resid_raw_cols.append(rc_raw)

        f_p2 = smf.ols(f"{rc_raw} ~ " + " + ".join(PHOTO_COLS_2), data=df_c, missing="raise").fit(
            cov_type="cluster", cov_kwds={"groups": df_c["physical_leaf_id"]}
        )
        rc_p2 = f"r_p2_{col}"
        df_c[rc_p2] = f_p2.resid
        resid_p2_cols.append(rc_p2)

        f_p4 = smf.ols(f"{rc_raw} ~ " + " + ".join(PHOTO_COLS_4), data=df_c, missing="raise").fit(
            cov_type="cluster", cov_kwds={"groups": df_c["physical_leaf_id"]}
        )
        rc_p4 = f"r_p4_{col}"
        df_c[rc_p4] = f_p4.resid
        resid_p4_cols.append(rc_p4)

        def _hand_cur_r2_p(rcol: str, soff: int) -> dict[str, Any]:
            fh = smf.ols(f"{rcol} ~ C(hand)", data=df_c, missing="raise").fit()
            fc = smf.ols(f"{rcol} ~ C(currier)", data=df_c, missing="raise").fit()
            lf_a = df_c.groupby("physical_leaf_id").agg(hand=("hand", "first"), cur=("currier", "first"), val=(rcol, "mean")).reset_index()
            lv = lf_a["val"].to_numpy(dtype=np.float64)
            lh = lf_a["hand"].to_numpy()
            lc = lf_a["cur"].to_numpy()
            h_obs = float(kruskal(*[lv[lh == g] for g in ("H1", "H2", "H3") if np.any(lh == g)]).statistic)
            d_obs = float(np.mean(lv[lc == "B"]) - np.mean(lv[lc == "A"]))
            rng_l = np.random.default_rng(seed + soff)
            ge_h = 0
            ge_c = 0
            for _ in range(n_perms):
                ph_a = rng_l.permutation(lh)
                gp = [lv[ph_a == g] for g in ("H1", "H2", "H3") if np.any(ph_a == g)]
                if len(gp) >= 2 and float(kruskal(*gp).statistic) >= h_obs - 1e-12:
                    ge_h += 1
                pc_a = rng_l.permutation(lc)
                if abs(float(np.mean(lv[pc_a == "B"]) - np.mean(lv[pc_a == "A"]))) >= abs(d_obs) - 1e-12:
                    ge_c += 1
            ph, ph_s = perm_p_bound(ge_h, n_perms)
            pc, pc_s = perm_p_bound(ge_c, n_perms)
            return {
                "hand_r2": float(fh.rsquared),
                "hand_leaf_perm_p": ph,
                "hand_leaf_perm_p_str": ph_s,
                "currier_r2": float(fc.rsquared),
                "currier_leaf_perm_p": pc,
                "currier_leaf_perm_p_str": pc_s,
            }

        feat_ols[col] = {
            "glyph_ctrl_r2": float(f_g.rsquared),
            "photo2_on_glyph_resid": _pack_ols(f_p2, PHOTO_COLS_2),
            "photo4_on_glyph_resid": _pack_ols(f_p4, PHOTO_COLS_4),
            "raw_glyph_resid": _hand_cur_r2_p(rc_raw, 600 + ic),
            "double_resid_photo2": _hand_cur_r2_p(rc_p2, 650 + ic),
            "double_resid_photo4": _hand_cur_r2_p(rc_p4, 700 + ic),
        }

    loplo = {
        "hand_raw_glyph_resid": _loplo_geom_classify(df_c, resid_raw_cols, "hand", seed=seed + 801, n_perms=n_perms),
        "hand_double_resid_photo2": _loplo_geom_classify(df_c, resid_p2_cols, "hand", seed=seed + 802, n_perms=n_perms),
        "hand_double_resid_photo4": _loplo_geom_classify(df_c, resid_p4_cols, "hand", seed=seed + 803, n_perms=n_perms),
        "currier_raw_glyph_resid": _loplo_geom_classify(df_c, resid_raw_cols, "currier", seed=seed + 804, n_perms=n_perms),
        "currier_double_resid_photo2": _loplo_geom_classify(df_c, resid_p2_cols, "currier", seed=seed + 805, n_perms=n_perms),
        "currier_double_resid_photo4": _loplo_geom_classify(df_c, resid_p4_cols, "currier", seed=seed + 806, n_perms=n_perms),
    }

    return {
        "label": label,
        "n_aligned_tokens": n_tok,
        "n_physical_leaves": n_leaves,
        "n_tokens_h1_h2_h3": int(len(df_c)),
        "n_leaves_h1_h2_h3": int(df_c["physical_leaf_id"].nunique()),
        "h5_excluded_leaves": h5_leaves,
        "line_final_m_flourish": flourish,
        "ae_stroke_geometry": ae_geom,
        "exposure_confound": {
            "vif_photo2": vif_tok_2,
            "vif_photo4": vif_tok_4,
            "photometric_by_hand_leaf_kw": photo_by_hand,
            "direct_tok_ink_density_ols_photo2": _pack_ols(f_raw_dens_2, PHOTO_COLS_2),
            "direct_tok_ink_density_ols_photo4": _pack_ols(f_raw_dens_4, PHOTO_COLS_4),
            "per_feature_ols": feat_ols,
            "loplo_classification": loplo,
        },
    }


def compute_retrospective_e3_fdr_m147(e3_payload_path: Path = E3_PAYLOAD_PATH) -> dict[str, Any]:
    """Retrospective E3 BH-FDR closure adding the two omitted E2 slices (H3_A_f58_E2, H3_B_E2)."""
    e3 = json.loads(e3_payload_path.read_text(encoding="utf-8"))
    fam_145 = list(e3["bh_fdr_family"])
    assert len(fam_145) == 145, f"Expected locked E3 m=145, got {len(fam_145)}"
    m1 = e3["e3_2"]["measurement_1_physical_reg02b"]
    existing_ids = {r["id"] for r in fam_145}
    added_specs = [
        ("E3_2_PHYS_REG02B_H3_A_f58_E2", "H3_A_f58_E2"),
        ("E3_2_PHYS_REG02B_H3_B_E2", "H3_B_E2"),
    ]
    fam_147 = list(fam_145)
    for cid, sk in added_specs:
        assert cid not in existing_ids, f"{cid} unexpectedly already present in E3 m=145 family"
        pv = float(m1[sk]["perm_p_onesided_shorten"])
        fam_147.append({"id": cid, "track": "E3.2", "p_val": pv})

    p_147 = [float(r["p_val"]) for r in fam_147]
    rej_147, q_147 = apply_bh_fdr(p_147, alpha=0.05)

    flips: list[dict[str, Any]] = []
    for i in range(145):
        old_r = bool(fam_145[i]["reject_alpha_005"])
        new_r = bool(rej_147[i])
        if old_r != new_r:
            flips.append(
                {
                    "id": fam_145[i]["id"],
                    "p_val": float(fam_145[i]["p_val"]),
                    "q_m145": float(fam_145[i]["q_bh_fdr"]),
                    "q_m147": float(q_147[i]),
                    "reject_m145": old_r,
                    "reject_m147": new_r,
                }
            )
    added_results = []
    for idx in (145, 146):
        added_results.append(
            {
                "id": fam_147[idx]["id"],
                "p_val": float(p_147[idx]),
                "q_m147": float(q_147[idx]),
                "reject_m147": bool(rej_147[idx]),
            }
        )

    return {
        "e3_payload_untouched": True,
        "m_original": 145,
        "n_rejected_m145": int(sum(1 for r in fam_145 if r["reject_alpha_005"])),
        "m_closed": 147,
        "n_rejected_m147": int(sum(1 for r in rej_147 if r)),
        "added_slices": added_results,
        "n_original_flips": len(flips),
        "original_flips": flips,
        "max_q_increase_among_original_145": float(max(q_147[i] - float(fam_145[i]["q_bh_fdr"]) for i in range(145))),
    }


def verify_pdf_ocr_guard(pdf_path: Path = DEFAULT_PDF_PATH) -> dict[str, Any]:
    """Actively confirm get_text(), get_textpage(), search_for() all raise RuntimeError on pages 3, 5, 41, 100."""
    test_pages = (3, 5, 41, 100)
    methods = ("get_text", "get_textpage", "search_for")
    checks: list[dict[str, Any]] = []
    with SafeVoynichPDF(pdf_path) as pdf:
        for pno in test_pages:
            pg = pdf.page(pno)
            for meth in methods:
                blocked = False
                try:
                    if meth == "search_for":
                        pg.search_for("a")
                    else:
                        getattr(pg, meth)()
                except RuntimeError:
                    blocked = True
                checks.append({"page": pno, "method": meth, "blocked": blocked})
    raster_audit = audit_ocr_zone_scan_images(
        pdf_path,
        sample_pages=((3, "f1r"), (5, "f2r"), (41, "f20r"), (100, "pdf_p100_ocr_end")),
    )
    return {
        "all_12_checks_blocked": all(c["blocked"] for c in checks),
        "n_checks": len(checks),
        "checks": checks,
        "raster_audit": raster_audit,
    }


def run_track_e4_2(
    *,
    seed: int = 42,
    n_perms: int = E4_N_PERMS,
    n_boot: int = E4_N_BOOT,
    latin_gap_scale: float = 0.18,
    max_workers: int | None = None,
    zl_path: Path = CANONICAL_ZL_PATH,
    v101_path: Path = CANONICAL_V101_PATH,
    rz_path: Path = RZ_TABLE_PATH,
) -> tuple[dict[str, Any], str]:
    """Execute full Track E4.2 pipeline and return (payload, stdout_text)."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    e4_src = manifest["e4_sources"]
    e3_src = manifest["e3_sources"]

    workers = max_workers if max_workers is not None else min(8, max(1, (os.cpu_count() or 2) - 1))
    E4_CV_QA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. PDF OCR-zone guard check
    ocr_guard = verify_pdf_ocr_guard()

    # 2. 14th-15th c. Latin positive control (primary gap_scale + 0.24 Voynich-identical sensitivity) + legacy csg751
    lat_pages = e4_src["latin_14_15c_positive_control"]["pages"]
    lat_tasks_primary: list[dict[str, Any]] = []
    lat_tasks_sens24: list[dict[str, Any]] = []
    for pkey, pinfo in sorted(lat_pages.items()):
        if pinfo.get("status") != "downloaded":
            continue
        base_t = {
            "page_key": pkey,
            "physical_leaf_id": pinfo["physical_leaf_id"],
            "manuscript": pinfo["manuscript"],
            "tier": pinfo["tier"],
            "leaf_height_mm": float(pinfo["leaf_height_mm"]),
            "img_path": str(REPO_ROOT / pinfo["local_path"]),
            "min_box": list(UNIFIED_BOX_FILTER),
        }
        lat_tasks_primary.append(
            {
                **base_t,
                "gap_scale": latin_gap_scale,
                "qa_path": str(E4_CV_QA_DIR / f"qa_latin_{pkey}.png"),
            }
        )
        lat_tasks_sens24.append({**base_t, "gap_scale": 0.24, "qa_path": None})

    csg751_pages = e3_src["latin_manuscript_positive_control"]["pages"]
    lat_tasks_751: list[dict[str, Any]] = []
    for pkey, pinfo in sorted(csg751_pages.items()):
        if pinfo.get("status") != "downloaded":
            continue
        lat_tasks_751.append(
            {
                "page_key": f"csg751_{pkey}",
                "physical_leaf_id": f"csg751_{pkey}",
                "manuscript": "csg751",
                "tier": "legacy_e3",
                "leaf_height_mm": CSG751_LEAF_HEIGHT_MM,
                "img_path": str(REPO_ROOT / pinfo["local_path"]),
                "min_box": list(UNIFIED_BOX_FILTER),
                "gap_scale": 0.11,
                "qa_path": None,
            }
        )

    # 3. Load transcriptions & D2e top-30 pairs, then build Voynich worker tasks
    zl_data = load_canonical(zl_path)
    v1_data = load_canonical(v101_path)
    zl_by_fol = _folio_para_lines(zl_data)
    v1_by_fol = _folio_para_lines(v1_data)
    top_d2e_b = sorted(list(_extract_top_d2e_symmask_pairs(zl_data, v1_data, currier="B", top_n=30)))
    top_d2e_a = sorted(list(_extract_top_d2e_symmask_pairs(zl_data, v1_data, currier="A", top_n=30)))
    rz_map = {r["folio"]: r for r in csv.DictReader(rz_path.open("r", encoding="utf-8", newline=""))}

    e3_scans = e3_src["yale_beinecke_ms408_iiif"]["scans"]
    e4_exp_scans = e4_src["yale_beinecke_ms408_iiif_expansion"]["scans"]
    voy_tasks: list[dict[str, Any]] = []
    all_scan_items: list[tuple[str, dict[str, Any], bool]] = []
    for fol, si in sorted(e3_scans.items()):
        if si.get("status") == "downloaded":
            all_scan_items.append((fol, si, True))
    for fol, si in sorted(e4_exp_scans.items()):
        if si.get("status") == "downloaded" and fol not in e3_scans:
            all_scan_items.append((fol, si, False))

    for fol, si, is_e3 in all_scan_items:
        cur = str(si.get("currier", ""))
        hand = str(si.get("hand", ""))
        rz_r = rz_map.get(fol, {})
        v_map = {r["line_id"]: r for r in v1_by_fol.get(fol, [])}
        voy_tasks.append(
            {
                "folio": fol,
                "currier": cur,
                "hand": hand,
                "is_e3_cohort": is_e3,
                "rz_lang": str(rz_r.get("rz_page_lang", cur)),
                "rz_dialect": str(rz_r.get("rz_page_dialect", cur)),
                "img_path": str(REPO_ROOT / si["local_path"]),
                "z_lines": zl_by_fol.get(fol, []),
                "v_map": v_map,
                "top_pairs_cur": top_d2e_b if cur == "B" else top_d2e_a,
                "min_box": list(UNIFIED_BOX_FILTER),
                "legacy_box": list(LEGACY_E2_BOX_FILTER),
                "qa_path": str(E4_CV_QA_DIR / f"qa_{fol}.png") if fol in QA_VOYNICH_FOLIOS else None,
            }
        )

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            lat_res_p = list(ex.map(_worker_process_latin_page, lat_tasks_primary))
            lat_res_s24 = list(ex.map(_worker_process_latin_page, lat_tasks_sens24))
            lat_res_751 = list(ex.map(_worker_process_latin_page, lat_tasks_751))
            voy_res_all = list(ex.map(_worker_process_voynich_page, voy_tasks))
    else:
        lat_res_p = [_worker_process_latin_page(t) for t in lat_tasks_primary]
        lat_res_s24 = [_worker_process_latin_page(t) for t in lat_tasks_sens24]
        lat_res_751 = [_worker_process_latin_page(t) for t in lat_tasks_751]
        voy_res_all = [_worker_process_voynich_page(t) for t in voy_tasks]

    lat_res_p.sort(key=lambda x: x["page_key"])
    lat_res_s24.sort(key=lambda x: x["page_key"])
    voy_res_all.sort(key=lambda x: x["folio"])
    voy_res_e3 = [r for r in voy_res_all if r["is_e3_cohort"]]

    # Summarize Latin positive control subsets
    def _lat_bundle(res_list: Sequence[dict[str, Any]], s_base: int) -> dict[str, Any]:
        by_k = {r["page_key"]: r for r in res_list}
        p2 = [by_k[k] for k in ("csg756_p044", "csg756_p079") if k in by_k]
        p4 = [by_k[k] for k in ("csg756_p044", "csg756_p061", "csg756_p079", "csg756_p183") if k in by_k]
        c56 = [r for r in res_list if r["manuscript"] == "csg756"]
        c58 = [r for r in res_list if r["manuscript"] == "csg758"]
        return {
            "csg756_primary_2": _summarize_latin_subset(p2, seed=s_base + 1, n_perms=n_perms, n_boot=n_boot),
            "csg756_primary_4": _summarize_latin_subset(p4, seed=s_base + 11, n_perms=n_perms, n_boot=n_boot),
            "csg756_all_5": _summarize_latin_subset(c56, seed=s_base + 21, n_perms=n_perms, n_boot=n_boot),
            "csg758_companion_2": _summarize_latin_subset(c58, seed=s_base + 31, n_perms=n_perms, n_boot=n_boot),
            "latin_14_15c_pooled_7": _summarize_latin_subset(list(res_list), seed=s_base + 41, n_perms=n_perms, n_boot=n_boot),
            "per_page_meta": [
                {
                    "page_key": r["page_key"],
                    "physical_leaf_id": r["physical_leaf_id"],
                    "tier": r["tier"],
                    "line_pitch_e1": r["line_pitch_e1"],
                    "n_lines_e1": r["n_lines_e1"],
                    "n_lines_e2": r["n_lines_e2"],
                    "n_words_e1": r["n_words_e1"],
                    "n_words_e2": r["n_words_e2"],
                    "n_valid_reg02b_e1": len(r["recs_e1"]),
                    "n_valid_reg02b_e2": len(r["recs_e2"]),
                    "mean_delta_e1_px": float(np.mean([x["delta_px"] for x in r["recs_e1"]])) if r["recs_e1"] else float("nan"),
                    "mean_delta_e2_px": float(np.mean([x["delta_px"] for x in r["recs_e2"]])) if r["recs_e2"] else float("nan"),
                }
                for r in res_list
            ],
        }

    lat_primary = _lat_bundle(lat_res_p, seed + 1000)
    lat_sens24 = _lat_bundle(lat_res_s24, seed + 2000)
    lat_751 = _summarize_latin_subset(lat_res_751, seed=seed + 3000, n_perms=n_perms, n_boot=n_boot)

    # Summarize Voynich 19-scan unified + legacy E2 ablation + full expanded unified
    voy_19_summary = _summarize_voynich_cohort(voy_res_e3, seed=seed + 4000, n_perms=n_perms, n_boot=n_boot)
    voy_exp_summary = _summarize_voynich_cohort(voy_res_all, seed=seed + 5000, n_perms=n_perms, n_boot=n_boot)

    # Legacy E2 (5, 5, 14) ablation on the 19-scan E3 cohort
    leg_b: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pr in voy_res_e3:
        lr = pr["legacy_recs_e2"]
        if pr["currier"] == "B":
            leg_b["Currier_B_E2"].extend(lr)
        elif pr["currier"] == "A":
            leg_b["Currier_A_E2"].extend(lr)
        if pr["folio"] in {"f58r", "f58v"}:
            leg_b["H3_A_f58_E2"].extend(lr)
        elif pr["hand"] == "H3" and pr["currier"] == "B":
            leg_b["H3_B_E2"].extend(lr)
    legacy_e2_ablation = {
        sk: {
            "legacy_5x5x14": _summarize_reg02b_e4(leg_b[sk], seed=seed + 4500 + i, n_perms=n_perms, n_boot=n_boot),
            "unified_10x9x45": voy_19_summary["reg02b_slices"][sk],
            "shift_unified_minus_legacy_px": float(
                voy_19_summary["reg02b_slices"][sk]["delta_px"]
                - float(np.mean([r["delta_px"] for r in leg_b[sk]]))
            ) if leg_b[sk] else float("nan"),
        }
        for i, sk in enumerate(("Currier_B_E2", "Currier_A_E2", "H3_A_f58_E2", "H3_B_E2"))
    }

    # Stroke geometry & photometric exposure OLS (19-scan vs expanded)
    tok_rows_all = [row for pr in voy_res_all for row in pr["token_rows"]]
    tok_rows_19 = [row for row in tok_rows_all if row["is_e3_cohort"] == 1]
    df_all = pd.DataFrame(tok_rows_all)
    df_19 = pd.DataFrame(tok_rows_19)
    stroke_19 = _run_stroke_and_exposure_audit(df_19, label="voynich_19_scan_e3_cohort", seed=seed + 6000, n_perms=n_perms)
    stroke_exp = _run_stroke_and_exposure_audit(df_all, label="voynich_expanded_cohort", seed=seed + 7000, n_perms=n_perms)

    # Retrospective E3 m = 147 BH-FDR closure
    e3_m147 = compute_retrospective_e3_fdr_m147()

    # Compact raw arrays for Agent B independent ICC(2,1) & Bland-Altman recomputation
    qa_paths = sorted(
        [r["qa_path"] for r in lat_res_p if r["qa_path"]]
        + [r["qa_path"] for r in voy_res_all if r["qa_path"]]
    )
    box_filter_check = {
        "expected": list(UNIFIED_BOX_FILTER),
        "all_latin_e1_match": all(r["box_filter_e1"] == list(UNIFIED_BOX_FILTER) for r in lat_res_p),
        "all_latin_e2_match": all(r["box_filter_e2"] == list(UNIFIED_BOX_FILTER) for r in lat_res_p),
        "all_voynich_e1_match": all(r["box_filter_e1"] == list(UNIFIED_BOX_FILTER) for r in voy_res_all),
        "all_voynich_e2_match": all(r["box_filter_e2"] == list(UNIFIED_BOX_FILTER) for r in voy_res_all),
    }

    # Trim oversized raw_widths from Latin bundle except dedicated audit section
    raw_audit = {
        "latin_p4_widths_e1": lat_primary["csg756_primary_4"].pop("raw_widths_e1"),
        "latin_p4_widths_e2": lat_primary["csg756_primary_4"].pop("raw_widths_e2"),
        "latin_p4_leaf_deltas_e1": lat_primary["csg756_primary_4"]["leaf_delta_agreement"]["leaf_deltas_e1_px"],
        "latin_p4_leaf_deltas_e2": lat_primary["csg756_primary_4"]["leaf_delta_agreement"]["leaf_deltas_e2_px"],
        "latin_p7_leaf_deltas_e1": lat_primary["latin_14_15c_pooled_7"]["leaf_delta_agreement"]["leaf_deltas_e1_px"],
        "latin_p7_leaf_deltas_e2": lat_primary["latin_14_15c_pooled_7"]["leaf_delta_agreement"]["leaf_deltas_e2_px"],
        "voy_19_leaf_deltas_e1": voy_19_summary["leaf_delta_agreement"]["leaf_deltas_e1_px"],
        "voy_19_leaf_deltas_e2": voy_19_summary["leaf_delta_agreement"]["leaf_deltas_e2_px"],
        "voy_exp_leaf_deltas_e1": voy_exp_summary["leaf_delta_agreement"]["leaf_deltas_e1_px"],
        "voy_exp_leaf_deltas_e2": voy_exp_summary["leaf_delta_agreement"]["leaf_deltas_e2_px"],
        "voy_exp_widths_e1": [int(a) for pr in voy_res_all for a, _ in pr["paired_widths"]],
        "voy_exp_widths_e2": [int(b) for pr in voy_res_all for _, b in pr["paired_widths"]],
    }
    for blk in (lat_primary, lat_sens24):
        for sk in ("csg756_primary_2", "csg756_primary_4", "csg756_all_5", "csg758_companion_2", "latin_14_15c_pooled_7"):
            blk[sk].pop("raw_widths_e1", None)
            blk[sk].pop("raw_widths_e2", None)
    lat_751.pop("raw_widths_e1", None)
    lat_751.pop("raw_widths_e2", None)

    p4_info = lat_primary["csg756_primary_4"]
    p7_info = lat_primary["latin_14_15c_pooled_7"]
    latin_gate_p4 = bool(
        p4_info["width_icc_ge_gate"]
        and p4_info["leaf_delta_icc_ge_gate"]
        and p4_info["shortening_e1_p_lt_005"]
        and p4_info["shortening_e2_p_lt_005"]
    )
    latin_gate_p7 = bool(
        p7_info["width_icc_ge_gate"]
        and p7_info["leaf_delta_icc_ge_gate"]
        and p7_info["shortening_e1_p_lt_005"]
        and p7_info["shortening_e2_p_lt_005"]
    )

    payload: dict[str, Any] = {
        "track": "E4.2",
        "config": {
            "seed": seed,
            "n_perms": n_perms,
            "n_boot": n_boot,
            "unified_box_filter": list(UNIFIED_BOX_FILTER),
            "legacy_e2_box_filter": list(LEGACY_E2_BOX_FILTER),
            "latin_gap_scale_primary": latin_gap_scale,
            "voynich_gap_scale": 0.24,
            "icc_hard_gate": ICC_HARD_GATE,
        },
        "box_filter_verification": box_filter_check,
        "ocr_zone_guard": ocr_guard,
        "qa_overlay_paths": qa_paths,
        "latin_positive_control": {
            "primary_gap_scale": latin_gap_scale,
            "primary": lat_primary,
            "sensitivity_gap_scale_024": lat_sens24,
            "legacy_csg751_unified": lat_751,
            "gate_primary_4_passed": latin_gate_p4,
            "gate_pooled_7_passed": latin_gate_p7,
        },
        "voynich_19_scan_unified": voy_19_summary,
        "voynich_19_legacy_e2_ablation": legacy_e2_ablation,
        "voynich_expanded_unified": voy_exp_summary,
        "voynich_page_photometrics": [
            {
                "folio": pr["folio"],
                "physical_leaf_id": pr["physical_leaf_id"],
                "currier": pr["currier"],
                "hand": pr["hand"],
                "is_e3_cohort": pr["is_e3_cohort"],
                "n_lines_e1": pr["n_lines_e1"],
                "n_lines_e2": pr["n_lines_e2"],
                **pr["photometric"],
            }
            for pr in voy_res_all
        ],
        "stroke_and_exposure_19_scan": stroke_19,
        "stroke_and_exposure_expanded": stroke_exp,
        "sample_size_targets": {
            "d2e_aligned_e1_n": voy_exp_summary["d2e_symmask_gaps"]["extractor_1_all"]["n_top_occ"],
            "d2e_aligned_e2_n": voy_exp_summary["d2e_symmask_gaps"]["extractor_2_all"]["n_top_occ"],
            "d2e_target_ge_40": bool(voy_exp_summary["d2e_symmask_gaps"]["extractor_1_all"]["n_top_occ"] >= 40),
            "final_m_zl_n": stroke_exp["line_final_m_flourish"]["counts"]["final_m_zl"],
            "final_p_v101_n": stroke_exp["line_final_m_flourish"]["counts"]["final_p_v101"],
            "final_m_target_ge_40": bool(stroke_exp["line_final_m_flourish"]["counts"]["final_m_zl"] >= 40),
        },
        "retrospective_e3_fdr_m147": e3_m147,
        "raw_arrays_for_audit": raw_audit,
    }

    # Format clean raw stdout log (never emitting p = 0.0000!)
    out: list[str] = [
        "==================================================================================================",
        "EXPERIMENT E4 — TRACK E4.2: UNIFIED PHYSICAL CV, LATIN POSITIVE-CONTROL GATE & EXPOSURE OLS",
        f"Unified Box Filter: {UNIFIED_BOX_FILTER} (E1 & E2) | N_perms={n_perms} | N_boot={n_boot} (leaf cluster)",
        f"Latin gap_scale primary={latin_gap_scale:.2f} (sens=0.24) | Voynich scans: 19 E3 + {len(voy_res_all)-len(voy_res_e3)} E4 = {len(voy_res_all)} total",
        "==================================================================================================",
        "",
        f"--- 0. PDF OCR-ZONE GUARD (pages 3,5,41,100 x get_text/get_textpage/search_for): ALL_BLOCKED={ocr_guard['all_12_checks_blocked']} ---",
        f"    Unified Box Filter Verified: {box_filter_check}",
        "",
        f"--- 1. 14TH-15TH C. LATIN POSITIVE-CONTROL GATE (gs={latin_gap_scale:.2f}, box={UNIFIED_BOX_FILTER}) ---",
    ]
    for label_k, d in (
        ("csg756_primary_2", lat_primary["csg756_primary_2"]),
        ("csg756_primary_4", lat_primary["csg756_primary_4"]),
        ("csg756_all_5", lat_primary["csg756_all_5"]),
        ("csg758_companion_2", lat_primary["csg758_companion_2"]),
        ("latin_14_15c_pooled_7", lat_primary["latin_14_15c_pooled_7"]),
        ("csg751_legacy_e3_unified", lat_751),
    ):
        wi = d["width_agreement"]["icc"]
        li = d["leaf_delta_agreement"]["icc"]
        ba_w = d["width_agreement"]["bland_altman"]
        ba_l = d["leaf_delta_agreement"]["bland_altman"]
        e1 = d["reg02b_e1"]
        e2 = d["reg02b_e2"]
        wi_s = f"{wi['icc_2_1']:.4f} (n={wi['n_pairs']})" if wi else "NA"
        li_s = f"{li['icc_2_1']:.4f} (n={li['n_pairs']})" if li else f"DEGEN(n={d['leaf_delta_agreement']['n_pairs']})"
        baw_s = f"bias={ba_w['bias_e1_minus_e2']:+.1f} LOA=[{ba_w['loa_lo']:+.1f},{ba_w['loa_hi']:+.1f}]" if ba_w else "NA"
        bal_s = f"bias={ba_l['bias_e1_minus_e2']:+.1f} LOA=[{ba_l['loa_lo']:+.1f},{ba_l['loa_hi']:+.1f}]" if ba_l else "NA"
        out.append(
            f"  {label_k:<25} | wICC={wi_s:<18} ({baw_s}) | lfICC={li_s:<14} ({bal_s})"
        )
        out.append(
            f"     E1: {e1['n_lines']:>3}L ({e1['n_leaves']}lf) d={e1['delta_px']:+6.2f}px [{e1['delta_px_ci95'][0]:+6.2f},{e1['delta_px_ci95'][1]:+6.2f}] ({e1['perm_p_onesided_str']}) | "
            f"E2: {e2['n_lines']:>3}L d={e2['delta_px']:+6.2f}px [{e2['delta_px_ci95'][0]:+6.2f},{e2['delta_px_ci95'][1]:+6.2f}] ({e2['perm_p_onesided_str']})"
        )
    out.append(f"  Per-page Latin deltas (gs={latin_gap_scale:.2f}):")
    for pm in lat_primary["per_page_meta"]:
        out.append(
            f"     {pm['page_key']:<13} ({pm['physical_leaf_id']}, {pm['tier']:<17}): pitch={pm['line_pitch_e1']:5.1f} | "
            f"E1={pm['n_valid_reg02b_e1']:>2}L ({pm['n_words_e1']:>3}w) d={pm['mean_delta_e1_px']:+6.1f}px | "
            f"E2={pm['n_valid_reg02b_e2']:>2}L ({pm['n_words_e2']:>3}w) d={pm['mean_delta_e2_px']:+6.1f}px"
        )
    out.append(f"  LATIN GATE (wICC>=0.80 & lfICC>=0.80 & E1,E2 p<0.05): primary_4={latin_gate_p4} | pooled_7={latin_gate_p7}")

    out.append("")
    out.append("--- 2. LEGACY E2 (5,5,14) VS UNIFIED E2 (10,9,45) ABLATION (19-SCAN E3 COHORT) ---")
    for sk, ab in legacy_e2_ablation.items():
        lg = ab["legacy_5x5x14"]
        un = ab["unified_10x9x45"]
        out.append(
            f"  {sk:<14}: legacy={lg['delta_px']:+6.2f}px ({lg['perm_p_onesided_str']}) -> "
            f"unified={un['delta_px']:+6.2f}px ({un['perm_p_onesided_str']}) | shift={ab['shift_unified_minus_legacy_px']:+6.2f}px"
        )

    for tag, vs in (("3A. VOYNICH 19-SCAN E3 COHORT (UNIFIED 10x9x45)", voy_19_summary), (f"3B. VOYNICH EXPANDED {vs_n if (vs_n := voy_exp_summary['n_pages']) else 0}-SCAN COHORT (UNIFIED 10x9x45)", voy_exp_summary)):
        wi = vs["width_agreement_all"]["icc"]
        gi = vs["gap_agreement_all"]["icc"]
        li = vs["leaf_delta_agreement"]["icc"]
        lba = vs["leaf_delta_agreement"]["bland_altman"]
        out.extend(
            [
                "",
                f"--- {tag} ({vs['n_pages']} pages, {vs['n_leaves']} leaves) ---",
                f"  Width ICC(2,1)={wi['icc_2_1']:.4f} (n={wi['n_pairs']}) | Gap ICC(2,1)={gi['icc_2_1']:.4f} (n={gi['n_pairs']}) | "
                f"Per-Leaf FINAL-BODY ICC(2,1)={li['icc_2_1']:.4f} (n={li['n_pairs']}, bias={lba['bias_e1_minus_e2']:+.2f}, LOA=[{lba['loa_lo']:+.1f},{lba['loa_hi']:+.1f}])",
                f"  {'Slice':<20} | {'L (lf)':>8} | {'Body->Fin px':<13} | {'Delta px [95% leaf CI]':<24} | {'Delta mm':>8} | {'1s Shorten p'}",
                "  " + "-" * 104,
            ]
        )
        for sk, d in vs["reg02b_slices"].items():
            ci = d["delta_px_ci95"]
            out.append(
                f"  {sk:<20} | {d['n_lines']:>4}({d['n_leaves']:>2}) | {d['body_mean_px']:5.1f}->{d['final_mean_px']:5.1f} | "
                f"{d['delta_px']:+6.2f} [{ci[0]:+6.2f},{ci[1]:+6.2f}] | {d['delta_mm']:+7.2f} | {d['perm_p_onesided_str']}"
            )
        vd = vs["v101_disputed_spaces"]
        out.append(
            f"  M2 v101-disputed (n={vd['n_v101_disputed_boundaries']} on {vd['n_disputed_lines_aligned']}L): "
            f"disp={vd['disputed_gap_mean_px']:.2f}px (zero<=2px={vd['disputed_zero_gap_pct']:.1f}%) vs cons={vd['consensus_space_mean_px']:.2f}px "
            f"(ratio={vd['ratio_disputed_to_consensus']:.3f}, {vd['mwu_disputed_vs_consensus_p_str']}) | intra={vd['intraword_gap_mean_px']:.2f}px ({vd['mwu_disputed_vs_intraword_p_str']})"
        )
        d1 = vs["d2e_symmask_gaps"]["extractor_1_all"]
        d2 = vs["d2e_symmask_gaps"]["extractor_2_all"]
        out.append(
            f"  M3 D2e_SymMask (DP-aligned lines={vs['d2e_symmask_gaps']['n_dp_aligned_zl_v101_exact_lines']}, exact={vs['d2e_symmask_gaps']['n_exact_1to1_lines_aligned']}): "
            f"E1 n={d1['n_top_occ']} ({d1['n_leaves_with_occ']}lf) d={d1['paired_delta_px']:+.2f}px [{d1['paired_delta_ci95'][0]:+.2f},{d1['paired_delta_ci95'][1]:+.2f}] ({d1['perm_p_str']}) | "
            f"E2 n={d2['n_top_occ']} d={d2['paired_delta_px']:+.2f}px ({d2['perm_p_str']})"
        )

    out.extend(
        [
            "",
            "--- 4. SCALED STROKE GEOMETRY & PHOTOMETRIC EXPOSURE/FADING CONFOUND OLS ---",
            f"  Targets: D2e_E1 n={payload['sample_size_targets']['d2e_aligned_e1_n']} (ge40={payload['sample_size_targets']['d2e_target_ge_40']}) | "
            f"FINAL -m ZL n={payload['sample_size_targets']['final_m_zl_n']} (ge40={payload['sample_size_targets']['final_m_target_ge_40']}) | "
            f"FINAL -p v101 n={payload['sample_size_targets']['final_p_v101_n']}",
        ]
    )
    for st in (stroke_19, stroke_exp):
        ec = st["exposure_confound"]
        td = ec["per_feature_ols"]["tok_ink_density"]
        lp = ec["loplo_classification"]
        fl = st["line_final_m_flourish"]
        out.extend(
            [
                f"  [{st['label']}] N_tok={st['n_aligned_tokens']} ({st['n_physical_leaves']}lf) | H1-3={st['n_tokens_h1_h2_h3']} ({st['n_leaves_h1_h2_h3']}lf) | H5 excl={st['h5_excluded_leaves']}",
                f"    FINAL -m (n={fl['counts']['final_m_zl']}, -p={fl['counts']['final_p_v101']}, agree={fl['counts']['zl_m_v101_p_final_agreement']*100:.1f}%): "
                f"tail_vert d={fl['final_m_vs_final_nonm_zl']['tail_vert_extent']['diff']:+.3f} ({fl['final_m_vs_final_nonm_zl']['tail_vert_extent']['perm_p_str']}) | "
                f"tok_w_norm vs body d={fl['final_m_vs_body_nonm_zl']['tok_width_norm']['diff']:+.3f} ({fl['final_m_vs_body_nonm_zl']['tok_width_norm']['perm_p_str']})",
                f"    Direct tok_ink_density ~ bg_bright + ink_dark R2={ec['direct_tok_ink_density_ols_photo2']['r2']:.4f} | +bg_sd+min_delta R2={ec['direct_tok_ink_density_ols_photo4']['r2']:.4f}",
                f"    tok_ink_density (glyph-resid): photo2 R2={td['photo2_on_glyph_resid']['r2']:.4f}, photo4 R2={td['photo4_on_glyph_resid']['r2']:.4f} | "
                f"Hand R2 raw={td['raw_glyph_resid']['hand_r2']:.4f} ({td['raw_glyph_resid']['hand_leaf_perm_p_str']}) -> "
                f"photo2={td['double_resid_photo2']['hand_r2']:.4f} ({td['double_resid_photo2']['hand_leaf_perm_p_str']}) -> "
                f"photo4={td['double_resid_photo4']['hand_r2']:.4f} ({td['double_resid_photo4']['hand_leaf_perm_p_str']})",
                f"    LOPLO Hand BalAcc (Centroid/LogReg): raw={lp['hand_raw_glyph_resid']['loplo_centroid_bal_acc']:.3f}/{lp['hand_raw_glyph_resid']['loplo_logreg_bal_acc']:.3f} ({lp['hand_raw_glyph_resid']['perm_p_str']}) | "
                f"photo2={lp['hand_double_resid_photo2']['loplo_centroid_bal_acc']:.3f}/{lp['hand_double_resid_photo2']['loplo_logreg_bal_acc']:.3f} ({lp['hand_double_resid_photo2']['perm_p_str']}) | "
                f"photo4={lp['hand_double_resid_photo4']['loplo_centroid_bal_acc']:.3f}/{lp['hand_double_resid_photo4']['loplo_logreg_bal_acc']:.3f} ({lp['hand_double_resid_photo4']['perm_p_str']})",
                f"    LOPLO Currier BalAcc (Centroid/LogReg): raw={lp['currier_raw_glyph_resid']['loplo_centroid_bal_acc']:.3f}/{lp['currier_raw_glyph_resid']['loplo_logreg_bal_acc']:.3f} ({lp['currier_raw_glyph_resid']['perm_p_str']}) | "
                f"photo4={lp['currier_double_resid_photo4']['loplo_centroid_bal_acc']:.3f}/{lp['currier_double_resid_photo4']['loplo_logreg_bal_acc']:.3f} ({lp['currier_double_resid_photo4']['perm_p_str']})",
            ]
        )

    out.extend(
        [
            "",
            "--- 5. RETROSPECTIVE E3 BH-FDR CLOSURE (m=145 -> m=147, LOCKED E3 PAYLOAD UNTOUCHED) ---",
            f"  m=145 rejected={e3_m147['n_rejected_m145']} -> m=147 rejected={e3_m147['n_rejected_m147']} | "
            f"original_145_flips={e3_m147['n_original_flips']} | max_q_increase={e3_m147['max_q_increase_among_original_145']:.6f}",
        ]
    )
    for ar in e3_m147["added_slices"]:
        out.append(f"  Added {ar['id']}: p={ar['p_val']:.6f} -> q_m147={ar['q_m147']:.6f} | reject={ar['reject_m147']}")
    if e3_m147["original_flips"]:
        for fl in e3_m147["original_flips"]:
            out.append(f"  FLIP: {fl}")

    return payload, "\n".join(out) + "\n"


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


if __name__ == "__main__":
    p, txt = run_track_e4_2()
    RAW_STDOUT_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_STDOUT_DIR / "e4_2_unified_cv.txt").write_text(txt, encoding="utf-8")
    (E4_DIR / "e4_2_cache.json").write_text(json.dumps(_sanitize_json(p), indent=2) + "\n", encoding="utf-8")
    print(txt)
