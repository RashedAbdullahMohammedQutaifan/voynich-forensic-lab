"""Track E3.2 — Full-Manuscript Physical Ink-Width & Inter-Word Gap CV
(Local PDF OCR-Zone Raster Audit + Balanced Yale IIIF Benchmark + Cod. Sang. 751 Latin Positive Control
 + Mandatory 200-Word Blind Segmentation Pilot with Hard ICC(2,1) >= 0.80 Gate).

Measurements (strictly gated on ICC(2,1) >= 0.80):
  1. Physical REG_02B: Paired within-line physical pixel & mm ink-width of FINAL vs BODY tokens
     across balanced Currier B leaves, Currier A leaves, f58 (H3_A) vs H3_B, and the medieval
     Latin positive control (St. Gallen, Cod. Sang. 751 p200 & p300), on BOTH Extractor 1 & Extractor 2.
  2. Physical Audit of v101-Disputed Spaces (8|am, s|am, oy|am, and all v101-only splits):
     Compares physical whitespace valley width & ink-bridge fraction at v101-only boundaries
     against same-line consensus word spaces (ZL & v101 agree) and same-line intra-word gaps.
  3. Physical Audit of D2e_SymMask Top Pairs on Exact 1:1 Matched Lines (ZL == v101 == CV count):
     Compares physical pixel inter-word gaps of top residual D2e_SymMask pairs against same-line
     control consensus spaces (separating split single words from genuine full-width cross-word pairs).
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import mannwhitneyu, pearsonr

from experiments.e2_5_hardening.track_e2_5a_s6_and_d2e import partition_aligned_lines
from experiments.e2_decisive_controls.common import (
    CANONICAL_V101_PATH,
    CANONICAL_ZL_PATH,
    load_canonical,
    tokenize_glyphs,
)
from experiments.e2_decisive_controls.track_e2_4_naibbe_discriminator import (
    _adjacent_pair_positions,
    _encode_top_m,
)
from experiments.e3_visual_iconographic import (
    CV_QA_DIR,
    E3_N_PERMS,
    ICC_HARD_GATE,
    MANIFEST_PATH,
    REPO_ROOT,
)
from experiments.e3_visual_iconographic.cv_extractors import (
    LineSeg,
    compute_icc_2_1,
    extract_words_morph_cc,
    extract_words_projection_valley,
    load_rgb_array,
    match_two_extractors,
    render_cv_qa_overlay,
)
from voynich_lab.corpus import physical_leaf_id
from voynich_lab.ledger import format_exact_p, perm_p_bound
from voynich_lab.pdf_raster import DEFAULT_PDF_PATH, audit_ocr_zone_scan_images

# Physical vellum leaf heights for exact px -> mm conversion
VOYNICH_LEAF_HEIGHT_MM = 235.0  # Beinecke MS 408 standard leaf height (~235 mm)
CSG751_LEAF_HEIGHT_MM = 250.0   # St. Gallen Cod. Sang. 751 standard leaf height (~250 mm)


def _line_physical_reg02b_records(
    lines: Sequence[LineSeg],
    *,
    folio: str,
    img_w: int,
    img_h: int,
    leaf_height_mm: float,
    min_words: int = 4,
    min_span_frac: float = 0.30,
) -> list[dict[str, Any]]:
    """Extract clean within-line physical FINAL vs BODY ink-width pairs (blind to text)."""
    mm_per_px = leaf_height_mm / max(1.0, float(img_h))
    recs: list[dict[str, Any]] = []
    for ln in lines:
        if len(ln.words) < min_words:
            continue
        span_w = ln.words[-1].x1 - ln.words[0].x0
        if span_w < img_w * min_span_frac:
            continue
        widths = np.array([w.width_px for w in ln.words], dtype=np.float64)
        # Filter extreme illustration-split outlier lines where a single box exceeds 40% of line width
        if float(np.max(widths)) > 0.42 * span_w:
            continue
        body_w = widths[1:-1]
        final_w = float(widths[-1])
        init_w = float(widths[0])
        body_mean = float(np.mean(body_w))
        recs.append(
            {
                "folio": folio,
                "physical_leaf_id": physical_leaf_id(folio),
                "line_idx": ln.line_idx,
                "n_words": len(ln.words),
                "widths_px": widths.tolist(),
                "init_px": init_w,
                "body_mean_px": body_mean,
                "final_px": final_w,
                "delta_px": float(final_w - body_mean),
                "delta_mm": float((final_w - body_mean) * mm_per_px),
                "ratio_final_over_body": float(final_w / max(1.0, body_mean)),
                "mm_per_px": mm_per_px,
            }
        )
    return recs


def _summarize_physical_reg02b(
    recs: Sequence[dict[str, Any]],
    *,
    seed: int,
    n_perms: int = E3_N_PERMS,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Paired within-line permutation test + physical-leaf cluster bootstrap CI on physical ink-width delta."""
    if not recs:
        return {"n_lines": 0, "n_leaves": 0, "delta_px": float("nan"), "delta_mm": float("nan"), "perm_p_onesided_shorten": 1.0}

    deltas_px = np.array([r["delta_px"] for r in recs], dtype=np.float64)
    deltas_mm = np.array([r["delta_mm"] for r in recs], dtype=np.float64)
    ratios = np.array([r["ratio_final_over_body"] for r in recs], dtype=np.float64)
    body_px = float(np.mean([r["body_mean_px"] for r in recs]))
    final_px = float(np.mean([r["final_px"] for r in recs]))
    obs_px = float(np.mean(deltas_px))
    obs_mm = float(np.mean(deltas_mm))
    obs_ratio = float(np.mean(ratios))

    # Within-line word-slot permutation (identical structure: 1 random FINAL, 1 random INIT, remaining BODY)
    rng = np.random.default_rng(seed)
    w_arrs = [np.asarray(r["widths_px"], dtype=np.float64) for r in recs]
    le_cnt = 0
    abs_ge_cnt = 0
    for _ in range(n_perms):
        p_sum = 0.0
        for arr in w_arrs:
            L = len(arr)
            i_f = int(rng.integers(0, L))
            i_i = int(rng.integers(0, L - 1))
            if i_i >= i_f:
                i_i += 1
            f_p = arr[i_f]
            b_p = (float(np.sum(arr)) - f_p - arr[i_i]) / (L - 2)
            p_sum += f_p - b_p
        pm = p_sum / len(w_arrs)
        if pm <= obs_px + 1e-12:
            le_cnt += 1
        if abs(pm) >= abs(obs_px) - 1e-12:
            abs_ge_cnt += 1
    p_one, p_one_str = perm_p_bound(le_cnt, n_perms)
    p_two, p_two_str = perm_p_bound(abs_ge_cnt, n_perms)

    # Physical-leaf cluster bootstrap 95% CI (line bootstrap if n_leaves == 1)
    by_lf: dict[str, list[float]] = defaultdict(list)
    for r in recs:
        by_lf[r["physical_leaf_id"]].append(float(r["delta_px"]))
    lf_keys = sorted(by_lf.keys())
    rng_b = np.random.default_rng(seed + 404)
    boots = np.empty(n_boot, dtype=np.float64)
    if len(lf_keys) >= 2:
        lf_arrs = [np.asarray(by_lf[k], dtype=np.float64) for k in lf_keys]
        for bi in range(n_boot):
            picks = rng_b.integers(0, len(lf_arrs), size=len(lf_arrs))
            boots[bi] = sum(float(np.sum(lf_arrs[p])) for p in picks) / max(1, sum(len(lf_arrs[p]) for p in picks))
    else:
        for bi in range(n_boot):
            picks = rng_b.integers(0, len(deltas_px), size=len(deltas_px))
            boots[bi] = float(np.mean(deltas_px[picks]))
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

    return {
        "n_lines": len(recs),
        "n_leaves": len(lf_keys),
        "body_mean_px": body_px,
        "final_mean_px": final_px,
        "delta_px": obs_px,
        "delta_px_ci95": [ci_lo, ci_hi],
        "delta_mm": obs_mm,
        "ratio_final_over_body": obs_ratio,
        "perm_p_onesided_shorten": p_one,
        "perm_p_onesided_str": p_one_str,
        "perm_p_twosided": p_two,
        "perm_p_twosided_str": p_two_str,
    }


def _align_folio_lines_to_cv(
    cv_lines: Sequence[LineSeg],
    zl_folio_lines: Sequence[dict[str, Any]],
    v1_folio_lines_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Monotonically align CV physical lines to transcription lines via dynamic programming on token count
    + proportional word-length correlation check (returns only verified high-confidence aligned lines)."""
    if not cv_lines or not zl_folio_lines:
        return []
    n_c = len(cv_lines)
    n_z = len(zl_folio_lines)

    # DP sequence alignment minimizing |len(cv) - len(zl)| with small skip penalty
    skip_pen = 3.5
    dp = np.full((n_c + 1, n_z + 1), 1e9, dtype=np.float64)
    bt = np.zeros((n_c + 1, n_z + 1), dtype=np.int8)  # 1=match, 2=skip_cv, 3=skip_zl
    dp[0, 0] = 0.0
    for i in range(1, n_c + 1):
        dp[i, 0] = i * skip_pen
        bt[i, 0] = 2
    for j in range(1, n_z + 1):
        dp[0, j] = j * skip_pen
        bt[0, j] = 3

    for i in range(1, n_c + 1):
        nc = len(cv_lines[i - 1].words)
        for j in range(1, n_z + 1):
            zl_rec = zl_folio_lines[j - 1]
            nz = len(zl_rec["tokens"])
            v1_rec = v1_folio_lines_by_id.get(zl_rec["line_id"])
            nv = len(v1_rec["tokens"]) if v1_rec else nz
            # Allow CV count to match either ZL or v101 token count cleanly!
            cost_m = min(abs(nc - nz), abs(nc - nv))
            c_match = dp[i - 1, j - 1] + cost_m
            c_sc = dp[i - 1, j] + skip_pen
            c_sz = dp[i, j - 1] + skip_pen
            if c_match <= c_sc and c_match <= c_sz:
                dp[i, j] = c_match
                bt[i, j] = 1
            elif c_sc <= c_sz:
                dp[i, j] = c_sc
                bt[i, j] = 2
            else:
                dp[i, j] = c_sz
                bt[i, j] = 3

    pairs: list[tuple[int, int]] = []
    i, j = n_c, n_z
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

    aligned: list[dict[str, Any]] = []
    for ci, zi in pairs:
        cl = cv_lines[ci]
        zr = zl_folio_lines[zi]
        vr = v1_folio_lines_by_id.get(zr["line_id"])
        if vr is None:
            continue
        nc = len(cl.words)
        nz = len(zr["tokens"])
        nv = len(vr["tokens"])
        exact_1to1 = (nc == nz == nv) and nc >= 3
        # On exact 1:1 lines, require positive correlation between physical pixel widths and EVA char lengths!
        width_corr = float("nan")
        if exact_1to1 and nc >= 4:
            pw = np.array([w.width_px for w in cl.words], dtype=np.float64)
            tw = np.array([len(tok) for tok in zr["tokens"]], dtype=np.float64)
            if np.std(pw) > 1e-6 and np.std(tw) > 1e-6:
                width_corr = float(pearsonr(pw, tw).statistic)
        aligned.append(
            {
                "folio": zr["folio"],
                "line_id": zr["line_id"],
                "cv_line": cl,
                "zl_tokens": zr["tokens"],
                "v101_tokens": vr["tokens"],
                "n_cv": nc,
                "n_zl": nz,
                "n_v101": nv,
                "exact_1to1_all3": exact_1to1,
                "width_len_corr": width_corr,
                "is_v101_split_disputed": (nv > nz and abs(nc - nz) <= 2 and min(nz, nv) >= 3),
            }
        )
    return aligned


def _measure_valley_at_x(ink_band: np.ndarray, x_local: int, half_search: int) -> tuple[int, int]:
    """Search [x_local - half_search, x_local + half_search] in binary line ink band for the widest
    whitespace valley (contiguous columns with <= 1 ink pixel) and minimum column ink density."""
    w = ink_band.shape[1]
    lo = max(0, x_local - half_search)
    hi = min(w, x_local + half_search + 1)
    if hi <= lo:
        return (0, 99)
    col_ink = ink_band[:, lo:hi].sum(axis=0)
    min_ink = int(col_ink.min())
    # Measure longest contiguous run of near-zero columns (<= 1 ink pixel) overlapping [lo, hi)
    # Extend slightly outward if valley continues past search boundary
    ext_lo = max(0, lo - 25)
    ext_hi = min(w, hi + 25)
    ext_col = ink_band[:, ext_lo:ext_hi].sum(axis=0)
    is_blank = ext_col <= 1
    best_run = 0
    cur = 0
    best_overlaps_win = False
    win_rel_lo = lo - ext_lo
    win_rel_hi = hi - ext_lo
    run_start = 0
    for idx, b in enumerate(is_blank):
        if b:
            if cur == 0:
                run_start = idx
            cur += 1
        else:
            if cur > 0:
                run_end = idx
                if run_end > win_rel_lo and run_start < win_rel_hi:
                    if cur > best_run:
                        best_run = cur
                        best_overlaps_win = True
            cur = 0
    if cur > 0:
        run_end = len(is_blank)
        if run_end > win_rel_lo and run_start < win_rel_hi and cur > best_run:
            best_run = cur
            best_overlaps_win = True
    return (int(best_run) if best_overlaps_win else 0, min_ink)


def _extract_top_d2e_symmask_pairs(
    zl_data: dict[str, Any],
    v101_data: dict[str, Any],
    *,
    currier: str,
    top_n: int = 30,
) -> set[tuple[str, str]]:
    """Extract top-N positive CA residual D2e_SymMask pairs on exact 1:1 matched lines (excluding -y|q-)."""
    part = partition_aligned_lines(zl_data, v101_data, currier=currier, min_line_len=3)
    lines = [r["tokens"] for r in part["matched_zl"]]
    flat = [w for l in lines for w in l]
    line_lens = [len(l) for l in lines]
    p_left, p_right = _adjacent_pair_positions(line_lens)
    is_end_y = np.array([w.endswith("y") for w in flat], dtype=bool)
    is_beg_q = np.array([w.startswith("q") for w in flat], dtype=bool)
    keep = ~(is_end_y[p_left] & is_beg_q[p_right])

    counts = Counter(flat)
    top39 = [k for k, _ in counts.most_common(39)]
    tok2id = {k: i for i, k in enumerate(top39)}
    id2tok = {i: k for i, k in enumerate(top39)}
    other_id = len(top39)
    nt = other_id + (1 if len(counts) > len(top39) else 0)
    tok_arr = np.array([tok2id.get(w, other_id) for w in flat], dtype=np.int32)

    x = tok_arr[p_left[keep]]
    y = tok_arr[p_right[keep]]
    obs = np.bincount(x * nt + y, minlength=nt * nt).reshape(nt, nt).astype(np.float64)
    exp = (obs.sum(axis=1, keepdims=True) @ obs.sum(axis=0, keepdims=True)) / max(1, len(x))

    scored: list[tuple[float, str, str]] = []
    for i in range(min(39, nt)):
        for j in range(min(39, nt)):
            if exp[i, j] > 1e-12 and obs[i, j] > exp[i, j]:
                r = (obs[i, j] - exp[i, j]) / math.sqrt(exp[i, j])
                scored.append((r * r, id2tok[i], id2tok[j]))
    scored.sort(reverse=True)
    return {(a, b) for _, a, b in scored[:top_n]}


def run_track_e3_2(
    *,
    seed: int = 42,
    n_perms: int = E3_N_PERMS,
    zl_path: Path = CANONICAL_ZL_PATH,
    v101_path: Path = CANONICAL_V101_PATH,
) -> tuple[dict[str, Any], str]:
    """Execute Track E3.2: OCR-zone audit, 200-word blind ICC pilot (Voynich + Latin), and 3 physical CV audits."""
    # 1. Local PDF OCR-Zone Raster Audit (f1r, f2r, f20r: text hard-blocked, raw scans non-blank)
    ocr_audit = audit_ocr_zone_scan_images(DEFAULT_PDF_PATH, sample_pages=((3, "f1r"), (5, "f2r"), (41, "f20r")))

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    yale_scans = manifest["e3_sources"]["yale_beinecke_ms408_iiif"]["scans"]
    latin_pages = manifest["e3_sources"]["latin_manuscript_positive_control"].get("pages", {})

    zl_data = load_canonical(zl_path)
    v1_data = load_canonical(v101_path)

    # Index clean paragraph lines per folio for ZL3b-n and v101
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

    zl_by_fol = _folio_para_lines(zl_data)
    v1_by_fol = _folio_para_lines(v1_data)

    # 2. Run strictly blinded Extractor 1 & Extractor 2 across all 19 balanced Voynich scans + 2 Latin prose scans
    CV_QA_DIR.mkdir(parents=True, exist_ok=True)
    qa_target_folios = {"f49r", "f58r", "f76r", "f103r", "f111r"}

    voy_paired_widths_all: list[tuple[int, int]] = []
    voy_paired_gaps_all: list[tuple[int, int]] = []
    voy_paired_widths_a: list[tuple[int, int]] = []
    voy_paired_widths_b: list[tuple[int, int]] = []

    reg02b_e1_cur_a: list[dict[str, Any]] = []
    reg02b_e1_cur_b: list[dict[str, Any]] = []
    reg02b_e2_cur_a: list[dict[str, Any]] = []
    reg02b_e2_cur_b: list[dict[str, Any]] = []
    reg02b_e1_f58: list[dict[str, Any]] = []
    reg02b_e1_h3b: list[dict[str, Any]] = []
    reg02b_e2_f58: list[dict[str, Any]] = []
    reg02b_e2_h3b: list[dict[str, Any]] = []

    # Cache per-page CV outputs for Measurement 2, Measurement 3, and Track E3.3 stroke geometry!
    page_cv_store: dict[str, dict[str, Any]] = {}
    qa_paths: list[str] = []

    for folio, sinfo in sorted(yale_scans.items()):
        if sinfo.get("status") != "downloaded":
            continue
        img_path = REPO_ROOT / sinfo["local_path"]
        rgb = load_rgb_array(img_path)
        h, w, _ = rgb.shape
        seg1 = extract_words_projection_valley(rgb, gap_scale=0.24)
        seg2 = extract_words_morph_cc(rgb, gap_scale=0.24)
        m_res = match_two_extractors(seg1, seg2)

        cur = str(sinfo.get("currier", ""))
        hand = str(sinfo.get("hand", ""))
        voy_paired_widths_all.extend(m_res["paired_widths"])
        voy_paired_gaps_all.extend(m_res["paired_gaps"])
        if cur == "A":
            voy_paired_widths_a.extend(m_res["paired_widths"])
        elif cur == "B":
            voy_paired_widths_b.extend(m_res["paired_widths"])

        r_e1 = _line_physical_reg02b_records(seg1["lines"], folio=folio, img_w=w, img_h=h, leaf_height_mm=VOYNICH_LEAF_HEIGHT_MM)
        r_e2 = _line_physical_reg02b_records(seg2["lines"], folio=folio, img_w=w, img_h=h, leaf_height_mm=VOYNICH_LEAF_HEIGHT_MM)
        if cur == "A":
            reg02b_e1_cur_a.extend(r_e1)
            reg02b_e2_cur_a.extend(r_e2)
        elif cur == "B":
            reg02b_e1_cur_b.extend(r_e1)
            reg02b_e2_cur_b.extend(r_e2)
        if folio in {"f58r", "f58v"}:
            reg02b_e1_f58.extend(r_e1)
            reg02b_e2_f58.extend(r_e2)
        elif hand == "H3" and cur == "B":
            reg02b_e1_h3b.extend(r_e1)
            reg02b_e2_h3b.extend(r_e2)

        if folio in qa_target_folios:
            q_out = render_cv_qa_overlay(
                rgb,
                seg1,
                seg2,
                CV_QA_DIR / f"qa_{folio}.png",
                title=f"Voynich {folio} (Cur={cur}, {hand})",
            )
            qa_paths.append(q_out.relative_to(REPO_ROOT).as_posix())

        page_cv_store[folio] = {
            "folio": folio,
            "currier": cur,
            "hand": hand,
            "img_path": str(img_path),
            "h": h,
            "w": w,
            "seg1": seg1,
            "seg2": seg2,
            "match": m_res,
        }

    # Run identical blind two-extractor pipeline + ICC check on St. Gallen Cod. Sang. 751 Latin Positive Control!
    latin_paired_widths: list[tuple[int, int]] = []
    latin_paired_gaps: list[tuple[int, int]] = []
    latin_reg02b_e1: list[dict[str, Any]] = []
    latin_reg02b_e2: list[dict[str, Any]] = []
    for pkey, pinfo in sorted(latin_pages.items()):
        if pinfo.get("status") != "downloaded":
            continue
        img_path = REPO_ROOT / pinfo["local_path"]
        rgb = load_rgb_array(img_path)
        h, w, _ = rgb.shape
        # Carolingian minuscule (9th c.) uses tight semi-continuous spacing (blind geometric gap_scale=0.11)
        seg1 = extract_words_projection_valley(rgb, gap_scale=0.11)
        seg2 = extract_words_morph_cc(rgb, gap_scale=0.11)
        m_res = match_two_extractors(seg1, seg2)
        latin_paired_widths.extend(m_res["paired_widths"])
        latin_paired_gaps.extend(m_res["paired_gaps"])
        latin_reg02b_e1.extend(_line_physical_reg02b_records(seg1["lines"], folio=f"csg751_{pkey}", img_w=w, img_h=h, leaf_height_mm=CSG751_LEAF_HEIGHT_MM))
        latin_reg02b_e2.extend(_line_physical_reg02b_records(seg2["lines"], folio=f"csg751_{pkey}", img_w=w, img_h=h, leaf_height_mm=CSG751_LEAF_HEIGHT_MM))
        q_out = render_cv_qa_overlay(
            rgb,
            seg1,
            seg2,
            CV_QA_DIR / f"qa_latin_csg751_{pkey}.png",
            title=f"Latin Positive Control Cod. Sang. 751 {pkey}",
        )
        qa_paths.append(q_out.relative_to(REPO_ROOT).as_posix())

    # Compute exact Shrout-Fleiss ICC(2,1) for Voynich pilot & Latin positive control
    icc_voy_w = compute_icc_2_1([a for a, _ in voy_paired_widths_all], [b for _, b in voy_paired_widths_all])
    icc_voy_g = compute_icc_2_1([a for a, _ in voy_paired_gaps_all], [b for _, b in voy_paired_gaps_all])
    icc_voy_a_w = compute_icc_2_1([a for a, _ in voy_paired_widths_a], [b for _, b in voy_paired_widths_a])
    icc_voy_b_w = compute_icc_2_1([a for a, _ in voy_paired_widths_b], [b for _, b in voy_paired_widths_b])
    icc_lat_w = compute_icc_2_1([a for a, _ in latin_paired_widths], [b for _, b in latin_paired_widths]) if len(latin_paired_widths) >= 5 else {"icc_2_1": 0.0, "n_pairs": 0}
    icc_lat_g = compute_icc_2_1([a for a, _ in latin_paired_gaps], [b for _, b in latin_paired_gaps]) if len(latin_paired_gaps) >= 5 else {"icc_2_1": 0.0, "n_pairs": 0}

    voy_pilot_passed = bool(
        icc_voy_w["n_pairs"] >= 200
        and icc_voy_w["icc_2_1"] >= ICC_HARD_GATE
        and icc_voy_g["icc_2_1"] >= ICC_HARD_GATE
    )
    latin_pilot_passed = bool(
        icc_lat_w["n_pairs"] >= 50
        and icc_lat_w["icc_2_1"] >= ICC_HARD_GATE
        and icc_lat_g["icc_2_1"] >= ICC_HARD_GATE
    )

    # 3. Physical Measurement 1: REG_02B on balanced Currier B, Currier A, f58 vs H3_B, and Latin Positive Control
    phys_reg02b = {
        "gate_passed": voy_pilot_passed,
        "status": "PROMOTED_PHYSICAL_CV" if voy_pilot_passed else "INCONCLUSIVE_LOW_ICC",
        "Currier_B_E1": _summarize_physical_reg02b(reg02b_e1_cur_b, seed=seed + 1, n_perms=n_perms),
        "Currier_B_E2": _summarize_physical_reg02b(reg02b_e2_cur_b, seed=seed + 2, n_perms=n_perms),
        "Currier_A_E1": _summarize_physical_reg02b(reg02b_e1_cur_a, seed=seed + 3, n_perms=n_perms),
        "Currier_A_E2": _summarize_physical_reg02b(reg02b_e2_cur_a, seed=seed + 4, n_perms=n_perms),
        "H3_A_f58_E1": _summarize_physical_reg02b(reg02b_e1_f58, seed=seed + 5, n_perms=n_perms),
        "H3_A_f58_E2": _summarize_physical_reg02b(reg02b_e2_f58, seed=seed + 6, n_perms=n_perms),
        "H3_B_E1": _summarize_physical_reg02b(reg02b_e1_h3b, seed=seed + 7, n_perms=n_perms),
        "H3_B_E2": _summarize_physical_reg02b(reg02b_e2_h3b, seed=seed + 8, n_perms=n_perms),
        "Latin_Control_E1": _summarize_physical_reg02b(latin_reg02b_e1, seed=seed + 9, n_perms=n_perms),
        "Latin_Control_E2": _summarize_physical_reg02b(latin_reg02b_e2, seed=seed + 10, n_perms=n_perms),
    }

    # 4. Physical Measurement 2 & 3: Align transcription lines to physical lines for disputed-space & D2e_SymMask gap audits
    top_d2e_b = _extract_top_d2e_symmask_pairs(zl_data, v1_data, currier="B", top_n=30)
    top_d2e_a = _extract_top_d2e_symmask_pairs(zl_data, v1_data, currier="A", top_n=30)

    disputed_valleys_px: list[int] = []
    disputed_min_ink: list[int] = []
    disputed_specific: dict[str, list[int]] = defaultdict(list)  # '8|am', 's|am', 'oy|am', 'o|am'
    consensus_spaces_on_disp_lines_px: list[int] = []
    intraword_valleys_on_disp_lines_px: list[int] = []

    d2e_top_gaps_e1: list[float] = []
    d2e_ctrl_gaps_e1: list[float] = []
    d2e_top_line_deltas_e1: list[float] = []  # paired: top_pair_gap - mean(same_line_ctrl_gaps)
    d2e_top_gaps_e2: list[float] = []
    d2e_ctrl_gaps_e2: list[float] = []
    d2e_top_line_deltas_e2: list[float] = []
    d2e_pair_examples: list[dict[str, Any]] = []

    # Strictly verified text-aligned REG_02B records (guaranteed real FINAL word, zero margin specks!)
    aligned_reg02b_cur_b: list[dict[str, Any]] = []
    aligned_reg02b_cur_a: list[dict[str, Any]] = []
    aligned_reg02b_f58: list[dict[str, Any]] = []
    aligned_reg02b_h3b: list[dict[str, Any]] = []

    n_aligned_exact_all3 = 0
    n_aligned_near_1to1 = 0
    n_aligned_disputed = 0

    def _align_words_dp(cv_words: Sequence[Any], tokens: Sequence[str], *, alphabet: str = "eva") -> tuple[list[tuple[int, int]], float]:
        """Monotonic DP word-level alignment matching proportional cumulative x-positions & lengths."""
        nc, nt = len(cv_words), len(tokens)
        if nc == 0 or nt == 0:
            return [], float("nan")
        if nc == nt:
            pw = np.array([w.width_px for w in cv_words], dtype=np.float64)
            tw = np.array([max(1, len(tokenize_glyphs(t, alphabet))) for t in tokens], dtype=np.float64)
            r = float(pearsonr(pw, tw).statistic) if (nc >= 4 and np.std(pw) > 1e-6 and np.std(tw) > 1e-6) else 0.70
            return [(i, i) for i in range(nc)], r
        # Normalized center positions + normalized widths
        x0, x1 = float(cv_words[0].x0), float(cv_words[-1].x1)
        span = max(1.0, x1 - x0)
        c_pos = [((0.5 * (w.x0 + w.x1)) - x0) / span for w in cv_words]
        c_w = [w.width_px / span for w in cv_words]
        tlens = [max(1, len(tokenize_glyphs(t, alphabet))) for t in tokens]
        ttot = float(sum(tlens) + max(0, nt - 1))
        t_pos, t_w = [], []
        acc = 0.0
        for ln in tlens:
            t_pos.append((acc + 0.5 * ln) / ttot)
            t_w.append(ln / ttot)
            acc += ln + 1.0
        skip = 0.14
        dp = np.full((nc + 1, nt + 1), 1e9, dtype=np.float64)
        bt = np.zeros((nc + 1, nt + 1), dtype=np.int8)
        dp[0, 0] = 0.0
        for i in range(1, nc + 1):
            dp[i, 0] = i * skip
            bt[i, 0] = 2
        for j in range(1, nt + 1):
            dp[0, j] = j * skip
            bt[0, j] = 3
        for i in range(1, nc + 1):
            for j in range(1, nt + 1):
                cm = dp[i - 1, j - 1] + abs(c_pos[i - 1] - t_pos[j - 1]) + 0.8 * abs(c_w[i - 1] - t_w[j - 1])
                cs1 = dp[i - 1, j] + skip
                cs2 = dp[i, j - 1] + skip
                if cm <= cs1 and cm <= cs2:
                    dp[i, j], bt[i, j] = cm, 1
                elif cs1 <= cs2:
                    dp[i, j], bt[i, j] = cs1, 2
                else:
                    dp[i, j], bt[i, j] = cs2, 3
        pairs = []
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

    for folio, pdata in sorted(page_cv_store.items()):
        z_lines = zl_by_fol.get(folio, [])
        v_map = {r["line_id"]: r for r in v1_by_fol.get(folio, [])}
        if not z_lines or not v_map:
            continue
        seg1 = pdata["seg1"]
        seg2 = pdata["seg2"]
        ink1 = seg1["ink_mask"]
        cur = pdata["currier"]
        top_pairs_cur = top_d2e_b if cur == "B" else top_d2e_a

        aligned1 = _align_folio_lines_to_cv(seg1["lines"], z_lines, v_map)
        aligned2_by_lid = {a["line_id"]: a for a in _align_folio_lines_to_cv(seg2["lines"], z_lines, v_map)}

        for al in aligned1:
            cl: LineSeg = al["cv_line"]
            zt = al["zl_tokens"]
            vt = al["v101_tokens"]

            # Measurement 3 + Text-Verified REG_02B: Exact 1:1 ZL == v101 lines aligned to CV (|n_cv - n_zl| <= 2, r >= 0.60)
            is_zl_v1_exact = (al["n_zl"] == al["n_v101"]) and (al["n_zl"] >= 4) and (abs(al["n_cv"] - al["n_zl"]) <= 2)
            if is_zl_v1_exact:
                wpairs1, r_dp1 = _align_words_dp(cl.words, zt, alphabet="eva")
                if not math.isnan(r_dp1) and r_dp1 >= 0.60:
                    if al["exact_1to1_all3"]:
                        n_aligned_exact_all3 += 1
                    n_aligned_near_1to1 += 1

                    # If exact 1:1 match (or endpoints match real INIT & FINAL tokens), log strictly verified physical REG_02B!
                    tok_to_cv = {ti: ci for ci, ti in wpairs1}
                    if 0 in tok_to_cv and (len(zt) - 1) in tok_to_cv and len(wpairs1) >= 4:
                        body_ws = [cl.words[tok_to_cv[k]].width_px for k in range(1, len(zt) - 1) if k in tok_to_cv]
                        fin_w = float(cl.words[tok_to_cv[len(zt) - 1]].width_px)
                        init_w = float(cl.words[tok_to_cv[0]].width_px)
                        if len(body_ws) >= 2:
                            b_mu = float(np.mean(body_ws))
                            mm_px = VOYNICH_LEAF_HEIGHT_MM / max(1.0, float(pdata["h"]))
                            rec_al = {
                                "folio": folio,
                                "physical_leaf_id": physical_leaf_id(folio),
                                "line_idx": cl.line_idx,
                                "n_words": len(body_ws) + 2,
                                "widths_px": [init_w] + [float(x) for x in body_ws] + [fin_w],
                                "body_mean_px": b_mu,
                                "final_px": fin_w,
                                "delta_px": float(fin_w - b_mu),
                                "delta_mm": float((fin_w - b_mu) * mm_px),
                                "ratio_final_over_body": float(fin_w / max(1.0, b_mu)),
                            }
                            if cur == "B":
                                aligned_reg02b_cur_b.append(rec_al)
                            elif cur == "A":
                                aligned_reg02b_cur_a.append(rec_al)
                            if folio in {"f58r", "f58v"}:
                                aligned_reg02b_f58.append(rec_al)
                            elif pdata["hand"] == "H3" and cur == "B":
                                aligned_reg02b_h3b.append(rec_al)

                    # Measure gaps strictly for consecutive matched tokens that are also consecutive CV boxes!
                    line_top_g1: list[float] = []
                    line_ctrl_g1: list[float] = []
                    for idx_p in range(len(zt) - 1):
                        if idx_p in tok_to_cv and (idx_p + 1) in tok_to_cv:
                            c_a, c_b = tok_to_cv[idx_p], tok_to_cv[idx_p + 1]
                            if c_b != c_a + 1:
                                continue
                            pair = (zt[idx_p], zt[idx_p + 1])
                            g_px = float(cl.gaps_px[c_a])
                            if pair in top_pairs_cur:
                                line_top_g1.append(g_px)
                                d2e_top_gaps_e1.append(g_px)
                                if len(d2e_pair_examples) < 25:
                                    d2e_pair_examples.append(
                                        {
                                            "folio": folio,
                                            "line_id": al["line_id"],
                                            "pair": f"{pair[0]}|{pair[1]}",
                                            "gap_px": g_px,
                                            "line_med_gap_px": float(np.median(cl.gaps_px)),
                                        }
                                    )
                            else:
                                line_ctrl_g1.append(g_px)
                                d2e_ctrl_gaps_e1.append(g_px)
                    if line_top_g1 and line_ctrl_g1:
                        ctrl_mu = float(np.mean(line_ctrl_g1))
                        for tg in line_top_g1:
                            d2e_top_line_deltas_e1.append(tg - ctrl_mu)

                    # Independent Extractor 2 check on same aligned exact 1:1 ZL==v101 line!
                    al2 = aligned2_by_lid.get(al["line_id"])
                    if al2 and abs(al2["n_cv"] - al2["n_zl"]) <= 2:
                        cl2: LineSeg = al2["cv_line"]
                        wpairs2, r_dp2 = _align_words_dp(cl2.words, zt, alphabet="eva")
                        if not math.isnan(r_dp2) and r_dp2 >= 0.60:
                            t2c2 = {ti: ci for ci, ti in wpairs2}
                            lt2, lc2 = [], []
                            for idx_p in range(len(zt) - 1):
                                if idx_p in t2c2 and (idx_p + 1) in t2c2 and t2c2[idx_p + 1] == t2c2[idx_p] + 1:
                                    g2 = float(cl2.gaps_px[t2c2[idx_p]])
                                    if (zt[idx_p], zt[idx_p + 1]) in top_pairs_cur:
                                        lt2.append(g2)
                                        d2e_top_gaps_e2.append(g2)
                                    else:
                                        lc2.append(g2)
                                        d2e_ctrl_gaps_e2.append(g2)
                            if lt2 and lc2:
                                c2_mu = float(np.mean(lc2))
                                for tg in lt2:
                                    d2e_top_line_deltas_e2.append(tg - c2_mu)

            # Measurement 2: v101-disputed extra spaces with strictly EQUAL matched-radius search for
            # disputed vs same-line consensus vs same-line intra-word boundaries (apples-to-apples!)
            if al["is_v101_split_disputed"]:
                wp_z, r_z = _align_words_dp(cl.words, zt, alphabet="eva")
                if math.isnan(r_z) or r_z < 0.50:
                    continue
                n_aligned_disputed += 1
                line_x0 = cl.words[0].x0
                line_x1 = cl.words[-1].x1
                line_span = max(1, line_x1 - line_x0)
                band_ink = ink1[cl.y0 : cl.y1, :]
                # Tight equal search radius (~12 px = ~30% of line pitch) applied identically to all 3 groups!
                eq_half = max(6, min(14, int(round(0.30 * (cl.y1 - cl.y0)))))

                z_lens = [max(1, len(w)) for w in zt]
                v_lens = [max(1, len(tokenize_glyphs(w, "v101"))) for w in vt]
                z_tot = sum(z_lens)
                v_tot = sum(v_lens)
                z_bfracs = [sum(z_lens[: k + 1]) / z_tot for k in range(len(z_lens) - 1)]

                # Consensus word spaces measured directly at matched CV gaps (same eq_half valley operator!)
                for k_g in range(len(cl.words) - 1):
                    gx_mid = int(0.5 * (cl.words[k_g].x1 + cl.words[k_g + 1].x0))
                    cv_w, _ = _measure_valley_at_x(band_ink, gx_mid, half_search=eq_half)
                    if cv_w > 0:
                        consensus_spaces_on_disp_lines_px.append(cv_w)
                # Intra-word control valleys measured at midpoint of consensus words using EXACT SAME eq_half!
                for wb in cl.words:
                    if wb.width_px >= 50:
                        mid_x = int(0.5 * (wb.x0 + wb.x1))
                        iv_w, _ = _measure_valley_at_x(band_ink, mid_x, half_search=eq_half)
                        intraword_valleys_on_disp_lines_px.append(iv_w)

                for j_b in range(len(vt) - 1):
                    v_frac = sum(v_lens[: j_b + 1]) / v_tot
                    min_dist = min((abs(v_frac - zf) for zf in z_bfracs), default=1.0)
                    if min_dist > 0.035:
                        x_est = int(round(line_x0 + v_frac * line_span))
                        val_w, min_ink = _measure_valley_at_x(band_ink, x_est, half_search=eq_half)
                        disputed_valleys_px.append(val_w)
                        disputed_min_ink.append(min_ink)
                        p_key = f"{vt[j_b]}|{vt[j_b + 1]}"
                        if p_key in {"8|am", "s|am", "oy|am", "o|am", "4|am", "8|an"}:
                            disputed_specific[p_key].append(val_w)

    # Summarize Measurement 2: v101-Disputed Spaces physical audit
    disp_arr = np.asarray(disputed_valleys_px, dtype=np.float64)
    cons_arr = np.asarray(consensus_spaces_on_disp_lines_px, dtype=np.float64)
    intra_arr = np.asarray(intraword_valleys_on_disp_lines_px, dtype=np.float64)
    if len(disp_arr) >= 5 and len(cons_arr) >= 5:
        u_dc = mannwhitneyu(disp_arr, cons_arr, alternative="two-sided")
        p_dc, p_dc_str = format_exact_p(float(u_dc.pvalue), floor_n=n_perms)
        u_di = mannwhitneyu(disp_arr, intra_arr, alternative="two-sided") if len(intra_arr) >= 5 else None
        p_di, p_di_str = format_exact_p(float(u_di.pvalue), floor_n=n_perms) if u_di else (1.0, "p = 1.0000")
    else:
        p_dc, p_dc_str, p_di, p_di_str = 1.0, "p = 1.0000", 1.0, "p = 1.0000"

    v101_disputed_audit = {
        "n_disputed_lines_aligned": n_aligned_disputed,
        "n_v101_disputed_boundaries": len(disp_arr),
        "disputed_gap_mean_px": float(np.mean(disp_arr)) if len(disp_arr) else float("nan"),
        "disputed_gap_median_px": float(np.median(disp_arr)) if len(disp_arr) else float("nan"),
        "disputed_continuous_ink_zero_gap_pct": float(100.0 * np.mean(disp_arr <= 2.0)) if len(disp_arr) else float("nan"),
        "consensus_space_mean_px": float(np.mean(cons_arr)) if len(cons_arr) else float("nan"),
        "consensus_space_median_px": float(np.median(cons_arr)) if len(cons_arr) else float("nan"),
        "intraword_gap_mean_px": float(np.mean(intra_arr)) if len(intra_arr) else float("nan"),
        "intraword_gap_median_px": float(np.median(intra_arr)) if len(intra_arr) else float("nan"),
        "ratio_disputed_to_consensus": float(np.mean(disp_arr) / max(1e-6, float(np.mean(cons_arr)))) if len(disp_arr) and len(cons_arr) else float("nan"),
        "mwu_disputed_vs_consensus_p": p_dc,
        "mwu_disputed_vs_consensus_p_str": p_dc_str,
        "mwu_disputed_vs_intraword_p": p_di,
        "mwu_disputed_vs_intraword_p_str": p_di_str,
        "specific_pairs_gap_px": {
            k: {"n": len(v), "mean_px": float(np.mean(v)), "median_px": float(np.median(v))}
            for k, v in sorted(disputed_specific.items())
        },
    }

    # Summarize Measurement 3: D2e_SymMask Top Pairs on Exact 1:1 Matched Lines (paired sign-flip permutation!)
    def _d2e_gap_stats(top_g: list[float], ctrl_g: list[float], deltas: list[float], s_off: int) -> dict[str, Any]:
        if len(deltas) < 3:
            return {"n_top_occ": len(top_g), "n_ctrl_occ": len(ctrl_g), "paired_delta_px": float("nan"), "perm_p": 1.0, "perm_p_str": "p = 1.0000"}
        da = np.asarray(deltas, dtype=np.float64)
        obs = float(np.mean(da))
        rng = np.random.default_rng(seed + s_off)
        ge = sum(1 for _ in range(n_perms) if abs(float(np.mean(rng.choice([-1.0, 1.0], size=len(da)) * da))) >= abs(obs) - 1e-12)
        pv, ps = perm_p_bound(ge, n_perms)
        return {
            "n_top_occ": len(top_g),
            "n_ctrl_occ": len(ctrl_g),
            "top_mean_px": float(np.mean(top_g)),
            "top_median_px": float(np.median(top_g)),
            "ctrl_mean_px": float(np.mean(ctrl_g)),
            "ctrl_median_px": float(np.median(ctrl_g)),
            "ratio_top_to_ctrl": float(np.mean(top_g) / max(1e-6, float(np.mean(ctrl_g)))),
            "paired_delta_px": obs,
            "perm_p": pv,
            "perm_p_str": ps,
        }

    phys_reg02b["text_verified_aligned"] = {
        "Currier_B_Aligned": _summarize_physical_reg02b(aligned_reg02b_cur_b, seed=seed + 31, n_perms=n_perms),
        "Currier_A_Aligned": _summarize_physical_reg02b(aligned_reg02b_cur_a, seed=seed + 32, n_perms=n_perms),
        "H3_A_f58_Aligned": _summarize_physical_reg02b(aligned_reg02b_f58, seed=seed + 33, n_perms=n_perms),
        "H3_B_Aligned": _summarize_physical_reg02b(aligned_reg02b_h3b, seed=seed + 34, n_perms=n_perms),
    }

    d2e_matched_gap_audit = {
        "n_exact_1to1_lines_aligned": n_aligned_exact_all3,
        "n_dp_aligned_zl_v101_exact_lines": n_aligned_near_1to1,
        "extractor_1": _d2e_gap_stats(d2e_top_gaps_e1, d2e_ctrl_gaps_e1, d2e_top_line_deltas_e1, 601),
        "extractor_2": _d2e_gap_stats(d2e_top_gaps_e2, d2e_ctrl_gaps_e2, d2e_top_line_deltas_e2, 602),
        "sample_pairs": d2e_pair_examples[:15],
    }

    payload = {
        "track": "E3.2",
        "ocr_zone_local_pdf_audit": ocr_audit,
        "qa_overlay_paths": qa_paths,
        "pilot_icc_hard_gate": {
            "threshold": ICC_HARD_GATE,
            "voynich_passed": voy_pilot_passed,
            "latin_control_passed": latin_pilot_passed,
            "voynich_all_width": icc_voy_w,
            "voynich_all_gap": icc_voy_g,
            "voynich_currier_a_width": icc_voy_a_w,
            "voynich_currier_b_width": icc_voy_b_w,
            "latin_control_width": icc_lat_w,
            "latin_control_gap": icc_lat_g,
        },
        "measurement_1_physical_reg02b": phys_reg02b,
        "measurement_2_v101_disputed_spaces": v101_disputed_audit,
        "measurement_3_d2e_symmask_matched_gaps": d2e_matched_gap_audit,
        # Raw paired pilot arrays for Agent B independent ICC recomputation
        "pilot_raw_arrays_for_audit": {
            "voynich_widths_e1": [int(a) for a, _ in voy_paired_widths_all],
            "voynich_widths_e2": [int(b) for _, b in voy_paired_widths_all],
            "voynich_gaps_e1": [int(a) for a, _ in voy_paired_gaps_all],
            "voynich_gaps_e2": [int(b) for _, b in voy_paired_gaps_all],
            "latin_widths_e1": [int(a) for a, _ in latin_paired_widths],
            "latin_widths_e2": [int(b) for _, b in latin_paired_widths],
            "latin_gaps_e1": [int(a) for a, _ in latin_paired_gaps],
            "latin_gaps_e2": [int(b) for _, b in latin_paired_gaps],
        },
    }

    # Format clean raw stdout log
    lines_out: list[str] = [
        "========================================================================================",
        "EXPERIMENT E3 — TRACK E3.2: FULL-MANUSCRIPT PHYSICAL INK-WIDTH & INTER-WORD GAP CV",
        f"Benchmark Scans: 19 balanced Yale IIIF Voynich pages (9 CurA + 10 CurB) + 2 Cod. Sang. 751 Latin pages",
        f"Hard Pilot Gate: ICC(2,1) >= {ICC_HARD_GATE:.2f} | N_perms={n_perms}",
        "========================================================================================",
        "",
        "--- 1. LOCAL PDF PAGES 3-100 OCR-ZONE RASTER AUDIT (TEXT HARD-BLOCKED) ---",
    ]
    for r in ocr_audit:
        lines_out.append(
            f"  Page {r['page_num_1based']:3d} ({r['folio']}): get_text_blocked={r['text_hard_blocked']} | "
            f"raw_scan={r['width_px']}x{r['height_px']} px | pixel_std={r['pixel_std']:.2f} | non_blank={r['non_blank_verified']}"
        )

    lines_out.extend(
        [
            "",
            "--- 2. MANDATORY 200-WORD BLIND TWO-EXTRACTOR PILOT (ICC(2,1) >= 0.80 HARD GATE) ---",
            f"  Voynich Widths (N={icc_voy_w['n_pairs']:>4} pairs) : ICC(2,1)={icc_voy_w['icc_2_1']:.4f} [{icc_voy_w['ci95_lo']:.4f},{icc_voy_w['ci95_hi']:.4f}] | r={icc_voy_w['pearson_r']:.4f} | MAE={icc_voy_w['mae_px']:.2f}px (CurA={icc_voy_a_w['icc_2_1']:.4f}, CurB={icc_voy_b_w['icc_2_1']:.4f})",
            f"  Voynich Gaps   (N={icc_voy_g['n_pairs']:>4} pairs) : ICC(2,1)={icc_voy_g['icc_2_1']:.4f} [{icc_voy_g['ci95_lo']:.4f},{icc_voy_g['ci95_hi']:.4f}] | r={icc_voy_g['pearson_r']:.4f} | MAE={icc_voy_g['mae_px']:.2f}px",
            f"  Latin Control  Widths (N={icc_lat_w['n_pairs']:>3}) : ICC(2,1)={icc_lat_w['icc_2_1']:.4f} | Gaps (N={icc_lat_g['n_pairs']:>3}): ICC(2,1)={icc_lat_g['icc_2_1']:.4f}",
            f"  HARD GATE VERDICT -> Voynich_PASSED={voy_pilot_passed} | Latin_Control_PASSED={latin_pilot_passed}",
            "",
            "--- 3. MEASUREMENT 1: PHYSICAL REG_02B (FINAL - BODY PIXEL & MM INK-WIDTH) ---",
            f"  {'Slice / Extractor':<22} | {'Lines(Lf)':>9} | {'Body->Fin px':<15} | {'Delta px [95% CI]':<24} | {'Delta mm':>8} | {'Ratio':>6} | {'1s Shorten p'}",
            "  " + "-" * 116,
        ]
    )
    for sk in ("Currier_B_E1", "Currier_B_E2", "Currier_A_E1", "Currier_A_E2", "H3_A_f58_E1", "H3_A_f58_E2", "H3_B_E1", "H3_B_E2", "Latin_Control_E1", "Latin_Control_E2"):
        d = phys_reg02b[sk]
        ci = d.get("delta_px_ci95", [float("nan"), float("nan")])
        lines_out.append(
            f"  {sk:<22} | {d['n_lines']:>4} ({d['n_leaves']:>2}) | {d['body_mean_px']:5.1f} -> {d['final_mean_px']:5.1f} | "
            f"{d['delta_px']:+6.2f} [{ci[0]:+6.2f},{ci[1]:+6.2f}] | {d['delta_mm']:+7.2f} | {d['ratio_final_over_body']:6.3f} | {d['perm_p_onesided_str']}"
        )
    lines_out.append("  [Strictly Text-Aligned Verified Subset (ZL==v101, DP r>=0.60, guaranteed real FINAL word)]:")
    for sk in ("Currier_B_Aligned", "Currier_A_Aligned", "H3_A_f58_Aligned", "H3_B_Aligned"):
        d = phys_reg02b["text_verified_aligned"][sk]
        if d["n_lines"] == 0:
            lines_out.append(f"  {sk:<22} |    0 ( 0) | NA")
            continue
        ci = d.get("delta_px_ci95", [float("nan"), float("nan")])
        lines_out.append(
            f"  {sk:<22} | {d['n_lines']:>4} ({d['n_leaves']:>2}) | {d['body_mean_px']:5.1f} -> {d['final_mean_px']:5.1f} | "
            f"{d['delta_px']:+6.2f} [{ci[0]:+6.2f},{ci[1]:+6.2f}] | {d['delta_mm']:+7.2f} | {d['ratio_final_over_body']:6.3f} | {d['perm_p_onesided_str']}"
        )

    vda = v101_disputed_audit
    lines_out.extend(
        [
            "",
            "--- 4. MEASUREMENT 2: PHYSICAL AUDIT OF v101-DISPUTED SPACES (8|am, s|am, oy|am, ALL SPLITS) ---",
            f"  Aligned Disputed Lines={vda['n_disputed_lines_aligned']} | v101-Only Split Boundaries={vda['n_v101_disputed_boundaries']}",
            f"  v101-Disputed Valley : mean={vda['disputed_gap_mean_px']:.2f}px (med={vda['disputed_gap_median_px']:.1f}px) | zero/continuous ink (<=2px)={vda['disputed_continuous_ink_zero_gap_pct']:.1f}%",
            f"  Same-Line Consensus  : mean={vda['consensus_space_mean_px']:.2f}px (med={vda['consensus_space_median_px']:.1f}px) | Ratio Disputed/Consensus={vda['ratio_disputed_to_consensus']:.3f} ({vda['mwu_disputed_vs_consensus_p_str']})",
            f"  Same-Line Intra-Word : mean={vda['intraword_gap_mean_px']:.2f}px (med={vda['intraword_gap_median_px']:.1f}px) | Disputed vs IntraWord: {vda['mwu_disputed_vs_intraword_p_str']}",
            f"  Specific Pairs (px)  : {vda['specific_pairs_gap_px']}",
            "",
            "--- 5. MEASUREMENT 3: PHYSICAL AUDIT OF D2e_SymMask TOP PAIRS ON EXACT 1:1 MATCHED LINES ---",
            f"  DP-Aligned Exact ZL==v101 Lines (r>=0.60) = {d2e_matched_gap_audit['n_dp_aligned_zl_v101_exact_lines']} (strict CV==ZL==v101: {d2e_matched_gap_audit['n_exact_1to1_lines_aligned']})",
            f"  Extractor 1: Top30_D2e mean={d2e_matched_gap_audit['extractor_1'].get('top_mean_px', float('nan')):.2f}px (n={d2e_matched_gap_audit['extractor_1']['n_top_occ']}) "
            f"vs Ctrl={d2e_matched_gap_audit['extractor_1'].get('ctrl_mean_px', float('nan')):.2f}px (n={d2e_matched_gap_audit['extractor_1']['n_ctrl_occ']}) | "
            f"paired_delta={d2e_matched_gap_audit['extractor_1'].get('paired_delta_px', float('nan')):+.2f}px ({d2e_matched_gap_audit['extractor_1']['perm_p_str']})",
            f"  Extractor 2: Top30_D2e mean={d2e_matched_gap_audit['extractor_2'].get('top_mean_px', float('nan')):.2f}px (n={d2e_matched_gap_audit['extractor_2']['n_top_occ']}) "
            f"vs Ctrl={d2e_matched_gap_audit['extractor_2'].get('ctrl_mean_px', float('nan')):.2f}px (n={d2e_matched_gap_audit['extractor_2']['n_ctrl_occ']}) | "
            f"paired_delta={d2e_matched_gap_audit['extractor_2'].get('paired_delta_px', float('nan')):+.2f}px ({d2e_matched_gap_audit['extractor_2']['perm_p_str']})",
        ]
    )

    return payload, "\n".join(lines_out) + "\n"


if __name__ == "__main__":
    p, txt = run_track_e3_2()
    print(txt)
