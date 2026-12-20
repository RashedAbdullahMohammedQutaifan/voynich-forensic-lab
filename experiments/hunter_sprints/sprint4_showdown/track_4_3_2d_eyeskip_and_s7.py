"""Track 4.3 — The Mechanistic Showdown: 2D Physical Vertical Eye-Skip on 67 Cached Yale IIIF Scans
+ Calibrated `S7_copy_mutate_visual` Four-Signature Gauntlet.

Strictly isolated under `experiments/hunter_sprints/sprint4_showdown/`.
- Part A (2D Physical Vertical Proximity Test — Zero New Downloads):
    Reuses the 67 already-cached Yale IIIF scans (`data/raw/iiif_scans/voynich/*.jpg`, 44 physical
    leaves, read-only) via locked E4.2 CV extraction (`extract_words_projection_valley` + sensitivity
    `extract_words_morph_cc`, `UNIFIED_HIGHRES_BOX_FILTER`) and DP alignment to clean `ZL3b-n` tokens.
    Tests whether vertically aligned adjacent-line word pairs (`horizontal overlap` or `|dx| <= 40 px`,
    plus nearest-X and `<= 4.0 mm` sensitivities) show excess `d = 0` or `d = 1` copying relative to
    `1,000` `INIT`/`FINAL`-locked `BODY`-to-`BODY` within-line horizontal shuffles (preventing margin-
    edge positional laws from manufacturing fake vertical overlap), stratified by `All`, `H1 (CurA)`,
    `H2 (Bio-B)`, and `H3 (Starred-B)`, alongside a 1D lag `1..15` decay curve (`ZL3b-n` & `v101`).
- Part B (Calibrated `S7_copy_mutate_visual` Four-Signature Gauntlet):
    Minimal, explicitly logged zero-language generator (`ground_truth_has_language = False`, zero
    Voynich word copying): initializes core + 4-section + local-folio pools strictly from Currier-B-
    fitted `TenStateSlotFSA`, and generates tokens by either drawing from the local folio pool or
    copying a recent token (last 1..2 lines) and applying a single `TenStateSlotFSA`-valid visual-
    stroke-family mutation (`EVA_STROKE_FAMILIES`). Evaluated across 5 seeds (`42..46`, `N = 23,270`
    matched to Currier B, plus `H1/CurA`-rate variant) on ALL FOUR positive Voynich signatures:
      1. Adjacent `d = 1` stutter excess (`1,000` within-line shuffles),
      2. Frequency-adjusted `PMI` Partial Mantel `S_vis | S_fsa` vs `S_naibbe | Vis+FSA`,
      3. Track 3.1 GTX 1660 Ti GPU GWOT `dGW` (`Z_GW`) vs `Z_S` dissociation (Lat / It14 / DE),
      4. Locked E1/E2 `5-gram KN 3-Way Split Persistence (MH-OR)` & `1-Edit Levenshtein GCC`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from statsmodels.stats.multitest import multipletests

from experiments.e1_calibration.control_texts import load_control_corpus, wrap_tokens_into_lines
from experiments.e1_calibration.diagnostics import diag_5g_kn_three_way, diag_one_edit_graph
from experiments.e2_5_hardening.s6_generator import (
    PREFIX_CLASSES,
    classify_eva_prefix,
    classify_eva_suffix,
    fit_s6_calibration_params,
    sample_fsa_tokens,
)
from experiments.e2_decisive_controls.common import (
    CANONICAL_V101_PATH,
    CANONICAL_ZL_PATH,
    TenStateSlotFSA,
    extract_clean_running_lines,
    load_canonical,
    tokenize_glyphs,
)
from experiments.e3_visual_iconographic.cv_extractors import (
    LineSeg,
    UNIFIED_HIGHRES_BOX_FILTER,
    extract_words_morph_cc,
    extract_words_projection_valley,
    load_rgb_array,
)
from experiments.e3_visual_iconographic.track_e3_2_full_ms_ink_cv import (
    VOYNICH_LEAF_HEIGHT_MM,
    _align_folio_lines_to_cv,
)
from experiments.e4_cryptanalysis.controls_e4 import (
    generate_s4_labeled,
    generate_s6_labeled,
    normalize_23,
)
from experiments.e4_cryptanalysis.track_e4_2_unified_cv import (
    _align_words_dp_eva,
    _folio_para_lines,
)
from experiments.hunter_sprints.sprint3_nomenclator.track_3_1_gwot_nomenclator import (
    M_DEFAULT,
    SmoothedWordBigramLM,
    _assign_pseudo_docs_for_lines,
    build_word_graph,
    evaluate_gwot_out_of_sample,
    init_cuda_and_verify_parity,
    load_target_languages,
)
from experiments.hunter_sprints.sprint3_nomenclator.track_3_2_scribal_errors import (
    EVA_CORE_17,
    EVA_STROKE_FAMILIES,
    audit_d1_stutters_on_lines,
    build_confusion_matrices,
    build_predictor_matrices,
    classify_edit1_glyphs,
    mantel_test,
    partial_mantel_test,
)
from experiments.hunter_sprints.sprint4_showdown import (
    LOGS_DIR,
    REPO_ROOT,
    SEED_PRIMARY,
    SEEDS_FOLLOWUP_5,
    append_sprint4_ledger_rows,
    load_voynich_units_sprint4,
    sanitize_json,
)
from voynich_lab.ledger import perm_p_bound

E4_2_CACHE_PATH = REPO_ROOT / "experiments" / "e4_cryptanalysis" / "e4_2_cache.json"
IIIF_VOYNICH_DIR = REPO_ROOT / "data" / "raw" / "iiif_scans" / "voynich"
N_PERMS_2D: int = 1000
N_BOOT_LEAF: int = 2000


# ===========================================================================
# PART A — 2D Physical Vertical Eye-Skip on 67 Cached Yale IIIF Scans + 1D Lag
# ===========================================================================
def _worker_extract_2d_folio(task: dict[str, Any]) -> dict[str, Any]:
    """Read-only extraction of physical word boxes aligned to ZL3b-n lines on 1 cached Yale IIIF scan."""
    folio = task["folio"]
    leaf = task["physical_leaf_id"]
    cur = task["currier"]
    hand = task["hand"]
    img_path = Path(task["img_path"])
    z_lines = task["z_lines"]
    v_map = task["v_map"]

    rgb = load_rgb_array(img_path)
    h, w, _ = rgb.shape
    mm_per_px = VOYNICH_LEAF_HEIGHT_MM / max(1.0, float(h))

    def _extract_aligned_lines(seg: dict[str, Any]) -> list[dict[str, Any]]:
        aligned = _align_folio_lines_to_cv(seg["lines"], z_lines, v_map)
        out_lines: list[dict[str, Any]] = []
        for al in aligned:
            cl: LineSeg = al["cv_line"]
            zt: list[str] = al["zl_tokens"]
            if len(zt) < 4 or abs(al["n_cv"] - al["n_zl"]) > 2:
                continue
            wpairs, r_dp = _align_words_dp_eva(cl.words, zt, alphabet="eva")
            if math.isnan(r_dp) or r_dp < 0.60 or len(wpairs) < 4:
                continue
            words_rec = []
            for ci, ti in wpairs:
                wb = cl.words[ci]
                slot = "INIT" if ti == 0 else ("FINAL" if ti == len(zt) - 1 else "BODY")
                words_rec.append({
                    "tok_idx": int(ti),
                    "slot": slot,
                    "token": str(zt[ti]),
                    "x0": int(wb.x0),
                    "x1": int(wb.x1),
                    "x_center": float(wb.x_center),
                    "y_center": float(wb.y_center),
                })
            out_lines.append({
                "folio": folio,
                "physical_leaf_id": leaf,
                "currier": cur,
                "hand": hand,
                "line_id": str(al["line_id"]),
                "cv_line_idx": int(cl.line_idx),
                "y0": int(cl.y0),
                "y1": int(cl.y1),
                "y_center": float(0.5 * (cl.y0 + cl.y1)),
                "line_pitch_px": float(seg["line_pitch_px"]),
                "mm_per_px": float(mm_per_px),
                "is_zl_v1_exact": bool(al["n_zl"] == al["n_v101"]),
                "r_dp": float(r_dp),
                "words": words_rec,
            })
        out_lines.sort(key=lambda r: r["cv_line_idx"])
        return out_lines

    seg1 = extract_words_projection_valley(rgb, gap_scale=0.24, min_box=UNIFIED_HIGHRES_BOX_FILTER)
    seg2 = extract_words_morph_cc(rgb, gap_scale=0.24, min_box=UNIFIED_HIGHRES_BOX_FILTER)
    return {
        "folio": folio,
        "physical_leaf_id": leaf,
        "currier": cur,
        "hand": hand,
        "mm_per_px": float(mm_per_px),
        "lines_e1": _extract_aligned_lines(seg1),
        "lines_e2": _extract_aligned_lines(seg2),
    }


def _build_vertical_alignment_pairs(
    folio_records: Sequence[dict[str, Any]],
    *,
    extractor_key: str = "lines_e1",
    criterion: str = "overlap_or_40px",   # "overlap_or_40px", "nearest_40px", "phys_4mm"
    slot_mode: str = "body_only",         # "body_only" (edge-locked primary!), "full_line", "edge_only"
    require_zl_v1_exact: bool = False,
) -> list[dict[str, Any]]:
    """Build physically adjacent continuous-line pairs `(prev_line, cur_line)` with exact box geometry.

    Stores per-line-pair token lists AND precomputed geometry link indices `(i_prev, j_cur)` so
    1,000 exact within-line horizontal shuffles permute token labels strictly across the exact
    physical `(x0, x1)` boxes!
    """
    adj_line_blocks: list[dict[str, Any]] = []
    for frec in folio_records:
        lines = frec[extractor_key]
        if require_zl_v1_exact:
            lines = [ln for ln in lines if ln["is_zl_v1_exact"]]
        for k in range(1, len(lines)):
            prev_ln = lines[k - 1]
            cur_ln = lines[k]
            # Must be physically consecutive CV lines without illustration/paragraph gap!
            if cur_ln["cv_line_idx"] != prev_ln["cv_line_idx"] + 1:
                continue
            dy = cur_ln["y_center"] - prev_ln["y_center"]
            pitch = max(12.0, 0.5 * (prev_ln["line_pitch_px"] + cur_ln["line_pitch_px"]))
            if dy <= 0.0 or dy > 1.80 * pitch:
                continue

            if slot_mode == "body_only":
                wp = [w for w in prev_ln["words"] if w["slot"] == "BODY"]
                wc = [w for w in cur_ln["words"] if w["slot"] == "BODY"]
            elif slot_mode == "edge_only":
                wp = [w for w in prev_ln["words"] if w["slot"] in ("INIT", "FINAL")]
                wc = [w for w in cur_ln["words"] if w["slot"] in ("INIT", "FINAL")]
            else:
                wp = list(prev_ln["words"])
                wc = list(cur_ln["words"])

            if len(wp) < 2 or len(wc) < 2:
                continue

            mm_px = cur_ln["mm_per_px"]
            links: list[tuple[int, int]] = []
            if criterion == "overlap_or_40px":
                for i_p, a in enumerate(wp):
                    for j_c, b in enumerate(wc):
                        ov = min(a["x1"], b["x1"]) > max(a["x0"], b["x0"])
                        dx = abs(a["x_center"] - b["x_center"])
                        if ov or dx <= 40.0:
                            links.append((i_p, j_c))
            elif criterion == "nearest_40px":
                for j_c, b in enumerate(wc):
                    best_i = -1
                    best_dx = 40.0001
                    for i_p, a in enumerate(wp):
                        dx = abs(a["x_center"] - b["x_center"])
                        if dx < best_dx:
                            best_dx = dx
                            best_i = i_p
                    if best_i >= 0:
                        links.append((best_i, j_c))
            elif criterion == "phys_4mm":
                for i_p, a in enumerate(wp):
                    for j_c, b in enumerate(wc):
                        ov = min(a["x1"], b["x1"]) > max(a["x0"], b["x0"])
                        dx_mm = abs(a["x_center"] - b["x_center"]) * mm_px
                        if ov or dx_mm <= 4.0:
                            links.append((i_p, j_c))
            else:
                raise ValueError(f"Unknown criterion: {criterion}")

            if not links:
                continue

            toks_p = [w["token"] for w in wp]
            toks_c = [w["token"] for w in wc]
            # Precompute exact pair relation matrices (len_p x len_c) for vectorized 1,000 shuffles!
            lp, lc = len(toks_p), len(toks_c)
            m_d0_all = np.zeros((lp, lc), dtype=np.uint8)
            m_d0_ge3 = np.zeros((lp, lc), dtype=np.uint8)
            m_d1_sub = np.zeros((lp, lc), dtype=np.uint8)
            m_d1_ind = np.zeros((lp, lc), dtype=np.uint8)
            for i_p, tp in enumerate(toks_p):
                gp = tuple(tp)
                for j_c, tc in enumerate(toks_c):
                    if tp == tc:
                        m_d0_all[i_p, j_c] = 1
                        if len(tp) >= 3:
                            m_d0_ge3[i_p, j_c] = 1
                    elif len(tp) >= 3 and len(tc) >= 3:
                        kind, _ = classify_edit1_glyphs(gp, tuple(tc))
                        if kind == "sub":
                            m_d1_sub[i_p, j_c] = 1
                        elif kind == "indel":
                            m_d1_ind[i_p, j_c] = 1

            adj_line_blocks.append({
                "folio": frec["folio"],
                "physical_leaf_id": frec["physical_leaf_id"],
                "currier": frec["currier"],
                "hand": frec["hand"],
                "lp": lp,
                "lc": lc,
                "toks_p": toks_p,
                "toks_c": toks_c,
                "links_p": np.array([x[0] for x in links], dtype=np.int32),
                "links_c": np.array([x[1] for x in links], dtype=np.int32),
                "m_d0_all": m_d0_all,
                "m_d0_ge3": m_d0_ge3,
                "m_d1_tot": (m_d1_sub + m_d1_ind).astype(np.uint8),
                "m_d1_sub": m_d1_sub,
                "m_d1_ind": m_d1_ind,
            })
    return adj_line_blocks


def _evaluate_2d_eyeskip_slice(
    blocks: Sequence[dict[str, Any]],
    *,
    n_perms: int = N_PERMS_2D,
    n_boot: int = N_BOOT_LEAF,
    seed: int = SEED_PRIMARY,
) -> dict[str, Any]:
    """Evaluate observed 2D vertical d=0 / d=1 rates vs 1,000 within-line horizontal shuffles + leaf bootstrap."""
    if not blocks:
        return {"n_line_pairs": 0, "n_vert_word_pairs": 0, "n_leaves": 0}

    n_vert = sum(len(b["links_p"]) for b in blocks)
    leaves = sorted({b["physical_leaf_id"] for b in blocks})

    obs_d0_all = obs_d0_ge3 = obs_d1_tot = obs_d1_sub = obs_d1_ind = 0
    leaf_counts: dict[str, list[int]] = {lf: [0, 0, 0, 0] for lf in leaves}  # [n_vert, d0_all, d1_tot, d0_ge3]
    examples_d0: list[tuple[str, str, str]] = []
    examples_d1: list[tuple[str, str, str]] = []

    for b in blocks:
        ip, jc = b["links_p"], b["links_c"]
        c_d0 = int(b["m_d0_all"][ip, jc].sum())
        c_d0_3 = int(b["m_d0_ge3"][ip, jc].sum())
        c_s = int(b["m_d1_sub"][ip, jc].sum())
        c_i = int(b["m_d1_ind"][ip, jc].sum())
        obs_d0_all += c_d0
        obs_d0_ge3 += c_d0_3
        obs_d1_sub += c_s
        obs_d1_ind += c_i
        obs_d1_tot += c_s + c_i

        lf = b["physical_leaf_id"]
        leaf_counts[lf][0] += len(ip)
        leaf_counts[lf][1] += c_d0
        leaf_counts[lf][2] += c_s + c_i
        leaf_counts[lf][3] += c_d0_3

        if len(examples_d0) < 10 and c_d0_3 > 0:
            for u, v in zip(ip, jc):
                if b["m_d0_ge3"][u, v] and len(examples_d0) < 10:
                    examples_d0.append((b["folio"], b["toks_p"][u], b["toks_c"][v]))
        if len(examples_d1) < 10 and (c_s + c_i) > 0:
            for u, v in zip(ip, jc):
                if b["m_d1_tot"][u, v] and len(examples_d1) < 10:
                    examples_d1.append((b["folio"], b["toks_p"][u], b["toks_c"][v]))

    # Vectorized 1,000 within-line horizontal shuffles (permuting token labels across exact physical box slots!)
    rng = np.random.default_rng(seed + 4301)
    null_d0_all = np.zeros(n_perms, dtype=np.int64)
    null_d0_ge3 = np.zeros(n_perms, dtype=np.int64)
    null_d1_tot = np.zeros(n_perms, dtype=np.int64)
    null_d1_sub = np.zeros(n_perms, dtype=np.int64)

    for b in blocks:
        lp, lc = b["lp"], b["lc"]
        ip, jc = b["links_p"], b["links_c"]
        # Permute token order independently on BOTH lines across exact box geometry
        pp = np.argsort(rng.random((n_perms, lp)), axis=1)
        pc = np.argsort(rng.random((n_perms, lc)), axis=1)
        u_idx = pp[:, ip]
        v_idx = pc[:, jc]
        if b["m_d0_all"].any():
            null_d0_all += b["m_d0_all"][u_idx, v_idx].sum(axis=1, dtype=np.int64)
        if b["m_d0_ge3"].any():
            null_d0_ge3 += b["m_d0_ge3"][u_idx, v_idx].sum(axis=1, dtype=np.int64)
        if b["m_d1_tot"].any():
            null_d1_tot += b["m_d1_tot"][u_idx, v_idx].sum(axis=1, dtype=np.int64)
        if b["m_d1_sub"].any():
            null_d1_sub += b["m_d1_sub"][u_idx, v_idx].sum(axis=1, dtype=np.int64)

    # Physical-leaf cluster bootstrap 95% CIs on observed rates
    rng_b = np.random.default_rng(seed + 4399)
    lf_arr = np.array([leaf_counts[lf] for lf in leaves], dtype=np.float64)  # (n_lf, 4)
    n_lf = len(leaves)
    picks = rng_b.integers(0, n_lf, size=(n_boot, n_lf))
    b_den = np.maximum(1.0, lf_arr[picks, 0].sum(axis=1))
    b_d0_pct = 100.0 * lf_arr[picks, 1].sum(axis=1) / b_den
    b_d1_pct = 100.0 * lf_arr[picks, 2].sum(axis=1) / b_den

    def _stat(obs_c: int, null_c: np.ndarray, boot_pct: np.ndarray | None = None) -> dict[str, Any]:
        rate = 100.0 * obs_c / max(1, n_vert)
        nr = 100.0 * null_c / max(1, n_vert)
        mu = float(np.mean(nr))
        sd = max(1e-9, float(np.std(nr, ddof=1)))
        z = float((rate - mu) / sd)
        k_ge = int(np.sum(null_c >= obs_c))
        pv, ps = perm_p_bound(k_ge, n_perms)
        d = {
            "count": int(obs_c),
            "rate_pct": rate,
            "null_mean_pct": mu,
            "null_sd_pct": sd,
            "excess_pp": rate - mu,
            "fold": float(rate / max(mu, 1e-9)),
            "z_score": z,
            "perm_p": pv,
            "perm_p_str": ps,
        }
        if boot_pct is not None:
            d["leaf_boot_ci95_pct"] = [float(np.percentile(boot_pct, 2.5)), float(np.percentile(boot_pct, 97.5))]
        return d

    return {
        "n_line_pairs": len(blocks),
        "n_vert_word_pairs": int(n_vert),
        "n_leaves": n_lf,
        "d0_all": _stat(obs_d0_all, null_d0_all, b_d0_pct),
        "d0_ge3": _stat(obs_d0_ge3, null_d0_ge3),
        "d1_tot_ge3": _stat(obs_d1_tot, null_d1_tot, b_d1_pct),
        "d1_sub_ge3": _stat(obs_d1_sub, null_d1_sub),
        "d_le1_ge3": _stat(obs_d0_ge3 + obs_d1_tot, null_d0_ge3 + null_d1_tot),
        "examples_d0_ge3": examples_d0[:8],
        "examples_d1_ge3": examples_d1[:8],
    }


def compute_1d_lag_decay(
    lines: Sequence[Sequence[str]],
    *,
    alphabet: str = "eva",
    max_lag: int = 15,
    min_len: int = 3,
    n_perms: int = 500,
    seed: int = SEED_PRIMARY,
) -> dict[str, Any]:
    """Compute 1D lag d=1 & d=0 curves across token lags 1..max_lag (both within-line & folio-stream)."""
    # 1. Stream-continuous lag curve across consecutive running tokens (captures cross-line wrap lags 7..15!)
    flat = [tokenize_glyphs(w, alphabet) for ln in lines for w in ln if w]
    N = len(flat)
    stream_d1_pct: list[float] = []
    stream_d0_pct: list[float] = []
    for k in range(1, max_lag + 1):
        n_p = max(1, N - k)
        c1 = c0 = 0
        for i in range(N - k):
            a, b = flat[i], flat[i + k]
            if len(a) >= min_len and len(b) >= min_len:
                if a == b:
                    c0 += 1
                else:
                    kd, _ = classify_edit1_glyphs(a, b)
                    if kd != "none":
                        c1 += 1
        stream_d1_pct.append(round(100.0 * c1 / n_p, 4))
        stream_d0_pct.append(round(100.0 * c0 / n_p, 4))

    # 2. Within-line shuffle Z-score for lags 1..8 (where intact lines have substantial pairs)
    gw_lines = [[tokenize_glyphs(w, alphabet) for w in ln if w] for ln in lines]
    gw_lines = [g for g in gw_lines if len(g) >= 2]
    within_lags: dict[int, dict[str, Any]] = {}
    rng = np.random.default_rng(seed + 4355)

    # Precompute per-line d=1 matrix once
    line_mats: list[np.ndarray] = []
    for gws in gw_lines:
        L = len(gws)
        mat = np.zeros((L, L), dtype=np.uint8)
        for u in range(L):
            if len(gws[u]) < min_len:
                continue
            for v in range(u + 1, L):
                if len(gws[v]) < min_len:
                    continue
                kd, _ = classify_edit1_glyphs(gws[u], gws[v])
                if kd != "none":
                    mat[u, v] = mat[v, u] = 1
        line_mats.append(mat)

    for k in range(1, 9):
        obs_c = 0
        tot_p = 0
        null_c = np.zeros(n_perms, dtype=np.int64)
        for mat in line_mats:
            L = mat.shape[0]
            if L <= k:
                continue
            tot_p += L - k
            for u in range(L - k):
                obs_c += int(mat[u, u + k])
            if mat.any():
                perms = np.argsort(rng.random((n_perms, L)), axis=1)
                null_c += mat[perms[:, :-k], perms[:, k:]].sum(axis=1, dtype=np.int64)
        rate = 100.0 * obs_c / max(1, tot_p)
        nr = 100.0 * null_c / max(1, tot_p)
        mu = float(np.mean(nr))
        sd = max(1e-9, float(np.std(nr, ddof=1)))
        within_lags[k] = {
            "n_pairs": int(tot_p),
            "obs_d1_pct": round(rate, 4),
            "null_d1_pct": round(mu, 4),
            "z_score": round(float((rate - mu) / sd), 3),
        }

    return {
        "max_lag": max_lag,
        "stream_lags": list(range(1, max_lag + 1)),
        "stream_d1_pct": stream_d1_pct,
        "stream_d0_pct": stream_d0_pct,
        "within_line_lags_1_8": within_lags,
    }


def run_part_a_2d_eyeskip(*, n_workers: int = 4) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[Track 4.3A] Extracting physical word bounding boxes from 67 cached Yale IIIF scans (0 downloads)...", flush=True)
    cache = json.loads(E4_2_CACHE_PATH.read_text(encoding="utf-8"))
    photo_list = cache["voynich_page_photometrics"]
    zl_canon = load_canonical(CANONICAL_ZL_PATH)
    v1_canon = load_canonical(CANONICAL_V101_PATH)
    zl_para = _folio_para_lines(zl_canon)
    v1_para = _folio_para_lines(v1_canon)

    tasks: list[dict[str, Any]] = []
    for rec in photo_list:
        fol = str(rec["folio"])
        img_p = IIIF_VOYNICH_DIR / f"{fol}.jpg"
        assert img_p.exists(), f"Missing cached Yale IIIF scan: {img_p}"
        v_map = {r["line_id"]: r for r in v1_para.get(fol, [])}
        tasks.append({
            "folio": fol,
            "physical_leaf_id": str(rec["physical_leaf_id"]),
            "currier": str(rec["currier"]),
            "hand": str(rec["hand"]),
            "img_path": str(img_p),
            "z_lines": zl_para.get(fol, []),
            "v_map": v_map,
        })

    folio_recs: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for fr in ex.map(_worker_extract_2d_folio, tasks):
            folio_recs.append(fr)

    n_e1_lines = sum(len(f["lines_e1"]) for f in folio_recs)
    n_e2_lines = sum(len(f["lines_e2"]) for f in folio_recs)
    print(f"  Aligned {len(folio_recs)} scans (44 leaves): E1={n_e1_lines:,d} lines, E2={n_e2_lines:,d} lines in {time.perf_counter()-t0:.1f}s", flush=True)

    # Cohort slices
    slices_def = {
        "All_67_Scans": folio_recs,
        "H1_CurA": [f for f in folio_recs if f["hand"] == "H1" and f["currier"] == "A"],
        "H2_BioB": [f for f in folio_recs if f["hand"] == "H2" and f["currier"] == "B"],
        "H3_StarredB": [f for f in folio_recs if f["hand"] == "H3" and f["currier"] == "B"],
    }

    # Primary (Edge-Locked BODY-to-BODY, overlap_or_40px, E1) + Diagnostic Full-Line + Edge-Only + Sensitivities
    primary_body: dict[str, Any] = {}
    diag_full: dict[str, Any] = {}
    diag_edge: dict[str, Any] = {}
    sensitivities: dict[str, Any] = {}

    p_fam_keys: list[tuple[str, str]] = []
    p_fam_vals: list[float] = []

    for sname, frecs in slices_def.items():
        b_body = _build_vertical_alignment_pairs(frecs, extractor_key="lines_e1", criterion="overlap_or_40px", slot_mode="body_only")
        r_body = _evaluate_2d_eyeskip_slice(b_body, n_perms=N_PERMS_2D, seed=SEED_PRIMARY + len(primary_body) * 13)
        primary_body[sname] = r_body
        p_fam_keys.append((sname, "d0_all")); p_fam_vals.append(r_body["d0_all"]["perm_p"])
        p_fam_keys.append((sname, "d1_tot_ge3")); p_fam_vals.append(r_body["d1_tot_ge3"]["perm_p"])

        b_full = _build_vertical_alignment_pairs(frecs, extractor_key="lines_e1", criterion="overlap_or_40px", slot_mode="full_line")
        diag_full[sname] = _evaluate_2d_eyeskip_slice(b_full, n_perms=N_PERMS_2D, seed=SEED_PRIMARY + 100 + len(diag_full) * 13)

        b_edge = _build_vertical_alignment_pairs(frecs, extractor_key="lines_e1", criterion="overlap_or_40px", slot_mode="edge_only")
        diag_edge[sname] = _evaluate_2d_eyeskip_slice(b_edge, n_perms=N_PERMS_2D, seed=SEED_PRIMARY + 200 + len(diag_edge) * 13)

        print(
            f"  [2D BODY-LOCKED {sname:<13s}] pairs={r_body['n_vert_word_pairs']:5d} ({r_body['n_leaves']:2d} lf) | "
            f"d0={r_body['d0_all']['rate_pct']:.2f}% (null {r_body['d0_all']['null_mean_pct']:.2f}%, Z={r_body['d0_all']['z_score']:+.2f}, {r_body['d0_all']['perm_p_str']}) | "
            f"d1={r_body['d1_tot_ge3']['rate_pct']:.2f}% (null {r_body['d1_tot_ge3']['null_mean_pct']:.2f}%, Z={r_body['d1_tot_ge3']['z_score']:+.2f}, {r_body['d1_tot_ge3']['perm_p_str']})",
            flush=True,
        )

    # BH-FDR across the 8 primary BODY-locked vertical proximity tests
    if p_fam_vals:
        _, q_vals, _, _ = multipletests(p_fam_vals, alpha=0.05, method="fdr_bh")
        for (sname, mkey), qv in zip(p_fam_keys, q_vals):
            primary_body[sname][mkey]["q_bh_fdr"] = float(qv)

    # Sensitivities on All_67_Scans (BODY-locked): nearest_40px, phys_4mm, E2 morph_cc, is_zl_v1_exact
    for tag, ek, crit, ex_req in [
        ("nearest_40px_E1", "lines_e1", "nearest_40px", False),
        ("phys_4mm_E1", "lines_e1", "phys_4mm", False),
        ("overlap_or_40px_E2", "lines_e2", "overlap_or_40px", False),
        ("zl_v1_exact_only_E1", "lines_e1", "overlap_or_40px", True),
    ]:
        blks = _build_vertical_alignment_pairs(folio_recs, extractor_key=ek, criterion=crit, slot_mode="body_only", require_zl_v1_exact=ex_req)
        sensitivities[tag] = _evaluate_2d_eyeskip_slice(blks, n_perms=N_PERMS_2D, seed=SEED_PRIMARY + 500 + len(sensitivities) * 19)
        sr = sensitivities[tag]
        print(
            f"  [2D SENS {tag:<20s}] pairs={sr['n_vert_word_pairs']:5d} | "
            f"d0 Z={sr['d0_all']['z_score']:+.2f} ({sr['d0_all']['rate_pct']:.2f}% vs {sr['d0_all']['null_mean_pct']:.2f}%) | "
            f"d1 Z={sr['d1_tot_ge3']['z_score']:+.2f} ({sr['d1_tot_ge3']['rate_pct']:.2f}% vs {sr['d1_tot_ge3']['null_mean_pct']:.2f}%)",
            flush=True,
        )

    # 1D Lag 1..15 Decay Curve across ZL3b-n, v101, and Celsus V Latin control
    print("[Track 4.3A] Computing 1D lag 1..15 d=1 decay curves (ZL3b-n, v101, Celsus V)...", flush=True)
    def _lns(can, cur=None, hand=None):
        return [r["tokens"] for r in extract_clean_running_lines(can, currier=cur, hand=hand, min_line_len=2)]

    celsus_toks = [w for r in load_control_corpus("latin_pharma_celsus_v").tokens if (w := normalize_23(r))]
    celsus_lines = wrap_tokens_into_lines(celsus_toks, seed=42)

    lag_curves: dict[str, Any] = {}
    for cname, alpha, lns in [
        ("Voy_ZL3b_All", "eva", _lns(zl_canon)),
        ("Voy_ZL3b_CurA_H1", "eva", _lns(zl_canon, cur="A", hand="H1")),
        ("Voy_ZL3b_CurB", "eva", _lns(zl_canon, cur="B")),
        ("Voy_ZL3b_H2", "eva", _lns(zl_canon, hand="H2")),
        ("Voy_ZL3b_H3", "eva", _lns(zl_canon, hand="H3")),
        ("Voy_v101_All", "v101", _lns(v1_canon)),
        ("Voy_v101_CurA", "v101", _lns(v1_canon, cur="A")),
        ("Voy_v101_CurB", "v101", _lns(v1_canon, cur="B")),
        ("Ctrl_Celsus_V_Latin", "latin", celsus_lines),
    ]:
        lag_curves[cname] = compute_1d_lag_decay(lns, alphabet=alpha, max_lag=15, n_perms=500, seed=SEED_PRIMARY)
        lc = lag_curves[cname]
        print(
            f"  [1D LAG {cname:<20s}] lag1={lc['stream_d1_pct'][0]:.2f}% lag2={lc['stream_d1_pct'][1]:.2f}% "
            f"lag5={lc['stream_d1_pct'][4]:.2f}% lag9={lc['stream_d1_pct'][8]:.2f}% lag15={lc['stream_d1_pct'][14]:.2f}% | "
            f"within-line Z[1..3]=({lc['within_line_lags_1_8'][1]['z_score']:+.1f}, "
            f"{lc['within_line_lags_1_8'][2]['z_score']:+.1f}, {lc['within_line_lags_1_8'][3]['z_score']:+.1f})",
            flush=True,
        )

    return {
        "n_scans": len(folio_recs),
        "n_leaves": len({f["physical_leaf_id"] for f in folio_recs}),
        "n_aligned_lines_e1": n_e1_lines,
        "n_aligned_lines_e2": n_e2_lines,
        "primary_body_locked": primary_body,
        "diagnostic_full_line": diag_full,
        "diagnostic_edge_only": diag_edge,
        "sensitivities_body_locked": sensitivities,
        "lag_1d_curves": lag_curves,
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }


# ===========================================================================
# PART B — Calibrated `S7_copy_mutate_visual` Four-Signature Gauntlet
# ===========================================================================
# Explicit minimal hyperparameter specification (logged transparently, zero cherry-tuning!)
S7_DEFAULT_SPEC: dict[str, Any] = {
    "ground_truth_has_language": False,
    "n_sections": 4,
    "tokens_per_folio": 165,
    "core_vocab_size": 55,
    "section_vocab_size": 180,
    "folio_vocab_size": 95,
    "folio_ar_keep": 0.35,
    "mix_weights_core_sec_fol": (0.52, 0.28, 0.20),
    "mem_window": 12,
    "mem_decay_tau": 3.5,
    "p_copy_mut_curB": 0.040,
    "p_copy_mut_H1": 0.068,
    "p_sub_vs_indel": 0.70,
    "avoid_exact_d0_repeat": True,
}

_G2FAM = {g: fname for fname, gs in EVA_STROKE_FAMILIES.items() for g in gs}
_FAM_PEERS = {
    g: tuple(p for p in EVA_STROKE_FAMILIES[_G2FAM[g]] if p != g)
    for g in _G2FAM
}


def _mutate_visual_fsa_valid(
    w: str,
    fsa: TenStateSlotFSA,
    rng: np.random.Generator,
    *,
    p_sub: float = 0.70,
    valid_cache: dict[str, bool],
) -> str | None:
    """Apply a single visual-stroke-family substitution (or single-char indel) constrained to valid TenStateSlotFSA."""
    L = len(w)
    if L < 3:
        return None
    do_sub = float(rng.random()) < p_sub
    cands: list[str] = []
    if do_sub:
        for i, ch in enumerate(w):
            peers = _FAM_PEERS.get(ch)
            if not peers:
                continue
            for p in peers:
                cw = w[:i] + p + w[i + 1 :]
                if cw != w:
                    cands.append(cw)
    else:
        # Single-glyph deletion or insertion of a core EVA glyph
        if L >= 4:
            for i in range(L):
                cw = w[:i] + w[i + 1 :]
                if len(cw) >= 3:
                    cands.append(cw)
        if L <= 9:
            # Sample candidate insertions from common EVA glyphs
            ins_glyphs = ("o", "e", "a", "y", "d", "k", "t", "l", "r", "i")
            for pos in range(L + 1):
                g = ins_glyphs[int(rng.integers(0, len(ins_glyphs)))]
                cands.append(w[:pos] + g + w[pos:])

    if not cands:
        return None
    # Filter strictly to TenStateSlotFSA-legal words (prob_fsa_only > 0)
    valid: list[str] = []
    for cw in cands:
        ok = valid_cache.get(cw)
        if ok is None:
            ok = bool(fsa.prob_fsa_only(cw) > 0.0)
            valid_cache[cw] = ok
        if ok:
            valid.append(cw)
    if not valid:
        return None
    return valid[int(rng.integers(0, len(valid)))]


def generate_s7_copy_mutate_visual(
    *,
    n_match: int = 23270,
    seed: int = SEED_PRIMARY,
    p_copy_mut: float = 0.040,
    spec: dict[str, Any] = S7_DEFAULT_SPEC,
) -> dict[str, Any]:
    """Generate zero-language S7_copy_mutate_visual strictly from TenStateSlotFSA + visual local memory."""
    params = fit_s6_calibration_params(CANONICAL_ZL_PATH)
    fsa = params.fsa
    rng = np.random.default_rng(seed + 7070)

    # 1. Sample pure synthetic FSA pool (zero Voynich word copying!)
    raw_pool = sample_fsa_tokens(fsa, n_draws=60000, rng=rng)
    pool_cnt = Counter(raw_pool)
    ordered_types = [w for w, _ in pool_cnt.most_common()]
    ordered_wts = np.array([pool_cnt[w] for w in ordered_types], dtype=np.float64)

    core_n = int(spec["core_vocab_size"])
    sec_n = int(spec["section_vocab_size"])
    fol_n = int(spec["folio_vocab_size"])
    n_sec = int(spec["n_sections"])
    toks_per_fol = int(spec["tokens_per_folio"])
    w_core, w_sec, w_fol = spec["mix_weights_core_sec_fol"]
    mem_win = int(spec["mem_window"])
    mem_tau = float(spec["mem_decay_tau"])
    p_sub = float(spec["p_sub_vs_indel"])
    ar_keep = float(spec["folio_ar_keep"])

    # Partition synthetic FSA types into Core + 4 Section topic pools + Folio background pool
    core_words = ordered_types[:core_n]
    core_p = ordered_wts[:core_n] / ordered_wts[:core_n].sum()

    rem_words = ordered_types[core_n:]
    rem_wts = ordered_wts[core_n:]
    rem_p = rem_wts / rem_wts.sum()

    # Assign disjoint section-topic vocabularies (creating macro-topical community modularity)
    perm_idx = rng.permutation(len(rem_words))
    sec_pools: list[tuple[list[str], np.ndarray]] = []
    cursor = 0
    for si in range(n_sec):
        take = perm_idx[cursor : cursor + sec_n]
        cursor += sec_n
        ws = [rem_words[i] for i in take]
        ps = rem_wts[take]
        ps = ps / ps.sum()
        sec_pools.append((ws, ps))

    bg_idx = perm_idx[cursor:]
    bg_words = [rem_words[i] for i in bg_idx]
    bg_wts = rem_wts[bg_idx]
    bg_p = bg_wts / bg_wts.sum()

    n_folios = max(4, int(math.ceil(n_match / float(toks_per_fol))))
    valid_lens, len_probs = params.line_len_probs
    valid_cache: dict[str, bool] = {w: True for w in ordered_types}

    # Precompute recency weights for memory buffer
    lag_wts = np.exp(-np.arange(1, mem_win + 1, dtype=np.float64) / mem_tau)

    lines: list[list[str]] = []
    line_docs: list[str] = []
    all_toks: list[str] = []
    mem_buf: list[str] = []
    prev_fol_words: list[str] = []
    n_mut_applied = 0

    for fi in range(n_folios):
        if len(all_toks) >= n_match:
            break
        sec_i = min(n_sec - 1, int((fi * n_sec) // n_folios))
        sec_ws, sec_ps = sec_pools[sec_i]
        # Smooth AR(1)-like folio vocabulary overlap within section
        n_keep = int(round(fol_n * ar_keep)) if (prev_fol_words and (fi % max(1, n_folios // n_sec) != 0)) else 0
        kept = list(rng.choice(prev_fol_words, size=min(n_keep, len(prev_fol_words)), replace=False)) if n_keep > 0 else []
        n_new = max(10, fol_n - len(kept))
        drawn_new = list(rng.choice(bg_words, size=min(n_new, len(bg_words)), replace=False, p=bg_p))
        fol_ws = kept + drawn_new
        prev_fol_words = fol_ws
        # Zipfian weights inside local folio pool
        rk = np.arange(1, len(fol_ws) + 1, dtype=np.float64)
        fol_ps = np.power(rk, -0.85)
        fol_ps /= fol_ps.sum()

        fol_target = min(toks_per_fol, n_match - len(all_toks))
        fol_toks: list[str] = []
        while len(fol_toks) < fol_target:
            chosen: str | None = None
            if mem_buf and float(rng.random()) < p_copy_mut:
                k_avail = min(len(mem_buf), mem_win)
                lw = lag_wts[:k_avail]
                lw = lw / lw.sum()
                lag = int(rng.choice(np.arange(1, k_avail + 1), p=lw))
                src_w = mem_buf[-lag]
                mut_w = _mutate_visual_fsa_valid(src_w, fsa, rng, p_sub=p_sub, valid_cache=valid_cache)
                if mut_w is not None and (not all_toks or mut_w != all_toks[-1]):
                    chosen = mut_w
                    n_mut_applied += 1
            if chosen is None:
                u_mix = float(rng.random())
                if u_mix < w_core:
                    chosen = str(core_words[int(rng.choice(len(core_words), p=core_p))])
                elif u_mix < w_core + w_sec:
                    chosen = str(sec_ws[int(rng.choice(len(sec_ws), p=sec_ps))])
                else:
                    chosen = str(fol_ws[int(rng.choice(len(fol_ws), p=fol_ps))])
                # Mild d=0 immediate-repeat suppression matching Voynich's ~0.3% exact repeat rate
                if spec["avoid_exact_d0_repeat"] and all_toks and chosen == all_toks[-1] and float(rng.random()) < 0.90:
                    chosen = str(core_words[int(rng.choice(len(core_words), p=core_p))])

            fol_toks.append(chosen)
            all_toks.append(chosen)
            mem_buf.append(chosen)
            if len(mem_buf) > mem_win * 2:
                mem_buf = mem_buf[-mem_win:]

        # Wrap folio tokens into realistic Voynich line lengths
        pos = 0
        while pos < len(fol_toks):
            ll = int(rng.choice(valid_lens, p=len_probs))
            if len(fol_toks) - pos <= ll + 3:
                ll = len(fol_toks) - pos
            lines.append(fol_toks[pos : pos + ll])
            line_docs.append(f"s7_sec{sec_i}_f{fi:03d}")
            pos += ll

    return {
        "corpus_id": f"S7_copy_mutate_visual_p{int(round(p_copy_mut*1000)):03d}",
        "ground_truth_has_language": False,
        "seed": int(seed),
        "n_tokens": len(all_toks),
        "n_folios": n_folios,
        "n_visual_mutations_applied": n_mut_applied,
        "p_copy_mut": float(p_copy_mut),
        "lines": lines,
        "line_docs": line_docs,
    }


def _eval_four_signatures(
    name: str,
    lines: Sequence[Sequence[str]],
    line_docs: Sequence[str],
    *,
    preds_17: dict[str, np.ndarray],
    tgt_graphs: dict[str, dict[str, Any]],
    tgt_lms: dict[str, SmoothedWordBigramLM],
    seed: int,
    run_gwot: bool = True,
) -> dict[str, Any]:
    """Run ALL FOUR positive Voynich signatures identically on any corpus."""
    flat_words = [w for ln in lines for w in ln if w]
    n_tok = len(flat_words)

    # Signature 1: Adjacent d=1 stutter excess (1,000 within-line shuffles)
    s1 = audit_d1_stutters_on_lines(lines, alphabet="eva", min_len=3, n_perms=1000, seed=seed + 10)

    # Signature 2: Frequency-adjusted PMI Partial Mantel S_vis | S_fsa vs S_naibbe | Vis+FSA
    g_cnt = Counter(ch for w in flat_words for ch in w)
    cm = build_confusion_matrices(s1["sub_pairs"], EVA_CORE_17, g_cnt)
    M_pmi = cm["M_pmi_err"]
    pm_vis = partial_mantel_test(M_pmi, preds_17["S_vis"], [preds_17["S_fsa_fitted"]], n_perms=1000, seed=seed + 21)
    pm_fsa = partial_mantel_test(M_pmi, preds_17["S_fsa_fitted"], [preds_17["S_vis"]], n_perms=1000, seed=seed + 22)
    pm_nai = partial_mantel_test(M_pmi, preds_17["S_naibbe_hom_sub"], [preds_17["S_vis"], preds_17["S_fsa_fitted"]], n_perms=1000, seed=seed + 23)
    _, q_pm, _, _ = multipletests([pm_vis["p_partial"], pm_fsa["p_partial"], pm_nai["p_partial"]], alpha=0.05, method="fdr_bh")
    sig2 = {
        "n_sub_pairs": int(cm["n_pairs_in_alphabet"]),
        "r_vis_given_fsa": float(pm_vis["r_partial"]),
        "p_vis_given_fsa": float(pm_vis["p_partial"]),
        "q_vis_given_fsa": float(q_pm[0]),
        "r_fsa_given_vis": float(pm_fsa["r_partial"]),
        "q_fsa_given_vis": float(q_pm[1]),
        "r_naibbe_given_both": float(pm_nai["r_partial"]),
        "p_naibbe_given_both": float(pm_nai["p_partial"]),
        "q_naibbe_given_both": float(q_pm[2]),
    }

    # Signature 3: Track 3.1 GPU GWOT dGW (Z_GW) vs Z_S dissociation across Latin, It14, German
    sig3: dict[str, Any] = {}
    if run_gwot:
        n_l = len(lines)
        cut = max(5, min(n_l - 5, int(round(n_l * 0.80))))
        tr_l, te_l = [list(x) for x in lines[:cut]], [list(x) for x in lines[cut:]]
        tr_d, te_d = list(line_docs[:cut]), list(line_docs[cut:])
        for lname in ("latin_celsus_v", "it14_tail", "de_enhg_1490"):
            rg = evaluate_gwot_out_of_sample(
                tr_l, tr_d, te_l, te_d, tgt_graphs[lname], tgt_lms[lname],
                M=M_DEFAULT, alpha_freq=0.02, seed=seed,
            )
            sig3[lname] = {
                "d_gw_dist": float(rg["d_gw_dist"]),
                "z_gw_dist": float(rg["z_gw_dist"]),
                "d_word_bpt_shuf": float(rg["d_word_bpt_shuf"]),
                "z_word_shuf": float(rg["z_word_shuf"]),
                "d_word_bpt_perm": float(rg["d_word_bpt_perm"]),
                "z_word_perm": float(rg["z_word_perm"]),
            }

    # Signature 4: Locked E1/E2 5-gram KN 3-Way Split Persistence (MH-OR) & 1-Edit Levenshtein GCC
    kn_full = diag_5g_kn_three_way([list(ln) for ln in lines], seed=seed)
    gcc_full = diag_one_edit_graph(flat_words, top_k=500)
    # Also compute exact E1 parity N=6,000 slice for direct apples-to-apples E1 comparison
    sub_lns: list[list[str]] = []
    acc = 0
    for ln in lines:
        sub_lns.append(list(ln))
        acc += len(ln)
        if acc >= 6000:
            break
    kn_6k = diag_5g_kn_three_way(sub_lns, seed=seed)
    gcc_6k = diag_one_edit_graph([w for ln in sub_lns for w in ln], top_k=500)

    return {
        "name": name,
        "seed": int(seed),
        "n_tokens": n_tok,
        "n_types": len(set(flat_words)),
        "sig1_d1_stutter": {
            "rate_pct": float(s1["total_d1"]["rate_pct"]),
            "null_mean_pct": float(s1["total_d1"]["null_mean_pct"]),
            "fold": float(s1["total_d1"]["fold_enrichment"]),
            "z_score": float(s1["total_d1"]["z_score"]),
            "perm_p": float(s1["total_d1"]["perm_p"]),
            "perm_p_str": str(s1["total_d1"]["perm_p_str"]),
        },
        "sig2_pmi_partial_mantel": sig2,
        "sig3_gwot_dissociation": sig3,
        "sig4_kn5_and_gcc": {
            "full_mh_or": float(kn_full["mh_or"]),
            "full_cmh_z": float(kn_full["cmh_z"]),
            "full_att_pct": float(kn_full["att_rate_pct"]),
            "full_twin_pct": float(kn_full["twin_rate_pct"]),
            "full_gcc_frac": float(gcc_full["giant_cc_frac"]),
            "full_mean_deg": float(gcc_full["mean_degree"]),
            "n6k_mh_or": float(kn_6k["mh_or"]),
            "n6k_cmh_z": float(kn_6k["cmh_z"]),
            "n6k_gcc_frac": float(gcc_6k["giant_cc_frac"]),
            "n6k_mean_deg": float(gcc_6k["mean_degree"]),
        },
    }


def run_part_b_s7_gauntlet() -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[Track 4.3B] Running S7_copy_mutate_visual Four-Signature Gauntlet (5 seeds, N=23,270)...", flush=True)
    gpu_info = init_cuda_and_verify_parity()

    # Load target European graphs/LMs for Signature 3 (GPU GWOT)
    tgt_langs = load_target_languages()
    tgt_graphs = {k: build_word_graph(v["lines"], v["line_docs"], M=M_DEFAULT) for k, v in tgt_langs.items()}
    tgt_lms = {k: SmoothedWordBigramLM(tgt_langs[k]["lines"], tgt_graphs[k]["vocab"]) for k in tgt_langs}

    # Build locked EVA predictor matrices (S_vis, S_fsa_fitted, S_naibbe_hom_sub)
    zl_canon = load_canonical(CANONICAL_ZL_PATH)
    zl_all_words = [w for r in extract_clean_running_lines(zl_canon, min_line_len=2) for w in r["tokens"]]
    preds_17 = build_predictor_matrices(EVA_CORE_17, zl_all_words, include_g_in_minim=False)

    # 1. Evaluate REAL Voynich Currier B (N=23,270) & Currier A (N=11,294) on exact same 4-sig code
    voy_zl = load_voynich_units_sprint4("ZL3b")
    voy_b = voy_zl["Voy_ZL3b_CurrierB_full"]
    voy_a = voy_zl["Voy_ZL3b_CurrierA_full"]

    ref_results: dict[str, Any] = {}
    for nm, corp in [("Voy_ZL3b_CurrierB", voy_b), ("Voy_ZL3b_CurrierA", voy_a)]:
        ev = _eval_four_signatures(
            nm, corp.lines, corp.metadata["line_folios"],
            preds_17=preds_17, tgt_graphs=tgt_graphs, tgt_lms=tgt_lms, seed=SEED_PRIMARY,
        )
        ref_results[nm] = ev
        _print_gauntlet_line(ev)

    # 2. Evaluate Baseline Synthetic Negatives S4_cardan & S6_markov (matched N=23,270, seed=42)
    for nm, gen_fn in [
        ("Ctrl_S4_cardan_23k", lambda: generate_s4_labeled(n_match=23270, seed=SEED_PRIMARY)),
        ("Ctrl_S6_markov_23k", lambda: generate_s6_labeled(n_match=23270, seed=SEED_PRIMARY)),
    ]:
        c = gen_fn()
        docs = _assign_pseudo_docs_for_lines(c.lines, tokens_per_doc=165)
        ev = _eval_four_signatures(
            nm, c.lines, docs,
            preds_17=preds_17, tgt_graphs=tgt_graphs, tgt_lms=tgt_lms, seed=SEED_PRIMARY,
        )
        ref_results[nm] = ev
        _print_gauntlet_line(ev)

    # 3. Evaluate S7_copy_mutate_visual (CurB-matched N=23,270 across 5 seeds 42..46)
    s7_curb_runs: list[dict[str, Any]] = []
    for sd in SEEDS_FOLLOWUP_5:
        s7 = generate_s7_copy_mutate_visual(n_match=23270, seed=sd, p_copy_mut=S7_DEFAULT_SPEC["p_copy_mut_curB"])
        ev = _eval_four_signatures(
            f"S7_CurB_s{sd}", s7["lines"], s7["line_docs"],
            preds_17=preds_17, tgt_graphs=tgt_graphs, tgt_lms=tgt_lms, seed=sd,
        )
        ev["n_visual_mutations_applied"] = s7["n_visual_mutations_applied"]
        s7_curb_runs.append(ev)
        _print_gauntlet_line(ev)

    # 4. Also evaluate S7_H1_rate variant (N=11,294 matched to Currier A / H1 across 5 seeds)
    s7_h1_runs: list[dict[str, Any]] = []
    for sd in SEEDS_FOLLOWUP_5:
        s7h = generate_s7_copy_mutate_visual(n_match=11294, seed=sd + 100, p_copy_mut=S7_DEFAULT_SPEC["p_copy_mut_H1"])
        ev = _eval_four_signatures(
            f"S7_H1rate_s{sd}", s7h["lines"], s7h["line_docs"],
            preds_17=preds_17, tgt_graphs=tgt_graphs, tgt_lms=tgt_lms, seed=sd,
        )
        ev["n_visual_mutations_applied"] = s7h["n_visual_mutations_applied"]
        s7_h1_runs.append(ev)
        if sd == SEED_PRIMARY:
            _print_gauntlet_line(ev)

    # Aggregate 5-seed summary & explicit 4/4 Gauntlet Scorecard
    def _agg(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
        d1_z = [r["sig1_d1_stutter"]["z_score"] for r in runs]
        d1_r = [r["sig1_d1_stutter"]["rate_pct"] for r in runs]
        vis_r = [r["sig2_pmi_partial_mantel"]["r_vis_given_fsa"] for r in runs]
        vis_q = [r["sig2_pmi_partial_mantel"]["q_vis_given_fsa"] for r in runs]
        nai_q = [r["sig2_pmi_partial_mantel"]["q_naibbe_given_both"] for r in runs]
        zgw_lat = [r["sig3_gwot_dissociation"]["latin_celsus_v"]["z_gw_dist"] for r in runs]
        zgw_it = [r["sig3_gwot_dissociation"]["it14_tail"]["z_gw_dist"] for r in runs]
        zgw_de = [r["sig3_gwot_dissociation"]["de_enhg_1490"]["z_gw_dist"] for r in runs]
        zs_all = [r["sig3_gwot_dissociation"][lm]["z_word_shuf"] for r in runs for lm in ("latin_celsus_v", "it14_tail", "de_enhg_1490")]
        mh_full = [r["sig4_kn5_and_gcc"]["full_mh_or"] for r in runs]
        mh_6k = [r["sig4_kn5_and_gcc"]["n6k_mh_or"] for r in runs]
        gcc_full = [r["sig4_kn5_and_gcc"]["full_gcc_frac"] for r in runs]
        deg_full = [r["sig4_kn5_and_gcc"]["full_mean_deg"] for r in runs]
        return {
            "n_seeds": len(runs),
            "sig1_d1_rate_mean": float(np.mean(d1_r)), "sig1_d1_rate_sd": float(np.std(d1_r, ddof=1)),
            "sig1_d1_z_mean": float(np.mean(d1_z)), "sig1_d1_z_sd": float(np.std(d1_z, ddof=1)),
            "sig2_vis_r_mean": float(np.mean(vis_r)), "sig2_vis_r_sd": float(np.std(vis_r, ddof=1)),
            "sig2_vis_q_pass_frac": float(np.mean([q < 0.05 for q in vis_q])),
            "sig2_naibbe_q_collapse_frac": float(np.mean([q > 0.10 for q in nai_q])),
            "sig3_zgw_lat_mean": float(np.mean(zgw_lat)), "sig3_zgw_it_mean": float(np.mean(zgw_it)),
            "sig3_zgw_de_mean": float(np.mean(zgw_de)),
            "sig3_zs_mean": float(np.mean(zs_all)), "sig3_zs_max": float(np.max(zs_all)),
            "sig4_mh_or_full_mean": float(np.mean(mh_full)), "sig4_mh_or_full_sd": float(np.std(mh_full, ddof=1)),
            "sig4_mh_or_6k_mean": float(np.mean(mh_6k)), "sig4_mh_or_6k_sd": float(np.std(mh_6k, ddof=1)),
            "sig4_gcc_full_mean": float(np.mean(gcc_full)), "sig4_gcc_full_sd": float(np.std(gcc_full, ddof=1)),
            "sig4_mean_deg_full_mean": float(np.mean(deg_full)),
        }

    s7_b_agg = _agg(s7_curb_runs)
    s7_h1_agg = _agg(s7_h1_runs)
    vb = ref_results["Voy_ZL3b_CurrierB"]

    # Honest 4-Signature Pass/Fail Check against Voynich Targets
    sig1_hit = (s7_b_agg["sig1_d1_z_mean"] >= 2.5) and (s7_h1_agg["sig1_d1_z_mean"] >= 3.5)
    sig2_hit = (s7_b_agg["sig2_vis_r_mean"] >= 0.15) and (s7_b_agg["sig2_vis_q_pass_frac"] >= 0.80) and (s7_b_agg["sig2_naibbe_q_collapse_frac"] >= 0.80)
    sig3_hit = (
        min(s7_b_agg["sig3_zgw_lat_mean"], s7_b_agg["sig3_zgw_it_mean"], s7_b_agg["sig3_zgw_de_mean"]) >= 4.0
        and abs(s7_b_agg["sig3_zs_mean"]) <= 2.5
    )
    # Signature 4: Compare S7's 5g KN MH-OR and 1-Edit GCC directly against Voynich Currier B
    vb_mhor = vb["sig4_kn5_and_gcc"]["full_mh_or"]
    vb_gcc = vb["sig4_kn5_and_gcc"]["full_gcc_frac"]
    sig4_mhor_match = (0.5 * vb_mhor <= s7_b_agg["sig4_mh_or_full_mean"] <= 2.0 * vb_mhor)
    sig4_gcc_match = (abs(s7_b_agg["sig4_gcc_full_mean"] - vb_gcc) <= 0.15)
    sig4_hit = bool(sig4_mhor_match and sig4_gcc_match)

    scoreboard = {
        "sig1_d1_stutter_excess": {"hit": bool(sig1_hit), "s7_curB_Z": s7_b_agg["sig1_d1_z_mean"], "s7_H1_Z": s7_h1_agg["sig1_d1_z_mean"], "voy_CurA_Z": ref_results["Voy_ZL3b_CurrierA"]["sig1_d1_stutter"]["z_score"]},
        "sig2_pmi_vis_vs_naibbe": {"hit": bool(sig2_hit), "s7_r_vis": s7_b_agg["sig2_vis_r_mean"], "s7_vis_pass_frac": s7_b_agg["sig2_vis_q_pass_frac"], "voy_CurB_r_vis": vb["sig2_pmi_partial_mantel"]["r_vis_given_fsa"]},
        "sig3_gwot_dgw_vs_zs": {"hit": bool(sig3_hit), "s7_zgw_min": min(s7_b_agg["sig3_zgw_lat_mean"], s7_b_agg["sig3_zgw_it_mean"], s7_b_agg["sig3_zgw_de_mean"]), "s7_zs_mean": s7_b_agg["sig3_zs_mean"], "voy_CurB_zgw": [vb["sig3_gwot_dissociation"][k]["z_gw_dist"] for k in ("latin_celsus_v", "it14_tail", "de_enhg_1490")]},
        "sig4_kn5_mhor_and_gcc": {"hit": bool(sig4_hit), "mhor_match": bool(sig4_mhor_match), "gcc_match": bool(sig4_gcc_match), "s7_mhor": s7_b_agg["sig4_mh_or_full_mean"], "voy_CurB_mhor": vb_mhor, "s7_gcc": s7_b_agg["sig4_gcc_full_mean"], "voy_CurB_gcc": vb_gcc},
        "n_signatures_hit": int(sig1_hit) + int(sig2_hit) + int(sig3_hit) + int(sig4_hit),
    }
    print(f"  [S7 GAUNTLET SCOREBOARD] Hits = {scoreboard['n_signatures_hit']}/4 -> {scoreboard}", flush=True)

    torch.cuda.empty_cache()
    return {
        "s7_spec": S7_DEFAULT_SPEC,
        "gpu_info": gpu_info,
        "references": ref_results,
        "s7_curB_runs": s7_curb_runs,
        "s7_h1_runs": s7_h1_runs,
        "s7_curB_agg": s7_b_agg,
        "s7_h1_agg": s7_h1_agg,
        "scoreboard": scoreboard,
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }


def _print_gauntlet_line(ev: dict[str, Any]) -> None:
    s1 = ev["sig1_d1_stutter"]
    s2 = ev["sig2_pmi_partial_mantel"]
    s3 = ev["sig3_gwot_dissociation"]
    s4 = ev["sig4_kn5_and_gcc"]
    zgw = "/".join(f"{s3[k]['z_gw_dist']:+.1f}" for k in ("latin_celsus_v", "it14_tail", "de_enhg_1490")) if s3 else "NA"
    zs = "/".join(f"{s3[k]['z_word_shuf']:+.1f}" for k in ("latin_celsus_v", "it14_tail", "de_enhg_1490")) if s3 else "NA"
    print(
        f"  [GAUNTLET {ev['name']:<18s}] N={ev['n_tokens']:5d} V={ev['n_types']:4d} | "
        f"S1 d1={s1['rate_pct']:.2f}%(Z={s1['z_score']:+.1f}) | "
        f"S2 Vis={s2['r_vis_given_fsa']:+.3f}(q={s2['q_vis_given_fsa']:.3f}) Nai={s2['r_naibbe_given_both']:+.3f}(q={s2['q_naibbe_given_both']:.3f}) | "
        f"S3 Z_GW=({zgw}) Z_S=({zs}) | "
        f"S4 MH-OR={s4['full_mh_or']:.2f}(6k:{s4['n6k_mh_or']:.2f}) GCC={s4['full_gcc_frac']:.3f}(deg={s4['full_mean_deg']:.1f})",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Hunter Sprint 4 Track 4.3: 2D Eye-Skip + S7 Gauntlet")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    part_a = run_part_a_2d_eyeskip(n_workers=args.workers)
    part_b = run_part_b_s7_gauntlet()

    payload = {
        "track": "4.3_2d_eyeskip_and_s7",
        "part_a_2d_eyeskip": part_a,
        "part_b_s7_gauntlet": part_b,
        "total_runtime_sec": round(time.perf_counter() - t_all, 2),
    }
    json_path = LOGS_DIR / "track_4_3_2d_eyeskip_and_s7.json"
    txt_path = LOGS_DIR / "track_4_3_2d_eyeskip_and_s7.txt"
    json_path.write_text(json.dumps(sanitize_json(payload), indent=2), encoding="utf-8")

    lines_out = [
        "=== TRACK 4.3 — 2D PHYSICAL VERTICAL EYE-SKIP (67 YALE IIIF SCANS) & S7_copy_mutate_visual GAUNTLET ===",
        f"Total runtime: {payload['total_runtime_sec']:.1f}s",
        "",
        "--- PART A: 2D PHYSICAL VERTICAL PROXIMITY (EDGE-LOCKED BODY-TO-BODY PRIMARY, 1,000 SHUFFLES) ---",
    ]
    for sname, r in part_a["primary_body_locked"].items():
        d0, d1 = r["d0_all"], r["d1_tot_ge3"]
        lines_out.append(
            f"  {sname:<14s} | linePairs={r['n_line_pairs']:4d} vertPairs={r['n_vert_word_pairs']:5d} leaves={r['n_leaves']:2d} | "
            f"d0={d0['rate_pct']:.3f}% (null {d0['null_mean_pct']:.3f}%, Z={d0['z_score']:+.2f}, {d0['perm_p_str']}, q={d0['q_bh_fdr']:.4f}) | "
            f"d1={d1['rate_pct']:.3f}% (null {d1['null_mean_pct']:.3f}%, Z={d1['z_score']:+.2f}, {d1['perm_p_str']}, q={d1['q_bh_fdr']:.4f})"
        )
    lines_out.append("")
    lines_out.append("--- PART A: DIAGNOSTIC FULL-LINE VS EDGE-ONLY (INIT/FINAL MARGIN ARTIFACT CHECK) ---")
    for sname in part_a["primary_body_locked"]:
        rf = part_a["diagnostic_full_line"][sname]
        re_ = part_a["diagnostic_edge_only"][sname]
        lines_out.append(
            f"  {sname:<14s} | FULL d0 Z={rf['d0_all']['z_score']:+.2f} ({rf['d0_all']['rate_pct']:.2f}%) d1 Z={rf['d1_tot_ge3']['z_score']:+.2f} ({rf['d1_tot_ge3']['rate_pct']:.2f}%) | "
            f"EDGE d0={re_['d0_all']['rate_pct']:.2f}% d1={re_['d1_tot_ge3']['rate_pct']:.2f}%"
        )
    lines_out.append("")
    lines_out.append("--- PART A: 1D LAG 1..15 DECAY CURVES (d=1 %) ---")
    for cname, lc in part_a["lag_1d_curves"].items():
        vals = " ".join(f"L{k}:{lc['stream_d1_pct'][k-1]:.2f}%" for k in (1, 2, 3, 4, 5, 8, 10, 12, 15))
        lines_out.append(f"  {cname:<20s} | {vals}")
    lines_out.append("")
    lines_out.append("--- PART B: S7_copy_mutate_visual FOUR-SIGNATURE GAUNTLET ---")
    lines_out.append(f"  S7 Minimal Spec: {part_b['s7_spec']}")
    lines_out.append(f"  Scoreboard ({part_b['scoreboard']['n_signatures_hit']}/4): {part_b['scoreboard']}")
    for nm, ev in part_b["references"].items():
        s1, s2, s3, s4 = ev["sig1_d1_stutter"], ev["sig2_pmi_partial_mantel"], ev["sig3_gwot_dissociation"], ev["sig4_kn5_and_gcc"]
        lines_out.append(
            f"  REF {nm:<18s} | d1={s1['rate_pct']:.2f}%(Z={s1['z_score']:+.2f}) | "
            f"PMI Vis={s2['r_vis_given_fsa']:+.3f}(q={s2['q_vis_given_fsa']:.3f}) Nai={s2['r_naibbe_given_both']:+.3f}(q={s2['q_naibbe_given_both']:.3f}) | "
            f"GW Z_GW=({s3['latin_celsus_v']['z_gw_dist']:+.1f}/{s3['it14_tail']['z_gw_dist']:+.1f}/{s3['de_enhg_1490']['z_gw_dist']:+.1f}) "
            f"Z_S=({s3['latin_celsus_v']['z_word_shuf']:+.1f}/{s3['it14_tail']['z_word_shuf']:+.1f}/{s3['de_enhg_1490']['z_word_shuf']:+.1f}) | "
            f"MH-OR={s4['full_mh_or']:.2f} (6k:{s4['n6k_mh_or']:.2f}) GCC={s4['full_gcc_frac']:.3f} deg={s4['full_mean_deg']:.2f}"
        )
    for label, agg in [("S7_CurB_5seed_mean", part_b["s7_curB_agg"]), ("S7_H1rate_5seed_mean", part_b["s7_h1_agg"])]:
        lines_out.append(
            f"  {label:<22s} | d1={agg['sig1_d1_rate_mean']:.2f}%±{agg['sig1_d1_rate_sd']:.2f}%(Z={agg['sig1_d1_z_mean']:+.2f}±{agg['sig1_d1_z_sd']:.2f}) | "
            f"PMI Vis={agg['sig2_vis_r_mean']:+.3f}±{agg['sig2_vis_r_sd']:.3f} (q<0.05:{agg['sig2_vis_q_pass_frac']*100:.0f}%, Nai>0.1:{agg['sig2_naibbe_q_collapse_frac']*100:.0f}%) | "
            f"GW Z_GW=({agg['sig3_zgw_lat_mean']:+.1f}/{agg['sig3_zgw_it_mean']:+.1f}/{agg['sig3_zgw_de_mean']:+.1f}) Z_S_mean={agg['sig3_zs_mean']:+.2f}(max={agg['sig3_zs_max']:+.2f}) | "
            f"MH-OR={agg['sig4_mh_or_full_mean']:.2f}±{agg['sig4_mh_or_full_sd']:.2f} (6k:{agg['sig4_mh_or_6k_mean']:.2f}) GCC={agg['sig4_gcc_full_mean']:.3f} deg={agg['sig4_mean_deg_full_mean']:.2f}"
        )
    txt_path.write_text("\n".join(lines_out) + "\n", encoding="utf-8")

    # Isolated ledger rows
    script_rel = "experiments/hunter_sprints/sprint4_showdown/track_4_3_2d_eyeskip_and_s7.py"
    stdout_rel = "experiments/hunter_sprints/sprint4_showdown/logs/track_4_3_2d_eyeskip_and_s7.txt"
    ledger_rows: list[dict[str, Any]] = []
    for sname, r in part_a["primary_body_locked"].items():
        for mk in ("d0_all", "d1_tot_ge3"):
            st = r[mk]
            ci = st.get("leaf_boot_ci95_pct", [float("nan"), float("nan")])
            ledger_rows.append({
                "Claim_ID": f"S4_T43A_2D_{sname}_{mk}",
                "Track": "4.3",
                "Metric": f"2d_vertical_body_locked_{mk}_{sname}",
                "Value": f"rate={st['rate_pct']:.3f}%; null={st['null_mean_pct']:.3f}%; Z={st['z_score']:+.2f}",
                "CI_or_SD": f"leaf95CI=[{ci[0]:.2f}%,{ci[1]:.2f}%]",
                "p_value": st["perm_p_str"],
                "q_BH_FDR": f"{st['q_bh_fdr']:.4f}",
                "Script_Path": script_rel,
                "Seed": "42",
                "Raw_Stdout_File": stdout_rel,
            })
    agg_b = part_b["s7_curB_agg"]
    sb = part_b["scoreboard"]
    ledger_rows.append({
        "Claim_ID": "S4_T43B_S7_GAUNTLET_SCORE",
        "Track": "4.3",
        "Metric": "s7_copy_mutate_visual_4sig_hits",
        "Value": f"{sb['n_signatures_hit']}/4",
        "CI_or_SD": f"d1Z={agg_b['sig1_d1_z_mean']:+.2f}; Vis={agg_b['sig2_vis_r_mean']:+.3f}; Z_GW_min={sb['sig3_gwot_dgw_vs_zs']['s7_zgw_min']:+.2f}; MHOR={agg_b['sig4_mh_or_full_mean']:.2f}; GCC={agg_b['sig4_gcc_full_mean']:.3f}",
        "p_value": "NA",
        "q_BH_FDR": "NA",
        "Script_Path": script_rel,
        "Seed": "42..46",
        "Raw_Stdout_File": stdout_rel,
    })
    append_sprint4_ledger_rows(ledger_rows, replace_track="4.3")
    print(f"[Track 4.3] DONE in {payload['total_runtime_sec']:.1f}s -> {txt_path}", flush=True)


if __name__ == "__main__":
    main()
