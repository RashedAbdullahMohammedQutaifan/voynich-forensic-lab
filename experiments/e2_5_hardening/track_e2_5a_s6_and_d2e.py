"""Track E2.5A — Dual-Negative Hard Gate (S4 & S6) + v101 Currier A D2e Space-Divergence Audit.

Part 1 — Dual-Negative Hard Gate:
  Calibrates across 10 seeds (42..51, N_match=6,000, N_perms=1,000) on:
    Positives (must BOTH achieve power >= 0.80):
      - S3_naibbe_2025_official      (Pliny Latin)
      - S3_naibbe_2025_official_it14 (14c Italian)
    Negatives (must BOTH achieve FP == 0.00, i.e. 0/10 seeds):
      - S4_cardan_slot_table         (i.i.d. slot table, zero language)
      - S6_markov_affix_drift        (10-state Slot-FSA + affix Markov + -y->qo- + d=1/d=2 + drift, zero language)

  Evaluates:
    - D2a_SlotNorm_Bigram_MI             (raw + unbiased symmetric-mask -y|q- ablated)
    - D2e_TokenBigram_Spectral_CA3       (raw + unbiased symmetric-mask -y|q- ablated)
    - D2f_Lag2_Spectral_CA3              (top-40 Lag-2 (w_t, w_{t+2}) off-diagonal w_t != w_{t+2} CA3 + full diag)
    - D2g_SingularValue_Decay            (higher-rank CA spectral tail sum_{r=4..12} sigma_r^2 + full spectrum)

  Hard Rule:
    - Only discriminators passing the strict Dual-Negative Hard Gate are eligible for Voynich
      cipher-vs-template evaluation.
    - If D2e or D2a triggers FP > 0 on S6, flags E2_4_01 / E2_4_02 / E2_4_03 for immediate
      downgrade to GATE_BLOCKED_BY_S6 (UNVERIFIED_POWER) for cipher-vs-template separation.

Part 2 — v101 Currier A D2e Anomaly Audit (+9.18 ZL vs +27.36 v101):
  - Computes D2e strictly on exact 1:1 token-count-matched lines vs space-disputed lines
    between ZL3b-n and v101 (Currier A & Currier B, raw and symmetric-masked -y|q- / -9|4-).
  - Extracts top-20 CA residual bigram pairs in v101 Currier A and ZL3b-n Currier A and
    measures the exact fraction sitting on space-disputed lines AND on transcription-disputed
    word spaces (where v101 splits a single ZL word or vice versa).
"""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from experiments.e1_calibration.control_texts import load_control_corpus
from experiments.e1_calibration.schemes import (
    generate_s3_naibbe,
    generate_s4_cardan_slot_table,
)
from experiments.e2_5_hardening import E2_5_N_MATCH, E2_5_N_PERMS, E2_5_SEEDS
from experiments.e2_5_hardening.s6_generator import generate_s6_markov_affix_drift
from experiments.e2_decisive_controls.common import (
    CANONICAL_V101_PATH,
    CANONICAL_ZL_PATH,
    extract_clean_running_lines,
    load_canonical,
    mean_sd,
    slice_exact_n_lines,
    tokenize_glyphs,
)
from experiments.e2_decisive_controls.track_e2_4_naibbe_discriminator import (
    HARD_GATE_MAX_FP,
    HARD_GATE_MIN_POWER,
    _adjacent_pair_positions,
    _discrete_mi_bits,
    _encode_top_m,
    _pack_stat,
    _slot_prefix_suffix,
    _spectral_ca_top_r,
    _within_line_shuffle_indices,
)

E2_5A_DISCRIMINATOR_IDS: tuple[str, ...] = (
    "D2a_SlotNorm_Bigram_MI",
    "D2a_SlotNorm_Bigram_MI_SymMask",
    "D2e_TokenBigram_Spectral_CA3",
    "D2e_TokenBigram_Spectral_CA3_SymMask",
    "D2f_Lag2_Spectral_CA3",
    "D2g_SingularValue_Decay",
)


# ---------------------------------------------------------------------------
# Vectorized Spectral & Lag-2 Helpers
# ---------------------------------------------------------------------------
def _lag2_pair_positions(line_lengths: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Return index arrays (pos_t, pos_t2) for all within-line Lag-2 token pairs (w_t, w_{t+2})."""
    l_list: list[int] = []
    r_list: list[int] = []
    cursor = 0
    for ln in line_lengths:
        for j in range(ln - 2):
            l_list.append(cursor + j)
            r_list.append(cursor + j + 2)
        cursor += ln
    return np.array(l_list, dtype=np.int32), np.array(r_list, dtype=np.int32)


def _ca_singular_values(x: np.ndarray, y: np.ndarray, nx: int, ny: int) -> np.ndarray:
    """Return full singular value spectrum of the standardized Pearson residual matrix."""
    n = len(x)
    if n == 0:
        return np.zeros(1, dtype=np.float64)
    obs = np.bincount(x * ny + y, minlength=nx * ny).reshape(nx, ny).astype(np.float64)
    row_s = obs.sum(axis=1, keepdims=True)
    col_s = obs.sum(axis=0, keepdims=True)
    exp = (row_s @ col_s) / n
    mask = exp > 1e-12
    resid = np.zeros_like(obs)
    resid[mask] = (obs[mask] - exp[mask]) / np.sqrt(exp[mask])
    return np.linalg.svd(resid, compute_uv=False)


def _spectral_ca_tail_range(x: np.ndarray, y: np.ndarray, nx: int, ny: int, r_start: int = 3, r_end: int = 12) -> float:
    """Higher-rank CA spectral tail inertia sum_{r=r_start..r_end-1} sigma_r^2 (0-indexed: modes 4..12)."""
    svals = _ca_singular_values(x, y, nx, ny)
    if len(svals) <= r_start:
        return 0.0
    hi = min(r_end, len(svals))
    return float(np.sum(svals[r_start:hi] ** 2))


def evaluate_e2_5a_discriminators_on_lines(
    lines: Sequence[Sequence[str]],
    *,
    alphabet: str,
    seed: int,
    n_perms: int = E2_5_N_PERMS,
    discriminator_ids: Sequence[str] = E2_5A_DISCRIMINATOR_IDS,
) -> dict[str, dict[str, Any]]:
    """Evaluate D2a/D2e (raw & unbiased symmetric-mask -y|q-), D2f (Lag-2 off-diag CA3), and D2g (CA tail 4..12)."""
    want = set(discriminator_ids)
    line_lengths = [len(l) for l in lines if len(l) > 0]
    flat = [w for l in lines for w in l if w]
    gws = [tokenize_glyphs(w, alphabet) for w in flat]

    p_left, p_right = _adjacent_pair_positions(line_lengths)
    l2_left, l2_right = _lag2_pair_positions(line_lengths)
    rng = np.random.default_rng(seed + 7171)
    perms_local = [_within_line_shuffle_indices(line_lengths, rng) for _ in range(n_perms)]

    # Symmetric -y|q- (EVA) or -9|4- (v101) mask arrays (computed identically on observed & every permutation)
    if alphabet == "eva":
        is_end_y = np.array([w.endswith("y") for w in flat], dtype=bool)
        is_beg_q = np.array([w.startswith("q") for w in flat], dtype=bool)
    else:
        is_end_y = np.array([bool(gw) and gw[-1] == "9" for gw in gws], dtype=bool)
        is_beg_q = np.array([bool(gw) and gw[0] == "4" for gw in gws], dtype=bool)

    # Encode top-40 tokens and slot signatures once
    tok_arr, nt = _encode_top_m(flat, max_classes=40)
    slots = [_slot_prefix_suffix(gw, alphabet) for gw in gws]
    sig_arr, ns = _encode_top_m([f"{p}|{s}" for p, _, s in slots], max_classes=24)

    out: dict[str, dict[str, Any]] = {}

    # 1. D2a raw
    if "D2a_SlotNorm_Bigram_MI" in want:
        obs = _discrete_mi_bits(sig_arr[p_left], sig_arr[p_right], ns, ns)
        nulls = np.empty(n_perms, dtype=np.float64)
        for i, perm in enumerate(perms_local):
            nulls[i] = _discrete_mi_bits(sig_arr[perm[p_left]], sig_arr[perm[p_right]], ns, ns)
        out["D2a_SlotNorm_Bigram_MI"] = _pack_stat(obs, nulls, n_perms=n_perms)

    # 2. D2a unbiased symmetric-mask -y|q-
    if "D2a_SlotNorm_Bigram_MI_SymMask" in want:
        obs_keep = ~(is_end_y[p_left] & is_beg_q[p_right])
        obs = _discrete_mi_bits(sig_arr[p_left[obs_keep]], sig_arr[p_right[obs_keep]], ns, ns)
        nulls = np.empty(n_perms, dtype=np.float64)
        for i, perm in enumerate(perms_local):
            pl = perm[p_left]
            pr = perm[p_right]
            keep = ~(is_end_y[pl] & is_beg_q[pr])
            nulls[i] = _discrete_mi_bits(sig_arr[pl[keep]], sig_arr[pr[keep]], ns, ns)
        res = _pack_stat(obs, nulls, n_perms=n_perms)
        res["masked_pair_pct"] = float(100.0 * (1.0 - float(np.mean(obs_keep)))) if len(obs_keep) else 0.0
        out["D2a_SlotNorm_Bigram_MI_SymMask"] = res

    # 3. D2e raw
    if "D2e_TokenBigram_Spectral_CA3" in want:
        obs = _spectral_ca_top_r(tok_arr[p_left], tok_arr[p_right], nt, nt, top_r=3)
        nulls = np.empty(n_perms, dtype=np.float64)
        for i, perm in enumerate(perms_local):
            nulls[i] = _spectral_ca_top_r(tok_arr[perm[p_left]], tok_arr[perm[p_right]], nt, nt, top_r=3)
        out["D2e_TokenBigram_Spectral_CA3"] = _pack_stat(obs, nulls, n_perms=n_perms)

    # 4. D2e unbiased symmetric-mask -y|q-
    if "D2e_TokenBigram_Spectral_CA3_SymMask" in want:
        obs_keep = ~(is_end_y[p_left] & is_beg_q[p_right])
        obs = _spectral_ca_top_r(tok_arr[p_left[obs_keep]], tok_arr[p_right[obs_keep]], nt, nt, top_r=3)
        nulls = np.empty(n_perms, dtype=np.float64)
        for i, perm in enumerate(perms_local):
            pl = perm[p_left]
            pr = perm[p_right]
            keep = ~(is_end_y[pl] & is_beg_q[pr])
            nulls[i] = _spectral_ca_top_r(tok_arr[pl[keep]], tok_arr[pr[keep]], nt, nt, top_r=3)
        res = _pack_stat(obs, nulls, n_perms=n_perms)
        res["masked_pair_pct"] = float(100.0 * (1.0 - float(np.mean(obs_keep)))) if len(obs_keep) else 0.0
        out["D2e_TokenBigram_Spectral_CA3_SymMask"] = res

    # 5. D2f Lag-2 Spectral CA3 (with symmetric off-diagonal w_t != w_{t+2} masking + full diag)
    if "D2f_Lag2_Spectral_CA3" in want:
        # Exact string equality IDs so off-diagonal check excludes true exact token repeats w_t == w_{t+2}
        uniq_w = {w: idx for idx, w in enumerate(set(flat))}
        exact_id = np.array([uniq_w[w] for w in flat], dtype=np.int32)

        obs_off = exact_id[l2_left] != exact_id[l2_right]
        obs_val = _spectral_ca_top_r(tok_arr[l2_left[obs_off]], tok_arr[l2_right[obs_off]], nt, nt, top_r=3)
        null_vals = np.empty(n_perms, dtype=np.float64)

        obs_full = _spectral_ca_top_r(tok_arr[l2_left], tok_arr[l2_right], nt, nt, top_r=3)
        null_full = np.empty(n_perms, dtype=np.float64)

        for i, perm in enumerate(perms_local):
            pl = perm[l2_left]
            pr = perm[l2_right]
            off = exact_id[pl] != exact_id[pr]
            null_vals[i] = _spectral_ca_top_r(tok_arr[pl[off]], tok_arr[pr[off]], nt, nt, top_r=3)
            null_full[i] = _spectral_ca_top_r(tok_arr[pl], tok_arr[pr], nt, nt, top_r=3)

        res_d2f = _pack_stat(obs_val, null_vals, n_perms=n_perms)
        res_d2f["diag_masked_pct"] = float(100.0 * (1.0 - float(np.mean(obs_off)))) if len(obs_off) else 0.0
        res_d2f["unmasked_full_lag2"] = _pack_stat(obs_full, null_full, n_perms=n_perms)
        out["D2f_Lag2_Spectral_CA3"] = res_d2f

    # 6. D2g Singular Value Decay: higher-rank CA spectral tail sum_{r=4..12} sigma_r^2 + full spectrum
    if "D2g_SingularValue_Decay" in want:
        svals_obs = _ca_singular_values(tok_arr[p_left], tok_arr[p_right], nt, nt)
        obs_tail = float(np.sum(svals_obs[3:12] ** 2)) if len(svals_obs) > 3 else 0.0
        null_tails = np.empty(n_perms, dtype=np.float64)
        for i, perm in enumerate(perms_local):
            null_tails[i] = _spectral_ca_tail_range(
                tok_arr[perm[p_left]], tok_arr[perm[p_right]], nt, nt, r_start=3, r_end=12
            )

        res_d2g = _pack_stat(obs_tail, null_tails, n_perms=n_perms)
        sq12 = (svals_obs[:12] ** 2) if len(svals_obs) >= 1 else np.array([1.0])
        tot12 = float(np.sum(sq12))
        p_spec = sq12 / max(1e-12, tot12)
        p_nz = p_spec[p_spec > 0]
        eff_rank = float(np.exp(-np.sum(p_nz * np.log(p_nz)))) if len(p_nz) else 0.0
        res_d2g["top12_svals"] = [round(float(v), 4) for v in svals_obs[:12]]
        res_d2g["rank1_share_of_top12"] = float(sq12[0] / max(1e-12, tot12))
        res_d2g["top3_share_of_top12"] = float(np.sum(sq12[:3]) / max(1e-12, tot12))
        res_d2g["tail4_12_share_of_top12"] = float(np.sum(sq12[3:12]) / max(1e-12, tot12))
        res_d2g["effective_rank_top12"] = eff_rank
        out["D2g_SingularValue_Decay"] = res_d2g

    return out


# ---------------------------------------------------------------------------
# Part 1: Dual-Negative Hard Gate Calibration (S3 Pliny, S3 It14, S4 Cardan, S6 Markov)
# ---------------------------------------------------------------------------
def _e2_5a_cal_seed_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    seed, n_match, n_perms, disc_ids, pliny_tokens, italian_tokens, zl_path_str = args
    zl_p = Path(zl_path_str)
    s3_lat = generate_s3_naibbe(pliny_tokens, n_match=n_match, seed=seed)
    s3_it = generate_s3_naibbe(italian_tokens, n_match=n_match, seed=seed)
    s4_crd = generate_s4_cardan_slot_table(n_match=n_match, seed=seed)
    s6_mkv = generate_s6_markov_affix_drift(n_match=n_match, seed=seed, zl_path=zl_p)
    assert (
        s3_lat.n_tokens == n_match
        and s3_it.n_tokens == n_match
        and s4_crd.n_tokens == n_match
        and s6_mkv.n_tokens == n_match
    )
    assert s6_mkv.ground_truth_has_language is False

    return {
        "seed": seed,
        "s6_metadata": s6_mkv.metadata,
        "S3_naibbe_2025_official": evaluate_e2_5a_discriminators_on_lines(
            s3_lat.lines, alphabet="eva", seed=seed, n_perms=n_perms, discriminator_ids=disc_ids
        ),
        "S3_naibbe_2025_official_it14": evaluate_e2_5a_discriminators_on_lines(
            s3_it.lines, alphabet="eva", seed=seed, n_perms=n_perms, discriminator_ids=disc_ids
        ),
        "S4_cardan_slot_table": evaluate_e2_5a_discriminators_on_lines(
            s4_crd.lines, alphabet="eva", seed=seed, n_perms=n_perms, discriminator_ids=disc_ids
        ),
        "S6_markov_affix_drift": evaluate_e2_5a_discriminators_on_lines(
            s6_mkv.lines, alphabet="eva", seed=seed, n_perms=n_perms, discriminator_ids=disc_ids
        ),
    }


def calibrate_dual_negative_hard_gate(
    *,
    seeds: Sequence[int] = E2_5_SEEDS,
    n_match: int = E2_5_N_MATCH,
    n_perms: int = E2_5_N_PERMS,
    zl_path: Path = CANONICAL_ZL_PATH,
) -> dict[str, Any]:
    """Run the 4-scheme Dual-Negative Hard Gate calibration across 10 seeds."""
    pliny_lat = load_control_corpus("latin_herbal_pliny_nh20")
    italian_14c = load_control_corpus("italian_recipes_sec14")
    disc_ids = list(E2_5A_DISCRIMINATOR_IDS)

    worker_args = [
        (seed, n_match, n_perms, disc_ids, pliny_lat.tokens, italian_14c.tokens, str(zl_path))
        for seed in seeds
    ]
    if len(seeds) >= 4:
        max_w = min(len(seeds), max(1, (os.cpu_count() or 2) - 1), 6)
        with ProcessPoolExecutor(max_workers=max_w) as pool:
            seed_outputs = list(pool.map(_e2_5a_cal_seed_worker, worker_args))
    else:
        seed_outputs = [_e2_5a_cal_seed_worker(a) for a in worker_args]

    scheme_order = (
        "S3_naibbe_2025_official",
        "S3_naibbe_2025_official_it14",
        "S4_cardan_slot_table",
        "S6_markov_affix_drift",
    )

    # Aggregate S6 calibration surface diagnostics across seeds
    s6_cad_keys = ("y_qo_lift", "p_qo_given_y", "d1_exact_repeat_rate", "d2_exact_repeat_rate", "d2_suffix_repeat_rate")
    s6_surface_summary: dict[str, Any] = {
        "voynich_b_reference": seed_outputs[0]["s6_metadata"]["voynich_b_ref_cadence"],
        "s6_mean_sd": {},
        "folio_y_rate_lag1_corr_mean": float(
            np.mean([o["s6_metadata"]["folio_y_rate_lag1_corr"] for o in seed_outputs])
        ),
    }
    for ck in s6_cad_keys:
        mu, sd = mean_sd([o["s6_metadata"]["s6_cadence"][ck] for o in seed_outputs])
        s6_surface_summary["s6_mean_sd"][ck] = {"mean": mu, "sd": sd}

    calibration_table: dict[str, dict[str, Any]] = {}
    qualified_ids: list[str] = []
    blocked_ids: list[str] = []
    blocked_by_s6_ids: list[str] = []

    for did in disc_ids:
        entry: dict[str, Any] = {"id": did, "schemes": {}}
        for sid in scheme_order:
            s_runs = [o[sid][did] for o in seed_outputs]
            zs = [r["z_score"] for r in s_runs]
            exs = [r["excess"] for r in s_runs]
            ps = [r["perm_p"] for r in s_runs]
            det = sum(1 for r in s_runs if r["detected"]) / len(s_runs)
            z_mu, z_sd = mean_sd(zs)
            ex_mu, ex_sd = mean_sd(exs)
            sch_info: dict[str, Any] = {
                "power": float(det),
                "n_detected": int(sum(1 for r in s_runs if r["detected"])),
                "n_seeds": len(s_runs),
                "z_mean": z_mu,
                "z_sd": z_sd,
                "excess_mean": ex_mu,
                "excess_sd": ex_sd,
                "perm_p_median": float(np.median(ps)),
            }
            if did == "D2f_Lag2_Spectral_CA3":
                unm_det = sum(1 for r in s_runs if r["unmasked_full_lag2"]["detected"]) / len(s_runs)
                unm_z, unm_zsd = mean_sd([r["unmasked_full_lag2"]["z_score"] for r in s_runs])
                sch_info["unmasked_full_lag2_power"] = float(unm_det)
                sch_info["unmasked_full_lag2_z_mean"] = unm_z
                sch_info["unmasked_full_lag2_z_sd"] = unm_zsd
            if did == "D2g_SingularValue_Decay":
                r1_mu, r1_sd = mean_sd([r["rank1_share_of_top12"] for r in s_runs])
                er_mu, er_sd = mean_sd([r["effective_rank_top12"] for r in s_runs])
                t4_mu, t4_sd = mean_sd([r["tail4_12_share_of_top12"] for r in s_runs])
                sch_info["rank1_share_mean"] = r1_mu
                sch_info["rank1_share_sd"] = r1_sd
                sch_info["tail4_12_share_mean"] = t4_mu
                sch_info["tail4_12_share_sd"] = t4_sd
                sch_info["effective_rank_mean"] = er_mu
                sch_info["effective_rank_sd"] = er_sd
                sch_info["top12_svals_seed42"] = s_runs[0]["top12_svals"]
            entry["schemes"][sid] = sch_info

        pwr_lat = entry["schemes"]["S3_naibbe_2025_official"]["power"]
        pwr_it = entry["schemes"]["S3_naibbe_2025_official_it14"]["power"]
        fp_s4 = entry["schemes"]["S4_cardan_slot_table"]["power"]
        fp_s6 = entry["schemes"]["S6_markov_affix_drift"]["power"]

        passed_dual_gate = bool(
            pwr_lat >= HARD_GATE_MIN_POWER
            and pwr_it >= HARD_GATE_MIN_POWER
            and fp_s4 <= HARD_GATE_MAX_FP
            and fp_s6 <= HARD_GATE_MAX_FP
        )
        passed_s4_only = bool(
            pwr_lat >= HARD_GATE_MIN_POWER and pwr_it >= HARD_GATE_MIN_POWER and fp_s4 <= HARD_GATE_MAX_FP
        )
        blocked_by_s6 = bool(fp_s6 > HARD_GATE_MAX_FP)

        if passed_dual_gate:
            status = "QUALIFIED_DUAL_NEGATIVE_GATE"
        elif blocked_by_s6:
            status = "GATE_BLOCKED_BY_S6 (UNVERIFIED_POWER)"
        else:
            status = "GATE_BLOCKED_LOW_S3_POWER (UNVERIFIED_POWER)"

        entry.update(
            {
                "power_s3_pliny": pwr_lat,
                "power_s3_it14": pwr_it,
                "fp_s4_cardan": fp_s4,
                "fp_s6_markov": fp_s6,
                "passed_s4_only_gate": passed_s4_only,
                "passed_dual_gate": passed_dual_gate,
                "blocked_by_s6": blocked_by_s6,
                "gate_status": status,
            }
        )
        calibration_table[did] = entry
        if passed_dual_gate:
            qualified_ids.append(did)
        else:
            blocked_ids.append(did)
            if blocked_by_s6:
                blocked_by_s6_ids.append(did)

    # Hard Rule check on E2.4 winners (D2e and D2a)
    d2e_fp_s6 = calibration_table["D2e_TokenBigram_Spectral_CA3"]["fp_s6_markov"]
    d2e_abl_fp_s6 = calibration_table["D2e_TokenBigram_Spectral_CA3_SymMask"]["fp_s6_markov"]
    d2a_fp_s6 = calibration_table["D2a_SlotNorm_Bigram_MI"]["fp_s6_markov"]
    downgrade_e2_4 = bool(d2e_fp_s6 > HARD_GATE_MAX_FP or d2a_fp_s6 > HARD_GATE_MAX_FP)

    return {
        "n_match": n_match,
        "n_perms": n_perms,
        "seeds": list(seeds),
        "hard_gate_rule": (
            "power(S3_pliny)>=0.80 AND power(S3_it14)>=0.80 AND "
            "fp(S4_cardan)==0.00 AND fp(S6_markov_affix_drift)==0.00"
        ),
        "s6_surface_calibration": s6_surface_summary,
        "calibration_table": calibration_table,
        "qualified_ids": qualified_ids,
        "blocked_ids": blocked_ids,
        "blocked_by_s6_ids": blocked_by_s6_ids,
        "downgrade_e2_4_required": downgrade_e2_4,
        "d2e_raw_fp_s6": d2e_fp_s6,
        "d2e_symmask_fp_s6": d2e_abl_fp_s6,
        "d2a_raw_fp_s6": d2a_fp_s6,
    }


def evaluate_dual_gated_on_voynich(
    calibration: dict[str, Any],
    *,
    requested_ids: Sequence[str] | None = None,
    zl_path: Path = CANONICAL_ZL_PATH,
    v101_path: Path = CANONICAL_V101_PATH,
) -> dict[str, Any]:
    """Strictly evaluate ONLY Dual-Negative-Gate-qualified discriminators on Voynich ZL3b-n & v101."""
    qualified = list(calibration["qualified_ids"])
    if requested_ids is not None:
        illegal = [d for d in requested_ids if d not in qualified]
        if illegal:
            raise RuntimeError(
                f"DUAL-NEGATIVE HARD GATE VIOLATION: Attempted to evaluate unqualified discriminator(s) on Voynich: {illegal}"
            )
        to_run = list(requested_ids)
    else:
        to_run = qualified

    if not to_run:
        return {
            "evaluated_ids": [],
            "blocked_ids": list(calibration["blocked_ids"]),
            "voynich_results": {},
        }

    seeds = calibration["seeds"]
    n_match = int(calibration["n_match"])
    n_perms = int(calibration["n_perms"])

    zl_data = load_canonical(zl_path)
    v101_data = load_canonical(v101_path)

    slices = {
        "voynich_zl_currier_b": ("eva", slice_exact_n_lines(extract_clean_running_lines(zl_data, currier="B", min_line_len=3), n_match)),
        "voynich_zl_currier_a": ("eva", slice_exact_n_lines(extract_clean_running_lines(zl_data, currier="A", min_line_len=3), n_match)),
        "voynich_v101_currier_b": ("v101", slice_exact_n_lines(extract_clean_running_lines(v101_data, currier="B", min_line_len=3), n_match)),
        "voynich_v101_currier_a": ("v101", slice_exact_n_lines(extract_clean_running_lines(v101_data, currier="A", min_line_len=3), n_match)),
    }

    results: dict[str, dict[str, Any]] = {}
    for sname, (alph, lines) in slices.items():
        per_seed = [
            evaluate_e2_5a_discriminators_on_lines(
                lines, alphabet=alph, seed=s, n_perms=n_perms, discriminator_ids=to_run
            )
            for s in seeds
        ]
        results[sname] = {}
        for did in to_run:
            zs = [r[did]["z_score"] for r in per_seed]
            exs = [r[did]["excess"] for r in per_seed]
            ps = [r[did]["perm_p"] for r in per_seed]
            z_mu, z_sd = mean_sd(zs)
            ex_mu, ex_sd = mean_sd(exs)
            det = sum(1 for r in per_seed if r[did]["detected"]) / len(per_seed)
            results[sname][did] = {
                "detection_rate": float(det),
                "z_mean": z_mu,
                "z_sd": z_sd,
                "excess_mean": ex_mu,
                "excess_sd": ex_sd,
                "perm_p_seed42": float(ps[0]),
                "perm_p_str_seed42": per_seed[0][did]["perm_p_str"],
                "perm_p_median": float(np.median(ps)),
            }

    return {
        "evaluated_ids": to_run,
        "blocked_ids": list(calibration["blocked_ids"]),
        "voynich_results": results,
    }


# ---------------------------------------------------------------------------
# Part 2: v101 Currier A D2e Space-Divergence Audit (+9.18 ZL vs +27.36 v101)
# ---------------------------------------------------------------------------
def _extract_clean_running_lines_with_id(
    canonical_data: dict[str, Any],
    *,
    currier: str | None = None,
    min_line_len: int = 3,
) -> list[dict[str, Any]]:
    """Group clean running tokens by exact (folio, line_id) preserving manuscript order."""
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    order: list[tuple[str, str]] = []
    for t in canonical_data["tokens"]:
        if not t["is_running_text"] or t["has_illegible"] or not t["token"]:
            continue
        if currier is not None and t["currier"] != currier:
            continue
        key = (str(t["folio"]), str(t["line_id"]))
        if key not in by_key:
            by_key[key] = []
            order.append(key)
        by_key[key].append(t)

    records: list[dict[str, Any]] = []
    for key in order:
        items = by_key[key]
        if len(items) < min_line_len:
            continue
        records.append(
            {
                "folio": key[0],
                "line_id": key[1],
                "hand": str(items[0]["hand"]),
                "currier": items[0]["currier"],
                "tokens": [str(t["token"]) for t in items],
            }
        )
    return records


def partition_aligned_lines(
    zl_data: dict[str, Any],
    v101_data: dict[str, Any],
    *,
    currier: str | None = None,
    min_line_len: int = 3,
) -> dict[str, Any]:
    """Partition shared (folio, line_id) clean running lines into exact 1:1 token-count-matched vs space-disputed."""
    zl_recs = _extract_clean_running_lines_with_id(zl_data, currier=currier, min_line_len=min_line_len)
    v1_recs = _extract_clean_running_lines_with_id(v101_data, currier=currier, min_line_len=min_line_len)
    zl_map: dict[tuple[str, str], dict[str, Any]] = {(r["folio"], r["line_id"]): r for r in zl_recs}
    v1_map: dict[tuple[str, str], dict[str, Any]] = {(r["folio"], r["line_id"]): r for r in v1_recs}

    common_keys = sorted(set(zl_map.keys()) & set(v1_map.keys()))
    matched_zl: list[dict[str, Any]] = []
    matched_v1: list[dict[str, Any]] = []
    disputed_zl: list[dict[str, Any]] = []
    disputed_v1: list[dict[str, Any]] = []

    for k in common_keys:
        rz = zl_map[k]
        rv = v1_map[k]
        if len(rz["tokens"]) == len(rv["tokens"]):
            matched_zl.append(rz)
            matched_v1.append(rv)
        else:
            disputed_zl.append(rz)
            disputed_v1.append(rv)

    return {
        "common_keys": common_keys,
        "matched_zl": matched_zl,
        "matched_v1": matched_v1,
        "disputed_zl": disputed_zl,
        "disputed_v1": disputed_v1,
        "n_common_lines": len(common_keys),
        "n_matched_lines": len(matched_zl),
        "n_disputed_lines": len(disputed_zl),
        "matched_tokens": sum(len(r["tokens"]) for r in matched_zl),
        "disputed_tokens_zl": sum(len(r["tokens"]) for r in disputed_zl),
        "disputed_tokens_v101": sum(len(r["tokens"]) for r in disputed_v1),
    }


def _boundary_is_disputed(
    src_line: Sequence[str],
    other_line: Sequence[str],
    pair_idx: int,
    *,
    src_alphabet: str,
    other_alphabet: str,
    tol_frac: float = 0.035,
) -> bool:
    """Check whether the inter-word space after token `pair_idx` in `src_line` has no matching
    proportional word-space boundary in `other_line` (indicating a transcription-disputed split).

    On exact 1:1 token-count-matched lines, returns False (boundary count parity).
    On disputed lines, compares cumulative normalized glyph-length position of the space
    against all inter-word boundary fractions in `other_line`.
    """
    if len(src_line) == len(other_line):
        return False
    src_lens = [max(1, len(tokenize_glyphs(w, src_alphabet))) for w in src_line]
    oth_lens = [max(1, len(tokenize_glyphs(w, other_alphabet))) for w in other_line]
    s_tot = sum(src_lens)
    o_tot = sum(oth_lens)
    if s_tot == 0 or o_tot == 0:
        return True
    src_pos = sum(src_lens[: pair_idx + 1]) / s_tot
    c = 0
    best_dist = 1.0
    for j in range(len(oth_lens) - 1):
        c += oth_lens[j]
        dist = abs((c / o_tot) - src_pos)
        if dist < best_dist:
            best_dist = dist
    return best_dist > tol_frac


def analyze_top_d2e_residual_pairs_dispute_share(
    src_recs: Sequence[dict[str, Any]],
    other_by_key: dict[tuple[str, str], dict[str, Any]],
    *,
    src_alphabet: str,
    other_alphabet: str,
    top_n_pairs: int = 20,
) -> dict[str, Any]:
    """Identify top-N positive CA residual bigram pairs driving D2e and measure what fraction
    of their occurrences sit on space-disputed lines AND on transcription-disputed word spaces."""
    lines = [r["tokens"] for r in src_recs]
    flat = [w for l in lines for w in l]
    line_lengths = [len(l) for l in lines]
    p_left, p_right = _adjacent_pair_positions(line_lengths)

    # Map every flat index back to (key, pos_in_line)
    flat_meta: list[tuple[tuple[str, str], int]] = []
    for r in src_recs:
        key = (r["folio"], r["line_id"])
        for j in range(len(r["tokens"])):
            flat_meta.append((key, j))

    # Build top-40 token encoding (exact match to D2e)
    counts = Counter(flat)
    top39 = [k for k, _ in counts.most_common(39)]
    tok2id = {k: i for i, k in enumerate(top39)}
    id2tok = {i: k for i, k in enumerate(top39)}
    other_id = len(top39)
    id2tok[other_id] = "<OTHER>"
    nt = other_id + (1 if len(counts) > len(top39) else 0)
    tok_arr = np.array([tok2id.get(w, other_id) for w in flat], dtype=np.int32)

    x = tok_arr[p_left]
    y = tok_arr[p_right]
    n_pairs = len(x)
    obs = np.bincount(x * nt + y, minlength=nt * nt).reshape(nt, nt).astype(np.float64)
    row_s = obs.sum(axis=1, keepdims=True)
    col_s = obs.sum(axis=0, keepdims=True)
    exp = (row_s @ col_s) / max(1, n_pairs)

    # Rank named (non-<OTHER>) positive excess pairs by chi2 contribution (O - E)^2 / E
    pair_scores: list[dict[str, Any]] = []
    for i in range(min(39, nt)):
        for j in range(min(39, nt)):
            if exp[i, j] > 1e-12 and obs[i, j] > exp[i, j]:
                r_ij = (obs[i, j] - exp[i, j]) / np.sqrt(exp[i, j])
                pair_scores.append(
                    {
                        "i": i,
                        "j": j,
                        "w_left": id2tok[i],
                        "w_right": id2tok[j],
                        "obs": int(obs[i, j]),
                        "exp": float(exp[i, j]),
                        "pearson_r": float(r_ij),
                        "chi2": float(r_ij * r_ij),
                    }
                )
    pair_scores.sort(key=lambda d: d["chi2"], reverse=True)
    top_pairs = pair_scores[:top_n_pairs]
    top_set = {(p["i"], p["j"]) for p in top_pairs}

    # Baseline dispute rate across ALL adjacent pairs in src_recs
    src_by_key = {(r["folio"], r["line_id"]): r["tokens"] for r in src_recs}
    all_shared_line_pairs = 0
    all_on_disputed_line = 0
    all_on_disputed_space = 0
    pair_stats: dict[tuple[int, int], list[int]] = {k: [0, 0, 0] for k in top_set}  # [tot_shared, disp_line, disp_space]

    for idx_pair in range(n_pairs):
        pl = int(p_left[idx_pair])
        key, pos_in_line = flat_meta[pl]
        oth_rec = other_by_key.get(key)
        if oth_rec is None:
            continue
        src_toks = src_by_key[key]
        oth_toks = oth_rec["tokens"]
        is_disp_line = len(src_toks) != len(oth_toks)
        is_disp_space = (
            _boundary_is_disputed(
                src_toks, oth_toks, pos_in_line, src_alphabet=src_alphabet, other_alphabet=other_alphabet
            )
            if is_disp_line
            else False
        )
        all_shared_line_pairs += 1
        if is_disp_line:
            all_on_disputed_line += 1
        if is_disp_space:
            all_on_disputed_space += 1

        kpair = (int(x[idx_pair]), int(y[idx_pair]))
        if kpair in pair_stats:
            st = pair_stats[kpair]
            st[0] += 1
            if is_disp_line:
                st[1] += 1
            if is_disp_space:
                st[2] += 1

    top_tot = sum(v[0] for v in pair_stats.values())
    top_disp_line = sum(v[1] for v in pair_stats.values())
    top_disp_space = sum(v[2] for v in pair_stats.values())

    for p in top_pairs:
        st = pair_stats[(p["i"], p["j"])]
        p["n_aligned_occ"] = st[0]
        p["n_on_disputed_line"] = st[1]
        p["n_on_disputed_space"] = st[2]
        p["pct_on_disputed_line"] = float(100.0 * st[1] / max(1, st[0]))
        p["pct_on_disputed_space"] = float(100.0 * st[2] / max(1, st[0]))

    return {
        "n_total_aligned_pairs": all_shared_line_pairs,
        "baseline_disputed_line_pct": float(100.0 * all_on_disputed_line / max(1, all_shared_line_pairs)),
        "baseline_disputed_space_pct": float(100.0 * all_on_disputed_space / max(1, all_shared_line_pairs)),
        "top_n": len(top_pairs),
        "top_pairs_total_occ": top_tot,
        "top_pairs_disputed_line_occ": top_disp_line,
        "top_pairs_disputed_space_occ": top_disp_space,
        "top_pairs_disputed_line_pct": float(100.0 * top_disp_line / max(1, top_tot)),
        "top_pairs_disputed_space_pct": float(100.0 * top_disp_space / max(1, top_tot)),
        "top_pairs": top_pairs,
    }


def run_v101_d2e_space_divergence_audit(
    *,
    zl_path: Path = CANONICAL_ZL_PATH,
    v101_path: Path = CANONICAL_V101_PATH,
    n_match: int = E2_5_N_MATCH,
    n_perms: int = E2_5_N_PERMS,
    seed: int = 42,
) -> dict[str, Any]:
    """Diagnose the v101 Currier A D2e anomaly (+9.18 ZL vs +27.36 v101) via exact matched vs disputed lines."""
    zl_data = load_canonical(zl_path)
    v101_data = load_canonical(v101_path)

    out: dict[str, Any] = {}
    d2e_ids = ("D2e_TokenBigram_Spectral_CA3", "D2e_TokenBigram_Spectral_CA3_SymMask")

    for currier in ("A", "B"):
        part = partition_aligned_lines(zl_data, v101_data, currier=currier, min_line_len=3)
        zl_all_recs = _extract_clean_running_lines_with_id(zl_data, currier=currier, min_line_len=3)
        v1_all_recs = _extract_clean_running_lines_with_id(v101_data, currier=currier, min_line_len=3)

        # Matched-N = 6,000 slices on All and Exact-Matched lines
        zl_all_6k = slice_exact_n_lines(zl_all_recs, n_match)
        v1_all_6k = slice_exact_n_lines(v1_all_recs, n_match)

        matched_n = min(n_match, part["matched_tokens"])
        zl_mat_6k = slice_exact_n_lines(part["matched_zl"], matched_n)
        v1_mat_6k = slice_exact_n_lines(part["matched_v1"], matched_n)

        # Space-disputed slices at matched N (min of ZL and v101 disputed tokens, capped at n_match)
        disp_n = min(n_match, part["disputed_tokens_zl"], part["disputed_tokens_v101"])
        zl_disp_n = slice_exact_n_lines(part["disputed_zl"], disp_n)
        v1_disp_n = slice_exact_n_lines(part["disputed_v1"], disp_n)

        zl_mat_full = [r["tokens"] for r in part["matched_zl"]]
        v1_mat_full = [r["tokens"] for r in part["matched_v1"]]

        evals = {
            "all_6k_zl": evaluate_e2_5a_discriminators_on_lines(
                zl_all_6k, alphabet="eva", seed=seed, n_perms=n_perms, discriminator_ids=d2e_ids
            ),
            "all_6k_v101": evaluate_e2_5a_discriminators_on_lines(
                v1_all_6k, alphabet="v101", seed=seed, n_perms=n_perms, discriminator_ids=d2e_ids
            ),
            "exact_matched_6k_zl": evaluate_e2_5a_discriminators_on_lines(
                zl_mat_6k, alphabet="eva", seed=seed, n_perms=n_perms, discriminator_ids=d2e_ids
            ),
            "exact_matched_6k_v101": evaluate_e2_5a_discriminators_on_lines(
                v1_mat_6k, alphabet="v101", seed=seed, n_perms=n_perms, discriminator_ids=d2e_ids
            ),
            "exact_matched_full_zl": evaluate_e2_5a_discriminators_on_lines(
                zl_mat_full, alphabet="eva", seed=seed, n_perms=n_perms, discriminator_ids=d2e_ids
            ),
            "exact_matched_full_v101": evaluate_e2_5a_discriminators_on_lines(
                v1_mat_full, alphabet="v101", seed=seed, n_perms=n_perms, discriminator_ids=d2e_ids
            ),
            "space_disputed_matched_n_zl": evaluate_e2_5a_discriminators_on_lines(
                zl_disp_n, alphabet="eva", seed=seed, n_perms=n_perms, discriminator_ids=d2e_ids
            ),
            "space_disputed_matched_n_v101": evaluate_e2_5a_discriminators_on_lines(
                v1_disp_n, alphabet="v101", seed=seed, n_perms=n_perms, discriminator_ids=d2e_ids
            ),
        }

        # Top-20 residual pair dispute attribution on full shared Currier slice
        zl_by_key = {(r["folio"], r["line_id"]): r for r in zl_all_recs}
        v1_by_key = {(r["folio"], r["line_id"]): r for r in v1_all_recs}
        top20_v101 = analyze_top_d2e_residual_pairs_dispute_share(
            v1_all_recs, zl_by_key, src_alphabet="v101", other_alphabet="eva", top_n_pairs=20
        )
        top20_zl = analyze_top_d2e_residual_pairs_dispute_share(
            zl_all_recs, v1_by_key, src_alphabet="eva", other_alphabet="v101", top_n_pairs=20
        )

        out[f"currier_{currier}"] = {
            "n_common_lines": part["n_common_lines"],
            "n_matched_lines": part["n_matched_lines"],
            "n_disputed_lines": part["n_disputed_lines"],
            "matched_tokens_full": part["matched_tokens"],
            "matched_n_eval": matched_n,
            "disputed_tokens_zl": part["disputed_tokens_zl"],
            "disputed_tokens_v101": part["disputed_tokens_v101"],
            "disputed_n_eval": disp_n,
            "evaluations": evals,
            "top20_residual_dispute_v101": top20_v101,
            "top20_residual_dispute_zl": top20_zl,
        }

    return out


# ---------------------------------------------------------------------------
# Track Entry Point & Raw Stdout Formatter
# ---------------------------------------------------------------------------
def run_track_e2_5a(
    *,
    seeds: Sequence[int] = E2_5_SEEDS,
    n_match: int = E2_5_N_MATCH,
    n_perms: int = E2_5_N_PERMS,
    zl_path: Path = CANONICAL_ZL_PATH,
    v101_path: Path = CANONICAL_V101_PATH,
) -> tuple[dict[str, Any], str]:
    """Execute Track E2.5A (Dual-Negative Hard Gate + v101 D2e Space-Divergence Audit)."""
    cal = calibrate_dual_negative_hard_gate(seeds=seeds, n_match=n_match, n_perms=n_perms, zl_path=zl_path)
    voy = evaluate_dual_gated_on_voynich(cal, zl_path=zl_path, v101_path=v101_path)
    v101_audit = run_v101_d2e_space_divergence_audit(
        zl_path=zl_path, v101_path=v101_path, n_match=n_match, n_perms=n_perms, seed=seeds[0]
    )

    payload = {
        "track": "E2.5A",
        "calibration": cal,
        "voynich_dual_gated": voy,
        "v101_d2e_space_divergence_audit": v101_audit,
    }

    lines_out: list[str] = [
        "========================================================================================",
        "EXPERIMENT E2.5 — TRACK E2.5A: S6 NEGATIVE CONTROL, DUAL-NEGATIVE GATE & D2e SPACE AUDIT",
        f"Seeds: {seeds[0]}..{seeds[-1]} (n={len(seeds)}) | N_match: {n_match} | N_perms: {n_perms}",
        f"Dual-Negative Hard Gate: {cal['hard_gate_rule']}",
        "========================================================================================",
        "",
        "--- 1. S6_MARKOV_AFFIX_DRIFT CALIBRATION VS VOYNICH CURRIER B (ZERO LANGUAGE) ---",
    ]
    s6_ref = cal["s6_surface_calibration"]["voynich_b_reference"]
    s6_ms = cal["s6_surface_calibration"]["s6_mean_sd"]
    lines_out.append(
        f"  -y -> qo- lift        : Voynich_B={s6_ref['y_qo_lift']:.3f}x "
        f"(P(qo|-y)={s6_ref['p_qo_given_y']*100:.2f}%) | "
        f"S6={s6_ms['y_qo_lift']['mean']:.3f}+/-{s6_ms['y_qo_lift']['sd']:.3f}x "
        f"(P(qo|-y)={s6_ms['p_qo_given_y']['mean']*100:.2f}%)"
    )
    lines_out.append(
        f"  d=1 exact repeat rate : Voynich_B={s6_ref['d1_exact_repeat_rate']*100:.3f}% | "
        f"S6={s6_ms['d1_exact_repeat_rate']['mean']*100:.3f}+/-{s6_ms['d1_exact_repeat_rate']['sd']*100:.3f}%"
    )
    lines_out.append(
        f"  d=2 exact repeat rate : Voynich_B={s6_ref['d2_exact_repeat_rate']*100:.3f}% | "
        f"S6={s6_ms['d2_exact_repeat_rate']['mean']*100:.3f}+/-{s6_ms['d2_exact_repeat_rate']['sd']*100:.3f}%"
    )
    lines_out.append(
        f"  d=2 suffix echo rate  : Voynich_B={s6_ref['d2_suffix_repeat_rate']*100:.2f}% | "
        f"S6={s6_ms['d2_suffix_repeat_rate']['mean']*100:.2f}+/-{s6_ms['d2_suffix_repeat_rate']['sd']*100:.2f}%"
    )
    lines_out.append(
        f"  Folio -y lag-1 drift r: S6_mean={cal['s6_surface_calibration']['folio_y_rate_lag1_corr_mean']:+.3f}"
    )

    lines_out.extend(
        [
            "",
            "--- 2. DUAL-NEGATIVE HARD GATE TABLE (S3_PLINY & S3_IT14 >= 0.80 | S4_FP == 0 & S6_FP == 0) ---",
            f"{'Discriminator':<38} | {'S3_Pliny':>14} | {'S3_It14':>14} | {'S4_CardFP':>12} | {'S6_MarkFP':>12} | Status",
            "-" * 130,
        ]
    )
    for did in E2_5A_DISCRIMINATOR_IDS:
        e = cal["calibration_table"][did]
        s_pl = e["schemes"]["S3_naibbe_2025_official"]
        s_it = e["schemes"]["S3_naibbe_2025_official_it14"]
        s_s4 = e["schemes"]["S4_cardan_slot_table"]
        s_s6 = e["schemes"]["S6_markov_affix_drift"]
        lines_out.append(
            f"{did:<38} | {s_pl['power']:.2f} (Z={s_pl['z_mean']:+5.1f}) | "
            f"{s_it['power']:.2f} (Z={s_it['z_mean']:+5.1f}) | "
            f"{s_s4['power']:.2f} (Z={s_s4['z_mean']:+4.1f}) | "
            f"{s_s6['power']:.2f} (Z={s_s6['z_mean']:+4.1f}) | {e['gate_status']}"
        )

    # Extra diagnostics for D2f (unmasked) and D2g (spectral decay profile)
    d2f_e = cal["calibration_table"]["D2f_Lag2_Spectral_CA3"]["schemes"]
    d2g_e = cal["calibration_table"]["D2g_SingularValue_Decay"]["schemes"]
    lines_out.extend(
        [
            "",
            "  [D2f Unmasked Full Lag-2 Diagnostic (includes w_t == w_{t+2})]:",
            f"    S3_Pliny={d2f_e['S3_naibbe_2025_official']['unmasked_full_lag2_power']:.2f} "
            f"(Z={d2f_e['S3_naibbe_2025_official']['unmasked_full_lag2_z_mean']:+.2f}) | "
            f"S3_It14={d2f_e['S3_naibbe_2025_official_it14']['unmasked_full_lag2_power']:.2f} "
            f"(Z={d2f_e['S3_naibbe_2025_official_it14']['unmasked_full_lag2_z_mean']:+.2f}) | "
            f"S4_FP={d2f_e['S4_cardan_slot_table']['unmasked_full_lag2_power']:.2f} | "
            f"S6_FP={d2f_e['S6_markov_affix_drift']['unmasked_full_lag2_power']:.2f} "
            f"(Z={d2f_e['S6_markov_affix_drift']['unmasked_full_lag2_z_mean']:+.2f})",
            "  [D2g Spectral Decay & Effective Rank Diagnostics (top-12 CA modes)]:",
        ]
    )
    for sid in ("S3_naibbe_2025_official", "S3_naibbe_2025_official_it14", "S4_cardan_slot_table", "S6_markov_affix_drift"):
        sc = d2g_e[sid]
        lines_out.append(
            f"    {sid:<30}: rank1_share={sc['rank1_share_mean']:.3f}+/-{sc['rank1_share_sd']:.3f} | "
            f"tail4_12_share={sc['tail4_12_share_mean']:.3f} | eff_rank={sc['effective_rank_mean']:.2f} | "
            f"s1..s6={sc['top12_svals_seed42'][:6]}"
        )

    lines_out.extend(
        [
            "",
            f"  QUALIFIED (Dual-Negative Gate): {cal['qualified_ids']}",
            f"  BLOCKED BY S6 (FP > 0)        : {cal['blocked_by_s6_ids']}",
            f"  DOWNGRADE E2.4 REQUIRED?      : {cal['downgrade_e2_4_required']} "
            f"(D2e_raw S6_FP={cal['d2e_raw_fp_s6']:.2f}, D2e_SymMask S6_FP={cal['d2e_symmask_fp_s6']:.2f}, "
            f"D2a_raw S6_FP={cal['d2a_raw_fp_s6']:.2f})",
        ]
    )

    if voy["evaluated_ids"]:
        lines_out.append("")
        lines_out.append("--- 3. DUAL-NEGATIVE-QUALIFIED VOYNICH EVALUATION ---")
        for sname, dmap in voy["voynich_results"].items():
            for did, vals in dmap.items():
                lines_out.append(
                    f"  {sname:<24} | {did:<38} | det={vals['detection_rate']:.2f} | "
                    f"Z={vals['z_mean']:+6.2f}+/-{vals['z_sd']:.2f} | p_seed42={vals['perm_p_str_seed42']}"
                )
    else:
        lines_out.append("")
        lines_out.append(
            "--- 3. DUAL-NEGATIVE-QUALIFIED VOYNICH EVALUATION: NONE (0/6 passed S4 & S6 Dual-Negative Gate) ---"
        )

    lines_out.extend(
        [
            "",
            "--- 4. v101 vs ZL3b-n D2e SPACE-DIVERGENCE AUDIT (EXACT 1:1 MATCHED vs SPACE-DISPUTED LINES) ---",
        ]
    )
    for currier in ("A", "B"):
        ca = v101_audit[f"currier_{currier}"]
        ev = ca["evaluations"]
        lines_out.append(
            f"  [Currier {currier}] Shared lines (len>=3)={ca['n_common_lines']} | "
            f"Exact 1:1 Matched={ca['n_matched_lines']} ({ca['matched_tokens_full']} toks, eval N={ca['matched_n_eval']}) | "
            f"Space-Disputed={ca['n_disputed_lines']} (ZL={ca['disputed_tokens_zl']}, v101={ca['disputed_tokens_v101']}, eval N={ca['disputed_n_eval']})"
        )
        for label, k_zl, k_v1 in (
            ("All lines (N=6000)      ", "all_6k_zl", "all_6k_v101"),
            (f"Exact 1:1 (N={ca['matched_n_eval']})      ", "exact_matched_6k_zl", "exact_matched_6k_v101"),
            (f"Exact 1:1 (Full={ca['matched_tokens_full']})   ", "exact_matched_full_zl", "exact_matched_full_v101"),
            (f"Disputed  (N={ca['disputed_n_eval']})      ", "space_disputed_matched_n_zl", "space_disputed_matched_n_v101"),
        ):
            rz_raw = ev[k_zl]["D2e_TokenBigram_Spectral_CA3"]
            rv_raw = ev[k_v1]["D2e_TokenBigram_Spectral_CA3"]
            rz_abl = ev[k_zl]["D2e_TokenBigram_Spectral_CA3_SymMask"]
            rv_abl = ev[k_v1]["D2e_TokenBigram_Spectral_CA3_SymMask"]
            lines_out.append(
                f"    {label} | RAW Z: ZL={rz_raw['z_score']:+6.2f} ({rz_raw['perm_p_str']}) vs "
                f"v101={rv_raw['z_score']:+6.2f} ({rv_raw['perm_p_str']}) | "
                f"SymMask Z: ZL={rz_abl['z_score']:+6.2f} vs v101={rv_abl['z_score']:+6.2f}"
            )

        t_v1 = ca["top20_residual_dispute_v101"]
        t_zl = ca["top20_residual_dispute_zl"]
        lines_out.append(
            f"    Top-20 CA Residual Pairs (v101 Currier {currier}): "
            f"{t_v1['top_pairs_disputed_line_occ']}/{t_v1['top_pairs_total_occ']} ({t_v1['top_pairs_disputed_line_pct']:.1f}%) "
            f"on disputed lines (baseline={t_v1['baseline_disputed_line_pct']:.1f}%) | "
            f"{t_v1['top_pairs_disputed_space_occ']}/{t_v1['top_pairs_total_occ']} ({t_v1['top_pairs_disputed_space_pct']:.1f}%) "
            f"directly on transcription-disputed word spaces (baseline={t_v1['baseline_disputed_space_pct']:.1f}%)"
        )
        lines_out.append(
            f"    Top-20 CA Residual Pairs (ZL3b Currier {currier}): "
            f"{t_zl['top_pairs_disputed_line_occ']}/{t_zl['top_pairs_total_occ']} ({t_zl['top_pairs_disputed_line_pct']:.1f}%) "
            f"on disputed lines (baseline={t_zl['baseline_disputed_line_pct']:.1f}%) | "
            f"{t_zl['top_pairs_disputed_space_occ']}/{t_zl['top_pairs_total_occ']} ({t_zl['top_pairs_disputed_space_pct']:.1f}%) "
            f"directly on transcription-disputed word spaces (baseline={t_zl['baseline_disputed_space_pct']:.1f}%)"
        )
        top8_str = ", ".join(
            f"{p['w_left']}|{p['w_right']}(O={p['obs']}/E={p['exp']:.1f},dispSp={p['pct_on_disputed_space']:.0f}%)"
            for p in t_v1["top_pairs"][:8]
        )
        lines_out.append(f"    v101 Currier {currier} top-8 pairs: {top8_str}")

    return payload, "\n".join(lines_out) + "\n"
