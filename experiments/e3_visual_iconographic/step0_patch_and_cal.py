"""Step 0 — Mandatory E2.5 Consistency & Terminology Patch + 50-Seed Clopper-Pearson Calibration
+ Independent Historical Glossolalia Control (Sloane MS 3188, John Dee's Enochian).

Resolves:
  1. S6 Guard Self-Contradiction: D2e_TokenBigram_Spectral_CA3_SymMask recorded
     S6_mean_Z = +1.51 +/- 0.59 (violating |S6_mean_Z| < 1.0). Downgrades
     E2_5A_04_QUALIFIED_D2E_SYMMASK -> GATE_BLOCKED_BY_GUARD (UNVERIFIED_POWER) and
     records cleanly that 0/14 tested general statistical discriminators pass the strict
     Dual-Negative Guard.
  2. Physical-Leaf (physical_leaf_id) vs Page Terminology verification across H1..H5
     (H4 = 26 pages / 7 physical leaves f67..f73; H5 = 7 pages / 4 leaves f41, f48, f57, f66;
     H3_A = 2 pages / 1 leaf f58 [3-star recipe format $I=S]; H3_B = 28 pages / 14 leaves).
  3. 50-Seed Clopper-Pearson FP Calibration (seeds 42..91, N_match=6,000, N_perms=1,000):
     requires exact one-sided 95% Clopper-Pearson FP_upper95 <= 0.10 (0/50 -> 5.8%, 1/50 -> 9.1%)
     AND |S6_mean_Z| < 1.0, reporting two-sided 95% CIs alongside.
  4. Alphabet-Agnostic Historical Negative Control (Sloane MS 3188 Enochian):
     evaluates D2e_raw, blindMin right-context cosine, 1-Edit GCC, and 5g KN 3-way split
     at exact matched N = min(6000, N_sloane) against Voynich, S3 Naibbe, S4 Cardan, and S6 Markov.
"""

from __future__ import annotations

import csv
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import binom

from experiments.e1_calibration.control_texts import load_control_corpus
from experiments.e1_calibration.schemes import (
    generate_s3_naibbe,
    generate_s4_cardan_slot_table,
)
from experiments.e2_5_hardening.s6_generator import generate_s6_markov_affix_drift
from experiments.e2_5_hardening.track_e2_5a_s6_and_d2e import evaluate_e2_5a_discriminators_on_lines
from experiments.e2_decisive_controls.common import (
    CANONICAL_ZL_PATH,
    diag_5g_kn_glyphs,
    diag_one_edit_glyphs,
    diag_right_context_glyphs,
    extract_clean_running_lines,
    load_canonical,
    mean_sd,
    slice_exact_n_lines,
)
from experiments.e3_visual_iconographic import (
    CP_UPPER95_MAX,
    E3_N_MATCH,
    E3_N_PERMS,
    E3_SEEDS_10,
    E3_SEEDS_50,
    MANIFEST_PATH,
    S6_MEAN_Z_MAX,
    SLOANE_MS3188_PATH,
)
from voynich_lab.corpus import summarize_hands_pages_and_leaves


def clopper_pearson_bounds(k: int, n: int, alpha: float = 0.05) -> dict[str, float]:
    """Compute exact Clopper-Pearson one-sided (1-alpha) upper bound and two-sided (1-alpha) CI.

    Independent engineering-calc-verification invariant:
      For k < n, P(Binom(n, upper95_onesided) <= k) == alpha (within 1e-10).
    """
    if n <= 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial parameters k={k}, n={n}")
    rate = k / n
    upper_onesided = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))
    lo_twosided = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi_twosided = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))

    # Independent binomial CDF sanity check (engineering-calc-verification rule)
    if k < n:
        cdf_check = float(binom.cdf(k, n, upper_onesided))
        assert abs(cdf_check - alpha) < 1e-9, (
            f"Clopper-Pearson invariant failed: binom.cdf({k}, {n}, {upper_onesided})={cdf_check} != {alpha}"
        )
    assert 0.0 <= lo_twosided <= rate <= upper_onesided <= hi_twosided <= 1.0
    return {
        "k": int(k),
        "n": int(n),
        "rate": float(rate),
        "upper95_onesided": upper_onesided,
        "ci95_twosided_lo": lo_twosided,
        "ci95_twosided_hi": hi_twosided,
    }


def load_sloane_ms3188_lines(path: Path = SLOANE_MS3188_PATH, min_line_len: int = 3) -> dict[str, Any]:
    """Load intact alphabetic lines from British Library Sloane MS 3188 (John Dee Enochian CSV)."""
    if not path.exists():
        return {"available": False, "status": "manual_control_required", "lines": [], "n_tokens": 0}
    all_lines: list[list[str]] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        _hdr = next(reader, None)
        for row in reader:
            words = [re.sub(r"[^a-z]", "", c.strip().lower()) for c in row[2:]]
            words = [w for w in words if w]
            if len(words) >= min_line_len:
                all_lines.append(words)
    n_tok = sum(len(l) for l in all_lines)
    return {
        "available": True,
        "status": "downloaded",
        "path": str(path),
        "n_lines": len(all_lines),
        "n_tokens": n_tok,
        "unique_types": len({w for l in all_lines for w in l}),
        "lines": all_lines,
    }


def _cal50_seed_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    seed, n_match, n_perms, disc_ids, zl_path_str = args
    zl_p = Path(zl_path_str)
    s4 = generate_s4_cardan_slot_table(n_match=n_match, seed=seed)
    s6 = generate_s6_markov_affix_drift(n_match=n_match, seed=seed, zl_path=zl_p)
    assert s4.n_tokens == n_match and s6.n_tokens == n_match
    assert s6.ground_truth_has_language is False
    return {
        "seed": seed,
        "S4_cardan_slot_table": evaluate_e2_5a_discriminators_on_lines(
            s4.lines, alphabet="eva", seed=seed, n_perms=n_perms, discriminator_ids=disc_ids
        ),
        "S6_markov_affix_drift": evaluate_e2_5a_discriminators_on_lines(
            s6.lines, alphabet="eva", seed=seed, n_perms=n_perms, discriminator_ids=disc_ids
        ),
    }


def run_50seed_negative_calibration(
    *,
    seeds: Sequence[int] = E3_SEEDS_50,
    n_match: int = E3_N_MATCH,
    n_perms: int = E3_N_PERMS,
    zl_path: Path = CANONICAL_ZL_PATH,
) -> dict[str, Any]:
    """Run 50-seed (42..91) negative-control FP & mean-Z guard calibration on S4 and S6."""
    disc_ids = (
        "D2e_TokenBigram_Spectral_CA3_SymMask",
        "D2e_TokenBigram_Spectral_CA3",
        "D2a_SlotNorm_Bigram_MI_SymMask",
    )
    worker_args = [(s, n_match, n_perms, disc_ids, str(zl_path)) for s in seeds]
    if len(seeds) >= 4:
        max_w = min(len(seeds), max(1, (os.cpu_count() or 2) - 1), 8)
        with ProcessPoolExecutor(max_workers=max_w) as pool:
            outputs = list(pool.map(_cal50_seed_worker, worker_args))
    else:
        outputs = [_cal50_seed_worker(a) for a in worker_args]

    # Reference Clopper-Pearson benchmarks for transparency
    cp_benchmarks = {
        "k0_n10": clopper_pearson_bounds(0, 10),
        "k0_n50": clopper_pearson_bounds(0, 50),
        "k1_n50": clopper_pearson_bounds(1, 50),
    }

    summary: dict[str, Any] = {}
    strict_survivors: list[str] = []
    for did in disc_ids:
        entry: dict[str, Any] = {"id": did, "schemes": {}}
        for sid in ("S4_cardan_slot_table", "S6_markov_affix_drift"):
            runs = [o[sid][did] for o in outputs]
            zs = [float(r["z_score"]) for r in runs]
            ps = [float(r["perm_p"]) for r in runs]
            k_fp = sum(1 for r in runs if r["detected"])
            cp = clopper_pearson_bounds(k_fp, len(runs), alpha=0.05)
            z_mu, z_sd = mean_sd(zs)
            entry["schemes"][sid] = {
                "fp_count": k_fp,
                "n_seeds": len(runs),
                "fp_rate": cp["rate"],
                "fp_upper95_onesided": cp["upper95_onesided"],
                "fp_ci95_twosided": [cp["ci95_twosided_lo"], cp["ci95_twosided_hi"]],
                "z_mean": z_mu,
                "z_sd": z_sd,
                "z_min": float(min(zs)),
                "z_max": float(max(zs)),
                "perm_p_median": float(np.median(ps)),
                "passes_cp_upper95_le_010": bool(cp["upper95_onesided"] <= CP_UPPER95_MAX),
                "passes_abs_mean_z_lt_1": bool(abs(z_mu) < S6_MEAN_Z_MAX),
            }
        s4_ok = entry["schemes"]["S4_cardan_slot_table"]["passes_cp_upper95_le_010"] and entry["schemes"]["S4_cardan_slot_table"]["passes_abs_mean_z_lt_1"]
        s6_fp_ok = entry["schemes"]["S6_markov_affix_drift"]["passes_cp_upper95_le_010"]
        s6_z_ok = entry["schemes"]["S6_markov_affix_drift"]["passes_abs_mean_z_lt_1"]
        passes_strict_guard = bool(s4_ok and s6_fp_ok and s6_z_ok)
        if passes_strict_guard:
            verdict = "PASS_STRICT_50SEED_GUARD"
            strict_survivors.append(did)
        elif not s6_fp_ok:
            verdict = "GATE_BLOCKED_BY_S6_FP (UNVERIFIED_POWER)"
        else:
            verdict = "GATE_BLOCKED_BY_GUARD (UNVERIFIED_POWER)"
        entry["passes_strict_guard"] = passes_strict_guard
        entry["verdict"] = verdict
        summary[did] = entry

    return {
        "n_seeds": len(seeds),
        "seeds": [int(seeds[0]), int(seeds[-1])],
        "n_match": n_match,
        "n_perms": n_perms,
        "guard_rule": f"FP_upper95_onesided <= {CP_UPPER95_MAX:.2f} AND |mean_Z| < {S6_MEAN_Z_MAX:.1f} on BOTH S4 and S6",
        "clopper_pearson_benchmarks": cp_benchmarks,
        "discriminators": summary,
        "strict_guard_survivors": strict_survivors,
        "strict_survivors_ratio_of_14": f"{len(strict_survivors)}/14",
    }


def _eval_alphabet_agnostic_suite(
    lines: Sequence[Sequence[str]],
    *,
    seed: int,
    n_perms: int,
    k_graph: int = 350,
) -> dict[str, Any]:
    """Evaluate strictly alphabet-agnostic metrics (D2e_raw, blindMin right-cos, 1-Edit GCC, 5g KN 3-way)."""
    words = [w for l in lines for w in l]
    d2e_res = evaluate_e2_5a_discriminators_on_lines(
        lines,
        alphabet="eva",
        seed=seed,
        n_perms=n_perms,
        discriminator_ids=("D2e_TokenBigram_Spectral_CA3",),
    )["D2e_TokenBigram_Spectral_CA3"]
    rc = diag_right_context_glyphs(words, alphabet="eva", top_k=15, run_perm_null=True, seed=seed, n_perms=min(n_perms, 400))
    g1 = diag_one_edit_glyphs(words, alphabet="eva", top_k=min(k_graph, len(set(words))))
    kn = diag_5g_kn_glyphs(lines, alphabet="eva", min_len=5, seed=seed)
    return {
        "n_tokens": len(words),
        "n_lines": len(lines),
        "unique_types": len(set(words)),
        "d2e_raw_z": float(d2e_res["z_score"]),
        "d2e_raw_excess": float(d2e_res["excess"]),
        "d2e_raw_perm_p": float(d2e_res["perm_p"]),
        "d2e_raw_perm_p_str": str(d2e_res["perm_p_str"]),
        "d2e_raw_detected": bool(d2e_res["detected"]),
        "blind_min_right_cos": float(rc["blind_min_right_cos"]),
        "blind_min_pair": str(rc["blind_min_pair"]),
        "blind_min_null_mean": float(rc.get("null_min_right_cos_mean", float("nan"))),
        "blind_min_z": float(rc.get("blind_min_z", float("nan"))),
        "blind_min_perm_p": float(rc.get("blind_min_perm_p", 1.0)),
        "one_edit_gcc": float(g1["giant_cc_frac"]),
        "one_edit_mean_deg": float(g1["mean_degree"]),
        "one_edit_clustering": float(g1["clustering_coeff"]),
        "five_g_kn_or": float(kn["mh_or"]),
        "five_g_kn_z": float(kn["cmh_z"]),
        "five_g_kn_p": float(kn["p_val"]),
    }


def run_sloane_ms3188_historical_control(
    *,
    seeds: Sequence[int] = E3_SEEDS_10,
    n_perms: int = E3_N_PERMS,
    zl_path: Path = CANONICAL_ZL_PATH,
    sloane_path: Path = SLOANE_MS3188_PATH,
) -> dict[str, Any]:
    """Alphabet-agnostic evaluation of Sloane MS 3188 vs Voynich, S3 Naibbe, S4 Cardan, S6 Markov at matched N."""
    sloane = load_sloane_ms3188_lines(sloane_path, min_line_len=3)
    if not sloane["available"]:
        return {
            "status": "manual_control_required",
            "reason": "Sloane MS 3188 CSV not found locally",
        }

    n_match = min(E3_N_MATCH, int(sloane["n_tokens"]))
    sloane_lines = slice_exact_n_lines([{"tokens": l} for l in sloane["lines"]], n_match)

    zl = load_canonical(zl_path)
    voy_b_lines = slice_exact_n_lines(extract_clean_running_lines(zl, currier="B", min_line_len=3), n_match)
    voy_a_lines = slice_exact_n_lines(extract_clean_running_lines(zl, currier="A", min_line_len=3), n_match)
    pliny_lat = load_control_corpus("latin_herbal_pliny_nh20")

    # Deterministic corpora (evaluated at seed=42)
    sloane_eval = _eval_alphabet_agnostic_suite(sloane_lines, seed=int(seeds[0]), n_perms=n_perms)
    voy_b_eval = _eval_alphabet_agnostic_suite(voy_b_lines, seed=int(seeds[0]), n_perms=n_perms)
    voy_a_eval = _eval_alphabet_agnostic_suite(voy_a_lines, seed=int(seeds[0]), n_perms=n_perms)

    # Stochastic controls (averaged over 10 seeds 42..51 at identical matched N)
    stoch_summary: dict[str, dict[str, Any]] = {}
    for sname, gen_fn in (
        ("S3_naibbe_pliny", lambda s: generate_s3_naibbe(pliny_lat.tokens, n_match=n_match, seed=s).lines),
        ("S4_cardan_slot_table", lambda s: generate_s4_cardan_slot_table(n_match=n_match, seed=s).lines),
        ("S6_markov_affix_drift", lambda s: generate_s6_markov_affix_drift(n_match=n_match, seed=s, zl_path=zl_path).lines),
    ):
        runs = [_eval_alphabet_agnostic_suite(gen_fn(s), seed=s, n_perms=min(n_perms, 500)) for s in seeds]
        d2e_mu, d2e_sd = mean_sd([r["d2e_raw_z"] for r in runs])
        bm_mu, bm_sd = mean_sd([r["blind_min_right_cos"] for r in runs])
        gcc_mu, gcc_sd = mean_sd([r["one_edit_gcc"] for r in runs])
        kn_mu, kn_sd = mean_sd([r["five_g_kn_or"] for r in runs if math.isfinite(r["five_g_kn_or"])])
        stoch_summary[sname] = {
            "n_tokens": n_match,
            "n_seeds": len(runs),
            "d2e_raw_z_mean": d2e_mu,
            "d2e_raw_z_sd": d2e_sd,
            "d2e_raw_detect_rate": float(sum(1 for r in runs if r["d2e_raw_detected"]) / len(runs)),
            "blind_min_right_cos_mean": bm_mu,
            "blind_min_right_cos_sd": bm_sd,
            "one_edit_gcc_mean": gcc_mu,
            "one_edit_gcc_sd": gcc_sd,
            "five_g_kn_or_mean": kn_mu,
            "five_g_kn_or_sd": kn_sd,
        }

    return {
        "status": "evaluated",
        "source_note": "Alphabet-agnostic evaluation (D2e_raw, blindMin, 1-Edit GCC, 5g KN 3-way); EVA (-y, q-) masking intentionally excluded for Enochian.",
        "n_match": n_match,
        "sloane_raw_total_tokens": int(sloane["n_tokens"]),
        "sloane_raw_total_lines": int(sloane["n_lines"]),
        "corpora": {
            "Sloane_MS3188_Enochian": sloane_eval,
            "Voynich_ZL_CurrierB": voy_b_eval,
            "Voynich_ZL_CurrierA": voy_a_eval,
        },
        "stochastic_controls": stoch_summary,
    }


def run_step0_and_cal(
    *,
    seeds_50: Sequence[int] = E3_SEEDS_50,
    seeds_10: Sequence[int] = E3_SEEDS_10,
    n_match: int = E3_N_MATCH,
    n_perms: int = E3_N_PERMS,
    zl_path: Path = CANONICAL_ZL_PATH,
) -> tuple[dict[str, Any], str]:
    """Execute Step 0 consistency patch checks, leaf terminology audit, 50-seed calibration, and Sloane MS 3188."""
    zl = load_canonical(zl_path)
    hand_leaf_summary = summarize_hands_pages_and_leaves(zl, running_text_only=False, exclude_illegible=False)
    hand_leaf_running = summarize_hands_pages_and_leaves(zl, running_text_only=True, exclude_illegible=True)

    # Assert exact codicological leaf ground truth required by Step 0.2
    assert hand_leaf_summary["H4"]["n_pages"] == 26 and hand_leaf_summary["H4"]["n_physical_leaves"] == 7
    assert hand_leaf_summary["H5"]["n_pages"] == 7 and hand_leaf_summary["H5"]["n_physical_leaves"] == 4
    assert hand_leaf_summary["H3_A"]["n_pages"] == 2 and hand_leaf_summary["H3_A"]["n_physical_leaves"] == 1
    assert hand_leaf_running["H3_B"]["n_pages"] == 28 and hand_leaf_running["H3_B"]["n_physical_leaves"] == 14

    cal50 = run_50seed_negative_calibration(seeds=seeds_50, n_match=n_match, n_perms=n_perms, zl_path=zl_path)
    sloane_res = run_sloane_ms3188_historical_control(seeds=seeds_10, n_perms=n_perms, zl_path=zl_path)

    # Build Step 0 consistency downgrade metadata for E2_5A_04 & E2_5A_01
    d2e_sm_50 = cal50["discriminators"]["D2e_TokenBigram_Spectral_CA3_SymMask"]["schemes"]["S6_markov_affix_drift"]
    step0_patch = {
        "downgrade_target_claim": "E2_5A_04_QUALIFIED_D2E_SYMMASK",
        "prior_status": "PROMOTED (CAVEAT_NON_YQ_MARKOV_DRIFT)",
        "new_status": "GATE_BLOCKED_BY_GUARD (UNVERIFIED_POWER)",
        "reason": (
            f"Violates |S6_mean_Z| < 1.0 guard (E2.5 10-seed S6_mean_Z=+1.51+/-0.59; "
            f"E3 50-seed S6_mean_Z={d2e_sm_50['z_mean']:+.2f}+/-{d2e_sm_50['z_sd']:.2f}, "
            f"S6_FP={d2e_sm_50['fp_count']}/{d2e_sm_50['n_seeds']}, "
            f"CP_upper95_onesided={d2e_sm_50['fp_upper95_onesided']:.4f})."
        ),
        "strict_dual_negative_survivors": cal50["strict_survivors_ratio_of_14"],
    }

    payload = {
        "track": "Step0_E3.0-Cal",
        "step0_consistency_patch": step0_patch,
        "physical_leaf_inventory_all": hand_leaf_summary,
        "physical_leaf_inventory_clean_running": hand_leaf_running,
        "f58_genre_note": "f58r/f58v (leaf_f58, H3_A, Quire 8 $Q=H) is coded $I=S (3-star recipe-format text page matching Quire 20 genre).",
        "calibration_50seed": cal50,
        "sloane_ms3188_control": sloane_res,
    }

    lines_out: list[str] = [
        "========================================================================================",
        "EXPERIMENT E3 — STEP 0 CONSISTENCY PATCH, PHYSICAL-LEAF AUDIT & 50-SEED CALIBRATION",
        f"50-Seed Calibration: seeds {seeds_50[0]}..{seeds_50[-1]} (n={len(seeds_50)}) | N_match={n_match} | N_perms={n_perms}",
        "========================================================================================",
        "",
        "--- 1. MANDATORY E2.5 S6 GUARD CONSISTENCY PATCH ---",
        f"  Target Claim : {step0_patch['downgrade_target_claim']}",
        f"  Prior Status : {step0_patch['prior_status']}",
        f"  New Status   : {step0_patch['new_status']}",
        f"  Strict Guard : {cal50['strict_survivors_ratio_of_14']} tested general statistical discriminators pass strict Dual-Negative Guard.",
        f"  Rationale    : {step0_patch['reason']}",
        "",
        "--- 2. VERIFIED PHYSICAL-LEAF (physical_leaf_id) VS PAGE INVENTORY (ZL3b-n) ---",
    ]
    for grp in ("H1", "H2", "H3", "H3_A", "H3_B", "H4", "H5", "H_@"):
        if grp in hand_leaf_summary:
            d_all = hand_leaf_summary[grp]
            d_run = hand_leaf_running.get(grp, {"n_pages": 0, "n_physical_leaves": 0, "n_tokens": 0})
            lines_out.append(
                f"  {grp:<5}: all={d_all['n_pages']:>3} pages / {d_all['n_physical_leaves']:>2} physical leaves ({d_all['n_tokens']:>5} toks) | "
                f"clean_run={d_run['n_pages']:>3} pages / {d_run['n_physical_leaves']:>2} leaves ({d_run['n_tokens']:>5} toks)"
            )
    lines_out.append(f"  Genre Note: {payload['f58_genre_note']}")
    lines_out.extend(
        [
            "",
            "--- 3. 50-SEED CLOPPER-PEARSON FP CALIBRATION (S4 CARDAN & S6 MARKOV-AFFIX-DRIFT) ---",
            f"  Clopper-Pearson Reference (1-sided 95% upper / 2-sided 95% CI): "
            f"0/10={cal50['clopper_pearson_benchmarks']['k0_n10']['upper95_onesided']*100:.1f}% "
            f"(2s {cal50['clopper_pearson_benchmarks']['k0_n10']['ci95_twosided_hi']*100:.1f}%), "
            f"0/50={cal50['clopper_pearson_benchmarks']['k0_n50']['upper95_onesided']*100:.1f}% "
            f"(2s {cal50['clopper_pearson_benchmarks']['k0_n50']['ci95_twosided_hi']*100:.1f}%), "
            f"1/50={cal50['clopper_pearson_benchmarks']['k1_n50']['upper95_onesided']*100:.1f}% "
            f"(2s {cal50['clopper_pearson_benchmarks']['k1_n50']['ci95_twosided_hi']*100:.1f}%)",
            f"  {'Discriminator':<38} | {'Scheme':<12} | {'FP':<6} | {'1s_Up95':>7} | {'2s_CI95':<15} | {'Mean_Z +/- SD':<15} | {'Verdict'}",
            "  " + "-" * 114,
        ]
    )
    for did, dinfo in cal50["discriminators"].items():
        for sid, short_s in (("S4_cardan_slot_table", "S4_Cardan"), ("S6_markov_affix_drift", "S6_Markov")):
            sc = dinfo["schemes"][sid]
            ci2 = f"[{sc['fp_ci95_twosided'][0]*100:4.1f},{sc['fp_ci95_twosided'][1]*100:4.1f}]%"
            lines_out.append(
                f"  {did:<38} | {short_s:<12} | {sc['fp_count']:>2}/{sc['n_seeds']:<2}  | {sc['fp_upper95_onesided']*100:6.2f}% | "
                f"{ci2:<15} | {sc['z_mean']:+6.2f} +/- {sc['z_sd']:4.2f} | {dinfo['verdict'] if sid == 'S6_markov_affix_drift' else ''}"
            )

    lines_out.append("")
    lines_out.append("--- 4. ALPHABET-AGNOSTIC HISTORICAL NEGATIVE CONTROL: SLOANE MS 3188 (JOHN DEE ENOCHIAN) ---")
    if sloane_res.get("status") == "evaluated":
        lines_out.append(
            f"  Matched N = {sloane_res['n_match']} tokens (Sloane raw clean lines={sloane_res['sloane_raw_total_lines']}, "
            f"tokens={sloane_res['sloane_raw_total_tokens']}; EVA -y/q- mask NOT applied to Enochian)"
        )
        lines_out.append(
            f"  {'Corpus':<26} | {'D2e_raw Z':>10} | {'blindMin Cos (pair)':<21} | {'1-Edit GCC':>10} | {'5g KN OR':>10}"
        )
        lines_out.append("  " + "-" * 88)
        for cname, cdat in sloane_res["corpora"].items():
            pair_s = f"{cdat['blind_min_right_cos']:.4f} ({cdat['blind_min_pair']})"
            lines_out.append(
                f"  {cname:<26} | {cdat['d2e_raw_z']:+10.2f} | {pair_s:<21} | {cdat['one_edit_gcc']:10.3f} | {cdat['five_g_kn_or']:10.2f}"
            )
        for sname, sdat in sloane_res["stochastic_controls"].items():
            lines_out.append(
                f"  {sname:<26} | {sdat['d2e_raw_z_mean']:+5.2f}+/-{sdat['d2e_raw_z_sd']:<3.2f} | "
                f"{sdat['blind_min_right_cos_mean']:.4f} +/- {sdat['blind_min_right_cos_sd']:.4f}   | "
                f"{sdat['one_edit_gcc_mean']:10.3f} | {sdat['five_g_kn_or_mean']:10.2f}"
            )
    else:
        lines_out.append(f"  Status: {sloane_res.get('status')} ({sloane_res.get('reason')})")

    return payload, "\n".join(lines_out) + "\n"


if __name__ == "__main__":
    p, txt = run_step0_and_cal()
    print(txt)
