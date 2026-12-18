"""Experiment E1: Mandatory Positive-Control Calibration Runner (Pre-Cycle-25).

Executes deterministic 10-seed calibration (seed=42..51) across 5 ground-truth
schemes on authentic public-domain Latin herbal & 14th-c. Italian recipe prose
at strict sample-size parity (N_match = 6,000), plus a Voynich Currier B anchor
slice at identical N_match = 6,000.

Outputs:
  - reports/raw_stdout/e1_power_table.txt  (verbatim Detection Power Table + Naibbe audit)
  - claims/ledger.csv                      (verified claim rows with BH-FDR q-values)
  - reports/figures/e1_detection_power.png (summary heatmap)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.e1_calibration.control_texts import (
    CANONICAL_PATH,
    ControlCorpusMissingError,
    load_control_corpus,
    load_voynich_reference_lines,
)
from experiments.e1_calibration.diagnostics import (
    PARITY_5G_CALIPER,
    PARITY_5G_MIN_LEN,
    PARITY_K_ONE_EDIT,
    PARITY_N_PERMS,
    PARITY_SA_STEPS,
    build_disjoint_reference_lm,
    run_all_diagnostics,
)
from experiments.e1_calibration.schemes import (
    SchemeOutput,
    generate_s1_monoalphabetic,
    generate_s2_verbose_homophonic,
    generate_s3_naibbe,
    generate_s4_cardan_slot_table,
    generate_s5_diplomatic_latin,
)
from voynich_lab.ledger import (
    DEFAULT_LEDGER_PATH,
    DEFAULT_RAW_STDOUT_DIR,
    append_claims_batch,
    apply_bh_fdr,
    format_exact_p,
    write_stdout_artifact,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIGURES_DIR = REPO_ROOT / "reports" / "figures"
DEFAULT_SEEDS: tuple[int, ...] = tuple(range(42, 52))
DEFAULT_N_MATCH = 6000


def _power_label(power: float, *, is_negative_control: bool) -> str:
    if is_negative_control:
        if power <= 0.1:
            return "TRUE_NEGATIVE_PASS"
        return "FALSE_POSITIVE"
    if power >= 0.8:
        return "HIGH_POWER"
    if power >= 0.3:
        return "PARTIAL_POWER"
    return "ZERO_POWER"


def _mean_sd(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=float)
    valid = arr[~np.isnan(arr)]
    if len(valid) == 0:
        return float("nan"), float("nan")
    return float(np.mean(valid)), float(np.std(valid, ddof=1 if len(valid) > 1 else 0))


def run_e1_calibration(
    *,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    n_match: int = DEFAULT_N_MATCH,
    n_perms: int = PARITY_N_PERMS,
    sa_steps: int = PARITY_SA_STEPS,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    raw_stdout_dir: Path = DEFAULT_RAW_STDOUT_DIR,
    stdout_filename: str = "e1_power_table.txt",
    figure_path: Path | None = FIGURES_DIR / "e1_detection_power.png",
    write_ledger: bool = True,
    force_naibbe_proxy: bool = False,
) -> dict[str, Any]:
    """Run full E1 calibration and return structured summary + formatted table."""
    t0 = time.perf_counter()

    # 1. Load authentic public-domain controls (NEVER fabricated prose)
    pliny_lat = load_control_corpus("latin_herbal_pliny_nh20")
    celsus_lat = load_control_corpus("latin_pharma_celsus_v")
    italian_14c = load_control_corpus("italian_recipes_sec14")

    # Build STRICTLY DISJOINT blind solver reference LM:
    # Target encryption uses Pliny NH XX (tokens 0..N_match) and Italian 14c first 6,000 tokens;
    # Reference LM uses Celsus Book V (17,682 tokens) + Italian 14c tail (tokens 6,500..end) -> ZERO overlap!
    ref_tokens = list(celsus_lat.tokens) + list(italian_14c.tokens[6500:])
    ref_lm = build_disjoint_reference_lm(
        ref_tokens,
        source_description=(
            f"Disjoint Celsus V ({len(celsus_lat.tokens)} tok) + "
            f"Italian 14c tail ({len(italian_14c.tokens[6500:])} tok)"
        ),
    )

    # Combined provenance hash for E1 controls
    e1_corpus_sha = hashlib.sha256(
        f"{pliny_lat.sha256}|{celsus_lat.sha256}|{italian_14c.sha256}".encode("utf-8")
    ).hexdigest()

    # Load Voynich Currier B reference slice at identical N_match
    voy_lines, voy_sha = load_voynich_reference_lines(n_match=n_match, canonical_path=CANONICAL_PATH, currier="B")

    # Run all 5 schemes (+ Italian 14c Naibbe cross-check) across every seed
    scheme_runs: dict[str, list[dict[str, Any]]] = {}
    scheme_meta: dict[str, dict[str, Any]] = {}
    scheme_gt_lang: dict[str, bool] = {}

    for seed in seeds:
        outputs: list[SchemeOutput] = [
            generate_s1_monoalphabetic(pliny_lat.tokens, n_match=n_match, seed=seed),
            generate_s2_verbose_homophonic(pliny_lat.tokens, n_match=n_match, seed=seed),
            generate_s3_naibbe(
                pliny_lat.tokens, n_match=n_match, seed=seed, force_proxy=force_naibbe_proxy
            ),
            generate_s4_cardan_slot_table(n_match=n_match, seed=seed),
            generate_s5_diplomatic_latin(pliny_lat.tokens, n_match=n_match, seed=seed),
        ]
        # Companion 14th-c. Italian Naibbe replication at identical N_match
        it_naibbe = generate_s3_naibbe(
            italian_14c.tokens, n_match=n_match, seed=seed, force_proxy=force_naibbe_proxy
        )
        it_naibbe.scheme_id = f"{it_naibbe.scheme_id}_it14"
        outputs.append(it_naibbe)

        for out in outputs:
            assert out.n_tokens == n_match, f"Sample-size parity broken for {out.scheme_id}"
            true_dec = out.metadata.get("true_decryption_map")
            diag = run_all_diagnostics(
                out.lines,
                ref_lm,
                seed=seed,
                true_dec_map=true_dec,
                n_perms=n_perms,
                sa_steps=sa_steps,
            )
            diag["seed"] = seed
            scheme_runs.setdefault(out.scheme_id, []).append(diag)
            scheme_gt_lang[out.scheme_id] = out.ground_truth_has_language
            if out.scheme_id not in scheme_meta:
                scheme_meta[out.scheme_id] = out.metadata

    # Evaluate Voynich Currier B anchor slice across same seeds (stochastic LM sampling/perms)
    voy_runs: list[dict[str, Any]] = []
    for seed in seeds:
        vdiag = run_all_diagnostics(
            voy_lines, ref_lm, seed=seed, true_dec_map=None, n_perms=n_perms, sa_steps=sa_steps
        )
        vdiag["seed"] = seed
        voy_runs.append(vdiag)

    # Aggregate statistics & BH-FDR across the family of E1 hypothesis p-values
    ordered_schemes = list(scheme_runs.keys())
    summary_rows: list[dict[str, Any]] = []
    family_p_keys: list[tuple[str, str, float]] = []

    all_entries = [(sid, scheme_runs[sid], scheme_gt_lang[sid], False) for sid in ordered_schemes]
    all_entries.append(("REF_voynich_currier_b", voy_runs, None, True))  # type: ignore[arg-type]

    for sid, runs, gt_lang, is_ref in all_entries:
        n_s = len(runs)
        ae_mean, ae_sd = _mean_sd([r["right_cos"]["ae_right_cos"] for r in runs])
        bmin_mean, bmin_sd = _mean_sd([r["right_cos"]["blind_min_right_cos"] for r in runs])
        m_jump_mean, m_jump_sd = _mean_sd([r["edge_shift"]["m_jump_pp"] for r in runs])
        len_d_mean, len_d_sd = _mean_sd([r["edge_shift"]["len_delta_chars"] for r in runs])
        u_mean, u_sd = _mean_sd([r["u_shape"]["u_excess_bits"] for r in runs])
        gcc_mean, gcc_sd = _mean_sd([r["one_edit"]["giant_cc_frac"] for r in runs])
        mdeg_mean, mdeg_sd = _mean_sd([r["one_edit"]["mean_degree"] for r in runs])
        clust_mean, clust_sd = _mean_sd([r["one_edit"]["clustering_coeff"] for r in runs])
        or_mean, or_sd = _mean_sd([r["five_g_kn"]["mh_or"] for r in runs])
        z5g_mean, z5g_sd = _mean_sd([r["five_g_kn"]["cmh_z"] for r in runs])
        hit_mean, hit_sd = _mean_sd([r["blind_solver"]["blind_hit_rate"] for r in runs])
        sz_mean, sz_sd = _mean_sd([r["blind_solver"]["solver_z"] for r in runs])
        oracle_vals = [
            r["blind_solver"]["oracle_top15_char_acc"]
            for r in runs
            if r["blind_solver"]["oracle_top15_char_acc"] is not None
        ]
        oracle_mean = float(np.mean(oracle_vals)) if oracle_vals else None

        # Median p-value across seeds (conservative, always > 0)
        med_m_p = float(np.median([r["edge_shift"]["m_perm_p"] for r in runs]))
        med_u_p = float(np.median([r["u_shape"]["u_perm_p"] for r in runs]))
        med_5g_p = float(np.median([r["five_g_kn"]["p_val"] for r in runs]))
        med_solv_p = float(np.median([r["blind_solver"]["solver_p"] for r in runs]))

        p_ae_sep = sum(1 for r in runs if r["right_cos"]["ae_separated_lt_015"]) / n_s
        p_edge_m = sum(1 for r in runs if r["edge_shift"]["edge_m_detected"]) / n_s
        p_ushape = sum(1 for r in runs if r["u_shape"]["u_shape_detected"]) / n_s
        p_1edit_star = sum(1 for r in runs if r["one_edit"]["voynich_star_like"]) / n_s
        p_5g_lex = sum(1 for r in runs if r["five_g_kn"]["lexicon_detected"]) / n_s
        p_solver = sum(1 for r in runs if r["blind_solver"]["solver_recovered"]) / n_s

        is_neg = (gt_lang is False)
        verdict_5g = "ANCHOR_REFERENCE" if is_ref else _power_label(p_5g_lex, is_negative_control=is_neg)
        verdict_solver = "ANCHOR_REFERENCE" if is_ref else _power_label(p_solver, is_negative_control=is_neg)

        row = {
            "scheme_id": sid,
            "is_reference": is_ref,
            "ground_truth_has_language": gt_lang,
            "n_tokens": n_match,
            "n_seeds": n_s,
            "ae_right_cos_mean": ae_mean,
            "ae_right_cos_sd": ae_sd,
            "blind_min_cos_mean": bmin_mean,
            "m_jump_pp_mean": m_jump_mean,
            "m_jump_pp_sd": m_jump_sd,
            "m_perm_p_median": med_m_p,
            "len_delta_mean": len_d_mean,
            "u_excess_mean": u_mean,
            "u_excess_sd": u_sd,
            "u_perm_p_median": med_u_p,
            "giant_cc_mean": gcc_mean,
            "giant_cc_sd": gcc_sd,
            "mean_deg_mean": mdeg_mean,
            "clustering_mean": clust_mean,
            "five_g_mh_or_mean": or_mean,
            "five_g_mh_or_sd": or_sd,
            "five_g_cmh_z_mean": z5g_mean,
            "five_g_p_median": med_5g_p,
            "solver_hit_mean": hit_mean,
            "solver_hit_sd": hit_sd,
            "solver_z_mean": sz_mean,
            "solver_p_median": med_solv_p,
            "oracle_top15_acc_mean": oracle_mean,
            "power_ae_sep": p_ae_sep,
            "power_edge_m": p_edge_m,
            "power_ushape": p_ushape,
            "power_1edit_star": p_1edit_star,
            "power_5g_kn": p_5g_lex,
            "power_solver": p_solver,
            "verdict_5g_kn": verdict_5g,
            "verdict_solver": verdict_solver,
        }
        summary_rows.append(row)
        family_p_keys.extend(
            [
                (sid, "edge_m", med_m_p),
                (sid, "u_shape", med_u_p),
                (sid, "five_g_kn", med_5g_p),
                (sid, "blind_solver", med_solv_p),
            ]
        )

    # Apply Benjamini-Hochberg FDR across all 28 (scheme x test) p-values
    _, q_vals = apply_bh_fdr([x[2] for x in family_p_keys], alpha=0.05)
    q_lookup: dict[tuple[str, str], float] = {
        (sid, metric): qv for (sid, metric, _), qv in zip(family_p_keys, q_vals)
    }
    for row in summary_rows:
        sid = row["scheme_id"]
        row["q_bh_edge_m"] = q_lookup[(sid, "edge_m")]
        row["q_bh_u_shape"] = q_lookup[(sid, "u_shape")]
        row["q_bh_5g_kn"] = q_lookup[(sid, "five_g_kn")]
        row["q_bh_solver"] = q_lookup[(sid, "blind_solver")]

    elapsed_s = time.perf_counter() - t0

    # Format verbatim Detection Power Table artifact
    lines_out: list[str] = []
    lines_out.append("=" * 124)
    lines_out.append("EXPERIMENT E1: MANDATORY POSITIVE-CONTROL CALIBRATION — DETECTION POWER TABLE")
    lines_out.append("=" * 124)
    lines_out.append(
        f"Seeds: {seeds[0]}..{seeds[-1]} (n={len(seeds)}) | Sample-Size Parity: N_match={n_match} tokens/corpus | "
        f"1-Edit K={PARITY_K_ONE_EDIT} | 5g KN min_len={PARITY_5G_MIN_LEN}, caliper={PARITY_5G_CALIPER} | "
        f"Perms={n_perms} | SA steps={sa_steps}"
    )
    lines_out.append(
        f"Authentic Plaintext Controls: Pliny NH XX (SHA256={pliny_lat.sha256[:16]}..., N_avail={len(pliny_lat.tokens)}) | "
        f"14c Italian Recipes (SHA256={italian_14c.sha256[:16]}..., N_avail={len(italian_14c.tokens)})"
    )
    lines_out.append(f"Disjoint Solver Reference LM: {ref_lm.source_description}")
    lines_out.append(f"Voynich Anchor Slice: ZL3b-n Currier B running text (SHA256={voy_sha[:16]}..., N_match={n_match})")
    lines_out.append(f"Runtime: {elapsed_s:.2f} s | Multiple-Testing Correction: Benjamini-Hochberg FDR (m={len(family_p_keys)})")
    lines_out.append("-" * 124)
    header = (
        f"{'Scheme':<28} {'GT':<4} {'N':>5} {'a<->eCos':>9} {'-mJumpPP':>9} {'U-Ex(b)':>8} "
        f"{'1EdGCC':>7} {'5gKN_OR':>9} {'5gPwr':>6} {'SolvHit':>8} {'SlvPwr':>6} {'5g_Verdict':<18} {'Solver_Verdict':<18}"
    )
    lines_out.append(header)
    lines_out.append("-" * 124)

    for r in summary_rows:
        gt_str = "REF" if r["is_reference"] else ("POS" if r["ground_truth_has_language"] else "NEG")
        lines_out.append(
            f"{r['scheme_id']:<28} {gt_str:<4} {r['n_tokens']:>5} "
            f"{r['ae_right_cos_mean']:>9.4f} {r['m_jump_pp_mean']:>+9.2f} {r['u_excess_mean']:>+8.3f} "
            f"{r['giant_cc_mean']:>7.3f} {r['five_g_mh_or_mean']:>9.2f} {r['power_5g_kn']:>6.2f} "
            f"{100.0*r['solver_hit_mean']:>7.1f}% {r['power_solver']:>6.2f} "
            f"{r['verdict_5g_kn']:<18} {r['verdict_solver']:<18}"
        )

    lines_out.append("-" * 124)
    lines_out.append("DETAILED METRICS (MEAN +/- SD ACROSS 10 SEEDS) & BH-FDR q-VALUES:")
    for r in summary_rows:
        _, p5g_s = format_exact_p(r["five_g_p_median"], floor_n=n_perms)
        _, pslv_s = format_exact_p(r["solver_p_median"], floor_n=200)
        _, pm_s = format_exact_p(r["m_perm_p_median"], floor_n=n_perms)
        _, pu_s = format_exact_p(r["u_perm_p_median"], floor_n=n_perms)
        oracle_note = (
            f" | OracleTop15CharAcc={100.0*r['oracle_top15_acc_mean']:.1f}%"
            if r["oracle_top15_acc_mean"] is not None
            else ""
        )
        lines_out.append(
            f"  [{r['scheme_id']}] a<->e={r['ae_right_cos_mean']:.4f}+/-{r['ae_right_cos_sd']:.4f} "
            f"(blindMin={r['blind_min_cos_mean']:.4f}) | "
            f"-mJump={r['m_jump_pp_mean']:+.2f}+/-{r['m_jump_pp_sd']:.2f}pp ({pm_s}, q={r['q_bh_edge_m']:.4g}) | "
            f"LenDelta={r['len_delta_mean']:+.3f}ch | "
            f"U-Ex={r['u_excess_mean']:+.3f}+/-{r['u_excess_sd']:.3f}b ({pu_s}, q={r['q_bh_u_shape']:.4g}) | "
            f"1Ed: GCC={r['giant_cc_mean']:.3f}, MeanDeg={r['mean_deg_mean']:.2f}, Clust={r['clustering_mean']:.3f} | "
            f"5gKN: OR={r['five_g_mh_or_mean']:.2f}+/-{r['five_g_mh_or_sd']:.2f}, Z={r['five_g_cmh_z_mean']:+.2f} "
            f"({p5g_s}, q={r['q_bh_5g_kn']:.4g}) | "
            f"Solver: Hit={100.0*r['solver_hit_mean']:.1f}+/-{100.0*r['solver_hit_sd']:.1f}%, Z={r['solver_z_mean']:+.2f} "
            f"({pslv_s}, q={r['q_bh_solver']:.4g}){oracle_note}"
        )

    # Document exact Naibbe rules implemented vs published paper specification
    naibbe_key = next((k for k in scheme_meta if k.startswith("S3_naibbe")), None)
    if naibbe_key is not None:
        lines_out.append("-" * 124)
        lines_out.append(f"NAIBBE SPECIFICATION AUDIT ({naibbe_key}):")
        for mk, mv in scheme_meta[naibbe_key].items():
            lines_out.append(f"  {mk}: {mv}")
    lines_out.append("=" * 124)

    report_text = "\n".join(lines_out) + "\n"
    artifact_path = write_stdout_artifact(stdout_filename, report_text, raw_stdout_dir=raw_stdout_dir)

    # Append verified rows to claims/ledger.csv
    claim_rows: list[dict[str, object]] = []
    seed_range_str = f"{seeds[0]}..{seeds[-1]}"
    script_rel = "experiments/e1_calibration/run_e1.py"
    for idx, r in enumerate(summary_rows, start=1):
        sid = r["scheme_id"]
        c_sha = voy_sha if r["is_reference"] else e1_corpus_sha
        _, p5g_str = format_exact_p(r["five_g_p_median"], floor_n=n_perms)
        _, pslv_str = format_exact_p(r["solver_p_median"], floor_n=200)
        _, pm_str = format_exact_p(r["m_perm_p_median"], floor_n=n_perms)
        _, pu_str = format_exact_p(r["u_perm_p_median"], floor_n=n_perms)

        claim_rows.extend(
            [
                {
                    "claim_id": f"E1_{idx:02d}_AE_COS",
                    "experiment": f"E1:{sid}",
                    "metric_name": "ae_right_cos_mean",
                    "value": f"{r['ae_right_cos_mean']:.4f}",
                    "ci_or_p": f"SD={r['ae_right_cos_sd']:.4f}; N={r['n_tokens']}; power_lt015={r['power_ae_sep']:.2f}",
                    "q_bh_fdr": "NA",
                    "script_path": script_rel,
                    "seed": seed_range_str,
                    "raw_stdout_path": artifact_path,
                    "corpus_sha256": c_sha,
                },
                {
                    "claim_id": f"E1_{idx:02d}_EDGE_M",
                    "experiment": f"E1:{sid}",
                    "metric_name": "edge_m_jump_pp_mean",
                    "value": f"{r['m_jump_pp_mean']:+.2f}",
                    "ci_or_p": f"SD={r['m_jump_pp_sd']:.2f}; {pm_str}; power={r['power_edge_m']:.2f}",
                    "q_bh_fdr": f"{r['q_bh_edge_m']:.4g}",
                    "script_path": script_rel,
                    "seed": seed_range_str,
                    "raw_stdout_path": artifact_path,
                    "corpus_sha256": c_sha,
                },
                {
                    "claim_id": f"E1_{idx:02d}_USHAPE",
                    "experiment": f"E1:{sid}",
                    "metric_name": "u_shape_excess_bits_mean",
                    "value": f"{r['u_excess_mean']:+.3f}",
                    "ci_or_p": f"SD={r['u_excess_sd']:.3f}; {pu_str}; power={r['power_ushape']:.2f}",
                    "q_bh_fdr": f"{r['q_bh_u_shape']:.4g}",
                    "script_path": script_rel,
                    "seed": seed_range_str,
                    "raw_stdout_path": artifact_path,
                    "corpus_sha256": c_sha,
                },
                {
                    "claim_id": f"E1_{idx:02d}_1EDIT_GCC",
                    "experiment": f"E1:{sid}",
                    "metric_name": "one_edit_giant_cc_mean",
                    "value": f"{r['giant_cc_mean']:.3f}",
                    "ci_or_p": f"SD={r['giant_cc_sd']:.3f}; MeanDeg={r['mean_deg_mean']:.2f}; Clust={r['clustering_mean']:.3f}; K={PARITY_K_ONE_EDIT}",
                    "q_bh_fdr": "NA",
                    "script_path": script_rel,
                    "seed": seed_range_str,
                    "raw_stdout_path": artifact_path,
                    "corpus_sha256": c_sha,
                },
                {
                    "claim_id": f"E1_{idx:02d}_5GKN_OR",
                    "experiment": f"E1:{sid}",
                    "metric_name": "five_g_kn_mh_or_mean",
                    "value": f"{r['five_g_mh_or_mean']:.2f}",
                    "ci_or_p": f"SD={r['five_g_mh_or_sd']:.2f}; Z={r['five_g_cmh_z_mean']:+.2f}; {p5g_str}; power={r['power_5g_kn']:.2f}; {r['verdict_5g_kn']}",
                    "q_bh_fdr": f"{r['q_bh_5g_kn']:.4g}",
                    "script_path": script_rel,
                    "seed": seed_range_str,
                    "raw_stdout_path": artifact_path,
                    "corpus_sha256": c_sha,
                },
                {
                    "claim_id": f"E1_{idx:02d}_SOLVER_HIT",
                    "experiment": f"E1:{sid}",
                    "metric_name": "blind_solver_hit_rate_mean",
                    "value": f"{r['solver_hit_mean']:.4f}",
                    "ci_or_p": f"SD={r['solver_hit_sd']:.4f}; Z={r['solver_z_mean']:+.2f}; {pslv_str}; power={r['power_solver']:.2f}; {r['verdict_solver']}",
                    "q_bh_fdr": f"{r['q_bh_solver']:.4g}",
                    "script_path": script_rel,
                    "seed": seed_range_str,
                    "raw_stdout_path": artifact_path,
                    "corpus_sha256": c_sha,
                },
            ]
        )

    if write_ledger:
        append_claims_batch(claim_rows, ledger_path=ledger_path, raw_stdout_dir=raw_stdout_dir)

    if figure_path is not None:
        _plot_detection_power_heatmap(summary_rows, figure_path)

    return {
        "summary_rows": summary_rows,
        "scheme_meta": scheme_meta,
        "report_text": report_text,
        "artifact_path": artifact_path,
        "claims_logged": len(claim_rows) if write_ledger else 0,
        "elapsed_s": elapsed_s,
    }


def _plot_detection_power_heatmap(summary_rows: list[dict[str, Any]], out_path: Path) -> None:
    """Save clean publication-grade Detection Power heatmap for E1 controls."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [r["scheme_id"] for r in summary_rows]
    cols = ["a<->e Sep", "-m Edge", "U-Shape", "1-Edit Star", "5g KN Lex", "Blind Solver"]
    mat = np.array(
        [
            [
                r["power_ae_sep"],
                r["power_edge_m"],
                r["power_ushape"],
                r["power_1edit_star"],
                r["power_5g_kn"],
                r["power_solver"],
            ]
            for r in summary_rows
        ],
        dtype=float,
    )

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160)
    im = ax.imshow(mat, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, fontsize=9, fontweight="bold")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_title("Experiment E1: Detection Power Across 10 Seeds (N_match = 6,000)", fontsize=11, pad=10)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_col = "black" if val >= 0.6 else "white"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_col, fontsize=8.5, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.set_label("Detection Rate (fraction of 10 seeds)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment E1 Positive-Control Calibration")
    parser.add_argument("--n-match", type=int, default=DEFAULT_N_MATCH)
    parser.add_argument("--num-seeds", type=int, default=10)
    parser.add_argument("--start-seed", type=int, default=42)
    args = parser.parse_args()

    seeds = tuple(range(args.start_seed, args.start_seed + args.num_seeds))
    try:
        res = run_e1_calibration(seeds=seeds, n_match=args.n_match)
    except ControlCorpusMissingError as exc:
        msg = f"STATUS: manual_control_required\nERROR: {exc}\n"
        print(msg)
        write_stdout_artifact("e1_power_table.txt", msg)
        raise SystemExit(2) from exc

    print(res["report_text"])
    print(f"Saved raw stdout -> {res['artifact_path']}")
    print(f"Appended {res['claims_logged']} verified rows -> {DEFAULT_LEDGER_PATH}")


if __name__ == "__main__":
    main()
