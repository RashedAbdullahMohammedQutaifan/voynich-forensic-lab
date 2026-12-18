"""Experiment E3 — Agent A (The Breaker): Orchestrator for Step 0 + Tracks E3.0–E3.3.

Collects all pre-registered E3 hypotheses into a single unified Benjamini-Hochberg FDR
family via `statsmodels` (`voynich_lab.ledger.apply_bh_fdr`, alpha=0.05), writes all
raw stdout logs under `reports/raw_stdout/`, generates all 4 publication-grade 300 DPI
figures under `reports/figures/e3/`, and persists `e3_agent_a_payload.json` for independent
Phase B auditing by `e3_agent_b.py` (Agent B: The Executioner).
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.e3_visual_iconographic import (
    E3_DIR,
    E3_N_MATCH,
    E3_N_PERMS,
    E3_SEEDS_10,
    E3_SEEDS_50,
    FIGURES_E3_DIR,
    PAYLOAD_PATH,
    RAW_STDOUT_DIR,
    REPO_ROOT,
)
from experiments.e3_visual_iconographic.figures_e3 import generate_all_e3_figures
from experiments.e3_visual_iconographic.step0_patch_and_cal import run_step0_and_cal
from experiments.e3_visual_iconographic.track_e3_0_rz_codicology import run_track_e3_0
from experiments.e3_visual_iconographic.track_e3_1_blind_iconography import run_track_e3_1
from experiments.e3_visual_iconographic.track_e3_2_full_ms_ink_cv import run_track_e3_2
from experiments.e3_visual_iconographic.track_e3_3_stroke_geometry import run_track_e3_3
from voynich_lab.ledger import apply_bh_fdr, write_stdout_artifact


def _safe_p(val: Any) -> float | None:
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv):
        return None
    return min(1.0, max(1e-300, fv))


def build_unified_bh_fdr_family(
    step0: dict[str, Any],
    e3_0: dict[str, Any],
    e3_1: dict[str, Any],
    e3_2: dict[str, Any],
    e3_3: dict[str, Any],
) -> list[dict[str, Any]]:
    """Collect every inferential p-value across Experiment E3 into one unified BH-FDR family."""
    raw_entries: list[tuple[str, str, float]] = []

    def _add(test_id: str, track: str, p_val: Any) -> None:
        sp = _safe_p(p_val)
        if sp is not None:
            raw_entries.append((test_id, track, sp))

    # Step 0: Sloane MS 3188 alphabet-agnostic D2e_raw
    sl = step0.get("sloane_ms3188_control", {})
    if sl.get("status") == "evaluated":
        for cname, cdat in sl["corpora"].items():
            _add(f"STEP0_D2E_RAW_{cname}", "Step0", cdat["d2e_raw_perm_p"])

    # Track E3.0: Within-H1 external RZ shift (leaf-level KW + leaf-clustered page OLS + pairwise Ae vs A)
    for mcol, mres in e3_0["within_h1_rz"]["metrics"].items():
        if mres["role"] not in {"rz_ae_definition_check", "rz_qmod_definition_check"}:
            _add(f"E3_0_H1_LEAF_KW_{mcol}", "E3.0", mres["leaf_perm_kruskal"]["perm_p"])
            if "Ae_vs_A" in mres["leaf_pairwise"]:
                _add(f"E3_0_H1_LEAF_AE_VS_A_{mcol}", "E3.0", mres["leaf_pairwise"]["Ae_vs_A"]["perm_p"])
            if "f_p" in mres.get("page_ols_leaf_clustered", {}):
                _add(f"E3_0_H1_PGCLUS_OLS_{mcol}", "E3.0", mres["page_ols_leaf_clustered"]["f_p"])

    # Track E3.0: Pure codicological LOPO paired MSE gain (same leaf vs conjugate bifolio)
    for feat, lf in e3_0["physical_unit_keyblock"]["lopo_full_manuscript"].items():
        _add(f"E3_0_LOPO_LEAF_VS_BIF_{feat}", "E3.0", lf["paired_mse_leaf_vs_conjugate_bifolio"]["perm_p"])
        _add(f"E3_0_LOPO_BIF_VS_QUIRE_{feat}", "E3.0", lf["paired_mse_conjugate_bifolio_vs_other_quire"]["perm_p"])

    # Track E3.0: Confirmatory REG_02B 50/50 holdout + f58 vs H3_B
    sp = e3_0["reg02b_confirmatory_and_h3"]["currier_b_50_50_holdout"]
    for k in ("discovery_zl", "confirmatory_zl", "discovery_v101", "confirmatory_v101"):
        _add(f"E3_0_REG02B_CURB_{k}", "E3.0", sp[k]["perm_p_onesided_shorten"])
    h3m = e3_0["reg02b_confirmatory_and_h3"]["h3_f58_vs_h3b"]["matched_lines"]
    for k in ("H3_A_f58_zl", "H3_B_zl", "H3_A_f58_v101", "H3_B_v101"):
        _add(f"E3_0_REG02B_H3_MATCHED_{k}", "E3.0", h3m[k]["perm_p_onesided_shorten"])

    # Track E3.1: Zodiac @Lz vs @Cc global tests + LOPLO + LOSO + Bio/Pharma
    for sname in ("ZL_Lz", "ZL_Cc_control", "v101_Lz", "v101_Cc_control"):
        zr = e3_1["zodiac_lz_vs_cc"][sname]
        for mk in ("a_over_ae", "ed_ratio", "ot_over_otok"):
            _add(f"E3_1_ZODIAC_RING_{sname}_{mk}", "E3.1", zr["metrics"][mk]["ring_perm_p"])
            _add(f"E3_1_ZODIAC_LEAF4_{sname}_{mk}", "E3.1", zr["metrics"][mk]["exact_leaf_p"])
        _add(f"E3_1_ZODIAC_LOPLO_{sname}", "E3.1", zr["loplo_centroid_perm"]["perm_p"])
        _add(f"E3_1_ZODIAC_LOSO_{sname}", "E3.1", zr["loso_centroid_perm"]["perm_p"])
    for k, bp in e3_1["bio_and_pharma_labels"].items():
        _add(f"E3_1_LOPLO_{k}", "E3.1", bp["loplo_perm_p"])
        for mk in ("a_over_ae", "ed_ratio", "mean_len"):
            if "perm_p" in bp["paired_leaf_tests"][mk]:
                _add(f"E3_1_PAIRED_{k}_{mk}", "E3.1", bp["paired_leaf_tests"][mk]["perm_p"])
    _add("E3_1_BIO_LN_POOL_COLOR_LEAF", "E3.1", e3_1["bio_ln_pool_color_leaf_test"]["exact_leaf_p"])

    # Track E3.2: Physical REG_02B + v101 disputed spaces + D2e_SymMask matched gaps
    m1 = e3_2["measurement_1_physical_reg02b"]
    for sk in ("Currier_B_E1", "Currier_B_E2", "Currier_A_E1", "Currier_A_E2", "H3_A_f58_E1", "H3_B_E1", "Latin_Control_E1", "Latin_Control_E2"):
        if m1[sk]["n_lines"] >= 3:
            _add(f"E3_2_PHYS_REG02B_{sk}", "E3.2", m1[sk]["perm_p_onesided_shorten"])
    for sk in ("Currier_B_Aligned", "Currier_A_Aligned", "H3_A_f58_Aligned", "H3_B_Aligned"):
        if m1.get("text_verified_aligned", {}).get(sk, {}).get("n_lines", 0) >= 3:
            _add(f"E3_2_PHYS_REG02B_{sk}", "E3.2", m1["text_verified_aligned"][sk]["perm_p_onesided_shorten"])
    m2 = e3_2["measurement_2_v101_disputed_spaces"]
    if m2["n_v101_disputed_boundaries"] >= 3:
        _add("E3_2_V101_DISP_VS_CONSENSUS", "E3.2", m2["mwu_disputed_vs_consensus_p"])
        _add("E3_2_V101_DISP_VS_INTRAWORD", "E3.2", m2["mwu_disputed_vs_intraword_p"])
    m3 = e3_2["measurement_3_d2e_symmask_matched_gaps"]
    if m3["extractor_1"]["n_top_occ"] >= 3:
        _add("E3_2_D2E_MATCHED_GAPS_E1", "E3.2", m3["extractor_1"]["perm_p"])
    if m3["extractor_2"]["n_top_occ"] >= 3:
        _add("E3_2_D2E_MATCHED_GAPS_E2", "E3.2", m3["extractor_2"]["perm_p"])

    # Track E3.3: Line-final -m/-p flourish + a/e geometry + sub-EVA Hand vs Currier/RZ LOPLO
    fl = e3_3["line_final_m_flourish_audit"]
    for col in ("tail_vert_extent", "tail_lower_ink", "tail_upper_ink", "tail_ink_density", "tok_width_norm", "tok_width_per_eva_char"):
        if fl["final_m_vs_final_nonm_zl"][col]["n_a"] >= 3:
            _add(f"E3_3_FIN_M_VS_NONM_ZL_{col}", "E3.3", fl["final_m_vs_final_nonm_zl"][col]["perm_p"])
        if fl["final_p_vs_final_nonp_v101"][col]["n_a"] >= 3:
            _add(f"E3_3_FIN_P_VS_NONP_V101_{col}", "E3.3", fl["final_p_vs_final_nonp_v101"][col]["perm_p"])
    for col in ("tok_width_per_eva_char", "tok_width_per_v101_glyph", "tok_vert_extent", "tok_ink_density", "tok_loops"):
        _add(f"E3_3_AE_ZL_{col}", "E3.3", e3_3["ae_visual_stroke_geometry"]["zl_a_vs_e"][col]["perm_p"])
        _add(f"E3_3_AC_V101_{col}", "E3.3", e3_3["ae_visual_stroke_geometry"]["v101_a_vs_c"][col]["perm_p"])
    for col, info in e3_3["sub_eva_hand_vs_rz_ols"].items():
        _add(f"E3_3_RESID_HAND_OLS_{col}", "E3.3", info["resid_hand_f_p"])
        _add(f"E3_3_RESID_CURRIER_OLS_{col}", "E3.3", info["resid_currier_f_p"])
    _add("E3_3_LOPLO_SUBEVA_HAND", "E3.3", e3_3["sub_eva_loplo_hand"]["perm_p"])
    _add("E3_3_LOPLO_SUBEVA_CURRIER", "E3.3", e3_3["sub_eva_loplo_currier_rz"]["perm_p"])

    p_vals = [r[2] for r in raw_entries]
    reject, q_vals = apply_bh_fdr(p_vals, alpha=0.05)

    family: list[dict[str, Any]] = []
    for (tid, trk, pv), rej, qv in zip(raw_entries, reject, q_vals):
        family.append(
            {
                "id": tid,
                "track": trk,
                "p_val": float(pv),
                "q_bh_fdr": float(qv),
                "reject_alpha_005": bool(rej),
            }
        )
    return family


def run_agent_a(
    *,
    reuse_caches: bool = True,
    raw_stdout_dir: Path = RAW_STDOUT_DIR,
    figures_dir: Path = FIGURES_E3_DIR,
    payload_path: Path = PAYLOAD_PATH,
) -> dict[str, Any]:
    """Execute or assemble Step 0 + Tracks E3.0–E3.3, compute unified BH-FDR, and save artifacts."""
    def _load_or_run(cache_name: str, log_name: str, runner: Any) -> tuple[dict[str, Any], Path]:
        cp = E3_DIR / cache_name
        lp = raw_stdout_dir / log_name
        if reuse_caches and cp.exists() and lp.exists() and lp.stat().st_size > 200:
            return json.loads(cp.read_text(encoding="utf-8")), lp
        data, txt = runner()
        lp_written = write_stdout_artifact(log_name, txt, raw_stdout_dir=raw_stdout_dir)
        cp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return data, lp_written

    step0, log_s0 = _load_or_run("step0_cache.json", "e3_0_step0_and_cal.txt", run_step0_and_cal)
    e3_0, log_e3_0 = _load_or_run("e3_0_cache.json", "e3_0_rz_codicology.txt", run_track_e3_0)
    e3_1, log_e3_1 = _load_or_run("e3_1_cache.json", "e3_1_blind_iconography.txt", run_track_e3_1)
    e3_2, log_e3_2 = _load_or_run("e3_2_cache.json", "e3_2_full_ms_ink_cv.txt", run_track_e3_2)
    e3_3, log_e3_3 = _load_or_run("e3_3_cache.json", "e3_3_stroke_geometry.txt", run_track_e3_3)

    bh_family = build_unified_bh_fdr_family(step0, e3_0, e3_1, e3_2, e3_3)
    n_sig = sum(1 for r in bh_family if r["reject_alpha_005"])

    # Sanitize NaN/Inf to None for strict JSON compliance
    def _clean_json(obj: Any) -> Any:
        if isinstance(obj, float):
            return None if (math.isnan(obj) or math.isinf(obj)) else obj
        if isinstance(obj, dict):
            return {k: _clean_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean_json(v) for v in obj]
        return obj

    payload: dict[str, Any] = {
        "agent": "AGENT_A_BREAKER",
        "experiment": "E3_VISUAL_ICONOGRAPHIC",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "seeds_50": [int(E3_SEEDS_50[0]), int(E3_SEEDS_50[-1])],
            "seeds_10": [int(E3_SEEDS_10[0]), int(E3_SEEDS_10[-1])],
            "n_perms": E3_N_PERMS,
            "n_match": E3_N_MATCH,
            "bh_fdr_alpha": 0.05,
        },
        "step0": step0,
        "e3_0": e3_0,
        "e3_1": e3_1,
        "e3_2": e3_2,
        "e3_3": e3_3,
        "bh_fdr_family": bh_family,
        "bh_fdr_summary": {
            "m_total": len(bh_family),
            "n_rejected_alpha_005": n_sig,
        },
        "raw_stdout_artifacts": {
            "step0": str(log_s0),
            "e3_0": str(log_e3_0),
            "e3_1": str(log_e3_1),
            "e3_2": str(log_e3_2),
            "e3_3": str(log_e3_3),
        },
    }

    # Generate all 4 publication-grade 300 DPI figures
    fig_paths = generate_all_e3_figures(payload, out_dir=figures_dir)
    payload["figure_paths"] = fig_paths

    # Write Agent A summary raw stdout log
    sum_lines = [
        "========================================================================================",
        "EXPERIMENT E3 — AGENT A (THE BREAKER) UNIFIED SUMMARY & BH-FDR FAMILY",
        f"Generated UTC: {payload['generated_utc']}",
        f"Unified BH-FDR Family: m = {len(bh_family)} tests | Rejected (q <= 0.05): {n_sig}/{len(bh_family)}",
        "========================================================================================",
        f"  Step 0 Strict Survivors : {step0['calibration_50seed']['strict_survivors_ratio_of_14']}",
        f"  E3.0 H1 RZ Leaves       : {e3_0['within_h1_rz']['n_h1_physical_leaves']} leaves ({e3_0['within_h1_rz']['n_h1_pages_joined']} pages)",
        f"  E3.0 REG_02B Holdout    : dual_replicated={e3_0['reg02b_confirmatory_and_h3']['currier_b_50_50_holdout']['confirmatory_replicated_dual_transcription']}",
        f"  E3.1 Blind CSV Rows     : {e3_1['blind_coding_intercoder']['n_rows']} (Zodiac kappa={e3_1['blind_coding_intercoder']['zodiac_intercoder']['cohen_kappa_binary']:.3f})",
        f"  E3.2 Pilot ICC Gate     : Voynich={e3_2['pilot_icc_hard_gate']['voynich_passed']} (W={e3_2['pilot_icc_hard_gate']['voynich_all_width']['icc_2_1']:.4f}, G={e3_2['pilot_icc_hard_gate']['voynich_all_gap']['icc_2_1']:.4f}) | Latin={e3_2['pilot_icc_hard_gate']['latin_control_passed']}",
        f"  E3.3 Aligned Tokens     : N={e3_3['n_aligned_tokens']} across {e3_3['n_physical_leaves']} leaves | -m verdict={e3_3['line_final_m_flourish_audit']['verdict']}",
        "",
        "  [Figures Generated (300 DPI)]:",
    ]
    for fk, fp in sorted(fig_paths.items()):
        sum_lines.append(f"    {fk}: {Path(fp).relative_to(REPO_ROOT).as_posix()} ({Path(fp).stat().st_size:,} bytes)")
    sum_lines.append("")
    sum_lines.append("  [Significant BH-FDR Hypotheses (q <= 0.05)]:")
    for r in sorted(bh_family, key=lambda x: x["q_bh_fdr"]):
        if r["reject_alpha_005"]:
            sum_lines.append(f"    {r['id']:<48} | p = {r['p_val']:.4g} | q = {r['q_bh_fdr']:.4g}")

    log_sum = write_stdout_artifact("e3_agent_a_summary.txt", "\n".join(sum_lines) + "\n", raw_stdout_dir=raw_stdout_dir)
    payload["raw_stdout_artifacts"]["summary"] = str(log_sum)

    payload_path.write_text(json.dumps(_clean_json(payload), indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment E3 — Agent A (The Breaker)")
    parser.add_argument("--no-cache", action="store_true", help="Re-run all tracks from scratch ignoring caches")
    args = parser.parse_args()
    p = run_agent_a(reuse_caches=(not args.no_cache))
    print(Path(p["raw_stdout_artifacts"]["summary"]).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
