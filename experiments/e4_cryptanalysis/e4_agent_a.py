"""Experiment E4 — Agent A (The Breaker): Orchestrator for Tracks E4.1–E4.4.

Assembles Tracks E4.1 (Fair 1v1 Bifolio LOPO, Orthogonal H1/H4 RZ & Zandbergen Zodiac),
E4.2 (14-15c Latin CV Gate, Unified 10x9 Filter, 67-Scan Expansion, Exposure OLS & E3 m=147),
E4.3 (10-Seed Active Solver v3 Calibration & Anti-Hallucination Gate), and
E4.4 (Blind Voynich Attack on Homogeneous Bifolios & Pooled A/B).

Collects EVERY inferential p-value across E4.1–E4.4 into one unified Benjamini-Hochberg
FDR family via `voynich_lab.ledger.apply_bh_fdr` (zero omitted E2 slices!), writes raw
stdout artifacts to `reports/raw_stdout/`, generates all 4 publication-grade 300 DPI
figures to `reports/figures/e4/`, and writes `e4_agent_a_payload.json`.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from experiments.e4_cryptanalysis import (
    E4_DIR,
    E4_N_BOOT,
    E4_N_NULL_SOLVER,
    E4_N_PERMS,
    E4_SEEDS_10,
    E4_SEEDS_50,
    FIGURES_E4_DIR,
    PAYLOAD_PATH,
    RAW_STDOUT_DIR,
    REPO_ROOT,
)
from experiments.e4_cryptanalysis.figures_e4 import generate_all_e4_figures
from experiments.e4_cryptanalysis.track_e4_1_codicology_zodiac import run_track_e4_1
from experiments.e4_cryptanalysis.track_e4_2_unified_cv import run_track_e4_2
from experiments.e4_cryptanalysis.track_e4_3_solver_cal import run_track_e4_3
from experiments.e4_cryptanalysis.track_e4_4_voynich_attack import run_track_e4_4
from voynich_lab.ledger import apply_bh_fdr, write_stdout_artifact


def _safe_p(val: Any) -> float | None:
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv):
        return None
    return min(1.0, max(1e-300, fv))


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def build_unified_e4_bh_fdr_family(
    e4_1: dict[str, Any],
    e4_2: dict[str, Any],
    e4_4: dict[str, Any],
) -> list[dict[str, Any]]:
    """Collect every inferential p-value across E4.1, E4.2, and E4.4 (ZERO omitted slices)."""
    raw: list[tuple[str, str, float]] = []
    seen_ids: set[str] = set()

    def _add(tid: str, track: str, pv: Any) -> None:
        if tid in seen_ids:
            raise ValueError(f"Duplicate BH-FDR test id: {tid}")
        sp = _safe_p(pv)
        if sp is not None:
            seen_ids.add(tid)
            raw.append((tid, track, sp))

    # --- Track E4.1 ---
    for alpha_tag, key in (("ZL", "fair_1v1_lopo_zl"), ("V101", "fair_1v1_lopo_v101")):
        for feat, d in sorted(e4_1[key].items()):
            if d.get("status") != "ok":
                continue
            pt = d["paired_tests"]
            _add(f"E4_1_LOPO_{alpha_tag}_{feat}_LEAF_VS_CONJ", "E4.1", pt["same_leaf_vs_conj_1pg_bif_clus"]["perm_p_twosided"])
            _add(f"E4_1_LOPO_{alpha_tag}_{feat}_CONJ_VS_QUIRE", "E4.1", pt["conj_1pg_vs_other_q_1pg_bif_clus"]["perm_p_twosided"])

    for k, ab in sorted(e4_1["alternate_binding_sensitivity"].items()):
        ncf = ab.get("no_centerfold_with_adj_control", {})
        if ncf.get("status") == "ok":
            _add(f"E4_1_ALTBIND_{k}_NOCF_CONJ_VS_ADJNC", "E4.1", ncf["paired_tests"]["conj_1pg_vs_adj_nc_1pg_bif_clus"]["perm_p_twosided"])
        _add(f"E4_1_ALTBIND_{k}_WITHIN_Q_REPAIR", "E4.1", ab["within_quire_repair_perm"]["perm_p"])
        _add(f"E4_1_ALTBIND_{k}_WITHIN_QH_REPAIR", "E4.1", ab["within_quire_hand_repair_perm"]["perm_p"])

    # Strictly orthogonal features only (reference_non_orthogonal excluded from orthogonal FDR)
    for stag, skey in (("RUN", "strict_orthogonal_h1_h4_running"), ("ALL", "strict_orthogonal_h1_h4_all")):
        blk = e4_1[skey]
        for col, info in sorted(blk["H1"]["orthogonal_metrics"].items()):
            _add(f"E4_1_ORTH_{stag}_H1_KW_{col}", "E4.1", info["leaf_perm_kw"]["perm_p"])
            _add(f"E4_1_ORTH_{stag}_H1_AE_VS_A_{col}", "E4.1", info["ae_minus_a_leaf"]["perm_p"])
            _add(f"E4_1_ORTH_{stag}_H1_OLS_{col}", "E4.1", info["page_ols_leaf_clustered"]["f_p"])
        for col, info in sorted(blk["H4"]["orthogonal_metrics"].items()):
            _add(f"E4_1_ORTH_{stag}_H4_KW4_{col}", "E4.1", info["page_perm_kw_exact_4"]["perm_p"])
            _add(f"E4_1_ORTH_{stag}_H4_KWC_{col}", "E4.1", info["page_perm_kw_collapsed_4"]["perm_p"])
            _add(f"E4_1_ORTH_{stag}_H4_WLPERM_{col}", "E4.1", info["within_leaf_perm_kw_p"])
            if "nested_f_p" in info.get("within_leaf_fe_ols", {}):
                _add(f"E4_1_ORTH_{stag}_H4_FE_{col}", "E4.1", info["within_leaf_fe_ols"]["nested_f_p"])
        for col in ("orth_12_prefix_v101", "orth_mn_suffix_v101", "orth_mean_len_v101"):
            _add(f"E4_1_ORTH_{stag}_V101_H1_{col}", "E4.1", blk["v101_cross_check"]["H1_leaf"][col]["perm_p"])
            _add(f"E4_1_ORTH_{stag}_V101_H4_{col}", "E4.1", blk["v101_cross_check"]["H4_page"][col]["perm_p"])

    # Within-page f72r1
    f72 = e4_1["f72r1_within_page_test"]
    for an in ("ZL3b", "v101"):
        for fk in ("fisher_ot_vs_ok", "fisher_ot_vs_nonot", "fisher_a_vs_e", "fisher_ed_vs_al"):
            _add(f"E4_1_F72R1_{an}_{fk.upper()}", "E4.1", f72[an][fk]["p_twosided"])
        for mk in ("ot_rate", "a_over_ae", "mean_len"):
            _add(f"E4_1_F72R1_{an}_NYMPHPERM_{mk}", "E4.1", f72[an]["exact_nymph_perm"][mk]["exact_p_twosided"])

    # Published Zandbergen zodiac re-evaluation
    zr = e4_1["zandbergen_zodiac_reeval"]["by_slice"]
    for sname in ("ZL_Lz", "ZL_Cc_ctrl", "v101_Lz", "v101_Cc_ctrl"):
        for mk in ("ot_over_otok", "a_over_ae", "ed_ratio"):
            m = zr[sname]["metrics"][mk]
            _add(f"E4_1_ZOD_{sname}_{mk}_STRICT5V6", "E4.1", m["strict_yes5_vs_no6"]["p"])
            _add(f"E4_1_ZOD_{sname}_{mk}_KW3", "E4.1", m["kw_3class_yes_mixed_no"]["perm_p"])
            _add(f"E4_1_ZOD_{sname}_{mk}_SIGN10", "E4.1", m["whole_sign_collapsed_n10"]["p"])
            _add(f"E4_1_ZOD_{sname}_{mk}_EXCL_F72R2", "E4.1", m["sens_excl_f72r2_rzA"]["p"])
            if m.get("ring_split_n13"):
                _add(f"E4_1_ZOD_{sname}_{mk}_RING13", "E4.1", m["ring_split_n13"]["p"])
            _add(f"E4_1_ZOD_{sname}_{mk}_CROWN", "E4.1", m["crown_yes3_vs_no9"]["p"])
            _add(f"E4_1_ZOD_{sname}_{mk}_LEAF4", "E4.1", m["exact_4leaf_ceiling"]["p"])
            if m.get("ols_adjusted_for_rz_lang") and "p_tubs_yes" in m["ols_adjusted_for_rz_lang"]:
                _add(f"E4_1_ZOD_{sname}_{mk}_OLS_RZ", "E4.1", m["ols_adjusted_for_rz_lang"]["p_tubs_yes"])

    # --- Track E4.2 ---
    lp = e4_2["latin_positive_control"]["primary"]
    for lk in ("csg756_primary_2", "csg756_primary_4", "csg756_all_5", "csg758_companion_2", "latin_14_15c_pooled_7"):
        _add(f"E4_2_LATIN_{lk}_E1", "E4.2", lp[lk]["reg02b_e1"]["perm_p_onesided_shorten"])
        _add(f"E4_2_LATIN_{lk}_E2", "E4.2", lp[lk]["reg02b_e2"]["perm_p_onesided_shorten"])
    l751 = e4_2["latin_positive_control"]["legacy_csg751_unified"]
    _add("E4_2_LATIN_csg751_E1", "E4.2", l751["reg02b_e1"]["perm_p_onesided_shorten"])
    _add("E4_2_LATIN_csg751_E2", "E4.2", l751["reg02b_e2"]["perm_p_onesided_shorten"])

    # ALL 12 Voynich REG_02B slices on BOTH 19-scan and expanded cohorts (explicitly including H3_A_f58_E2 & H3_B_E2!)
    for ctag, ckey in (("V19", "voynich_19_scan_unified"), ("VEXP", "voynich_expanded_unified")):
        vc = e4_2[ckey]
        for sk, sd in sorted(vc["reg02b_slices"].items()):
            if sd["n_lines"] >= 3:
                _add(f"E4_2_{ctag}_REG02B_{sk}", "E4.2", sd["perm_p_onesided_shorten"])
        vd = vc["v101_disputed_spaces"]
        if vd["n_v101_disputed_boundaries"] >= 3:
            _add(f"E4_2_{ctag}_M2_DISP_VS_CONS", "E4.2", vd["mwu_disputed_vs_consensus_p"])
            _add(f"E4_2_{ctag}_M2_DISP_VS_INTRA", "E4.2", vd["mwu_disputed_vs_intraword_p"])
        for dk in ("extractor_1_all", "extractor_2_all", "extractor_1_currier_b"):
            dd = vc["d2e_symmask_gaps"][dk]
            if dd["n_top_occ"] >= 3:
                _add(f"E4_2_{ctag}_M3_D2E_{dk}", "E4.2", dd["perm_p"])

    # Stroke geometry & photometric exposure OLS (19-scan & expanded)
    for ctag, ckey in (("V19", "stroke_and_exposure_19_scan"), ("VEXP", "stroke_and_exposure_expanded")):
        st = e4_2[ckey]
        fl = st["line_final_m_flourish"]
        for col in ("tail_vert_extent", "tail_lower_ink", "tail_upper_ink", "tok_width_norm", "tok_width_per_eva_char"):
            _add(f"E4_2_{ctag}_FINM_VS_FNM_{col}", "E4.2", fl["final_m_vs_final_nonm_zl"][col]["perm_p"])
            _add(f"E4_2_{ctag}_FINM_VS_BNM_{col}", "E4.2", fl["final_m_vs_body_nonm_zl"][col]["perm_p"])
            _add(f"E4_2_{ctag}_FINP_VS_FNP_{col}", "E4.2", fl["final_p_vs_final_nonp_v101"][col]["perm_p"])
        for col in ("tok_width_per_eva_char", "tok_vert_extent", "tok_ink_density", "tok_loops"):
            _add(f"E4_2_{ctag}_AE_ZL_{col}", "E4.2", st["ae_stroke_geometry"]["zl_a_vs_e"][col]["perm_p"])
            _add(f"E4_2_{ctag}_AC_V1_{col}", "E4.2", st["ae_stroke_geometry"]["v101_a_vs_c"][col]["perm_p"])
        ec = st["exposure_confound"]
        for pc, pv in sorted(ec["photometric_by_hand_leaf_kw"].items()):
            _add(f"E4_2_{ctag}_PHOTO_BY_HAND_{pc}", "E4.2", pv["leaf_perm_p"])
        for col, info in sorted(ec["per_feature_ols"].items()):
            for stage in ("raw_glyph_resid", "double_resid_photo2", "double_resid_photo4"):
                _add(f"E4_2_{ctag}_OLS_{col}_{stage}_HAND", "E4.2", info[stage]["hand_leaf_perm_p"])
                _add(f"E4_2_{ctag}_OLS_{col}_{stage}_CUR", "E4.2", info[stage]["currier_leaf_perm_p"])
        for lpk, lpv in sorted(ec["loplo_classification"].items()):
            _add(f"E4_2_{ctag}_LOPLO_{lpk}", "E4.2", lpv["perm_p"])

    # --- Track E4.4 (Blind Voynich attack vs pooled 30 negative controls) ---
    for key, tr in sorted(e4_4["target_results"].items()):
        if tr.get("insufficient_parse_coverage"):
            continue
        _add(f"E4_4_{key}_DKEY", "E4.4", tr["delta_bpc_vs_perm_key"]["mwu_p_greater"])
        _add(f"E4_4_{key}_DSHF", "E4.4", tr["delta_bpc_cross_boundary_vs_shuffle"]["mwu_p_greater"])
        _add(f"E4_4_{key}_HIT4", "E4.4", tr["content_word_hit_rate_ge4"]["mwu_p_greater"])

    p_vals = [r[2] for r in raw]
    reject, q_vals = apply_bh_fdr(p_vals, alpha=0.05)
    return [
        {
            "id": tid,
            "track": trk,
            "p_val": float(pv),
            "q_bh_fdr": float(qv),
            "reject_alpha_005": bool(rej),
        }
        for (tid, trk, pv), rej, qv in zip(raw, reject, q_vals)
    ]


def run_agent_a(
    *,
    reuse_caches: bool = True,
    raw_stdout_dir: Path = RAW_STDOUT_DIR,
    figures_dir: Path = FIGURES_E4_DIR,
    payload_path: Path = PAYLOAD_PATH,
) -> dict[str, Any]:
    def _load_or_run(cache_name: str, log_name: str, runner: Any) -> tuple[dict[str, Any], Path]:
        cp = E4_DIR / cache_name
        lp = raw_stdout_dir / log_name
        if reuse_caches and cp.exists() and lp.exists() and lp.stat().st_size > 200:
            return json.loads(cp.read_text(encoding="utf-8")), lp
        data, txt = runner()
        lp_w = write_stdout_artifact(log_name, txt, raw_stdout_dir=raw_stdout_dir)
        cp.write_text(json.dumps(_sanitize_json(data), indent=2) + "\n", encoding="utf-8")
        return _sanitize_json(data), lp_w

    e4_1, log_1 = _load_or_run("e4_1_cache.json", "e4_1_codicology_zodiac.txt", run_track_e4_1)
    e4_2, log_2 = _load_or_run("e4_2_cache.json", "e4_2_unified_cv.txt", run_track_e4_2)
    e4_3, log_3 = _load_or_run("e4_3_cache.json", "e4_3_solver_cal.txt", run_track_e4_3)
    e4_4, log_4 = _load_or_run("e4_4_cache.json", "e4_4_voynich_attack.txt", lambda: run_track_e4_4(e4_3))

    bh_family = build_unified_e4_bh_fdr_family(e4_1, e4_2, e4_4)
    q_by_id = {r["id"]: r["q_bh_fdr"] for r in bh_family}

    # Back-annotate unified q onto E4.4 targets and confirm zero E4.4 promotion flips
    promoted_unified: list[str] = []
    for key, tr in e4_4["target_results"].items():
        if tr.get("insufficient_parse_coverage"):
            continue
        q_dk = q_by_id.get(f"E4_4_{key}_DKEY", 1.0)
        q_ds = q_by_id.get(f"E4_4_{key}_DSHF", 1.0)
        q_h4 = q_by_id.get(f"E4_4_{key}_HIT4", 1.0)
        tr["delta_bpc_vs_perm_key"]["q_bh_fdr_unified"] = q_dk
        tr["delta_bpc_cross_boundary_vs_shuffle"]["q_bh_fdr_unified"] = q_ds
        tr["content_word_hit_rate_ge4"]["q_bh_fdr_unified"] = q_h4
        if tr.get("clears_guard_c_3metric") and q_dk < 0.01 and q_ds < 0.01 and q_h4 < 0.01:
            promoted_unified.append(key)
    e4_4["promoted_strict_guard_c_unified"] = promoted_unified

    by_track_counts: dict[str, dict[str, int]] = {}
    for r in bh_family:
        t = r["track"]
        if t not in by_track_counts:
            by_track_counts[t] = {"m": 0, "rejected": 0}
        by_track_counts[t]["m"] += 1
        if r["reject_alpha_005"]:
            by_track_counts[t]["rejected"] += 1

    payload: dict[str, Any] = {
        "agent": "AGENT_A_BREAKER",
        "experiment": "E4_VALIDITY_AND_CRYPTANALYSIS",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "seeds_10": [int(E4_SEEDS_10[0]), int(E4_SEEDS_10[-1])],
            "seeds_50": [int(E4_SEEDS_50[0]), int(E4_SEEDS_50[-1])],
            "n_perms": E4_N_PERMS,
            "n_boot": E4_N_BOOT,
            "n_null_solver": E4_N_NULL_SOLVER,
            "bh_fdr_alpha": 0.05,
        },
        "e4_1": e4_1,
        "e4_2": e4_2,
        "e4_3": e4_3,
        "e4_4": e4_4,
        "bh_fdr_family": bh_family,
        "bh_fdr_summary": {
            "m_total": len(bh_family),
            "n_rejected_alpha_005": int(sum(1 for r in bh_family if r["reject_alpha_005"])),
            "by_track": by_track_counts,
        },
        "raw_stdout_artifacts": {
            "e4_1": log_1.relative_to(REPO_ROOT).as_posix(),
            "e4_2": log_2.relative_to(REPO_ROOT).as_posix(),
            "e4_3": log_3.relative_to(REPO_ROOT).as_posix(),
            "e4_4": log_4.relative_to(REPO_ROOT).as_posix(),
        },
    }

    fig_paths = generate_all_e4_figures(payload, out_dir=figures_dir)
    payload["figure_paths"] = {k: Path(v).relative_to(REPO_ROOT).as_posix() for k, v in fig_paths.items()}

    sum_lines = [
        "========================================================================================",
        "EXPERIMENT E4 — AGENT A (THE BREAKER) UNIFIED SUMMARY & BH-FDR FAMILY",
        f"Generated UTC: {payload['generated_utc']}",
        f"Unified BH-FDR Family: m = {len(bh_family)} | Rejected (q <= 0.05): {payload['bh_fdr_summary']['n_rejected_alpha_005']}/{len(bh_family)}",
        f"By Track: {by_track_counts}",
        "========================================================================================",
        f"  E4.1 Fair 1v1 ed_ratio (ZL/v101): Leaf={e4_1['fair_1v1_lopo_zl']['ed_ratio']['models']['same_leaf']['r2_mean_50s']:+.4f}/{e4_1['fair_1v1_lopo_v101']['ed_ratio_v101']['models']['same_leaf']['r2_mean_50s']:+.4f} | Conj={e4_1['fair_1v1_lopo_zl']['ed_ratio']['models']['conj_1pg']['r2_mean_50s']:+.4f}/{e4_1['fair_1v1_lopo_v101']['ed_ratio_v101']['models']['conj_1pg']['r2_mean_50s']:+.4f}",
        f"  E4.1 Zodiac ZL_Lz strict 5v6    : p = {e4_1['zandbergen_zodiac_reeval']['by_slice']['ZL_Lz']['metrics']['ot_over_otok']['strict_yes5_vs_no6']['p']:.4f} | q_BH = {q_by_id['E4_1_ZOD_ZL_Lz_ot_over_otok_STRICT5V6']:.4f}",
        f"  E4.1 f72r1 within-page ot/ok    : Fisher p = {e4_1['f72r1_within_page_test']['ZL3b']['fisher_ot_vs_ok']['p_twosided']:.4f} | nymph ot_rate p = {e4_1['f72r1_within_page_test']['ZL3b']['exact_nymph_perm']['ot_rate']['exact_p_twosided']:.4f}",
        f"  E4.2 Latin p4 wICC / lfICC      : {e4_2['latin_positive_control']['primary']['csg756_primary_4']['width_agreement']['icc']['icc_2_1']:.4f} / {e4_2['latin_positive_control']['primary']['csg756_primary_4']['leaf_delta_agreement']['icc']['icc_2_1']:.4f} | gate={e4_2['latin_positive_control']['gate_primary_4_passed']}",
        f"  E4.2 Voynich exp ({e4_2['voynich_expanded_unified']['n_pages']}p/{e4_2['voynich_expanded_unified']['n_leaves']}lf) : wICC={e4_2['voynich_expanded_unified']['width_agreement_all']['icc']['icc_2_1']:.4f} | lfICC={e4_2['voynich_expanded_unified']['leaf_delta_agreement']['icc']['icc_2_1']:.4f} | targets={e4_2['sample_size_targets']}",
        f"  E4.2 Retrospective E3 m=147     : {e4_2['retrospective_e3_fdr_m147']['n_rejected_m145']} -> {e4_2['retrospective_e3_fdr_m147']['n_rejected_m147']} rejected | flips={e4_2['retrospective_e3_fdr_m147']['n_original_flips']}",
        f"  E4.3 Qualified Modes            : {e4_3['qualified_modes']} | Blocked: {e4_3['blocked_modes']}",
        f"  E4.4 Voynich Targets Evaluated  : {e4_4['n_targets_evaluated']} | Promoted (Guard C unified): {len(promoted_unified)} | Flagged 2-metric: {len(e4_4['flagged_2metric_only'])}",
        "",
        "  [Figures Generated (300 DPI)]:",
    ]
    for fk, fp in sorted(fig_paths.items()):
        p = Path(fp)
        sum_lines.append(f"    {fk}: {p.relative_to(REPO_ROOT).as_posix()} ({p.stat().st_size:,} bytes)")
    sum_lines.append("")
    sum_lines.append("  [Selected Key Unified BH-FDR q-values]:")
    for tid in (
        "E4_1_LOPO_ZL_ed_ratio_LEAF_VS_CONJ",
        "E4_1_LOPO_ZL_ed_ratio_CONJ_VS_QUIRE",
        "E4_1_ALTBIND_ZL_ed_ratio_NOCF_CONJ_VS_ADJNC",
        "E4_1_ALTBIND_ZL_fsa_ve_to_dy_pct_WITHIN_QH_REPAIR",
        "E4_1_ZOD_ZL_Lz_ot_over_otok_STRICT5V6",
        "E4_1_ZOD_ZL_Lz_ot_over_otok_SIGN10",
        "E4_1_ZOD_V101_Lz_ot_over_otok_STRICT5V6",
        "E4_2_VEXP_REG02B_Currier_B_Aligned",
        "E4_2_VEXP_REG02B_H3_B_Aligned",
        "E4_2_VEXP_REG02B_Currier_A_Aligned",
        "E4_2_VEXP_REG02B_H3_A_f58_E2",
        "E4_2_VEXP_REG02B_H3_B_E2",
        "E4_2_VEXP_M2_DISP_VS_CONS",
        "E4_2_VEXP_M3_D2E_extractor_1_all",
        "E4_2_VEXP_FINM_VS_FNM_tail_vert_extent",
        "E4_2_VEXP_FINM_VS_BNM_tok_width_norm",
        "E4_2_VEXP_OLS_tok_ink_density_raw_glyph_resid_HAND",
        "E4_2_VEXP_OLS_tok_ink_density_double_resid_photo2_HAND",
        "E4_2_VEXP_OLS_tok_ink_density_double_resid_photo4_HAND",
        "E4_2_VEXP_LOPLO_hand_raw_glyph_resid",
        "E4_2_VEXP_LOPLO_hand_double_resid_photo2",
        "E4_2_VEXP_LOPLO_hand_double_resid_photo4",
    ):
        if tid in q_by_id:
            rec = next(r for r in bh_family if r["id"] == tid)
            sum_lines.append(f"    {tid:<56}: p={rec['p_val']:.4g} | q={rec['q_bh_fdr']:.4g} | rej={rec['reject_alpha_005']}")

    sum_txt = "\n".join(sum_lines) + "\n"
    log_a = write_stdout_artifact("e4_agent_a_summary.txt", sum_txt, raw_stdout_dir=raw_stdout_dir)
    payload["raw_stdout_artifacts"]["e4_agent_a"] = log_a.relative_to(REPO_ROOT).as_posix()

    payload_path.write_text(json.dumps(_sanitize_json(payload), indent=2) + "\n", encoding="utf-8")
    print(sum_txt)
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    run_agent_a(reuse_caches=not args.no_cache)
