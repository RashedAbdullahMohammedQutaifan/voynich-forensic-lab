"""Track E2.2 — Non-EVA Dual-Transcription Replication (v101 vs ZL3b-n).

Replicates all core structural regularities on Glen Claston's non-EVA v101 (GC2a-n)
against ZL3b-n (EVA) at strict matched-N parity (N_match = 6,000 for 5g KN and
1-Edit K = 500 across Currier B & Currier A, plus full running corpus), using:
  - Atomic glyph tokenization (@NNN; treated as 1 glyph; no isalpha() drop on v101)
  - Collision-free private-use <BOS>/<EOS> sentinels (safe against literal v101 '^','$')
  - Exact parity min_len = 5 AND length-quantile sensitivity min_len = 4 for v101 5g KN
  - Empirical aligned-line EVA <-> v101 glyph mapping verification
  - Explicit pre-registered classification: TRANSCRIPTION_INVARIANT vs EVA_ARTIFACT
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from experiments.e1_calibration.diagnostics import PARITY_K_ONE_EDIT
from experiments.e2_decisive_controls import E2_N_MATCH, E2_N_PERMS, E2_SEEDS
from experiments.e2_decisive_controls.common import (
    CANONICAL_V101_PATH,
    CANONICAL_ZL_PATH,
    diag_5g_kn_glyphs,
    diag_edge_shift_glyphs,
    diag_one_edit_glyphs,
    diag_right_context_glyphs,
    diag_u_shape_entropy_lines,
    extract_clean_running_lines,
    load_canonical,
    mean_sd,
    slice_exact_n_lines,
    tokenize_glyphs,
)


def _empirical_eva_v101_correspondence(
    zl_data: dict[str, Any],
    v101_data: dict[str, Any],
) -> dict[str, Any]:
    """Empirically verify EVA <-> v101 glyph correspondences on 1:1 token-count-matched lines."""
    zl_lines: dict[tuple[str, str], list[str]] = defaultdict(list)
    v1_lines: dict[tuple[str, str], list[str]] = defaultdict(list)
    for t in zl_data["tokens"]:
        if t["is_running_text"] and not t["has_illegible"]:
            zl_lines[(str(t["folio"]), str(t["line_id"]))].append(str(t["token"]))
    for t in v101_data["tokens"]:
        if t["is_running_text"] and not t["has_illegible"]:
            v1_lines[(str(t["folio"]), str(t["line_id"]))].append(str(t["token"]))

    common_keys = sorted(set(zl_lines.keys()) & set(v1_lines.keys()))
    n_exact_lines = 0
    n_aligned_toks = 0
    final_map: dict[str, Counter[str]] = defaultdict(Counter)
    # Co-occurrence on single-occurrence tokens of EVA a/e vs v101 glyphs
    a_v1_cnt: Counter[str] = Counter()
    e_v1_cnt: Counter[str] = Counter()
    len_zl: list[int] = []
    len_v1: list[int] = []

    for key in common_keys:
        lz = zl_lines[key]
        lv = v1_lines[key]
        if len(lz) != len(lv):
            continue
        n_exact_lines += 1
        for wz, wv in zip(lz, lv):
            n_aligned_toks += 1
            gz = tokenize_glyphs(wz, "eva")
            gv = tokenize_glyphs(wv, "v101")
            if not gz or not gv:
                continue
            len_zl.append(len(gz))
            len_v1.append(len(gv))
            final_map[gz[-1]][gv[-1]] += 1
            # Single-vowel diagnostic: words with 'a' and no 'e' vs words with 'e' and no 'a'
            has_a = "a" in gz
            has_e = "e" in gz
            if has_a and not has_e:
                for g in set(gv):
                    a_v1_cnt[g] += 1
            elif has_e and not has_a:
                for g in set(gv):
                    e_v1_cnt[g] += 1

    # Compute differential enrichment of v101 glyphs in EVA-a-only vs EVA-e-only words
    tot_a = max(1, sum(a_v1_cnt.values()))
    tot_e = max(1, sum(e_v1_cnt.values()))
    all_v_g = [g for g in (set(a_v1_cnt) | set(e_v1_cnt)) if (a_v1_cnt[g] + e_v1_cnt[g]) >= 200]
    a_enriched = sorted(
        [(g, (a_v1_cnt[g] / tot_a) / max(1e-6, e_v1_cnt[g] / tot_e), a_v1_cnt[g], e_v1_cnt[g]) for g in all_v_g],
        key=lambda x: x[1],
        reverse=True,
    )
    e_enriched = sorted(
        [(g, (e_v1_cnt[g] / tot_e) / max(1e-6, a_v1_cnt[g] / tot_a), e_v1_cnt[g], a_v1_cnt[g]) for g in all_v_g],
        key=lambda x: x[1],
        reverse=True,
    )

    final_top = {
        ch: final_map[ch].most_common(3)
        for ch in ("m", "r", "l", "n", "y", "d", "s")
        if ch in final_map
    }
    return {
        "n_aligned_lines": n_exact_lines,
        "n_aligned_tokens": n_aligned_toks,
        "mean_glyph_len_zl": float(np.mean(len_zl)) if len_zl else 0.0,
        "mean_glyph_len_v101": float(np.mean(len_v1)) if len_v1 else 0.0,
        "frac_len_ge5_zl": float(np.mean([l >= 5 for l in len_zl])) if len_zl else 0.0,
        "frac_len_ge5_v101": float(np.mean([l >= 5 for l in len_v1])) if len_v1 else 0.0,
        "frac_len_ge4_v101": float(np.mean([l >= 4 for l in len_v1])) if len_v1 else 0.0,
        "final_glyph_correspondence": final_top,
        "v101_glyphs_enriched_in_EVA_a_only": [(g, round(r, 2), ca, ce) for g, r, ca, ce in a_enriched[:5]],
        "v101_glyphs_enriched_in_EVA_e_only": [(g, round(r, 2), ce, ca) for g, r, ce, ca in e_enriched[:5]],
    }


def _run_corpus_battery(
    canonical_data: dict[str, Any],
    *,
    alphabet: str,
    seeds: Sequence[int],
    n_match: int,
    n_perms: int,
) -> dict[str, Any]:
    """Run full-corpus + matched-N (Currier B & A) E2.2 diagnostic battery on one transcription."""
    all_recs = extract_clean_running_lines(canonical_data, currier=None, min_line_len=3)
    b_recs = extract_clean_running_lines(canonical_data, currier="B", min_line_len=3)
    a_recs = extract_clean_running_lines(canonical_data, currier="A", min_line_len=3)

    all_lines = [r["tokens"] for r in all_recs]
    all_flat = [w for l in all_lines for w in l]

    b_match_lines = slice_exact_n_lines(b_recs, n_match)
    a_match_lines = slice_exact_n_lines(a_recs, n_match)
    b_match_flat = [w for l in b_match_lines for w in l]
    a_match_flat = [w for l in a_match_lines for w in l]
    assert len(b_match_flat) == n_match and len(a_match_flat) == n_match

    # 1. Right-context top-15 + blindMin shuffled permutation null (Full + Matched B)
    rc_full = diag_right_context_glyphs(
        all_flat, alphabet=alphabet, top_k=15, n_perms=n_perms, seed=seeds[0], run_perm_null=True
    )
    rc_b_match = diag_right_context_glyphs(
        b_match_flat, alphabet=alphabet, top_k=15, n_perms=n_perms, seed=seeds[0], run_perm_null=True
    )
    rc_a_match = diag_right_context_glyphs(
        a_match_flat, alphabet=alphabet, top_k=15, n_perms=n_perms, seed=seeds[0], run_perm_null=False
    )

    # 2. Line-final glyph conservation jump & right-margin shortening (Full + Matched B + Matched A)
    target_g = "m" if alphabet == "eva" else "p"
    edge_full = diag_edge_shift_glyphs(
        all_lines, alphabet=alphabet, target_glyph=target_g, seed=seeds[0], n_perms=n_perms
    )
    edge_b_match = diag_edge_shift_glyphs(
        b_match_lines, alphabet=alphabet, target_glyph=target_g, seed=seeds[0], n_perms=n_perms
    )
    edge_a_match = diag_edge_shift_glyphs(
        a_match_lines, alphabet=alphabet, target_glyph=target_g, seed=seeds[0], n_perms=n_perms
    )

    # 3. U-Shape line entropy (Full + Matched B + Matched A)
    ushape_full = diag_u_shape_entropy_lines(all_lines, seed=seeds[0], n_perms=n_perms)
    ushape_b_match = diag_u_shape_entropy_lines(b_match_lines, seed=seeds[0], n_perms=n_perms)
    ushape_a_match = diag_u_shape_entropy_lines(a_match_lines, seed=seeds[0], n_perms=n_perms)

    # 4. 1-Edit Star Topology at matched N=6,000 (K=500) + Full corpus (K=500 and K=2,000)
    edit_b_k500 = diag_one_edit_glyphs(b_match_flat, alphabet=alphabet, top_k=PARITY_K_ONE_EDIT)
    edit_a_k500 = diag_one_edit_glyphs(a_match_flat, alphabet=alphabet, top_k=PARITY_K_ONE_EDIT)
    edit_full_k500 = diag_one_edit_glyphs(all_flat, alphabet=alphabet, top_k=PARITY_K_ONE_EDIT)
    edit_full_k2000 = diag_one_edit_glyphs(all_flat, alphabet=alphabet, top_k=2000)

    # 5. 5g KN 3-Way Disjoint Split across 10 seeds at N_match=6,000 (min_len=5 exact parity + min_len=4 sensitivity)
    def _run_5g_10seeds(lines_sub: Sequence[Sequence[str]], min_len: int) -> dict[str, Any]:
        runs = [
            diag_5g_kn_glyphs(lines_sub, alphabet=alphabet, seed=s, min_len=min_len)
            for s in seeds
        ]
        or_mu, or_sd = mean_sd([r["mh_or"] for r in runs])
        z_mu, z_sd = mean_sd([r["cmh_z"] for r in runs])
        nt_mu, _ = mean_sd([r["n_matched_targets"] for r in runs])
        att_mu, _ = mean_sd([r["att_rate_pct"] for r in runs])
        tw_mu, _ = mean_sd([r["twin_rate_pct"] for r in runs])
        med_p = float(np.median([r["p_val"] for r in runs]))
        pwr = sum(1 for r in runs if r["lexicon_detected"]) / len(runs)
        return {
            "min_len": min_len,
            "n_tokens": runs[0]["n_tokens"],
            "n_matched_targets_mean": nt_mu,
            "att_rate_pct_mean": att_mu,
            "twin_rate_pct_mean": tw_mu,
            "mh_or_mean": or_mu,
            "mh_or_sd": or_sd,
            "cmh_z_mean": z_mu,
            "cmh_z_sd": z_sd,
            "p_val_median": med_p,
            "power_or2_z3": pwr,
        }

    kn5_b_ml5 = _run_5g_10seeds(b_match_lines, min_len=5)
    kn5_a_ml5 = _run_5g_10seeds(a_match_lines, min_len=5)
    kn5_b_ml4 = _run_5g_10seeds(b_match_lines, min_len=4)
    kn5_a_ml4 = _run_5g_10seeds(a_match_lines, min_len=4)

    return {
        "alphabet": alphabet,
        "source_sha256": str(canonical_data["source_sha256"]),
        "n_full_running_ge3": len(all_flat),
        "n_full_lines_ge3": len(all_lines),
        "n_match": n_match,
        "right_context": {
            "full": rc_full,
            "currier_b_match": rc_b_match,
            "currier_a_match": rc_a_match,
        },
        "edge_shift": {
            "full": edge_full,
            "currier_b_match": edge_b_match,
            "currier_a_match": edge_a_match,
        },
        "u_shape": {
            "full": ushape_full,
            "currier_b_match": ushape_b_match,
            "currier_a_match": ushape_a_match,
        },
        "one_edit": {
            "currier_b_k500": edit_b_k500,
            "currier_a_k500": edit_a_k500,
            "full_k500": edit_full_k500,
            "full_k2000": edit_full_k2000,
        },
        "five_g_kn": {
            "currier_b_minlen5": kn5_b_ml5,
            "currier_a_minlen5": kn5_a_ml5,
            "currier_b_minlen4": kn5_b_ml4,
            "currier_a_minlen4": kn5_a_ml4,
        },
    }


def run_track_e2_2(
    *,
    seeds: Sequence[int] = E2_SEEDS,
    n_match: int = E2_N_MATCH,
    n_perms: int = E2_N_PERMS,
    zl_path: Path = CANONICAL_ZL_PATH,
    v101_path: Path = CANONICAL_V101_PATH,
) -> dict[str, Any]:
    """Execute full Track E2.2 (Non-EVA v101 vs ZL3b-n Replication)."""
    zl_data = load_canonical(zl_path)
    v101_data = load_canonical(v101_path)

    correspondence = _empirical_eva_v101_correspondence(zl_data, v101_data)
    zl_res = _run_corpus_battery(zl_data, alphabet="eva", seeds=seeds, n_match=n_match, n_perms=n_perms)
    v1_res = _run_corpus_battery(v101_data, alphabet="v101", seeds=seeds, n_match=n_match, n_perms=n_perms)

    # Check explicitly whether an a<->e-equivalent complementary pair exists in v101
    # Empirical EVA 'a' -> v101 'a' and EVA 'e' -> v101 'c' (or top enriched pair from aligned lines)
    top_v1_a = correspondence["v101_glyphs_enriched_in_EVA_a_only"][0][0] if correspondence["v101_glyphs_enriched_in_EVA_a_only"] else "a"
    top_v1_e = correspondence["v101_glyphs_enriched_in_EVA_e_only"][0][0] if correspondence["v101_glyphs_enriched_in_EVA_e_only"] else "c"

    v1_rc_full = v1_res["right_context"]["full"]
    v1_top_g = v1_rc_full["top_glyphs"]
    v1_rmat = v1_rc_full["right_cos_matrix"]
    v1_lmat = v1_rc_full["left_cos_matrix"]

    def _pair_cos(g1: str, g2: str) -> dict[str, Any]:
        if g1 in v1_top_g and g2 in v1_top_g:
            i, j = v1_top_g.index(g1), v1_top_g.index(g2)
            return {"pair": f"{g1}<->{g2}", "right_cos": float(v1_rmat[i][j]), "left_cos": float(v1_lmat[i][j])}
        return {"pair": f"{g1}<->{g2}", "right_cos": float("nan"), "left_cos": float("nan")}

    v1_ac_pair = _pair_cos("a", "c")
    v1_aligned_ae_pair = _pair_cos(top_v1_a, top_v1_e)
    v1_has_ae_equiv = bool(
        len(v1_rc_full["complementary_pairs_lt005_leftgt025"]) >= 1
        or (not math.isnan(v1_ac_pair["right_cos"]) and v1_ac_pair["right_cos"] < 0.05 and v1_ac_pair["left_cos"] > 0.25)
    )

    # Pre-registered classification (TRANSCRIPTION_INVARIANT vs EVA_ARTIFACT)
    # Note: final BH-FDR q-check is also audited by Agent B across the full E2 family!
    v1_edge_b = v1_res["edge_shift"]["currier_b_match"]
    v1_edge_full = v1_res["edge_shift"]["full"]
    v1_u_full = v1_res["u_shape"]["full"]
    v1_u_b = v1_res["u_shape"]["currier_b_match"]
    v1_edit_b = v1_res["one_edit"]["currier_b_k500"]
    v1_kn_b5 = v1_res["five_g_kn"]["currier_b_minlen5"]
    v1_kn_b4 = v1_res["five_g_kn"]["currier_b_minlen4"]

    classifications: dict[str, dict[str, Any]] = {
        "REG_01_AE_RIGHT_CONTEXT": {
            "status": (
                "TRANSCRIPTION_INVARIANT"
                if (v1_has_ae_equiv and v1_rc_full["blind_min_perm_p"] < 0.01)
                else "EVA_ARTIFACT"
            ),
            "zl_metric": f"a<->e RightCos={zl_res['right_context']['full']['ae_right_cos']:.4f}, blindMin={zl_res['right_context']['full']['blind_min_right_cos']:.4f}",
            "v101_metric": (
                f"blindMin={v1_rc_full['blind_min_right_cos']:.4f} ({v1_rc_full['blind_min_pair']}, LeftCos={v1_rc_full['blind_min_left_cos']:.3f}, "
                f"{v1_rc_full['blind_min_perm_p_str']}); a<->c RightCos={v1_ac_pair['right_cos']:.4f} (LeftCos={v1_ac_pair['left_cos']:.3f}); "
                f"n_comp_pairs={len(v1_rc_full['complementary_pairs_lt005_leftgt025'])}"
            ),
            "v101_ae_equivalent_pair": v1_ac_pair,
            "v101_aligned_enriched_pair": v1_aligned_ae_pair,
        },
        "REG_02A_LINE_FINAL_GLYPH_JUMP": {
            "status": (
                "TRANSCRIPTION_INVARIANT"
                if (v1_edge_full["max_jump_pp"] >= 5.0 and v1_edge_full["max_jump_perm_p"] < 0.01)
                else "EVA_ARTIFACT"
            ),
            "zl_metric": f"-m jump Full={zl_res['edge_shift']['full']['m_jump_pp']:+.2f}pp (B_6k={zl_res['edge_shift']['currier_b_match']['m_jump_pp']:+.2f}pp)",
            "v101_metric": f"-{v1_edge_full['max_jump_glyph']} jump Full={v1_edge_full['max_jump_pp']:+.2f}pp (B_6k={v1_edge_b['max_jump_pp']:+.2f}pp, {v1_edge_full['max_jump_perm_p_str']})",
        },
        "REG_02B_RIGHT_MARGIN_SHORTENING": {
            "status": (
                "TRANSCRIPTION_INVARIANT"
                if (v1_edge_full["len_delta_glyphs"] <= -0.10 and v1_edge_full["len_perm_p"] < 0.01)
                else "EVA_ARTIFACT"
            ),
            "zl_metric": f"LenDelta Full={zl_res['edge_shift']['full']['len_delta_glyphs']:+.3f}ch (B_6k={zl_res['edge_shift']['currier_b_match']['len_delta_glyphs']:+.3f}ch)",
            "v101_metric": f"LenDelta Full={v1_edge_full['len_delta_glyphs']:+.3f}g (B_6k={v1_edge_b['len_delta_glyphs']:+.3f}g, MWU {v1_edge_full['len_mwu_p_str']}, perm {v1_edge_full['len_perm_p_str']})",
        },
        "REG_03_U_SHAPE_LINE_ENTROPY": {
            "status": (
                "TRANSCRIPTION_INVARIANT"
                if (v1_u_full["u_excess_bits"] >= 0.10 and v1_u_full["u_perm_p"] < 0.01)
                else "EVA_ARTIFACT"
            ),
            "zl_metric": f"U-Ex Full={zl_res['u_shape']['full']['u_excess_bits']:+.3f}b (B_6k={zl_res['u_shape']['currier_b_match']['u_excess_bits']:+.3f}b)",
            "v101_metric": f"U-Ex Full={v1_u_full['u_excess_bits']:+.3f}b (B_6k={v1_u_b['u_excess_bits']:+.3f}b, {v1_u_full['u_perm_p_str']})",
        },
        "REG_04_ONE_EDIT_STAR_TOPOLOGY": {
            "status": (
                "TRANSCRIPTION_INVARIANT"
                if (v1_edit_b["giant_cc_frac"] >= 0.65 and v1_edit_b["mean_degree"] >= 3.0)
                else "EVA_ARTIFACT"
            ),
            "zl_metric": f"B_6k K=500 GCC={zl_res['one_edit']['currier_b_k500']['giant_cc_frac']:.3f}, MeanDeg={zl_res['one_edit']['currier_b_k500']['mean_degree']:.2f}, Clust={zl_res['one_edit']['currier_b_k500']['clustering_coeff']:.3f}",
            "v101_metric": f"B_6k K=500 GCC={v1_edit_b['giant_cc_frac']:.3f}, MeanDeg={v1_edit_b['mean_degree']:.2f}, MaxDeg={v1_edit_b['max_degree']}, Clust={v1_edit_b['clustering_coeff']:.3f}, Assort={v1_edit_b['assortativity']:+.3f}",
        },
        "REG_5GKN_3WAY_PERSISTENCE": {
            "status": (
                "TRANSCRIPTION_INVARIANT"
                if (
                    (v1_kn_b5["mh_or_mean"] >= 1.5 and v1_kn_b5["p_val_median"] < 0.01)
                    or (v1_kn_b4["mh_or_mean"] >= 1.5 and v1_kn_b4["p_val_median"] < 0.01)
                )
                else "EVA_ARTIFACT"
            ),
            "zl_metric": f"B_6k minlen5 OR={zl_res['five_g_kn']['currier_b_minlen5']['mh_or_mean']:.2f}+/-{zl_res['five_g_kn']['currier_b_minlen5']['mh_or_sd']:.2f} (Z={zl_res['five_g_kn']['currier_b_minlen5']['cmh_z_mean']:+.2f})",
            "v101_metric": (
                f"B_6k minlen5 OR={v1_kn_b5['mh_or_mean']:.2f}+/-{v1_kn_b5['mh_or_sd']:.2f} (Z={v1_kn_b5['cmh_z_mean']:+.2f}) | "
                f"minlen4(quantile-matched) OR={v1_kn_b4['mh_or_mean']:.2f}+/-{v1_kn_b4['mh_or_sd']:.2f} (Z={v1_kn_b4['cmh_z_mean']:+.2f})"
            ),
        },
    }

    p_entries: list[dict[str, Any]] = [
        {"test_id": "E2_2_V101_BLINDMIN_RC", "metric": "v101_blind_min_right_cos_full", "p_val": v1_rc_full["blind_min_perm_p"]},
        {"test_id": "E2_2_ZL_BLINDMIN_RC", "metric": "zl_blind_min_right_cos_full", "p_val": zl_res["right_context"]["full"]["blind_min_perm_p"]},
        {"test_id": "E2_2_V101_EDGE_JUMP", "metric": "v101_max_final_glyph_jump_full", "p_val": v1_edge_full["max_jump_perm_p"]},
        {"test_id": "E2_2_V101_EDGE_JUMP_B6K", "metric": "v101_max_final_glyph_jump_b6k", "p_val": v1_edge_b["max_jump_perm_p"]},
        {"test_id": "E2_2_V101_LEN_SHORT", "metric": "v101_right_margin_shortening_full", "p_val": v1_edge_full["len_perm_p"]},
        {"test_id": "E2_2_V101_LEN_SHORT_MWU", "metric": "v101_right_margin_shortening_mwu", "p_val": v1_edge_full["len_mwu_p"]},
        {"test_id": "E2_2_V101_USHAPE_FULL", "metric": "v101_u_shape_entropy_full", "p_val": v1_u_full["u_perm_p"]},
        {"test_id": "E2_2_V101_USHAPE_B6K", "metric": "v101_u_shape_entropy_b6k", "p_val": v1_u_b["u_perm_p"]},
        {"test_id": "E2_2_V101_5GKN_B_ML5", "metric": "v101_5g_kn_currier_b_minlen5", "p_val": v1_kn_b5["p_val_median"]},
        {"test_id": "E2_2_V101_5GKN_B_ML4", "metric": "v101_5g_kn_currier_b_minlen4", "p_val": v1_kn_b4["p_val_median"]},
        {"test_id": "E2_2_V101_5GKN_A_ML5", "metric": "v101_5g_kn_currier_a_minlen5", "p_val": v1_res["five_g_kn"]["currier_a_minlen5"]["p_val_median"]},
        {"test_id": "E2_2_ZL_5GKN_B_ML5", "metric": "zl_5g_kn_currier_b_minlen5", "p_val": zl_res["five_g_kn"]["currier_b_minlen5"]["p_val_median"]},
    ]

    return {
        "track": "E2.2",
        "seeds": list(seeds),
        "n_match": n_match,
        "n_perms": n_perms,
        "eva_v101_correspondence": correspondence,
        "zl3b_n": zl_res,
        "v101": v1_res,
        "classifications": classifications,
        "p_entries": p_entries,
    }


def format_e2_2_report(res: dict[str, Any], q_lookup: dict[str, float]) -> str:
    """Format verbatim Track E2.2 report for reports/raw_stdout/e2_2_eva_vs_v101.txt."""
    lines: list[str] = []
    lines.append("=" * 124)
    lines.append("EXPERIMENT E2 — TRACK E2.2: NON-EVA DUAL-TRANSCRIPTION REPLICATION (v101 GC2a-n vs ZL3b-n EVA)")
    lines.append("=" * 124)
    z = res["zl3b_n"]
    v = res["v101"]
    c = res["eva_v101_correspondence"]
    lines.append(
        f"Seeds: {res['seeds'][0]}..{res['seeds'][-1]} (n={len(res['seeds'])}) | Matched N={res['n_match']} | 1-Edit K={PARITY_K_ONE_EDIT} | Perms={res['n_perms']}"
    )
    lines.append(
        f"ZL3b-n SHA256={z['source_sha256'][:16]}... (N_full={z['n_full_running_ge3']}) | "
        f"v101 SHA256={v['source_sha256'][:16]}... (N_full={v['n_full_running_ge3']})"
    )
    lines.append(
        f"Empirical Line Alignment ({c['n_aligned_lines']} 1:1 lines, {c['n_aligned_tokens']} toks): "
        f"mean_len ZL={c['mean_glyph_len_zl']:.2f}ch vs v101={c['mean_glyph_len_v101']:.2f}g | "
        f"frac(len>=5) ZL={100*c['frac_len_ge5_zl']:.1f}% vs v101={100*c['frac_len_ge5_v101']:.1f}% (v101 len>=4={100*c['frac_len_ge4_v101']:.1f}%)"
    )
    lines.append(f"  Empirical Final-Glyph Map (EVA -> top v101): {c['final_glyph_correspondence']}")
    lines.append(f"  v101 Glyphs Enriched in EVA 'a'-only words:  {c['v101_glyphs_enriched_in_EVA_a_only']}")
    lines.append(f"  v101 Glyphs Enriched in EVA 'e'-only words:  {c['v101_glyphs_enriched_in_EVA_e_only']}")
    lines.append("-" * 124)
    lines.append("1. SIDE-BY-SIDE METRIC COMPARISON (ZL3b-n vs v101)")
    lines.append("-" * 124)
    lines.append(
        f"{'Diagnostic / Slice':<34} {'ZL3b-n (EVA)':<42} {'v101 (GC2a-n)':<44}"
    )
    lines.append("-" * 124)
    z_rc, v_rc = z["right_context"]["full"], v["right_context"]["full"]
    lines.append(
        f"{'Top-15 blindMin Right-Cos (Full)':<34} "
        f"{z_rc['blind_min_right_cos']:.4f} ({z_rc['blind_min_pair']}, null={z_rc['null_blind_min_mean']:.3f}, q={q_lookup.get('E2_2_ZL_BLINDMIN_RC', float('nan')):.4g}): "
        f"{'':<1}"
    )
    lines.append(
        f"{'  -> v101 Full Top-15 blindMin':<34} {'':<42} "
        f"{v_rc['blind_min_right_cos']:.4f} ({v_rc['blind_min_pair']}, Left={v_rc['blind_min_left_cos']:.3f}, null={v_rc['null_blind_min_mean']:.3f}, q={q_lookup.get('E2_2_V101_BLINDMIN_RC', float('nan')):.4g})"
    )
    lines.append(
        f"  v101 Complementary Pairs (RightCos<0.05 & LeftCos>0.25): "
        f"{[(p['pair'], round(p['right_cos'], 4), round(p['left_cos'], 3)) for p in v_rc['complementary_pairs_lt005_leftgt025'][:6]]}"
    )
    z_ef, v_ef = z["edge_shift"]["full"], v["edge_shift"]["full"]
    z_eb, v_eb = z["edge_shift"]["currier_b_match"], v["edge_shift"]["currier_b_match"]
    lines.append(
        f"{'Line-Final Max Jump (Full)':<34} "
        f"'-{z_ef['max_jump_glyph']}' {z_ef['max_jump_pp']:+.2f}pp (sum={z_ef['conservation_sum_pp']:+.1e})          "
        f"'-{v_ef['max_jump_glyph']}' {v_ef['max_jump_pp']:+.2f}pp ({v_ef['max_jump_perm_p_str']}, q={q_lookup.get('E2_2_V101_EDGE_JUMP', float('nan')):.4g})"
    )
    lines.append(
        f"{'Line-Final Max Jump (B N=6000)':<34} "
        f"'-{z_eb['max_jump_glyph']}' {z_eb['max_jump_pp']:+.2f}pp                               "
        f"'-{v_eb['max_jump_glyph']}' {v_eb['max_jump_pp']:+.2f}pp ({v_eb['max_jump_perm_p_str']}, q={q_lookup.get('E2_2_V101_EDGE_JUMP_B6K', float('nan')):.4g})"
    )
    lines.append(
        f"  v101 Top-3 Rising Final Glyphs:  {v_ef['top3_rising_pp']} | Top-3 Falling: {v_ef['top3_falling_pp']}"
    )
    lines.append(
        f"{'Right-Margin Shortening (Full)':<34} "
        f"{z_ef['len_delta_glyphs']:+.3f}ch ({z_ef['len_body_mean']:.3f}->{z_ef['len_final_mean']:.3f})               "
        f"{v_ef['len_delta_glyphs']:+.3f}g ({v_ef['len_body_mean']:.3f}->{v_ef['len_final_mean']:.3f}, q={q_lookup.get('E2_2_V101_LEN_SHORT', float('nan')):.4g})"
    )
    z_uf, v_uf = z["u_shape"]["full"], v["u_shape"]["full"]
    z_ub, v_ub = z["u_shape"]["currier_b_match"], v["u_shape"]["currier_b_match"]
    lines.append(
        f"{'U-Shape Line Entropy (Full)':<34} "
        f"Ex={z_uf['u_excess_bits']:+.3f}b ({z_uf['h_init_bits']:.2f}/{z_uf['h_body_mid_bits']:.2f}/{z_uf['h_final_bits']:.2f})        "
        f"Ex={v_uf['u_excess_bits']:+.3f}b ({v_uf['h_init_bits']:.2f}/{v_uf['h_body_mid_bits']:.2f}/{v_uf['h_final_bits']:.2f}, q={q_lookup.get('E2_2_V101_USHAPE_FULL', float('nan')):.4g})"
    )
    lines.append(
        f"{'U-Shape Line Entropy (B N=6000)':<34} "
        f"Ex={z_ub['u_excess_bits']:+.3f}b ({z_ub['h_init_bits']:.2f}/{z_ub['h_body_mid_bits']:.2f}/{z_ub['h_final_bits']:.2f})        "
        f"Ex={v_ub['u_excess_bits']:+.3f}b ({v_ub['h_init_bits']:.2f}/{v_ub['h_body_mid_bits']:.2f}/{v_ub['h_final_bits']:.2f}, q={q_lookup.get('E2_2_V101_USHAPE_B6K', float('nan')):.4g})"
    )
    z_1b, v_1b = z["one_edit"]["currier_b_k500"], v["one_edit"]["currier_b_k500"]
    z_1a, v_1a = z["one_edit"]["currier_a_k500"], v["one_edit"]["currier_a_k500"]
    lines.append(
        f"{'1-Edit Star (B N=6000, K=500)':<34} "
        f"GCC={z_1b['giant_cc_frac']:.3f} Deg={z_1b['mean_degree']:.2f} Max={z_1b['max_degree']} Cl={z_1b['clustering_coeff']:.3f} As={z_1b['assortativity']:+.2f}   "
        f"GCC={v_1b['giant_cc_frac']:.3f} Deg={v_1b['mean_degree']:.2f} Max={v_1b['max_degree']} Cl={v_1b['clustering_coeff']:.3f} As={v_1b['assortativity']:+.2f}"
    )
    lines.append(
        f"{'1-Edit Star (A N=6000, K=500)':<34} "
        f"GCC={z_1a['giant_cc_frac']:.3f} Deg={z_1a['mean_degree']:.2f} Max={z_1a['max_degree']} Cl={z_1a['clustering_coeff']:.3f} As={z_1a['assortativity']:+.2f}   "
        f"GCC={v_1a['giant_cc_frac']:.3f} Deg={v_1a['mean_degree']:.2f} Max={v_1a['max_degree']} Cl={v_1a['clustering_coeff']:.3f} As={v_1a['assortativity']:+.2f}"
    )
    z_k5b, v_k5b = z["five_g_kn"]["currier_b_minlen5"], v["five_g_kn"]["currier_b_minlen5"]
    z_k4b, v_k4b = z["five_g_kn"]["currier_b_minlen4"], v["five_g_kn"]["currier_b_minlen4"]
    z_k5a, v_k5a = z["five_g_kn"]["currier_a_minlen5"], v["five_g_kn"]["currier_a_minlen5"]
    lines.append(
        f"{'5g KN 3-Way (B N=6k, minlen=5)':<34} "
        f"OR={z_k5b['mh_or_mean']:.2f}+/-{z_k5b['mh_or_sd']:.2f} Z={z_k5b['cmh_z_mean']:+.2f} (q={q_lookup.get('E2_2_ZL_5GKN_B_ML5', float('nan')):.3g})      "
        f"OR={v_k5b['mh_or_mean']:.2f}+/-{v_k5b['mh_or_sd']:.2f} Z={v_k5b['cmh_z_mean']:+.2f} (q={q_lookup.get('E2_2_V101_5GKN_B_ML5', float('nan')):.3g})"
    )
    lines.append(
        f"{'5g KN 3-Way (B N=6k, minlen=4)':<34} "
        f"OR={z_k4b['mh_or_mean']:.2f}+/-{z_k4b['mh_or_sd']:.2f} Z={z_k4b['cmh_z_mean']:+.2f}                  "
        f"OR={v_k4b['mh_or_mean']:.2f}+/-{v_k4b['mh_or_sd']:.2f} Z={v_k4b['cmh_z_mean']:+.2f} (q={q_lookup.get('E2_2_V101_5GKN_B_ML4', float('nan')):.3g})"
    )
    lines.append(
        f"{'5g KN 3-Way (A N=6k, minlen=5)':<34} "
        f"OR={z_k5a['mh_or_mean']:.2f}+/-{z_k5a['mh_or_sd']:.2f} Z={z_k5a['cmh_z_mean']:+.2f}                  "
        f"OR={v_k5a['mh_or_mean']:.2f}+/-{v_k5a['mh_or_sd']:.2f} Z={v_k5a['cmh_z_mean']:+.2f} (q={q_lookup.get('E2_2_V101_5GKN_A_ML5', float('nan')):.3g})"
    )
    lines.append("-" * 124)
    lines.append("2. PRE-REGISTERED TRANSCRIPTION CLASSIFICATION (TRANSCRIPTION_INVARIANT vs EVA_ARTIFACT)")
    lines.append("-" * 124)
    for reg_id, info in res["classifications"].items():
        lines.append(f"  [{reg_id:<30}] => {info['status']:<24} | {info['v101_metric']}")
    lines.append("=" * 124)
    return "\n".join(lines) + "\n"
