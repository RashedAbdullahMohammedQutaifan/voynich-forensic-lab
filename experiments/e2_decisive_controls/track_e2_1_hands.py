"""Track E2.1 — Within-Scribe Control (H3_A vs H3_B) & Full 5-Hand Audit (H1..H5).

Separates scribe style from Currier A/B dialect register using:
  1. Natural within-scribe control H3(Currier A) [f58r/v] vs H3(Currier B) [28 folios]
     via get_h3_within_scribe_slices() on BOTH canonical.json (ZL3b-n) and
     canonical_v101.json (v101).
  2. Dual matched-size H3_B controls across 10 seeds (42..51):
       (a) random intact un-truncated lines matched to exact N(H3_A) & 80 lines, AND
       (b) physically contiguous ~2-folio intact blocks from H3_B (f103r..f116r)
           controlling for cross-folio lexical diversity inflation.
  3. Full 5-hand audit explicitly including previously omitted H4 (zodiac f67r1..f73v,
     Currier=None, running @Cc/@Ri/@Ro vs @Lz labels separated) and H5 (f41r..f66v,
     Currier=B), alongside H1, H2, H3, and H_@.
  4. Folio-clustered statsmodels OLS variance decomposition separating Currier (B vs A)
     from Scribe Hand (H1, H2, H5 vs H3), identifiable because H3 spans both registers.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import polars as pl
import statsmodels.formula.api as smf
from scipy.spatial.distance import jensenshannon
from statsmodels.stats.proportion import proportion_confint

from experiments.e2_decisive_controls import E2_N_PERMS, E2_SEEDS
from experiments.e2_decisive_controls.common import (
    BOS_SYM,
    CANONICAL_V101_PATH,
    CANONICAL_ZL_PATH,
    EOS_SYM,
    TenStateSlotFSA,
    diag_edge_shift_glyphs,
    diag_right_context_glyphs,
    diag_u_shape_entropy_lines,
    group_tokens_to_line_records,
    load_canonical,
    load_canonical_polars,
    mean_sd,
    sample_contiguous_folio_block,
    sample_matched_whole_lines,
    tokenize_glyphs,
)
from prep.clean import get_h3_within_scribe_slices
from voynich_lab.ledger import format_exact_p, perm_p_bound


# ---------------------------------------------------------------------------
# Helpers: ed_ratio, Permutation Tests, and Alphabet-Agnostic Bigram JSD
# ---------------------------------------------------------------------------
def compute_ed_ratio(tokens: Sequence[str], *, alphabet: str = "eva") -> dict[str, Any]:
    """Compute canonical Cycle 7A/14C/15C ed_ratio = count('ed') / (count('ed') + count('al')).

    For v101, also computes the aligned v101 digraph proxy ('c8' or 'c7' vs 'ae') empirically.
    """
    n = len(tokens)
    if alphabet == "eva":
        c_ed = sum(1 for w in tokens if "ed" in w)
        c_al = sum(1 for w in tokens if "al" in w)
        c_ar = sum(1 for w in tokens if "ar" in w)
        denom = c_ed + c_al
        denom_alr = c_ed + c_al + c_ar
        ratio = float(c_ed / denom) if denom > 0 else float("nan")
        ratio_alr = float(c_ed / denom_alr) if denom_alr > 0 else float("nan")
        if denom > 0:
            ci_lo, ci_hi = proportion_confint(c_ed, denom, alpha=0.05, method="wilson")
        else:
            ci_lo, ci_hi = float("nan"), float("nan")
        return {
            "n_tokens": n,
            "c_ed": int(c_ed),
            "c_al": int(c_al),
            "c_ar": int(c_ar),
            "ed_ratio": ratio,
            "ed_ratio_ci95": [float(ci_lo), float(ci_hi)],
            "ed_over_ed_al_ar": ratio_alr,
            "ed_rate_per_tok": float(c_ed / max(1, n)),
        }

    # v101: EVA 'e' -> 'c'/'C', EVA 'd' -> '8'/'7', EVA 'al' -> 'ae'
    c_v_ed = sum(1 for w in tokens if ("c8" in w or "C8" in w or "c7" in w or "C7" in w))
    c_v_al = sum(1 for w in tokens if "ae" in w)
    denom = c_v_ed + c_v_al
    ratio = float(c_v_ed / denom) if denom > 0 else float("nan")
    if denom > 0:
        ci_lo, ci_hi = proportion_confint(c_v_ed, denom, alpha=0.05, method="wilson")
    else:
        ci_lo, ci_hi = float("nan"), float("nan")
    return {
        "n_tokens": n,
        "c_ed": int(c_v_ed),
        "c_al": int(c_v_al),
        "ed_ratio": ratio,
        "ed_ratio_ci95": [float(ci_lo), float(ci_hi)],
        "ed_rate_per_tok": float(c_v_ed / max(1, n)),
    }


def perm_test_proportion_diff(
    k1: int,
    n1: int,
    k2: int,
    n2: int,
    *,
    seed: int,
    n_perms: int = E2_N_PERMS,
) -> dict[str, Any]:
    """Two-sample hypergeometric permutation test on proportion difference (p2 - p1)."""
    if n1 == 0 or n2 == 0:
        return {"diff": float("nan"), "perm_p": 1.0, "perm_p_str": "p = 1.0 (empty group)"}
    p1 = k1 / n1
    p2 = k2 / n2
    obs_diff = p2 - p1
    tot_k = k1 + k2
    tot_n = n1 + n2
    if tot_k == 0 or tot_k == tot_n:
        return {"diff": float(obs_diff), "perm_p": 1.0, "perm_p_str": f"p = 1.0 (k={n_perms}/{n_perms})"}
    rng = np.random.default_rng(seed)
    k2_null = rng.hypergeometric(ngood=tot_k, nbad=tot_n - tot_k, nsample=n2, size=n_perms)
    k1_null = tot_k - k2_null
    null_diffs = (k2_null / n2) - (k1_null / n1)
    k_ext = int(np.sum(np.abs(null_diffs) >= abs(obs_diff) - 1e-12))
    p_val, p_str = perm_p_bound(k_ext, n_perms)
    return {"diff": float(obs_diff), "perm_p": p_val, "perm_p_str": p_str}


def perm_test_arc_weight_diff(
    tokens_a: Sequence[str],
    tokens_b: Sequence[str],
    fsa_ref: TenStateSlotFSA,
    *,
    seed: int,
    n_perms: int = E2_N_PERMS,
) -> dict[str, Any]:
    """Exact token-level permutation test on V_E->CODA_DY and V_OA->BRIDGE expected arc shares."""
    # Precompute expected per-word arc contributions under the shared universal FSA (fast O(|V|))
    all_types = set(tokens_a) | set(tokens_b)
    word_stats: dict[str, tuple[float, float, float, float]] = {}
    for w in all_types:
        if not w:
            word_stats[w] = (0.0, 0.0, 0.0, 0.0)
            continue
        p_w, fwd, bwd, matches_at = fsa_ref._forward_backward_word(w)
        if p_w <= 0.0:
            word_stats[w] = (0.0, 0.0, 0.0, 0.0)
            continue
        inv_p = 1.0 / p_w
        lw = len(w)
        tot_tr = 0.0
        ve_dy = 0.0
        on_ve = 0.0
        voa_br = 0.0
        # Indices: ONSET=2, V_E=3, V_OA=4, BRIDGE=5, CODA_DY=8, END=9
        for pos in range(lw):
            cur = fwd[pos]
            if not cur:
                continue
            for s_v, ci, end_pos, chunk in matches_at[pos]:
                b_v = bwd[end_pos].get(s_v, 0.0)
                if b_v <= 0.0:
                    continue
                e_p = fsa_ref.emit_mat[s_v][ci]
                for s_u, f_u in cur.items():
                    t_p = fsa_ref.trans_mat[s_u][s_v]
                    if t_p > 0.0:
                        post = inv_p * f_u * t_p * e_p * b_v
                        tot_tr += post
                        if s_u == 3 and s_v == 8:
                            ve_dy += post
                        elif s_u == 2 and s_v == 3:
                            on_ve += post
                        elif s_u == 4 and s_v == 5:
                            voa_br += post
        for s_u, f_u in fwd[lw].items():
            t_end = fsa_ref.trans_prob.get((s_u, 9), 0.0)
            if t_end > 0.0:
                tot_tr += inv_p * f_u * t_end
        word_stats[w] = (tot_tr, ve_dy, on_ve, voa_br)

    arr_a = np.array([word_stats[w] for w in tokens_a], dtype=np.float64)
    arr_b = np.array([word_stats[w] for w in tokens_b], dtype=np.float64)
    sum_a = arr_a.sum(axis=0)
    sum_b = arr_b.sum(axis=0)

    def _shares(s: np.ndarray) -> tuple[float, float, float]:
        denom = max(1e-12, float(s[0]))
        return 100.0 * float(s[1]) / denom, 100.0 * float(s[2]) / denom, 100.0 * float(s[3]) / denom

    ve_a, on_a, voa_a = _shares(sum_a)
    ve_b, on_b, voa_b = _shares(sum_b)
    d_ve = ve_b - ve_a
    d_on = on_b - on_a
    d_voa = voa_b - voa_a

    pooled = np.vstack([arr_a, arr_b])
    n_tot = pooled.shape[0]
    n_a = arr_a.shape[0]
    total_vec = pooled.sum(axis=0)
    rng = np.random.default_rng(seed + 888)

    k_ve = k_on = k_voa = 0
    for _ in range(n_perms):
        idx_a = rng.choice(n_tot, size=n_a, replace=False)
        sa = pooled[idx_a].sum(axis=0)
        sb = total_vec - sa
        n_ve_a, n_on_a, n_voa_a = _shares(sa)
        n_ve_b, n_on_b, n_voa_b = _shares(sb)
        if abs((n_ve_b - n_ve_a)) >= abs(d_ve) - 1e-12:
            k_ve += 1
        if abs((n_on_b - n_on_a)) >= abs(d_on) - 1e-12:
            k_on += 1
        if abs((n_voa_b - n_voa_a)) >= abs(d_voa) - 1e-12:
            k_voa += 1

    p_ve, p_ve_s = perm_p_bound(k_ve, n_perms)
    p_on, p_on_s = perm_p_bound(k_on, n_perms)
    p_voa, p_voa_s = perm_p_bound(k_voa, n_perms)
    return {
        "ve_to_coda_dy_a_pct": ve_a,
        "ve_to_coda_dy_b_pct": ve_b,
        "ve_to_coda_dy_delta_pp": d_ve,
        "ve_to_coda_dy_perm_p": p_ve,
        "ve_to_coda_dy_perm_p_str": p_ve_s,
        "onset_to_ve_a_pct": on_a,
        "onset_to_ve_b_pct": on_b,
        "onset_to_ve_delta_pp": d_on,
        "onset_to_ve_perm_p": p_on,
        "onset_to_ve_perm_p_str": p_on_s,
        "voa_to_bridge_a_pct": voa_a,
        "voa_to_bridge_b_pct": voa_b,
        "voa_to_bridge_delta_pp": d_voa,
        "voa_to_bridge_perm_p": p_voa,
        "voa_to_bridge_perm_p_str": p_voa_s,
    }


def glyph_bigram_jsd(
    tokens_1: Sequence[str],
    tokens_2: Sequence[str],
    *,
    alphabet: str,
) -> float:
    """Alphabet-agnostic Jensen-Shannon distance between atomic-glyph bigram distributions."""
    c1: Counter[tuple[str, str]] = Counter()
    c2: Counter[tuple[str, str]] = Counter()
    for w in tokens_1:
        seq = (BOS_SYM,) + tokenize_glyphs(w, alphabet) + (EOS_SYM,)
        for i in range(len(seq) - 1):
            c1[(seq[i], seq[i + 1])] += 1
    for w in tokens_2:
        seq = (BOS_SYM,) + tokenize_glyphs(w, alphabet) + (EOS_SYM,)
        for i in range(len(seq) - 1):
            c2[(seq[i], seq[i + 1])] += 1
    keys = sorted(set(c1.keys()) | set(c2.keys()))
    v1 = np.array([c1[k] for k in keys], dtype=np.float64)
    v2 = np.array([c2[k] for k in keys], dtype=np.float64)
    v1 /= max(1.0, v1.sum())
    v2 /= max(1.0, v2.sum())
    return float(jensenshannon(v1, v2, base=2.0))


def _evaluate_slice_metrics(
    lines: Sequence[Sequence[str]],
    *,
    alphabet: str,
    seed: int,
    n_perms: int,
    universal_fsa: TenStateSlotFSA | None = None,
) -> dict[str, Any]:
    flat = [w for l in lines for w in l]
    ed = compute_ed_ratio(flat, alphabet=alphabet)
    rc = diag_right_context_glyphs(
        flat, alphabet=alphabet, top_k=15, n_perms=n_perms, seed=seed, run_perm_null=False
    )
    edge = diag_edge_shift_glyphs(
        lines,
        alphabet=alphabet,
        target_glyph="m" if alphabet == "eva" else "p",
        seed=seed,
        n_perms=n_perms,
    )
    ushape = diag_u_shape_entropy_lines(lines, seed=seed, n_perms=n_perms)
    fsa_arcs: dict[str, Any] | None = None
    if alphabet == "eva" and universal_fsa is not None:
        fsa_arcs = universal_fsa.dialect_arc_weights(flat)
    return {
        "n_tokens": len(flat),
        "n_lines": len(lines),
        "ed": ed,
        "right_cos": {
            "ae_right_cos": rc["ae_right_cos"],
            "ae_left_cos": rc["ae_left_cos"],
            "blind_min_right_cos": rc["blind_min_right_cos"],
            "blind_min_pair": rc["blind_min_pair"],
        },
        "edge": {
            "m_body_pct": edge["m_body_pct"],
            "m_final_pct": edge["m_final_pct"],
            "m_jump_pp": edge["m_jump_pp"],
            "m_perm_p": edge["m_perm_p"],
            "m_perm_p_str": edge["m_perm_p_str"],
            "max_jump_glyph": edge["max_jump_glyph"],
            "max_jump_pp": edge["max_jump_pp"],
            "max_jump_perm_p": edge["max_jump_perm_p"],
            "len_body_mean": edge["len_body_mean"],
            "len_final_mean": edge["len_final_mean"],
            "len_delta_glyphs": edge["len_delta_glyphs"],
            "len_mwu_p": edge["len_mwu_p"],
            "len_perm_p": edge["len_perm_p"],
        },
        "u_shape": ushape,
        "fsa_arcs": fsa_arcs,
    }


def _run_h3_within_scribe_for_corpus(
    canonical_data: dict[str, Any],
    *,
    alphabet: str,
    seeds: Sequence[int],
    n_perms: int,
    universal_fsa: TenStateSlotFSA | None,
) -> dict[str, Any]:
    """Run full + matched random intact lines + matched contiguous ~2-folio block H3_A vs H3_B."""
    slices = get_h3_within_scribe_slices(
        canonical_data, running_text_only=True, exclude_illegible=True
    )
    raw_h3_counts = canonical_data["summary"]["h3_within_scribe_counts"]

    h3_a_recs = group_tokens_to_line_records(slices["H3_A"], min_line_len=3)
    h3_b_recs = group_tokens_to_line_records(slices["H3_B"], min_line_len=3)

    h3_a_lines = [r["tokens"] for r in h3_a_recs]
    h3_b_lines_all = [r["tokens"] for r in h3_b_recs]

    n_a_toks = sum(len(l) for l in h3_a_lines)
    n_a_lines = len(h3_a_lines)

    eval_h3_a = _evaluate_slice_metrics(
        h3_a_lines, alphabet=alphabet, seed=seeds[0], n_perms=n_perms, universal_fsa=universal_fsa
    )
    eval_h3_b_full = _evaluate_slice_metrics(
        h3_b_lines_all, alphabet=alphabet, seed=seeds[0], n_perms=n_perms, universal_fsa=universal_fsa
    )

    # Exact permutation test on Full H3_A vs Full H3_B ed_ratio
    ed_perm_full = perm_test_proportion_diff(
        eval_h3_a["ed"]["c_ed"],
        eval_h3_a["ed"]["c_ed"] + eval_h3_a["ed"]["c_al"],
        eval_h3_b_full["ed"]["c_ed"],
        eval_h3_b_full["ed"]["c_ed"] + eval_h3_b_full["ed"]["c_al"],
        seed=seeds[0] + 11,
        n_perms=n_perms,
    )

    # Exact permutation test on Full H3_A vs Full H3_B FSA dialect arcs (EVA only)
    fsa_arc_perm: dict[str, Any] | None = None
    h3_arc_jaccard: float | None = None
    if alphabet == "eva" and universal_fsa is not None:
        flat_a = [w for l in h3_a_lines for w in l]
        flat_b = [w for l in h3_b_lines_all for w in l]
        fsa_arc_perm = perm_test_arc_weight_diff(
            flat_a, flat_b, universal_fsa, seed=seeds[0] + 19, n_perms=n_perms
        )
        arcs_a = set(eval_h3_a["fsa_arcs"]["active_arcs"])
        arcs_b = set(eval_h3_b_full["fsa_arcs"]["active_arcs"])
        h3_arc_jaccard = float(len(arcs_a & arcs_b) / max(1, len(arcs_a | arcs_b)))

    # 10-seed Matched Random Intact Lines from H3_B (exact N_match = n_a_toks, n_a_lines intact lines)
    matched_rand_runs: list[dict[str, Any]] = []
    # 10-seed Matched Contiguous ~2-Folio Blocks from H3_B (f103r..f116r)
    matched_contig_runs: list[dict[str, Any]] = []

    for s_idx, seed in enumerate(seeds):
        rand_lines = sample_matched_whole_lines(
            h3_b_lines_all, target_tokens=n_a_toks, seed=seed, target_lines=n_a_lines
        )
        assert sum(len(l) for l in rand_lines) == n_a_toks
        assert len(rand_lines) == n_a_lines
        m_rand = _evaluate_slice_metrics(
            rand_lines, alphabet=alphabet, seed=seed, n_perms=n_perms, universal_fsa=universal_fsa
        )
        m_rand["seed"] = seed
        m_rand["ed_perm_vs_h3a"] = perm_test_proportion_diff(
            eval_h3_a["ed"]["c_ed"],
            eval_h3_a["ed"]["c_ed"] + eval_h3_a["ed"]["c_al"],
            m_rand["ed"]["c_ed"],
            m_rand["ed"]["c_ed"] + m_rand["ed"]["c_al"],
            seed=seed + 31,
            n_perms=n_perms,
        )
        matched_rand_runs.append(m_rand)

        blk = sample_contiguous_folio_block(
            h3_b_recs, target_tokens=n_a_toks, seed_index=s_idx, total_seeds=len(seeds)
        )
        m_contig = _evaluate_slice_metrics(
            blk["lines"], alphabet=alphabet, seed=seed, n_perms=n_perms, universal_fsa=universal_fsa
        )
        m_contig["seed"] = seed
        m_contig["folios"] = blk["folios"]
        m_contig["token_delta_vs_target"] = blk["token_delta_vs_target"]
        m_contig["ed_perm_vs_h3a"] = perm_test_proportion_diff(
            eval_h3_a["ed"]["c_ed"],
            eval_h3_a["ed"]["c_ed"] + eval_h3_a["ed"]["c_al"],
            m_contig["ed"]["c_ed"],
            m_contig["ed"]["c_ed"] + m_contig["ed"]["c_al"],
            seed=seed + 61,
            n_perms=n_perms,
        )
        matched_contig_runs.append(m_contig)

    def _agg_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
        ed_mu, ed_sd = mean_sd([r["ed"]["ed_ratio"] for r in runs])
        ae_mu, ae_sd = mean_sd([r["right_cos"]["ae_right_cos"] for r in runs])
        bmin_mu, bmin_sd = mean_sd([r["right_cos"]["blind_min_right_cos"] for r in runs])
        m_mu, m_sd = mean_sd([r["edge"]["m_jump_pp"] for r in runs])
        mx_mu, mx_sd = mean_sd([r["edge"]["max_jump_pp"] for r in runs])
        ld_mu, ld_sd = mean_sd([r["edge"]["len_delta_glyphs"] for r in runs])
        u_mu, u_sd = mean_sd([r["u_shape"]["u_excess_bits"] for r in runs])
        u_hinit_mu, _ = mean_sd([r["u_shape"]["h_init_bits"] for r in runs])
        u_hbody_mu, _ = mean_sd([r["u_shape"]["h_body_mid_bits"] for r in runs])
        u_hfin_mu, _ = mean_sd([r["u_shape"]["h_final_bits"] for r in runs])
        ed_gt_frac = sum(
            1 for r in runs if r["ed"]["ed_ratio"] > eval_h3_a["ed"]["ed_ratio"] and r["ed_perm_vs_h3a"]["perm_p"] < 0.01
        ) / len(runs)
        out: dict[str, Any] = {
            "n_seeds": len(runs),
            "n_tokens_range": [min(r["n_tokens"] for r in runs), max(r["n_tokens"] for r in runs)],
            "ed_ratio_mean": ed_mu,
            "ed_ratio_sd": ed_sd,
            "ed_sig_gt_h3a_frac": ed_gt_frac,
            "ed_perm_p_median": float(np.median([r["ed_perm_vs_h3a"]["perm_p"] for r in runs])),
            "ae_right_cos_mean": ae_mu,
            "ae_right_cos_sd": ae_sd,
            "blind_min_right_cos_mean": bmin_mu,
            "blind_min_right_cos_sd": bmin_sd,
            "m_jump_pp_mean": m_mu,
            "m_jump_pp_sd": m_sd,
            "m_perm_p_median": float(np.median([r["edge"]["m_perm_p"] for r in runs])),
            "max_jump_pp_mean": mx_mu,
            "max_jump_pp_sd": mx_sd,
            "len_delta_mean": ld_mu,
            "len_delta_sd": ld_sd,
            "u_excess_mean": u_mu,
            "u_excess_sd": u_sd,
            "u_perm_p_median": float(np.median([r["u_shape"]["u_perm_p"] for r in runs])),
            "h_init_mean": u_hinit_mu,
            "h_body_mid_mean": u_hbody_mu,
            "h_final_mean": u_hfin_mu,
        }
        if alphabet == "eva":
            ve_mu, ve_sd = mean_sd([r["fsa_arcs"]["ve_to_coda_dy_pct"] for r in runs])
            on_mu, on_sd = mean_sd([r["fsa_arcs"]["onset_to_ve_pct"] for r in runs])
            voa_mu, voa_sd = mean_sd([r["fsa_arcs"]["voa_to_bridge_pct"] for r in runs])
            out.update(
                {
                    "ve_to_coda_dy_mean": ve_mu,
                    "ve_to_coda_dy_sd": ve_sd,
                    "onset_to_ve_mean": on_mu,
                    "onset_to_ve_sd": on_sd,
                    "voa_to_bridge_mean": voa_mu,
                    "voa_to_bridge_sd": voa_sd,
                }
            )
        return out

    # Alphabet-agnostic JSD triangulation: is H3_A closer to H1_A (same dialect) or H3_B (same scribe)?
    h1_a_toks = [
        str(t["token"])
        for t in canonical_data["tokens"]
        if t["hand"] == "H1" and t["currier"] == "A" and t["is_running_text"] and not t["has_illegible"]
    ]
    h2_b_toks = [
        str(t["token"])
        for t in canonical_data["tokens"]
        if t["hand"] == "H2" and t["currier"] == "B" and t["is_running_text"] and not t["has_illegible"]
    ]
    h3_a_toks = [str(t["token"]) for t in slices["H3_A"]]
    h3_b_toks = [str(t["token"]) for t in slices["H3_B"]]
    jsd_triangulation = {
        "jsd_H3A_vs_H1A_same_dialect": glyph_bigram_jsd(h3_a_toks, h1_a_toks, alphabet=alphabet),
        "jsd_H3A_vs_H3B_same_scribe": glyph_bigram_jsd(h3_a_toks, h3_b_toks, alphabet=alphabet),
        "jsd_H3B_vs_H2B_same_dialect": glyph_bigram_jsd(h3_b_toks, h2_b_toks, alphabet=alphabet),
        "jsd_H1A_vs_H2B_diff_both": glyph_bigram_jsd(h1_a_toks, h2_b_toks, alphabet=alphabet),
    }

    return {
        "alphabet": alphabet,
        "raw_h3_counts": raw_h3_counts,
        "clean_running_summary": slices["summary"],
        "n_h3_a_ge3": n_a_toks,
        "n_h3_a_lines_ge3": n_a_lines,
        "H3_A": eval_h3_a,
        "H3_B_full": eval_h3_b_full,
        "H3_B_matched_random_lines": _agg_runs(matched_rand_runs),
        "H3_B_matched_contiguous_blocks": _agg_runs(matched_contig_runs),
        "contiguous_block_folios": [r["folios"] for r in matched_contig_runs],
        "ed_perm_full": ed_perm_full,
        "fsa_arc_perm_full": fsa_arc_perm,
        "h3_arc_jaccard": h3_arc_jaccard,
        "jsd_triangulation": jsd_triangulation,
    }


def _audit_all_five_hands_and_regression(
    zl_data: dict[str, Any],
    universal_fsa: TenStateSlotFSA,
    *,
    seed: int,
    n_perms: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Audit H1..H5 (+ H4 labels & H_@) via Polars and run statsmodels folio-clustered OLS."""
    df = load_canonical_polars(CANONICAL_ZL_PATH)
    clean_df = df.filter(~pl.col("has_illegible"))

    # Hand summary table using Polars expressions
    hand_counts_pl = (
        clean_df.group_by(["hand", "currier", "is_running_text"])
        .agg(
            pl.len().alias("n_tokens"),
            pl.col("folio").n_unique().alias("n_folios"),
            pl.col("token_len").mean().alias("mean_len"),
            pl.col("token_len").std(ddof=1).alias("sd_len"),
        )
        .sort(["hand", "currier", "is_running_text"])
    )

    slices_spec = [
        ("H1_A_running", "H1", "A", True),
        ("H2_B_running", "H2", "B", True),
        ("H3_A_running", "H3", "A", True),
        ("H3_B_running", "H3", "B", True),
        ("H4_None_running", "H4", None, True),
        ("H4_None_labels", "H4", None, False),
        ("H5_B_running", "H5", "B", True),
        ("H_@_B_running", "H_@", "B", True),
    ]

    hand_rows: list[dict[str, Any]] = []
    for label, hand, cur, is_run in slices_spec:
        toks = [
            t
            for t in zl_data["tokens"]
            if t["hand"] == hand
            and t["currier"] == cur
            and (t["is_running_text"] if is_run else t["is_label"])
            and not t["has_illegible"]
        ]
        folios = sorted({str(t["folio"]) for t in toks})
        flat = [str(t["token"]) for t in toks]
        ed = compute_ed_ratio(flat, alphabet="eva")
        rc = diag_right_context_glyphs(
            flat, alphabet="eva", top_k=15, n_perms=n_perms, seed=seed, run_perm_null=False
        )
        fsa_eval = universal_fsa.evaluate_words(flat)
        fsa_arcs = universal_fsa.dialect_arc_weights(flat)

        line_recs = group_tokens_to_line_records(toks, min_line_len=3)
        if is_run and len(line_recs) >= 10:
            lines_list = [r["tokens"] for r in line_recs]
            edge = diag_edge_shift_glyphs(lines_list, alphabet="eva", target_glyph="m", seed=seed, n_perms=n_perms)
            ushape = diag_u_shape_entropy_lines(lines_list, seed=seed, n_perms=n_perms)
            edge_out = {
                "m_body_pct": edge["m_body_pct"],
                "m_final_pct": edge["m_final_pct"],
                "m_jump_pp": edge["m_jump_pp"],
                "m_perm_p": edge["m_perm_p"],
                "len_delta_glyphs": edge["len_delta_glyphs"],
                "len_mwu_p": edge["len_mwu_p"],
            }
            u_out = {
                "n_lines_ge3": ushape["n_lines_used"],
                "u_excess_bits": ushape["u_excess_bits"],
                "u_perm_p": ushape["u_perm_p"],
            }
        else:
            edge_out = None
            u_out = None

        hand_rows.append(
            {
                "slice_id": label,
                "hand": hand,
                "currier": str(cur),
                "is_running_text": is_run,
                "n_tokens": len(flat),
                "n_folios": len(folios),
                "folios_sample": folios[:5] + (["..."] if len(folios) > 5 else []),
                "ed_ratio": ed["ed_ratio"],
                "ed_ratio_ci95": ed["ed_ratio_ci95"],
                "ae_right_cos": rc["ae_right_cos"],
                "ae_left_cos": rc["ae_left_cos"],
                "fsa_coverage_pct": fsa_eval["raw_coverage_pct"],
                "ve_to_coda_dy_pct": fsa_arcs["ve_to_coda_dy_pct"],
                "onset_to_ve_pct": fsa_arcs["onset_to_ve_pct"],
                "voa_to_bridge_pct": fsa_arcs["voa_to_bridge_pct"],
                "edge": edge_out,
                "u_shape": u_out,
            }
        )

    # Folio-level dataset for statsmodels OLS decomposing Currier Register vs Scribe Hand
    # Restricted to clean running folios with Currier in {A, B}, Hand in {H1, H2, H3, H5}, N >= 30
    folio_records: list[dict[str, Any]] = []
    by_folio: dict[str, list[dict[str, Any]]] = {}
    for t in zl_data["tokens"]:
        if not t["is_running_text"] or t["has_illegible"]:
            continue
        if t["currier"] not in ("A", "B") or t["hand"] not in ("H1", "H2", "H3", "H5"):
            continue
        by_folio.setdefault(str(t["folio"]), []).append(t)

    for fol, ftoks in sorted(by_folio.items()):
        if len(ftoks) < 30:
            continue
        flat = [str(t["token"]) for t in ftoks]
        ed = compute_ed_ratio(flat, alphabet="eva")
        if math.isnan(ed["ed_ratio"]):
            continue
        arcs = universal_fsa.dialect_arc_weights(flat)
        lrecs = group_tokens_to_line_records(ftoks, min_line_len=3)
        if len(lrecs) >= 3:
            body_l = [w[-1] for r in lrecs for w in r["tokens"][1:-1]]
            fin_l = [r["tokens"][-1][-1] for r in lrecs]
            m_jmp = 100.0 * (sum(c == "m" for c in fin_l) / len(fin_l) - sum(c == "m" for c in body_l) / len(body_l))
        else:
            m_jmp = float("nan")
        folio_records.append(
            {
                "folio": fol,
                "quire": str(ftoks[0]["quire"] or "Q_NONE"),
                "hand": str(ftoks[0]["hand"]),
                "currier": str(ftoks[0]["currier"]),
                "n_tokens": len(flat),
                "ed_ratio": ed["ed_ratio"],
                "ve_dy_pct": arcs["ve_to_coda_dy_pct"],
                "voa_br_pct": arcs["voa_to_bridge_pct"],
                "m_jump_pp": m_jmp,
            }
        )

    pdf_df = pd.DataFrame(folio_records)
    regression_results: dict[str, Any] = {
        "n_folios_modeled": int(len(pdf_df)),
        "polars_hand_summary_rows": int(hand_counts_pl.height),
        "models": {},
    }
    for outcome in ("ed_ratio", "ve_dy_pct", "voa_br_pct", "m_jump_pp"):
        sub_df = pdf_df.dropna(subset=[outcome]).copy()
        # Reference level H3 & Currier A: C(currier)[T.B] is identified strictly by H3_A vs H3_B!
        # Use HC3 heteroskedasticity-robust folio-level SEs (H3_A resides in a single quire, so quire clustering is rank-deficient).
        formula = f"{outcome} ~ C(currier, Treatment(reference='A')) + C(hand, Treatment(reference='H3'))"
        model = smf.ols(formula=formula, data=sub_df).fit(cov_type="HC3")
        # Also fit currier-only vs hand-only R2 for variance decomposition
        r2_full = float(model.rsquared)
        r2_cur_only = float(smf.ols(f"{outcome} ~ C(currier)", data=sub_df).fit().rsquared)
        r2_hand_only = float(smf.ols(f"{outcome} ~ C(hand)", data=sub_df).fit().rsquared)
        cur_key = "C(currier, Treatment(reference='A'))[T.B]"
        cur_beta = float(model.params[cur_key])
        cur_se = float(model.bse[cur_key])
        cur_p_raw = float(model.pvalues[cur_key])
        cur_p, cur_p_str = format_exact_p(cur_p_raw, floor_n=n_perms)
        ci = model.conf_int().loc[cur_key]

        hand_effects: dict[str, dict[str, Any]] = {}
        for h_name in ("H1", "H2", "H5"):
            hk = f"C(hand, Treatment(reference='H3'))[T.{h_name}]"
            if hk in model.params:
                hp, hp_s = format_exact_p(float(model.pvalues[hk]), floor_n=n_perms)
                hand_effects[h_name] = {
                    "beta_vs_H3": float(model.params[hk]),
                    "se_cluster_quire": float(model.bse[hk]),
                    "p_val": hp,
                    "p_str": hp_s,
                }

        regression_results["models"][outcome] = {
            "n_folios": int(len(sub_df)),
            "r2_full": r2_full,
            "r2_currier_only": r2_cur_only,
            "r2_hand_only": r2_hand_only,
            "currier_B_vs_A_beta": cur_beta,
            "currier_B_vs_A_se": cur_se,
            "currier_B_vs_A_ci95": [float(ci[0]), float(ci[1])],
            "currier_B_vs_A_p": cur_p,
            "currier_B_vs_A_p_str": cur_p_str,
            "hand_effects_vs_H3": hand_effects,
        }

    return hand_rows, regression_results


def run_track_e2_1(
    *,
    seeds: Sequence[int] = E2_SEEDS,
    n_perms: int = E2_N_PERMS,
    zl_path: Path = CANONICAL_ZL_PATH,
    v101_path: Path = CANONICAL_V101_PATH,
) -> dict[str, Any]:
    """Execute full Track E2.1 (Within-Scribe H3_A vs H3_B + H1..H5 Audit)."""
    zl_data = load_canonical(zl_path)
    v101_data = load_canonical(v101_path)

    # Fit one shared universal 10-state Slot-FSA across clean ZL running text to measure unbiased path weights
    all_zl_running = [
        str(t["token"])
        for t in zl_data["tokens"]
        if t["is_running_text"] and not t["has_illegible"]
    ]
    universal_fsa = TenStateSlotFSA(alpha=0.5, em_iters=10).fit(all_zl_running)

    h3_zl = _run_h3_within_scribe_for_corpus(
        zl_data, alphabet="eva", seeds=seeds, n_perms=n_perms, universal_fsa=universal_fsa
    )
    h3_v101 = _run_h3_within_scribe_for_corpus(
        v101_data, alphabet="v101", seeds=seeds, n_perms=n_perms, universal_fsa=None
    )
    hand_rows, regression = _audit_all_five_hands_and_regression(
        zl_data, universal_fsa, seed=seeds[0], n_perms=n_perms
    )

    # Collect E2.1 hypothesis p-values for family-wide BH-FDR
    p_entries: list[dict[str, Any]] = [
        {
            "test_id": "E2_1_H3_ZL_ED_FULL",
            "metric": "h3_ed_ratio_diff_full_zl",
            "p_val": h3_zl["ed_perm_full"]["perm_p"],
        },
        {
            "test_id": "E2_1_H3_ZL_ED_MATCHED_RAND",
            "metric": "h3_ed_ratio_diff_matched_rand_zl",
            "p_val": h3_zl["H3_B_matched_random_lines"]["ed_perm_p_median"],
        },
        {
            "test_id": "E2_1_H3_ZL_ED_MATCHED_CONTIG",
            "metric": "h3_ed_ratio_diff_matched_contig_zl",
            "p_val": h3_zl["H3_B_matched_contiguous_blocks"]["ed_perm_p_median"],
        },
        {
            "test_id": "E2_1_H3_ZL_FSA_VE_DY",
            "metric": "h3_fsa_ve_to_coda_dy_diff",
            "p_val": h3_zl["fsa_arc_perm_full"]["ve_to_coda_dy_perm_p"],
        },
        {
            "test_id": "E2_1_H3_ZL_FSA_VOA_BR",
            "metric": "h3_fsa_voa_to_bridge_diff",
            "p_val": h3_zl["fsa_arc_perm_full"]["voa_to_bridge_perm_p"],
        },
        {
            "test_id": "E2_1_H3_V101_ED_FULL",
            "metric": "h3_ed_ratio_diff_full_v101",
            "p_val": h3_v101["ed_perm_full"]["perm_p"],
        },
        {
            "test_id": "E2_1_H3_ZL_H3A_M_JUMP",
            "metric": "h3_a_edge_m_jump_zl",
            "p_val": h3_zl["H3_A"]["edge"]["m_perm_p"],
        },
        {
            "test_id": "E2_1_H3_ZL_H3B_M_JUMP",
            "metric": "h3_b_edge_m_jump_zl",
            "p_val": h3_zl["H3_B_full"]["edge"]["m_perm_p"],
        },
        {
            "test_id": "E2_1_H3_ZL_H3A_USHAPE",
            "metric": "h3_a_u_shape_zl",
            "p_val": h3_zl["H3_A"]["u_shape"]["u_perm_p"],
        },
        {
            "test_id": "E2_1_H3_ZL_H3B_USHAPE",
            "metric": "h3_b_u_shape_zl",
            "p_val": h3_zl["H3_B_full"]["u_shape"]["u_perm_p"],
        },
        {
            "test_id": "E2_1_OLS_CURRIER_ED",
            "metric": "folio_ols_currier_b_vs_a_ed_ratio",
            "p_val": regression["models"]["ed_ratio"]["currier_B_vs_A_p"],
        },
        {
            "test_id": "E2_1_OLS_CURRIER_VE_DY",
            "metric": "folio_ols_currier_b_vs_a_ve_dy",
            "p_val": regression["models"]["ve_dy_pct"]["currier_B_vs_A_p"],
        },
    ]

    # Pre-registered E2.1 decision rule
    all_5_hands_ae_lt005 = all(
        (not math.isnan(r["ae_right_cos"])) and r["ae_right_cos"] < 0.05
        for r in hand_rows
        if r["hand"] in ("H1", "H2", "H3", "H4", "H5") and r["is_running_text"]
    )
    dialect_decoupled = bool(
        h3_zl["ed_perm_full"]["diff"] > 0.30
        and h3_zl["ed_perm_full"]["perm_p"] < 0.01
        and h3_zl["H3_B_matched_random_lines"]["ed_sig_gt_h3a_frac"] >= 0.90
        and h3_zl["H3_B_matched_contiguous_blocks"]["ed_sig_gt_h3a_frac"] >= 0.90
        and h3_zl["fsa_arc_perm_full"]["ve_to_coda_dy_delta_pp"] > 2.0
        and h3_zl["fsa_arc_perm_full"]["ve_to_coda_dy_perm_p"] < 0.01
        and h3_v101["ed_perm_full"]["diff"] > 0.25
        and h3_v101["ed_perm_full"]["perm_p"] < 0.01
    )

    return {
        "track": "E2.1",
        "zl_sha256": str(zl_data["source_sha256"]),
        "v101_sha256": str(v101_data["source_sha256"]),
        "seeds": list(seeds),
        "n_perms": n_perms,
        "h3_within_scribe_zl": h3_zl,
        "h3_within_scribe_v101": h3_v101,
        "all_hands_audit": hand_rows,
        "folio_regression_currier_vs_hand": regression,
        "p_entries": p_entries,
        "pre_reg_checks": {
            "dialect_decoupled_from_scribe": dialect_decoupled,
            "ae_allography_invariant_across_H1_H5": all_5_hands_ae_lt005,
        },
    }


def format_e2_1_report(res: dict[str, Any], q_lookup: dict[str, float]) -> str:
    """Format verbatim Track E2.1 report for reports/raw_stdout/e2_1_hands_h1_h5.txt."""
    lines: list[str] = []
    lines.append("=" * 124)
    lines.append("EXPERIMENT E2 — TRACK E2.1: WITHIN-SCRIBE CONTROL (H3_A vs H3_B) & FULL 5-HAND AUDIT (H1..H5)")
    lines.append("=" * 124)
    hz = res["h3_within_scribe_zl"]
    hv = res["h3_within_scribe_v101"]
    lines.append(
        f"Seeds: {res['seeds'][0]}..{res['seeds'][-1]} (n={len(res['seeds'])}) | Perms={res['n_perms']} | "
        f"ZL3b-n SHA256={res['zl_sha256'][:16]}... | v101 SHA256={res['v101_sha256'][:16]}..."
    )
    lines.append(
        f"ZL3b-n H3 raw counts: H3_A={hz['raw_h3_counts']['H3_A']} (clean running={hz['clean_running_summary']['n_H3_A']}, "
        f"folios={hz['clean_running_summary']['folios_H3_A']}) vs H3_B={hz['raw_h3_counts']['H3_B']} "
        f"(clean running={hz['clean_running_summary']['n_H3_B']}, {len(hz['clean_running_summary']['folios_H3_B'])} folios)"
    )
    lines.append(
        f"v101   H3 raw counts: H3_A={hv['raw_h3_counts']['H3_A']} (clean running={hv['clean_running_summary']['n_H3_A']}, "
        f"folios={hv['clean_running_summary']['folios_H3_A']}) vs H3_B={hv['raw_h3_counts']['H3_B']} "
        f"(clean running={hv['clean_running_summary']['n_H3_B']}, {len(hv['clean_running_summary']['folios_H3_B'])} folios)"
    )
    lines.append("-" * 124)
    lines.append("1. WITHIN-SCRIBE NATURAL EXPERIMENT — ZL3b-n (EVA): H3_A vs H3_B (FULL, MATCHED RANDOM LINES, MATCHED CONTIGUOUS ~2-FOLIO BLOCKS)")
    lines.append("-" * 124)
    lines.append(
        f"{'Slice':<30} {'N':>6} {'ed_ratio':>9} {'a<->eCos':>9} {'-mJumpPP':>9} {'LenDel':>8} "
        f"{'U-Ex(b)':>8} {'VE->DY%':>8} {'ON->VE%':>8} {'VOA->BR%':>9}"
    )
    a = hz["H3_A"]
    bf = hz["H3_B_full"]
    br = hz["H3_B_matched_random_lines"]
    bc = hz["H3_B_matched_contiguous_blocks"]
    lines.append(
        f"{'H3_A (f58r/v)':<30} {a['n_tokens']:>6} {a['ed']['ed_ratio']:>9.4f} {a['right_cos']['ae_right_cos']:>9.4f} "
        f"{a['edge']['m_jump_pp']:>+9.2f} {a['edge']['len_delta_glyphs']:>+8.3f} {a['u_shape']['u_excess_bits']:>+8.3f} "
        f"{a['fsa_arcs']['ve_to_coda_dy_pct']:>8.2f} {a['fsa_arcs']['onset_to_ve_pct']:>8.2f} {a['fsa_arcs']['voa_to_bridge_pct']:>9.2f}"
    )
    lines.append(
        f"{'H3_B_full (28 folios)':<30} {bf['n_tokens']:>6} {bf['ed']['ed_ratio']:>9.4f} {bf['right_cos']['ae_right_cos']:>9.4f} "
        f"{bf['edge']['m_jump_pp']:>+9.2f} {bf['edge']['len_delta_glyphs']:>+8.3f} {bf['u_shape']['u_excess_bits']:>+8.3f} "
        f"{bf['fsa_arcs']['ve_to_coda_dy_pct']:>8.2f} {bf['fsa_arcs']['onset_to_ve_pct']:>8.2f} {bf['fsa_arcs']['voa_to_bridge_pct']:>9.2f}"
    )
    lines.append(
        f"{'H3_B_matched_rand (10s mean)':<30} {br['n_tokens_range'][0]:>6} {br['ed_ratio_mean']:>9.4f} {br['ae_right_cos_mean']:>9.4f} "
        f"{br['m_jump_pp_mean']:>+9.2f} {br['len_delta_mean']:>+8.3f} {br['u_excess_mean']:>+8.3f} "
        f"{br['ve_to_coda_dy_mean']:>8.2f} {br['onset_to_ve_mean']:>8.2f} {br['voa_to_bridge_mean']:>9.2f}"
    )
    lines.append(
        f"{'H3_B_matched_contig (10s mean)':<30} {bc['n_tokens_range'][0]:>6} {bc['ed_ratio_mean']:>9.4f} {bc['ae_right_cos_mean']:>9.4f} "
        f"{bc['m_jump_pp_mean']:>+9.2f} {bc['len_delta_mean']:>+8.3f} {bc['u_excess_mean']:>+8.3f} "
        f"{bc['ve_to_coda_dy_mean']:>8.2f} {bc['onset_to_ve_mean']:>8.2f} {bc['voa_to_bridge_mean']:>9.2f}"
    )
    lines.append(
        f"  SDs (Matched Rand):   ed_ratio=+/-{br['ed_ratio_sd']:.4f} (sig>H3_A={100*br['ed_sig_gt_h3a_frac']:.0f}%), "
        f"-mJump=+/-{br['m_jump_pp_sd']:.2f}pp, U-Ex=+/-{br['u_excess_sd']:.3f}b, VE->DY=+/-{br['ve_to_coda_dy_sd']:.2f}pp, VOA->BR=+/-{br['voa_to_bridge_sd']:.2f}pp"
    )
    lines.append(
        f"  SDs (Matched Contig): ed_ratio=+/-{bc['ed_ratio_sd']:.4f} (sig>H3_A={100*bc['ed_sig_gt_h3a_frac']:.0f}%), "
        f"-mJump=+/-{bc['m_jump_pp_sd']:.2f}pp, U-Ex=+/-{bc['u_excess_sd']:.3f}b, VE->DY=+/-{bc['ve_to_coda_dy_sd']:.2f}pp, VOA->BR=+/-{bc['voa_to_bridge_sd']:.2f}pp"
    )
    fp = hz["fsa_arc_perm_full"]
    lines.append(
        f"  Permutation Tests (ZL Full H3_A vs H3_B): ed_ratio delta={hz['ed_perm_full']['diff']:+.4f} "
        f"({hz['ed_perm_full']['perm_p_str']}, q={q_lookup.get('E2_1_H3_ZL_ED_FULL', float('nan')):.4g}) | "
        f"VE->DY delta={fp['ve_to_coda_dy_delta_pp']:+.2f}pp ({fp['ve_to_coda_dy_perm_p_str']}, q={q_lookup.get('E2_1_H3_ZL_FSA_VE_DY', float('nan')):.4g}) | "
        f"VOA->BR delta={fp['voa_to_bridge_delta_pp']:+.2f}pp ({fp['voa_to_bridge_perm_p_str']}, q={q_lookup.get('E2_1_H3_ZL_FSA_VOA_BR', float('nan')):.4g}) | "
        f"Arc Jaccard(H3_A, H3_B)={hz['h3_arc_jaccard']:.4f}"
    )
    jt_zl = hz["jsd_triangulation"]
    lines.append(
        f"  Bigram JSD Triangulation (ZL): JSD(H3_A, H1_A [same dialect])={jt_zl['jsd_H3A_vs_H1A_same_dialect']:.4f} vs "
        f"JSD(H3_A, H3_B [same scribe])={jt_zl['jsd_H3A_vs_H3B_same_scribe']:.4f} | "
        f"JSD(H3_B, H2_B)={jt_zl['jsd_H3B_vs_H2B_same_dialect']:.4f}"
    )
    lines.append("-" * 124)
    lines.append("2. WITHIN-SCRIBE CROSS-CHECK — v101 (GC2a-n): H3_A vs H3_B")
    lines.append("-" * 124)
    va = hv["H3_A"]
    vbf = hv["H3_B_full"]
    vbr = hv["H3_B_matched_random_lines"]
    vbc = hv["H3_B_matched_contiguous_blocks"]
    lines.append(
        f"  v101 H3_A (N={va['n_tokens']}): v101_ed_proxy={va['ed']['ed_ratio']:.4f} | blindMin={va['right_cos']['blind_min_right_cos']:.4f} ({va['right_cos']['blind_min_pair']}) | "
        f"maxFinJump={va['edge']['max_jump_pp']:+.2f}pp ('{va['edge']['max_jump_glyph']}') | LenDel={va['edge']['len_delta_glyphs']:+.3f}g | U-Ex={va['u_shape']['u_excess_bits']:+.3f}b"
    )
    lines.append(
        f"  v101 H3_B_full (N={vbf['n_tokens']}): v101_ed_proxy={vbf['ed']['ed_ratio']:.4f} | blindMin={vbf['right_cos']['blind_min_right_cos']:.4f} ({vbf['right_cos']['blind_min_pair']}) | "
        f"maxFinJump={vbf['edge']['max_jump_pp']:+.2f}pp ('{vbf['edge']['max_jump_glyph']}') | LenDel={vbf['edge']['len_delta_glyphs']:+.3f}g | U-Ex={vbf['u_shape']['u_excess_bits']:+.3f}b"
    )
    lines.append(
        f"  v101 H3_B_matched_rand (10s):   ed_proxy={vbr['ed_ratio_mean']:.4f}+/-{vbr['ed_ratio_sd']:.4f} (sig>H3_A={100*vbr['ed_sig_gt_h3a_frac']:.0f}%) | U-Ex={vbr['u_excess_mean']:+.3f}+/-{vbr['u_excess_sd']:.3f}b"
    )
    lines.append(
        f"  v101 H3_B_matched_contig (10s): ed_proxy={vbc['ed_ratio_mean']:.4f}+/-{vbc['ed_ratio_sd']:.4f} (sig>H3_A={100*vbc['ed_sig_gt_h3a_frac']:.0f}%) | U-Ex={vbc['u_excess_mean']:+.3f}+/-{vbc['u_excess_sd']:.3f}b"
    )
    jt_v1 = hv["jsd_triangulation"]
    lines.append(
        f"  v101 Perm & JSD: ed_proxy delta={hv['ed_perm_full']['diff']:+.4f} ({hv['ed_perm_full']['perm_p_str']}, q={q_lookup.get('E2_1_H3_V101_ED_FULL', float('nan')):.4g}) | "
        f"JSD(H3_A, H1_A)={jt_v1['jsd_H3A_vs_H1A_same_dialect']:.4f} vs JSD(H3_A, H3_B)={jt_v1['jsd_H3A_vs_H3B_same_scribe']:.4f}"
    )
    lines.append("-" * 124)
    lines.append("3. FULL 5-HAND AUDIT (H1..H5 + H4 LABELS + H_@, ZL3b-n EVA)")
    lines.append("-" * 124)
    lines.append(
        f"{'Slice':<18} {'Cur':<5} {'Fol':>4} {'N':>6} {'ed_ratio':>9} {'a<->eCos':>9} {'-mJumpPP':>9} "
        f"{'LenDel':>8} {'U-Ex(b)':>8} {'FSAcov%':>8} {'VE->DY%':>8} {'VOA->BR%':>9}"
    )
    for r in res["all_hands_audit"]:
        mj = f"{r['edge']['m_jump_pp']:+9.2f}" if r["edge"] else f"{'NA':>9}"
        ld = f"{r['edge']['len_delta_glyphs']:+8.3f}" if r["edge"] else f"{'NA':>8}"
        ux = f"{r['u_shape']['u_excess_bits']:+8.3f}" if r["u_shape"] else f"{'NA':>8}"
        lines.append(
            f"{r['slice_id']:<18} {r['currier']:<5} {r['n_folios']:>4} {r['n_tokens']:>6} {r['ed_ratio']:>9.4f} "
            f"{r['ae_right_cos']:>9.4f} {mj} {ld} {ux} {r['fsa_coverage_pct']:>8.2f} "
            f"{r['ve_to_coda_dy_pct']:>8.2f} {r['voa_to_bridge_pct']:>9.2f}"
        )
    lines.append("-" * 124)
    lines.append("4. STATSMODELS FOLIO-LEVEL HC3 ROBUST OLS (Currier Register vs Scribe Hand; Ref = H3, Currier A)")
    lines.append("-" * 124)
    reg = res["folio_regression_currier_vs_hand"]
    for outcome, m in reg["models"].items():
        he_str = ", ".join(
            f"{hk}={hv_e['beta_vs_H3']:+.3f}({hv_e['p_str']})" for hk, hv_e in m["hand_effects_vs_H3"].items()
        )
        lines.append(
            f"  [{outcome:<10}] N_fol={m['n_folios']} | R2_full={m['r2_full']:.3f} (Cur_only={m['r2_currier_only']:.3f}, Hand_only={m['r2_hand_only']:.3f}) | "
            f"Currier(B-A)={m['currier_B_vs_A_beta']:+.4f} +/- {m['currier_B_vs_A_se']:.4f} "
            f"[{m['currier_B_vs_A_ci95'][0]:+.4f}, {m['currier_B_vs_A_ci95'][1]:+.4f}] ({m['currier_B_vs_A_p_str']}) | Hands_vs_H3: {he_str}"
        )
    lines.append("-" * 124)
    lines.append(
        f"PRE-REGISTERED GATE STATUS: dialect_decoupled_from_scribe={res['pre_reg_checks']['dialect_decoupled_from_scribe']} | "
        f"ae_allography_invariant_across_H1_H5={res['pre_reg_checks']['ae_allography_invariant_across_H1_H5']}"
    )
    lines.append("=" * 124)
    return "\n".join(lines) + "\n"
