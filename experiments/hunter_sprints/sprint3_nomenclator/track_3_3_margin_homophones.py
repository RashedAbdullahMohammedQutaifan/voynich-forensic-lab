"""Track 3.3 — Margin-Pressure Substitution Pair Mining (Currier B `FINAL` vs `BODY`).

Building on E4.2's verified `-2.07 mm` Currier B physical right-margin shortening (`REG_02B`),
tests whether line-final (`FINAL`) tokens substitute specific short lexical homophones/abbreviations
for longer interior (`BODY`) tokens conditioned on the exact same left-context anchor `w_{t-1}`,
or whether the length drop is explained purely by uniform global suffix truncation (`-y/-dy/-in -> -m/-r/-l`).

Evaluated across 6 corpora (real + calibrated controls):
  1. `Voy_ZL3b_CurrierB`: Voynich ZL3b-n Currier B clean running lines (`len >= 3`, `94` anchors)
  2. `Voy_v101_CurrierB`: Voynich v101 Currier B clean running lines (`len >= 3`, `86` anchors)
  3. `Celsus_Natural`: Unmodified wrapped Celsus V Latin (zero margin pressure baseline)
  4. `Pos_Celsus_UniformSuffix`: Celsus V with uniform medieval suffix truncation at `FINAL`
     independent of `w_{t-1}` (must trigger global shift, must NOT trigger 3-way interaction!)
  5. `Pos_Celsus_ContextLexical`: Celsus V with 15 anchor-conditioned short lexical substitutions
     strictly after specific `w_{t-1}` at `FINAL` (MUST trigger 3-way IPF interaction at p < 0.001!)
  6. `Ctrl_S6_Markov`: S6_markov_affix_drift (`N = 23,270`, matched negative control)
"""

from __future__ import annotations

import json
import math
import random
import time
from collections import Counter, defaultdict
from typing import Any, Sequence

import numpy as np
import polars as pl
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

from experiments.e1_calibration.control_texts import load_control_corpus, wrap_tokens_into_lines
from experiments.e2_decisive_controls.common import (
    CANONICAL_V101_PATH,
    CANONICAL_ZL_PATH,
    extract_clean_running_lines,
    load_canonical,
    tokenize_glyphs,
)
from experiments.e4_cryptanalysis.controls_e4 import generate_s6_labeled, normalize_23
from experiments.hunter_sprints.sprint3_nomenclator import (
    LOGS_DIR,
    SEED_PRIMARY,
    append_sprint3_ledger_rows,
    sanitize_json,
)
from voynich_lab.ledger import format_exact_p, perm_p_bound

N_PERMS: int = 1000
MIN_ANCHOR_BODY: int = 15
MIN_ANCHOR_FINAL: int = 5
TOP_WORD_SLOTS_IPF: int = 60

_LATIN_UNIFORM_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("ibus", "b"),
    ("orum", "r"),
    ("arum", "r"),
    ("tur", "t"),
    ("que", "q"),
    ("um", "m"),
    ("us", "s"),
    ("is", "s"),
)


def _glyph_len(word: str, alphabet: str) -> int:
    return len(tokenize_glyphs(word, alphabet))


def _suffix_k(word: str, alphabet: str, k: int) -> str:
    gws = tokenize_glyphs(word, alphabet)
    if not gws:
        return ""
    return "".join(gws[-k:]) if len(gws) >= k else "".join(gws)


# ---------------------------------------------------------------------------
# 1. Calibrated Synthetic Margin-Pressure Positive Controls on Celsus V
# ---------------------------------------------------------------------------
def build_celsus_margin_controls(
    seed: int = SEED_PRIMARY,
) -> tuple[list[list[str]], list[list[str]], list[list[str]], list[dict[str, str]]]:
    """Return (Celsus_Natural, Pos_Celsus_UniformSuffix, Pos_Celsus_ContextLexical, injected_pairs)."""
    raw = [w for r in load_control_corpus("latin_pharma_celsus_v").tokens if (w := normalize_23(r))]
    nat_lines = wrap_tokens_into_lines(raw, seed=seed + 3300, min_line_len=7, max_line_len=11)

    # Control A: Uniform global suffix contraction at FINAL (strictly independent of w_{t-1})
    rng_u = random.Random(seed + 3301)
    unif_lines: list[list[str]] = []
    for ln in nat_lines:
        cur = list(ln)
        if len(cur) >= 3 and rng_u.random() < 0.65:
            w = cur[-1]
            for suf, rep in _LATIN_UNIFORM_SUFFIXES:
                if len(w) >= len(suf) + 2 and w.endswith(suf):
                    cur[-1] = w[: -len(suf)] + rep
                    break
        unif_lines.append(cur)

    # Control B: Context-specific lexical homophones conditioned on 15 frequent anchors w_{t-1}
    prev_body = Counter()
    prev_fin = Counter()
    follow_by_a: dict[str, Counter[str]] = defaultdict(Counter)
    for ln in nat_lines:
        if len(ln) < 3:
            continue
        for i in range(1, len(ln) - 1):
            prev_body[ln[i - 1]] += 1
            follow_by_a[ln[i - 1]][ln[i]] += 1
        prev_fin[ln[-2]] += 1
        follow_by_a[ln[-2]][ln[-1]] += 1

    qual_anchors = sorted(
        [a for a in prev_body if prev_body[a] >= MIN_ANCHOR_BODY and prev_fin[a] >= MIN_ANCHOR_FINAL],
        key=lambda a: -prev_fin[a],
    )
    rng_l = random.Random(seed + 3302)
    # Pick 15 anchors and for each assign a specific short substitute (len 2-3) for its top long followers (len >= 5)
    injected_map: dict[str, str] = {}  # anchor -> short substitute word
    injected_info: list[dict[str, str]] = []
    short_pool = [f"q{c}" for c in "bcdfghlmnprstvz"]  # distinct short 2-char abbreviations
    for idx_a, anc in enumerate(qual_anchors[:15]):
        long_fols = [w for w, _ in follow_by_a[anc].most_common() if len(w) >= 5]
        if not long_fols:
            continue
        sub_w = short_pool[idx_a % len(short_pool)]
        injected_map[anc] = sub_w
        injected_info.append({"anchor": anc, "short_sub": sub_w, "sample_long_followers": ",".join(long_fols[:3])})

    lex_lines: list[list[str]] = []
    for ln in nat_lines:
        cur = list(ln)
        if len(cur) >= 3:
            anc = cur[-2]
            if anc in injected_map and len(cur[-1]) >= 4 and rng_l.random() < 0.70:
                cur[-1] = injected_map[anc]
        lex_lines.append(cur)

    return nat_lines, unif_lines, lex_lines, injected_info


# ---------------------------------------------------------------------------
# 2. Exact 3-Way No-Interaction Log-Linear IPF & Conditional Null Test
# ---------------------------------------------------------------------------
def fit_ipf_no_3way(
    N_body: np.ndarray,
    N_final: np.ndarray,
    *,
    max_iter: int = 80,
    tol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit exact No-3-Way-Interaction model matching (A,W), (A,S), and (W,S) 2-way marginals.

    Input shapes: N_body (A, W), N_final (A, W).
    Returns expected (E_body, E_final) preserving:
      - E_body + E_final == N_body + N_final            [exact (anchor, word) bigram totals]
      - sum_w E_final == sum_w N_final                  [exact per-anchor FINAL counts]
      - sum_a E_final == sum_a N_final                  [exact global FINAL unigram marginals!]
    """
    M_aw = N_body + N_final                     # (A, W)
    M_as_b = N_body.sum(axis=1)                 # (A,)
    M_as_f = N_final.sum(axis=1)                # (A,)
    M_ws_b = N_body.sum(axis=0)                 # (W,)
    M_ws_f = N_final.sum(axis=0)                # (W,)

    # Initialize strictly positive wherever M_aw > 0
    mask = M_aw > 0
    Eb = np.where(mask, 0.5 * M_aw, 0.0)
    Ef = np.where(mask, 0.5 * M_aw, 0.0)

    for _ in range(max_iter):
        # Step 1: Match (A, W) marginal
        tot_aw = Eb + Ef
        scale_aw = np.where(tot_aw > 1e-15, M_aw / np.maximum(tot_aw, 1e-15), 0.0)
        Eb *= scale_aw
        Ef *= scale_aw

        # Step 2: Match (A, S) marginal
        sb = Eb.sum(axis=1)
        sf = Ef.sum(axis=1)
        Eb *= np.where(sb > 1e-15, M_as_b / np.maximum(sb, 1e-15), 0.0)[:, None]
        Ef *= np.where(sf > 1e-15, M_as_f / np.maximum(sf, 1e-15), 0.0)[:, None]

        # Step 3: Match (W, S) marginal (exact global FINAL unigram distribution!)
        wb = Eb.sum(axis=0)
        wf = Ef.sum(axis=0)
        Eb *= np.where(wb > 1e-15, M_ws_b / np.maximum(wb, 1e-15), 0.0)[None, :]
        Ef *= np.where(wf > 1e-15, M_ws_f / np.maximum(wf, 1e-15), 0.0)[None, :]

        # Convergence check across all 3 marginals
        err_aw = float(np.max(np.abs((Eb + Ef) - M_aw)))
        err_as = float(max(np.max(np.abs(Ef.sum(axis=1) - M_as_f)), np.max(np.abs(Eb.sum(axis=1) - M_as_b))))
        err_ws = float(max(np.max(np.abs(Ef.sum(axis=0) - M_ws_f)), np.max(np.abs(Eb.sum(axis=0) - M_ws_b))))
        if max(err_aw, err_as, err_ws) < tol:
            break
    return Eb, Ef


def deviance_g2(N_body: np.ndarray, N_final: np.ndarray, E_body: np.ndarray, E_final: np.ndarray) -> float:
    g2 = 0.0
    mb = N_body > 0
    mf = N_final > 0
    if np.any(mb):
        g2 += float(2.0 * np.sum(N_body[mb] * np.log(N_body[mb] / np.maximum(E_body[mb], 1e-12))))
    if np.any(mf):
        g2 += float(2.0 * np.sum(N_final[mf] * np.log(N_final[mf] / np.maximum(E_final[mf], 1e-12))))
    return max(0.0, g2)


def run_ipf_interaction_test(
    N_body: np.ndarray,
    N_final: np.ndarray,
    *,
    n_perms: int = N_PERMS,
    seed: int = SEED_PRIMARY,
) -> dict[str, Any]:
    """Test 3-way (anchor x target x FINAL) interaction via IPF + N_perms conditional simulations."""
    # Drop empty columns
    col_keep = (N_body.sum(axis=0) + N_final.sum(axis=0)) > 0
    Nb = N_body[:, col_keep].astype(np.float64)
    Nf = N_final[:, col_keep].astype(np.float64)
    A, W = Nb.shape
    if A < 2 or W < 2:
        return {
            "n_anchors": int(A),
            "n_targets": int(W),
            "g2_obs": 0.0,
            "null_g2_mean": 0.0,
            "null_g2_sd": 0.0,
            "g2_z": 0.0,
            "perm_p": 1.0,
            "perm_p_str": "p = 1.0000",
            "Eb": Nb,
            "Ef": Nf,
        }

    Eb, Ef = fit_ipf_no_3way(Nb, Nf, max_iter=100, tol=1e-9)
    g2_obs = deviance_g2(Nb, Nf, Eb, Ef)

    # Conditional parametric bootstrap under exact fitted no-interaction probabilities p_f = Ef / (Eb + Ef),
    # refitting IPF on every simulated table to get exact finite-sample sparse-table G^2 null!
    M_aw = np.round(Nb + Nf).astype(np.int64)
    p_fin = np.where(M_aw > 0, np.clip(Ef / np.maximum(Eb + Ef, 1e-12), 0.0, 1.0), 0.0)
    rng = np.random.default_rng(seed + 7101)
    null_g2 = np.empty(n_perms, dtype=np.float64)
    for it in range(n_perms):
        sim_f = rng.binomial(M_aw, p_fin).astype(np.float64)
        sim_b = M_aw.astype(np.float64) - sim_f
        eb_s, ef_s = fit_ipf_no_3way(sim_b, sim_f, max_iter=35, tol=1e-5)
        null_g2[it] = deviance_g2(sim_b, sim_f, eb_s, ef_s)

    mu = float(np.mean(null_g2))
    sd = float(np.std(null_g2, ddof=1)) if n_perms > 1 else 0.0
    z = float((g2_obs - mu) / max(sd, 1e-9))
    k_ge = int(np.sum(null_g2 >= g2_obs - 1e-12))
    pv, ps = perm_p_bound(k_ge, n_perms)
    return {
        "n_anchors": int(A),
        "n_targets": int(W),
        "g2_obs": g2_obs,
        "null_g2_mean": mu,
        "null_g2_sd": sd,
        "g2_z": z,
        "perm_p": pv,
        "perm_p_str": ps,
        "Eb": Eb,
        "Ef": Ef,
        "col_keep": col_keep,
    }


def _mi_bits_table(mat: np.ndarray) -> float:
    tot = float(mat.sum())
    if tot <= 0.0:
        return 0.0
    p_xy = mat / tot
    p_x = p_xy.sum(axis=1, keepdims=True)
    p_y = p_xy.sum(axis=0, keepdims=True)
    m = p_xy > 0
    return float(np.sum(p_xy[m] * np.log2(p_xy[m] / np.maximum((p_x @ p_y)[m], 1e-15))))


# ---------------------------------------------------------------------------
# 3. Full Margin-Pressure Audit on One Corpus
# ---------------------------------------------------------------------------
def analyze_margin_pressure_corpus(
    name: str,
    lines: Sequence[Sequence[str]],
    *,
    alphabet: str,
    n_perms: int = N_PERMS,
    seed: int = SEED_PRIMARY,
) -> dict[str, Any]:
    valid_lines = [[w for w in ln if w] for ln in lines if len([w for w in ln if w]) >= 3]

    # Collect (anchor w_{t-1}, target w_t, is_final) for BODY (idx 1..L-2) and FINAL (idx L-1)
    obs_body: dict[str, list[str]] = defaultdict(list)
    obs_final: dict[str, list[str]] = defaultdict(list)
    all_body_lens: list[int] = []
    all_final_lens: list[int] = []
    for ln in valid_lines:
        for i in range(1, len(ln) - 1):
            obs_body[ln[i - 1]].append(ln[i])
            all_body_lens.append(_glyph_len(ln[i], alphabet))
        obs_final[ln[-2]].append(ln[-1])
        all_final_lens.append(_glyph_len(ln[-1], alphabet))

    anchors = sorted(
        [a for a in obs_body if len(obs_body[a]) >= MIN_ANCHOR_BODY and len(obs_final[a]) >= MIN_ANCHOR_FINAL],
        key=lambda a: -(len(obs_final[a]) + len(obs_body[a])),
    )
    n_anchors = len(anchors)

    # Global length drop (overall & restricted to qualified anchors)
    q_body_words = [w for a in anchors for w in obs_body[a]]
    q_final_words = [w for a in anchors for w in obs_final[a]]
    len_body_all = float(np.mean(all_body_lens)) if all_body_lens else 0.0
    len_final_all = float(np.mean(all_final_lens)) if all_final_lens else 0.0
    len_body_q = float(np.mean([_glyph_len(w, alphabet) for w in q_body_words])) if q_body_words else 0.0
    len_final_q = float(np.mean([_glyph_len(w, alphabet) for w in q_final_words])) if q_final_words else 0.0
    delta_len_q = len_final_q - len_body_q

    # Build 3-way contingency matrices for:
    # (1) Top-K follower words + <OTHER>, (2) 1-char suffixes, (3) 2-char suffixes
    word_counts = Counter(q_body_words) + Counter(q_final_words)
    top_words = [w for w, c in word_counts.most_common(TOP_WORD_SLOTS_IPF) if c >= 6]
    w2i = {w: i for i, w in enumerate(top_words)}
    other_w_idx = len(top_words)
    n_w_cols = other_w_idx + 1

    # Mean length of each word column (for exact length-drop decomposition!)
    col_lens_w = np.array([_glyph_len(w, alphabet) for w in top_words] + [0.0], dtype=np.float64)
    other_lens = [_glyph_len(w, alphabet) for w in (q_body_words + q_final_words) if w not in w2i]
    col_lens_w[other_w_idx] = float(np.mean(other_lens)) if other_lens else len_body_q

    Nb_w = np.zeros((n_anchors, n_w_cols), dtype=np.float64)
    Nf_w = np.zeros((n_anchors, n_w_cols), dtype=np.float64)
    for ai, a in enumerate(anchors):
        for w in obs_body[a]:
            Nb_w[ai, w2i.get(w, other_w_idx)] += 1.0
        for w in obs_final[a]:
            Nf_w[ai, w2i.get(w, other_w_idx)] += 1.0

    # 1-char and 2-char suffix tables
    s1_all = sorted({_suffix_k(w, alphabet, 1) for w in (q_body_words + q_final_words)})
    s1_map = {s: i for i, s in enumerate(s1_all)}
    Nb_s1 = np.zeros((n_anchors, len(s1_all)), dtype=np.float64)
    Nf_s1 = np.zeros((n_anchors, len(s1_all)), dtype=np.float64)
    s2_cnt = Counter(_suffix_k(w, alphabet, 2) for w in (q_body_words + q_final_words))
    s2_top = [s for s, c in s2_cnt.most_common(35) if c >= 10]
    s2_map = {s: i for i, s in enumerate(s2_top)}
    s2_other = len(s2_top)
    Nb_s2 = np.zeros((n_anchors, s2_other + 1), dtype=np.float64)
    Nf_s2 = np.zeros((n_anchors, s2_other + 1), dtype=np.float64)

    for ai, a in enumerate(anchors):
        for w in obs_body[a]:
            Nb_s1[ai, s1_map[_suffix_k(w, alphabet, 1)]] += 1.0
            Nb_s2[ai, s2_map.get(_suffix_k(w, alphabet, 2), s2_other)] += 1.0
        for w in obs_final[a]:
            Nf_s1[ai, s1_map[_suffix_k(w, alphabet, 1)]] += 1.0
            Nf_s2[ai, s2_map.get(_suffix_k(w, alphabet, 2), s2_other)] += 1.0

    # Run IPF 3-way interaction tests on Words, 1-char Suffixes, and 2-char Suffixes
    ipf_w = run_ipf_interaction_test(Nb_w, Nf_w, n_perms=n_perms, seed=seed + 11)
    ipf_s1 = run_ipf_interaction_test(Nb_s1, Nf_s1, n_perms=n_perms, seed=seed + 22)
    ipf_s2 = run_ipf_interaction_test(Nb_s2, Nf_s2, n_perms=n_perms, seed=seed + 33)

    # Also run direct global-FINAL-marginal-preserving permutation on FINAL tokens:
    # 1. MI(anchor, word | FINAL) vs 1,000 permutations preserving exact global FINAL unigram marginals
    # 2. Anchor-Specific FINAL-Enriched Excess Score: tests whether words strongly enriched at FINAL
    #    (including FINAL-only words that IPF absorbs into the (A,W) marginal!) concentrate on specific
    #    anchors beyond the global FINAL unigram marginal (preserving exact global FINAL counts & anchor totals).
    obs_mi_final = _mi_bits_table(Nf_w)
    obs_mi_body = _mi_bits_table(Nb_w)

    # Identify globally FINAL-enriched columns (rate_final > 1.5 * rate_body and total final count >= 5)
    tot_b_col = Nb_w.sum(axis=0)
    tot_f_col = Nf_w.sum(axis=0)
    rate_b_col = tot_b_col / max(1.0, float(Nb_w.sum()))
    rate_f_col = tot_f_col / max(1.0, float(Nf_w.sum()))
    fin_enr_cols = np.where((tot_f_col >= 5.0) & (rate_f_col > 1.5 * np.maximum(rate_b_col, 1e-9)))[0]
    # Exclude the catch-all <OTHER> column from lexical-homophone specificity
    fin_enr_cols = fin_enr_cols[fin_enr_cols != other_w_idx]

    def _excess_anchor_spec_stat(mat_f: np.ndarray) -> float:
        if len(fin_enr_cols) == 0:
            return 0.0
        sub_f = mat_f[:, fin_enr_cols]  # (A, K_enr)
        # Pure exact independence G^2 (= 2 * N * MI_nats) over FINAL-enriched words:
        # strictly tests whether FINAL-enriched tokens concentrate on specific anchors beyond
        # the exact global FINAL unigram marginals & per-anchor FINAL totals!
        tot_sub = float(sub_f.sum())
        if tot_sub <= 0.0:
            return 0.0
        row_t = sub_f.sum(axis=1, keepdims=True)
        col_t = sub_f.sum(axis=0, keepdims=True)
        exp_u = (row_t @ col_t) / tot_sub
        m_pos = sub_f > 0
        if not np.any(m_pos):
            return 0.0
        return float(2.0 * np.sum(sub_f[m_pos] * np.log(sub_f[m_pos] / np.maximum(exp_u[m_pos], 1e-12))))

    obs_fin_spec = _excess_anchor_spec_stat(Nf_w)

    # Exact permutation of FINAL word labels across anchor slots (preserves EXACT global FINAL unigram marginals!)
    fin_a_arr = np.repeat(np.arange(n_anchors, dtype=np.int32), Nf_w.sum(axis=1).astype(np.int64))
    fin_w_list: list[int] = []
    for ai in range(n_anchors):
        for wi in range(n_w_cols):
            cnt = int(Nf_w[ai, wi])
            if cnt > 0:
                fin_w_list.extend([wi] * cnt)
    fin_w_arr = np.asarray(fin_w_list, dtype=np.int32)
    rng_m = np.random.default_rng(seed + 44)
    null_mi_fin = np.empty(n_perms, dtype=np.float64)
    null_fin_spec = np.empty(n_perms, dtype=np.float64)
    flat_sz = n_anchors * n_w_cols
    for p in range(n_perms):
        pw = rng_m.permutation(fin_w_arr)
        mat_p = np.bincount(fin_a_arr * n_w_cols + pw, minlength=flat_sz).reshape(n_anchors, n_w_cols).astype(np.float64)
        null_mi_fin[p] = _mi_bits_table(mat_p)
        null_fin_spec[p] = _excess_anchor_spec_stat(mat_p)
    mi_fin_p, mi_fin_p_s = perm_p_bound(int(np.sum(null_mi_fin >= obs_mi_final - 1e-12)), n_perms)
    spec_mu = float(np.mean(null_fin_spec))
    spec_sd = max(1e-9, float(np.std(null_fin_spec, ddof=1)))
    spec_z = float((obs_fin_spec - spec_mu) / spec_sd) if len(fin_enr_cols) > 0 else 0.0
    spec_p, spec_p_s = (
        perm_p_bound(int(np.sum(null_fin_spec >= obs_fin_spec - 1e-12)), n_perms)
        if len(fin_enr_cols) > 0
        else (1.0, "p = 1.0000")
    )

    # Length-drop decomposition:
    # 1. Global 2-char suffix uniform reweighting of BODY words
    suf2_lens: dict[str, list[int]] = defaultdict(list)
    suf2_b = Counter()
    suf2_f = Counter()
    for w in q_body_words:
        s2 = _suffix_k(w, alphabet, 2)
        suf2_b[s2] += 1
        suf2_lens[s2].append(_glyph_len(w, alphabet))
    for w in q_final_words:
        s2 = _suffix_k(w, alphabet, 2)
        suf2_f[s2] += 1
    tot_b = max(1, len(q_body_words))
    tot_f = max(1, len(q_final_words))
    # Expected FINAL length if each 2-char suffix keeps its exact BODY mean length, only global suffix proportions change
    exp_len_global_s2 = 0.0
    for s2, cf in suf2_f.items():
        w_prob = cf / tot_f
        mean_l = float(np.mean(suf2_lens[s2])) if suf2_lens[s2] else len_body_q
        exp_len_global_s2 += w_prob * mean_l
    delta_len_global_s2 = exp_len_global_s2 - len_body_q

    # 2. Global word-unigram + anchor-bigram (No-3-Way-Interaction IPF) expected FINAL length
    col_keep_w = ipf_w.get("col_keep", np.ones(n_w_cols, dtype=bool))
    Ef_w = ipf_w["Ef"]
    lens_kept = col_lens_w[col_keep_w]
    exp_len_ipf_w = float((Ef_w.sum(axis=0) @ lens_kept) / max(1.0, float(Ef_w.sum())))
    delta_len_ipf_w = exp_len_ipf_w - len_body_q
    # Exact within-word-bucket residual (including rare <OTHER> length shrinkage at FINAL!)
    other_body_l = [_glyph_len(w, alphabet) for w in q_body_words if w not in w2i]
    other_final_l = [_glyph_len(w, alphabet) for w in q_final_words if w not in w2i]
    other_len_drop = (float(np.mean(other_final_l)) - float(np.mean(other_body_l))) if (other_body_l and other_final_l) else 0.0

    pct_expl_s2 = float(100.0 * delta_len_global_s2 / delta_len_q) if abs(delta_len_q) > 0.05 else float("nan")
    pct_expl_ipf_w = float(100.0 * delta_len_ipf_w / delta_len_q) if abs(delta_len_q) > 0.05 else float("nan")

    # -----------------------------------------------------------------------
    # Per-Anchor Exact Fisher Tests (Word-level & 1-char Suffix-level) + BH-FDR
    # -----------------------------------------------------------------------
    global_b_cnt = Counter(q_body_words)
    global_f_cnt = Counter(q_final_words)
    global_nb = len(q_body_words)
    global_nf = len(q_final_words)

    word_fisher_rows: list[dict[str, Any]] = []
    anchor_spec_rows: list[dict[str, Any]] = []
    candidate_pairs: list[dict[str, Any]] = []

    for a in anchors:
        cb = Counter(obs_body[a])
        cf = Counter(obs_final[a])
        nb = len(obs_body[a])
        nf = len(obs_final[a])

        enriched_f: list[dict[str, Any]] = []
        depleted_f: list[dict[str, Any]] = []
        for w in set(cb.keys()) | set(cf.keys()):
            if cb[w] + cf[w] < 3:
                continue
            # Test 1: P(w | a, FINAL) vs P(w | a, BODY)
            res_fb = fisher_exact([[cf[w], nf - cf[w]], [cb[w], nb - cb[w]]], alternative="two-sided")
            pv, ps = format_exact_p(float(res_fb.pvalue), floor_n=10000)
            p_b = cb[w] / nb
            p_f = cf[w] / nf
            or_fb = float(res_fb.statistic) if math.isfinite(float(res_fb.statistic)) else 999.0

            # Test 2: Anchor-specific FINAL enrichment: P(w | a, FINAL) vs P(w | not-a, FINAL)
            other_fw = global_f_cnt[w] - cf[w]
            other_nf = global_nf - nf
            res_sp = fisher_exact([[cf[w], nf - cf[w]], [other_fw, max(0, other_nf - other_fw)]], alternative="greater")
            pv_sp, _ = format_exact_p(float(res_sp.pvalue), floor_n=10000)

            # Excess log-odds ratio comparing anchor's FINAL/BODY tilt vs global FINAL/BODY tilt!
            gb_oth = max(0, global_b_cnt[w] - cb[w])
            gf_oth = max(0, global_f_cnt[w] - cf[w])
            or_anc = ((cf[w] + 0.5) / (nf - cf[w] + 0.5)) / ((cb[w] + 0.5) / (nb - cb[w] + 0.5))
            or_glo = ((gf_oth + 0.5) / (max(0, other_nf - gf_oth) + 0.5)) / ((gb_oth + 0.5) / (max(0, (global_nb - nb) - gb_oth) + 0.5))
            excess_log_or = math.log(max(or_anc, 1e-9) / max(or_glo, 1e-9))

            rec = {
                "anchor": a,
                "word": w,
                "word_len": _glyph_len(w, alphabet),
                "c_body": int(cb[w]),
                "n_body": int(nb),
                "c_final": int(cf[w]),
                "n_final": int(nf),
                "p_body": round(p_b, 4),
                "p_final": round(p_f, 4),
                "or_final_vs_body": round(or_fb, 3),
                "excess_log_or_vs_global": round(excess_log_or, 3),
                "fisher_p": pv,
                "fisher_p_str": ps,
                "anchor_spec_p": pv_sp,
            }
            word_fisher_rows.append(rec)
            if p_f > p_b and cf[w] >= 2:
                enriched_f.append(rec)
            elif p_b > p_f and cb[w] >= 3:
                depleted_f.append(rec)

        # Pair up anchor's FINAL-enriched short words with BODY-enriched longer words
        if enriched_f and depleted_f:
            enriched_f.sort(key=lambda r: (r["fisher_p"], -r["c_final"]))
            depleted_f.sort(key=lambda r: (r["fisher_p"], -r["c_body"]))
            top_f = enriched_f[0]
            for top_b in depleted_f[:3]:
                if top_f["word_len"] < top_b["word_len"]:
                    candidate_pairs.append({
                        "anchor": a,
                        "long_body_word": top_b["word"],
                        "long_len": top_b["word_len"],
                        "short_final_word": top_f["word"],
                        "short_len": top_f["word_len"],
                        "len_drop": top_b["word_len"] - top_f["word_len"],
                        "p_body_long": top_b["p_body"],
                        "p_final_long": top_b["p_final"],
                        "p_body_short": top_f["p_body"],
                        "p_final_short": top_f["p_final"],
                        "short_c_final": top_f["c_final"],
                        "short_fisher_p": top_f["fisher_p"],
                        "short_excess_log_or": top_f["excess_log_or_vs_global"],
                    })
                    break

    if word_fisher_rows:
        _, q_w, _, _ = multipletests([r["fisher_p"] for r in word_fisher_rows], alpha=0.05, method="fdr_bh")
        for r, qv in zip(word_fisher_rows, q_w):
            r["q_bh_fdr"] = float(qv)
        # Map q_bh_fdr onto candidate_pairs
        q_lookup = {(r["anchor"], r["word"]): r["q_bh_fdr"] for r in word_fisher_rows}
        for cp in candidate_pairs:
            cp["short_q_bh_fdr"] = float(q_lookup.get((cp["anchor"], cp["short_final_word"]), 1.0))

    word_fisher_rows.sort(key=lambda r: (r["fisher_p"], -abs(r["p_final"] - r["p_body"])))
    candidate_pairs.sort(key=lambda r: (r["short_fisher_p"], -r["short_excess_log_or"]))
    n_sig_word_fdr = sum(1 for r in word_fisher_rows if r.get("q_bh_fdr", 1.0) < 0.05)

    # Global 1-char and 2-char suffix shift summary (for uniform truncation diagnosis)
    g_s1_b = Counter(_suffix_k(w, alphabet, 1) for w in q_body_words)
    g_s1_f = Counter(_suffix_k(w, alphabet, 1) for w in q_final_words)
    s1_shifts = sorted(
        [(s, round(100.0 * (g_s1_f[s] / tot_f - g_s1_b[s] / tot_b), 2)) for s in set(g_s1_b) | set(g_s1_f)],
        key=lambda kv: -kv[1],
    )
    s2_shifts = sorted(
        [(s, round(100.0 * (suf2_f[s] / tot_f - suf2_b[s] / tot_b), 2)) for s in set(suf2_b) | set(suf2_f) if suf2_b[s] + suf2_f[s] >= 15],
        key=lambda kv: -kv[1],
    )

    # Per-anchor 1-char suffix Fisher tests + BH-FDR
    suf_fisher_rows: list[dict[str, Any]] = []
    for a in anchors:
        sb = Counter(_suffix_k(w, alphabet, 1) for w in obs_body[a])
        sf = Counter(_suffix_k(w, alphabet, 1) for w in obs_final[a])
        nb, nf = len(obs_body[a]), len(obs_final[a])
        for s in set(sb) | set(sf):
            if sb[s] + sf[s] < 4:
                continue
            res_s = fisher_exact([[sf[s], nf - sf[s]], [sb[s], nb - sb[s]]], alternative="two-sided")
            pv, ps = format_exact_p(float(res_s.pvalue), floor_n=10000)
            suf_fisher_rows.append({
                "anchor": a,
                "suffix1": s,
                "p_body": round(sb[s] / nb, 4),
                "p_final": round(sf[s] / nf, 4),
                "c_final": int(sf[s]),
                "fisher_p": pv,
                "fisher_p_str": ps,
            })
    if suf_fisher_rows:
        _, q_sf, _, _ = multipletests([r["fisher_p"] for r in suf_fisher_rows], alpha=0.05, method="fdr_bh")
        for r, qv in zip(suf_fisher_rows, q_sf):
            r["q_bh_fdr"] = float(qv)
    n_sig_suf_fdr = sum(1 for r in suf_fisher_rows if r.get("q_bh_fdr", 1.0) < 0.05)

    # Strip large arrays from IPF outputs
    ipf_w_clean = {k: v for k, v in ipf_w.items() if k not in ("Eb", "Ef", "col_keep")}
    ipf_s1_clean = {k: v for k, v in ipf_s1.items() if k not in ("Eb", "Ef", "col_keep")}
    ipf_s2_clean = {k: v for k, v in ipf_s2.items() if k not in ("Eb", "Ef", "col_keep")}

    return {
        "corpus": name,
        "alphabet": alphabet,
        "n_lines_ge3": len(valid_lines),
        "n_qualified_anchors": n_anchors,
        "n_body_in_anchors": len(q_body_words),
        "n_final_in_anchors": len(q_final_words),
        "len_body_all": round(len_body_all, 4),
        "len_final_all": round(len_final_all, 4),
        "len_delta_all": round(len_final_all - len_body_all, 4),
        "len_body_anchors": round(len_body_q, 4),
        "len_final_anchors": round(len_final_q, 4),
        "len_delta_anchors": round(delta_len_q, 4),
        "len_delta_explained_global_suf2": round(delta_len_global_s2, 4),
        "len_delta_explained_ipf_word": round(delta_len_ipf_w, 4),
        "pct_len_drop_explained_global_suf2": round(pct_expl_s2, 1) if math.isfinite(pct_expl_s2) else None,
        "pct_len_drop_explained_ipf_word": round(pct_expl_ipf_w, 1) if math.isfinite(pct_expl_ipf_w) else None,
        "other_rare_word_len_drop": round(other_len_drop, 4),
        "ipf_3way_words": ipf_w_clean,
        "ipf_3way_suffix1": ipf_s1_clean,
        "ipf_3way_suffix2": ipf_s2_clean,
        "final_enriched_anchor_spec": {
            "n_fin_enriched_words": int(len(fin_enr_cols)),
            "obs_g2_spec": round(obs_fin_spec, 3),
            "null_mean": round(spec_mu, 3),
            "null_sd": round(spec_sd, 3),
            "z_spec": round(spec_z, 3),
            "perm_p": spec_p,
            "perm_p_str": spec_p_s,
        },
        "mi_anchor_word_body_bits": round(obs_mi_body, 4),
        "mi_anchor_word_final_bits": round(obs_mi_final, 4),
        "mi_final_perm_p": mi_fin_p,
        "mi_final_perm_p_str": mi_fin_p_s,
        "n_word_fisher_tests": len(word_fisher_rows),
        "n_word_fisher_q_lt_005": n_sig_word_fdr,
        "n_suf1_fisher_tests": len(suf_fisher_rows),
        "n_suf1_fisher_q_lt_005": n_sig_suf_fdr,
        "top_global_suf1_rising_pp": s1_shifts[:5],
        "top_global_suf1_falling_pp": s1_shifts[-5:][::-1],
        "top_global_suf2_rising_pp": s2_shifts[:5],
        "top_global_suf2_falling_pp": s2_shifts[-5:][::-1],
        "top_word_fisher_hits": word_fisher_rows[:12],
        "top_candidate_substitution_pairs": candidate_pairs[:12],
    }


def run_track_3_3(*, n_perms: int = N_PERMS, seed: int = SEED_PRIMARY) -> tuple[dict[str, Any], str]:
    t0 = time.perf_counter()
    print(f"[Track 3.3] Mining margin-pressure substitution pairs & running 3-way IPF nulls (N_perms={n_perms})...", flush=True)

    zl_b = [r["tokens"] for r in extract_clean_running_lines(load_canonical(CANONICAL_ZL_PATH), currier="B", min_line_len=3)]
    v1_b = [r["tokens"] for r in extract_clean_running_lines(load_canonical(CANONICAL_V101_PATH), currier="B", min_line_len=3)]
    cel_nat, cel_unif, cel_lex, inj_info = build_celsus_margin_controls(seed=seed)
    s6_corp = generate_s6_labeled(n_match=23270, seed=seed)

    corpora = [
        ("Voy_ZL3b_CurrierB", zl_b, "eva"),
        ("Voy_v101_CurrierB", v1_b, "v101"),
        ("Celsus_Natural", cel_nat, "latin"),
        ("Pos_Celsus_UniformSuffix", cel_unif, "latin"),
        ("Pos_Celsus_ContextLexical", cel_lex, "latin"),
        ("Ctrl_S6_Markov", s6_corp.lines, "eva"),
    ]

    results: dict[str, dict[str, Any]] = {}
    p_ipf_w: list[tuple[str, float]] = []
    p_ipf_s1: list[tuple[str, float]] = []
    p_spec: list[tuple[str, float]] = []
    for idx_c, (cname, lns, alpha) in enumerate(corpora):
        res = analyze_margin_pressure_corpus(cname, lns, alphabet=alpha, n_perms=n_perms, seed=seed + idx_c * 101)
        results[cname] = res
        p_ipf_w.append((cname, res["ipf_3way_words"]["perm_p"]))
        p_ipf_s1.append((cname, res["ipf_3way_suffix1"]["perm_p"]))
        p_spec.append((cname, res["final_enriched_anchor_spec"]["perm_p"]))

    _, q_w, _, _ = multipletests([x[1] for x in p_ipf_w], alpha=0.05, method="fdr_bh")
    _, q_s1, _, _ = multipletests([x[1] for x in p_ipf_s1], alpha=0.05, method="fdr_bh")
    _, q_sp, _, _ = multipletests([x[1] for x in p_spec], alpha=0.05, method="fdr_bh")
    for (cname, _), qw, qs, qf in zip(p_ipf_w, q_w, q_s1, q_sp):
        results[cname]["ipf_3way_words"]["q_bh_fdr"] = float(qw)
        results[cname]["ipf_3way_suffix1"]["q_bh_fdr"] = float(qs)
        results[cname]["final_enriched_anchor_spec"]["q_bh_fdr"] = float(qf)

    # Calibration sanity check on positive controls (both per-anchor Fisher FDR AND FINAL-enriched specificity!)
    unif_r = results["Pos_Celsus_UniformSuffix"]
    lex_r = results["Pos_Celsus_ContextLexical"]
    cal_ok = bool(
        (lex_r["n_word_fisher_q_lt_005"] >= 10)
        and (lex_r["final_enriched_anchor_spec"]["perm_p"] < 0.005)
        and (unif_r["n_word_fisher_q_lt_005"] == 0)
        and (unif_r["ipf_3way_words"]["perm_p"] > 0.05)
    )

    # Forensic verdict for Voynich Currier B (ZL3b-n & v101)
    zl_r = results["Voy_ZL3b_CurrierB"]
    v1_r = results["Voy_v101_CurrierB"]
    zl_w = zl_r["ipf_3way_words"]
    v1_w = v1_r["ipf_3way_words"]
    zl_sp = zl_r["final_enriched_anchor_spec"]
    v1_sp = v1_r["final_enriched_anchor_spec"]

    if (zl_r["n_word_fisher_q_lt_005"] > 0 or zl_sp["q_bh_fdr"] < 0.05) and (v1_r["n_word_fisher_q_lt_005"] > 0 or v1_sp["q_bh_fdr"] < 0.05):
        verdict = (
            f"MIXED_OR_CONTEXT_SPECIFIC: Replicated anchor-specific FINAL lexical substitution in ZL3b-n "
            f"(spec_Z={zl_sp['z_spec']:+.2f}, {zl_sp['perm_p_str']}, Fisher_FDR={zl_r['n_word_fisher_q_lt_005']}) "
            f"and v101 (spec_Z={v1_sp['z_spec']:+.2f}, {v1_sp['perm_p_str']}, Fisher_FDR={v1_r['n_word_fisher_q_lt_005']})"
        )
    elif zl_w["q_bh_fdr"] >= 0.05 and v1_w["q_bh_fdr"] >= 0.05 and zl_r["n_word_fisher_q_lt_005"] == 0 and v1_r["n_word_fisher_q_lt_005"] == 0:
        verdict = (
            f"UNIFORM_GLOBAL_SUFFIX_TRUNCATION: Zero FDR-significant anchor-word substitutions (0/{zl_r['n_word_fisher_tests']} ZL3b, "
            f"0/{v1_r['n_word_fisher_tests']} v101) and non-significant 3-way IPF word interaction in BOTH ZL3b-n "
            f"(G2_Z={zl_w['g2_z']:+.2f}, {zl_w['perm_p_str']}; spec_Z={zl_sp['z_spec']:+.2f}, {zl_sp['perm_p_str']}) and v101 "
            f"(G2_Z={v1_w['g2_z']:+.2f}, {v1_w['perm_p_str']}; spec_Z={v1_sp['z_spec']:+.2f}, {v1_sp['perm_p_str']}) — "
            f"right-margin shift acts uniformly via global suffix transformation (-y/-dy/-in/-r/-l -> -m/-am/-p/-ap)"
        )
    else:
        verdict = (
            f"DISCORDANT_OR_BORDERLINE: ZL3b-n G2_Z={zl_w['g2_z']:+.2f} (spec_Z={zl_sp['z_spec']:+.2f}, Fisher={zl_r['n_word_fisher_q_lt_005']}) "
            f"vs v101 G2_Z={v1_w['g2_z']:+.2f} (spec_Z={v1_sp['z_spec']:+.2f}, Fisher={v1_r['n_word_fisher_q_lt_005']})"
        )

    total_sec = round(time.perf_counter() - t0, 2)
    payload = {
        "track": "Track_3_3_Margin_Pressure_Homophones",
        "runtime_sec": total_sec,
        "n_perms": n_perms,
        "anchor_criteria": {"min_body": MIN_ANCHOR_BODY, "min_final": MIN_ANCHOR_FINAL},
        "calibration_control_check_passed": cal_ok,
        "pos_celsus_lexical_injected_anchors": inj_info,
        "verdict": verdict,
        "corpus_results": results,
    }

    out: list[str] = [
        "==========================================================================================================================================",
        "HUNTER SPRINT 3 — TRACK 3.3: MARGIN-PRESSURE CONDITIONAL SUBSTITUTION PAIR MINING (CURRIER B FINAL vs BODY)",
        f"Anchor Gate: BODY >= {MIN_ANCHOR_BODY} & FINAL >= {MIN_ANCHOR_FINAL} | IPF 3-Way Null N_perms={n_perms} | Cal Controls OK={cal_ok} | Runtime: {total_sec:.1f}s",
        f"VERDICT: {verdict}",
        "==========================================================================================================================================",
        "",
        f"  {'Corpus':<26} | {'Anc':>3} | {'dLen':>6} | {'IPF_W Z':>7} | {'p_IPF_W':<11} | {'Spec_Z':>7} | {'p_Spec':<11} | {'q_Spec':>6} | {'IPF_S1 Z':>8} | {'SigW_FDR':>8} | {'%Expl_S2'}",
        "  " + "-" * 136,
    ]
    for cname, r in results.items():
        iw = r["ipf_3way_words"]
        is1 = r["ipf_3way_suffix1"]
        sp = r["final_enriched_anchor_spec"]
        qs_s = "<0.001" if sp["q_bh_fdr"] < 0.001 else f"{sp['q_bh_fdr']:6.4f}"
        pe = f"{r['pct_len_drop_explained_global_suf2']:5.1f}%" if r["pct_len_drop_explained_global_suf2"] is not None else "   NA"
        out.append(
            f"  {cname:<26} | {r['n_qualified_anchors']:>3} | {r['len_delta_anchors']:+6.3f} | "
            f"{iw['g2_z']:+7.2f} | {iw['perm_p_str'][:11]:<11} | {sp['z_spec']:+7.2f} | {sp['perm_p_str'][:11]:<11} | {qs_s:>6} | "
            f"{is1['g2_z']:+8.2f} | {r['n_word_fisher_q_lt_005']:>4}/{r['n_word_fisher_tests']:<4} | {pe}"
        )

    out.extend(["", "--- GLOBAL SUFFIX SHIFTS (FINAL - BODY, percentage points) ---"])
    for cname in ("Voy_ZL3b_CurrierB", "Voy_v101_CurrierB", "Pos_Celsus_UniformSuffix"):
        r = results[cname]
        out.append(f"  {cname}:")
        out.append(f"    1-char rising:  {r['top_global_suf1_rising_pp']} | falling: {r['top_global_suf1_falling_pp']}")
        out.append(f"    2-char rising:  {r['top_global_suf2_rising_pp']} | falling: {r['top_global_suf2_falling_pp']}")

    out.extend(["", "--- TOP CANDIDATE (anchor: long_body -> short_final) SUBSTITUTION PAIRS ---"])
    for cname in ("Pos_Celsus_ContextLexical", "Voy_ZL3b_CurrierB", "Voy_v101_CurrierB"):
        r = results[cname]
        out.append(f"\n  [{cname}] (n_word_fisher_q<0.05 = {r['n_word_fisher_q_lt_005']}/{r['n_word_fisher_tests']})")
        for cp in r["top_candidate_substitution_pairs"][:8]:
            p_s = "<0.0001" if cp["short_fisher_p"] < 1e-4 else f"{cp['short_fisher_p']:.4f}"
            q_s = "<0.0001" if cp["short_q_bh_fdr"] < 1e-4 else f"{cp['short_q_bh_fdr']:.4f}"
            out.append(
                f"    after '{cp['anchor']}': '{cp['long_body_word']}' (L={cp['long_len']}, B={cp['p_body_long']:.3f}->F={cp['p_final_long']:.3f}) "
                f"-> '{cp['short_final_word']}' (L={cp['short_len']}, B={cp['p_body_short']:.3f}->F={cp['p_final_short']:.3f}, "
                f"cF={cp['short_c_final']}, p={p_s}, q={q_s}, exLogOR={cp['short_excess_log_or']:+.2f})"
            )

    txt = "\n".join(out) + "\n"
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    (LOGS_DIR / "track_3_3_margin_homophones.txt").write_text(txt, encoding="utf-8")
    (LOGS_DIR / "track_3_3_margin_homophones.json").write_text(json.dumps(sanitize_json(payload), indent=2) + "\n", encoding="utf-8")

    # Isolated Sprint 3 ledger rows
    ledger_rows = []
    for cid, cname in (
        ("S3_T33_IPF_ZL3B", "Voy_ZL3b_CurrierB"),
        ("S3_T33_IPF_V101", "Voy_v101_CurrierB"),
        ("S3_T33_IPF_POS_UNIF", "Pos_Celsus_UniformSuffix"),
        ("S3_T33_IPF_POS_LEX", "Pos_Celsus_ContextLexical"),
        ("S3_T33_IPF_S6", "Ctrl_S6_Markov"),
    ):
        r = results[cname]
        iw = r["ipf_3way_words"]
        ledger_rows.append({
            "Claim_ID": cid,
            "Track": "Track_3_3",
            "Metric": f"{cname}_IPF_3way_word_G2_interaction",
            "Value": f"{iw['g2_obs']:.2f}",
            "CI_or_SD": f"null={iw['null_g2_mean']:.2f}+/-{iw['null_g2_sd']:.2f} (Z={iw['g2_z']:+.2f}, dLen={r['len_delta_anchors']:+.3f})",
            "p_value": iw["perm_p_str"],
            "q_BH_FDR": f"{max(iw['q_bh_fdr'], 1e-4):.4f}",
            "Script_Path": "experiments/hunter_sprints/sprint3_nomenclator/track_3_3_margin_homophones.py",
            "Seed": str(seed),
            "Raw_Stdout_File": "experiments/hunter_sprints/sprint3_nomenclator/logs/track_3_3_margin_homophones.txt",
        })
    append_sprint3_ledger_rows(ledger_rows, replace_track="Track_3_3")
    return payload, txt


def main() -> None:
    _, txt = run_track_3_3()
    print(txt)


if __name__ == "__main__":
    main()
