"""Active Verbose-Homophonic & Naibbe-Class Cryptanalytic Solver (solver_v3.py).

Code-first, zero LLM guessing, strictly deterministic per seed, with strict contiguous
80/20 intact-line held-out evaluation and dense float32 4-gram Kneser-Ney scoring.

Architectures:
  - Mode A (decode_verbose_homophonic):
      Automatic Kudo-style Unigram-LM EM + MDL/BIC chunk discovery (len 1..4, single-char
      fallback) + optional Voynich 10-state slot-FSA chunker; selects chunk inventory
      strictly on train lines via BIC-penalized decoded 4-gram KN bpc; optimizes
      many-to-one homophonic mapping via SVD/PMI spectral alignment, frequency-tier init,
      batched Baum-Welch EM warm-start, fast incremental Simulated Annealing (1-symbol
      reassign, 2-symbol swap, 2-letter cluster swap, unigram KL regularizer), and 4-gram
      KN greedy polish + joint Viterbi re-segmentation.
  - Mode B (decode_naibbe_class):
      * B1_fixed_table: known Greshko naibbe_tables.csv + Viterbi lattice disambiguation
        under disjoint 4-gram KN LM (ceiling + literal Voynich check).
      * B2a_semi_blind_shared_perm: known U/P/S + table-slot partition, unknown shared
        23-letter permutation pi (bijective SA + 4-gram KN polish + Viterbi parse).
      * B2b_semi_blind_glyph_map: known U/P/S sets only, unknown independent glyph-to-letter
        homophonic map m: U u P u S -> Sigma_23 (two-stage hierarchical SA + 4-gram polish).
      * B3_fully_blind: ZERO knowledge of Greshko's CSV; fits a blind Dirichlet-sparse EM
        mixture P(w) = pi_U P_U(w) + (1-pi_U) sum_{p+s=w} P_P(p) P_S(s) (+ optional 2-part
        compound splits), builds C_total = C_PS + C_UU + C_UP + C_SU + C_SP in disjoint
        ("U",w)/("P",p)/("S",s) namespaces, and runs hierarchical SA + 4-gram polish.
"""

from __future__ import annotations

import csv
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp

from experiments.e1_calibration.schemes import (
    NAIBBE_CARD_WEIGHTS_52,
    OFFICIAL_NAIBBE_CSV,
    load_official_naibbe_map,
)
from experiments.e4_cryptanalysis import E4_N_NULL_SOLVER
from experiments.e4_cryptanalysis.controls_e4 import (
    ALPHA_23,
    BOS_IDX,
    CHAR2IDX,
    EOS_IDX,
    IDX2CHAR,
    DisjointTextLM,
    FastCharKneserNey,
    LabeledCorpus,
    split_train_test_lines,
)

K23 = 23
SYM_PAD = 23   # '^' in dense word/stream tables
SYM_EOS = 24   # '$' in dense word table

_DENSE_KN4_CACHE: dict[tuple[str, str], np.ndarray] = {}


# ---------------------------------------------------------------------------
# Fast Dense Float32 4-Gram Kneser-Ney Lookup Table (exact match to FastCharKneserNey)
# ---------------------------------------------------------------------------
def build_dense_kn4_table(kn4: FastCharKneserNey, *, word_mode: bool) -> np.ndarray:
    """Materialize exact 4-gram KN log2 P(c3 | c0, c1, c2) as a float32 tensor.

    word_mode=True  -> shape (25, 25, 25, 25), alphabet 0..22 = ALPHA_23, 23='^', 24='$'.
    word_mode=False -> shape (24, 24, 24, 24), alphabet 0..22 = ALPHA_23, 23='^'.
    """
    S = 25 if word_mode else 24
    c2i = dict(CHAR2IDX)
    c2i["^"] = SYM_PAD
    if word_mode:
        c2i["$"] = SYM_EOS
    d = float(kn4.discount)

    # Order 1: Kneser-Ney continuation unigram probs
    p1 = np.full(S, (0.1) / (kn4.total_bi + 0.1 * kn4.alpha_size), dtype=np.float64)
    for ch, cnt in kn4.cont.items():
        if ch in c2i:
            p1[c2i[ch]] = (cnt + 0.1) / (kn4.total_bi + 0.1 * kn4.alpha_size)

    # Order 2: (S, S)
    p2 = np.broadcast_to(p1[None, :], (S, S)).copy()
    for ctx, row in kn4.counts[2].items():
        if len(ctx) != 1 or ctx not in c2i:
            continue
        i2 = c2i[ctx]
        tot = kn4.totals[2][ctx]
        if tot <= 0:
            continue
        lam = (d * len(row)) / tot
        p2[i2] = lam * p1
        for ch, c in row.items():
            if ch in c2i and c > 0:
                p2[i2, c2i[ch]] += max(c - d, 0.0) / tot

    # Order 3: (S, S, S)
    p3 = np.broadcast_to(p2[None, :, :], (S, S, S)).copy()
    for ctx, row in kn4.counts[3].items():
        if len(ctx) != 2 or ctx[0] not in c2i or ctx[1] not in c2i:
            continue
        i1, i2 = c2i[ctx[0]], c2i[ctx[1]]
        tot = kn4.totals[3][ctx]
        if tot <= 0:
            continue
        lam = (d * len(row)) / tot
        p3[i1, i2] = lam * p2[i2]
        for ch, c in row.items():
            if ch in c2i and c > 0:
                p3[i1, i2, c2i[ch]] += max(c - d, 0.0) / tot

    # Order 4: (S, S, S, S)
    p4 = np.broadcast_to(p3[None, :, :, :], (S, S, S, S)).copy()
    for ctx, row in kn4.counts[4].items():
        if len(ctx) != 3 or ctx[0] not in c2i or ctx[1] not in c2i or ctx[2] not in c2i:
            continue
        i0, i1, i2 = c2i[ctx[0]], c2i[ctx[1]], c2i[ctx[2]]
        tot = kn4.totals[4][ctx]
        if tot <= 0:
            continue
        lam = (d * len(row)) / tot
        p4[i0, i1, i2] = lam * p3[i1, i2]
        for ch, c in row.items():
            if ch in c2i and c > 0:
                p4[i0, i1, i2, c2i[ch]] += max(c - d, 0.0) / tot

    return np.log2(np.maximum(p4, 1e-12)).astype(np.float32)


def get_dense_kn4(lm: DisjointTextLM, *, word_mode: bool) -> np.ndarray:
    key = (lm.name, "word" if word_mode else "stream")
    tbl = _DENSE_KN4_CACHE.get(key)
    if tbl is None:
        tbl = build_dense_kn4_table(lm.kn4_word if word_mode else lm.kn4_stream, word_mode=word_mode)
        _DENSE_KN4_CACHE[key] = tbl
    return tbl


def _pack_symbol_sequences_for_kn4(
    seqs: Sequence[Sequence[int]],
    *,
    word_mode: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack symbol-id sequences into flat 4-gram index arrays (s0, s1, s2, s3) + flat pad mask.

    Negative IDs encode fixed boundaries: -1 = '^' (SYM_PAD), -2 = '$' (SYM_EOS).
    Returns (flat_ids, q0, q1, q2, q3) indexing into the mapped array where mapping table
    has length V + 2 (ext_map[0..V-1] = m[0..V-1], ext_map[V] = SYM_PAD, ext_map[V+1] = SYM_EOS).
    Actually simpler: returns (a0, a1, a2, a3) with raw IDs where PAD/EOS are mapped via
    caller's V offset! Returns (seqs_flat_0..3) using sentinel -1 (EOS) and -2 (PAD).
    """
    a0: list[int] = []
    a1: list[int] = []
    a2: list[int] = []
    a3: list[int] = []
    PAD = -2
    EOS = -1
    for seq in seqs:
        if not seq:
            continue
        p0, p1, p2 = PAD, PAD, PAD
        for s in seq:
            a0.append(p0)
            a1.append(p1)
            a2.append(p2)
            a3.append(int(s))
            p0, p1, p2 = p1, p2, int(s)
        if word_mode:
            a0.append(p0)
            a1.append(p1)
            a2.append(p2)
            a3.append(EOS)
    return (
        np.asarray(a0, dtype=np.int32),
        np.asarray(a1, dtype=np.int32),
        np.asarray(a2, dtype=np.int32),
        np.asarray(a3, dtype=np.int32),
        np.asarray([len(a3)], dtype=np.int64),
    )


def score_bpc_packed(
    m: np.ndarray,
    packed: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    kn4_tbl: np.ndarray,
) -> float:
    a0, a1, a2, a3, n_arr = packed
    n = int(n_arr[0])
    if n == 0:
        return 10.0
    V = len(m)
    ext = np.empty(V + 2, dtype=np.int32)
    ext[:V] = m
    ext[V] = SYM_PAD      # indexed by -2
    ext[V + 1] = SYM_EOS  # indexed by -1
    return float(-np.sum(kn4_tbl[ext[a0], ext[a1], ext[a2], ext[a3]], dtype=np.float64) / n)


def greedy_4gram_polish(
    m_init: np.ndarray,
    active_syms: np.ndarray,
    seqs: Sequence[Sequence[int]],
    kn4_tbl: np.ndarray,
    *,
    word_mode: bool,
    bijective: bool = False,
    n_passes: int = 2,
    uni_counts: np.ndarray | None = None,
    pi_23: np.ndarray | None = None,
    lam_uni_bits: float = 0.05,
    max_syms: int = 220,
) -> tuple[np.ndarray, float]:
    """Exact greedy coordinate ascent (or pairwise swaps if bijective) directly on 4-gram KN."""
    m = m_init.copy()
    V = len(m)
    packed = _pack_symbol_sequences_for_kn4(seqs, word_mode=word_mode)
    a0, a1, a2, a3, n_arr = packed
    n = int(n_arr[0])
    if n == 0 or len(active_syms) == 0:
        return m, score_bpc_packed(m, packed, kn4_tbl)

    # Convert negative sentinels to V (PAD) and V+1 (EOS)
    i0 = np.where(a0 == -2, V, np.where(a0 == -1, V + 1, a0))
    i1 = np.where(a1 == -2, V, np.where(a1 == -1, V + 1, a1))
    i2 = np.where(a2 == -2, V, np.where(a2 == -1, V + 1, a2))
    i3 = np.where(a3 == -2, V, np.where(a3 == -1, V + 1, a3))

    ext = np.empty(V + 2, dtype=np.int32)
    ext[:V] = m
    ext[V] = SYM_PAD
    ext[V + 1] = SYM_EOS

    # Build occurrence index lists per active symbol for fast local 4-gram delta
    use_syms = active_syms[:max_syms]
    occ: dict[int, list[int]] = {int(s): [] for s in use_syms}
    use_set = set(occ.keys())
    for pos in range(n):
        s0, s1, s2, s3 = int(i0[pos]), int(i1[pos]), int(i2[pos]), int(i3[pos])
        seen: set[int] = set()
        if s0 in use_set:
            occ[s0].append(pos)
            seen.add(s0)
        if s1 in use_set and s1 not in seen:
            occ[s1].append(pos)
            seen.add(s1)
        if s2 in use_set and s2 not in seen:
            occ[s2].append(pos)
            seen.add(s2)
        if s3 in use_set and s3 not in seen:
            occ[s3].append(pos)
    occ_arr = {s: np.asarray(ps, dtype=np.int32) for s, ps in occ.items() if ps}

    c0 = ext[i0]
    c1 = ext[i1]
    c2 = ext[i2]
    c3 = ext[i3]
    tot_lp = float(np.sum(kn4_tbl[c0, c1, c2, c3], dtype=np.float64))

    if bijective:
        # Pairwise swaps between active symbols (only V <= 23)
        for _ in range(n_passes + 2):
            improved = False
            for idx_a in range(len(use_syms)):
                sa = int(use_syms[idx_a])
                for idx_b in range(idx_a + 1, len(use_syms)):
                    sb = int(use_syms[idx_b])
                    la, lb = int(m[sa]), int(m[sb])
                    if la == lb:
                        continue
                    pa = occ_arr.get(sa)
                    pb = occ_arr.get(sb)
                    if pa is None and pb is None:
                        continue
                    pos = np.union1d(pa if pa is not None else np.empty(0, dtype=np.int32),
                                     pb if pb is not None else np.empty(0, dtype=np.int32))
                    old_s = float(np.sum(kn4_tbl[ext[i0[pos]], ext[i1[pos]], ext[i2[pos]], ext[i3[pos]]], dtype=np.float64))
                    ext[sa], ext[sb] = lb, la
                    new_s = float(np.sum(kn4_tbl[ext[i0[pos]], ext[i1[pos]], ext[i2[pos]], ext[i3[pos]]], dtype=np.float64))
                    if new_s > old_s + 1e-4:
                        m[sa], m[sb] = lb, la
                        tot_lp += (new_s - old_s)
                        improved = True
                    else:
                        ext[sa], ext[sb] = la, lb
            if not improved:
                break
        return m, float(-tot_lp / n)

    # Many-to-one coordinate ascent with exact symmetric-KL (Jeffreys) unigram regularizer
    cnt_let = np.zeros(K23, dtype=np.float64)
    u_tot = 1.0
    if uni_counts is not None:
        np.add.at(cnt_let, m, uni_counts)
        u_tot = max(1.0, float(uni_counts.sum()))

    def _kl_bits_pen(cl: np.ndarray) -> float:
        if pi_23 is None or lam_uni_bits <= 0.0:
            return 0.0
        q = (cl + 1.0) / (u_tot + K23)
        lp = np.log(np.maximum(pi_23, 1e-12))
        lq = np.log(np.maximum(q, 1e-12))
        return float(lam_uni_bits * u_tot * np.sum((q - pi_23) * (lq - lp)))

    for _ in range(n_passes):
        improved = False
        for s_np in use_syms:
            s = int(s_np)
            pos = occ_arr.get(s)
            if pos is None or len(pos) == 0:
                continue
            p0 = i0[pos]
            p1 = i1[pos]
            p2 = i2[pos]
            p3 = i3[pos]
            m0 = (p0 == s)
            m1 = (p1 == s)
            m2 = (p2 == s)
            m3 = (p3 == s)
            x0 = ext[p0]
            x1 = ext[p1]
            x2 = ext[p2]
            x3 = ext[p3]
            old_l = int(m[s])
            us = float(uni_counts[s]) if uni_counts is not None else 0.0
            base_cl = cnt_let.copy()
            base_cl[old_l] -= us
            best_l = old_l
            best_val = -1e18
            old_raw = 0.0
            best_raw = 0.0
            for cand in range(K23):
                t0 = np.where(m0, cand, x0) if np.any(m0) else x0
                t1 = np.where(m1, cand, x1) if np.any(m1) else x1
                t2 = np.where(m2, cand, x2) if np.any(m2) else x2
                t3 = np.where(m3, cand, x3) if np.any(m3) else x3
                raw_ll = float(np.sum(kn4_tbl[t0, t1, t2, t3], dtype=np.float64))
                if cand == old_l:
                    old_raw = raw_ll
                val = raw_ll
                if pi_23 is not None and lam_uni_bits > 0.0 and us > 0.0:
                    tmp_cl = base_cl.copy()
                    tmp_cl[cand] += us
                    val -= _kl_bits_pen(tmp_cl)
                if val > best_val:
                    best_val = val
                    best_l = cand
                    best_raw = raw_ll
            if best_l != old_l:
                old_obj = old_raw - _kl_bits_pen(cnt_let)
                if best_val > old_obj + 1e-4:
                    cnt_let[old_l] -= us
                    cnt_let[best_l] += us
                    ext[s] = best_l
                    m[s] = best_l
                    tot_lp += (best_raw - old_raw)
                    improved = True
        if not improved:
            break
    return m, float(-tot_lp / n)


# ---------------------------------------------------------------------------
# Shared Core Optimizer: SVD/PMI + Freq + Baum-Welch EM + Incremental SA
# ---------------------------------------------------------------------------
def _spectral_pmi_init(
    C: np.ndarray,
    u: np.ndarray,
    T_tgt: np.ndarray,
    pi_tgt: np.ndarray,
    rng: np.random.Generator,
    *,
    bijective: bool = False,
) -> np.ndarray:
    """Initialize symbol-to-letter mapping via centered PMI SVD alignment + Hungarian/greedy."""
    V = len(u)
    m = np.empty(V, dtype=np.int32)
    # Build target PMI matrix
    P_t = pi_tgt[:, None] * T_tgt
    pmi_t = np.log(np.maximum(P_t, 1e-9) / np.maximum(pi_tgt[:, None] * pi_tgt[None, :], 1e-9))
    r = min(6, K23 - 1, max(1, V - 1))
    Ut, St, Vtt = np.linalg.svd(pmi_t, full_matrices=False)
    et = np.hstack([Ut[:, :r] * np.sqrt(np.maximum(St[:r], 1e-9)), Vtt[:r, :].T * np.sqrt(np.maximum(St[:r], 1e-9))])
    et /= np.maximum(np.linalg.norm(et, axis=1, keepdims=True), 1e-9)

    tot_c = max(1.0, float(C.sum()))
    ps = np.maximum(u, 0.5) / max(1.0, float(u.sum()))
    P_s = (C + 0.05) / (tot_c + 0.05 * V * V)
    pmi_s = np.log(np.maximum(P_s, 1e-9) / np.maximum(ps[:, None] * ps[None, :], 1e-9))
    Us, Ss, Vst = np.linalg.svd(pmi_s, full_matrices=False)
    es = np.hstack([Us[:, :r] * np.sqrt(np.maximum(Ss[:r], 1e-9)), Vst[:r, :].T * np.sqrt(np.maximum(Ss[:r], 1e-9))])
    es /= np.maximum(np.linalg.norm(es, axis=1, keepdims=True), 1e-9)

    # Random orthogonal sign flips for SVD subspace symmetry (pick best cosine match)
    signs = rng.choice([-1.0, 1.0], size=r)
    es_s = es * np.concatenate([signs, signs])[None, :]
    sim = es_s @ et.T  # (V, 23)
    if bijective and V == K23:
        _, col_ind = linear_sum_assignment(-sim)
        return col_ind.astype(np.int32)
    # Mix with log frequency-rank similarity
    log_ps = np.log(ps)[:, None]
    log_pt = np.log(np.maximum(pi_tgt, 1e-9))[None, :]
    score = sim - 0.15 * np.abs(log_ps - log_pt)
    return np.argmax(score, axis=1).astype(np.int32)


def _freq_tier_init(
    u: np.ndarray,
    pi_tgt: np.ndarray,
    rng: np.random.Generator,
    *,
    bijective: bool = False,
) -> np.ndarray:
    """Assign symbols to letters matching target unigram distribution (with small jitter)."""
    V = len(u)
    if bijective and V == K23:
        os_ = np.argsort(-(u + rng.normal(0.0, max(0.1, 0.08 * np.std(u)), size=V)))
        ot_ = np.argsort(-pi_tgt)
        m = np.empty(K23, dtype=np.int32)
        m[os_] = ot_
        return m
    # Greedy mass-balancing assignment from highest-count symbol downward
    order = np.argsort(-u)
    tot_u = max(1.0, float(u.sum()))
    rem = pi_tgt * tot_u * rng.uniform(0.85, 1.15, size=K23)
    m = np.empty(V, dtype=np.int32)
    for s in order:
        if u[s] <= 0:
            m[s] = int(np.argmax(pi_tgt))
            continue
        # Pick letter with largest remaining capacity (breaking ties toward best fit)
        a = int(np.argmax(rem))
        m[s] = a
        rem[a] -= u[s]
    return m


def _em_warm_start(
    seqs: Sequence[Sequence[int]],
    V: int,
    T_tgt: np.ndarray,
    pi_tgt: np.ndarray,
    rng: np.random.Generator,
    *,
    n_iters: int = 8,
    max_seqs: int = 400,
) -> np.ndarray:
    """Batched Baum-Welch EM with fixed plaintext transition matrix T_tgt and Dirichlet-perturbed E."""
    # E[a, s] = P(symbol s | letter a), shape (K23, V)
    E = rng.dirichlet(np.full(V, 1.2), size=K23)
    use_seqs = [np.asarray(sq, dtype=np.int32) for sq in seqs if len(sq) >= 2][:max_seqs]
    if not use_seqs:
        return rng.integers(0, K23, size=V, dtype=np.int32)
    T_T = T_tgt.T.copy()
    for _ in range(n_iters):
        acc = np.full((K23, V), 1e-4, dtype=np.float64)
        for sq in use_seqs:
            L = len(sq)
            em = E[:, sq].T  # (L, K23)
            alpha = np.empty((L, K23), dtype=np.float64)
            scale = np.empty(L, dtype=np.float64)
            alpha[0] = pi_tgt * em[0]
            sc0 = max(1e-300, float(alpha[0].sum()))
            alpha[0] /= sc0
            scale[0] = sc0
            for t in range(1, L):
                a_t = (alpha[t - 1] @ T_tgt) * em[t]
                sc = max(1e-300, float(a_t.sum()))
                alpha[t] = a_t / sc
                scale[t] = sc
            beta = np.ones(K23, dtype=np.float64)
            gamma_last = alpha[-1] * beta
            acc[:, sq[-1]] += gamma_last
            for t in range(L - 2, -1, -1):
                beta = (beta * em[t + 1]) @ T_T
                beta /= max(1e-300, scale[t + 1])
                g = alpha[t] * beta
                gs = max(1e-300, float(g.sum()))
                acc[:, sq[t]] += g / gs
        E = acc / acc.sum(axis=1, keepdims=True)
    # Assign each symbol to MAP letter given E * pi_tgt
    post = pi_tgt[:, None] * E
    return np.argmax(post, axis=0).astype(np.int32)


def _sym_kl_nats(cnt_let: np.ndarray, pi_tgt: np.ndarray, u_tot: float) -> float:
    """Symmetric KL (Jeffreys divergence) KL(pi||q) + KL(q||pi) >= 0; blocks single-letter collapse."""
    q = (cnt_let + 1.0) / (u_tot + K23)
    lp = np.log(np.maximum(pi_tgt, 1e-12))
    lq = np.log(np.maximum(q, 1e-12))
    return float(np.sum((q - pi_tgt) * (lq - lp)))


def _eval_kl_penalty(cnt_let: np.ndarray, pi_tgt: np.ndarray, u_tot: float, lam_uni: float) -> float:
    if lam_uni <= 0.0:
        return 0.0
    return float(-lam_uni * u_tot * _sym_kl_nats(cnt_let, pi_tgt, u_tot))


def _run_sa_homophonic(
    C: np.ndarray,
    u: np.ndarray,
    c_bos: np.ndarray,
    c_eos: np.ndarray,
    L: np.ndarray,
    l_bos: np.ndarray,
    l_eos: np.ndarray,
    pi_tgt: np.ndarray,
    m_init: np.ndarray,
    active_syms: np.ndarray,
    rng: np.random.Generator,
    *,
    sa_steps: int,
    lam_uni: float,
    t_start: float = 2.5,
    t_end: float = 0.02,
    bijective: bool = False,
) -> tuple[np.ndarray, float]:
    """Fast incremental SA / coordinate ascent maintaining outgoing A and incoming B (V x 23)."""
    V = len(u)
    m = m_init.copy()
    if len(active_syms) < 2:
        return m, 0.0

    # Build A[s, b] = sum_v C[s, v] [m[v]==b], B[s, a] = sum_v C[v, s] [m[v]==a]
    M = np.zeros((V, K23), dtype=np.float64)
    M[np.arange(V), m] = 1.0
    A = C @ M
    B = C.T @ M
    cnt_let = np.zeros(K23, dtype=np.float64)
    np.add.at(cnt_let, m, u)
    u_tot = max(1.0, float(u.sum()))

    def _full_score() -> float:
        ll = float(np.sum(A * L[m])) + float(np.dot(c_bos, l_bos[m])) + float(np.dot(c_eos, l_eos[m]))
        return ll + _eval_kl_penalty(cnt_let, pi_tgt, u_tot, lam_uni)

    cur_sc = _full_score()
    best_sc = cur_sc
    best_m = m.copy()
    diag_C = np.diag(C)
    log_pi = np.log(np.maximum(pi_tgt, 1e-12))
    denom_q = u_tot + K23

    def _delta_reassign_ll(s: int, a_old: int, a_new: int) -> float:
        d_out = float(np.dot(A[s], L[a_new] - L[a_old]))
        d_in = float(np.dot(B[s], L[:, a_new] - L[:, a_old]))
        cs = float(diag_C[s])
        if cs != 0.0:
            # Remove double-counted & stale self-loop terms, add true new self-loop
            d_self = cs * float(
                (L[a_new, a_new] - L[a_new, a_old] - L[a_old, a_new] + L[a_old, a_old])
            )
        else:
            d_self = 0.0
        d_be = float(c_bos[s] * (l_bos[a_new] - l_bos[a_old]) + c_eos[s] * (l_eos[a_new] - l_eos[a_old]))
        return d_out + d_in + d_self + d_be

    def _delta_kl(us: float, a_old: int, a_new: int) -> float:
        if lam_uni <= 0.0 or us == 0.0:
            return 0.0
        qo0 = (cnt_let[a_old] + 1.0) / denom_q
        qo1 = max(1e-12, (cnt_let[a_old] - us + 1.0) / denom_q)
        qn0 = (cnt_let[a_new] + 1.0) / denom_q
        qn1 = (cnt_let[a_new] + us + 1.0) / denom_q
        po, lpo = float(pi_tgt[a_old]), float(log_pi[a_old])
        pn, lpn = float(pi_tgt[a_new]), float(log_pi[a_new])
        d_sym = (
            (qo1 - po) * (math.log(qo1) - lpo) - (qo0 - po) * (math.log(qo0) - lpo)
            + (qn1 - pn) * (math.log(qn1) - lpn) - (qn0 - pn) * (math.log(qn0) - lpn)
        )
        return float(-lam_uni * u_tot * d_sym)

    def _apply_move(s: int, a_old: int, a_new: int) -> None:
        A[:, a_old] -= C[:, s]
        A[:, a_new] += C[:, s]
        B[:, a_old] -= C[s, :]
        B[:, a_new] += C[s, :]
        cnt_let[a_old] -= u[s]
        cnt_let[a_new] += u[s]
        m[s] = a_new

    n_act = len(active_syms)
    # Weight sampling slightly toward higher-count symbols for faster convergence
    act_w = np.sqrt(np.maximum(u[active_syms], 1.0))
    act_p = act_w / act_w.sum()
    cool = math.log(max(1e-6, t_end / t_start)) / max(1, sa_steps)

    # Pre-draw random numbers in bulk for speed
    r_type = rng.random(sa_steps)
    r_acc = rng.random(sa_steps)
    r_s1 = rng.choice(active_syms, size=sa_steps, p=act_p)
    r_s2 = rng.choice(active_syms, size=sa_steps, p=act_p)
    r_a = rng.integers(0, K23, size=sa_steps)
    r_b = rng.integers(0, K23, size=sa_steps)

    for step in range(sa_steps):
        temp = t_start * math.exp(cool * step)
        if bijective:
            s1 = int(r_s1[step])
            s2 = int(r_s2[step])
            if s1 == s2:
                continue
            a1, a2 = int(m[s1]), int(m[s2])
            if a1 == a2:
                continue
            d1 = _delta_reassign_ll(s1, a1, a2)
            _apply_move(s1, a1, a2)
            d2 = _delta_reassign_ll(s2, a2, a1)
            d = d1 + d2
            if d >= 0.0 or (temp > 1e-6 and math.log(max(1e-300, float(r_acc[step]))) * temp < d):
                _apply_move(s2, a2, a1)
                cur_sc += d
                if cur_sc > best_sc:
                    best_sc = cur_sc
                    best_m = m.copy()
            else:
                _apply_move(s1, a2, a1)
            continue

        rt = float(r_type[step])
        if rt < 0.72:
            # 1-symbol reassignment
            s = int(r_s1[step])
            a_old = int(m[s])
            a_new = int(r_a[step])
            if a_new == a_old:
                continue
            d = _delta_reassign_ll(s, a_old, a_new) + _delta_kl(float(u[s]), a_old, a_new)
            if d >= 0.0 or (temp > 1e-6 and math.log(max(1e-300, float(r_acc[step]))) * temp < d):
                _apply_move(s, a_old, a_new)
                cur_sc += d
                if cur_sc > best_sc:
                    best_sc = cur_sc
                    best_m = m.copy()
        elif rt < 0.96 or V > 520:
            # 2-symbol swap
            s1 = int(r_s1[step])
            s2 = int(r_s2[step])
            if s1 == s2:
                continue
            a1, a2 = int(m[s1]), int(m[s2])
            if a1 == a2:
                continue
            d1 = _delta_reassign_ll(s1, a1, a2) + _delta_kl(float(u[s1]), a1, a2)
            _apply_move(s1, a1, a2)
            d2 = _delta_reassign_ll(s2, a2, a1) + _delta_kl(float(u[s2]), a2, a1)
            d = d1 + d2
            if d >= 0.0 or (temp > 1e-6 and math.log(max(1e-300, float(r_acc[step]))) * temp < d):
                _apply_move(s2, a2, a1)
                cur_sc += d
                if cur_sc > best_sc:
                    best_sc = cur_sc
                    best_m = m.copy()
            else:
                _apply_move(s1, a2, a1)
        else:
            # 2-letter cluster swap (swap all active symbols assigned to a <-> b)
            a, b = int(r_a[step]), int(r_b[step])
            if a == b:
                continue
            sa_idx = active_syms[m[active_syms] == a]
            sb_idx = active_syms[m[active_syms] == b]
            if len(sa_idx) == 0 and len(sb_idx) == 0:
                continue
            # Evaluate via fast 23x23 aggregated matrix
            M_tmp = np.zeros((V, K23), dtype=np.float64)
            M_tmp[np.arange(V), m] = 1.0
            m_new = m.copy()
            m_new[sa_idx] = b
            m_new[sb_idx] = a
            Mn = M_tmp.copy()
            Mn[sa_idx, a] = 0.0
            Mn[sa_idx, b] = 1.0
            Mn[sb_idx, b] = 0.0
            Mn[sb_idx, a] = 1.0
            Gn = Mn.T @ C @ Mn
            Go = M_tmp.T @ C @ M_tmp
            d_ll = float(np.sum((Gn - Go) * L))
            d_be = float(
                np.sum(c_bos[sa_idx]) * (l_bos[b] - l_bos[a])
                + np.sum(c_bos[sb_idx]) * (l_bos[a] - l_bos[b])
                + np.sum(c_eos[sa_idx]) * (l_eos[b] - l_eos[a])
                + np.sum(c_eos[sb_idx]) * (l_eos[a] - l_eos[b])
            )
            du_a = float(np.sum(u[sa_idx]))
            du_b = float(np.sum(u[sb_idx]))
            d_kl = 0.0
            if lam_uni > 0.0:
                qa0 = (cnt_let[a] + 1.0) / denom_q
                qa1 = max(1e-12, (cnt_let[a] - du_a + du_b + 1.0) / denom_q)
                qb0 = (cnt_let[b] + 1.0) / denom_q
                qb1 = max(1e-12, (cnt_let[b] - du_b + du_a + 1.0) / denom_q)
                pa_v, lpa = float(pi_tgt[a]), float(log_pi[a])
                pb_v, lpb = float(pi_tgt[b]), float(log_pi[b])
                d_kl = float(
                    -lam_uni * u_tot * (
                        (qa1 - pa_v) * (math.log(qa1) - lpa) - (qa0 - pa_v) * (math.log(qa0) - lpa)
                        + (qb1 - pb_v) * (math.log(qb1) - lpb) - (qb0 - pb_v) * (math.log(qb0) - lpb)
                    )
                )
            d = d_ll + d_be + d_kl
            if d >= 0.0 or (temp > 1e-6 and math.log(max(1e-300, float(r_acc[step]))) * temp < d):
                # Swap A/B columns incrementally
                if len(sa_idx) > 0:
                    cs_out = C[:, sa_idx].sum(axis=1)
                    cs_in = C[sa_idx, :].sum(axis=0)
                    A[:, a] -= cs_out
                    A[:, b] += cs_out
                    B[:, a] -= cs_in
                    B[:, b] += cs_in
                if len(sb_idx) > 0:
                    cs_out = C[:, sb_idx].sum(axis=1)
                    cs_in = C[sb_idx, :].sum(axis=0)
                    A[:, b] -= cs_out
                    A[:, a] += cs_out
                    B[:, b] -= cs_in
                    B[:, a] += cs_in
                cnt_let[a] = cnt_let[a] - du_a + du_b
                cnt_let[b] = cnt_let[b] - du_b + du_a
                m = m_new
                cur_sc += d
                if cur_sc > best_sc:
                    best_sc = cur_sc
                    best_m = m.copy()

    # Final deterministic greedy 1-symbol coordinate ascent pass on best_m (non-bijective)
    if not bijective:
        m = best_m.copy()
        M = np.zeros((V, K23), dtype=np.float64)
        M[np.arange(V), m] = 1.0
        A = C @ M
        B = C.T @ M
        cnt_let = np.zeros(K23, dtype=np.float64)
        np.add.at(cnt_let, m, u)
        for _ in range(3):
            imp = False
            for s_np in active_syms:
                s = int(s_np)
                a_old = int(m[s])
                us = float(u[s])
                # Vectorized score over all 23 candidate letters
                cs = float(diag_C[s])
                ll_vec = (L @ A[s]) + (L.T @ B[s]) + cs * (np.diag(L) - L[:, a_old] - L[a_old, :]) + c_bos[s] * l_bos + c_eos[s] * l_eos
                if lam_uni > 0.0 and us > 0.0:
                    base_c = cnt_let.copy()
                    base_c[a_old] -= us
                    q0_v = np.maximum(1e-12, (base_c + 1.0) / denom_q)
                    q1_v = (base_c + us + 1.0) / denom_q
                    ll_vec -= lam_uni * u_tot * ((q1_v - pi_tgt) * (np.log(q1_v) - log_pi) - (q0_v - pi_tgt) * (np.log(q0_v) - log_pi))
                a_new = int(np.argmax(ll_vec))
                if a_new != a_old and ll_vec[a_new] > ll_vec[a_old] + 1e-6:
                    _apply_move(s, a_old, a_new)
                    imp = True
            if not imp:
                break
        best_m = m
        best_sc = _full_score()
    return best_m, best_sc


def _attach_rare_symbols_map(
    m: np.ndarray,
    C: np.ndarray,
    u: np.ndarray,
    c_bos: np.ndarray,
    c_eos: np.ndarray,
    L: np.ndarray,
    l_bos: np.ndarray,
    l_eos: np.ndarray,
    pi_tgt: np.ndarray,
    rare_syms: np.ndarray,
    *,
    prior_weight: float = 2.0,
) -> np.ndarray:
    """Attach lower-count symbols deterministically via MAP bigram evidence + log-unigram prior."""
    out = m.copy()
    log_pi = np.log(np.maximum(pi_tgt, 1e-9))
    V = len(u)
    M = np.zeros((V, K23), dtype=np.float64)
    M[np.arange(V), out] = 1.0
    A = C @ M
    B = C.T @ M
    for s_np in rare_syms:
        s = int(s_np)
        if u[s] <= 0:
            out[s] = int(np.argmax(pi_tgt))
            continue
        sc = (L @ A[s]) + (L.T @ B[s]) + c_bos[s] * l_bos + c_eos[s] * l_eos + prior_weight * log_pi
        out[s] = int(np.argmax(sc))
    return out


def optimize_homophonic_mapping(
    C: np.ndarray,
    u: np.ndarray,
    lm: DisjointTextLM,
    seqs_for_rescore: Sequence[Sequence[int]],
    *,
    c_bos: np.ndarray | None = None,
    c_eos: np.ndarray | None = None,
    word_mode: bool = False,
    bijective: bool = False,
    n_restarts: int = 12,
    sa_steps: int = 6000,
    min_sym_cnt: int = 5,
    hierarchical_core_cnt: int | None = None,
    lam_uni: float = 0.22,
    seed: int = 42,
    do_em_warm_starts: int = 2,
    top_k_polish: int = 3,
    polish_max_syms: int = 180,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Multi-start homophonic mapping optimizer with 4-gram KN rescoring on train_lines."""
    V = len(u)
    rng = np.random.default_rng(seed)
    L = lm.log_T_word[:K23, :K23] if word_mode else lm.log_T_stream
    T_p = lm.T_word[:K23, :K23] if word_mode else lm.T_stream
    T_p = T_p / np.maximum(T_p.sum(axis=1, keepdims=True), 1e-12)
    cb = c_bos if c_bos is not None else np.zeros(V, dtype=np.float64)
    ce = c_eos if c_eos is not None else np.zeros(V, dtype=np.float64)
    lb = lm.log_T_word[BOS_IDX, :K23] if word_mode else np.zeros(K23, dtype=np.float64)
    le = lm.log_T_word[:K23, EOS_IDX] if word_mode else np.zeros(K23, dtype=np.float64)
    pi = lm.pi_23

    if bijective:
        active = np.arange(V, dtype=np.int32)
        rare = np.empty(0, dtype=np.int32)
    else:
        act_mask = u >= min_sym_cnt
        if int(act_mask.sum()) < min(10, V):
            top_idx = np.argsort(-u)[: min(20, V)]
            act_mask[top_idx] = True
        active = np.argsort(-u)
        active = active[act_mask[active]][:420].astype(np.int32)
        rare = np.setdiff1d(np.arange(V, dtype=np.int32), active)

    kn4_tbl = get_dense_kn4(lm, word_mode=word_mode)
    packed = _pack_symbol_sequences_for_kn4(seqs_for_rescore, word_mode=word_mode)

    candidates: list[tuple[float, np.ndarray, str]] = []
    for r in range(n_restarts):
        r_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        if r == 0:
            m0 = _freq_tier_init(u, pi, r_rng, bijective=bijective)
            init_tag = "freq"
        elif r < 3:
            m0 = _spectral_pmi_init(C, u, T_p, pi, r_rng, bijective=bijective)
            init_tag = "svd_pmi"
        elif (not bijective) and r < 3 + do_em_warm_starts and V <= 160:
            m0 = _em_warm_start(seqs_for_rescore, V, T_p, pi, r_rng, n_iters=6, max_seqs=250)
            init_tag = "baum_welch_em"
        else:
            if bijective and V == K23:
                m0 = r_rng.permutation(K23).astype(np.int32)
            elif r % 2 == 0:
                m0 = _freq_tier_init(u, pi, r_rng, bijective=False)
            else:
                m0 = r_rng.choice(K23, size=V, p=pi).astype(np.int32)
            init_tag = "random"

        if (not bijective) and hierarchical_core_cnt is not None:
            core = active[u[active] >= hierarchical_core_cnt]
            if len(core) >= 20 and len(core) < len(active):
                m_c, _ = _run_sa_homophonic(
                    C, u, cb, ce, L, lb, le, pi, m0, core, r_rng,
                    sa_steps=int(sa_steps * 0.65), lam_uni=lam_uni, bijective=False,
                )
                rest = np.setdiff1d(active, core)
                m_c = _attach_rare_symbols_map(m_c, C, u, cb, ce, L, lb, le, pi, rest, prior_weight=1.5)
                m_opt, bg_sc = _run_sa_homophonic(
                    C, u, cb, ce, L, lb, le, pi, m_c, active, r_rng,
                    sa_steps=int(sa_steps * 0.55), lam_uni=lam_uni, t_start=1.2, t_end=0.015, bijective=False,
                )
            else:
                m_opt, bg_sc = _run_sa_homophonic(
                    C, u, cb, ce, L, lb, le, pi, m0, active, r_rng,
                    sa_steps=sa_steps, lam_uni=lam_uni, bijective=False,
                )
        else:
            m_opt, bg_sc = _run_sa_homophonic(
                C, u, cb, ce, L, lb, le, pi, m0, active, r_rng,
                sa_steps=sa_steps, lam_uni=0.0 if bijective else lam_uni, bijective=bijective,
            )

        if len(rare) > 0:
            m_opt = _attach_rare_symbols_map(m_opt, C, u, cb, ce, L, lb, le, pi, rare, prior_weight=2.0)
        bpc_tr = score_bpc_packed(m_opt, packed, kn4_tbl)
        cl_tr = np.zeros(K23, dtype=np.float64)
        np.add.at(cl_tr, m_opt, u)
        kl_tr = 0.0 if bijective else _sym_kl_nats(cl_tr, pi, max(1.0, float(u.sum())))
        # Rank restarts by regularized 4-gram KN bpc (blocks single-letter collapse!)
        candidates.append((bpc_tr + 1.25 * kl_tr, m_opt, init_tag))

    candidates.sort(key=lambda x: x[0])
    best_reg = 1e9
    best_bpc = 1e9
    best_kl = 0.0
    best_m = candidates[0][1]
    best_tag = candidates[0][2]
    kl_pol_w = 0.0 if bijective else max(1.10, lam_uni * 1.6)
    for _, m_cand, tag in candidates[: min(top_k_polish, len(candidates))]:
        m_pol, bpc_pol = greedy_4gram_polish(
            m_cand, active, seqs_for_rescore, kn4_tbl,
            word_mode=word_mode, bijective=bijective, n_passes=2,
            uni_counts=None if bijective else u, pi_23=None if bijective else pi,
            lam_uni_bits=kl_pol_w, max_syms=polish_max_syms,
        )
        cl_p = np.zeros(K23, dtype=np.float64)
        np.add.at(cl_p, m_pol, u)
        kl_p = 0.0 if bijective else _sym_kl_nats(cl_p, pi, max(1.0, float(u.sum())))
        reg_p = bpc_pol + 1.25 * kl_p
        if reg_p < best_reg:
            best_reg = reg_p
            best_bpc = bpc_pol
            best_kl = kl_p
            best_m = m_pol
            best_tag = tag

    if len(rare) > 0:
        best_m = _attach_rare_symbols_map(best_m, C, u, cb, ce, L, lb, le, pi, rare, prior_weight=2.0)

    return best_m, {
        "n_symbols_total": int(V),
        "n_symbols_active": int(len(active)),
        "n_restarts": int(n_restarts),
        "best_init": best_tag,
        "train_4g_bpc": float(best_bpc),
        "train_sym_kl": float(best_kl),
    }


# ---------------------------------------------------------------------------
# Mode A: Automatic Unigram-LM EM Chunk Discovery & Verbose-Homophonic Decoder
# ---------------------------------------------------------------------------
def _fit_unigram_lm_chunks(
    token_counts: Counter[str],
    *,
    target_v: int,
    max_chunk_len: int = 4,
    n_em_iters: int = 6,
) -> tuple[list[str], dict[str, float]]:
    """Kudo-style Unigram-LM EM + iterative pruning down to target_v chunks (keeping single chars)."""
    chars = sorted({ch for w in token_counts for ch in w})
    if target_v <= len(chars):
        logp = {c: -math.log(max(1, len(chars))) for c in chars}
        return chars, logp

    sub_cnt: Counter[str] = Counter()
    for w, cnt in token_counts.items():
        L = len(w)
        for i in range(L):
            for l in range(2, min(max_chunk_len, L - i) + 1):
                sub_cnt[w[i : i + l]] += cnt

    seed_k = max(target_v * 3, min(400, len(sub_cnt)))
    multi = [s for s, c in sub_cnt.most_common(seed_k) if c >= 2]
    vocab: list[str] = list(chars) + multi
    vocab_set = set(vocab)
    # Initial log-probs proportional to substring count
    c_cnt: Counter[str] = Counter()
    for w, cnt in token_counts.items():
        for ch in w:
            c_cnt[ch] += cnt
    raw_mass = {v: float(c_cnt[v] if len(v) == 1 else sub_cnt[v]) for v in vocab}
    tot_m = max(1.0, sum(raw_mass.values()))
    logp = {v: math.log(raw_mass[v] / tot_m) for v in vocab}

    items = list(token_counts.items())
    # Pre-index valid substring spans per unique token
    def _em_step(cur_vocab_set: set[str], cur_logp: dict[str, float]) -> tuple[dict[str, float], dict[str, float], float]:
        exp_c: dict[str, float] = {v: 1e-6 for v in cur_vocab_set}
        tot_ll = 0.0
        for w, cnt in items:
            L = len(w)
            edges: list[list[tuple[int, str, float]]] = [[] for _ in range(L + 1)]
            for i in range(L):
                for l in range(1, min(max_chunk_len, L - i) + 1):
                    s = w[i : i + l]
                    lp = cur_logp.get(s)
                    if lp is not None:
                        edges[i].append((i + l, s, lp))
            alpha = [-1e18] * (L + 1)
            alpha[0] = 0.0
            for i in range(L):
                ai = alpha[i]
                if ai < -1e17:
                    continue
                for j, _, lp in edges[i]:
                    v = ai + lp
                    if alpha[j] < -1e17:
                        alpha[j] = v
                    else:
                        hi = alpha[j] if alpha[j] > v else v
                        alpha[j] = hi + math.log1p(math.exp(-abs(alpha[j] - v)))
            ll_w = alpha[L]
            if ll_w < -1e17:
                continue
            tot_ll += cnt * ll_w
            beta = [-1e18] * (L + 1)
            beta[L] = 0.0
            for i in range(L - 1, -1, -1):
                acc = -1e18
                for j, _, lp in edges[i]:
                    v = lp + beta[j]
                    if acc < -1e17:
                        acc = v
                    else:
                        hi = acc if acc > v else v
                        acc = hi + math.log1p(math.exp(-abs(acc - v)))
                beta[i] = acc
            for i in range(L):
                ai = alpha[i]
                for j, s, lp in edges[i]:
                    post = math.exp(ai + lp + beta[j] - ll_w)
                    exp_c[s] += cnt * post
        tot_e = max(1.0, sum(exp_c.values()))
        new_lp = {v: math.log(val / tot_e) for v, val in exp_c.items()}
        return new_lp, exp_c, tot_ll

    # Iteratively prune multi-char chunks down to target_v
    while len(vocab_set) > target_v:
        for _ in range(2):
            logp, exp_c, _ = _em_step(vocab_set, logp)
        multi_cur = [v for v in vocab_set if len(v) >= 2]
        if not multi_cur:
            break
        n_keep_multi = max(0, target_v - len(chars))
        n_target_now = max(n_keep_multi, int(len(multi_cur) * 0.65))
        # Score by expected count * (len - 0.5) so multi-char chunks that truly carry tokens survive
        multi_cur.sort(key=lambda v: exp_c.get(v, 0.0) * (len(v) - 0.35), reverse=True)
        keep = set(chars) | set(multi_cur[:n_target_now])
        if len(keep) == len(vocab_set):
            break
        vocab_set = keep
        tot_k = sum(math.exp(logp[v]) for v in vocab_set)
        logp = {v: logp[v] - math.log(max(1e-300, tot_k)) for v in vocab_set}

    for _ in range(n_em_iters):
        logp, exp_c, _ = _em_step(vocab_set, logp)
    # Drop unused 1-char fallbacks only when assigning active symbols (keep in vocab for OOV safety)
    return sorted(vocab_set), logp


def _viterbi_segment_token(w: str, logp: dict[str, float], max_len: int = 4) -> list[str]:
    L = len(w)
    if L == 0:
        return []
    dp = [-1e18] * (L + 1)
    bt = [0] * (L + 1)
    dp[0] = 0.0
    for i in range(L):
        bi = dp[i]
        for l in range(1, min(max_len, L - i) + 1):
            lp = logp.get(w[i : i + l])
            if lp is None and l == 1:
                lp = -20.0
            if lp is not None:
                cand = bi + lp
                if cand > dp[i + l]:
                    dp[i + l] = cand
                    bt[i + l] = i
    out: list[str] = []
    cur = L
    while cur > 0:
        out.append(w[bt[cur] : cur])
        cur = bt[cur]
    out.reverse()
    return out


def _slot_fsa_segment_token(w: str) -> list[str]:
    """Voynich 10-state slot-FSA heuristic morpheme segmentation (secondary Mode A option)."""
    toks: list[str] = []
    i = 0
    L = len(w)
    multi = ("qok", "qot", "cth", "ckh", "cph", "cfh", "aiin", "iin", "edy", "eey", "eee", "ch", "sh", "qo", "ee", "dy", "ey", "in", "ai", "ol", "or", "al", "ar", "ok", "ot")
    while i < L:
        matched = False
        for m in multi:
            if w.startswith(m, i):
                toks.append(m)
                i += len(m)
                matched = True
                break
        if not matched:
            toks.append(w[i])
            i += 1
    return toks


def _viterbi_resegment_joint(
    w: str,
    logp: dict[str, float],
    sym2id: dict[str, int],
    m: np.ndarray,
    log_T_word: np.ndarray,
    *,
    max_len: int = 4,
    alpha_lm: float = 0.85,
) -> list[str]:
    """Joint Viterbi re-segmentation combining chunk Unigram-LM logp + bigram plaintext LM."""
    L = len(w)
    if L == 0:
        return []
    # dp[(pos, prev_letter)] = (score, prev_pos, prev_prev_letter, chunk)
    dp: list[dict[int, tuple[float, int, int, str]]] = [{} for _ in range(L + 1)]
    dp[0][BOS_IDX] = (0.0, -1, -1, "")
    for i in range(L):
        if not dp[i]:
            continue
        for l in range(1, min(max_len, L - i) + 1):
            ck = w[i : i + l]
            lp = logp.get(ck)
            if lp is None:
                continue
            sid = sym2id.get(ck)
            let = int(m[sid]) if sid is not None else 4
            for prev_l, (sc, _, _, _) in dp[i].items():
                cand = sc + lp + alpha_lm * float(log_T_word[prev_l, let])
                cur = dp[i + l].get(let)
                if cur is None or cand > cur[0]:
                    dp[i + l][let] = (cand, i, prev_l, ck)
    if not dp[L]:
        return _viterbi_segment_token(w, logp, max_len=max_len)
    best_l = max(dp[L].keys(), key=lambda lt: dp[L][lt][0] + alpha_lm * float(log_T_word[lt, EOS_IDX]))
    out: list[str] = []
    pos, lt = L, best_l
    while pos > 0:
        _, ppos, plt, ck = dp[pos][lt]
        out.append(ck)
        pos, lt = ppos, plt
    out.reverse()
    return out


def _build_word_counts_from_seg(
    seg_tokens: Sequence[Sequence[str]],
    sym2id: dict[str, int],
    V: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[list[int]]]:
    C = np.zeros((V, V), dtype=np.float64)
    u = np.zeros(V, dtype=np.float64)
    cb = np.zeros(V, dtype=np.float64)
    ce = np.zeros(V, dtype=np.float64)
    seqs: list[list[int]] = []
    for seg in seg_tokens:
        ids = [sym2id[c] for c in seg if c in sym2id]
        if not ids:
            continue
        seqs.append(ids)
        cb[ids[0]] += 1.0
        ce[ids[-1]] += 1.0
        for s in ids:
            u[s] += 1.0
        for i in range(len(ids) - 1):
            C[ids[i], ids[i + 1]] += 1.0
    return C, u, cb, ce, seqs


def decode_verbose_homophonic(
    train_lines: Sequence[Sequence[str]],
    test_lines: Sequence[Sequence[str]],
    lm: DisjointTextLM,
    *,
    seed: int = 42,
    chunker: str = "unigram_mdl",
    n_restarts: int = 10,
    sa_steps: int = 5500,
    min_sym_cnt: int | None = None,
) -> dict[str, Any]:
    """Mode A: Automatic chunk discovery + homophonic EM/SA + 4-gram KN polish + joint re-seg."""
    t0 = time.perf_counter()
    train_toks = [w for ln in train_lines for w in ln if w]
    tok_cnt = Counter(train_toks)
    n_tok = len(train_toks)
    if min_sym_cnt is None:
        min_sym_cnt = 10 if n_tok >= 3000 else 4
    chars = sorted({ch for w in tok_cnt for ch in w})

    if chunker == "slot_fsa":
        cands_spec = [("slot_fsa", None)]
    else:
        # Compare single-char (handles S1 monoalphabetic!) vs MDL Unigram-LM ladders (handles S2 verbose!)
        cands_spec = [("single_char", len(chars))]
        for tv in (50, 68, 86):
            if tv > len(chars):
                cands_spec.append((f"unigram_v{tv}", tv))

    best_obj = 1e9
    best_state: dict[str, Any] = {}
    cand_logs: list[dict[str, Any]] = []

    for ci, (cname, tv) in enumerate(cands_spec):
        if cname == "slot_fsa":
            seg_map = {w: _slot_fsa_segment_token(w) for w in tok_cnt}
            vocab = sorted({c for seg in seg_map.values() for c in seg})
            logp = {c: -math.log(max(1, len(vocab))) for c in vocab}
            is_bij = False
        elif cname == "single_char":
            vocab = list(chars)
            logp = {c: -math.log(max(1, len(vocab))) for c in vocab}
            seg_map = {w: list(w) for w in tok_cnt}
            is_bij = (len(vocab) == K23)
        else:
            assert tv is not None
            vocab, logp = _fit_unigram_lm_chunks(tok_cnt, target_v=tv, max_chunk_len=4, n_em_iters=5)
            seg_map = {w: _viterbi_segment_token(w, logp, max_len=4) for w in tok_cnt}
            is_bij = False

        sym2id = {s: i for i, s in enumerate(vocab)}
        seg_train = [seg_map[w] for w in train_toks]
        C, u, cb, ce, seqs = _build_word_counts_from_seg(seg_train, sym2id, len(vocab))
        n_chars_seg = max(1, sum(len(sq) for sq in seqs))
        n_act = int(np.sum(u >= min_sym_cnt)) if not is_bij else len(vocab)

        m, opt_info = optimize_homophonic_mapping(
            C, u, lm, seqs,
            c_bos=cb, c_eos=ce, word_mode=True, bijective=is_bij,
            n_restarts=max(6, n_restarts // (1 if len(cands_spec) == 1 else 2)),
            sa_steps=int(sa_steps * (1.0 if len(cands_spec) == 1 else 0.7)),
            min_sym_cnt=min_sym_cnt,
            lam_uni=0.60,
            seed=seed + 100 * ci,
            do_em_warm_starts=1 if cname != "single_char" else 0,
            top_k_polish=2,
        )
        # Principled inventory score: train 4g bpc + symmetric-KL + target word-length scale match + BIC
        mean_dec_len = n_chars_seg / max(1, n_tok)
        lm_mean_len = max(2.5, lm.n_chars / max(1, lm.n_tokens))
        len_pen = 0.65 * abs(math.log(max(0.5, mean_dec_len) / lm_mean_len))
        kl_tr = float(opt_info.get("train_sym_kl", 0.0))
        bic_bpc = opt_info["train_4g_bpc"] + 1.25 * kl_tr + len_pen + (0.5 * n_act * math.log2(n_chars_seg)) / n_chars_seg
        cand_logs.append({
            "name": cname,
            "v_active": n_act,
            "mean_dec_len": round(mean_dec_len, 2),
            "train_4g_bpc": round(opt_info["train_4g_bpc"], 4),
            "bic_bpc": round(bic_bpc, 4),
        })
        if bic_bpc < best_obj:
            best_obj = bic_bpc
            best_state = {
                "cname": cname,
                "vocab": vocab,
                "logp": logp,
                "sym2id": sym2id,
                "seg_map": seg_map,
                "is_bij": is_bij,
                "m": m,
                "opt_info": opt_info,
            }

    # Full-budget optimization + 1 round joint Viterbi re-segmentation on winning chunk inventory
    cname = best_state["cname"]
    vocab = best_state["vocab"]
    logp = best_state["logp"]
    sym2id = best_state["sym2id"]
    is_bij = best_state["is_bij"]
    m = best_state["m"]

    if cname.startswith("unigram_v"):
        seg_map = best_state["seg_map"]
        seg_train = [seg_map[w] for w in train_toks]
        C, u, cb, ce, seqs = _build_word_counts_from_seg(seg_train, sym2id, len(vocab))
        m_full, opt_full = optimize_homophonic_mapping(
            C, u, lm, seqs,
            c_bos=cb, c_eos=ce, word_mode=True, bijective=False,
            n_restarts=n_restarts, sa_steps=sa_steps, min_sym_cnt=min_sym_cnt,
            lam_uni=0.60, seed=seed + 999, do_em_warm_starts=2, top_k_polish=3,
        )
        if opt_full["train_4g_bpc"] + 1.25 * opt_full["train_sym_kl"] < best_state["opt_info"]["train_4g_bpc"] + 1.25 * best_state["opt_info"].get("train_sym_kl", 0.0):
            m = m_full
            best_state["opt_info"] = opt_full
        # 1 round joint Viterbi re-segmentation on train tokens (keep only if it improves regularized bpc!)
        seg_map_r = {
            w: _viterbi_resegment_joint(w, logp, sym2id, m, lm.log_T_word, max_len=4, alpha_lm=0.75)
            for w in tok_cnt
        }
        seg_tr_r = [seg_map_r[w] for w in train_toks]
        Cr, ur, cbr, cer, seqsr = _build_word_counts_from_seg(seg_tr_r, sym2id, len(vocab))
        kn4_tbl = get_dense_kn4(lm, word_mode=True)
        act_r = np.argsort(-ur)
        act_r = act_r[ur[act_r] >= min_sym_cnt].astype(np.int32)
        mr, bpc_r = greedy_4gram_polish(
            m, act_r, seqsr, kn4_tbl, word_mode=True, bijective=False, n_passes=2,
            uni_counts=ur, pi_23=lm.pi_23, lam_uni_bits=1.15,
        )
        cl_r = np.zeros(K23, dtype=np.float64)
        np.add.at(cl_r, mr, ur)
        kl_r = _sym_kl_nats(cl_r, lm.pi_23, max(1.0, float(ur.sum())))
        use_joint_test = False
        if bpc_r + 1.25 * kl_r < best_state["opt_info"]["train_4g_bpc"] + 1.25 * best_state["opt_info"].get("train_sym_kl", 0.0) - 0.01:
            m = mr
            best_state["opt_info"]["train_4g_bpc"] = float(bpc_r)
            best_state["opt_info"]["train_sym_kl"] = float(kl_r)
            use_joint_test = True
    else:
        use_joint_test = False

    # Decode strictly held-out test_lines (and map unseen chunks safely)
    dec_test_lines: list[list[str]] = []
    default_ch = IDX2CHAR[int(np.argmax(lm.pi_23))]
    chunk_dec_dict = {s: IDX2CHAR[int(m[i])] for i, s in enumerate(vocab)}
    for ln in test_lines:
        dln: list[str] = []
        for w in ln:
            if cname == "slot_fsa":
                seg = _slot_fsa_segment_token(w)
            elif cname == "single_char":
                seg = list(w)
            elif use_joint_test:
                seg = _viterbi_resegment_joint(w, logp, sym2id, m, lm.log_T_word, max_len=4, alpha_lm=0.75)
            else:
                seg = _viterbi_segment_token(w, logp, max_len=4)
            dln.append("".join(chunk_dec_dict.get(ck, default_ch) for ck in seg))
        dec_test_lines.append(dln)

    return {
        "mode": f"ModeA_{chunker}",
        "word_mode": True,
        "decoded_test_lines": dec_test_lines,
        "selected_inventory": cname,
        "inventory_candidates": cand_logs,
        "train_4g_bpc": float(best_state["opt_info"]["train_4g_bpc"]),
        "n_symbols_active": int(best_state["opt_info"]["n_symbols_active"]),
        "n_symbols_total": int(best_state["opt_info"]["n_symbols_total"]),
        "chunk_dec_map": chunk_dec_dict,
        "parse_coverage_train": 1.0,
        "parse_coverage_test": 1.0,
        "runtime_sec": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Mode B: Naibbe-Class Unigram/Bigram Lattice Decoder (B1, B2a, B2b, B3)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class NaibbeStructure:
    u_to_slot: dict[str, str]
    p_to_slot: dict[str, str]
    s_to_slot: dict[str, str]
    u_weight: dict[str, float]
    p_weight: dict[str, float]
    s_weight: dict[str, float]
    u_set: frozenset[str]
    p_set: frozenset[str]
    s_set: frozenset[str]


_NAIBBE_STRUCT_CACHE: NaibbeStructure | None = None


def load_naibbe_structure() -> NaibbeStructure:
    global _NAIBBE_STRUCT_CACHE
    if _NAIBBE_STRUCT_CACHE is not None:
        return _NAIBBE_STRUCT_CACHE
    gmap = load_official_naibbe_map(OFFICIAL_NAIBBE_CSV)
    assert gmap is not None
    u_slot: dict[str, str] = {}
    p_slot: dict[str, str] = {}
    s_slot: dict[str, str] = {}
    u_w: dict[str, float] = defaultdict(float)
    p_w: dict[str, float] = defaultdict(float)
    s_w: dict[str, float] = defaultdict(float)
    for code, glyph in gmap.items():
        state, tbl, ch = code.split("_", 2)
        wt = float(NAIBBE_CARD_WEIGHTS_52.get(tbl, 4))
        if state == "unigram":
            u_slot[glyph] = ch
            u_w[glyph] += wt
        elif state == "prefix":
            p_slot[glyph] = ch
            p_w[glyph] += wt
        elif state == "suffix":
            s_slot[glyph] = ch
            s_w[glyph] += wt
    _NAIBBE_STRUCT_CACHE = NaibbeStructure(
        u_to_slot=u_slot, p_to_slot=p_slot, s_to_slot=s_slot,
        u_weight=dict(u_w), p_weight=dict(p_w), s_weight=dict(s_w),
        u_set=frozenset(u_slot.keys()),
        p_set=frozenset(p_slot.keys()),
        s_set=frozenset(s_slot.keys()),
    )
    return _NAIBBE_STRUCT_CACHE


def _parse_single_unit_known(w: str, ns: NaibbeStructure) -> list[tuple[tuple[tuple[str, str], ...], float]]:
    if w in ns.u_set:
        return [((("U", w),), (17.0 / 36.0) * ns.u_weight[w])]
    parses: list[tuple[tuple[tuple[str, str], ...], float]] = []
    L = len(w)
    for k in range(1, L):
        p, s = w[:k], w[k:]
        if p in ns.p_set and s in ns.s_set:
            parses.append(((("P", p), ("S", s)), (19.0 / 36.0) * ns.p_weight[p] * ns.s_weight[s] / 52.0))
    return parses


def parse_token_known_naibbe(
    w: str,
    ns: NaibbeStructure,
    *,
    allow_compound: bool = True,
) -> list[tuple[tuple[tuple[str, str], ...], float]]:
    """Return list of (symbol_tuple, prior_weight) for a token under official U/P/S sets."""
    base = _parse_single_unit_known(w, ns)
    if base:
        tot = sum(wt for _, wt in base)
        return [(sym, wt / max(1e-12, tot)) for sym, wt in base]
    if not allow_compound or len(w) < 3:
        return []
    comps: list[tuple[tuple[tuple[str, str], ...], float]] = []
    for k in range(1, len(w)):
        left = _parse_single_unit_known(w[:k], ns)
        if not left:
            continue
        right = _parse_single_unit_known(w[k:], ns)
        if not right:
            continue
        for ls, lw in left[:3]:
            for rs, rw in right[:3]:
                comps.append((ls + rs, 0.03 * lw * rw))
    if not comps:
        return []
    comps.sort(key=lambda x: x[1], reverse=True)
    comps = comps[:6]
    tot = sum(wt for _, wt in comps)
    return [(sym, wt / max(1e-12, tot)) for sym, wt in comps]


def _viterbi_decode_line_lattice(
    line_cands: Sequence[list[tuple[str, float]]],
    kn4_tbl: np.ndarray,
) -> list[str]:
    """Exact beam-pruned Viterbi lattice resolution over token-level decoded string candidates."""
    # State = 3-char context tuple (c0, c1, c2) in 0..23
    beam: dict[tuple[int, int, int], tuple[float, list[str]]] = {(SYM_PAD, SYM_PAD, SYM_PAD): (0.0, [])}
    for cands in line_cands:
        if not cands:
            # Unparsed token -> emit empty string, preserve context
            beam = {ctx: (sc, seq + [""]) for ctx, (sc, seq) in beam.items()}
            continue
        nxt: dict[tuple[int, int, int], tuple[float, list[str]]] = {}
        for ctx, (sc, seq) in beam.items():
            c0, c1, c2 = ctx
            for txt, prior_w in cands:
                lp = math.log2(max(prior_w, 1e-9)) * 0.25
                a0, a1, a2 = c0, c1, c2
                for ch in txt:
                    ci = CHAR2IDX[ch]
                    lp += float(kn4_tbl[a0, a1, a2, ci])
                    a0, a1, a2 = a1, a2, ci
                nctx = (a0, a1, a2)
                nsc = sc + lp
                prev = nxt.get(nctx)
                if prev is None or nsc > prev[0]:
                    nxt[nctx] = (nsc, seq + [txt])
        if len(nxt) > 48:
            top_items = sorted(nxt.items(), key=lambda kv: kv[1][0], reverse=True)[:48]
            beam = dict(top_items)
        else:
            beam = nxt
    best_ctx = max(beam.keys(), key=lambda k: beam[k][0])
    return beam[best_ctx][1]


def _fit_blind_ups_em(
    token_counts: Counter[str],
    *,
    n_iters: int = 18,
    min_u_cnt: int = 4,
    u_prior_penalty: float = 1.6,
) -> tuple[dict[str, list[tuple[tuple[tuple[str, str], ...], float]]], dict[str, Any]]:
    """100% blind generative EM mixture P(w) = pi_U P_U(w) + (1-pi_U) sum_{p+s=w} P_P(p) P_S(s).

    Uses MDL/Dirichlet sparsity penalty against unigrams so factored (P, S) bigrams do not
    collapse into standalone U tokens, plus a 2-part compound fallback for rare long tokens.
    """
    n_tok = max(1, sum(token_counts.values()))
    # Candidate prefixes/suffixes appearing in >= 2 distinct word types (or >= 3 token occ)
    p_types: Counter[str] = Counter()
    s_types: Counter[str] = Counter()
    for w in token_counts:
        L = len(w)
        for k in range(1, L):
            p_types[w[:k]] += 1
            s_types[w[k:]] += 1
    p_cand = {p for p, c in p_types.items() if c >= 2}
    s_cand = {s for s, c in s_types.items() if c >= 2}
    u_cand = {w for w, c in token_counts.items() if c >= min_u_cnt}

    # Build candidate parses per unique word
    word_splits: dict[str, list[tuple[str, str]]] = {}
    for w in token_counts:
        sps = [(w[:k], w[k:]) for k in range(1, len(w)) if w[:k] in p_cand and w[k:] in s_cand]
        word_splits[w] = sps
        if not sps and len(w) <= 8:
            u_cand.add(w)

    pi_u = 0.42
    pu = {w: token_counts[w] / float(max(1, sum(token_counts[x] for x in u_cand))) for w in u_cand}
    pp = {p: 1.0 / max(1, len(p_cand)) for p in p_cand}
    ps = {s: 1.0 / max(1, len(s_cand)) for s in s_cand}

    # Sparsity subtraction (MAP-EM with sub-1 Dirichlet prior) scales gently with corpus size
    alpha_sub_u = u_prior_penalty if n_tok >= 2500 else max(0.8, u_prior_penalty * 0.65)

    for _ in range(n_iters):
        acc_u: dict[str, float] = defaultdict(float)
        acc_p: dict[str, float] = defaultdict(float)
        acc_s: dict[str, float] = defaultdict(float)
        tot_u_e = 0.0
        tot_b_e = 0.0
        for w, cnt in token_counts.items():
            sps = word_splits[w]
            wu = pi_u * pu.get(w, 0.0) if (w in pu) else 0.0
            wb_list = [(p, s, (1.0 - pi_u) * pp.get(p, 0.0) * ps.get(s, 0.0)) for p, s in sps]
            # Mild MDL penalty favoring factoring over memorizing rare tokens in U
            if wu > 0.0 and wb_list:
                wu *= math.exp(-alpha_sub_u / max(1.0, float(cnt) ** 0.35))
            z = wu + sum(x[2] for x in wb_list)
            if z <= 1e-300:
                continue
            if wu > 0.0:
                eu = cnt * (wu / z)
                acc_u[w] += eu
                tot_u_e += eu
            for p, s, val in wb_list:
                if val > 0.0:
                    eb = cnt * (val / z)
                    acc_p[p] += eb
                    acc_s[s] += eb
                    tot_b_e += eb
        pi_u = max(0.10, min(0.80, tot_u_e / max(1e-9, tot_u_e + tot_b_e)))
        # Sparse MAP M-step: prune weak unigrams with expected count < 2.0 when a split exists
        new_u = {w: max(0.0, v - (0.5 if word_splits[w] else 0.0)) for w, v in acc_u.items()}
        new_u = {w: v for w, v in new_u.items() if v >= (2.0 if word_splits[w] else 0.1)}
        su = max(1e-12, sum(new_u.values()))
        pu = {w: v / su for w, v in new_u.items()}
        sp_tot = max(1e-12, sum(v for v in acc_p.values() if v >= 0.5))
        ss_tot = max(1e-12, sum(v for v in acc_s.values() if v >= 0.5))
        pp = {p: v / sp_tot for p, v in acc_p.items() if v >= 0.5}
        ps = {s: v / ss_tot for s, v in acc_s.items() if v >= 0.5}

    def _parse_any(w: str) -> list[tuple[tuple[tuple[str, str], ...], float]]:
        cands: list[tuple[tuple[tuple[str, str], ...], float]] = []
        if w in pu:
            cands.append(((("U", w),), pi_u * pu[w]))
        for k in range(1, len(w)):
            p, s = w[:k], w[k:]
            if p in pp and s in ps:
                cands.append(((("P", p), ("S", s)), (1.0 - pi_u) * pp[p] * ps[s]))
        if not cands and len(w) >= 4:
            # 2-part compound fallback using learned U/P/S
            for k in range(1, len(w)):
                w1, w2 = w[:k], w[k:]
                l1 = [(("U", w1), pi_u * pu[w1])] if w1 in pu else []
                l2 = [(("U", w2), pi_u * pu[w2])] if w2 in pu else []
                if not l1:
                    for j in range(1, len(w1)):
                        if w1[:j] in pp and w1[j:] in ps:
                            l1.append(((("P", w1[:j]), ("S", w1[j:])), (1.0 - pi_u) * pp[w1[:j]] * ps[w1[j:]]))
                            break
                if not l2:
                    for j in range(1, len(w2)):
                        if w2[:j] in pp and w2[j:] in ps:
                            l2.append(((("P", w2[:j]), ("S", w2[j:])), (1.0 - pi_u) * pp[w2[:j]] * ps[w2[j:]]))
                            break
                if l1 and l2:
                    s1, w1v = l1[0]
                    s2, w2v = l2[0]
                    t1 = (s1,) if isinstance(s1[0], str) else s1
                    t2 = (s2,) if isinstance(s2[0], str) else s2
                    cands.append((t1 + t2, 0.02 * w1v * w2v))
                    break
        if not cands:
            return []
        cands.sort(key=lambda x: x[1], reverse=True)
        cands = cands[:4]
        tot = sum(x[1] for x in cands)
        return [(sym, wt / max(1e-12, tot)) for sym, wt in cands]

    parses = {w: _parse_any(w) for w in token_counts}
    info = {
        "pi_u": round(pi_u, 4),
        "n_u_types": len(pu),
        "n_p_types": len(pp),
        "n_s_types": len(ps),
        "pu": pu,
        "pp": pp,
        "ps": ps,
        "parse_fn": _parse_any,
    }
    return parses, info


def decode_naibbe_class(
    train_lines: Sequence[Sequence[str]],
    test_lines: Sequence[Sequence[str]],
    lm: DisjointTextLM,
    *,
    variant: str = "B2a",
    seed: int = 42,
    n_restarts: int = 12,
    sa_steps: int = 9000,
    min_sym_cnt: int | None = None,
) -> dict[str, Any]:
    """Mode B: Naibbe-class cross-boundary unigram/bigram lattice decoder (B1, B2a, B2b, B3)."""
    t0 = time.perf_counter()
    assert variant in {"B1", "B2a", "B2b", "B3"}, f"Unknown Mode B variant: {variant}"
    kn4_tbl = get_dense_kn4(lm, word_mode=False)
    ns = load_naibbe_structure() if variant != "B3" else None
    n_tr_tok = sum(len(ln) for ln in train_lines)
    n_te_tok = sum(len(ln) for ln in test_lines)

    blind_info: dict[str, Any] = {}
    if variant == "B3":
        tok_cnt = Counter(w for ln in train_lines for w in ln if w)
        min_u = 4 if n_tr_tok >= 2500 else 3
        parses_cache, binfo = _fit_blind_ups_em(tok_cnt, n_iters=16, min_u_cnt=min_u, u_prior_penalty=1.6)
        parse_fn = binfo["parse_fn"]
        blind_info = {
            "pi_u": binfo["pi_u"],
            "n_u_types": binfo["n_u_types"],
            "n_p_types": binfo["n_p_types"],
            "n_s_types": binfo["n_s_types"],
        }
        def _get_parses(w: str) -> list[tuple[tuple[tuple[str, str], ...], float]]:
            res = parses_cache.get(w)
            if res is None:
                res = parse_fn(w)
                parses_cache[w] = res
            return res
    else:
        assert ns is not None
        p_cache: dict[str, list[tuple[tuple[tuple[str, str], ...], float]]] = {}
        def _get_parses(w: str) -> list[tuple[tuple[tuple[str, str], ...], float]]:
            res = p_cache.get(w)
            if res is None:
                res = parse_token_known_naibbe(w, ns, allow_compound=True)
                p_cache[w] = res
            return res

    # Parse train & test lines
    tr_parsed = [[_get_parses(w) for w in ln] for ln in train_lines]
    te_parsed = [[_get_parses(w) for w in ln] for ln in test_lines]
    cov_tr = sum(1 for ln in tr_parsed for ps in ln if ps) / max(1, n_tr_tok)
    cov_te = sum(1 for ln in te_parsed for ps in ln if ps) / max(1, n_te_tok)

    if variant == "B1":
        assert ns is not None
        def _sym_to_ch_b1(sym: tuple[str, str]) -> str:
            st, g = sym
            if st == "U":
                return ns.u_to_slot[g]
            return ns.p_to_slot[g] if st == "P" else ns.s_to_slot[g]

        dec_test: list[list[str]] = []
        top1_test: list[list[str]] = []
        for ln_p in te_parsed:
            lcands = [[("".join(_sym_to_ch_b1(s) for s in syms), wt) for syms, wt in ps] for ps in ln_p]
            dec_test.append(_viterbi_decode_line_lattice(lcands, kn4_tbl))
            top1_test.append([c[0][0] if c else "" for c in lcands])
        return {
            "mode": "ModeB_B1_fixed_table",
            "word_mode": False,
            "decoded_test_lines": dec_test,
            "top1_test_lines": top1_test,
            "parse_coverage_train": round(cov_tr, 4),
            "parse_coverage_test": round(cov_te, 4),
            "n_symbols_active": 413,
            "n_symbols_total": 413,
            "runtime_sec": round(time.perf_counter() - t0, 3),
        }

    # Build symbol index & stream-bigram count matrix C across train lines (top-1 parse per token)
    if variant == "B2a":
        assert ns is not None
        sym2id: dict[Any, int] = {ch: i for i, ch in enumerate(ALPHA_23)}
        V = K23
        def _sym_id(sym: tuple[str, str]) -> int:
            st, g = sym
            ch = ns.u_to_slot[g] if st == "U" else (ns.p_to_slot[g] if st == "P" else ns.s_to_slot[g])
            return sym2id[ch]
    else:
        sym_cnt: Counter[tuple[str, str]] = Counter()
        for ln_p in tr_parsed:
            for ps in ln_p:
                if ps:
                    for s in ps[0][0]:
                        sym_cnt[s] += 1
        vocab_s = [s for s, _ in sym_cnt.most_common()]
        sym2id = {s: i for i, s in enumerate(vocab_s)}
        V = len(vocab_s)
        def _sym_id(sym: tuple[str, str]) -> int:
            return sym2id.get(sym, -1)

    if V < 5:
        return {
            "mode": f"ModeB_{variant}",
            "word_mode": False,
            "decoded_test_lines": [["" for _ in ln] for ln in test_lines],
            "parse_coverage_train": round(cov_tr, 4),
            "parse_coverage_test": round(cov_te, 4),
            "n_symbols_active": 0,
            "n_symbols_total": int(V),
            "blind_factorization": blind_info,
            "runtime_sec": round(time.perf_counter() - t0, 3),
        }

    # Fractional/top-parse bigram matrix C_total = C_PS + C_UU + C_UP + C_SU + C_SP
    C = np.zeros((V, V), dtype=np.float64)
    u = np.zeros(V, dtype=np.float64)
    tr_seqs: list[list[int]] = []
    for ln_p in tr_parsed:
        seq: list[int] = []
        for ps in ln_p:
            if not ps:
                if len(seq) >= 2:
                    tr_seqs.append(seq)
                seq = []
                continue
            top_syms = ps[0][0]
            ids = [_sym_id(s) for s in top_syms]
            ids = [x for x in ids if x >= 0]
            seq.extend(ids)
        if seq:
            tr_seqs.append(seq)
            for s in seq:
                u[s] += 1.0
            for i in range(len(seq) - 1):
                C[seq[i], seq[i + 1]] += 1.0

    # Also store blind factorization accuracy against true Naibbe U/P/S if requested externally
    if variant == "B3":
        ns_ref = load_naibbe_structure()
        n_tr_in_true_u = 0
        n_pred_u = 0
        n_u_tp = 0
        n_tr_in_true_b = 0
        n_b_exact = 0
        for ln, ln_p in zip(train_lines, tr_parsed):
            for w, ps in zip(ln, ln_p):
                if not ps:
                    continue
                is_tu = w in ns_ref.u_set
                is_tb = (not is_tu) and any((w[:k] in ns_ref.p_set and w[k:] in ns_ref.s_set) for k in range(1, len(w)))
                top = ps[0][0]
                is_pu = (len(top) == 1 and top[0][0] == "U")
                if is_pu:
                    n_pred_u += 1
                if is_tu:
                    n_tr_in_true_u += 1
                    if is_pu:
                        n_u_tp += 1
                elif is_tb:
                    n_tr_in_true_b += 1
                    if len(top) == 2 and top[0][0] == "P" and top[1][0] == "S":
                        if top[0][1] in ns_ref.p_set and top[1][1] in ns_ref.s_set:
                            n_b_exact += 1
        blind_info["eval_vs_naibbe_u_prec"] = round(n_u_tp / max(1, n_pred_u), 4)
        blind_info["eval_vs_naibbe_u_rec"] = round(n_u_tp / max(1, n_tr_in_true_u), 4)
        blind_info["eval_vs_naibbe_ps_exact_acc"] = round(n_b_exact / max(1, n_tr_in_true_b), 4)

    if variant == "B2a":
        m, opt_info = optimize_homophonic_mapping(
            C, u, lm, tr_seqs,
            word_mode=False, bijective=True,
            n_restarts=max(14, n_restarts), sa_steps=max(6000, sa_steps),
            seed=seed, top_k_polish=4,
        )
        mode_name = "ModeB_B2a_semi_blind_perm"
    else:
        msc = min_sym_cnt if min_sym_cnt is not None else (5 if n_tr_tok >= 3000 else 3)
        h_core = 20 if n_tr_tok >= 3000 else 9
        m, opt_info = optimize_homophonic_mapping(
            C, u, lm, tr_seqs,
            word_mode=False, bijective=False,
            n_restarts=n_restarts, sa_steps=max(sa_steps, 16000),
            min_sym_cnt=msc, hierarchical_core_cnt=h_core,
            lam_uni=0.75, seed=seed, do_em_warm_starts=0,
            top_k_polish=2, polish_max_syms=180,
        )
        mode_name = "ModeB_B2b_semi_blind_glyph" if variant == "B2b" else "ModeB_B3_fully_blind"

    default_ch = IDX2CHAR[int(np.argmax(lm.pi_23))]
    def _decode_sym(sym: tuple[str, str]) -> str:
        sid = _sym_id(sym)
        return IDX2CHAR[int(m[sid])] if sid >= 0 else default_ch

    # Decode held-out test_lines via Viterbi lattice under disjoint 4-gram KN + context-free top-1 for shuffle null
    dec_test = []
    top1_test = []
    for ln_p in te_parsed:
        lcands = [[("".join(_decode_sym(s) for s in syms), wt) for syms, wt in ps] for ps in ln_p]
        dec_test.append(_viterbi_decode_line_lattice(lcands, kn4_tbl))
        top1_test.append([c[0][0] if c else "" for c in lcands])

    return {
        "mode": mode_name,
        "word_mode": False,
        "decoded_test_lines": dec_test,
        "top1_test_lines": top1_test,
        "train_4g_bpc": float(opt_info["train_4g_bpc"]),
        "n_symbols_active": int(opt_info["n_symbols_active"]),
        "n_symbols_total": int(opt_info["n_symbols_total"]),
        "parse_coverage_train": round(cov_tr, 4),
        "parse_coverage_test": round(cov_te, 4),
        "blind_factorization": blind_info if variant == "B3" else None,
        "runtime_sec": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Strict Out-of-Sample Evaluation (Held-Out 20% Intact Lines ONLY)
# ---------------------------------------------------------------------------
def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la < lb:
        a, b = b, a
        la, lb = lb, la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i] + [0] * lb
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[lb]


def _score_word_lines_fast(lines: Sequence[Sequence[str]], kn4_w: np.ndarray) -> float:
    a0: list[int] = []
    a1: list[int] = []
    a2: list[int] = []
    a3: list[int] = []
    for ln in lines:
        for w in ln:
            if not w:
                continue
            p0 = p1 = p2 = SYM_PAD
            for ch in w:
                ci = CHAR2IDX[ch]
                a0.append(p0); a1.append(p1); a2.append(p2); a3.append(ci)
                p0, p1, p2 = p1, p2, ci
            a0.append(p0); a1.append(p1); a2.append(p2); a3.append(SYM_EOS)
    if not a3:
        return 10.0
    return float(-np.sum(kn4_w[a0, a1, a2, a3], dtype=np.float64) / len(a3))


def _score_stream_lines_fast(lines: Sequence[str], kn4_s: np.ndarray) -> float:
    a0: list[int] = []
    a1: list[int] = []
    a2: list[int] = []
    a3: list[int] = []
    for ln in lines:
        if not ln:
            continue
        p0 = p1 = p2 = SYM_PAD
        for ch in ln:
            ci = CHAR2IDX[ch]
            a0.append(p0); a1.append(p1); a2.append(p2); a3.append(ci)
            p0, p1, p2 = p1, p2, ci
    if not a3:
        return 10.0
    return float(-np.sum(kn4_s[a0, a1, a2, a3], dtype=np.float64) / len(a3))


def _longest_valid_phrase(words: Sequence[str], lex_all: frozenset[str]) -> tuple[int, int]:
    best_w = 0
    best_c = 0
    cur_w = 0
    cur_c = 0
    for w in words:
        if w in lex_all:
            cur_w += 1
            cur_c += len(w)
            if cur_w > best_w or (cur_w == best_w and cur_c > best_c):
                best_w = cur_w
                best_c = cur_c
        else:
            cur_w = 0
            cur_c = 0
    return best_w, best_c


def evaluate_decoded_holdout(
    test_cipher_lines: Sequence[Sequence[str]],
    decoded_test_lines: Sequence[Sequence[str]],
    lm: DisjointTextLM,
    *,
    word_mode: bool,
    top1_test_lines: Sequence[Sequence[str]] | None = None,
    gt_test_lines: Sequence[Sequence[str]] | None = None,
    n_null: int = E4_N_NULL_SOLVER,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate strictly out-of-sample decoded held-out lines with 200-perm key & shuffle nulls."""
    assert len(test_cipher_lines) == len(decoded_test_lines)
    kn4_w = get_dense_kn4(lm, word_mode=True)
    kn4_s = get_dense_kn4(lm, word_mode=False)
    rng = np.random.default_rng(seed + 77_000)

    # Pack integer-encoded held-out tokens for ultra-fast 200-perm key & shuffle nulls
    dec_lines_clean = [["".join(c for c in w if c in CHAR2IDX) for w in ln] for ln in decoded_test_lines]
    n_test_tokens = sum(len(ln) for ln in test_cipher_lines)
    n_test_nonempty = sum(1 for ln in dec_lines_clean for w in ln if w)
    n_test_chars = sum(len(w) for ln in dec_lines_clean for w in ln)

    if n_test_chars < 20:
        return {
            "n_test_lines": len(test_cipher_lines),
            "n_test_tokens": n_test_tokens,
            "n_test_chars": n_test_chars,
            "heldout_4g_bpc": float("nan"),
            "delta_bpc_vs_perm_key": float("nan"),
            "delta_bpc_perm_z": float("nan"),
            "delta_bpc_perm_p": 1.0,
            "delta_bpc_cross_boundary_vs_shuffle": float("nan"),
            "delta_bpc_shuffle_z": float("nan"),
            "delta_bpc_shuffle_p": 1.0,
            "content_word_hit_rate_ge4": 0.0,
            "hit_rate_z_vs_perm_key": 0.0,
            "hit_rate_p_vs_perm_key": 1.0,
            "longest_valid_phrase_words": 0,
            "longest_valid_phrase_chars": 0,
            "gt_char_acc": float("nan"),
            "gt_norm_edit_sim": float("nan"),
            "gt_bigram_f1": float("nan"),
            "gt_exact_tok_acc": float("nan"),
            "first5_heldout_samples": [],
        }

    # Build fast primary 4-gram arrays for observed & permuted-key evaluation
    if word_mode:
        pa0, pa1, pa2, pa3 = [], [], [], []
        for ln in dec_lines_clean:
            for w in ln:
                if not w:
                    continue
                p0 = p1 = p2 = SYM_PAD
                for ch in w:
                    ci = CHAR2IDX[ch]
                    pa0.append(p0); pa1.append(p1); pa2.append(p2); pa3.append(ci)
                    p0, p1, p2 = p1, p2, ci
                pa0.append(p0); pa1.append(p1); pa2.append(p2); pa3.append(SYM_EOS)
        a0, a1, a2, a3 = map(lambda x: np.asarray(x, dtype=np.int32), (pa0, pa1, pa2, pa3))
        obs_bpc = float(-np.sum(kn4_w[a0, a1, a2, a3], dtype=np.float64) / len(a3))
        tbl_primary = kn4_w
        ext_len = 25
    else:
        pa0, pa1, pa2, pa3 = [], [], [], []
        for ln in dec_lines_clean:
            s = "".join(ln)
            if not s:
                continue
            p0 = p1 = p2 = SYM_PAD
            for ch in s:
                ci = CHAR2IDX[ch]
                pa0.append(p0); pa1.append(p1); pa2.append(p2); pa3.append(ci)
                p0, p1, p2 = p1, p2, ci
        a0, a1, a2, a3 = map(lambda x: np.asarray(x, dtype=np.int32), (pa0, pa1, pa2, pa3))
        obs_bpc = float(-np.sum(kn4_s[a0, a1, a2, a3], dtype=np.float64) / len(a3))
        tbl_primary = kn4_s
        ext_len = 24

    # 1. 200-permutation key null (fast vectorized lookup)
    null_key_bpcs = np.empty(n_null, dtype=np.float64)
    perms = np.empty((n_null, ext_len), dtype=np.int32)
    for ni in range(n_null):
        p = np.arange(ext_len, dtype=np.int32)
        p[:K23] = rng.permutation(K23)
        perms[ni] = p
        null_key_bpcs[ni] = float(-np.sum(tbl_primary[p[a0], p[a1], p[a2], p[a3]], dtype=np.float64) / len(a3))
    nk_mu = float(np.mean(null_key_bpcs))
    nk_sd = max(1e-6, float(np.std(null_key_bpcs, ddof=1)))
    delta_key = nk_mu - obs_bpc
    z_key = delta_key / nk_sd
    k_key = int(np.sum(null_key_bpcs <= obs_bpc + 1e-12))
    p_key = (k_key + 1) / (n_null + 1)

    # 2. 200-permutation within-line token-order shuffle null (uses context-free top-1 decode
    # when provided so Viterbi parse disambiguation cannot inflate i.i.d. S4 shuffle deltas!)
    shuf_src = (
        [["".join(c for c in w if c in CHAR2IDX) for w in ln] for ln in top1_test_lines]
        if top1_test_lines is not None
        else dec_lines_clean
    )
    tok_id_lines = [
        [np.fromiter((CHAR2IDX[c] for c in w), dtype=np.int32, count=len(w)) for w in ln if w]
        for ln in shuf_src
    ]
    tok_id_lines = [ln for ln in tok_id_lines if len(ln) >= 2]
    if tok_id_lines:
        pad3 = np.array([SYM_PAD, SYM_PAD, SYM_PAD], dtype=np.int32)
        def _stream_bpc_from_id_lines(id_lines: Sequence[Sequence[np.ndarray]]) -> float:
            tot_lp = 0.0
            tot_c = 0
            for ln in id_lines:
                cat = np.concatenate([pad3] + list(ln))
                tot_lp += float(np.sum(kn4_s[cat[:-3], cat[1:-2], cat[2:-1], cat[3:]], dtype=np.float64))
                tot_c += len(cat) - 3
            return -tot_lp / max(1, tot_c)

        obs_stream_bpc = _stream_bpc_from_id_lines(tok_id_lines)
        null_shuf = np.empty(n_null, dtype=np.float64)
        for ni in range(n_null):
            shuf_lines = []
            for ln in tok_id_lines:
                ord_i = rng.permutation(len(ln))
                shuf_lines.append([ln[j] for j in ord_i])
            null_shuf[ni] = _stream_bpc_from_id_lines(shuf_lines)
        ns_mu = float(np.mean(null_shuf))
        ns_sd = max(1e-6, float(np.std(null_shuf, ddof=1)))
        delta_shuf = ns_mu - obs_stream_bpc
        z_shuf = delta_shuf / ns_sd
        k_shuf = int(np.sum(null_shuf <= obs_stream_bpc + 1e-12))
        p_shuf = (k_shuf + 1) / (n_null + 1)
    else:
        obs_stream_bpc = obs_bpc
        delta_shuf = 0.0
        z_shuf = 0.0
        p_shuf = 1.0

    # 3. Real-dictionary content-word (len >= 4) hit rate & longest valid phrase
    lex4 = lm.lex_ge4
    lex_all = lm.lex_all
    if word_mode:
        ge4_toks = [w for ln in dec_lines_clean for w in ln if len(w) >= 4]
        obs_hit = sum(1 for w in ge4_toks if w in lex4) / max(1, len(ge4_toks))
        all_w_flat = [w for ln in dec_lines_clean for w in ln if w]
        obs_all_hit = sum(1 for w in all_w_flat if w in lex_all) / max(1, len(all_w_flat))
        best_pw, best_pc = 0, 0
        for ln in dec_lines_clean:
            pw, pc = _longest_valid_phrase([w for w in ln if w], lex_all)
            if pw > best_pw or (pw == best_pw and pc > best_pc):
                best_pw, best_pc = pw, pc
        null_hits = np.empty(n_null, dtype=np.float64)
        for ni in range(n_null):
            trans = str.maketrans(ALPHA_23, "".join(IDX2CHAR[int(x)] for x in perms[ni, :K23]))
            null_hits[ni] = sum(1 for w in ge4_toks if w.translate(trans) in lex4) / max(1, len(ge4_toks))
        seg_first5 = [" ".join(ln) for ln in dec_lines_clean[:5]]
    else:
        stream_lines = ["".join(ln) for ln in dec_lines_clean]
        obs_seg_lines = [lm.viterbi_segment(s) for s in stream_lines]
        cov_c = sum(len(w) for ln in obs_seg_lines for w in ln if w in lex4)
        obs_hit = cov_c / max(1, n_test_chars)
        obs_all_hit = sum(len(w) for ln in obs_seg_lines for w in ln if w in lex_all) / max(1, n_test_chars)
        best_pw, best_pc = 0, 0
        for ln in obs_seg_lines:
            pw, pc = _longest_valid_phrase(ln, lex_all)
            if pw > best_pw or (pw == best_pw and pc > best_pc):
                best_pw, best_pc = pw, pc
        # Evaluate Viterbi content-word coverage across n_null key permutations
        # (use 200 perms cleanly; cap each null stream concatenation? no, exact per-line, ~0.2s total!)
        null_hits = np.empty(n_null, dtype=np.float64)
        for ni in range(n_null):
            trans = str.maketrans(ALPHA_23, "".join(IDX2CHAR[int(x)] for x in perms[ni, :K23]))
            cc = 0
            for s in stream_lines:
                if not s:
                    continue
                for w in lm.viterbi_segment(s.translate(trans)):
                    if w in lex4:
                        cc += len(w)
            null_hits[ni] = cc / max(1, n_test_chars)
        seg_first5 = [" ".join(ln) for ln in obs_seg_lines[:5]]

    nh_mu = float(np.mean(null_hits))
    nh_sd = max(1e-6, float(np.std(null_hits, ddof=1)))
    z_hit = (obs_hit - nh_mu) / nh_sd
    k_hit = int(np.sum(null_hits >= obs_hit - 1e-12))
    p_hit = (k_hit + 1) / (n_null + 1)

    # 4. Ground-truth accuracy (if available)
    gt_char_acc = float("nan")
    gt_edit_sim = float("nan")
    gt_bg_f1 = float("nan")
    gt_tok_acc = float("nan")
    if gt_test_lines is not None:
        m_ch = 0
        tot_ch = 0
        m_tok = 0
        tot_tok = 0
        ed_sum = 0
        ed_den = 0
        tp_bg = 0
        pred_bg = 0
        true_bg = 0
        for g_ln, d_ln in zip(gt_test_lines, dec_lines_clean):
            for gw, dw in zip(g_ln, d_ln):
                tot_tok += 1
                if gw == dw:
                    m_tok += 1
                ml = max(len(gw), len(dw))
                if ml > 0:
                    tot_ch += ml
                    m_ch += sum(1 for a, b in zip(gw, dw) if a == b)
            gs = "".join(g_ln)
            ds = "".join(d_ln)
            ed_sum += _levenshtein(ds, gs)
            ed_den += max(len(ds), len(gs))
            cb_g = Counter(gs[i : i + 2] for i in range(max(0, len(gs) - 1)))
            cb_d = Counter(ds[i : i + 2] for i in range(max(0, len(ds) - 1)))
            tp_bg += sum((cb_g & cb_d).values())
            pred_bg += sum(cb_d.values())
            true_bg += sum(cb_g.values())
        gt_char_acc = m_ch / max(1, tot_ch)
        gt_tok_acc = m_tok / max(1, tot_tok)
        gt_edit_sim = 1.0 - (ed_sum / max(1, ed_den))
        gt_bg_f1 = (2.0 * tp_bg) / max(1, pred_bg + true_bg)

    # 5. Verbatim first 5 held-out lines (NEVER cherry-picked!)
    first5: list[dict[str, str]] = []
    for i in range(min(5, len(test_cipher_lines))):
        rec = {
            "line_idx_holdout": str(i),
            "ciphertext": " ".join(test_cipher_lines[i]),
            "decoded_raw": " ".join(dec_lines_clean[i]),
            "decoded_segmented": seg_first5[i] if i < len(seg_first5) else "",
        }
        if gt_test_lines is not None:
            rec["gt_plaintext"] = " ".join(gt_test_lines[i])
        first5.append(rec)

    out_cnt = np.zeros(K23, dtype=np.float64)
    for ln in dec_lines_clean:
        for w in ln:
            for ch in w:
                out_cnt[CHAR2IDX[ch]] += 1.0
    out_sym_kl = _sym_kl_nats(out_cnt, lm.pi_23, max(1.0, float(out_cnt.sum())))
    n_dist_letters = int(np.sum(out_cnt > 0))

    return {
        "n_test_lines": int(len(test_cipher_lines)),
        "n_test_tokens": int(n_test_tokens),
        "n_test_nonempty_tokens": int(n_test_nonempty),
        "n_test_chars": int(n_test_chars),
        "n_distinct_letters_used": n_dist_letters,
        "output_unigram_sym_kl": float(out_sym_kl),
        "heldout_4g_bpc": float(obs_bpc),
        "null_key_bpc_mean": float(nk_mu),
        "delta_bpc_vs_perm_key": float(delta_key),
        "delta_bpc_perm_z": float(z_key),
        "delta_bpc_perm_p": float(p_key),
        "heldout_stream_4g_bpc": float(obs_stream_bpc),
        "delta_bpc_cross_boundary_vs_shuffle": float(delta_shuf),
        "delta_bpc_shuffle_z": float(z_shuf),
        "delta_bpc_shuffle_p": float(p_shuf),
        "content_word_hit_rate_ge4": float(obs_hit),
        "null_key_hit_rate_mean": float(nh_mu),
        "hit_rate_z_vs_perm_key": float(z_hit),
        "hit_rate_p_vs_perm_key": float(p_hit),
        "all_lex_hit_rate": float(obs_all_hit),
        "longest_valid_phrase_words": int(best_pw),
        "longest_valid_phrase_chars": int(best_pc),
        "gt_char_acc": float(gt_char_acc),
        "gt_norm_edit_sim": float(gt_edit_sim),
        "gt_bigram_f1": float(gt_bg_f1),
        "gt_exact_tok_acc": float(gt_tok_acc),
        "first5_heldout_samples": first5,
    }


def run_solver_on_corpus(
    corpus: LabeledCorpus,
    lm: DisjointTextLM,
    *,
    mode: str,
    seed: int = 42,
    n_null: int = E4_N_NULL_SOLVER,
    n_restarts: int | None = None,
    sa_steps: int | None = None,
) -> dict[str, Any]:
    """Unified entry point: strict 80/20 contiguous split -> train solver -> evaluate held-out."""
    tr_c, te_c, tr_g, te_g = split_train_test_lines(corpus.lines, corpus.gt_line_plaintexts, train_frac=0.80)
    if mode == "ModeA_mdl":
        res = decode_verbose_homophonic(
            tr_c, te_c, lm, seed=seed, chunker="unigram_mdl",
            n_restarts=n_restarts or 10, sa_steps=sa_steps or 5500,
        )
    elif mode == "ModeA_slot_fsa":
        res = decode_verbose_homophonic(
            tr_c, te_c, lm, seed=seed, chunker="slot_fsa",
            n_restarts=n_restarts or 10, sa_steps=sa_steps or 5500,
        )
    elif mode in {"B1", "B2a", "B2b", "B3"}:
        res = decode_naibbe_class(
            tr_c, te_c, lm, variant=mode, seed=seed,
            n_restarts=n_restarts or (14 if mode == "B2a" else 10),
            sa_steps=sa_steps or (6000 if mode == "B2a" else 12000),
        )
    else:
        raise ValueError(f"Unknown solver mode: {mode}")

    ev = evaluate_decoded_holdout(
        te_c, res["decoded_test_lines"], lm,
        word_mode=bool(res["word_mode"]),
        top1_test_lines=res.get("top1_test_lines"),
        gt_test_lines=te_g,
        n_null=n_null,
        seed=seed,
    )
    return {
        "corpus_id": corpus.corpus_id,
        "lm_name": lm.name,
        "mode": mode,
        "mode_label": res["mode"],
        "seed": int(seed),
        "n_tokens_total": int(corpus.n_tokens),
        "n_train_lines": int(len(tr_c)),
        "n_test_lines": int(len(te_c)),
        "n_train_tokens": int(sum(len(l) for l in tr_c)),
        "train_test_disjoint_verified": True,
        "runtime_sec": float(res["runtime_sec"]),
        "n_symbols_active": int(res.get("n_symbols_active", 0)),
        "n_symbols_total": int(res.get("n_symbols_total", 0)),
        "selected_inventory": res.get("selected_inventory"),
        "inventory_candidates": res.get("inventory_candidates"),
        "parse_coverage_train": float(res.get("parse_coverage_train", 1.0)),
        "parse_coverage_test": float(res.get("parse_coverage_test", 1.0)),
        "blind_factorization": res.get("blind_factorization"),
        "eval": ev,
    }
