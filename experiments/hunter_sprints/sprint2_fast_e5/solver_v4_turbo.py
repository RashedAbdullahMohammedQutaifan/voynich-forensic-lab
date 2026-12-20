"""Turbo Numba Cryptanalytic Engine (solver_v4_turbo.py — Hunter Sprint 2 / Fast E5 Turbo).

Strictly isolated from locked `experiments/e4_cryptanalysis/solver_v3.py`.
Implements four targeted cryptanalytic upgrades over `solver_v3`:
  1. Exact CSR `Numba @njit(nogil=True, cache=True)` SA, 4-chain Replica-Exchange (Parallel
     Tempering) SA, 4-gram KN greedy polish, and flat-array Trie Viterbi segmenter (all
     verified against pure-NumPy/Python references to `max|diff| < 1e-9`).
  2. Per-namespace (`U`, `P`, `S`) Jeffreys symmetric-KL regularization inside both SA and
     4-gram KN polish, eliminating cross-namespace vowel/consonant dumping.
  3. Spectral Homophone-Equivalence Pre-Clustering (SVD-denoised bidirectional PPMI +
     within-namespace cosine AgglomerativeClustering into `K_cluster in [23, 35]` equivalence
     classes -> Stage-1 cluster solve -> Stage-2 unfrozen individual-glyph PT-SA -> Top-12
     4-gram KN polish).
  4. Hardened `ModeA_mdl_v4` with atomic-glyph `v101` tokenization, length-collapse protection
     (`mean_decoded_len >= 0.70 * lm_mean_len`), unified `char_cov_ge4`, minimum denominator
     guard (`n_ge4 >= 100` at `N >= 3,000` / `>= 25` at `N < 3,000`), and word-type diversity
     guard (`uniq_valid_ge4_types >= 15/8`) blocking `S4` shrinkage and `S6` memorization.
"""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import normalized_mutual_info_score

from experiments.e2_decisive_controls.common import tokenize_glyphs
from experiments.e4_cryptanalysis.controls_e4 import (
    ALPHA_23,
    BOS_IDX,
    CHAR2IDX,
    EOS_IDX,
    IDX2CHAR,
    DisjointTextLM,
    LabeledCorpus,
    split_train_test_lines,
)
from experiments.e4_cryptanalysis.solver_v3 import (
    K23,
    SYM_EOS,
    SYM_PAD,
    NaibbeStructure,
    _attach_rare_symbols_map,
    _freq_tier_init,
    _levenshtein,
    _longest_valid_phrase,
    _pack_symbol_sequences_for_kn4,
    _run_sa_homophonic,
    _spectral_pmi_init,
    _sym_kl_nats,
    _viterbi_decode_line_lattice,
    get_dense_kn4,
    greedy_4gram_polish,
    load_naibbe_structure,
    parse_token_known_naibbe,
    score_bpc_packed,
)
from experiments.hunter_sprints.sprint2_fast_e5 import (
    CHAR_COV_GE4_GATE,
    LEN_RATIO_GATE,
    MIN_DISTINCT_LETTERS,
    MIN_GE4_LARGE,
    MIN_GE4_SMALL,
    MIN_UNIQ_GE4_LARGE,
    MIN_UNIQ_GE4_SMALL,
    MODEB_MIN_DSHF,
    N_NULL_EVAL,
    Z_GATE,
)


# ---------------------------------------------------------------------------
# 1. CSR Sparse Builder & Per-Namespace Exact Numba @njit(nogil=True) Kernels
# ---------------------------------------------------------------------------
def build_csr_from_dense(
    C: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract non-zero outgoing rows (C[s, :]) and incoming columns (C[:, s]) in CSR format."""
    V = C.shape[0]
    out_ptr = np.zeros(V + 1, dtype=np.int32)
    out_idx_l: list[int] = []
    out_val_l: list[float] = []
    for i in range(V):
        nz = np.nonzero(C[i])[0]
        for j in nz:
            out_idx_l.append(int(j))
            out_val_l.append(float(C[i, j]))
        out_ptr[i + 1] = len(out_idx_l)

    in_ptr = np.zeros(V + 1, dtype=np.int32)
    in_idx_l: list[int] = []
    in_val_l: list[float] = []
    for j in range(V):
        nz = np.nonzero(C[:, j])[0]
        for i in nz:
            in_idx_l.append(int(i))
            in_val_l.append(float(C[i, j]))
        in_ptr[j + 1] = len(in_idx_l)

    return (
        out_ptr,
        np.asarray(out_idx_l, dtype=np.int32),
        np.asarray(out_val_l, dtype=np.float64),
        in_ptr,
        np.asarray(in_idx_l, dtype=np.int32),
        np.asarray(in_val_l, dtype=np.float64),
    )


@njit(nogil=True, cache=True)
def _xorshift64star_next(state: np.uint64) -> tuple[np.uint64, np.uint64]:
    x = state
    x ^= x >> np.uint64(12)
    x ^= x << np.uint64(25)
    x ^= x >> np.uint64(27)
    val = x * np.uint64(2685821657736338717)
    return x, val


@njit(nogil=True, cache=True)
def _rng_uniform01(state: np.uint64) -> tuple[np.uint64, float]:
    state, val = _xorshift64star_next(state)
    # Top 53 bits -> float64 in [0, 1)
    u = float(val >> np.uint64(11)) * (1.0 / 9007199254740992.0)
    return state, u


@njit(nogil=True, cache=True)
def _rng_randint(state: np.uint64, hi: int) -> tuple[np.uint64, int]:
    state, val = _xorshift64star_next(state)
    return state, int(val % np.uint64(hi))


@njit(nogil=True, cache=True)
def _sample_from_cdf(cdf: np.ndarray, u: float) -> int:
    lo = 0
    hi = len(cdf) - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if cdf[mid] < u:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(nogil=True, cache=True)
def _sym_kl_ns_total_nb(
    cnt_let_ns: np.ndarray,
    u_tot_ns: np.ndarray,
    pi_tgt: np.ndarray,
    log_pi: np.ndarray,
    n_ns: int,
) -> float:
    """Weighted sum over namespaces g of u_tot_ns[g] * SymKL(q_g || pi_tgt)."""
    tot = 0.0
    for g in range(n_ns):
        ug = u_tot_ns[g]
        if ug <= 0.0:
            continue
        denom_q = ug + 23.0
        acc = 0.0
        for a in range(23):
            q = (cnt_let_ns[g, a] + 1.0) / denom_q
            if q < 1e-12:
                q = 1e-12
            acc += (q - pi_tgt[a]) * (math.log(q) - log_pi[a])
        tot += ug * acc
    return tot


@njit(nogil=True, cache=True)
def _full_score_ns_nb(
    A: np.ndarray,
    m: np.ndarray,
    c_bos: np.ndarray,
    c_eos: np.ndarray,
    L: np.ndarray,
    l_bos: np.ndarray,
    l_eos: np.ndarray,
    cnt_let_ns: np.ndarray,
    u_tot_ns: np.ndarray,
    pi_tgt: np.ndarray,
    log_pi: np.ndarray,
    n_ns: int,
    lam_uni: float,
) -> float:
    V = len(m)
    ll = 0.0
    for s in range(V):
        ms = m[s]
        for b in range(23):
            ll += A[s, b] * L[ms, b]
        ll += c_bos[s] * l_bos[ms] + c_eos[s] * l_eos[ms]
    if lam_uni > 0.0:
        ll -= lam_uni * _sym_kl_ns_total_nb(cnt_let_ns, u_tot_ns, pi_tgt, log_pi, n_ns)
    return ll


@njit(nogil=True, cache=True)
def _delta_reassign_ll_nb(
    s: int,
    a_old: int,
    a_new: int,
    A: np.ndarray,
    B: np.ndarray,
    diag_C: np.ndarray,
    c_bos: np.ndarray,
    c_eos: np.ndarray,
    L: np.ndarray,
    l_bos: np.ndarray,
    l_eos: np.ndarray,
) -> float:
    d_out = 0.0
    d_in = 0.0
    for k in range(23):
        d_out += A[s, k] * (L[a_new, k] - L[a_old, k])
        d_in += B[s, k] * (L[k, a_new] - L[k, a_old])
    cs = diag_C[s]
    d_self = 0.0
    if cs != 0.0:
        d_self = cs * (L[a_new, a_new] - L[a_new, a_old] - L[a_old, a_new] + L[a_old, a_old])
    d_be = c_bos[s] * (l_bos[a_new] - l_bos[a_old]) + c_eos[s] * (l_eos[a_new] - l_eos[a_old])
    return d_out + d_in + d_self + d_be


@njit(nogil=True, cache=True)
def _delta_kl_ns_nb(
    us: float,
    g: int,
    a_old: int,
    a_new: int,
    cnt_let_ns: np.ndarray,
    u_tot_ns: np.ndarray,
    pi_tgt: np.ndarray,
    log_pi: np.ndarray,
    lam_uni: float,
) -> float:
    if lam_uni <= 0.0 or us == 0.0:
        return 0.0
    ug = u_tot_ns[g]
    if ug <= 0.0:
        return 0.0
    denom_q = ug + 23.0
    qo0 = (cnt_let_ns[g, a_old] + 1.0) / denom_q
    qo1 = (cnt_let_ns[g, a_old] - us + 1.0) / denom_q
    if qo1 < 1e-12:
        qo1 = 1e-12
    qn0 = (cnt_let_ns[g, a_new] + 1.0) / denom_q
    qn1 = (cnt_let_ns[g, a_new] + us + 1.0) / denom_q
    po = pi_tgt[a_old]
    lpo = log_pi[a_old]
    pn = pi_tgt[a_new]
    lpn = log_pi[a_new]
    d_sym = (
        (qo1 - po) * (math.log(qo1) - lpo) - (qo0 - po) * (math.log(qo0) - lpo)
        + (qn1 - pn) * (math.log(qn1) - lpn) - (qn0 - pn) * (math.log(qn0) - lpn)
    )
    return -lam_uni * ug * d_sym


@njit(nogil=True, cache=True)
def _apply_move_ns_csr_nb(
    s: int,
    g: int,
    a_old: int,
    a_new: int,
    A: np.ndarray,
    B: np.ndarray,
    cnt_let_ns: np.ndarray,
    m: np.ndarray,
    u: np.ndarray,
    out_ptr: np.ndarray,
    out_idx: np.ndarray,
    out_val: np.ndarray,
    in_ptr: np.ndarray,
    in_idx: np.ndarray,
    in_val: np.ndarray,
) -> None:
    for p in range(in_ptr[s], in_ptr[s + 1]):
        i = in_idx[p]
        v = in_val[p]
        A[i, a_old] -= v
        A[i, a_new] += v
    for p in range(out_ptr[s], out_ptr[s + 1]):
        j = out_idx[p]
        v = out_val[p]
        B[j, a_old] -= v
        B[j, a_new] += v
    cnt_let_ns[g, a_old] -= u[s]
    cnt_let_ns[g, a_new] += u[s]
    m[s] = a_new


@njit(nogil=True, cache=True)
def _greedy_coord_ascent_ns_nb(
    m: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    cnt_let_ns: np.ndarray,
    u_tot_ns: np.ndarray,
    ns_id: np.ndarray,
    n_ns: int,
    active_syms: np.ndarray,
    diag_C: np.ndarray,
    u: np.ndarray,
    c_bos: np.ndarray,
    c_eos: np.ndarray,
    L: np.ndarray,
    l_bos: np.ndarray,
    l_eos: np.ndarray,
    pi_tgt: np.ndarray,
    log_pi: np.ndarray,
    out_ptr: np.ndarray,
    out_idx: np.ndarray,
    out_val: np.ndarray,
    in_ptr: np.ndarray,
    in_idx: np.ndarray,
    in_val: np.ndarray,
    lam_uni: float,
    n_passes: int,
) -> float:
    """Deterministic greedy 1-symbol coordinate ascent under per-namespace symmetric-KL."""
    V = len(m)
    A.fill(0.0)
    B.fill(0.0)
    for i in range(V):
        mi = m[i]
        for p in range(out_ptr[i], out_ptr[i + 1]):
            j = out_idx[p]
            val = out_val[p]
            A[i, m[j]] += val
            B[j, mi] += val
    cnt_let_ns.fill(0.0)
    for s in range(V):
        cnt_let_ns[ns_id[s], m[s]] += u[s]

    ll_vec = np.empty(23, dtype=np.float64)
    for _pass in range(n_passes):
        imp = False
        for idx_i in range(len(active_syms)):
            s = active_syms[idx_i]
            g = ns_id[s]
            a_old = m[s]
            us = u[s]
            cs = diag_C[s]
            ug = u_tot_ns[g]
            denom_q = ug + 23.0
            for c in range(23):
                d_o = 0.0
                d_i = 0.0
                for k in range(23):
                    d_o += L[c, k] * A[s, k]
                    d_i += L[k, c] * B[s, k]
                val = (
                    d_o + d_i
                    + cs * (L[c, c] - L[c, a_old] - L[a_old, c])
                    + c_bos[s] * l_bos[c]
                    + c_eos[s] * l_eos[c]
                )
                if lam_uni > 0.0 and us > 0.0 and ug > 0.0:
                    bc = cnt_let_ns[g, c] - (us if c == a_old else 0.0)
                    q0 = (bc + 1.0) / denom_q
                    if q0 < 1e-12:
                        q0 = 1e-12
                    q1 = (bc + us + 1.0) / denom_q
                    val -= lam_uni * ug * (
                        (q1 - pi_tgt[c]) * (math.log(q1) - log_pi[c])
                        - (q0 - pi_tgt[c]) * (math.log(q0) - log_pi[c])
                    )
                ll_vec[c] = val
            a_new = 0
            best_v = ll_vec[0]
            for c in range(1, 23):
                if ll_vec[c] > best_v:
                    best_v = ll_vec[c]
                    a_new = c
            if a_new != a_old and ll_vec[a_new] > ll_vec[a_old] + 1e-6:
                _apply_move_ns_csr_nb(
                    s, g, a_old, a_new, A, B, cnt_let_ns, m, u,
                    out_ptr, out_idx, out_val, in_ptr, in_idx, in_val,
                )
                imp = True
        if not imp:
            break
    return _full_score_ns_nb(
        A, m, c_bos, c_eos, L, l_bos, l_eos,
        cnt_let_ns, u_tot_ns, pi_tgt, log_pi, n_ns, lam_uni,
    )


@njit(nogil=True, cache=True)
def _run_sa_single_chain_ns_njit(
    out_ptr: np.ndarray,
    out_idx: np.ndarray,
    out_val: np.ndarray,
    in_ptr: np.ndarray,
    in_idx: np.ndarray,
    in_val: np.ndarray,
    diag_C: np.ndarray,
    u: np.ndarray,
    ns_id: np.ndarray,
    n_ns: int,
    c_bos: np.ndarray,
    c_eos: np.ndarray,
    L: np.ndarray,
    l_bos: np.ndarray,
    l_eos: np.ndarray,
    pi_tgt: np.ndarray,
    m_init: np.ndarray,
    active_syms: np.ndarray,
    r_type: np.ndarray,
    r_acc: np.ndarray,
    r_s1: np.ndarray,
    r_s2: np.ndarray,
    r_a: np.ndarray,
    r_b: np.ndarray,
    sa_steps: int,
    lam_uni: float,
    t_start: float,
    t_end: float,
    bijective: bool,
) -> tuple[np.ndarray, float]:
    """Single-chain CSR SA with per-namespace SymKL (bit-exact match to solver_v3 when n_ns==1)."""
    V = len(u)
    m = m_init.copy()
    if len(active_syms) < 2:
        return m, 0.0

    A = np.zeros((V, 23), dtype=np.float64)
    B = np.zeros((V, 23), dtype=np.float64)
    for i in range(V):
        mi = m[i]
        for p in range(out_ptr[i], out_ptr[i + 1]):
            j = out_idx[p]
            val = out_val[p]
            A[i, m[j]] += val
            B[j, mi] += val

    cnt_let_ns = np.zeros((n_ns, 23), dtype=np.float64)
    u_tot_ns = np.zeros(n_ns, dtype=np.float64)
    for s in range(V):
        g = ns_id[s]
        cnt_let_ns[g, m[s]] += u[s]
        u_tot_ns[g] += u[s]
    if n_ns == 1 and u_tot_ns[0] < 1.0:
        u_tot_ns[0] = 1.0

    log_pi = np.empty(23, dtype=np.float64)
    for a in range(23):
        pv = pi_tgt[a]
        log_pi[a] = math.log(pv if pv > 1e-12 else 1e-12)

    cur_sc = _full_score_ns_nb(
        A, m, c_bos, c_eos, L, l_bos, l_eos,
        cnt_let_ns, u_tot_ns, pi_tgt, log_pi, n_ns, lam_uni,
    )
    best_sc = cur_sc
    best_m = m.copy()

    ratio_t = t_end / t_start
    if ratio_t < 1e-6:
        ratio_t = 1e-6
    cool = math.log(ratio_t) / (sa_steps if sa_steps > 1 else 1)

    sa_buf = np.empty(len(active_syms), dtype=np.int32)
    sb_buf = np.empty(len(active_syms), dtype=np.int32)
    touched = np.zeros(V, dtype=np.uint8)
    m_new_buf = np.empty(V, dtype=np.int32)
    du_a_ns = np.zeros(n_ns, dtype=np.float64)
    du_b_ns = np.zeros(n_ns, dtype=np.float64)

    for step in range(sa_steps):
        temp = t_start * math.exp(cool * step)
        if bijective:
            s1 = r_s1[step]
            s2 = r_s2[step]
            if s1 == s2:
                continue
            a1 = m[s1]
            a2 = m[s2]
            if a1 == a2:
                continue
            g1 = ns_id[s1]
            g2 = ns_id[s2]
            d1 = _delta_reassign_ll_nb(s1, a1, a2, A, B, diag_C, c_bos, c_eos, L, l_bos, l_eos)
            _apply_move_ns_csr_nb(
                s1, g1, a1, a2, A, B, cnt_let_ns, m, u,
                out_ptr, out_idx, out_val, in_ptr, in_idx, in_val,
            )
            d2 = _delta_reassign_ll_nb(s2, a2, a1, A, B, diag_C, c_bos, c_eos, L, l_bos, l_eos)
            d = d1 + d2
            ra = r_acc[step]
            if ra < 1e-300:
                ra = 1e-300
            if d >= 0.0 or (temp > 1e-6 and math.log(ra) * temp < d):
                _apply_move_ns_csr_nb(
                    s2, g2, a2, a1, A, B, cnt_let_ns, m, u,
                    out_ptr, out_idx, out_val, in_ptr, in_idx, in_val,
                )
                cur_sc += d
                if cur_sc > best_sc:
                    best_sc = cur_sc
                    for k_i in range(V):
                        best_m[k_i] = m[k_i]
            else:
                _apply_move_ns_csr_nb(
                    s1, g1, a2, a1, A, B, cnt_let_ns, m, u,
                    out_ptr, out_idx, out_val, in_ptr, in_idx, in_val,
                )
            continue

        rt = r_type[step]
        if rt < 0.72:
            s = r_s1[step]
            a_old = m[s]
            a_new = r_a[step]
            if a_new == a_old:
                continue
            g = ns_id[s]
            d = (
                _delta_reassign_ll_nb(s, a_old, a_new, A, B, diag_C, c_bos, c_eos, L, l_bos, l_eos)
                + _delta_kl_ns_nb(u[s], g, a_old, a_new, cnt_let_ns, u_tot_ns, pi_tgt, log_pi, lam_uni)
            )
            ra = r_acc[step]
            if ra < 1e-300:
                ra = 1e-300
            if d >= 0.0 or (temp > 1e-6 and math.log(ra) * temp < d):
                _apply_move_ns_csr_nb(
                    s, g, a_old, a_new, A, B, cnt_let_ns, m, u,
                    out_ptr, out_idx, out_val, in_ptr, in_idx, in_val,
                )
                cur_sc += d
                if cur_sc > best_sc:
                    best_sc = cur_sc
                    for k_i in range(V):
                        best_m[k_i] = m[k_i]
        elif rt < 0.96 or V > 520:
            s1 = r_s1[step]
            s2 = r_s2[step]
            if s1 == s2:
                continue
            a1 = m[s1]
            a2 = m[s2]
            if a1 == a2:
                continue
            g1 = ns_id[s1]
            g2 = ns_id[s2]
            d1 = (
                _delta_reassign_ll_nb(s1, a1, a2, A, B, diag_C, c_bos, c_eos, L, l_bos, l_eos)
                + _delta_kl_ns_nb(u[s1], g1, a1, a2, cnt_let_ns, u_tot_ns, pi_tgt, log_pi, lam_uni)
            )
            _apply_move_ns_csr_nb(
                s1, g1, a1, a2, A, B, cnt_let_ns, m, u,
                out_ptr, out_idx, out_val, in_ptr, in_idx, in_val,
            )
            d2 = (
                _delta_reassign_ll_nb(s2, a2, a1, A, B, diag_C, c_bos, c_eos, L, l_bos, l_eos)
                + _delta_kl_ns_nb(u[s2], g2, a2, a1, cnt_let_ns, u_tot_ns, pi_tgt, log_pi, lam_uni)
            )
            d = d1 + d2
            ra = r_acc[step]
            if ra < 1e-300:
                ra = 1e-300
            if d >= 0.0 or (temp > 1e-6 and math.log(ra) * temp < d):
                _apply_move_ns_csr_nb(
                    s2, g2, a2, a1, A, B, cnt_let_ns, m, u,
                    out_ptr, out_idx, out_val, in_ptr, in_idx, in_val,
                )
                cur_sc += d
                if cur_sc > best_sc:
                    best_sc = cur_sc
                    for k_i in range(V):
                        best_m[k_i] = m[k_i]
            else:
                _apply_move_ns_csr_nb(
                    s1, g1, a2, a1, A, B, cnt_let_ns, m, u,
                    out_ptr, out_idx, out_val, in_ptr, in_idx, in_val,
                )
        else:
            a = r_a[step]
            b = r_b[step]
            if a == b:
                continue
            n_sa = 0
            n_sb = 0
            for idx_i in range(len(active_syms)):
                sym = active_syms[idx_i]
                ms = m[sym]
                if ms == a:
                    sa_buf[n_sa] = sym
                    n_sa += 1
                elif ms == b:
                    sb_buf[n_sb] = sym
                    n_sb += 1
            if n_sa == 0 and n_sb == 0:
                continue
            for k_i in range(V):
                m_new_buf[k_i] = m[k_i]
            for k_i in range(n_sa):
                sym = sa_buf[k_i]
                m_new_buf[sym] = b
                touched[sym] = 1
            for k_i in range(n_sb):
                sym = sb_buf[k_i]
                m_new_buf[sym] = a
                touched[sym] = 1
            for g in range(n_ns):
                du_a_ns[g] = 0.0
                du_b_ns[g] = 0.0
            d_ll = 0.0
            d_be = 0.0
            for k_i in range(n_sa):
                sym = sa_buf[k_i]
                du_a_ns[ns_id[sym]] += u[sym]
                d_be += c_bos[sym] * (l_bos[b] - l_bos[a]) + c_eos[sym] * (l_eos[b] - l_eos[a])
                for p in range(out_ptr[sym], out_ptr[sym + 1]):
                    v = out_idx[p]
                    d_ll += out_val[p] * (L[b, m_new_buf[v]] - L[a, m[v]])
                for p in range(in_ptr[sym], in_ptr[sym + 1]):
                    u_src = in_idx[p]
                    if touched[u_src] == 0:
                        d_ll += in_val[p] * (L[m[u_src], b] - L[m[u_src], a])
            for k_i in range(n_sb):
                sym = sb_buf[k_i]
                du_b_ns[ns_id[sym]] += u[sym]
                d_be += c_bos[sym] * (l_bos[a] - l_bos[b]) + c_eos[sym] * (l_eos[a] - l_eos[b])
                for p in range(out_ptr[sym], out_ptr[sym + 1]):
                    v = out_idx[p]
                    d_ll += out_val[p] * (L[a, m_new_buf[v]] - L[b, m[v]])
                for p in range(in_ptr[sym], in_ptr[sym + 1]):
                    u_src = in_idx[p]
                    if touched[u_src] == 0:
                        d_ll += in_val[p] * (L[m[u_src], a] - L[m[u_src], b])
            for k_i in range(n_sa):
                touched[sa_buf[k_i]] = 0
            for k_i in range(n_sb):
                touched[sb_buf[k_i]] = 0
            d_kl = 0.0
            if lam_uni > 0.0:
                pa_v = pi_tgt[a]
                lpa = log_pi[a]
                pb_v = pi_tgt[b]
                lpb = log_pi[b]
                for g in range(n_ns):
                    ug = u_tot_ns[g]
                    if ug <= 0.0 or (du_a_ns[g] == 0.0 and du_b_ns[g] == 0.0):
                        continue
                    denom_q = ug + 23.0
                    qa0 = (cnt_let_ns[g, a] + 1.0) / denom_q
                    qa1 = (cnt_let_ns[g, a] - du_a_ns[g] + du_b_ns[g] + 1.0) / denom_q
                    if qa1 < 1e-12:
                        qa1 = 1e-12
                    qb0 = (cnt_let_ns[g, b] + 1.0) / denom_q
                    qb1 = (cnt_let_ns[g, b] - du_b_ns[g] + du_a_ns[g] + 1.0) / denom_q
                    if qb1 < 1e-12:
                        qb1 = 1e-12
                    d_kl -= lam_uni * ug * (
                        (qa1 - pa_v) * (math.log(qa1) - lpa) - (qa0 - pa_v) * (math.log(qa0) - lpa)
                        + (qb1 - pb_v) * (math.log(qb1) - lpb) - (qb0 - pb_v) * (math.log(qb0) - lpb)
                    )
            d = d_ll + d_be + d_kl
            ra = r_acc[step]
            if ra < 1e-300:
                ra = 1e-300
            if d >= 0.0 or (temp > 1e-6 and math.log(ra) * temp < d):
                for k_i in range(n_sa):
                    sym = sa_buf[k_i]
                    for p in range(in_ptr[sym], in_ptr[sym + 1]):
                        i = in_idx[p]
                        v = in_val[p]
                        A[i, a] -= v
                        A[i, b] += v
                    for p in range(out_ptr[sym], out_ptr[sym + 1]):
                        j = out_idx[p]
                        v = out_val[p]
                        B[j, a] -= v
                        B[j, b] += v
                    m[sym] = b
                for k_i in range(n_sb):
                    sym = sb_buf[k_i]
                    for p in range(in_ptr[sym], in_ptr[sym + 1]):
                        i = in_idx[p]
                        v = in_val[p]
                        A[i, b] -= v
                        A[i, a] += v
                    for p in range(out_ptr[sym], out_ptr[sym + 1]):
                        j = out_idx[p]
                        v = out_val[p]
                        B[j, b] -= v
                        B[j, a] += v
                    m[sym] = a
                for g in range(n_ns):
                    cnt_let_ns[g, a] = cnt_let_ns[g, a] - du_a_ns[g] + du_b_ns[g]
                    cnt_let_ns[g, b] = cnt_let_ns[g, b] - du_b_ns[g] + du_a_ns[g]
                cur_sc += d
                if cur_sc > best_sc:
                    best_sc = cur_sc
                    for k_i in range(V):
                        best_m[k_i] = m[k_i]

    if not bijective:
        for k_i in range(V):
            m[k_i] = best_m[k_i]
        best_sc = _greedy_coord_ascent_ns_nb(
            m, A, B, cnt_let_ns, u_tot_ns, ns_id, n_ns, active_syms,
            diag_C, u, c_bos, c_eos, L, l_bos, l_eos, pi_tgt, log_pi,
            out_ptr, out_idx, out_val, in_ptr, in_idx, in_val, lam_uni, 3,
        )
        for k_i in range(V):
            best_m[k_i] = m[k_i]

    return best_m, best_sc


# ---------------------------------------------------------------------------
# 2. 4-Chain Replica-Exchange (Parallel Tempering) Numba Kernel
# ---------------------------------------------------------------------------
@njit(nogil=True, cache=True)
def _run_pt_sa_4chain_ns_njit(
    out_ptr: np.ndarray,
    out_idx: np.ndarray,
    out_val: np.ndarray,
    in_ptr: np.ndarray,
    in_idx: np.ndarray,
    in_val: np.ndarray,
    diag_C: np.ndarray,
    u: np.ndarray,
    ns_id: np.ndarray,
    n_ns: int,
    c_bos: np.ndarray,
    c_eos: np.ndarray,
    L: np.ndarray,
    l_bos: np.ndarray,
    l_eos: np.ndarray,
    pi_tgt: np.ndarray,
    m_inits_4: np.ndarray,
    active_syms: np.ndarray,
    act_cdf: np.ndarray,
    temps_4: np.ndarray,
    steps_per_chain: int,
    swap_interval: int,
    lam_uni: float,
    seed_u64: np.uint64,
    quench_frac: float,
) -> tuple[np.ndarray, float, int]:
    """4-chain Replica-Exchange (Parallel Tempering) CSR SA with per-namespace SymKL.

    Uses O(1) temperature-slot permutation swaps (exact detailed balance, zero state copies),
    inline deterministic xorshift64* PRNG, global + within-namespace 2-letter cluster swaps,
    and a final deterministic greedy 1-symbol coordinate ascent quench.
    Returns (best_m, best_sc, n_swaps_accepted).
    """
    n_ch = 4
    V = len(u)
    n_act = len(active_syms)
    if n_act < 2:
        return m_inits_4[0].copy(), 0.0, 0

    m_all = m_inits_4.copy()
    A_all = np.zeros((n_ch, V, 23), dtype=np.float64)
    B_all = np.zeros((n_ch, V, 23), dtype=np.float64)
    cnt_all = np.zeros((n_ch, n_ns, 23), dtype=np.float64)

    u_tot_ns = np.zeros(n_ns, dtype=np.float64)
    for s in range(V):
        u_tot_ns[ns_id[s]] += u[s]
    if n_ns == 1 and u_tot_ns[0] < 1.0:
        u_tot_ns[0] = 1.0

    log_pi = np.empty(23, dtype=np.float64)
    for a in range(23):
        pv = pi_tgt[a]
        log_pi[a] = math.log(pv if pv > 1e-12 else 1e-12)

    cur_sc = np.empty(n_ch, dtype=np.float64)
    best_sc = -1e300
    best_m = m_all[0].copy()

    for ch in range(n_ch):
        mc = m_all[ch]
        Ac = A_all[ch]
        Bc = B_all[ch]
        cc = cnt_all[ch]
        for i in range(V):
            mi = mc[i]
            cc[ns_id[i], mi] += u[i]
            for p in range(out_ptr[i], out_ptr[i + 1]):
                j = out_idx[p]
                val = out_val[p]
                Ac[i, mc[j]] += val
                Bc[j, mi] += val
        sc_c = _full_score_ns_nb(
            Ac, mc, c_bos, c_eos, L, l_bos, l_eos,
            cc, u_tot_ns, pi_tgt, log_pi, n_ns, lam_uni,
        )
        cur_sc[ch] = sc_c
        if sc_c > best_sc:
            best_sc = sc_c
            for k_i in range(V):
                best_m[k_i] = mc[k_i]

    # slot_to_chain[slot] = chain currently at temperature slot (0=coldest .. 3=hottest)
    slot_to_chain = np.array([0, 1, 2, 3], dtype=np.int32)
    chain_to_slot = np.array([0, 1, 2, 3], dtype=np.int32)

    sa_buf = np.empty(n_act, dtype=np.int32)
    sb_buf = np.empty(n_act, dtype=np.int32)
    touched = np.zeros(V, dtype=np.uint8)
    m_new_buf = np.empty(V, dtype=np.int32)
    du_a_ns = np.zeros(n_ns, dtype=np.float64)
    du_b_ns = np.zeros(n_ns, dtype=np.float64)

    rng_st = seed_u64 if seed_u64 != np.uint64(0) else np.uint64(0x9E3779B97F4A7C15)
    n_swaps_acc = 0
    swap_parity = 0
    quench_start = int(steps_per_chain * (1.0 - quench_frac))
    if quench_start < 1:
        quench_start = 1

    for step in range(steps_per_chain):
        # Gentle late-stage annealing during final `quench_frac` of steps
        if step >= quench_start and quench_frac > 0.0:
            frac = float(step - quench_start) / float(max(1, steps_per_chain - quench_start))
            t_scale = math.exp(-1.6 * frac)  # anneals down to ~0.20x at final step
        else:
            t_scale = 1.0

        for ch in range(n_ch):
            temp = temps_4[chain_to_slot[ch]] * t_scale
            mc = m_all[ch]
            Ac = A_all[ch]
            Bc = B_all[ch]
            cc = cnt_all[ch]

            rng_st, rt = _rng_uniform01(rng_st)
            if rt < 0.70:
                # 1-symbol reassignment
                rng_st, u_s = _rng_uniform01(rng_st)
                s = active_syms[_sample_from_cdf(act_cdf, u_s)]
                a_old = mc[s]
                rng_st, a_new = _rng_randint(rng_st, 23)
                if a_new == a_old:
                    continue
                g = ns_id[s]
                d = (
                    _delta_reassign_ll_nb(s, a_old, a_new, Ac, Bc, diag_C, c_bos, c_eos, L, l_bos, l_eos)
                    + _delta_kl_ns_nb(u[s], g, a_old, a_new, cc, u_tot_ns, pi_tgt, log_pi, lam_uni)
                )
                acc_flag = d >= 0.0
                if not acc_flag and temp > 1e-6:
                    rng_st, ra = _rng_uniform01(rng_st)
                    if ra < 1e-300:
                        ra = 1e-300
                    acc_flag = math.log(ra) * temp < d
                if acc_flag:
                    _apply_move_ns_csr_nb(
                        s, g, a_old, a_new, Ac, Bc, cc, mc, u,
                        out_ptr, out_idx, out_val, in_ptr, in_idx, in_val,
                    )
                    cur_sc[ch] += d
                    if cur_sc[ch] > best_sc:
                        best_sc = cur_sc[ch]
                        for k_i in range(V):
                            best_m[k_i] = mc[k_i]
            elif rt < 0.94 or V > 520:
                # 2-symbol swap
                rng_st, u_s1 = _rng_uniform01(rng_st)
                rng_st, u_s2 = _rng_uniform01(rng_st)
                s1 = active_syms[_sample_from_cdf(act_cdf, u_s1)]
                s2 = active_syms[_sample_from_cdf(act_cdf, u_s2)]
                if s1 == s2:
                    continue
                a1 = mc[s1]
                a2 = mc[s2]
                if a1 == a2:
                    continue
                g1 = ns_id[s1]
                g2 = ns_id[s2]
                d1 = (
                    _delta_reassign_ll_nb(s1, a1, a2, Ac, Bc, diag_C, c_bos, c_eos, L, l_bos, l_eos)
                    + _delta_kl_ns_nb(u[s1], g1, a1, a2, cc, u_tot_ns, pi_tgt, log_pi, lam_uni)
                )
                _apply_move_ns_csr_nb(
                    s1, g1, a1, a2, Ac, Bc, cc, mc, u,
                    out_ptr, out_idx, out_val, in_ptr, in_idx, in_val,
                )
                d2 = (
                    _delta_reassign_ll_nb(s2, a2, a1, Ac, Bc, diag_C, c_bos, c_eos, L, l_bos, l_eos)
                    + _delta_kl_ns_nb(u[s2], g2, a2, a1, cc, u_tot_ns, pi_tgt, log_pi, lam_uni)
                )
                d = d1 + d2
                acc_flag = d >= 0.0
                if not acc_flag and temp > 1e-6:
                    rng_st, ra = _rng_uniform01(rng_st)
                    if ra < 1e-300:
                        ra = 1e-300
                    acc_flag = math.log(ra) * temp < d
                if acc_flag:
                    _apply_move_ns_csr_nb(
                        s2, g2, a2, a1, Ac, Bc, cc, mc, u,
                        out_ptr, out_idx, out_val, in_ptr, in_idx, in_val,
                    )
                    cur_sc[ch] += d
                    if cur_sc[ch] > best_sc:
                        best_sc = cur_sc[ch]
                        for k_i in range(V):
                            best_m[k_i] = mc[k_i]
                else:
                    _apply_move_ns_csr_nb(
                        s1, g1, a2, a1, Ac, Bc, cc, mc, u,
                        out_ptr, out_idx, out_val, in_ptr, in_idx, in_val,
                    )
            else:
                # 2-letter cluster swap: 2/3 global (syncs U/P/S), 1/3 single-namespace (fixes single-ns misalignment!)
                rng_st, a = _rng_randint(rng_st, 23)
                rng_st, b = _rng_randint(rng_st, 23)
                if a == b:
                    continue
                target_ns = -1
                if n_ns > 1 and rt >= 0.98:
                    rng_st, target_ns = _rng_randint(rng_st, n_ns)
                n_sa = 0
                n_sb = 0
                for idx_i in range(n_act):
                    sym = active_syms[idx_i]
                    if target_ns >= 0 and ns_id[sym] != target_ns:
                        continue
                    ms = mc[sym]
                    if ms == a:
                        sa_buf[n_sa] = sym
                        n_sa += 1
                    elif ms == b:
                        sb_buf[n_sb] = sym
                        n_sb += 1
                if n_sa == 0 and n_sb == 0:
                    continue
                for k_i in range(V):
                    m_new_buf[k_i] = mc[k_i]
                for k_i in range(n_sa):
                    sym = sa_buf[k_i]
                    m_new_buf[sym] = b
                    touched[sym] = 1
                for k_i in range(n_sb):
                    sym = sb_buf[k_i]
                    m_new_buf[sym] = a
                    touched[sym] = 1
                for g in range(n_ns):
                    du_a_ns[g] = 0.0
                    du_b_ns[g] = 0.0
                d_ll = 0.0
                d_be = 0.0
                for k_i in range(n_sa):
                    sym = sa_buf[k_i]
                    du_a_ns[ns_id[sym]] += u[sym]
                    d_be += c_bos[sym] * (l_bos[b] - l_bos[a]) + c_eos[sym] * (l_eos[b] - l_eos[a])
                    for p in range(out_ptr[sym], out_ptr[sym + 1]):
                        v = out_idx[p]
                        d_ll += out_val[p] * (L[b, m_new_buf[v]] - L[a, mc[v]])
                    for p in range(in_ptr[sym], in_ptr[sym + 1]):
                        u_src = in_idx[p]
                        if touched[u_src] == 0:
                            d_ll += in_val[p] * (L[mc[u_src], b] - L[mc[u_src], a])
                for k_i in range(n_sb):
                    sym = sb_buf[k_i]
                    du_b_ns[ns_id[sym]] += u[sym]
                    d_be += c_bos[sym] * (l_bos[a] - l_bos[b]) + c_eos[sym] * (l_eos[a] - l_eos[b])
                    for p in range(out_ptr[sym], out_ptr[sym + 1]):
                        v = out_idx[p]
                        d_ll += out_val[p] * (L[a, m_new_buf[v]] - L[b, mc[v]])
                    for p in range(in_ptr[sym], in_ptr[sym + 1]):
                        u_src = in_idx[p]
                        if touched[u_src] == 0:
                            d_ll += in_val[p] * (L[mc[u_src], a] - L[mc[u_src], b])
                for k_i in range(n_sa):
                    touched[sa_buf[k_i]] = 0
                for k_i in range(n_sb):
                    touched[sb_buf[k_i]] = 0
                d_kl = 0.0
                if lam_uni > 0.0:
                    pa_v = pi_tgt[a]
                    lpa = log_pi[a]
                    pb_v = pi_tgt[b]
                    lpb = log_pi[b]
                    for g in range(n_ns):
                        ug = u_tot_ns[g]
                        if ug <= 0.0 or (du_a_ns[g] == 0.0 and du_b_ns[g] == 0.0):
                            continue
                        denom_q = ug + 23.0
                        qa0 = (cc[g, a] + 1.0) / denom_q
                        qa1 = (cc[g, a] - du_a_ns[g] + du_b_ns[g] + 1.0) / denom_q
                        if qa1 < 1e-12:
                            qa1 = 1e-12
                        qb0 = (cc[g, b] + 1.0) / denom_q
                        qb1 = (cc[g, b] - du_b_ns[g] + du_a_ns[g] + 1.0) / denom_q
                        if qb1 < 1e-12:
                            qb1 = 1e-12
                        d_kl -= lam_uni * ug * (
                            (qa1 - pa_v) * (math.log(qa1) - lpa) - (qa0 - pa_v) * (math.log(qa0) - lpa)
                            + (qb1 - pb_v) * (math.log(qb1) - lpb) - (qb0 - pb_v) * (math.log(qb0) - lpb)
                        )
                d = d_ll + d_be + d_kl
                acc_flag = d >= 0.0
                if not acc_flag and temp > 1e-6:
                    rng_st, ra = _rng_uniform01(rng_st)
                    if ra < 1e-300:
                        ra = 1e-300
                    acc_flag = math.log(ra) * temp < d
                if acc_flag:
                    for k_i in range(n_sa):
                        sym = sa_buf[k_i]
                        for p in range(in_ptr[sym], in_ptr[sym + 1]):
                            i = in_idx[p]
                            v = in_val[p]
                            Ac[i, a] -= v
                            Ac[i, b] += v
                        for p in range(out_ptr[sym], out_ptr[sym + 1]):
                            j = out_idx[p]
                            v = out_val[p]
                            Bc[j, a] -= v
                            Bc[j, b] += v
                        mc[sym] = b
                    for k_i in range(n_sb):
                        sym = sb_buf[k_i]
                        for p in range(in_ptr[sym], in_ptr[sym + 1]):
                            i = in_idx[p]
                            v = in_val[p]
                            Ac[i, b] -= v
                            Ac[i, a] += v
                        for p in range(out_ptr[sym], out_ptr[sym + 1]):
                            j = out_idx[p]
                            v = out_val[p]
                            Bc[j, b] -= v
                            Bc[j, a] += v
                        mc[sym] = a
                    for g in range(n_ns):
                        cc[g, a] = cc[g, a] - du_a_ns[g] + du_b_ns[g]
                        cc[g, b] = cc[g, b] - du_b_ns[g] + du_a_ns[g]
                    cur_sc[ch] += d
                    if cur_sc[ch] > best_sc:
                        best_sc = cur_sc[ch]
                        for k_i in range(V):
                            best_m[k_i] = mc[k_i]

        # Replica-Exchange (Parallel Tempering) even/odd swap sweep
        if swap_interval > 0 and ((step + 1) % swap_interval == 0):
            for k in range(swap_parity, n_ch - 1, 2):
                ci = slot_to_chain[k]
                cj = slot_to_chain[k + 1]
                ti = temps_4[k] * t_scale
                tj = temps_4[k + 1] * t_scale
                if ti <= 1e-9 or tj <= 1e-9:
                    continue
                delta_swap = ((1.0 / ti) - (1.0 / tj)) * (cur_sc[cj] - cur_sc[ci])
                do_swap = delta_swap >= 0.0
                if not do_swap:
                    rng_st, u_sw = _rng_uniform01(rng_st)
                    if u_sw < 1e-300:
                        u_sw = 1e-300
                    do_swap = math.log(u_sw) < delta_swap
                if do_swap:
                    slot_to_chain[k] = cj
                    slot_to_chain[k + 1] = ci
                    chain_to_slot[ci] = k + 1
                    chain_to_slot[cj] = k
                    n_swaps_acc += 1
            swap_parity = 1 - swap_parity

    # Final deterministic greedy 1-symbol coordinate ascent on best_m (recomputes exact score!)
    m_work = best_m.copy()
    best_sc = _greedy_coord_ascent_ns_nb(
        m_work, A_all[0], B_all[0], cnt_all[0], u_tot_ns, ns_id, n_ns, active_syms,
        diag_C, u, c_bos, c_eos, L, l_bos, l_eos, pi_tgt, log_pi,
        out_ptr, out_idx, out_val, in_ptr, in_idx, in_val, lam_uni, 4,
    )
    return m_work, best_sc, n_swaps_acc


# ---------------------------------------------------------------------------
# 3. Numba @njit(nogil=True) 4-Gram KN Greedy Polish (Per-Namespace SymKL + Bijective)
# ---------------------------------------------------------------------------
@njit(nogil=True, cache=True)
def _greedy_4gram_polish_ns_njit(
    m_init: np.ndarray,
    use_syms: np.ndarray,
    ns_id: np.ndarray,
    n_ns: int,
    i0: np.ndarray,
    i1: np.ndarray,
    i2: np.ndarray,
    i3: np.ndarray,
    occ_ptr: np.ndarray,
    occ_pos: np.ndarray,
    kn4_tbl: np.ndarray,
    uni_counts: np.ndarray,
    pi_23: np.ndarray,
    use_kl: bool,
    lam_uni_bits: float,
    n_passes: int,
) -> tuple[np.ndarray, float]:
    """Exact Numba 4-gram KN coordinate ascent with per-namespace SymKL regularizer."""
    m = m_init.copy()
    V = len(m)
    n = len(i0)
    ext = np.empty(V + 2, dtype=np.int32)
    for k in range(V):
        ext[k] = m[k]
    ext[V] = SYM_PAD
    ext[V + 1] = SYM_EOS

    tot_lp = 0.0
    for pos in range(n):
        tot_lp += float(kn4_tbl[ext[i0[pos]], ext[i1[pos]], ext[i2[pos]], ext[i3[pos]]])

    cnt_let_ns = np.zeros((n_ns, 23), dtype=np.float64)
    u_tot_ns = np.zeros(n_ns, dtype=np.float64)
    log_pi = np.zeros(23, dtype=np.float64)
    if use_kl:
        for s in range(V):
            g = ns_id[s]
            cnt_let_ns[g, m[s]] += uni_counts[s]
            u_tot_ns[g] += uni_counts[s]
        if n_ns == 1 and u_tot_ns[0] < 1.0:
            u_tot_ns[0] = 1.0
        for a in range(23):
            pv = pi_23[a]
            log_pi[a] = math.log(pv if pv > 1e-12 else 1e-12)

    cand_raw = np.empty(23, dtype=np.float64)

    for _p in range(n_passes):
        improved = False
        for u_idx in range(len(use_syms)):
            s = use_syms[u_idx]
            p_start = occ_ptr[u_idx]
            p_end = occ_ptr[u_idx + 1]
            if p_start >= p_end:
                continue
            for c in range(23):
                cand_raw[c] = 0.0

            for op in range(p_start, p_end):
                pos = occ_pos[op]
                s0 = i0[pos]
                s1 = i1[pos]
                s2 = i2[pos]
                s3 = i3[pos]
                m0 = s0 == s
                m1 = s1 == s
                m2 = s2 == s
                m3 = s3 == s
                x0 = ext[s0]
                x1 = ext[s1]
                x2 = ext[s2]
                x3 = ext[s3]
                for c in range(23):
                    t0 = c if m0 else x0
                    t1 = c if m1 else x1
                    t2 = c if m2 else x2
                    t3 = c if m3 else x3
                    cand_raw[c] += float(kn4_tbl[t0, t1, t2, t3])

            old_l = m[s]
            old_raw = cand_raw[old_l]
            g = ns_id[s]
            us = uni_counts[s] if use_kl else 0.0
            ug = u_tot_ns[g] if use_kl else 0.0
            denom_q = ug + 23.0

            base_kl_sum = 0.0
            if use_kl and lam_uni_bits > 0.0 and us > 0.0 and ug > 0.0:
                for a in range(23):
                    ca = cnt_let_ns[g, a] - (us if a == old_l else 0.0)
                    qa = (ca + 1.0) / denom_q
                    if qa < 1e-12:
                        qa = 1e-12
                    base_kl_sum += (qa - pi_23[a]) * (math.log(qa) - log_pi[a])

            best_l = old_l
            best_val = -1e18
            best_raw = old_raw
            old_obj = old_raw

            for c in range(23):
                val = cand_raw[c]
                if use_kl and lam_uni_bits > 0.0 and us > 0.0 and ug > 0.0:
                    ca0 = cnt_let_ns[g, c] - (us if c == old_l else 0.0)
                    ca1 = ca0 + us
                    q0 = (ca0 + 1.0) / denom_q
                    if q0 < 1e-12:
                        q0 = 1e-12
                    q1 = (ca1 + 1.0) / denom_q
                    if q1 < 1e-12:
                        q1 = 1e-12
                    pa = pi_23[c]
                    lpa = log_pi[c]
                    kl_c = base_kl_sum - (q0 - pa) * (math.log(q0) - lpa) + (q1 - pa) * (math.log(q1) - lpa)
                    val -= lam_uni_bits * ug * kl_c
                if c == old_l:
                    old_obj = val
                if val > best_val:
                    best_val = val
                    best_l = c
                    best_raw = cand_raw[c]

            if best_l != old_l and best_val > old_obj + 1e-4:
                if use_kl:
                    cnt_let_ns[g, old_l] -= us
                    cnt_let_ns[g, best_l] += us
                ext[s] = best_l
                m[s] = best_l
                tot_lp += (best_raw - old_raw)
                improved = True
        if not improved:
            break

    return m, -tot_lp / float(n)


@njit(nogil=True, cache=True)
def _greedy_4gram_polish_bijective_njit(
    m_init: np.ndarray,
    use_syms: np.ndarray,
    i0: np.ndarray,
    i1: np.ndarray,
    i2: np.ndarray,
    i3: np.ndarray,
    occ_ptr: np.ndarray,
    occ_pos: np.ndarray,
    kn4_tbl: np.ndarray,
    n_passes: int,
) -> tuple[np.ndarray, float]:
    """Fast Numba bijective pairwise-swap 4-gram KN polish (for S1 single-char mode)."""
    m = m_init.copy()
    V = len(m)
    n = len(i0)
    ext = np.empty(V + 2, dtype=np.int32)
    for k in range(V):
        ext[k] = m[k]
    ext[V] = SYM_PAD
    ext[V + 1] = SYM_EOS

    tot_lp = 0.0
    for pos in range(n):
        tot_lp += float(kn4_tbl[ext[i0[pos]], ext[i1[pos]], ext[i2[pos]], ext[i3[pos]]])

    seen_mark = np.zeros(n, dtype=np.int32)
    mark_id = 0
    n_u = len(use_syms)

    for _p in range(n_passes + 2):
        improved = False
        for ia in range(n_u):
            sa = use_syms[ia]
            pa0, pa1 = occ_ptr[ia], occ_ptr[ia + 1]
            for ib in range(ia + 1, n_u):
                sb = use_syms[ib]
                la = m[sa]
                lb = m[sb]
                if la == lb:
                    continue
                pb0, pb1 = occ_ptr[ib], occ_ptr[ib + 1]
                if pa0 >= pa1 and pb0 >= pb1:
                    continue
                mark_id += 1
                old_s = 0.0
                new_s = 0.0
                for op in range(pa0, pa1):
                    pos = occ_pos[op]
                    seen_mark[pos] = mark_id
                    s0, s1, s2, s3 = i0[pos], i1[pos], i2[pos], i3[pos]
                    old_s += float(kn4_tbl[ext[s0], ext[s1], ext[s2], ext[s3]])
                    t0 = lb if s0 == sa else (la if s0 == sb else ext[s0])
                    t1 = lb if s1 == sa else (la if s1 == sb else ext[s1])
                    t2 = lb if s2 == sa else (la if s2 == sb else ext[s2])
                    t3 = lb if s3 == sa else (la if s3 == sb else ext[s3])
                    new_s += float(kn4_tbl[t0, t1, t2, t3])
                for op in range(pb0, pb1):
                    pos = occ_pos[op]
                    if seen_mark[pos] == mark_id:
                        continue
                    s0, s1, s2, s3 = i0[pos], i1[pos], i2[pos], i3[pos]
                    old_s += float(kn4_tbl[ext[s0], ext[s1], ext[s2], ext[s3]])
                    t0 = lb if s0 == sa else (la if s0 == sb else ext[s0])
                    t1 = lb if s1 == sa else (la if s1 == sb else ext[s1])
                    t2 = lb if s2 == sa else (la if s2 == sb else ext[s2])
                    t3 = lb if s3 == sa else (la if s3 == sb else ext[s3])
                    new_s += float(kn4_tbl[t0, t1, t2, t3])
                if new_s > old_s + 1e-4:
                    m[sa], m[sb] = lb, la
                    ext[sa], ext[sb] = lb, la
                    tot_lp += (new_s - old_s)
                    improved = True
        if not improved:
            break
    return m, -tot_lp / float(n)


def build_kn4_polish_index(
    V: int,
    active_syms: np.ndarray,
    seqs: Sequence[Sequence[int]],
    *,
    word_mode: bool,
    max_syms: int = 320,
) -> dict[str, Any]:
    """Pre-pack 4-gram index + per-symbol occurrence CSR once per corpus for fast top-12 polish."""
    a0, a1, a2, a3, n_arr = _pack_symbol_sequences_for_kn4(seqs, word_mode=word_mode)
    n = int(n_arr[0])
    i0 = np.where(a0 == -2, V, np.where(a0 == -1, V + 1, a0)).astype(np.int32)
    i1 = np.where(a1 == -2, V, np.where(a1 == -1, V + 1, a1)).astype(np.int32)
    i2 = np.where(a2 == -2, V, np.where(a2 == -1, V + 1, a2)).astype(np.int32)
    i3 = np.where(a3 == -2, V, np.where(a3 == -1, V + 1, a3)).astype(np.int32)

    use_syms = active_syms[:max_syms].astype(np.int32)
    occ: dict[int, list[int]] = {int(s): [] for s in use_syms}
    use_set = set(occ.keys())
    for pos in range(n):
        s0, s1, s2, s3 = int(i0[pos]), int(i1[pos]), int(i2[pos]), int(i3[pos])
        if s0 in use_set:
            occ[s0].append(pos)
        if s1 in use_set and s1 != s0:
            occ[s1].append(pos)
        if s2 in use_set and s2 != s0 and s2 != s1:
            occ[s2].append(pos)
        if s3 in use_set and s3 != s0 and s3 != s1 and s3 != s2:
            occ[s3].append(pos)

    occ_ptr = np.zeros(len(use_syms) + 1, dtype=np.int32)
    occ_pos_l: list[int] = []
    for idx_i, s in enumerate(use_syms):
        occ_pos_l.extend(occ[int(s)])
        occ_ptr[idx_i + 1] = len(occ_pos_l)

    return {
        "packed": (a0, a1, a2, a3, n_arr),
        "n": n,
        "use_syms": use_syms,
        "i0": i0,
        "i1": i1,
        "i2": i2,
        "i3": i3,
        "occ_ptr": occ_ptr,
        "occ_pos": np.asarray(occ_pos_l, dtype=np.int32),
    }


def greedy_4gram_polish_v4(
    m_init: np.ndarray,
    polish_idx: dict[str, Any],
    kn4_tbl: np.ndarray,
    *,
    ns_id: np.ndarray | None = None,
    n_ns: int = 1,
    bijective: bool = False,
    n_passes: int = 3,
    uni_counts: np.ndarray | None = None,
    pi_23: np.ndarray | None = None,
    lam_uni_bits: float = 0.05,
) -> tuple[np.ndarray, float]:
    V = len(m_init)
    if polish_idx["n"] == 0 or len(polish_idx["use_syms"]) == 0:
        return m_init.copy(), score_bpc_packed(m_init, polish_idx["packed"], kn4_tbl)
    if bijective:
        return _greedy_4gram_polish_bijective_njit(
            m_init.astype(np.int32),
            polish_idx["use_syms"],
            polish_idx["i0"],
            polish_idx["i1"],
            polish_idx["i2"],
            polish_idx["i3"],
            polish_idx["occ_ptr"],
            polish_idx["occ_pos"],
            kn4_tbl,
            int(n_passes),
        )
    ns_arr = ns_id.astype(np.int32) if ns_id is not None else np.zeros(V, dtype=np.int32)
    use_kl = (uni_counts is not None) and (pi_23 is not None) and (lam_uni_bits > 0.0)
    u_arr = uni_counts.astype(np.float64) if uni_counts is not None else np.zeros(V, dtype=np.float64)
    p_arr = pi_23.astype(np.float64) if pi_23 is not None else np.full(23, 1.0 / 23.0, dtype=np.float64)
    return _greedy_4gram_polish_ns_njit(
        m_init.astype(np.int32),
        polish_idx["use_syms"],
        ns_arr,
        int(n_ns),
        polish_idx["i0"],
        polish_idx["i1"],
        polish_idx["i2"],
        polish_idx["i3"],
        polish_idx["occ_ptr"],
        polish_idx["occ_pos"],
        kn4_tbl,
        u_arr,
        p_arr,
        bool(use_kl),
        float(lam_uni_bits),
        int(n_passes),
    )


# ---------------------------------------------------------------------------
# 4. Exact Numba Trie Viterbi Segmenter & Fast Null-Evaluation Kernels
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TrieViterbiLM:
    """Flat-array Trie matching `DisjointTextLM.viterbi_segment` bit-exactly."""

    trie_next: np.ndarray     # int32[n_nodes, 23], -1 if absent
    trie_wlp: np.ndarray      # float64[n_nodes], -1e30 if not a lexicon word
    trie_is_ge4: np.ndarray   # uint8[n_nodes]
    max_word_len: int
    oov_char_logp: float


_TRIE_CACHE: dict[str, TrieViterbiLM] = {}


def get_trie_viterbi_lm(lm: DisjointTextLM) -> TrieViterbiLM:
    cached = _TRIE_CACHE.get(lm.name)
    if cached is not None:
        return cached
    max_l = min(lm.max_word_len, 18)
    next_rows: list[list[int]] = [[-1] * 23]
    wlp_rows: list[float] = [-1e30]
    ge4_rows: list[int] = [0]

    for w, lp in lm.word_logp.items():
        if len(w) > max_l or not w:
            continue
        node = 0
        ok = True
        for ch in w:
            ci = CHAR2IDX.get(ch)
            if ci is None:
                ok = False
                break
            nxt = next_rows[node][ci]
            if nxt < 0:
                nxt = len(next_rows)
                next_rows[node][ci] = nxt
                next_rows.append([-1] * 23)
                wlp_rows.append(-1e30)
                ge4_rows.append(0)
            node = nxt
        if ok:
            wlp_rows[node] = float(lp)
            if len(w) >= 4:
                ge4_rows[node] = 1

    trie = TrieViterbiLM(
        trie_next=np.asarray(next_rows, dtype=np.int32),
        trie_wlp=np.asarray(wlp_rows, dtype=np.float64),
        trie_is_ge4=np.asarray(ge4_rows, dtype=np.uint8),
        max_word_len=int(max_l),
        oov_char_logp=float(lm.oov_char_logp),
    )
    _TRIE_CACHE[lm.name] = trie
    return trie


@njit(nogil=True, cache=True)
def _viterbi_ge4_chars_single_line_nb(
    seq: np.ndarray,
    perm: np.ndarray,
    trie_next: np.ndarray,
    trie_wlp: np.ndarray,
    trie_is_ge4: np.ndarray,
    max_word_len: int,
    oov_p: float,
) -> tuple[int, int]:
    """Exact Numba Trie Viterbi on one character-id line under letter permutation `perm`.

    Returns (valid_ge4_chars, n_segmented_words). Bit-identical tie-breaking to DisjointTextLM.viterbi_segment.
    """
    n = len(seq)
    if n == 0:
        return 0, 0
    dp = np.full(n + 1, -1e18, dtype=np.float64)
    bt = np.zeros(n + 1, dtype=np.int32)
    is_ge4 = np.zeros(n + 1, dtype=np.uint8)
    dp[0] = 0.0

    for i in range(n):
        base = dp[i]
        # Single-char OOV fallback (exact order matching DisjointTextLM.viterbi_segment)
        c_oov = base + oov_p
        if c_oov > dp[i + 1]:
            dp[i + 1] = c_oov
            bt[i + 1] = i
            is_ge4[i + 1] = 0
        node = 0
        lim = n if (i + max_word_len > n) else (i + max_word_len)
        for j in range(i, lim):
            ci = perm[seq[j]]
            nxt = trie_next[node, ci]
            if nxt < 0:
                break
            node = nxt
            lp = trie_wlp[node]
            if lp > -1e29:
                cand = base + lp
                if cand > dp[j + 1]:
                    dp[j + 1] = cand
                    bt[j + 1] = i
                    is_ge4[j + 1] = trie_is_ge4[node]

    valid_ge4_chars = 0
    n_words = 0
    cur = n
    while cur > 0:
        prev = bt[cur]
        n_words += 1
        if is_ge4[cur] == 1:
            valid_ge4_chars += (cur - prev)
        cur = prev
    return valid_ge4_chars, n_words


@njit(nogil=True, cache=True)
def _eval_viterbi_perm_null_njit(
    flat_chars: np.ndarray,
    line_ptr: np.ndarray,
    perms: np.ndarray,
    trie_next: np.ndarray,
    trie_wlp: np.ndarray,
    trie_is_ge4: np.ndarray,
    max_word_len: int,
    oov_p: float,
    total_chars: int,
) -> np.ndarray:
    """Evaluate 200 key-permutation nulls for stream-mode `char_cov_ge4` via exact Trie Viterbi."""
    n_null = perms.shape[0]
    n_lines = len(line_ptr) - 1
    out = np.empty(n_null, dtype=np.float64)
    denom = float(total_chars if total_chars > 0 else 1)
    for ni in range(n_null):
        p = perms[ni]
        acc = 0
        for li in range(n_lines):
            s0 = line_ptr[li]
            s1 = line_ptr[li + 1]
            if s1 <= s0:
                continue
            vc, _ = _viterbi_ge4_chars_single_line_nb(
                flat_chars[s0:s1], p, trie_next, trie_wlp, trie_is_ge4, max_word_len, oov_p
            )
            acc += vc
        out[ni] = float(acc) / denom
    return out


@njit(nogil=True, cache=True)
def _eval_perm_key_bpc_njit(
    a0: np.ndarray,
    a1: np.ndarray,
    a2: np.ndarray,
    a3: np.ndarray,
    perms: np.ndarray,
    tbl: np.ndarray,
) -> np.ndarray:
    n_null = perms.shape[0]
    n = len(a3)
    out = np.empty(n_null, dtype=np.float64)
    inv_n = 1.0 / float(n if n > 0 else 1)
    for ni in range(n_null):
        p = perms[ni]
        acc = 0.0
        for i in range(n):
            acc += float(tbl[p[a0[i]], p[a1[i]], p[a2[i]], p[a3[i]]])
        out[ni] = -acc * inv_n
    return out


@njit(nogil=True, cache=True)
def _eval_token_shuffle_bpc_njit(
    tok_chars: np.ndarray,
    tok_ptr: np.ndarray,
    line_tok_ptr: np.ndarray,
    kn4_s: np.ndarray,
    n_null: int,
    seed_u64: np.uint64,
) -> tuple[float, np.ndarray]:
    """Exact within-line token-order shuffle null for cross-boundary stream 4-gram bpc."""
    n_lines = len(line_tok_ptr) - 1
    # Observed stream bpc
    obs_lp = 0.0
    obs_c = 0
    for li in range(n_lines):
        t0 = line_tok_ptr[li]
        t1 = line_tok_ptr[li + 1]
        if t1 - t0 < 2:
            continue
        p0 = SYM_PAD
        p1 = SYM_PAD
        p2 = SYM_PAD
        for ti in range(t0, t1):
            for ci in range(tok_ptr[ti], tok_ptr[ti + 1]):
                ch = tok_chars[ci]
                obs_lp += float(kn4_s[p0, p1, p2, ch])
                p0 = p1
                p1 = p2
                p2 = ch
                obs_c += 1
    obs_bpc = -obs_lp / float(obs_c if obs_c > 0 else 1)

    max_l = 0
    for li in range(n_lines):
        ll = line_tok_ptr[li + 1] - line_tok_ptr[li]
        if ll > max_l:
            max_l = ll
    ord_buf = np.empty(max(1, max_l), dtype=np.int32)
    null_bpcs = np.empty(n_null, dtype=np.float64)
    rng_st = seed_u64 if seed_u64 != np.uint64(0) else np.uint64(0xD1B54A32D192ED03)

    for ni in range(n_null):
        tot_lp = 0.0
        tot_c = 0
        for li in range(n_lines):
            t0 = line_tok_ptr[li]
            t1 = line_tok_ptr[li + 1]
            m_t = t1 - t0
            if m_t < 2:
                continue
            for k in range(m_t):
                ord_buf[k] = t0 + k
            # Fisher-Yates shuffle
            for k in range(m_t - 1, 0, -1):
                rng_st, j = _rng_randint(rng_st, k + 1)
                tmp = ord_buf[k]
                ord_buf[k] = ord_buf[j]
                ord_buf[j] = tmp
            p0 = SYM_PAD
            p1 = SYM_PAD
            p2 = SYM_PAD
            for k in range(m_t):
                ti = ord_buf[k]
                for ci in range(tok_ptr[ti], tok_ptr[ti + 1]):
                    ch = tok_chars[ci]
                    tot_lp += float(kn4_s[p0, p1, p2, ch])
                    p0 = p1
                    p1 = p2
                    p2 = ch
                    tot_c += 1
        null_bpcs[ni] = -tot_lp / float(tot_c if tot_c > 0 else 1)

    return obs_bpc, null_bpcs


# ---------------------------------------------------------------------------
# 5. Per-Namespace Initialization & Spectral Homophone-Equivalence Pre-Clustering
# ---------------------------------------------------------------------------
def _per_namespace_freq_tier_init(
    u: np.ndarray,
    ns_id: np.ndarray,
    n_ns: int,
    pi_tgt: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Initialize each namespace independently against target unigram distribution pi_tgt."""
    V = len(u)
    m = np.empty(V, dtype=np.int32)
    for g in range(n_ns):
        idx_g = np.nonzero(ns_id == g)[0]
        if len(idx_g) == 0:
            continue
        order = idx_g[np.argsort(-u[idx_g])]
        tot_u = max(1.0, float(u[idx_g].sum()))
        rem = pi_tgt * tot_u * rng.uniform(0.85, 1.15, size=K23)
        for s in order:
            if u[s] <= 0:
                m[s] = int(np.argmax(pi_tgt))
                continue
            a = int(np.argmax(rem))
            m[s] = a
            rem[a] -= u[s]
    return m


def spectral_cluster_namespaces(
    C: np.ndarray,
    u: np.ndarray,
    ns_id: np.ndarray,
    n_ns: int,
    active_syms: np.ndarray,
    *,
    k_cluster: int = 28,
    svd_rank: int = 23,
) -> dict[str, Any]:
    """Within each namespace (U, P, S), cluster active homophones via SVD-PPMI cosine AgglomerativeClustering.

    Uses full contextual transitions `C_total = C_PS + C_UU + C_UP + C_SU + C_SP` to build
    zero-preserving smoothed PPMI embeddings `[U_r*sqrt(S_r) || V_r*sqrt(S_r)]`, then runs
    `AgglomerativeClustering(n_clusters=K_g, metric='cosine', linkage='average')` strictly
    within each namespace so `U`, `P`, and `S` never merge across namespaces.
    """
    V = len(u)
    tot_c = max(1.0, float(C.sum()))
    row_s = C.sum(axis=1)
    col_s = C.sum(axis=0)
    # Sparse-preserving Positive PMI (exact zero on unobserved entries!)
    nz_i, nz_j = np.nonzero(C)
    M = np.zeros((V, V), dtype=np.float64)
    if len(nz_i) > 0:
        # Mild context-distribution smoothing (alpha=0.75) prevents rare-column PMI explosions
        col_sm = np.power(np.maximum(col_s, 1e-12), 0.75)
        col_sm_tot = max(1e-12, float(col_sm.sum()))
        p_ij = C[nz_i, nz_j] / tot_c
        p_i = np.maximum(row_s[nz_i], 1e-12) / tot_c
        p_j = col_sm[nz_j] / col_sm_tot
        pmi = np.log(np.maximum(p_ij / (p_i * p_j), 1e-12))
        M[nz_i, nz_j] = np.maximum(0.0, pmi)

    # Denoise 2-hop homophone equivalence via truncated SVD of M
    eff_r = min(int(svd_rank), max(1, min(V, len(active_syms)) - 1))
    if np.any(M > 0.0) and eff_r >= 1:
        U_svd, S_svd, Vt_svd = np.linalg.svd(M, full_matrices=False)
        sq = np.sqrt(np.maximum(S_svd[:eff_r], 1e-12))
        emb = np.hstack([U_svd[:, :eff_r] * sq[None, :], Vt_svd[:eff_r, :].T * sq[None, :]])
    else:
        emb = np.eye(V, max(1, eff_r), dtype=np.float64)

    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    zero_norm = (norms[:, 0] < 1e-12)
    emb = emb / np.maximum(norms, 1e-12)

    sym_to_cl = np.full(V, -1, dtype=np.int32)
    cl_ns_list: list[int] = []
    cl_members: list[list[int]] = []
    ns_k_actual: dict[int, int] = {}

    act_set = set(int(x) for x in active_syms)
    next_cl_id = 0

    for g in range(n_ns):
        ns_act = np.array([int(s) for s in active_syms if int(ns_id[s]) == g], dtype=np.int32)
        if len(ns_act) == 0:
            ns_k_actual[g] = 0
            continue
        k_g = min(int(k_cluster), len(ns_act))
        if k_g >= len(ns_act) or k_g <= 1:
            labels = np.arange(len(ns_act), dtype=np.int32) if k_g >= len(ns_act) else np.zeros(len(ns_act), dtype=np.int32)
        else:
            X_g = emb[ns_act].copy()
            # Ensure zero-norm rows have finite unit vectors for cosine metric
            for r_i, sym in enumerate(ns_act):
                if zero_norm[sym]:
                    X_g[r_i, r_i % X_g.shape[1]] = 1.0
            agg = AgglomerativeClustering(n_clusters=k_g, metric="cosine", linkage="average")
            labels = agg.fit_predict(X_g).astype(np.int32)

        uniq_lbls = np.unique(labels)
        ns_k_actual[g] = int(len(uniq_lbls))
        for lb in uniq_lbls:
            mem = [int(ns_act[idx]) for idx in range(len(ns_act)) if labels[idx] == lb]
            for s in mem:
                sym_to_cl[s] = next_cl_id
            cl_ns_list.append(g)
            cl_members.append(mem)
            next_cl_id += 1

    V_cl = next_cl_id
    cl_ns = np.asarray(cl_ns_list, dtype=np.int32)
    C_cl = np.zeros((V_cl, V_cl), dtype=np.float64)
    u_cl = np.zeros(V_cl, dtype=np.float64)

    for s in range(V):
        cid = int(sym_to_cl[s])
        if cid >= 0:
            u_cl[cid] += u[s]
    for i, j in zip(nz_i, nz_j):
        ci = int(sym_to_cl[i])
        cj = int(sym_to_cl[j])
        if ci >= 0 and cj >= 0:
            C_cl[ci, cj] += C[i, j]

    return {
        "V_cl": int(V_cl),
        "sym_to_cl": sym_to_cl,
        "cl_ns": cl_ns,
        "cl_members": cl_members,
        "C_cl": C_cl,
        "u_cl": u_cl,
        "ns_k_actual": ns_k_actual,
    }


def evaluate_spectral_cluster_purity(
    cl_info: dict[str, Any],
    vocab_s: Sequence[tuple[str, str]],
    u: np.ndarray,
    ns: NaibbeStructure | None = None,
) -> dict[str, Any]:
    """Compute exact token-weighted purity & NMI of spectral clusters against true Naibbe plaintext letters."""
    if ns is None:
        ns = load_naibbe_structure()
    sym_to_cl = cl_info["sym_to_cl"]
    out: dict[str, Any] = {}
    ns_names = ("U", "P", "S")
    slot_maps = (ns.u_to_slot, ns.p_to_slot, ns.s_to_slot)

    tot_w_all = 0.0
    corr_w_all = 0.0
    for g, (nm, smap) in enumerate(zip(ns_names, slot_maps)):
        cl_to_true: dict[int, Counter[str]] = defaultdict(Counter)
        y_true: list[int] = []
        y_pred: list[int] = []
        for sid, sym in enumerate(vocab_s):
            cid = int(sym_to_cl[sid])
            if cid < 0 or sym[0] != nm:
                continue
            ch = smap.get(sym[1])
            if ch is None:
                continue
            wt = float(u[sid])
            cl_to_true[cid][ch] += wt
            y_true.append(CHAR2IDX[ch])
            y_pred.append(cid)
        w_sum = sum(sum(c.values()) for c in cl_to_true.values())
        w_corr = sum(c.most_common(1)[0][1] for c in cl_to_true.values() if c)
        tot_w_all += w_sum
        corr_w_all += w_corr
        nmi = float(normalized_mutual_info_score(y_true, y_pred)) if len(y_true) >= 4 else float("nan")
        out[nm] = {
            "n_clusters": int(len(cl_to_true)),
            "n_matched_syms": int(len(y_true)),
            "weighted_purity": round(float(w_corr / max(1e-9, w_sum)), 4),
            "nmi": round(nmi, 4) if math.isfinite(nmi) else None,
        }
    out["overall_weighted_purity"] = round(float(corr_w_all / max(1e-9, tot_w_all)), 4)
    return out


# ---------------------------------------------------------------------------
# 6. Core Multi-Start / Parallel-Tempering Optimizer (Mode A & Mode B)
# ---------------------------------------------------------------------------
def _mean_ns_sym_kl(m: np.ndarray, u: np.ndarray, ns_id: np.ndarray, n_ns: int, pi_tgt: np.ndarray) -> float:
    """Weighted average symmetric-KL across namespaces (equals `_sym_kl_nats` when n_ns==1)."""
    cnt_ns = np.zeros((n_ns, K23), dtype=np.float64)
    u_ns = np.zeros(n_ns, dtype=np.float64)
    for s in range(len(m)):
        g = int(ns_id[s])
        cnt_ns[g, int(m[s])] += u[s]
        u_ns[g] += u[s]
    tot_u = max(1.0, float(u_ns.sum()))
    acc = 0.0
    for g in range(n_ns):
        if u_ns[g] > 0.0:
            acc += (u_ns[g] / tot_u) * _sym_kl_nats(cnt_ns[g], pi_tgt, float(u_ns[g]))
    return float(acc)


def optimize_homophonic_v4_simple(
    C: np.ndarray,
    u: np.ndarray,
    lm: DisjointTextLM,
    seqs_for_rescore: Sequence[Sequence[int]],
    *,
    c_bos: np.ndarray | None = None,
    c_eos: np.ndarray | None = None,
    word_mode: bool = True,
    bijective: bool = False,
    n_restarts: int = 24,
    sa_steps: int = 25000,
    min_sym_cnt: int = 5,
    lam_uni: float = 0.60,
    seed: int = 42,
    top_k_polish: int = 6,
    polish_max_syms: int = 220,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Turbo Numba multi-start optimizer for ModeA_mdl_v4 (word-bounded homophonic / bijective)."""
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

    out_ptr, out_idx, out_val, in_ptr, in_idx, in_val = build_csr_from_dense(C)
    diag_C = np.diag(C).copy()
    ns_id = np.zeros(V, dtype=np.int32)

    kn4_tbl = get_dense_kn4(lm, word_mode=word_mode)
    pol_idx = build_kn4_polish_index(V, active, seqs_for_rescore, word_mode=word_mode, max_syms=polish_max_syms)
    packed = pol_idx["packed"]

    act_w = np.sqrt(np.maximum(u[active], 1.0))
    act_cdf = np.cumsum(act_w / max(1e-12, float(act_w.sum())))
    act_cdf[-1] = 1.0

    candidates: list[tuple[float, np.ndarray, str]] = []
    for r in range(n_restarts):
        r_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        if r == 0:
            m0 = _freq_tier_init(u, pi, r_rng, bijective=bijective)
            init_tag = "freq"
        elif r < 4:
            m0 = _spectral_pmi_init(C, u, T_p, pi, r_rng, bijective=bijective)
            init_tag = "svd_pmi"
        elif bijective and V == K23:
            m0 = r_rng.permutation(K23).astype(np.int32)
            init_tag = "random"
        elif r % 2 == 0:
            m0 = _freq_tier_init(u, pi, r_rng, bijective=False)
            init_tag = "freq_jitter"
        else:
            m0 = r_rng.choice(K23, size=V, p=pi).astype(np.int32)
            init_tag = "random"

        r_type = r_rng.random(sa_steps)
        r_acc = r_rng.random(sa_steps)
        r_s1 = active[np.searchsorted(act_cdf, r_rng.random(sa_steps))].astype(np.int32)
        r_s2 = active[np.searchsorted(act_cdf, r_rng.random(sa_steps))].astype(np.int32)
        r_a = r_rng.integers(0, K23, size=sa_steps).astype(np.int32)
        r_b = r_rng.integers(0, K23, size=sa_steps).astype(np.int32)

        m_opt, _ = _run_sa_single_chain_ns_njit(
            out_ptr, out_idx, out_val, in_ptr, in_idx, in_val,
            diag_C, u, ns_id, 1, cb, ce, L, lb, le, pi,
            m0.astype(np.int32), active,
            r_type, r_acc, r_s1, r_s2, r_a, r_b,
            int(sa_steps), 0.0 if bijective else float(lam_uni),
            2.5, 0.02, bool(bijective),
        )
        if len(rare) > 0:
            m_opt = _attach_rare_symbols_map(m_opt, C, u, cb, ce, L, lb, le, pi, rare, prior_weight=2.0)
        bpc_tr = score_bpc_packed(m_opt, packed, kn4_tbl)
        kl_tr = 0.0 if bijective else _mean_ns_sym_kl(m_opt, u, ns_id, 1, pi)
        candidates.append((bpc_tr + 1.25 * kl_tr, m_opt, init_tag))

    candidates.sort(key=lambda x: x[0])
    # Deduplicate before 4-gram polish
    uniq_cands: list[tuple[float, np.ndarray, str]] = []
    seen_keys: set[bytes] = set()
    for sc, mc, tag in candidates:
        kb = mc.tobytes()
        if kb not in seen_keys:
            seen_keys.add(kb)
            uniq_cands.append((sc, mc, tag))
        if len(uniq_cands) >= top_k_polish:
            break

    best_reg = 1e9
    best_bpc = 1e9
    best_kl = 0.0
    best_m = uniq_cands[0][1]
    best_tag = uniq_cands[0][2]
    kl_pol_w = 0.0 if bijective else max(1.10, lam_uni * 1.6)
    for _, m_cand, tag in uniq_cands:
        m_pol, bpc_pol = greedy_4gram_polish_v4(
            m_cand, pol_idx, kn4_tbl,
            ns_id=ns_id, n_ns=1, bijective=bijective, n_passes=2,
            uni_counts=None if bijective else u, pi_23=None if bijective else pi,
            lam_uni_bits=kl_pol_w,
        )
        kl_p = 0.0 if bijective else _mean_ns_sym_kl(m_pol, u, ns_id, 1, pi)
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


def optimize_naibbe_spectral_pt_v4(
    C: np.ndarray,
    u: np.ndarray,
    ns_id: np.ndarray,
    lm: DisjointTextLM,
    seqs_for_rescore: Sequence[Sequence[int]],
    *,
    n_ns: int = 3,
    min_sym_cnt: int = 5,
    k_cluster: int = 28,
    n_pt_groups: int = 16,           # 16 groups x 4 chains = 64 chains
    stage1_steps: int = 30000,       # 64 x 30,000 = 1.92M cluster-level steps
    stage2_steps: int = 50000,       # 64 x 50,000 = 3.20M unfrozen glyph steps (total 5.12M = 64x80k!)
    lam_uni: float = 0.90,
    temps_stage1: tuple[float, float, float, float] = (0.30, 1.10, 4.00, 14.00),
    temps_stage2: tuple[float, float, float, float] = (0.08, 0.28, 1.00, 3.50),
    top_k_polish: int = 12,
    polish_max_syms: int = 320,
    seed: int = 42,
    vocab_s: Sequence[tuple[str, str]] | None = None,
    eval_purity_vs_naibbe: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Two-stage Spectral Homophone Clustering + 4-Chain Parallel Tempering + Top-12 4-Gram Polish."""
    V = len(u)
    rng = np.random.default_rng(seed)
    L = lm.log_T_stream
    T_p = lm.T_stream / np.maximum(lm.T_stream.sum(axis=1, keepdims=True), 1e-12)
    pi = lm.pi_23
    zero_v = np.zeros(V, dtype=np.float64)
    zero_k = np.zeros(K23, dtype=np.float64)

    act_mask = u >= min_sym_cnt
    if int(act_mask.sum()) < min(10, V):
        top_idx = np.argsort(-u)[: min(20, V)]
        act_mask[top_idx] = True
    active = np.argsort(-u)
    active = active[act_mask[active]][:420].astype(np.int32)
    rare = np.setdiff1d(np.arange(V, dtype=np.int32), active)

    kn4_tbl = get_dense_kn4(lm, word_mode=False)
    pol_idx = build_kn4_polish_index(V, active, seqs_for_rescore, word_mode=False, max_syms=polish_max_syms)
    packed = pol_idx["packed"]

    # --- Stage 0: Spectral Homophone-Equivalence Pre-Clustering per Namespace ---
    cl_info = spectral_cluster_namespaces(C, u, ns_id, n_ns, active, k_cluster=k_cluster, svd_rank=23)
    V_cl = cl_info["V_cl"]
    sym_to_cl = cl_info["sym_to_cl"]
    cl_ns = cl_info["cl_ns"]
    C_cl = cl_info["C_cl"]
    u_cl = cl_info["u_cl"]

    purity_info: dict[str, Any] | None = None
    if eval_purity_vs_naibbe and vocab_s is not None:
        purity_info = evaluate_spectral_cluster_purity(cl_info, vocab_s, u)

    # Build full-glyph CSR once
    out_ptr, out_idx, out_val, in_ptr, in_idx, in_val = build_csr_from_dense(C)
    diag_C = np.diag(C).copy()
    act_w = np.sqrt(np.maximum(u[active], 1.0))
    act_cdf = np.cumsum(act_w / max(1e-12, float(act_w.sum())))
    act_cdf[-1] = 1.0

    # --- Stage 1: Cluster-Level Solve via 4-Chain Parallel Tempering (16 groups x 4 = 64 chains) ---
    lifted_stage1: list[tuple[float, np.ndarray]] = []
    swaps_s1 = 0
    if V_cl >= 6 and stage1_steps > 0:
        out_p_c, out_i_c, out_v_c, in_p_c, in_i_c, in_v_c = build_csr_from_dense(C_cl)
        diag_C_cl = np.diag(C_cl).copy()
        zero_cl = np.zeros(V_cl, dtype=np.float64)
        act_cl = np.arange(V_cl, dtype=np.int32)
        w_cl = np.sqrt(np.maximum(u_cl, 1.0))
        cdf_cl = np.cumsum(w_cl / max(1e-12, float(w_cl.sum())))
        cdf_cl[-1] = 1.0
        t1_arr = np.asarray(temps_stage1, dtype=np.float64)

        seen_cl: set[bytes] = set()
        for grp in range(n_pt_groups):
            m4_cl = np.empty((4, V_cl), dtype=np.int32)
            for c_i in range(4):
                c_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
                if grp < 4 and c_i == 0:
                    m4_cl[c_i] = _spectral_pmi_init(C_cl, u_cl, T_p, pi, c_rng, bijective=False)
                elif (grp + c_i) % 2 == 0:
                    m4_cl[c_i] = _per_namespace_freq_tier_init(u_cl, cl_ns, n_ns, pi, c_rng)
                else:
                    m4_cl[c_i] = c_rng.choice(K23, size=V_cl, p=pi).astype(np.int32)
            sd_u64 = np.uint64(int(rng.integers(1, 2**62)))
            m_cl_best, sc_cl, n_sw = _run_pt_sa_4chain_ns_njit(
                out_p_c, out_i_c, out_v_c, in_p_c, in_i_c, in_v_c,
                diag_C_cl, u_cl, cl_ns, n_ns, zero_cl, zero_cl,
                L, zero_k, zero_k, pi, m4_cl, act_cl, cdf_cl, t1_arr,
                int(stage1_steps), 400, float(lam_uni), sd_u64, 0.25,
            )
            swaps_s1 += int(n_sw)
            kb = m_cl_best.tobytes()
            if kb in seen_cl:
                continue
            seen_cl.add(kb)
            # Lift cluster mapping to individual glyph space
            m_lift = np.full(V, int(np.argmax(pi)), dtype=np.int32)
            for s in range(V):
                cid = int(sym_to_cl[s])
                if cid >= 0:
                    m_lift[s] = m_cl_best[cid]
            if len(rare) > 0:
                m_lift = _attach_rare_symbols_map(m_lift, C, u, zero_v, zero_v, L, zero_k, zero_k, pi, rare, prior_weight=2.0)
            bpc_l = score_bpc_packed(m_lift, packed, kn4_tbl)
            kl_l = _mean_ns_sym_kl(m_lift, u, ns_id, n_ns, pi)
            lifted_stage1.append((bpc_l + 1.25 * kl_l, m_lift))
        lifted_stage1.sort(key=lambda x: x[0])

    # --- Stage 2: Unfreeze Individual Glyphs via 4-Chain Parallel Tempering (16 groups x 4 = 64 chains) ---
    n_from_s1 = min(len(lifted_stage1), max(0, n_pt_groups - 4))
    t2_arr = np.asarray(temps_stage2, dtype=np.float64)
    swaps_s2 = 0
    stage2_cands: list[tuple[float, np.ndarray, str]] = []

    for grp in range(n_pt_groups):
        m4 = np.empty((4, V), dtype=np.int32)
        if grp < n_from_s1:
            base_m = lifted_stage1[grp][1]
            m4[0] = base_m.copy()
            # Perturb hotter chains around lifted cluster solution for multi-scale exploration
            for c_i, p_flip in ((1, 0.06), (2, 0.14), (3, 0.26)):
                mc = base_m.copy()
                c_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
                flips = active[c_rng.random(len(active)) < p_flip]
                if len(flips) > 0:
                    mc[flips] = c_rng.choice(K23, size=len(flips), p=pi).astype(np.int32)
                m4[c_i] = mc
            tag = "spectral_cl_pt"
        else:
            # Fresh non-clustered diversity starts (protects against any imperfect clustering)
            for c_i in range(4):
                c_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
                if c_i == 0:
                    m4[c_i] = _spectral_pmi_init(C, u, T_p, pi, c_rng, bijective=False)
                elif c_i % 2 == 1:
                    m4[c_i] = _per_namespace_freq_tier_init(u, ns_id, n_ns, pi, c_rng)
                else:
                    m4[c_i] = c_rng.choice(K23, size=V, p=pi).astype(np.int32)
            tag = "fresh_pt"

        sd_u64 = np.uint64(int(rng.integers(1, 2**62)))
        m_opt, _sc2, n_sw = _run_pt_sa_4chain_ns_njit(
            out_ptr, out_idx, out_val, in_ptr, in_idx, in_val,
            diag_C, u, ns_id, n_ns, zero_v, zero_v,
            L, zero_k, zero_k, pi, m4, active, act_cdf, t2_arr,
            int(stage2_steps), 400, float(lam_uni), sd_u64, 0.25,
        )
        swaps_s2 += int(n_sw)
        if len(rare) > 0:
            m_opt = _attach_rare_symbols_map(m_opt, C, u, zero_v, zero_v, L, zero_k, zero_k, pi, rare, prior_weight=2.0)
        bpc_tr = score_bpc_packed(m_opt, packed, kn4_tbl)
        kl_tr = _mean_ns_sym_kl(m_opt, u, ns_id, n_ns, pi)
        stage2_cands.append((bpc_tr + 1.25 * kl_tr, m_opt, tag))

    # Also keep best raw Stage-1 lifted candidate in pool before 4-gram polish
    for sc_l, m_l in lifted_stage1[:4]:
        stage2_cands.append((sc_l, m_l, "stage1_lifted"))

    stage2_cands.sort(key=lambda x: x[0])
    uniq_cands: list[tuple[float, np.ndarray, str]] = []
    seen_b: set[bytes] = set()
    for sc, mc, tag in stage2_cands:
        kb = mc.tobytes()
        if kb not in seen_b:
            seen_b.add(kb)
            uniq_cands.append((sc, mc, tag))
        if len(uniq_cands) >= top_k_polish:
            break

    # --- Stage 3: Top-12 Numba 4-Gram KN Polish with Per-Namespace SymKL ---
    best_reg = 1e9
    best_bpc = 1e9
    best_kl = 0.0
    best_m = uniq_cands[0][1]
    best_tag = uniq_cands[0][2]
    kl_pol_w = max(1.15, lam_uni * 1.45)

    for _, m_cand, tag in uniq_cands:
        m_pol, bpc_pol = greedy_4gram_polish_v4(
            m_cand, pol_idx, kn4_tbl,
            ns_id=ns_id, n_ns=n_ns, bijective=False, n_passes=3,
            uni_counts=u, pi_23=pi, lam_uni_bits=kl_pol_w,
        )
        kl_p = _mean_ns_sym_kl(m_pol, u, ns_id, n_ns, pi)
        reg_p = bpc_pol + 1.25 * kl_p
        if reg_p < best_reg:
            best_reg = reg_p
            best_bpc = bpc_pol
            best_kl = kl_p
            best_m = m_pol
            best_tag = tag

    if len(rare) > 0:
        best_m = _attach_rare_symbols_map(best_m, C, u, zero_v, zero_v, L, zero_k, zero_k, pi, rare, prior_weight=2.0)

    return best_m, {
        "n_symbols_total": int(V),
        "n_symbols_active": int(len(active)),
        "v_clusters": int(V_cl),
        "ns_k_actual": cl_info["ns_k_actual"],
        "n_pt_groups": int(n_pt_groups),
        "total_sa_steps": int(n_pt_groups * 4 * (stage1_steps + stage2_steps)),
        "pt_swaps_accepted_s1": int(swaps_s1),
        "pt_swaps_accepted_s2": int(swaps_s2),
        "best_init": best_tag,
        "train_4g_bpc": float(best_bpc),
        "train_ns_sym_kl": float(best_kl),
        "spectral_cluster_purity": purity_info,
    }


# ---------------------------------------------------------------------------
# 7. ModeA_mdl_v4 (Atomic-Glyph Safe for v101 + Length-Collapse Guard)
# ---------------------------------------------------------------------------
def _fit_unigram_lm_chunks_glyphs(
    glyph_token_counts: Counter[tuple[str, ...]],
    *,
    target_v: int,
    max_chunk_len: int = 4,
    n_em_iters: int = 5,
) -> tuple[list[tuple[str, ...]], dict[tuple[str, ...], float]]:
    """Kudo-style Unigram-LM EM over atomic-glyph tuples (preserves v101 @NNN; escapes)."""
    single_glyphs = sorted({(g,) for gw in glyph_token_counts for g in gw})
    if target_v <= len(single_glyphs):
        logp = {g: -math.log(max(1, len(single_glyphs))) for g in single_glyphs}
        return single_glyphs, logp

    sub_cnt: Counter[tuple[str, ...]] = Counter()
    c_cnt: Counter[tuple[str, ...]] = Counter()
    for gw, cnt in glyph_token_counts.items():
        L = len(gw)
        for i in range(L):
            c_cnt[(gw[i],)] += cnt
            for l in range(2, min(max_chunk_len, L - i) + 1):
                sub_cnt[gw[i : i + l]] += cnt

    seed_k = max(target_v * 3, min(400, len(sub_cnt)))
    multi = [s for s, c in sub_cnt.most_common(seed_k) if c >= 2]
    vocab_set: set[tuple[str, ...]] = set(single_glyphs) | set(multi)
    raw_mass = {v: float(c_cnt[v] if len(v) == 1 else sub_cnt[v]) for v in vocab_set}
    tot_m = max(1.0, sum(raw_mass.values()))
    logp = {v: math.log(raw_mass[v] / tot_m) for v in vocab_set}
    items = list(glyph_token_counts.items())

    def _em_step(
        cur_vs: set[tuple[str, ...]], cur_lp: dict[tuple[str, ...], float]
    ) -> tuple[dict[tuple[str, ...], float], dict[tuple[str, ...], float]]:
        exp_c: dict[tuple[str, ...], float] = {v: 1e-6 for v in cur_vs}
        for gw, cnt in items:
            L = len(gw)
            edges: list[list[tuple[int, tuple[str, ...], float]]] = [[] for _ in range(L + 1)]
            for i in range(L):
                for l in range(1, min(max_chunk_len, L - i) + 1):
                    s = gw[i : i + l]
                    lp = cur_lp.get(s)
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
        return new_lp, exp_c

    while len(vocab_set) > target_v:
        for _ in range(2):
            logp, exp_c = _em_step(vocab_set, logp)
        multi_cur = [v for v in vocab_set if len(v) >= 2]
        if not multi_cur:
            break
        n_keep_multi = max(0, target_v - len(single_glyphs))
        n_target_now = max(n_keep_multi, int(len(multi_cur) * 0.65))
        multi_cur.sort(key=lambda v: exp_c.get(v, 0.0) * (len(v) - 0.35), reverse=True)
        keep = set(single_glyphs) | set(multi_cur[:n_target_now])
        if len(keep) == len(vocab_set):
            break
        vocab_set = keep
        tot_k = sum(math.exp(logp[v]) for v in vocab_set)
        logp = {v: logp[v] - math.log(max(1e-300, tot_k)) for v in vocab_set}

    for _ in range(n_em_iters):
        logp, _ = _em_step(vocab_set, logp)
    return sorted(vocab_set), logp


def _viterbi_segment_glyphs(
    gw: tuple[str, ...],
    logp: dict[tuple[str, ...], float],
    max_len: int = 4,
) -> list[tuple[str, ...]]:
    L = len(gw)
    if L == 0:
        return []
    dp = [-1e18] * (L + 1)
    bt = [0] * (L + 1)
    dp[0] = 0.0
    for i in range(L):
        bi = dp[i]
        for l in range(1, min(max_len, L - i) + 1):
            lp = logp.get(gw[i : i + l])
            if lp is None and l == 1:
                lp = -20.0
            if lp is not None:
                cand = bi + lp
                if cand > dp[i + l]:
                    dp[i + l] = cand
                    bt[i + l] = i
    out: list[tuple[str, ...]] = []
    cur = L
    while cur > 0:
        out.append(gw[bt[cur] : cur])
        cur = bt[cur]
    out.reverse()
    return out


def _viterbi_resegment_joint_glyphs(
    gw: tuple[str, ...],
    logp: dict[tuple[str, ...], float],
    sym2id: dict[tuple[str, ...], int],
    m: np.ndarray,
    log_T_word: np.ndarray,
    *,
    max_len: int = 4,
    alpha_lm: float = 0.75,
) -> list[tuple[str, ...]]:
    L = len(gw)
    if L == 0:
        return []
    dp: list[dict[int, tuple[float, int, int, tuple[str, ...]]]] = [{} for _ in range(L + 1)]
    dp[0][BOS_IDX] = (0.0, -1, -1, ())
    for i in range(L):
        if not dp[i]:
            continue
        for l in range(1, min(max_len, L - i) + 1):
            ck = gw[i : i + l]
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
        return _viterbi_segment_glyphs(gw, logp, max_len=max_len)
    best_l = max(dp[L].keys(), key=lambda lt: dp[L][lt][0] + alpha_lm * float(log_T_word[lt, EOS_IDX]))
    out: list[tuple[str, ...]] = []
    pos, lt = L, best_l
    while pos > 0:
        _, ppos, plt, ck = dp[pos][lt]
        out.append(ck)
        pos, lt = ppos, plt
    out.reverse()
    return out


def _build_word_counts_glyphs(
    seg_tokens: Sequence[Sequence[tuple[str, ...]]],
    sym2id: dict[tuple[str, ...], int],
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


def decode_verbose_homophonic_v4(
    train_lines: Sequence[Sequence[str]],
    test_lines: Sequence[Sequence[str]],
    lm: DisjointTextLM,
    *,
    alphabet: str = "eva",
    seed: int = 42,
    n_restarts: int = 24,
    sa_steps: int = 25000,
    min_sym_cnt: int | None = None,
) -> dict[str, Any]:
    """Hardened `ModeA_mdl_v4`: atomic-glyph Unigram-LM EM + length-collapse guard + Numba SA/polish."""
    t0 = time.perf_counter()
    tok_mode = "v101" if alphabet == "v101" else "eva"
    train_toks = [tokenize_glyphs(w, tok_mode) for ln in train_lines for w in ln if w]
    train_toks = [gw for gw in train_toks if gw]
    tok_cnt = Counter(train_toks)
    n_tok = len(train_toks)
    if min_sym_cnt is None:
        min_sym_cnt = 10 if n_tok >= 3000 else 4
    single_glyphs = sorted({(g,) for gw in tok_cnt for g in gw})
    lm_mean_len = max(2.0, lm.n_chars / max(1, lm.n_tokens))

    cands_spec: list[tuple[str, int]] = [("single_char", len(single_glyphs))]
    for tv in (50, 68, 86):
        if tv > len(single_glyphs):
            cands_spec.append((f"unigram_v{tv}", tv))

    single_mean_len = sum(len(gw) for gw in train_toks) / max(1, n_tok)
    single_clears_len = single_mean_len >= LEN_RATIO_GATE * lm_mean_len

    best_obj = 1e9
    best_state: dict[str, Any] = {}
    cand_logs: list[dict[str, Any]] = []

    for ci, (cname, tv) in enumerate(cands_spec):
        if cname == "single_char":
            vocab = list(single_glyphs)
            logp = {c: -math.log(max(1, len(vocab))) for c in vocab}
            seg_map = {gw: [(g,) for g in gw] for gw in tok_cnt}
            is_bij = (len(vocab) == K23)
        else:
            vocab, logp = _fit_unigram_lm_chunks_glyphs(tok_cnt, target_v=tv, max_chunk_len=4, n_em_iters=5)
            seg_map = {gw: _viterbi_segment_glyphs(gw, logp, max_len=4) for gw in tok_cnt}
            is_bij = False

        sym2id = {s: i for i, s in enumerate(vocab)}
        seg_train = [seg_map[gw] for gw in train_toks]
        C, u, cb, ce, seqs = _build_word_counts_glyphs(seg_train, sym2id, len(vocab))
        n_chars_seg = max(1, sum(len(sq) for sq in seqs))
        n_act = int(np.sum(u >= min_sym_cnt)) if not is_bij else len(vocab)

        m, opt_info = optimize_homophonic_v4_simple(
            C, u, lm, seqs,
            c_bos=cb, c_eos=ce, word_mode=True, bijective=is_bij,
            n_restarts=max(10, n_restarts // 2),
            sa_steps=int(sa_steps * 0.7),
            min_sym_cnt=min_sym_cnt,
            lam_uni=0.65,
            seed=seed + 100 * ci,
            top_k_polish=3,
        )
        mean_dec_len = n_chars_seg / max(1, n_tok)
        len_pen = 0.65 * abs(math.log(max(0.5, mean_dec_len) / lm_mean_len))
        # Explicit length-collapse guard during BIC inventory selection: prevents shrinking S4/S6 into 2-char words!
        collapse_pen = 2.5 if (single_clears_len and mean_dec_len < LEN_RATIO_GATE * lm_mean_len) else 0.0
        kl_tr = float(opt_info.get("train_sym_kl", 0.0))
        bic_bpc = (
            opt_info["train_4g_bpc"]
            + 1.25 * kl_tr
            + len_pen
            + collapse_pen
            + (0.5 * n_act * math.log2(n_chars_seg)) / n_chars_seg
        )
        cand_logs.append({
            "name": cname,
            "v_active": n_act,
            "mean_dec_len": round(mean_dec_len, 2),
            "len_ratio": round(mean_dec_len / lm_mean_len, 3),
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

    cname = best_state["cname"]
    vocab = best_state["vocab"]
    logp = best_state["logp"]
    sym2id = best_state["sym2id"]
    m = best_state["m"]
    use_joint_test = False

    if cname.startswith("unigram_v"):
        seg_map = best_state["seg_map"]
        seg_train = [seg_map[gw] for gw in train_toks]
        C, u, cb, ce, seqs = _build_word_counts_glyphs(seg_train, sym2id, len(vocab))
        m_full, opt_full = optimize_homophonic_v4_simple(
            C, u, lm, seqs,
            c_bos=cb, c_eos=ce, word_mode=True, bijective=False,
            n_restarts=n_restarts, sa_steps=sa_steps, min_sym_cnt=min_sym_cnt,
            lam_uni=0.65, seed=seed + 999, top_k_polish=6,
        )
        if (
            opt_full["train_4g_bpc"] + 1.25 * opt_full["train_sym_kl"]
            < best_state["opt_info"]["train_4g_bpc"] + 1.25 * best_state["opt_info"].get("train_sym_kl", 0.0)
        ):
            m = m_full
            best_state["opt_info"] = opt_full

        # 1 round joint Viterbi re-segmentation on train tokens (keep ONLY if it improves reg bpc AND avoids length collapse!)
        seg_map_r = {
            gw: _viterbi_resegment_joint_glyphs(gw, logp, sym2id, m, lm.log_T_word, max_len=4, alpha_lm=0.75)
            for gw in tok_cnt
        }
        seg_tr_r = [seg_map_r[gw] for gw in train_toks]
        Cr, ur, cbr, cer, seqsr = _build_word_counts_glyphs(seg_tr_r, sym2id, len(vocab))
        mean_len_r = sum(len(sq) for sq in seqsr) / max(1, n_tok)
        if (not single_clears_len) or (mean_len_r >= LEN_RATIO_GATE * lm_mean_len):
            kn4_tbl = get_dense_kn4(lm, word_mode=True)
            act_r = np.argsort(-ur)
            act_r = act_r[ur[act_r] >= min_sym_cnt].astype(np.int32)
            pol_r = build_kn4_polish_index(len(vocab), act_r, seqsr, word_mode=True, max_syms=220)
            mr, bpc_r = greedy_4gram_polish_v4(
                m, pol_r, kn4_tbl, n_ns=1, bijective=False, n_passes=2,
                uni_counts=ur, pi_23=lm.pi_23, lam_uni_bits=1.15,
            )
            kl_r = _mean_ns_sym_kl(mr, ur, np.zeros(len(vocab), dtype=np.int32), 1, lm.pi_23)
            if (
                bpc_r + 1.25 * kl_r
                < best_state["opt_info"]["train_4g_bpc"] + 1.25 * best_state["opt_info"].get("train_sym_kl", 0.0) - 0.01
            ):
                m = mr
                best_state["opt_info"]["train_4g_bpc"] = float(bpc_r)
                best_state["opt_info"]["train_sym_kl"] = float(kl_r)
                use_joint_test = True

    dec_test_lines: list[list[str]] = []
    default_ch = IDX2CHAR[int(np.argmax(lm.pi_23))]
    chunk_dec_dict = {s: IDX2CHAR[int(m[i])] for i, s in enumerate(vocab)}
    for ln in test_lines:
        dln: list[str] = []
        for w in ln:
            gw = tokenize_glyphs(w, tok_mode)
            if not gw:
                dln.append("")
                continue
            if cname == "single_char":
                seg = [(g,) for g in gw]
            elif use_joint_test:
                seg = _viterbi_resegment_joint_glyphs(gw, logp, sym2id, m, lm.log_T_word, max_len=4, alpha_lm=0.75)
            else:
                seg = _viterbi_segment_glyphs(gw, logp, max_len=4)
            dln.append("".join(chunk_dec_dict.get(ck, default_ch) for ck in seg))
        dec_test_lines.append(dln)

    return {
        "mode": "ModeA_mdl_v4",
        "word_mode": True,
        "decoded_test_lines": dec_test_lines,
        "selected_inventory": cname,
        "inventory_candidates": cand_logs,
        "train_4g_bpc": float(best_state["opt_info"]["train_4g_bpc"]),
        "n_symbols_active": int(best_state["opt_info"]["n_symbols_active"]),
        "n_symbols_total": int(best_state["opt_info"]["n_symbols_total"]),
        "parse_coverage_train": 1.0,
        "parse_coverage_test": 1.0,
        "runtime_sec": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# 8. Blind Atomic-Glyph U + P x S EM (`B3_v4`, Native v101 Support) & Mode B v4
# ---------------------------------------------------------------------------
def _fit_blind_ups_em_v4(
    token_counts: Counter[str],
    *,
    alphabet: str = "eva",
    n_iters: int = 18,
    min_u_cnt: int = 4,
    u_prior_penalty: float = 1.6,
) -> tuple[dict[str, list[tuple[tuple[tuple[str, str], ...], float]]], dict[str, Any]]:
    """100% blind Dirichlet-sparse U + P x S EM operating strictly on atomic-glyph boundaries."""
    tok_mode = "v101" if alphabet == "v101" else "eva"
    n_tok = max(1, sum(token_counts.values()))
    tok_glyphs = {w: tokenize_glyphs(w, tok_mode) for w in token_counts}

    p_types: Counter[str] = Counter()
    s_types: Counter[str] = Counter()
    for w, gw in tok_glyphs.items():
        L = len(gw)
        for k in range(1, L):
            p_types["".join(gw[:k])] += 1
            s_types["".join(gw[k:])] += 1
    p_cand = {p for p, c in p_types.items() if c >= 2}
    s_cand = {s for s, c in s_types.items() if c >= 2}
    u_cand = {w for w, c in token_counts.items() if c >= min_u_cnt}

    word_splits: dict[str, list[tuple[str, str]]] = {}
    for w, gw in tok_glyphs.items():
        L = len(gw)
        sps = []
        for k in range(1, L):
            p = "".join(gw[:k])
            s = "".join(gw[k:])
            if p in p_cand and s in s_cand:
                sps.append((p, s))
        word_splits[w] = sps
        if not sps and L <= 8:
            u_cand.add(w)

    pi_u = 0.42
    pu = {w: token_counts[w] / float(max(1, sum(token_counts[x] for x in u_cand))) for w in u_cand}
    pp = {p: 1.0 / max(1, len(p_cand)) for p in p_cand}
    ps = {s: 1.0 / max(1, len(s_cand)) for s in s_cand}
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
        new_u = {w: max(0.0, v - (0.5 if word_splits[w] else 0.0)) for w, v in acc_u.items()}
        new_u = {w: v for w, v in new_u.items() if v >= (2.0 if word_splits[w] else 0.1)}
        su = max(1e-12, sum(new_u.values()))
        pu = {w: v / su for w, v in new_u.items()}
        sp_tot = max(1e-12, sum(v for v in acc_p.values() if v >= 0.5))
        ss_tot = max(1e-12, sum(v for v in acc_s.values() if v >= 0.5))
        pp = {p: v / sp_tot for p, v in acc_p.items() if v >= 0.5}
        ps = {s: v / ss_tot for s, v in acc_s.items() if v >= 0.5}

    def _parse_any(w: str) -> list[tuple[tuple[tuple[str, str], ...], float]]:
        gw = tokenize_glyphs(w, tok_mode)
        L = len(gw)
        cands: list[tuple[tuple[tuple[str, str], ...], float]] = []
        if w in pu:
            cands.append(((("U", w),), pi_u * pu[w]))
        for k in range(1, L):
            p = "".join(gw[:k])
            s = "".join(gw[k:])
            if p in pp and s in ps:
                cands.append(((("P", p), ("S", s)), (1.0 - pi_u) * pp[p] * ps[s]))
        if not cands and L >= 4:
            for k in range(1, L):
                gw1, gw2 = gw[:k], gw[k:]
                w1, w2 = "".join(gw1), "".join(gw2)
                l1: list[tuple[Any, float]] = [(("U", w1), pi_u * pu[w1])] if w1 in pu else []
                l2: list[tuple[Any, float]] = [(("U", w2), pi_u * pu[w2])] if w2 in pu else []
                if not l1:
                    for j in range(1, len(gw1)):
                        p1, s1 = "".join(gw1[:j]), "".join(gw1[j:])
                        if p1 in pp and s1 in ps:
                            l1.append(((("P", p1), ("S", s1)), (1.0 - pi_u) * pp[p1] * ps[s1]))
                            break
                if not l2:
                    for j in range(1, len(gw2)):
                        p2, s2 = "".join(gw2[:j]), "".join(gw2[j:])
                        if p2 in pp and s2 in ps:
                            l2.append(((("P", p2), ("S", s2)), (1.0 - pi_u) * pp[p2] * ps[s2]))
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
        "parse_fn": _parse_any,
    }
    return parses, info


def decode_naibbe_v4(
    train_lines: Sequence[Sequence[str]],
    test_lines: Sequence[Sequence[str]],
    lm: DisjointTextLM,
    *,
    variant: str = "B2b_v4",
    alphabet: str = "eva",
    seed: int = 42,
    k_cluster: int = 28,
    n_pt_groups: int = 16,
    stage1_steps: int = 30000,
    stage2_steps: int = 50000,
    lam_uni: float = 0.90,
    temps_stage1: tuple[float, float, float, float] = (0.30, 1.10, 4.00, 14.00),
    temps_stage2: tuple[float, float, float, float] = (0.08, 0.28, 1.00, 3.50),
    top_k_polish: int = 12,
    min_sym_cnt: int | None = None,
    eval_purity_vs_naibbe: bool = False,
) -> dict[str, Any]:
    """Turbo `B2b_v4` (unknown 413-glyph tables) & `B3_v4` (100% blind `U + P x S`, native v101)."""
    t0 = time.perf_counter()
    assert variant in {"B2b_v4", "B3_v4"}, f"Unsupported Mode B v4 variant: {variant}"
    kn4_tbl = get_dense_kn4(lm, word_mode=False)
    ns = load_naibbe_structure() if variant == "B2b_v4" else None
    n_tr_tok = sum(len(ln) for ln in train_lines)
    n_te_tok = sum(len(ln) for ln in test_lines)

    blind_info: dict[str, Any] = {}
    if variant == "B3_v4":
        tok_cnt = Counter(w for ln in train_lines for w in ln if w)
        min_u = 5 if n_tr_tok >= 8000 else (4 if n_tr_tok >= 2500 else 3)
        parses_cache, binfo = _fit_blind_ups_em_v4(
            tok_cnt, alphabet=alphabet, n_iters=18, min_u_cnt=min_u, u_prior_penalty=1.6,
        )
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

    tr_parsed = [[_get_parses(w) for w in ln] for ln in train_lines]
    te_parsed = [[_get_parses(w) for w in ln] for ln in test_lines]
    cov_tr = sum(1 for ln in tr_parsed for ps in ln if ps) / max(1, n_tr_tok)
    cov_te = sum(1 for ln in te_parsed for ps in ln if ps) / max(1, n_te_tok)

    sym_cnt: Counter[tuple[str, str]] = Counter()
    for ln_p in tr_parsed:
        for ps in ln_p:
            if ps:
                for s in ps[0][0]:
                    sym_cnt[s] += 1
    vocab_s = [s for s, _ in sym_cnt.most_common()]
    sym2id = {s: i for i, s in enumerate(vocab_s)}
    V = len(vocab_s)

    if V < 6:
        return {
            "mode": variant,
            "word_mode": False,
            "decoded_test_lines": [["" for _ in ln] for ln in test_lines],
            "top1_test_lines": [["" for _ in ln] for ln in test_lines],
            "parse_coverage_train": round(cov_tr, 4),
            "parse_coverage_test": round(cov_te, 4),
            "n_symbols_active": 0,
            "n_symbols_total": int(V),
            "blind_factorization": blind_info if variant == "B3_v4" else None,
            "opt_info": {},
            "runtime_sec": round(time.perf_counter() - t0, 3),
        }

    ns_map = {"U": 0, "P": 1, "S": 2}
    ns_id = np.asarray([ns_map[s[0]] for s in vocab_s], dtype=np.int32)

    # Build C_total = C_PS + C_UU + C_UP + C_SU + C_SP across intact train lines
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
            ids = [sym2id[s] for s in ps[0][0] if s in sym2id]
            seq.extend(ids)
        if seq:
            tr_seqs.append(seq)
            for s in seq:
                u[s] += 1.0
            for i in range(len(seq) - 1):
                C[seq[i], seq[i + 1]] += 1.0

    # Diagnostic blind factorization precision/recall vs official Naibbe structure (when evaluating S3)
    if variant == "B3_v4" and eval_purity_vs_naibbe:
        ns_ref = load_naibbe_structure()
        n_tr_in_true_u = n_pred_u = n_u_tp = n_tr_in_true_b = n_b_exact = 0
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

    msc = min_sym_cnt if min_sym_cnt is not None else (6 if n_tr_tok >= 8000 else (5 if n_tr_tok >= 3000 else 3))
    m, opt_info = optimize_naibbe_spectral_pt_v4(
        C, u, ns_id, lm, tr_seqs,
        n_ns=3,
        min_sym_cnt=msc,
        k_cluster=k_cluster,
        n_pt_groups=n_pt_groups,
        stage1_steps=stage1_steps,
        stage2_steps=stage2_steps,
        lam_uni=lam_uni,
        temps_stage1=temps_stage1,
        temps_stage2=temps_stage2,
        top_k_polish=top_k_polish,
        polish_max_syms=320,
        seed=seed,
        vocab_s=vocab_s,
        eval_purity_vs_naibbe=eval_purity_vs_naibbe,
    )

    default_ch = IDX2CHAR[int(np.argmax(lm.pi_23))]
    dec_test: list[list[str]] = []
    top1_test: list[list[str]] = []
    for ln_p in te_parsed:
        lcands = [
            [("".join(IDX2CHAR[int(m[sym2id[s]])] if s in sym2id else default_ch for s in syms), wt) for syms, wt in ps]
            for ps in ln_p
        ]
        dec_test.append(_viterbi_decode_line_lattice(lcands, kn4_tbl))
        top1_test.append([c[0][0] if c else "" for c in lcands])

    return {
        "mode": variant,
        "word_mode": False,
        "decoded_test_lines": dec_test,
        "top1_test_lines": top1_test,
        "train_4g_bpc": float(opt_info["train_4g_bpc"]),
        "n_symbols_active": int(opt_info["n_symbols_active"]),
        "n_symbols_total": int(opt_info["n_symbols_total"]),
        "parse_coverage_train": round(cov_tr, 4),
        "parse_coverage_test": round(cov_te, 4),
        "blind_factorization": blind_info if variant == "B3_v4" else None,
        "opt_info": opt_info,
        "runtime_sec": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# 9. Turbo Out-of-Sample Holdout Evaluator & Unified Qualification Gates
# ---------------------------------------------------------------------------
def evaluate_decoded_holdout_v4(
    test_cipher_lines: Sequence[Sequence[str]],
    decoded_test_lines: Sequence[Sequence[str]],
    lm: DisjointTextLM,
    *,
    word_mode: bool,
    top1_test_lines: Sequence[Sequence[str]] | None = None,
    gt_test_lines: Sequence[Sequence[str]] | None = None,
    n_null: int = N_NULL_EVAL,
    seed: int = 42,
) -> dict[str, Any]:
    """Fast Numba-accelerated strict held-out evaluation with unified `char_cov_ge4` and length/denom guards."""
    assert len(test_cipher_lines) == len(decoded_test_lines)
    kn4_w = get_dense_kn4(lm, word_mode=True)
    kn4_s = get_dense_kn4(lm, word_mode=False)
    rng = np.random.default_rng(seed + 77_000)

    dec_lines_clean = [["".join(c for c in w if c in CHAR2IDX) for w in ln] for ln in decoded_test_lines]
    n_test_tokens = sum(len(ln) for ln in test_cipher_lines)
    n_test_nonempty = sum(1 for ln in dec_lines_clean for w in ln if w)
    n_test_chars = sum(len(w) for ln in dec_lines_clean for w in ln)
    lm_mean_len = float(lm.n_chars / max(1, lm.n_tokens))

    if n_test_chars < 20:
        return {
            "n_test_lines": int(len(test_cipher_lines)),
            "n_test_tokens": int(n_test_tokens),
            "n_test_nonempty_tokens": int(n_test_nonempty),
            "n_test_chars": int(n_test_chars),
            "n_distinct_letters_used": 0,
            "output_unigram_sym_kl": float("nan"),
            "heldout_4g_bpc": float("nan"),
            "null_key_bpc_mean": float("nan"),
            "delta_bpc_vs_perm_key": float("nan"),
            "delta_bpc_perm_z": float("nan"),
            "delta_bpc_perm_p": 1.0,
            "heldout_stream_4g_bpc": float("nan"),
            "delta_bpc_cross_boundary_vs_shuffle": float("nan"),
            "delta_bpc_shuffle_z": float("nan"),
            "delta_bpc_shuffle_p": 1.0,
            "char_cov_ge4": 0.0,
            "content_word_hit_rate_ge4": 0.0,
            "tok_hit_rate_ge4": 0.0,
            "null_key_hit_rate_mean": 0.0,
            "hit_rate_z_vs_perm_key": 0.0,
            "hit_rate_p_vs_perm_key": 1.0,
            "n_decoded_tokens_ge4": 0,
            "uniq_valid_ge4_types": 0,
            "mean_decoded_len": 0.0,
            "lm_mean_len": lm_mean_len,
            "len_ratio": 0.0,
            "all_lex_hit_rate": 0.0,
            "longest_valid_phrase_words": 0,
            "longest_valid_phrase_chars": 0,
            "gt_char_acc": float("nan"),
            "gt_norm_edit_sim": float("nan"),
            "gt_bigram_f1": float("nan"),
            "gt_exact_tok_acc": float("nan"),
            "first5_heldout_samples": [],
        }

    # 1. Primary 4-gram arrays + 200-perm key null (Numba accelerated)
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
        a0 = np.asarray(pa0, dtype=np.int32)
        a1 = np.asarray(pa1, dtype=np.int32)
        a2 = np.asarray(pa2, dtype=np.int32)
        a3 = np.asarray(pa3, dtype=np.int32)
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
        a0 = np.asarray(pa0, dtype=np.int32)
        a1 = np.asarray(pa1, dtype=np.int32)
        a2 = np.asarray(pa2, dtype=np.int32)
        a3 = np.asarray(pa3, dtype=np.int32)
        obs_bpc = float(-np.sum(kn4_s[a0, a1, a2, a3], dtype=np.float64) / len(a3))
        tbl_primary = kn4_s
        ext_len = 24

    perms = np.empty((n_null, ext_len), dtype=np.int32)
    for ni in range(n_null):
        p = np.arange(ext_len, dtype=np.int32)
        p[:K23] = rng.permutation(K23)
        perms[ni] = p
    null_key_bpcs = _eval_perm_key_bpc_njit(a0, a1, a2, a3, perms, tbl_primary)
    nk_mu = float(np.mean(null_key_bpcs))
    nk_sd = max(1e-6, float(np.std(null_key_bpcs, ddof=1)))
    delta_key = nk_mu - obs_bpc
    z_key = delta_key / nk_sd
    k_key = int(np.sum(null_key_bpcs <= obs_bpc + 1e-12))
    p_key = float((k_key + 1) / (n_null + 1))

    # 2. 200-perm within-line token-order shuffle null (Numba accelerated, context-free top-1 for Mode B)
    shuf_src = (
        [["".join(c for c in w if c in CHAR2IDX) for w in ln] for ln in top1_test_lines]
        if top1_test_lines is not None
        else dec_lines_clean
    )
    tok_chars_l: list[int] = []
    tok_ptr_l: list[int] = [0]
    line_tok_ptr_l: list[int] = [0]
    valid_shuf_lines = 0
    for ln in shuf_src:
        nonempty = [w for w in ln if w]
        if len(nonempty) < 2:
            continue
        valid_shuf_lines += 1
        for w in nonempty:
            for ch in w:
                tok_chars_l.append(CHAR2IDX[ch])
            tok_ptr_l.append(len(tok_chars_l))
        line_tok_ptr_l.append(len(tok_ptr_l) - 1)

    if valid_shuf_lines > 0:
        shuf_seed_u64 = np.uint64(int(rng.integers(1, 2**62)))
        obs_stream_bpc, null_shuf = _eval_token_shuffle_bpc_njit(
            np.asarray(tok_chars_l, dtype=np.int32),
            np.asarray(tok_ptr_l, dtype=np.int32),
            np.asarray(line_tok_ptr_l, dtype=np.int32),
            kn4_s,
            int(n_null),
            shuf_seed_u64,
        )
        ns_mu = float(np.mean(null_shuf))
        ns_sd = max(1e-6, float(np.std(null_shuf, ddof=1)))
        delta_shuf = ns_mu - obs_stream_bpc
        z_shuf = delta_shuf / ns_sd
        k_shuf = int(np.sum(null_shuf <= obs_stream_bpc + 1e-12))
        p_shuf = float((k_shuf + 1) / (n_null + 1))
    else:
        obs_stream_bpc = obs_bpc
        delta_shuf = 0.0
        z_shuf = 0.0
        p_shuf = 1.0

    # 3. Unified `char_cov_ge4` (valid len>=4 chars / total decoded chars) + denom/length/type guards
    lex4 = lm.lex_ge4
    lex_all = lm.lex_all
    if word_mode:
        all_w_flat = [w for ln in dec_lines_clean for w in ln if w]
        ge4_toks = [w for w in all_w_flat if len(w) >= 4]
        valid_ge4_toks = [w for w in ge4_toks if w in lex4]
        n_decoded_ge4 = len(ge4_toks)
        uniq_valid_ge4 = len(set(valid_ge4_toks))
        mean_dec_len = float(n_test_chars / max(1, len(all_w_flat)))
        obs_char_cov = float(sum(len(w) for w in valid_ge4_toks) / max(1, n_test_chars))
        tok_hit_ge4 = float(len(valid_ge4_toks) / max(1, n_decoded_ge4))
        obs_all_hit = float(sum(len(w) for w in all_w_flat if w in lex_all) / max(1, n_test_chars))

        best_pw, best_pc = 0, 0
        for ln in dec_lines_clean:
            pw, pc = _longest_valid_phrase([w for w in ln if w], lex_all)
            if pw > best_pw or (pw == best_pw and pc > best_pc):
                best_pw, best_pc = pw, pc

        null_covs = np.empty(n_null, dtype=np.float64)
        for ni in range(n_null):
            trans = str.maketrans(ALPHA_23, "".join(IDX2CHAR[int(x)] for x in perms[ni, :K23]))
            null_covs[ni] = sum(len(w) for w in ge4_toks if w.translate(trans) in lex4) / max(1, n_test_chars)
        seg_first5 = [" ".join(ln) for ln in dec_lines_clean[:5]]
    else:
        stream_lines = ["".join(ln) for ln in dec_lines_clean]
        obs_seg_lines = [lm.viterbi_segment(s) for s in stream_lines]
        all_seg = [w for ln in obs_seg_lines for w in ln if w]
        ge4_seg = [w for w in all_seg if len(w) >= 4]
        valid_ge4_seg = [w for w in ge4_seg if w in lex4]
        n_decoded_ge4 = len(ge4_seg)
        uniq_valid_ge4 = len(set(valid_ge4_seg))
        mean_dec_len = float(n_test_chars / max(1, len(all_seg)))
        obs_char_cov = float(sum(len(w) for w in valid_ge4_seg) / max(1, n_test_chars))
        tok_hit_ge4 = float(len(valid_ge4_seg) / max(1, n_decoded_ge4))
        obs_all_hit = float(sum(len(w) for w in all_seg if w in lex_all) / max(1, n_test_chars))

        best_pw, best_pc = 0, 0
        for ln in obs_seg_lines:
            pw, pc = _longest_valid_phrase(ln, lex_all)
            if pw > best_pw or (pw == best_pw and pc > best_pc):
                best_pw, best_pc = pw, pc

        # Exact Numba Trie Viterbi across all 200 key permutations (~100x faster than Python!)
        trie = get_trie_viterbi_lm(lm)
        flat_c: list[int] = []
        line_ptr_c: list[int] = [0]
        for s in stream_lines:
            for ch in s:
                flat_c.append(CHAR2IDX[ch])
            line_ptr_c.append(len(flat_c))
        null_covs = _eval_viterbi_perm_null_njit(
            np.asarray(flat_c, dtype=np.int32),
            np.asarray(line_ptr_c, dtype=np.int32),
            perms[:, :K23].copy(),
            trie.trie_next,
            trie.trie_wlp,
            trie.trie_is_ge4,
            trie.max_word_len,
            trie.oov_char_logp,
            int(n_test_chars),
        )
        seg_first5 = [" ".join(ln) for ln in obs_seg_lines[:5]]

    nh_mu = float(np.mean(null_covs))
    nh_sd = max(1e-6, float(np.std(null_covs, ddof=1)))
    z_hit = (obs_char_cov - nh_mu) / nh_sd
    k_hit = int(np.sum(null_covs >= obs_char_cov - 1e-12))
    p_hit = float((k_hit + 1) / (n_null + 1))

    # 4. Ground-truth accuracy (synthetic positive controls only)
    gt_char_acc = gt_edit_sim = gt_bg_f1 = gt_tok_acc = float("nan")
    if gt_test_lines is not None:
        m_ch = tot_ch = m_tok = tot_tok = ed_sum = ed_den = tp_bg = pred_bg = true_bg = 0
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
        gt_char_acc = float(m_ch / max(1, tot_ch))
        gt_tok_acc = float(m_tok / max(1, tot_tok))
        gt_edit_sim = float(1.0 - (ed_sum / max(1, ed_den)))
        gt_bg_f1 = float((2.0 * tp_bg) / max(1, pred_bg + true_bg))

    # 5. Verbatim first 5 held-out lines (`line_idx_holdout = 0..4`, zero cherry-picking)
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
        "delta_bpc_perm_p": p_key,
        "heldout_stream_4g_bpc": float(obs_stream_bpc),
        "delta_bpc_cross_boundary_vs_shuffle": float(delta_shuf),
        "delta_bpc_shuffle_z": float(z_shuf),
        "delta_bpc_shuffle_p": p_shuf,
        "char_cov_ge4": obs_char_cov,
        "content_word_hit_rate_ge4": obs_char_cov,  # unified alias
        "tok_hit_rate_ge4": tok_hit_ge4,
        "null_key_hit_rate_mean": float(nh_mu),
        "hit_rate_z_vs_perm_key": float(z_hit),
        "hit_rate_p_vs_perm_key": p_hit,
        "n_decoded_tokens_ge4": int(n_decoded_ge4),
        "uniq_valid_ge4_types": int(uniq_valid_ge4),
        "mean_decoded_len": mean_dec_len,
        "lm_mean_len": lm_mean_len,
        "len_ratio": float(mean_dec_len / max(1e-9, lm_mean_len)),
        "all_lex_hit_rate": obs_all_hit,
        "longest_valid_phrase_words": int(best_pw),
        "longest_valid_phrase_chars": int(best_pc),
        "gt_char_acc": gt_char_acc,
        "gt_norm_edit_sim": gt_edit_sim,
        "gt_bigram_f1": gt_bg_f1,
        "gt_exact_tok_acc": gt_tok_acc,
        "first5_heldout_samples": first5,
    }


def evaluate_detection_gates(
    ev: dict[str, Any],
    *,
    mode: str,
    n_total_tokens: int,
) -> dict[str, bool]:
    """Evaluate symmetric detection/false-positive gates (approved plan decisions)."""
    is_mode_b = mode in {"B2b_v4", "B3_v4"}
    n_test_chars = int(ev.get("n_test_chars", 0))
    if is_mode_b:
        # Mode B Naibbe tokens carry ~1.53 chars/tok: N=6,000 holdout has ~1,830 chars (~90-125 len>=4 words);
        # N_large=15,000 holdout has ~4,600 chars (>= 3,000 -> full 100 denominator guard).
        min_ge4 = MIN_GE4_LARGE if n_test_chars >= 3000 else 40
    else:
        min_ge4 = MIN_GE4_LARGE if n_total_tokens >= 3000 else MIN_GE4_SMALL
    min_uniq = MIN_UNIQ_GE4_LARGE if n_total_tokens >= 3000 else MIN_UNIQ_GE4_SMALL

    n_let = int(ev.get("n_distinct_letters_used", 0))
    n_ge4 = int(ev.get("n_decoded_tokens_ge4", 0))
    uniq_ge4 = int(ev.get("uniq_valid_ge4_types", 0))
    len_ratio = float(ev.get("len_ratio", 0.0))
    cov4 = float(ev.get("char_cov_ge4", 0.0))
    z_key = float(ev.get("delta_bpc_perm_z", 0.0))
    z_hit = float(ev.get("hit_rate_z_vs_perm_key", 0.0))
    z_shf = float(ev.get("delta_bpc_shuffle_z", 0.0))
    d_shf = float(ev.get("delta_bpc_cross_boundary_vs_shuffle", 0.0))

    finite_ok = all(math.isfinite(x) for x in (cov4, z_key, z_hit, z_shf, d_shf, len_ratio))
    if not finite_ok:
        return {
            "passes_word_mode_hardened": False,
            "passes_guard_c_3metric": False,
            "passes_primary_detection_gate": False,
        }

    # Mode A Word-Mode Hardened Gate (approved): cures S4 shrinkage + S6 memorization while preserving S1/S2 power
    word_hardened = bool(
        (n_let >= MIN_DISTINCT_LETTERS)
        and (n_ge4 >= min_ge4)
        and (len_ratio >= LEN_RATIO_GATE)
        and (uniq_ge4 >= min_uniq)
        and (z_key >= Z_GATE)
        and (cov4 >= CHAR_COV_GE4_GATE)
        and (z_hit >= Z_GATE)
    )

    # Full 3-Metric Guard C (primary for Mode B; logged side-by-side for Mode A)
    if is_mode_b:
        guard_c_3 = bool(
            (n_let >= MIN_DISTINCT_LETTERS)
            and (n_ge4 >= min_ge4)
            and (z_key >= Z_GATE)
            and (z_shf >= Z_GATE)
            and (d_shf >= MODEB_MIN_DSHF)
            and (cov4 >= CHAR_COV_GE4_GATE)
            and (z_hit >= Z_GATE)
        )
    else:
        guard_c_3 = bool(word_hardened and (z_shf >= Z_GATE))

    primary = guard_c_3 if is_mode_b else word_hardened
    return {
        "passes_word_mode_hardened": word_hardened,
        "passes_guard_c_3metric": guard_c_3,
        "passes_primary_detection_gate": primary,
    }


def run_solver_v4_on_split(
    corpus: LabeledCorpus,
    tr_c: Sequence[Sequence[str]],
    te_c: Sequence[Sequence[str]],
    tr_g: Sequence[Sequence[str]] | None,
    te_g: Sequence[Sequence[str]] | None,
    lm: DisjointTextLM,
    *,
    mode: str,
    seed: int = 42,
    n_null: int = N_NULL_EVAL,
    mode_b_kwargs: dict[str, Any] | None = None,
    mode_a_kwargs: dict[str, Any] | None = None,
    eval_purity_vs_naibbe: bool = False,
) -> dict[str, Any]:
    """Run solver_v4_turbo on an explicit disjoint (train_lines, test_lines) split."""
    alpha = str(corpus.metadata.get("alphabet", "eva"))
    if mode == "ModeA_mdl_v4":
        kw = dict(mode_a_kwargs or {})
        res = decode_verbose_homophonic_v4(tr_c, te_c, lm, alphabet=alpha, seed=seed, **kw)
    elif mode in {"B2b_v4", "B3_v4"}:
        kw = dict(mode_b_kwargs or {})
        res = decode_naibbe_v4(
            tr_c, te_c, lm, variant=mode, alphabet=alpha, seed=seed,
            eval_purity_vs_naibbe=eval_purity_vs_naibbe, **kw,
        )
    else:
        raise ValueError(f"Unknown Sprint 2 solver mode: {mode}")

    ev = evaluate_decoded_holdout_v4(
        te_c, res["decoded_test_lines"], lm,
        word_mode=bool(res["word_mode"]),
        top1_test_lines=res.get("top1_test_lines"),
        gt_test_lines=te_g,
        n_null=n_null,
        seed=seed,
    )
    gates = evaluate_detection_gates(ev, mode=mode, n_total_tokens=int(corpus.n_tokens))
    ev.update(gates)

    return {
        "corpus_id": corpus.corpus_id,
        "lm_name": lm.name,
        "mode": mode,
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
        "opt_info": res.get("opt_info"),
        "eval": ev,
    }


def run_solver_v4_on_corpus(
    corpus: LabeledCorpus,
    lm: DisjointTextLM,
    *,
    mode: str,
    seed: int = 42,
    n_null: int = N_NULL_EVAL,
    mode_b_kwargs: dict[str, Any] | None = None,
    mode_a_kwargs: dict[str, Any] | None = None,
    eval_purity_vs_naibbe: bool = False,
) -> dict[str, Any]:
    """Unified entry point: strict 80/20 contiguous split -> train solver_v4_turbo -> evaluate held-out."""
    tr_c, te_c, tr_g, te_g = split_train_test_lines(corpus.lines, corpus.gt_line_plaintexts, train_frac=0.80)
    return run_solver_v4_on_split(
        corpus, tr_c, te_c, tr_g, te_g, lm,
        mode=mode, seed=seed, n_null=n_null,
        mode_b_kwargs=mode_b_kwargs, mode_a_kwargs=mode_a_kwargs,
        eval_purity_vs_naibbe=eval_purity_vs_naibbe,
    )


# ---------------------------------------------------------------------------
# 10. Automated Bit-Exact Numba Kernel Parity Suite (< 1e-9 Required)
# ---------------------------------------------------------------------------
def verify_numba_kernel_parity(*, seed: int = 42) -> dict[str, Any]:
    """Verify exact numerical parity (< 1e-9) for all 4 Numba kernels against pure Python/NumPy references."""
    from experiments.e1_calibration.control_texts import load_control_corpus
    from experiments.e4_cryptanalysis.controls_e4 import generate_s3_labeled, load_all_disjoint_lms

    pliny = load_control_corpus("latin_herbal_pliny_nh20").tokens
    lm = load_all_disjoint_lms(include_optional_third=False)["latin_celsus_v"]
    corp = generate_s3_labeled(pliny, n_match=1200, seed=seed, language="Latin", corpus_id="S3_parity")
    tr_c, te_c, _, _ = split_train_test_lines(corp.lines, corp.gt_line_plaintexts, train_frac=0.80)
    ns = load_naibbe_structure()
    tr_p = [[parse_token_known_naibbe(w, ns, allow_compound=True) for w in ln] for ln in tr_c]

    sym_cnt: Counter[tuple[str, str]] = Counter()
    for ln_p in tr_p:
        for ps in ln_p:
            if ps:
                for s in ps[0][0]:
                    sym_cnt[s] += 1
    vocab_s = [s for s, _ in sym_cnt.most_common()]
    sym2id = {s: i for i, s in enumerate(vocab_s)}
    V = len(vocab_s)
    C = np.zeros((V, V), dtype=np.float64)
    u = np.zeros(V, dtype=np.float64)
    seqs: list[list[int]] = []
    for ln_p in tr_p:
        sq: list[int] = []
        for ps in ln_p:
            if not ps:
                if len(sq) >= 2:
                    seqs.append(sq)
                sq = []
                continue
            sq.extend([sym2id[s] for s in ps[0][0] if s in sym2id])
        if sq:
            seqs.append(sq)
            for s in sq:
                u[s] += 1.0
            for i in range(len(sq) - 1):
                C[sq[i], sq[i + 1]] += 1.0
    active = np.argsort(-u)
    active = active[u[active] >= 3].astype(np.int32)
    csr = build_csr_from_dense(C)
    diag_C = np.diag(C).copy()
    zero_v = np.zeros(V, dtype=np.float64)
    zero_k = np.zeros(K23, dtype=np.float64)
    L = lm.log_T_stream.copy()
    pi = lm.pi_23.copy()
    kn4_tbl = get_dense_kn4(lm, word_mode=False)

    # Check 1: Single-chain SA (n_ns=1) vs locked solver_v3._run_sa_homophonic
    m0 = _freq_tier_init(u, pi, np.random.default_rng(seed))
    sa_steps = 8000
    m_np, sc_np = _run_sa_homophonic(
        C, u, zero_v, zero_v, L, zero_k, zero_k, pi, m0, active,
        np.random.default_rng(seed + 11), sa_steps=sa_steps, lam_uni=0.75, bijective=False,
    )
    rng_nb = np.random.default_rng(seed + 11)
    act_w = np.sqrt(np.maximum(u[active], 1.0))
    act_p = act_w / act_w.sum()
    r_type = rng_nb.random(sa_steps)
    r_acc = rng_nb.random(sa_steps)
    r_s1 = rng_nb.choice(active, size=sa_steps, p=act_p).astype(np.int32)
    r_s2 = rng_nb.choice(active, size=sa_steps, p=act_p).astype(np.int32)
    r_a = rng_nb.integers(0, K23, size=sa_steps).astype(np.int32)
    r_b = rng_nb.integers(0, K23, size=sa_steps).astype(np.int32)
    m_nb, sc_nb = _run_sa_single_chain_ns_njit(
        *csr, diag_C, u, np.zeros(V, dtype=np.int32), 1,
        zero_v, zero_v, L, zero_k, zero_k, pi, m0.astype(np.int32), active,
        r_type, r_acc, r_s1, r_s2, r_a, r_b, sa_steps, 0.75, 2.5, 0.02, False,
    )
    sa_diff = float(abs(sc_nb - sc_np))
    sa_exact_m = bool(np.array_equal(m_nb, m_np))

    # Check 2: Per-namespace SymKL (n_ns=3) incremental delta vs full score recomputation
    ns_map = {"U": 0, "P": 1, "S": 2}
    ns_id = np.asarray([ns_map[s[0]] for s in vocab_s], dtype=np.int32)
    m_ns, sc_ns = _run_sa_single_chain_ns_njit(
        *csr, diag_C, u, ns_id, 3,
        zero_v, zero_v, L, zero_k, zero_k, pi, m0.astype(np.int32), active,
        r_type, r_acc, r_s1, r_s2, r_a, r_b, sa_steps, 0.90, 2.5, 0.02, False,
    )
    # Independent NumPy recomputation of exact full score for m_ns
    M_ns = np.zeros((V, K23), dtype=np.float64)
    M_ns[np.arange(V), m_ns] = 1.0
    ll_ref = float(np.sum((C @ M_ns) * L[m_ns]))
    kl_ref = 0.0
    for g in range(3):
        idx_g = np.nonzero(ns_id == g)[0]
        ug = float(u[idx_g].sum())
        if ug > 0.0:
            cg = np.zeros(K23, dtype=np.float64)
            np.add.at(cg, m_ns[idx_g], u[idx_g])
            kl_ref += ug * _sym_kl_nats(cg, pi, ug)
    sc_ns_ref = ll_ref - 0.90 * kl_ref
    ns_diff = float(abs(sc_ns - sc_ns_ref))

    # Check 3: 4-gram KN greedy polish (n_ns=1) vs locked solver_v3.greedy_4gram_polish
    m_p_np, bpc_p_np = greedy_4gram_polish(
        m_nb, active, seqs, kn4_tbl, word_mode=False, bijective=False,
        n_passes=2, uni_counts=u, pi_23=pi, lam_uni_bits=1.20, max_syms=180,
    )
    pol_idx = build_kn4_polish_index(V, active, seqs, word_mode=False, max_syms=180)
    m_p_nb, bpc_p_nb = greedy_4gram_polish_v4(
        m_nb, pol_idx, kn4_tbl, n_ns=1, bijective=False,
        n_passes=2, uni_counts=u, pi_23=pi, lam_uni_bits=1.20,
    )
    pol_diff = float(abs(bpc_p_nb - bpc_p_np))
    pol_exact_m = bool(np.array_equal(m_p_nb, m_p_np))

    # Check 4: Numba Trie Viterbi vs DisjointTextLM.viterbi_segment on 40 random streams
    trie = get_trie_viterbi_lm(lm)
    rng_v = np.random.default_rng(seed + 55)
    test_streams = ["".join(ALPHA_23[i] for i in rng_v.integers(0, 23, size=80)) for _ in range(20)]
    # Add real Latin ground-truth lines too
    assert corp.gt_line_plaintexts is not None
    for gl in corp.gt_line_plaintexts[:20]:
        test_streams.append("".join(gl))
    id_perm = np.arange(23, dtype=np.int32)
    max_vit_diff = 0.0
    for s in test_streams:
        ref_words = lm.viterbi_segment(s)
        ref_ge4_c = sum(len(w) for w in ref_words if w in lm.lex_ge4)
        seq_arr = np.asarray([CHAR2IDX[c] for c in s], dtype=np.int32)
        nb_ge4_c, nb_nw = _viterbi_ge4_chars_single_line_nb(
            seq_arr, id_perm, trie.trie_next, trie.trie_wlp, trie.trie_is_ge4,
            trie.max_word_len, trie.oov_char_logp,
        )
        max_vit_diff = max(max_vit_diff, abs(nb_ge4_c - ref_ge4_c), abs(nb_nw - len(ref_words)))

    all_pass = (sa_diff < 1e-9) and sa_exact_m and (ns_diff < 1e-9) and (pol_diff < 1e-9) and pol_exact_m and (max_vit_diff == 0.0)
    assert all_pass, (
        f"Numba parity failed! sa_diff={sa_diff}, sa_exact={sa_exact_m}, ns_diff={ns_diff}, "
        f"pol_diff={pol_diff}, pol_exact={pol_exact_m}, vit_diff={max_vit_diff}"
    )
    return {
        "sa_single_vs_v3_max_diff": sa_diff,
        "sa_single_exact_map": sa_exact_m,
        "ns3_kl_vs_numpy_full_diff": ns_diff,
        "polish_4g_vs_v3_max_diff": pol_diff,
        "polish_4g_exact_map": pol_exact_m,
        "trie_viterbi_vs_python_max_diff": max_vit_diff,
        "all_parity_checks_pass": all_pass,
    }
