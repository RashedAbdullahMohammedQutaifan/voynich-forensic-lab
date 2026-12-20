"""Generalized K-Alphabet Numba Cryptanalytic Engine (`solver_k_alpha.py` — Hunter Sprint 4).

Strictly isolated under `experiments/hunter_sprints/sprint4_showdown/`.
Generalizes Sprint 2's locked `solver_v4_turbo.py` (`ModeA_mdl_v4` and `B3_v4`) from hardcoded
`K = 23` (`ALPHA_23`) to arbitrary alphabet size `K <= 32` (`K=28` lossless Classical Arabic,
`K=22` lossless Medieval Hebrew, `K=23` Turkish ASCII, `K=23` Latin/Italian/German), while
recording BOTH `char_cov_ge4` (primary symmetric gate) AND `char_cov_ge3` (abjad sensitivity guard).

Includes mandatory `verify_k_alpha_parity()` proving exact numerical parity (`max|diff| < 1e-9`)
against locked `solver_v4_turbo.py` at `K = 23` before any experiment executes.
"""

from __future__ import annotations

import math
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment

from experiments.e1_calibration.control_texts import wrap_tokens_into_lines
from experiments.e1_calibration.schemes import _VERBOSE_CHUNKS_POOL
from experiments.e2_decisive_controls.common import tokenize_glyphs
from experiments.e4_cryptanalysis.controls_e4 import (
    ALPHA_23,
    FastCharKneserNey,
    LabeledCorpus,
    split_train_test_lines,
)
from experiments.e4_cryptanalysis.solver_v3 import (
    _levenshtein,
    _longest_valid_phrase,
    _pack_symbol_sequences_for_kn4,
    _sym_kl_nats,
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
from experiments.hunter_sprints.sprint2_fast_e5.solver_v4_turbo import (
    _build_word_counts_glyphs,
    _fit_blind_ups_em_v4,
    _fit_unigram_lm_chunks_glyphs,
    _rng_randint,
    _rng_uniform01,
    _sample_from_cdf,
    _viterbi_segment_glyphs,
    build_csr_from_dense,
    build_kn4_polish_index,
    evaluate_detection_gates,
    spectral_cluster_namespaces,
)


# ---------------------------------------------------------------------------
# 1. Generalized K-Alphabet Disjoint Text LM, Dense KN4 Table, & Flat Trie
# ---------------------------------------------------------------------------
@dataclass
class GeneralDisjointTextLM:
    name: str
    language: str
    alphabet: str
    K: int
    char2idx: dict[str, int]
    idx2char: tuple[str, ...]
    bos_idx: int
    eos_idx: int
    source_sha256: str
    n_tokens: int
    n_chars: int
    pi_k: np.ndarray            # (K,)
    log_T_word: np.ndarray      # (K+2, K+2)
    log_T_stream: np.ndarray    # (K, K)
    T_word: np.ndarray          # (K+2, K+2)
    T_stream: np.ndarray        # (K, K)
    kn4_word: FastCharKneserNey
    kn4_stream: FastCharKneserNey
    lex_all: frozenset[str]
    lex_ge4: frozenset[str]
    lex_ge3: frozenset[str]
    word_logp: dict[str, float]
    max_word_len: int
    oov_char_logp: float

    def viterbi_segment(self, stream: str) -> list[str]:
        n = len(stream)
        if n == 0:
            return []
        dp = np.full(n + 1, -1e18, dtype=np.float64)
        bt = np.zeros(n + 1, dtype=np.int32)
        dp[0] = 0.0
        wlp = self.word_logp
        max_l = min(self.max_word_len, 18)
        oov_p = self.oov_char_logp
        for i in range(n):
            base = dp[i]
            c_oov = base + oov_p
            if c_oov > dp[i + 1]:
                dp[i + 1] = c_oov
                bt[i + 1] = i
            lim = min(n, i + max_l)
            for j in range(i + 1, lim + 1):
                sub = stream[i:j]
                lp = wlp.get(sub)
                if lp is not None:
                    cand = base + lp
                    if cand > dp[j]:
                        dp[j] = cand
                        bt[j] = i
        words: list[str] = []
        cur = n
        while cur > 0:
            prev = int(bt[cur])
            words.append(stream[prev:cur])
            cur = prev
        words.reverse()
        return words


def build_general_disjoint_lm(
    tokens: Sequence[str],
    *,
    alphabet: str,
    name: str,
    language: str,
    source_sha256: str = "",
) -> GeneralDisjointTextLM:
    K = len(alphabet)
    c2i = {ch: i for i, ch in enumerate(alphabet)}
    i2c = tuple(alphabet)
    bos_idx = K
    eos_idx = K + 1

    norm_words = [w for raw in tokens if (w := "".join(c for c in raw if c in c2i))]
    stream = "".join(norm_words)

    uni = np.full(K, 0.5, dtype=np.float64)
    for ch in stream:
        uni[c2i[ch]] += 1.0
    pi_k = uni / uni.sum()

    cw = np.full((K + 2, K + 2), 0.25, dtype=np.float64)
    cw[:, bos_idx] = 1e-6
    cw[eos_idx, :] = 1e-6
    for w in norm_words:
        prev = bos_idx
        for ch in w:
            ci = c2i[ch]
            cw[prev, ci] += 1.0
            prev = ci
        cw[prev, eos_idx] += 1.0
    T_word = cw / cw.sum(axis=1, keepdims=True)
    log_T_word = np.log(np.maximum(T_word, 1e-12))

    cs = np.full((K, K), 0.25, dtype=np.float64)
    if len(stream) >= 2:
        arr = np.fromiter((c2i[c] for c in stream), dtype=np.int32, count=len(stream))
        np.add.at(cs, (arr[:-1], arr[1:]), 1.0)
    T_stream = cs / cs.sum(axis=1, keepdims=True)
    log_T_stream = np.log(np.maximum(T_stream, 1e-12))

    kn4_w = FastCharKneserNey(order=4, discount=0.75).fit_words(norm_words)
    kn4_s = FastCharKneserNey(order=4, discount=0.75).fit_stream(stream)

    w_counts = Counter(norm_words)
    tot_w = float(sum(w_counts.values()))
    top1 = {w for w, c in w_counts.items() if len(w) == 1 and c >= 10}
    lex_all = frozenset(w for w in w_counts if len(w) >= 2 or w in top1)
    lex_ge4 = frozenset(w for w in w_counts if len(w) >= 4)
    lex_ge3 = frozenset(w for w in w_counts if len(w) >= 3)
    word_logp = {w: math.log(w_counts[w] / (tot_w + 50.0)) for w in lex_all}
    oov_char_logp = math.log(1.0 / (tot_w * 4.0)) - 2.0

    return GeneralDisjointTextLM(
        name=name,
        language=language,
        alphabet=alphabet,
        K=K,
        char2idx=c2i,
        idx2char=i2c,
        bos_idx=bos_idx,
        eos_idx=eos_idx,
        source_sha256=source_sha256,
        n_tokens=len(norm_words),
        n_chars=len(stream),
        pi_k=pi_k,
        log_T_word=log_T_word,
        log_T_stream=log_T_stream,
        T_word=T_word,
        T_stream=T_stream,
        kn4_word=kn4_w,
        kn4_stream=kn4_s,
        lex_all=lex_all,
        lex_ge4=lex_ge4,
        lex_ge3=lex_ge3,
        word_logp=word_logp,
        max_word_len=max((len(w) for w in lex_all), default=12),
        oov_char_logp=oov_char_logp,
    )


_DENSE_KN4_K_CACHE: dict[tuple[str, str], np.ndarray] = {}


def get_dense_kn4_k(lm: GeneralDisjointTextLM, *, word_mode: bool) -> np.ndarray:
    key = (lm.name, "word" if word_mode else "stream")
    tbl = _DENSE_KN4_K_CACHE.get(key)
    if tbl is not None:
        return tbl
    kn4 = lm.kn4_word if word_mode else lm.kn4_stream
    K = lm.K
    S = K + 2 if word_mode else K + 1
    c2i = dict(lm.char2idx)
    c2i["^"] = K
    if word_mode:
        c2i["$"] = K + 1
    d = float(kn4.discount)

    p1 = np.full(S, 0.1 / (kn4.total_bi + 0.1 * kn4.alpha_size), dtype=np.float64)
    for ch, cnt in kn4.cont.items():
        if ch in c2i:
            p1[c2i[ch]] = (cnt + 0.1) / (kn4.total_bi + 0.1 * kn4.alpha_size)

    p2 = np.broadcast_to(p1[None, :], (S, S)).copy()
    for ctx, row in kn4.counts[2].items():
        if len(ctx) != 1 or ctx not in c2i:
            continue
        i2 = c2i[ctx]
        tot = kn4.totals[2][ctx]
        if tot <= 0:
            continue
        p2[i2] = ((d * len(row)) / tot) * p1
        for ch, c in row.items():
            if ch in c2i and c > 0:
                p2[i2, c2i[ch]] += max(c - d, 0.0) / tot

    p3 = np.broadcast_to(p2[None, :, :], (S, S, S)).copy()
    for ctx, row in kn4.counts[3].items():
        if len(ctx) != 2 or ctx[0] not in c2i or ctx[1] not in c2i:
            continue
        i1, i2 = c2i[ctx[0]], c2i[ctx[1]]
        tot = kn4.totals[3][ctx]
        if tot <= 0:
            continue
        p3[i1, i2] = ((d * len(row)) / tot) * p2[i2]
        for ch, c in row.items():
            if ch in c2i and c > 0:
                p3[i1, i2, c2i[ch]] += max(c - d, 0.0) / tot

    p4 = np.broadcast_to(p3[None, :, :, :], (S, S, S, S)).copy()
    for ctx, row in kn4.counts[4].items():
        if len(ctx) != 3 or ctx[0] not in c2i or ctx[1] not in c2i or ctx[2] not in c2i:
            continue
        i0, i1, i2 = c2i[ctx[0]], c2i[ctx[1]], c2i[ctx[2]]
        tot = kn4.totals[4][ctx]
        if tot <= 0:
            continue
        p4[i0, i1, i2] = ((d * len(row)) / tot) * p3[i1, i2]
        for ch, c in row.items():
            if ch in c2i and c > 0:
                p4[i0, i1, i2, c2i[ch]] += max(c - d, 0.0) / tot

    tbl = np.log2(np.maximum(p4, 1e-12)).astype(np.float32)
    _DENSE_KN4_K_CACHE[key] = tbl
    return tbl


@dataclass
class TrieViterbiK:
    trie_next: np.ndarray     # (n_nodes, K) int32
    trie_wlp: np.ndarray      # (n_nodes,) float64
    trie_is_ge4: np.ndarray   # (n_nodes,) int8
    trie_is_ge3: np.ndarray   # (n_nodes,) int8
    max_word_len: int
    oov_char_logp: float


_TRIE_K_CACHE: dict[str, TrieViterbiK] = {}


def get_trie_viterbi_k(lm: GeneralDisjointTextLM) -> TrieViterbiK:
    cached = _TRIE_K_CACHE.get(lm.name)
    if cached is not None:
        return cached
    K = lm.K
    next_rows: list[list[int]] = [[-1] * K]
    wlp_list: list[float] = [-1e18]
    ge4_list: list[int] = [0]
    ge3_list: list[int] = [0]
    for w, lp in lm.word_logp.items():
        if len(w) > 18:
            continue
        node = 0
        ok = True
        for ch in w:
            ci = lm.char2idx.get(ch)
            if ci is None:
                ok = False
                break
            nxt = next_rows[node][ci]
            if nxt == -1:
                nxt = len(next_rows)
                next_rows[node][ci] = nxt
                next_rows.append([-1] * K)
                wlp_list.append(-1e18)
                ge4_list.append(0)
                ge3_list.append(0)
            node = nxt
        if ok:
            wlp_list[node] = float(lp)
            ge4_list[node] = 1 if len(w) >= 4 else 0
            ge3_list[node] = 1 if len(w) >= 3 else 0
    tv = TrieViterbiK(
        trie_next=np.asarray(next_rows, dtype=np.int32),
        trie_wlp=np.asarray(wlp_list, dtype=np.float64),
        trie_is_ge4=np.asarray(ge4_list, dtype=np.int8),
        trie_is_ge3=np.asarray(ge3_list, dtype=np.int8),
        max_word_len=min(lm.max_word_len, 18),
        oov_char_logp=float(lm.oov_char_logp),
    )
    _TRIE_K_CACHE[lm.name] = tv
    return tv


def score_bpc_packed_k(
    m: np.ndarray,
    packed: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    kn4_tbl: np.ndarray,
    K: int,
) -> float:
    a0, a1, a2, a3, n_arr = packed
    n = int(n_arr[0])
    if n == 0:
        return 10.0
    V = len(m)
    ext = np.empty(V + 2, dtype=np.int32)
    ext[:V] = m
    ext[V] = K          # indexed by -2 (SYM_PAD)
    ext[V + 1] = K + 1  # indexed by -1 (SYM_EOS)
    return float(-np.sum(kn4_tbl[ext[a0], ext[a1], ext[a2], ext[a3]], dtype=np.float64) / n)


# ---------------------------------------------------------------------------
# 2. K-Parameterized Numba @njit(nogil=True, cache=True) Kernels
# ---------------------------------------------------------------------------
@njit(nogil=True, cache=True)
def _sym_kl_ns_total_k_nb(
    cnt_let_ns: np.ndarray,
    u_tot_ns: np.ndarray,
    pi_tgt: np.ndarray,
    log_pi: np.ndarray,
    n_ns: int,
    K: int,
) -> float:
    tot = 0.0
    kf = float(K)
    for g in range(n_ns):
        ug = u_tot_ns[g]
        if ug <= 0.0:
            continue
        denom_q = ug + kf
        acc = 0.0
        for a in range(K):
            q = (cnt_let_ns[g, a] + 1.0) / denom_q
            if q < 1e-12:
                q = 1e-12
            acc += (q - pi_tgt[a]) * (math.log(q) - log_pi[a])
        tot += ug * acc
    return tot


@njit(nogil=True, cache=True)
def _full_score_ns_k_nb(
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
    K: int,
) -> float:
    V = len(m)
    ll = 0.0
    for s in range(V):
        ms = m[s]
        for b in range(K):
            ll += A[s, b] * L[ms, b]
        ll += c_bos[s] * l_bos[ms] + c_eos[s] * l_eos[ms]
    if lam_uni > 0.0:
        ll -= lam_uni * _sym_kl_ns_total_k_nb(cnt_let_ns, u_tot_ns, pi_tgt, log_pi, n_ns, K)
    return ll


@njit(nogil=True, cache=True)
def _delta_reassign_ll_k_nb(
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
    K: int,
) -> float:
    d_out = 0.0
    d_in = 0.0
    for k in range(K):
        d_out += A[s, k] * (L[a_new, k] - L[a_old, k])
        d_in += B[s, k] * (L[k, a_new] - L[k, a_old])
    cs = diag_C[s]
    d_self = 0.0
    if cs != 0.0:
        d_self = cs * (L[a_new, a_new] - L[a_new, a_old] - L[a_old, a_new] + L[a_old, a_old])
    d_be = c_bos[s] * (l_bos[a_new] - l_bos[a_old]) + c_eos[s] * (l_eos[a_new] - l_eos[a_old])
    return d_out + d_in + d_self + d_be


@njit(nogil=True, cache=True)
def _delta_kl_ns_k_nb(
    us: float,
    g: int,
    a_old: int,
    a_new: int,
    cnt_let_ns: np.ndarray,
    u_tot_ns: np.ndarray,
    pi_tgt: np.ndarray,
    log_pi: np.ndarray,
    lam_uni: float,
    K: int,
) -> float:
    if lam_uni <= 0.0 or us == 0.0:
        return 0.0
    ug = u_tot_ns[g]
    if ug <= 0.0:
        return 0.0
    denom_q = ug + float(K)
    qo = (cnt_let_ns[g, a_old] + 1.0) / denom_q
    qn = (cnt_let_ns[g, a_new] + 1.0) / denom_q
    qo2 = (cnt_let_ns[g, a_old] - us + 1.0) / denom_q
    qn2 = (cnt_let_ns[g, a_new] + us + 1.0) / denom_q
    if qo < 1e-12:
        qo = 1e-12
    if qn < 1e-12:
        qn = 1e-12
    if qo2 < 1e-12:
        qo2 = 1e-12
    if qn2 < 1e-12:
        qn2 = 1e-12
    old_t = (qo - pi_tgt[a_old]) * (math.log(qo) - log_pi[a_old]) + (qo2 - qo2)
    old_t += (qn - pi_tgt[a_new]) * (math.log(qn) - log_pi[a_new])
    new_t = (qo2 - pi_tgt[a_old]) * (math.log(qo2) - log_pi[a_old]) + (qn2 - pi_tgt[a_new]) * (math.log(qn2) - log_pi[a_new])
    return -lam_uni * ug * (new_t - old_t)


@njit(nogil=True, cache=True)
def _apply_reassign_k_nb(
    s: int,
    a_old: int,
    a_new: int,
    m: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    cnt_let_ns: np.ndarray,
    u: np.ndarray,
    ns_id: np.ndarray,
    out_ptr: np.ndarray,
    out_idx: np.ndarray,
    out_val: np.ndarray,
    in_ptr: np.ndarray,
    in_idx: np.ndarray,
    in_val: np.ndarray,
) -> None:
    m[s] = a_new
    us = u[s]
    g = ns_id[s]
    cnt_let_ns[g, a_old] -= us
    cnt_let_ns[g, a_new] += us
    for p in range(in_ptr[s], in_ptr[s + 1]):
        i = in_idx[p]
        val = in_val[p]
        A[i, a_old] -= val
        A[i, a_new] += val
    for p in range(out_ptr[s], out_ptr[s + 1]):
        j = out_idx[p]
        val = out_val[p]
        B[j, a_old] -= val
        B[j, a_new] += val


@njit(nogil=True, cache=True)
def _greedy_coord_ascent_ns_k_nb(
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
    K: int,
) -> float:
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
    ll_vec = np.empty(K, dtype=np.float64)
    kf = float(K)
    for _pass in range(n_passes):
        imp = False
        for idx_i in range(len(active_syms)):
            s = active_syms[idx_i]
            g = ns_id[s]
            a_old = m[s]
            us = u[s]
            cs = diag_C[s]
            ug = u_tot_ns[g]
            denom_q = ug + kf
            for c in range(K):
                d_o = 0.0
                d_i = 0.0
                for k in range(K):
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
            for c in range(1, K):
                if ll_vec[c] > best_v:
                    best_v = ll_vec[c]
                    a_new = c
            if a_new != a_old and ll_vec[a_new] > ll_vec[a_old] + 1e-6:
                _apply_reassign_k_nb(s, a_old, a_new, m, A, B, cnt_let_ns, u, ns_id, out_ptr, out_idx, out_val, in_ptr, in_idx, in_val)
                imp = True
        if not imp:
            break
    return _full_score_ns_k_nb(A, m, c_bos, c_eos, L, l_bos, l_eos, cnt_let_ns, u_tot_ns, pi_tgt, log_pi, n_ns, lam_uni, K)


@njit(nogil=True, cache=True)
def _run_sa_single_chain_ns_k_njit(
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
    K: int,
) -> tuple[np.ndarray, float]:
    V = len(u)
    m = m_init.copy()
    if len(active_syms) < 2:
        return m, 0.0
    A = np.zeros((V, K), dtype=np.float64)
    B = np.zeros((V, K), dtype=np.float64)
    for i in range(V):
        mi = m[i]
        for p in range(out_ptr[i], out_ptr[i + 1]):
            j = out_idx[p]
            val = out_val[p]
            A[i, m[j]] += val
            B[j, mi] += val
    cnt_let_ns = np.zeros((n_ns, K), dtype=np.float64)
    u_tot_ns = np.zeros(n_ns, dtype=np.float64)
    for s in range(V):
        g = ns_id[s]
        cnt_let_ns[g, m[s]] += u[s]
        u_tot_ns[g] += u[s]
    if n_ns == 1 and u_tot_ns[0] < 1.0:
        u_tot_ns[0] = 1.0
    log_pi = np.empty(K, dtype=np.float64)
    for a in range(K):
        pv = pi_tgt[a]
        log_pi[a] = math.log(pv if pv > 1e-12 else 1e-12)

    cur_sc = _full_score_ns_k_nb(A, m, c_bos, c_eos, L, l_bos, l_eos, cnt_let_ns, u_tot_ns, pi_tgt, log_pi, n_ns, lam_uni, K)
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
    kf = float(K)

    for step in range(sa_steps):
        temp = t_start * math.exp(cool * step)
        if bijective:
            s1, s2 = r_s1[step], r_s2[step]
            if s1 == s2:
                continue
            a1, a2 = m[s1], m[s2]
            if a1 == a2:
                continue
            d1 = _delta_reassign_ll_k_nb(s1, a1, a2, A, B, diag_C, c_bos, c_eos, L, l_bos, l_eos, K)
            _apply_reassign_k_nb(s1, a1, a2, m, A, B, cnt_let_ns, u, ns_id, out_ptr, out_idx, out_val, in_ptr, in_idx, in_val)
            d2 = _delta_reassign_ll_k_nb(s2, a2, a1, A, B, diag_C, c_bos, c_eos, L, l_bos, l_eos, K)
            d = d1 + d2
            ra = r_acc[step]
            if ra < 1e-300:
                ra = 1e-300
            if d >= 0.0 or (temp > 1e-6 and math.log(ra) * temp < d):
                _apply_reassign_k_nb(s2, a2, a1, m, A, B, cnt_let_ns, u, ns_id, out_ptr, out_idx, out_val, in_ptr, in_idx, in_val)
                cur_sc += d
                if cur_sc > best_sc:
                    best_sc = cur_sc
                    for k_i in range(V):
                        best_m[k_i] = m[k_i]
            else:
                _apply_reassign_k_nb(s1, a2, a1, m, A, B, cnt_let_ns, u, ns_id, out_ptr, out_idx, out_val, in_ptr, in_idx, in_val)
            continue

        rt = r_type[step]
        if rt < 0.72:
            s = r_s1[step]
            a_old = m[s]
            a_new = r_a[step]
            if a_new == a_old:
                continue
            d = (
                _delta_reassign_ll_k_nb(s, a_old, a_new, A, B, diag_C, c_bos, c_eos, L, l_bos, l_eos, K)
                + _delta_kl_ns_k_nb(u[s], ns_id[s], a_old, a_new, cnt_let_ns, u_tot_ns, pi_tgt, log_pi, lam_uni, K)
            )
            ra = r_acc[step]
            if ra < 1e-300:
                ra = 1e-300
            if d >= 0.0 or (temp > 1e-6 and math.log(ra) * temp < d):
                _apply_reassign_k_nb(s, a_old, a_new, m, A, B, cnt_let_ns, u, ns_id, out_ptr, out_idx, out_val, in_ptr, in_idx, in_val)
                cur_sc += d
                if cur_sc > best_sc:
                    best_sc = cur_sc
                    for k_i in range(V):
                        best_m[k_i] = m[k_i]
        elif rt < 0.96 or V > 520:
            s1, s2 = r_s1[step], r_s2[step]
            if s1 == s2:
                continue
            a1, a2 = m[s1], m[s2]
            if a1 == a2:
                continue
            d1 = (
                _delta_reassign_ll_k_nb(s1, a1, a2, A, B, diag_C, c_bos, c_eos, L, l_bos, l_eos, K)
                + _delta_kl_ns_k_nb(u[s1], ns_id[s1], a1, a2, cnt_let_ns, u_tot_ns, pi_tgt, log_pi, lam_uni, K)
            )
            _apply_reassign_k_nb(s1, a1, a2, m, A, B, cnt_let_ns, u, ns_id, out_ptr, out_idx, out_val, in_ptr, in_idx, in_val)
            d2 = (
                _delta_reassign_ll_k_nb(s2, a2, a1, A, B, diag_C, c_bos, c_eos, L, l_bos, l_eos, K)
                + _delta_kl_ns_k_nb(u[s2], ns_id[s2], a2, a1, cnt_let_ns, u_tot_ns, pi_tgt, log_pi, lam_uni, K)
            )
            d = d1 + d2
            ra = r_acc[step]
            if ra < 1e-300:
                ra = 1e-300
            if d >= 0.0 or (temp > 1e-6 and math.log(ra) * temp < d):
                _apply_reassign_k_nb(s2, a2, a1, m, A, B, cnt_let_ns, u, ns_id, out_ptr, out_idx, out_val, in_ptr, in_idx, in_val)
                cur_sc += d
                if cur_sc > best_sc:
                    best_sc = cur_sc
                    for k_i in range(V):
                        best_m[k_i] = m[k_i]
            else:
                _apply_reassign_k_nb(s1, a2, a1, m, A, B, cnt_let_ns, u, ns_id, out_ptr, out_idx, out_val, in_ptr, in_idx, in_val)
        else:
            a, b = r_a[step], r_b[step]
            if a == b:
                continue
            n_sa = n_sb = 0
            for idx_i in range(len(active_syms)):
                sym = active_syms[idx_i]
                ms = m[sym]
                if ms == a:
                    sa_buf[n_sa] = sym; n_sa += 1
                elif ms == b:
                    sb_buf[n_sb] = sym; n_sb += 1
            if n_sa == 0 and n_sb == 0:
                continue
            for k_i in range(V):
                m_new_buf[k_i] = m[k_i]
            for k_i in range(n_sa):
                sym = sa_buf[k_i]; m_new_buf[sym] = b; touched[sym] = 1
            for k_i in range(n_sb):
                sym = sb_buf[k_i]; m_new_buf[sym] = a; touched[sym] = 1
            for g in range(n_ns):
                du_a_ns[g] = 0.0; du_b_ns[g] = 0.0
            d_ll = d_be = 0.0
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
                pa_v, lpa = pi_tgt[a], log_pi[a]
                pb_v, lpb = pi_tgt[b], log_pi[b]
                for g in range(n_ns):
                    ug = u_tot_ns[g]
                    if ug <= 0.0 or (du_a_ns[g] == 0.0 and du_b_ns[g] == 0.0):
                        continue
                    denom_q = ug + kf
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
                        i = in_idx[p]; v = in_val[p]; A[i, a] -= v; A[i, b] += v
                    for p in range(out_ptr[sym], out_ptr[sym + 1]):
                        j = out_idx[p]; v = out_val[p]; B[j, a] -= v; B[j, b] += v
                    m[sym] = b
                for k_i in range(n_sb):
                    sym = sb_buf[k_i]
                    for p in range(in_ptr[sym], in_ptr[sym + 1]):
                        i = in_idx[p]; v = in_val[p]; A[i, b] -= v; A[i, a] += v
                    for p in range(out_ptr[sym], out_ptr[sym + 1]):
                        j = out_idx[p]; v = out_val[p]; B[j, b] -= v; B[j, a] += v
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
        best_sc = _greedy_coord_ascent_ns_k_nb(
            m, A, B, cnt_let_ns, u_tot_ns, ns_id, n_ns, active_syms,
            diag_C, u, c_bos, c_eos, L, l_bos, l_eos, pi_tgt, log_pi,
            out_ptr, out_idx, out_val, in_ptr, in_idx, in_val, lam_uni, 3, K,
        )
        for k_i in range(V):
            best_m[k_i] = m[k_i]

    return best_m, best_sc


@njit(nogil=True, cache=True)
def _run_pt_sa_ns_k_njit(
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
    m_inits: np.ndarray,
    active_syms: np.ndarray,
    act_cdf: np.ndarray,
    temps: np.ndarray,
    steps_per_chain: int,
    swap_interval: int,
    lam_uni: float,
    seed_u64: np.uint64,
    K: int,
) -> tuple[np.ndarray, float, int]:
    R = m_inits.shape[0]
    V = m_inits.shape[1]
    n_act = len(active_syms)
    log_pi = np.log(np.maximum(pi_tgt, 1e-12))

    ms = m_inits.copy()
    As = np.zeros((R, V, K), dtype=np.float64)
    Bs = np.zeros((R, V, K), dtype=np.float64)
    cnts = np.zeros((R, n_ns, K), dtype=np.float64)
    u_tot_ns = np.zeros(n_ns, dtype=np.float64)
    for s in range(V):
        u_tot_ns[ns_id[s]] += u[s]

    scores = np.empty(R, dtype=np.float64)
    for c in range(R):
        for s in range(V):
            msc = ms[c, s]
            cnts[c, ns_id[s], msc] += u[s]
            for p in range(out_ptr[s], out_ptr[s + 1]):
                j = out_idx[p]
                val = out_val[p]
                As[c, s, ms[c, j]] += val
                Bs[c, j, msc] += val
        scores[c] = _full_score_ns_k_nb(
            As[c], ms[c], c_bos, c_eos, L, l_bos, l_eos, cnts[c], u_tot_ns, pi_tgt, log_pi, n_ns, lam_uni, K
        )

    best_c = 0
    for c in range(1, R):
        if scores[c] > scores[best_c]:
            best_c = c
    best_score = scores[best_c]
    best_m = ms[best_c].copy()
    if n_act < 2:
        return best_m, best_score, 0

    chain_at_slot = np.arange(R, dtype=np.int32)
    rng_st = seed_u64 if seed_u64 != np.uint64(0) else np.uint64(0x9E3779B97F4A7C15)
    n_swaps_acc = 0

    for step in range(steps_per_chain):
        for slot in range(R):
            c = chain_at_slot[slot]
            temp = temps[slot]
            rng_st, rt = _rng_uniform01(rng_st)
            if rt < 0.25:
                rng_st, u1 = _rng_uniform01(rng_st)
                rng_st, u2 = _rng_uniform01(rng_st)
                s1 = active_syms[_sample_from_cdf(act_cdf, u1)]
                s2 = active_syms[_sample_from_cdf(act_cdf, u2)]
                if s1 == s2:
                    continue
                a1 = ms[c, s1]
                a2 = ms[c, s2]
                if a1 == a2:
                    continue
                d1 = _delta_reassign_ll_k_nb(s1, a1, a2, As[c], Bs[c], diag_C, c_bos, c_eos, L, l_bos, l_eos, K)
                d1 += _delta_kl_ns_k_nb(u[s1], ns_id[s1], a1, a2, cnts[c], u_tot_ns, pi_tgt, log_pi, lam_uni, K)
                _apply_reassign_k_nb(s1, a1, a2, ms[c], As[c], Bs[c], cnts[c], u, ns_id, out_ptr, out_idx, out_val, in_ptr, in_idx, in_val)
                d2 = _delta_reassign_ll_k_nb(s2, a2, a1, As[c], Bs[c], diag_C, c_bos, c_eos, L, l_bos, l_eos, K)
                d2 += _delta_kl_ns_k_nb(u[s2], ns_id[s2], a2, a1, cnts[c], u_tot_ns, pi_tgt, log_pi, lam_uni, K)
                delta = d1 + d2
                rng_st, racc = _rng_uniform01(rng_st)
                if delta >= 0.0 or (temp > 1e-9 and racc < math.exp(delta / temp)):
                    _apply_reassign_k_nb(s2, a2, a1, ms[c], As[c], Bs[c], cnts[c], u, ns_id, out_ptr, out_idx, out_val, in_ptr, in_idx, in_val)
                    scores[c] += delta
                    if scores[c] > best_score:
                        best_score = scores[c]
                        best_m = ms[c].copy()
                else:
                    _apply_reassign_k_nb(s1, a2, a1, ms[c], As[c], Bs[c], cnts[c], u, ns_id, out_ptr, out_idx, out_val, in_ptr, in_idx, in_val)
            elif rt < 0.88:
                rng_st, u1 = _rng_uniform01(rng_st)
                s = active_syms[_sample_from_cdf(act_cdf, u1)]
                a_old = ms[c, s]
                rng_st, a_new = _rng_randint(rng_st, K)
                if a_new == a_old:
                    continue
                delta = _delta_reassign_ll_k_nb(s, a_old, a_new, As[c], Bs[c], diag_C, c_bos, c_eos, L, l_bos, l_eos, K)
                delta += _delta_kl_ns_k_nb(u[s], ns_id[s], a_old, a_new, cnts[c], u_tot_ns, pi_tgt, log_pi, lam_uni, K)
                rng_st, racc = _rng_uniform01(rng_st)
                if delta >= 0.0 or (temp > 1e-9 and racc < math.exp(delta / temp)):
                    _apply_reassign_k_nb(s, a_old, a_new, ms[c], As[c], Bs[c], cnts[c], u, ns_id, out_ptr, out_idx, out_val, in_ptr, in_idx, in_val)
                    scores[c] += delta
                    if scores[c] > best_score:
                        best_score = scores[c]
                        best_m = ms[c].copy()
            else:
                rng_st, a1 = _rng_randint(rng_st, K)
                rng_st, a2 = _rng_randint(rng_st, K)
                if a1 == a2:
                    continue
                tot_d = 0.0
                n_ch = 0
                for idx in range(n_act):
                    sv = active_syms[idx]
                    msv = ms[c, sv]
                    if msv == a1 or msv == a2:
                        n_ch += 1
                        tgt = a2 if msv == a1 else a1
                        d_i = _delta_reassign_ll_k_nb(sv, msv, tgt, As[c], Bs[c], diag_C, c_bos, c_eos, L, l_bos, l_eos, K)
                        d_i += _delta_kl_ns_k_nb(u[sv], ns_id[sv], msv, tgt, cnts[c], u_tot_ns, pi_tgt, log_pi, lam_uni, K)
                        _apply_reassign_k_nb(sv, msv, tgt, ms[c], As[c], Bs[c], cnts[c], u, ns_id, out_ptr, out_idx, out_val, in_ptr, in_idx, in_val)
                        tot_d += d_i
                if n_ch == 0:
                    continue
                rng_st, racc = _rng_uniform01(rng_st)
                if tot_d >= 0.0 or (temp > 1e-9 and racc < math.exp(tot_d / temp)):
                    scores[c] += tot_d
                    if scores[c] > best_score:
                        best_score = scores[c]
                        best_m = ms[c].copy()
                else:
                    for idx in range(n_act - 1, -1, -1):
                        sv = active_syms[idx]
                        msv = ms[c, sv]
                        if msv == a1 or msv == a2:
                            orig = a1 if msv == a2 else a2
                            _apply_reassign_k_nb(sv, msv, orig, ms[c], As[c], Bs[c], cnts[c], u, ns_id, out_ptr, out_idx, out_val, in_ptr, in_idx, in_val)

        if swap_interval > 0 and ((step + 1) % swap_interval == 0):
            parity = ((step + 1) // swap_interval) & 1
            for sl in range(parity, R - 1, 2):
                c1 = chain_at_slot[sl]
                c2 = chain_at_slot[sl + 1]
                inv_diff = (1.0 / temps[sl]) - (1.0 / temps[sl + 1])
                log_alpha = inv_diff * (scores[c2] - scores[c1])
                rng_st, rsw = _rng_uniform01(rng_st)
                if log_alpha >= 0.0 or rsw < math.exp(log_alpha):
                    chain_at_slot[sl] = c2
                    chain_at_slot[sl + 1] = c1
                    n_swaps_acc += 1

    return best_m, best_score, n_swaps_acc


@njit(nogil=True, cache=True)
def _greedy_4gram_polish_k_njit(
    m_init: np.ndarray,
    syms_to_polish: np.ndarray,
    i0: np.ndarray,
    i1: np.ndarray,
    i2: np.ndarray,
    i3: np.ndarray,
    occ_ptr: np.ndarray,
    occ_pos: np.ndarray,
    kn4_tbl: np.ndarray,
    uni_counts: np.ndarray,
    ns_id: np.ndarray,
    n_ns: int,
    pi_tgt: np.ndarray,
    lam_uni_bits: float,
    bijective: bool,
    n_passes: int,
    K: int,
) -> tuple[np.ndarray, float]:
    V = len(m_init)
    n = len(i0)
    if n == 0:
        return m_init.copy(), 99.0
    m = m_init.copy()
    ext = np.empty(V + 2, dtype=np.int32)
    for k in range(V):
        ext[k] = m[k]
    ext[V] = K
    ext[V + 1] = K + 1

    tot_lp = 0.0
    for pos in range(n):
        tot_lp += float(kn4_tbl[ext[i0[pos]], ext[i1[pos]], ext[i2[pos]], ext[i3[pos]]])

    n_u = len(syms_to_polish)
    if bijective:
        seen_mark = np.zeros(n, dtype=np.int32)
        mark_id = 0
        for _p in range(n_passes + 2):
            improved = False
            for ia in range(n_u):
                sa = syms_to_polish[ia]
                pa0, pa1 = occ_ptr[ia], occ_ptr[ia + 1]
                for ib in range(ia + 1, n_u):
                    sb = syms_to_polish[ib]
                    la, lb = m[sa], m[sb]
                    if la == lb:
                        continue
                    pb0, pb1 = occ_ptr[ib], occ_ptr[ib + 1]
                    if pa0 >= pa1 and pb0 >= pb1:
                        continue
                    mark_id += 1
                    old_s = new_s = 0.0
                    for op in range(pa0, pa1):
                        pos = occ_pos[op]; seen_mark[pos] = mark_id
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

    log_pi = np.empty(K, dtype=np.float64)
    for a in range(K):
        pv = pi_tgt[a]
        log_pi[a] = math.log(pv if pv > 1e-12 else 1e-12)
    cnt_let_ns = np.zeros((n_ns, K), dtype=np.float64)
    u_tot_ns = np.zeros(n_ns, dtype=np.float64)
    for s in range(V):
        g = ns_id[s]
        cnt_let_ns[g, m[s]] += uni_counts[s]
        u_tot_ns[g] += uni_counts[s]
    use_kl = lam_uni_bits > 0.0
    cand_raw = np.empty(K, dtype=np.float64)
    kf = float(K)

    for _p in range(n_passes):
        improved = False
        for idx_u in range(n_u):
            s = syms_to_polish[idx_u]
            p_start, p_end = occ_ptr[idx_u], occ_ptr[idx_u + 1]
            if p_start >= p_end:
                continue
            for c in range(K):
                cand_raw[c] = 0.0
            for op in range(p_start, p_end):
                pos = occ_pos[op]
                s0, s1, s2, s3 = i0[pos], i1[pos], i2[pos], i3[pos]
                m0, m1, m2, m3 = (s0 == s), (s1 == s), (s2 == s), (s3 == s)
                x0, x1, x2, x3 = ext[s0], ext[s1], ext[s2], ext[s3]
                for c in range(K):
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
            denom_q = ug + kf
            base_kl_sum = 0.0
            if use_kl and us > 0.0 and ug > 0.0:
                for a in range(K):
                    ca = cnt_let_ns[g, a] - (us if a == old_l else 0.0)
                    qa = (ca + 1.0) / denom_q
                    if qa < 1e-12:
                        qa = 1e-12
                    base_kl_sum += (qa - pi_tgt[a]) * (math.log(qa) - log_pi[a])
            best_l = old_l
            best_val = -1e18
            best_raw = old_raw
            old_obj = old_raw
            for c in range(K):
                val = cand_raw[c]
                if use_kl and us > 0.0 and ug > 0.0:
                    ca0 = cnt_let_ns[g, c] - (us if c == old_l else 0.0)
                    ca1 = ca0 + us
                    q0 = (ca0 + 1.0) / denom_q
                    if q0 < 1e-12:
                        q0 = 1e-12
                    q1 = (ca1 + 1.0) / denom_q
                    if q1 < 1e-12:
                        q1 = 1e-12
                    pa, lpa = pi_tgt[c], log_pi[c]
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
def _eval_perm_key_bpc_k_njit(
    a0: np.ndarray, a1: np.ndarray, a2: np.ndarray, a3: np.ndarray,
    perms: np.ndarray, kn4_tbl: np.ndarray,
) -> np.ndarray:
    n_null = perms.shape[0]
    n_4g = len(a3)
    out = np.empty(n_null, dtype=np.float64)
    inv_n = 1.0 / float(max(1, n_4g))
    for ni in range(n_null):
        p = perms[ni]
        lp = 0.0
        for i in range(n_4g):
            lp += float(kn4_tbl[p[a0[i]], p[a1[i]], p[a2[i]], p[a3[i]]])
        out[ni] = -lp * inv_n
    return out


@njit(nogil=True, cache=True)
def _eval_token_shuffle_bpc_k_njit(
    tok_chars: np.ndarray,
    tok_ptr: np.ndarray,
    line_tok_ptr: np.ndarray,
    kn4_s: np.ndarray,
    n_null: int,
    seed_u64: np.uint64,
    K: int,
) -> tuple[float, np.ndarray]:
    n_lines = len(line_tok_ptr) - 1
    obs_lp = 0.0
    obs_c = 0
    for li in range(n_lines):
        t0, t1 = line_tok_ptr[li], line_tok_ptr[li + 1]
        p0 = p1 = p2 = K
        for ti in range(t0, t1):
            for ci in range(tok_ptr[ti], tok_ptr[ti + 1]):
                ch = tok_chars[ci]
                obs_lp += float(kn4_s[p0, p1, p2, ch])
                p0, p1, p2 = p1, p2, ch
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
            t0, t1 = line_tok_ptr[li], line_tok_ptr[li + 1]
            m_t = t1 - t0
            if m_t < 2:
                continue
            for k in range(m_t):
                ord_buf[k] = t0 + k
            for k in range(m_t - 1, 0, -1):
                rng_st, j = _rng_randint(rng_st, k + 1)
                tmp = ord_buf[k]; ord_buf[k] = ord_buf[j]; ord_buf[j] = tmp
            p0 = p1 = p2 = K
            for k in range(m_t):
                ti = ord_buf[k]
                for ci in range(tok_ptr[ti], tok_ptr[ti + 1]):
                    ch = tok_chars[ci]
                    tot_lp += float(kn4_s[p0, p1, p2, ch])
                    p0, p1, p2 = p1, p2, ch
                    tot_c += 1
        null_bpcs[ni] = -tot_lp / float(tot_c if tot_c > 0 else 1)
    return obs_bpc, null_bpcs


@njit(nogil=True, cache=True)
def _eval_viterbi_perm_null_k_njit(
    flat_c: np.ndarray,
    line_ptr: np.ndarray,
    perms: np.ndarray,
    trie_next: np.ndarray,
    trie_wlp: np.ndarray,
    trie_is_ge4: np.ndarray,
    trie_is_ge3: np.ndarray,
    max_word_len: int,
    oov_char_logp: float,
    total_chars: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_null = perms.shape[0]
    n_lines = len(line_ptr) - 1
    out4 = np.empty(n_null, dtype=np.float64)
    out3 = np.empty(n_null, dtype=np.float64)
    inv_tc = 1.0 / float(max(1, total_chars))
    max_ln = 0
    for li in range(n_lines):
        ll = line_ptr[li + 1] - line_ptr[li]
        if ll > max_ln:
            max_ln = ll
    dp = np.empty(max_ln + 1, dtype=np.float64)
    bt = np.empty(max_ln + 1, dtype=np.int32)
    bt_ge4 = np.empty(max_ln + 1, dtype=np.int8)
    bt_ge3 = np.empty(max_ln + 1, dtype=np.int8)

    for ni in range(n_null):
        perm = perms[ni]
        c4 = 0
        c3 = 0
        for li in range(n_lines):
            s0, s1 = line_ptr[li], line_ptr[li + 1]
            n = s1 - s0
            if n == 0:
                continue
            for i in range(n + 1):
                dp[i] = -1e18
                bt[i] = 0
                bt_ge4[i] = 0
                bt_ge3[i] = 0
            dp[0] = 0.0
            for i in range(n):
                base = dp[i]
                coov = base + oov_char_logp
                if coov > dp[i + 1]:
                    dp[i + 1] = coov
                    bt[i + 1] = i
                    bt_ge4[i + 1] = 0
                    bt_ge3[i + 1] = 0
                node = 0
                lim = i + max_word_len
                if lim > n:
                    lim = n
                for j in range(i, lim):
                    ch = perm[flat_c[s0 + j]]
                    nxt = trie_next[node, ch]
                    if nxt == -1:
                        break
                    node = nxt
                    wlp = trie_wlp[node]
                    if wlp > -1e17:
                        cand = base + wlp
                        if cand > dp[j + 1]:
                            dp[j + 1] = cand
                            bt[j + 1] = i
                            bt_ge4[j + 1] = trie_is_ge4[node]
                            bt_ge3[j + 1] = trie_is_ge3[node]
            cur = n
            while cur > 0:
                prev = bt[cur]
                if bt_ge4[cur] == 1:
                    c4 += cur - prev
                if bt_ge3[cur] == 1:
                    c3 += cur - prev
                cur = prev
        out4[ni] = float(c4) * inv_tc
        out3[ni] = float(c3) * inv_tc
    return out4, out3


# ---------------------------------------------------------------------------
# 3. Helpers & Optimizers (ModeA_mdl_v4_K & B3_v4_K)
# ---------------------------------------------------------------------------
def _attach_rare_symbols_k(
    m: np.ndarray, C: np.ndarray, u: np.ndarray,
    c_bos: np.ndarray, c_eos: np.ndarray,
    L: np.ndarray, l_bos: np.ndarray, l_eos: np.ndarray,
    pi_k: np.ndarray, rare_syms: np.ndarray, prior_weight: float = 2.0,
) -> np.ndarray:
    K = len(pi_k)
    m_out = m.copy()
    log_pi = np.log(np.maximum(pi_k, 1e-12))
    for s in rare_syms:
        out_nz = np.nonzero(C[s])[0]
        in_nz = np.nonzero(C[:, s])[0]
        sc = prior_weight * log_pi + c_bos[s] * l_bos + c_eos[s] * l_eos
        if len(out_nz) > 0:
            sc = sc + L[:, m_out[out_nz]] @ C[s, out_nz]
        if len(in_nz) > 0:
            sc = sc + C[in_nz, s] @ L[m_out[in_nz], :]
        m_out[s] = int(np.argmax(sc))
    return m_out


def _freq_tier_init_k(u: np.ndarray, pi_k: np.ndarray, rng: np.random.Generator, bijective: bool = False) -> np.ndarray:
    V = len(u)
    K = len(pi_k)
    order = np.argsort(-u)
    if bijective and V == K:
        t_ord = np.argsort(-pi_k)
        m = np.empty(V, dtype=np.int32)
        for rk, s in enumerate(order):
            m[s] = int(t_ord[rk])
        for _ in range(max(2, K // 5)):
            i = int(rng.integers(0, K))
            j = min(K - 1, max(0, i + int(rng.integers(-3, 4))))
            m[order[i]], m[order[j]] = m[order[j]], m[order[i]]
        return m
    rem = pi_k * max(1.0, float(u.sum())) * rng.uniform(0.85, 1.15, size=K)
    m = np.empty(V, dtype=np.int32)
    for s in order:
        if u[s] <= 0:
            m[s] = int(np.argmax(pi_k))
            continue
        a = int(np.argmax(rem))
        m[s] = a
        rem[a] -= u[s]
    return m


def _per_ns_freq_tier_init_k(u: np.ndarray, ns_id: np.ndarray, n_ns: int, pi_k: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    V = len(u)
    K = len(pi_k)
    m = np.empty(V, dtype=np.int32)
    for g in range(n_ns):
        idx_g = np.nonzero(ns_id == g)[0]
        if len(idx_g) == 0:
            continue
        order = idx_g[np.argsort(-u[idx_g])]
        rem = pi_k * max(1.0, float(u[idx_g].sum())) * rng.uniform(0.85, 1.15, size=K)
        for s in order:
            if u[s] <= 0:
                m[s] = int(np.argmax(pi_k))
                continue
            a = int(np.argmax(rem))
            m[s] = a
            rem[a] -= u[s]
    return m


def _mean_ns_sym_kl_k(m: np.ndarray, u: np.ndarray, ns_id: np.ndarray, n_ns: int, pi_k: np.ndarray) -> float:
    K = len(pi_k)
    cnt_ns = np.zeros((n_ns, K), dtype=np.float64)
    u_ns = np.zeros(n_ns, dtype=np.float64)
    for s in range(len(m)):
        g = int(ns_id[s])
        cnt_ns[g, int(m[s])] += u[s]
        u_ns[g] += u[s]
    tot = max(1.0, float(u_ns.sum()))
    acc = 0.0
    for g in range(n_ns):
        if u_ns[g] > 0.0:
            acc += (u_ns[g] / tot) * _sym_kl_nats(cnt_ns[g], pi_k, u_ns[g])
    return float(acc)


def _viterbi_resegment_joint_k(
    gw: tuple[str, ...],
    logp: dict[tuple[str, ...], float],
    sym2id: dict[tuple[str, ...], int],
    m: np.ndarray,
    log_T_word: np.ndarray,
    bos_idx: int,
    eos_idx: int,
    *,
    max_len: int = 4,
    alpha_lm: float = 0.75,
) -> list[tuple[str, ...]]:
    L = len(gw)
    if L == 0:
        return []
    dp: list[dict[int, tuple[float, int, int, tuple[str, ...]]]] = [{} for _ in range(L + 1)]
    dp[0][bos_idx] = (0.0, -1, -1, ())
    for i in range(L):
        if not dp[i]:
            continue
        for l in range(1, min(max_len, L - i) + 1):
            ck = gw[i : i + l]
            lp = logp.get(ck)
            if lp is None:
                continue
            sid = sym2id.get(ck)
            let = int(m[sid]) if sid is not None else 0
            for prev_l, (sc, _, _, _) in dp[i].items():
                cand = sc + lp + alpha_lm * float(log_T_word[prev_l, let])
                cur = dp[i + l].get(let)
                if cur is None or cand > cur[0]:
                    dp[i + l][let] = (cand, i, prev_l, ck)
    if not dp[L]:
        return _viterbi_segment_glyphs(gw, logp, max_len=max_len)
    best_l = max(dp[L].keys(), key=lambda lt: dp[L][lt][0] + alpha_lm * float(log_T_word[lt, eos_idx]))
    out: list[tuple[str, ...]] = []
    pos, lt = L, best_l
    while pos > 0:
        _, ppos, plt, ck = dp[pos][lt]
        out.append(ck)
        pos, lt = ppos, plt
    out.reverse()
    return out


def _viterbi_decode_line_lattice_k(
    line_cands: Sequence[Sequence[tuple[str, float]]],
    kn4_tbl: np.ndarray,
    char2idx: dict[str, int],
    K: int,
) -> list[str]:
    pad = K
    beam: dict[tuple[int, int, int], tuple[float, list[str]]] = {(pad, pad, pad): (0.0, [])}
    for tok_cands in line_cands:
        if not tok_cands:
            new_beam = {st: (sc, seq + [""]) for st, (sc, seq) in beam.items()}
            beam = new_beam
            continue
        nxt_beam: dict[tuple[int, int, int], tuple[float, list[str]]] = {}
        for (p0, p1, p2), (sc, seq) in beam.items():
            for dec_str, wt in tok_cands:
                c0, c1, c2 = p0, p1, p2
                lp = math.log2(max(wt, 1e-6)) * 0.25
                for ch in dec_str:
                    ci = char2idx[ch]
                    lp += float(kn4_tbl[c0, c1, c2, ci])
                    c0, c1, c2 = c1, c2, ci
                cand_sc = sc + lp
                st = (c0, c1, c2)
                prev = nxt_beam.get(st)
                if prev is None or cand_sc > prev[0]:
                    nxt_beam[st] = (cand_sc, seq + [dec_str])
        if len(nxt_beam) > 48:
            top_items = sorted(nxt_beam.items(), key=lambda kv: kv[1][0], reverse=True)[:48]
            beam = dict(top_items)
        else:
            beam = nxt_beam
    if not beam:
        return ["" for _ in line_cands]
    best_st = max(beam.keys(), key=lambda st: beam[st][0])
    return beam[best_st][1]


def optimize_homophonic_k_simple(
    C: np.ndarray,
    u: np.ndarray,
    lm: GeneralDisjointTextLM,
    train_seqs: Sequence[Sequence[int]],
    *,
    c_bos: np.ndarray | None = None,
    c_eos: np.ndarray | None = None,
    word_mode: bool = True,
    bijective: bool = False,
    n_restarts: int = 20,
    sa_steps: int = 22000,
    min_sym_cnt: int = 5,
    lam_uni: float = 0.65,
    seed: int = 42,
    top_k_polish: int = 5,
) -> tuple[np.ndarray, dict[str, Any]]:
    K = lm.K
    V = len(u)
    rng = np.random.default_rng(seed)
    L = lm.log_T_word[:K, :K] if word_mode else lm.log_T_stream
    l_bos = lm.log_T_word[lm.bos_idx, :K] if word_mode else np.zeros(K, dtype=np.float64)
    l_eos = lm.log_T_word[:K, lm.eos_idx] if word_mode else np.zeros(K, dtype=np.float64)
    cb = c_bos if c_bos is not None else np.zeros(V, dtype=np.float64)
    ce = c_eos if c_eos is not None else np.zeros(V, dtype=np.float64)
    pi = lm.pi_k
    kn4_tbl = get_dense_kn4_k(lm, word_mode=word_mode)
    packed = _pack_symbol_sequences_for_kn4(train_seqs, word_mode=word_mode)

    active = np.arange(V, dtype=np.int32) if bijective else np.argsort(-u)
    if not bijective:
        active = active[u[active] >= min_sym_cnt].astype(np.int32)
        if len(active) < min(K, V):
            active = np.argsort(-u)[: min(max(K, 12), V)].astype(np.int32)
    act_set = set(int(x) for x in active)
    rare = np.array([i for i in range(V) if i not in act_set], dtype=np.int32)

    csr = build_csr_from_dense(C)
    diag_C = np.diag(C).copy()
    ns_id = np.zeros(V, dtype=np.int32)
    act_w = np.sqrt(np.maximum(u[active], 1.0))
    act_p = act_w / act_w.sum()

    cands: list[tuple[float, np.ndarray]] = []
    for r in range(n_restarts):
        if r == 0 or r % 3 == 0:
            m0 = _freq_tier_init_k(u, pi, rng, bijective=bijective)
        else:
            if bijective and V == K:
                m0 = rng.permutation(K).astype(np.int32)
            else:
                m0 = rng.choice(K, size=V, p=pi).astype(np.int32)
        r_type = rng.random(sa_steps)
        r_acc = rng.random(sa_steps)
        r_s1 = rng.choice(active, size=sa_steps, p=act_p).astype(np.int32)
        r_s2 = rng.choice(active, size=sa_steps, p=act_p).astype(np.int32)
        r_a = rng.integers(0, K, size=sa_steps).astype(np.int32)
        r_b = rng.integers(0, K, size=sa_steps).astype(np.int32)
        m_opt, _ = _run_sa_single_chain_ns_k_njit(
            *csr, diag_C, u, ns_id, 1, cb, ce, L, l_bos, l_eos, pi,
            m0.astype(np.int32), active, r_type, r_acc, r_s1, r_s2, r_a, r_b,
            sa_steps, lam_uni, 2.5, 0.02, bijective, K,
        )
        if len(rare) > 0 and not bijective:
            m_opt = _attach_rare_symbols_k(m_opt, C, u, cb, ce, L, l_bos, l_eos, pi, rare)
        bpc = score_bpc_packed_k(m_opt, packed, kn4_tbl, K)
        kl = _mean_ns_sym_kl_k(m_opt, u, ns_id, 1, pi)
        cands.append((bpc + 1.25 * kl, m_opt))

    cands.sort(key=lambda x: x[0])
    pol_idx = build_kn4_polish_index(V, active, train_seqs, word_mode=word_mode, max_syms=220)

    best_reg = 1e9
    best_bpc = 1e9
    best_kl = 0.0
    best_m = cands[0][1]
    seen_b: set[bytes] = set()
    pol_n = 0
    for _, mc in cands:
        kb = mc.tobytes()
        if kb in seen_b:
            continue
        seen_b.add(kb)
        mp, bp = _greedy_4gram_polish_k_njit(
            mc.astype(np.int32), pol_idx["use_syms"],
            pol_idx["i0"], pol_idx["i1"], pol_idx["i2"], pol_idx["i3"],
            pol_idx["occ_ptr"], pol_idx["occ_pos"], kn4_tbl,
            u, ns_id, 1, pi, 1.15, bijective, 3, K,
        )
        klp = _mean_ns_sym_kl_k(mp, u, ns_id, 1, pi)
        reg = bp + 1.25 * klp
        if reg < best_reg:
            best_reg = reg; best_bpc = bp; best_kl = klp; best_m = mp
        pol_n += 1
        if pol_n >= top_k_polish:
            break

    if len(rare) > 0 and not bijective:
        best_m = _attach_rare_symbols_k(best_m, C, u, cb, ce, L, l_bos, l_eos, pi, rare)

    return best_m, {
        "n_symbols_total": int(V),
        "n_symbols_active": int(len(active)),
        "train_4g_bpc": float(best_bpc),
        "train_sym_kl": float(best_kl),
    }


def decode_modea_mdl_k(
    train_lines: Sequence[Sequence[str]],
    test_lines: Sequence[Sequence[str]],
    lm: GeneralDisjointTextLM,
    *,
    alphabet: str = "eva",
    seed: int = 42,
    n_restarts: int = 20,
    sa_steps: int = 22000,
    min_sym_cnt: int | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    K = lm.K
    tok_mode = "v101" if alphabet == "v101" else "eva"
    train_toks = [gw for ln in train_lines for w in ln if w and (gw := tokenize_glyphs(w, tok_mode))]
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
            is_bij = (len(vocab) == K)
        else:
            vocab, logp = _fit_unigram_lm_chunks_glyphs(tok_cnt, target_v=tv, max_chunk_len=4, n_em_iters=5)
            seg_map = {gw: _viterbi_segment_glyphs(gw, logp, max_len=4) for gw in tok_cnt}
            is_bij = False

        sym2id = {s: i for i, s in enumerate(vocab)}
        seg_train = [seg_map[gw] for gw in train_toks]
        C, u, cb, ce, seqs = _build_word_counts_glyphs(seg_train, sym2id, len(vocab))
        n_chars_seg = max(1, sum(len(sq) for sq in seqs))
        n_act = int(np.sum(u >= min_sym_cnt)) if not is_bij else len(vocab)

        m, opt_info = optimize_homophonic_k_simple(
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
        collapse_pen = 2.5 if (single_clears_len and mean_dec_len < LEN_RATIO_GATE * lm_mean_len) else 0.0
        kl_tr = float(opt_info.get("train_sym_kl", 0.0))
        bic_bpc = opt_info["train_4g_bpc"] + 1.25 * kl_tr + len_pen + collapse_pen + (0.5 * n_act * math.log2(n_chars_seg)) / n_chars_seg
        cand_logs.append({
            "name": cname, "v_active": n_act, "mean_dec_len": round(mean_dec_len, 2),
            "len_ratio": round(mean_dec_len / lm_mean_len, 3), "bic_bpc": round(bic_bpc, 4),
        })
        if bic_bpc < best_obj:
            best_obj = bic_bpc
            best_state = {
                "cname": cname, "vocab": vocab, "logp": logp, "sym2id": sym2id,
                "seg_map": seg_map, "is_bij": is_bij, "m": m, "opt_info": opt_info,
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
        m_full, opt_full = optimize_homophonic_k_simple(
            C, u, lm, seqs, c_bos=cb, c_eos=ce, word_mode=True, bijective=False,
            n_restarts=n_restarts, sa_steps=sa_steps, min_sym_cnt=min_sym_cnt,
            lam_uni=0.65, seed=seed + 999, top_k_polish=5,
        )
        if opt_full["train_4g_bpc"] + 1.25 * opt_full["train_sym_kl"] < best_state["opt_info"]["train_4g_bpc"] + 1.25 * best_state["opt_info"]["train_sym_kl"]:
            m = m_full
            best_state["opt_info"] = opt_full

        seg_map_r = {
            gw: _viterbi_resegment_joint_k(gw, logp, sym2id, m, lm.log_T_word, lm.bos_idx, lm.eos_idx, max_len=4, alpha_lm=0.75)
            for gw in tok_cnt
        }
        seg_tr_r = [seg_map_r[gw] for gw in train_toks]
        Cr, ur, cbr, cer, seqsr = _build_word_counts_glyphs(seg_tr_r, sym2id, len(vocab))
        mean_len_r = sum(len(sq) for sq in seqsr) / max(1, n_tok)
        if (not single_clears_len) or (mean_len_r >= LEN_RATIO_GATE * lm_mean_len):
            kn4_tbl = get_dense_kn4_k(lm, word_mode=True)
            act_r = np.argsort(-ur)
            act_r = act_r[ur[act_r] >= min_sym_cnt].astype(np.int32)
            pol_r = build_kn4_polish_index(len(vocab), act_r, seqsr, word_mode=True, max_syms=220)
            mr, bpc_r = _greedy_4gram_polish_k_njit(
                m.astype(np.int32), pol_r["use_syms"],
                pol_r["i0"], pol_r["i1"], pol_r["i2"], pol_r["i3"],
                pol_r["occ_ptr"], pol_r["occ_pos"], kn4_tbl,
                ur, np.zeros(len(vocab), dtype=np.int32), 1, lm.pi_k, 1.15, False, 2, K,
            )
            kl_r = _mean_ns_sym_kl_k(mr, ur, np.zeros(len(vocab), dtype=np.int32), 1, lm.pi_k)
            if bpc_r + 1.25 * kl_r < best_state["opt_info"]["train_4g_bpc"] + 1.25 * best_state["opt_info"]["train_sym_kl"] - 0.01:
                m = mr
                best_state["opt_info"]["train_4g_bpc"] = float(bpc_r)
                best_state["opt_info"]["train_sym_kl"] = float(kl_r)
                use_joint_test = True

    default_ch = lm.idx2char[int(np.argmax(lm.pi_k))]
    chunk_dec = {s: lm.idx2char[int(m[i])] for i, s in enumerate(vocab)}
    dec_test_lines: list[list[str]] = []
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
                seg = _viterbi_resegment_joint_k(gw, logp, sym2id, m, lm.log_T_word, lm.bos_idx, lm.eos_idx, max_len=4, alpha_lm=0.75)
            else:
                seg = _viterbi_segment_glyphs(gw, logp, max_len=4)
            dln.append("".join(chunk_dec.get(ck, default_ch) for ck in seg))
        dec_test_lines.append(dln)

    return {
        "mode": "ModeA_mdl_v4_K",
        "word_mode": True,
        "decoded_test_lines": dec_test_lines,
        "selected_inventory": cname,
        "inventory_candidates": cand_logs,
        "train_4g_bpc": float(best_state["opt_info"]["train_4g_bpc"]),
        "n_symbols_active": int(best_state["opt_info"]["n_symbols_active"]),
        "n_symbols_total": int(best_state["opt_info"]["n_symbols_total"]),
        "runtime_sec": round(time.perf_counter() - t0, 3),
    }


def decode_b3_blind_k(
    train_lines: Sequence[Sequence[str]],
    test_lines: Sequence[Sequence[str]],
    lm: GeneralDisjointTextLM,
    *,
    alphabet: str = "eva",
    seed: int = 42,
    k_cluster: int | None = None,
    n_pt_groups: int = 12,
    stage1_steps: int = 24000,
    stage2_steps: int = 40000,
    lam_uni: float = 0.90,
    top_k_polish: int = 10,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    K = lm.K
    if k_cluster is None:
        k_cluster = max(K + 4, 28)
    kn4_tbl = get_dense_kn4_k(lm, word_mode=False)
    n_tr_tok = sum(len(ln) for ln in train_lines)
    tok_cnt = Counter(w for ln in train_lines for w in ln if w)
    min_u = 5 if n_tr_tok >= 8000 else (4 if n_tr_tok >= 2500 else 3)
    parses_cache, binfo = _fit_blind_ups_em_v4(tok_cnt, alphabet=alphabet, n_iters=18, min_u_cnt=min_u, u_prior_penalty=1.6)
    parse_fn = binfo["parse_fn"]

    def _get_p(w: str):
        r = parses_cache.get(w)
        if r is None:
            r = parse_fn(w)
            parses_cache[w] = r
        return r

    tr_parsed = [[_get_p(w) for w in ln] for ln in train_lines]
    te_parsed = [[_get_p(w) for w in ln] for ln in test_lines]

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
            "mode": "B3_v4_K", "word_mode": False,
            "decoded_test_lines": [["" for _ in ln] for ln in test_lines],
            "top1_test_lines": [["" for _ in ln] for ln in test_lines],
            "n_symbols_active": 0, "n_symbols_total": V, "runtime_sec": round(time.perf_counter() - t0, 3),
        }

    ns_map = {"U": 0, "P": 1, "S": 2}
    ns_id = np.asarray([ns_map[s[0]] for s in vocab_s], dtype=np.int32)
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
            seq.extend([sym2id[s] for s in ps[0][0] if s in sym2id])
        if seq:
            tr_seqs.append(seq)
            for s in seq:
                u[s] += 1.0
            for i in range(len(seq) - 1):
                C[seq[i], seq[i + 1]] += 1.0

    msc = 6 if n_tr_tok >= 8000 else (5 if n_tr_tok >= 3000 else 3)
    active = np.argsort(-u)
    active = active[u[active] >= msc].astype(np.int32)
    if len(active) < min(K, V):
        active = np.argsort(-u)[: min(max(K, 16), V)].astype(np.int32)
    act_set = set(int(x) for x in active)
    rare = np.array([i for i in range(V) if i not in act_set], dtype=np.int32)

    rng = np.random.default_rng(seed)
    L = lm.log_T_stream
    pi = lm.pi_k
    zero_v = np.zeros(V, dtype=np.float64)
    zero_k = np.zeros(K, dtype=np.float64)
    packed = _pack_symbol_sequences_for_kn4(tr_seqs, word_mode=False)

    # Stage 1: Spectral Cluster PT-SA
    cl_info = spectral_cluster_namespaces(C, u, ns_id, 3, active, k_cluster=k_cluster, svd_rank=K)
    V_cl = cl_info["V_cl"]
    cl_ns = cl_info["cl_ns"]
    C_cl = cl_info["C_cl"]
    u_cl = cl_info["u_cl"]
    sym_to_cl = cl_info["sym_to_cl"]

    csr_cl = build_csr_from_dense(C_cl)
    diag_cl = np.diag(C_cl).copy()
    act_cl = np.arange(V_cl, dtype=np.int32)
    act_cl_w = np.sqrt(np.maximum(u_cl, 1.0))
    act_cl_cdf = np.cumsum(act_cl_w / act_cl_w.sum())
    act_cl_cdf[-1] = 1.0
    zero_cl = np.zeros(V_cl, dtype=np.float64)
    t1 = np.asarray((0.30, 1.10, 4.00, 14.00), dtype=np.float64)

    lifted: list[tuple[float, np.ndarray]] = []
    for grp in range(n_pt_groups):
        m_inits = np.empty((4, V_cl), dtype=np.int32)
        for ci in range(4):
            m_inits[ci] = _per_ns_freq_tier_init_k(u_cl, cl_ns, 3, pi, rng) if ci < 2 else rng.choice(K, size=V_cl, p=pi).astype(np.int32)
        m_cl, _, _ = _run_pt_sa_ns_k_njit(
            *csr_cl, diag_cl, u_cl, cl_ns, 3, zero_cl, zero_cl, L, zero_k, zero_k, pi,
            m_inits, act_cl, act_cl_cdf, t1, stage1_steps, 400, lam_uni, np.uint64(int(rng.integers(1, 2**62))), K,
        )
        m_full = np.full(V, int(np.argmax(pi)), dtype=np.int32)
        for s in range(V):
            cid = int(sym_to_cl[s])
            if cid >= 0:
                m_full[s] = int(m_cl[cid])
        if len(rare) > 0:
            m_full = _attach_rare_symbols_k(m_full, C, u, zero_v, zero_v, L, zero_k, zero_k, pi, rare)
        bpc_l = score_bpc_packed_k(m_full, packed, kn4_tbl, K)
        kl_l = _mean_ns_sym_kl_k(m_full, u, ns_id, 3, pi)
        lifted.append((bpc_l + 1.25 * kl_l, m_full))
    lifted.sort(key=lambda x: x[0])

    # Stage 2: Unfrozen Individual-Glyph PT-SA
    csr_f = build_csr_from_dense(C)
    diag_f = np.diag(C).copy()
    act_w = np.sqrt(np.maximum(u[active], 1.0))
    act_cdf = np.cumsum(act_w / act_w.sum())
    act_cdf[-1] = 1.0
    t2 = np.asarray((0.08, 0.28, 1.00, 3.50), dtype=np.float64)

    s2_cands: list[tuple[float, np.ndarray]] = list(lifted[:4])
    for grp in range(n_pt_groups):
        m_inits = np.empty((4, V), dtype=np.int32)
        for ci in range(4):
            if grp < min(8, len(lifted)):
                base = lifted[(grp + ci) % min(len(lifted), 8)][1].copy()
                if ci >= 2:
                    n_mut = max(2, int(len(active) * (0.08 * ci)))
                    mut_s = rng.choice(active, size=min(n_mut, len(active)), replace=False)
                    base[mut_s] = rng.choice(K, size=len(mut_s), p=pi).astype(np.int32)
                m_inits[ci] = base
            else:
                m_inits[ci] = _per_ns_freq_tier_init_k(u, ns_id, 3, pi, rng)
        m_opt, _, _ = _run_pt_sa_ns_k_njit(
            *csr_f, diag_f, u, ns_id, 3, zero_v, zero_v, L, zero_k, zero_k, pi,
            m_inits, active, act_cdf, t2, stage2_steps, 500, lam_uni, np.uint64(int(rng.integers(1, 2**62))), K,
        )
        if len(rare) > 0:
            m_opt = _attach_rare_symbols_k(m_opt, C, u, zero_v, zero_v, L, zero_k, zero_k, pi, rare)
        bpc_o = score_bpc_packed_k(m_opt, packed, kn4_tbl, K)
        kl_o = _mean_ns_sym_kl_k(m_opt, u, ns_id, 3, pi)
        s2_cands.append((bpc_o + 1.25 * kl_o, m_opt))
    s2_cands.sort(key=lambda x: x[0])

    # Stage 3: Top-K 4-Gram KN Polish
    pol_idx = build_kn4_polish_index(V, active, tr_seqs, word_mode=False, max_syms=320)
    best_reg = 1e9
    best_bpc = 1e9
    best_m = s2_cands[0][1]
    seen_b: set[bytes] = set()
    n_p = 0
    for _, mc in s2_cands:
        kb = mc.tobytes()
        if kb in seen_b:
            continue
        seen_b.add(kb)
        mp, bp = _greedy_4gram_polish_k_njit(
            mc.astype(np.int32), pol_idx["use_syms"],
            pol_idx["i0"], pol_idx["i1"], pol_idx["i2"], pol_idx["i3"],
            pol_idx["occ_ptr"], pol_idx["occ_pos"], kn4_tbl,
            u, ns_id, 3, pi, max(1.15, lam_uni * 1.45), False, 3, K,
        )
        klp = _mean_ns_sym_kl_k(mp, u, ns_id, 3, pi)
        reg = bp + 1.25 * klp
        if reg < best_reg:
            best_reg = reg; best_bpc = bp; best_m = mp
        n_p += 1
        if n_p >= top_k_polish:
            break
    if len(rare) > 0:
        best_m = _attach_rare_symbols_k(best_m, C, u, zero_v, zero_v, L, zero_k, zero_k, pi, rare)

    default_ch = lm.idx2char[int(np.argmax(pi))]
    dec_test: list[list[str]] = []
    top1_test: list[list[str]] = []
    for ln_p in te_parsed:
        lcands = [
            [("".join(lm.idx2char[int(best_m[sym2id[s]])] if s in sym2id else default_ch for s in syms), wt) for syms, wt in ps]
            for ps in ln_p
        ]
        dec_test.append(_viterbi_decode_line_lattice_k(lcands, kn4_tbl, lm.char2idx, K))
        top1_test.append([c[0][0] if c else "" for c in lcands])

    return {
        "mode": "B3_v4_K",
        "word_mode": False,
        "decoded_test_lines": dec_test,
        "top1_test_lines": top1_test,
        "train_4g_bpc": float(best_bpc),
        "n_symbols_active": int(len(active)),
        "n_symbols_total": int(V),
        "runtime_sec": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# 4. Strict Held-Out Evaluation (Logs Both char_cov_ge4 AND Abjad char_cov_ge3)
# ---------------------------------------------------------------------------
def evaluate_decoded_holdout_k(
    test_cipher_lines: Sequence[Sequence[str]],
    decoded_test_lines: Sequence[Sequence[str]],
    lm: GeneralDisjointTextLM,
    *,
    word_mode: bool,
    top1_test_lines: Sequence[Sequence[str]] | None = None,
    gt_test_lines: Sequence[Sequence[str]] | None = None,
    n_null: int = N_NULL_EVAL,
    seed: int = 42,
) -> dict[str, Any]:
    K = lm.K
    c2i = lm.char2idx
    i2c = lm.idx2char
    kn4_w = get_dense_kn4_k(lm, word_mode=True)
    kn4_s = get_dense_kn4_k(lm, word_mode=False)
    rng = np.random.default_rng(seed + 77_000)

    dec_clean = [["".join(c for c in w if c in c2i) for w in ln] for ln in decoded_test_lines]
    n_test_chars = sum(len(w) for ln in dec_clean for w in ln)
    lm_mean_len = float(lm.n_chars / max(1, lm.n_tokens))
    if n_test_chars < 20:
        return {
            "n_test_chars": n_test_chars, "n_distinct_letters_used": 0,
            "delta_bpc_vs_perm_key": float("nan"), "delta_bpc_perm_z": float("nan"), "delta_bpc_perm_p": 1.0,
            "delta_bpc_cross_boundary_vs_shuffle": float("nan"), "delta_bpc_shuffle_z": float("nan"), "delta_bpc_shuffle_p": 1.0,
            "char_cov_ge4": 0.0, "hit_rate_z_vs_perm_key": 0.0, "hit_rate_p_vs_perm_key": 1.0,
            "char_cov_ge3": 0.0, "hit_rate_ge3_z_vs_perm_key": 0.0, "hit_rate_ge3_p_vs_perm_key": 1.0,
            "n_decoded_tokens_ge4": 0, "uniq_valid_ge4_types": 0, "len_ratio": 0.0,
            "gt_char_acc": float("nan"), "first5_heldout_samples": [],
        }

    # 1. 4-gram bpc + 200-perm key null
    pa0, pa1, pa2, pa3 = [], [], [], []
    if word_mode:
        for ln in dec_clean:
            for w in ln:
                if not w:
                    continue
                p0 = p1 = p2 = K
                for ch in w:
                    ci = c2i[ch]
                    pa0.append(p0); pa1.append(p1); pa2.append(p2); pa3.append(ci)
                    p0, p1, p2 = p1, p2, ci
                pa0.append(p0); pa1.append(p1); pa2.append(p2); pa3.append(K + 1)
        tbl_p, ext_len = kn4_w, K + 2
    else:
        for ln in dec_clean:
            s = "".join(ln)
            if not s:
                continue
            p0 = p1 = p2 = K
            for ch in s:
                ci = c2i[ch]
                pa0.append(p0); pa1.append(p1); pa2.append(p2); pa3.append(ci)
                p0, p1, p2 = p1, p2, ci
        tbl_p, ext_len = kn4_s, K + 1

    a0 = np.asarray(pa0, dtype=np.int32)
    a1 = np.asarray(pa1, dtype=np.int32)
    a2 = np.asarray(pa2, dtype=np.int32)
    a3 = np.asarray(pa3, dtype=np.int32)
    obs_bpc = float(-np.sum(tbl_p[a0, a1, a2, a3], dtype=np.float64) / len(a3))

    perms = np.empty((n_null, ext_len), dtype=np.int32)
    for ni in range(n_null):
        p = np.arange(ext_len, dtype=np.int32)
        p[:K] = rng.permutation(K)
        perms[ni] = p
    null_bpcs = _eval_perm_key_bpc_k_njit(a0, a1, a2, a3, perms, tbl_p)
    nk_mu = float(np.mean(null_bpcs))
    nk_sd = max(1e-6, float(np.std(null_bpcs, ddof=1)))
    delta_key = nk_mu - obs_bpc
    z_key = delta_key / nk_sd
    p_key = float((int(np.sum(null_bpcs <= obs_bpc + 1e-12)) + 1) / (n_null + 1))

    # 2. Within-line token-order shuffle null
    shuf_src = [["".join(c for c in w if c in c2i) for w in ln] for ln in (top1_test_lines if top1_test_lines is not None else dec_clean)]
    tok_c, tok_p, ln_p = [], [0], [0]
    n_vl = 0
    for ln in shuf_src:
        ne = [w for w in ln if w]
        if len(ne) < 2:
            continue
        n_vl += 1
        for w in ne:
            for ch in w:
                tok_c.append(c2i[ch])
            tok_p.append(len(tok_c))
        ln_p.append(len(tok_p) - 1)
    if n_vl > 0:
        obs_sbpc, null_shuf = _eval_token_shuffle_bpc_k_njit(
            np.asarray(tok_c, dtype=np.int32), np.asarray(tok_p, dtype=np.int32),
            np.asarray(ln_p, dtype=np.int32), kn4_s, n_null, np.uint64(int(rng.integers(1, 2**62))), K,
        )
        ns_mu = float(np.mean(null_shuf))
        ns_sd = max(1e-6, float(np.std(null_shuf, ddof=1)))
        delta_shuf = ns_mu - obs_sbpc
        z_shuf = delta_shuf / ns_sd
        p_shuf = float((int(np.sum(null_shuf <= obs_sbpc + 1e-12)) + 1) / (n_null + 1))
    else:
        obs_sbpc, delta_shuf, z_shuf, p_shuf = obs_bpc, 0.0, 0.0, 1.0

    # 3. Lexical coverage: BOTH char_cov_ge4 (primary) AND char_cov_ge3 (abjad sensitivity)
    lex4, lex3, lex_all = lm.lex_ge4, lm.lex_ge3, lm.lex_all
    if word_mode:
        all_w = [w for ln in dec_clean for w in ln if w]
        ge4_w = [w for w in all_w if len(w) >= 4]
        ge3_w = [w for w in all_w if len(w) >= 3]
        v_ge4 = [w for w in ge4_w if w in lex4]
        v_ge3 = [w for w in ge3_w if w in lex3]
        n_dec_ge4 = len(ge4_w)
        uniq_ge4 = len(set(v_ge4))
        mean_dec_len = float(n_test_chars / max(1, len(all_w)))
        obs_cov4 = float(sum(len(w) for w in v_ge4) / max(1, n_test_chars))
        obs_cov3 = float(sum(len(w) for w in v_ge3) / max(1, n_test_chars))
        null_cov4 = np.empty(n_null, dtype=np.float64)
        null_cov3 = np.empty(n_null, dtype=np.float64)
        for ni in range(n_null):
            tr = str.maketrans(lm.alphabet, "".join(i2c[int(x)] for x in perms[ni, :K]))
            null_cov4[ni] = sum(len(w) for w in ge4_w if w.translate(tr) in lex4) / max(1, n_test_chars)
            null_cov3[ni] = sum(len(w) for w in ge3_w if w.translate(tr) in lex3) / max(1, n_test_chars)
        seg_first5 = [" ".join(ln) for ln in dec_clean[:5]]
    else:
        s_lines = ["".join(ln) for ln in dec_clean]
        obs_seg = [lm.viterbi_segment(s) for s in s_lines]
        all_w = [w for ln in obs_seg for w in ln if w]
        ge4_w = [w for w in all_w if len(w) >= 4]
        ge3_w = [w for w in all_w if len(w) >= 3]
        v_ge4 = [w for w in ge4_w if w in lex4]
        v_ge3 = [w for w in ge3_w if w in lex3]
        n_dec_ge4 = len(ge4_w)
        uniq_ge4 = len(set(v_ge4))
        mean_dec_len = float(n_test_chars / max(1, len(all_w)))
        obs_cov4 = float(sum(len(w) for w in v_ge4) / max(1, n_test_chars))
        obs_cov3 = float(sum(len(w) for w in v_ge3) / max(1, n_test_chars))
        trie = get_trie_viterbi_k(lm)
        fc, lp = [], [0]
        for s in s_lines:
            for ch in s:
                fc.append(c2i[ch])
            lp.append(len(fc))
        null_cov4, null_cov3 = _eval_viterbi_perm_null_k_njit(
            np.asarray(fc, dtype=np.int32), np.asarray(lp, dtype=np.int32),
            perms[:, :K].copy(), trie.trie_next, trie.trie_wlp, trie.trie_is_ge4, trie.trie_is_ge3,
            trie.max_word_len, trie.oov_char_logp, n_test_chars,
        )
        seg_first5 = [" ".join(ln) for ln in obs_seg[:5]]

    nh4_mu, nh4_sd = float(np.mean(null_cov4)), max(1e-6, float(np.std(null_cov4, ddof=1)))
    z_hit4 = (obs_cov4 - nh4_mu) / nh4_sd
    p_hit4 = float((int(np.sum(null_cov4 >= obs_cov4 - 1e-12)) + 1) / (n_null + 1))

    nh3_mu, nh3_sd = float(np.mean(null_cov3)), max(1e-6, float(np.std(null_cov3, ddof=1)))
    z_hit3 = (obs_cov3 - nh3_mu) / nh3_sd
    p_hit3 = float((int(np.sum(null_cov3 >= obs_cov3 - 1e-12)) + 1) / (n_null + 1))

    gt_char_acc = gt_edit_sim = float("nan")
    if gt_test_lines is not None:
        mc = tc = ed_s = ed_d = 0
        for gl, dl in zip(gt_test_lines, dec_clean):
            for gw, dw in zip(gl, dl):
                ml = max(len(gw), len(dw))
                if ml > 0:
                    tc += ml
                    mc += sum(1 for a, b in zip(gw, dw) if a == b)
            gs, ds = "".join(gl), "".join(dl)
            ed_s += _levenshtein(ds, gs)
            ed_d += max(len(ds), len(gs))
        gt_char_acc = float(mc / max(1, tc))
        gt_edit_sim = float(1.0 - ed_s / max(1, ed_d))

    first5 = []
    for i in range(min(5, len(test_cipher_lines))):
        rec = {
            "line_idx_holdout": str(i),
            "ciphertext": " ".join(test_cipher_lines[i]),
            "decoded_raw": " ".join(dec_clean[i]),
            "decoded_segmented": seg_first5[i] if i < len(seg_first5) else "",
        }
        if gt_test_lines is not None and i < len(gt_test_lines):
            rec["gt_plaintext"] = " ".join(gt_test_lines[i])
        first5.append(rec)

    out_cnt = np.zeros(K, dtype=np.float64)
    for ln in dec_clean:
        for w in ln:
            for ch in w:
                out_cnt[c2i[ch]] += 1.0

    return {
        "n_test_chars": int(n_test_chars),
        "n_distinct_letters_used": int(np.sum(out_cnt > 0)),
        "heldout_4g_bpc": float(obs_bpc),
        "delta_bpc_vs_perm_key": float(delta_key),
        "delta_bpc_perm_z": float(z_key),
        "delta_bpc_perm_p": float(p_key),
        "heldout_stream_4g_bpc": float(obs_sbpc),
        "delta_bpc_cross_boundary_vs_shuffle": float(delta_shuf),
        "delta_bpc_shuffle_z": float(z_shuf),
        "delta_bpc_shuffle_p": float(p_shuf),
        "char_cov_ge4": float(obs_cov4),
        "null_key_hit_rate_mean": float(nh4_mu),
        "hit_rate_z_vs_perm_key": float(z_hit4),
        "hit_rate_p_vs_perm_key": float(p_hit4),
        "char_cov_ge3": float(obs_cov3),
        "null_key_ge3_mean": float(nh3_mu),
        "hit_rate_ge3_z_vs_perm_key": float(z_hit3),
        "hit_rate_ge3_p_vs_perm_key": float(p_hit3),
        "n_decoded_tokens_ge4": int(n_dec_ge4),
        "uniq_valid_ge4_types": int(uniq_ge4),
        "mean_decoded_len": float(mean_dec_len),
        "lm_mean_len": float(lm_mean_len),
        "len_ratio": float(mean_dec_len / max(1e-9, lm_mean_len)),
        "gt_char_acc": gt_char_acc,
        "gt_norm_edit_sim": gt_edit_sim,
        "first5_heldout_samples": first5,
    }


def run_solver_k_on_corpus(
    corpus: LabeledCorpus,
    lm: GeneralDisjointTextLM,
    *,
    mode: str,
    seed: int = 42,
    n_null: int = N_NULL_EVAL,
) -> dict[str, Any]:
    tr_c, te_c, tr_g, te_g = split_train_test_lines(corpus.lines, corpus.gt_line_plaintexts, train_frac=0.80)
    alpha = str(corpus.metadata.get("alphabet", "eva"))
    if mode in ("ModeA_mdl_v4", "ModeA_mdl_v4_K"):
        res = decode_modea_mdl_k(tr_c, te_c, lm, alphabet=alpha, seed=seed)
        gate_mode = "ModeA_mdl_v4"
    elif mode in ("B3_v4", "B3_v4_K"):
        res = decode_b3_blind_k(tr_c, te_c, lm, alphabet=alpha, seed=seed)
        gate_mode = "B3_v4"
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    ev = evaluate_decoded_holdout_k(
        te_c, res["decoded_test_lines"], lm,
        word_mode=bool(res["word_mode"]),
        top1_test_lines=res.get("top1_test_lines"),
        gt_test_lines=te_g,
        n_null=n_null,
        seed=seed,
    )
    gates = evaluate_detection_gates(ev, mode=gate_mode, n_total_tokens=int(corpus.n_tokens))
    ev.update(gates)
    return {
        "corpus_id": corpus.corpus_id,
        "lm_name": lm.name,
        "mode": mode,
        "seed": int(seed),
        "n_tokens_total": int(corpus.n_tokens),
        "runtime_sec": float(res["runtime_sec"]),
        "n_symbols_active": int(res.get("n_symbols_active", 0)),
        "selected_inventory": res.get("selected_inventory"),
        "eval": ev,
    }


# ---------------------------------------------------------------------------
# 5. Generic K-Alphabet Positive Cipher Generators (S2 Verbose & S3 Lattice)
# ---------------------------------------------------------------------------
def generate_s2_verbose_k(
    plaintext_tokens: Sequence[str],
    *,
    alphabet: str,
    n_match: int,
    seed: int,
    language: str,
    corpus_id: str,
) -> LabeledCorpus:
    """Frequency-weighted 1-to-many verbose EVA-chunk homophonic cipher for arbitrary K-letter alphabet."""
    rng = random.Random(seed)
    cset = set(alphabet)
    clean_pt = [w for raw in plaintext_tokens if (w := "".join(c for c in raw if c in cset))][:n_match]
    assert len(clean_pt) >= n_match, f"Need {n_match} tokens for {corpus_id}, got {len(clean_pt)}"

    # Build >= 90 distinct Voynich-lookalike 2..3-char chunks
    base_chunks = list(_VERBOSE_CHUNKS_POOL)
    extra = [
        f"{a}{b}" for a in ("q", "c", "s", "o", "d", "l", "k", "t", "p", "f")
        for b in ("o", "a", "e", "y", "i", "r", "l", "n", "d", "s")
    ]
    pool = list(dict.fromkeys(base_chunks + extra))
    rng.shuffle(pool)

    # Assign 1..4 homophones per letter based on empirical frequency rank
    ch_cnt = Counter("".join(clean_pt))
    ordered = sorted(alphabet, key=lambda c: (-ch_cnt.get(c, 0), c))
    hom: dict[str, list[str]] = {}
    cur = 0
    for rk, ch in enumerate(ordered):
        k_h = 3 if rk < 6 else (2 if rk < 18 else 1)
        hom[ch] = pool[cur : cur + k_h]
        cur += k_h

    ct_toks = ["".join(rng.choice(hom[ch]) for ch in w) for w in clean_pt]
    ct_lines = wrap_tokens_into_lines(ct_toks, seed=seed + 10_000)
    # Match exact line wrapping on ground-truth plaintext
    gt_lines: list[list[str]] = []
    pos = 0
    for ln in ct_lines:
        gt_lines.append(clean_pt[pos : pos + len(ln)])
        pos += len(ln)

    return LabeledCorpus(
        corpus_id=corpus_id,
        ground_truth_has_language=True,
        language=language,
        seed=seed,
        n_tokens=n_match,
        lines=ct_lines,
        gt_line_plaintexts=gt_lines,
        metadata={"alphabet": "eva", "plain_alphabet": alphabet, "K": len(alphabet)},
    )


def generate_s3_lattice_k(
    plaintext_tokens: Sequence[str],
    *,
    alphabet: str,
    n_match: int,
    seed: int,
    language: str,
    corpus_id: str,
) -> LabeledCorpus:
    """Space-destroying U + P x S homophonic-lattice cipher (Naibbe-class) generalized to K letters."""
    rng = random.Random(seed + 303)
    cset = set(alphabet)
    stream = "".join(c for w in plaintext_tokens for c in w if c in cset)

    # Build strictly disjoint U, P, S Voynich-like glyph inventories (4 homophones per letter per slot)
    u_onsets = ("da", "sa", "la", "ra", "ka", "ta", "pa", "fa", "ga", "ma", "na", "ya", "za", "va")
    u_tails = ("iin", "aiin", "eedy", "eey", "ody", "aly", "ary", "ory", "oly", "ain")
    u_pool = [f"{a}{b}" for a in u_onsets for b in u_tails]
    p_pool = [f"{a}{b}" for a in ("qo", "ch", "sh", "ok", "ot", "ck", "ct", "cp", "cf", "lk", "yk", "yt") for b in ("a", "e", "o", "i", "k", "t", "p", "f", "h", "l", "r")]
    s_pool = [f"{a}{b}" for a in ("d", "e", "o", "a", "i", "k", "t", "c", "s", "l", "r", "m") for b in ("dy", "ey", "ky", "ty", "ly", "ry", "in", "an", "am", "ol", "or", "al", "ar")]
    rng.shuffle(u_pool); rng.shuffle(p_pool); rng.shuffle(s_pool)

    # Guarantee 3-way disjointness between U, P, S string forms
    p_set = set(p_pool)
    s_set = set(s_pool) - p_set
    u_list = [x for x in u_pool if x not in p_set and x not in s_set]
    p_list = list(p_set)
    s_list = list(s_set)

    n_tbl = 3
    u_map = {ch: [u_list[i * n_tbl + t] for t in range(n_tbl)] for i, ch in enumerate(alphabet)}
    p_map = {ch: [p_list[i * n_tbl + t] for t in range(n_tbl)] for i, ch in enumerate(alphabet)}
    s_map = {ch: [s_list[i * n_tbl + t] for t in range(n_tbl)] for i, ch in enumerate(alphabet)}
    tbl_weights = (0.50, 0.30, 0.20)

    ct_toks: list[str] = []
    gt_chunks: list[str] = []
    pos = 0
    L_s = len(stream)
    while len(ct_toks) < n_match and pos < L_s - 2:
        t_idx = rng.choices((0, 1, 2), weights=tbl_weights, k=1)[0]
        if rng.random() < 0.45:
            ch = stream[pos]
            ct_toks.append(u_map[ch][t_idx])
            gt_chunks.append(ch)
            pos += 1
        else:
            c1, c2 = stream[pos], stream[pos + 1]
            ct_toks.append(p_map[c1][t_idx] + s_map[c2][t_idx])
            gt_chunks.append(c1 + c2)
            pos += 2

    ct_lines = wrap_tokens_into_lines(ct_toks[:n_match], seed=seed + 20_000)
    gt_lines: list[list[str]] = []
    p_cur = 0
    for ln in ct_lines:
        gt_lines.append(gt_chunks[p_cur : p_cur + len(ln)])
        p_cur += len(ln)

    return LabeledCorpus(
        corpus_id=corpus_id,
        ground_truth_has_language=True,
        language=language,
        seed=seed,
        n_tokens=len(ct_toks[:n_match]),
        lines=ct_lines,
        gt_line_plaintexts=gt_lines,
        metadata={"alphabet": "eva", "plain_alphabet": alphabet, "K": len(alphabet)},
    )


# ---------------------------------------------------------------------------
# 6. Mandatory Bit-Exact Parity Verification (< 1e-9 vs solver_v4_turbo at K=23)
# ---------------------------------------------------------------------------
def verify_k_alpha_parity(*, seed: int = 42) -> dict[str, Any]:
    """Verify exact numerical parity (< 1e-9) of K-alphabet kernels vs locked solver_v4_turbo at K=23."""
    from experiments.e1_calibration.control_texts import load_control_corpus
    from experiments.e4_cryptanalysis.controls_e4 import generate_s2_labeled, load_all_disjoint_lms, normalize_23
    from experiments.e4_cryptanalysis.solver_v3 import get_dense_kn4
    from experiments.hunter_sprints.sprint2_fast_e5.solver_v4_turbo import (
        _eval_perm_key_bpc_njit,
        _run_sa_single_chain_ns_njit,
        greedy_4gram_polish_v4,
    )

    celsus = load_control_corpus("latin_pharma_celsus_v")
    lm23 = load_all_disjoint_lms(include_optional_third=False)["latin_celsus_v"]
    celsus_norm = [w for raw in celsus.tokens if (w := normalize_23(raw))]
    lm_k = build_general_disjoint_lm(celsus_norm, alphabet=ALPHA_23, name="parity_celsus_k23", language="Latin")

    # 1. Dense KN4 table parity
    kn4_w_ref = get_dense_kn4(lm23, word_mode=True)
    kn4_w_k = get_dense_kn4_k(lm_k, word_mode=True)
    kn4_s_ref = get_dense_kn4(lm23, word_mode=False)
    kn4_s_k = get_dense_kn4_k(lm_k, word_mode=False)
    kn4_w_diff = float(np.max(np.abs(kn4_w_ref - kn4_w_k)))
    kn4_s_diff = float(np.max(np.abs(kn4_s_ref - kn4_s_k)))
    assert kn4_w_diff < 1e-6 and kn4_s_diff < 1e-6, f"KN4 parity failed: w={kn4_w_diff}, s={kn4_s_diff}"

    # 2. Single-chain SA + 4-gram polish bit-exact parity on S2 Pliny
    pliny = load_control_corpus("latin_herbal_pliny_nh20").tokens
    corp = generate_s2_labeled(pliny, n_match=1200, seed=seed)
    tr_c, _, _, _ = split_train_test_lines(corp.lines, corp.gt_line_plaintexts, train_frac=0.80)
    toks = [tokenize_glyphs(w, "eva") for ln in tr_c for w in ln if w]
    vocab = sorted({(g,) for gw in toks for g in gw})
    sym2id = {s: i for i, s in enumerate(vocab)}
    C, u, cb, ce, seqs = _build_word_counts_glyphs([[(g,) for g in gw] for gw in toks], sym2id, len(vocab))
    V = len(vocab)
    active = np.arange(V, dtype=np.int32)
    csr = build_csr_from_dense(C)
    diag_C = np.diag(C).copy()
    ns_id = np.zeros(V, dtype=np.int32)
    L = lm23.log_T_word[:23, :23].copy()
    l_bos = lm23.log_T_word[23, :23].copy()
    l_eos = lm23.log_T_word[:23, 24].copy()
    pi = lm23.pi_23.copy()

    rng = np.random.default_rng(seed + 19)
    m0 = rng.integers(0, 23, size=V).astype(np.int32)
    sa_steps = 6000
    act_w = np.sqrt(np.maximum(u[active], 1.0))
    act_p = act_w / act_w.sum()
    r_type = rng.random(sa_steps)
    r_acc = rng.random(sa_steps)
    r_s1 = rng.choice(active, size=sa_steps, p=act_p).astype(np.int32)
    r_s2 = rng.choice(active, size=sa_steps, p=act_p).astype(np.int32)
    r_a = rng.integers(0, 23, size=sa_steps).astype(np.int32)
    r_b = rng.integers(0, 23, size=sa_steps).astype(np.int32)

    m_ref, sc_ref = _run_sa_single_chain_ns_njit(
        *csr, diag_C, u, ns_id, 1, cb, ce, L, l_bos, l_eos, pi, m0, active,
        r_type, r_acc, r_s1, r_s2, r_a, r_b, sa_steps, 0.65, 2.5, 0.02, False,
    )
    m_k, sc_k = _run_sa_single_chain_ns_k_njit(
        *csr, diag_C, u, ns_id, 1, cb, ce, L, l_bos, l_eos, pi, m0, active,
        r_type, r_acc, r_s1, r_s2, r_a, r_b, sa_steps, 0.65, 2.5, 0.02, False, 23,
    )
    sa_diff = abs(float(sc_k) - float(sc_ref))
    sa_exact = bool(np.array_equal(m_k, m_ref))

    pol_idx = build_kn4_polish_index(V, active, seqs, word_mode=True, max_syms=220)
    mp_ref, bp_ref = greedy_4gram_polish_v4(
        m_ref, pol_idx, kn4_w_ref, n_ns=1, bijective=False, n_passes=2,
        uni_counts=u, pi_23=pi, lam_uni_bits=1.15,
    )
    mp_k, bp_k = _greedy_4gram_polish_k_njit(
        m_k, pol_idx["use_syms"],
        pol_idx["i0"], pol_idx["i1"], pol_idx["i2"], pol_idx["i3"],
        pol_idx["occ_ptr"], pol_idx["occ_pos"],
        kn4_w_k, u, ns_id, 1, pi, 1.15, False, 2, 23,
    )
    pol_diff = abs(float(bp_k) - float(bp_ref))
    pol_exact = bool(np.array_equal(mp_k, mp_ref))

    # 3. Perm-key BPC parity
    perms = np.tile(np.arange(25, dtype=np.int32), (20, 1))
    for ni in range(20):
        perms[ni, :23] = rng.permutation(23)
    ext_m = np.empty(V + 2, dtype=np.int32)
    ext_m[:V] = mp_k; ext_m[V] = 23; ext_m[V + 1] = 24
    i0, i1, i2, i3 = pol_idx["i0"], pol_idx["i1"], pol_idx["i2"], pol_idx["i3"]
    b_ref = _eval_perm_key_bpc_njit(ext_m[i0], ext_m[i1], ext_m[i2], ext_m[i3], perms, kn4_w_ref)
    b_k = _eval_perm_key_bpc_k_njit(ext_m[i0], ext_m[i1], ext_m[i2], ext_m[i3], perms, kn4_w_k)
    perm_diff = float(np.max(np.abs(b_ref - b_k)))

    ok = (sa_diff < 1e-9) and sa_exact and (pol_diff < 1e-9) and pol_exact and (perm_diff < 1e-9)
    assert ok, f"K-alpha parity FAILED: sa={sa_diff}/{sa_exact}, pol={pol_diff}/{pol_exact}, perm={perm_diff}"
    return {
        "kn4_word_max_diff": kn4_w_diff,
        "kn4_stream_max_diff": kn4_s_diff,
        "sa_score_diff": sa_diff,
        "sa_map_exact": sa_exact,
        "polish_bpc_diff": pol_diff,
        "polish_map_exact": pol_exact,
        "perm_bpc_diff": perm_diff,
        "all_passed": ok,
    }


if __name__ == "__main__":
    out = verify_k_alpha_parity(seed=42)
    print("K-Alphabet Parity Verification (K=23 vs solver_v4_turbo):")
    for k, v in out.items():
        print(f"  {k}: {v}")
