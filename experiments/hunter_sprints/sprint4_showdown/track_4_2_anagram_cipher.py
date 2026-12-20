"""Track 4.2 — Within-Word Anagram / Sorted-Letter Cryptanalysis (`track_4_2_anagram_cipher.py`).

Tests the hypothesis that Voynich encrypts plaintext letters (monoalphabetically or via verbose
homophonic chunks) and then canonically reorders or scrambles characters inside every word
(e.g., alphabetical sorting or Slot-FSA reordering), destroying all character 4-gram LMs in
`ModeA_mdl_v4` / `B3_v4` while preserving every word's letter multiset (anagram signature).

Algorithm (100% Order-Invariant Inside Every Word, Numba `@njit` Accelerated):
  - Maps every target lexicon word `w` to its canonical sorted-letter anagram signature `sig(w)`.
  - Dual-64-bit additive Zobrist hashing `H(c) = sum_a c_a * Z[a] (mod 2^64)` over an open-addressing
    Numba flat hash table enables exact O(1) incremental multiset lookup during SA without sorting
    or allocating strings.
  - Smooth + exact order-invariant Stage-1 objective:
      1. Within-word pairwise letter co-occurrence PMI (precomputed symmetric V x V matrix Q_cooc),
      2. Word-length-conditioned letter unigram log-likelihood (len buckets 1, 2, 3, 4, 5-6, 7+),
      3. Exact Dual-Zobrist anagram-lexicon hit score (weighted toward len >= 4 signatures),
      4. Global Jeffreys SymKL unigram regularizer.
  - Stage-2 Cross-Word Polish: optimizes exact anagram-lexicon coverage + cross-word Anagram-Class
    Bigram Log-Likelihood `log P(sig(w_{t+1}) | sig(w_t))`.
  - Mandatory `< 1e-9` parity assertion verifying incremental Zobrist + Q_cooc updates match exact
    brute-force Python multiset recomputation with 0 hash mismatches.
  - Hard Anti-Mirage Gate: calibrates (`seed=42`, then 10 seeds `42..51`) on `Pos_Anagram_Mono_Latin`,
    `Pos_Anagram_Homo_Latin` (shuffled verbose chunks), and `Pos_Anagram_It14` vs 10-seed negative
    ceilings (`S4_cardan`, `S6_markov`, `Sloane_MS3188`). Any escalated Voynich hit must beat the
    10-seed negative ceilings on BOTH `Z_anagram_hit4 >= 4.0` (`anagram_cov4`) AND cross-word
    `Z_anagram_bigram_shuf` (`anagram_bigram_dBpt`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from numba import njit
from statsmodels.stats.multitest import multipletests

from experiments.e1_calibration.control_texts import load_control_corpus, wrap_tokens_into_lines
from experiments.e1_calibration.schemes import _HOMOPHONE_COUNTS, _VERBOSE_CHUNKS_POOL
from experiments.e2_decisive_controls.common import tokenize_glyphs
from experiments.e4_cryptanalysis import IT14_HEAD_END, IT14_TAIL_START
from experiments.e4_cryptanalysis.controls_e4 import (
    ALPHA_23,
    LabeledCorpus,
    generate_s4_labeled,
    generate_s6_labeled,
    normalize_23,
    split_train_test_lines,
)
from experiments.hunter_sprints.sprint2_fast_e5 import LEN_RATIO_GATE, MIN_DISTINCT_LETTERS
from experiments.hunter_sprints.sprint2_fast_e5.controls_sprint2 import load_sloane_30seed_split
from experiments.hunter_sprints.sprint2_fast_e5.solver_v4_turbo import (
    _fit_unigram_lm_chunks_glyphs,
    _viterbi_segment_glyphs,
)
from experiments.hunter_sprints.sprint3_nomenclator.track_3_1_gwot_nomenclator import DE_ENHG_PATH
from experiments.hunter_sprints.sprint4_showdown import (
    LOGS_DIR,
    SEED_PRIMARY,
    SEEDS_10,
    SEEDS_FOLLOWUP_5,
    append_sprint4_ledger_rows,
    load_voynich_units_sprint4,
    sanitize_json,
)
from experiments.hunter_sprints.sprint4_showdown.non_euro_corpora import prepare_non_european_corpora
from voynich_lab.ledger import perm_p_bound

N_NULL_ANAGRAM: int = 200
N_LEN_BUCKETS: int = 6  # 1, 2, 3, 4, 5-6, 7+


def _len_bucket(L: int) -> int:
    if L <= 1:
        return 0
    if L == 2:
        return 1
    if L == 3:
        return 2
    if L == 4:
        return 3
    if L <= 6:
        return 4
    return 5


# ---------------------------------------------------------------------------
# 1. Order-Invariant Anagram Language Model + Dual-64-Bit Zobrist Hash Table
# ---------------------------------------------------------------------------
@dataclass
class AnagramLanguageModel:
    name: str
    language: str
    alphabet: str
    K: int
    char2idx: dict[str, int]
    idx2char: tuple[str, ...]
    n_tokens: int
    n_chars: int
    mean_word_len: float
    pi_k: np.ndarray                 # (K,) unigram letter probs
    log_len_uni: np.ndarray          # (6, K) log P(letter | length_bucket)
    M_bag_pmi: np.ndarray            # (K, K) symmetric within-word letter co-occurrence PMI
    # Dual-64-bit Zobrist hash parameters & open-addressing flat table
    z1: np.ndarray                   # (K,) uint64
    z2: np.ndarray                   # (K,) uint64
    ht_mask: int
    ht_h1: np.ndarray                # (ht_cap,) uint64 (0 = empty slot; real h1 forced nonzero)
    ht_h2: np.ndarray                # (ht_cap,) uint64
    ht_cid: np.ndarray               # (ht_cap,) int32 (anagram class ID)
    ht_score: np.ndarray             # (ht_cap,) float64 (per-occurrence hit bonus)
    ht_len: np.ndarray               # (ht_cap,) int32 (signature length)
    # Cross-word Anagram-Class Bigram LM over top M_bi anagram classes + UNK/BOS/EOS
    M_bi: int
    bi_unk: int
    bi_bos: int
    bi_eos: int
    cid_to_bi: np.ndarray            # (n_classes,) int32 mapping anagram cid -> 0..M_bi-1 or bi_unk
    log2_P_bi: np.ndarray            # (M_bi+3, M_bi+3) float64
    # Python dicts for exact verification & verbatim decoding display
    sig_to_cid: dict[str, int]
    cid_to_words: list[list[str]]    # top words per anagram class sorted by freq
    anagram_lex_ge4: frozenset[str]
    anagram_lex_all: frozenset[str]


def build_anagram_lm(
    lines: Sequence[Sequence[str]],
    *,
    alphabet: str,
    name: str,
    language: str,
    M_bi: int = 250,
    zobrist_seed: int = 202642,
) -> AnagramLanguageModel:
    K = len(alphabet)
    c2i = {ch: i for i, ch in enumerate(alphabet)}
    i2c = tuple(alphabet)

    clean_lines: list[list[str]] = []
    for ln in lines:
        cl = [w for raw in ln if (w := "".join(c for c in raw if c in c2i))]
        if cl:
            clean_lines.append(cl)
    all_words = [w for ln in clean_lines for w in ln]
    n_tok = len(all_words)
    n_ch = sum(len(w) for w in all_words)

    # 1. Global unigram & length-bucket unigrams
    uni = np.full(K, 0.5, dtype=np.float64)
    len_cnt = np.full((N_LEN_BUCKETS, K), 0.25, dtype=np.float64)
    cooc = np.full((K, K), 0.25, dtype=np.float64)

    sig_words: dict[str, Counter[str]] = defaultdict(Counter)
    sig_freq: Counter[str] = Counter()

    for w in all_words:
        L = len(w)
        b = _len_bucket(L)
        ids = [c2i[c] for c in w]
        for ci in ids:
            uni[ci] += 1.0
            len_cnt[b, ci] += 1.0
        if L >= 2:
            wt = 1.0 / float(L - 1)
            for p in range(L):
                cp = ids[p]
                for q in range(p + 1, L):
                    cq = ids[q]
                    cooc[cp, cq] += wt
                    cooc[cq, cp] += wt
        sig = "".join(sorted(w))
        sig_freq[sig] += 1
        sig_words[sig][w] += 1

    pi_k = uni / uni.sum()
    len_probs = len_cnt / len_cnt.sum(axis=1, keepdims=True)
    log_len_uni = np.log(np.maximum(len_probs, 1e-12))

    # Within-word pairwise co-occurrence PMI (centered & clipped to [-2.5, +2.5])
    tot_c = max(1.0, float(cooc.sum()))
    marg = cooc.sum(axis=1) / tot_c
    p_co = cooc / tot_c
    exp_co = np.maximum(np.outer(marg, marg), 1e-12)
    M_bag_pmi = np.clip(np.log(np.maximum(p_co, 1e-12) / exp_co), -2.5, 2.5)
    M_bag_pmi = 0.5 * (M_bag_pmi + M_bag_pmi.T)

    # 2. Deterministic dual-64-bit Zobrist vectors (uint64)
    rng_z = np.random.default_rng(zobrist_seed)
    z1 = rng_z.integers(1, (1 << 63) - 1, size=K, dtype=np.uint64) | np.uint64(1)
    z2 = rng_z.integers(1, (1 << 63) - 1, size=K, dtype=np.uint64) | np.uint64(1)

    # Order anagram classes by corpus frequency descending
    ordered_sigs = [s for s, _ in sig_freq.most_common()]
    n_classes = len(ordered_sigs)
    sig_to_cid = {s: i for i, s in enumerate(ordered_sigs)}
    cid_to_words = [[w for w, _ in sig_words[s].most_common(5)] for s in ordered_sigs]

    # Power-of-2 open-addressing flat hash table (load factor <= 0.35)
    cap = 1
    while cap < max(64, n_classes * 3):
        cap <<= 1
    mask = cap - 1
    ht_h1 = np.zeros(cap, dtype=np.uint64)
    ht_h2 = np.zeros(cap, dtype=np.uint64)
    ht_cid = np.full(cap, -1, dtype=np.int32)
    ht_score = np.zeros(cap, dtype=np.float64)
    ht_len = np.zeros(cap, dtype=np.int32)

    tot_sig = float(sum(sig_freq.values()))
    with np.errstate(over="ignore"):
        for cid, sig in enumerate(ordered_sigs):
            h1 = np.uint64(0)
            h2 = np.uint64(0)
            for ch in sig:
                idx = c2i[ch]
                h1 = np.uint64(h1 + z1[idx])
                h2 = np.uint64(h2 + z2[idx])
            if h1 == np.uint64(0):
                h1 = np.uint64(1)
            L = len(sig)
            # Positive hit bonus scaled by word length & smoothed log-frequency (heavier for len>=4!)
            lp_s = math.log((sig_freq[sig] + 0.5) / (tot_sig + 50.0))
            if L >= 4:
                sc = 3.2 * float(L) + 0.45 * max(-10.0, lp_s + 10.0)
            elif L == 3:
                sc = 1.6 * float(L) + 0.30 * max(-10.0, lp_s + 10.0)
            elif L == 2:
                sc = 0.7 * float(L) + 0.20 * max(-10.0, lp_s + 10.0)
            else:
                sc = 0.25 if sig_freq[sig] >= 10 else 0.0

            slot = int(h1) & mask
            while ht_h1[slot] != np.uint64(0):
                slot = (slot + 1) & mask
            ht_h1[slot] = h1
            ht_h2[slot] = h2
            ht_cid[slot] = cid
            ht_score[slot] = sc
            ht_len[slot] = L

    # 3. Cross-Word Anagram-Class Bigram LM over top M_bi classes + UNK/BOS/EOS
    m_bi_act = min(M_bi, n_classes)
    bi_unk = m_bi_act
    bi_bos = m_bi_act + 1
    bi_eos = m_bi_act + 2
    V_bi = m_bi_act + 3
    cid_to_bi = np.full(n_classes, bi_unk, dtype=np.int32)
    cid_to_bi[:m_bi_act] = np.arange(m_bi_act, dtype=np.int32)

    bi_cnt = np.zeros((V_bi, V_bi), dtype=np.float64)
    uni_bi = np.zeros(V_bi, dtype=np.float64)
    for ln in clean_lines:
        seq = [bi_bos] + [int(cid_to_bi[sig_to_cid["".join(sorted(w))]]) for w in ln] + [bi_eos]
        for i in range(len(seq) - 1):
            u_i, v_i = seq[i], seq[i + 1]
            bi_cnt[u_i, v_i] += 1.0
            uni_bi[v_i] += 1.0

    valid_next = np.zeros(V_bi, dtype=np.float64)
    valid_next[: m_bi_act + 1] = 1.0
    valid_next[bi_eos] = 1.0
    p_u = (uni_bi + 0.5 * valid_next)
    p_u /= max(1.0, float(p_u.sum()))
    disc = 0.75
    row_tot = bi_cnt.sum(axis=1, keepdims=True)
    n_pos = np.sum(bi_cnt > 0, axis=1, keepdims=True).astype(np.float64)
    lam = np.where(row_tot > 0, (disc * n_pos) / np.maximum(row_tot, 1.0), 1.0)
    P_bi = np.where(row_tot > 0, np.maximum(bi_cnt - disc, 0.0) / np.maximum(row_tot, 1.0), 0.0) + lam * p_u[None, :]
    P_bi *= valid_next[None, :]
    P_bi /= np.maximum(P_bi.sum(axis=1, keepdims=True), 1e-12)
    log2_P_bi = np.log2(np.maximum(P_bi, 1e-12))

    return AnagramLanguageModel(
        name=name,
        language=language,
        alphabet=alphabet,
        K=K,
        char2idx=c2i,
        idx2char=i2c,
        n_tokens=n_tok,
        n_chars=n_ch,
        mean_word_len=float(n_ch / max(1, n_tok)),
        pi_k=pi_k,
        log_len_uni=log_len_uni,
        M_bag_pmi=M_bag_pmi,
        z1=z1,
        z2=z2,
        ht_mask=mask,
        ht_h1=ht_h1,
        ht_h2=ht_h2,
        ht_cid=ht_cid,
        ht_score=ht_score,
        ht_len=ht_len,
        M_bi=m_bi_act,
        bi_unk=bi_unk,
        bi_bos=bi_bos,
        bi_eos=bi_eos,
        cid_to_bi=cid_to_bi,
        log2_P_bi=log2_P_bi,
        sig_to_cid=sig_to_cid,
        cid_to_words=cid_to_words,
        anagram_lex_ge4=frozenset(s for s in ordered_sigs if len(s) >= 4),
        anagram_lex_all=frozenset(ordered_sigs),
    )


# ---------------------------------------------------------------------------
# 2. Numba `@njit` Incremental Dual-Zobrist Bag-of-Letters SA & Bigram Polish
# ---------------------------------------------------------------------------
@njit(nogil=True, cache=True)
def _ht_lookup_nb(
    h1: np.uint64,
    h2: np.uint64,
    ht_mask: int,
    ht_h1: np.ndarray,
    ht_h2: np.ndarray,
    ht_cid: np.ndarray,
    ht_score: np.ndarray,
) -> tuple[int, float]:
    key1 = h1 if h1 != np.uint64(0) else np.uint64(1)
    mask_u = np.uint64(ht_mask)
    mask_i = np.int64(ht_mask)
    slot = np.int64(key1 & mask_u)
    while True:
        cur1 = ht_h1[slot]
        if cur1 == np.uint64(0):
            return -1, 0.0
        if cur1 == key1 and ht_h2[slot] == h2:
            return int(ht_cid[slot]), float(ht_score[slot])
        slot = (slot + np.int64(1)) & mask_i


@njit(nogil=True, cache=True)
def _sym_kl_single_nb(cnt_let: np.ndarray, u_tot: float, pi_tgt: np.ndarray, log_pi: np.ndarray, K: int) -> float:
    if u_tot <= 0.0:
        return 0.0
    denom = u_tot + float(K)
    acc = 0.0
    for a in range(K):
        q = (cnt_let[a] + 1.0) / denom
        if q < 1e-12:
            q = 1e-12
        acc += (q - pi_tgt[a]) * (math.log(q) - log_pi[a])
    return u_tot * acc


@njit(nogil=True, cache=True)
def _delta_kl_single_nb(
    us: float, a_old: int, a_new: int, cnt_let: np.ndarray, u_tot: float,
    pi_tgt: np.ndarray, log_pi: np.ndarray, lam_uni: float, K: int,
) -> float:
    if lam_uni <= 0.0 or us == 0.0 or u_tot <= 0.0:
        return 0.0
    denom = u_tot + float(K)
    qo0 = (cnt_let[a_old] + 1.0) / denom
    qo1 = (cnt_let[a_old] - us + 1.0) / denom
    if qo1 < 1e-12:
        qo1 = 1e-12
    qn0 = (cnt_let[a_new] + 1.0) / denom
    qn1 = (cnt_let[a_new] + us + 1.0) / denom
    po, lpo = pi_tgt[a_old], log_pi[a_old]
    pn, lpn = pi_tgt[a_new], log_pi[a_new]
    d_sym = (
        (qo1 - po) * (math.log(qo1) - lpo) - (qo0 - po) * (math.log(qo0) - lpo)
        + (qn1 - pn) * (math.log(qn1) - lpn) - (qn0 - pn) * (math.log(qn0) - lpn)
    )
    return -lam_uni * u_tot * d_sym


@njit(nogil=True, cache=True)
def _run_anagram_sa_njit(
    # Precomputed symmetric Q_cooc CSR + diag + linear U_len_score (V, K)
    q_ptr: np.ndarray,
    q_idx: np.ndarray,
    q_val: np.ndarray,
    diag_q: np.ndarray,
    u_len_score: np.ndarray,    # (V, K)
    u: np.ndarray,              # (V,)
    # CSR inverted index: symbol s -> (word_type u_id, multiplicity mult)
    sw_ptr: np.ndarray,
    sw_wid: np.ndarray,
    sw_mult: np.ndarray,
    w_freq: np.ndarray,         # (U,)
    # Initial word hashes (U,) uint64 computed from m_init
    w_h1_init: np.ndarray,
    w_h2_init: np.ndarray,
    # Target LM tables
    M_bag: np.ndarray,          # (K, K)
    pi_tgt: np.ndarray,         # (K,)
    z1: np.ndarray,             # (K,) uint64
    z2: np.ndarray,             # (K,) uint64
    ht_mask: int,
    ht_h1: np.ndarray,
    ht_h2: np.ndarray,
    ht_cid: np.ndarray,
    ht_score: np.ndarray,
    # Optimization params
    m_init: np.ndarray,
    active_syms: np.ndarray,
    r_type: np.ndarray,
    r_acc: np.ndarray,
    r_s1: np.ndarray,
    r_s2: np.ndarray,
    r_a: np.ndarray,
    sa_steps: int,
    w_cooc: float,
    w_len: float,
    w_exact: float,
    lam_uni: float,
    t_start: float,
    t_end: float,
    bijective: bool,
    K: int,
) -> tuple[np.ndarray, float]:
    V = len(m_init)
    U = len(w_freq)
    m = m_init.copy()
    w_h1 = w_h1_init.copy()
    w_h2 = w_h2_init.copy()

    # Initialize exact anagram scores per unique word type
    w_sc = np.zeros(U, dtype=np.float64)
    tot_exact = 0.0
    for wi in range(U):
        _, sc = _ht_lookup_nb(w_h1[wi], w_h2[wi], ht_mask, ht_h1, ht_h2, ht_cid, ht_score)
        w_sc[wi] = sc
        tot_exact += w_freq[wi] * sc

    # Initialize A_cooc[s, a] = sum_{t: (s,t) in Q} Q[s, t] * [m[t] == a] (symmetric Q!)
    A_cooc = np.zeros((V, K), dtype=np.float64)
    for s in range(V):
        for p in range(q_ptr[s], q_ptr[s + 1]):
            A_cooc[s, m[q_idx[p]]] += q_val[p]

    cnt_let = np.zeros(K, dtype=np.float64)
    u_tot = 0.0
    tot_len = 0.0
    tot_cooc = 0.0
    for s in range(V):
        ms = m[s]
        cnt_let[ms] += u[s]
        u_tot += u[s]
        tot_len += u_len_score[s, ms]
        for a in range(K):
            tot_cooc += A_cooc[s, a] * M_bag[ms, a]
    # Note: Q_cooc counts every unordered pair twice (both (s,t) and (t,s)), so tot_cooc has factor 2; divide by 2!
    tot_cooc *= 0.5

    log_pi = np.empty(K, dtype=np.float64)
    for a in range(K):
        pv = pi_tgt[a]
        log_pi[a] = math.log(pv if pv > 1e-12 else 1e-12)

    cur_sc = (
        w_cooc * tot_cooc
        + w_len * tot_len
        + w_exact * tot_exact
        - lam_uni * _sym_kl_single_nb(cnt_let, u_tot, pi_tgt, log_pi, K)
    )
    best_sc = cur_sc
    best_m = m.copy()

    if len(active_syms) < 2:
        return best_m, best_sc

    ratio_t = max(1e-6, t_end / max(1e-6, t_start))
    cool = math.log(ratio_t) / float(max(1, sa_steps))

    for step in range(sa_steps):
        temp = t_start * math.exp(cool * float(step))
        do_swap = bijective or (r_type[step] < 0.35)

        if not do_swap:
            s = r_s1[step]
            a_old = m[s]
            a_new = r_a[step]
            if a_new == a_old:
                continue

            # 1. Exact delta in co-occurrence score (symmetric Q, careful with diagonal self-term)
            d_co = 0.0
            for k in range(K):
                d_co += A_cooc[s, k] * (M_bag[a_new, k] - M_bag[a_old, k])
            dq_s = diag_q[s]
            if dq_s != 0.0:
                # Diagonal entry (s, s) appeared inside A_cooc[s, a_old] once (from row s),
                # contributing 0.5 * dq_s * M[m[s], m[s]] to tot_cooc.
                # Full change in 0.5 * sum Q[i,j] M[m[i], m[j]] when m[s]: a_old -> a_new:
                # Off-diag (i=s, j!=s) + (j=s, i!=s): sum_{j!=s} Q[s,j]*(M[a_new,m[j]] - M[a_old,m[j]])
                #   = d_co - dq_s*(M[a_new, a_old] - M[a_old, a_old])
                # Diag (s, s): 0.5 * dq_s * (M[a_new, a_new] - M[a_old, a_old])
                d_co = (d_co - dq_s * (M_bag[a_new, a_old] - M_bag[a_old, a_old])) + 0.5 * dq_s * (M_bag[a_new, a_new] - M_bag[a_old, a_old])

            # 2. Exact delta in length-bucket unigram score
            d_ln = u_len_score[s, a_new] - u_len_score[s, a_old]

            # 3. Exact delta in Dual-Zobrist anagram-lexicon hits
            dz1 = np.uint64(z1[a_new] - z1[a_old])
            dz2 = np.uint64(z2[a_new] - z2[a_old])
            d_ex = 0.0
            p0, p1 = sw_ptr[s], sw_ptr[s + 1]
            for p in range(p0, p1):
                wi = sw_wid[p]
                mult = np.uint64(sw_mult[p])
                nh1 = np.uint64(w_h1[wi] + mult * dz1)
                nh2 = np.uint64(w_h2[wi] + mult * dz2)
                _, nsc = _ht_lookup_nb(nh1, nh2, ht_mask, ht_h1, ht_h2, ht_cid, ht_score)
                d_ex += w_freq[wi] * (nsc - w_sc[wi])

            # 4. Exact delta in SymKL
            d_kl = _delta_kl_single_nb(u[s], a_old, a_new, cnt_let, u_tot, pi_tgt, log_pi, lam_uni, K)

            delta = w_cooc * d_co + w_len * d_ln + w_exact * d_ex + d_kl
            ra = r_acc[step]
            if ra < 1e-300:
                ra = 1e-300
            if delta >= 0.0 or (temp > 1e-6 and math.log(ra) * temp < delta):
                # Apply move
                m[s] = a_new
                cnt_let[a_old] -= u[s]
                cnt_let[a_new] += u[s]
                for p in range(q_ptr[s], q_ptr[s + 1]):
                    j = q_idx[p]
                    v = q_val[p]
                    A_cooc[j, a_old] -= v
                    A_cooc[j, a_new] += v
                for p in range(p0, p1):
                    wi = sw_wid[p]
                    mult = np.uint64(sw_mult[p])
                    w_h1[wi] = np.uint64(w_h1[wi] + mult * dz1)
                    w_h2[wi] = np.uint64(w_h2[wi] + mult * dz2)
                    _, nsc = _ht_lookup_nb(w_h1[wi], w_h2[wi], ht_mask, ht_h1, ht_h2, ht_cid, ht_score)
                    w_sc[wi] = nsc
                cur_sc += delta
                if cur_sc > best_sc:
                    best_sc = cur_sc
                    for k_i in range(V):
                        best_m[k_i] = m[k_i]
        else:
            # 2-symbol swap (s1 <-> s2) applied sequentially then rolled back if rejected
            s1, s2 = r_s1[step], r_s2[step]
            if s1 == s2:
                continue
            a1, a2 = m[s1], m[s2]
            if a1 == a2:
                continue

            # Step A: move s1: a1 -> a2
            d_co1 = 0.0
            for k in range(K):
                d_co1 += A_cooc[s1, k] * (M_bag[a2, k] - M_bag[a1, k])
            dq1 = diag_q[s1]
            if dq1 != 0.0:
                d_co1 = (d_co1 - dq1 * (M_bag[a2, a1] - M_bag[a1, a1])) + 0.5 * dq1 * (M_bag[a2, a2] - M_bag[a1, a1])
            d_ln1 = u_len_score[s1, a2] - u_len_score[s1, a1]
            dz1_1 = np.uint64(z1[a2] - z1[a1])
            dz2_1 = np.uint64(z2[a2] - z2[a1])
            d_ex1 = 0.0
            p1a, p1b = sw_ptr[s1], sw_ptr[s1 + 1]
            for p in range(p1a, p1b):
                wi = sw_wid[p]
                mult = np.uint64(sw_mult[p])
                w_h1[wi] = np.uint64(w_h1[wi] + mult * dz1_1)
                w_h2[wi] = np.uint64(w_h2[wi] + mult * dz2_1)
                _, nsc = _ht_lookup_nb(w_h1[wi], w_h2[wi], ht_mask, ht_h1, ht_h2, ht_cid, ht_score)
                d_ex1 += w_freq[wi] * (nsc - w_sc[wi])
                w_sc[wi] = nsc
            d_kl1 = _delta_kl_single_nb(u[s1], a1, a2, cnt_let, u_tot, pi_tgt, log_pi, lam_uni, K)
            m[s1] = a2
            cnt_let[a1] -= u[s1]; cnt_let[a2] += u[s1]
            for p in range(q_ptr[s1], q_ptr[s1 + 1]):
                j = q_idx[p]; v = q_val[p]
                A_cooc[j, a1] -= v; A_cooc[j, a2] += v

            # Step B: move s2: a2 -> a1
            d_co2 = 0.0
            for k in range(K):
                d_co2 += A_cooc[s2, k] * (M_bag[a1, k] - M_bag[a2, k])
            dq2 = diag_q[s2]
            if dq2 != 0.0:
                d_co2 = (d_co2 - dq2 * (M_bag[a1, a2] - M_bag[a2, a2])) + 0.5 * dq2 * (M_bag[a1, a1] - M_bag[a2, a2])
            d_ln2 = u_len_score[s2, a1] - u_len_score[s2, a2]
            dz1_2 = np.uint64(z1[a1] - z1[a2])
            dz2_2 = np.uint64(z2[a1] - z2[a2])
            d_ex2 = 0.0
            p2a, p2b = sw_ptr[s2], sw_ptr[s2 + 1]
            for p in range(p2a, p2b):
                wi = sw_wid[p]
                mult = np.uint64(sw_mult[p])
                nh1 = np.uint64(w_h1[wi] + mult * dz1_2)
                nh2 = np.uint64(w_h2[wi] + mult * dz2_2)
                _, nsc = _ht_lookup_nb(nh1, nh2, ht_mask, ht_h1, ht_h2, ht_cid, ht_score)
                d_ex2 += w_freq[wi] * (nsc - w_sc[wi])
            d_kl2 = _delta_kl_single_nb(u[s2], a2, a1, cnt_let, u_tot, pi_tgt, log_pi, lam_uni, K)

            delta = w_cooc * (d_co1 + d_co2) + w_len * (d_ln1 + d_ln2) + w_exact * (d_ex1 + d_ex2) + (d_kl1 + d_kl2)
            ra = r_acc[step]
            if ra < 1e-300:
                ra = 1e-300
            if delta >= 0.0 or (temp > 1e-6 and math.log(ra) * temp < delta):
                # Commit Step B
                m[s2] = a1
                cnt_let[a2] -= u[s2]; cnt_let[a1] += u[s2]
                for p in range(q_ptr[s2], q_ptr[s2 + 1]):
                    j = q_idx[p]; v = q_val[p]
                    A_cooc[j, a2] -= v; A_cooc[j, a1] += v
                for p in range(p2a, p2b):
                    wi = sw_wid[p]
                    mult = np.uint64(sw_mult[p])
                    w_h1[wi] = np.uint64(w_h1[wi] + mult * dz1_2)
                    w_h2[wi] = np.uint64(w_h2[wi] + mult * dz2_2)
                    _, nsc = _ht_lookup_nb(w_h1[wi], w_h2[wi], ht_mask, ht_h1, ht_h2, ht_cid, ht_score)
                    w_sc[wi] = nsc
                cur_sc += delta
                if cur_sc > best_sc:
                    best_sc = cur_sc
                    for k_i in range(V):
                        best_m[k_i] = m[k_i]
            else:
                # Roll back Step A
                m[s1] = a1
                cnt_let[a2] -= u[s1]; cnt_let[a1] += u[s1]
                for p in range(q_ptr[s1], q_ptr[s1 + 1]):
                    j = q_idx[p]; v = q_val[p]
                    A_cooc[j, a2] -= v; A_cooc[j, a1] += v
                for p in range(p1a, p1b):
                    wi = sw_wid[p]
                    mult = np.uint64(sw_mult[p])
                    w_h1[wi] = np.uint64(w_h1[wi] - mult * dz1_1)
                    w_h2[wi] = np.uint64(w_h2[wi] - mult * dz2_1)
                    _, nsc = _ht_lookup_nb(w_h1[wi], w_h2[wi], ht_mask, ht_h1, ht_h2, ht_cid, ht_score)
                    w_sc[wi] = nsc

    return best_m, best_sc


@njit(nogil=True, cache=True)
def _score_anagram_bigram_and_cov4_nb(
    m: np.ndarray,
    # Unique words as CSR symbol-bags
    ws_ptr: np.ndarray,
    ws_sym: np.ndarray,
    ws_mult: np.ndarray,
    w_len: np.ndarray,
    # Line token word-ID sequences
    ln_ptr: np.ndarray,
    ln_wid: np.ndarray,
    # Target LM tables
    z1: np.ndarray,
    z2: np.ndarray,
    ht_mask: int,
    ht_h1: np.ndarray,
    ht_h2: np.ndarray,
    ht_cid: np.ndarray,
    ht_score: np.ndarray,
    cid_to_bi: np.ndarray,
    log2_P_bi: np.ndarray,
    bi_unk: int,
    bi_bos: int,
    bi_eos: int,
) -> tuple[float, float, float]:
    """Compute (exact_anagram_cov4, anagram_bigram_bpt, exact_hit_score_per_tok) in pure Numba."""
    U = len(w_len)
    w_bi = np.empty(U, dtype=np.int32)
    w_is_hit4 = np.zeros(U, dtype=np.int8)
    w_hit_sc = np.zeros(U, dtype=np.float64)

    for wi in range(U):
        h1 = np.uint64(0)
        h2 = np.uint64(0)
        for p in range(ws_ptr[wi], ws_ptr[wi + 1]):
            let = m[ws_sym[p]]
            mult = np.uint64(ws_mult[p])
            h1 = np.uint64(h1 + mult * z1[let])
            h2 = np.uint64(h2 + mult * z2[let])
        cid, sc = _ht_lookup_nb(h1, h2, ht_mask, ht_h1, ht_h2, ht_cid, ht_score)
        w_hit_sc[wi] = sc
        if cid >= 0:
            w_bi[wi] = cid_to_bi[cid]
            if w_len[wi] >= 4:
                w_is_hit4[wi] = 1
        else:
            w_bi[wi] = bi_unk

    n_lines = len(ln_ptr) - 1
    tot_lp = 0.0
    tot_trans = 0
    tot_chars = 0
    hit4_chars = 0
    tot_sc = 0.0
    tot_tok = 0

    for li in range(n_lines):
        a = ln_ptr[li]
        b = ln_ptr[li + 1]
        if a >= b:
            continue
        prev = bi_bos
        for p in range(a, b):
            wi = ln_wid[p]
            cur = w_bi[wi]
            tot_lp += log2_P_bi[prev, cur]
            tot_trans += 1
            prev = cur
            L = w_len[wi]
            tot_chars += L
            if w_is_hit4[wi] == 1:
                hit4_chars += L
            tot_sc += w_hit_sc[wi]
            tot_tok += 1
        tot_lp += log2_P_bi[prev, bi_eos]
        tot_trans += 1

    cov4 = float(hit4_chars) / float(max(1, tot_chars))
    bpt = -tot_lp / float(max(1, tot_trans))
    sc_per_tok = tot_sc / float(max(1, tot_tok))
    return cov4, bpt, sc_per_tok


@njit(nogil=True, cache=True)
def _eval_anagram_perm_null_nb(
    m: np.ndarray,
    perms: np.ndarray,          # (n_null, K)
    ws_ptr: np.ndarray,
    ws_sym: np.ndarray,
    ws_mult: np.ndarray,
    w_len: np.ndarray,
    w_freq_te: np.ndarray,
    z1: np.ndarray,
    z2: np.ndarray,
    ht_mask: int,
    ht_h1: np.ndarray,
    ht_h2: np.ndarray,
    ht_cid: np.ndarray,
    ht_score: np.ndarray,
    tot_chars_te: int,
) -> np.ndarray:
    n_null = perms.shape[0]
    U = len(w_len)
    out = np.empty(n_null, dtype=np.float64)
    inv_tc = 1.0 / float(max(1, tot_chars_te))
    for ni in range(n_null):
        perm = perms[ni]
        h4 = 0.0
        for wi in range(U):
            if w_len[wi] < 4 or w_freq_te[wi] <= 0.0:
                continue
            h1 = np.uint64(0)
            h2 = np.uint64(0)
            for p in range(ws_ptr[wi], ws_ptr[wi + 1]):
                let = perm[m[ws_sym[p]]]
                mult = np.uint64(ws_mult[p])
                h1 = np.uint64(h1 + mult * z1[let])
                h2 = np.uint64(h2 + mult * z2[let])
            cid, _ = _ht_lookup_nb(h1, h2, ht_mask, ht_h1, ht_h2, ht_cid, ht_score)
            if cid >= 0:
                h4 += w_freq_te[wi] * float(w_len[wi])
        out[ni] = h4 * inv_tc
    return out


# ---------------------------------------------------------------------------
# 3. Bag-of-Symbols Packing, Solver Driver, & Strict Out-of-Sample Evaluation
# ---------------------------------------------------------------------------
def _pack_tokenized_lines_for_anagram(
    lines_syms: Sequence[Sequence[Sequence[int]]],
    V: int,
    lm: AnagramLanguageModel,
) -> dict[str, Any]:
    """Pack symbol-segmented lines into unique bag-of-symbols word types, Q_cooc CSR, U_len, and CSR inverted index."""
    # Map each unique symbol-bag (sorted tuple of (sym, mult)) to word_type id
    bag_to_wid: dict[tuple[tuple[int, int], ...], int] = {}
    bags: list[tuple[tuple[int, int], ...]] = []
    w_len_l: list[int] = []
    w_freq_l: list[float] = []
    ln_ptr_l: list[int] = [0]
    ln_wid_l: list[int] = []

    for ln in lines_syms:
        for syms in ln:
            if not syms:
                continue
            cnt = Counter(syms)
            bag = tuple(sorted(cnt.items()))
            wid = bag_to_wid.get(bag)
            if wid is None:
                wid = len(bags)
                bag_to_wid[bag] = wid
                bags.append(bag)
                w_len_l.append(len(syms))
                w_freq_l.append(0.0)
            w_freq_l[wid] += 1.0
            ln_wid_l.append(wid)
        ln_ptr_l.append(len(ln_wid_l))

    U = len(bags)
    w_len = np.asarray(w_len_l, dtype=np.int32)
    w_freq = np.asarray(w_freq_l, dtype=np.float64)

    # CSR: word -> (sym, mult), and inverted CSR: sym -> (wid, mult)
    ws_ptr_l = [0]
    ws_sym_l: list[int] = []
    ws_mult_l: list[int] = []
    sym_to_w: list[list[tuple[int, int]]] = [[] for _ in range(V)]

    Q = np.zeros((V, V), dtype=np.float64)
    u = np.zeros(V, dtype=np.float64)
    u_len_cnt = np.zeros((V, N_LEN_BUCKETS), dtype=np.float64)

    for wid, bag in enumerate(bags):
        f = w_freq[wid]
        L = int(w_len[wid])
        b = _len_bucket(L)
        for s, mult in bag:
            ws_sym_l.append(s)
            ws_mult_l.append(mult)
            sym_to_w[s].append((wid, mult))
            u[s] += f * float(mult)
            u_len_cnt[s, b] += f * float(mult)
        ws_ptr_l.append(len(ws_sym_l))
        if L >= 2:
            wt = f / float(L - 1)
            for idx_a, (sa, ma) in enumerate(bag):
                if ma >= 2:
                    # Ordered pairs (p != q) of same symbol: ma * (ma - 1)
                    Q[sa, sa] += wt * float(ma * (ma - 1))
                for sb, mb in bag[idx_a + 1 :]:
                    val = wt * float(ma * mb)
                    Q[sa, sb] += val
                    Q[sb, sa] += val

    sw_ptr_l = [0]
    sw_wid_l: list[int] = []
    sw_mult_l: list[int] = []
    for s in range(V):
        for wid, mult in sym_to_w[s]:
            sw_wid_l.append(wid)
            sw_mult_l.append(mult)
        sw_ptr_l.append(len(sw_wid_l))

    # Build Q CSR
    q_ptr_l = [0]
    q_idx_l: list[int] = []
    q_val_l: list[float] = []
    for i in range(V):
        nz = np.nonzero(Q[i])[0]
        for j in nz:
            q_idx_l.append(int(j))
            q_val_l.append(float(Q[i, j]))
        q_ptr_l.append(len(q_idx_l))

    u_len_score = u_len_cnt @ lm.log_len_uni  # (V, K)

    return {
        "U": U,
        "w_len": w_len,
        "w_freq": w_freq,
        "ws_ptr": np.asarray(ws_ptr_l, dtype=np.int32),
        "ws_sym": np.asarray(ws_sym_l, dtype=np.int32),
        "ws_mult": np.asarray(ws_mult_l, dtype=np.int32),
        "sw_ptr": np.asarray(sw_ptr_l, dtype=np.int32),
        "sw_wid": np.asarray(sw_wid_l, dtype=np.int32),
        "sw_mult": np.asarray(sw_mult_l, dtype=np.int32),
        "ln_ptr": np.asarray(ln_ptr_l, dtype=np.int32),
        "ln_wid": np.asarray(ln_wid_l, dtype=np.int32),
        "q_ptr": np.asarray(q_ptr_l, dtype=np.int32),
        "q_idx": np.asarray(q_idx_l, dtype=np.int32),
        "q_val": np.asarray(q_val_l, dtype=np.float64),
        "diag_q": np.diag(Q).copy(),
        "Q_dense": Q,
        "u": u,
        "u_len_score": u_len_score,
        "bags": bags,
    }


def _compute_initial_hashes(
    m: np.ndarray,
    pack: dict[str, Any],
    lm: AnagramLanguageModel,
) -> tuple[np.ndarray, np.ndarray]:
    U = pack["U"]
    h1 = np.zeros(U, dtype=np.uint64)
    h2 = np.zeros(U, dtype=np.uint64)
    z1, z2 = lm.z1, lm.z2
    ws_ptr, ws_sym, ws_mult = pack["ws_ptr"], pack["ws_sym"], pack["ws_mult"]
    with np.errstate(over="ignore"):
        for wi in range(U):
            s1 = np.uint64(0)
            s2 = np.uint64(0)
            for p in range(ws_ptr[wi], ws_ptr[wi + 1]):
                let = int(m[ws_sym[p]])
                mult = np.uint64(ws_mult[p])
                s1 = np.uint64(s1 + mult * z1[let])
                s2 = np.uint64(s2 + mult * z2[let])
            h1[wi] = s1
            h2[wi] = s2
    return h1, h2


def solve_anagram_cipher(
    train_lines: Sequence[Sequence[str]],
    test_lines: Sequence[Sequence[str]],
    lm: AnagramLanguageModel,
    *,
    symbol_mode: str = "anagram_glyph",  # "anagram_glyph" or "anagram_mdl"
    alphabet_tok: str = "eva",
    seed: int = SEED_PRIMARY,
    n_restarts: int = 24,
    sa_steps: int = 26000,
    gt_test_lines: Sequence[Sequence[str]] | None = None,
    n_null: int = N_NULL_ANAGRAM,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    K = lm.K
    tok_mode = "v101" if alphabet_tok == "v101" else "eva"
    tr_g_lines = [[tokenize_glyphs(w, tok_mode) for w in ln if w] for ln in train_lines]
    te_g_lines = [[tokenize_glyphs(w, tok_mode) for w in ln if w] for ln in test_lines]
    tr_g_lines = [[gw for gw in ln if gw] for ln in tr_g_lines if any(ln)]
    te_g_lines = [[gw for gw in ln if gw] for ln in te_g_lines if any(ln)]

    tok_cnt = Counter(gw for ln in tr_g_lines for gw in ln)
    single_glyphs = sorted({(g,) for gw in tok_cnt for g in gw})
    n_tr_tok = sum(len(ln) for ln in tr_g_lines)

    # Choose candidate symbol inventories
    if symbol_mode == "anagram_glyph":
        inv_cands = [("single_char", len(single_glyphs))]
    elif symbol_mode == "anagram_mdl":
        inv_cands = []
        for tv in (50, 68):
            if tv > len(single_glyphs):
                inv_cands.append((f"unigram_v{tv}", tv))
        if not inv_cands:
            inv_cands = [("single_char", len(single_glyphs))]
    else:
        raise ValueError(f"Unknown symbol_mode: {symbol_mode}")

    best_inv_obj = -1e18
    best_inv: dict[str, Any] = {}

    for ci, (cname, tv) in enumerate(inv_cands):
        if cname == "single_char":
            vocab = list(single_glyphs)
            logp = {c: -math.log(max(1, len(vocab))) for c in vocab}
            seg_fn = lambda gw: [(g,) for g in gw]
            is_bij = (len(vocab) == K)
        else:
            vocab, logp = _fit_unigram_lm_chunks_glyphs(tok_cnt, target_v=tv, max_chunk_len=4, n_em_iters=5)
            seg_cache: dict[tuple[str, ...], list[tuple[str, ...]]] = {}
            def seg_fn(gw, _lp=logp, _sc=seg_cache):
                r = _sc.get(gw)
                if r is None:
                    r = _viterbi_segment_glyphs(gw, _lp, max_len=4)
                    _sc[gw] = r
                return r
            is_bij = False

        sym2id = {s: i for i, s in enumerate(vocab)}
        V = len(vocab)
        tr_sym_lines = [[[sym2id[c] for c in seg_fn(gw) if c in sym2id] for gw in ln] for ln in tr_g_lines]
        pack_tr = _pack_tokenized_lines_for_anagram(tr_sym_lines, V, lm)
        u = pack_tr["u"]
        mean_len_tr = float(u.sum() / max(1, n_tr_tok))

        min_cnt = 1 if is_bij else (8 if n_tr_tok >= 3000 else 3)
        active = np.arange(V, dtype=np.int32) if is_bij else np.argsort(-u)
        if not is_bij:
            active = active[u[active] >= min_cnt].astype(np.int32)
            if len(active) < min(K, V):
                active = np.argsort(-u)[: min(max(K, 14), V)].astype(np.int32)
        act_w = np.sqrt(np.maximum(u[active], 1.0))
        act_p = act_w / max(1e-9, float(act_w.sum()))

        rng = np.random.default_rng(seed + 1000 * ci)
        w_cooc, w_len_w, w_exact, lam_uni = 0.85, 0.55, 1.00, 1.10

        stage1_cands: list[tuple[float, np.ndarray]] = []
        n_rs = n_restarts if len(inv_cands) == 1 else max(14, n_restarts // len(inv_cands) + 4)
        for r in range(n_rs):
            if r == 0 or r % 3 == 0:
                # Frequency-tier init
                order = np.argsort(-u)
                if is_bij and V == K:
                    t_ord = np.argsort(-lm.pi_k)
                    m0 = np.empty(V, dtype=np.int32)
                    for rk, s in enumerate(order):
                        m0[s] = int(t_ord[rk])
                    for _ in range(max(2, K // 4)):
                        i1 = int(rng.integers(0, K))
                        i2 = min(K - 1, max(0, i1 + int(rng.integers(-4, 5))))
                        m0[order[i1]], m0[order[i2]] = m0[order[i2]], m0[order[i1]]
                else:
                    rem = lm.pi_k * max(1.0, float(u.sum())) * rng.uniform(0.82, 1.18, size=K)
                    m0 = np.empty(V, dtype=np.int32)
                    for s in order:
                        a = int(np.argmax(rem))
                        m0[s] = a
                        rem[a] -= u[s]
            else:
                m0 = rng.permutation(K).astype(np.int32) if (is_bij and V == K) else rng.choice(K, size=V, p=lm.pi_k).astype(np.int32)

            h1_0, h2_0 = _compute_initial_hashes(m0, pack_tr, lm)
            r_type = rng.random(sa_steps)
            r_acc = rng.random(sa_steps)
            r_s1 = rng.choice(active, size=sa_steps, p=act_p).astype(np.int32)
            r_s2 = rng.choice(active, size=sa_steps, p=act_p).astype(np.int32)
            r_a = rng.integers(0, K, size=sa_steps).astype(np.int32)

            m_opt, sc_opt = _run_anagram_sa_njit(
                pack_tr["q_ptr"], pack_tr["q_idx"], pack_tr["q_val"], pack_tr["diag_q"],
                pack_tr["u_len_score"], u,
                pack_tr["sw_ptr"], pack_tr["sw_wid"], pack_tr["sw_mult"], pack_tr["w_freq"],
                h1_0, h2_0,
                lm.M_bag_pmi, lm.pi_k, lm.z1, lm.z2,
                lm.ht_mask, lm.ht_h1, lm.ht_h2, lm.ht_cid, lm.ht_score,
                m0, active, r_type, r_acc, r_s1, r_s2, r_a,
                sa_steps, w_cooc, w_len_w, w_exact, lam_uni, 8.0, 0.05, is_bij, K,
            )
            stage1_cands.append((sc_opt, m_opt))

        stage1_cands.sort(key=lambda x: x[0], reverse=True)

        # Stage 2: Cross-Word Anagram-Bigram + Exact-Cov4 Greedy Polish on top-6 distinct restarts
        best_s2_obj = -1e18
        best_m = stage1_cands[0][1]
        seen_b: set[bytes] = set()
        n_pol = 0
        for _, mc in stage1_cands:
            kb = mc.tobytes()
            if kb in seen_b:
                continue
            seen_b.add(kb)
            m_cur = mc.copy()
            cov4_c, bpt_c, sct_c = _score_anagram_bigram_and_cov4_nb(
                m_cur, pack_tr["ws_ptr"], pack_tr["ws_sym"], pack_tr["ws_mult"], pack_tr["w_len"],
                pack_tr["ln_ptr"], pack_tr["ln_wid"], lm.z1, lm.z2,
                lm.ht_mask, lm.ht_h1, lm.ht_h2, lm.ht_cid, lm.ht_score,
                lm.cid_to_bi, lm.log2_P_bi, lm.bi_unk, lm.bi_bos, lm.bi_eos,
            )
            cur_obj = 3.0 * cov4_c + 0.25 * sct_c - 0.35 * bpt_c
            # 2 passes of greedy coordinate / swap polish
            for _ in range(2):
                imp = False
                if is_bij:
                    for i1 in range(len(active)):
                        s1 = int(active[i1])
                        for i2 in range(i1 + 1, len(active)):
                            s2 = int(active[i2])
                            a1, a2 = int(m_cur[s1]), int(m_cur[s2])
                            m_cur[s1], m_cur[s2] = a2, a1
                            c4, bp, st = _score_anagram_bigram_and_cov4_nb(
                                m_cur, pack_tr["ws_ptr"], pack_tr["ws_sym"], pack_tr["ws_mult"], pack_tr["w_len"],
                                pack_tr["ln_ptr"], pack_tr["ln_wid"], lm.z1, lm.z2,
                                lm.ht_mask, lm.ht_h1, lm.ht_h2, lm.ht_cid, lm.ht_score,
                                lm.cid_to_bi, lm.log2_P_bi, lm.bi_unk, lm.bi_bos, lm.bi_eos,
                            )
                            obj = 3.0 * c4 + 0.25 * st - 0.35 * bp
                            if obj > cur_obj + 1e-5:
                                cur_obj = obj
                                imp = True
                            else:
                                m_cur[s1], m_cur[s2] = a1, a2
                else:
                    for s_i in active[:80]:
                        s = int(s_i)
                        orig = int(m_cur[s])
                        best_a = orig
                        for a in range(K):
                            if a == orig:
                                continue
                            m_cur[s] = a
                            c4, bp, st = _score_anagram_bigram_and_cov4_nb(
                                m_cur, pack_tr["ws_ptr"], pack_tr["ws_sym"], pack_tr["ws_mult"], pack_tr["w_len"],
                                pack_tr["ln_ptr"], pack_tr["ln_wid"], lm.z1, lm.z2,
                                lm.ht_mask, lm.ht_h1, lm.ht_h2, lm.ht_cid, lm.ht_score,
                                lm.cid_to_bi, lm.log2_P_bi, lm.bi_unk, lm.bi_bos, lm.bi_eos,
                            )
                            obj = 3.0 * c4 + 0.25 * st - 0.35 * bp
                            if obj > cur_obj + 1e-5:
                                cur_obj = obj
                                best_a = a
                                imp = True
                        m_cur[s] = best_a
                if not imp:
                    break
            if cur_obj > best_s2_obj:
                best_s2_obj = cur_obj
                best_m = m_cur.copy()
            n_pol += 1
            if n_pol >= 6:
                break

        len_pen = 1.5 if (mean_len_tr < LEN_RATIO_GATE * lm.mean_word_len) else 0.0
        inv_score = best_s2_obj - len_pen
        if inv_score > best_inv_obj:
            best_inv_obj = inv_score
            best_inv = {
                "cname": cname, "vocab": vocab, "sym2id": sym2id, "seg_fn": seg_fn,
                "m": best_m, "is_bij": is_bij, "n_active": int(len(active)), "u_train": u,
            }

    # --- Strict Out-of-Sample Evaluation on Disjoint test_lines ---
    vocab = best_inv["vocab"]
    sym2id = best_inv["sym2id"]
    seg_fn = best_inv["seg_fn"]
    m_best = best_inv["m"]
    V = len(vocab)
    default_let = int(np.argmax(lm.pi_k))

    te_sym_lines: list[list[list[int]]] = []
    dec_sig_lines: list[list[str]] = []
    default_sym = int(np.argmax(best_inv["u_train"])) if "u_train" in best_inv else 0
    for ln in te_g_lines:
        sl_ln: list[list[int]] = []
        ds_ln: list[str] = []
        for gw in ln:
            segs = seg_fn(gw)
            sids = [sym2id[c] if c in sym2id else default_sym for c in segs]
            if not sids:
                sids = [default_sym]
            sl_ln.append(sids)
            lets = [lm.idx2char[int(m_best[s])] if s < V else lm.idx2char[default_let] for s in sids]
            ds_ln.append("".join(sorted(lets)))
        te_sym_lines.append(sl_ln)
        dec_sig_lines.append(ds_ln)

    pack_te = _pack_tokenized_lines_for_anagram(te_sym_lines, V, lm)
    tot_chars_te = int(sum(len(w) for ln in dec_sig_lines for w in ln))
    tot_toks_te = int(sum(len(ln) for ln in dec_sig_lines))
    mean_dec_len = float(tot_chars_te / max(1, tot_toks_te))

    obs_cov4, obs_bi_bpt, _ = _score_anagram_bigram_and_cov4_nb(
        m_best, pack_te["ws_ptr"], pack_te["ws_sym"], pack_te["ws_mult"], pack_te["w_len"],
        pack_te["ln_ptr"], pack_te["ln_wid"], lm.z1, lm.z2,
        lm.ht_mask, lm.ht_h1, lm.ht_h2, lm.ht_cid, lm.ht_score,
        lm.cid_to_bi, lm.log2_P_bi, lm.bi_unk, lm.bi_bos, lm.bi_eos,
    )

    # Independent Python exact verification of cov4 & unique matched signatures
    ge4_sigs = [s for ln in dec_sig_lines for s in ln if len(s) >= 4]
    valid_ge4 = [s for s in ge4_sigs if s in lm.anagram_lex_ge4]
    py_cov4 = float(sum(len(s) for s in valid_ge4) / max(1, tot_chars_te))
    assert abs(py_cov4 - obs_cov4) < 1e-9, f"Zobrist vs exact anagram cov4 mismatch: {obs_cov4} vs {py_cov4}"
    uniq_valid_ge4 = len(set(valid_ge4))
    n_distinct_letters = len(set("".join(w for ln in dec_sig_lines for w in ln)))

    # Null 1: 200 random letter-key permutations on held-out anagram_cov4
    rng_ev = np.random.default_rng(seed + 42_000)
    perms = np.empty((n_null, K), dtype=np.int32)
    for ni in range(n_null):
        perms[ni] = rng_ev.permutation(K)
    null_cov4 = _eval_anagram_perm_null_nb(
        m_best, perms, pack_te["ws_ptr"], pack_te["ws_sym"], pack_te["ws_mult"],
        pack_te["w_len"], pack_te["w_freq"], lm.z1, lm.z2,
        lm.ht_mask, lm.ht_h1, lm.ht_h2, lm.ht_cid, lm.ht_score, tot_chars_te,
    )
    nh_mu = float(np.mean(null_cov4))
    nh_sd = max(1e-6, float(np.std(null_cov4, ddof=1)))
    z_hit4 = float((obs_cov4 - nh_mu) / nh_sd)
    k_h4 = int(np.sum(null_cov4 >= obs_cov4 - 1e-12))
    p_hit4, p_hit4_str = perm_p_bound(k_h4, n_null)

    # Null 2: 200 within-line word-order shuffles on Cross-Word Anagram-Class Bigram LM
    te_bi_lines: list[np.ndarray] = []
    for ln in dec_sig_lines:
        arr = np.array(
            [int(lm.cid_to_bi[lm.sig_to_cid[s]]) if s in lm.sig_to_cid else lm.bi_unk for s in ln],
            dtype=np.int32,
        )
        if len(arr) > 0:
            te_bi_lines.append(arr)

    def _bi_bpt(arr_lines: Sequence[np.ndarray]) -> float:
        lp = 0.0
        nt = 0
        mat = lm.log2_P_bi
        bos, eos = lm.bi_bos, lm.bi_eos
        for a in arr_lines:
            L = len(a)
            lp += float(mat[bos, a[0]])
            if L > 1:
                lp += float(np.sum(mat[a[:-1], a[1:]]))
            lp += float(mat[a[-1], eos])
            nt += L + 1
        return float(-lp / max(1, nt))

    py_bi_bpt = _bi_bpt(te_bi_lines)
    assert abs(py_bi_bpt - obs_bi_bpt) < 1e-9, f"Bigram BPT mismatch: {obs_bi_bpt} vs {py_bi_bpt}"

    null_bi = np.empty(n_null, dtype=np.float64)
    for ni in range(n_null):
        shuf = [rng_ev.permutation(a) if len(a) > 1 else a for a in te_bi_lines]
        null_bi[ni] = _bi_bpt(shuf)
    nb_mu = float(np.mean(null_bi))
    nb_sd = max(1e-6, float(np.std(null_bi, ddof=1)))
    d_bi_bpt = float(nb_mu - obs_bi_bpt)  # positive = real word order beats shuffled!
    z_bi_shuf = float(d_bi_bpt / nb_sd)
    k_bi = int(np.sum(null_bi <= obs_bi_bpt + 1e-12))
    p_bi_shuf, p_bi_shuf_str = perm_p_bound(k_bi, n_null)

    # Ground-truth bag-of-letters accuracy (positives only)
    gt_bag_char_acc = float("nan")
    if gt_test_lines is not None:
        m_ch = tot_gt = 0
        for g_ln, d_ln in zip(gt_test_lines, dec_sig_lines):
            for gw, ds in zip(g_ln, d_ln):
                cg = Counter(gw)
                cd = Counter(ds)
                m_ch += sum((cg & cd).values())
                tot_gt += max(len(gw), len(ds))
        gt_bag_char_acc = float(m_ch / max(1, tot_gt))

    # Verbatim first-5 held-out decoded lines showing matched lexicon anagram candidates
    first5: list[dict[str, str]] = []
    for i in range(min(5, len(test_lines))):
        ct_l = test_lines[i]
        ds_l = dec_sig_lines[i] if i < len(dec_sig_lines) else []
        cand_strs = []
        for sig in ds_l:
            cid = lm.sig_to_cid.get(sig)
            if cid is not None:
                cands = lm.cid_to_words[cid][:2]
                cand_strs.append("/".join(cands))
            else:
                cand_strs.append(f"[{sig}]")
        rec = {
            "line_idx_holdout": str(i),
            "ciphertext": " ".join(ct_l),
            "sorted_decoded": " ".join(ds_l),
            "anagram_candidates": " ".join(cand_strs),
        }
        if gt_test_lines is not None and i < len(gt_test_lines):
            rec["gt_plaintext"] = " ".join(gt_test_lines[i])
        first5.append(rec)

    len_ratio = float(mean_dec_len / max(1e-9, lm.mean_word_len))
    passes_self_gate = bool(
        (n_distinct_letters >= MIN_DISTINCT_LETTERS)
        and (len_ratio >= LEN_RATIO_GATE)
        and (uniq_valid_ge4 >= 15)
        and (z_hit4 >= 4.0)
        and (obs_cov4 >= 0.10)
        and (z_bi_shuf >= 3.0)
    )

    return {
        "symbol_mode": symbol_mode,
        "selected_inventory": best_inv["cname"],
        "n_symbols_active": best_inv["n_active"],
        "n_test_chars": tot_chars_te,
        "n_distinct_letters_used": n_distinct_letters,
        "mean_decoded_len": round(mean_dec_len, 3),
        "len_ratio": round(len_ratio, 3),
        "uniq_valid_ge4_sigs": uniq_valid_ge4,
        "anagram_cov4": obs_cov4,
        "null_cov4_mean": nh_mu,
        "z_anagram_hit4": z_hit4,
        "p_anagram_hit4": p_hit4,
        "p_anagram_hit4_str": p_hit4_str,
        "anagram_bigram_bpt": obs_bi_bpt,
        "anagram_bigram_dBpt": d_bi_bpt,
        "z_anagram_bigram_shuf": z_bi_shuf,
        "p_anagram_bigram_shuf": p_bi_shuf,
        "p_anagram_bigram_shuf_str": p_bi_shuf_str,
        "gt_bag_char_acc": gt_bag_char_acc,
        "passes_self_gate": passes_self_gate,
        "first5_heldout_samples": first5,
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 4. Mandatory < 1e-9 Parity Verification of Incremental Dual-Zobrist SA
# ---------------------------------------------------------------------------
def verify_anagram_zobrist_parity(*, seed: int = SEED_PRIMARY) -> dict[str, Any]:
    """Verify Numba incremental Dual-Zobrist + Q_cooc + U_len + SymKL matches brute-force Python (< 1e-9)."""
    cel = load_control_corpus("latin_pharma_celsus_v")
    cel_lines = wrap_tokens_into_lines([w for r in cel.tokens if (w := normalize_23(r))], seed=42)
    lm = build_anagram_lm(cel_lines, alphabet=ALPHA_23, name="parity_celsus_ana", language="Latin")

    pliny = load_control_corpus("latin_herbal_pliny_nh20").tokens
    pos = generate_anagram_mono_positive(pliny, n_match=1200, seed=seed, language="Latin", corpus_id="parity_mono")
    tr_c, _, _, _ = split_train_test_lines(pos.lines, pos.gt_line_plaintexts, train_frac=0.80)
    tr_g = [[tokenize_glyphs(w, "eva") for w in ln if w] for ln in tr_c]
    vocab = sorted({(g,) for ln in tr_g for gw in ln for g in gw})
    sym2id = {s: i for i, s in enumerate(vocab)}
    V = len(vocab)
    tr_s = [[[sym2id[(g,)] for g in gw] for gw in ln] for ln in tr_g]
    pack = _pack_tokenized_lines_for_anagram(tr_s, V, lm)

    rng = np.random.default_rng(seed + 77)
    m0 = rng.permutation(lm.K).astype(np.int32) if V == lm.K else rng.integers(0, lm.K, size=V).astype(np.int32)
    h1_0, h2_0 = _compute_initial_hashes(m0, pack, lm)
    active = np.arange(V, dtype=np.int32)
    steps = 4000
    r_type = rng.random(steps)
    r_acc = rng.random(steps)
    r_s1 = rng.choice(active, size=steps).astype(np.int32)
    r_s2 = rng.choice(active, size=steps).astype(np.int32)
    r_a = rng.integers(0, lm.K, size=steps).astype(np.int32)

    w_cooc, w_len_w, w_exact, lam_uni = 0.85, 0.55, 1.0, 1.10
    # Test BOTH homophonic (bijective=False) AND bijective (bijective=True)
    diffs = {}
    for bij_flag in (False, True):
        m_nb, sc_nb = _run_anagram_sa_njit(
            pack["q_ptr"], pack["q_idx"], pack["q_val"], pack["diag_q"],
            pack["u_len_score"], pack["u"],
            pack["sw_ptr"], pack["sw_wid"], pack["sw_mult"], pack["w_freq"],
            h1_0, h2_0,
            lm.M_bag_pmi, lm.pi_k, lm.z1, lm.z2,
            lm.ht_mask, lm.ht_h1, lm.ht_h2, lm.ht_cid, lm.ht_score,
            m0, active, r_type, r_acc, r_s1, r_s2, r_a,
            steps, w_cooc, w_len_w, w_exact, lam_uni, 5.0, 0.05, bij_flag, lm.K,
        )
        # Independent brute-force Python recomputation of full score for m_nb
        # 1. Exact cooc: 0.5 * sum_{s,t} Q[s,t] * M_bag[m[s], m[t]]
        Q = pack["Q_dense"]
        co_ref = 0.5 * float(np.sum(Q * lm.M_bag_pmi[np.ix_(m_nb, m_nb)]))
        # 2. Exact len score
        ln_ref = float(np.sum(pack["u_len_score"][np.arange(V), m_nb]))
        # 3. Exact anagram hits by literal Python string sorting (zero hashing!)
        ex_ref = 0.0
        n_hash_mismatch = 0
        h1_chk, h2_chk = _compute_initial_hashes(m_nb, pack, lm)
        for wid, bag in enumerate(pack["bags"]):
            chars = []
            for s, mult in bag:
                chars.extend([lm.idx2char[int(m_nb[s])]] * mult)
            sig = "".join(sorted(chars))
            cid_py = lm.sig_to_cid.get(sig, -1)
            cid_ht, sc_ht = _ht_lookup_nb(h1_chk[wid], h2_chk[wid], lm.ht_mask, lm.ht_h1, lm.ht_h2, lm.ht_cid, lm.ht_score)
            if cid_py != cid_ht:
                n_hash_mismatch += 1
            if cid_py >= 0:
                ex_ref += pack["w_freq"][wid] * sc_ht
        # 4. Exact SymKL
        cnt_l = np.zeros(lm.K, dtype=np.float64)
        for s in range(V):
            cnt_l[int(m_nb[s])] += pack["u"][s]
        ut = float(pack["u"].sum())
        log_pi = np.log(np.maximum(lm.pi_k, 1e-12))
        q_v = (cnt_l + 1.0) / (ut + float(lm.K))
        kl_ref = ut * float(np.sum((q_v - lm.pi_k) * (np.log(np.maximum(q_v, 1e-12)) - log_pi)))

        sc_ref = w_cooc * co_ref + w_len_w * ln_ref + w_exact * ex_ref - lam_uni * kl_ref
        diff = abs(float(sc_nb) - sc_ref)
        assert n_hash_mismatch == 0, f"Dual-Zobrist hash mismatch count={n_hash_mismatch}"
        assert diff < 1e-9, f"Anagram SA parity FAILED (bijective={bij_flag}): diff={diff}"
        diffs[f"bij_{bij_flag}_score_diff"] = diff
        diffs[f"bij_{bij_flag}_hash_mismatches"] = n_hash_mismatch

    diffs["all_passed"] = True
    return diffs


# ---------------------------------------------------------------------------
# 5. Synthetic Anagram Positive Control Generators
# ---------------------------------------------------------------------------
def generate_anagram_mono_positive(
    plaintext_tokens: Sequence[str],
    *,
    n_match: int,
    seed: int,
    language: str,
    corpus_id: str,
) -> LabeledCorpus:
    """Monoalphabetic substitution + alphabetical letter sorting inside EVERY ciphertext word."""
    rng = random.Random(seed + 4201)
    plain_a = list(ALPHA_23)
    cipher_a = list(ALPHA_23)
    rng.shuffle(cipher_a)
    enc = dict(zip(plain_a, cipher_a))

    pt_used: list[str] = []
    ct_sorted: list[str] = []
    for raw in plaintext_tokens:
        w = normalize_23(raw)
        if not w:
            continue
        pt_used.append(w)
        # Encrypt then sort characters inside every word alphabetically!
        ct_sorted.append("".join(sorted(enc[c] for c in w)))
        if len(ct_sorted) == n_match:
            break

    ct_lines = wrap_tokens_into_lines(ct_sorted, seed=seed + 11_000)
    gt_lines: list[list[str]] = []
    pos = 0
    for ln in ct_lines:
        gt_lines.append(pt_used[pos : pos + len(ln)])
        pos += len(ln)

    return LabeledCorpus(
        corpus_id=corpus_id,
        ground_truth_has_language=True,
        language=language,
        seed=seed,
        n_tokens=len(ct_sorted),
        lines=ct_lines,
        gt_line_plaintexts=gt_lines,
        metadata={"alphabet": "eva", "anagram_transform": "mono_sorted"},
    )


def generate_anagram_homo_positive(
    plaintext_tokens: Sequence[str],
    *,
    n_match: int,
    seed: int,
    language: str,
    corpus_id: str,
) -> LabeledCorpus:
    """Verbose homophonic S2 EVA chunks + random internal chunk shuffling inside EVERY ciphertext word."""
    rng = random.Random(seed + 4202)
    pool = list(_VERBOSE_CHUNKS_POOL)
    rng.shuffle(pool)
    hom: dict[str, list[str]] = {}
    cur = 0
    for ch in ALPHA_23:
        k = _HOMOPHONE_COUNTS[ch]
        hom[ch] = pool[cur : cur + k]
        cur += k

    pt_used: list[str] = []
    ct_shuf: list[str] = []
    for raw in plaintext_tokens:
        w = normalize_23(raw)
        if not w:
            continue
        pt_used.append(w)
        chunks = [rng.choice(hom[c]) for c in w]
        rng.shuffle(chunks)  # Scramble internal chunk order!
        ct_shuf.append("".join(chunks))
        if len(ct_shuf) == n_match:
            break

    ct_lines = wrap_tokens_into_lines(ct_shuf, seed=seed + 12_000)
    gt_lines: list[list[str]] = []
    pos = 0
    for ln in ct_lines:
        gt_lines.append(pt_used[pos : pos + len(ln)])
        pos += len(ln)

    return LabeledCorpus(
        corpus_id=corpus_id,
        ground_truth_has_language=True,
        language=language,
        seed=seed,
        n_tokens=len(ct_shuf),
        lines=ct_lines,
        gt_line_plaintexts=gt_lines,
        metadata={"alphabet": "eva", "anagram_transform": "homo_chunk_shuffled"},
    )


# ---------------------------------------------------------------------------
# 6. Parallel Worker Pool & Full Track 4.2 Execution
# ---------------------------------------------------------------------------
_W42_LMS: dict[str, AnagramLanguageModel] = {}
_W42_VOY: dict[str, LabeledCorpus] = {}
_W42_PLINY: tuple[str, ...] = ()
_W42_IT14_HEAD: tuple[str, ...] = ()


def _load_all_anagram_lms() -> dict[str, AnagramLanguageModel]:
    out: dict[str, AnagramLanguageModel] = {}
    cel = load_control_corpus("latin_pharma_celsus_v")
    cel_lines = wrap_tokens_into_lines([w for r in cel.tokens if (w := normalize_23(r))], seed=42)
    out["latin_celsus_v"] = build_anagram_lm(cel_lines, alphabet=ALPHA_23, name="latin_celsus_v", language="Latin")

    it14 = load_control_corpus("italian_recipes_sec14")
    it_tail = wrap_tokens_into_lines([w for r in it14.tokens[IT14_TAIL_START:] if (w := normalize_23(r))], seed=43)
    out["it14_tail"] = build_anagram_lm(it_tail, alphabet=ALPHA_23, name="it14_tail", language="Italian_14c")

    de_raw = DE_ENHG_PATH.read_text(encoding="utf-8", errors="replace").split()
    de_lines = wrap_tokens_into_lines([w for r in de_raw if (w := normalize_23(r))], seed=44)
    out["de_enhg_1490"] = build_anagram_lm(de_lines, alphabet=ALPHA_23, name="de_enhg_1490", language="German_ENHG_1490")

    ne = prepare_non_european_corpora(force_rebuild=False)
    for lk, cdata in ne["corpora"].items():
        if cdata.get("status") != "verified_clean":
            continue
        out[cdata["lm_name"]] = build_anagram_lm(
            cdata["lm_lines"], alphabet=cdata["alphabet"], name=cdata["lm_name"], language=lk,
        )
    return out


def _init_worker_42() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMBA_NUM_THREADS"] = "1"
    global _W42_LMS, _W42_VOY, _W42_PLINY, _W42_IT14_HEAD
    _W42_LMS = _load_all_anagram_lms()
    _W42_VOY = {**load_voynich_units_sprint4("ZL3b"), **load_voynich_units_sprint4("v101")}
    _W42_PLINY = load_control_corpus("latin_herbal_pliny_nh20").tokens
    _W42_IT14_HEAD = load_control_corpus("italian_recipes_sec14").tokens[:IT14_HEAD_END]


def _worker_42_job(job: dict[str, Any]) -> dict[str, Any]:
    kind = job["kind"]
    lm = _W42_LMS[job["lm_name"]]
    smode = job["symbol_mode"]
    seed = int(job["seed"])

    if kind == "pos_mono_latin":
        corp = generate_anagram_mono_positive(_W42_PLINY, n_match=6000, seed=seed, language="Latin", corpus_id="Pos_Anagram_Mono_Latin")
    elif kind == "pos_homo_latin":
        corp = generate_anagram_homo_positive(_W42_PLINY, n_match=6000, seed=seed, language="Latin", corpus_id="Pos_Anagram_Homo_Latin")
    elif kind == "pos_mono_it14":
        corp = generate_anagram_mono_positive(_W42_IT14_HEAD, n_match=6000, seed=seed, language="Italian_14c", corpus_id="Pos_Anagram_It14")
    elif kind == "neg_s4":
        corp = generate_s4_labeled(n_match=6000, seed=seed)
        corp.corpus_id = "Neg_S4_cardan"
    elif kind == "neg_s6":
        corp = generate_s6_labeled(n_match=6000, seed=seed)
        corp.corpus_id = "Neg_S6_markov"
    elif kind == "neg_sloane":
        corp, tr_c, te_c = load_sloane_30seed_split(seed=seed)
        corp.corpus_id = "Neg_Sloane_MS3188"
        res = solve_anagram_cipher(tr_c, te_c, lm, symbol_mode=smode, alphabet_tok="eva", seed=seed)
        res.update({"kind": kind, "corpus_id": corp.corpus_id, "lm_name": lm.name, "seed": seed, "n_tokens": corp.n_tokens})
        if not job.get("keep_samples", False):
            res.pop("first5_heldout_samples", None)
        return res
    elif kind == "voy":
        corp = _W42_VOY[job["unit_id"]]
    else:
        raise ValueError(f"Unknown job kind: {kind}")

    tr_c, te_c, _, te_g = split_train_test_lines(corp.lines, corp.gt_line_plaintexts, train_frac=0.80)
    alpha = str(corp.metadata.get("alphabet", "eva"))
    res = solve_anagram_cipher(tr_c, te_c, lm, symbol_mode=smode, alphabet_tok=alpha, seed=seed, gt_test_lines=te_g)
    res.update({"kind": kind, "corpus_id": corp.corpus_id, "lm_name": lm.name, "seed": seed, "n_tokens": corp.n_tokens})
    if not job.get("keep_samples", False):
        res.pop("first5_heldout_samples", None)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Hunter Sprint 4 Track 4.2: Within-Word Anagram Cryptanalysis")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print("[Track 4.2] Running mandatory Dual-Zobrist < 1e-9 parity verification...", flush=True)
    parity = verify_anagram_zobrist_parity(seed=SEED_PRIMARY)
    print(f"  Dual-Zobrist Parity PASS: {parity}", flush=True)

    all_lms = _load_all_anagram_lms()
    euro_lms = ("latin_celsus_v", "it14_tail", "de_enhg_1490")
    ne_lms = [k for k in all_lms if k not in euro_lms]

    # --- Phase 1: 10-Seed Calibration (Positives + S4/S6/Sloane Negatives) ---
    cal_jobs: list[dict[str, Any]] = []
    # 3 Positive controls x 10 seeds
    for sd in SEEDS_10:
        cal_jobs.append({"kind": "pos_mono_latin", "lm_name": "latin_celsus_v", "symbol_mode": "anagram_glyph", "seed": sd, "keep_samples": sd == SEED_PRIMARY})
        cal_jobs.append({"kind": "pos_homo_latin", "lm_name": "latin_celsus_v", "symbol_mode": "anagram_mdl", "seed": sd, "keep_samples": sd == SEED_PRIMARY})
        cal_jobs.append({"kind": "pos_mono_it14", "lm_name": "it14_tail", "symbol_mode": "anagram_glyph", "seed": sd, "keep_samples": sd == SEED_PRIMARY})
    # Negatives (S4, S6, Sloane) x 10 seeds x 3 Euro LMs (anagram_glyph + anagram_mdl on S6/S4)
    for lname in euro_lms:
        for sd in SEEDS_10:
            for nk in ("neg_s4", "neg_s6", "neg_sloane"):
                cal_jobs.append({"kind": nk, "lm_name": lname, "symbol_mode": "anagram_glyph", "seed": sd, "keep_samples": (sd == SEED_PRIMARY and nk == "neg_s6")})
            # Also calibrate anagram_mdl negative ceiling on S6 & S4 (5 seeds each)
            if sd in SEEDS_FOLLOWUP_5:
                cal_jobs.append({"kind": "neg_s6", "lm_name": lname, "symbol_mode": "anagram_mdl", "seed": sd, "keep_samples": False})
                cal_jobs.append({"kind": "neg_s4", "lm_name": lname, "symbol_mode": "anagram_mdl", "seed": sd, "keep_samples": False})
    # Non-European negative ceilings (S6 x 5 seeds per non-Euro LM)
    for lname in ne_lms:
        for sd in SEEDS_FOLLOWUP_5:
            cal_jobs.append({"kind": "neg_s6", "lm_name": lname, "symbol_mode": "anagram_glyph", "seed": sd, "keep_samples": sd == SEED_PRIMARY})
            cal_jobs.append({"kind": "neg_s6", "lm_name": lname, "symbol_mode": "anagram_mdl", "seed": sd, "keep_samples": False})

    print(f"[Track 4.2] Phase 1 Calibration: running {len(cal_jobs)} jobs across {args.workers} workers...", flush=True)
    cal_results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker_42) as ex:
        for idx, r in enumerate(ex.map(_worker_42_job, cal_jobs), 1):
            cal_results.append(r)
            if r["seed"] == SEED_PRIMARY or idx % 30 == 0:
                print(
                    f"  [CAL {idx:03d}/{len(cal_jobs)}] {r['corpus_id']:<24s} | {r['symbol_mode']:<13s} | {r['lm_name']:<20s} | s={r['seed']} | "
                    f"cov4={r['anagram_cov4']:.3f}(Z={r['z_anagram_hit4']:+.1f}) "
                    f"bi_dBpt={r['anagram_bigram_dBpt']:+.3f}(Z={r['z_anagram_bigram_shuf']:+.1f}) "
                    f"bagAcc={r['gt_bag_char_acc']:.3f} gate={r['passes_self_gate']}",
                    flush=True,
                )

    # Summarize positive power & compute 10-seed negative ceilings per (lm_name, symbol_mode)
    neg_ceilings: dict[str, dict[str, float]] = {}
    neg_by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in cal_results:
        if r["kind"].startswith("neg_"):
            neg_by_key[f"{r['lm_name']}|{r['symbol_mode']}"].append(r)
    for key, rows in sorted(neg_by_key.items()):
        neg_ceilings[key] = {
            "n_neg_runs": len(rows),
            "n_fp_self_gate": sum(1 for x in rows if x["passes_self_gate"]),
            "max_cov4": float(max(x["anagram_cov4"] for x in rows)),
            "max_z_hit4": float(max(x["z_anagram_hit4"] for x in rows)),
            "max_bi_dBpt": float(max(x["anagram_bigram_dBpt"] for x in rows)),
            "max_z_bi_shuf": float(max(x["z_anagram_bigram_shuf"] for x in rows)),
        }
        c = neg_ceilings[key]
        print(
            f"  [NEG CEIL {key:<34s}] n={c['n_neg_runs']:2d} FP={c['n_fp_self_gate']} "
            f"max_cov4={c['max_cov4']:.3f}(Z={c['max_z_hit4']:+.1f}) "
            f"max_bi_dBpt={c['max_bi_dBpt']:+.3f}(Z={c['max_z_bi_shuf']:+.1f})",
            flush=True,
        )

    pos_summary: dict[str, dict[str, Any]] = {}
    for pk in ("pos_mono_latin", "pos_homo_latin", "pos_mono_it14"):
        rows = [r for r in cal_results if r["kind"] == pk]
        pos_summary[pk] = {
            "n_seeds": len(rows),
            "power_self_gate": float(sum(1 for x in rows if x["passes_self_gate"]) / max(1, len(rows))),
            "mean_bag_char_acc": float(np.mean([x["gt_bag_char_acc"] for x in rows])),
            "sd_bag_char_acc": float(np.std([x["gt_bag_char_acc"] for x in rows], ddof=1)),
            "mean_cov4": float(np.mean([x["anagram_cov4"] for x in rows])),
            "mean_z_hit4": float(np.mean([x["z_anagram_hit4"] for x in rows])),
            "mean_bi_dBpt": float(np.mean([x["anagram_bigram_dBpt"] for x in rows])),
            "mean_z_bi_shuf": float(np.mean([x["z_anagram_bigram_shuf"] for x in rows])),
        }
        ps = pos_summary[pk]
        print(
            f"  [POS SUMMARY {pk:<16s}] power={ps['power_self_gate']:.2f} "
            f"bagAcc={ps['mean_bag_char_acc']:.3f}±{ps['sd_bag_char_acc']:.3f} "
            f"cov4={ps['mean_cov4']:.3f}(Z={ps['mean_z_hit4']:+.1f}) "
            f"bi_Z={ps['mean_z_bi_shuf']:+.1f}",
            flush=True,
        )

    # --- Phase 2: Blind Voynich Strike (`ZL3b-n` & `v101` x Euro & Non-Euro LMs x glyph & mdl) ---
    voy_units = (
        "Voy_ZL3b_CurrierB_full", "Voy_ZL3b_CurrierA_full", "Voy_ZL3b_H2_B", "Voy_ZL3b_H3_B", "Voy_ZL3b_H1_A",
        "Voy_v101_CurrierB_full", "Voy_v101_CurrierA_full", "Voy_v101_H2_B", "Voy_v101_H3_B", "Voy_v101_H1_A",
    )
    voy_jobs: list[dict[str, Any]] = []
    # Euro LMs: all 10 units x 3 LMs x 2 symbol modes (glyph & mdl)
    for uid in voy_units:
        for lname in euro_lms:
            for smode in ("anagram_glyph", "anagram_mdl"):
                voy_jobs.append({"kind": "voy", "unit_id": uid, "lm_name": lname, "symbol_mode": smode, "seed": SEED_PRIMARY, "keep_samples": True})
    # Non-Euro LMs: 4 full units (CurB & CurA in ZL3b & v101) x 3 Non-Euro LMs x 2 symbol modes
    for uid in ("Voy_ZL3b_CurrierB_full", "Voy_ZL3b_CurrierA_full", "Voy_v101_CurrierB_full", "Voy_v101_CurrierA_full"):
        for lname in ne_lms:
            for smode in ("anagram_glyph", "anagram_mdl"):
                voy_jobs.append({"kind": "voy", "unit_id": uid, "lm_name": lname, "symbol_mode": smode, "seed": SEED_PRIMARY, "keep_samples": True})

    print(f"[Track 4.2] Phase 2 Blind Voynich Strike: running {len(voy_jobs)} cells across {args.workers} workers...", flush=True)
    voy_results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker_42) as ex:
        for idx, r in enumerate(ex.map(_worker_42_job, voy_jobs), 1):
            ceil = neg_ceilings.get(f"{r['lm_name']}|{r['symbol_mode']}", {})
            beats_cov4 = (r["anagram_cov4"] > ceil.get("max_cov4", 0.15)) and (r["z_anagram_hit4"] >= 4.0)
            beats_bi = (r["anagram_bigram_dBpt"] > ceil.get("max_bi_dBpt", 0.05)) and (r["z_anagram_bigram_shuf"] > max(3.0, ceil.get("max_z_bi_shuf", 3.0)))
            r["beats_neg_cov4"] = bool(beats_cov4)
            r["beats_neg_bigram"] = bool(beats_bi)
            # User's strict cross-word anti-mirage escalation guard: MUST beat BOTH cov4/Z_hit4 AND cross-word bigram!
            r["escalated"] = bool(r["passes_self_gate"] and beats_cov4 and beats_bi)
            voy_results.append(r)
            if r["escalated"] or idx % 14 == 0 or r["z_anagram_hit4"] >= 4.0:
                print(
                    f"  [VOY {idx:02d}/{len(voy_jobs)}] {r['corpus_id']:<24s} | {r['symbol_mode']:<13s} | {r['lm_name']:<20s} | "
                    f"cov4={r['anagram_cov4']:.3f}(Z={r['z_anagram_hit4']:+.1f}) "
                    f"bi_dBpt={r['anagram_bigram_dBpt']:+.3f}(Z={r['z_anagram_bigram_shuf']:+.1f}) esc={r['escalated']}",
                    flush=True,
                )

    # BH-FDR over all Voynich Track 4.2 cells
    if voy_results:
        _, q_h4, _, _ = multipletests([r["p_anagram_hit4"] for r in voy_results], alpha=0.05, method="fdr_bh")
        _, q_bi, _, _ = multipletests([r["p_anagram_bigram_shuf"] for r in voy_results], alpha=0.05, method="fdr_bh")
        for r, qh, qb in zip(voy_results, q_h4, q_bi):
            r["q_anagram_hit4"] = float(qh)
            r["q_anagram_bigram_shuf"] = float(qb)

    # Collect verbatim first-5 lines for positives, S6 negatives, and top Voynich hits
    verbatim: dict[str, Any] = {}
    for r in cal_results:
        if "first5_heldout_samples" in r:
            tag = f"{r['corpus_id']}|{r['symbol_mode']}|{r['lm_name']}"
            verbatim[tag] = {
                "cov4": r["anagram_cov4"], "z_hit4": r["z_anagram_hit4"],
                "z_bi": r["z_anagram_bigram_shuf"], "bagAcc": r["gt_bag_char_acc"],
                "first5": r.pop("first5_heldout_samples"),
            }
    # Top Voynich hit per LM
    by_lm_top: dict[str, dict[str, Any]] = {}
    for r in voy_results:
        lnm = r["lm_name"]
        if lnm not in by_lm_top or r["z_anagram_hit4"] > by_lm_top[lnm]["z_anagram_hit4"]:
            by_lm_top[lnm] = r
    for lnm, r in sorted(by_lm_top.items()):
        tag = f"TOP_VOY|{r['corpus_id']}|{r['symbol_mode']}|{lnm}"
        verbatim[tag] = {
            "cov4": r["anagram_cov4"], "z_hit4": r["z_anagram_hit4"],
            "z_bi": r["z_anagram_bigram_shuf"], "escalated": r["escalated"],
            "first5": r.get("first5_heldout_samples", []),
        }
    for r in voy_results:
        r.pop("first5_heldout_samples", None)

    n_esc = sum(1 for r in voy_results if r["escalated"])
    total_neg_fp = sum(c["n_fp_self_gate"] for c in neg_ceilings.values())
    total_neg_runs = sum(c["n_neg_runs"] for c in neg_ceilings.values())

    payload = {
        "track": "4.2_anagram_cipher",
        "zobrist_parity": parity,
        "pos_summary": pos_summary,
        "neg_ceilings": neg_ceilings,
        "total_neg_fp": total_neg_fp,
        "total_neg_runs": total_neg_runs,
        "n_voy_cells": len(voy_results),
        "n_voy_escalated": n_esc,
        "cal_results": cal_results,
        "voy_results": voy_results,
        "verbatim_samples": verbatim,
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
    }

    json_path = LOGS_DIR / "track_4_2_anagram_cipher.json"
    txt_path = LOGS_DIR / "track_4_2_anagram_cipher.txt"
    json_path.write_text(json.dumps(sanitize_json(payload), indent=2), encoding="utf-8")

    # Human-readable raw log
    lines_out = [
        "=== TRACK 4.2 — WITHIN-WORD ANAGRAM / SORTED-LETTER CRYPTANALYSIS ===",
        f"Runtime: {payload['total_runtime_sec']:.1f}s | Dual-Zobrist Parity: {parity}",
        f"Neg FP: {total_neg_fp}/{total_neg_runs} | Voynich Escalated (cov4 + cross-word bigram guard): {n_esc}/{len(voy_results)}",
        "",
        "--- POSITIVE CONTROL 10-SEED CALIBRATION ---",
    ]
    for pk, ps in pos_summary.items():
        lines_out.append(
            f"  {pk:<18s} | power={ps['power_self_gate']:.2f} | bagAcc={ps['mean_bag_char_acc']:.3f}±{ps['sd_bag_char_acc']:.3f} | "
            f"cov4={ps['mean_cov4']:.3f}(Z={ps['mean_z_hit4']:+.2f}) | bi_dBpt={ps['mean_bi_dBpt']:+.3f}(Z={ps['mean_z_bi_shuf']:+.2f})"
        )
    lines_out.append("")
    lines_out.append("--- NEGATIVE CONTROL CEILINGS ---")
    for key, c in sorted(neg_ceilings.items()):
        lines_out.append(
            f"  {key:<35s} | n={c['n_neg_runs']:2d} FP={c['n_fp_self_gate']} | "
            f"max_cov4={c['max_cov4']:.3f}(Z={c['max_z_hit4']:+.2f}) | "
            f"max_bi_dBpt={c['max_bi_dBpt']:+.3f}(Z={c['max_z_bi_shuf']:+.2f})"
        )
    lines_out.append("")
    lines_out.append("--- BLIND VOYNICH STRIKE ---")
    for r in voy_results:
        lines_out.append(
            f"  {r['corpus_id']:<24s} | {r['symbol_mode']:<13s} | {r['lm_name']:<20s} | "
            f"cov4={r['anagram_cov4']:.3f}(Z={r['z_anagram_hit4']:+.2f}, q={r['q_anagram_hit4']:.3f}) | "
            f"bi_dBpt={r['anagram_bigram_dBpt']:+.3f}(Z={r['z_anagram_bigram_shuf']:+.2f}, q={r['q_anagram_bigram_shuf']:.3f}) | "
            f"esc={r['escalated']}"
        )
    lines_out.append("")
    lines_out.append("--- VERBATIM FIRST-5 HELD-OUT DECODED LINES (WITH ANAGRAM CANDIDATES) ---")
    for tag, vd in verbatim.items():
        lines_out.append(f"\n[{tag}] cov4={vd['cov4']:.3f} Z_hit4={vd['z_hit4']:+.2f} Z_bi={vd['z_bi']:+.2f}")
        for fl in vd["first5"]:
            gt_s = f" | GT={fl['gt_plaintext'][:60]}" if "gt_plaintext" in fl else ""
            lines_out.append(
                f"  L{fl['line_idx_holdout']}: CT={fl['ciphertext'][:45]} -> ANA={fl['anagram_candidates'][:70]}{gt_s}"
            )
    txt_path.write_text("\n".join(lines_out) + "\n", encoding="utf-8")

    # Isolated ledger rows
    script_rel = "experiments/hunter_sprints/sprint4_showdown/track_4_2_anagram_cipher.py"
    stdout_rel = "experiments/hunter_sprints/sprint4_showdown/logs/track_4_2_anagram_cipher.txt"
    ledger_rows = [
        {
            "Claim_ID": "S4_T42_VOY_ESCALATED",
            "Track": "4.2",
            "Metric": "anagram_voynich_escalated_cov4_and_bigram",
            "Value": f"{n_esc}/{len(voy_results)}",
            "CI_or_SD": f"neg_FP={total_neg_fp}/{total_neg_runs}",
            "p_value": "NA",
            "q_BH_FDR": "NA",
            "Script_Path": script_rel,
            "Seed": "42..51",
            "Raw_Stdout_File": stdout_rel,
        },
    ]
    for pk, ps in pos_summary.items():
        ledger_rows.append({
            "Claim_ID": f"S4_T42_CAL_{pk}",
            "Track": "4.2",
            "Metric": "anagram_positive_10seed_power_and_bagAcc",
            "Value": f"power={ps['power_self_gate']:.2f}; bagAcc={ps['mean_bag_char_acc']:.3f}; cov4={ps['mean_cov4']:.3f}; Z_hit4={ps['mean_z_hit4']:+.2f}; Z_bi={ps['mean_z_bi_shuf']:+.2f}",
            "CI_or_SD": f"SD_bagAcc={ps['sd_bag_char_acc']:.3f}",
            "p_value": f"p < 1/{N_NULL_ANAGRAM + 1}",
            "q_BH_FDR": "NA_cal",
            "Script_Path": script_rel,
            "Seed": "42..51",
            "Raw_Stdout_File": stdout_rel,
        })
    if voy_results:
        best_v = max(voy_results, key=lambda x: x["z_anagram_hit4"])
        ledger_rows.append({
            "Claim_ID": "S4_T42_VOY_MAX_ZHIT4",
            "Track": "4.2",
            "Metric": f"max_voynich_anagram_Z_hit4 ({best_v['corpus_id']}|{best_v['symbol_mode']}|{best_v['lm_name']})",
            "Value": f"cov4={best_v['anagram_cov4']:.3f}; Z_hit4={best_v['z_anagram_hit4']:+.2f}; Z_bi={best_v['z_anagram_bigram_shuf']:+.2f}",
            "CI_or_SD": f"esc={best_v['escalated']}",
            "p_value": best_v["p_anagram_hit4_str"],
            "q_BH_FDR": f"{best_v['q_anagram_hit4']:.4f}",
            "Script_Path": script_rel,
            "Seed": "42",
            "Raw_Stdout_File": stdout_rel,
        })
    append_sprint4_ledger_rows(ledger_rows, replace_track="4.2")
    print(f"[Track 4.2] DONE in {payload['total_runtime_sec']:.1f}s -> {txt_path}", flush=True)


if __name__ == "__main__":
    main()
