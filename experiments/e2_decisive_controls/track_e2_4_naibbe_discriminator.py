"""Track E2.4 — Naibbe-vs-Cardan Discriminator Search (Closing E1's ZERO_POWER Blind Spot).

Calibrates an 11-discriminator suite separating S3_naibbe_2025_official (Pliny Latin &
14th-c. Italian) from S4_cardan_slot_table across 10 seeds (42..51, N_match = 6,000,
N_perms = 1,000). Discriminators are strictly separated into:
  - LOCAL_STREAM (8): D1a, D1b, D2a, D2b, D2c, D4a, D4b, D4c (cross-space / sequential)
  - MACRO_TOPICAL (3): D3a, D3b, D3c (non-stationarity / burstiness / topic drift)

STRICT HARD GATE (AND):
  A discriminator is ONLY evaluated on Voynich (ZL3b-n & v101) if it first achieves:
    power(S3_naibbe_2025_official [Pliny Latin]) >= 0.80
    AND power(S3_naibbe_2025_official_it14 [14c Italian]) >= 0.80
    AND false_positive(S4_cardan_slot_table) == 0.00 (0/10 seeds).
  Any discriminator failing the Hard Gate is marked GATE_BLOCKED (UNVERIFIED_POWER)
  and is structurally prevented from running on Voynich.
"""

from __future__ import annotations

import math
import os
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf as sm_acf

from experiments.e1_calibration.control_texts import load_control_corpus
from experiments.e1_calibration.schemes import (
    generate_s3_naibbe,
    generate_s4_cardan_slot_table,
)
from experiments.e2_decisive_controls import E2_N_MATCH, E2_N_PERMS, E2_SEEDS
from experiments.e2_decisive_controls.common import (
    CANONICAL_V101_PATH,
    CANONICAL_ZL_PATH,
    extract_clean_running_lines,
    load_canonical,
    mean_sd,
    slice_exact_n_lines,
    tokenize_glyphs,
)
from voynich_lab.ledger import perm_p_bound

# Hard Gate thresholds (pre-registered strict AND gate)
HARD_GATE_MIN_POWER = 0.80
HARD_GATE_MAX_FP = 0.00
SEED_DETECT_MIN_Z = 3.0
SEED_DETECT_MAX_P = 0.01

DISCRIMINATOR_SPECS: tuple[dict[str, str], ...] = (
    {"id": "D1a_CrossSpace_Char1_MI", "category": "LOCAL_STREAM", "desc": "Cross-space last-1 -> first-1 glyph MI"},
    {"id": "D1b_CrossSpace_Boundary2_MI", "category": "LOCAL_STREAM", "desc": "Cross-space last-2 -> first-2 glyph MI"},
    {"id": "D2a_SlotNorm_Bigram_MI", "category": "LOCAL_STREAM", "desc": "Slot-normalized token bigram MI"},
    {"id": "D2b_SlotNorm_Trigram_Gain", "category": "LOCAL_STREAM", "desc": "Slot-normalized trigram entropy reduction"},
    {"id": "D2c_CrossBoundary_SlotAffix_MI", "category": "LOCAL_STREAM", "desc": "Cross-space SuffixSlot(t) -> PrefixSlot(t+1) MI"},
    {"id": "D2d_CrossSpace_Spectral_CA3", "category": "LOCAL_STREAM", "desc": "Cross-space SuffixSlot->PrefixSlot top-3 CA inertia"},
    {"id": "D2e_TokenBigram_Spectral_CA3", "category": "LOCAL_STREAM", "desc": "Alphabet-agnostic top-40 token bigram top-3 CA inertia"},
    {"id": "D3a_Burstiness_Fano", "category": "MACRO_TOPICAL", "desc": "Block burstiness mean Fano factor (freq 5..40)"},
    {"id": "D3b_RareStem_Recurrence", "category": "MACRO_TOPICAL", "desc": "Cross-paragraph same-folio rare-stem recurrence"},
    {"id": "D3c_Topic_Autocorr_Lag1_5", "category": "MACRO_TOPICAL", "desc": "Block TF cosine autocorrelation Lag-1..Lag-5"},
    {"id": "D4a_WordLen_Autocorr_Lag1", "category": "LOCAL_STREAM", "desc": "Adjacent token glyph-length Lag-1 ACF"},
    {"id": "D4b_Zlib_Compress_Delta", "category": "LOCAL_STREAM", "desc": "Space-joined stream LZ77/zlib compressibility delta"},
    {"id": "D4c_NoSpace_Zlib_Delta", "category": "LOCAL_STREAM", "desc": "Space-stripped stream LZ77/zlib compressibility delta"},
    {"id": "D4d_CrossSpace_CharLM_Gain", "category": "LOCAL_STREAM", "desc": "Held-out cross-space Suffix->Prefix LM log2 gain"},
)

DISCRIMINATOR_CATEGORY: dict[str, str] = {s["id"]: s["category"] for s in DISCRIMINATOR_SPECS}


# ---------------------------------------------------------------------------
# Fast Vectorized Helpers for MI, Slot Signatures, Within-Line Shuffles & Zlib
# ---------------------------------------------------------------------------
def _discrete_mi_bits(x: np.ndarray, y: np.ndarray, nx: int, ny: int) -> float:
    """Exact discrete mutual information I(X; Y) in bits via 1D bincount."""
    n = len(x)
    if n == 0:
        return 0.0
    joint = np.bincount(x * ny + y, minlength=nx * ny).reshape(nx, ny).astype(np.float64)
    p_xy = joint / n
    p_x = p_xy.sum(axis=1, keepdims=True)
    p_y = p_xy.sum(axis=0, keepdims=True)
    nz = p_xy > 0.0
    denom = p_x @ p_y
    return float(np.sum(p_xy[nz] * np.log2(p_xy[nz] / denom[nz])))


def _cond_entropy_trigram_bits(a: np.ndarray, b: np.ndarray, c: np.ndarray, k: int) -> float:
    """Empirical conditional entropy H(C | A, B) in bits over compact alphabet size k."""
    n = len(a)
    if n == 0:
        return 0.0
    ab = a * k + b
    abc = ab * k + c
    c_ab = np.bincount(ab, minlength=k * k).astype(np.float64)
    c_abc = np.bincount(abc, minlength=k * k * k).astype(np.float64)
    p_ab = c_ab[c_ab > 0] / n
    p_abc = c_abc[c_abc > 0] / n
    h_ab = float(-np.sum(p_ab * np.log2(p_ab)))
    h_abc = float(-np.sum(p_abc * np.log2(p_abc)))
    return h_abc - h_ab


def _within_line_shuffle_indices(line_lengths: Sequence[int], rng: np.random.Generator) -> np.ndarray:
    """Edge-preserving within-line shuffle: pins INIT (pos 0) and FINAL (last pos) of every line
    and permutes strictly interior tokens line[1:-1].

    Mathematical guarantee: preserves exact marginal distributions of X (line[:-1]) and Y (line[1:]),
    and holds Voynich's line-initial gallows, line-final -m, shortening, and U-Shape 100% invariant
    so line-edge structure can never leak a false cross-space signal.
    """
    total = sum(line_lengths)
    perm = np.arange(total, dtype=np.int32)
    cursor = 0
    for ln in line_lengths:
        if ln >= 4:
            # Pin pos 0 (INIT) and pos ln-1 (FINAL); shuffle strictly interior positions 1..ln-2
            perm[cursor + 1 : cursor + ln - 1] = (cursor + 1) + rng.permutation(ln - 2)
        cursor += ln
    return perm


def _spectral_ca_top_r(x: np.ndarray, y: np.ndarray, nx: int, ny: int, top_r: int = 3) -> float:
    """Top-r Correspondence Analysis inertia (sum of top-r squared singular values of Pearson residuals).

    Concentrates low-rank cross-boundary linguistic dependencies (vowel/consonant alternation,
    high-frequency plaintext bigrams) into top_r spectral modes instead of diluting across nx*ny cells.
    """
    n = len(x)
    if n == 0:
        return 0.0
    obs = np.bincount(x * ny + y, minlength=nx * ny).reshape(nx, ny).astype(np.float64)
    row_s = obs.sum(axis=1, keepdims=True)
    col_s = obs.sum(axis=0, keepdims=True)
    exp = (row_s @ col_s) / n
    mask = exp > 1e-12
    resid = np.zeros_like(obs)
    resid[mask] = (obs[mask] - exp[mask]) / np.sqrt(exp[mask])
    svals = np.linalg.svd(resid, compute_uv=False)
    r = min(top_r, len(svals))
    return float(np.sum(svals[:r] ** 2))


def _heldout_cross_boundary_ll_gain(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    nx: int,
    ny: int,
    alpha: float = 1.0,
) -> float:
    """Out-of-sample cross-boundary log2-likelihood gain (bits/pair) over marginal Y baseline."""
    if len(x_tr) == 0 or len(x_te) == 0:
        return 0.0
    joint = np.bincount(x_tr * ny + y_tr, minlength=nx * ny).reshape(nx, ny).astype(np.float64)
    row_tot = joint.sum(axis=1, keepdims=True)
    p_y_given_x = (joint + alpha) / (row_tot + alpha * ny)

    y_counts = joint.sum(axis=0)
    p_y_marg = (y_counts + alpha) / (y_counts.sum() + alpha * ny)

    ll_cond = np.log2(p_y_given_x[x_te, y_te]).mean()
    ll_marg = np.log2(p_y_marg[y_te]).mean()
    return float(ll_cond - ll_marg)


def _adjacent_pair_positions(line_lengths: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Return index arrays (pos_left, pos_right) for all within-line adjacent token pairs."""
    left_list: list[int] = []
    right_list: list[int] = []
    cursor = 0
    for ln in line_lengths:
        for j in range(ln - 1):
            left_list.append(cursor + j)
            right_list.append(cursor + j + 1)
        cursor += ln
    return np.array(left_list, dtype=np.int32), np.array(right_list, dtype=np.int32)


def _adjacent_triple_positions(line_lengths: Sequence[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return index arrays (pos_0, pos_1, pos_2) for all within-line adjacent token triples."""
    p0: list[int] = []
    p1: list[int] = []
    p2: list[int] = []
    cursor = 0
    for ln in line_lengths:
        for j in range(ln - 2):
            p0.append(cursor + j)
            p1.append(cursor + j + 1)
            p2.append(cursor + j + 2)
        cursor += ln
    return np.array(p0, dtype=np.int32), np.array(p1, dtype=np.int32), np.array(p2, dtype=np.int32)


def _encode_top_m(items: Sequence[str], max_classes: int = 24) -> tuple[np.ndarray, int]:
    """Map string features to top-(max_classes-1) IDs + 1 OTHER bucket for unbiased discrete MI."""
    counts = Counter(items)
    top = [k for k, _ in counts.most_common(max_classes - 1)]
    m = {k: i for i, k in enumerate(top)}
    other = len(top)
    arr = np.array([m.get(it, other) for it in items], dtype=np.int32)
    n_cls = other + (1 if len(counts) > len(top) else 0)
    return arr, max(2, n_cls)


def _slot_prefix_suffix(gw: tuple[str, ...], alphabet: str) -> tuple[str, str, str]:
    """Alphabet-aware compact (prefix_slot, stem_slot, suffix_slot) extractor."""
    if not gw:
        return ("", "", "")
    if alphabet == "eva":
        w = "".join(gw)
        pre = ""
        for p in ("qo", "ch", "sh", "ok", "ot", "cth", "ckh", "cph", "cfh", "d", "s", "o", "y", "k", "t", "p", "f", "l", "r"):
            if w.startswith(p) and len(w) > len(p):
                pre = p
                break
        suf = ""
        for s in ("aiin", "ain", "eedy", "edy", "eey", "ey", "dy", "iin", "in", "ol", "or", "al", "ar", "am", "an", "hy", "ky", "ty", "y", "l", "r", "m", "n", "s", "d"):
            if w.endswith(s) and len(w) > len(s):
                suf = s
                break
        mid = w[len(pre) : len(w) - len(suf)] if len(pre) + len(suf) < len(w) else w
        return (pre or w[0], mid or w, suf or w[-1])

    # Alphabet-agnostic (v101 / general): first 1-2 glyphs, interior stem, last 1-2 glyphs
    pre = "".join(gw[:2]) if len(gw) >= 3 else gw[0]
    suf = "".join(gw[-2:]) if len(gw) >= 3 else gw[-1]
    stem = "".join(gw[1:-1]) if len(gw) >= 3 else "".join(gw)
    return (pre, stem, suf)


def _pack_stat(obs: float, null_vals: np.ndarray, *, n_perms: int) -> dict[str, Any]:
    null_mu = float(np.mean(null_vals))
    null_sd = float(np.std(null_vals, ddof=1)) if len(null_vals) > 1 else 0.0
    excess = obs - null_mu
    z = float(excess / null_sd) if null_sd > 1e-12 else (10.0 if excess > 1e-9 else 0.0)
    k_ge = int(np.sum(null_vals >= obs - 1e-12))
    p_val, p_str = perm_p_bound(k_ge, n_perms)
    return {
        "obs": float(obs),
        "null_mean": null_mu,
        "null_sd": null_sd,
        "excess": float(excess),
        "z_score": z,
        "perm_p": p_val,
        "perm_p_str": p_str,
        "detected": bool(z >= SEED_DETECT_MIN_Z and p_val < SEED_DETECT_MAX_P),
    }


# ---------------------------------------------------------------------------
# Individual Discriminator Evaluators
# ---------------------------------------------------------------------------
def evaluate_discriminators_on_lines(
    lines: Sequence[Sequence[str]],
    *,
    alphabet: str,
    discriminator_ids: Sequence[str],
    seed: int,
    n_perms: int = E2_N_PERMS,
) -> dict[str, dict[str, Any]]:
    """Evaluate the requested subset of E2.4 discriminators on a single line-wrapped corpus."""
    want = set(discriminator_ids)
    line_lengths = [len(l) for l in lines if len(l) > 0]
    flat = [w for l in lines for w in l if w]
    n_tok = len(flat)
    gws = [tokenize_glyphs(w, alphabet) for w in flat]

    p_left, p_right = _adjacent_pair_positions(line_lengths)
    t0_pos, t1_pos, t2_pos = _adjacent_triple_positions(line_lengths)
    rng = np.random.default_rng(seed + 4242)

    # Pre-generate shared within-line token-shuffle permutations (reused consistently across local metrics)
    need_local = bool(
        want
        & {
            "D1a_CrossSpace_Char1_MI",
            "D1b_CrossSpace_Boundary2_MI",
            "D2a_SlotNorm_Bigram_MI",
            "D2b_SlotNorm_Trigram_Gain",
            "D2c_CrossBoundary_SlotAffix_MI",
            "D2d_CrossSpace_Spectral_CA3",
            "D2e_TokenBigram_Spectral_CA3",
            "D4a_WordLen_Autocorr_Lag1",
            "D4b_Zlib_Compress_Delta",
            "D4c_NoSpace_Zlib_Delta",
            "D4d_CrossSpace_CharLM_Gain",
        }
    )
    perms_local: list[np.ndarray] = (
        [_within_line_shuffle_indices(line_lengths, rng) for _ in range(n_perms)] if need_local else []
    )

    out: dict[str, dict[str, Any]] = {}

    # D1a: Cross-space last-1 -> first-1 glyph MI
    if "D1a_CrossSpace_Char1_MI" in want:
        last1, nx = _encode_top_m([gw[-1] for gw in gws], max_classes=24)
        first1, ny = _encode_top_m([gw[0] for gw in gws], max_classes=24)
        obs = _discrete_mi_bits(last1[p_left], first1[p_right], nx, ny)
        nulls = np.empty(n_perms, dtype=np.float64)
        for i, perm in enumerate(perms_local):
            nulls[i] = _discrete_mi_bits(last1[perm[p_left]], first1[perm[p_right]], nx, ny)
        out["D1a_CrossSpace_Char1_MI"] = _pack_stat(obs, nulls, n_perms=n_perms)

    # D1b: Cross-space last-2 -> first-2 glyph MI
    if "D1b_CrossSpace_Boundary2_MI" in want:
        last2, nx = _encode_top_m(["".join(gw[-2:]) for gw in gws], max_classes=36)
        first2, ny = _encode_top_m(["".join(gw[:2]) for gw in gws], max_classes=36)
        obs = _discrete_mi_bits(last2[p_left], first2[p_right], nx, ny)
        nulls = np.empty(n_perms, dtype=np.float64)
        for i, perm in enumerate(perms_local):
            nulls[i] = _discrete_mi_bits(last2[perm[p_left]], first2[perm[p_right]], nx, ny)
        out["D1b_CrossSpace_Boundary2_MI"] = _pack_stat(obs, nulls, n_perms=n_perms)

    # Slot signatures needed for D2a, D2b, D2c, D2d, D3b, D4d
    slots = (
        [_slot_prefix_suffix(gw, alphabet) for gw in gws]
        if (want & {"D2a_SlotNorm_Bigram_MI", "D2b_SlotNorm_Trigram_Gain", "D2c_CrossBoundary_SlotAffix_MI", "D2d_CrossSpace_Spectral_CA3", "D3b_RareStem_Recurrence", "D4d_CrossSpace_CharLM_Gain"})
        else []
    )

    # D2a: Slot-normalized token bigram MI (prefix|suffix signature, top-24 classes)
    if "D2a_SlotNorm_Bigram_MI" in want:
        sig_arr, ns = _encode_top_m([f"{p}|{s}" for p, _, s in slots], max_classes=24)
        obs = _discrete_mi_bits(sig_arr[p_left], sig_arr[p_right], ns, ns)
        nulls = np.empty(n_perms, dtype=np.float64)
        for i, perm in enumerate(perms_local):
            nulls[i] = _discrete_mi_bits(sig_arr[perm[p_left]], sig_arr[perm[p_right]], ns, ns)
        out["D2a_SlotNorm_Bigram_MI"] = _pack_stat(obs, nulls, n_perms=n_perms)

    # D2b: Slot-normalized trigram entropy reduction (-H(S_{t+2} | S_t, S_{t+1}), compact top-10 classes)
    if "D2b_SlotNorm_Trigram_Gain" in want:
        tri_arr, nk = _encode_top_m([f"{p}|{s}" for p, _, s in slots], max_classes=10)
        # Negate conditional entropy so higher value = stronger sequential predictability
        obs_neg_h = -_cond_entropy_trigram_bits(tri_arr[t0_pos], tri_arr[t1_pos], tri_arr[t2_pos], nk)
        nulls = np.empty(n_perms, dtype=np.float64)
        for i, perm in enumerate(perms_local):
            nulls[i] = -_cond_entropy_trigram_bits(tri_arr[perm[t0_pos]], tri_arr[perm[t1_pos]], tri_arr[perm[t2_pos]], nk)
        out["D2b_SlotNorm_Trigram_Gain"] = _pack_stat(obs_neg_h, nulls, n_perms=n_perms)

    # D2c: Cross-boundary SuffixSlot(t) -> PrefixSlot(t+1) MI (compact top-16 classes to minimize finite-sample MI noise)
    if "D2c_CrossBoundary_SlotAffix_MI" in want:
        suf_arr, nx = _encode_top_m([s for _, _, s in slots], max_classes=16)
        pre_arr, ny = _encode_top_m([p for p, _, _ in slots], max_classes=16)
        obs = _discrete_mi_bits(suf_arr[p_left], pre_arr[p_right], nx, ny)
        nulls = np.empty(n_perms, dtype=np.float64)
        for i, perm in enumerate(perms_local):
            nulls[i] = _discrete_mi_bits(suf_arr[perm[p_left]], pre_arr[perm[p_right]], nx, ny)
        out["D2c_CrossBoundary_SlotAffix_MI"] = _pack_stat(obs, nulls, n_perms=n_perms)

    # D2d: Cross-space SuffixSlot(t) -> PrefixSlot(t+1) Top-3 Correspondence Analysis Spectral Inertia
    if "D2d_CrossSpace_Spectral_CA3" in want:
        suf_arr, nx = _encode_top_m([s for _, _, s in slots], max_classes=16)
        pre_arr, ny = _encode_top_m([p for p, _, _ in slots], max_classes=16)
        obs = _spectral_ca_top_r(suf_arr[p_left], pre_arr[p_right], nx, ny, top_r=3)
        nulls = np.empty(n_perms, dtype=np.float64)
        for i, perm in enumerate(perms_local):
            nulls[i] = _spectral_ca_top_r(suf_arr[perm[p_left]], pre_arr[perm[p_right]], nx, ny, top_r=3)
        out["D2d_CrossSpace_Spectral_CA3"] = _pack_stat(obs, nulls, n_perms=n_perms)

    # D2e: Alphabet-agnostic top-40 whole-token bigram Top-3 CA Spectral Inertia
    # Captures both unigram and bigram plaintext transitions in Naibbe without EVA slot assumptions.
    if "D2e_TokenBigram_Spectral_CA3" in want:
        tok_arr, nt = _encode_top_m(flat, max_classes=40)
        obs = _spectral_ca_top_r(tok_arr[p_left], tok_arr[p_right], nt, nt, top_r=3)
        nulls = np.empty(n_perms, dtype=np.float64)
        for i, perm in enumerate(perms_local):
            nulls[i] = _spectral_ca_top_r(tok_arr[perm[p_left]], tok_arr[perm[p_right]], nt, nt, top_r=3)
        out["D2e_TokenBigram_Spectral_CA3"] = _pack_stat(obs, nulls, n_perms=n_perms)

    # D3a: Macro-topical burstiness Fano factor across 60 equal 100-token blocks (freq 5..40)
    if "D3a_Burstiness_Fano" in want:
        block_size = 100
        n_blocks = n_tok // block_size
        use_n = n_blocks * block_size
        tok_counts = Counter(flat[:use_n])
        target_types = [w for w, c in tok_counts.items() if 5 <= c <= 40]
        if len(target_types) < 5 or n_blocks < 4:
            out["D3a_Burstiness_Fano"] = _pack_stat(1.0, np.ones(n_perms), n_perms=n_perms)
        else:
            t2id = {w: i for i, w in enumerate(target_types)}
            n_t = len(target_types)
            ids = np.array([t2id.get(w, -1) for w in flat[:use_n]], dtype=np.int32)
            # Vectorized Fano computation over (n_blocks x n_t)
            def _mean_fano(id_seq: np.ndarray) -> float:
                blk_ids = np.repeat(np.arange(n_blocks, dtype=np.int32), block_size)
                mask = id_seq >= 0
                mat = np.bincount(blk_ids[mask] * n_t + id_seq[mask], minlength=n_blocks * n_t).reshape(n_blocks, n_t).astype(np.float64)
                means = mat.mean(axis=0)
                vars_ = mat.var(axis=0, ddof=1)
                valid = means > 0
                return float(np.mean(vars_[valid] / means[valid]))

            obs_fano = _mean_fano(ids)
            null_fanos = np.empty(n_perms, dtype=np.float64)
            rng_f = np.random.default_rng(seed + 5101)
            for i in range(n_perms):
                null_fanos[i] = _mean_fano(rng_f.permutation(ids))
            out["D3a_Burstiness_Fano"] = _pack_stat(obs_fano, null_fanos, n_perms=n_perms)

    # D3b: Cross-paragraph same-folio rare-stem recurrence (20 folios x 3 paragraphs of 100 tokens)
    if "D3b_RareStem_Recurrence" in want:
        para_size = 100
        paras_per_fol = 3
        n_fols = n_tok // (para_size * paras_per_fol)
        n_paras = n_fols * paras_per_fol
        use_n = n_paras * para_size
        stems = [st for _, st, _ in slots[:use_n]]
        st_counts = Counter(stems)
        rare_stems = {st for st, c in st_counts.items() if 2 <= c <= 10}
        # Presence sets per paragraph (restricted to rare stems)
        para_sets: list[set[str]] = [
            {st for st in stems[p * para_size : (p + 1) * para_size] if st in rare_stems}
            for p in range(n_paras)
        ]
        # Precompute symmetric pairwise Jaccard overlap matrix across all n_paras paragraphs!
        jacc = np.zeros((n_paras, n_paras), dtype=np.float64)
        for i in range(n_paras):
            si = para_sets[i]
            if not si:
                continue
            for j in range(i + 1, n_paras):
                sj = para_sets[j]
                if not sj:
                    continue
                inter = len(si & sj)
                if inter > 0:
                    val = inter / len(si | sj)
                    jacc[i, j] = jacc[j, i] = val

        # Precompute same-folio pair indices (3 pairs per folio: (0,1), (0,2), (1,2))
        same_i: list[int] = []
        same_j: list[int] = []
        for f in range(n_fols):
            b = f * paras_per_fol
            same_i.extend([b, b, b + 1])
            same_j.extend([b + 1, b + 2, b + 2])
        si_arr = np.array(same_i, dtype=np.int32)
        sj_arr = np.array(same_j, dtype=np.int32)

        obs_rec = float(jacc[si_arr, sj_arr].mean())
        null_recs = np.empty(n_perms, dtype=np.float64)
        rng_r = np.random.default_rng(seed + 5202)
        for i in range(n_perms):
            p_ord = rng_r.permutation(n_paras)
            null_recs[i] = float(jacc[p_ord[si_arr], p_ord[sj_arr]].mean())
        out["D3b_RareStem_Recurrence"] = _pack_stat(obs_rec, null_recs, n_perms=n_perms)

    # D3c: Block TF cosine autocorrelation Lag-1..Lag-5 (+ statsmodels Ljung-Box diagnostic)
    if "D3c_Topic_Autocorr_Lag1_5" in want:
        block_size = 150
        n_blocks = n_tok // block_size
        use_n = n_blocks * block_size
        vocab = Counter(flat[:use_n])
        top_v = [w for w, _ in vocab.most_common(400)]
        w2i = {w: i for i, w in enumerate(top_v)}
        mat = np.zeros((n_blocks, len(top_v)), dtype=np.float64)
        for b in range(n_blocks):
            for w in flat[b * block_size : (b + 1) * block_size]:
                idx = w2i.get(w)
                if idx is not None:
                    mat[b, idx] += 1.0
        # TF-IDF weighting
        df_v = np.maximum(1.0, (mat > 0).sum(axis=0))
        idf = np.log((n_blocks + 1.0) / df_v)
        mat *= idf[None, :]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        normed = mat / norms
        sim_mat = normed @ normed.T

        def _lag1_5_mean(order: np.ndarray) -> float:
            vals = []
            for lag in range(1, min(6, n_blocks)):
                vals.append(float(sim_mat[order[:-lag], order[lag:]].mean()))
            return float(np.mean(vals))

        ident_ord = np.arange(n_blocks, dtype=np.int32)
        obs_ac = _lag1_5_mean(ident_ord)
        lag_profile = [float(sim_mat[ident_ord[:-lag], ident_ord[lag:]].mean()) for lag in range(1, min(6, n_blocks))]
        # Statsmodels Ljung-Box on first principal component of block TF-IDF sequence
        centered = normed - normed.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        pc1 = centered @ vt[0]
        lb_df = acorr_ljungbox(pc1, lags=[5], return_df=True)
        lb_p = float(lb_df["lb_pvalue"].iloc[0])

        null_acs = np.empty(n_perms, dtype=np.float64)
        rng_a = np.random.default_rng(seed + 5303)
        for i in range(n_perms):
            null_acs[i] = _lag1_5_mean(rng_a.permutation(n_blocks))
        res_d3c = _pack_stat(obs_ac, null_acs, n_perms=n_perms)
        res_d3c["lag1_5_cosines"] = lag_profile
        res_d3c["ljung_box_pc1_lag5_p"] = lb_p
        out["D3c_Topic_Autocorr_Lag1_5"] = res_d3c

    # D4a: Adjacent token glyph-length Lag-1 autocorrelation (statsmodels ACF + within-line permutation null)
    if "D4a_WordLen_Autocorr_Lag1" in want:
        lens = np.array([len(gw) for gw in gws], dtype=np.float64)
        # Verify via statsmodels acf on whole sequence as cross-check
        sm_acf1 = float(sm_acf(lens, nlags=1, fft=True)[1])

        def _pair_corr(arr: np.ndarray, idx_l: np.ndarray, idx_r: np.ndarray) -> float:
            x = arr[idx_l]
            y = arr[idx_r]
            sx = x.std()
            sy = y.std()
            if sx < 1e-12 or sy < 1e-12:
                return 0.0
            return float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy))

        obs_r = _pair_corr(lens, p_left, p_right)
        null_rs = np.empty(n_perms, dtype=np.float64)
        for i, perm in enumerate(perms_local):
            null_rs[i] = _pair_corr(lens, perm[p_left], perm[p_right])
        # Use abs correlation or positive? Naibbe could induce positive length autocorrelation; test one-sided positive!
        res_d4a = _pack_stat(obs_r, null_rs, n_perms=n_perms)
        res_d4a["statsmodels_global_acf_lag1"] = sm_acf1
        out["D4a_WordLen_Autocorr_Lag1"] = res_d4a

    # D4b & D4c: Stream-level LZ77 / zlib compressibility gain (bpc_null - bpc_real)
    # Join tokens within lines and delimit lines with '\n' so within-line shuffles preserve exact byte length
    # and boundary-splitting ablations (e.g., -y | q-) break cross-boundary LZ77 matches cleanly.
    if "D4b_Zlib_Compress_Delta" in want or "D4c_NoSpace_Zlib_Delta" in want:
        flat_arr = np.array(flat, dtype=object)
        line_slices: list[tuple[int, int]] = []
        cur_p = 0
        for ln in line_lengths:
            line_slices.append((cur_p, cur_p + ln))
            cur_p += ln

        def _join_lines(seq: Sequence[str], sep: str) -> bytes:
            return "\n".join(sep.join(seq[s:e]) for s, e in line_slices).encode("utf-8")

        if "D4b_Zlib_Compress_Delta" in want:
            real_bytes = _join_lines(flat, " ")
            real_bpc = 8.0 * len(zlib.compress(real_bytes, level=6)) / len(real_bytes)
            null_bpcs = np.empty(n_perms, dtype=np.float64)
            for i, perm in enumerate(perms_local):
                shuf_b = _join_lines(flat_arr[perm].tolist(), " ")
                null_bpcs[i] = 8.0 * len(zlib.compress(shuf_b, level=6)) / len(shuf_b)
            # Compressibility gain: lower real_bpc -> larger (-real_bpc) vs (-null_bpc)
            res_b = _pack_stat(-real_bpc, -null_bpcs, n_perms=n_perms)
            res_b["real_zlib_bpc"] = float(real_bpc)
            res_b["null_zlib_bpc_mean"] = float(np.mean(null_bpcs))
            res_b["compress_gain_bpc"] = float(np.mean(null_bpcs) - real_bpc)
            out["D4b_Zlib_Compress_Delta"] = res_b

        if "D4c_NoSpace_Zlib_Delta" in want:
            real_ns = _join_lines(flat, "")
            real_ns_bpc = 8.0 * len(zlib.compress(real_ns, level=6)) / len(real_ns)
            null_ns_bpcs = np.empty(n_perms, dtype=np.float64)
            for i, perm in enumerate(perms_local):
                shuf_ns = _join_lines(flat_arr[perm].tolist(), "")
                null_ns_bpcs[i] = 8.0 * len(zlib.compress(shuf_ns, level=6)) / len(shuf_ns)
            res_c = _pack_stat(-real_ns_bpc, -null_ns_bpcs, n_perms=n_perms)
            res_c["real_zlib_bpc"] = float(real_ns_bpc)
            res_c["null_zlib_bpc_mean"] = float(np.mean(null_ns_bpcs))
            res_c["compress_gain_bpc"] = float(np.mean(null_ns_bpcs) - real_ns_bpc)
            out["D4c_NoSpace_Zlib_Delta"] = res_c

    # D4d: Held-out 2-fold cross-boundary SuffixSlot(t) -> PrefixSlot(t+1) conditional log2-likelihood gain
    if "D4d_CrossSpace_CharLM_Gain" in want:
        suf_arr, nx = _encode_top_m([s for _, _, s in slots], max_classes=16)
        pre_arr, ny = _encode_top_m([p for p, _, _ in slots], max_classes=16)
        mid = len(p_left) // 2
        pl_1, pr_1 = p_left[:mid], p_right[:mid]
        pl_2, pr_2 = p_left[mid:], p_right[mid:]

        def _cv2_gain(arr_x: np.ndarray, arr_y: np.ndarray) -> float:
            g1 = _heldout_cross_boundary_ll_gain(arr_x[pl_1], arr_y[pr_1], arr_x[pl_2], arr_y[pr_2], nx, ny, alpha=1.0)
            g2 = _heldout_cross_boundary_ll_gain(arr_x[pl_2], arr_y[pr_2], arr_x[pl_1], arr_y[pr_1], nx, ny, alpha=1.0)
            return 0.5 * (g1 + g2)

        obs_g = _cv2_gain(suf_arr, pre_arr)
        null_gs = np.empty(n_perms, dtype=np.float64)
        for i, perm in enumerate(perms_local):
            null_gs[i] = _cv2_gain(suf_arr[perm], pre_arr[perm])
        out["D4d_CrossSpace_CharLM_Gain"] = _pack_stat(obs_g, null_gs, n_perms=n_perms)

    return out


# ---------------------------------------------------------------------------
# Phase 1: Blind Calibration (S3 Pliny, S3 14c Italian, S4 Cardan ONLY)
# ---------------------------------------------------------------------------
def _e2_4_cal_seed_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    """Top-level Windows-picklable worker executing one deterministic calibration seed of E2.4."""
    seed, n_match, n_perms, all_ids, pliny_tokens, italian_tokens = args
    s3_lat = generate_s3_naibbe(pliny_tokens, n_match=n_match, seed=seed)
    s3_it = generate_s3_naibbe(italian_tokens, n_match=n_match, seed=seed)
    s4_crd = generate_s4_cardan_slot_table(n_match=n_match, seed=seed)
    assert s3_lat.n_tokens == n_match and s3_it.n_tokens == n_match and s4_crd.n_tokens == n_match
    return {
        "seed": seed,
        "S3_naibbe_2025_official": evaluate_discriminators_on_lines(
            s3_lat.lines, alphabet="eva", discriminator_ids=all_ids, seed=seed, n_perms=n_perms
        ),
        "S3_naibbe_2025_official_it14": evaluate_discriminators_on_lines(
            s3_it.lines, alphabet="eva", discriminator_ids=all_ids, seed=seed, n_perms=n_perms
        ),
        "S4_cardan_slot_table": evaluate_discriminators_on_lines(
            s4_crd.lines, alphabet="eva", discriminator_ids=all_ids, seed=seed, n_perms=n_perms
        ),
    }


def calibrate_naibbe_vs_cardan(
    *,
    seeds: Sequence[int] = E2_SEEDS,
    n_match: int = E2_N_MATCH,
    n_perms: int = E2_N_PERMS,
) -> dict[str, Any]:
    """Calibrate all 14 discriminators strictly on S3 (Pliny & Italian) and S4 (Cardan)."""
    pliny_lat = load_control_corpus("latin_herbal_pliny_nh20")
    italian_14c = load_control_corpus("italian_recipes_sec14")
    all_ids = [s["id"] for s in DISCRIMINATOR_SPECS]

    worker_args = [
        (seed, n_match, n_perms, all_ids, pliny_lat.tokens, italian_14c.tokens)
        for seed in seeds
    ]
    if len(seeds) >= 4:
        max_w = min(len(seeds), max(1, (os.cpu_count() or 2) - 1), 6)
        with ProcessPoolExecutor(max_workers=max_w) as pool:
            seed_outputs = list(pool.map(_e2_4_cal_seed_worker, worker_args))
    else:
        seed_outputs = [_e2_4_cal_seed_worker(a) for a in worker_args]

    runs_by_scheme: dict[str, list[dict[str, dict[str, Any]]]] = {
        "S3_naibbe_2025_official": [o["S3_naibbe_2025_official"] for o in seed_outputs],
        "S3_naibbe_2025_official_it14": [o["S3_naibbe_2025_official_it14"] for o in seed_outputs],
        "S4_cardan_slot_table": [o["S4_cardan_slot_table"] for o in seed_outputs],
    }

    calibration_table: dict[str, dict[str, Any]] = {}
    qualified_ids: list[str] = []
    blocked_ids: list[str] = []

    for spec in DISCRIMINATOR_SPECS:
        did = spec["id"]
        entry: dict[str, Any] = {
            "id": did,
            "category": spec["category"],
            "desc": spec["desc"],
            "schemes": {},
        }
        for sid, s_runs in runs_by_scheme.items():
            zs = [r[did]["z_score"] for r in s_runs]
            exs = [r[did]["excess"] for r in s_runs]
            ps = [r[did]["perm_p"] for r in s_runs]
            det = sum(1 for r in s_runs if r[did]["detected"]) / len(s_runs)
            z_mu, z_sd = mean_sd(zs)
            ex_mu, ex_sd = mean_sd(exs)
            entry["schemes"][sid] = {
                "power": float(det),
                "z_mean": z_mu,
                "z_sd": z_sd,
                "excess_mean": ex_mu,
                "excess_sd": ex_sd,
                "perm_p_median": float(np.median(ps)),
            }

        pwr_lat = entry["schemes"]["S3_naibbe_2025_official"]["power"]
        pwr_it = entry["schemes"]["S3_naibbe_2025_official_it14"]["power"]
        fp_crd = entry["schemes"]["S4_cardan_slot_table"]["power"]
        passed_gate = bool(
            pwr_lat >= HARD_GATE_MIN_POWER
            and pwr_it >= HARD_GATE_MIN_POWER
            and fp_crd <= HARD_GATE_MAX_FP
        )
        entry["power_s3_pliny"] = pwr_lat
        entry["power_s3_it14"] = pwr_it
        entry["fp_s4_cardan"] = fp_crd
        entry["passed_hard_gate"] = passed_gate
        entry["gate_status"] = "QUALIFIED_HIGH_POWER" if passed_gate else "GATE_BLOCKED_UNVERIFIED_POWER"
        calibration_table[did] = entry
        if passed_gate:
            qualified_ids.append(did)
        else:
            blocked_ids.append(did)

    return {
        "n_match": n_match,
        "n_perms": n_perms,
        "seeds": list(seeds),
        "hard_gate_rule": "power(S3_pliny)>=0.80 AND power(S3_it14)>=0.80 AND fp(S4_cardan)==0.00",
        "calibration_table": calibration_table,
        "qualified_ids": qualified_ids,
        "blocked_ids": blocked_ids,
        "qualified_local_stream": [d for d in qualified_ids if DISCRIMINATOR_CATEGORY[d] == "LOCAL_STREAM"],
        "qualified_macro_topical": [d for d in qualified_ids if DISCRIMINATOR_CATEGORY[d] == "MACRO_TOPICAL"],
    }


# ---------------------------------------------------------------------------
# Phase 2: Hard-Gated Voynich Evaluation (ONLY Qualified Discriminators!)
# ---------------------------------------------------------------------------
def evaluate_qualified_on_voynich(
    calibration: dict[str, Any],
    *,
    requested_ids: Sequence[str] | None = None,
    zl_path: Path = CANONICAL_ZL_PATH,
    v101_path: Path = CANONICAL_V101_PATH,
) -> dict[str, Any]:
    """Evaluate ONLY Hard-Gate-qualified discriminators on Voynich ZL3b-n and v101.

    Raises RuntimeError if any caller attempts to pass an unqualified discriminator ID.
    """
    qualified = list(calibration["qualified_ids"])
    if requested_ids is not None:
        illegal = [d for d in requested_ids if d not in qualified]
        if illegal:
            raise RuntimeError(
                f"HARD GATE VIOLATION: Attempted to evaluate unqualified discriminator(s) on Voynich: {illegal}"
            )
        to_run = list(requested_ids)
    else:
        to_run = qualified

    if not to_run:
        return {
            "evaluated_ids": [],
            "blocked_ids": list(calibration["blocked_ids"]),
            "voynich_results": {},
        }

    seeds = calibration["seeds"]
    n_match = int(calibration["n_match"])
    n_perms = int(calibration["n_perms"])

    zl_data = load_canonical(zl_path)
    v101_data = load_canonical(v101_path)

    voy_slices = [
        ("Voynich_ZL3b_Currier_B", slice_exact_n_lines(extract_clean_running_lines(zl_data, currier="B"), n_match), "eva"),
        ("Voynich_ZL3b_Currier_A", slice_exact_n_lines(extract_clean_running_lines(zl_data, currier="A"), n_match), "eva"),
        ("Voynich_v101_Currier_B", slice_exact_n_lines(extract_clean_running_lines(v101_data, currier="B"), n_match), "v101"),
        ("Voynich_v101_Currier_A", slice_exact_n_lines(extract_clean_running_lines(v101_data, currier="A"), n_match), "v101"),
    ]

    voy_out: dict[str, dict[str, Any]] = {}
    for vid, vlines, alph in voy_slices:
        assert sum(len(l) for l in vlines) == n_match
        seed_runs = [
            evaluate_discriminators_on_lines(vlines, alphabet=alph, discriminator_ids=to_run, seed=s, n_perms=n_perms)
            for s in seeds
        ]
        per_disc: dict[str, Any] = {}
        for did in to_run:
            zs = [r[did]["z_score"] for r in seed_runs]
            exs = [r[did]["excess"] for r in seed_runs]
            ps = [r[did]["perm_p"] for r in seed_runs]
            det = sum(1 for r in seed_runs if r[did]["detected"]) / len(seed_runs)
            z_mu, z_sd = mean_sd(zs)
            ex_mu, ex_sd = mean_sd(exs)
            per_disc[did] = {
                "category": DISCRIMINATOR_CATEGORY[did],
                "detect_rate": float(det),
                "z_mean": z_mu,
                "z_sd": z_sd,
                "excess_mean": ex_mu,
                "excess_sd": ex_sd,
                "perm_p_median": float(np.median(ps)),
            }
        voy_out[vid] = {"alphabet": alph, "n_tokens": n_match, "discriminators": per_disc}

    return {
        "evaluated_ids": to_run,
        "blocked_ids": list(calibration["blocked_ids"]),
        "voynich_results": voy_out,
    }


def apply_yq_boundary_ablation(
    lines: Sequence[Sequence[str]],
    *,
    alphabet: str = "eva",
) -> tuple[list[list[str]], int]:
    """Split lines strictly at -y | q- (EVA) or -9 | 4- (v101) boundaries to ablate y->qo coupling.

    Preserves 100% of token spellings and counts while excluding only -y -> q- (or -9 -> 4-)
    cross-space transitions from within-line adjacent pairs.
    """
    ablated: list[list[str]] = []
    n_splits = 0
    for line in lines:
        if not line:
            continue
        cur: list[str] = [line[0]]
        for tok in line[1:]:
            prev = cur[-1]
            if alphabet == "eva":
                is_yq = prev.endswith("y") and tok.startswith("q")
            else:
                # v101: EVA 'y' -> '9', EVA 'qo' -> '4'
                is_yq = prev.endswith("9") and tok.startswith("4")
            if is_yq:
                ablated.append(cur)
                cur = [tok]
                n_splits += 1
            else:
                cur.append(tok)
        if cur:
            ablated.append(cur)
    return ablated, n_splits


def evaluate_local_discriminators_symmetric_mask(
    lines: Sequence[Sequence[str]],
    *,
    alphabet: str,
    discriminator_ids: Sequence[str],
    seed: int,
    n_perms: int = E2_N_PERMS,
) -> dict[str, Any]:
    """Unbiased symmetric-mask ablation for -y -> q- (EVA) / -9 -> 4- (v101).

    Permutes intact lines with edge-pinning FIRST, then masks out (-y, q-) / (-9, 4-)
    adjacent pairs IDENTICALLY from both the observed pair list and every null permutation.
    Eliminates structural-zero bias caused by line splitting (verified null Z ~ 0 on S4 Cardan).
    """
    line_lengths = [len(l) for l in lines if len(l) > 0]
    flat = [w for l in lines for w in l if w]
    gws = [tokenize_glyphs(w, alphabet) for w in flat]
    p_left, p_right = _adjacent_pair_positions(line_lengths)

    if alphabet == "eva":
        is_left_y = np.array([w.endswith("y") for w in flat], dtype=bool)
        is_right_q = np.array([w.startswith("q") for w in flat], dtype=bool)
    else:
        is_left_y = np.array([w.endswith("9") for w in flat], dtype=bool)
        is_right_q = np.array([w.startswith("4") for w in flat], dtype=bool)

    obs_keep = ~(is_left_y[p_left] & is_right_q[p_right])
    n_masked_obs = int(np.sum(~obs_keep))

    rng = np.random.default_rng(seed + 4242)
    perms_local = [_within_line_shuffle_indices(line_lengths, rng) for _ in range(n_perms)]
    # Precompute symmetric keep mask for every permutation
    null_keeps = [~(is_left_y[perm[p_left]] & is_right_q[perm[p_right]]) for perm in perms_local]

    want = set(discriminator_ids)
    out: dict[str, dict[str, Any]] = {}

    if "D2a_SlotNorm_Bigram_MI" in want:
        slots = [_slot_prefix_suffix(gw, alphabet) for gw in gws]
        sig_arr, ns = _encode_top_m([f"{p}|{s}" for p, _, s in slots], max_classes=24)
        obs = _discrete_mi_bits(sig_arr[p_left[obs_keep]], sig_arr[p_right[obs_keep]], ns, ns)
        nulls = np.empty(n_perms, dtype=np.float64)
        for i, (perm, keep) in enumerate(zip(perms_local, null_keeps)):
            nulls[i] = _discrete_mi_bits(sig_arr[perm[p_left[keep]]], sig_arr[perm[p_right[keep]]], ns, ns)
        out["D2a_SlotNorm_Bigram_MI"] = _pack_stat(obs, nulls, n_perms=n_perms)

    if "D2e_TokenBigram_Spectral_CA3" in want:
        tok_arr, nt = _encode_top_m(flat, max_classes=40)
        obs = _spectral_ca_top_r(tok_arr[p_left[obs_keep]], tok_arr[p_right[obs_keep]], nt, nt, top_r=3)
        nulls = np.empty(n_perms, dtype=np.float64)
        for i, (perm, keep) in enumerate(zip(perms_local, null_keeps)):
            nulls[i] = _spectral_ca_top_r(tok_arr[perm[p_left[keep]]], tok_arr[perm[p_right[keep]]], nt, nt, top_r=3)
        out["D2e_TokenBigram_Spectral_CA3"] = _pack_stat(obs, nulls, n_perms=n_perms)

    if "D1a_CrossSpace_Char1_MI" in want:
        last1, nx = _encode_top_m([gw[-1] for gw in gws], max_classes=24)
        first1, ny = _encode_top_m([gw[0] for gw in gws], max_classes=24)
        obs = _discrete_mi_bits(last1[p_left[obs_keep]], first1[p_right[obs_keep]], nx, ny)
        nulls = np.empty(n_perms, dtype=np.float64)
        for i, (perm, keep) in enumerate(zip(perms_local, null_keeps)):
            nulls[i] = _discrete_mi_bits(last1[perm[p_left[keep]]], first1[perm[p_right[keep]]], nx, ny)
        out["D1a_CrossSpace_Char1_MI"] = _pack_stat(obs, nulls, n_perms=n_perms)

    if "D2c_CrossBoundary_SlotAffix_MI" in want:
        slots = [_slot_prefix_suffix(gw, alphabet) for gw in gws]
        suf_arr, nx = _encode_top_m([s for _, _, s in slots], max_classes=16)
        pre_arr, ny = _encode_top_m([p for p, _, _ in slots], max_classes=16)
        obs = _discrete_mi_bits(suf_arr[p_left[obs_keep]], pre_arr[p_right[obs_keep]], nx, ny)
        nulls = np.empty(n_perms, dtype=np.float64)
        for i, (perm, keep) in enumerate(zip(perms_local, null_keeps)):
            nulls[i] = _discrete_mi_bits(suf_arr[perm[p_left[keep]]], pre_arr[perm[p_right[keep]]], nx, ny)
        out["D2c_CrossBoundary_SlotAffix_MI"] = _pack_stat(obs, nulls, n_perms=n_perms)

    if "D2d_CrossSpace_Spectral_CA3" in want:
        slots = [_slot_prefix_suffix(gw, alphabet) for gw in gws]
        suf_arr, nx = _encode_top_m([s for _, _, s in slots], max_classes=16)
        pre_arr, ny = _encode_top_m([p for p, _, _ in slots], max_classes=16)
        obs = _spectral_ca_top_r(suf_arr[p_left[obs_keep]], pre_arr[p_right[obs_keep]], nx, ny, top_r=3)
        nulls = np.empty(n_perms, dtype=np.float64)
        for i, (perm, keep) in enumerate(zip(perms_local, null_keeps)):
            nulls[i] = _spectral_ca_top_r(suf_arr[perm[p_left[keep]]], pre_arr[perm[p_right[keep]]], nx, ny, top_r=3)
        out["D2d_CrossSpace_Spectral_CA3"] = _pack_stat(obs, nulls, n_perms=n_perms)

    return {"n_pairs_masked": n_masked_obs, "discriminators": out}


def run_voynich_yq_ablation_audit(
    qualified_local_ids: Sequence[str],
    *,
    seeds: Sequence[int] = E2_SEEDS,
    n_match: int = E2_N_MATCH,
    n_perms: int = E2_N_PERMS,
    zl_path: Path = CANONICAL_ZL_PATH,
    v101_path: Path = CANONICAL_V101_PATH,
) -> dict[str, Any]:
    """Agent B unbiased symmetric-mask ablation on Voynich B (-y|q- ZL, -9|4- v101) + S4 Cardan null check."""
    if not qualified_local_ids:
        return {"ran": False, "reason": "No qualified LOCAL_STREAM discriminators"}

    zl_data = load_canonical(zl_path)
    v101_data = load_canonical(v101_path)
    zl_b = slice_exact_n_lines(extract_clean_running_lines(zl_data, currier="B"), n_match)
    v1_b = slice_exact_n_lines(extract_clean_running_lines(v101_data, currier="B"), n_match)

    out: dict[str, Any] = {"ran": True, "method": "symmetric_pair_mask_on_intact_lines", "targets": {}}
    for label, raw_lines, alph in [
        ("Voynich_ZL3b_Currier_B_no_yq", zl_b, "eva"),
        ("Voynich_v101_Currier_B_no_94", v1_b, "v101"),
    ]:
        assert sum(len(l) for l in raw_lines) == n_match
        runs = [
            evaluate_local_discriminators_symmetric_mask(
                raw_lines, alphabet=alph, discriminator_ids=qualified_local_ids, seed=s, n_perms=n_perms
            )
            for s in seeds
        ]
        n_masked = runs[0]["n_pairs_masked"]
        per_d: dict[str, Any] = {}
        for did in qualified_local_ids:
            z_mu, z_sd = mean_sd([r["discriminators"][did]["z_score"] for r in runs])
            ex_mu, ex_sd = mean_sd([r["discriminators"][did]["excess"] for r in runs])
            det = sum(1 for r in runs if r["discriminators"][did]["detected"]) / len(runs)
            per_d[did] = {
                "detect_rate": float(det),
                "z_mean": z_mu,
                "z_sd": z_sd,
                "excess_mean": ex_mu,
                "excess_sd": ex_sd,
                "perm_p_median": float(np.median([r["discriminators"][did]["perm_p"] for r in runs])),
            }
        out["targets"][label] = {"n_boundaries_masked": n_masked, "discriminators": per_d}

    # Explicit null-calibration sanity check of the symmetric mask on S4_cardan_slot_table (must yield FP=0.00, Z~0)
    card_runs = [
        evaluate_local_discriminators_symmetric_mask(
            generate_s4_cardan_slot_table(n_match=n_match, seed=s).lines,
            alphabet="eva",
            discriminator_ids=qualified_local_ids,
            seed=s,
            n_perms=n_perms,
        )
        for s in seeds
    ]
    card_d: dict[str, Any] = {}
    for did in qualified_local_ids:
        z_mu, z_sd = mean_sd([r["discriminators"][did]["z_score"] for r in card_runs])
        fp = sum(1 for r in card_runs if r["discriminators"][did]["detected"]) / len(card_runs)
        card_d[did] = {"fp_rate": float(fp), "z_mean": z_mu, "z_sd": z_sd}
    out["s4_cardan_mask_null_check"] = card_d
    return out


def run_track_e2_4(
    *,
    seeds: Sequence[int] = E2_SEEDS,
    n_match: int = E2_N_MATCH,
    n_perms: int = E2_N_PERMS,
    zl_path: Path = CANONICAL_ZL_PATH,
    v101_path: Path = CANONICAL_V101_PATH,
) -> dict[str, Any]:
    """Execute full Track E2.4 (Phase 1 Blind Calibration -> Hard Gate -> Phase 2 Qualified Voynich)."""
    cal = calibrate_naibbe_vs_cardan(seeds=seeds, n_match=n_match, n_perms=n_perms)
    voy = evaluate_qualified_on_voynich(cal, zl_path=zl_path, v101_path=v101_path)

    # Collect E2.4 hypothesis p-values for family-wide BH-FDR
    p_entries: list[dict[str, Any]] = []
    for did, row in cal["calibration_table"].items():
        p_entries.append(
            {"test_id": f"E2_4_CAL_PLINY_{did}", "metric": f"s3_pliny_{did}", "p_val": row["schemes"]["S3_naibbe_2025_official"]["perm_p_median"]}
        )
        p_entries.append(
            {"test_id": f"E2_4_CAL_IT14_{did}", "metric": f"s3_it14_{did}", "p_val": row["schemes"]["S3_naibbe_2025_official_it14"]["perm_p_median"]}
        )
        p_entries.append(
            {"test_id": f"E2_4_CAL_CARDAN_{did}", "metric": f"s4_cardan_{did}", "p_val": row["schemes"]["S4_cardan_slot_table"]["perm_p_median"]}
        )
    for vid, vdata in voy["voynich_results"].items():
        for did, dvals in vdata["discriminators"].items():
            p_entries.append(
                {"test_id": f"E2_4_VOY_{vid}_{did}", "metric": f"{vid}_{did}", "p_val": dvals["perm_p_median"]}
            )

    return {
        "track": "E2.4",
        "calibration": cal,
        "voynich_qualified_eval": voy,
        "p_entries": p_entries,
    }


def format_e2_4_report(res: dict[str, Any], q_lookup: dict[str, float]) -> str:
    """Format verbatim Track E2.4 report for reports/raw_stdout/e2_4_naibbe_discriminator.txt."""
    cal = res["calibration"]
    voy = res["voynich_qualified_eval"]
    lines: list[str] = []
    lines.append("=" * 124)
    lines.append("EXPERIMENT E2 — TRACK E2.4: NAIBBE-vs-CARDAN DISCRIMINATOR SEARCH (HARD-GATED CALIBRATION)")
    lines.append("=" * 124)
    lines.append(
        f"Seeds: {cal['seeds'][0]}..{cal['seeds'][-1]} (n={len(cal['seeds'])}) | Matched N={cal['n_match']} | Perms={cal['n_perms']}"
    )
    lines.append(
        f"STRICT HARD GATE: {cal['hard_gate_rule']} (Seed detect: Z>={SEED_DETECT_MIN_Z:.1f} & perm_p<{SEED_DETECT_MAX_P})"
    )
    lines.append("-" * 124)
    lines.append("1. PHASE 1 BLIND CALIBRATION TABLE (S3 Naibbe Pliny Latin, S3 Naibbe 14c Italian, S4 Cardan Slot-Table)")
    lines.append("-" * 124)
    lines.append(
        f"{'Discriminator':<32} {'Category':<14} {'Pwr_Pliny':>9} {'Z_Pliny':>8} {'Pwr_It14':>9} {'Z_It14':>8} {'FP_Card':>8} {'Z_Card':>8} {'HardGate_Status':<28}"
    )
    for spec in DISCRIMINATOR_SPECS:
        did = spec["id"]
        r = cal["calibration_table"][did]
        sp = r["schemes"]["S3_naibbe_2025_official"]
        si = r["schemes"]["S3_naibbe_2025_official_it14"]
        sc = r["schemes"]["S4_cardan_slot_table"]
        lines.append(
            f"{did:<32} {r['category']:<14} {sp['power']:>9.2f} {sp['z_mean']:>+8.2f} {si['power']:>9.2f} {si['z_mean']:>+8.2f} "
            f"{sc['power']:>8.2f} {sc['z_mean']:>+8.2f} {r['gate_status']:<28}"
        )
    lines.append("-" * 124)
    lines.append(
        f"QUALIFIED LOCAL_STREAM ({len(cal['qualified_local_stream'])}):  {cal['qualified_local_stream']}"
    )
    lines.append(
        f"QUALIFIED MACRO_TOPICAL ({len(cal['qualified_macro_topical'])}): {cal['qualified_macro_topical']}"
    )
    lines.append(
        f"GATE-BLOCKED ({len(cal['blocked_ids'])}, NEVER EVALUATED ON VOYNICH): {cal['blocked_ids']}"
    )
    lines.append("-" * 124)
    lines.append("2. PHASE 2 HARD-GATED VOYNICH EVALUATION (QUALIFIED DISCRIMINATORS ONLY — ZL3b-n & v101, N=6,000)")
    lines.append("-" * 124)
    if not voy["evaluated_ids"]:
        lines.append("  [NO DISCRIMINATORS PASSED HARD GATE — VOYNICH EVALUATION SKIPPED]")
    else:
        for cat in ("LOCAL_STREAM", "MACRO_TOPICAL"):
            cat_ids = [d for d in voy["evaluated_ids"] if DISCRIMINATOR_CATEGORY[d] == cat]
            if not cat_ids:
                continue
            note = (
                "(Cross-boundary / stream sequential dependence)"
                if cat == "LOCAL_STREAM"
                else "(Non-stationarity / topic burstiness vs stationary S4 Cardan — NOT proof of cipher over drifting template)"
            )
            lines.append(f"  === {cat} {note} ===")
            lines.append(
                f"  {'Discriminator':<32} {'ZL3b B (Z / det / q)':<25} {'ZL3b A (Z / det / q)':<25} {'v101 B (Z / det / q)':<25} {'v101 A (Z / det / q)':<25}"
            )
            for did in cat_ids:
                cols = []
                for vid in ("Voynich_ZL3b_Currier_B", "Voynich_ZL3b_Currier_A", "Voynich_v101_Currier_B", "Voynich_v101_Currier_A"):
                    dv = voy["voynich_results"][vid]["discriminators"][did]
                    qv = q_lookup.get(f"E2_4_VOY_{vid}_{did}", float("nan"))
                    cols.append(f"{dv['z_mean']:+6.2f} / {dv['detect_rate']:.2f} / {qv:.3g}")
                lines.append(f"  {did:<32} {cols[0]:<25} {cols[1]:<25} {cols[2]:<25} {cols[3]:<25}")
    lines.append("=" * 124)
    return "\n".join(lines) + "\n"
