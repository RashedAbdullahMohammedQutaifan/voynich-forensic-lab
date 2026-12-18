"""Structured Non-Linguistic Negative Control: S6_markov_affix_drift.

Generates N_match = 6,000 tokens (10 deterministic seeds 42..51) with ZERO underlying
language, ZERO plaintext, and ZERO external semantic lexicon. Tokens are synthesized
purely from Voynich's 10-state Slot-FSA (fitted on Currier B EVA morphology) combined
with four strictly mechanical, non-linguistic surface processes calibrated to Voynich:
  1. First-order affix-to-affix transition coupling: P(prefix_class[t+1] | suffix_class[t])
  2. Explicit -y -> qo- alternation matching Voynich Currier B's empirical lift
  3. Local d=1 anti-echo (suppressing immediate token/stem repeat) & d=2 echo cadence
     (boosting lag-2 suffix/stem echo to Voynich Currier B rates)
  4. Mild AR(1) folio/session weight drift across ~36 pseudo-folios of ~165 tokens
     (rho=0.85, sigma=0.25 over 4 latent Slot-FSA style buckets)

Purpose: Serve as a realistic structured non-linguistic negative control alongside
S4_cardan_slot_table (i.i.d. slot table) under the E2.5A Dual-Negative Hard Gate.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from experiments.e1_calibration.schemes import SchemeOutput
from experiments.e2_decisive_controls.common import (
    CANONICAL_ZL_PATH,
    SLOT_FSA_STATES,
    TenStateSlotFSA,
    _IDX_END,
    _IDX_START,
    extract_clean_running_lines,
    load_canonical,
)

PREFIX_CLASSES: tuple[str, ...] = ("qo", "ch_sh", "ok_ot", "d_s_o_l_r", "other")
SUFFIX_CLASSES: tuple[str, ...] = ("y_dy_ey", "in_iin_ain", "l_ol_al", "r_or_ar", "m_n_s_d", "other")

_PRE_TO_IDX = {c: i for i, c in enumerate(PREFIX_CLASSES)}
_SUF_TO_IDX = {c: i for i, c in enumerate(SUFFIX_CLASSES)}


def classify_eva_prefix(word: str) -> str:
    if word.startswith("qo"):
        return "qo"
    if word.startswith(("ch", "sh", "cth", "ckh", "cph", "cfh")):
        return "ch_sh"
    if word.startswith(("ok", "ot", "ol", "or")):
        return "ok_ot"
    if word.startswith(("d", "s", "o", "l", "r")):
        return "d_s_o_l_r"
    return "other"


def classify_eva_suffix(word: str) -> str:
    if word.endswith("y"):
        return "y_dy_ey"
    if word.endswith(("aiin", "ain", "iiin", "iin", "in")):
        return "in_iin_ain"
    if word.endswith("l"):
        return "l_ol_al"
    if word.endswith("r"):
        return "r_or_ar"
    if word.endswith(("m", "n", "s", "d")):
        return "m_n_s_d"
    return "other"


def extract_coarse_stem(word: str) -> str:
    w = word
    for p in ("qo", "cth", "ckh", "cph", "cfh", "ch", "sh", "ok", "ot"):
        if w.startswith(p) and len(w) > len(p) + 1:
            w = w[len(p) :]
            break
    for s in ("aiin", "ain", "eedy", "edy", "eey", "ey", "dy", "iin", "in", "ol", "or", "al", "ar", "y", "l", "r", "m", "n"):
        if w.endswith(s) and len(w) > len(s) + 1:
            w = w[: -len(s)]
            break
    return w or word


def sample_fsa_tokens(
    fsa: TenStateSlotFSA,
    n_draws: int,
    rng: np.random.Generator,
    max_steps: int = 12,
) -> list[str]:
    """Sample pure synthetic tokens directly from the 10-State Slot-FSA transition/emission tables."""
    next_states: dict[int, np.ndarray] = {}
    next_probs: dict[int, np.ndarray] = {}
    for u, vs in fsa.allowed_next.items():
        if not vs:
            continue
        ps = np.array([fsa.trans_prob[(u, v)] for v in vs], dtype=np.float64)
        ps /= ps.sum()
        next_states[u] = np.array(vs, dtype=np.int32)
        next_probs[u] = np.cumsum(ps)

    emit_chunks: dict[int, tuple[str, ...]] = {}
    emit_cdf: dict[int, np.ndarray] = {}
    for s_i, chunks in fsa.emit_vocab.items():
        ps = np.array([fsa.emit_prob[(s_i, c)] for c in chunks], dtype=np.float64)
        ps /= ps.sum()
        emit_chunks[s_i] = chunks
        emit_cdf[s_i] = np.cumsum(ps)

    tokens: list[str] = []
    # Pre-generate uniform draws in chunks for speed
    while len(tokens) < n_draws:
        state = _IDX_START
        parts: list[str] = []
        for _ in range(max_steps):
            cdf = next_probs[state]
            idx = int(np.searchsorted(cdf, rng.random()))
            if idx >= len(cdf):
                idx = len(cdf) - 1
            nxt = int(next_states[state][idx])
            if nxt == _IDX_END:
                break
            ecdf = emit_cdf[nxt]
            eidx = int(np.searchsorted(ecdf, rng.random()))
            if eidx >= len(ecdf):
                eidx = len(ecdf) - 1
            parts.append(emit_chunks[nxt][eidx])
            state = nxt
        tok = "".join(parts)
        if 1 <= len(tok) <= 14:
            tokens.append(tok)
    return tokens


def measure_surface_cadence(lines: Sequence[Sequence[str]]) -> dict[str, float]:
    """Measure key local surface properties: -y->qo- lift, d=1 anti-echo, d=2 echo, suffix lag-2."""
    n_pairs = 0
    n_y = 0
    n_qo = 0
    n_y_qo = 0
    n_d1_same = 0
    n_d1_stem = 0
    n_d2_pairs = 0
    n_d2_same = 0
    n_d2_suf = 0
    n_d2_stem = 0

    for line in lines:
        ln = len(line)
        if ln < 2:
            continue
        stems = [extract_coarse_stem(w) for w in line]
        sufs = [classify_eva_suffix(w) for w in line]
        for j in range(ln - 1):
            w0, w1 = line[j], line[j + 1]
            n_pairs += 1
            is_y = w0.endswith("y")
            is_qo = w1.startswith("qo")
            if is_y:
                n_y += 1
            if is_qo:
                n_qo += 1
            if is_y and is_qo:
                n_y_qo += 1
            if w0 == w1:
                n_d1_same += 1
            if stems[j] == stems[j + 1]:
                n_d1_stem += 1
        for j in range(ln - 2):
            n_d2_pairs += 1
            if line[j] == line[j + 2]:
                n_d2_same += 1
            if sufs[j] == sufs[j + 2]:
                n_d2_suf += 1
            if stems[j] == stems[j + 2]:
                n_d2_stem += 1

    p_y = n_y / max(1, n_pairs)
    p_qo = n_qo / max(1, n_pairs)
    p_qo_given_y = n_y_qo / max(1, n_y)
    y_qo_lift = p_qo_given_y / max(1e-9, p_qo)
    return {
        "p_y": float(p_y),
        "p_qo": float(p_qo),
        "p_qo_given_y": float(p_qo_given_y),
        "y_qo_lift": float(y_qo_lift),
        "d1_exact_repeat_rate": float(n_d1_same / max(1, n_pairs)),
        "d1_stem_repeat_rate": float(n_d1_stem / max(1, n_pairs)),
        "d2_exact_repeat_rate": float(n_d2_same / max(1, n_d2_pairs)),
        "d2_suffix_repeat_rate": float(n_d2_suf / max(1, n_d2_pairs)),
        "d2_stem_repeat_rate": float(n_d2_stem / max(1, n_d2_pairs)),
    }


@dataclass
class S6CalibrationParams:
    """Empirical surface parameters extracted from Voynich Currier B (zero plaintext)."""

    fsa: TenStateSlotFSA
    trans_suf_to_pre: np.ndarray  # shape (n_suf, n_pre), rows sum to 1
    pre_stationary: np.ndarray  # shape (n_pre,)
    ref_cadence: dict[str, float]
    line_len_probs: tuple[np.ndarray, np.ndarray]  # (lengths, probs)


_CACHED_S6_PARAMS: dict[str, S6CalibrationParams] = {}


def fit_s6_calibration_params(zl_path: Path = CANONICAL_ZL_PATH) -> S6CalibrationParams:
    """Fit TenStateSlotFSA + first-order affix transition matrix strictly on Voynich Currier B."""
    key = str(zl_path.resolve())
    if key in _CACHED_S6_PARAMS:
        return _CACHED_S6_PARAMS[key]

    zl = load_canonical(zl_path)
    b_recs = extract_clean_running_lines(zl, currier="B", min_line_len=3)
    b_lines = [r["tokens"] for r in b_recs]
    b_words = [w for line in b_lines for w in line]

    fsa = TenStateSlotFSA(alpha=0.5, em_iters=10).fit(b_words)

    n_suf = len(SUFFIX_CLASSES)
    n_pre = len(PREFIX_CLASSES)
    counts = np.full((n_suf, n_pre), 1.0, dtype=np.float64)
    pre_counts = np.full(n_pre, 1.0, dtype=np.float64)
    len_cnt: Counter[int] = Counter()

    for line in b_lines:
        ln = len(line)
        if 4 <= ln <= 14:
            len_cnt[ln] += 1
        for w in line:
            pre_counts[_PRE_TO_IDX[classify_eva_prefix(w)]] += 1.0
        for j in range(ln - 1):
            si = _SUF_TO_IDX[classify_eva_suffix(line[j])]
            pi = _PRE_TO_IDX[classify_eva_prefix(line[j + 1])]
            counts[si, pi] += 1.0

    trans = counts / counts.sum(axis=1, keepdims=True)
    pre_stat = pre_counts / pre_counts.sum()

    # Keep line lengths in Voynich-typical 7..11 range (mean ~9 tokens/line, matching S3/S4)
    valid_lens = np.array([7, 8, 9, 10, 11], dtype=np.int32)
    l_wts = np.array([max(1, len_cnt.get(int(l), 1)) for l in valid_lens], dtype=np.float64)
    l_wts /= l_wts.sum()

    ref_cadence = measure_surface_cadence(b_lines)

    params = S6CalibrationParams(
        fsa=fsa,
        trans_suf_to_pre=trans,
        pre_stationary=pre_stat,
        ref_cadence=ref_cadence,
        line_len_probs=(valid_lens, l_wts),
    )
    _CACHED_S6_PARAMS[key] = params
    return params


def generate_s6_markov_affix_drift(
    *,
    n_match: int = 6000,
    seed: int = 42,
    zl_path: Path = CANONICAL_ZL_PATH,
    fsa_pool_draws: int = 30000,
    d1_anti_echo_mult: float = 0.12,
    d1_stem_anti_echo_mult: float = 0.35,
    d2_suffix_echo_mult: float = 1.65,
    d2_stem_echo_mult: float = 2.40,
    drift_rho: float = 0.85,
    drift_sigma: float = 0.25,
    tokens_per_folio: int = 165,
) -> SchemeOutput:
    """Generate S6_markov_affix_drift: zero underlying language, pure Slot-FSA + affix Markov + cadence + drift.

    Mathematical guarantee:
      - Zero plaintext input, zero semantic mapping, zero cipher encoding.
      - Every emitted token is drawn exclusively from the 10-state Slot-FSA synthetic pool.
      - First-order affix transition P(prefix_class[t+1] | suffix_class[t]) encodes
        Voynich's empirical -y -> qo- alternation and suffix-to-prefix coupling.
      - Local d=1 anti-echo and d=2 echo cadence act strictly on mechanical surface form.
      - Mild AR(1) folio/session weight drift shifts 4 latent Slot-FSA style buckets smoothly
        across pseudo-folios of ~165 tokens.
    """
    params = fit_s6_calibration_params(zl_path)
    rng = np.random.default_rng(seed + 6060)

    # 1. Sample a pure synthetic token pool from the 10-state Slot-FSA (zero Voynich word copying)
    raw_pool = sample_fsa_tokens(params.fsa, n_draws=fsa_pool_draws, rng=rng)
    pool_counts = Counter(raw_pool)

    # Partition synthetic FSA types by prefix_class (keeping top 300 types per prefix_class for speed)
    n_pre = len(PREFIX_CLASSES)
    n_buckets = 4  # 4 latent non-semantic style buckets for mild folio/session AR(1) drift
    buckets_by_pre: list[dict[str, Any]] = []

    for pi, pcls in enumerate(PREFIX_CLASSES):
        cands = [(w, c) for w, c in pool_counts.items() if classify_eva_prefix(w) == pcls]
        cands.sort(key=lambda x: (-x[1], x[0]))
        cands = cands[:300]
        if not cands:
            # Fallback to global pool if any prefix class were empty
            cands = pool_counts.most_common(100)
        words_arr = [w for w, _ in cands]
        base_wts = np.array([float(c) for _, c in cands], dtype=np.float64)
        base_wts /= base_wts.sum()
        suf_ids = np.array([_SUF_TO_IDX[classify_eva_suffix(w)] for w in words_arr], dtype=np.int32)
        stems = [extract_coarse_stem(w) for w in words_arr]
        uniq_stems = sorted(set(stems))
        st_map = {s: i for i, s in enumerate(uniq_stems)}
        stem_ids = np.array([st_map[s] for s in stems], dtype=np.int32)
        # Assign deterministic non-semantic latent style bucket 0..3 by suffix family so AR(1)
        # folio/session drift smoothly shifts suffix-affix prevalence across pseudo-folios
        # (matching Voynich's REG_06 folio-level affix drift with zero PYTHONHASHSEED dependence).
        style_ids = (suf_ids % n_buckets).astype(np.int32)
        buckets_by_pre.append(
            {
                "words": words_arr,
                "base_wts": base_wts,
                "suf_ids": suf_ids,
                "stem_ids": stem_ids,
                "style_ids": style_ids,
                "word_to_idx": {w: i for i, w in enumerate(words_arr)},
                "stem_to_id": st_map,
            }
        )

    # 2. Generate AR(1) mild folio/session drift over pseudo-folios
    n_folios = max(1, math.ceil(n_match / tokens_per_folio))
    folio_log_w = np.zeros((n_folios, n_buckets), dtype=np.float64)
    folio_log_w[0] = rng.normal(0.0, drift_sigma, size=n_buckets)
    for f in range(1, n_folios):
        folio_log_w[f] = drift_rho * folio_log_w[f - 1] + rng.normal(
            0.0, drift_sigma * math.sqrt(max(1e-6, 1.0 - drift_rho**2)), size=n_buckets
        )
    folio_style_mult = np.exp(folio_log_w)  # shape (n_folios, n_buckets)

    # 3. Pre-plan intact line lengths summing to exact n_match
    valid_lens, l_probs = params.line_len_probs
    line_lengths: list[int] = []
    rem = n_match
    while rem > 0:
        if rem <= 11:
            if rem < 4 and line_lengths:
                # Redistribute short remainder across previous line so every line >= 4
                line_lengths[-1] += rem
                rem = 0
            else:
                line_lengths.append(rem)
                rem = 0
        else:
            ln = int(rng.choice(valid_lens, p=l_probs))
            if rem - ln < 4:
                ln = rem - 4
            line_lengths.append(ln)
            rem -= ln
    assert sum(line_lengths) == n_match

    # 4. Generate tokens line-by-line with first-order affix coupling, d=1 anti-echo, d=2 echo, and folio drift
    lines: list[list[str]] = []
    tok_cursor = 0
    trans_cdf = np.cumsum(params.trans_suf_to_pre, axis=1)
    pre_stat_cdf = np.cumsum(params.pre_stationary)

    # Track per-folio suffix-y share to measure empirical folio drift
    folio_y_counts = np.zeros(n_folios, dtype=np.float64)
    folio_tot_counts = np.zeros(n_folios, dtype=np.float64)

    for ln in line_lengths:
        line_toks: list[str] = []
        line_sufs: list[int] = []
        line_stems: list[str] = []
        for pos in range(ln):
            f_idx = min(n_folios - 1, tok_cursor // tokens_per_folio)
            if pos == 0:
                pi = int(np.searchsorted(pre_stat_cdf, rng.random()))
            else:
                prev_suf = line_sufs[-1]
                pi = int(np.searchsorted(trans_cdf[prev_suf], rng.random()))
            if pi >= n_pre:
                pi = n_pre - 1

            bkt = buckets_by_pre[pi]
            wts = bkt["base_wts"] * folio_style_mult[f_idx][bkt["style_ids"]]

            # d=1 anti-echo (suppress exact immediate repeat and same-stem repeat)
            if pos >= 1:
                prev_w = line_toks[-1]
                prev_idx = bkt["word_to_idx"].get(prev_w)
                if prev_idx is not None:
                    wts[prev_idx] *= d1_anti_echo_mult
                prev_st_id = bkt["stem_to_id"].get(line_stems[-1])
                if prev_st_id is not None:
                    wts[bkt["stem_ids"] == prev_st_id] *= d1_stem_anti_echo_mult

            # d=2 echo cadence (mildly boost lag-2 suffix and stem echo)
            if pos >= 2:
                lag2_suf = line_sufs[-2]
                wts[bkt["suf_ids"] == lag2_suf] *= d2_suffix_echo_mult
                lag2_st_id = bkt["stem_to_id"].get(line_stems[-2])
                if lag2_st_id is not None:
                    wts[bkt["stem_ids"] == lag2_st_id] *= d2_stem_echo_mult

            w_sum = float(wts.sum())
            if w_sum <= 0.0:
                wts = bkt["base_wts"]
                w_sum = float(wts.sum())
            probs = wts / w_sum
            choice_idx = int(np.searchsorted(np.cumsum(probs), rng.random()))
            if choice_idx >= len(bkt["words"]):
                choice_idx = len(bkt["words"]) - 1

            w_emit = bkt["words"][choice_idx]
            suf_emit = int(bkt["suf_ids"][choice_idx])
            stem_emit = extract_coarse_stem(w_emit)

            line_toks.append(w_emit)
            line_sufs.append(suf_emit)
            line_stems.append(stem_emit)

            folio_tot_counts[f_idx] += 1.0
            if w_emit.endswith("y"):
                folio_y_counts[f_idx] += 1.0
            tok_cursor += 1
        lines.append(line_toks)

    cadence = measure_surface_cadence(lines)
    folio_y_rates = folio_y_counts / np.maximum(1.0, folio_tot_counts)
    lag1_folio_corr = (
        float(np.corrcoef(folio_y_rates[:-1], folio_y_rates[1:])[0, 1]) if len(folio_y_rates) >= 3 else 0.0
    )

    return SchemeOutput(
        scheme_id="S6_markov_affix_drift",
        ground_truth_has_language=False,
        is_official_naibbe=False,
        seed=seed,
        n_tokens=n_match,
        lines=lines,
        metadata={
            "generator_class": "non_linguistic_markov_affix_drift",
            "n_lines": len(lines),
            "n_pseudo_folios": n_folios,
            "s6_cadence": cadence,
            "voynich_b_ref_cadence": params.ref_cadence,
            "folio_y_rate_sd": float(np.std(folio_y_rates, ddof=1)) if len(folio_y_rates) > 1 else 0.0,
            "folio_y_rate_lag1_corr": lag1_folio_corr,
        },
    )
