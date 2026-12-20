"""Track 4.5C — Unconfounded Separate CurA / CurB Raw Effect-Size Equivalence Gauntlet
on Combinatorial `M_SlotFSA_v4_comb` & `M_DriftCompound` vs Locked Baselines (`S4`, `S6`, `S7`).

Strictly isolated under `experiments/hunter_sprints/sprint4_5_closure/`.

Key Scientific & Anti-Overfitting Design:
  1. Zero-language combinatorial generators (`ground_truth_has_language = False`, ZERO copying
     of raw Voynich words, ZERO fixed word buckets):
     - `M_SlotFSA_v4_comb`: Fits `TenStateSlotFSA` separately to Currier B and Currier A, then
       generates every token combinatorially on the fly under continuous macro-section (4 sections)
       + folio AR(1) log-weight modulation of FSA arcs and chunk emissions, combined with mild
       short-range paradigm/visual priming calibrated to Voynich's moderate `r_vis|fsa` and
       Track 4.5A's confirmed BODY-locked lag profile.
     - `M_DriftCompound`: Combinatorial prefix + stem/core + suffix generator extracted strictly
       from the register-fitted `TenStateSlotFSA` with low-rate internal compound concatenation,
       section + folio AR(1) component weight drift, and mild short-range priming.
  2. Out-of-Sample Spec Freeze & `p_prime = 0` Ablation (Guard #3):
     - `--tune-only` runs strictly on `seed = 100` (including the `p_prime = 0` ablation on
       `M_SlotFSA_v4_comb` for both CurB and CurA) to freeze minimal hyperparameters BEFORE
       evaluating out-of-sample on `seeds = 42..46`.
  3. Two Strictly Separate Scorecards (NEVER Mixing CurA & CurB References):
     - Scorecard 1: `Currier B` (`N = 23,270`)
     - Scorecard 2: `Currier A` (`N = 11,294`)
     All baselines (`S4_cardan`, `S6_markov`, Sprint 4's `S7_copy_mutate_visual`) are evaluated on
     the exact same `within_line_body_locked` S1 definition and raw effect-size equivalence bands:
       - S1 (`within_line_body_locked` d=1 rate & lag sign): `|log(rate_gen / rate_voy)| <= 0.25`
       - S2 (`PMI` Partial Mantel `S_vis | S_fsa` & `S_naibbe` collapse): `|r_gen - r_voy| <= 0.08` & `q_naibbe > 0.10`
       - S3 (GTX 1660 Ti GPU GWOT `mean_dGW` vs flat `mean_Z_S`, VRAM cap 0.32): `|log(dGW_gen / dGW_voy)| <= 0.30` & `mean_Z_S <= +2.5`
       - S4 (`5g KN MH-OR`, `1-Edit GCC`, `mean_deg`): `|log(mhor)| <= 0.25`, `|log(gcc)| <= 0.15`, `|log(deg)| <= 0.25`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from typing import Any, Sequence

import numpy as np
import torch
from statsmodels.stats.multitest import multipletests

from experiments.e1_calibration.diagnostics import diag_5g_kn_three_way, diag_one_edit_graph
from experiments.e2_decisive_controls.common import (
    CANONICAL_ZL_PATH,
    SLOT_FSA_STATES,
    TenStateSlotFSA,
    _IDX_END,
    _IDX_START,
    extract_clean_running_lines,
    load_canonical,
)
from experiments.e4_cryptanalysis.controls_e4 import (
    generate_s4_labeled,
    generate_s6_labeled,
)
from experiments.hunter_sprints.sprint3_nomenclator.track_3_1_gwot_nomenclator import (
    M_DEFAULT,
    SmoothedWordBigramLM,
    _assign_pseudo_docs_for_lines,
    build_word_graph,
    evaluate_gwot_out_of_sample,
    init_cuda_and_verify_parity,
    load_target_languages,
)
from experiments.hunter_sprints.sprint3_nomenclator.track_3_2_scribal_errors import (
    EVA_CORE_17,
    EVA_STROKE_FAMILIES,
    audit_d1_stutters_on_lines,
    build_confusion_matrices,
    build_predictor_matrices,
    partial_mantel_test,
)
from experiments.hunter_sprints.sprint4_showdown import load_voynich_units_sprint4
from experiments.hunter_sprints.sprint4_showdown.track_4_3_2d_eyeskip_and_s7 import (
    S7_DEFAULT_SPEC,
    generate_s7_copy_mutate_visual,
)
from experiments.hunter_sprints.sprint4_5_closure import (
    LOGS_DIR,
    SEED_PRIMARY,
    SEED_TUNE,
    SEEDS_5,
    append_sprint45_ledger_rows,
    mean_ci95_t,
    sanitize_json,
)
from experiments.hunter_sprints.sprint4_5_closure.track_4_5a_lag_disentangle import (
    compute_body_locked_lag_profile,
)

TRACK_4_5A_JSON = LOGS_DIR / "track_4_5a_lag_disentangle.json"

_G2FAM = {g: fname for fname, gs in EVA_STROKE_FAMILIES.items() for g in gs}
_FAM_PEERS: dict[str, tuple[str, ...]] = {
    g: tuple(p for p in EVA_STROKE_FAMILIES[_G2FAM[g]] if p != g)
    for g in _G2FAM
}
_CORE_INS_GLYPHS: tuple[str, ...] = ("o", "e", "a", "y", "d", "k", "t", "l", "r", "i", "c", "h", "s", "n")
_STATE_IDX = {s: i for i, s in enumerate(SLOT_FSA_STATES)}


# ---------------------------------------------------------------------------
# 1. Pre-Registered Minimal Specs (Frozen via seed=100, Zero Per-Seed Tuning)
# ---------------------------------------------------------------------------
# Note: CurB priming kernel is conditioned strictly on Track 4.5A's confirmed BODY-locked
# L2 excess (CurB L2 Z=+3.18, q=0.024; L1 Z=-0.24), whereas CurA uses symmetric/L1 priming.
M_SLOTFSA_V4_COMB_SPEC: dict[str, dict[str, Any]] = {
    "CurB": {
        "ground_truth_has_language": False,
        "zero_fixed_word_buckets": True,
        "n_sections": 4,
        "tokens_per_folio": 165,
        "emit_temp": 1.00,                  # Pure unmodified TenStateSlotFSA emission fit
        "sigma_sec_arc": 0.55,
        "sigma_sec_emit": 0.55,
        "folio_ar_rho": 0.80,
        "sigma_fol_arc": 0.15,
        "sigma_fol_emit": 0.22,
        "p_prime": 0.032,
        "lag_probs_1_2": (0.25, 0.75),      # Lag-2 biased per Track 4.5A CurB BODY-locked L2
        "p_vis_mix": 0.22,                  # Mild visual vs general FSA-valid 1-edit mix (targets r~0.22)
        "p_sub_vs_indel": 0.72,
        "avoid_exact_d0_repeat": True,
        "avoid_l1_d1_prob": 0.25,           # Mild immediate d=1 anti-echo matching CurB L1<L2
    },
    "CurA": {
        "ground_truth_has_language": False,
        "zero_fixed_word_buckets": True,
        "n_sections": 4,
        "tokens_per_folio": 135,
        "emit_temp": 1.00,                  # Pure unmodified TenStateSlotFSA emission fit
        "sigma_sec_arc": 0.40,
        "sigma_sec_emit": 0.45,
        "folio_ar_rho": 0.75,
        "sigma_fol_arc": 0.12,
        "sigma_fol_emit": 0.20,
        "p_prime": 0.030,
        "lag_probs_1_2": (0.65, 0.35),      # Symmetric/L1-leaning per Track 4.5A CurA BODY-locked
        "p_vis_mix": 0.12,                  # Mild visual mix matching CurA r~0.09
        "p_sub_vs_indel": 0.72,
        "avoid_exact_d0_repeat": True,
        "avoid_l1_d1_prob": 0.0,
    },
}

M_DRIFT_COMPOUND_SPEC: dict[str, dict[str, Any]] = {
    "CurB": {
        "ground_truth_has_language": False,
        "zero_fixed_word_buckets": True,
        "n_sections": 4,
        "tokens_per_folio": 165,
        "n_prefixes": 28,
        "n_cores": 65,
        "n_suffixes": 32,
        "p_compound": 0.14,
        "sigma_sec_comp": 0.75,
        "folio_ar_rho": 0.80,
        "sigma_fol_comp": 0.25,
        "p_prime": 0.032,
        "lag_probs_1_2": (0.25, 0.75),
        "p_vis_mix": 0.22,
        "p_sub_vs_indel": 0.72,
        "avoid_exact_d0_repeat": True,
        "avoid_l1_d1_prob": 0.25,
    },
    "CurA": {
        "ground_truth_has_language": False,
        "zero_fixed_word_buckets": True,
        "n_sections": 4,
        "tokens_per_folio": 135,
        "n_prefixes": 28,
        "n_cores": 65,
        "n_suffixes": 32,
        "p_compound": 0.12,
        "sigma_sec_comp": 0.38,
        "folio_ar_rho": 0.75,
        "sigma_fol_comp": 0.20,
        "p_prime": 0.018,
        "lag_probs_1_2": (0.60, 0.40),
        "p_vis_mix": 0.14,
        "p_sub_vs_indel": 0.72,
        "avoid_exact_d0_repeat": True,
        "avoid_l1_d1_prob": 0.0,
    },
}


# ---------------------------------------------------------------------------
# 2. Register-Specific TenStateSlotFSA Fitting & Mixed Visual/Morph Mutator
# ---------------------------------------------------------------------------
_FSA_CACHE: dict[str, tuple[TenStateSlotFSA, tuple[np.ndarray, np.ndarray]]] = {}


def get_register_fsa_and_line_lens(register: str) -> tuple[TenStateSlotFSA, tuple[np.ndarray, np.ndarray]]:
    """Fit TenStateSlotFSA and empirical line-length distribution strictly to CurB or CurA."""
    if register in _FSA_CACHE:
        return _FSA_CACHE[register]
    cur_code = "B" if register == "CurB" else "A"
    zl = load_canonical(CANONICAL_ZL_PATH)
    recs = extract_clean_running_lines(zl, currier=cur_code, min_line_len=3)
    lines = [r["tokens"] for r in recs]
    words = [w for ln in lines for w in ln]
    fsa = TenStateSlotFSA(alpha=0.5, em_iters=10).fit(words)

    # Preserve realistic register line-length distribution (CurB longer lines ~9-11; CurA shorter ~6-9)
    len_cnt = Counter(len(ln) for ln in lines if 4 <= len(ln) <= 13)
    valid_lens = np.array(sorted(len_cnt.keys()), dtype=np.int32)
    l_wts = np.array([float(len_cnt[int(l)]) for l in valid_lens], dtype=np.float64)
    l_wts /= l_wts.sum()
    _FSA_CACHE[register] = (fsa, (valid_lens, l_wts))
    return _FSA_CACHE[register]


def _mutate_mixed_fsa_valid(
    w: str,
    fsa: TenStateSlotFSA,
    rng: np.random.Generator,
    *,
    p_vis_mix: float,
    p_sub: float,
    valid_cache: dict[str, bool],
) -> str | None:
    """Apply a single FSA-valid 1-edit mutation: visual-stroke-family (p_vis_mix) or general paradigm (1-p_vis_mix)."""
    L = len(w)
    if L < 3:
        return None

    use_visual = float(rng.random()) < p_vis_mix
    do_sub = float(rng.random()) < p_sub
    cands: list[str] = []

    if do_sub:
        if use_visual:
            for i, ch in enumerate(w):
                peers = _FAM_PEERS.get(ch)
                if not peers:
                    continue
                for p in peers:
                    cands.append(w[:i] + p + w[i + 1 :])
        else:
            # General FSA-valid 1-char substitution across core EVA alphabet (non-visual paradigm variation)
            for i, ch in enumerate(w):
                for p in EVA_CORE_17:
                    if p != ch:
                        cands.append(w[:i] + p + w[i + 1 :])
    else:
        if L >= 4:
            for i in range(L):
                cw = w[:i] + w[i + 1 :]
                if len(cw) >= 3:
                    cands.append(cw)
        if L <= 9:
            for pos in range(L + 1):
                g = _CORE_INS_GLYPHS[int(rng.integers(0, len(_CORE_INS_GLYPHS)))]
                cands.append(w[:pos] + g + w[pos:])

    if not cands:
        return None
    valid: list[str] = []
    for cw in cands:
        if cw == w:
            continue
        ok = valid_cache.get(cw)
        if ok is None:
            ok = bool(fsa.prob_fsa_only(cw) > 0.0)
            valid_cache[cw] = ok
        if ok:
            valid.append(cw)
    if not valid:
        return None
    return valid[int(rng.integers(0, len(valid)))]


def _is_edit1_str(a: str, b: str) -> bool:
    la, lb = len(a), len(b)
    if abs(la - lb) > 1 or a == b:
        return False
    if la == lb:
        diffs = 0
        for ca, cb in zip(a, b):
            if ca != cb:
                diffs += 1
                if diffs > 1:
                    return False
        return diffs == 1
    short, long = (a, b) if la < lb else (b, a)
    i = j = diffs = 0
    while i < len(short) and j < len(long):
        if short[i] != long[j]:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
        else:
            i += 1
            j += 1
    return True


def _sample_single_fsa_token(
    next_states: dict[int, np.ndarray],
    next_cdfs: dict[int, np.ndarray],
    emit_chunks: dict[int, tuple[str, ...]],
    emit_cdfs: dict[int, np.ndarray],
    rng: np.random.Generator,
    max_steps: int = 12,
) -> str:
    for _attempt in range(30):
        state = _IDX_START
        parts: list[str] = []
        for _ in range(max_steps):
            cdf = next_cdfs[state]
            idx = int(np.searchsorted(cdf, rng.random()))
            if idx >= len(cdf):
                idx = len(cdf) - 1
            nxt = int(next_states[state][idx])
            if nxt == _IDX_END:
                break
            ecdf = emit_cdfs[nxt]
            eidx = int(np.searchsorted(ecdf, rng.random()))
            if eidx >= len(ecdf):
                eidx = len(ecdf) - 1
            parts.append(emit_chunks[nxt][eidx])
            state = nxt
        tok = "".join(parts)
        if 1 <= len(tok) <= 14:
            return tok
    return "chedy"


# ---------------------------------------------------------------------------
# 3. Generator 1: M_SlotFSA_v4_comb (Zero Fixed Word Buckets!)
# ---------------------------------------------------------------------------
def generate_m_slotfsa_v4_comb(
    *,
    register: str,
    n_match: int,
    seed: int,
    spec_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate zero-language M_SlotFSA_v4_comb combinatorially on the fly (ZERO fixed word buckets)."""
    spec = dict(M_SLOTFSA_V4_COMB_SPEC[register])
    if spec_override:
        spec.update(spec_override)

    fsa, (valid_lens, len_probs) = get_register_fsa_and_line_lens(register)
    rng = np.random.default_rng(seed + (8100 if register == "CurB" else 8200))

    n_sec = int(spec["n_sections"])
    toks_per_fol = int(spec["tokens_per_folio"])
    n_folios = max(4, int(math.ceil(n_match / float(toks_per_fol))))
    sig_sa = float(spec["sigma_sec_arc"])
    sig_se = float(spec["sigma_sec_emit"])
    rho = float(spec["folio_ar_rho"])
    sig_fa = float(spec["sigma_fol_arc"])
    sig_fe = float(spec["sigma_fol_emit"])
    p_prime = float(spec["p_prime"])
    p_lag1, p_lag2 = spec["lag_probs_1_2"]
    p_vis_mix = float(spec["p_vis_mix"])
    p_sub = float(spec["p_sub_vs_indel"])
    avoid_d0 = bool(spec["avoid_exact_d0_repeat"])
    avoid_l1_d1 = float(spec["avoid_l1_d1_prob"])

    # Pre-index FSA base log-probabilities for arcs & emissions
    arc_keys: list[int] = [u for u, vs in fsa.allowed_next.items() if vs]
    base_arc_logp: dict[int, np.ndarray] = {}
    next_states: dict[int, np.ndarray] = {}
    for u in arc_keys:
        vs = fsa.allowed_next[u]
        ps = np.array([max(fsa.trans_prob[(u, v)], 1e-12) for v in vs], dtype=np.float64)
        ps /= ps.sum()
        base_arc_logp[u] = np.log(ps)
        next_states[u] = np.array(vs, dtype=np.int32)

    emit_temp = float(spec.get("emit_temp", 1.0))
    emit_keys: list[int] = list(fsa.emit_vocab.keys())
    base_emit_logp: dict[int, np.ndarray] = {}
    emit_chunks: dict[int, tuple[str, ...]] = {}
    for s_i in emit_keys:
        chunks = fsa.emit_vocab[s_i]
        ps = np.array([max(fsa.emit_prob[(s_i, c)], 1e-12) for c in chunks], dtype=np.float64)
        ps /= ps.sum()
        lp = np.log(ps) / max(0.5, emit_temp)
        lp -= lp.max()
        p_t = np.exp(lp)
        p_t /= p_t.sum()
        base_emit_logp[s_i] = np.log(p_t)
        emit_chunks[s_i] = chunks

    # Draw 4 persistent section-level arc & emission log-weight modulations (ZERO static word buckets!)
    sec_arc_shift = [
        {u: rng.normal(0.0, sig_sa, size=len(base_arc_logp[u])) for u in arc_keys}
        for _ in range(n_sec)
    ]
    sec_emit_shift = [
        {s_i: rng.normal(0.0, sig_se, size=len(base_emit_logp[s_i])) for s_i in emit_keys}
        for _ in range(n_sec)
    ]

    # Smooth AR(1) folio drift over arc & emission log-weights
    innov_scale = math.sqrt(max(1e-6, 1.0 - rho * rho))
    fol_arc_drift = {u: rng.normal(0.0, sig_fa, size=len(base_arc_logp[u])) for u in arc_keys}
    fol_emit_drift = {s_i: rng.normal(0.0, sig_fe, size=len(base_emit_logp[s_i])) for s_i in emit_keys}

    valid_cache: dict[str, bool] = {}
    lines: list[list[str]] = []
    line_docs: list[str] = []
    all_toks: list[str] = []
    n_primed = 0

    for fi in range(n_folios):
        if len(all_toks) >= n_match:
            break
        sec_i = min(n_sec - 1, int((fi * n_sec) // n_folios))
        if fi > 0:
            for u in arc_keys:
                fol_arc_drift[u] = rho * fol_arc_drift[u] + rng.normal(0.0, sig_fa * innov_scale, size=len(base_arc_logp[u]))
            for s_i in emit_keys:
                fol_emit_drift[s_i] = rho * fol_emit_drift[s_i] + rng.normal(0.0, sig_fe * innov_scale, size=len(base_emit_logp[s_i]))

        # Build this folio's exact normalized combinatorial FSA CDFs
        cur_next_cdfs: dict[int, np.ndarray] = {}
        for u in arc_keys:
            lw = base_arc_logp[u] + sec_arc_shift[sec_i][u] + fol_arc_drift[u]
            lw -= lw.max()
            p = np.exp(lw)
            p /= p.sum()
            cur_next_cdfs[u] = np.cumsum(p)
        cur_emit_cdfs: dict[int, np.ndarray] = {}
        for s_i in emit_keys:
            lw = base_emit_logp[s_i] + sec_emit_shift[sec_i][s_i] + fol_emit_drift[s_i]
            lw -= lw.max()
            p = np.exp(lw)
            p /= p.sum()
            cur_emit_cdfs[s_i] = np.cumsum(p)

        fol_target = min(toks_per_fol, n_match - len(all_toks))
        # Generate intact lines within folio so within-line priming never crosses line breaks
        produced = 0
        while produced < fol_target:
            rem = fol_target - produced
            ll = int(rng.choice(valid_lens, p=len_probs))
            if rem <= ll + 3:
                ll = rem
            cur_line: list[str] = []
            for pos in range(ll):
                chosen: str | None = None
                if p_prime > 0.0 and pos >= 1 and float(rng.random()) < p_prime:
                    # Pick lag 1 or lag 2 strictly within the current line
                    if pos >= 2 and float(rng.random()) >= p_lag1:
                        src_w = cur_line[pos - 2]
                    else:
                        src_w = cur_line[pos - 1]
                    mut_w = _mutate_mixed_fsa_valid(
                        src_w, fsa, rng, p_vis_mix=p_vis_mix, p_sub=p_sub, valid_cache=valid_cache,
                    )
                    if mut_w is not None and (not cur_line or mut_w != cur_line[-1]):
                        chosen = mut_w
                        n_primed += 1

                if chosen is None:
                    chosen = _sample_single_fsa_token(next_states, cur_next_cdfs, emit_chunks, cur_emit_cdfs, rng)
                    if cur_line:
                        # Mild d=0 immediate-repeat avoidance matching Voynich (~0.3% exact repeat)
                        if avoid_d0 and chosen == cur_line[-1] and float(rng.random()) < 0.90:
                            chosen = _sample_single_fsa_token(next_states, cur_next_cdfs, emit_chunks, cur_emit_cdfs, rng)
                        # Mild L1 d=1 anti-echo when conditioned on CurB BODY-locked L1 < L2
                        elif avoid_l1_d1 > 0.0 and len(chosen) >= 3 and len(cur_line[-1]) >= 3 and _is_edit1_str(chosen, cur_line[-1]) and float(rng.random()) < avoid_l1_d1:
                            chosen = _sample_single_fsa_token(next_states, cur_next_cdfs, emit_chunks, cur_emit_cdfs, rng)

                cur_line.append(chosen)
                all_toks.append(chosen)
            lines.append(cur_line)
            line_docs.append(f"fsacomb_{register}_sec{sec_i}_f{fi:03d}")
            produced += len(cur_line)

    return {
        "corpus_id": f"M_SlotFSA_v4_comb_{register}",
        "ground_truth_has_language": False,
        "register": register,
        "seed": int(seed),
        "spec": spec,
        "n_tokens": len(all_toks),
        "n_primed": n_primed,
        "lines": lines,
        "line_docs": line_docs,
    }


# ---------------------------------------------------------------------------
# 4. Generator 2: M_DriftCompound (Combinatorial Stem + Affix + Compound Drift)
# ---------------------------------------------------------------------------
def _extract_combinatorial_inventories(
    fsa: TenStateSlotFSA,
    *,
    n_pre: int,
    n_core: int,
    n_suf: int,
    seed: int,
) -> tuple[tuple[list[str], np.ndarray], tuple[list[str], np.ndarray], tuple[list[str], np.ndarray]]:
    """Build combinatorial prefix, core/stem, and suffix inventories strictly from TenStateSlotFSA tables."""
    rng = np.random.default_rng(seed + 8301)

    def _draw_state(s_name: str, n: int) -> list[str]:
        si = _STATE_IDX[s_name]
        chunks = fsa.emit_vocab[si]
        ps = np.array([max(fsa.emit_prob[(si, c)], 1e-12) for c in chunks], dtype=np.float64)
        ps /= ps.sum()
        idx = rng.choice(len(chunks), size=n, p=ps)
        return [chunks[int(i)] for i in idx]

    # Walk FSA paths to tally combinatorial slot segments (PRE_Q/ONSET | V_E/V_OA+BRIDGE | CODA_*)
    pre_cnt: Counter[str] = Counter()
    core_cnt: Counter[str] = Counter()
    suf_cnt: Counter[str] = Counter()

    next_states = {u: np.array(vs, dtype=np.int32) for u, vs in fsa.allowed_next.items() if vs}
    next_cdfs = {}
    for u, vs in fsa.allowed_next.items():
        if vs:
            ps = np.array([max(fsa.trans_prob[(u, v)], 1e-12) for v in vs], dtype=np.float64)
            ps /= ps.sum()
            next_cdfs[u] = np.cumsum(ps)
    emit_chunks = dict(fsa.emit_vocab)
    emit_cdfs = {}
    for si, chs in emit_chunks.items():
        ps = np.array([max(fsa.emit_prob[(si, c)], 1e-12) for c in chs], dtype=np.float64)
        ps /= ps.sum()
        emit_cdfs[si] = np.cumsum(ps)

    pre_set = {_STATE_IDX["PRE_Q"], _STATE_IDX["ONSET"]}
    core_set = {_STATE_IDX["V_E"], _STATE_IDX["V_OA"], _STATE_IDX["BRIDGE"]}
    suf_set = {_STATE_IDX["CODA_IN"], _STATE_IDX["CODA_LR"], _STATE_IDX["CODA_DY"]}

    for _ in range(25000):
        st = _IDX_START
        p_parts, c_parts, s_parts = [], [], []
        for _step in range(12):
            cdf = next_cdfs[st]
            idx = int(np.searchsorted(cdf, rng.random()))
            if idx >= len(cdf):
                idx = len(cdf) - 1
            nxt = int(next_states[st][idx])
            if nxt == _IDX_END:
                break
            ecdf = emit_cdfs[nxt]
            eidx = int(np.searchsorted(ecdf, rng.random()))
            if eidx >= len(ecdf):
                eidx = len(ecdf) - 1
            ch = emit_chunks[nxt][eidx]
            if nxt in pre_set:
                p_parts.append(ch)
            elif nxt in core_set:
                c_parts.append(ch)
            elif nxt in suf_set:
                s_parts.append(ch)
            st = nxt
        pre_cnt["".join(p_parts)] += 1
        core_cnt["".join(c_parts)] += 1
        suf_cnt["".join(s_parts)] += 1

    def _top_norm(cnt: Counter[str], k: int, allow_empty: bool) -> tuple[list[str], np.ndarray]:
        items = [(w, c) for w, c in cnt.most_common() if (allow_empty or len(w) > 0)][:k]
        ws = [w for w, _ in items]
        ps = np.array([float(c) for _, c in items], dtype=np.float64)
        ps /= ps.sum()
        return ws, ps

    return (
        _top_norm(pre_cnt, n_pre, allow_empty=True),
        _top_norm(core_cnt, n_core, allow_empty=False),
        _top_norm(suf_cnt, n_suf, allow_empty=True),
    )


def generate_m_drift_compound(
    *,
    register: str,
    n_match: int,
    seed: int,
    spec_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate zero-language M_DriftCompound: combinatorial prefix + stem (+compound) + suffix with AR(1) drift."""
    spec = dict(M_DRIFT_COMPOUND_SPEC[register])
    if spec_override:
        spec.update(spec_override)

    fsa, (valid_lens, len_probs) = get_register_fsa_and_line_lens(register)
    (pre_ws, pre_p), (core_ws, core_p), (suf_ws, suf_p) = _extract_combinatorial_inventories(
        fsa, n_pre=int(spec["n_prefixes"]), n_core=int(spec["n_cores"]), n_suf=int(spec["n_suffixes"]), seed=seed,
    )
    rng = np.random.default_rng(seed + (8400 if register == "CurB" else 8500))

    n_sec = int(spec["n_sections"])
    toks_per_fol = int(spec["tokens_per_folio"])
    n_folios = max(4, int(math.ceil(n_match / float(toks_per_fol))))
    p_comp = float(spec["p_compound"])
    sig_s = float(spec["sigma_sec_comp"])
    rho = float(spec["folio_ar_rho"])
    sig_f = float(spec["sigma_fol_comp"])
    p_prime = float(spec["p_prime"])
    p_lag1, _ = spec["lag_probs_1_2"]
    p_vis_mix = float(spec["p_vis_mix"])
    p_sub = float(spec["p_sub_vs_indel"])
    avoid_d0 = bool(spec["avoid_exact_d0_repeat"])
    avoid_l1_d1 = float(spec["avoid_l1_d1_prob"])

    base_lp = (np.log(pre_p), np.log(core_p), np.log(suf_p))
    sec_sh = [
        (
            rng.normal(0.0, sig_s, size=len(pre_ws)),
            rng.normal(0.0, sig_s, size=len(core_ws)),
            rng.normal(0.0, sig_s, size=len(suf_ws)),
        )
        for _ in range(n_sec)
    ]
    innov = math.sqrt(max(1e-6, 1.0 - rho * rho))
    fol_dr = [
        rng.normal(0.0, sig_f, size=len(pre_ws)),
        rng.normal(0.0, sig_f, size=len(core_ws)),
        rng.normal(0.0, sig_f, size=len(suf_ws)),
    ]

    # Short combinatorial medial stems for low-rate compound concatenation
    short_cores = [c for c in core_ws if 1 <= len(c) <= 3] or core_ws[:10]

    def _draw_compound_tok(cdfs: tuple[np.ndarray, np.ndarray, np.ndarray]) -> str:
        for _ in range(25):
            ip = min(len(pre_ws) - 1, int(np.searchsorted(cdfs[0], rng.random())))
            ic = min(len(core_ws) - 1, int(np.searchsorted(cdfs[1], rng.random())))
            isuf = min(len(suf_ws) - 1, int(np.searchsorted(cdfs[2], rng.random())))
            mid = core_ws[ic]
            if float(rng.random()) < p_comp and len(mid) <= 4:
                mid = mid + short_cores[int(rng.integers(0, len(short_cores)))]
            w = pre_ws[ip] + mid + suf_ws[isuf]
            if 1 <= len(w) <= 14:
                return w
        return "chedy"

    valid_cache: dict[str, bool] = {}
    lines: list[list[str]] = []
    line_docs: list[str] = []
    all_toks: list[str] = []
    n_primed = 0

    for fi in range(n_folios):
        if len(all_toks) >= n_match:
            break
        sec_i = min(n_sec - 1, int((fi * n_sec) // n_folios))
        if fi > 0:
            for k_c in range(3):
                fol_dr[k_c] = rho * fol_dr[k_c] + rng.normal(0.0, sig_f * innov, size=len(fol_dr[k_c]))

        cdfs_l = []
        for k_c in range(3):
            lw = base_lp[k_c] + sec_sh[sec_i][k_c] + fol_dr[k_c]
            lw -= lw.max()
            p = np.exp(lw)
            p /= p.sum()
            cdfs_l.append(np.cumsum(p))
        cdfs = (cdfs_l[0], cdfs_l[1], cdfs_l[2])

        fol_target = min(toks_per_fol, n_match - len(all_toks))
        produced = 0
        while produced < fol_target:
            rem = fol_target - produced
            ll = int(rng.choice(valid_lens, p=len_probs))
            if rem <= ll + 3:
                ll = rem
            cur_line: list[str] = []
            for pos in range(ll):
                chosen: str | None = None
                if p_prime > 0.0 and pos >= 1 and float(rng.random()) < p_prime:
                    src_w = cur_line[pos - 2] if (pos >= 2 and float(rng.random()) >= p_lag1) else cur_line[pos - 1]
                    mut_w = _mutate_mixed_fsa_valid(
                        src_w, fsa, rng, p_vis_mix=p_vis_mix, p_sub=p_sub, valid_cache=valid_cache,
                    )
                    if mut_w is not None and (not cur_line or mut_w != cur_line[-1]):
                        chosen = mut_w
                        n_primed += 1
                if chosen is None:
                    chosen = _draw_compound_tok(cdfs)
                    if cur_line:
                        if avoid_d0 and chosen == cur_line[-1] and float(rng.random()) < 0.90:
                            chosen = _draw_compound_tok(cdfs)
                        elif avoid_l1_d1 > 0.0 and len(chosen) >= 3 and len(cur_line[-1]) >= 3 and _is_edit1_str(chosen, cur_line[-1]) and float(rng.random()) < avoid_l1_d1:
                            chosen = _draw_compound_tok(cdfs)
                cur_line.append(chosen)
                all_toks.append(chosen)
            lines.append(cur_line)
            line_docs.append(f"driftcomp_{register}_sec{sec_i}_f{fi:03d}")
            produced += len(cur_line)

    return {
        "corpus_id": f"M_DriftCompound_{register}",
        "ground_truth_has_language": False,
        "register": register,
        "seed": int(seed),
        "spec": spec,
        "n_tokens": len(all_toks),
        "n_primed": n_primed,
        "lines": lines,
        "line_docs": line_docs,
    }


# ---------------------------------------------------------------------------
# 5. Unified 4-Signature Evaluator (Consistent BODY-Locked S1!) & Equivalence Bands
# ---------------------------------------------------------------------------
def eval_four_signatures_v45(
    name: str,
    lines: Sequence[Sequence[str]],
    line_docs: Sequence[str],
    *,
    preds_17: dict[str, np.ndarray],
    tgt_graphs: dict[str, dict[str, Any]],
    tgt_lms: dict[str, SmoothedWordBigramLM],
    seed: int,
) -> dict[str, Any]:
    """Evaluate all 4 signatures identically using within_line_body_locked S1 across every model & reference."""
    flat_words = [w for ln in lines for w in ln if w]
    n_tok = len(flat_words)

    # S1: Exact within_line_body_locked d=1 profile (L1, L2, L1-L2, 1,000 perms)
    bl = compute_body_locked_lag_profile(
        lines, alphabet="eva", max_lag=4, min_len=3, n_perms=1000, n_boot=0,
        seed=seed + 10, run_all_three_modes=False,
    )["within_line_body_locked"]
    l1 = bl["d1_lags"]["1"]
    l2 = bl["d1_lags"]["2"]
    df = bl["l1_minus_l2_d1"]

    # S2: Frequency-adjusted PMI Partial Mantel S_vis | S_fsa vs S_naibbe | Vis+FSA
    s_adj = audit_d1_stutters_on_lines(lines, alphabet="eva", min_len=3, n_perms=200, seed=seed + 20)
    g_cnt = Counter(ch for w in flat_words for ch in w)
    cm = build_confusion_matrices(s_adj["sub_pairs"], EVA_CORE_17, g_cnt)
    M_pmi = cm["M_pmi_err"]
    pm_vis = partial_mantel_test(M_pmi, preds_17["S_vis"], [preds_17["S_fsa_fitted"]], n_perms=1000, seed=seed + 21)
    pm_fsa = partial_mantel_test(M_pmi, preds_17["S_fsa_fitted"], [preds_17["S_vis"]], n_perms=1000, seed=seed + 22)
    pm_nai = partial_mantel_test(M_pmi, preds_17["S_naibbe_hom_sub"], [preds_17["S_vis"], preds_17["S_fsa_fitted"]], n_perms=1000, seed=seed + 23)
    _, q_pm, _, _ = multipletests([pm_vis["p_partial"], pm_fsa["p_partial"], pm_nai["p_partial"]], alpha=0.05, method="fdr_bh")
    sig2 = {
        "n_sub_pairs": int(cm["n_pairs_in_alphabet"]),
        "r_vis_given_fsa": float(pm_vis["r_partial"]),
        "p_vis_given_fsa": float(pm_vis["p_partial"]),
        "q_vis_given_fsa": float(q_pm[0]),
        "r_fsa_given_vis": float(pm_fsa["r_partial"]),
        "q_fsa_given_vis": float(q_pm[1]),
        "r_naibbe_given_both": float(pm_nai["r_partial"]),
        "p_naibbe_given_both": float(pm_nai["p_partial"]),
        "q_naibbe_given_both": float(q_pm[2]),
    }

    # S3: GPU GTX 1660 Ti GWOT raw dGW vs Z_S across Lat / It14 / DE
    n_l = len(lines)
    cut = max(5, min(n_l - 5, int(round(n_l * 0.80))))
    tr_l, te_l = [list(x) for x in lines[:cut]], [list(x) for x in lines[cut:]]
    tr_d, te_d = list(line_docs[:cut]), list(line_docs[cut:])
    sig3_by_lm: dict[str, Any] = {}
    dgws, zgws, zss = [], [], []
    for lname in ("latin_celsus_v", "it14_tail", "de_enhg_1490"):
        rg = evaluate_gwot_out_of_sample(
            tr_l, tr_d, te_l, te_d, tgt_graphs[lname], tgt_lms[lname],
            M=M_DEFAULT, alpha_freq=0.02, seed=seed,
        )
        sig3_by_lm[lname] = {
            "d_gw_dist": float(rg["d_gw_dist"]),
            "z_gw_dist": float(rg["z_gw_dist"]),
            "d_word_bpt_shuf": float(rg["d_word_bpt_shuf"]),
            "z_word_shuf": float(rg["z_word_shuf"]),
        }
        dgws.append(float(rg["d_gw_dist"]))
        zgws.append(float(rg["z_gw_dist"]))
        zss.append(float(rg["z_word_shuf"]))
    sig3 = {
        "by_lm": sig3_by_lm,
        "mean_d_gw": float(np.mean(dgws)),
        "mean_z_gw": float(np.mean(zgws)),
        "mean_z_s": float(np.mean(zss)),
        "max_z_s": float(np.max(zss)),
    }

    # S4: Locked 5g KN 3-way MH-OR & 1-Edit Levenshtein GCC + mean_deg
    kn_full = diag_5g_kn_three_way([list(ln) for ln in lines], seed=seed)
    gcc_full = diag_one_edit_graph(flat_words, top_k=500)
    sig4 = {
        "mh_or": float(kn_full["mh_or"]),
        "cmh_z": float(kn_full["cmh_z"]),
        "gcc_frac": float(gcc_full["giant_cc_frac"]),
        "mean_deg": float(gcc_full["mean_degree"]),
    }

    return {
        "name": name,
        "seed": int(seed),
        "n_tokens": n_tok,
        "n_types": len(set(flat_words)),
        "sig1_body_locked": {
            "l1_rate_pct": float(l1["rate_pct"]),
            "l1_null_pct": float(l1["null_mean_pct"]),
            "l1_excess_pp": float(l1["excess_pp"]),
            "l1_z": float(l1["z_score"]),
            "l2_rate_pct": float(l2["rate_pct"]),
            "l2_null_pct": float(l2["null_mean_pct"]),
            "l2_excess_pp": float(l2["excess_pp"]),
            "l2_z": float(l2["z_score"]),
            "l1_minus_l2_pp": float(df["obs_diff_pp"]),
            "l1_minus_l2_z": float(df["z_score"]),
        },
        "sig2_pmi": sig2,
        "sig3_gwot": sig3,
        "sig4_kn5_gcc": sig4,
    }


def _equiv_log_ratio(val: float, ref: float, tol: float) -> tuple[str, float | None]:
    if ref <= 0.0 or val <= 0.0:
        return ("MISS_UNDERSHOOT" if val < ref else "MISS_OVERSHOOT"), None
    lr = math.log(val / ref)
    if abs(lr) <= tol:
        return "PASS", lr
    return ("MISS_UNDERSHOOT" if lr < -tol else "MISS_OVERSHOOT"), lr


def _equiv_abs_diff(val: float, ref: float, tol: float) -> tuple[str, float]:
    diff = val - ref
    if abs(diff) <= tol:
        return "PASS", diff
    return ("MISS_UNDERSHOOT" if diff < -tol else "MISS_OVERSHOOT"), diff


def score_model_against_reference(
    model_name: str,
    runs: Sequence[dict[str, Any]],
    ref: dict[str, Any],
    *,
    register: str,
    curB_l2_confirmed: bool,
) -> dict[str, Any]:
    """Aggregate 5 seeds (raw means ± 95% Student-t CIs, ddof=1) and apply strict raw equivalence bands."""
    primary_lag = "l2" if (register == "CurB" and curB_l2_confirmed) else "l1"
    r_s1 = ref["sig1_body_locked"]
    r_s2 = ref["sig2_pmi"]
    r_s3 = ref["sig3_gwot"]
    r_s4 = ref["sig4_kn5_gcc"]

    # Collect per-seed raw arrays
    s1_l1_rate = mean_ci95_t([r["sig1_body_locked"]["l1_rate_pct"] for r in runs])
    s1_l2_rate = mean_ci95_t([r["sig1_body_locked"]["l2_rate_pct"] for r in runs])
    s1_prim_rate = s1_l2_rate if primary_lag == "l2" else s1_l1_rate
    s1_prim_ex = mean_ci95_t([r["sig1_body_locked"][f"{primary_lag}_excess_pp"] for r in runs])
    s1_prim_z = mean_ci95_t([r["sig1_body_locked"][f"{primary_lag}_z"] for r in runs])
    s1_diff_pp = mean_ci95_t([r["sig1_body_locked"]["l1_minus_l2_pp"] for r in runs])

    s2_r_vis = mean_ci95_t([r["sig2_pmi"]["r_vis_given_fsa"] for r in runs])
    s2_r_nai = mean_ci95_t([r["sig2_pmi"]["r_naibbe_given_both"] for r in runs])
    s2_nai_q_gt010_frac = float(np.mean([r["sig2_pmi"]["q_naibbe_given_both"] > 0.10 for r in runs]))
    s2_vis_q_lt005_frac = float(np.mean([r["sig2_pmi"]["q_vis_given_fsa"] < 0.05 for r in runs]))

    s3_dgw = mean_ci95_t([r["sig3_gwot"]["mean_d_gw"] for r in runs])
    s3_zgw = mean_ci95_t([r["sig3_gwot"]["mean_z_gw"] for r in runs])
    s3_zs = mean_ci95_t([r["sig3_gwot"]["mean_z_s"] for r in runs])

    s4_mhor = mean_ci95_t([r["sig4_kn5_gcc"]["mh_or"] for r in runs])
    s4_gcc = mean_ci95_t([r["sig4_kn5_gcc"]["gcc_frac"] for r in runs])
    s4_deg = mean_ci95_t([r["sig4_kn5_gcc"]["mean_deg"] for r in runs])

    # Band evaluations
    ref_s1_rate = float(r_s1[f"{primary_lag}_rate_pct"])
    ref_s1_ex = float(r_s1[f"{primary_lag}_excess_pp"])
    s1_rate_st, s1_lr = _equiv_log_ratio(s1_prim_rate["mean"], ref_s1_rate, 0.25)
    s1_sign_ok = (s1_prim_ex["mean"] > 0.0) if (ref_s1_ex > 0.0) else (s1_prim_ex["mean"] <= 0.0)
    if s1_rate_st == "PASS" and s1_sign_ok:
        s1_verdict = "PASS"
    elif s1_rate_st != "PASS":
        s1_verdict = s1_rate_st
    else:
        s1_verdict = "MISS_UNDERSHOOT"  # failed lag-excess sign

    s2_r_st, s2_diff = _equiv_abs_diff(s2_r_vis["mean"], float(r_s2["r_vis_given_fsa"]), 0.08)
    s2_nai_ok = s2_nai_q_gt010_frac >= 0.80
    if s2_r_st == "PASS" and s2_nai_ok:
        s2_verdict = "PASS"
    elif s2_r_st != "PASS":
        s2_verdict = s2_r_st
    else:
        s2_verdict = "MISS_OVERSHOOT"

    s3_dgw_st, s3_lr = _equiv_log_ratio(s3_dgw["mean"], float(r_s3["mean_d_gw"]), 0.30)
    s3_zs_ok = s3_zs["mean"] <= 2.5
    if s3_dgw_st == "PASS" and s3_zs_ok:
        s3_verdict = "PASS"
    elif not s3_zs_ok:
        s3_verdict = "MISS_OVERSHOOT"
    else:
        s3_verdict = s3_dgw_st

    s4a_st, s4a_lr = _equiv_log_ratio(s4_mhor["mean"], float(r_s4["mh_or"]), 0.25)
    s4b_st, s4b_lr = _equiv_log_ratio(s4_gcc["mean"], float(r_s4["gcc_frac"]), 0.15)
    s4c_st, s4c_lr = _equiv_log_ratio(s4_deg["mean"], float(r_s4["mean_deg"]), 0.25)
    sub_s4 = [s4a_st, s4b_st, s4c_st]
    if all(s == "PASS" for s in sub_s4):
        s4_verdict = "PASS"
    elif any(s == "MISS_OVERSHOOT" for s in sub_s4) and not any(s == "MISS_UNDERSHOOT" for s in sub_s4):
        s4_verdict = "MISS_OVERSHOOT"
    elif any(s == "MISS_UNDERSHOOT" for s in sub_s4) and not any(s == "MISS_OVERSHOOT" for s in sub_s4):
        s4_verdict = "MISS_UNDERSHOOT"
    else:
        s4_verdict = "MISS_OVERSHOOT_AND_UNDERSHOOT"

    n_pass = sum(v == "PASS" for v in (s1_verdict, s2_verdict, s3_verdict, s4_verdict))

    return {
        "model": model_name,
        "register": register,
        "n_seeds": len(runs),
        "primary_s1_lag": primary_lag.upper(),
        "n_signatures_pass": int(n_pass),
        "verdicts": {
            "S1": s1_verdict,
            "S1_rate": s1_rate_st,
            "S1_sign_ok": bool(s1_sign_ok),
            "S2": s2_verdict,
            "S2_r_vis": s2_r_st,
            "S2_naibbe_collapse_ok": bool(s2_nai_ok),
            "S3": s3_verdict,
            "S3_dGW": s3_dgw_st,
            "S3_Z_S_ok": bool(s3_zs_ok),
            "S4": s4_verdict,
            "S4a_mhor": s4a_st,
            "S4b_gcc": s4b_st,
            "S4c_deg": s4c_st,
        },
        "log_ratios_and_deltas": {
            "S1_log_ratio": s1_lr,
            "S2_r_vis_delta": s2_diff,
            "S3_dGW_log_ratio": s3_lr,
            "S4a_mhor_log_ratio": s4a_lr,
            "S4b_gcc_log_ratio": s4b_lr,
            "S4c_deg_log_ratio": s4c_lr,
        },
        "stats": {
            "s1_l1_rate_pct": s1_l1_rate,
            "s1_l2_rate_pct": s1_l2_rate,
            "s1_primary_rate_pct": s1_prim_rate,
            "s1_primary_excess_pp": s1_prim_ex,
            "s1_primary_z": s1_prim_z,
            "s1_l1_minus_l2_pp": s1_diff_pp,
            "s2_r_vis_given_fsa": s2_r_vis,
            "s2_r_naibbe_given_both": s2_r_nai,
            "s2_naibbe_q_gt010_frac": s2_nai_q_gt010_frac,
            "s2_vis_q_lt005_frac": s2_vis_q_lt005_frac,
            "s3_mean_d_gw": s3_dgw,
            "s3_mean_z_gw": s3_zgw,
            "s3_mean_z_s": s3_zs,
            "s4_mh_or": s4_mhor,
            "s4_gcc_frac": s4_gcc,
            "s4_mean_deg": s4_deg,
        },
        "runs": list(runs),
    }


def _print_score_row(sc: dict[str, Any]) -> None:
    st = sc["stats"]
    v = sc["verdicts"]
    print(
        f"  [{sc['register']} | {sc['model']:<22s}] {sc['n_signatures_pass']}/4 | "
        f"S1({sc['primary_s1_lag']})={st['s1_primary_rate_pct']['mean']:.2f}%±{st['s1_primary_rate_pct']['ci95_half']:.2f} "
        f"(ex={st['s1_primary_excess_pp']['mean']:+.2f}pp) [{v['S1']}] | "
        f"S2 Vis={st['s2_r_vis_given_fsa']['mean']:+.3f}±{st['s2_r_vis_given_fsa']['ci95_half']:.3f} [{v['S2']}] | "
        f"S3 dGW={st['s3_mean_d_gw']['mean']:+.3f}±{st['s3_mean_d_gw']['ci95_half']:.3f} Z_S={st['s3_mean_z_s']['mean']:+.2f} [{v['S3']}] | "
        f"S4 MHOR={st['s4_mh_or']['mean']:.2f}({v['S4a_mhor']}) GCC={st['s4_gcc_frac']['mean']:.3f}({v['S4b_gcc']}) "
        f"deg={st['s4_mean_deg']['mean']:.2f}({v['S4c_deg']}) [{v['S4']}]",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 4.5C Separate CurB/CurA Combinatorial Equivalence Gauntlet")
    parser.add_argument("--tune-only", action="store_true", help="Run ONLY seed=100 spec check + p_prime=0 ablation")
    parser.add_argument("--breather-sec", type=float, default=1.5, help="GPU thermal breather between model blocks")
    args = parser.parse_args()

    t0 = time.perf_counter()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    print("=== TRACK 4.5C — SEPARATE CurB & CurA COMBINATORIAL EQUIVALENCE GAUNTLET ===", flush=True)

    # Read Track 4.5A's CurB BODY-locked L2 confirmation
    assert TRACK_4_5A_JSON.exists(), f"Missing {TRACK_4_5A_JSON}"
    t45a = json.loads(TRACK_4_5A_JSON.read_text(encoding="utf-8"))
    curB_l2_confirmed = bool(t45a["verdict_info"]["curB_body_locked_l2_survives"])
    print(f"  [Track 4.5A Link] CurB BODY-locked L2 confirmed = {curB_l2_confirmed}", flush=True)

    # Initialize GTX 1660 Ti GPU (VRAM hard-capped < 2.0 GB via 0.32 inside init_cuda_and_verify_parity)
    gpu_info = init_cuda_and_verify_parity()
    print(
        f"  [GPU Parity PASS] {gpu_info['device_name']} ({gpu_info['compute_capability']}) | "
        f"bmm_diff={gpu_info['bmm_fp32_max_diff']:.2e}, grad_diff={gpu_info['asym_gw_grad_max_diff']:.2e}",
        flush=True,
    )

    tgt_langs = load_target_languages()
    tgt_graphs = {k: build_word_graph(v["lines"], v["line_docs"], M=M_DEFAULT) for k, v in tgt_langs.items()}
    tgt_lms = {k: SmoothedWordBigramLM(tgt_langs[k]["lines"], tgt_graphs[k]["vocab"]) for k in tgt_langs}

    zl_canon = load_canonical(CANONICAL_ZL_PATH)
    zl_all_words = [w for r in extract_clean_running_lines(zl_canon, min_line_len=2) for w in r["tokens"]]
    preds_17 = build_predictor_matrices(EVA_CORE_17, zl_all_words, include_g_in_minim=False)

    # Evaluate Real Voynich References Separately (Currier B & Currier A — NEVER MIXED!)
    voy_zl = load_voynich_units_sprint4("ZL3b")
    refs: dict[str, dict[str, Any]] = {}
    reg_specs = [
        ("CurB", voy_zl["Voy_ZL3b_CurrierB_full"], 23270),
        ("CurA", voy_zl["Voy_ZL3b_CurrierA_full"], 11294),
    ]
    for reg, corp, n_ref in reg_specs:
        ev = eval_four_signatures_v45(
            f"Voy_ZL3b_{reg}", corp.lines, corp.metadata["line_folios"],
            preds_17=preds_17, tgt_graphs=tgt_graphs, tgt_lms=tgt_lms, seed=SEED_PRIMARY,
        )
        refs[reg] = ev
        s1, s2, s3, s4 = ev["sig1_body_locked"], ev["sig2_pmi"], ev["sig3_gwot"], ev["sig4_kn5_gcc"]
        print(
            f"  [REF Voy_ZL3b_{reg}] N={ev['n_tokens']:5d} V={ev['n_types']:4d} | "
            f"S1 BODY L1={s1['l1_rate_pct']:.2f}%(ex={s1['l1_excess_pp']:+.2f},Z={s1['l1_z']:+.2f}) "
            f"L2={s1['l2_rate_pct']:.2f}%(ex={s1['l2_excess_pp']:+.2f},Z={s1['l2_z']:+.2f}) | "
            f"S2 Vis={s2['r_vis_given_fsa']:+.3f}(q={s2['q_vis_given_fsa']:.3f}) Nai={s2['r_naibbe_given_both']:+.3f}(q={s2['q_naibbe_given_both']:.3f}) | "
            f"S3 dGW={s3['mean_d_gw']:+.3f}(Z_GW={s3['mean_z_gw']:+.2f}) Z_S={s3['mean_z_s']:+.2f} | "
            f"S4 MHOR={s4['mh_or']:.2f} GCC={s4['gcc_frac']:.3f} deg={s4['mean_deg']:.2f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # STEP 1: Separate Tuning Seed (seed=100) + `p_prime = 0` Ablation!
    # ------------------------------------------------------------------
    print(f"\n[Track 4.5C] Running seed={SEED_TUNE} out-of-sample spec check + p_prime=0 ablation...", flush=True)
    ablation_seed100: dict[str, dict[str, Any]] = {"CurB": {}, "CurA": {}}
    for reg, _corp, n_tok in reg_specs:
        # 1a. M_SlotFSA_v4_comb with p_prime = 0 (pure combinatorial FSA + AR(1) modulation!)
        g_ab0 = generate_m_slotfsa_v4_comb(
            register=reg, n_match=n_tok, seed=SEED_TUNE,
            spec_override={"p_prime": 0.0, "avoid_l1_d1_prob": 0.0},
        )
        ev_ab0 = eval_four_signatures_v45(
            f"Ablation_p0_{reg}_s100", g_ab0["lines"], g_ab0["line_docs"],
            preds_17=preds_17, tgt_graphs=tgt_graphs, tgt_lms=tgt_lms, seed=SEED_TUNE,
        )
        sc_ab0 = score_model_against_reference(
            "M_SlotFSA_v4_comb_p0", [ev_ab0], refs[reg], register=reg, curB_l2_confirmed=curB_l2_confirmed,
        )
        ablation_seed100[reg]["M_SlotFSA_v4_comb_p0"] = sc_ab0
        _print_score_row(sc_ab0)

        # 1b. M_SlotFSA_v4_comb full spec on seed=100
        g_fsa = generate_m_slotfsa_v4_comb(register=reg, n_match=n_tok, seed=SEED_TUNE)
        ev_fsa = eval_four_signatures_v45(
            f"Tune_SlotFSA_{reg}_s100", g_fsa["lines"], g_fsa["line_docs"],
            preds_17=preds_17, tgt_graphs=tgt_graphs, tgt_lms=tgt_lms, seed=SEED_TUNE,
        )
        sc_fsa = score_model_against_reference(
            "M_SlotFSA_v4_comb_s100", [ev_fsa], refs[reg], register=reg, curB_l2_confirmed=curB_l2_confirmed,
        )
        ablation_seed100[reg]["M_SlotFSA_v4_comb_s100"] = sc_fsa
        _print_score_row(sc_fsa)

        # 1c. M_DriftCompound full spec on seed=100
        g_dc = generate_m_drift_compound(register=reg, n_match=n_tok, seed=SEED_TUNE)
        ev_dc = eval_four_signatures_v45(
            f"Tune_DriftComp_{reg}_s100", g_dc["lines"], g_dc["line_docs"],
            preds_17=preds_17, tgt_graphs=tgt_graphs, tgt_lms=tgt_lms, seed=SEED_TUNE,
        )
        sc_dc = score_model_against_reference(
            "M_DriftCompound_s100", [ev_dc], refs[reg], register=reg, curB_l2_confirmed=curB_l2_confirmed,
        )
        ablation_seed100[reg]["M_DriftCompound_s100"] = sc_dc
        _print_score_row(sc_dc)
        torch.cuda.empty_cache()
        if args.breather_sec > 0:
            time.sleep(args.breather_sec)

    if args.tune_only:
        print(f"\n[--tune-only] Completed in {time.perf_counter() - t0:.1f}s. Inspect seed=100 before full 5-seed run.", flush=True)
        return

    # ------------------------------------------------------------------
    # STEP 2: Full Out-of-Sample 5-Seed Evaluation (seeds = 42..46)
    # ------------------------------------------------------------------
    print(f"\n[Track 4.5C] Running full out-of-sample 5-seed gauntlet (seeds={SEEDS_5}) on CurB & CurA...", flush=True)
    scorecards: dict[str, dict[str, Any]] = {"CurB": {}, "CurA": {}}

    for reg, _corp, n_tok in reg_specs:
        print(f"\n--- SCORECARD: {reg} (N = {n_tok:,d}, 5 seeds = {SEEDS_5}) ---", flush=True)
        model_generators = [
            ("M_SlotFSA_v4_comb", lambda sd, r=reg, n=n_tok: generate_m_slotfsa_v4_comb(register=r, n_match=n, seed=sd)),
            ("M_DriftCompound", lambda sd, r=reg, n=n_tok: generate_m_drift_compound(register=r, n_match=n, seed=sd)),
            (
                "S7_copy_mutate_visual",
                lambda sd, r=reg, n=n_tok: generate_s7_copy_mutate_visual(
                    n_match=n,
                    seed=sd + (0 if r == "CurB" else 100),
                    p_copy_mut=S7_DEFAULT_SPEC["p_copy_mut_curB"] if r == "CurB" else S7_DEFAULT_SPEC["p_copy_mut_H1"],
                ),
            ),
            (
                "S6_markov",
                lambda sd, n=n_tok: (
                    lambda c: {"lines": c.lines, "line_docs": _assign_pseudo_docs_for_lines(c.lines, tokens_per_doc=165)}
                )(generate_s6_labeled(n_match=n, seed=sd)),
            ),
            (
                "S4_cardan",
                lambda sd, n=n_tok: (
                    lambda c: {"lines": c.lines, "line_docs": _assign_pseudo_docs_for_lines(c.lines, tokens_per_doc=165)}
                )(generate_s4_labeled(n_match=n, seed=sd)),
            ),
        ]

        for mname, gen_fn in model_generators:
            m_runs: list[dict[str, Any]] = []
            for sd in SEEDS_5:
                gen_out = gen_fn(sd)
                ev = eval_four_signatures_v45(
                    f"{mname}_{reg}_s{sd}", gen_out["lines"], gen_out["line_docs"],
                    preds_17=preds_17, tgt_graphs=tgt_graphs, tgt_lms=tgt_lms, seed=sd,
                )
                m_runs.append(ev)
            sc = score_model_against_reference(
                mname, m_runs, refs[reg], register=reg, curB_l2_confirmed=curB_l2_confirmed,
            )
            scorecards[reg][mname] = sc
            _print_score_row(sc)
            # GPU thermal breather on mobile GTX 1660 Ti
            torch.cuda.empty_cache()
            if args.breather_sec > 0:
                time.sleep(args.breather_sec)

    # Determine overall Mechanistic Closure verdict
    curb_fsa_pass = scorecards["CurB"]["M_SlotFSA_v4_comb"]["n_signatures_pass"]
    cura_fsa_pass = scorecards["CurA"]["M_SlotFSA_v4_comb"]["n_signatures_pass"]
    curb_dc_pass = scorecards["CurB"]["M_DriftCompound"]["n_signatures_pass"]
    cura_dc_pass = scorecards["CurA"]["M_DriftCompound"]["n_signatures_pass"]
    if curb_fsa_pass == 4 and cura_fsa_pass == 4:
        overall_verdict = "MECHANISTIC_EQUIVALENCE_4_OF_4_BOTH_REGISTERS"
    elif max(curb_fsa_pass, curb_dc_pass) == 4 or max(cura_fsa_pass, cura_dc_pass) == 4:
        overall_verdict = "PARTIAL_REGISTER_EQUIVALENCE"
    else:
        overall_verdict = "QUANTITATIVE_RESIDUAL_GAP_REMAINS"

    runtime_sec = round(time.perf_counter() - t0, 2)
    payload = {
        "track": "4.5C_combinatorial_gauntlet",
        "overall_verdict": overall_verdict,
        "gpu_info": gpu_info,
        "curB_body_locked_l2_confirmed": curB_l2_confirmed,
        "frozen_specs": {
            "M_SlotFSA_v4_comb": M_SLOTFSA_V4_COMB_SPEC,
            "M_DriftCompound": M_DRIFT_COMPOUND_SPEC,
            "S7_copy_mutate_visual": S7_DEFAULT_SPEC,
        },
        "equivalence_bands": {
            "S1_rate_log_tol": 0.25,
            "S2_r_vis_abs_tol": 0.08,
            "S2_naibbe_q_min": 0.10,
            "S3_dGW_log_tol": 0.30,
            "S3_Z_S_max": 2.5,
            "S4a_mhor_log_tol": 0.25,
            "S4b_gcc_log_tol": 0.15,
            "S4c_deg_log_tol": 0.25,
        },
        "references": refs,
        "ablation_seed100": ablation_seed100,
        "scorecards": scorecards,
        "runtime_sec": runtime_sec,
    }
    json_path = LOGS_DIR / "track_4_5c_combinatorial_gauntlet.json"
    txt_path = LOGS_DIR / "track_4_5c_combinatorial_gauntlet.txt"
    json_path.write_text(json.dumps(sanitize_json(payload), indent=2), encoding="utf-8")

    # Write clean human-readable stdout log
    lines_out = [
        "=== TRACK 4.5C — SEPARATE CurB & CurA COMBINATORIAL EQUIVALENCE GAUNTLET ===",
        f"Runtime: {runtime_sec:.1f}s | Seeds={list(SEEDS_5)} (frozen via seed={SEED_TUNE}) | Overall Verdict: {overall_verdict}",
        f"GPU: {gpu_info['device_name']} | VRAM cap=0.32 | bmm_diff={gpu_info['bmm_fp32_max_diff']:.2e}",
        "",
        "--- SEED=100 ABLATION (`p_prime = 0` vs Full Primed) ---",
    ]
    for reg in ("CurB", "CurA"):
        for k, sc in ablation_seed100[reg].items():
            st, v = sc["stats"], sc["verdicts"]
            lines_out.append(
                f"  {reg} {k:<24s} | {sc['n_signatures_pass']}/4 | "
                f"S1={st['s1_primary_rate_pct']['mean']:.2f}%(ex={st['s1_primary_excess_pp']['mean']:+.2f}pp)[{v['S1']}] | "
                f"S2={st['s2_r_vis_given_fsa']['mean']:+.3f}[{v['S2']}] | "
                f"S3 dGW={st['s3_mean_d_gw']['mean']:+.3f} Z_S={st['s3_mean_z_s']['mean']:+.2f}[{v['S3']}] | "
                f"S4 MHOR={st['s4_mh_or']['mean']:.2f} GCC={st['s4_gcc_frac']['mean']:.3f} deg={st['s4_mean_deg']['mean']:.2f}[{v['S4']}]"
            )
    for reg in ("CurB", "CurA"):
        ev = refs[reg]
        s1, s2, s3, s4 = ev["sig1_body_locked"], ev["sig2_pmi"], ev["sig3_gwot"], ev["sig4_kn5_gcc"]
        lines_out.append("")
        lines_out.append(f"--- OUT-OF-SAMPLE 5-SEED SCORECARD: {reg} (N={ev['n_tokens']:,d}) ---")
        lines_out.append(
            f"  REF Voy_ZL3b_{reg:<6s} | S1 L1={s1['l1_rate_pct']:.2f}%(ex={s1['l1_excess_pp']:+.2f}) L2={s1['l2_rate_pct']:.2f}%(ex={s1['l2_excess_pp']:+.2f}) | "
            f"S2 Vis={s2['r_vis_given_fsa']:+.3f}(q={s2['q_vis_given_fsa']:.3f}) | "
            f"S3 dGW={s3['mean_d_gw']:+.3f}(Z_S={s3['mean_z_s']:+.2f}) | "
            f"S4 MHOR={s4['mh_or']:.2f} GCC={s4['gcc_frac']:.3f} deg={s4['mean_deg']:.2f}"
        )
        for mname, sc in scorecards[reg].items():
            st, v = sc["stats"], sc["verdicts"]
            lines_out.append(
                f"  {mname:<22s} | {sc['n_signatures_pass']}/4 | "
                f"S1({sc['primary_s1_lag']})={st['s1_primary_rate_pct']['mean']:.2f}%±{st['s1_primary_rate_pct']['ci95_half']:.2f} "
                f"(ex={st['s1_primary_excess_pp']['mean']:+.2f}pp) [{v['S1']}] | "
                f"S2={st['s2_r_vis_given_fsa']['mean']:+.3f}±{st['s2_r_vis_given_fsa']['ci95_half']:.3f} (Nai>0.1:{st['s2_naibbe_q_gt010_frac']*100:.0f}%) [{v['S2']}] | "
                f"S3 dGW={st['s3_mean_d_gw']['mean']:+.3f}±{st['s3_mean_d_gw']['ci95_half']:.3f} Z_S={st['s3_mean_z_s']['mean']:+.2f} [{v['S3']}] | "
                f"S4 MHOR={st['s4_mh_or']['mean']:.2f}±{st['s4_mh_or']['ci95_half']:.2f}({v['S4a_mhor']}) "
                f"GCC={st['s4_gcc_frac']['mean']:.3f}±{st['s4_gcc_frac']['ci95_half']:.3f}({v['S4b_gcc']}) "
                f"deg={st['s4_mean_deg']['mean']:.2f}±{st['s4_mean_deg']['ci95_half']:.2f}({v['S4c_deg']}) [{v['S4']}]"
            )
    txt_path.write_text("\n".join(lines_out) + "\n", encoding="utf-8")

    # Isolated Sprint 4.5 ledger rows
    script_rel = "experiments/hunter_sprints/sprint4_5_closure/track_4_5c_combinatorial_gauntlet.py"
    stdout_rel = "experiments/hunter_sprints/sprint4_5_closure/logs/track_4_5c_combinatorial_gauntlet.txt"
    ledger_rows: list[dict[str, Any]] = [
        {
            "Claim_ID": "S45_T45C_VERDICT",
            "Track": "4.5C",
            "Metric": "combinatorial_equivalence_verdict",
            "Value": overall_verdict,
            "CI_or_SD": f"SlotFSA(CurB={curb_fsa_pass}/4, CurA={cura_fsa_pass}/4); DriftComp(CurB={curb_dc_pass}/4, CurA={cura_dc_pass}/4)",
            "p_value": "NA",
            "q_BH_FDR": "NA",
            "Script_Path": script_rel,
            "Seed": "42..46",
            "Raw_Stdout_File": stdout_rel,
        }
    ]
    for reg in ("CurB", "CurA"):
        for mname, sc in scorecards[reg].items():
            st, v = sc["stats"], sc["verdicts"]
            ledger_rows.append({
                "Claim_ID": f"S45_T45C_{reg}_{mname}",
                "Track": "4.5C",
                "Metric": f"equivalence_gauntlet_{reg}_{mname}",
                "Value": f"{sc['n_signatures_pass']}/4 (S1={v['S1']}, S2={v['S2']}, S3={v['S3']}, S4={v['S4']})",
                "CI_or_SD": (
                    f"S1={st['s1_primary_rate_pct']['mean']:.2f}±{st['s1_primary_rate_pct']['ci95_half']:.2f}%; "
                    f"S2={st['s2_r_vis_given_fsa']['mean']:+.3f}±{st['s2_r_vis_given_fsa']['ci95_half']:.3f}; "
                    f"S3_dGW={st['s3_mean_d_gw']['mean']:+.3f}±{st['s3_mean_d_gw']['ci95_half']:.3f}; "
                    f"MHOR={st['s4_mh_or']['mean']:.2f}; GCC={st['s4_gcc_frac']['mean']:.3f}; deg={st['s4_mean_deg']['mean']:.2f}"
                ),
                "p_value": "NA",
                "q_BH_FDR": "NA",
                "Script_Path": script_rel,
                "Seed": "42..46",
                "Raw_Stdout_File": stdout_rel,
            })
    append_sprint45_ledger_rows(ledger_rows, replace_track="4.5C")
    print(f"[Track 4.5C] DONE in {runtime_sec:.1f}s -> {txt_path}", flush=True)


if __name__ == "__main__":
    main()
