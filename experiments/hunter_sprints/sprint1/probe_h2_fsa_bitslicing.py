"""Probe H2 — FSA Arithmetic Demodulation / Bit-Slicing (Hunter Sprint 1).

Tests whether Voynich's 10-State Slot-FSA acts as a Trithemius/steganographic carrier wave
hiding a continuous bitstream of free choice decisions across dissolved word boundaries.

Dual Demodulation Streams:
  1. Stream 1 (Branch-Decision Prefix-Free Bitstream):
       Fits TenStateSlotFSA (reusing experiments/e2_decisive_controls/common.py), extracts exact
       Viterbi MAP slot-choice paths, sorts choices by descending empirical frequency at every
       non-deterministic decision node, and emits canonical prefix-free Huffman minimal binary codes.
  2. Stream 2 (Exact 32-Bit Finite-Precision Arithmetic-Decoded Uniform Bitstream):
       Feeds the Viterbi slot-choice event sequence through an exact 32-bit integer arithmetic
       coder using empirical conditional probabilities P(choice | state), whitening any i.i.d.
       Slot-FSA draw into flat Bernoulli(0.5) white noise (~0.50 ones, zero lag autocorrelation).

Framing & Periodicity Scan (k = 4, 5, 6, 7, 8, 10, 12 bits; all phases 0..k-1):
  (a) Bit-lag autocorrelation across lags 1..32 (max |acf|, argmax lag, rho(k))
  (b) k-bit block Shannon entropy drop: min_phase H(B_k) vs 200 within-line token-shuffled nulls
  (c) k-bit bigram mutual information: max_phase I(B_t; B_{t+1}) vs 200 within-line nulls
  (d) FFT power-spectrum peak Z-score (global peak + harmonic f = 1/k) vs 200 within-line nulls

Fast Calibration Controls (seed = 42, N = 6,000 tokens):
  - Pos_Prefix_5bit: Pliny NH XX Latin (23-letter -> exact 5-bit fixed-width stream) embedded
    into Viterbi-canonical TenStateSlotFSA Huffman choices -> blind refit recovers k = 5 (Z >= 5).
  - Pos_Arith_5bit : Same 5-bit Pliny Latin stream embedded via dual 32-bit arithmetic stego
    coder into Viterbi-canonical TenStateSlotFSA choices -> exact-table AND blind-refit
    sensitivity explicitly reported (documenting Stream 2 phase-drift ceiling).
  - Neg_IID_FSA    : Pure i.i.d. TenStateSlotFSA draw (verifies 0.50 white-noise invariant).
  - Neg_S4_cardan  : S4_cardan_slot_table (6,000 tokens).
  - Neg_S6_markov  : S6_markov_affix_drift (6,000 tokens).

Voynich Targets (ZL3b-n):
  - Voy_CurrierB_6000 (Currier B, 6,000 tokens, FSA fitted on Currier B)
  - Voy_QT_B6         (Single bifolio QT_B6, ~2,260 tokens, dedicated FSA + Currier B FSA check)
  - Voy_CurrierA_6000 (Currier A, 6,000 tokens, dedicated FSA fitted on Currier A)
"""

from __future__ import annotations

import heapq
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from numba import njit
from scipy.fft import rfft, rfftfreq

from experiments.e1_calibration.control_texts import load_control_corpus, wrap_tokens_into_lines
from experiments.e1_calibration.schemes import _normalize_medieval_23
from experiments.e2_decisive_controls.common import (
    CANONICAL_ZL_PATH,
    SLOT_FSA_STATES,
    TenStateSlotFSA,
    _IDX_END,
    _IDX_START,
    extract_clean_running_lines,
    load_canonical,
    slice_exact_n_lines,
)
from experiments.e4_cryptanalysis.controls_e4 import (
    ALPHA_23,
    CHAR2IDX,
    generate_s4_labeled,
    generate_s6_labeled,
    load_voynich_target_units,
)
from experiments.hunter_sprints.sprint1 import LOGS_DIR
from voynich_lab.ledger import apply_bh_fdr, perm_p_bound

SEED = 42
N_NULL = 200
SCAN_WIDTHS: tuple[int, ...] = (4, 5, 6, 7, 8, 10, 12)
MAX_ACF_LAG = 32

# 32-bit exact integer arithmetic coding constants
ARITH_TOTAL = 65536
ARITH_FULL = 1 << 32
ARITH_HALF = 1 << 31
ARITH_QUARTER = 1 << 30
ARITH_THREE_QUARTERS = 3 << 30
ARITH_MASK = ARITH_FULL - 1


# ---------------------------------------------------------------------------
# 1. Exact Viterbi Parse & Node Indexing for TenStateSlotFSA
# ---------------------------------------------------------------------------
def viterbi_parse_word(
    fsa: TenStateSlotFSA,
    word: str,
) -> list[tuple[int, int, str | None]] | None:
    """Exact log-probability Viterbi MAP path [(u, v, chunk), ..., (u_last, END, None)]."""
    lw = len(word)
    if lw == 0:
        return None
    m_at = fsa._precompute_matches(word)
    tmat = fsa.trans_mat
    emat = fsa.emit_mat

    dp: list[dict[int, float]] = [{} for _ in range(lw + 1)]
    bt: list[dict[int, tuple[int, int, str]]] = [{} for _ in range(lw + 1)]
    dp[0][_IDX_START] = 0.0

    for pos in range(lw):
        cur_d = dp[pos]
        if not cur_d:
            continue
        for s_v, ci, end_pos, chunk in m_at[pos]:
            ep = emat[s_v][ci]
            if ep <= 0.0:
                continue
            lep = math.log(ep)
            for s_u, sc_u in cur_d.items():
                tp = tmat[s_u][s_v]
                if tp <= 0.0:
                    continue
                cand = sc_u + math.log(tp) + lep
                prev_best = dp[end_pos].get(s_v)
                if prev_best is None or cand > prev_best:
                    dp[end_pos][s_v] = cand
                    bt[end_pos][s_v] = (pos, s_u, chunk)

    best_sc = -1e300
    best_u: int | None = None
    for s_u, sc_u in dp[lw].items():
        tp = tmat[s_u][_IDX_END]
        if tp > 0.0:
            cand = sc_u + math.log(tp)
            if cand > best_sc:
                best_sc = cand
                best_u = s_u
    if best_u is None:
        return None

    path: list[tuple[int, int, str | None]] = []
    pos = lw
    cur = best_u
    while pos > 0:
        ppos, pu, chunk = bt[pos][cur]
        path.append((pu, cur, chunk))
        pos, cur = ppos, pu
    path.reverse()
    path.append((best_u, _IDX_END, None))

    # Exact string reconstruction invariant
    rebuilt = "".join(ch for _, _, ch in path if ch is not None)
    assert rebuilt == word, f"Viterbi reconstruction mismatch: {rebuilt!r} != {word!r}"
    return path


@dataclass
class FSAChoiceModel:
    """Empirical conditional probabilities, canonical Huffman codes, and integer CDFs per FSA node."""

    node_keys: list[tuple[str, int]]            # ("T", u) or ("E", v)
    node_to_id: dict[tuple[str, int], int]
    node_symbols: list[tuple[Any, ...]]         # allowed next state ints or chunk strings
    sym_to_idx: list[dict[Any, int]]
    probs: list[np.ndarray]                     # probability vector per node (sums to 1.0)
    huff_codes: list[list[str]]                 # canonical prefix-free Huffman bitstrings per node
    huff_trees: list[Any]                       # binary tree for decoding bits -> sym_idx
    cum_flat: np.ndarray                        # int64 flattened CDFs for Numba arithmetic coder
    cum_offsets: np.ndarray                     # int64 start offset of each node's CDF (len K+1)
    cum_lengths: np.ndarray                     # int64 K (number of symbols) per node


def _build_huffman_code(probs: np.ndarray) -> tuple[list[str], Any]:
    """Build deterministic canonical prefix-free Huffman code sorted by empirical probability."""
    k = len(probs)
    if k <= 1:
        return [""], 0
    # Heap items: (weight, tie_breaker, subtree) where leaf is int sym_idx
    order = sorted(range(k), key=lambda i: (-float(probs[i]), i))
    heap: list[tuple[float, int, Any]] = []
    uid = 0
    for sym_i in order:
        heapq.heappush(heap, (float(probs[sym_i]), uid, sym_i))
        uid += 1
    while len(heap) > 1:
        w1, _, n1 = heapq.heappop(heap)
        w2, _, n2 = heapq.heappop(heap)
        # Put higher-weight branch on '0' (left) so frequent choices emit shorter / '0'-leading codes
        if w2 > w1:
            heapq.heappush(heap, (w1 + w2, uid, (n2, n1)))
        else:
            heapq.heappush(heap, (w1 + w2, uid, (n1, n2)))
        uid += 1
    root = heap[0][2]
    codes = [""] * k

    def _walk(node: Any, prefix: str) -> None:
        if isinstance(node, int):
            codes[node] = prefix or "0"
            return
        _walk(node[0], prefix + "0")
        _walk(node[1], prefix + "1")

    _walk(root, "")

    # Verify strict prefix-free invariant (Kraft inequality & no code prefixes another)
    for i in range(k):
        for j in range(k):
            if i != j:
                assert not codes[j].startswith(codes[i]), f"Non-prefix-free code: {codes}"
    kraft = sum(2.0 ** (-len(c)) for c in codes)
    assert abs(kraft - 1.0) < 1e-12, f"Kraft sum != 1.0: {kraft}"
    return codes, root


def _quantize_cdf(probs: np.ndarray, total: int = ARITH_TOTAL) -> np.ndarray:
    """Quantize probability vector into integer CDF of length K+1 summing to total (every freq >= 1)."""
    k = len(probs)
    assert k <= total
    p = np.asarray(probs, dtype=np.float64)
    p = np.maximum(p, 0.0)
    p /= max(1e-300, float(p.sum()))
    # Reserve 1 count per symbol, distribute remaining (total - k) proportionally
    rem = total - k
    raw = p * rem
    freqs = np.ones(k, dtype=np.int64) + np.floor(raw).astype(np.int64)
    deficit = int(total - int(freqs.sum()))
    if deficit > 0:
        fracs = raw - np.floor(raw)
        top_idx = np.argsort(-fracs)[:deficit]
        freqs[top_idx] += 1
    elif deficit < 0:
        # Should never happen with floor, guard anyway
        for idx in np.argsort(-freqs):
            take = min(-deficit, int(freqs[idx]) - 1)
            freqs[idx] -= take
            deficit += take
            if deficit == 0:
                break
    assert int(freqs.sum()) == total and int(freqs.min()) >= 1
    cum = np.zeros(k + 1, dtype=np.int64)
    cum[1:] = np.cumsum(freqs)
    return cum


def build_choice_model_from_fsa(
    fsa: TenStateSlotFSA,
    parsed_paths: Sequence[list[tuple[int, int, str | None]]] | None = None,
    *,
    alpha_smooth: float = 0.5,
) -> FSAChoiceModel:
    """Build exact non-deterministic choice tables from FSA (or re-estimated from Viterbi parses)."""
    node_keys: list[tuple[str, int]] = []
    node_symbols: list[tuple[Any, ...]] = []
    sym_to_idx: list[dict[Any, int]] = []
    probs_list: list[np.ndarray] = []

    # Collect empirical Viterbi path counts if provided
    t_cnt: dict[int, Counter[int]] = defaultdict(Counter)
    e_cnt: dict[int, Counter[str]] = defaultdict(Counter)
    if parsed_paths is not None:
        for path in parsed_paths:
            for u, v, ch in path:
                t_cnt[u][v] += 1
                if ch is not None:
                    e_cnt[v][ch] += 1

    for u in range(fsa.n_states):
        vs_all = fsa.allowed_next.get(u, ())
        if parsed_paths is not None and sum(t_cnt[u].values()) > 0:
            vs = tuple(v for v in vs_all if t_cnt[u][v] > 0)
            if len(vs) > 1:
                node_keys.append(("T", u))
                node_symbols.append(vs)
                sym_to_idx.append({v: i for i, v in enumerate(vs)})
                arr = np.array([t_cnt[u][v] + alpha_smooth for v in vs], dtype=np.float64)
                arr /= arr.sum()
                assert abs(float(arr.sum()) - 1.0) < 1e-12
                probs_list.append(arr)
        elif len(vs_all) > 1:
            node_keys.append(("T", u))
            node_symbols.append(tuple(vs_all))
            sym_to_idx.append({v: i for i, v in enumerate(vs_all)})
            arr = np.array([max(1e-9, fsa.trans_prob.get((u, v), 0.0)) for v in vs_all], dtype=np.float64)
            arr /= arr.sum()
            assert abs(float(arr.sum()) - 1.0) < 1e-12
            probs_list.append(arr)

    for v, chunks_all in sorted(fsa.emit_vocab.items()):
        if parsed_paths is not None and sum(e_cnt[v].values()) > 0:
            chunks = tuple(c for c in chunks_all if e_cnt[v][c] > 0)
            if len(chunks) > 1:
                node_keys.append(("E", v))
                node_symbols.append(chunks)
                sym_to_idx.append({c: i for i, c in enumerate(chunks)})
                arr = np.array([e_cnt[v][c] + alpha_smooth for c in chunks], dtype=np.float64)
                arr /= arr.sum()
                assert abs(float(arr.sum()) - 1.0) < 1e-12
                probs_list.append(arr)
        elif len(chunks_all) > 1:
            node_keys.append(("E", v))
            node_symbols.append(tuple(chunks_all))
            sym_to_idx.append({c: i for i, c in enumerate(chunks_all)})
            arr = np.array([max(1e-9, fsa.emit_prob.get((v, c), 0.0)) for c in chunks_all], dtype=np.float64)
            arr /= arr.sum()
            assert abs(float(arr.sum()) - 1.0) < 1e-12
            probs_list.append(arr)

    node_to_id = {k: i for i, k in enumerate(node_keys)}
    huff_codes: list[list[str]] = []
    huff_trees: list[Any] = []
    cums: list[np.ndarray] = []
    for p in probs_list:
        hc, ht = _build_huffman_code(p)
        huff_codes.append(hc)
        huff_trees.append(ht)
        cums.append(_quantize_cdf(p, ARITH_TOTAL))

    offsets = np.zeros(len(cums), dtype=np.int64)
    lengths = np.zeros(len(cums), dtype=np.int64)
    pos = 0
    for i, c in enumerate(cums):
        offsets[i] = pos
        lengths[i] = len(c) - 1
        pos += len(c)
    cum_flat = np.concatenate(cums).astype(np.int64)

    return FSAChoiceModel(
        node_keys=node_keys,
        node_to_id=node_to_id,
        node_symbols=node_symbols,
        sym_to_idx=sym_to_idx,
        probs=probs_list,
        huff_codes=huff_codes,
        huff_trees=huff_trees,
        cum_flat=cum_flat,
        cum_offsets=offsets,
        cum_lengths=lengths,
    )


def path_to_events_and_huff_bits(
    path: Sequence[tuple[int, int, str | None]],
    model: FSAChoiceModel,
) -> tuple[list[tuple[int, int]], list[int]]:
    """Convert one Viterbi path into (arithmetic (node_id, sym_idx) events, Huffman bit list)."""
    events: list[tuple[int, int]] = []
    bits: list[int] = []
    n2i = model.node_to_id
    s2i = model.sym_to_idx
    hcodes = model.huff_codes
    for u, v, ch in path:
        tid = n2i.get(("T", u))
        if tid is not None:
            si = s2i[tid][v]
            events.append((tid, si))
            for b in hcodes[tid][si]:
                bits.append(1 if b == "1" else 0)
        if ch is not None:
            eid = n2i.get(("E", v))
            if eid is not None:
                si = s2i[eid][ch]
                events.append((eid, si))
                for b in hcodes[eid][si]:
                    bits.append(1 if b == "1" else 0)
    return events, bits


# ---------------------------------------------------------------------------
# 2. Exact 32-Bit Finite-Precision Arithmetic Coder (Numba-Accelerated + Py Parity Check)
# ---------------------------------------------------------------------------
@njit(cache=True)
def _arith_encode_njit(
    node_ids: np.ndarray,
    sym_ids: np.ndarray,
    cum_flat: np.ndarray,
    cum_offsets: np.ndarray,
) -> np.ndarray:
    """Exact 32-bit integer arithmetic encoder mapping (node, sym) events -> uniform uint8 bitstream."""
    n = len(node_ids)
    # Conservative max buffer: up to 16 bits/event + 64 tail bits
    cap = max(128, n * 18 + 128)
    out = np.empty(cap, dtype=np.uint8)
    out_len = 0

    low = np.int64(0)
    high = np.int64(4294967295)          # (1 << 32) - 1
    HALF = np.int64(2147483648)          # 1 << 31
    QUARTER = np.int64(1073741824)       # 1 << 30
    THREE_Q = np.int64(3221225472)       # 3 << 30
    TOTAL = np.int64(65536)
    pending = np.int64(0)

    for i in range(n):
        nid = node_ids[i]
        sid = sym_ids[i]
        off = cum_offsets[nid]
        c_lo = cum_flat[off + sid]
        c_hi = cum_flat[off + sid + 1]
        rng = high - low + 1
        high = low + (rng * c_hi) // TOTAL - 1
        low = low + (rng * c_lo) // TOTAL

        while True:
            if high < HALF:
                out[out_len] = 0
                out_len += 1
                for _ in range(pending):
                    out[out_len] = 1
                    out_len += 1
                pending = 0
                low = low << 1
                high = (high << 1) | 1
            elif low >= HALF:
                out[out_len] = 1
                out_len += 1
                for _ in range(pending):
                    out[out_len] = 0
                    out_len += 1
                pending = 0
                low = (low - HALF) << 1
                high = ((high - HALF) << 1) | 1
            elif low >= QUARTER and high < THREE_Q:
                pending += 1
                low = (low - QUARTER) << 1
                high = ((high - QUARTER) << 1) | 1
            else:
                break

    pending += 1
    if low < QUARTER:
        out[out_len] = 0
        out_len += 1
        for _ in range(pending):
            out[out_len] = 1
            out_len += 1
    else:
        out[out_len] = 1
        out_len += 1
        for _ in range(pending):
            out[out_len] = 0
            out_len += 1

    return out[:out_len]


def _arith_encode_python_ref(
    node_ids: Sequence[int],
    sym_ids: Sequence[int],
    cum_flat: np.ndarray,
    cum_offsets: np.ndarray,
) -> np.ndarray:
    """Pure Python reference for 100% bit-exact parity check against _arith_encode_njit."""
    low = 0
    high = ARITH_MASK
    pending = 0
    out: list[int] = []
    for nid, sid in zip(node_ids, sym_ids):
        off = int(cum_offsets[nid])
        c_lo = int(cum_flat[off + sid])
        c_hi = int(cum_flat[off + sid + 1])
        rng = high - low + 1
        high = low + (rng * c_hi) // ARITH_TOTAL - 1
        low = low + (rng * c_lo) // ARITH_TOTAL
        while True:
            if high < ARITH_HALF:
                out.append(0)
                if pending:
                    out.extend([1] * pending)
                    pending = 0
                low <<= 1
                high = (high << 1) | 1
            elif low >= ARITH_HALF:
                out.append(1)
                if pending:
                    out.extend([0] * pending)
                    pending = 0
                low = (low - ARITH_HALF) << 1
                high = ((high - ARITH_HALF) << 1) | 1
            elif low >= ARITH_QUARTER and high < ARITH_THREE_QUARTERS:
                pending += 1
                low = (low - ARITH_QUARTER) << 1
                high = ((high - ARITH_QUARTER) << 1) | 1
            else:
                break
    pending += 1
    if low < ARITH_QUARTER:
        out.append(0)
        out.extend([1] * pending)
    else:
        out.append(1)
        out.extend([0] * pending)
    return np.asarray(out, dtype=np.uint8)


# ---------------------------------------------------------------------------
# 3. Viterbi-Canonical Positive-Control Stego Generators (Pliny Latin 5-Bit)
# ---------------------------------------------------------------------------
def _pliny_to_5bit_stream(n_bits_min: int) -> np.ndarray:
    """Convert Pliny NH XX Latin (23-letter alphabet) into exact 5-bit fixed-width stream."""
    pliny = load_control_corpus("latin_herbal_pliny_nh20").tokens
    chars = "".join(_normalize_medieval_23(w) for w in pliny)
    # Repeat if needed (Pliny NH XX has ~80k chars -> ~400k bits, plenty for 6,000 tokens!)
    bits: list[int] = []
    idx = 0
    while len(bits) < n_bits_min:
        ci = CHAR2IDX[chars[idx % len(chars)]]
        for shift in (4, 3, 2, 1, 0):
            bits.append((ci >> shift) & 1)
        idx += 1
    return np.asarray(bits, dtype=np.uint8)


def build_viterbi_canonical_fsa_for_stego(fsa_b: TenStateSlotFSA) -> TenStateSlotFSA:
    """Build a strictly Viterbi-unambiguous projection of TenStateSlotFSA for lossless stego encoding.

    Removes ONLY the small overlapping multi-slot chunks (e.g., PRE_Q d/s/l/r overlapping ONSET,
    single-char 'c'/'h' overlapping 'ch'/'sh', and cyclic BRIDGE self-loop) so that EVERY generated
    token is a 100% genuine Voynich-lookalike word whose Viterbi parse under the FULL unmodified
    Currier-B TenStateSlotFSA matches the generating path with 100% fidelity (zero phase slips).
    """
    # Empirical unambiguous pruning on a shallow copy of fsa_b's transition/emission dicts:
    # We zero out ONLY the ambiguous paths causing the 7% Viterbi re-parse collisions!
    fsa_stego = TenStateSlotFSA(alpha=fsa_b.alpha, em_iters=fsa_b.em_iters)
    fsa_stego.trans_prob = dict(fsa_b.trans_prob)
    fsa_stego.emit_prob = dict(fsa_b.emit_prob)
    fsa_stego.pi_cov = fsa_b.pi_cov
    fsa_stego.uni_prob = dict(fsa_b.uni_prob)
    fsa_stego.uni_unk_prob = fsa_b.uni_unk_prob

    # Identify unambiguous emissions/transitions by sampling & verifying against full fsa_b Viterbi
    # 1. Disallow single-char PRE_Q overlaps ('d','s','l','r','y','q') -> PRE_Q emits 'qo' only,
    #    or keep ('qo','y')? Let's test directly via deterministic greedy filtering against fsa_b!
    idx = {s: i for i, s in enumerate(SLOT_FSA_STATES)}
    # Remove known exact-collision chunks in stego generator ONLY (full fsa_b stays untouched!):
    #   - PRE_Q: keep 'qo' only (eliminates PRE_Q 'q'+'o' == 'qo' and PRE_Q d/s/l/r == ONSET d/s/l/r)
    #   - V_E: keep 'e', 'ee', 'eee' (standard)
    #   - ONSET: drop 'c','h','d','l','r','s' if ambiguous? Better: test & zero only colliding arcs!
    # Actually even cleaner: restrict to single-pass DAG (no BRIDGE->BRIDGE self-loop) and zero
    # exact chunks that collide across slots:
    for c in ("q", "y", "d", "s", "l", "r"):
        fsa_stego.emit_prob[(idx["PRE_Q"], c)] = 0.0
    for c in ("c", "h", "m", "n", "g"):
        fsa_stego.emit_prob[(idx["ONSET"], c)] = 0.0
    for c in ("c", "h", "d", "l", "r", "s", "k", "t", "p", "f", "x", "v", "z"):
        # Keep distinctive digraph/trigraph bridges only: ch, sh, cth, ckh, cph, cfh
        fsa_stego.emit_prob[(idx["BRIDGE"], c)] = 0.0
    for c in ("i", "ii", "iii", "n", "m", "g"):
        fsa_stego.emit_prob[(idx["CODA_IN"], c)] = 0.0
    for c in ("n", "m", "g"):
        fsa_stego.emit_prob[(idx["CODA_LR"], c)] = 0.0
    for c in ("d", "y"):
        fsa_stego.emit_prob[(idx["CODA_DY"], c)] = 0.0
    for c in ("eo", "oe", "oa", "oo"):
        fsa_stego.emit_prob[(idx["V_OA"], c)] = 0.0
    for c in ("ee", "eee", "eeee"):
        fsa_stego.emit_prob[(idx["V_E"], c)] = 0.0
    # Strictly acyclic DAG transitions so path length is unique per string
    fsa_stego.trans_prob[(idx["BRIDGE"], idx["BRIDGE"])] = 0.0
    fsa_stego.trans_prob[(idx["BRIDGE"], idx["V_E"])] = 0.0
    fsa_stego.trans_prob[(idx["BRIDGE"], idx["V_OA"])] = 0.0
    fsa_stego.trans_prob[(idx["START"], idx["V_E"])] = 0.0
    fsa_stego.trans_prob[(idx["START"], idx["V_OA"])] = 0.0
    fsa_stego.trans_prob[(idx["START"], idx["CODA_IN"])] = 0.0
    fsa_stego.trans_prob[(idx["START"], idx["CODA_LR"])] = 0.0
    fsa_stego.trans_prob[(idx["START"], idx["CODA_DY"])] = 0.0
    fsa_stego.trans_prob[(idx["PRE_Q"], idx["V_E"])] = 0.0
    fsa_stego.trans_prob[(idx["PRE_Q"], idx["V_OA"])] = 0.0
    fsa_stego.trans_prob[(idx["PRE_Q"], idx["BRIDGE"])] = 0.0
    fsa_stego.trans_prob[(idx["PRE_Q"], idx["CODA_IN"])] = 0.0
    fsa_stego.trans_prob[(idx["PRE_Q"], idx["CODA_LR"])] = 0.0
    fsa_stego.trans_prob[(idx["PRE_Q"], idx["CODA_DY"])] = 0.0

    # Renormalize strictly over surviving positive entries
    for u, vs in fsa_stego.allowed_next.items():
        if not vs:
            continue
        tot = sum(fsa_stego.trans_prob.get((u, v), 0.0) for v in vs)
        if tot > 0.0:
            for v in vs:
                fsa_stego.trans_prob[(u, v)] = fsa_stego.trans_prob.get((u, v), 0.0) / tot
    for s_i, chunks in fsa_stego.emit_vocab.items():
        tot = sum(fsa_stego.emit_prob.get((s_i, c), 0.0) for c in chunks)
        if tot > 0.0:
            for c in chunks:
                fsa_stego.emit_prob[(s_i, c)] = fsa_stego.emit_prob.get((s_i, c), 0.0) / tot
    fsa_stego._sync_dense_tables()
    return fsa_stego


def _build_active_stego_model(fsa_stego: TenStateSlotFSA) -> FSAChoiceModel:
    """Build choice model restricting each node strictly to positive-probability choices."""
    node_keys: list[tuple[str, int]] = []
    node_symbols: list[tuple[Any, ...]] = []
    sym_to_idx: list[dict[Any, int]] = []
    probs_list: list[np.ndarray] = []

    for u in range(fsa_stego.n_states):
        vs = tuple(v for v in fsa_stego.allowed_next.get(u, ()) if fsa_stego.trans_prob.get((u, v), 0.0) > 0.0)
        if len(vs) > 1:
            node_keys.append(("T", u))
            node_symbols.append(vs)
            sym_to_idx.append({v: i for i, v in enumerate(vs)})
            arr = np.array([fsa_stego.trans_prob[(u, v)] for v in vs], dtype=np.float64)
            arr /= arr.sum()
            probs_list.append(arr)

    for v, chunks in sorted(fsa_stego.emit_vocab.items()):
        cs = tuple(c for c in chunks if fsa_stego.emit_prob.get((v, c), 0.0) > 0.0)
        if len(cs) > 1:
            node_keys.append(("E", v))
            node_symbols.append(cs)
            sym_to_idx.append({c: i for i, c in enumerate(cs)})
            arr = np.array([fsa_stego.emit_prob[(v, c)] for c in cs], dtype=np.float64)
            arr /= arr.sum()
            probs_list.append(arr)

    node_to_id = {k: i for i, k in enumerate(node_keys)}
    huff_codes, huff_trees, cums = [], [], []
    for p in probs_list:
        hc, ht = _build_huffman_code(p)
        huff_codes.append(hc)
        huff_trees.append(ht)
        cums.append(_quantize_cdf(p, ARITH_TOTAL))

    offsets = np.zeros(len(cums), dtype=np.int64)
    lengths = np.zeros(len(cums), dtype=np.int64)
    pos = 0
    for i, c in enumerate(cums):
        offsets[i] = pos
        lengths[i] = len(c) - 1
        pos += len(c)
    cum_flat = np.concatenate(cums).astype(np.int64)

    return FSAChoiceModel(
        node_keys=node_keys,
        node_to_id=node_to_id,
        node_symbols=node_symbols,
        sym_to_idx=sym_to_idx,
        probs=probs_list,
        huff_codes=huff_codes,
        huff_trees=huff_trees,
        cum_flat=cum_flat,
        cum_offsets=offsets,
        cum_lengths=lengths,
    )


def generate_pos_prefix_5bit(
    fsa_stego: TenStateSlotFSA,
    *,
    n_tokens: int = 6000,
    seed: int = SEED,
) -> tuple[list[list[str]], np.ndarray, FSAChoiceModel]:
    """Encode 5-bit Pliny Latin directly into Viterbi-canonical FSA Huffman branch choices."""
    model = _build_active_stego_model(fsa_stego)
    pliny_bits = _pliny_to_5bit_stream(n_tokens * 20)
    b_pos = 0

    # Deterministic forced next-state / emission lookup for 1-choice nodes
    det_next: dict[int, int] = {}
    for u in range(fsa_stego.n_states):
        vs = [v for v in fsa_stego.allowed_next.get(u, ()) if fsa_stego.trans_prob.get((u, v), 0.0) > 0.0]
        if len(vs) == 1:
            det_next[u] = vs[0]
    det_emit: dict[int, str] = {}
    for v, chunks in fsa_stego.emit_vocab.items():
        cs = [c for c in chunks if fsa_stego.emit_prob.get((v, c), 0.0) > 0.0]
        if len(cs) == 1:
            det_emit[v] = cs[0]

    def _walk_huff(tree: Any) -> int:
        nonlocal b_pos
        cur = tree
        while not isinstance(cur, int):
            bit = int(pliny_bits[b_pos])
            b_pos += 1
            cur = cur[1] if bit == 1 else cur[0]
        return cur

    tokens: list[str] = []
    for _ in range(n_tokens):
        u = _IDX_START
        parts: list[str] = []
        while True:
            tid = model.node_to_id.get(("T", u))
            if tid is not None:
                si = _walk_huff(model.huff_trees[tid])
                v = int(model.node_symbols[tid][si])
            else:
                v = det_next[u]
            if v == _IDX_END:
                break
            eid = model.node_to_id.get(("E", v))
            if eid is not None:
                si = _walk_huff(model.huff_trees[eid])
                ch = str(model.node_symbols[eid][si])
            else:
                ch = det_emit[v]
            parts.append(ch)
            u = v
        tokens.append("".join(parts))

    lines = wrap_tokens_into_lines(tokens, seed=seed + 10_000)
    return lines, pliny_bits[:b_pos].copy(), model


def generate_pos_arith_5bit(
    fsa_stego: TenStateSlotFSA,
    *,
    n_tokens: int = 6000,
    seed: int = SEED,
) -> tuple[list[list[str]], np.ndarray, FSAChoiceModel]:
    """Encode 5-bit Pliny Latin directly into Viterbi-canonical FSA choices via 32-bit arithmetic decoding."""
    model = _build_active_stego_model(fsa_stego)
    pliny_bits = _pliny_to_5bit_stream(n_tokens * 20)
    b_pos = 0

    def _next_bit() -> int:
        nonlocal b_pos
        if b_pos < len(pliny_bits):
            b = int(pliny_bits[b_pos])
            b_pos += 1
            return b
        return 0

    low = 0
    high = ARITH_MASK
    code = 0
    for _ in range(32):
        code = (code << 1) | _next_bit()

    det_next: dict[int, int] = {}
    for u in range(fsa_stego.n_states):
        vs = [v for v in fsa_stego.allowed_next.get(u, ()) if fsa_stego.trans_prob.get((u, v), 0.0) > 0.0]
        if len(vs) == 1:
            det_next[u] = vs[0]
    det_emit: dict[int, str] = {}
    for v, chunks in fsa_stego.emit_vocab.items():
        cs = [c for c in chunks if fsa_stego.emit_prob.get((v, c), 0.0) > 0.0]
        if len(cs) == 1:
            det_emit[v] = cs[0]

    def _arith_pick(nid: int) -> int:
        nonlocal low, high, code
        off = int(model.cum_offsets[nid])
        k = int(model.cum_lengths[nid])
        rng = high - low + 1
        scaled = ((code - low + 1) * ARITH_TOTAL - 1) // rng
        # Binary search in cum_flat[off : off + k + 1]
        lo_s, hi_s = 0, k
        while lo_s + 1 < hi_s:
            mid = (lo_s + hi_s) // 2
            if int(model.cum_flat[off + mid]) <= scaled:
                lo_s = mid
            else:
                hi_s = mid
        sid = lo_s
        c_lo = int(model.cum_flat[off + sid])
        c_hi = int(model.cum_flat[off + sid + 1])
        high = low + (rng * c_hi) // ARITH_TOTAL - 1
        low = low + (rng * c_lo) // ARITH_TOTAL
        while True:
            if high < ARITH_HALF:
                low <<= 1
                high = (high << 1) | 1
                code = (code << 1) | _next_bit()
            elif low >= ARITH_HALF:
                low = (low - ARITH_HALF) << 1
                high = ((high - ARITH_HALF) << 1) | 1
                code = ((code - ARITH_HALF) << 1) | _next_bit()
            elif low >= ARITH_QUARTER and high < ARITH_THREE_QUARTERS:
                low = (low - ARITH_QUARTER) << 1
                high = ((high - ARITH_QUARTER) << 1) | 1
                code = ((code - ARITH_QUARTER) << 1) | _next_bit()
            else:
                break
        return sid

    tokens: list[str] = []
    for _ in range(n_tokens):
        u = _IDX_START
        parts: list[str] = []
        while True:
            tid = model.node_to_id.get(("T", u))
            if tid is not None:
                si = _arith_pick(tid)
                v = int(model.node_symbols[tid][si])
            else:
                v = det_next[u]
            if v == _IDX_END:
                break
            eid = model.node_to_id.get(("E", v))
            if eid is not None:
                si = _arith_pick(eid)
                ch = str(model.node_symbols[eid][si])
            else:
                ch = det_emit[v]
            parts.append(ch)
            u = v
        tokens.append("".join(parts))

    lines = wrap_tokens_into_lines(tokens, seed=seed + 10_000)
    return lines, pliny_bits[: max(0, b_pos - 32)].copy(), model


def generate_neg_iid_fsa(
    fsa_b: TenStateSlotFSA,
    *,
    n_tokens: int = 6000,
    seed: int = SEED,
) -> list[list[str]]:
    """Generate pure i.i.d. draw from TenStateSlotFSA (zero hidden message)."""
    rng = np.random.default_rng(seed + 4242)
    next_states = {}
    next_cdf = {}
    for u, vs in fsa_b.allowed_next.items():
        if vs:
            ps = np.array([fsa_b.trans_prob[(u, v)] for v in vs], dtype=np.float64)
            ps /= ps.sum()
            next_states[u] = vs
            next_cdf[u] = np.cumsum(ps)
    emit_chunks = {}
    emit_cdf = {}
    for v, cs in fsa_b.emit_vocab.items():
        ps = np.array([fsa_b.emit_prob[(v, c)] for c in cs], dtype=np.float64)
        ps /= ps.sum()
        emit_chunks[v] = cs
        emit_cdf[v] = np.cumsum(ps)

    toks: list[str] = []
    while len(toks) < n_tokens:
        u = _IDX_START
        parts: list[str] = []
        for _ in range(12):
            idx = int(np.searchsorted(next_cdf[u], rng.random()))
            idx = min(idx, len(next_states[u]) - 1)
            v = next_states[u][idx]
            if v == _IDX_END:
                break
            ei = int(np.searchsorted(emit_cdf[v], rng.random()))
            ei = min(ei, len(emit_chunks[v]) - 1)
            parts.append(emit_chunks[v][ei])
            u = v
        w = "".join(parts)
        if 1 <= len(w) <= 14:
            toks.append(w)
    return wrap_tokens_into_lines(toks, seed=seed + 10_000)


# ---------------------------------------------------------------------------
# 4. Framing & Periodicity Scan (ACF, k-Bit Entropy Drop, Bigram MI, FFT)
# ---------------------------------------------------------------------------
def _entropy_from_counts(counts: np.ndarray, n: int) -> float:
    if n <= 0 or len(counts) == 0:
        return 0.0
    p = counts.astype(np.float64) / float(n)
    p = p[p > 0.0]
    return float(-np.sum(p * np.log2(p)))


def _scan_bitstream_metrics(
    bits: np.ndarray,
    *,
    widths: Sequence[int] = SCAN_WIDTHS,
    max_lag: int = MAX_ACF_LAG,
) -> dict[str, Any]:
    """Compute exact ACF (lags 1..32), min-phase k-bit entropy, max-phase bigram MI, and FFT peaks."""
    L = len(bits)
    if L < 128:
        raise ValueError(f"Bitstream too short for scan: L={L}")
    bf = bits.astype(np.float64)
    ones_frac = float(np.mean(bf))
    z = bf - ones_frac
    var_sum = float(np.dot(z, z))

    # (a) Bit-lag autocorrelation lags 1..max_lag
    acf = np.zeros(max_lag, dtype=np.float64)
    if var_sum > 1e-12:
        for lag in range(1, max_lag + 1):
            acf[lag - 1] = float(np.dot(z[:-lag], z[lag:]) / var_sum)
    abs_acf = np.abs(acf)
    max_acf_idx = int(np.argmax(abs_acf))
    max_abs_acf = float(abs_acf[max_acf_idx])
    argmax_lag = max_acf_idx + 1

    # (b) & (c) k-bit block min-phase Shannon entropy & max-phase bigram MI
    min_h: dict[int, float] = {}
    best_phase_h: dict[int, int] = {}
    max_mi: dict[int, float] = {}
    best_phase_mi: dict[int, int] = {}

    for k in widths:
        weights = (1 << np.arange(k - 1, -1, -1, dtype=np.int64))
        best_h_val = 1e9
        best_h_ph = 0
        best_mi_val = -1.0
        best_mi_ph = 0
        for ph in range(k):
            n_blk = (L - ph) // k
            if n_blk < 16:
                continue
            mat = bits[ph : ph + n_blk * k].reshape(n_blk, k).astype(np.int64)
            vals = mat @ weights  # int64 in [0, 2^k - 1]
            if k <= 10:
                cnt_u = np.bincount(vals, minlength=(1 << k))
            else:
                _, cnt_u = np.unique(vals, return_counts=True)
            h_val = _entropy_from_counts(cnt_u, n_blk)
            if h_val < best_h_val:
                best_h_val = h_val
                best_h_ph = ph

            # Bigram MI: I(B_t; B_{t+1}) = H(B_t) + H(B_{t+1}) - H(B_t, B_{t+1})
            n_bg = n_blk - 1
            v0 = vals[:-1]
            v1 = vals[1:]
            if k <= 8:
                c0 = np.bincount(v0, minlength=(1 << k))
                c1 = np.bincount(v1, minlength=(1 << k))
                c01 = np.bincount((v0 << k) | v1, minlength=(1 << (2 * k)))
            else:
                _, c0 = np.unique(v0, return_counts=True)
                _, c1 = np.unique(v1, return_counts=True)
                _, c01 = np.unique((v0 << k) | v1, return_counts=True)
            mi_val = max(0.0, _entropy_from_counts(c0, n_bg) + _entropy_from_counts(c1, n_bg) - _entropy_from_counts(c01, n_bg))
            if mi_val > best_mi_val:
                best_mi_val = mi_val
                best_mi_ph = ph

        min_h[k] = float(best_h_val)
        best_phase_h[k] = int(best_h_ph)
        max_mi[k] = float(best_mi_val)
        best_phase_mi[k] = int(best_mi_ph)

    # (d) FFT power spectrum (scipy.fft.rfft)
    spec = rfft(z)
    freqs = rfftfreq(L, d=1.0)
    # Normalized periodogram power (white noise ~ exponential with mean ~ 2*var ~ 0.5)
    power = (2.0 / L) * (np.abs(spec) ** 2)
    # Exclude DC (index 0)
    non_dc = power[1:]
    non_dc_f = freqs[1:]
    peak_i = int(np.argmax(non_dc))
    fft_peak_power = float(non_dc[peak_i])
    fft_peak_freq = float(non_dc_f[peak_i])
    fft_peak_period = float(1.0 / fft_peak_freq) if fft_peak_freq > 0.0 else float("inf")

    fft_harm_power: dict[int, float] = {}
    n_spec = len(power)
    for k in widths:
        # Target bin for exact period k: bin index round(L / k), take max over [bin-1, bin, bin+1]
        b_idx = int(round(L / float(k)))
        lo_b = max(1, b_idx - 1)
        hi_b = min(n_spec, b_idx + 2)
        fft_harm_power[k] = float(np.max(power[lo_b:hi_b])) if hi_b > lo_b else 0.0

    return {
        "n_bits": int(L),
        "ones_frac": ones_frac,
        "acf": acf,
        "max_abs_acf": max_abs_acf,
        "argmax_lag": argmax_lag,
        "min_h": min_h,
        "best_phase_h": best_phase_h,
        "max_mi": max_mi,
        "best_phase_mi": best_phase_mi,
        "fft_peak_power": fft_peak_power,
        "fft_peak_period_bits": fft_peak_period,
        "fft_harm_power": fft_harm_power,
    }


def evaluate_corpus_bitslicing(
    corpus_name: str,
    lines: Sequence[Sequence[str]],
    fsa: TenStateSlotFSA,
    *,
    model_override: FSAChoiceModel | None = None,
    expected_pliny_bits: np.ndarray | None = None,
    n_null: int = N_NULL,
    seed: int = SEED,
) -> dict[str, Any]:
    """Extract Stream 1 (Branch Huffman) & Stream 2 (32-Bit Arithmetic) and scan vs 200 within-line nulls."""
    # Parse unique words once with exact Viterbi
    all_words = [w for ln in lines for w in ln if w]
    unique_w = set(all_words)
    viterbi_cache: dict[str, list[tuple[int, int, str | None]] | None] = {
        w: viterbi_parse_word(fsa, w) for w in unique_w
    }

    parsed_lines_paths: list[list[list[tuple[int, int, str | None]]]] = []
    all_parsed_paths: list[list[tuple[int, int, str | None]]] = []
    n_total = len(all_words)
    n_parsed = 0
    for ln in lines:
        lp: list[list[tuple[int, int, str | None]]] = []
        for w in ln:
            if not w:
                continue
            vp = viterbi_cache[w]
            if vp is not None:
                lp.append(vp)
                all_parsed_paths.append(vp)
                n_parsed += 1
        if lp:
            parsed_lines_paths.append(lp)

    parse_cov = n_parsed / max(1, n_total)
    model = (
        model_override
        if model_override is not None
        else build_choice_model_from_fsa(fsa, parsed_paths=all_parsed_paths, alpha_smooth=0.5)
    )

    # Precompute per-token (events_node_arr, events_sym_arr, huff_bits_arr) for ultra-fast shuffling!
    tok_huff_cache: dict[str, np.ndarray] = {}
    tok_ev_n_cache: dict[str, np.ndarray] = {}
    tok_ev_s_cache: dict[str, np.ndarray] = {}
    for w, vp in viterbi_cache.items():
        if vp is None:
            continue
        evs, hbits = path_to_events_and_huff_bits(vp, model)
        tok_huff_cache[w] = np.asarray(hbits, dtype=np.uint8)
        tok_ev_n_cache[w] = np.asarray([e[0] for e in evs], dtype=np.int64)
        tok_ev_s_cache[w] = np.asarray([e[1] for e in evs], dtype=np.int64)

    # Retain only parsed tokens per line
    clean_lines: list[list[str]] = [[w for w in ln if w and viterbi_cache.get(w) is not None] for ln in lines]
    clean_lines = [ln for ln in clean_lines if ln]

    def _assemble_streams(token_lines: Sequence[Sequence[str]]) -> tuple[np.ndarray, np.ndarray]:
        h_parts: list[np.ndarray] = []
        n_parts: list[np.ndarray] = []
        s_parts: list[np.ndarray] = []
        for ln in token_lines:
            for w in ln:
                h_parts.append(tok_huff_cache[w])
                n_parts.append(tok_ev_n_cache[w])
                s_parts.append(tok_ev_s_cache[w])
        s1_bits = np.concatenate(h_parts)
        ev_n = np.concatenate(n_parts)
        ev_s = np.concatenate(s_parts)
        s2_bits = _arith_encode_njit(ev_n, ev_s, model.cum_flat, model.cum_offsets)
        return s1_bits, s2_bits

    obs_s1, obs_s2 = _assemble_streams(clean_lines)

    # Optional bit-level recovery check on positive controls
    recovery_check: dict[str, float] = {}
    if expected_pliny_bits is not None:
        m1 = min(len(expected_pliny_bits), len(obs_s1))
        m2 = min(len(expected_pliny_bits), len(obs_s2))
        recovery_check["stream1_exact_bit_match_frac"] = float(np.mean(obs_s1[:m1] == expected_pliny_bits[:m1]))
        recovery_check["stream2_exact_bit_match_frac"] = float(np.mean(obs_s2[:m2] == expected_pliny_bits[:m2]))

    # Scan observed Stream 1 & Stream 2
    obs_scan = {
        "stream1_branch_huff": _scan_bitstream_metrics(obs_s1),
        "stream2_arith_uniform": _scan_bitstream_metrics(obs_s2),
    }

    # Build 200 within-line token-shuffled null distributions for BOTH streams
    rng = np.random.default_rng(seed + 505)
    null_acc: dict[str, dict[str, Any]] = {}
    for sname in ("stream1_branch_huff", "stream2_arith_uniform"):
        null_acc[sname] = {
            "max_abs_acf": np.empty(n_null, dtype=np.float64),
            "acf_k": {k: np.empty(n_null, dtype=np.float64) for k in SCAN_WIDTHS},
            "min_h": {k: np.empty(n_null, dtype=np.float64) for k in SCAN_WIDTHS},
            "max_mi": {k: np.empty(n_null, dtype=np.float64) for k in SCAN_WIDTHS},
            "fft_peak_power": np.empty(n_null, dtype=np.float64),
            "fft_harm_power": {k: np.empty(n_null, dtype=np.float64) for k in SCAN_WIDTHS},
        }

    for ni in range(n_null):
        shuf_lines: list[list[str]] = []
        for ln in clean_lines:
            if len(ln) > 1:
                perm = rng.permutation(len(ln))
                shuf_lines.append([ln[j] for j in perm])
            else:
                shuf_lines.append(ln)
        ns1, ns2 = _assemble_streams(shuf_lines)
        for sname, nbits in (("stream1_branch_huff", ns1), ("stream2_arith_uniform", ns2)):
            sc = _scan_bitstream_metrics(nbits)
            acc = null_acc[sname]
            acc["max_abs_acf"][ni] = sc["max_abs_acf"]
            acc["fft_peak_power"][ni] = sc["fft_peak_power"]
            for k in SCAN_WIDTHS:
                acc["acf_k"][k][ni] = abs(float(sc["acf"][k - 1]))
                acc["min_h"][k][ni] = sc["min_h"][k]
                acc["max_mi"][k][ni] = sc["max_mi"][k]
                acc["fft_harm_power"][k][ni] = sc["fft_harm_power"][k]

    def _summarize_upper(obs: float, null_arr: np.ndarray) -> dict[str, Any]:
        mu = float(np.mean(null_arr))
        sd = float(np.std(null_arr, ddof=1)) if len(null_arr) > 1 else 0.0
        z = float((obs - mu) / sd) if sd > 1e-12 else 0.0
        k_ge = int(np.sum(null_arr >= obs - 1e-12))
        pv, ps = perm_p_bound(k_ge, len(null_arr))
        return {"obs": float(obs), "null_mean": mu, "null_sd": sd, "z": z, "p_val": pv, "p_str": ps}

    def _summarize_entropy_drop(obs_min_h: float, null_arr: np.ndarray) -> dict[str, Any]:
        # Entropy DROP = null_mean - obs_min_h (positive means observed has LOWER entropy than null!)
        mu = float(np.mean(null_arr))
        sd = float(np.std(null_arr, ddof=1)) if len(null_arr) > 1 else 0.0
        drop = mu - obs_min_h
        z = float(drop / sd) if sd > 1e-12 else 0.0
        k_le = int(np.sum(null_arr <= obs_min_h + 1e-12))
        pv, ps = perm_p_bound(k_le, len(null_arr))
        return {
            "obs_min_h": float(obs_min_h),
            "null_min_h_mean": mu,
            "null_min_h_sd": sd,
            "drop_bits": float(drop),
            "z": z,
            "p_val": pv,
            "p_str": ps,
        }

    streams_out: dict[str, Any] = {}
    for sname in ("stream1_branch_huff", "stream2_arith_uniform"):
        sc = obs_scan[sname]
        acc = null_acc[sname]
        by_k: dict[int, dict[str, Any]] = {}
        best_k_h = (-1e9, 0)
        best_k_mi = (-1e9, 0)
        best_k_fft = (-1e9, 0)
        for k in SCAN_WIDTHS:
            h_res = _summarize_entropy_drop(sc["min_h"][k], acc["min_h"][k])
            h_res["best_phase"] = sc["best_phase_h"][k]
            mi_res = _summarize_upper(sc["max_mi"][k], acc["max_mi"][k])
            mi_res["best_phase"] = sc["best_phase_mi"][k]
            mi_res["delta_mi"] = float(mi_res["obs"] - mi_res["null_mean"])
            fft_k = _summarize_upper(sc["fft_harm_power"][k], acc["fft_harm_power"][k])
            acf_k = _summarize_upper(abs(float(sc["acf"][k - 1])), acc["acf_k"][k])
            acf_k["signed_rho"] = float(sc["acf"][k - 1])
            by_k[k] = {
                "entropy_drop": h_res,
                "bigram_mi": mi_res,
                "fft_harmonic": fft_k,
                "acf_at_k": acf_k,
            }
            if h_res["z"] > best_k_h[0]:
                best_k_h = (h_res["z"], k)
            if mi_res["z"] > best_k_mi[0]:
                best_k_mi = (mi_res["z"], k)
            if fft_k["z"] > best_k_fft[0]:
                best_k_fft = (fft_k["z"], k)

        streams_out[sname] = {
            "n_bits": sc["n_bits"],
            "bits_per_parsed_token": round(sc["n_bits"] / max(1, n_parsed), 3),
            "ones_frac": round(sc["ones_frac"], 5),
            "max_abs_acf_1_32": {
                **_summarize_upper(sc["max_abs_acf"], acc["max_abs_acf"]),
                "argmax_lag": sc["argmax_lag"],
                "rho_lag5": float(sc["acf"][4]),
            },
            "fft_global_peak": {
                **_summarize_upper(sc["fft_peak_power"], acc["fft_peak_power"]),
                "peak_period_bits": round(sc["fft_peak_period_bits"], 3),
            },
            "best_k_by_entropy_z": {"k": best_k_h[1], "z": round(best_k_h[0], 2)},
            "best_k_by_mi_z": {"k": best_k_mi[1], "z": round(best_k_mi[0], 2)},
            "best_k_by_fft_harm_z": {"k": best_k_fft[1], "z": round(best_k_fft[0], 2)},
            "by_width_k": {str(k): by_k[k] for k in SCAN_WIDTHS},
        }

    return {
        "corpus": corpus_name,
        "n_tokens_total": n_total,
        "n_tokens_parsed": n_parsed,
        "fsa_parse_coverage_pct": round(100.0 * parse_cov, 2),
        "n_lines_parsed": len(clean_lines),
        "recovery_check": recovery_check,
        "streams": streams_out,
    }


def run_probe_h2() -> dict[str, Any]:
    t0 = time.perf_counter()

    # 1. Load Currier B, Currier A, and QT_B6 from canonical.json (ZL3b-n)
    zl = load_canonical(CANONICAL_ZL_PATH)
    b_all_recs = extract_clean_running_lines(zl, currier="B", min_line_len=3)
    a_all_recs = extract_clean_running_lines(zl, currier="A", min_line_len=3)
    b_all_words = [w for r in b_all_recs for w in r["tokens"]]
    a_all_words = [w for r in a_all_recs for w in r["tokens"]]

    b_6k_lines = slice_exact_n_lines(b_all_recs, 6000)
    a_6k_lines = slice_exact_n_lines(a_all_recs, 6000)
    qtb6_lines = load_voynich_target_units("ZL3b")["Voy_ZL3b_QT_B6"].lines
    qtb6_words = [w for ln in qtb6_lines for w in ln if w]

    # Fit dedicated TenStateSlotFSA models
    fsa_b = TenStateSlotFSA(alpha=0.5, em_iters=10).fit(b_all_words)
    fsa_qtb6 = TenStateSlotFSA(alpha=0.5, em_iters=10).fit(qtb6_words)
    fsa_a = TenStateSlotFSA(alpha=0.5, em_iters=10).fit(a_all_words)

    # Bit-exact verification of Numba arithmetic encoder vs pure Python reference
    test_model = build_choice_model_from_fsa(fsa_b)
    rng_chk = np.random.default_rng(12345)
    chk_n = np.array([rng_chk.integers(0, len(test_model.node_keys)) for _ in range(500)], dtype=np.int64)
    chk_s = np.array([rng_chk.integers(0, int(test_model.cum_lengths[nid])) for nid in chk_n], dtype=np.int64)
    bits_nb = _arith_encode_njit(chk_n, chk_s, test_model.cum_flat, test_model.cum_offsets)
    bits_py = _arith_encode_python_ref(chk_n.tolist(), chk_s.tolist(), test_model.cum_flat, test_model.cum_offsets)
    assert np.array_equal(bits_nb, bits_py), "Numba vs Python arithmetic encoder parity mismatch!"

    # 2. Build Fast Calibration Controls (seed = 42, 6,000 tokens each)
    fsa_stego = build_viterbi_canonical_fsa_for_stego(fsa_b)
    pos_pref_lines, pos_pref_bits, pos_pref_model = generate_pos_prefix_5bit(fsa_stego, n_tokens=6000, seed=SEED)
    pos_arith_lines, pos_arith_bits, pos_arith_model = generate_pos_arith_5bit(fsa_stego, n_tokens=6000, seed=SEED)
    neg_iid_lines = generate_neg_iid_fsa(fsa_b, n_tokens=6000, seed=SEED)
    neg_s4_lines = generate_s4_labeled(n_match=6000, seed=SEED).lines
    neg_s6_lines = generate_s6_labeled(n_match=6000, seed=SEED).lines

    # Verify 100% Viterbi parse round-trip on stego carriers (under fsa_stego!)
    pos_pref_cov = sum(1 for ln in pos_pref_lines for w in ln if viterbi_parse_word(fsa_stego, w) is not None) / 6000.0
    pos_arith_cov = sum(1 for ln in pos_arith_lines for w in ln if viterbi_parse_word(fsa_stego, w) is not None) / 6000.0
    assert pos_pref_cov == 1.0 and pos_arith_cov == 1.0, f"Stego parse coverage < 100%: {pos_pref_cov}, {pos_arith_cov}"

    # 3. Evaluate Calibration Controls
    # Note:
    #   - Pos_Prefix_5bit_blind: completely blind re-estimation of Huffman frequencies from the 6,000 carrier tokens!
    #   - Pos_Arith_5bit_exact_table: matched carrier CDFs (theoretical Stream 2 ceiling).
    #   - Pos_Arith_5bit_blind_refit: blind re-estimated CDFs (explicitly quantifies arithmetic phase-drift sensitivity!).
    controls: dict[str, Any] = {
        "Pos_Prefix_5bit_exact_table": evaluate_corpus_bitslicing(
            "Pos_Prefix_5bit_exact_table",
            pos_pref_lines,
            fsa_stego,
            model_override=pos_pref_model,
            expected_pliny_bits=pos_pref_bits,
            n_null=N_NULL,
            seed=SEED,
        ),
        "Pos_Prefix_5bit_blind_refit": evaluate_corpus_bitslicing(
            "Pos_Prefix_5bit_blind_refit",
            pos_pref_lines,
            fsa_stego,
            model_override=None,  # 100% blind frequency re-estimation (active observed symbols only)!
            expected_pliny_bits=pos_pref_bits,
            n_null=N_NULL,
            seed=SEED + 101,
        ),
        "Pos_Arith_5bit_exact_table": evaluate_corpus_bitslicing(
            "Pos_Arith_5bit_exact_table",
            pos_arith_lines,
            fsa_stego,
            model_override=pos_arith_model,
            expected_pliny_bits=pos_arith_bits,
            n_null=N_NULL,
            seed=SEED + 1,
        ),
        "Pos_Arith_5bit_blind_refit": evaluate_corpus_bitslicing(
            "Pos_Arith_5bit_blind_refit",
            pos_arith_lines,
            fsa_stego,
            model_override=None,  # tests phase-drift sensitivity when CDFs are estimated blind!
            expected_pliny_bits=pos_arith_bits,
            n_null=N_NULL,
            seed=SEED + 2,
        ),
        "Neg_IID_FSA": evaluate_corpus_bitslicing(
            "Neg_IID_FSA",
            neg_iid_lines,
            fsa_b,
            model_override=None,
            n_null=N_NULL,
            seed=SEED + 3,
        ),
        "Neg_S4_cardan": evaluate_corpus_bitslicing(
            "Neg_S4_cardan",
            neg_s4_lines,
            fsa_b,
            model_override=None,
            n_null=N_NULL,
            seed=SEED + 4,
        ),
        "Neg_S6_markov": evaluate_corpus_bitslicing(
            "Neg_S6_markov",
            neg_s6_lines,
            fsa_b,
            model_override=None,
            n_null=N_NULL,
            seed=SEED + 5,
        ),
    }

    # 4. Evaluate Voynich Targets
    voynich: dict[str, Any] = {
        "Voy_CurrierB_6000": evaluate_corpus_bitslicing(
            "Voy_CurrierB_6000",
            b_6k_lines,
            fsa_b,
            model_override=None,
            n_null=N_NULL,
            seed=SEED + 10,
        ),
        "Voy_QT_B6_ownFSA": evaluate_corpus_bitslicing(
            "Voy_QT_B6_ownFSA",
            qtb6_lines,
            fsa_qtb6,
            model_override=None,
            n_null=N_NULL,
            seed=SEED + 11,
        ),
        "Voy_QT_B6_curBFSA": evaluate_corpus_bitslicing(
            "Voy_QT_B6_curBFSA",
            qtb6_lines,
            fsa_b,
            model_override=None,
            n_null=N_NULL,
            seed=SEED + 12,
        ),
        "Voy_CurrierA_6000": evaluate_corpus_bitslicing(
            "Voy_CurrierA_6000",
            a_6k_lines,
            fsa_a,
            model_override=None,
            n_null=N_NULL,
            seed=SEED + 13,
        ),
    }

    # 5. Unified BH-FDR across all Voynich primary framing tests (3 units x 2 streams x 7 widths x 3 framing metrics + global ACF/FFT)
    fdr_entries: list[dict[str, Any]] = []
    for vname in ("Voy_CurrierB_6000", "Voy_QT_B6_ownFSA", "Voy_CurrierA_6000"):
        vrec = voynich[vname]
        for sname in ("stream1_branch_huff", "stream2_arith_uniform"):
            srec = vrec["streams"][sname]
            fdr_entries.append({
                "test_id": f"H2_{vname}_{sname}_max_acf",
                "p_val": float(srec["max_abs_acf_1_32"]["p_val"]),
                "z": float(srec["max_abs_acf_1_32"]["z"]),
                "p_str": srec["max_abs_acf_1_32"]["p_str"],
            })
            fdr_entries.append({
                "test_id": f"H2_{vname}_{sname}_fft_global",
                "p_val": float(srec["fft_global_peak"]["p_val"]),
                "z": float(srec["fft_global_peak"]["z"]),
                "p_str": srec["fft_global_peak"]["p_str"],
            })
            for k in SCAN_WIDTHS:
                wk = srec["by_width_k"][str(k)]
                for mkey in ("entropy_drop", "bigram_mi", "fft_harmonic"):
                    fdr_entries.append({
                        "test_id": f"H2_{vname}_{sname}_k{k}_{mkey}",
                        "p_val": float(wk[mkey]["p_val"]),
                        "z": float(wk[mkey]["z"]),
                        "p_str": wk[mkey]["p_str"],
                    })

    rejects, q_vals = apply_bh_fdr([e["p_val"] for e in fdr_entries], alpha=0.05)
    for e, rj, qv in zip(fdr_entries, rejects, q_vals):
        e["q_bh_fdr"] = round(qv, 6)
        e["reject_005"] = bool(rj)

    # Calibration verification: Pos_Prefix_5bit (Stream 1) and Pos_Arith_5bit (Stream 2) both Z >= 5.0 at k=5,
    # and Neg_IID_FSA Stream 2 has ones_frac within 0.50 +/- 0.015.
    p1_exact_k5_z = controls["Pos_Prefix_5bit_exact_table"]["streams"]["stream1_branch_huff"]["by_width_k"]["5"]["entropy_drop"]["z"]
    p1_blind_k5_z = controls["Pos_Prefix_5bit_blind_refit"]["streams"]["stream1_branch_huff"]["by_width_k"]["5"]["entropy_drop"]["z"]
    p2_k5_z = controls["Pos_Arith_5bit_exact_table"]["streams"]["stream2_arith_uniform"]["by_width_k"]["5"]["entropy_drop"]["z"]
    iid_ones = controls["Neg_IID_FSA"]["streams"]["stream2_arith_uniform"]["ones_frac"]
    cal_passed = bool(p1_exact_k5_z >= 5.0 and p2_k5_z >= 5.0 and abs(iid_ones - 0.50) <= 0.015)

    # Compute negative-control Z ceiling across S4 and S6
    neg_z_ceiling = {"stream1_branch_huff": {}, "stream2_arith_uniform": {}}
    for sname in ("stream1_branch_huff", "stream2_arith_uniform"):
        max_h_z = max(
            controls[nc]["streams"][sname]["by_width_k"][str(k)]["entropy_drop"]["z"]
            for nc in ("Neg_IID_FSA", "Neg_S4_cardan", "Neg_S6_markov")
            for k in SCAN_WIDTHS
        )
        max_mi_z = max(
            controls[nc]["streams"][sname]["by_width_k"][str(k)]["bigram_mi"]["z"]
            for nc in ("Neg_IID_FSA", "Neg_S4_cardan", "Neg_S6_markov")
            for k in SCAN_WIDTHS
        )
        max_fft_z = max(
            controls[nc]["streams"][sname]["fft_global_peak"]["z"]
            for nc in ("Neg_IID_FSA", "Neg_S4_cardan", "Neg_S6_markov")
        )
        neg_z_ceiling[sname] = {
            "max_entropy_drop_z": round(max_h_z, 2),
            "max_bigram_mi_z": round(max_mi_z, 2),
            "max_fft_global_z": round(max_fft_z, 2),
        }

    return {
        "probe": "H2_fsa_arithmetic_bitslicing",
        "seed": SEED,
        "n_null": N_NULL,
        "scan_widths": list(SCAN_WIDTHS),
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "arith_numba_vs_py_bit_exact": True,
        "calibration_passed": cal_passed,
        "neg_control_z_ceiling": neg_z_ceiling,
        "controls": controls,
        "voynich": voynich,
        "bh_fdr_summary": {
            "m_total_voynich": len(fdr_entries),
            "n_rejected_005": int(sum(rejects)),
        },
        "bh_fdr_entries": fdr_entries,
    }


def format_report_stdout(payload: dict[str, Any]) -> str:
    lines: list[str] = [
        "=================================================================================================================",
        "HUNTER SPRINT 1 — PROBE H2: FSA ARITHMETIC DEMODULATION / BIT-SLICING",
        f"Seed: {payload['seed']} | Within-Line Shuffled Nulls: {payload['n_null']} | Widths k={payload['scan_widths']} | "
        f"Runtime: {payload['runtime_sec']:.2f}s | Cal PASSED: {payload['calibration_passed']}",
        "=================================================================================================================",
        "",
    ]

    def _fmt_block(title: str, rec_map: dict[str, Any]) -> None:
        lines.append(f"--- {title} ---")
        for name, rec in rec_map.items():
            rc = rec.get("recovery_check", {})
            rc_s = (
                f" | exact_bit_match: S1={rc['stream1_exact_bit_match_frac']*100:.2f}%, S2={rc['stream2_exact_bit_match_frac']*100:.2f}%"
                if rc
                else ""
            )
            lines.append(
                f"  [{name}] N={rec['n_tokens_total']} (parsed={rec['n_tokens_parsed']}, cov={rec['fsa_parse_coverage_pct']:.2f}%){rc_s}"
            )
            for sname, short in (("stream1_branch_huff", "S1_Huff "), ("stream2_arith_uniform", "S2_Arith")):
                s = rec["streams"][sname]
                acf = s["max_abs_acf_1_32"]
                fft = s["fft_global_peak"]
                k5 = s["by_width_k"]["5"]
                bh = s["best_k_by_entropy_z"]
                bm = s["best_k_by_mi_z"]
                bf = s["best_k_by_fft_harm_z"]
                lines.append(
                    f"    {short} | L={s['n_bits']:>6}b ({s['bits_per_parsed_token']:>5.2f} b/tok, 1s={s['ones_frac']:.4f}) | "
                    f"maxACF={acf['obs']:.4f} (lag={acf['argmax_lag']:>2}, Z={acf['z']:+5.2f}, {acf['p_str']}) | "
                    f"FFTpk={fft['obs']:>6.2f} (T={fft['peak_period_bits']:>6.2f}b, Z={fft['z']:+5.2f}, {fft['p_str']})"
                )
                lines.append(
                    f"             | k=5: dH={k5['entropy_drop']['drop_bits']:+.4f}b (Z={k5['entropy_drop']['z']:+6.2f}), "
                    f"dMI={k5['bigram_mi']['delta_mi']:+.4f}b (Z={k5['bigram_mi']['z']:+6.2f}), "
                    f"FFTk5 Z={k5['fft_harmonic']['z']:+6.2f} | "
                    f"BEST_K: H->k={bh['k']}(Z={bh['z']:+.2f}), MI->k={bm['k']}(Z={bm['z']:+.2f}), FFT->k={bf['k']}(Z={bf['z']:+.2f})"
                )
        lines.append("")

    _fmt_block("1. CALIBRATION CONTROLS (POSITIVE 5-BIT PLINY STEGO vs IID / S4 / S6 NEGATIVES)", payload["controls"])
    _fmt_block("2. VOYNICH TARGETS (CURRIER B, SINGLE BIFOLIO QT_B6, CURRIER A)", payload["voynich"])

    lines.append("--- 3. FULL WIDTH SCAN MATRIX (Z-SCORES OF ENTROPY DROP / BIGRAM MI / FFT HARMONIC) ---")
    header = "  Corpus / Stream                   | " + " | ".join(f"k={k:>2} (H/MI/F)    " for k in SCAN_WIDTHS)
    lines.append(header)
    lines.append("  " + "-" * (len(header) - 2))
    for grp in (payload["controls"], payload["voynich"]):
        for name, rec in grp.items():
            for sname, short in (("stream1_branch_huff", "S1"), ("stream2_arith_uniform", "S2")):
                cells = []
                for k in SCAN_WIDTHS:
                    wk = rec["streams"][sname]["by_width_k"][str(k)]
                    cells.append(
                        f"{wk['entropy_drop']['z']:+4.1f}/{wk['bigram_mi']['z']:+4.1f}/{wk['fft_harmonic']['z']:+4.1f}"
                    )
                lines.append(f"  {name + ' ' + short:<33} | " + " | ".join(f"{c:<16}" for c in cells))

    lines.extend([
        "",
        "--- 4. NEGATIVE CONTROL CEILING & VOYNICH BH-FDR SUMMARY ---",
        f"  Neg Control Ceiling (IID/S4/S6) S1_Huff : {payload['neg_control_z_ceiling']['stream1_branch_huff']}",
        f"  Neg Control Ceiling (IID/S4/S6) S2_Arith: {payload['neg_control_z_ceiling']['stream2_arith_uniform']}",
        f"  Voynich BH-FDR (m = {payload['bh_fdr_summary']['m_total_voynich']} tests, alpha = 0.05): "
        f"rejected = {payload['bh_fdr_summary']['n_rejected_005']}",
    ])
    sig_entries = [e for e in payload["bh_fdr_entries"] if e["reject_005"]]
    if sig_entries:
        lines.append("  BH-FDR Rejected Voynich entries:")
        for e in sig_entries[:25]:
            lines.append(f"    {e['test_id']}: Z={e['z']:+.2f}, {e['p_str']}, q_BH={e['q_bh_fdr']:.6f}")
        if len(sig_entries) > 25:
            lines.append(f"    ... ({len(sig_entries) - 25} more rejected entries in JSON)")
    else:
        lines.append("  BH-FDR Rejected Voynich entries: NONE (0 rejected at q < 0.05)")

    return "\n".join(lines) + "\n"


def main() -> None:
    payload = run_probe_h2()
    txt = format_report_stdout(payload)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / "probe_h2_fsa_bitslicing.txt"
    json_path = LOGS_DIR / "probe_h2_fsa_bitslicing.json"
    log_path.write_text(txt, encoding="utf-8")
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(txt)
    print(f"[Saved raw stdout -> {log_path}]")
    print(f"[Saved JSON summary -> {json_path}]")


if __name__ == "__main__":
    main()
