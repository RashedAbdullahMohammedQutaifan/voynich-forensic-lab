"""Track 4.5B — Conditional Periodic / Alternating-Key Gate (k = 2..8).

Strictly isolated under `experiments/hunter_sprints/sprint4_5_closure/`.

Part 1 (Always Executed):
  Fast word-level and affix-level Periodicity / Index-of-Coincidence (IC) & Multi-Phase /
  Even-vs-Odd JSD scan across periods k = 2..8 on H2_BioB, H3_StarB, and CurrierB_full
  (both ZL3b-n and v101, plus Celsus V Latin sanity baseline), evaluated under BOTH:
    - `continuous_stream` phase: `global_idx % k` (on BODY tokens, INIT/FINAL locked),
    - `line_local_body` phase: `(tok_idx - 1) % k` (on BODY tokens, INIT/FINAL locked),
  calibrated against N_perms = 1,000 `within_line_body_locked` shuffles with BH-FDR across k = 2..8.

Part 2 (Hard Conditional Trigger & Matched-Phase Guard):
  Triggers ONLY IF:
    - Track 4.5A's `within_line_body_locked` primary test retained significant Lag-2 d=1 excess
      (q_BH < 0.05) on H2_BioB or CurrierB_full (ZL3b-n or v101), OR
    - Track 4.5B's k = 2 periodicity scan clears q_BH < 0.05 on H2_BioB or CurrierB_full.
  If triggered:
    1. Calibrates `Pos_Alt2_S2_Latin` (seed=42, continuous global_idx % 2 alternating S2 keys)
       verifying pooled `ModeA_mdl_v4` degrades while Even/Odd demultiplexing recovers chAcc >= 0.85,
       plus `Neg_S6_Markov` Even/Odd 0-FP check.
    2. Runs `ModeA_mdl_v4` (N >= 6,000 verified 0-FP gate) and `B3_v4` (seed=42) on demultiplexed
       Even and Odd streams of `CurrierB_full` (ZL3b-n & v101) matched to whichever phase(s) fired,
       against `latin_celsus_v` & `it14_tail`, printing verbatim first-5 held-out decoded lines.
  If NOT triggered:
    Logs `NO_GO_PERIODIC_2KEY_CLOSED` immediately (zero wasted compute).
"""

from __future__ import annotations

import json
import math
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from numba import njit
from scipy.spatial.distance import jensenshannon
from statsmodels.stats.multitest import multipletests

from experiments.e1_calibration.control_texts import load_control_corpus, wrap_tokens_into_lines
from experiments.e1_calibration.schemes import (
    _HOMOPHONE_COUNTS,
    _VERBOSE_CHUNKS_POOL,
    _normalize_medieval_23,
)
from experiments.e2_5_hardening.s6_generator import classify_eva_prefix, classify_eva_suffix
from experiments.e2_decisive_controls.common import (
    CANONICAL_V101_PATH,
    CANONICAL_ZL_PATH,
    extract_clean_running_lines,
    load_canonical,
    tokenize_glyphs,
)
from experiments.e4_cryptanalysis.controls_e4 import (
    ALPHA_23,
    LabeledCorpus,
    generate_s6_labeled,
    load_all_disjoint_lms,
    normalize_23,
)
from experiments.e4_cryptanalysis.solver_v3 import get_dense_kn4
from experiments.hunter_sprints.sprint2_fast_e5 import N_NULL_EVAL
from experiments.hunter_sprints.sprint2_fast_e5.solver_v4_turbo import (
    get_trie_viterbi_lm,
    run_solver_v4_on_corpus,
)
from experiments.hunter_sprints.sprint4_5_closure import (
    LOGS_DIR,
    REPO_ROOT,
    SEED_PRIMARY,
    append_sprint45_ledger_rows,
    sanitize_json,
)
from voynich_lab.ledger import perm_p_bound

TRACK_4_5A_JSON = LOGS_DIR / "track_4_5a_lag_disentangle.json"
SPRINT3_MODEA_JSON = (
    REPO_ROOT / "experiments" / "hunter_sprints" / "sprint3_nomenclator" / "logs" / "track_3_0_modea_large.json"
)
PERIODS: tuple[int, ...] = tuple(range(2, 9))  # k = 2..8
N_PERMS: int = 1000


# ---------------------------------------------------------------------------
# 1. Numba-Accelerated Periodic IC & Multi-Phase JSD (Verified vs SciPy)
# ---------------------------------------------------------------------------
@njit(cache=True)
def _ic_and_jsd_for_phases(ids: np.ndarray, phases: np.ndarray, k: int, V: int) -> tuple[float, float]:
    """Compute Friedman-style within-phase IC and equal-weight multi-phase JSD (bits, base 2)."""
    counts = np.zeros((k, V), dtype=np.int64)
    totals = np.zeros(k, dtype=np.int64)
    n = ids.shape[0]
    for i in range(n):
        r = phases[i]
        tid = ids[i]
        counts[r, tid] += 1
        totals[r] += 1

    # 1. Within-phase Index of Coincidence (pooled numerator / denominator)
    num_ic = 0.0
    den_ic = 0.0
    for r in range(k):
        tr = totals[r]
        if tr > 1:
            den_ic += float(tr * (tr - 1))
            for v in range(V):
                c = counts[r, v]
                if c > 1:
                    num_ic += float(c * (c - 1))
    ic = num_ic / den_ic if den_ic > 0.0 else 0.0

    # 2. Generalized equal-weight Jensen-Shannon Divergence across k phase bins (base 2)
    inv_k = 1.0 / float(k)
    mean_h = 0.0
    for r in range(k):
        tr = float(totals[r])
        if tr <= 0.0:
            continue
        hr = 0.0
        for v in range(V):
            c = counts[r, v]
            if c > 0:
                p = float(c) / tr
                hr -= p * math.log2(p)
        mean_h += inv_k * hr

    h_mix = 0.0
    for v in range(V):
        pm = 0.0
        for r in range(k):
            tr = float(totals[r])
            if tr > 0.0:
                pm += inv_k * (float(counts[r, v]) / tr)
        if pm > 0.0:
            h_mix -= pm * math.log2(pm)

    jsd = h_mix - mean_h
    if jsd < 0.0 and jsd > -1e-12:
        jsd = 0.0
    return ic, jsd


def _affix_label(word: str, alphabet: str) -> str:
    if alphabet == "eva":
        return f"{classify_eva_prefix(word)}|{classify_eva_suffix(word)}"
    gws = tokenize_glyphs(word, alphabet)
    pre = "".join(gws[:2]) if len(gws) >= 2 else "".join(gws)
    suf = "".join(gws[-2:]) if len(gws) >= 2 else "".join(gws)
    return f"{pre}|{suf}"


def scan_periodicity_body_locked(
    lines: Sequence[Sequence[str]],
    *,
    alphabet: str,
    n_perms: int = N_PERMS,
    seed: int = SEED_PRIMARY,
) -> dict[str, Any]:
    """Scan k = 2..8 periodicity (IC & JSD on word & affix) under within_line_body_locked shuffles."""
    # Extract BODY tokens (lines L >= 4) alongside BOTH line-local BODY index and continuous global index
    body_word_ids_by_line: list[np.ndarray] = []
    body_affix_ids_by_line: list[np.ndarray] = []
    local_pos_list: list[int] = []
    global_pos_list: list[int] = []

    w2i: dict[str, int] = {}
    a2i: dict[str, int] = {}
    g_cursor = 0
    for ln in lines:
        L = len(ln)
        if L >= 4:
            w_arr = np.empty(L - 2, dtype=np.int32)
            a_arr = np.empty(L - 2, dtype=np.int32)
            for idx_b, tok_idx in enumerate(range(1, L - 1)):
                w = ln[tok_idx]
                wid = w2i.get(w)
                if wid is None:
                    wid = len(w2i)
                    w2i[w] = wid
                af = _affix_label(w, alphabet)
                aid = a2i.get(af)
                if aid is None:
                    aid = len(a2i)
                    a2i[af] = aid
                w_arr[idx_b] = wid
                a_arr[idx_b] = aid
                local_pos_list.append(idx_b)             # (tok_idx - 1)
                global_pos_list.append(g_cursor + tok_idx)  # true stream index including INIT/FINAL!
            body_word_ids_by_line.append(w_arr)
            body_affix_ids_by_line.append(a_arr)
        g_cursor += L

    flat_w = np.concatenate(body_word_ids_by_line)
    flat_a = np.concatenate(body_affix_ids_by_line)
    local_pos = np.asarray(local_pos_list, dtype=np.int32)
    global_pos = np.asarray(global_pos_list, dtype=np.int32)
    V_w = len(w2i)
    V_a = len(a2i)
    N_b = len(flat_w)

    # Independent SciPy verification at k = 2 on continuous_stream word JSD
    ph2_chk = (global_pos % 2).astype(np.int32)
    _, jsd2_numba = _ic_and_jsd_for_phases(flat_w, ph2_chk, 2, V_w)
    c0 = np.bincount(flat_w[ph2_chk == 0], minlength=V_w).astype(np.float64)
    c1 = np.bincount(flat_w[ph2_chk == 1], minlength=V_w).astype(np.float64)
    p0 = c0 / max(1.0, c0.sum())
    p1 = c1 / max(1.0, c1.sum())
    jsd2_scipy = float(jensenshannon(p0, p1, base=2.0) ** 2)
    scipy_diff = abs(jsd2_numba - jsd2_scipy)
    assert scipy_diff < 1e-10, f"SciPy JSD parity failed: {scipy_diff}"

    phase_modes = {
        "continuous_stream": {k: (global_pos % k).astype(np.int32) for k in PERIODS},
        "line_local_body": {k: (local_pos % k).astype(np.int32) for k in PERIODS},
    }

    # Observed metrics
    obs: dict[str, dict[int, dict[str, float]]] = {}
    nulls: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    for pmode, pdict in phase_modes.items():
        obs[pmode] = {}
        nulls[pmode] = {}
        for k in PERIODS:
            ph = pdict[k]
            ic_w, jsd_w = _ic_and_jsd_for_phases(flat_w, ph, k, V_w)
            ic_a, jsd_a = _ic_and_jsd_for_phases(flat_a, ph, k, V_a)
            obs[pmode][k] = {"ic_word": ic_w, "jsd_word": jsd_w, "ic_affix": ic_a, "jsd_affix": jsd_a}
            nulls[pmode][k] = {
                "ic_word": np.empty(n_perms, dtype=np.float64),
                "jsd_word": np.empty(n_perms, dtype=np.float64),
                "ic_affix": np.empty(n_perms, dtype=np.float64),
                "jsd_affix": np.empty(n_perms, dtype=np.float64),
            }

    # 1,000 within_line_body_locked permutations (INIT & FINAL locked; BODY shuffled per line)
    rng = np.random.default_rng(seed + 4520)
    line_lens = [len(a) for a in body_word_ids_by_line]
    line_offsets = []
    cur = 0
    for m in line_lens:
        line_offsets.append((cur, cur + m))
        cur += m

    perm_w = np.empty(N_b, dtype=np.int32)
    perm_a = np.empty(N_b, dtype=np.int32)
    for pi in range(n_perms):
        for w_arr, a_arr, (s0, s1) in zip(body_word_ids_by_line, body_affix_ids_by_line, line_offsets):
            idx = rng.permutation(s1 - s0)
            perm_w[s0:s1] = w_arr[idx]
            perm_a[s0:s1] = a_arr[idx]
        for pmode, pdict in phase_modes.items():
            for k in PERIODS:
                ph = pdict[k]
                ic_w, jsd_w = _ic_and_jsd_for_phases(perm_w, ph, k, V_w)
                ic_a, jsd_a = _ic_and_jsd_for_phases(perm_a, ph, k, V_a)
                nulls[pmode][k]["ic_word"][pi] = ic_w
                nulls[pmode][k]["jsd_word"][pi] = jsd_w
                nulls[pmode][k]["ic_affix"][pi] = ic_a
                nulls[pmode][k]["jsd_affix"][pi] = jsd_a

    # Summarize & apply BH-FDR across k = 2..8 per (phase_mode, metric)
    summary: dict[str, Any] = {
        "n_body_tokens": int(N_b),
        "n_body_lines": len(body_word_ids_by_line),
        "v_words": int(V_w),
        "v_affixes": int(V_a),
        "scipy_jsd_k2_max_diff": float(scipy_diff),
        "phase_modes": {},
    }
    for pmode in phase_modes:
        mode_res: dict[str, Any] = {}
        for mkey in ("ic_word", "jsd_word", "ic_affix", "jsd_affix"):
            p_list: list[float] = []
            k_recs: dict[str, Any] = {}
            for k in PERIODS:
                ov = float(obs[pmode][k][mkey])
                nv = nulls[pmode][k][mkey]
                mu = float(np.mean(nv))
                sd = float(np.std(nv, ddof=1))
                z = float((ov - mu) / max(sd, 1e-12)) if sd > 0.0 else 0.0
                k_ge = int(np.sum(nv >= ov - 1e-15))
                pv, ps = perm_p_bound(k_ge, n_perms)
                p_list.append(float(pv))
                k_recs[str(k)] = {
                    "obs": ov,
                    "null_mean": mu,
                    "null_sd": sd,
                    "excess": ov - mu,
                    "z_score": z,
                    "perm_p": float(pv),
                    "perm_p_str": ps,
                }
            _, q_arr, _, _ = multipletests(p_list, alpha=0.05, method="fdr_bh")
            for k, qv in zip(PERIODS, q_arr):
                k_recs[str(k)]["q_bh_fdr_k2_8"] = float(qv)
            mode_res[mkey] = k_recs
        summary["phase_modes"][pmode] = mode_res
    return summary


# ---------------------------------------------------------------------------
# 2. Alternating 2-Key Positive Control & Matched-Phase Demultiplexing
# ---------------------------------------------------------------------------
def _make_s2_key(seed: int) -> tuple[dict[str, list[str]], dict[str, str]]:
    rng = random.Random(seed)
    pool = list(_VERBOSE_CHUNKS_POOL)
    rng.shuffle(pool)
    homophones: dict[str, list[str]] = {}
    dec_chunk: dict[str, str] = {}
    cur = 0
    for ch in ALPHA_23:
        k = _HOMOPHONE_COUNTS[ch]
        homophones[ch] = pool[cur : cur + k]
        for ck in homophones[ch]:
            dec_chunk[ck] = ch
        cur += k
    return homophones, dec_chunk


def build_pos_alt2_s2_latin(*, n_total: int = 12000, seed: int = SEED_PRIMARY) -> dict[str, LabeledCorpus]:
    """Build alternating 2-key S2 Latin control (continuous global_idx % 2): pooled, even, odd."""
    pliny_raw = load_control_corpus("latin_herbal_pliny_nh20").tokens
    plain_words = [w for r in pliny_raw if (w := _normalize_medieval_23(r))]
    assert len(plain_words) >= n_total, f"Pliny tokens {len(plain_words)} < {n_total}"
    plain_words = plain_words[:n_total]

    hom_even, _ = _make_s2_key(seed)
    hom_odd, _ = _make_s2_key(seed + 100)
    rng_e = random.Random(seed + 11)
    rng_o = random.Random(seed + 111)

    ct_pooled: list[str] = []
    for idx, w in enumerate(plain_words):
        if idx % 2 == 0:
            ct_pooled.append("".join(rng_e.choice(hom_even[c]) for c in w))
        else:
            ct_pooled.append("".join(rng_o.choice(hom_odd[c]) for c in w))

    # Wrap pooled into lines, keeping exact gt alignment
    lines_pool = wrap_tokens_into_lines(ct_pooled, seed=seed + 10_000)
    gt_lines_pool: list[list[str]] = []
    cur = 0
    for ln in lines_pool:
        gt_lines_pool.append(plain_words[cur : cur + len(ln)])
        cur += len(ln)

    # Demultiplex on continuous global_idx % 2 (preserving line structure!)
    even_lns, even_gt, odd_lns, odd_gt = [], [], [], []
    g_i = 0
    for ln_c, ln_g in zip(lines_pool, gt_lines_pool):
        ec, eg, oc, og = [], [], [], []
        for cw, gw in zip(ln_c, ln_g):
            if g_i % 2 == 0:
                ec.append(cw); eg.append(gw)
            else:
                oc.append(cw); og.append(gw)
            g_i += 1
        if ec:
            even_lns.append(ec); even_gt.append(eg)
        if oc:
            odd_lns.append(oc); odd_gt.append(og)

    pooled_corp = LabeledCorpus(
        corpus_id="Pos_Alt2_S2_Latin_Pooled",
        ground_truth_has_language=True, language="Latin", seed=seed,
        n_tokens=len(ct_pooled), lines=lines_pool,
        gt_token_plaintexts=plain_words, gt_line_plaintexts=gt_lines_pool,
        metadata={"phase": "pooled_2key"},
    )
    even_corp = LabeledCorpus(
        corpus_id="Pos_Alt2_S2_Latin_Even",
        ground_truth_has_language=True, language="Latin", seed=seed,
        n_tokens=sum(len(l) for l in even_lns), lines=even_lns,
        gt_token_plaintexts=[w for l in even_gt for w in l], gt_line_plaintexts=even_gt,
        metadata={"phase": "continuous_even"},
    )
    odd_corp = LabeledCorpus(
        corpus_id="Pos_Alt2_S2_Latin_Odd",
        ground_truth_has_language=True, language="Latin", seed=seed,
        n_tokens=sum(len(l) for l in odd_lns), lines=odd_lns,
        gt_token_plaintexts=[w for l in odd_gt for w in l], gt_line_plaintexts=odd_gt,
        metadata={"phase": "continuous_odd"},
    )
    return {"pooled": pooled_corp, "even": even_corp, "odd": odd_corp}


def demultiplex_lines_by_phase(
    lines: Sequence[Sequence[str]],
    *,
    phase_mode: str,
    corpus_id_prefix: str,
    alphabet: str,
) -> tuple[LabeledCorpus, LabeledCorpus]:
    """Split lines into Even (r=0) and Odd (r=1) LabeledCorpus streams for the specified phase_mode."""
    even_lns: list[list[str]] = []
    odd_lns: list[list[str]] = []
    g_i = 0
    for ln in lines:
        ec: list[str] = []
        oc: list[str] = []
        for local_i, w in enumerate(ln):
            if phase_mode == "continuous_stream":
                is_even = (g_i % 2 == 0)
            elif phase_mode == "line_local_body":
                # Keep full line parity aligned with BODY parity (tok_idx % 2)
                is_even = (local_i % 2 == 0)
            else:
                raise ValueError(f"Unknown phase_mode: {phase_mode}")
            if is_even:
                ec.append(w)
            else:
                oc.append(w)
            g_i += 1
        if ec:
            even_lns.append(ec)
        if oc:
            odd_lns.append(oc)

    c_even = LabeledCorpus(
        corpus_id=f"{corpus_id_prefix}_{phase_mode}_Even",
        ground_truth_has_language=None, language="UNKNOWN_VOYNICH", seed=0,
        n_tokens=sum(len(l) for l in even_lns), lines=even_lns,
        metadata={"alphabet": alphabet, "phase_mode": phase_mode, "parity": "even"},
    )
    c_odd = LabeledCorpus(
        corpus_id=f"{corpus_id_prefix}_{phase_mode}_Odd",
        ground_truth_has_language=None, language="UNKNOWN_VOYNICH", seed=0,
        n_tokens=sum(len(l) for l in odd_lns), lines=odd_lns,
        metadata={"alphabet": alphabet, "phase_mode": phase_mode, "parity": "odd"},
    )
    return c_even, c_odd


# Multiprocessing worker for conditional ModeA_mdl_v4 & B3_v4 strike
_W45B_LMS: dict[str, Any] = {}


def _init_worker_45b() -> None:
    global _W45B_LMS
    all_lms = load_all_disjoint_lms()
    _W45B_LMS = {k: all_lms[k] for k in ("latin_celsus_v", "it14_tail")}
    for lm in _W45B_LMS.values():
        get_dense_kn4(lm, word_mode=True)
        get_dense_kn4(lm, word_mode=False)
        get_trie_viterbi_lm(lm)


def _worker_45b_solver(job: dict[str, Any]) -> dict[str, Any]:
    corp: LabeledCorpus = job["corpus"]
    mode: str = job["mode"]
    lm_name: str = job["lm_name"]
    seed: int = int(job["seed"])
    res = run_solver_v4_on_corpus(corp, _W45B_LMS[lm_name], mode=mode, seed=seed, n_null=N_NULL_EVAL)
    res["job_tag"] = job["tag"]
    res["n_tokens"] = int(corp.n_tokens)
    res["phase_mode"] = job.get("phase_mode", "NA")
    res["parity"] = job.get("parity", "NA")
    res["transcription"] = job.get("transcription", "NA")
    return res


def main() -> None:
    t0 = time.perf_counter()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    print("=== TRACK 4.5B — CONDITIONAL PERIODIC / ALTERNATING-KEY GATE (k = 2..8) ===", flush=True)

    # Load Track 4.5A verdict & Lag-2 q_BH values
    assert TRACK_4_5A_JSON.exists(), f"Track 4.5A must run before Track 4.5B: missing {TRACK_4_5A_JSON}"
    t45a = json.loads(TRACK_4_5A_JSON.read_text(encoding="utf-8"))
    t45a_q_h2_zl = float(t45a["results"]["ZL3b"]["H2_BioB"]["within_line_body_locked"]["d1_lags"]["2"]["q_bh_fdr"])
    t45a_q_h2_v1 = float(t45a["results"]["v101"]["H2_BioB"]["within_line_body_locked"]["d1_lags"]["2"]["q_bh_fdr"])
    t45a_q_cb_zl = float(t45a["results"]["ZL3b"]["CurrierB_full"]["within_line_body_locked"]["d1_lags"]["2"]["q_bh_fdr"])
    t45a_q_cb_v1 = float(t45a["results"]["v101"]["CurrierB_full"]["within_line_body_locked"]["d1_lags"]["2"]["q_bh_fdr"])
    trigger_from_45a = min(t45a_q_h2_zl, t45a_q_h2_v1, t45a_q_cb_zl, t45a_q_cb_v1) < 0.05
    print(
        f"  [Track 4.5A Input] BODY-locked Lag-2 q_BH: "
        f"ZL3b H2={t45a_q_h2_zl:.4f}, CurB={t45a_q_cb_zl:.4f} | "
        f"v101 H2={t45a_q_h2_v1:.4f}, CurB={t45a_q_cb_v1:.4f} -> trigger_from_45a={trigger_from_45a}",
        flush=True,
    )

    # Load clean running lines for H2_BioB, H3_StarB, CurrierB_full in ZL3b-n and v101
    zl_canon = load_canonical(CANONICAL_ZL_PATH)
    v1_canon = load_canonical(CANONICAL_V101_PATH)

    def _lns(canon: dict[str, Any], cur: str | None = None, hand: str | None = None) -> list[list[str]]:
        return [r["tokens"] for r in extract_clean_running_lines(canon, currier=cur, hand=hand, min_line_len=2)]

    targets: list[tuple[str, str, str, list[list[str]]]] = [
        ("ZL3b", "H2_BioB", "eva", _lns(zl_canon, cur="B", hand="H2")),
        ("ZL3b", "H3_StarB", "eva", _lns(zl_canon, cur="B", hand="H3")),
        ("ZL3b", "CurrierB_full", "eva", _lns(zl_canon, cur="B")),
        ("v101", "H2_BioB", "v101", _lns(v1_canon, cur="B", hand="H2")),
        ("v101", "H3_StarB", "v101", _lns(v1_canon, cur="B", hand="H3")),
        ("v101", "CurrierB_full", "v101", _lns(v1_canon, cur="B")),
    ]
    celsus_toks = [w for r in load_control_corpus("latin_pharma_celsus_v").tokens if (w := normalize_23(r))]
    celsus_lines = wrap_tokens_into_lines(celsus_toks, seed=SEED_PRIMARY)
    targets.append(("CTRL", "Celsus_V_Latin", "latin", celsus_lines))

    # Also build Pos_Alt2_S2_Latin early to verify our k=2 periodicity scanner has 100% power on a true 2-key cipher!
    pos_alt2_bundle = build_pos_alt2_s2_latin(n_total=12000, seed=SEED_PRIMARY)
    pos_alt2_scan = scan_periodicity_body_locked(
        pos_alt2_bundle["pooled"].lines, alphabet="latin", n_perms=N_PERMS, seed=SEED_PRIMARY + 999,
    )
    p2_c = pos_alt2_scan["phase_modes"]["continuous_stream"]
    print(
        f"  [Periodicity Pos-Control Sanity: Pos_Alt2_S2_Latin] continuous k=2: "
        f"IC_word Z={p2_c['ic_word']['2']['z_score']:+.2f} (q={p2_c['ic_word']['2']['q_bh_fdr_k2_8']:.4f}), "
        f"JSD_word Z={p2_c['jsd_word']['2']['z_score']:+.2f} (q={p2_c['jsd_word']['2']['q_bh_fdr_k2_8']:.4f}) | "
        f"SciPy diff={pos_alt2_scan['scipy_jsd_k2_max_diff']:.2e}",
        flush=True,
    )

    print(f"\n[Track 4.5B Part 1] Scanning k = 2..8 periodicity (N_perms={N_PERMS}, BODY-locked)...", flush=True)
    scans: dict[str, Any] = {}
    k2_cont_fired = False
    k2_local_fired = False
    k2_fire_details: list[str] = []

    for idx, (tr, cname, alpha, lns) in enumerate(targets):
        key = f"{tr}_{cname}"
        sc = scan_periodicity_body_locked(lns, alphabet=alpha, n_perms=N_PERMS, seed=SEED_PRIMARY + idx * 31)
        scans[key] = sc
        for pmode in ("continuous_stream", "line_local_body"):
            pm = sc["phase_modes"][pmode]
            ic2 = pm["ic_word"]["2"]
            jsd2 = pm["jsd_word"]["2"]
            ica2 = pm["ic_affix"]["2"]
            jsda2 = pm["jsd_affix"]["2"]
            print(
                f"  {key:<18s} [{pmode:<17s}] k=2: "
                f"ICw Z={ic2['z_score']:+5.2f}(q={ic2['q_bh_fdr_k2_8']:.3f}) "
                f"JSDw={jsd2['obs']:.4f}b Z={jsd2['z_score']:+5.2f}(q={jsd2['q_bh_fdr_k2_8']:.3f}) | "
                f"ICa Z={ica2['z_score']:+5.2f}(q={ica2['q_bh_fdr_k2_8']:.3f}) "
                f"JSDa={jsda2['obs']:.4f}b Z={jsda2['z_score']:+5.2f}(q={jsda2['q_bh_fdr_k2_8']:.3f})",
                flush=True,
            )
            if tr in ("ZL3b", "v101") and cname in ("H2_BioB", "CurrierB_full"):
                for mk in ("ic_word", "jsd_word", "ic_affix", "jsd_affix"):
                    if pm[mk]["2"]["q_bh_fdr_k2_8"] < 0.05:
                        k2_fire_details.append(f"{key}|{pmode}|{mk}|k=2|q={pm[mk]['2']['q_bh_fdr_k2_8']:.4f}")
                        if pmode == "continuous_stream":
                            k2_cont_fired = True
                        else:
                            k2_local_fired = True

    trigger_from_45b = k2_cont_fired or k2_local_fired
    hard_trigger = bool(trigger_from_45a or trigger_from_45b)

    # Matched-phase selection per Guard #2
    triggered_phases: list[str] = []
    if hard_trigger:
        if k2_cont_fired or trigger_from_45a:
            triggered_phases.append("continuous_stream")
        if k2_local_fired:
            triggered_phases.append("line_local_body")
        if not triggered_phases:
            triggered_phases.append("continuous_stream")

    print(
        f"\n  [Track 4.5B Trigger Decision] hard_trigger={hard_trigger} "
        f"(from_45a_L2={trigger_from_45a}, from_45b_k2={trigger_from_45b}, "
        f"k2_cont={k2_cont_fired}, k2_local={k2_local_fired}) -> phases={triggered_phases}",
        flush=True,
    )

    alt2_strike: dict[str, Any] = {
        "triggered": hard_trigger,
        "trigger_from_45a_lag2": trigger_from_45a,
        "trigger_from_45b_k2": trigger_from_45b,
        "k2_fire_details": k2_fire_details,
        "triggered_phases": triggered_phases,
    }

    if not hard_trigger:
        alt2_strike["verdict"] = "NO_GO_PERIODIC_2KEY_CLOSED"
        print("  [Track 4.5B Part 2] NO_GO_PERIODIC_2KEY_CLOSED (zero wasted solver compute).", flush=True)
    else:
        print("\n[Track 4.5B Part 2] Trigger FIRED — running calibrated 2-key alternating solver gate...", flush=True)
        jobs: list[dict[str, Any]] = []

        # 1. Positive Control Calibration (`Pos_Alt2_S2_Latin`, seed=42, continuous global_idx % 2)
        jobs.append({"tag": "cal_pos_pooled", "corpus": pos_alt2_bundle["pooled"], "mode": "ModeA_mdl_v4", "lm_name": "latin_celsus_v", "seed": SEED_PRIMARY, "phase_mode": "pooled", "parity": "pooled"})
        jobs.append({"tag": "cal_pos_even", "corpus": pos_alt2_bundle["even"], "mode": "ModeA_mdl_v4", "lm_name": "latin_celsus_v", "seed": SEED_PRIMARY, "phase_mode": "continuous_stream", "parity": "even"})
        jobs.append({"tag": "cal_pos_odd", "corpus": pos_alt2_bundle["odd"], "mode": "ModeA_mdl_v4", "lm_name": "latin_celsus_v", "seed": SEED_PRIMARY, "phase_mode": "continuous_stream", "parity": "odd"})

        # 2. Negative Control Check (`Neg_S6_Markov` demultiplexed Even/Odd, N=6,000 each)
        s6_12k = generate_s6_labeled(n_match=12000, seed=SEED_PRIMARY)
        s6_even, s6_odd = demultiplex_lines_by_phase(
            s6_12k.lines, phase_mode="continuous_stream", corpus_id_prefix="Neg_S6_Markov", alphabet="eva",
        )
        jobs.append({"tag": "cal_neg_s6_even", "corpus": s6_even, "mode": "ModeA_mdl_v4", "lm_name": "latin_celsus_v", "seed": SEED_PRIMARY, "phase_mode": "continuous_stream", "parity": "even"})
        jobs.append({"tag": "cal_neg_s6_odd", "corpus": s6_odd, "mode": "ModeA_mdl_v4", "lm_name": "latin_celsus_v", "seed": SEED_PRIMARY, "phase_mode": "continuous_stream", "parity": "odd"})

        # 3. Blind Voynich CurrierB_full (ZL3b & v101) demultiplexed on triggered phase(s)
        voy_cb = {
            "ZL3b": ("eva", _lns(zl_canon, cur="B")),
            "v101": ("v101", _lns(v1_canon, cur="B")),
        }
        for pmode in triggered_phases:
            for tr, (alpha, lns) in voy_cb.items():
                c_ev, c_od = demultiplex_lines_by_phase(
                    lns, phase_mode=pmode, corpus_id_prefix=f"Voy_{tr}_CurrierB_full", alphabet=alpha,
                )
                assert c_ev.n_tokens >= 6000 and c_od.n_tokens >= 6000, (
                    f"Demultiplexed CurB stream below 6,000-token verified gate: {c_ev.n_tokens}, {c_od.n_tokens}"
                )
                for par, corp in [("even", c_ev), ("odd", c_od)]:
                    for lm_name in ("latin_celsus_v", "it14_tail"):
                        for mode in ("ModeA_mdl_v4", "B3_v4"):
                            jobs.append({
                                "tag": "voy_demux",
                                "corpus": corp,
                                "mode": mode,
                                "lm_name": lm_name,
                                "seed": SEED_PRIMARY,
                                "phase_mode": pmode,
                                "parity": par,
                                "transcription": tr,
                            })

        print(f"  Dispatching {len(jobs)} Numba solver jobs across 4 workers...", flush=True)
        solver_results: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=4, initializer=_init_worker_45b) as ex:
            for idx, res in enumerate(ex.map(_worker_45b_solver, jobs), 1):
                solver_results.append(res)
                ev = res["eval"]
                print(
                    f"    [{idx:02d}/{len(jobs)}] {res['job_tag']:<15s} | {res['mode']:<12s} | "
                    f"{res['corpus_id']:<42s} | {res['lm_name']:<14s} | "
                    f"N={res['n_tokens']:5d} dKey={ev.get('delta_bpc_vs_perm_key', float('nan')):+.2f}"
                    f"(Z={ev.get('delta_bpc_perm_z', float('nan')):+.1f}) "
                    f"cov4={ev.get('char_cov_ge4', 0):.3f}(Z={ev.get('hit_rate_z_vs_perm_key', 0):+.1f}) "
                    f"dShf={ev.get('delta_bpc_cross_boundary_vs_shuffle', float('nan')):+.3f}"
                    f"(Z={ev.get('delta_bpc_shuffle_z', float('nan')):+.1f}) "
                    f"chAcc={ev.get('gt_char_acc', float('nan')):.3f} gate={ev.get('passes_primary_detection_gate')}",
                    flush=True,
                )

        # Evaluate calibration gate & Voynich escalations
        cal_pool = next(r for r in solver_results if r["job_tag"] == "cal_pos_pooled")
        cal_even = next(r for r in solver_results if r["job_tag"] == "cal_pos_even")
        cal_odd = next(r for r in solver_results if r["job_tag"] == "cal_pos_odd")
        neg_runs = [r for r in solver_results if r["job_tag"].startswith("cal_neg")]
        voy_runs = [r for r in solver_results if r["job_tag"] == "voy_demux"]

        # BH-FDR across Voynich demultiplexed tests
        if voy_runs:
            _, q_h4, _, _ = multipletests([r["eval"]["hit_rate_p_vs_perm_key"] for r in voy_runs], alpha=0.05, method="fdr_bh")
            _, q_sh, _, _ = multipletests([r["eval"]["delta_bpc_shuffle_p"] for r in voy_runs], alpha=0.05, method="fdr_bh")
            for r, qh, qs in zip(voy_runs, q_h4, q_sh):
                r["eval"]["q_hit4_bh_fdr"] = float(qh)
                r["eval"]["q_shuf_bh_fdr"] = float(qs)

        cal_pass = (
            float(cal_pool["eval"]["gt_char_acc"]) < 0.50
            and float(cal_even["eval"]["gt_char_acc"]) >= 0.85
            and float(cal_odd["eval"]["gt_char_acc"]) >= 0.85
            and all(not r["eval"]["passes_primary_detection_gate"] for r in neg_runs)
        )
        n_voy_esc = sum(1 for r in voy_runs if r["eval"]["passes_primary_detection_gate"])
        alt2_strike.update({
            "calibration_passed": bool(cal_pass),
            "cal_pooled_chAcc": float(cal_pool["eval"]["gt_char_acc"]),
            "cal_even_chAcc": float(cal_even["eval"]["gt_char_acc"]),
            "cal_odd_chAcc": float(cal_odd["eval"]["gt_char_acc"]),
            "cal_neg_s6_fp": sum(1 for r in neg_runs if r["eval"]["passes_primary_detection_gate"]),
            "n_voy_runs": len(voy_runs),
            "n_voy_escalated": int(n_voy_esc),
            "verdict": "ALTERNATING_2KEY_ESCALATED" if n_voy_esc > 0 else "ALTERNATING_2KEY_NOT_SUPPORTED",
            "solver_results": solver_results,
        })
        print(
            f"\n  [Track 4.5B Part 2 Verdict] {alt2_strike['verdict']} | "
            f"Cal pass={cal_pass} (pool={cal_pool['eval']['gt_char_acc']:.3f} -> even={cal_even['eval']['gt_char_acc']:.3f}, odd={cal_odd['eval']['gt_char_acc']:.3f}) | "
            f"Voynich escalated={n_voy_esc}/{len(voy_runs)}",
            flush=True,
        )

    runtime_sec = round(time.perf_counter() - t0, 2)
    payload = {
        "track": "4.5B_periodic_gate",
        "config": {"periods": list(PERIODS), "n_perms": N_PERMS, "seed_primary": SEED_PRIMARY},
        "pos_alt2_periodicity_sanity": pos_alt2_scan,
        "periodicity_scans": scans,
        "alt2_conditional_strike": alt2_strike,
        "runtime_sec": runtime_sec,
    }
    json_path = LOGS_DIR / "track_4_5b_periodic_gate.json"
    txt_path = LOGS_DIR / "track_4_5b_periodic_gate.txt"
    json_path.write_text(json.dumps(sanitize_json(payload), indent=2), encoding="utf-8")

    # Human-readable raw stdout log (including verbatim first-5 held-out lines if triggered!)
    lines_out = [
        "=== TRACK 4.5B — CONDITIONAL PERIODIC / ALTERNATING-KEY GATE (k = 2..8) ===",
        f"Runtime: {runtime_sec:.1f}s | N_perms={N_PERMS} | Seed={SEED_PRIMARY}",
        f"Verdict: {alt2_strike['verdict']}",
        f"Trigger: hard={hard_trigger} (4.5A_Lag2={trigger_from_45a}, 4.5B_k2={trigger_from_45b}, phases={triggered_phases})",
        f"Pos_Alt2_S2_Latin Periodicity Sanity (cont k=2): ICw Z={p2_c['ic_word']['2']['z_score']:+.2f}, JSDw Z={p2_c['jsd_word']['2']['z_score']:+.2f}, SciPy diff={pos_alt2_scan['scipy_jsd_k2_max_diff']:.2e}",
        "",
        "--- PART 1: PERIODICITY SCAN (k = 2..8, WITHIN_LINE_BODY_LOCKED 1,000 PERMS) ---",
    ]
    for key, sc in scans.items():
        for pmode in ("continuous_stream", "line_local_body"):
            pm = sc["phase_modes"][pmode]
            ks = " | ".join(
                f"k={k}:ICwZ={pm['ic_word'][str(k)]['z_score']:+.1f}(q={pm['ic_word'][str(k)]['q_bh_fdr_k2_8']:.3f}),"
                f"JSDwZ={pm['jsd_word'][str(k)]['z_score']:+.1f}(q={pm['jsd_word'][str(k)]['q_bh_fdr_k2_8']:.3f}),"
                f"JSDaZ={pm['jsd_affix'][str(k)]['z_score']:+.1f}(q={pm['jsd_affix'][str(k)]['q_bh_fdr_k2_8']:.3f})"
                for k in PERIODS
            )
            lines_out.append(f"  {key:<18s} [{pmode:<17s}] {ks}")

    if hard_trigger:
        lines_out.append("")
        lines_out.append("--- PART 2: CALIBRATED 2-KEY ALTERNATING SOLVER & VERBATIM FIRST-5 HELD-OUT LINES ---")
        lines_out.append(
            f"  Cal Pass={alt2_strike['calibration_passed']} | Pooled chAcc={alt2_strike['cal_pooled_chAcc']:.3f} -> "
            f"Even chAcc={alt2_strike['cal_even_chAcc']:.3f}, Odd chAcc={alt2_strike['cal_odd_chAcc']:.3f} | "
            f"Neg S6 FP={alt2_strike['cal_neg_s6_fp']}/2 | Voynich Escalated={alt2_strike['n_voy_escalated']}/{alt2_strike['n_voy_runs']}"
        )
        for r in alt2_strike["solver_results"]:
            ev = r["eval"]
            lines_out.append(
                f"  [{r['job_tag']:<15s}] {r['mode']:<12s} | {r['corpus_id']:<42s} | {r['lm_name']:<14s} | "
                f"dKey={ev.get('delta_bpc_vs_perm_key', float('nan')):+.3f}(Z={ev.get('delta_bpc_perm_z', float('nan')):+.2f}) "
                f"cov4={ev.get('char_cov_ge4', 0):.3f}(Z={ev.get('hit_rate_z_vs_perm_key', 0):+.2f}, {ev.get('hit_rate_p_str', 'NA')}) "
                f"dShf={ev.get('delta_bpc_cross_boundary_vs_shuffle', float('nan')):+.3f}(Z={ev.get('delta_bpc_shuffle_z', float('nan')):+.2f}) "
                f"chAcc={ev.get('gt_char_acc', float('nan')):.3f} gate={ev.get('passes_primary_detection_gate')}"
            )
            sample_lines = ev.get("first5_heldout_samples", [])
            for fl in sample_lines[:5]:
                gt_s = f" | GT={fl['gt_plaintext'][:68]}" if "gt_plaintext" in fl else ""
                lines_out.append(
                    f"    L{fl['line_idx_holdout']}: CT={fl['ciphertext'][:50]} -> DEC={fl['decoded_segmented'][:72]}{gt_s}"
                )
    txt_path.write_text("\n".join(lines_out) + "\n", encoding="utf-8")

    # Isolated Sprint 4.5 ledger rows
    script_rel = "experiments/hunter_sprints/sprint4_5_closure/track_4_5b_periodic_gate.py"
    stdout_rel = "experiments/hunter_sprints/sprint4_5_closure/logs/track_4_5b_periodic_gate.txt"
    ledger_rows: list[dict[str, Any]] = [
        {
            "Claim_ID": "S45_T45B_VERDICT",
            "Track": "4.5B",
            "Metric": "periodic_alternating_2key_verdict",
            "Value": alt2_strike["verdict"],
            "CI_or_SD": f"triggered={hard_trigger}; phases={','.join(triggered_phases) if triggered_phases else 'NONE'}",
            "p_value": "NA",
            "q_BH_FDR": "NA",
            "Script_Path": script_rel,
            "Seed": str(SEED_PRIMARY),
            "Raw_Stdout_File": stdout_rel,
        }
    ]
    for key in ("ZL3b_H2_BioB", "ZL3b_H3_StarB", "ZL3b_CurrierB_full", "v101_H2_BioB", "v101_CurrierB_full"):
        for pmode in ("continuous_stream", "line_local_body"):
            pm = scans[key]["phase_modes"][pmode]
            jsd2 = pm["jsd_word"]["2"]
            ic2 = pm["ic_word"]["2"]
            jsda2 = pm["jsd_affix"]["2"]
            ledger_rows.append({
                "Claim_ID": f"S45_T45B_{key}_{pmode}_k2",
                "Track": "4.5B",
                "Metric": f"periodicity_k2_{key}_{pmode}",
                "Value": f"ICwZ={ic2['z_score']:+.2f}; JSDw={jsd2['obs']:.4f}b(Z={jsd2['z_score']:+.2f}); JSDa={jsda2['obs']:.4f}b(Z={jsda2['z_score']:+.2f})",
                "CI_or_SD": f"nullJSDw={jsd2['null_mean']:.4f}±{jsd2['null_sd']:.4f}",
                "p_value": jsd2["perm_p_str"],
                "q_BH_FDR": f"{jsd2['q_bh_fdr_k2_8']:.4f}",
                "Script_Path": script_rel,
                "Seed": str(SEED_PRIMARY),
                "Raw_Stdout_File": stdout_rel,
            })
    if hard_trigger:
        ledger_rows.append({
            "Claim_ID": "S45_T45B_ALT2_CAL",
            "Track": "4.5B",
            "Metric": "pos_alt2_s2_latin_demux_recovery",
            "Value": f"pooled={alt2_strike['cal_pooled_chAcc']:.3f}; even={alt2_strike['cal_even_chAcc']:.3f}; odd={alt2_strike['cal_odd_chAcc']:.3f}",
            "CI_or_SD": f"cal_pass={alt2_strike['calibration_passed']}; neg_S6_fp={alt2_strike['cal_neg_s6_fp']}/2",
            "p_value": "NA",
            "q_BH_FDR": "NA",
            "Script_Path": script_rel,
            "Seed": str(SEED_PRIMARY),
            "Raw_Stdout_File": stdout_rel,
        })
        ledger_rows.append({
            "Claim_ID": "S45_T45B_VOY_DEMUX_STRIKE",
            "Track": "4.5B",
            "Metric": "voynich_curB_even_odd_escalations",
            "Value": f"{alt2_strike['n_voy_escalated']}/{alt2_strike['n_voy_runs']}",
            "CI_or_SD": f"phases={','.join(triggered_phases)}",
            "p_value": "NA",
            "q_BH_FDR": "NA",
            "Script_Path": script_rel,
            "Seed": str(SEED_PRIMARY),
            "Raw_Stdout_File": stdout_rel,
        })
    append_sprint45_ledger_rows(ledger_rows, replace_track="4.5B")
    print(f"[Track 4.5B] DONE in {runtime_sec:.1f}s -> {txt_path}", flush=True)


if __name__ == "__main__":
    main()
