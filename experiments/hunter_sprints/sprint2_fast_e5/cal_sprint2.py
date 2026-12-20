"""Phase 1 — Two-Stage Fast Calibration Gate (`cal_sprint2.py`, Hunter Sprint 2 / Fast E5 Turbo).

Stage 1 (`--stage smoke`, MANDATORY FIRST):
  1. Verifies zero-leakage provenance and exact non-looped `N_large = 15,000` yield.
  2. Verifies all 4 Numba `@njit(nogil=True)` kernels match pure-NumPy/Python to `max|diff| < 1e-9`.
  3. Runs `seed = 42` across `S1`, `S2_latin`, `S2_latin_abbrev_cons`, `S3_pliny`, `S3_it14`,
     `S3_latin_abbrev_cons`, `S4_cardan`, `S6_markov` (incl. `de_enhg_1490`), and `Sloane_MS3188`
     at `N = 6,000`, `N = 1,200` (`ModeA_mdl_v4`), and `N_large = 15,000` (`B2b_v4`, `B3_v4`),
     reporting exact wall-clock seconds, spectral cluster purity, `chAcc`, `char_cov_ge4`, `n_ge4`,
     `uniq_ge4`, `len_ratio`, `Z_dKey`, `Z_dShf`, and `Z_hit4`.

Stage 2 (`--stage full`):
  - Multi-seed qualification gate via `ProcessPoolExecutor` (`OMP_NUM_THREADS=1`, `NUMBA_NUM_THREADS=1`):
    * Positive Power (`10` seeds `42..51`):
      - `ModeA_mdl_v4`: `S1`, `S2`, `S2_latin_abbrev_cons`, `S3_pliny` at `N = 6,000` & `N = 1,200`.
      - `B2b_v4` & `B3_v4`: `S3_pliny`, `S3_it14`, `S3_latin_abbrev_cons` at `N = 6,000` & `N_large = 15,000`.
    * Negative Anti-Hallucination Gate (`30` seeds `42..71`, exact 1-sided 95% Clopper-Pearson `1s_Up95 <= 0.10`):
      - `S4_cardan_slot_table`, `S6_markov_affix_drift`, and `Sloane_MS3188` (30 staggered contiguous
        80/20 line-block seeds at full `4,079` tokens, zero looping) across ALL 4 LMs
        (`latin_celsus_v`, `it14_tail`, `de_enhg_1490`, `latin_abbrev_cons`).
  - Aggregates per-run records with `polars` and computes exact `statsmodels` Clopper-Pearson bounds.
  - Enforces the Hard Qualification Rule (`power > 0.50` on target cipher class — BOTH `S3_pliny` and
    `S3_it14` at `N_large` for `B2b_v4`/`B3_v4` — AND `0/30` FP, `1s_Up95 <= 0.095 < 0.10`, on EACH
    of `S4`, `S6`, `Sloane` across all 4 LMs & scales). Unqualified modes are strictly tagged
    `GATE_BLOCKED_UNVERIFIED_POWER`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import beta as scipy_beta
from statsmodels.stats.proportion import proportion_confint

from experiments.e1_calibration.control_texts import load_control_corpus
from experiments.e4_cryptanalysis import IT14_HEAD_END, IT14_TAIL_START
from experiments.e4_cryptanalysis.controls_e4 import LabeledCorpus, split_train_test_lines
from experiments.e4_cryptanalysis.solver_v3 import get_dense_kn4
from experiments.hunter_sprints.sprint2_fast_e5 import (
    FP_UPPER95_GATE,
    LOGS_DIR,
    N_NULL_EVAL,
    POS_BIGRAM_F1_GATE,
    POS_CHAR_ACC_GATE,
    POS_POWER_GATE,
    SEED_SMOKE,
    SEEDS_NEG_30,
    SEEDS_POS_10,
)
from experiments.hunter_sprints.sprint2_fast_e5.controls_sprint2 import (
    compute_zero_loop_n_large,
    generate_s1_labeled,
    generate_s2_labeled,
    generate_s2_latin_abbrev_labeled,
    generate_s3_latin_abbrev_labeled,
    generate_s3_strict_nonloop,
    generate_s4_labeled,
    generate_s6_labeled,
    load_all_sprint2_lms,
    load_sloane_30seed_split,
)
from experiments.hunter_sprints.sprint2_fast_e5.solver_v4_turbo import (
    get_trie_viterbi_lm,
    run_solver_v4_on_split,
    verify_numba_kernel_parity,
)

# Per-worker cached corpora & LMs
_W_LMS: dict[str, Any] = {}
_W_PLINY: tuple[str, ...] = ()
_W_IT14_HEAD: tuple[str, ...] = ()


def exact_clopper_pearson_1s_up95(k: int, n: int) -> float:
    """Exact one-sided 95% Clopper-Pearson upper confidence bound (statsmodels + scipy cross-check)."""
    if n <= 0:
        return 1.0
    _, hi_sm = proportion_confint(int(k), int(n), alpha=0.05, method="beta", alternative="larger")
    hi_beta = 1.0 if k >= n else float(scipy_beta.ppf(0.95, k + 1, n - k))
    assert abs(float(hi_sm) - hi_beta) < 1e-12, f"Clopper-Pearson mismatch: {hi_sm} vs {hi_beta}"
    return float(hi_sm)


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["NUMBA_NUM_THREADS"] = "1"
    global _W_LMS, _W_PLINY, _W_IT14_HEAD
    _W_LMS = load_all_sprint2_lms()
    for lm in _W_LMS.values():
        get_dense_kn4(lm, word_mode=True)
        get_dense_kn4(lm, word_mode=False)
        get_trie_viterbi_lm(lm)
    _W_PLINY = load_control_corpus("latin_herbal_pliny_nh20").tokens
    _W_IT14_HEAD = load_control_corpus("italian_recipes_sec14").tokens[:IT14_HEAD_END]


def _build_corpus_and_split(
    scheme: str, scale: int, seed: int
) -> tuple[LabeledCorpus, list[list[str]], list[list[str]], list[list[str]] | None, list[list[str]] | None]:
    if scheme == "Sloane_MS3188":
        corp, tr_c, te_c = load_sloane_30seed_split(seed)
        return corp, tr_c, te_c, None, None
    if scheme == "S1_monoalphabetic":
        corp = generate_s1_labeled(_W_PLINY, n_match=scale, seed=seed)
    elif scheme == "S2_verbose_homophonic":
        corp = generate_s2_labeled(_W_PLINY, n_match=scale, seed=seed)
    elif scheme == "S2_latin_abbrev_cons":
        corp = generate_s2_latin_abbrev_labeled(_W_PLINY, n_match=scale, seed=seed)
    elif scheme == "S3_naibbe_2025_official":
        corp = generate_s3_strict_nonloop(
            _W_PLINY, n_match=scale, seed=seed, language="Latin", corpus_id="S3_naibbe_2025_official"
        )
    elif scheme == "S3_naibbe_2025_official_it14":
        corp = generate_s3_strict_nonloop(
            _W_IT14_HEAD, n_match=scale, seed=seed, language="Italian_14c", corpus_id="S3_naibbe_2025_official_it14"
        )
    elif scheme == "S3_latin_abbrev_cons":
        corp = generate_s3_latin_abbrev_labeled(_W_PLINY, n_match=scale, seed=seed)
    elif scheme == "S4_cardan_slot_table":
        corp = generate_s4_labeled(n_match=scale, seed=seed)
    elif scheme == "S6_markov_affix_drift":
        corp = generate_s6_labeled(n_match=scale, seed=seed)
    else:
        raise ValueError(f"Unknown scheme: {scheme}")

    tr_c, te_c, tr_g, te_g = split_train_test_lines(corp.lines, corp.gt_line_plaintexts, train_frac=0.80)
    return corp, tr_c, te_c, tr_g, te_g


def _is_positive_recovery(ev: dict[str, Any], *, mode: str) -> bool:
    """Symmetric positive-recovery check: true ground-truth match AND clears primary detection gate."""
    ca = ev.get("gt_char_acc", float("nan"))
    bf = ev.get("gt_bigram_f1", float("nan"))
    if not (math.isfinite(ca) and math.isfinite(bf)):
        return False
    acc_ok = (ca >= POS_CHAR_ACC_GATE) or (bf >= POS_BIGRAM_F1_GATE)
    det_ok = bool(ev.get("passes_primary_detection_gate", False))
    return bool(acc_ok and det_ok)


def _worker_run_job(job: dict[str, Any]) -> dict[str, Any]:
    mode = str(job["mode"])
    scale = int(job["scale"])
    lm_name = str(job["lm_name"])
    scheme = str(job["scheme"])
    seed = int(job["seed"])
    n_null = int(job["n_null"])
    keep_samples = bool(job["keep_samples"])
    eval_purity = bool(job.get("eval_purity", False))
    mode_b_kwargs = job.get("mode_b_kwargs")
    mode_a_kwargs = job.get("mode_a_kwargs")

    corp, tr_c, te_c, tr_g, te_g = _build_corpus_and_split(scheme, scale, seed)
    lm = _W_LMS[lm_name]
    res = run_solver_v4_on_split(
        corp, tr_c, te_c, tr_g, te_g, lm,
        mode=mode, seed=seed, n_null=n_null,
        mode_b_kwargs=mode_b_kwargs,
        mode_a_kwargs=mode_a_kwargs,
        eval_purity_vs_naibbe=eval_purity,
    )
    res["scale"] = int(scale)
    res["scheme"] = scheme
    res["max_token_index_consumed"] = corp.metadata.get("max_token_index_consumed")
    if not keep_samples:
        res["eval"].pop("first5_heldout_samples", None)
        res.pop("inventory_candidates", None)
    return res


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _fmt_f(val: Any, fmt: str = ".3f", na: str = "   NA") -> str:
    try:
        v = float(val)
        return format(v, fmt) if math.isfinite(v) else na
    except (TypeError, ValueError):
        return na


# ---------------------------------------------------------------------------
# Stage 1: Mandatory 1-Seed (seed = 42) Smoke, Parity & Timing Gate
# ---------------------------------------------------------------------------
def run_smoke_gate(
    *,
    mode_b_kwargs: dict[str, Any] | None = None,
    mode_a_kwargs: dict[str, Any] | None = None,
    modes_filter: tuple[str, ...] = ("ModeA_mdl_v4", "B2b_v4", "B3_v4"),
    max_workers: int = 8,
) -> tuple[dict[str, Any], str]:
    t0 = time.perf_counter()
    print("[Step 2.1] Running Numba exact parity checks (< 1e-9)...", flush=True)
    parity = verify_numba_kernel_parity(seed=SEED_SMOKE)
    print(f"[Step 2.1] Parity PASS: {parity}", flush=True)

    print("[Step 2.1] Measuring exact zero-loop N_large yields across 10 seeds...", flush=True)
    n_large_info = compute_zero_loop_n_large(SEEDS_POS_10)
    n_large = int(n_large_info["n_large"])
    print(
        f"[Step 2.1] N_large = {n_large} (Pliny min={n_large_info['pliny_nonloop_min']}, "
        f"It14 min={n_large_info['it14_head_nonloop_min']}, Abbrev min={n_large_info['pliny_abbrev_nonloop_min']})",
        flush=True,
    )

    jobs: list[dict[str, Any]] = []

    def _add(mode: str, scale: int, lm_name: str, scheme: str, eval_pur: bool = False) -> None:
        if mode not in modes_filter:
            return
        jobs.append({
            "mode": mode,
            "scale": scale,
            "lm_name": lm_name,
            "scheme": scheme,
            "seed": SEED_SMOKE,
            "n_null": N_NULL_EVAL,
            "keep_samples": True,
            "eval_purity": eval_pur,
            "mode_b_kwargs": mode_b_kwargs,
            "mode_a_kwargs": mode_a_kwargs,
        })

    # ModeA_mdl_v4 smoke matrix (N=6000 & N=1200 + tricky E4.3 FP cells on de_enhg_1490)
    for sc in (6000, 1200):
        _add("ModeA_mdl_v4", sc, "latin_celsus_v", "S1_monoalphabetic")
        _add("ModeA_mdl_v4", sc, "latin_celsus_v", "S2_verbose_homophonic")
        _add("ModeA_mdl_v4", sc, "latin_abbrev_cons", "S2_latin_abbrev_cons")
        _add("ModeA_mdl_v4", sc, "latin_celsus_v", "S4_cardan_slot_table")
        _add("ModeA_mdl_v4", sc, "de_enhg_1490", "S4_cardan_slot_table")
        _add("ModeA_mdl_v4", sc, "latin_celsus_v", "S6_markov_affix_drift")
        _add("ModeA_mdl_v4", sc, "de_enhg_1490", "S6_markov_affix_drift")
    _add("ModeA_mdl_v4", 4079, "latin_celsus_v", "Sloane_MS3188")
    _add("ModeA_mdl_v4", 4079, "de_enhg_1490", "Sloane_MS3188")

    # B2b_v4 & B3_v4 smoke matrix (N=6000 & N_large=15000 + negatives)
    for mv in ("B2b_v4", "B3_v4"):
        for sc in (6000, n_large):
            _add(mv, sc, "latin_celsus_v", "S3_naibbe_2025_official", eval_pur=True)
            _add(mv, sc, "it14_tail", "S3_naibbe_2025_official_it14", eval_pur=True)
            _add(mv, sc, "latin_abbrev_cons", "S3_latin_abbrev_cons", eval_pur=True)
            _add(mv, sc, "latin_celsus_v", "S4_cardan_slot_table")
            _add(mv, sc, "latin_celsus_v", "S6_markov_affix_drift")
        _add(mv, 4079, "latin_celsus_v", "Sloane_MS3188")

    workers = min(max_workers, len(jobs)) if len(jobs) > 1 else 1
    print(f"[Step 2.1] Launching {len(jobs)} seed=42 smoke runs across {workers} workers...", flush=True)
    results: list[dict[str, Any]] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
            for r in ex.map(_worker_run_job, jobs):
                results.append(r)
    else:
        _init_worker()
        for j in jobs:
            results.append(_worker_run_job(j))

    total_sec = round(time.perf_counter() - t0, 2)

    lines: list[str] = [
        "==========================================================================================================================================",
        "HUNTER SPRINT 2 (FAST E5 TURBO) — STEP 2.1: 1-SEED (seed = 42) SMOKE, PARITY, CLUSTER PURITY & TIMING GATE",
        f"Runtime: {total_sec:.2f}s | N_large (non-looped): {n_large} | Null perms: {N_NULL_EVAL}",
        f"Mode B kwargs: {mode_b_kwargs} | Mode A kwargs: {mode_a_kwargs}",
        "==========================================================================================================================================",
        "",
        "--- 0. NUMBA KERNEL EXACT PARITY (< 1e-9) & ZERO-LEAKAGE N_LARGE ---",
        f"  SA single-chain vs solver_v3 : max|diff| = {parity['sa_single_vs_v3_max_diff']:.3e} | exact_map = {parity['sa_single_exact_map']}",
        f"  Per-namespace SymKL (n_ns=3) : max|diff| = {parity['ns3_kl_vs_numpy_full_diff']:.3e}",
        f"  4-gram KN polish vs solver_v3: max|diff| = {parity['polish_4g_vs_v3_max_diff']:.3e} | exact_map = {parity['polish_4g_exact_map']}",
        f"  Trie Viterbi vs Python ref   : max|diff| = {parity['trie_viterbi_vs_python_max_diff']:.3e}",
        f"  ALL PARITY CHECKS PASS       : {parity['all_parity_checks_pass']}",
        f"  Non-looped S3 yields (42..51): Pliny={n_large_info['pliny_nonloop_min']}..{n_large_info['pliny_nonloop_max']}, "
        f"It14={n_large_info['it14_head_nonloop_min']}..{n_large_info['it14_head_nonloop_max']} (max_idx={n_large_info['max_it14_token_index_consumed']} < {IT14_TAIL_START}), "
        f"Abbrev={n_large_info['pliny_abbrev_nonloop_min']}..{n_large_info['pliny_abbrev_nonloop_max']} -> N_large = {n_large}",
        "",
        "--- 1. SEED = 42 SMOKE & TIMING TABLE ---",
        f"  {'Mode':<12} | {'N':>5} | {'LM':<17} | {'Scheme':<28} | {'Sec':>5} | {'chAcc':>6} | {'bgF1':>5} | {'cov4':>5} | {'nGe4':>4} | {'uGe4':>4} | {'lenR':>4} | {'Z_dKey':>6} | {'Z_dShf':>6} | {'Z_hit4':>7} | {'Prim/3M'}",
        "  " + "-" * 155,
    ]

    for r in results:
        ev = r["eval"]
        prim = "Y" if ev["passes_primary_detection_gate"] else "N"
        g3 = "Y" if ev["passes_guard_c_3metric"] else "N"
        lines.append(
            f"  {r['mode']:<12} | {r['scale']:>5} | {r['lm_name']:<17} | {r['scheme']:<28} | "
            f"{r['runtime_sec']:5.2f} | {_fmt_f(ev['gt_char_acc'], '.3f', '   NA'):>6} | "
            f"{_fmt_f(ev['gt_bigram_f1'], '.3f', '  NA'):>5} | {ev['char_cov_ge4']:5.3f} | "
            f"{ev['n_decoded_tokens_ge4']:>4} | {ev['uniq_valid_ge4_types']:>4} | {ev['len_ratio']:4.2f} | "
            f"{_fmt_f(ev['delta_bpc_perm_z'], '+6.1f', '    NA')} | {_fmt_f(ev['delta_bpc_shuffle_z'], '+6.1f', '    NA')} | "
            f"{_fmt_f(ev['hit_rate_z_vs_perm_key'], '+7.1f', '     NA')} | {prim}/{g3}"
        )

    lines.extend(["", "--- 2. SPECTRAL CLUSTER PURITY & BLIND B3 U+PxS FACTORIZATION (seed = 42) ---"])
    for r in results:
        oi = r.get("opt_info") or {}
        pur = oi.get("spectral_cluster_purity")
        bf = r.get("blind_factorization")
        if pur:
            pu = pur.get("U", {})
            pp = pur.get("P", {})
            ps = pur.get("S", {})
            bf_s = ""
            if bf and "eval_vs_naibbe_u_prec" in bf:
                bf_s = f" | B3_EM(U_p={bf['eval_vs_naibbe_u_prec']:.3f}, U_r={bf['eval_vs_naibbe_u_rec']:.3f}, PS={bf['eval_vs_naibbe_ps_exact_acc']:.3f})"
            lines.append(
                f"  {r['mode']:<7} N={r['scale']:>5} {r['scheme']:<28} | V_cl={oi.get('v_clusters')} | "
                f"overall_pur={pur['overall_weighted_purity']:.3f} "
                f"(U={pu.get('weighted_purity')}/NMI={pu.get('nmi')}, "
                f"P={pp.get('weighted_purity')}/NMI={pp.get('nmi')}, "
                f"S={ps.get('weighted_purity')}/NMI={ps.get('nmi')}) | "
                f"swaps={oi.get('pt_swaps_accepted_s1')}/{oi.get('pt_swaps_accepted_s2')}{bf_s}"
            )

    payload = {
        "stage": "smoke_step_2_1",
        "seed": SEED_SMOKE,
        "runtime_sec": total_sec,
        "parity": parity,
        "n_large_info": n_large_info,
        "mode_b_kwargs": mode_b_kwargs,
        "mode_a_kwargs": mode_a_kwargs,
        "results": results,
    }
    return payload, "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Stage 2: Multi-Seed Qualification Gate (10 Pos + 30 Neg Clopper-Pearson)
# ---------------------------------------------------------------------------
def run_full_qualification_gate(
    *,
    active_modes: tuple[str, ...] = ("ModeA_mdl_v4", "B2b_v4", "B3_v4"),
    early_blocked_modes: dict[str, str] | None = None,
    mode_b_kwargs: dict[str, Any] | None = None,
    mode_a_kwargs: dict[str, Any] | None = None,
    pos_seeds: tuple[int, ...] = SEEDS_POS_10,
    neg_seeds: tuple[int, ...] = SEEDS_NEG_30,
    max_workers: int = 10,
) -> tuple[dict[str, Any], str, pl.DataFrame]:
    t0 = time.perf_counter()
    parity = verify_numba_kernel_parity(seed=SEED_SMOKE)
    # Warm up PT-SA & fast null kernels once in parent so disk-cache (.nbc/.nbi) is hot across all workers
    from experiments.hunter_sprints.sprint2_fast_e5.solver_v4_turbo import (
        _eval_perm_key_bpc_njit,
        _eval_token_shuffle_bpc_njit,
        _eval_viterbi_perm_null_njit,
        _run_pt_sa_4chain_ns_njit,
        build_csr_from_dense,
    )
    _tiny_C = np.eye(6, dtype=np.float64) + 1.0
    _tcsr = build_csr_from_dense(_tiny_C)
    _run_pt_sa_4chain_ns_njit(
        *_tcsr, np.diag(_tiny_C).copy(), np.full(6, 5.0), np.array([0, 0, 1, 1, 2, 2], dtype=np.int32), 3,
        np.zeros(6), np.zeros(6), np.full((23, 23), -3.0), np.zeros(23), np.zeros(23), np.full(23, 1.0 / 23.0),
        np.zeros((4, 6), dtype=np.int32), np.arange(6, dtype=np.int32), np.linspace(1 / 6, 1.0, 6),
        np.array([0.1, 0.3, 1.0, 3.0]), 20, 10, 0.9, np.uint64(42), 0.25,
    )
    _eval_perm_key_bpc_njit(
        np.zeros(4, dtype=np.int32), np.zeros(4, dtype=np.int32), np.zeros(4, dtype=np.int32), np.zeros(4, dtype=np.int32),
        np.arange(24, dtype=np.int32)[None, :], np.zeros((24, 24, 24, 24), dtype=np.float32),
    )
    _eval_token_shuffle_bpc_njit(
        np.zeros(4, dtype=np.int32), np.array([0, 2, 4], dtype=np.int32), np.array([0, 2], dtype=np.int32),
        np.zeros((24, 24, 24, 24), dtype=np.float32), 2, np.uint64(42),
    )
    _eval_viterbi_perm_null_njit(
        np.zeros(4, dtype=np.int32), np.array([0, 4], dtype=np.int32), np.arange(23, dtype=np.int32)[None, :],
        np.full((2, 23), -1, dtype=np.int32), np.full(2, -1e30), np.zeros(2, dtype=np.uint8), 4, -10.0, 4,
    )
    n_large_info = compute_zero_loop_n_large(pos_seeds)
    n_large = int(n_large_info["n_large"])

    lms = load_all_sprint2_lms()
    lm_names = list(lms.keys())
    neg_schemes = ("S4_cardan_slot_table", "S6_markov_affix_drift", "Sloane_MS3188")

    jobs: list[dict[str, Any]] = []

    def _add_many(mode: str, scale: int, lm_name: str, scheme: str, seeds: Sequence[int]) -> None:
        if mode not in active_modes:
            return
        for s in seeds:
            keep = (int(s) == int(seeds[0])) and (
                (scheme.startswith("S1") or scheme.startswith("S2") or scheme.startswith("S3"))
                or (scheme in neg_schemes and lm_name == "latin_celsus_v" and scale in (6000, n_large, 4079))
            )
            jobs.append({
                "mode": mode,
                "scale": int(scale),
                "lm_name": lm_name,
                "scheme": scheme,
                "seed": int(s),
                "n_null": N_NULL_EVAL,
                "keep_samples": keep,
                "eval_purity": (int(s) == int(seeds[0]) and scheme.startswith("S3") and mode in ("B2b_v4", "B3_v4")),
                "mode_b_kwargs": mode_b_kwargs,
                "mode_a_kwargs": mode_a_kwargs,
            })

    # 1. ModeA_mdl_v4 jobs
    if "ModeA_mdl_v4" in active_modes:
        for sc in (6000, 1200):
            _add_many("ModeA_mdl_v4", sc, "latin_celsus_v", "S1_monoalphabetic", pos_seeds)
            _add_many("ModeA_mdl_v4", sc, "latin_celsus_v", "S2_verbose_homophonic", pos_seeds)
            _add_many("ModeA_mdl_v4", sc, "latin_abbrev_cons", "S2_latin_abbrev_cons", pos_seeds)
            _add_many("ModeA_mdl_v4", sc, "latin_celsus_v", "S3_naibbe_2025_official", pos_seeds)
            for lmn in lm_names:
                _add_many("ModeA_mdl_v4", sc, lmn, "S4_cardan_slot_table", neg_seeds)
                _add_many("ModeA_mdl_v4", sc, lmn, "S6_markov_affix_drift", neg_seeds)
        for lmn in lm_names:
            _add_many("ModeA_mdl_v4", 4079, lmn, "Sloane_MS3188", neg_seeds)

    # 2. B2b_v4 & B3_v4 jobs
    for mv in ("B2b_v4", "B3_v4"):
        if mv not in active_modes:
            continue
        for sc in (6000, n_large):
            _add_many(mv, sc, "latin_celsus_v", "S3_naibbe_2025_official", pos_seeds)
            _add_many(mv, sc, "it14_tail", "S3_naibbe_2025_official_it14", pos_seeds)
            _add_many(mv, sc, "latin_abbrev_cons", "S3_latin_abbrev_cons", pos_seeds)
            for lmn in lm_names:
                _add_many(mv, sc, lmn, "S4_cardan_slot_table", neg_seeds)
                _add_many(mv, sc, lmn, "S6_markov_affix_drift", neg_seeds)
        for lmn in lm_names:
            _add_many(mv, 4079, lmn, "Sloane_MS3188", neg_seeds)

    workers = min(max_workers, max(1, (os.cpu_count() or 2) - 2))
    print(
        f"[Step 2.2] Launching {len(jobs)} qualification runs across {workers} workers "
        f"(active_modes={active_modes}, LMs={lm_names}, N_large={n_large})...",
        flush=True,
    )

    results: list[dict[str, Any]] = []
    if workers > 1 and jobs:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
            for idx, r in enumerate(ex.map(_worker_run_job, jobs, chunksize=2), start=1):
                results.append(r)
                if idx % 100 == 0 or idx == len(jobs):
                    el = time.perf_counter() - t0
                    rate = idx / max(1e-6, el)
                    eta = (len(jobs) - idx) / max(1e-6, rate)
                    print(f"  [Step 2.2] Completed {idx}/{len(jobs)} ({el:.1f}s elapsed, ETA ~{eta:.0f}s)", flush=True)
    else:
        _init_worker()
        for j in jobs:
            results.append(_worker_run_job(j))

    # Zero-leakage check on all It14 runs
    max_it14_consumed = 0
    for r in results:
        if r["scheme"] == "S3_naibbe_2025_official_it14" and r.get("max_token_index_consumed") is not None:
            max_it14_consumed = max(max_it14_consumed, int(r["max_token_index_consumed"]))
    assert max_it14_consumed < IT14_TAIL_START, f"It14 leakage: {max_it14_consumed} >= {IT14_TAIL_START}"

    # Build Polars DataFrame for reproducible columnar aggregation (scientific validation with ddof=1)
    flat_rows: list[dict[str, Any]] = []
    reference_samples: dict[str, list[dict[str, str]]] = {}
    purity_summaries: dict[str, Any] = {}
    grouped: dict[tuple[str, int, str, str], list[dict[str, Any]]] = defaultdict(list)

    for r in results:
        ev = r["eval"]
        key = f"{r['mode']}|N{r['scale']}|{r['lm_name']}|{r['scheme']}"
        is_neg = r["scheme"] in neg_schemes
        rec_ok = (not is_neg) and _is_positive_recovery(ev, mode=r["mode"])
        fp_prim = is_neg and bool(ev["passes_primary_detection_gate"])
        fp_3m = is_neg and bool(ev["passes_guard_c_3metric"])
        grouped[(r["mode"], int(r["scale"]), r["lm_name"], r["scheme"])].append(r)

        if "first5_heldout_samples" in ev and ev["first5_heldout_samples"]:
            reference_samples[key] = ev["first5_heldout_samples"]
        oi = r.get("opt_info") or {}
        if oi.get("spectral_cluster_purity"):
            purity_summaries[key] = oi["spectral_cluster_purity"]

        def _clean(v: Any) -> float | None:
            try:
                fv = float(v)
                return fv if math.isfinite(fv) else None
            except (TypeError, ValueError):
                return None

        flat_rows.append({
            "cell_key": key,
            "mode": str(r["mode"]),
            "scale": int(r["scale"]),
            "lm_name": str(r["lm_name"]),
            "scheme": str(r["scheme"]),
            "is_negative": bool(is_neg),
            "seed": int(r["seed"]),
            "runtime_sec": float(r["runtime_sec"]),
            "parse_cov_test": float(r["parse_coverage_test"]),
            "n_distinct_letters": int(ev["n_distinct_letters_used"]),
            "n_decoded_ge4": int(ev["n_decoded_tokens_ge4"]),
            "uniq_valid_ge4": int(ev["uniq_valid_ge4_types"]),
            "len_ratio": _clean(ev["len_ratio"]),
            "gt_char_acc": _clean(ev["gt_char_acc"]),
            "gt_bigram_f1": _clean(ev["gt_bigram_f1"]),
            "heldout_4g_bpc": _clean(ev["heldout_4g_bpc"]),
            "dKey": _clean(ev["delta_bpc_vs_perm_key"]),
            "Z_dKey": _clean(ev["delta_bpc_perm_z"]),
            "dShf": _clean(ev["delta_bpc_cross_boundary_vs_shuffle"]),
            "Z_dShf": _clean(ev["delta_bpc_shuffle_z"]),
            "char_cov_ge4": _clean(ev["char_cov_ge4"]),
            "Z_hit4": _clean(ev["hit_rate_z_vs_perm_key"]),
            "longest_phrase_words": int(ev["longest_valid_phrase_words"]),
            "pos_recovered": bool(rec_ok),
            "fp_primary": bool(fp_prim),
            "fp_3metric": bool(fp_3m),
        })

    df_runs = pl.DataFrame(flat_rows)
    df_agg = (
        df_runs.group_by(["cell_key", "mode", "scale", "lm_name", "scheme", "is_negative"])
        .agg(
            pl.len().alias("n_seeds"),
            pl.col("runtime_sec").mean().alias("runtime_sec_mean"),
            pl.col("parse_cov_test").mean().alias("parse_cov_test_mean"),
            pl.col("n_distinct_letters").mean().alias("n_distinct_letters_mean"),
            pl.col("len_ratio").mean().alias("len_ratio_mean"),
            pl.col("gt_char_acc").mean().alias("gt_char_acc_mean"),
            pl.col("gt_char_acc").std(ddof=1).alias("gt_char_acc_sd"),
            pl.col("gt_char_acc").max().alias("gt_char_acc_max"),
            pl.col("gt_bigram_f1").mean().alias("gt_bigram_f1_mean"),
            pl.col("dKey").mean().alias("dKey_mean"),
            pl.col("dKey").std(ddof=1).alias("dKey_sd"),
            pl.col("dKey").max().alias("dKey_max"),
            pl.col("Z_dKey").mean().alias("Z_dKey_mean"),
            pl.col("dShf").mean().alias("dShf_mean"),
            pl.col("dShf").std(ddof=1).alias("dShf_sd"),
            pl.col("dShf").max().alias("dShf_max"),
            pl.col("Z_dShf").mean().alias("Z_dShf_mean"),
            pl.col("char_cov_ge4").mean().alias("char_cov_ge4_mean"),
            pl.col("char_cov_ge4").std(ddof=1).alias("char_cov_ge4_sd"),
            pl.col("char_cov_ge4").max().alias("char_cov_ge4_max"),
            pl.col("Z_hit4").mean().alias("Z_hit4_mean"),
            pl.col("pos_recovered").sum().alias("recovery_count"),
            pl.col("fp_primary").sum().alias("fp_count"),
            pl.col("fp_3metric").sum().alias("fp_3metric_count"),
        )
        .sort(["mode", "scale", "lm_name", "scheme"])
    )

    summary_table: dict[str, dict[str, Any]] = {}
    for row in df_agg.to_dicts():
        key = row["cell_key"]
        n_s = int(row["n_seeds"])
        is_neg = bool(row["is_negative"])
        fp_c = int(row["fp_count"])
        fp_3 = int(row["fp_3metric_count"])
        rec_c = int(row["recovery_count"])
        entry: dict[str, Any] = dict(row)
        if is_neg:
            entry["recovery_power"] = None
            entry["fp_rate"] = float(fp_c / n_s)
            entry["fp_1s_up95"] = exact_clopper_pearson_1s_up95(fp_c, n_s)
            entry["fp_3metric_1s_up95"] = exact_clopper_pearson_1s_up95(fp_3, n_s)
            # Persist per-seed arrays for exact Voynich MWU / ceiling comparisons in Phase 2
            runs_sorted = sorted(grouped[(row["mode"], int(row["scale"]), row["lm_name"], row["scheme"])], key=lambda x: x["seed"])
            entry["seed_values"] = {
                "dKey": [r["eval"]["delta_bpc_vs_perm_key"] for r in runs_sorted],
                "dShf": [r["eval"]["delta_bpc_cross_boundary_vs_shuffle"] for r in runs_sorted],
                "char_cov_ge4": [r["eval"]["char_cov_ge4"] for r in runs_sorted],
                "Z_dKey": [r["eval"]["delta_bpc_perm_z"] for r in runs_sorted],
                "Z_dShf": [r["eval"]["delta_bpc_shuffle_z"] for r in runs_sorted],
                "Z_hit4": [r["eval"]["hit_rate_z_vs_perm_key"] for r in runs_sorted],
            }
        else:
            entry["recovery_power"] = float(rec_c / n_s)
            entry["fp_rate"] = None
            entry["fp_1s_up95"] = None
            entry["fp_3metric_1s_up95"] = None
        if key in purity_summaries:
            entry["spectral_cluster_purity"] = purity_summaries[key]
        summary_table[key] = entry

    # Negative-control ceilings per (mode, scale, lm_name) pooling S4@scale + S6@scale + Sloane@4079 (90 runs!)
    neg_ceilings: dict[str, dict[str, Any]] = {}
    for mode in active_modes:
        scales_m = (6000, 1200) if mode == "ModeA_mdl_v4" else (6000, n_large)
        for sc in scales_m:
            for lmn in lm_names:
                dk_all, ds_all, cov_all = [], [], []
                per_neg = {}
                for nsch in neg_schemes:
                    n_sc = 4079 if nsch == "Sloane_MS3188" else sc
                    en = summary_table[f"{mode}|N{n_sc}|{lmn}|{nsch}"]
                    sv = en["seed_values"]
                    dk_all.extend([v for v in sv["dKey"] if v is not None and math.isfinite(v)])
                    ds_all.extend([v for v in sv["dShf"] if v is not None and math.isfinite(v)])
                    cov_all.extend([v for v in sv["char_cov_ge4"] if v is not None and math.isfinite(v)])
                    per_neg[nsch] = {
                        "scale": n_sc,
                        "fp_count": int(en["fp_count"]),
                        "fp_1s_up95": float(en["fp_1s_up95"]),
                        "dKey_max": en["dKey_max"],
                        "dShf_max": en["dShf_max"],
                        "char_cov_ge4_max": en["char_cov_ge4_max"],
                    }
                neg_ceilings[f"{mode}|N{sc}|{lmn}"] = {
                    "dKey_max": float(max(dk_all)) if dk_all else float("nan"),
                    "dShf_max": float(max(ds_all)) if ds_all else float("nan"),
                    "char_cov_ge4_max": float(max(cov_all)) if cov_all else float("nan"),
                    "total_fp_across_90_runs": sum(per_neg[x]["fp_count"] for x in neg_schemes),
                    "max_cell_1s_up95": max(per_neg[x]["fp_1s_up95"] for x in neg_schemes),
                    "per_negative": per_neg,
                }

    # Hard Mode Qualification Rule (zero goalpost-moving!)
    mode_gate: dict[str, Any] = {}
    qualified_modes: list[str] = []
    blocked_modes: list[str] = []
    early_blocked = dict(early_blocked_modes or {})

    for mode in ("ModeA_mdl_v4", "B2b_v4", "B3_v4"):
        if mode in early_blocked:
            mode_gate[mode] = {
                "qualified": False,
                "qualified_for_bifolios_1200": False,
                "status": "GATE_BLOCKED_UNVERIFIED_POWER",
                "reason": early_blocked[mode],
            }
            blocked_modes.append(mode)
            continue
        if mode not in active_modes:
            continue

        neg_cells_m = [en for en in summary_table.values() if en["mode"] == mode and en["is_negative"]]
        tot_fp = sum(int(en["fp_count"]) for en in neg_cells_m)
        tot_neg_runs = sum(int(en["n_seeds"]) for en in neg_cells_m)
        max_up95 = max(float(en["fp_1s_up95"]) for en in neg_cells_m)
        neg_ok = (tot_fp == 0) and (max_up95 <= FP_UPPER95_GATE)

        if mode == "ModeA_mdl_v4":
            p_s1_6k = summary_table[f"{mode}|N6000|latin_celsus_v|S1_monoalphabetic"]["recovery_power"]
            p_s2_6k = summary_table[f"{mode}|N6000|latin_celsus_v|S2_verbose_homophonic"]["recovery_power"]
            p_s2_abb_6k = summary_table[f"{mode}|N6000|latin_abbrev_cons|S2_latin_abbrev_cons"]["recovery_power"]
            p_s2_12 = summary_table[f"{mode}|N1200|latin_celsus_v|S2_verbose_homophonic"]["recovery_power"]
            p_s2_abb_12 = summary_table[f"{mode}|N1200|latin_abbrev_cons|S2_latin_abbrev_cons"]["recovery_power"]
            pos_ok = (p_s2_6k > POS_POWER_GATE) and (p_s1_6k > POS_POWER_GATE)
            bif_ok = pos_ok and neg_ok and (p_s2_12 > POS_POWER_GATE)
            ok = bool(pos_ok and neg_ok)
            mode_gate[mode] = {
                "target_cipher_class": "S1/S2 verbose homophonic",
                "power_S1_N6000": p_s1_6k,
                "power_S2_Lat_N6000": p_s2_6k,
                "power_S2_Abbrev_N6000": p_s2_abb_6k,
                "power_S2_Lat_N1200": p_s2_12,
                "power_S2_Abbrev_N1200": p_s2_abb_12,
                "total_fp_count": int(tot_fp),
                "total_neg_runs": int(tot_neg_runs),
                "max_neg_cell_1s_up95": float(max_up95),
                "pooled_fp_1s_up95": exact_clopper_pearson_1s_up95(tot_fp, tot_neg_runs),
                "qualified": ok,
                "qualified_for_bifolios_1200": bool(bif_ok),
                "status": "QUALIFIED_FOR_VOYNICH_STRIKE" if ok else "GATE_BLOCKED_UNVERIFIED_POWER",
            }
        else:
            p_lat_lg = summary_table[f"{mode}|N{n_large}|latin_celsus_v|S3_naibbe_2025_official"]["recovery_power"]
            p_it_lg = summary_table[f"{mode}|N{n_large}|it14_tail|S3_naibbe_2025_official_it14"]["recovery_power"]
            p_abb_lg = summary_table[f"{mode}|N{n_large}|latin_abbrev_cons|S3_latin_abbrev_cons"]["recovery_power"]
            p_lat_6k = summary_table[f"{mode}|N6000|latin_celsus_v|S3_naibbe_2025_official"]["recovery_power"]
            p_it_6k = summary_table[f"{mode}|N6000|it14_tail|S3_naibbe_2025_official_it14"]["recovery_power"]
            p_abb_6k = summary_table[f"{mode}|N6000|latin_abbrev_cons|S3_latin_abbrev_cons"]["recovery_power"]
            # Hard requirement: power > 0.50 on BOTH S3_pliny AND S3_it14 at N_large AND 0/30 FP on EACH negative!
            pos_ok = (p_lat_lg > POS_POWER_GATE) and (p_it_lg > POS_POWER_GATE)
            ok = bool(pos_ok and neg_ok)
            mode_gate[mode] = {
                "target_cipher_class": "S3 Naibbe unknown tables (Pliny + It14)",
                "power_S3_Lat_Nlarge": p_lat_lg,
                "power_S3_It14_Nlarge": p_it_lg,
                "power_S3_Abbrev_Nlarge": p_abb_lg,
                "power_S3_Lat_N6000": p_lat_6k,
                "power_S3_It14_N6000": p_it_6k,
                "power_S3_Abbrev_N6000": p_abb_6k,
                "total_fp_count": int(tot_fp),
                "total_neg_runs": int(tot_neg_runs),
                "max_neg_cell_1s_up95": float(max_up95),
                "pooled_fp_1s_up95": exact_clopper_pearson_1s_up95(tot_fp, tot_neg_runs),
                "qualified": ok,
                "qualified_for_bifolios_1200": False,
                "status": "QUALIFIED_FOR_VOYNICH_STRIKE" if ok else "GATE_BLOCKED_UNVERIFIED_POWER",
            }
        if ok:
            qualified_modes.append(mode)
        else:
            blocked_modes.append(mode)

    total_sec = round(time.perf_counter() - t0, 2)
    payload = {
        "stage": "full_qualification_step_2_2",
        "config": {
            "active_modes": list(active_modes),
            "pos_seeds": list(pos_seeds),
            "neg_seeds": list(neg_seeds),
            "n_large": int(n_large),
            "n_null": int(N_NULL_EVAL),
            "active_lms": lm_names,
            "mode_b_kwargs": mode_b_kwargs,
            "mode_a_kwargs": mode_a_kwargs,
            "total_jobs": len(jobs),
            "total_runtime_sec": total_sec,
        },
        "parity": parity,
        "zero_leakage_provenance": {
            **n_large_info,
            "max_it14_token_index_consumed_full": int(max_it14_consumed),
            "lms": {
                k: {
                    "language": v.language,
                    "source_sha256": v.source_sha256,
                    "n_tokens": int(v.n_tokens),
                    "n_chars": int(v.n_chars),
                    "mean_len": round(v.n_chars / max(1, v.n_tokens), 3),
                    "lex_ge4_size": int(len(v.lex_ge4)),
                    "token_range_note": v.token_range_note,
                }
                for k, v in lms.items()
            },
        },
        "mode_qualification_gate": mode_gate,
        "qualified_modes": qualified_modes,
        "blocked_modes": blocked_modes,
        "negative_control_ceilings": neg_ceilings,
        "summary_table": summary_table,
        "reference_first5_samples": reference_samples,
    }

    # Format clean audit-grade stdout log (zero forbidden p=0.0000 strings)
    out: list[str] = [
        "==========================================================================================================================================",
        "HUNTER SPRINT 2 (FAST E5 TURBO) — STEP 2.2: MULTI-SEED QUALIFICATION GATE (10-SEED POS + 30-SEED NEG CLOPPER-PEARSON)",
        f"Pos Seeds: {pos_seeds[0]}..{pos_seeds[-1]} ({len(pos_seeds)}) | Neg Seeds: {neg_seeds[0]}..{neg_seeds[-1]} ({len(neg_seeds)}) | "
        f"N_large: {n_large} | LMs: {lm_names}",
        f"Total Runs: {len(jobs)} | Runtime: {total_sec:.1f}s | Parity PASS (<1e-9): {parity['all_parity_checks_pass']}",
        "==========================================================================================================================================",
        "",
        "--- 1. MODE QUALIFICATION GATE (Pos Power > 0.50 AND 0/30 FP, exact 1s_Up95 <= 0.095 < 0.10 on EACH neg x 4 LMs) ---",
    ]
    for mode, g in mode_gate.items():
        if "reason" in g:
            out.append(f"  {mode:<13} | {g['status']} | reason={g['reason']}")
        elif mode == "ModeA_mdl_v4":
            out.append(
                f"  {mode:<13} | S1@6k={g['power_S1_N6000']:.2f} S2@6k={g['power_S2_Lat_N6000']:.2f} "
                f"S2_abb@6k={g['power_S2_Abbrev_N6000']:.2f} S2@1.2k={g['power_S2_Lat_N1200']:.2f} | "
                f"FP={g['total_fp_count']}/{g['total_neg_runs']} (max_cell_1s_Up95={g['max_neg_cell_1s_up95']:.4f}) | "
                f"bifolios_1200={g['qualified_for_bifolios_1200']} | {g['status']}"
            )
        else:
            out.append(
                f"  {mode:<13} | S3_Lat@{n_large}={g['power_S3_Lat_Nlarge']:.2f} S3_It14@{n_large}={g['power_S3_It14_Nlarge']:.2f} "
                f"S3_Abb@{n_large}={g['power_S3_Abbrev_Nlarge']:.2f} (Lat@6k={g['power_S3_Lat_N6000']:.2f}, It14@6k={g['power_S3_It14_N6000']:.2f}) | "
                f"FP={g['total_fp_count']}/{g['total_neg_runs']} (max_cell_1s_Up95={g['max_neg_cell_1s_up95']:.4f}) | {g['status']}"
            )
    out.append(f"  QUALIFIED: {qualified_modes} | BLOCKED: {blocked_modes}")

    out.extend([
        "",
        "--- 2. POSITIVE POWER SUMMARY (10-SEED MEAN +/- SD) ---",
        f"  {'Mode':<12} | {'N':>5} | {'LM':<17} | {'Scheme':<28} | {'chAcc (max)':<14} | {'bgF1':>5} | {'dKey':>6} | {'dShf':>6} | {'cov4':>5} | {'Power'}",
        "  " + "-" * 130,
    ])
    for key, en in sorted(summary_table.items()):
        if en["is_negative"]:
            continue
        ca_s = f"{_fmt_f(en['gt_char_acc_mean'], '.3f')} ({_fmt_f(en['gt_char_acc_max'], '.3f')})"
        out.append(
            f"  {en['mode']:<12} | {en['scale']:>5} | {en['lm_name']:<17} | {en['scheme']:<28} | "
            f"{ca_s:<14} | {_fmt_f(en['gt_bigram_f1_mean'], '.3f', '  NA'):>5} | "
            f"{_fmt_f(en['dKey_mean'], '+6.2f', '   NA')} | {_fmt_f(en['dShf_mean'], '+6.2f', '   NA')} | "
            f"{_fmt_f(en['char_cov_ge4_mean'], '5.3f', '   NA')} | {en['recovery_count']:>2}/{en['n_seeds']} ({en['recovery_power']:.2f})"
        )

    out.extend([
        "",
        "--- 3. NEGATIVE ANTI-HALLUCINATION GATE (30 SEEDS EACH x 4 LMs; EXACT 1-SIDED 95% CLOPPER-PEARSON 1s_Up95) ---",
        f"  {'Mode':<12} | {'N':>5} | {'LM':<17} | {'Neg Scheme':<22} | {'FP':>5} | {'1s_Up95':>7} | {'FP_3M':>5} | {'dKey_max':>8} | {'dShf_max':>8} | {'cov4_max':>8}",
        "  " + "-" * 124,
    ])
    for key, en in sorted(summary_table.items()):
        if not en["is_negative"]:
            continue
        out.append(
            f"  {en['mode']:<12} | {en['scale']:>5} | {en['lm_name']:<17} | {en['scheme']:<22} | "
            f"{en['fp_count']:>2}/{en['n_seeds']:<2} | {en['fp_1s_up95']:7.4f} | {en['fp_3metric_count']:>2}/{en['n_seeds']:<2} | "
            f"{_fmt_f(en['dKey_max'], '+8.2f', '      NA')} | {_fmt_f(en['dShf_max'], '+8.2f', '      NA')} | "
            f"{_fmt_f(en['char_cov_ge4_max'], '8.3f', '      NA')}"
        )

    return payload, "\n".join(out) + "\n", df_runs


def main() -> None:
    parser = argparse.ArgumentParser(description="Hunter Sprint 2 — Two-Stage Fast Calibration Gate")
    parser.add_argument("--stage", choices=("smoke", "full"), required=True)
    parser.add_argument("--modes", type=str, default="ModeA_mdl_v4,B2b_v4,B3_v4")
    parser.add_argument("--early-blocked", type=str, default="")
    parser.add_argument("--k-cluster", type=int, default=28)
    parser.add_argument("--lam-uni", type=float, default=0.90)
    parser.add_argument("--n-pt-groups", type=int, default=16)
    parser.add_argument("--stage1-steps", type=int, default=30000)
    parser.add_argument("--stage2-steps", type=int, default=50000)
    parser.add_argument("--temps-s1", type=str, default="0.30,1.10,4.00,14.00")
    parser.add_argument("--temps-s2", type=str, default="0.08,0.28,1.00,3.50")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--tag", type=str, default="")
    args = parser.parse_args()

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    modes = tuple(m.strip() for m in args.modes.split(",") if m.strip())
    t1 = tuple(float(x) for x in args.temps_s1.split(","))
    t2 = tuple(float(x) for x in args.temps_s2.split(","))
    assert len(t1) == 4 and len(t2) == 4
    mode_b_kw = {
        "k_cluster": int(args.k_cluster),
        "lam_uni": float(args.lam_uni),
        "n_pt_groups": int(args.n_pt_groups),
        "stage1_steps": int(args.stage1_steps),
        "stage2_steps": int(args.stage2_steps),
        "temps_stage1": t1,
        "temps_stage2": t2,
        "top_k_polish": 12,
    }
    sfx = f"_{args.tag}" if args.tag else ""

    if args.stage == "smoke":
        payload, txt = run_smoke_gate(mode_b_kwargs=mode_b_kw, modes_filter=modes, max_workers=args.workers)
        (LOGS_DIR / f"cal_sprint2_smoke{sfx}.txt").write_text(txt, encoding="utf-8")
        (LOGS_DIR / f"cal_sprint2_smoke{sfx}.json").write_text(
            json.dumps(_sanitize_json(payload), indent=2) + "\n", encoding="utf-8"
        )
        print(txt)
    else:
        early_blocked_map: dict[str, str] = {}
        if args.early_blocked:
            for item in args.early_blocked.split(";"):
                if ":" in item:
                    mk, mr = item.split(":", 1)
                    early_blocked_map[mk.strip()] = mr.strip()
        payload, txt, df_runs = run_full_qualification_gate(
            active_modes=modes,
            early_blocked_modes=early_blocked_map,
            mode_b_kwargs=mode_b_kw,
            max_workers=args.workers,
        )
        (LOGS_DIR / f"cal_sprint2_full{sfx}.txt").write_text(txt, encoding="utf-8")
        (LOGS_DIR / f"cal_sprint2_full{sfx}.json").write_text(
            json.dumps(_sanitize_json(payload), indent=2) + "\n", encoding="utf-8"
        )
        df_runs.write_parquet(LOGS_DIR / f"cal_sprint2_runs{sfx}.parquet")
        print(txt)


if __name__ == "__main__":
    main()
