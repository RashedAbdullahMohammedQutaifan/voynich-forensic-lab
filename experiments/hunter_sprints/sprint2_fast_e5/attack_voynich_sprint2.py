"""Phase 2 — Blind Full-Scale Voynich Strike (`attack_voynich_sprint2.py`, Hunter Sprint 2).

Hard Runtime Barrier:
  Reads `logs/cal_sprint2_full.json` and runs ONLY modes that passed the Phase 1 Hard
  Qualification Gate (`power > 0.50` on target cipher class AND `0/30` FP, exact 1-sided
  95% Clopper-Pearson `1s_Up95 <= 0.095 < 0.10`, on EACH of `S4`, `S6`, and `Sloane MS 3188`
  across all 4 historical LMs).

Targets (strictly `80/20` contiguous intact-line held-out split, × 4 Historical LMs):
  1. Full Currier B (`ZL3b 23,270` & `v101 24,727`) and Full Currier A (`ZL3b 11,294` & `v101 11,540`)
  2. Single-Scribe Currier Slices: `H2_B`, `H3_B`, `H1_A` in BOTH `ZL3b-n` and `v101`
  3. Largest Homogeneous Bifolios (`QT_B6`, `QM_B2`, `QT_B1`) ONLY for modes qualified with
     `power > 0.50` at `N = 1,200`.
  - Alphabet-agnostic modes (`ModeA_mdl_v4`, `B3_v4`) run natively on BOTH `ZL3b-n` and `v101`.
  - EVA-table-bound mode (`B2b_v4`) runs on `ZL3b-n`.

Seeding:
  - Pass 1: `seed = 42` primary on every target cell.
  - Pass 2: Automatic `5`-seed replication (`seeds = 42..46`) on any cell clearing
    `Z_dShf >= 2.5` OR `char_cov_ge4 >= 0.08` (or clearing the Mode A word-mode gate).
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
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

from experiments.e4_cryptanalysis.controls_e4 import LabeledCorpus
from experiments.e4_cryptanalysis.solver_v3 import get_dense_kn4
from experiments.hunter_sprints.sprint2_fast_e5 import (
    CHAR_COV_GE4_GATE,
    LOGS_DIR,
    N_NULL_EVAL,
    SEED_SMOKE,
    SEEDS_VOY_FOLLOWUP,
    VOY_FOLLOWUP_CHAR_COV,
    VOY_FOLLOWUP_Z_DSHF,
    VOYNICH_Q_GATE,
    Z_GATE,
)
from experiments.hunter_sprints.sprint2_fast_e5.controls_sprint2 import (
    load_all_sprint2_lms,
    load_sprint2_voynich_units,
)
from experiments.hunter_sprints.sprint2_fast_e5.solver_v4_turbo import (
    get_trie_viterbi_lm,
    run_solver_v4_on_corpus,
)
from voynich_lab.ledger import format_exact_p

_W_LMS: dict[str, Any] = {}
_W_UNITS: dict[str, LabeledCorpus] = {}


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["NUMBA_NUM_THREADS"] = "1"
    global _W_LMS, _W_UNITS
    _W_LMS = load_all_sprint2_lms()
    for lm in _W_LMS.values():
        get_dense_kn4(lm, word_mode=True)
        get_dense_kn4(lm, word_mode=False)
        get_trie_viterbi_lm(lm)
    _W_UNITS = {**load_sprint2_voynich_units("ZL3b"), **load_sprint2_voynich_units("v101")}


def _worker_run_voy(job: dict[str, Any]) -> dict[str, Any]:
    mode = str(job["mode"])
    uid = str(job["unit_id"])
    lm_name = str(job["lm_name"])
    seed = int(job["seed"])
    keep_samples = bool(job["keep_samples"])
    mode_b_kw = job.get("mode_b_kwargs")
    mode_a_kw = job.get("mode_a_kwargs")

    corp = _W_UNITS[uid]
    lm = _W_LMS[lm_name]
    res = run_solver_v4_on_corpus(
        corp, lm, mode=mode, seed=seed, n_null=N_NULL_EVAL,
        mode_b_kwargs=mode_b_kw, mode_a_kwargs=mode_a_kw,
    )
    res["unit_id"] = uid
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


def _compare_vs_neg_pool(voy_vals: list[float], neg_vals: list[float]) -> dict[str, Any]:
    vv = [float(x) for x in voy_vals if x is not None and math.isfinite(float(x))]
    nv = [float(x) for x in neg_vals if x is not None and math.isfinite(float(x))]
    if not vv or len(nv) < 3:
        return {
            "voy_mean": float("nan"),
            "voy_sd": float("nan"),
            "voy_max": float("nan"),
            "neg_mean": float("nan"),
            "neg_sd": float("nan"),
            "neg_max": float("nan"),
            "z_vs_neg": float("nan"),
            "beats_neg_max": False,
            "emp_p_greater": 1.0,
            "emp_p_str": "p = 1.0000",
        }
    va = np.asarray(vv, dtype=np.float64)
    na = np.asarray(nv, dtype=np.float64)
    vm = float(np.mean(va))
    vsd = float(np.std(va, ddof=1)) if len(va) >= 2 else 0.0
    vmax = float(np.max(va))
    nm = float(np.mean(na))
    nsd = max(1e-4, float(np.std(na, ddof=1)))
    nmax = float(np.max(na))
    z = (vm - nm) / nsd

    # Exact empirical rank/MWU p-value (never emits p = 0.0000)
    if len(va) >= 2:
        pv_raw = float(mannwhitneyu(va, na, alternative="greater").pvalue)
        pv, ps = format_exact_p(max(0.0, min(1.0, pv_raw)), floor_n=10000)
    else:
        k_ge = int(np.sum(na >= vm - 1e-12))
        pv = float((k_ge + 1) / (len(na) + 1))
        ps = f"p < 1/{len(na) + 1}" if k_ge == 0 else f"p = {pv:.4f}"
    return {
        "voy_mean": vm,
        "voy_sd": vsd,
        "voy_max": vmax,
        "neg_mean": nm,
        "neg_sd": nsd,
        "neg_max": nmax,
        "z_vs_neg": float(z),
        "beats_neg_max": bool(vm > nmax + 1e-12),
        "emp_p_greater": float(pv),
        "emp_p_str": ps,
    }


def _fmt_f(val: Any, fmt: str = "+6.2f", na: str = "    NA") -> str:
    try:
        v = float(val)
        return format(v, fmt) if math.isfinite(v) else na
    except (TypeError, ValueError):
        return na


def run_voynich_strike(
    cal_payload: dict[str, Any],
    *,
    max_workers: int = 10,
) -> tuple[dict[str, Any], str]:
    t0 = time.perf_counter()
    qualified = list(cal_payload["qualified_modes"])
    blocked = list(cal_payload["blocked_modes"])
    mode_gate = cal_payload["mode_qualification_gate"]
    lm_names = list(cal_payload["config"]["active_lms"])
    n_large = int(cal_payload["config"]["n_large"])
    summary_cal = cal_payload["summary_table"]
    mode_b_kw = cal_payload["config"].get("mode_b_kwargs")
    mode_a_kw = cal_payload["config"].get("mode_a_kwargs")
    neg_schemes = ("S4_cardan_slot_table", "S6_markov_affix_drift", "Sloane_MS3188")

    units_zl = load_sprint2_voynich_units("ZL3b")
    units_v1 = load_sprint2_voynich_units("v101")
    all_units = {**units_zl, **units_v1}
    alpha_agnostic = {"ModeA_mdl_v4", "B3_v4"}

    # Build Pass-1 primary (seed = 42) job schedule strictly for QUALIFIED modes
    pass1_jobs: list[dict[str, Any]] = []
    for mode in qualified:
        allow_bifolios = bool(mode_gate[mode].get("qualified_for_bifolios_1200", False))
        pool = all_units if mode in alpha_agnostic else units_zl
        for uid, corp in sorted(pool.items()):
            utype = str(corp.metadata.get("unit_type", ""))
            if utype == "single_bifolio" and not allow_bifolios:
                continue
            for lmn in lm_names:
                pass1_jobs.append({
                    "mode": mode,
                    "unit_id": uid,
                    "lm_name": lmn,
                    "seed": SEED_SMOKE,
                    "keep_samples": True,
                    "mode_b_kwargs": mode_b_kw,
                    "mode_a_kwargs": mode_a_kw,
                })

    workers = min(max_workers, max(1, (os.cpu_count() or 2) - 2))
    print(
        f"[Phase 2] Launching Pass 1 ({len(pass1_jobs)} primary seed=42 Voynich runs; "
        f"qualified={qualified}, blocked={blocked}) across {workers} workers...",
        flush=True,
    )

    all_results: list[dict[str, Any]] = []
    if pass1_jobs:
        if workers > 1 and len(pass1_jobs) > 1:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
                for idx, r in enumerate(ex.map(_worker_run_voy, pass1_jobs), start=1):
                    all_results.append(r)
                    if idx % 20 == 0 or idx == len(pass1_jobs):
                        print(f"  [Phase 2 Pass 1] Completed {idx}/{len(pass1_jobs)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        else:
            _init_worker()
            for j in pass1_jobs:
                all_results.append(_worker_run_voy(j))

    # Pass 2: Automatic 5-seed replication (43..46) on any unit clearing Z_dShf >= 2.5 OR char_cov_ge4 >= 0.08
    followup_cells: list[tuple[str, str, str]] = []
    pass2_jobs: list[dict[str, Any]] = []
    for r in all_results:
        ev = r["eval"]
        z_shf = float(ev.get("delta_bpc_shuffle_z", 0.0) or 0.0)
        cov4 = float(ev.get("char_cov_ge4", 0.0) or 0.0)
        trig = (
            (math.isfinite(z_shf) and z_shf >= VOY_FOLLOWUP_Z_DSHF)
            or (math.isfinite(cov4) and cov4 >= VOY_FOLLOWUP_CHAR_COV)
            or bool(ev.get("passes_primary_detection_gate", False))
        )
        if trig:
            followup_cells.append((r["mode"], r["unit_id"], r["lm_name"]))
            for sd in SEEDS_VOY_FOLLOWUP[1:]:
                pass2_jobs.append({
                    "mode": r["mode"],
                    "unit_id": r["unit_id"],
                    "lm_name": r["lm_name"],
                    "seed": int(sd),
                    "keep_samples": False,
                    "mode_b_kwargs": mode_b_kw,
                    "mode_a_kwargs": mode_a_kw,
                })

    if pass2_jobs:
        print(
            f"[Phase 2] Pass 2: Replicating {len(followup_cells)} elevated cells x 4 extra seeds "
            f"= {len(pass2_jobs)} runs...",
            flush=True,
        )
        if workers > 1 and len(pass2_jobs) > 1:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
                for idx, r in enumerate(ex.map(_worker_run_voy, pass2_jobs), start=1):
                    all_results.append(r)
                    if idx % 20 == 0 or idx == len(pass2_jobs):
                        print(f"  [Phase 2 Pass 2] Completed {idx}/{len(pass2_jobs)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        else:
            _init_worker()
            for j in pass2_jobs:
                all_results.append(_worker_run_voy(j))
    else:
        print("[Phase 2] Pass 2: 0 cells crossed follow-up threshold (Z_dShf >= 2.5 or char_cov_ge4 >= 0.08).", flush=True)

    # Group by (mode, unit_id, lm_name) and evaluate against matching-LM nearest-scale 30-seed negatives
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in all_results:
        grouped[(r["mode"], r["unit_id"], r["lm_name"])].append(r)

    target_results: dict[str, dict[str, Any]] = {}
    first5_samples: dict[str, list[dict[str, str]]] = {}
    p_entries: list[tuple[str, str, float]] = []

    for (mode, uid, lmn), runs in sorted(grouped.items()):
        runs.sort(key=lambda x: x["seed"])
        corp = all_units[uid]
        if mode == "ModeA_mdl_v4":
            cal_scale = 6000 if corp.n_tokens >= 3000 else 1200
        else:
            cal_scale = n_large if corp.n_tokens >= 10000 else 6000

        neg_dk, neg_ds, neg_cov = [], [], []
        per_neg_max: dict[str, dict[str, float]] = {}
        for nsch in neg_schemes:
            n_sc = 4079 if nsch == "Sloane_MS3188" else cal_scale
            en = summary_cal[f"{mode}|N{n_sc}|{lmn}|{nsch}"]
            sv = en["seed_values"]
            neg_dk.extend(sv["dKey"])
            neg_ds.extend(sv["dShf"])
            neg_cov.extend(sv["char_cov_ge4"])
            per_neg_max[nsch] = {
                "dKey_max": float(en["dKey_max"]),
                "dShf_max": float(en["dShf_max"]),
                "char_cov_ge4_max": float(en["char_cov_ge4_max"]),
            }

        evs = [r["eval"] for r in runs]
        cov_tr = float(np.mean([r["parse_coverage_train"] for r in runs]))
        cov_te = float(np.mean([r["parse_coverage_test"] for r in runs]))
        cmp_dk = _compare_vs_neg_pool([e["delta_bpc_vs_perm_key"] for e in evs], neg_dk)
        cmp_ds = _compare_vs_neg_pool([e["delta_bpc_cross_boundary_vs_shuffle"] for e in evs], neg_ds)
        cmp_cov = _compare_vs_neg_pool([e["char_cov_ge4"] for e in evs], neg_cov)

        z_dk_self = float(np.mean([e["delta_bpc_perm_z"] for e in evs]))
        z_ds_self = float(np.mean([e["delta_bpc_shuffle_z"] for e in evs]))
        z_hit_self = float(np.mean([e["hit_rate_z_vs_perm_key"] for e in evs]))
        n_ge4_mean = float(np.mean([e["n_decoded_tokens_ge4"] for e in evs]))
        uniq_ge4_mean = float(np.mean([e["uniq_valid_ge4_types"] for e in evs]))
        len_ratio_mean = float(np.mean([e["len_ratio"] for e in evs]))
        n_let_mean = float(np.mean([e["n_distinct_letters_used"] for e in evs]))
        bpc_mean = float(np.mean([e["heldout_4g_bpc"] for e in evs]))
        phrase_max = int(max(e["longest_valid_phrase_words"] for e in evs))
        n_pass_prim = sum(1 for e in evs if e.get("passes_primary_detection_gate", False))
        n_pass_3m = sum(1 for e in evs if e.get("passes_guard_c_3metric", False))

        key = f"{mode}|{uid}|{lmn}"
        target_results[key] = {
            "mode": mode,
            "unit_id": uid,
            "alphabet": str(corp.metadata.get("alphabet")),
            "unit_type": str(corp.metadata.get("unit_type")),
            "n_tokens": int(corp.n_tokens),
            "cal_scale_used": int(cal_scale),
            "lm_name": lmn,
            "n_seeds": len(runs),
            "replicated_5seeds": len(runs) >= 5,
            "parse_coverage_train": round(cov_tr, 4),
            "parse_coverage_test": round(cov_te, 4),
            "insufficient_parse_coverage": bool(cov_te < 0.05),
            "heldout_4g_bpc_mean": bpc_mean,
            "n_distinct_letters_mean": n_let_mean,
            "n_decoded_ge4_mean": n_ge4_mean,
            "uniq_valid_ge4_mean": uniq_ge4_mean,
            "len_ratio_mean": len_ratio_mean,
            "longest_valid_phrase_max": phrase_max,
            "self_Z_dKey_mean": z_dk_self,
            "self_Z_dShf_mean": z_ds_self,
            "self_Z_hit4_mean": z_hit_self,
            "n_seeds_pass_primary_gate": int(n_pass_prim),
            "n_seeds_pass_guard_c_3metric": int(n_pass_3m),
            "dKey_vs_neg": cmp_dk,
            "dShf_vs_neg": cmp_ds,
            "char_cov_ge4_vs_neg": cmp_cov,
            "per_neg_max": per_neg_max,
            "selected_inventory_seed42": runs[0].get("selected_inventory"),
            "train_test_disjoint_verified": all(r.get("train_test_disjoint_verified", False) for r in runs),
        }
        if math.isfinite(cmp_dk["voy_mean"]):
            p_entries.append((key, "dKey", cmp_dk["emp_p_greater"]))
        if math.isfinite(cmp_ds["voy_mean"]):
            p_entries.append((key, "dShf", cmp_ds["emp_p_greater"]))
        if math.isfinite(cmp_cov["voy_mean"]):
            p_entries.append((key, "cov4", cmp_cov["emp_p_greater"]))

        for r in runs:
            if "first5_heldout_samples" in r["eval"] and r["eval"]["first5_heldout_samples"]:
                first5_samples[key] = r["eval"]["first5_heldout_samples"]
                break

    # Apply statsmodels BH-FDR across the entire Voynich strike family
    if p_entries:
        _, q_vals, _, _ = multipletests([x[2] for x in p_entries], alpha=VOYNICH_Q_GATE, method="fdr_bh")
        for (key, mtag, _), qv in zip(p_entries, q_vals):
            fld = {"dKey": "dKey_vs_neg", "dShf": "dShf_vs_neg", "cov4": "char_cov_ge4_vs_neg"}[mtag]
            target_results[key][fld]["q_bh_fdr"] = float(qv)

    # Anti-Mirage Escalation Gate (Guard C)
    escalated_strict: list[str] = []
    flagged_word_mode_only: list[str] = []
    for key, tr in target_results.items():
        if tr["insufficient_parse_coverage"]:
            tr["escalation_status"] = "INSUFFICIENT_PARSE_COVERAGE"
            continue
        dk = tr["dKey_vs_neg"]
        ds = tr["dShf_vs_neg"]
        cv = tr["char_cov_ge4_vs_neg"]
        # Strict 3-metric Guard C: beats ALL 3 negative controls' seed maxima + self Z >= 4.0 + cov4 >= 0.15
        ok_dk = bool(dk["beats_neg_max"] and tr["self_Z_dKey_mean"] >= Z_GATE)
        ok_ds = bool(ds["beats_neg_max"] and tr["self_Z_dShf_mean"] >= Z_GATE)
        ok_cv = bool(cv["beats_neg_max"] and cv["voy_mean"] >= CHAR_COV_GE4_GATE and tr["self_Z_hit4_mean"] >= Z_GATE)
        passes_3m = bool(ok_dk and ok_ds and ok_cv and tr["n_seeds_pass_guard_c_3metric"] > 0)
        passes_wm = bool(
            (tr["mode"] == "ModeA_mdl_v4") and ok_dk and ok_cv and tr["n_seeds_pass_primary_gate"] > 0
        )
        tr["ok_dKey_beats_all_neg"] = ok_dk
        tr["ok_dShf_beats_all_neg"] = ok_ds
        tr["ok_cov4_beats_all_neg"] = ok_cv
        tr["clears_strict_guard_c"] = passes_3m
        tr["clears_word_mode_hardened_beats_neg"] = passes_wm

        if passes_3m:
            tr["escalation_status"] = "ESCALATE_TO_FULL_E5_AUDIT"
            escalated_strict.append(key)
        elif passes_wm:
            tr["escalation_status"] = "FLAGGED_WORD_MODE_CHECK_PENDING_VISUAL_INSPECTION"
            flagged_word_mode_only.append(key)
        else:
            tr["escalation_status"] = "NOT_SUPPORTED_BELOW_NEGATIVE_CEILING"

    stage3_decision = (
        "ESCALATE_TO_FULL_E5_AUDIT"
        if (len(escalated_strict) > 0 or len(flagged_word_mode_only) > 0)
        else "PIVOT_TO_STAGE_3_NOMENCLATOR"
    )

    total_sec = round(time.perf_counter() - t0, 2)
    payload = {
        "phase": "Phase2_Blind_Voynich_Strike",
        "config": {
            "qualified_modes_executed": qualified,
            "blocked_modes_excluded": blocked,
            "active_lms": lm_names,
            "n_large_cal": n_large,
            "pass1_jobs": len(pass1_jobs),
            "pass2_followup_cells": [f"{m}|{u}|{l}" for m, u, l in followup_cells],
            "pass2_jobs": len(pass2_jobs),
            "total_runtime_sec": total_sec,
        },
        "n_targets_evaluated": len(target_results),
        "escalated_strict_guard_c": escalated_strict,
        "flagged_word_mode_only": flagged_word_mode_only,
        "stage3_decision": stage3_decision,
        "target_results": target_results,
        "voynich_first5_samples": first5_samples,
        "calibration_reference_first5_samples": cal_payload.get("reference_first5_samples", {}),
    }

    # Format clean raw stdout log (zero forbidden p=0.0000 strings)
    out: list[str] = [
        "==========================================================================================================================================",
        "HUNTER SPRINT 2 (FAST E5 TURBO) — PHASE 2: BLIND FULL-SCALE VOYNICH STRIKE (ZL3b-n & v101 x 4 HISTORICAL LMs)",
        f"Qualified Modes Executed: {qualified} | Blocked Modes Excluded: {blocked}",
        f"Active LMs: {lm_names} | Targets: {len(target_results)} | Pass-1 Jobs: {len(pass1_jobs)} | Pass-2 5-Seed Follow-ups: {len(followup_cells)} | Runtime: {total_sec:.1f}s",
        f"ESCALATED (Strict 3-Metric Guard C): {len(escalated_strict)} | Flagged (Word-Mode Only): {len(flagged_word_mode_only)} | Stage 3 Decision: {stage3_decision}",
        "==========================================================================================================================================",
        "",
        f"  {'Mode':<12} | {'Unit':<24} | {'N':>5} | {'LM':<17} | {'Sds':>3} | {'Cov':>4} | {'dKey (negMax)':<16} | {'Z_dKey':>6} | {'dShf (negMax)':<16} | {'Z_dShf':>6} | {'cov4 (negMax)':<15} | {'Z_hit4':>6} | {'Status'}",
        "  " + "-" * 172,
    ]
    for key, tr in sorted(target_results.items()):
        if tr["insufficient_parse_coverage"]:
            out.append(
                f"  {tr['mode']:<12} | {tr['unit_id']:<24} | {tr['n_tokens']:>5} | {tr['lm_name']:<17} | {tr['n_seeds']:>3} | "
                f"{tr['parse_coverage_test']:4.2f} | {'NA':<16} | {'NA':>6} | {'NA':<16} | {'NA':>6} | {'NA':<15} | {'NA':>6} | {tr['escalation_status']}"
            )
            continue
        dk = tr["dKey_vs_neg"]
        ds = tr["dShf_vs_neg"]
        cv = tr["char_cov_ge4_vs_neg"]
        dk_s = f"{dk['voy_mean']:+5.2f} ({dk['neg_max']:+5.2f})"
        ds_s = f"{ds['voy_mean']:+5.2f} ({ds['neg_max']:+5.2f})"
        cv_s = f"{cv['voy_mean']:5.3f} ({cv['neg_max']:5.3f})"
        out.append(
            f"  {tr['mode']:<12} | {tr['unit_id']:<24} | {tr['n_tokens']:>5} | {tr['lm_name']:<17} | {tr['n_seeds']:>3} | "
            f"{tr['parse_coverage_test']:4.2f} | {dk_s:<16} | {_fmt_f(tr['self_Z_dKey_mean'], '+6.1f')} | "
            f"{ds_s:<16} | {_fmt_f(tr['self_Z_dShf_mean'], '+6.1f')} | {cv_s:<15} | "
            f"{_fmt_f(tr['self_Z_hit4_mean'], '+6.1f')} | {tr['escalation_status']}"
        )

    # Zero-cherry-picking verbatim first-5 held-out lines: Positive Controls, Negative Controls, Top Voynich Hits
    out.extend([
        "",
        "--- VERBATIM FIRST 5 HELD-OUT DECODED LINES (line_idx = 0..4; ZERO CHERRY-PICKING) ---",
    ])
    ref_s = payload["calibration_reference_first5_samples"]
    ref_keys_ordered = [
        f"ModeA_mdl_v4|N6000|latin_celsus_v|S2_verbose_homophonic",
        f"ModeA_mdl_v4|N6000|latin_abbrev_cons|S2_latin_abbrev_cons",
        f"ModeA_mdl_v4|N6000|latin_celsus_v|S4_cardan_slot_table",
        f"ModeA_mdl_v4|N6000|latin_celsus_v|S6_markov_affix_drift",
        f"ModeA_mdl_v4|N4079|latin_celsus_v|Sloane_MS3188",
        f"B2b_v4|N{n_large}|latin_celsus_v|S3_naibbe_2025_official",
        f"B2b_v4|N{n_large}|it14_tail|S3_naibbe_2025_official_it14",
        f"B2b_v4|N{n_large}|latin_abbrev_cons|S3_latin_abbrev_cons",
        f"B2b_v4|N{n_large}|latin_celsus_v|S4_cardan_slot_table",
        f"B2b_v4|N{n_large}|latin_celsus_v|S6_markov_affix_drift",
        f"B2b_v4|N4079|latin_celsus_v|Sloane_MS3188",
        f"B3_v4|N{n_large}|latin_celsus_v|S3_naibbe_2025_official",
        f"B3_v4|N{n_large}|it14_tail|S3_naibbe_2025_official_it14",
        f"B3_v4|N{n_large}|latin_abbrev_cons|S3_latin_abbrev_cons",
        f"B3_v4|N{n_large}|latin_celsus_v|S4_cardan_slot_table",
        f"B3_v4|N{n_large}|latin_celsus_v|S6_markov_affix_drift",
        f"B3_v4|N4079|latin_celsus_v|Sloane_MS3188",
    ]
    for rk in ref_keys_ordered:
        if rk in ref_s:
            out.append(f"\n[CONTROL] {rk}")
            for rec in ref_s[rk][:5]:
                gt = f" | GT={rec['gt_plaintext'][:68]}" if "gt_plaintext" in rec else ""
                out.append(f"  L{rec['line_idx_holdout']}: CT={rec['ciphertext'][:54]} -> DEC={rec['decoded_segmented'][:68]}{gt}")

    # Top Voynich targets per qualified mode (both ZL3b-n and v101)
    for mode in qualified:
        for alpha in ("ZL3b", "v101"):
            cands = [
                (k, tr) for k, tr in target_results.items()
                if tr["mode"] == mode and tr["alphabet"] == alpha and not tr["insufficient_parse_coverage"]
            ]
            if not cands:
                continue
            # Sort by char_cov_ge4 descending (also include top Z_dShf if different)
            cands.sort(key=lambda kv: (kv[1]["char_cov_ge4_vs_neg"]["voy_mean"], kv[1]["self_Z_dShf_mean"]), reverse=True)
            chosen_keys = [k for k, _ in cands[:3]]
            cands_shf = sorted(cands, key=lambda kv: kv[1]["self_Z_dShf_mean"], reverse=True)
            if cands_shf and cands_shf[0][0] not in chosen_keys:
                chosen_keys.append(cands_shf[0][0])
            for vk in chosen_keys:
                if vk in first5_samples:
                    tr = target_results[vk]
                    out.append(
                        f"\n[VOYNICH TOP] {vk} (N={tr['n_tokens']}, cov4={tr['char_cov_ge4_vs_neg']['voy_mean']:.3f}, "
                        f"Z_dKey={tr['self_Z_dKey_mean']:+.1f}, Z_dShf={tr['self_Z_dShf_mean']:+.1f}, "
                        f"Z_hit4={tr['self_Z_hit4_mean']:+.1f})"
                    )
                    for rec in first5_samples[vk][:5]:
                        out.append(f"  L{rec['line_idx_holdout']}: CT={rec['ciphertext'][:54]} -> DEC={rec['decoded_segmented'][:75]}")

    return payload, "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Hunter Sprint 2 — Phase 2 Blind Full-Scale Voynich Strike")
    parser.add_argument("--cal-json", type=Path, default=LOGS_DIR / "cal_sprint2_full.json")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    cal_payload = json.loads(args.cal_json.read_text(encoding="utf-8"))
    payload, txt = run_voynich_strike(cal_payload, max_workers=args.workers)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    (LOGS_DIR / "attack_voynich_sprint2.txt").write_text(txt, encoding="utf-8")
    (LOGS_DIR / "attack_voynich_sprint2.json").write_text(
        json.dumps(_sanitize_json(payload), indent=2) + "\n", encoding="utf-8"
    )
    print(txt)


if __name__ == "__main__":
    main()
