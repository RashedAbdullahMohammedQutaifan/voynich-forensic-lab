"""Track 3.0 — Clean Loose-End Closure: `ModeA_mdl_v4` at `N >= 6,000` Only.

Reuses Sprint 2's already-verified `N >= 6,000` (S4/S6) and `N = 4,079` (Sloane) negative
ceilings directly from `experiments/hunter_sprints/sprint2_fast_e5/logs/cal_sprint2_full.json`
(`0/360` FP across 4 LMs x 3 negatives x 30 seeds, `max 1s_Up95 = 0.0950 < 0.10`, `power = 1.00`
on `S1`, `S2`, and `S2_abbrev`; zero re-calibration needed).

Runs `ModeA_mdl_v4` strictly on the 5 large Voynich units (`N >= 10,542`):
  - `CurrierB_full`, `CurrierA_full`, `H2_B`, `H3_B`, `H1_A` in BOTH `ZL3b-n` and `v101`
  - Across all 4 historical LMs (`latin_celsus_v`, `it14_tail`, `de_enhg_1490`, `latin_abbrev_cons`)
  - Pass 1: `seed = 42` primary (`40` cells)
  - Pass 2: automatic `5`-seed replication (`seeds = 42..46`) on any cell clearing
    `char_cov_ge4 >= 0.10` or passing the primary Mode A Word-Mode Hardened Gate.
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
    N_NULL_EVAL,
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
from experiments.hunter_sprints.sprint3_nomenclator import (
    LOGS_DIR,
    REPO_ROOT,
    SEED_PRIMARY,
    SEEDS_FOLLOWUP_5,
    append_sprint3_ledger_rows,
    sanitize_json,
)
from voynich_lab.ledger import format_exact_p

CAL_SPRINT2_PATH = (
    REPO_ROOT / "experiments" / "hunter_sprints" / "sprint2_fast_e5" / "logs" / "cal_sprint2_full.json"
)
LARGE_UNIT_SUFFIXES: tuple[str, ...] = ("CurrierB_full", "CurrierA_full", "H2_B", "H3_B", "H1_A")
FOLLOWUP_COV4_GATE: float = 0.10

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


def _worker_run_modea(job: dict[str, Any]) -> dict[str, Any]:
    uid = str(job["unit_id"])
    lm_name = str(job["lm_name"])
    seed = int(job["seed"])
    keep_samples = bool(job["keep_samples"])
    corp = _W_UNITS[uid]
    lm = _W_LMS[lm_name]
    res = run_solver_v4_on_corpus(
        corp,
        lm,
        mode="ModeA_mdl_v4",
        seed=seed,
        n_null=N_NULL_EVAL,
    )
    res["unit_id"] = uid
    if not keep_samples:
        res["eval"].pop("first5_heldout_samples", None)
        res.pop("inventory_candidates", None)
    return res


def _compare_vs_neg_pool(voy_vals: list[float], neg_vals: list[float]) -> dict[str, Any]:
    vv = [float(x) for x in voy_vals if x is not None and math.isfinite(float(x))]
    nv = [float(x) for x in neg_vals if x is not None and math.isfinite(float(x))]
    va = np.asarray(vv, dtype=np.float64)
    na = np.asarray(nv, dtype=np.float64)
    vm = float(np.mean(va))
    vsd = float(np.std(va, ddof=1)) if len(va) >= 2 else 0.0
    vmax = float(np.max(va))
    nm = float(np.mean(na))
    nsd = max(1e-4, float(np.std(na, ddof=1)))
    nmax = float(np.max(na))
    z = (vm - nm) / nsd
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


def verify_sprint2_large_modea_gate(cal_payload: dict[str, Any]) -> dict[str, Any]:
    """Assert Sprint 2's pre-verified N >= 6,000 ModeA calibration (1.00 power, 0/360 FP)."""
    st = cal_payload["summary_table"]
    lm_names = list(cal_payload["config"]["active_lms"])
    neg_schemes = ("S4_cardan_slot_table", "S6_markov_affix_drift", "Sloane_MS3188")

    # Verify positive power at N = 6,000
    pos_keys = [
        "ModeA_mdl_v4|N6000|latin_celsus_v|S1_monoalphabetic",
        "ModeA_mdl_v4|N6000|latin_celsus_v|S2_verbose_homophonic",
        "ModeA_mdl_v4|N6000|latin_abbrev_cons|S2_latin_abbrev_cons",
    ]
    pos_summary: dict[str, dict[str, Any]] = {}
    for pk in pos_keys:
        e = st[pk]
        pwr = float(e["recovery_power"])
        assert pwr == 1.0, f"Expected ModeA N6000 power=1.0 on {pk}, got {pwr}"
        pos_summary[pk] = {
            "power": pwr,
            "chAcc_mean": float(e["gt_char_acc_mean"]),
            "cov4_mean": float(e["char_cov_ge4_mean"]),
            "dKey_mean": float(e["dKey_mean"]),
        }

    # Verify 0/360 FP across all 12 N>=4,079 negative cells (4 LMs x 3 negatives x 30 seeds)
    total_fp = 0
    total_runs = 0
    max_up95 = 0.0
    neg_ceilings: dict[str, dict[str, Any]] = {}
    for lmn in lm_names:
        dk_all: list[float] = []
        ds_all: list[float] = []
        cv_all: list[float] = []
        per_neg: dict[str, dict[str, Any]] = {}
        for nsch in neg_schemes:
            n_sc = 4079 if nsch == "Sloane_MS3188" else 6000
            key = f"ModeA_mdl_v4|N{n_sc}|{lmn}|{nsch}"
            en = st[key]
            fp_c = int(en["fp_count"])
            n_s = int(en["n_seeds"])
            up95 = float(en["fp_1s_up95"])
            assert fp_c == 0, f"Unexpected ModeA N>={n_sc} FP in {key}: {fp_c}"
            assert up95 < 0.10, f"Unexpected ModeA 1s_Up95 >= 0.10 in {key}: {up95}"
            total_fp += fp_c
            total_runs += n_s
            max_up95 = max(max_up95, up95)
            sv = en["seed_values"]
            dk_all.extend(float(x) for x in sv["dKey"])
            ds_all.extend(float(x) for x in sv["dShf"])
            cv_all.extend(float(x) for x in sv["char_cov_ge4"])
            per_neg[nsch] = {
                "scale": n_sc,
                "n_seeds": n_s,
                "fp_count": fp_c,
                "fp_1s_up95": up95,
                "dKey_max": float(en["dKey_max"]),
                "dShf_max": float(en["dShf_max"]),
                "char_cov_ge4_max": float(en["char_cov_ge4_max"]),
            }
        neg_ceilings[lmn] = {
            "dKey_vals": dk_all,
            "dShf_vals": ds_all,
            "cov4_vals": cv_all,
            "dKey_max": max(dk_all),
            "dShf_max": max(ds_all),
            "char_cov_ge4_max": max(cv_all),
            "per_negative": per_neg,
        }

    assert total_runs == 360 and total_fp == 0, f"Expected 0/360 FP, got {total_fp}/{total_runs}"
    return {
        "verified_source": str(CAL_SPRINT2_PATH).replace("\\", "/"),
        "positive_power_N6000": pos_summary,
        "negative_fp_count": total_fp,
        "negative_total_runs": total_runs,
        "max_cell_1s_up95": max_up95,
        "neg_ceilings": neg_ceilings,
    }


def run_track_3_0(*, max_workers: int = 8) -> tuple[dict[str, Any], str]:
    t0 = time.perf_counter()
    cal_payload = json.loads(CAL_SPRINT2_PATH.read_text(encoding="utf-8"))
    cal_gate = verify_sprint2_large_modea_gate(cal_payload)
    lm_names = list(cal_payload["config"]["active_lms"])

    all_units = {**load_sprint2_voynich_units("ZL3b"), **load_sprint2_voynich_units("v101")}
    target_units: dict[str, LabeledCorpus] = {}
    for alpha in ("ZL3b", "v101"):
        for suf in LARGE_UNIT_SUFFIXES:
            uid = f"Voy_{alpha}_{suf}"
            corp = all_units[uid]
            assert corp.n_tokens >= 6000, f"Unit {uid} has N={corp.n_tokens} < 6,000!"
            target_units[uid] = corp

    # Pass 1: primary seed = 42 on all 40 cells
    pass1_jobs = [
        {"unit_id": uid, "lm_name": lmn, "seed": SEED_PRIMARY, "keep_samples": True}
        for uid in sorted(target_units.keys())
        for lmn in lm_names
    ]
    workers = min(max_workers, max(1, (os.cpu_count() or 2) - 2))
    print(
        f"[Track 3.0] ModeA_mdl_v4 (N >= 6,000): verified 0/{cal_gate['negative_total_runs']} FP "
        f"(max 1s_Up95={cal_gate['max_cell_1s_up95']:.4f}); launching {len(pass1_jobs)} Pass-1 jobs across {workers} workers...",
        flush=True,
    )

    all_results: list[dict[str, Any]] = []
    if workers > 1 and len(pass1_jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
            for idx, r in enumerate(ex.map(_worker_run_modea, pass1_jobs), start=1):
                all_results.append(r)
                if idx % 10 == 0 or idx == len(pass1_jobs):
                    print(f"  [Track 3.0 Pass 1] {idx}/{len(pass1_jobs)} done ({time.perf_counter()-t0:.1f}s)", flush=True)
    else:
        _init_worker()
        for j in pass1_jobs:
            all_results.append(_worker_run_modea(j))

    # Pass 2: 5-seed replication (43..46) on any cell clearing char_cov_ge4 >= 0.10 or primary gate
    followup_cells: list[tuple[str, str]] = []
    pass2_jobs: list[dict[str, Any]] = []
    for r in all_results:
        ev = r["eval"]
        cov4 = float(ev.get("char_cov_ge4", 0.0) or 0.0)
        if (math.isfinite(cov4) and cov4 >= FOLLOWUP_COV4_GATE) or bool(ev.get("passes_primary_detection_gate", False)):
            followup_cells.append((r["unit_id"], r["lm_name"]))
            for sd in SEEDS_FOLLOWUP_5[1:]:
                pass2_jobs.append({
                    "unit_id": r["unit_id"],
                    "lm_name": r["lm_name"],
                    "seed": int(sd),
                    "keep_samples": False,
                })

    if pass2_jobs:
        print(
            f"[Track 3.0] Pass 2: Replicating {len(followup_cells)} cells (cov4 >= {FOLLOWUP_COV4_GATE:.2f}) "
            f"x 4 extra seeds = {len(pass2_jobs)} runs...",
            flush=True,
        )
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
            for idx, r in enumerate(ex.map(_worker_run_modea, pass2_jobs), start=1):
                all_results.append(r)
                if idx % 10 == 0 or idx == len(pass2_jobs):
                    print(f"  [Track 3.0 Pass 2] {idx}/{len(pass2_jobs)} done ({time.perf_counter()-t0:.1f}s)", flush=True)
    else:
        print(f"[Track 3.0] Pass 2: 0 cells cleared char_cov_ge4 >= {FOLLOWUP_COV4_GATE:.2f}.", flush=True)

    # Aggregate via Polars & evaluate against matching-LM 90-run N>=4,079 negative pool
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in all_results:
        grouped[(r["unit_id"], r["lm_name"])].append(r)

    target_results: dict[str, dict[str, Any]] = {}
    first5_samples: dict[str, list[dict[str, str]]] = {}
    p_entries: list[tuple[str, str, float]] = []
    polars_rows: list[dict[str, Any]] = []

    for (uid, lmn), runs in sorted(grouped.items()):
        runs.sort(key=lambda x: x["seed"])
        corp = target_units[uid]
        nc = cal_gate["neg_ceilings"][lmn]
        evs = [r["eval"] for r in runs]
        cmp_dk = _compare_vs_neg_pool([e["delta_bpc_vs_perm_key"] for e in evs], nc["dKey_vals"])
        cmp_ds = _compare_vs_neg_pool([e["delta_bpc_cross_boundary_vs_shuffle"] for e in evs], nc["dShf_vals"])
        cmp_cov = _compare_vs_neg_pool([e["char_cov_ge4"] for e in evs], nc["cov4_vals"])

        z_dk_self = float(np.mean([e["delta_bpc_perm_z"] for e in evs]))
        z_ds_self = float(np.mean([e["delta_bpc_shuffle_z"] for e in evs]))
        z_hit_self = float(np.mean([e["hit_rate_z_vs_perm_key"] for e in evs]))
        len_ratio = float(np.mean([e["len_ratio"] for e in evs]))
        n_ge4 = float(np.mean([e["n_decoded_tokens_ge4"] for e in evs]))
        uniq_ge4 = float(np.mean([e["uniq_valid_ge4_types"] for e in evs]))
        n_let = float(np.mean([e["n_distinct_letters_used"] for e in evs]))
        bpc_mean = float(np.mean([e["heldout_4g_bpc"] for e in evs]))
        n_pass_wm = sum(1 for e in evs if e.get("passes_word_mode_hardened", False))
        n_pass_3m = sum(1 for e in evs if e.get("passes_guard_c_3metric", False))

        key = f"ModeA_mdl_v4|{uid}|{lmn}"
        target_results[key] = {
            "mode": "ModeA_mdl_v4",
            "unit_id": uid,
            "alphabet": str(corp.metadata["alphabet"]),
            "n_tokens": int(corp.n_tokens),
            "lm_name": lmn,
            "n_seeds": len(runs),
            "replicated_5seeds": len(runs) >= 5,
            "heldout_4g_bpc_mean": bpc_mean,
            "len_ratio_mean": len_ratio,
            "n_distinct_letters_mean": n_let,
            "n_decoded_ge4_mean": n_ge4,
            "uniq_valid_ge4_mean": uniq_ge4,
            "self_Z_dKey_mean": z_dk_self,
            "self_Z_dShf_mean": z_ds_self,
            "self_Z_hit4_mean": z_hit_self,
            "n_seeds_pass_word_mode_hardened": int(n_pass_wm),
            "n_seeds_pass_guard_c_3metric": int(n_pass_3m),
            "dKey_vs_neg": cmp_dk,
            "dShf_vs_neg": cmp_ds,
            "char_cov_ge4_vs_neg": cmp_cov,
            "selected_inventory_seed42": runs[0].get("selected_inventory"),
            "train_test_disjoint_verified": all(r.get("train_test_disjoint_verified", False) for r in runs),
        }
        p_entries.append((key, "dKey", cmp_dk["emp_p_greater"]))
        p_entries.append((key, "dShf", cmp_ds["emp_p_greater"]))
        p_entries.append((key, "cov4", cmp_cov["emp_p_greater"]))
        if "first5_heldout_samples" in runs[0]["eval"]:
            first5_samples[key] = runs[0]["eval"]["first5_heldout_samples"]
        polars_rows.append({
            "unit_id": uid,
            "alphabet": str(corp.metadata["alphabet"]),
            "lm_name": lmn,
            "n_tokens": int(corp.n_tokens),
            "n_seeds": len(runs),
            "dKey_mean": cmp_dk["voy_mean"],
            "dShf_mean": cmp_ds["voy_mean"],
            "cov4_mean": cmp_cov["voy_mean"],
            "z_dKey": z_dk_self,
            "z_hit4": z_hit_self,
            "len_ratio": len_ratio,
            "pass_wm": int(n_pass_wm),
        })

    # BH-FDR across the full 40-target x 3-metric family
    _, q_vals, _, _ = multipletests([x[2] for x in p_entries], alpha=VOYNICH_Q_GATE, method="fdr_bh")
    for (key, mtag, _), qv in zip(p_entries, q_vals):
        fld = {"dKey": "dKey_vs_neg", "dShf": "dShf_vs_neg", "cov4": "char_cov_ge4_vs_neg"}[mtag]
        target_results[key][fld]["q_bh_fdr"] = float(qv)

    escalated: list[str] = []
    for key, tr in target_results.items():
        dk = tr["dKey_vs_neg"]
        cv = tr["char_cov_ge4_vs_neg"]
        ok_dk = bool(dk["beats_neg_max"] and tr["self_Z_dKey_mean"] >= Z_GATE)
        ok_cv = bool(cv["beats_neg_max"] and cv["voy_mean"] >= CHAR_COV_GE4_GATE and tr["self_Z_hit4_mean"] >= Z_GATE)
        clears = bool(ok_dk and ok_cv and tr["n_seeds_pass_word_mode_hardened"] > 0)
        tr["ok_dKey_beats_all_neg"] = ok_dk
        tr["ok_cov4_beats_all_neg"] = ok_cv
        tr["clears_modea_large_gate"] = clears
        tr["status"] = "ESCALATED_FOR_VISUAL_VERIFICATION" if clears else "NOT_SUPPORTED_BELOW_NEGATIVE_CEILING"
        if clears:
            escalated.append(key)

    df_summary = pl.DataFrame(polars_rows)
    agg_by_alpha = (
        df_summary.group_by("alphabet")
        .agg(
            pl.len().alias("n_cells"),
            pl.col("cov4_mean").mean().alias("cov4_avg"),
            pl.col("cov4_mean").std(ddof=1).alias("cov4_sd"),
            pl.col("cov4_mean").max().alias("cov4_max"),
            pl.col("dKey_mean").max().alias("dKey_max"),
            pl.col("len_ratio").mean().alias("len_ratio_avg"),
            pl.col("pass_wm").sum().alias("n_pass_wm"),
        )
        .sort("alphabet")
        .to_dicts()
    )

    total_sec = round(time.perf_counter() - t0, 2)
    verdict = (
        f"NOT_SUPPORTED (0/{len(target_results)} escalated; power=1.00 on S1/S2/S2_abbrev; 0/360 FP at N>=4,079, max 1s_Up95=0.0950)"
        if not escalated
        else f"ESCALATED ({len(escalated)}/{len(target_results)} targets pending visual inspection)"
    )

    payload = {
        "track": "Track_3_0_ModeA_Large_N6000",
        "runtime_sec": total_sec,
        "sprint2_large_calibration_gate": {
            "verified_source": cal_gate["verified_source"],
            "positive_power_N6000": cal_gate["positive_power_N6000"],
            "negative_fp_count": cal_gate["negative_fp_count"],
            "negative_total_runs": cal_gate["negative_total_runs"],
            "max_cell_1s_up95": cal_gate["max_cell_1s_up95"],
            "negative_ceilings_summary": {
                lmn: {
                    "dKey_max": v["dKey_max"],
                    "dShf_max": v["dShf_max"],
                    "char_cov_ge4_max": v["char_cov_ge4_max"],
                }
                for lmn, v in cal_gate["neg_ceilings"].items()
            },
        },
        "n_targets": len(target_results),
        "n_followup_5seed_cells": len(followup_cells),
        "followup_cells": [f"{u}|{l}" for u, l in followup_cells],
        "escalated_targets": escalated,
        "verdict": verdict,
        "polars_summary_by_alphabet": agg_by_alpha,
        "target_results": target_results,
        "voynich_first5_samples": first5_samples,
        "sprint2_modea_reference_samples": {
            k: v
            for k, v in cal_payload.get("reference_first5_samples", {}).items()
            if k.startswith("ModeA_mdl_v4|N6000|") or k.startswith("ModeA_mdl_v4|N4079|")
        },
    }

    # Format clean raw stdout log (zero p = 0.0000 strings)
    out: list[str] = [
        "==========================================================================================================================================",
        "HUNTER SPRINT 3 — TRACK 3.0: ModeA_mdl_v4 CLEAN CLOSURE AT N >= 6,000 (ZL3b-n & v101 x 4 HISTORICAL LMs)",
        f"Reused Sprint 2 N>=4,079 Gate: power=1.00 (S1/S2/S2_abbrev), 0/360 FP (max 1s_Up95={cal_gate['max_cell_1s_up95']:.4f} < 0.10)",
        f"Targets: {len(target_results)} | 5-Seed Follow-ups (cov4 >= {FOLLOWUP_COV4_GATE:.2f}): {len(followup_cells)} | Runtime: {total_sec:.1f}s",
        f"VERDICT: {verdict}",
        "==========================================================================================================================================",
        "",
        f"  {'Unit':<24} | {'N':>5} | {'LM':<17} | {'Sds':>3} | {'lenR':>4} | {'dKey (negMax)':<16} | {'Z_dKey':>6} | {'cov4 (negMax)':<15} | {'Z_hit4':>6} | {'q_cov4':>7} | {'Status'}",
        "  " + "-" * 155,
    ]
    for key, tr in sorted(target_results.items()):
        dk = tr["dKey_vs_neg"]
        cv = tr["char_cov_ge4_vs_neg"]
        dk_s = f"{dk['voy_mean']:+5.2f} ({dk['neg_max']:+5.2f})"
        cv_s = f"{cv['voy_mean']:5.3f} ({cv['neg_max']:5.3f})"
        q_c = cv["q_bh_fdr"]
        q_str = f"<0.001" if q_c < 0.001 else f"{q_c:6.4f}"
        out.append(
            f"  {tr['unit_id']:<24} | {tr['n_tokens']:>5} | {tr['lm_name']:<17} | {tr['n_seeds']:>3} | "
            f"{tr['len_ratio_mean']:4.2f} | {dk_s:<16} | {tr['self_Z_dKey_mean']:+6.1f} | "
            f"{cv_s:<15} | {tr['self_Z_hit4_mean']:+6.1f} | {q_str:>7} | {tr['status']}"
        )

    out.extend(["", "--- VERBATIM FIRST 5 HELD-OUT DECODED LINES (line_idx = 0..4; ZERO CHERRY-PICKING) ---"])
    for rk, recs in sorted(payload["sprint2_modea_reference_samples"].items()):
        out.append(f"\n[SPRINT2 REF] {rk}")
        for rec in recs[:5]:
            gt = f" | GT={rec['gt_plaintext'][:64]}" if "gt_plaintext" in rec else ""
            out.append(f"  L{rec['line_idx_holdout']}: CT={rec['ciphertext'][:50]} -> DEC={rec['decoded_segmented'][:64]}{gt}")

    for alpha in ("ZL3b", "v101"):
        cands = [(k, tr) for k, tr in target_results.items() if tr["alphabet"] == alpha]
        cands.sort(key=lambda kv: (kv[1]["char_cov_ge4_vs_neg"]["voy_mean"], kv[1]["dKey_vs_neg"]["voy_mean"]), reverse=True)
        for vk, tr in cands[:3]:
            out.append(
                f"\n[VOYNICH TOP] {vk} (N={tr['n_tokens']}, Sds={tr['n_seeds']}, lenR={tr['len_ratio_mean']:.2f}, "
                f"dKey={tr['dKey_vs_neg']['voy_mean']:+.2f}, cov4={tr['char_cov_ge4_vs_neg']['voy_mean']:.3f}, "
                f"Z_dKey={tr['self_Z_dKey_mean']:+.1f}, Z_hit4={tr['self_Z_hit4_mean']:+.1f})"
            )
            for rec in first5_samples.get(vk, [])[:5]:
                out.append(f"  L{rec['line_idx_holdout']}: CT={rec['ciphertext'][:50]} -> DEC={rec['decoded_segmented'][:72]}")

    txt = "\n".join(out) + "\n"
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / "track_3_0_modea_large.txt"
    json_path = LOGS_DIR / "track_3_0_modea_large.json"
    log_path.write_text(txt, encoding="utf-8")
    json_path.write_text(json.dumps(sanitize_json(payload), indent=2) + "\n", encoding="utf-8")

    # Append isolated Sprint 3 ledger entries
    max_cov_row = max(target_results.values(), key=lambda x: x["char_cov_ge4_vs_neg"]["voy_mean"])
    max_dk_row = max(target_results.values(), key=lambda x: x["dKey_vs_neg"]["voy_mean"])
    ledger_rows = [
        {
            "Claim_ID": "S3_T30_ESCALATED",
            "Track": "Track_3_0",
            "Metric": "ModeA_mdl_v4_Nge6000_escalated_targets",
            "Value": f"{len(escalated)}/{len(target_results)}",
            "CI_or_SD": f"neg_FP=0/360 (max 1s_Up95={cal_gate['max_cell_1s_up95']:.4f})",
            "p_value": "NA",
            "q_BH_FDR": "NA",
            "Script_Path": "experiments/hunter_sprints/sprint3_nomenclator/track_3_0_modea_large.py",
            "Seed": "42..46",
            "Raw_Stdout_File": "experiments/hunter_sprints/sprint3_nomenclator/logs/track_3_0_modea_large.txt",
        },
        {
            "Claim_ID": "S3_T30_MAX_COV4",
            "Track": "Track_3_0",
            "Metric": f"max_char_cov_ge4 ({max_cov_row['unit_id']}|{max_cov_row['lm_name']})",
            "Value": f"{max_cov_row['char_cov_ge4_vs_neg']['voy_mean']:.4f}",
            "CI_or_SD": f"SD={max_cov_row['char_cov_ge4_vs_neg']['voy_sd']:.4f}; negMax={max_cov_row['char_cov_ge4_vs_neg']['neg_max']:.4f}",
            "p_value": max_cov_row["char_cov_ge4_vs_neg"]["emp_p_str"],
            "q_BH_FDR": f"{max(max_cov_row['char_cov_ge4_vs_neg']['q_bh_fdr'], 1e-4):.4f}",
            "Script_Path": "experiments/hunter_sprints/sprint3_nomenclator/track_3_0_modea_large.py",
            "Seed": "42..46" if max_cov_row["replicated_5seeds"] else "42",
            "Raw_Stdout_File": "experiments/hunter_sprints/sprint3_nomenclator/logs/track_3_0_modea_large.txt",
        },
        {
            "Claim_ID": "S3_T30_MAX_DKEY",
            "Track": "Track_3_0",
            "Metric": f"max_dKey_bpc ({max_dk_row['unit_id']}|{max_dk_row['lm_name']})",
            "Value": f"{max_dk_row['dKey_vs_neg']['voy_mean']:+.4f}",
            "CI_or_SD": f"SD={max_dk_row['dKey_vs_neg']['voy_sd']:.4f}; negMax={max_dk_row['dKey_vs_neg']['neg_max']:+.4f}",
            "p_value": max_dk_row["dKey_vs_neg"]["emp_p_str"],
            "q_BH_FDR": f"{max(max_dk_row['dKey_vs_neg']['q_bh_fdr'], 1e-4):.4f}",
            "Script_Path": "experiments/hunter_sprints/sprint3_nomenclator/track_3_0_modea_large.py",
            "Seed": "42..46" if max_dk_row["replicated_5seeds"] else "42",
            "Raw_Stdout_File": "experiments/hunter_sprints/sprint3_nomenclator/logs/track_3_0_modea_large.txt",
        },
    ]
    append_sprint3_ledger_rows(ledger_rows, replace_track="Track_3_0")
    return payload, txt


def main() -> None:
    parser = argparse.ArgumentParser(description="Hunter Sprint 3 — Track 3.0 ModeA_mdl_v4 (N >= 6,000) Closure")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    _, txt = run_track_3_0(max_workers=args.workers)
    print(txt)


if __name__ == "__main__":
    main()
