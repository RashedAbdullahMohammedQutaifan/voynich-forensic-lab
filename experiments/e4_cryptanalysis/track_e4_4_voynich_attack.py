"""Track E4.4 — Blind Active Cryptanalytic Attack on Homogeneous Voynich Units (ZL3b-n & v101).

Runs ONLY modes that passed the Track E4.3 Hard Qualification Gate (pos_recovery_power > 0.50
on target cipher class AND 0 FP on S4_cardan, S6_markov, and Sloane_MS3188) strictly blind
across 10 deterministic seeds (42..51) on:
  1. Single homogeneous bifolios: QT_B6, QT_B1, QM_B1, QM_B2, QA_B1 (<1200 flag), QG_B1 (<1200 flag)
  2. Pooled Currier B (N = 6,000) and Pooled Currier A (N = 6,000)
  3. Both ZL3b-n and v101 (for alphabet-agnostic modes ModeA_mdl, B3); ZL3b-n only for
     EVA-specific modes (ModeA_slot_fsa, B1, B2a, B2b), logging exact parse coverage.
  4. Every active disjoint target LM (latin_celsus_v, it14_tail, and optional de_enhg_1490).

Hard Promotion Gate (including User Guard C):
  A Voynich candidate is promoted for independent Agent B linguistic coherence audit ONLY if
  it exceeds ALL THREE negative controls (S4, S6, Sloane at matching LM & nearest scale) on:
    - delta_bpc_vs_perm_key (Z >= 4.0, q_BH_FDR < 0.01, and mean > neg seed max)
    - delta_bpc_cross_boundary_vs_shuffle (Z >= 4.0, q_BH_FDR < 0.01, and mean > neg seed max)
    - content_word_hit_rate_ge4 (Z >= 4.0, q_BH_FDR < 0.01, mean > neg seed max, and >= 0.15)
  Also logs exact 2-metric (dKey + hit4) status for transparency on word-boundary Mode A.
  Stores verbatim FIRST 5 held-out decoded lines (never cherry-picked!) for every target unit.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import mannwhitneyu

from experiments.e4_cryptanalysis import (
    E4_DIR,
    E4_N_NULL_SOLVER,
    E4_SEEDS_10,
    RAW_STDOUT_DIR,
    SOLVER_PROMOTION_Q_GATE,
    SOLVER_PROMOTION_Z_GATE,
)
from experiments.e4_cryptanalysis.controls_e4 import (
    LabeledCorpus,
    load_all_disjoint_lms,
    load_voynich_target_units,
)
from experiments.e4_cryptanalysis.solver_v3 import get_dense_kn4, run_solver_on_corpus
from voynich_lab.ledger import apply_bh_fdr, format_exact_p

_W_LMS: dict[str, Any] = {}
_W_UNITS: dict[str, LabeledCorpus] = {}


def _init_worker() -> None:
    global _W_LMS, _W_UNITS
    _W_LMS = load_all_disjoint_lms(include_optional_third=True)
    for lm in _W_LMS.values():
        get_dense_kn4(lm, word_mode=True)
        get_dense_kn4(lm, word_mode=False)
    _W_UNITS = {**load_voynich_target_units("ZL3b"), **load_voynich_target_units("v101")}


def _worker_run_voy(job: tuple[str, str, str, int, int, bool]) -> dict[str, Any]:
    mode, unit_id, lm_name, seed, n_null, keep_samples = job
    corp = _W_UNITS[unit_id]
    lm = _W_LMS[lm_name]
    res = run_solver_on_corpus(corp, lm, mode=mode, seed=seed, n_null=n_null)
    res["unit_id"] = unit_id
    if not keep_samples:
        res["eval"].pop("first5_heldout_samples", None)
        res.pop("inventory_candidates", None)
    return res


def _mean_sd_max(vals: list[float]) -> dict[str, float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return {"mean": float("nan"), "sd": float("nan"), "min": float("nan"), "max": float("nan"), "n": 0}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "n": int(len(arr)),
    }


def _compare_vs_neg_pool(voy_vals: list[float], neg_vals: list[float]) -> dict[str, Any]:
    vv = [float(x) for x in voy_vals if x is not None and math.isfinite(float(x))]
    nv = [float(x) for x in neg_vals if x is not None and math.isfinite(float(x))]
    if not vv or len(nv) < 3:
        return {
            "voy_mean": float("nan"),
            "neg_mean": float("nan"),
            "neg_sd": float("nan"),
            "neg_max": float("nan"),
            "z_vs_neg": float("nan"),
            "beats_neg_max": False,
            "mwu_p_greater": 1.0,
            "mwu_p_str": "p = 1.0000",
        }
    va = np.asarray(vv, dtype=np.float64)
    na = np.asarray(nv, dtype=np.float64)
    vm = float(np.mean(va))
    nm = float(np.mean(na))
    nsd = max(1e-4, float(np.std(na, ddof=1)))
    nmax = float(np.max(na))
    z = (vm - nm) / nsd
    pv_raw = float(mannwhitneyu(va, na, alternative="greater").pvalue)
    pv, ps = format_exact_p(max(0.0, min(1.0, pv_raw)), floor_n=10000)
    return {
        "voy_mean": vm,
        "voy_sd": float(np.std(va, ddof=1)) if len(va) >= 2 else 0.0,
        "neg_mean": nm,
        "neg_sd": nsd,
        "neg_max": nmax,
        "z_vs_neg": float(z),
        "beats_neg_max": bool(vm > nmax + 1e-12),
        "mwu_p_greater": pv,
        "mwu_p_str": ps,
    }


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def run_track_e4_4(
    e4_3_payload: dict[str, Any] | None = None,
    *,
    seeds: tuple[int, ...] = E4_SEEDS_10,
    n_null: int = E4_N_NULL_SOLVER,
    max_workers: int | None = None,
) -> tuple[dict[str, Any], str]:
    """Run blind Voynich attack for all qualified modes from E4.3."""
    t_start = time.perf_counter()
    if e4_3_payload is None:
        e4_3_payload = json.loads((E4_DIR / "e4_3_cache.json").read_text(encoding="utf-8"))

    qualified = list(e4_3_payload["qualified_modes"])
    blocked = list(e4_3_payload["blocked_modes"])
    lm_names = list(e4_3_payload["config"]["active_lms"])
    summary_43 = e4_3_payload["summary_table"]
    neg_schemes = ("S4_cardan_slot_table", "S6_markov_affix_drift", "Sloane_MS3188")

    units_zl = load_voynich_target_units("ZL3b")
    units_v1 = load_voynich_target_units("v101")
    all_units = {**units_zl, **units_v1}
    alpha_agnostic = {"ModeA_mdl", "B3"}

    jobs: list[tuple[str, str, str, int, int, bool]] = []
    for mode in qualified:
        target_units = all_units if mode in alpha_agnostic else units_zl
        for uid in sorted(target_units.keys()):
            for lmn in lm_names:
                for s in seeds:
                    jobs.append((mode, uid, lmn, int(s), n_null, s == seeds[0]))

    workers = max_workers if max_workers is not None else min(10, max(1, (os.cpu_count() or 2) - 2))
    print(f"[E4.4] Launching {len(jobs)} blind Voynich runs (qualified={qualified}, LMs={lm_names}) across {workers} workers...", flush=True)

    results: list[dict[str, Any]] = []
    if workers > 1 and jobs:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
            for idx, r in enumerate(ex.map(_worker_run_voy, jobs, chunksize=2), start=1):
                results.append(r)
                if idx % 100 == 0 or idx == len(jobs):
                    print(f"  [E4.4] Completed {idx}/{len(jobs)} runs ({time.perf_counter()-t_start:.1f}s)", flush=True)
    else:
        _init_worker()
        for j in jobs:
            results.append(_worker_run_voy(j))

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        grouped[(r["mode"], r["unit_id"], r["lm_name"])].append(r)

    target_results: dict[str, dict[str, Any]] = {}
    first5_samples: dict[str, list[dict[str, str]]] = {}
    p_entries: list[tuple[str, str, float]] = []

    for (mode, uid, lmn), runs in sorted(grouped.items()):
        runs.sort(key=lambda x: x["seed"])
        corp = all_units[uid]
        cal_scale = 6000 if corp.n_tokens >= 3000 else 1200

        # Gather pooled 30 negative-control seed values (S4 + S6 + Sloane) at matching LM & scale
        neg_dk: list[float] = []
        neg_ds: list[float] = []
        neg_h4: list[float] = []
        for nsch in neg_schemes:
            sv = summary_43[f"{mode}|N{cal_scale}|{lmn}|{nsch}"]["seed_values"]
            neg_dk.extend(sv["delta_bpc_vs_perm_key"])
            neg_ds.extend(sv["delta_bpc_cross_boundary_vs_shuffle"])
            neg_h4.extend(sv["content_word_hit_rate_ge4"])

        evs = [r["eval"] for r in runs]
        cov_tr = float(np.mean([r["parse_coverage_train"] for r in runs]))
        cov_te = float(np.mean([r["parse_coverage_test"] for r in runs]))
        cmp_dk = _compare_vs_neg_pool([e.get("delta_bpc_vs_perm_key") for e in evs], neg_dk)
        cmp_ds = _compare_vs_neg_pool([e.get("delta_bpc_cross_boundary_vs_shuffle") for e in evs], neg_ds)
        cmp_h4 = _compare_vs_neg_pool([e.get("content_word_hit_rate_ge4") for e in evs], neg_h4)

        key = f"{mode}|{uid}|{lmn}"
        target_results[key] = {
            "mode": mode,
            "unit_id": uid,
            "alphabet": corp.metadata.get("alphabet"),
            "unit_type": corp.metadata.get("unit_type"),
            "n_tokens": int(corp.n_tokens),
            "below_1200_cal_scale": bool(corp.metadata.get("below_1200_cal_scale", False)),
            "cal_scale_used": int(cal_scale),
            "lm_name": lmn,
            "n_seeds": len(runs),
            "parse_coverage_train": cov_tr,
            "parse_coverage_test": cov_te,
            "insufficient_parse_coverage": bool(cov_te < 0.05),
            "n_distinct_letters_mean": float(np.mean([e.get("n_distinct_letters_used", 0) for e in evs])),
            "output_sym_kl_mean": float(np.mean([e.get("output_unigram_sym_kl", float("nan")) for e in evs])),
            "heldout_4g_bpc": _mean_sd_max([e.get("heldout_4g_bpc") for e in evs]),
            "longest_valid_phrase_words": _mean_sd_max([e.get("longest_valid_phrase_words") for e in evs]),
            "delta_bpc_vs_perm_key": cmp_dk,
            "delta_bpc_cross_boundary_vs_shuffle": cmp_ds,
            "content_word_hit_rate_ge4": cmp_h4,
            "selected_inventory_seed42": runs[0].get("selected_inventory"),
            "train_test_disjoint_verified": all(r.get("train_test_disjoint_verified", False) for r in runs),
        }
        if not math.isnan(cmp_dk["voy_mean"]):
            p_entries.append((key, "dKey", cmp_dk["mwu_p_greater"]))
        if not math.isnan(cmp_ds["voy_mean"]):
            p_entries.append((key, "dShf", cmp_ds["mwu_p_greater"]))
        if not math.isnan(cmp_h4["voy_mean"]):
            p_entries.append((key, "hit4", cmp_h4["mwu_p_greater"]))

        for r in runs:
            if "first5_heldout_samples" in r["eval"]:
                first5_samples[key] = r["eval"]["first5_heldout_samples"]
                break

    # Apply within-E4.4 BH-FDR to evaluate promotion gate q < 0.01 (unified E4 BH-FDR also applied in Agent A)
    if p_entries:
        _, q_vals = apply_bh_fdr([x[2] for x in p_entries], alpha=SOLVER_PROMOTION_Q_GATE)
        for (key, mtag, _), qv in zip(p_entries, q_vals):
            fld = {
                "dKey": "delta_bpc_vs_perm_key",
                "dShf": "delta_bpc_cross_boundary_vs_shuffle",
                "hit4": "content_word_hit_rate_ge4",
            }[mtag]
            target_results[key][fld]["q_bh_fdr_e4_4"] = float(qv)

    promoted_strict_guard_c: list[str] = []
    promoted_2metric_dkey_hit4: list[str] = []
    for key, tr in target_results.items():
        if tr["insufficient_parse_coverage"]:
            tr["promotion_status"] = "INSUFFICIENT_PARSE_COVERAGE"
            tr["clears_guard_c_3metric"] = False
            tr["clears_2metric_dkey_hit4"] = False
            continue
        dk = tr["delta_bpc_vs_perm_key"]
        ds = tr["delta_bpc_cross_boundary_vs_shuffle"]
        h4 = tr["content_word_hit_rate_ge4"]
        ok_dk = bool(dk["beats_neg_max"] and dk["z_vs_neg"] >= SOLVER_PROMOTION_Z_GATE and dk.get("q_bh_fdr_e4_4", 1.0) < SOLVER_PROMOTION_Q_GATE)
        ok_ds = bool(ds["beats_neg_max"] and ds["z_vs_neg"] >= SOLVER_PROMOTION_Z_GATE and ds.get("q_bh_fdr_e4_4", 1.0) < SOLVER_PROMOTION_Q_GATE)
        ok_h4 = bool(h4["beats_neg_max"] and h4["z_vs_neg"] >= SOLVER_PROMOTION_Z_GATE and h4.get("q_bh_fdr_e4_4", 1.0) < SOLVER_PROMOTION_Q_GATE and h4["voy_mean"] >= 0.15)
        tr["ok_dKey"] = ok_dk
        tr["ok_dShf"] = ok_ds
        tr["ok_hit4"] = ok_h4
        tr["clears_guard_c_3metric"] = bool(ok_dk and ok_ds and ok_h4)
        tr["clears_2metric_dkey_hit4"] = bool(ok_dk and ok_h4)
        if tr["clears_guard_c_3metric"]:
            tr["promotion_status"] = "PROMOTED_PENDING_AGENT_B_COHERENCE_AUDIT"
            promoted_strict_guard_c.append(key)
        elif tr["clears_2metric_dkey_hit4"]:
            tr["promotion_status"] = "FLAGGED_2METRIC_ONLY_FAILED_SHUFFLE_GUARD"
            promoted_2metric_dkey_hit4.append(key)
        else:
            tr["promotion_status"] = "NOT_SUPPORTED_BELOW_NEGATIVE_CEILING"

    payload = {
        "track": "E4.4",
        "config": {
            "seeds": list(seeds),
            "n_null": n_null,
            "active_lms": lm_names,
            "qualified_modes_executed": qualified,
            "blocked_modes_excluded": blocked,
            "z_gate": SOLVER_PROMOTION_Z_GATE,
            "q_gate": SOLVER_PROMOTION_Q_GATE,
            "total_jobs": len(jobs),
            "total_runtime_sec": round(time.perf_counter() - t_start, 2),
        },
        "target_units_meta": {
            uid: {"n_tokens": int(c.n_tokens), **c.metadata}
            for uid, c in sorted(all_units.items())
        },
        "n_targets_evaluated": len(target_results),
        "promoted_strict_guard_c": promoted_strict_guard_c,
        "flagged_2metric_only": promoted_2metric_dkey_hit4,
        "target_results": target_results,
        "voynich_first5_samples": first5_samples,
        "calibration_reference_first5_samples": e4_3_payload.get("reference_first5_samples", {}),
    }

    # Format concise audit-grade stdout log (plus verbatim first-5 lines for headline units vs controls!)
    out: list[str] = [
        "========================================================================================================================",
        "EXPERIMENT E4 — TRACK E4.4: BLIND ACTIVE CRYPTANALYTIC ATTACK ON HOMOGENEOUS VOYNICH UNITS (ZL3b-n & v101)",
        f"Qualified Modes Executed: {qualified} | Blocked Modes Excluded: {blocked}",
        f"Active LMs: {lm_names} | Seeds: {list(seeds)} (10) | Targets: {len(target_results)} | Runtime: {payload['config']['total_runtime_sec']:.1f}s",
        f"Promoted (Strict Guard C, all 3 metrics Z>={SOLVER_PROMOTION_Z_GATE}, q<{SOLVER_PROMOTION_Q_GATE}, >neg_max): {len(promoted_strict_guard_c)}",
        f"Flagged (2-metric dKey+hit4 only): {len(promoted_2metric_dkey_hit4)}",
        "========================================================================================================================",
        "",
        f"  {'Mode':<10} | {'Unit':<25} | {'N':>4} | {'LM':<14} | {'Cov':>4} | {'dKey(Z)':<12} | {'dShf(Z)':<12} | {'hit4(Z)':<13} | {'Status'}",
        "  " + "-" * 134,
    ]
    for key, tr in sorted(target_results.items()):
        dk = tr["delta_bpc_vs_perm_key"]
        ds = tr["delta_bpc_cross_boundary_vs_shuffle"]
        h4 = tr["content_word_hit_rate_ge4"]
        if tr["insufficient_parse_coverage"]:
            out.append(f"  {tr['mode']:<10} | {tr['unit_id']:<25} | {tr['n_tokens']:>4} | {tr['lm_name']:<14} | {tr['parse_coverage_test']:4.2f} | {'NA':<12} | {'NA':<12} | {'NA':<13} | {tr['promotion_status']}")
            continue
        out.append(
            f"  {tr['mode']:<10} | {tr['unit_id']:<25} | {tr['n_tokens']:>4} | {tr['lm_name']:<14} | {tr['parse_coverage_test']:4.2f} | "
            f"{dk['voy_mean']:+5.2f}({dk['z_vs_neg']:+5.1f}) | {ds['voy_mean']:+5.2f}({ds['z_vs_neg']:+5.1f}) | "
            f"{h4['voy_mean']:5.3f}({h4['z_vs_neg']:+5.1f}) | {tr['promotion_status']}"
        )

    out.append("")
    out.append("--- VERBATIM FIRST 5 HELD-OUT DECODED LINES (CALIBRATION CONTROLS VS HEADLINE VOYNICH UNITS, SEED=42) ---")
    ref_s = payload["calibration_reference_first5_samples"]
    for rk in (
        "ModeA_mdl|N6000|latin_celsus_v|S2_verbose_homophonic",
        "ModeA_mdl|N6000|latin_celsus_v|S4_cardan_slot_table",
        "ModeA_mdl|N6000|latin_celsus_v|S6_markov_affix_drift",
        "ModeA_mdl|N6000|latin_celsus_v|Sloane_MS3188",
        "B2a|N6000|latin_celsus_v|S3_naibbe_2025_official",
        "B2a|N6000|it14_tail|S3_naibbe_2025_official_it14",
        "B2a|N6000|latin_celsus_v|S4_cardan_slot_table",
        "B2a|N6000|latin_celsus_v|S6_markov_affix_drift",
        "B2a|N6000|latin_celsus_v|Sloane_MS3188",
    ):
        if rk in ref_s:
            out.append(f"\n[CONTROL] {rk}")
            for rec in ref_s[rk][:5]:
                gt = f" | GT={rec['gt_plaintext'][:70]}" if "gt_plaintext" in rec else ""
                out.append(f"  L{rec['line_idx_holdout']}: CT={rec['ciphertext'][:55]} -> DEC={rec['decoded_segmented'][:70]}{gt}")

    for mode in qualified:
        for uid in ("Voy_ZL3b_QT_B6", "Voy_ZL3b_QM_B1", "Voy_ZL3b_CurrierB_6000", "Voy_ZL3b_CurrierA_6000", "Voy_v101_CurrierB_6000"):
            for lmn in ("latin_celsus_v", "it14_tail", "de_enhg_1490"):
                vk = f"{mode}|{uid}|{lmn}"
                if vk in first5_samples and (lmn == "latin_celsus_v" or uid in ("Voy_ZL3b_QT_B6", "Voy_ZL3b_CurrierB_6000")):
                    out.append(f"\n[VOYNICH] {vk}")
                    for rec in first5_samples[vk][:5]:
                        out.append(f"  L{rec['line_idx_holdout']}: CT={rec['ciphertext'][:55]} -> DEC={rec['decoded_segmented'][:75]}")

    return payload, "\n".join(out) + "\n"


if __name__ == "__main__":
    p, txt = run_track_e4_4()
    RAW_STDOUT_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_STDOUT_DIR / "e4_4_voynich_attack.txt").write_text(txt, encoding="utf-8")
    (E4_DIR / "e4_4_cache.json").write_text(json.dumps(_sanitize_json(p), indent=2) + "\n", encoding="utf-8")
    print("\n".join(txt.splitlines()[:120]))
