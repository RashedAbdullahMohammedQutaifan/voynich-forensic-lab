"""Track E4.3 — 10-Seed Active Solver v3 Calibration & Anti-Hallucination Gate.

Evaluates Mode A (ModeA_mdl, ModeA_slot_fsa) and Mode B (B1, B2a, B2b, B3) across
10 deterministic seeds (42..51) at BOTH N = 6,000 and single-bifolio scale N = 1,200:
  - Positive Controls: S1_monoalphabetic (Pliny Latin), S2_verbose_homophonic (Pliny Latin),
    S3_naibbe_2025_official (Pliny Latin), S3_naibbe_2025_official_it14 (It14 head[:6000]),
    S3_key_switched_bifolio (Pliny Latin: 5 keys of 1,200 at N=6,000 vs 1 key at N=1,200).
  - Negative Controls (Anti-Hallucination Gate): S4_cardan_slot_table, S6_markov_affix_drift,
    and Sloane_MS3188 (4,079 clean tokens max, never looped) evaluated against EVERY active
    target LM (latin_celsus_v, it14_tail, and optional de_enhg_1490).

Hard Qualification Gate for Track E4.4:
  A mode qualifies ONLY if:
    1. Positive recovery power > 0.50 on its target cipher class (gt_char_acc >= 0.50 OR
       gt_bigram_f1 >= 0.35, with held-out delta_bpc_perm_z >= 4.0 and hit_rate_z >= 4.0), AND
    2. 0/10 (0.00) false-decoding rate on S4_cardan_slot_table, S6_markov_affix_drift, and
       Sloane_MS3188 across every active target LM and scale.
  Any mode failing either criterion is tagged GATE_BLOCKED_UNVERIFIED_POWER and excluded from
  primary E4.4 Voynich decryption claims.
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

from experiments.e1_calibration.control_texts import load_control_corpus
from experiments.e4_cryptanalysis import (
    E4_DIR,
    E4_N_NULL_SOLVER,
    E4_SEEDS_10,
    IT14_HEAD_END,
    IT14_TAIL_START,
    RAW_STDOUT_DIR,
    SOLVER_POS_RECOVERY_GATE,
    SOLVER_SCALES,
)
from experiments.e4_cryptanalysis.controls_e4 import (
    LabeledCorpus,
    generate_s1_labeled,
    generate_s2_labeled,
    generate_s3_key_switched_labeled,
    generate_s3_labeled,
    generate_s4_labeled,
    generate_s6_labeled,
    load_all_disjoint_lms,
    load_sloane_labeled,
)
from experiments.e4_cryptanalysis.solver_v3 import get_dense_kn4, run_solver_on_corpus

# Per-worker cached corpora & LMs (avoids pickling LMs/tables per job)
_W_LMS: dict[str, Any] = {}
_W_PLINY: tuple[str, ...] = ()
_W_IT14_HEAD: tuple[str, ...] = ()


def _init_worker() -> None:
    global _W_LMS, _W_PLINY, _W_IT14_HEAD
    _W_LMS = load_all_disjoint_lms(include_optional_third=True)
    for lm in _W_LMS.values():
        get_dense_kn4(lm, word_mode=True)
        get_dense_kn4(lm, word_mode=False)
    _W_PLINY = load_control_corpus("latin_herbal_pliny_nh20").tokens
    _W_IT14_HEAD = load_control_corpus("italian_recipes_sec14").tokens[:IT14_HEAD_END]


def _build_corpus(scheme: str, scale: int, seed: int) -> LabeledCorpus:
    if scheme == "S1_monoalphabetic":
        return generate_s1_labeled(_W_PLINY, n_match=scale, seed=seed)
    if scheme == "S2_verbose_homophonic":
        return generate_s2_labeled(_W_PLINY, n_match=scale, seed=seed)
    if scheme == "S3_naibbe_2025_official":
        return generate_s3_labeled(_W_PLINY, n_match=scale, seed=seed, language="Latin", corpus_id="S3_naibbe_2025_official")
    if scheme == "S3_naibbe_2025_official_it14":
        return generate_s3_labeled(
            _W_IT14_HEAD, n_match=scale, seed=seed, language="Italian_14c", corpus_id="S3_naibbe_2025_official_it14"
        )
    if scheme == "S3_key_switched_bifolio":
        return generate_s3_key_switched_labeled(_W_PLINY, n_match=scale, seed=seed, block_size=1200)
    if scheme == "S4_cardan_slot_table":
        return generate_s4_labeled(n_match=scale, seed=seed)
    if scheme == "S6_markov_affix_drift":
        return generate_s6_labeled(n_match=scale, seed=seed)
    if scheme == "Sloane_MS3188":
        return load_sloane_labeled(n_match=scale, seed=seed)
    raise ValueError(f"Unknown scheme: {scheme}")


def _worker_run_job(job: tuple[str, int, str, str, int, int, int | None, int | None, bool]) -> dict[str, Any]:
    mode, scale, lm_name, scheme, seed, n_null, n_rest, sa_st, keep_samples = job
    corp = _build_corpus(scheme, scale, seed)
    lm = _W_LMS[lm_name]
    res = run_solver_on_corpus(corp, lm, mode=mode, seed=seed, n_null=n_null, n_restarts=n_rest, sa_steps=sa_st)
    res["scale"] = int(scale)
    res["scheme"] = scheme
    res["max_token_index_consumed"] = corp.metadata.get("max_token_index_consumed")
    if not keep_samples:
        res["eval"].pop("first5_heldout_samples", None)
    # Trim verbose inventory candidates except seed 42
    if not keep_samples:
        res.pop("inventory_candidates", None)
    return res


def _is_false_decoding(ev: dict[str, Any], *, is_mode_b: bool) -> bool:
    """Strict self-calibrated false-decoding indicator on a negative control (zero language)."""
    hit4 = ev.get("content_word_hit_rate_ge4", 0.0)
    z_key = ev.get("delta_bpc_perm_z", 0.0)
    z_hit = ev.get("hit_rate_z_vs_perm_key", 0.0)
    z_shf = ev.get("delta_bpc_shuffle_z", 0.0)
    d_shf = ev.get("delta_bpc_cross_boundary_vs_shuffle", 0.0)
    n_let = ev.get("n_distinct_letters_used", 0)
    if not (math.isfinite(hit4) and math.isfinite(z_key) and math.isfinite(z_hit)):
        return False
    # Must be non-collapsed (n_let >= 10), have substantial real content-word hits (>= 0.15),
    # and clear key-perm Z >= 4.0 on both bpc and hit rate; for Mode B also require genuine
    # cross-boundary stream continuity (d_shf >= 0.50 and z_shf >= 4.0)!
    base = (n_let >= 10) and (hit4 >= 0.15) and (z_key >= 4.0) and (z_hit >= 4.0)
    if is_mode_b:
        return bool(base and math.isfinite(z_shf) and z_shf >= 4.0 and d_shf >= 0.50)
    return bool(base)


def _is_positive_recovery(ev: dict[str, Any], *, is_mode_b: bool) -> bool:
    ca = ev.get("gt_char_acc", float("nan"))
    bf = ev.get("gt_bigram_f1", float("nan"))
    z_key = ev.get("delta_bpc_perm_z", 0.0)
    z_hit = ev.get("hit_rate_z_vs_perm_key", 0.0)
    if not (math.isfinite(ca) and math.isfinite(bf) and math.isfinite(z_key) and math.isfinite(z_hit)):
        return False
    acc_ok = (ca >= SOLVER_POS_RECOVERY_GATE) or (bf >= 0.35)
    sig_ok = (z_key >= 4.0) and (z_hit >= 4.0)
    return bool(acc_ok and sig_ok)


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


def run_track_e4_3(
    *,
    seeds: tuple[int, ...] = E4_SEEDS_10,
    scales: tuple[int, ...] = SOLVER_SCALES,
    n_null: int = E4_N_NULL_SOLVER,
    max_workers: int | None = None,
) -> tuple[dict[str, Any], str]:
    """Run full 10-seed calibration across Mode A and Mode B (B1, B2a, B2b, B3)."""
    t_start = time.perf_counter()
    pliny = load_control_corpus("latin_herbal_pliny_nh20")
    celsus = load_control_corpus("latin_pharma_celsus_v")
    it14 = load_control_corpus("italian_recipes_sec14")
    lms = load_all_disjoint_lms(include_optional_third=True)
    lm_names = list(lms.keys())
    assert pliny.sha256 != celsus.sha256, "Pliny and Celsus must be strictly distinct documents!"
    assert IT14_HEAD_END < IT14_TAIL_START, "It14 head and tail must be strictly disjoint!"

    neg_schemes = ("S4_cardan_slot_table", "S6_markov_affix_drift", "Sloane_MS3188")

    # Build deterministic job schedule (positive + all-LM negative controls)
    jobs: list[tuple[str, int, str, str, int, int, int | None, int | None, bool]] = []

    def _add(mode: str, scale: int, lm_name: str, scheme: str, n_rest: int | None = None, sa_st: int | None = None) -> None:
        for s in seeds:
            keep = (s == seeds[0]) and (scale == 6000) and (
                (scheme in ("S1_monoalphabetic", "S2_verbose_homophonic", "S3_naibbe_2025_official", "S3_naibbe_2025_official_it14", "S3_key_switched_bifolio"))
                or (scheme in neg_schemes and lm_name == "latin_celsus_v")
            )
            jobs.append((mode, scale, lm_name, scheme, int(s), n_null, n_rest, sa_st, keep))

    for sc in scales:
        # Mode A (Unigram-MDL & secondary Slot-FSA)
        for sch in ("S1_monoalphabetic", "S2_verbose_homophonic", "S3_naibbe_2025_official"):
            _add("ModeA_mdl", sc, "latin_celsus_v", sch, 10, 5500)
        for sch in ("S2_verbose_homophonic", "S3_naibbe_2025_official"):
            _add("ModeA_slot_fsa", sc, "latin_celsus_v", sch, 10, 5500)
        for lmn in lm_names:
            for nsch in neg_schemes:
                _add("ModeA_mdl", sc, lmn, nsch, 10, 5500)
                _add("ModeA_slot_fsa", sc, lmn, nsch, 10, 5500)

        # Mode B (B1, B2a, B2b, B3)
        for mv, nr, ss in (("B1", None, None), ("B2a", 14, 6000), ("B2b", 8, 14000), ("B3", 8, 14000)):
            _add(mv, sc, "latin_celsus_v", "S3_naibbe_2025_official", nr, ss)
            _add(mv, sc, "it14_tail", "S3_naibbe_2025_official_it14", nr, ss)
            _add(mv, sc, "latin_celsus_v", "S3_key_switched_bifolio", nr, ss)
            for lmn in lm_names:
                for nsch in neg_schemes:
                    _add(mv, sc, lmn, nsch, nr, ss)

    workers = max_workers if max_workers is not None else min(10, max(1, (os.cpu_count() or 2) - 2))
    print(f"[E4.3] Launching {len(jobs)} calibration runs across {workers} workers (LMs={lm_names})...", flush=True)

    results: list[dict[str, Any]] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
            for idx, r in enumerate(ex.map(_worker_run_job, jobs, chunksize=2), start=1):
                results.append(r)
                if idx % 100 == 0 or idx == len(jobs):
                    print(f"  [E4.3] Completed {idx}/{len(jobs)} runs ({time.perf_counter()-t_start:.1f}s)", flush=True)
    else:
        _init_worker()
        for idx, j in enumerate(jobs, start=1):
            results.append(_worker_run_job(j))

    # Group runs by (mode, scale, lm_name, scheme)
    grouped: dict[tuple[str, int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        grouped[(r["mode"], int(r["scale"]), r["lm_name"], r["scheme"])].append(r)

    max_it14_consumed = 0
    for r in results:
        if r["scheme"] == "S3_naibbe_2025_official_it14" and r.get("max_token_index_consumed") is not None:
            max_it14_consumed = max(max_it14_consumed, int(r["max_token_index_consumed"]))
    assert max_it14_consumed < IT14_TAIL_START, f"It14 leakage: {max_it14_consumed} >= {IT14_TAIL_START}"

    summary_table: dict[str, dict[str, Any]] = {}
    reference_samples: dict[str, list[dict[str, str]]] = {}
    for (mode, sc, lmn, sch), runs in sorted(grouped.items()):
        runs.sort(key=lambda x: x["seed"])
        is_mb = mode in {"B1", "B2a", "B2b", "B3"}
        is_neg = sch in neg_schemes
        evs = [r["eval"] for r in runs]
        rec_hits = sum(1 for e in evs if _is_positive_recovery(e, is_mode_b=is_mb)) if not is_neg else 0
        fp_hits = sum(1 for e in evs if _is_false_decoding(e, is_mode_b=is_mb)) if is_neg else 0
        key = f"{mode}|N{sc}|{lmn}|{sch}"
        entry = {
            "mode": mode,
            "scale": sc,
            "lm_name": lmn,
            "scheme": sch,
            "is_negative_control": is_neg,
            "n_seeds": len(runs),
            "parse_coverage_test_mean": float(np.mean([r["parse_coverage_test"] for r in runs])),
            "runtime_sec_mean": float(np.mean([r["runtime_sec"] for r in runs])),
            "n_distinct_letters_mean": float(np.mean([e.get("n_distinct_letters_used", 0) for e in evs])),
            "output_sym_kl_mean": float(np.mean([e.get("output_unigram_sym_kl", float("nan")) for e in evs])),
            "gt_char_acc": _mean_sd_max([e.get("gt_char_acc") for e in evs]),
            "gt_norm_edit_sim": _mean_sd_max([e.get("gt_norm_edit_sim") for e in evs]),
            "gt_bigram_f1": _mean_sd_max([e.get("gt_bigram_f1") for e in evs]),
            "gt_exact_tok_acc": _mean_sd_max([e.get("gt_exact_tok_acc") for e in evs]),
            "heldout_4g_bpc": _mean_sd_max([e.get("heldout_4g_bpc") for e in evs]),
            "delta_bpc_vs_perm_key": _mean_sd_max([e.get("delta_bpc_vs_perm_key") for e in evs]),
            "delta_bpc_perm_z": _mean_sd_max([e.get("delta_bpc_perm_z") for e in evs]),
            "delta_bpc_cross_boundary_vs_shuffle": _mean_sd_max([e.get("delta_bpc_cross_boundary_vs_shuffle") for e in evs]),
            "delta_bpc_shuffle_z": _mean_sd_max([e.get("delta_bpc_shuffle_z") for e in evs]),
            "content_word_hit_rate_ge4": _mean_sd_max([e.get("content_word_hit_rate_ge4") for e in evs]),
            "hit_rate_z_vs_perm_key": _mean_sd_max([e.get("hit_rate_z_vs_perm_key") for e in evs]),
            "longest_valid_phrase_words": _mean_sd_max([e.get("longest_valid_phrase_words") for e in evs]),
            "recovery_count": int(rec_hits) if not is_neg else None,
            "recovery_power": float(rec_hits / len(runs)) if not is_neg else None,
            "fp_count": int(fp_hits) if is_neg else None,
            "fp_rate": float(fp_hits / len(runs)) if is_neg else None,
        }
        if mode == "B3" and sch in ("S3_naibbe_2025_official", "S3_naibbe_2025_official_it14"):
            bfs = [r["blind_factorization"] for r in runs if r.get("blind_factorization")]
            if bfs:
                entry["blind_factorization_summary"] = {
                    "u_prec_mean": float(np.mean([b["eval_vs_naibbe_u_prec"] for b in bfs])),
                    "u_rec_mean": float(np.mean([b["eval_vs_naibbe_u_rec"] for b in bfs])),
                    "ps_exact_acc_mean": float(np.mean([b["eval_vs_naibbe_ps_exact_acc"] for b in bfs])),
                }
        # Persist per-seed values for negative controls (needed for empirical Z/ceiling checks in E4.4)
        if is_neg:
            entry["seed_values"] = {
                "delta_bpc_vs_perm_key": [e.get("delta_bpc_vs_perm_key") for e in evs],
                "delta_bpc_cross_boundary_vs_shuffle": [e.get("delta_bpc_cross_boundary_vs_shuffle") for e in evs],
                "content_word_hit_rate_ge4": [e.get("content_word_hit_rate_ge4") for e in evs],
            }
        summary_table[key] = entry
        for r in runs:
            if "first5_heldout_samples" in r["eval"] and r["eval"]["first5_heldout_samples"]:
                reference_samples[key] = r["eval"]["first5_heldout_samples"]

    # Build negative-control ceilings per (mode, scale, lm_name) across ALL 3 negative controls (S4, S6, Sloane)
    neg_ceilings: dict[str, dict[str, Any]] = {}
    all_modes = ("ModeA_mdl", "ModeA_slot_fsa", "B1", "B2a", "B2b", "B3")
    for mode in all_modes:
        for sc in scales:
            for lmn in lm_names:
                dk_all, ds_all, h4_all = [], [], []
                per_neg = {}
                for nsch in neg_schemes:
                    en = summary_table[f"{mode}|N{sc}|{lmn}|{nsch}"]
                    sv = en["seed_values"]
                    dk_all.extend([v for v in sv["delta_bpc_vs_perm_key"] if v is not None and math.isfinite(v)])
                    ds_all.extend([v for v in sv["delta_bpc_cross_boundary_vs_shuffle"] if v is not None and math.isfinite(v)])
                    h4_all.extend([v for v in sv["content_word_hit_rate_ge4"] if v is not None and math.isfinite(v)])
                    per_neg[nsch] = {
                        "fp_count": en["fp_count"],
                        "dKey_max": en["delta_bpc_vs_perm_key"]["max"],
                        "dShf_max": en["delta_bpc_cross_boundary_vs_shuffle"]["max"],
                        "hit4_max": en["content_word_hit_rate_ge4"]["max"],
                    }
                neg_ceilings[f"{mode}|N{sc}|{lmn}"] = {
                    "pooled_delta_bpc_vs_perm_key": _mean_sd_max(dk_all),
                    "pooled_delta_bpc_cross_boundary_vs_shuffle": _mean_sd_max(ds_all),
                    "pooled_content_word_hit_rate_ge4": _mean_sd_max(h4_all),
                    "per_negative": per_neg,
                    "total_fp_across_30_runs": sum(per_neg[x]["fp_count"] for x in neg_schemes),
                }

    # Mode Qualification Gate
    target_pos_scheme = {
        "ModeA_mdl": "S2_verbose_homophonic",
        "ModeA_slot_fsa": "S2_verbose_homophonic",
        "B1": "S3_naibbe_2025_official",
        "B2a": "S3_naibbe_2025_official",
        "B2b": "S3_naibbe_2025_official",
        "B3": "S3_naibbe_2025_official",
    }
    mode_gate: dict[str, Any] = {}
    qualified_modes: list[str] = []
    blocked_modes: list[str] = []
    for mode in all_modes:
        tsch = target_pos_scheme[mode]
        p6 = summary_table[f"{mode}|N6000|latin_celsus_v|{tsch}"]["recovery_power"]
        p12 = summary_table[f"{mode}|N1200|latin_celsus_v|{tsch}"]["recovery_power"]
        tot_fp = sum(
            neg_ceilings[f"{mode}|N{sc}|{lmn}"]["total_fp_across_30_runs"]
            for sc in scales for lmn in lm_names
        )
        max_neg_runs = len(scales) * len(lm_names) * 3 * len(seeds)
        ok = (p6 is not None and p6 > SOLVER_POS_RECOVERY_GATE) and (tot_fp == 0)
        mode_gate[mode] = {
            "target_positive_scheme": tsch,
            "power_N6000": p6,
            "power_N1200": p12,
            "total_fp_count": int(tot_fp),
            "total_neg_runs": int(max_neg_runs),
            "fp_rate": float(tot_fp / max_neg_runs),
            "qualified": bool(ok),
            "status": "QUALIFIED_FOR_E4_4" if ok else "GATE_BLOCKED_UNVERIFIED_POWER",
        }
        if ok:
            qualified_modes.append(mode)
        else:
            blocked_modes.append(mode)

    # Guard B: Explicit single-bifolio vs pooled key-switched S3 contrast
    ks_contrast = {}
    for mv in ("B1", "B2a", "B2b", "B3"):
        r12 = summary_table[f"{mv}|N1200|latin_celsus_v|S3_key_switched_bifolio"]
        r6 = summary_table[f"{mv}|N6000|latin_celsus_v|S3_key_switched_bifolio"]
        ks_contrast[mv] = {
            "single_key_N1200_char_acc": r12["gt_char_acc"]["mean"],
            "single_key_N1200_power": r12["recovery_power"],
            "pooled_5key_N6000_char_acc": r6["gt_char_acc"]["mean"],
            "pooled_5key_N6000_power": r6["recovery_power"],
            "delta_char_acc_1200_minus_6000": (
                r12["gt_char_acc"]["mean"] - r6["gt_char_acc"]["mean"]
                if (math.isfinite(r12["gt_char_acc"]["mean"]) and math.isfinite(r6["gt_char_acc"]["mean"]))
                else float("nan")
            ),
        }

    # Check also S3 on Mode A vs B (Guard A)
    payload = {
        "track": "E4.3",
        "config": {
            "seeds": list(seeds),
            "scales": list(scales),
            "n_null": n_null,
            "active_lms": lm_names,
            "pos_recovery_gate": SOLVER_POS_RECOVERY_GATE,
            "total_jobs": len(jobs),
            "total_runtime_sec": round(time.perf_counter() - t_start, 2),
        },
        "zero_leakage_provenance": {
            "pliny_nh20_sha256": pliny.sha256,
            "celsus_v_sha256": celsus.sha256,
            "pliny_ne_celsus": pliny.sha256 != celsus.sha256,
            "it14_source_sha256": it14.sha256,
            "it14_head_range": [0, IT14_HEAD_END - 1],
            "it14_tail_range": [IT14_TAIL_START, len(it14.tokens) - 1],
            "it14_safety_buffer_tokens": IT14_TAIL_START - IT14_HEAD_END,
            "max_it14_token_index_consumed": max_it14_consumed,
            "it14_strictly_disjoint": max_it14_consumed < IT14_TAIL_START,
            "lms": {
                k: {
                    "language": v.language,
                    "source_sha256": v.source_sha256,
                    "n_tokens": v.n_tokens,
                    "n_chars": v.n_chars,
                    "lex_ge4_size": len(v.lex_ge4),
                    "token_range_note": v.token_range_note,
                }
                for k, v in lms.items()
            },
        },
        "mode_qualification_gate": mode_gate,
        "qualified_modes": qualified_modes,
        "blocked_modes": blocked_modes,
        "key_switched_s3_contrast": ks_contrast,
        "negative_control_ceilings": neg_ceilings,
        "summary_table": summary_table,
        "reference_first5_samples": reference_samples,
    }

    # Format clean raw stdout log
    out: list[str] = [
        "======================================================================================================================",
        "EXPERIMENT E4 — TRACK E4.3: 10-SEED ACTIVE SOLVER v3 CALIBRATION & ANTI-HALLUCINATION GATE",
        f"Seeds: {list(seeds)} (10) | Scales: {list(scales)} | Null perms: {n_null} (key & shuffle) | Active LMs: {lm_names}",
        f"Total Runs: {len(jobs)} | Runtime: {payload['config']['total_runtime_sec']:.1f}s",
        "======================================================================================================================",
        "",
        "--- 0. ZERO-LEAKAGE PROVENANCE ---",
        f"  Pliny NH XX != Celsus V SHA256 : {pliny.sha256 != celsus.sha256} ({pliny.sha256[:12]} vs {celsus.sha256[:12]})",
        f"  It14 head[0..{IT14_HEAD_END-1}] vs tail[{IT14_TAIL_START}..{len(it14.tokens)-1}] : max_consumed={max_it14_consumed} (disjoint={max_it14_consumed < IT14_TAIL_START})",
        "",
        "--- 1. MODE QUALIFICATION GATE (Pos Power > 0.50 AND 0 FP across S4/S6/Sloane x all LMs x both scales) ---",
    ]
    for mode, g in mode_gate.items():
        out.append(
            f"  {mode:<15} | target={g['target_positive_scheme']:<24} | Pwr@6000={g['power_N6000']:.2f} | "
            f"Pwr@1200={g['power_N1200']:.2f} | FP={g['total_fp_count']:>2}/{g['total_neg_runs']} | {g['status']}"
        )
    out.append(f"  QUALIFIED: {qualified_modes} | BLOCKED: {blocked_modes}")

    out.extend([
        "",
        "--- 2. GUARD B: SINGLE-BIFOLIO (1-KEY N=1200) VS POOLED KEY-SWITCHED (5-KEY N=6000) S3 CONTRAST ---",
    ])
    for mv, kc in ks_contrast.items():
        out.append(
            f"  {mv:<4}: 1-key N=1200 chAcc={kc['single_key_N1200_char_acc']:.3f} (pwr={kc['single_key_N1200_power']:.2f}) | "
            f"5-key N=6000 chAcc={kc['pooled_5key_N6000_char_acc']:.3f} (pwr={kc['pooled_5key_N6000_power']:.2f}) | "
            f"delta={kc['delta_char_acc_1200_minus_6000']:+.3f}"
        )

    out.extend([
        "",
        "--- 3. CALIBRATION POWER TABLE (10-SEED MEAN +/- SD; LATIN / IT14 / NEGATIVE CEILINGS) ---",
        f"  {'Mode':<14} | {'N':>4} | {'LM':<14} | {'Scheme':<28} | {'Cov':>4} | {'chAcc':>6} | {'bgF1':>5} | {'dKey':>6} | {'dShf':>6} | {'hit4':>5} | {'Pwr/FP'}",
        "  " + "-" * 124,
    ])
    for key, en in summary_table.items():
        if en["is_negative_control"] and en["lm_name"] != "latin_celsus_v":
            continue
        ca = f"{en['gt_char_acc']['mean']:.3f}" if math.isfinite(en["gt_char_acc"]["mean"]) else "  NA "
        bf = f"{en['gt_bigram_f1']['mean']:.3f}" if math.isfinite(en["gt_bigram_f1"]["mean"]) else "  NA "
        pf = f"FP={en['fp_count']}/10" if en["is_negative_control"] else f"Pwr={en['recovery_power']:.2f}"
        dk = en["delta_bpc_vs_perm_key"]["mean"]
        ds = en["delta_bpc_cross_boundary_vs_shuffle"]["mean"]
        h4 = en["content_word_hit_rate_ge4"]["mean"]
        dk_s = f"{dk:+6.2f}" if math.isfinite(dk) else "   NA "
        ds_s = f"{ds:+6.2f}" if math.isfinite(ds) else "   NA "
        out.append(
            f"  {en['mode']:<14} | {en['scale']:>4} | {en['lm_name']:<14} | {en['scheme']:<28} | "
            f"{en['parse_coverage_test_mean']:4.2f} | {ca:>6} | {bf:>5} | {dk_s} | {ds_s} | {h4:5.3f} | {pf}"
        )

    out.extend([
        "",
        "--- 4. NEGATIVE-CONTROL CEILINGS ACROSS ALL ACTIVE LMs (MAX OF 30 RUNS: S4 + S6 + Sloane) ---",
    ])
    for k, nc in sorted(neg_ceilings.items()):
        out.append(
            f"  {k:<36} | FP={nc['total_fp_across_30_runs']:>2}/30 | "
            f"dKey_max={nc['pooled_delta_bpc_vs_perm_key']['max']:+5.2f} | "
            f"dShf_max={nc['pooled_delta_bpc_cross_boundary_vs_shuffle']['max']:+5.2f} | "
            f"hit4_max={nc['pooled_content_word_hit_rate_ge4']['max']:.3f}"
        )

    return payload, "\n".join(out) + "\n"


if __name__ == "__main__":
    p, txt = run_track_e4_3()
    RAW_STDOUT_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_STDOUT_DIR / "e4_3_solver_cal.txt").write_text(txt, encoding="utf-8")
    (E4_DIR / "e4_3_cache.json").write_text(json.dumps(_sanitize_json(p), indent=2) + "\n", encoding="utf-8")
    print(txt)
