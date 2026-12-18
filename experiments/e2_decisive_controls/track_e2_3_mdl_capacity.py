"""Track E2.3 — Residual Information Capacity Ceiling (Bits/Page & Two-Part MDL vs 5g KN).

Evaluates strictly out-of-sample on disjoint held-in / held-out folio folds (zero folio leakage):
  1. Compact 10-State Voynich Slot-FSA (TenStateSlotFSA, properly normalized over Sigma^*)
  2. Alphabet-Agnostic 10-State Learned FSA (LearnedTenStateFSA, batch NumPy EM) evaluated
     apples-to-apples across ALL corpora: Voynich ZL3b-n, Voynich v101, Within-Word
     Character-Shuffled Voynich, S3_naibbe_2025_official (Pliny & 14c Italian),
     S4_cardan_slot_table, and S5_diplomatic_latin.
  3. Character-level 5-gram Kneser-Ney LM (GlyphKneserNeyLM) on identical folds.
  4. Residual free-choice entropy H(Text | 10-State FSA) in bits/token and bits/page
     (empirical folio-level OOS sum + standardized 165-token page + equivalent Latin
     plaintext chars/page) across H1..H5 and Currier A/B.
"""

from __future__ import annotations

import math
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from experiments.e1_calibration.control_texts import load_control_corpus
from experiments.e1_calibration.schemes import (
    generate_s3_naibbe,
    generate_s4_cardan_slot_table,
    generate_s5_diplomatic_latin,
)
from experiments.e2_decisive_controls import (
    E2_N_FOLDS,
    E2_N_MATCH,
    E2_N_PERMS,
    E2_SEEDS,
    E2_STANDARD_PAGE_TOKENS,
)
from experiments.e2_decisive_controls.common import (
    CANONICAL_V101_PATH,
    CANONICAL_ZL_PATH,
    GlyphKneserNeyLM,
    LearnedTenStateFSA,
    TenStateSlotFSA,
    assign_pseudo_folios,
    extract_clean_running_lines,
    load_canonical,
    make_folio_folds,
    mean_sd,
    shuffle_chars_within_words,
    slice_exact_n_lines,
    tokenize_glyphs,
)
from voynich_lab.ledger import perm_p_bound


def _folio_tokens_dict(
    canonical_data: dict[str, Any],
    *,
    currier: str | None = None,
    hand: str | None = None,
    running_text_only: bool = True,
) -> dict[str, list[str]]:
    by_fol: dict[str, list[str]] = defaultdict(list)
    for t in canonical_data["tokens"]:
        if t["has_illegible"]:
            continue
        if running_text_only and not t["is_running_text"]:
            continue
        if currier is not None and t["currier"] != currier:
            continue
        if hand is not None and t["hand"] != hand:
            continue
        tok = str(t["token"])
        if tok:
            by_fol[str(t["folio"])].append(tok)
    return dict(sorted(by_fol.items()))


def evaluate_folio_kfold_cv(
    folio_to_tokens: dict[str, list[str]],
    *,
    alphabet: str,
    seed: int,
    n_folds: int = E2_N_FOLDS,
    run_slot_fsa: bool = True,
    run_learned_fsa: bool = True,
    run_5g_kn: bool = True,
    slot_em_iters: int = 10,
    learned_em_iters: int = 15,
) -> dict[str, Any]:
    """Run strict disjoint whole-folio K-fold CV and compute exact two-part MDL & per-folio Bits/Page."""
    folio_ids = sorted(folio_to_tokens.keys())
    eff_folds = min(n_folds, len(folio_ids))
    folds = make_folio_folds(folio_ids, n_folds=eff_folds, seed=seed)

    max_folio_overlap = 0
    total_tokens = 0
    total_word_chars = 0
    total_events_eos = 0

    slot_nll_total = 0.0
    slot_cov_toks = 0
    slot_model_costs: list[float] = []
    slot_k_effs: list[int] = []

    learned_nll_total = 0.0
    learned_model_costs: list[float] = []
    learned_k_effs: list[int] = []

    kn_nll_total = 0.0
    kn_model_costs: list[float] = []
    kn_k_effs: list[int] = []

    per_folio_oos: dict[str, dict[str, Any]] = {}

    for fold_idx, (train_folios, test_folios) in enumerate(folds):
        overlap = len(train_folios & test_folios)
        if overlap > max_folio_overlap:
            max_folio_overlap = overlap
        assert overlap == 0, f"Folio leakage in fold {fold_idx}: overlap={overlap}"

        train_words = [w for f in sorted(train_folios) for w in folio_to_tokens[f]]
        test_words = [w for f in sorted(test_folios) for w in folio_to_tokens[f]]
        train_gw = [tokenize_glyphs(w, alphabet) for w in train_words]
        test_gw = [tokenize_glyphs(w, alphabet) for w in test_words]

        total_tokens += len(test_words)
        total_word_chars += sum(len(gw) for gw in test_gw)
        total_events_eos += sum(len(gw) + 1 for gw in test_gw)

        slot_model: TenStateSlotFSA | None = None
        if run_slot_fsa:
            slot_model = TenStateSlotFSA(alpha=0.5, em_iters=slot_em_iters).fit(train_words)
            s_eval = slot_model.evaluate_words(test_words)
            slot_nll_total += s_eval["data_nll_bits"]
            slot_cov_toks += int(round(s_eval["raw_coverage_pct"] * s_eval["n_tokens"] / 100.0))
            slot_model_costs.append(s_eval["model_cost_bits"])
            slot_k_effs.append(s_eval["k_eff_params"])

        learned_model: LearnedTenStateFSA | None = None
        if run_learned_fsa:
            learned_model = LearnedTenStateFSA(
                n_emit_states=8, em_iters=learned_em_iters, alpha=0.5, seed=seed * 17 + fold_idx
            ).fit(train_gw)
            l_eval = learned_model.evaluate_words(test_gw)
            learned_nll_total += l_eval["data_nll_bits"]
            learned_model_costs.append(l_eval["model_cost_bits"])
            learned_k_effs.append(l_eval["k_eff_params"])

        kn_model: GlyphKneserNeyLM | None = None
        if run_5g_kn:
            kn_model = GlyphKneserNeyLM(order=5, discount=0.75)
            kn_model.fit(train_gw)
            k_eval = kn_model.evaluate_words(test_gw)
            kn_nll_total += k_eval["data_nll_bits"]
            kn_model_costs.append(k_eval["model_cost_bits"])
            kn_k_effs.append(k_eval["k_eff_params"])

        # Per-folio exact held-out Bits/Page (zero leakage: scored ONLY when folio is in test_folios)
        for fid in sorted(test_folios):
            fw = folio_to_tokens[fid]
            fgw = [tokenize_glyphs(w, alphabet) for w in fw]
            entry: dict[str, Any] = {
                "folio": fid,
                "n_tokens": len(fw),
                "n_events_with_eos": sum(len(g) + 1 for g in fgw),
            }
            if slot_model is not None:
                sf = slot_model.evaluate_words(fw)
                entry["slot_fsa_bits_page"] = sf["data_nll_bits"]
                entry["slot_fsa_bits_per_token"] = sf["bits_per_token"]
                entry["slot_fsa_bpc_eos"] = sf["bpc_with_eos"]
                entry["slot_fsa_cov_pct"] = sf["raw_coverage_pct"]
            if learned_model is not None:
                lf = learned_model.evaluate_words(fgw)
                entry["learned_fsa_bits_page"] = lf["data_nll_bits"]
                entry["learned_fsa_bits_per_token"] = lf["bits_per_token"]
                entry["learned_fsa_bpc_eos"] = lf["bpc_with_eos"]
            if kn_model is not None:
                kf = kn_model.evaluate_words(fgw)
                entry["kn5_bits_page"] = kf["data_nll_bits"]
                entry["kn5_bits_per_token"] = kf["bits_per_token"]
                entry["kn5_bpc_eos"] = kf["bpc_with_eos"]
            per_folio_oos[fid] = entry

    def _pack_model(nll: float, m_costs: list[float], k_effs: list[int], cov_toks: int | None = None) -> dict[str, Any]:
        bpc_eos = nll / total_events_eos
        bpc_word = nll / total_word_chars
        bits_tok = nll / total_tokens
        assert abs(bits_tok - bpc_eos * (total_events_eos / total_tokens)) < 1e-9
        m_cost = float(np.mean(m_costs))
        tot_mdl = nll + m_cost
        assert abs(tot_mdl - (nll + m_cost)) < 1e-9
        out: dict[str, Any] = {
            "data_nll_bits": float(nll),
            "bpc_with_eos": float(bpc_eos),
            "bpc_word_chars": float(bpc_word),
            "ppl_with_eos": float(2.0 ** bpc_eos),
            "bits_per_token": float(bits_tok),
            "bits_per_std165_page": float(bits_tok * E2_STANDARD_PAGE_TOKENS),
            "k_eff_params_mean": float(np.mean(k_effs)),
            "model_cost_bits": m_cost,
            "total_mdl_bits": float(tot_mdl),
            "total_mdl_bpc": float(tot_mdl / total_events_eos),
        }
        if cov_toks is not None:
            out["raw_coverage_pct"] = float(100.0 * cov_toks / total_tokens)
        return out

    result: dict[str, Any] = {
        "alphabet": alphabet,
        "seed": seed,
        "n_folds": eff_folds,
        "n_folios": len(folio_ids),
        "max_train_test_folio_overlap": max_folio_overlap,
        "n_tokens": total_tokens,
        "n_word_chars": total_word_chars,
        "n_events_with_eos": total_events_eos,
        "mean_chars_per_token": float(total_word_chars / total_tokens),
        "per_folio_oos": per_folio_oos,
    }
    if run_slot_fsa:
        result["slot_fsa"] = _pack_model(slot_nll_total, slot_model_costs, slot_k_effs, slot_cov_toks)
    if run_learned_fsa:
        result["learned_fsa"] = _pack_model(learned_nll_total, learned_model_costs, learned_k_effs)
    if run_5g_kn:
        result["kn5"] = _pack_model(kn_nll_total, kn_model_costs, kn_k_effs)
    return result


def _summarize_seed_cvs(cv_runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate 10-seed K-fold CV runs cleanly with Mean +/- SD and exact leakage verification."""
    out: dict[str, Any] = {
        "n_seeds": len(cv_runs),
        "n_tokens": cv_runs[0]["n_tokens"],
        "n_folios": cv_runs[0]["n_folios"],
        "max_folio_overlap_all_seeds": max(r["max_train_test_folio_overlap"] for r in cv_runs),
        "mean_chars_per_token": cv_runs[0]["mean_chars_per_token"],
    }
    for mkey in ("slot_fsa", "learned_fsa", "kn5"):
        if mkey not in cv_runs[0]:
            continue
        sub: dict[str, Any] = {}
        for field in (
            "bpc_with_eos",
            "bpc_word_chars",
            "ppl_with_eos",
            "bits_per_token",
            "bits_per_std165_page",
            "k_eff_params_mean",
            "model_cost_bits",
            "data_nll_bits",
            "total_mdl_bits",
            "total_mdl_bpc",
            "raw_coverage_pct",
        ):
            if field in cv_runs[0][mkey]:
                mu, sd = mean_sd([r[mkey][field] for r in cv_runs])
                sub[f"{field}_mean"] = mu
                sub[f"{field}_sd"] = sd
        out[mkey] = sub

    # Aggregate empirical folio-level Bits/Page from seed 0 (every folio evaluated strictly held-out once)
    pf = list(cv_runs[0]["per_folio_oos"].values())
    folio_stats: dict[str, Any] = {
        "tokens_per_folio_mean": float(np.mean([x["n_tokens"] for x in pf])),
        "tokens_per_folio_median": float(np.median([x["n_tokens"] for x in pf])),
    }
    for key_prefix in ("slot_fsa", "learned_fsa", "kn5"):
        col = f"{key_prefix}_bits_page"
        if col in pf[0]:
            vals = np.array([x[col] for x in pf], dtype=float)
            folio_stats[f"{key_prefix}_bits_page_mean"] = float(np.mean(vals))
            folio_stats[f"{key_prefix}_bits_page_sd"] = float(np.std(vals, ddof=1 if len(vals) > 1 else 0))
            folio_stats[f"{key_prefix}_bits_page_median"] = float(np.median(vals))
            folio_stats[f"{key_prefix}_bits_page_iqr"] = [
                float(np.percentile(vals, 25)),
                float(np.percentile(vals, 75)),
            ]
            folio_stats[f"{key_prefix}_bits_page_min_max"] = [float(np.min(vals)), float(np.max(vals))]
    out["empirical_folio_capacity"] = folio_stats
    return out


def _paired_sign_perm_test(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    seed: int,
    n_perms: int = E2_N_PERMS,
) -> dict[str, Any]:
    """Paired permutation test on mean(vals_b - vals_a) > 0 (e.g., Shuffled bpc > Real bpc)."""
    diffs = np.asarray(vals_b, dtype=float) - np.asarray(vals_a, dtype=float)
    obs = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    n = len(diffs)
    signs = rng.choice([-1.0, 1.0], size=(n_perms, n))
    null_means = (signs * diffs[None, :]).mean(axis=1)
    k_ge = int(np.sum(null_means >= obs - 1e-12))
    p_val, p_str = perm_p_bound(k_ge, n_perms)
    return {"mean_diff": obs, "sd_diff": float(np.std(diffs, ddof=1 if n > 1 else 0)), "perm_p": p_val, "perm_p_str": p_str}


def _e2_3_seed_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    """Top-level Windows-picklable worker executing one deterministic seed of E2.3."""
    (
        seed,
        n_match,
        n_folds,
        fol_b,
        fol_a,
        hand_fmaps,
        zl_b_6k,
        zl_a_6k,
        v1_b_6k,
        pliny_tokens,
        italian_tokens,
    ) = args

    voy_b = evaluate_folio_kfold_cv(fol_b, alphabet="eva", seed=seed, n_folds=n_folds)
    fol_b_shuf = {
        fid: shuffle_chars_within_words(toks, alphabet="eva", seed=seed * 97 + idx)
        for idx, (fid, toks) in enumerate(sorted(fol_b.items()))
    }
    voy_b_shuf = evaluate_folio_kfold_cv(fol_b_shuf, alphabet="eva", seed=seed, n_folds=n_folds)

    voy_a = evaluate_folio_kfold_cv(fol_a, alphabet="eva", seed=seed, n_folds=n_folds)
    fol_a_shuf = {
        fid: shuffle_chars_within_words(toks, alphabet="eva", seed=seed * 131 + idx)
        for idx, (fid, toks) in enumerate(sorted(fol_a.items()))
    }
    voy_a_shuf = evaluate_folio_kfold_cv(fol_a_shuf, alphabet="eva", seed=seed, n_folds=n_folds)

    hand_out: dict[str, Any] = {}
    for label, fmap in hand_fmaps.items():
        k_f = min(n_folds, len(fmap))
        hand_out[label] = evaluate_folio_kfold_cv(
            fmap, alphabet="eva", seed=seed, n_folds=k_f, run_slot_fsa=True, run_learned_fsa=True, run_5g_kn=True
        )

    s3_pliny = generate_s3_naibbe(pliny_tokens, n_match=n_match, seed=seed)
    s3_it14 = generate_s3_naibbe(italian_tokens, n_match=n_match, seed=seed)
    s4_cardan = generate_s4_cardan_slot_table(n_match=n_match, seed=seed)
    s5_latin = generate_s5_diplomatic_latin(pliny_tokens, n_match=n_match, seed=seed)
    shuf_b_lines = [
        shuffle_chars_within_words(line, alphabet="eva", seed=seed * 1009 + li)
        for li, line in enumerate(zl_b_6k)
    ]

    bench_out: dict[str, Any] = {}
    specs = [
        ("Voynich_ZL3b_Currier_B", zl_b_6k, "eva", True),
        ("Voynich_ZL3b_Currier_A", zl_a_6k, "eva", True),
        ("Voynich_v101_Currier_B", v1_b_6k, "v101", False),
        ("Voynich_ZL3b_ShuffledWords", shuf_b_lines, "eva", True),
        ("S3_naibbe_2025_official", s3_pliny.lines, "eva", True),
        ("S3_naibbe_2025_official_it14", s3_it14.lines, "eva", True),
        ("S4_cardan_slot_table", s4_cardan.lines, "eva", True),
        ("S5_diplomatic_latin", s5_latin.lines, "raw", False),
    ]
    for cid, lns, alph, is_eva in specs:
        assert sum(len(l) for l in lns) == n_match, f"Parity violated in E2.3 benchmark for {cid}"
        pf_map = assign_pseudo_folios(lns, tokens_per_folio=E2_STANDARD_PAGE_TOKENS)
        bench_out[cid] = evaluate_folio_kfold_cv(
            pf_map,
            alphabet=alph,
            seed=seed,
            n_folds=n_folds,
            run_slot_fsa=is_eva,
            run_learned_fsa=True,
            run_5g_kn=True,
        )

    return {
        "seed": seed,
        "voy_b": voy_b,
        "voy_b_shuf": voy_b_shuf,
        "voy_a": voy_a,
        "voy_a_shuf": voy_a_shuf,
        "hands": hand_out,
        "bench": bench_out,
    }


def run_track_e2_3(
    *,
    seeds: Sequence[int] = E2_SEEDS,
    n_match: int = E2_N_MATCH,
    n_folds: int = E2_N_FOLDS,
    n_perms: int = E2_N_PERMS,
    zl_path: Path = CANONICAL_ZL_PATH,
    v101_path: Path = CANONICAL_V101_PATH,
) -> dict[str, Any]:
    """Execute full Track E2.3 (OOS bpc/PPL/MDL, Shuffled Baseline, H1..H5 & Benchmark Bits/Page)."""
    zl_data = load_canonical(zl_path)
    v101_data = load_canonical(v101_path)
    pliny_lat = load_control_corpus("latin_herbal_pliny_nh20")
    italian_14c = load_control_corpus("italian_recipes_sec14")

    # 1. Empirical uncompressed Latin reference entropy (Pliny NH XX 5g KN OOS bpc) for physical ceiling conversion
    pliny_lines = [list(pliny_lat.tokens[i : i + 9]) for i in range(0, n_match - (n_match % 9), 9)]
    pliny_pf = assign_pseudo_folios(pliny_lines, tokens_per_folio=E2_STANDARD_PAGE_TOKENS)
    pliny_cv = evaluate_folio_kfold_cv(
        pliny_pf, alphabet="latin", seed=seeds[0], n_folds=n_folds,
        run_slot_fsa=False, run_learned_fsa=False, run_5g_kn=True,
    )
    latin_ref_bpc_eos = pliny_cv["kn5"]["bpc_with_eos"]

    fol_b = _folio_tokens_dict(zl_data, currier="B", running_text_only=True)
    fol_a = _folio_tokens_dict(zl_data, currier="A", running_text_only=True)
    hand_specs = [
        ("H1_A", "H1", "A"),
        ("H2_B", "H2", "B"),
        ("H3_A", "H3", "A"),
        ("H3_B", "H3", "B"),
        ("H4_None", "H4", None),
        ("H5_B", "H5", "B"),
    ]
    hand_fmaps = {
        label: _folio_tokens_dict(zl_data, hand=hand, currier=cur, running_text_only=True)
        for label, hand, cur in hand_specs
    }
    zl_b_6k = slice_exact_n_lines(extract_clean_running_lines(zl_data, currier="B"), n_match)
    zl_a_6k = slice_exact_n_lines(extract_clean_running_lines(zl_data, currier="A"), n_match)
    v1_b_6k = slice_exact_n_lines(extract_clean_running_lines(v101_data, currier="B"), n_match)

    worker_args = [
        (
            seed,
            n_match,
            n_folds,
            fol_b,
            fol_a,
            hand_fmaps,
            zl_b_6k,
            zl_a_6k,
            v1_b_6k,
            pliny_lat.tokens,
            italian_14c.tokens,
        )
        for seed in seeds
    ]

    if len(seeds) >= 4:
        max_w = min(len(seeds), max(1, (os.cpu_count() or 2) - 1), 6)
        with ProcessPoolExecutor(max_workers=max_w) as pool:
            seed_results = list(pool.map(_e2_3_seed_worker, worker_args))
    else:
        seed_results = [_e2_3_seed_worker(a) for a in worker_args]

    voy_b_runs = [r["voy_b"] for r in seed_results]
    voy_b_shuf_runs = [r["voy_b_shuf"] for r in seed_results]
    voy_a_runs = [r["voy_a"] for r in seed_results]
    voy_a_shuf_runs = [r["voy_a_shuf"] for r in seed_results]

    # Folio-level paired permutation tests across ALL held-out folios (averaged across seeds per folio -> zero leakage & full power)
    def _folio_mean_series(runs: list[dict[str, Any]], col: str) -> list[float]:
        fids = sorted(runs[0]["per_folio_oos"].keys())
        return [float(np.mean([r["per_folio_oos"][fid][col] for r in runs])) for fid in fids]

    shuf_vs_real_b_slot = _paired_sign_perm_test(
        _folio_mean_series(voy_b_runs, "slot_fsa_bpc_eos"),
        _folio_mean_series(voy_b_shuf_runs, "slot_fsa_bpc_eos"),
        seed=seeds[0] + 10,
        n_perms=n_perms,
    )
    shuf_vs_real_b_learned = _paired_sign_perm_test(
        _folio_mean_series(voy_b_runs, "learned_fsa_bpc_eos"),
        _folio_mean_series(voy_b_shuf_runs, "learned_fsa_bpc_eos"),
        seed=seeds[0] + 20,
        n_perms=n_perms,
    )
    shuf_vs_real_a_slot = _paired_sign_perm_test(
        _folio_mean_series(voy_a_runs, "slot_fsa_bpc_eos"),
        _folio_mean_series(voy_a_shuf_runs, "slot_fsa_bpc_eos"),
        seed=seeds[0] + 30,
        n_perms=n_perms,
    )
    mdl_slot_vs_kn_b = _paired_sign_perm_test(
        [r["slot_fsa"]["total_mdl_bpc"] for r in voy_b_runs],
        [r["kn5"]["total_mdl_bpc"] for r in voy_b_runs],
        seed=seeds[0] + 40,
        n_perms=n_perms,
    )

    hand_capacity: dict[str, Any] = {}
    for label, _, _ in hand_specs:
        h_runs = [r["hands"][label] for r in seed_results]
        summary = _summarize_seed_cvs(h_runs)
        emp_bp = summary["empirical_folio_capacity"]["slot_fsa_bits_page_mean"]
        std_bp = summary["slot_fsa"]["bits_per_std165_page_mean"]
        summary["equiv_latin_chars_per_emp_page"] = float(emp_bp / latin_ref_bpc_eos)
        summary["equiv_latin_chars_per_std165_page"] = float(std_bp / latin_ref_bpc_eos)
        hand_capacity[label] = summary

    # Supplementary Zero-Shot OOD Transfer check on H3_A (trained strictly on H1_A vs H3_B)
    h1_a_words = [w for toks in hand_fmaps["H1_A"].values() for w in toks]
    h3_b_words = [w for toks in hand_fmaps["H3_B"].values() for w in toks]
    h3_a_words = [w for toks in hand_fmaps["H3_A"].values() for w in toks]
    fsa_h1a = TenStateSlotFSA(alpha=0.5, em_iters=10).fit(h1_a_words)
    fsa_h3b = TenStateSlotFSA(alpha=0.5, em_iters=10).fit(h3_b_words)
    h3a_zeroshot = {
        "trained_on_H1_A": fsa_h1a.evaluate_words(h3_a_words),
        "trained_on_H3_B": fsa_h3b.evaluate_words(h3_a_words),
    }

    bench_runs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in seed_results:
        for cid, cv_res in r["bench"].items():
            bench_runs[cid].append(cv_res)

    benchmark_summary: dict[str, Any] = {}
    for cid, runs in bench_runs.items():
        s_dict = _summarize_seed_cvs(runs)
        l_bp = s_dict["learned_fsa"]["bits_per_std165_page_mean"]
        s_dict["learned_fsa_equiv_latin_chars_std165"] = float(l_bp / latin_ref_bpc_eos)
        if "slot_fsa" in s_dict:
            s_dict["slot_fsa_equiv_latin_chars_std165"] = float(
                s_dict["slot_fsa"]["bits_per_std165_page_mean"] / latin_ref_bpc_eos
            )
        benchmark_summary[cid] = s_dict

    # Paired folio-level test on matched N=6,000: Shuffled Voynich vs Real Voynich B (LearnedTenStateFSA)
    bench_shuf_vs_real_learned = _paired_sign_perm_test(
        _folio_mean_series(bench_runs["Voynich_ZL3b_Currier_B"], "learned_fsa_bpc_eos"),
        _folio_mean_series(bench_runs["Voynich_ZL3b_ShuffledWords"], "learned_fsa_bpc_eos"),
        seed=seeds[0] + 55,
        n_perms=n_perms,
    )

    p_entries: list[dict[str, Any]] = [
        {"test_id": "E2_3_SLOT_REAL_VS_SHUF_B", "metric": "slot_fsa_oos_bpc_real_vs_shuffled_b", "p_val": shuf_vs_real_b_slot["perm_p"]},
        {"test_id": "E2_3_LEARNED_REAL_VS_SHUF_B", "metric": "learned_fsa_oos_bpc_real_vs_shuffled_b", "p_val": shuf_vs_real_b_learned["perm_p"]},
        {"test_id": "E2_3_SLOT_REAL_VS_SHUF_A", "metric": "slot_fsa_oos_bpc_real_vs_shuffled_a", "p_val": shuf_vs_real_a_slot["perm_p"]},
        {"test_id": "E2_3_MDL_SLOT_VS_5GKN_B", "metric": "total_mdl_bpc_slot_fsa_vs_5gkn_b", "p_val": mdl_slot_vs_kn_b["perm_p"]},
        {"test_id": "E2_3_BENCH_LEARNED_VS_SHUF_6K", "metric": "matched_6k_learned_fsa_real_vs_shuf", "p_val": bench_shuf_vs_real_learned["perm_p"]},
    ]

    fsa_beats_shuffled_gate = bool(
        shuf_vs_real_b_slot["mean_diff"] >= 0.25
        and shuf_vs_real_b_slot["perm_p"] < 0.01
        and shuf_vs_real_b_learned["mean_diff"] >= 0.25
        and shuf_vs_real_b_learned["perm_p"] < 0.01
    )

    return {
        "track": "E2.3",
        "seeds": list(seeds),
        "n_folds": n_folds,
        "n_match": n_match,
        "n_perms": n_perms,
        "standard_page_tokens": E2_STANDARD_PAGE_TOKENS,
        "latin_reference_pliny_5gkn_bpc_eos": latin_ref_bpc_eos,
        "zl_sha256": str(zl_data["source_sha256"]),
        "v101_sha256": str(v101_data["source_sha256"]),
        "voynich_currier_b_full": _summarize_seed_cvs(voy_b_runs),
        "voynich_currier_b_shuffled": _summarize_seed_cvs(voy_b_shuf_runs),
        "voynich_currier_a_full": _summarize_seed_cvs(voy_a_runs),
        "voynich_currier_a_shuffled": _summarize_seed_cvs(voy_a_shuf_runs),
        "paired_tests": {
            "slot_fsa_b_shuf_minus_real_bpc": shuf_vs_real_b_slot,
            "learned_fsa_b_shuf_minus_real_bpc": shuf_vs_real_b_learned,
            "slot_fsa_a_shuf_minus_real_bpc": shuf_vs_real_a_slot,
            "mdl_b_kn5_minus_slot_fsa_bpc": mdl_slot_vs_kn_b,
            "bench_6k_learned_shuf_minus_real_bpc": bench_shuf_vs_real_learned,
        },
        "hand_capacity_H1_H5": hand_capacity,
        "h3_a_zeroshot_transfer": h3a_zeroshot,
        "matched_6k_benchmark": benchmark_summary,
        "p_entries": p_entries,
        "pre_reg_checks": {
            "zero_folio_leakage_verified": (
                _summarize_seed_cvs(voy_b_runs)["max_folio_overlap_all_seeds"] == 0
                and _summarize_seed_cvs(voy_a_runs)["max_folio_overlap_all_seeds"] == 0
                and all(v["max_folio_overlap_all_seeds"] == 0 for v in hand_capacity.values())
                and all(v["max_folio_overlap_all_seeds"] == 0 for v in benchmark_summary.values())
            ),
            "fsa_beats_shuffled_baseline_ge_025_bpc": fsa_beats_shuffled_gate,
            "slot_fsa_wins_total_mdl_over_5gkn_b": bool(mdl_slot_vs_kn_b["mean_diff"] > 0.0),
        },
    }


def format_e2_3_report(res: dict[str, Any], q_lookup: dict[str, float]) -> str:
    """Format verbatim Track E2.3 report for reports/raw_stdout/e2_3_bits_per_page_mdl.txt."""
    lines: list[str] = []
    lines.append("=" * 124)
    lines.append("EXPERIMENT E2 — TRACK E2.3: RESIDUAL INFORMATION CAPACITY CEILING (BITS/PAGE & TWO-PART MDL vs 5g KN)")
    lines.append("=" * 124)
    lines.append(
        f"Seeds: {res['seeds'][0]}..{res['seeds'][-1]} (n={len(res['seeds'])}) | Folio K-Folds={res['n_folds']} | "
        f"Matched Benchmark N={res['n_match']} | Std Page={res['standard_page_tokens']} tok | "
        f"Latin Ref (Pliny NH XX 5gKN OOS)={res['latin_reference_pliny_5gkn_bpc_eos']:.4f} bpc"
    )
    lines.append(
        f"Zero Folio Leakage Proof: max_train_test_folio_overlap = 0 across ALL folds, hands & benchmarks "
        f"(verified={res['pre_reg_checks']['zero_folio_leakage_verified']})"
    )
    lines.append("-" * 124)
    lines.append("1. FULL-CORPUS FOLIO-DISJOINT 5-FOLD CV: 10-STATE SLOT-FSA vs LEARNED 10-STATE FSA vs 5g KN vs SHUFFLED BASELINE")
    lines.append("-" * 124)
    lines.append(
        f"{'Corpus / Model':<42} {'OOS bpc':>8} {'PPL':>7} {'b/tok':>7} {'Cov%':>7} {'k_eff':>8} {'ModelKb':>9} {'MDL bpc':>8}"
    )
    for label, key in [
        ("Currier B (Real) — TenStateSlotFSA", ("voynich_currier_b_full", "slot_fsa")),
        ("Currier B (Real) — LearnedTenStateFSA", ("voynich_currier_b_full", "learned_fsa")),
        ("Currier B (Real) — 5g KN Char LM", ("voynich_currier_b_full", "kn5")),
        ("Currier B (ShufWord) — TenStateSlotFSA", ("voynich_currier_b_shuffled", "slot_fsa")),
        ("Currier B (ShufWord) — LearnedTenStateFSA", ("voynich_currier_b_shuffled", "learned_fsa")),
        ("Currier A (Real) — TenStateSlotFSA", ("voynich_currier_a_full", "slot_fsa")),
        ("Currier A (Real) — LearnedTenStateFSA", ("voynich_currier_a_full", "learned_fsa")),
        ("Currier A (Real) — 5g KN Char LM", ("voynich_currier_a_full", "kn5")),
        ("Currier A (ShufWord) — TenStateSlotFSA", ("voynich_currier_a_shuffled", "slot_fsa")),
    ]:
        m = res[key[0]][key[1]]
        cov_s = f"{m['raw_coverage_pct_mean']:>7.2f}" if "raw_coverage_pct_mean" in m else f"{'100.00*':>7}"
        lines.append(
            f"{label:<42} {m['bpc_with_eos_mean']:>8.4f} {m['ppl_with_eos_mean']:>7.3f} {m['bits_per_token_mean']:>7.3f} "
            f"{cov_s} {m['k_eff_params_mean_mean']:>8.0f} {m['model_cost_bits_mean']/1000.0:>9.2f} {m['total_mdl_bpc_mean']:>8.4f}"
        )
    pt = res["paired_tests"]
    lines.append(
        f"  Paired Shuffled - Real Delta (Currier B): SlotFSA={pt['slot_fsa_b_shuf_minus_real_bpc']['mean_diff']:+.4f} bpc "
        f"({pt['slot_fsa_b_shuf_minus_real_bpc']['perm_p_str']}, q={q_lookup.get('E2_3_SLOT_REAL_VS_SHUF_B', float('nan')):.4g}) | "
        f"LearnedFSA={pt['learned_fsa_b_shuf_minus_real_bpc']['mean_diff']:+.4f} bpc "
        f"({pt['learned_fsa_b_shuf_minus_real_bpc']['perm_p_str']}, q={q_lookup.get('E2_3_LEARNED_REAL_VS_SHUF_B', float('nan')):.4g})"
    )
    lines.append(
        f"  Paired Total MDL (5gKN - SlotFSA, Currier B): delta={pt['mdl_b_kn5_minus_slot_fsa_bpc']['mean_diff']:+.4f} bpc "
        f"({pt['mdl_b_kn5_minus_slot_fsa_bpc']['perm_p_str']}, q={q_lookup.get('E2_3_MDL_SLOT_VS_5GKN_B', float('nan')):.4g})"
    )
    lines.append("-" * 124)
    lines.append("2. RESIDUAL FREE-CHOICE CAPACITY H(Text | 10-State FSA) ACROSS SCRIBE HANDS H1..H5 (BITS/TOKEN & BITS/PAGE)")
    lines.append("-" * 124)
    lines.append(
        f"{'Hand':<10} {'Fol':>4} {'Tok/Fol':>8} {'FSA bpc':>8} {'FSA b/tk':>9} {'5gKN b/tk':>10} {'Emp b/Pg':>10} {'Med b/Pg':>10} {'Std165 b/Pg':>12} {'EqLatCh/Pg':>11}"
    )
    for h_lbl, hs in res["hand_capacity_H1_H5"].items():
        ef = hs["empirical_folio_capacity"]
        sf = hs["slot_fsa"]
        kf = hs["kn5"]
        lines.append(
            f"{h_lbl:<10} {hs['n_folios']:>4} {ef['tokens_per_folio_mean']:>8.1f} {sf['bpc_with_eos_mean']:>8.4f} "
            f"{sf['bits_per_token_mean']:>9.3f} {kf['bits_per_token_mean']:>10.3f} "
            f"{ef['slot_fsa_bits_page_mean']:>10.1f} {ef['slot_fsa_bits_page_median']:>10.1f} "
            f"{sf['bits_per_std165_page_mean']:>12.1f} {hs['equiv_latin_chars_per_emp_page']:>11.1f}"
        )
    zs = res["h3_a_zeroshot_transfer"]
    lines.append(
        f"  H3_A (f58r/v) Zero-Shot OOD Transfer: trained on H1_A -> bpc={zs['trained_on_H1_A']['bpc_with_eos']:.4f} "
        f"(b/tok={zs['trained_on_H1_A']['bits_per_token']:.3f}, cov={zs['trained_on_H1_A']['raw_coverage_pct']:.2f}%) | "
        f"trained on H3_B -> bpc={zs['trained_on_H3_B']['bpc_with_eos']:.4f} (b/tok={zs['trained_on_H3_B']['bits_per_token']:.3f}, cov={zs['trained_on_H3_B']['raw_coverage_pct']:.2f}%)"
    )
    lines.append("-" * 124)
    lines.append("3. APPLES-TO-APPLES MATCHED-N (N=6,000, 10 SEEDS) BENCHMARK: LEARNED 10-STATE FSA & 5g KN (+ SLOT FSA ON EVA)")
    lines.append("-" * 124)
    lines.append(
        f"{'Corpus (N=6,000)':<30} {'Alph':<5} {'L-FSA bpc':>10} {'L-FSA b/tk':>11} {'L-MDL bpc':>10} {'Std165 b/Pg':>12} {'5gKN bpc':>9} {'SlotFSA bpc':>12}"
    )
    for cid, bs in res["matched_6k_benchmark"].items():
        lf = bs["learned_fsa"]
        kf = bs["kn5"]
        sf_str = f"{bs['slot_fsa']['bpc_with_eos_mean']:>12.4f}" if "slot_fsa" in bs else f"{'NA (non-EVA)':>12}"
        alph_str = "v101" if "v101" in cid else ("latin" if "latin" in cid else "eva")
        lines.append(
            f"{cid:<30} {alph_str:<5} {lf['bpc_with_eos_mean']:>10.4f} {lf['bits_per_token_mean']:>11.3f} "
            f"{lf['total_mdl_bpc_mean']:>10.4f} {lf['bits_per_std165_page_mean']:>12.1f} {kf['bpc_with_eos_mean']:>9.4f} {sf_str}"
        )
    lines.append("-" * 124)
    lines.append(
        f"PRE-REGISTERED GATE STATUS: zero_folio_leakage={res['pre_reg_checks']['zero_folio_leakage_verified']} | "
        f"fsa_beats_shuffled_ge_025={res['pre_reg_checks']['fsa_beats_shuffled_baseline_ge_025_bpc']} | "
        f"slot_fsa_wins_total_mdl_over_5gkn_b={res['pre_reg_checks']['slot_fsa_wins_total_mdl_over_5gkn_b']}"
    )
    lines.append("=" * 124)
    return "\n".join(lines) + "\n"
