"""Track E2.5D — E2.3 MDL Status Downgrade, Folio-Level Bootstrap 95% CIs & Capacity Framing.

Addresses three post-E2 peer-review gaps on Track E2.3:
  1. Downgrades E2_3_02_MDL_SLOTFSA_VS_5GKN from PROMOTED to
     PROVISIONAL (model-cost-sensitive; UNVERIFIED_POWER vs pruned KN), explicitly noting:
       (a) 5g KN was evaluated unpruned (k = 11,830 free parameters);
       (b) TenStateSlotFSA's hand-authored EVA chunk inventory (52 chunks across 8 states)
           carries unpriced structural description bits;
       (c) 10-seed K-fold CV measures split-stability across seeds on fixed folios,
           NOT independent folio-level statistical significance.
  2. Adds nonparametric folio-level bootstrap 95% CIs (N_boot = 1,000 whole-folio resamples)
     for held-out OOS bpc, bits/token, empirical Bits/Page, and standardized-165 Bits/Page
     across Voynich ZL3b-n (Full, Currier B, Currier A, H1..H5), Voynich v101 (Currier B/A),
     and matched-N=6,000 pseudo-folio controls (including S6_markov_affix_drift), PLUS paired
     folio-level bootstrap 95% CIs for SlotFSA vs Shuffled and SlotFSA vs 5g KN data OOS bpc.
  3. Explicitly frames Bits/Page (2,474 b/pg Voynich vs 2,126 Cardan vs 2,778 Naibbe under
     LearnedTenStateFSA at standardized 165 tokens/page) strictly as a residual channel
     capacity bound, NOT a language-vs-gibberish discriminator.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from experiments.e1_calibration.control_texts import load_control_corpus
from experiments.e1_calibration.schemes import (
    generate_s3_naibbe,
    generate_s4_cardan_slot_table,
    generate_s5_diplomatic_latin,
)
from experiments.e2_5_hardening import (
    E2_5_BOOT_N,
    E2_5_N_MATCH,
    E2_5_STANDARD_PAGE_TOKENS,
)
from experiments.e2_5_hardening.s6_generator import generate_s6_markov_affix_drift
from experiments.e2_decisive_controls.common import (
    CANONICAL_V101_PATH,
    CANONICAL_ZL_PATH,
    assign_pseudo_folios,
    extract_clean_running_lines,
    load_canonical,
    shuffle_chars_within_words,
    slice_exact_n_lines,
)
from experiments.e2_decisive_controls.track_e2_3_mdl_capacity import (
    _folio_tokens_dict,
    evaluate_folio_kfold_cv,
)
from voynich_lab.ledger import perm_p_bound


def folio_bootstrap_summary(
    per_folio_oos: dict[str, dict[str, Any]],
    *,
    model_prefix: str,
    n_boot: int = E2_5_BOOT_N,
    seed: int = 42,
    std_page_tokens: int = E2_5_STANDARD_PAGE_TOKENS,
) -> dict[str, Any]:
    """Compute whole-folio nonparametric bootstrap 95% CIs (resampling folios with replacement).

    - bpc_with_eos: exact event-weighted ratio sum(bits_page) / sum(n_events_with_eos) per resample
    - bits_per_token: exact token-weighted ratio sum(bits_page) / sum(n_tokens) per resample
    - emp_bits_per_page: unweighted folio mean of bits_page per resample
    - std165_bits_per_page: std_page_tokens * bits_per_token per resample
    """
    fids = sorted(per_folio_oos.keys())
    n_f = len(fids)
    assert n_f >= 2, f"Need >= 2 folios for folio bootstrap, got {n_f}"

    bits = np.array([float(per_folio_oos[f][f"{model_prefix}_bits_page"]) for f in fids], dtype=np.float64)
    toks = np.array([float(per_folio_oos[f]["n_tokens"]) for f in fids], dtype=np.float64)
    evs = np.array([float(per_folio_oos[f]["n_events_with_eos"]) for f in fids], dtype=np.float64)

    pt_bpc = float(bits.sum() / evs.sum())
    pt_btok = float(bits.sum() / toks.sum())
    pt_emp_bpg = float(bits.mean())
    pt_std_bpg = float(pt_btok * std_page_tokens)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_f, size=(n_boot, n_f))

    b_bits = bits[idx]
    b_toks = toks[idx]
    b_evs = evs[idx]

    boot_bpc = b_bits.sum(axis=1) / b_evs.sum(axis=1)
    boot_btok = b_bits.sum(axis=1) / b_toks.sum(axis=1)
    boot_emp_bpg = b_bits.mean(axis=1)
    boot_std_bpg = boot_btok * std_page_tokens

    def _ci95(arr: np.ndarray, pt: float) -> dict[str, float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return {
            "point": float(pt),
            "ci95_lo": float(lo),
            "ci95_hi": float(hi),
            "boot_sd": float(np.std(arr, ddof=1)),
        }

    return {
        "n_folios": n_f,
        "n_boot": n_boot,
        "bpc_with_eos": _ci95(boot_bpc, pt_bpc),
        "bits_per_token": _ci95(boot_btok, pt_btok),
        "emp_bits_per_page": _ci95(boot_emp_bpg, pt_emp_bpg),
        "std165_bits_per_page": _ci95(boot_std_bpg, pt_std_bpg),
    }


def paired_folio_bootstrap_bpc_diff(
    per_folio_a: dict[str, dict[str, Any]],
    prefix_a: str,
    per_folio_b: dict[str, dict[str, Any]],
    prefix_b: str,
    *,
    n_boot: int = E2_5_BOOT_N,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired whole-folio bootstrap CI and sign-flip permutation p-bound for (bpc_A - bpc_B)."""
    common = sorted(set(per_folio_a.keys()) & set(per_folio_b.keys()))
    n_f = len(common)
    assert n_f >= 2

    bits_a = np.array([float(per_folio_a[f][f"{prefix_a}_bits_page"]) for f in common], dtype=np.float64)
    evs_a = np.array([float(per_folio_a[f]["n_events_with_eos"]) for f in common], dtype=np.float64)
    bits_b = np.array([float(per_folio_b[f][f"{prefix_b}_bits_page"]) for f in common], dtype=np.float64)
    evs_b = np.array([float(per_folio_b[f]["n_events_with_eos"]) for f in common], dtype=np.float64)

    pt_diff = float(bits_a.sum() / evs_a.sum() - bits_b.sum() / evs_b.sum())
    per_folio_diffs = (bits_a / evs_a) - (bits_b / evs_b)

    rng = np.random.default_rng(seed + 404)
    idx = rng.integers(0, n_f, size=(n_boot, n_f))
    boot_diffs = (bits_a[idx].sum(axis=1) / evs_a[idx].sum(axis=1)) - (bits_b[idx].sum(axis=1) / evs_b[idx].sum(axis=1))
    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])

    # Paired folio-level sign-flip permutation test (n_boot flips)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, n_f))
    obs_mean_diff = float(per_folio_diffs.mean())
    null_means = (signs * per_folio_diffs[None, :]).mean(axis=1)
    k_ext = int(np.sum(np.abs(null_means) >= abs(obs_mean_diff) - 1e-12))
    p_val, p_str = perm_p_bound(k_ext, n_boot)

    return {
        "n_paired_folios": n_f,
        "point_weighted_diff_bpc": pt_diff,
        "mean_folio_diff_bpc": obs_mean_diff,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "boot_sd": float(np.std(boot_diffs, ddof=1)),
        "frac_folios_a_gt_b": float(np.mean(per_folio_diffs > 0.0)),
        "sign_flip_perm_p": p_val,
        "sign_flip_perm_p_str": p_str,
    }


def run_track_e2_5d(
    *,
    n_boot: int = E2_5_BOOT_N,
    n_match: int = E2_5_N_MATCH,
    seed: int = 42,
    zl_path: Path = CANONICAL_ZL_PATH,
    v101_path: Path = CANONICAL_V101_PATH,
) -> tuple[dict[str, Any], str]:
    """Execute Track E2.5D: Folio-level bootstrap 95% CIs + PROVISIONAL MDL framing + Capacity bound."""
    zl_data = load_canonical(zl_path)
    v101_data = load_canonical(v101_path)

    # 1. Leak-free 5-fold whole-folio CV on real Voynich partitions (seed 42, zero leakage)
    zl_full_fol = _folio_tokens_dict(zl_data, currier=None, hand=None)
    zl_b_fol = _folio_tokens_dict(zl_data, currier="B", hand=None)
    zl_a_fol = _folio_tokens_dict(zl_data, currier="A", hand=None)
    shuf_b_fol = {
        f: shuffle_chars_within_words(ws, alphabet="eva", seed=seed + idx)
        for idx, (f, ws) in enumerate(sorted(zl_b_fol.items()))
    }
    v1_b_fol = _folio_tokens_dict(v101_data, currier="B", hand=None)
    v1_a_fol = _folio_tokens_dict(v101_data, currier="A", hand=None)

    cv_zl_full = evaluate_folio_kfold_cv(zl_full_fol, alphabet="eva", seed=seed, run_slot_fsa=True, run_learned_fsa=False, run_5g_kn=True)
    cv_zl_b = evaluate_folio_kfold_cv(zl_b_fol, alphabet="eva", seed=seed, run_slot_fsa=True, run_learned_fsa=True, run_5g_kn=True)
    cv_zl_a = evaluate_folio_kfold_cv(zl_a_fol, alphabet="eva", seed=seed, run_slot_fsa=True, run_learned_fsa=False, run_5g_kn=True)
    cv_shuf_b = evaluate_folio_kfold_cv(shuf_b_fol, alphabet="eva", seed=seed, run_slot_fsa=True, run_learned_fsa=False, run_5g_kn=False)
    cv_v1_b = evaluate_folio_kfold_cv(v1_b_fol, alphabet="v101", seed=seed, run_slot_fsa=False, run_learned_fsa=True, run_5g_kn=True)
    cv_v1_a = evaluate_folio_kfold_cv(v1_a_fol, alphabet="v101", seed=seed, run_slot_fsa=False, run_learned_fsa=True, run_5g_kn=True)

    assert (
        cv_zl_full["max_train_test_folio_overlap"] == 0
        and cv_zl_b["max_train_test_folio_overlap"] == 0
        and cv_shuf_b["max_train_test_folio_overlap"] == 0
    )

    voynich_boot: dict[str, Any] = {
        "ZL_Full_SlotFSA": folio_bootstrap_summary(cv_zl_full["per_folio_oos"], model_prefix="slot_fsa", n_boot=n_boot, seed=seed),
        "ZL_CurrierB_SlotFSA": folio_bootstrap_summary(cv_zl_b["per_folio_oos"], model_prefix="slot_fsa", n_boot=n_boot, seed=seed + 1),
        "ZL_CurrierB_LearnedFSA": folio_bootstrap_summary(cv_zl_b["per_folio_oos"], model_prefix="learned_fsa", n_boot=n_boot, seed=seed + 2),
        "ZL_CurrierB_5gKN": folio_bootstrap_summary(cv_zl_b["per_folio_oos"], model_prefix="kn5", n_boot=n_boot, seed=seed + 3),
        "ZL_CurrierB_Shuffled_SlotFSA": folio_bootstrap_summary(cv_shuf_b["per_folio_oos"], model_prefix="slot_fsa", n_boot=n_boot, seed=seed + 4),
        "ZL_CurrierA_SlotFSA": folio_bootstrap_summary(cv_zl_a["per_folio_oos"], model_prefix="slot_fsa", n_boot=n_boot, seed=seed + 5),
        "ZL_CurrierA_5gKN": folio_bootstrap_summary(cv_zl_a["per_folio_oos"], model_prefix="kn5", n_boot=n_boot, seed=seed + 6),
        "v101_CurrierB_LearnedFSA": folio_bootstrap_summary(cv_v1_b["per_folio_oos"], model_prefix="learned_fsa", n_boot=n_boot, seed=seed + 7),
        "v101_CurrierA_LearnedFSA": folio_bootstrap_summary(cv_v1_a["per_folio_oos"], model_prefix="learned_fsa", n_boot=n_boot, seed=seed + 8),
    }

    # Per-hand folio bootstrap (H1..H5) using ZL_Full_SlotFSA's strictly leak-free per-folio OOS scores
    hand_folio_map: dict[str, set[str]] = {f"H{i}": set() for i in range(1, 6)}
    for t in zl_data["tokens"]:
        if t["is_running_text"] and not t["has_illegible"] and t["hand"] in hand_folio_map:
            hand_folio_map[str(t["hand"])].add(str(t["folio"]))
    per_hand_boot: dict[str, Any] = {}
    for h in ("H1", "H2", "H3", "H4", "H5"):
        sub_oos = {f: cv_zl_full["per_folio_oos"][f] for f in sorted(hand_folio_map[h]) if f in cv_zl_full["per_folio_oos"]}
        per_hand_boot[h] = folio_bootstrap_summary(sub_oos, model_prefix="slot_fsa", n_boot=n_boot, seed=seed + 20 + int(h[1]))

    # Paired folio-level bootstrap CIs on Currier B (82 folios)
    paired_tests = {
        "Shuffled_minus_SlotFSA_bpc_CurrierB": paired_folio_bootstrap_bpc_diff(
            cv_shuf_b["per_folio_oos"], "slot_fsa", cv_zl_b["per_folio_oos"], "slot_fsa", n_boot=n_boot, seed=seed + 30
        ),
        "SlotFSA_minus_5gKN_data_bpc_CurrierB": paired_folio_bootstrap_bpc_diff(
            cv_zl_b["per_folio_oos"], "slot_fsa", cv_zl_b["per_folio_oos"], "kn5", n_boot=n_boot, seed=seed + 31
        ),
    }

    # 2. Apples-to-apples matched N=6,000 LearnedTenStateFSA pseudo-folio bootstrap (including S6!)
    pliny_lat = load_control_corpus("latin_herbal_pliny_nh20")
    italian_14c = load_control_corpus("italian_recipes_sec14")
    voy_zl_b_6k = slice_exact_n_lines(extract_clean_running_lines(zl_data, currier="B", min_line_len=3), n_match)
    voy_v1_b_6k = slice_exact_n_lines(extract_clean_running_lines(v101_data, currier="B", min_line_len=3), n_match)
    shuf_zl_6k = [shuffle_chars_within_words(l, alphabet="eva", seed=seed + i) for i, l in enumerate(voy_zl_b_6k)]
    s3_pliny = generate_s3_naibbe(pliny_lat.tokens, n_match=n_match, seed=seed).lines
    s3_it14 = generate_s3_naibbe(italian_14c.tokens, n_match=n_match, seed=seed).lines
    s4_cardan = generate_s4_cardan_slot_table(n_match=n_match, seed=seed).lines
    s5_latin = generate_s5_diplomatic_latin(pliny_lat.tokens, n_match=n_match, seed=seed).lines
    s6_markov = generate_s6_markov_affix_drift(n_match=n_match, seed=seed, zl_path=zl_path).lines

    bench_specs = (
        ("Voynich_ZL_B_6k", voy_zl_b_6k, "eva"),
        ("Voynich_v101_B_6k", voy_v1_b_6k, "v101"),
        ("WithinWord_Shuffled_B_6k", shuf_zl_6k, "eva"),
        ("S3_naibbe_Pliny_6k", s3_pliny, "eva"),
        ("S3_naibbe_It14_6k", s3_it14, "eva"),
        ("S4_cardan_6k", s4_cardan, "eva"),
        ("S5_diplomatic_Latin_6k", s5_latin, "eva"),
        ("S6_markov_affix_drift_6k", s6_markov, "eva"),
    )
    matched_6k_boot: dict[str, Any] = {}
    for idx_b, (bname, blines, alph) in enumerate(bench_specs):
        pfols = assign_pseudo_folios(blines, tokens_per_folio=E2_5_STANDARD_PAGE_TOKENS)
        cv_b = evaluate_folio_kfold_cv(
            pfols, alphabet=alph, seed=seed, run_slot_fsa=False, run_learned_fsa=True, run_5g_kn=False
        )
        assert cv_b["max_train_test_folio_overlap"] == 0
        matched_6k_boot[bname] = folio_bootstrap_summary(
            cv_b["per_folio_oos"], model_prefix="learned_fsa", n_boot=n_boot, seed=seed + 50 + idx_b
        )

    mdl_downgrade_record = {
        "claim_id": "E2_3_02_MDL_SLOTFSA_VS_5GKN",
        "previous_status": "PROMOTED",
        "new_status": "PROVISIONAL (model-cost-sensitive; UNVERIFIED_POWER vs pruned KN)",
        "caveats": [
            "5g KN was evaluated unpruned (k_eff=11,830 free parameters on Currier B); pruning low-count contexts could substantially narrow or reverse the two-part MDL gap.",
            "TenStateSlotFSA uses a hand-authored EVA chunk inventory (52 chunks across 8 emitting states) whose structural specification cost is unpriced relative to data-driven models.",
            "E2.3's 10-seed K-fold CV measured split-stability on a fixed set of folios, not independent folio-level statistical significance; replaced here by N=1,000 folio-level bootstrap CIs.",
        ],
        "capacity_framing_note": (
            "Residual Bits/Page (Voynich ZL_B ~2,474 b/pg vs S4 Cardan ~2,126 b/pg vs S3 Naibbe ~2,778 b/pg "
            "under alphabet-agnostic LearnedTenStateFSA at standardized 165 tok/pg) is strictly a channel capacity "
            "bound (ceiling on residual information per page), NOT a language-vs-gibberish discriminator."
        ),
    }

    payload = {
        "track": "E2.5D",
        "n_boot": n_boot,
        "mdl_downgrade": mdl_downgrade_record,
        "voynich_folio_bootstrap": voynich_boot,
        "per_hand_folio_bootstrap": per_hand_boot,
        "paired_folio_bootstrap_currier_b": paired_tests,
        "matched_6k_learned_fsa_bootstrap": matched_6k_boot,
    }

    lines_out: list[str] = [
        "========================================================================================",
        "EXPERIMENT E2.5 — TRACK E2.5D: E2.3 MDL DOWNGRADE, FOLIO BOOTSTRAP CIs & CAPACITY BOUND",
        f"Whole-Folio Bootstrap Resamples: N_boot={n_boot} | Seed={seed} | Zero Folio Leakage Verified",
        "========================================================================================",
        "",
        "--- 1. E2_3_02 MDL STATUS DOWNGRADE & CAPACITY FRAMING ---",
        f"  Claim {mdl_downgrade_record['claim_id']}: {mdl_downgrade_record['previous_status']} -> {mdl_downgrade_record['new_status']}",
    ]
    for i, cav in enumerate(mdl_downgrade_record["caveats"], 1):
        lines_out.append(f"    Caveat {i}: {cav}")
    lines_out.append(f"  Capacity Framing: {mdl_downgrade_record['capacity_framing_note']}")

    lines_out.extend(
        [
            "",
            "--- 2. REAL VOYNICH WHOLE-FOLIO BOOTSTRAP 95% CIs (ZERO LEAKAGE 5-FOLD FOLIO CV) ---",
            f"{'Partition / Model':<30} | {'N_Fol':>5} | {'OOS bpc [95% CI]':<25} | {'Emp Bits/Page [95% CI]':<28} | {'Std-165 Bits/Page [95% CI]':<28}",
            "-" * 126,
        ]
    )
    for k, b in voynich_boot.items():
        bp = b["bpc_with_eos"]
        ep = b["emp_bits_per_page"]
        sp = b["std165_bits_per_page"]
        lines_out.append(
            f"{k:<30} | {b['n_folios']:>5} | "
            f"{bp['point']:.4f} [{bp['ci95_lo']:.4f}, {bp['ci95_hi']:.4f}] | "
            f"{ep['point']:7.1f} [{ep['ci95_lo']:7.1f}, {ep['ci95_hi']:7.1f}] | "
            f"{sp['point']:7.1f} [{sp['ci95_lo']:7.1f}, {sp['ci95_hi']:7.1f}]"
        )

    lines_out.append("")
    lines_out.append("  [Per-Hand Whole-Folio Bootstrap 95% CIs (TenStateSlotFSA, ZL3b-n)]:")
    for h in ("H1", "H2", "H3", "H4", "H5"):
        b = per_hand_boot[h]
        bp = b["bpc_with_eos"]
        ep = b["emp_bits_per_page"]
        sp = b["std165_bits_per_page"]
        lines_out.append(
            f"    Hand {h} (N_fol={b['n_folios']:>3}): bpc={bp['point']:.4f} [{bp['ci95_lo']:.4f}, {bp['ci95_hi']:.4f}] | "
            f"Emp={ep['point']:7.1f} [{ep['ci95_lo']:7.1f}, {ep['ci95_hi']:7.1f}] b/pg | "
            f"Std165={sp['point']:7.1f} [{sp['ci95_lo']:7.1f}, {sp['ci95_hi']:7.1f}] b/pg"
        )

    lines_out.append("")
    lines_out.append("  [Paired Whole-Folio Bootstrap on Currier B (82 Folios)]:")
    for pname, pt in paired_tests.items():
        lines_out.append(
            f"    {pname:<40}: diff={pt['point_weighted_diff_bpc']:+.4f} bpc "
            f"[95% CI: {pt['ci95_lo']:+.4f}, {pt['ci95_hi']:+.4f}] | "
            f"folios(A>B)={pt['frac_folios_a_gt_b']*100:.1f}% | {pt['sign_flip_perm_p_str']}"
        )

    lines_out.extend(
        [
            "",
            "--- 3. APPLES-TO-APPLES MATCHED N=6,000 CAPACITY BOUND (LEARNED 10-STATE FSA + PSEUDO-FOLIO BOOTSTRAP) ---",
            f"{'Corpus / Control (N=6,000)':<28} | {'N_Fol':>5} | {'OOS bpc [95% CI]':<25} | {'Std-165 Bits/Page [95% CI]':<28}",
            "-" * 96,
        ]
    )
    for bname, b in matched_6k_boot.items():
        bp = b["bpc_with_eos"]
        sp = b["std165_bits_per_page"]
        lines_out.append(
            f"{bname:<28} | {b['n_folios']:>5} | "
            f"{bp['point']:.4f} [{bp['ci95_lo']:.4f}, {bp['ci95_hi']:.4f}] | "
            f"{sp['point']:7.1f} [{sp['ci95_lo']:7.1f}, {sp['ci95_hi']:7.1f}]"
        )

    return payload, "\n".join(lines_out) + "\n"
