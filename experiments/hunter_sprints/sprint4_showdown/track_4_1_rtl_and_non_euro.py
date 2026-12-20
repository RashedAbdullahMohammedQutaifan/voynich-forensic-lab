"""Track 4.1 — Reversed (`RTL`) Directionality + Non-European Languages (`Arabic Abjad`, `Hebrew`, `Turkish`).

Strictly isolated under `experiments/hunter_sprints/sprint4_showdown/`.
- Test 4.1A: Reuses Track 3.1's verified GTX 1660 Ti Multi-View Frank-Wolfe Entropic GWOT solver
  (`M = 150`, `alpha_freq = 0.02` & `0.00`, VRAM capped `< 2.0 GB` via `0.32` fraction) under:
    * Reversed word order (`RTL`: reverse token sequence on every line -> D_dir^T) against Latin
      `Celsus V`, `It14 tail`, and `Kuchemaistrey 1490`.
    * BOTH `LTR` and `RTL` against Classical Arabic (`Ibn Sina Al-Qanun`, K=28), Medieval Hebrew
      (`Maimonides Moreh Nevukhim`, K=22), and Turkish (`UD_Turkish-BOUN`, K=23).
  Calibrates first on `Pos_Nom_Reversed_It14` (`LTR` vs `RTL`) and `Pos_Nom_{Arabic,Hebrew,Turkish}_1Key`
  vs `S6_markov` & `S4_cardan` negative ceilings.
- Test 4.1B: Runs Sprint 2's Numba `ModeA_mdl_v4` & `B3_v4` on:
    1. Reversed-character Voynich (`rev_word`: `w[::-1]`, and `rev_full`: reversed words + reversed line)
       against `latin_celsus_v` & `it14_tail` (locked `solver_v4_turbo.py`),
    2. Normal (`LTR`) & Full-Reversed (`RTL`) Voynich (`CurrierB`, `CurrierA`, `ZL3b-n` & `v101`)
       against `arabic_qanun_lm` (K=28), `hebrew_moreh_tail_lm` (K=22), and `turkish_boun_lm` (K=23)
       using parity-verified `solver_k_alpha.py`, logging explicit `S6` ceilings for BOTH `char_cov_ge4`
       and abjad `char_cov_ge3`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from statsmodels.stats.multitest import multipletests

from experiments.e1_calibration.control_texts import load_control_corpus
from experiments.e4_cryptanalysis.controls_e4 import (
    LabeledCorpus,
    generate_s2_labeled,
    generate_s3_labeled,
    generate_s4_labeled,
    generate_s6_labeled,
    load_all_disjoint_lms,
)
from experiments.hunter_sprints.sprint2_fast_e5 import N_NULL_EVAL
from experiments.hunter_sprints.sprint2_fast_e5.solver_v4_turbo import (
    get_trie_viterbi_lm,
    run_solver_v4_on_corpus,
)
from experiments.e4_cryptanalysis.solver_v3 import get_dense_kn4
from experiments.hunter_sprints.sprint3_nomenclator.track_3_1_gwot_nomenclator import (
    M_DEFAULT,
    SmoothedWordBigramLM,
    Z_GW_GATE,
    Z_PERM_GATE,
    Z_SHUF_GATE,
    _assign_pseudo_docs_for_lines,
    _generate_opaque_codewords,
    build_word_graph,
    evaluate_gwot_out_of_sample,
    generate_nomenclator_positive,
    init_cuda_and_verify_parity,
    load_target_languages,
)
from experiments.hunter_sprints.sprint4_showdown import (
    LOGS_DIR,
    REPO_ROOT,
    SEED_PRIMARY,
    SEEDS_FOLLOWUP_5,
    append_sprint4_ledger_rows,
    load_voynich_units_sprint4,
    sanitize_json,
)
from experiments.hunter_sprints.sprint4_showdown.non_euro_corpora import prepare_non_european_corpora
from experiments.hunter_sprints.sprint4_showdown.solver_k_alpha import (
    GeneralDisjointTextLM,
    build_general_disjoint_lm,
    generate_s2_verbose_k,
    generate_s3_lattice_k,
    get_dense_kn4_k,
    get_trie_viterbi_k,
    run_solver_k_on_corpus,
    verify_k_alpha_parity,
)
from voynich_lab.ledger import format_exact_p

SPRINT3_GWOT_JSON = (
    REPO_ROOT / "experiments" / "hunter_sprints" / "sprint3_nomenclator" / "logs" / "track_3_1_gwot_nomenclator.json"
)
SPRINT2_CAL_JSON = (
    REPO_ROOT / "experiments" / "hunter_sprints" / "sprint2_fast_e5" / "logs" / "cal_sprint2_full.json"
)


# ---------------------------------------------------------------------------
# Helpers for Reversal & Non-European Nomenclator Positive Controls
# ---------------------------------------------------------------------------
def reverse_word_order_lines(lines: Sequence[Sequence[str]]) -> list[list[str]]:
    return [list(reversed(ln)) for ln in lines]


def reverse_chars_only_lines(lines: Sequence[Sequence[str]]) -> list[list[str]]:
    return [[w[::-1] for w in ln] for ln in lines]


def reverse_full_rtl_lines(lines: Sequence[Sequence[str]]) -> list[list[str]]:
    return [[w[::-1] for w in reversed(ln)] for ln in lines]


def transform_corpus(corp: LabeledCorpus, mode: str) -> LabeledCorpus:
    if mode == "normal":
        return corp
    if mode == "rev_word":
        new_lines = reverse_chars_only_lines(corp.lines)
    elif mode == "rev_full":
        new_lines = reverse_full_rtl_lines(corp.lines)
    elif mode == "rev_order":
        new_lines = reverse_word_order_lines(corp.lines)
    else:
        raise ValueError(f"Unknown transform mode: {mode}")
    return LabeledCorpus(
        corpus_id=f"{corp.corpus_id}_{mode}",
        ground_truth_has_language=corp.ground_truth_has_language,
        language=corp.language,
        seed=corp.seed,
        n_tokens=corp.n_tokens,
        lines=new_lines,
        gt_line_plaintexts=corp.gt_line_plaintexts,
        metadata={**corp.metadata, "orientation": mode},
    )


def generate_nomenclator_from_lines(
    lines_pt: Sequence[Sequence[str]],
    line_docs: Sequence[str],
    *,
    corpus_id: str,
    target_lm: str,
    seed: int,
) -> dict[str, Any]:
    """Encrypt arbitrary language lines with a 1:1 opaque Voynich-lookalike Nomenclator (zero spelling leakage)."""
    flat_pt = [w for ln in lines_pt for w in ln]
    freq = Counter(flat_pt)
    vocab_ordered = [w for w, _ in freq.most_common()]
    codewords = _generate_opaque_codewords(len(vocab_ordered) + 50, seed=seed)
    pt_to_code = {w: codewords[i] for i, w in enumerate(vocab_ordered)}
    code_to_pt = {codewords[i]: w for i, w in enumerate(vocab_ordered)}
    lines_ct = [[pt_to_code[w] for w in ln] for ln in lines_pt]
    return {
        "corpus_id": corpus_id,
        "target_lm": target_lm,
        "is_positive": True,
        "lines": lines_ct,
        "line_docs": list(line_docs),
        "gt_lines": [list(ln) for ln in lines_pt],
        "code_to_pt": code_to_pt,
        "n_tokens": len(flat_pt),
    }


def _run_gwot_split(
    lines: Sequence[Sequence[str]],
    line_docs: Sequence[str],
    tgt_graph: dict[str, Any],
    tgt_lm: SmoothedWordBigramLM,
    *,
    M: int = M_DEFAULT,
    alpha_freq: float = 0.02,
    seed: int = SEED_PRIMARY,
    gt_code_to_pt: dict[str, str] | None = None,
    gt_lines: Sequence[Sequence[str]] | None = None,
) -> dict[str, Any]:
    n_l = len(lines)
    cut = max(5, min(n_l - 5, int(round(n_l * 0.80))))
    tr_l, te_l = [list(x) for x in lines[:cut]], [list(x) for x in lines[cut:]]
    tr_d, te_d = list(line_docs[:cut]), list(line_docs[cut:])
    te_g = [list(x) for x in gt_lines[cut:]] if gt_lines is not None else None
    return evaluate_gwot_out_of_sample(
        tr_l, tr_d, te_l, te_d, tgt_graph, tgt_lm,
        M=M, alpha_freq=alpha_freq, seed=seed,
        gt_code_to_pt=gt_code_to_pt, gt_test_lines=te_g,
    )


def _fmt_top25(pairs: Sequence[dict[str, Any]]) -> list[str]:
    out = []
    for k in range(0, min(25, len(pairs)), 5):
        chunk = []
        for p in pairs[k : k + 5]:
            if "gt_word" in p:
                mk = "*" if p.get("exact_match") else ""
                chunk.append(f"{p['rank']}:{p['src_word']}->{p['tgt_top1']}{mk}(gt={p['gt_word']})")
            else:
                chunk.append(f"{p['rank']}:{p['src_word']}->{p['tgt_top1']}({p['post_prob']:.2f})")
        out.append("  PAIRS: " + " | ".join(chunk))
    return out


# ---------------------------------------------------------------------------
# TEST 4.1A — GPU GWOT Directionality Flip (RTL) + Non-European (Arabic/Hebrew/Turkish)
# ---------------------------------------------------------------------------
def run_test_4_1a_gwot(non_euro: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[Track 4.1A] Initializing GTX 1660 Ti & verifying exact GW parity...", flush=True)
    gpu_info = init_cuda_and_verify_parity()
    print(
        f"  GPU: {gpu_info['device_name']} ({gpu_info['compute_capability']}), "
        f"bmm_diff={gpu_info['bmm_fp32_max_diff']:.2e}, grad_diff={gpu_info['asym_gw_grad_max_diff']:.2e}",
        flush=True,
    )

    # Load all 6 target languages (3 Euro + 3 verified Non-Euro)
    tgt_langs = load_target_languages()
    non_euro_lm_names: list[str] = []
    for lang_key, cdata in non_euro["corpora"].items():
        if cdata.get("status") != "verified_clean":
            continue
        lname = cdata["lm_name"]
        tgt_langs[lname] = {
            "name": lname,
            "language": lang_key,
            "lines": cdata["lm_lines"],
            "line_docs": cdata["lm_docs"],
            "n_tokens": sum(len(l) for l in cdata["lm_lines"]),
        }
        non_euro_lm_names.append(lname)

    tgt_graphs: dict[str, dict[str, Any]] = {}
    tgt_lms: dict[str, SmoothedWordBigramLM] = {}
    for lname, info in tgt_langs.items():
        g = build_word_graph(info["lines"], info["line_docs"], M=M_DEFAULT)
        tgt_graphs[lname] = g
        tgt_lms[lname] = SmoothedWordBigramLM(info["lines"], g["vocab"])
        print(f"  Target GWOT Graph: {lname:<22s} N={info['n_tokens']:>6,d} docs={g['n_docs']:>3d} M={len(g['vocab'])}", flush=True)

    # Load Sprint 3 locked Euro negative ceilings (`S4`, `S6`, `Sloane`, 10 seeds each = 30 runs/LM)
    euro_ceilings: dict[str, dict[str, float]] = {}
    if SPRINT3_GWOT_JSON.exists():
        s3 = json.loads(SPRINT3_GWOT_JSON.read_text(encoding="utf-8"))
        for lname, cinfo in s3.get("negative_ceilings", {}).items():
            euro_ceilings[lname] = {
                "max_d_bpt_perm": float(cinfo["max_d_bpt_perm"]),
                "max_d_bpt_shuf": float(cinfo["max_d_bpt_shuf"]),
                "max_d_gw_dist": float(cinfo["max_d_gw_dist"]),
                "max_z_perm": float(cinfo.get("max_z_perm", 4.0)),
                "max_z_shuf": float(cinfo.get("max_z_shuf", 4.0)),
            }

    # --- Step 1: Calibration (seed=42 for alpha_freq=0.02 & 0.00, plus 5 seeds on positives) ---
    cal_pos_runs: list[dict[str, Any]] = []
    cal_neg_runs: list[dict[str, Any]] = []
    verbatim_samples: dict[str, Any] = {}

    # 1a. Positive Reversed It14: LTR (wrong direction!) vs RTL (correct direction!)
    pos_it14_raw = generate_nomenclator_positive("it14_head", variant="1key", seed=SEED_PRIMARY)
    rev_it14_lines = reverse_word_order_lines(pos_it14_raw["lines"])
    for af in (0.02, 0.00):
        # Wrong direction (LTR on reversed ciphertext)
        r_wrong = _run_gwot_split(
            rev_it14_lines, pos_it14_raw["line_docs"],
            tgt_graphs["it14_tail"], tgt_lms["it14_tail"],
            M=M_DEFAULT, alpha_freq=af, seed=SEED_PRIMARY,
            gt_code_to_pt=pos_it14_raw["code_to_pt"],
            gt_lines=reverse_word_order_lines(pos_it14_raw["gt_lines"]),
        )
        cal_pos_runs.append({
            "corpus_id": "Pos_Nom_Reversed_It14_WrongLTR",
            "target_lm": "it14_tail", "orientation": "LTR_on_RTL", "alpha_freq": af, "seed": SEED_PRIMARY,
            **{k: v for k, v in r_wrong.items() if k not in ("top25_pairs", "first5_lines")},
        })
        # Correct RTL direction (flip lines back!)
        r_right = _run_gwot_split(
            reverse_word_order_lines(rev_it14_lines), pos_it14_raw["line_docs"],
            tgt_graphs["it14_tail"], tgt_lms["it14_tail"],
            M=M_DEFAULT, alpha_freq=af, seed=SEED_PRIMARY,
            gt_code_to_pt=pos_it14_raw["code_to_pt"],
            gt_lines=pos_it14_raw["gt_lines"],
        )
        cal_pos_runs.append({
            "corpus_id": "Pos_Nom_Reversed_It14_FixedRTL",
            "target_lm": "it14_tail", "orientation": "RTL", "alpha_freq": af, "seed": SEED_PRIMARY,
            **{k: v for k, v in r_right.items() if k not in ("top25_pairs", "first5_lines")},
        })
        if af == 0.02:
            verbatim_samples["Pos_Nom_Reversed_It14_FixedRTL|it14_tail"] = {
                "top25_pairs": r_right["top25_pairs"], "first5_lines": r_right["first5_lines"],
                "z_word_perm": r_right["z_word_perm"], "z_word_shuf": r_right["z_word_shuf"], "z_gw_dist": r_right["z_gw_dist"],
            }
        print(
            f"  [CAL RTL It14 af={af:.2f}] WrongLTR Z_S={r_wrong['z_word_shuf']:+.2f} top1={r_wrong['gt_recovery']['top1_acc_shared']:.3f} | "
            f"FixedRTL Z_P={r_right['z_word_perm']:+.2f} Z_S={r_right['z_word_shuf']:+.2f} Z_GW={r_right['z_gw_dist']:+.2f} "
            f"top1={r_right['gt_recovery']['top1_acc_shared']:.3f}",
            flush=True,
        )

    # 1b. Non-European Positive Controls (`Arabic`, `Hebrew`, `Turkish`) + 5-seed check at af=0.02
    for lang_key, cdata in non_euro["corpora"].items():
        if cdata.get("status") != "verified_clean":
            continue
        lname = cdata["lm_name"]
        cid = f"Pos_Nom_{lang_key}_1Key"
        for af in (0.02, 0.00):
            seeds_run = SEEDS_FOLLOWUP_5 if af == 0.02 else (SEED_PRIMARY,)
            for sd in seeds_run:
                pos_c = generate_nomenclator_from_lines(
                    cdata["pos_lines"], cdata["pos_docs"],
                    corpus_id=cid, target_lm=lname, seed=sd,
                )
                res = _run_gwot_split(
                    pos_c["lines"], pos_c["line_docs"],
                    tgt_graphs[lname], tgt_lms[lname],
                    M=M_DEFAULT, alpha_freq=af, seed=sd,
                    gt_code_to_pt=pos_c["code_to_pt"],
                    gt_lines=pos_c["gt_lines"],
                )
                cal_pos_runs.append({
                    "corpus_id": cid, "target_lm": lname, "orientation": "LTR", "alpha_freq": af, "seed": sd,
                    **{k: v for k, v in res.items() if k not in ("top25_pairs", "first5_lines")},
                })
                if af == 0.02 and sd == SEED_PRIMARY:
                    verbatim_samples[f"{cid}|{lname}"] = {
                        "top25_pairs": res["top25_pairs"], "first5_lines": res["first5_lines"],
                        "z_word_perm": res["z_word_perm"], "z_word_shuf": res["z_word_shuf"], "z_gw_dist": res["z_gw_dist"],
                    }
                    print(
                        f"  [CAL POS {cid} af=0.02 s42] Z_P={res['z_word_perm']:+.2f} Z_S={res['z_word_shuf']:+.2f} "
                        f"Z_GW={res['z_gw_dist']:+.2f} top1={res['gt_recovery']['top1_acc_shared']:.3f} "
                        f"top5={res['gt_recovery']['top5_acc_shared']:.3f} gate={res['passes_self_gate']}",
                        flush=True,
                    )

    # 1c. Negative Ceilings (`S6_markov` & `S4_cardan`, 5 seeds each) against Non-European LMs
    non_euro_ceilings: dict[str, dict[str, float]] = {}
    for lname in non_euro_lm_names:
        neg_p, neg_s, neg_g, neg_zp, neg_zs = [], [], [], [], []
        for neg_kind in ("S6_markov", "S4_cardan"):
            for sd in SEEDS_FOLLOWUP_5:
                ncorp = generate_s6_labeled(n_match=15000, seed=sd) if neg_kind == "S6_markov" else generate_s4_labeled(n_match=15000, seed=sd)
                ndocs = _assign_pseudo_docs_for_lines(ncorp.lines, tokens_per_doc=165)
                res = _run_gwot_split(
                    ncorp.lines, ndocs, tgt_graphs[lname], tgt_lms[lname],
                    M=M_DEFAULT, alpha_freq=0.02, seed=sd,
                )
                cal_neg_runs.append({
                    "corpus_id": neg_kind, "target_lm": lname, "orientation": "LTR", "alpha_freq": 0.02, "seed": sd,
                    **{k: v for k, v in res.items() if k not in ("top25_pairs", "first5_lines")},
                })
                neg_p.append(res["d_word_bpt_perm"]); neg_s.append(res["d_word_bpt_shuf"]); neg_g.append(res["d_gw_dist"])
                neg_zp.append(res["z_word_perm"]); neg_zs.append(res["z_word_shuf"])
                if neg_kind == "S6_markov" and sd == SEED_PRIMARY:
                    verbatim_samples[f"S6_markov|{lname}"] = {
                        "top25_pairs": res["top25_pairs"], "first5_lines": res["first5_lines"],
                        "z_word_perm": res["z_word_perm"], "z_word_shuf": res["z_word_shuf"], "z_gw_dist": res["z_gw_dist"],
                    }
        non_euro_ceilings[lname] = {
            "max_d_bpt_perm": float(max(neg_p)),
            "max_d_bpt_shuf": float(max(neg_s)),
            "max_d_gw_dist": float(max(neg_g)),
            "max_z_perm": float(max(neg_zp)),
            "max_z_shuf": float(max(neg_zs)),
        }
        print(
            f"  [NEG CEILING {lname}] max dP={non_euro_ceilings[lname]['max_d_bpt_perm']:+.3f} (Z={non_euro_ceilings[lname]['max_z_perm']:+.2f}) "
            f"max dS={non_euro_ceilings[lname]['max_d_bpt_shuf']:+.3f} (Z={non_euro_ceilings[lname]['max_z_shuf']:+.2f}) "
            f"max dGW={non_euro_ceilings[lname]['max_d_gw_dist']:+.3f}",
            flush=True,
        )

    all_ceilings = {**euro_ceilings, **non_euro_ceilings}

    # --- Step 2: Blind Voynich Strike ---
    voy_zl = load_voynich_units_sprint4("ZL3b")
    voy_v1 = load_voynich_units_sprint4("v101")
    voy_all = {**voy_zl, **voy_v1}

    euro_targets = ("latin_celsus_v", "it14_tail", "de_enhg_1490")
    rtl_euro_units = ("Voy_ZL3b_CurrierB_full", "Voy_ZL3b_CurrierA_full", "Voy_v101_CurrierB_full", "Voy_ZL3b_Q20_Starred_B")
    non_euro_units = ("Voy_ZL3b_CurrierB_full", "Voy_ZL3b_CurrierA_full", "Voy_v101_CurrierB_full", "Voy_v101_CurrierA_full")

    voy_runs: list[dict[str, Any]] = []
    voy_jobs: list[tuple[str, str, str, float]] = []
    # A. RTL Reversed Voynich against European LMs (alpha_freq=0.02, plus 0.00 on CurrierB_full)
    for uid in rtl_euro_units:
        for lname in euro_targets:
            voy_jobs.append((uid, lname, "RTL", 0.02))
            if uid == "Voy_ZL3b_CurrierB_full":
                voy_jobs.append((uid, lname, "RTL", 0.00))
    # B. Both LTR and RTL Voynich against Non-European LMs (alpha_freq=0.02, plus 0.00 on CurrierB_full)
    for uid in non_euro_units:
        for lname in non_euro_lm_names:
            for orient in ("LTR", "RTL"):
                voy_jobs.append((uid, lname, orient, 0.02))
                if uid == "Voy_ZL3b_CurrierB_full":
                    voy_jobs.append((uid, lname, orient, 0.00))

    print(f"[Track 4.1A] Running {len(voy_jobs)} blind Voynich GWOT cells on GTX 1660 Ti...", flush=True)
    best_voy_by_group: dict[str, tuple[float, dict[str, Any]]] = {}

    for uid, lname, orient, af in voy_jobs:
        corp = voy_all[uid]
        lns = reverse_word_order_lines(corp.lines) if orient == "RTL" else corp.lines
        docs = corp.metadata["line_folios"]
        res = _run_gwot_split(
            lns, docs, tgt_graphs[lname], tgt_lms[lname],
            M=M_DEFAULT, alpha_freq=af, seed=SEED_PRIMARY,
        )
        ceil = all_ceilings.get(lname, {})
        beats_p = res["d_word_bpt_perm"] > ceil.get("max_d_bpt_perm", 0.25)
        beats_s = res["d_word_bpt_shuf"] > ceil.get("max_d_bpt_shuf", 0.08)
        beats_gw = res["d_gw_dist"] > ceil.get("max_d_gw_dist", 0.13)
        escalated = bool(res["passes_self_gate"] and beats_p and beats_s and beats_gw)
        needs_5seed = bool(af == 0.02 and (escalated or (res["z_word_shuf"] >= 3.0 and beats_s)))

        rec = {
            "corpus_id": uid, "target_lm": lname, "orientation": orient, "alpha_freq": af, "seed": SEED_PRIMARY,
            "n_tokens": corp.n_tokens,
            "beats_neg_perm": beats_p, "beats_neg_shuf": beats_s, "beats_neg_gw": beats_gw,
            "escalated": escalated, "followup_5seed_triggered": needs_5seed,
            **{k: v for k, v in res.items() if k not in ("top25_pairs", "first5_lines")},
        }
        voy_runs.append(rec)

        grp = f"{'RTL_Euro' if lname in euro_targets else lname}_{orient}"
        score_key = res["z_word_shuf"]
        if af == 0.02 and (grp not in best_voy_by_group or score_key > best_voy_by_group[grp][0]):
            best_voy_by_group[grp] = (
                score_key,
                {
                    "tag": f"{uid}|{lname}|{orient}",
                    "z_word_perm": res["z_word_perm"], "z_word_shuf": res["z_word_shuf"], "z_gw_dist": res["z_gw_dist"],
                    "top25_pairs": res["top25_pairs"], "first5_lines": res["first5_lines"],
                },
            )

        if af == 0.02:
            print(
                f"  [VOY 4.1A] {uid:<24s} | {lname:<20s} | {orient:<3s} | "
                f"dP={res['d_word_bpt_perm']:+.3f}(Z={res['z_word_perm']:+.1f}) "
                f"dS={res['d_word_bpt_shuf']:+.3f}(Z={res['z_word_shuf']:+.1f}) "
                f"dGW={res['d_gw_dist']:+.3f}(Z={res['z_gw_dist']:+.1f}) esc={escalated}",
                flush=True,
            )

        if needs_5seed:
            print(f"    -> Follow-up 5-seed replication on {uid}|{lname}|{orient}...", flush=True)
            for sd in SEEDS_FOLLOWUP_5[1:]:
                r5 = _run_gwot_split(lns, docs, tgt_graphs[lname], tgt_lms[lname], M=M_DEFAULT, alpha_freq=af, seed=sd)
                voy_runs.append({
                    "corpus_id": uid, "target_lm": lname, "orientation": orient, "alpha_freq": af, "seed": sd,
                    "n_tokens": corp.n_tokens,
                    "beats_neg_perm": r5["d_word_bpt_perm"] > ceil.get("max_d_bpt_perm", 0.25),
                    "beats_neg_shuf": r5["d_word_bpt_shuf"] > ceil.get("max_d_bpt_shuf", 0.08),
                    "beats_neg_gw": r5["d_gw_dist"] > ceil.get("max_d_gw_dist", 0.13),
                    "escalated": bool(
                        r5["passes_self_gate"]
                        and r5["d_word_bpt_perm"] > ceil.get("max_d_bpt_perm", 0.25)
                        and r5["d_word_bpt_shuf"] > ceil.get("max_d_bpt_shuf", 0.08)
                        and r5["d_gw_dist"] > ceil.get("max_d_gw_dist", 0.13)
                    ),
                    "followup_5seed_triggered": True,
                    **{k: v for k, v in r5.items() if k not in ("top25_pairs", "first5_lines")},
                })

    for grp, (_, vdata) in best_voy_by_group.items():
        verbatim_samples[f"TOP_VOY_{grp}::{vdata['tag']}"] = vdata

    # Apply BH-FDR over primary (seed=42, alpha_freq=0.02) Voynich GWOT tests
    prim_voy = [r for r in voy_runs if r["seed"] == SEED_PRIMARY and abs(r["alpha_freq"] - 0.02) < 1e-9]
    if prim_voy:
        _, q_p, _, _ = multipletests([r["p_word_perm"] for r in prim_voy], alpha=0.05, method="fdr_bh")
        _, q_s, _, _ = multipletests([r["p_word_shuf"] for r in prim_voy], alpha=0.05, method="fdr_bh")
        _, q_g, _, _ = multipletests([r["p_gw_dist"] for r in prim_voy], alpha=0.05, method="fdr_bh")
        for r, qp, qs, qg in zip(prim_voy, q_p, q_s, q_g):
            r["q_word_perm"] = float(qp)
            r["q_word_shuf"] = float(qs)
            r["q_gw_dist"] = float(qg)

    torch.cuda.empty_cache()
    return {
        "gpu_info": gpu_info,
        "cal_pos_runs": cal_pos_runs,
        "cal_neg_runs": cal_neg_runs,
        "negative_ceilings": all_ceilings,
        "voy_runs": voy_runs,
        "verbatim_samples": verbatim_samples,
        "n_primary_voy_cells": len(prim_voy),
        "n_escalated": sum(1 for r in prim_voy if r["escalated"]),
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# TEST 4.1B — Character-Level ModeA_mdl_v4 & B3_v4 (Reversed Euro + Non-Euro)
# ---------------------------------------------------------------------------
_W41_EURO_LMS: dict[str, Any] = {}
_W41_NE_LMS: dict[str, GeneralDisjointTextLM] = {}
_W41_VOY: dict[str, LabeledCorpus] = {}
_W41_NE_CORP: dict[str, Any] = {}


def _init_worker_41b() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMBA_NUM_THREADS"] = "1"
    global _W41_EURO_LMS, _W41_NE_LMS, _W41_VOY, _W41_NE_CORP
    _W41_EURO_LMS = load_all_disjoint_lms(include_optional_third=False)
    for lm in _W41_EURO_LMS.values():
        get_dense_kn4(lm, word_mode=True)
        get_dense_kn4(lm, word_mode=False)
        get_trie_viterbi_lm(lm)

    ne = prepare_non_european_corpora(force_rebuild=False)
    _W41_NE_CORP = ne["corpora"]
    _W41_NE_LMS = {}
    for lk, cdata in _W41_NE_CORP.items():
        if cdata.get("status") != "verified_clean":
            continue
        toks = [w for ln in cdata["lm_lines"] for w in ln]
        lm_k = build_general_disjoint_lm(
            toks, alphabet=cdata["alphabet"], name=cdata["lm_name"],
            language=lk, source_sha256=cdata["lm_sha256"],
        )
        get_dense_kn4_k(lm_k, word_mode=True)
        get_dense_kn4_k(lm_k, word_mode=False)
        get_trie_viterbi_k(lm_k)
        _W41_NE_LMS[cdata["lm_name"]] = lm_k

    _W41_VOY = {**load_voynich_units_sprint4("ZL3b"), **load_voynich_units_sprint4("v101")}


def _worker_41b_job(job: dict[str, Any]) -> dict[str, Any]:
    kind = job["kind"]
    mode = job["mode"]
    lm_name = job["lm_name"]
    seed = int(job["seed"])
    orient = job.get("orientation", "normal")

    if kind == "euro_pos_rev":
        pliny = load_control_corpus("latin_herbal_pliny_nh20").tokens
        if mode == "ModeA_mdl_v4":
            # Encrypt with S2, reverse every ciphertext word, then flip back with rev_word
            base = generate_s2_labeled(pliny, n_match=6000, seed=seed)
            scrambled = transform_corpus(base, "rev_word")
            corp = transform_corpus(scrambled, "rev_word")
            corp.corpus_id = "Pos_RevWord_S2_Latin"
        else:
            base = generate_s3_labeled(pliny, n_match=6000, seed=seed)
            scrambled = transform_corpus(base, "rev_full")
            corp = transform_corpus(scrambled, "rev_full")
            corp.corpus_id = "Pos_RevFull_S3_Latin"
        res = run_solver_v4_on_corpus(corp, _W41_EURO_LMS[lm_name], mode=mode, seed=seed, n_null=N_NULL_EVAL)
        res["block"] = "euro_rev_cal"
        res["orientation"] = orient
        return res

    if kind == "euro_voy_rev":
        base = _W41_VOY[job["unit_id"]]
        corp = transform_corpus(base, orient)
        res = run_solver_v4_on_corpus(corp, _W41_EURO_LMS[lm_name], mode=mode, seed=seed, n_null=N_NULL_EVAL)
        res["block"] = "euro_rev_voy"
        res["unit_id"] = job["unit_id"]
        res["orientation"] = orient
        return res

    if kind == "ne_cal_pos":
        lk = job["lang_key"]
        cdata = _W41_NE_CORP[lk]
        pt_toks = [w for ln in cdata["pos_lines"] for w in ln]
        if mode == "ModeA_mdl_v4_K":
            corp = generate_s2_verbose_k(
                pt_toks, alphabet=cdata["alphabet"], n_match=6000, seed=seed,
                language=lk, corpus_id=f"Pos_S2_{lk}",
            )
        else:
            corp = generate_s3_lattice_k(
                pt_toks, alphabet=cdata["alphabet"], n_match=6000, seed=seed,
                language=lk, corpus_id=f"Pos_S3_Lattice_{lk}",
            )
        res = run_solver_k_on_corpus(corp, _W41_NE_LMS[lm_name], mode=mode, seed=seed, n_null=N_NULL_EVAL)
        res["block"] = "ne_cal_pos"
        res["lang_key"] = lk
        res["orientation"] = "normal"
        return res

    if kind == "ne_cal_neg":
        corp = generate_s6_labeled(n_match=6000, seed=seed)
        corp.corpus_id = f"Neg_S6_Markov_{job['lang_key']}"
        res = run_solver_k_on_corpus(corp, _W41_NE_LMS[lm_name], mode=mode, seed=seed, n_null=N_NULL_EVAL)
        res["block"] = "ne_cal_neg"
        res["lang_key"] = job["lang_key"]
        res["orientation"] = "normal"
        return res

    if kind == "ne_voy":
        base = _W41_VOY[job["unit_id"]]
        corp = transform_corpus(base, orient)
        res = run_solver_k_on_corpus(corp, _W41_NE_LMS[lm_name], mode=mode, seed=seed, n_null=N_NULL_EVAL)
        res["block"] = "ne_voy"
        res["unit_id"] = job["unit_id"]
        res["lang_key"] = job["lang_key"]
        res["orientation"] = orient
        return res

    raise ValueError(f"Unknown job kind: {kind}")


def run_test_4_1b_char_solvers(non_euro: dict[str, Any], *, n_workers: int = 4) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[Track 4.1B] Running mandatory K=23 parity check for solver_k_alpha.py...", flush=True)
    parity = verify_k_alpha_parity(seed=SEED_PRIMARY)
    print(f"  K-Alpha Parity PASS: sa_diff={parity['sa_score_diff']:.2e}, pol_diff={parity['polish_bpc_diff']:.2e}", flush=True)

    jobs: list[dict[str, Any]] = []
    # 1. Euro Reversed-Char positive controls
    jobs.append({"kind": "euro_pos_rev", "mode": "ModeA_mdl_v4", "lm_name": "latin_celsus_v", "seed": SEED_PRIMARY, "orientation": "rev_word"})
    jobs.append({"kind": "euro_pos_rev", "mode": "B3_v4", "lm_name": "latin_celsus_v", "seed": SEED_PRIMARY, "orientation": "rev_full"})

    # 2. Euro Reversed-Char Voynich (CurrierB & CurrierA in ZL3b & v101 x rev_word & rev_full x Celsus & It14 x ModeA & B3)
    voy_units = ("Voy_ZL3b_CurrierB_full", "Voy_ZL3b_CurrierA_full", "Voy_v101_CurrierB_full", "Voy_v101_CurrierA_full")
    for uid in voy_units:
        for orient in ("rev_word", "rev_full"):
            for lname in ("latin_celsus_v", "it14_tail"):
                for mode in ("ModeA_mdl_v4", "B3_v4"):
                    jobs.append({"kind": "euro_voy_rev", "unit_id": uid, "orientation": orient, "lm_name": lname, "mode": mode, "seed": SEED_PRIMARY})

    # 3. Non-European calibration (S2 pos, S3_lattice pos, S6_markov neg for ModeA_mdl_v4_K & B3_v4_K)
    for lk, cdata in non_euro["corpora"].items():
        if cdata.get("status") != "verified_clean":
            continue
        lname = cdata["lm_name"]
        jobs.append({"kind": "ne_cal_pos", "lang_key": lk, "lm_name": lname, "mode": "ModeA_mdl_v4_K", "seed": SEED_PRIMARY})
        jobs.append({"kind": "ne_cal_pos", "lang_key": lk, "lm_name": lname, "mode": "B3_v4_K", "seed": SEED_PRIMARY})
        jobs.append({"kind": "ne_cal_neg", "lang_key": lk, "lm_name": lname, "mode": "ModeA_mdl_v4_K", "seed": SEED_PRIMARY})
        jobs.append({"kind": "ne_cal_neg", "lang_key": lk, "lm_name": lname, "mode": "B3_v4_K", "seed": SEED_PRIMARY})
        # 4. Non-European Voynich Strike (Normal & rev_full x 4 units x 2 solvers)
        for uid in voy_units:
            for orient in ("normal", "rev_full"):
                for mode in ("ModeA_mdl_v4_K", "B3_v4_K"):
                    jobs.append({
                        "kind": "ne_voy", "lang_key": lk, "unit_id": uid,
                        "orientation": orient, "lm_name": lname, "mode": mode, "seed": SEED_PRIMARY,
                    })

    print(f"[Track 4.1B] Dispatching {len(jobs)} Numba solver jobs across {n_workers} workers...", flush=True)
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker_41b) as ex:
        for idx, res in enumerate(ex.map(_worker_41b_job, jobs), 1):
            results.append(res)
            ev = res["eval"]
            cov3_s = f" cov3={ev['char_cov_ge3']:.3f}(Z={ev['hit_rate_ge3_z_vs_perm_key']:+.1f})" if "char_cov_ge3" in ev else ""
            if res["block"] != "ne_voy" or idx % 8 == 0 or ev.get("passes_primary_detection_gate") or ev.get("char_cov_ge4", 0) >= 0.10:
                print(
                    f"  [{idx:02d}/{len(jobs)}] {res['block']:<12s} | {res['mode']:<14s} | {res['corpus_id']:<30s} | "
                    f"{res['lm_name']:<20s} | dKey={ev.get('delta_bpc_vs_perm_key', float('nan')):+.2f}(Z={ev.get('delta_bpc_perm_z', float('nan')):+.1f}) "
                    f"cov4={ev.get('char_cov_ge4', 0):.3f}(Z={ev.get('hit_rate_z_vs_perm_key', 0):+.1f}){cov3_s} "
                    f"chAcc={ev.get('gt_char_acc', float('nan')):.3f} gate={ev.get('passes_primary_detection_gate')}",
                    flush=True,
                )

    # Extract explicit S6 negative ceilings (BOTH char_cov_ge4 AND char_cov_ge3 for abjad guard!)
    ne_s6_ceilings: dict[str, dict[str, float]] = {}
    for r in results:
        if r["block"] == "ne_cal_neg":
            key = f"{r['lm_name']}|{r['mode']}"
            ev = r["eval"]
            ne_s6_ceilings[key] = {
                "dKey": float(ev["delta_bpc_vs_perm_key"]),
                "z_key": float(ev["delta_bpc_perm_z"]),
                "char_cov_ge4": float(ev["char_cov_ge4"]),
                "z_hit4": float(ev["hit_rate_z_vs_perm_key"]),
                "char_cov_ge3": float(ev["char_cov_ge3"]),
                "z_hit3": float(ev["hit_rate_ge3_z_vs_perm_key"]),
                "dShf": float(ev["delta_bpc_cross_boundary_vs_shuffle"]),
                "z_shf": float(ev["delta_bpc_shuffle_z"]),
            }

    # BH-FDR over all Voynich 4.1B tests (euro_rev_voy + ne_voy)
    voy_41b = [r for r in results if r["block"] in ("euro_rev_voy", "ne_voy")]
    if voy_41b:
        _, q_h4, _, _ = multipletests([r["eval"]["hit_rate_p_vs_perm_key"] for r in voy_41b], alpha=0.05, method="fdr_bh")
        _, q_sh, _, _ = multipletests([r["eval"]["delta_bpc_shuffle_p"] for r in voy_41b], alpha=0.05, method="fdr_bh")
        for r, qh, qs in zip(voy_41b, q_h4, q_sh):
            r["eval"]["q_hit4_bh_fdr"] = float(qh)
            r["eval"]["q_shuf_bh_fdr"] = float(qs)

    # Check if any Voynich cell passed primary detection gate -> escalate to 5-seed replication
    escalated_cells = [r for r in voy_41b if r["eval"].get("passes_primary_detection_gate")]
    # Also check abjad char_cov_ge3 guard: flag any non-euro Voynich cell beating S6 cov3 ceiling by > 0.05 AND z_hit3 >= 4.0
    abjad_cov3_flags = []
    for r in voy_41b:
        if r["block"] == "ne_voy":
            ceil = ne_s6_ceilings.get(f"{r['lm_name']}|{r['mode']}", {})
            ev = r["eval"]
            r["beats_s6_cov4"] = bool(ev["char_cov_ge4"] > ceil.get("char_cov_ge4", 0.10))
            r["beats_s6_cov3"] = bool(ev["char_cov_ge3"] > ceil.get("char_cov_ge3", 0.25) and ev["hit_rate_ge3_z_vs_perm_key"] >= 4.0)
            if r["beats_s6_cov3"]:
                abjad_cov3_flags.append(r["corpus_id"] + "|" + r["lm_name"] + "|" + r["mode"])

    # Collect verbatim first-5 held-out lines for positives, S6 negatives, and top Voynich hits per language
    verbatim_41b: dict[str, Any] = {}
    for r in results:
        if r["block"] in ("euro_rev_cal", "ne_cal_pos", "ne_cal_neg"):
            tag = f"{r['block']}|{r['mode']}|{r['corpus_id']}|{r['lm_name']}"
            verbatim_41b[tag] = {
                "cov4": r["eval"]["char_cov_ge4"],
                "cov3": r["eval"].get("char_cov_ge3"),
                "z_key": r["eval"]["delta_bpc_perm_z"],
                "chAcc": r["eval"].get("gt_char_acc"),
                "first5": r["eval"].get("first5_heldout_samples", []),
            }
    # Top Voynich hit per (lm_name, mode) by char_cov_ge4
    by_lm_m: dict[tuple[str, str], dict[str, Any]] = {}
    for r in voy_41b:
        k = (r["lm_name"], r["mode"])
        if k not in by_lm_m or r["eval"]["char_cov_ge4"] > by_lm_m[k]["eval"]["char_cov_ge4"]:
            by_lm_m[k] = r
    for (lname, mode), r in sorted(by_lm_m.items()):
        tag = f"TOP_VOY|{mode}|{r['corpus_id']}|{lname}"
        verbatim_41b[tag] = {
            "cov4": r["eval"]["char_cov_ge4"],
            "cov3": r["eval"].get("char_cov_ge3"),
            "z_key": r["eval"]["delta_bpc_perm_z"],
            "z_hit4": r["eval"]["hit_rate_z_vs_perm_key"],
            "z_shf": r["eval"]["delta_bpc_shuffle_z"],
            "first5": r["eval"].get("first5_heldout_samples", []),
        }

    # Trim first5_heldout_samples from non-top bulk list to keep JSON clean
    slim_results = []
    for r in results:
        rc = dict(r)
        evc = dict(r["eval"])
        evc.pop("first5_heldout_samples", None)
        rc["eval"] = evc
        slim_results.append(rc)

    return {
        "k_alpha_parity": parity,
        "results": slim_results,
        "ne_s6_ceilings": ne_s6_ceilings,
        "n_voy_cells": len(voy_41b),
        "n_voy_escalated": len(escalated_cells),
        "abjad_cov3_flags": abjad_cov3_flags,
        "verbatim_samples": verbatim_41b,
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Hunter Sprint 4 Track 4.1: RTL + Non-European Languages")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    non_euro = prepare_non_european_corpora(force_rebuild=False)

    res_41a = run_test_4_1a_gwot(non_euro)
    res_41b = run_test_4_1b_char_solvers(non_euro, n_workers=args.workers)

    payload = {
        "track": "4.1_rtl_and_non_euro",
        "sources_manifest": non_euro["manifest"],
        "test_4_1a_gwot": res_41a,
        "test_4_1b_char_solvers": res_41b,
        "total_runtime_sec": round(time.perf_counter() - t_all, 2),
    }

    json_path = LOGS_DIR / "track_4_1_rtl_and_non_euro.json"
    txt_path = LOGS_DIR / "track_4_1_rtl_and_non_euro.txt"
    json_path.write_text(json.dumps(sanitize_json(payload), indent=2), encoding="utf-8")

    # Build human-readable audit log with verbatim pairs & first-5 held-out lines
    lines_out: list[str] = [
        "=== TRACK 4.1 — RTL DIRECTIONALITY & NON-EUROPEAN LANGUAGES (ARABIC / HEBREW / TURKISH) ===",
        f"Total runtime: {payload['total_runtime_sec']:.1f}s | GPU: {res_41a['gpu_info']['device_name']}",
        f"4.1A GWOT Escalated: {res_41a['n_escalated']}/{res_41a['n_primary_voy_cells']} | "
        f"4.1B Char Escalated: {res_41b['n_voy_escalated']}/{res_41b['n_voy_cells']} | "
        f"Abjad cov3 flags: {len(res_41b['abjad_cov3_flags'])}",
        "",
        "--- 4.1A GWOT CALIBRATION POSITIVES (alpha_freq=0.02 & 0.00) ---",
    ]
    for r in res_41a["cal_pos_runs"]:
        gt = r.get("gt_recovery", {})
        lines_out.append(
            f"  {r['corpus_id']:<32s} | {r['target_lm']:<20s} | {r['orientation']:<10s} | af={r['alpha_freq']:.2f} | s={r['seed']} | "
            f"top1={gt.get('top1_acc_shared', 0):.3f} top5={gt.get('top5_acc_shared', 0):.3f} | "
            f"dP={r['d_word_bpt_perm']:+.3f}(Z={r['z_word_perm']:+.2f}) "
            f"dS={r['d_word_bpt_shuf']:+.3f}(Z={r['z_word_shuf']:+.2f}) "
            f"dGW={r['d_gw_dist']:+.3f}(Z={r['z_gw_dist']:+.2f}) gate={r['passes_self_gate']}"
        )

    lines_out.append("")
    lines_out.append("--- 4.1A GWOT NEGATIVE CEILINGS ---")
    for lname, c in sorted(res_41a["negative_ceilings"].items()):
        lines_out.append(
            f"  {lname:<22s} | max_dP={c['max_d_bpt_perm']:+.3f} (Z={c['max_z_perm']:+.2f}) | "
            f"max_dS={c['max_d_bpt_shuf']:+.3f} (Z={c['max_z_shuf']:+.2f}) | max_dGW={c['max_d_gw_dist']:+.3f}"
        )

    lines_out.append("")
    lines_out.append("--- 4.1A GWOT BLIND VOYNICH STRIKE (seed=42, alpha_freq=0.02 & 0.00) ---")
    for r in res_41a["voy_runs"]:
        if r["seed"] != SEED_PRIMARY:
            continue
        lines_out.append(
            f"  {r['corpus_id']:<24s} | {r['target_lm']:<20s} | {r['orientation']:<3s} | af={r['alpha_freq']:.2f} | "
            f"dP={r['d_word_bpt_perm']:+.3f}(Z={r['z_word_perm']:+.2f}) "
            f"dS={r['d_word_bpt_shuf']:+.3f}(Z={r['z_word_shuf']:+.2f}) "
            f"dGW={r['d_gw_dist']:+.3f}(Z={r['z_gw_dist']:+.2f}) esc={r['escalated']}"
        )

    lines_out.append("")
    lines_out.append("--- 4.1A VERBATIM TOP-25 PAIRS & FIRST-5 HELD-OUT LINES ---")
    for tag, vd in res_41a["verbatim_samples"].items():
        lines_out.append(f"\n[{tag}] Z_P={vd['z_word_perm']:+.2f} Z_S={vd['z_word_shuf']:+.2f} Z_GW={vd['z_gw_dist']:+.2f}")
        lines_out.extend(_fmt_top25(vd["top25_pairs"]))
        for fl in vd["first5_lines"]:
            gt_s = f" | GT={fl['gt_plaintext'][:70]}" if "gt_plaintext" in fl else ""
            lines_out.append(f"  L{fl['line_idx_holdout']}: CT={fl['ciphertext'][:55]} -> DEC={fl['word_decoded'][:75]}{gt_s}")

    lines_out.append("")
    lines_out.append("--- 4.1B CHARACTER-LEVEL ModeA_mdl_v4 & B3_v4 SUMMARY ---")
    for r in res_41b["results"]:
        ev = r["eval"]
        c3 = f" cov3={ev['char_cov_ge3']:.3f}(Z={ev['hit_rate_ge3_z_vs_perm_key']:+.1f})" if "char_cov_ge3" in ev else ""
        lines_out.append(
            f"  {r['block']:<12s} | {r['mode']:<14s} | {r['corpus_id']:<32s} | {r['lm_name']:<20s} | "
            f"dKey={ev['delta_bpc_vs_perm_key']:+.2f}(Z={ev['delta_bpc_perm_z']:+.1f}) "
            f"cov4={ev['char_cov_ge4']:.3f}(Z={ev['hit_rate_z_vs_perm_key']:+.1f}){c3} "
            f"dShf={ev['delta_bpc_cross_boundary_vs_shuffle']:+.3f}(Z={ev['delta_bpc_shuffle_z']:+.1f}) "
            f"chAcc={ev.get('gt_char_acc', float('nan')):.3f} gate={ev['passes_primary_detection_gate']}"
        )

    lines_out.append("")
    lines_out.append("--- 4.1B VERBATIM FIRST-5 HELD-OUT DECODED LINES ---")
    for tag, vd in res_41b["verbatim_samples"].items():
        c3s = f" cov3={vd['cov3']:.3f}" if vd.get("cov3") is not None else ""
        lines_out.append(f"\n[{tag}] cov4={vd['cov4']:.3f}{c3s} Z_key={vd['z_key']:+.2f}")
        for fl in vd["first5"]:
            gt_s = f" | GT={fl['gt_plaintext'][:65]}" if "gt_plaintext" in fl else ""
            lines_out.append(f"  L{fl['line_idx_holdout']}: CT={fl['ciphertext'][:52]} -> DEC={fl['decoded_segmented'][:72]}{gt_s}")

    txt_path.write_text("\n".join(lines_out) + "\n", encoding="utf-8")

    # Append isolated ledger rows (strict zero p=0.0000 enforcement)
    script_rel = "experiments/hunter_sprints/sprint4_showdown/track_4_1_rtl_and_non_euro.py"
    stdout_rel = "experiments/hunter_sprints/sprint4_showdown/logs/track_4_1_rtl_and_non_euro.txt"
    ledger_rows: list[dict[str, Any]] = [
        {
            "Claim_ID": "S4_T41A_GWOT_ESCALATED",
            "Track": "4.1",
            "Metric": "gwot_rtl_and_non_euro_escalated_cells",
            "Value": f"{res_41a['n_escalated']}/{res_41a['n_primary_voy_cells']}",
            "CI_or_SD": "M=150, alpha_freq=0.02",
            "p_value": "NA",
            "q_BH_FDR": "NA",
            "Script_Path": script_rel,
            "Seed": "42",
            "Raw_Stdout_File": stdout_rel,
        },
        {
            "Claim_ID": "S4_T41B_CHAR_ESCALATED",
            "Track": "4.1",
            "Metric": "char_rev_and_non_euro_escalated_cells",
            "Value": f"{res_41b['n_voy_escalated']}/{res_41b['n_voy_cells']}",
            "CI_or_SD": f"abjad_cov3_flags={len(res_41b['abjad_cov3_flags'])}",
            "p_value": "NA",
            "q_BH_FDR": "NA",
            "Script_Path": script_rel,
            "Seed": "42",
            "Raw_Stdout_File": stdout_rel,
        },
    ]
    # Add calibration rows for 4.1A positives
    for r in res_41a["cal_pos_runs"]:
        if r["seed"] == SEED_PRIMARY and abs(r["alpha_freq"] - 0.02) < 1e-9:
            cid = f"S4_T41A_{r['corpus_id']}"
            ledger_rows.append({
                "Claim_ID": cid,
                "Track": "4.1",
                "Metric": f"gwot_Z_S_and_top1_vs_{r['target_lm']}",
                "Value": f"Z_S={r['z_word_shuf']:+.2f}; Z_P={r['z_word_perm']:+.2f}; Z_GW={r['z_gw_dist']:+.2f}; top1={r['gt_recovery']['top1_acc_shared']:.3f}",
                "CI_or_SD": f"gate={r['passes_self_gate']}",
                "p_value": r["p_word_shuf_str"],
                "q_BH_FDR": "NA_cal",
                "Script_Path": script_rel,
                "Seed": "42",
                "Raw_Stdout_File": stdout_rel,
            })
    # Add max Voynich RTL Euro & Non-Euro rows
    prim_voy = [r for r in res_41a["voy_runs"] if r["seed"] == SEED_PRIMARY and abs(r["alpha_freq"] - 0.02) < 1e-9]
    if prim_voy:
        best_r = max(prim_voy, key=lambda x: x["z_word_shuf"])
        ledger_rows.append({
            "Claim_ID": "S4_T41A_VOY_MAX_ZS",
            "Track": "4.1",
            "Metric": f"max_voynich_gwot_Z_S ({best_r['corpus_id']}|{best_r['target_lm']}|{best_r['orientation']})",
            "Value": f"Z_S={best_r['z_word_shuf']:+.2f}; dS={best_r['d_word_bpt_shuf']:+.3f}; Z_GW={best_r['z_gw_dist']:+.2f}",
            "CI_or_SD": f"esc={best_r['escalated']}",
            "p_value": best_r["p_word_shuf_str"],
            "q_BH_FDR": f"{best_r.get('q_word_shuf', 1.0):.4f}",
            "Script_Path": script_rel,
            "Seed": "42",
            "Raw_Stdout_File": stdout_rel,
        })
    # Add 4.1B positive & S6 abjad ceiling rows
    for r in res_41b["results"]:
        if r["block"] in ("euro_rev_cal", "ne_cal_pos", "ne_cal_neg"):
            ev = r["eval"]
            _, p_s = format_exact_p(ev["hit_rate_p_vs_perm_key"], floor_n=N_NULL_EVAL)
            c3 = f"; cov3={ev['char_cov_ge3']:.3f}" if "char_cov_ge3" in ev else ""
            ledger_rows.append({
                "Claim_ID": f"S4_T41B_{r['corpus_id']}_{r['mode']}",
                "Track": "4.1",
                "Metric": f"char_solver_vs_{r['lm_name']}",
                "Value": f"cov4={ev['char_cov_ge4']:.3f}{c3}; Z_key={ev['delta_bpc_perm_z']:+.2f}; chAcc={ev.get('gt_char_acc', float('nan')):.3f}",
                "CI_or_SD": f"gate={ev['passes_primary_detection_gate']}",
                "p_value": p_s,
                "q_BH_FDR": "NA_cal",
                "Script_Path": script_rel,
                "Seed": "42",
                "Raw_Stdout_File": stdout_rel,
            })

    append_sprint4_ledger_rows(ledger_rows, replace_track="4.1")
    print(f"[Track 4.1] DONE in {payload['total_runtime_sec']:.1f}s -> {txt_path}", flush=True)


if __name__ == "__main__":
    main()
